"""Measure the 9:16 detector's size sensitivity on the bundled portrait."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from fdsdk import Detector, Mesh, ROOT
from fdsdk.fixtures import portrait
from fdsdk.metrics import match
from compare_106 import planes


def probe(width, edge, model="mesh.fd", workers=2):
    height = width * 16 // 9
    source = portrait()[16:208, 128:320]
    rows = []
    with Detector("fast", input_long=edge, hold_frames=0) as detector:
        with Mesh(ROOT / "models" / model, workers=workers, detector=detector) as mesh:
            for fraction in (5, 8, 10, 12, 15, 20, 30, 40, 48):
                side = round(width * fraction / 100)
                patch = cv2.resize(source, (2 * side, 2 * side))
                hits = complete = 0
                # Independent cold detections. Shift across the middle row so
                # the face overlaps both halves of the split network.
                for dx, dy in ((-9, -15), (-3, 8), (0, 0), (5, -7), (11, 14)):
                    x = width // 2 - side + dx
                    y = height // 2 - side + dy
                    image = np.full((height, width, 3), 87, np.uint8)
                    image[y : y + 2 * side, x : x + 2 * side] = patch
                    truth = [
                        x + side * 49 / 96,
                        y + side * 46 / 96,
                        side,
                        side * 115 / 96,
                    ]
                    nv12 = planes(image, "nv12")
                    result = detector.detect(nv12, fmt="nv12")
                    faces = list(result)
                    if match({0: truth}, faces):
                        hits += 1
                        marks = mesh.predict_batch(nv12, faces, fmt="nv12")
                        complete += int(len(marks) == 1 and marks[0].count == 106)
                rows.append(
                    dict(
                        width=width,
                        edge=edge,
                        face_percent=fraction,
                        face_px=side,
                        trials=5,
                        detected=hits,
                        complete=complete,
                    )
                )
    return rows


def compare_samples(directory, edges):
    """Measure deviation from the RGB head, not ground truth accuracy."""
    with (
        Mesh(ROOT / "models/mesh-192.fd") as rgb,
        Mesh(ROOT / "models/mesh-192-wsp.fd") as wsp,
    ):
        for people, stem in ((1, "input"), (2, "duo")):
            for w in (720, 1080, 360):
                h = w * 16 // 9
                rows = np.fromfile(directory / f"{stem}-{w}.nv12", dtype=np.uint8)
                frames = rows.reshape(4, h * 3 // 2, w)
                for edge in edges:
                    deltas, irises, motion = [], [], []
                    count = [0, 0]
                    previous = {}
                    with Detector("fast", input_long=edge, hold_frames=0) as detector:
                        for i, raw in enumerate(frames):
                            frame = raw[:h], raw[h:]
                            ts = i * 1_000_000 // 30
                            result = detector.detect(frame, ts, "nv12")
                            faces = list(result)
                            assert result.available == len(faces) == people
                            assert all(
                                f.source != 2 and f.last_detection_us == ts
                                for f in faces
                            )
                            a, b = (
                                mesh.predict_batch(frame, faces, 106, "nv12")
                                for mesh in (rgb, wsp)
                            )
                            current = {}
                            for f, x, y in zip(faces, a, b, strict=True):
                                count[0] += x.count == 106
                                count[1] += y.count == 106
                                if x.count != 106 or y.count != 106:
                                    continue
                                scale = 100 / math.hypot(f.width, f.height)
                                diff = np.linalg.norm(x.xy - y.xy, axis=1) * scale
                                deltas.append(float(diff.mean()))
                                irises.append(float(diff[-2:].mean()))
                                # The two-person window advances 8 pixels at 720p.
                                # The one-person fixture moves 12 pixels at 720p.
                                dx = (
                                    (
                                        (abs(i - 2) * -8)
                                        if people == 2
                                        else (-12, 0, 12, 0)[i]
                                    )
                                    * w
                                    / 720
                                )
                                pos = np.stack([x.xy, y.xy]).astype(float)
                                pos[:, :, 0] -= dx
                                if f.id in previous:
                                    motion.append(
                                        np.linalg.norm(
                                            pos - previous[f.id], axis=-1
                                        ).mean(axis=1)
                                        * scale
                                    )
                                current[f.id] = pos
                            previous = current

                    def avg(values):
                        return round(float(np.mean(values)), 5) if len(values) else None

                    yield dict(
                        width=w,
                        expected_faces=people,
                        edge=edge,
                        frames=len(frames),
                        rgb_complete_faces=count[0],
                        wsp_complete_faces=count[1],
                        mean_delta_pct=avg(deltas),
                        mean_iris_delta_pct=avg(irises),
                        common_steps=len(motion),
                        rgb_motion_pct=avg([step[0] for step in motion]),
                        wsp_motion_pct=avg([step[1] for step in motion]),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("mesh.fd", "mesh-192.fd", "mesh-192-wsp.fd"),
        default="mesh.fd",
    )
    parser.add_argument("--edges", nargs="+", type=int, default=[224, 320, 480])
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--samples",
        type=Path,
        help="Compare 1/2-person NV12 samples in an extracted Android bundle",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.samples:
        print(json.dumps(list(compare_samples(args.samples, args.edges)), indent=2))
        raise SystemExit
    print(
        json.dumps(
            [
                row
                for w in (720, 1080)
                for e in args.edges
                for row in probe(w, e, args.model, args.workers)
            ],
            indent=2,
        )
    )
