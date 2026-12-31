"""Strictly compare observations, landmark order and pose across two native builds."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import cv2
import numpy as np

from benchmark import convert, digest
from fdsdk import Detector, Mesh, ROOT, FORMATS
from fdsdk.fixtures import board
from fdsdk.metrics import match
from validate import group_clip


def planes(image, fmt, pad=0):
    h, w = image.shape[:2]
    if fmt in ("bgr", "rgb", "bgra", "rgba"):
        if fmt != "bgr":
            image = cv2.cvtColor(
                image,
                {
                    "rgb": cv2.COLOR_BGR2RGB,
                    "rgba": cv2.COLOR_BGR2RGBA,
                    "bgra": cv2.COLOR_BGR2BGRA,
                }[fmt],
            )
        return np.pad(image, ((0, 0), (0, pad), (0, 0)))[:, :w] if pad else image
    if fmt == "i420":
        data = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).ravel()
        u, v = data[h * w :].reshape(2, h // 2, w // 2)
        return tuple(
            np.pad(p, ((0, 0), (0, pad)))[:, : p.shape[1]]
            for p in [data[: h * w].reshape(h, w), u, v]
        )
    data = convert(image, "nv12").reshape(-1, w)
    if fmt == "nv21":
        data[h:] = data[h:].reshape(-1, 2)[:, ::-1].copy().reshape(-1, w)
    if pad:
        data = np.pad(data, ((0, 0), (0, pad)), constant_values=155)[:, :w]
    return data[:h], data[h:]


def cases(groups):
    for dx in [-12, 0, 12, 0]:
        image, boxes = board(3840, 2160, 10, shift=(dx, 0))
        yield "4k", 320, planes(image, "nv12"), "nv12", 0, dict(enumerate(boxes))
    for angle in [0, 90, 180, 270]:
        for fmt in FORMATS:
            image, _ = board(1298, 736, 5)
            image = np.ascontiguousarray(np.rot90(image, angle // 90))
            yield f"rotate-{angle}-{fmt}", 320, planes(image, fmt, 17), fmt, angle, None
    if groups:
        for i in range(3):
            img = cv2.imread(str(ROOT / f".cache/group{i}.jpg"))
            if img is None:
                raise FileNotFoundError(f"Prepare group{i} using tools/assets.py")
            img = cv2.resize(img, (1254, 842), interpolation=cv2.INTER_AREA)
            for fmt in FORMATS:
                yield f"group{i}-{fmt}", 640, planes(img, fmt, 9), fmt, 0, None
        for edge in (320, 480):
            for _, _, _, image, gt in group_clip():
                truth = {row["id"]: row["box"] for row in gt}
                yield f"small-{edge}", edge, planes(image, "nv12"), "nv12", 0, truth


def check(reference, candidate, groups, points=106):
    metrics = {}
    with ExitStack() as stack:
        engines = []
        for lib, workers in ((reference, 1), (candidate, 2)):
            os.environ["FDSDK_LIB"] = str(lib.resolve())
            detectors = {
                edge: stack.enter_context(
                    Detector("fast", input_long=edge, max_faces=16)
                )
                for edge in (320, 480, 640)
            }
            meshes = {
                edge: stack.enter_context(
                    Mesh(workers=workers, detector=d if workers == 2 else None)
                )
                for edge, d in detectors.items()
            }
            engines.append((detectors, meshes))
        last = None
        for name, edge, image, fmt, rotation, truth in cases(groups):
            if name != last:
                for detectors, _ in engines:
                    detectors[edge].reset()
                last = name
            m = metrics.setdefault(
                name,
                dict(frames=0, observations=0, landmarks=0, absent=0, gt=0, matched=0),
            )
            outputs = []
            for detectors, meshes in engines:
                r = detectors[edge].detect(
                    image, m["frames"] * 1000000 // 30, fmt, rotation
                )
                current = [f for f in r if f.source != 2]
                marks = meshes[edge].predict_batch(
                    image, current, points, fmt, rotation
                )
                outputs.append((r, current, marks))
            (ref, obs, a), (new, _, b) = outputs
            if (ref.flags, ref.available, ref.count) != (
                new.flags,
                new.available,
                new.count,
            ) or [f.as_dict() for f in ref] != [f.as_dict() for f in new]:
                raise ValueError(
                    f"Detection or tracking changed in {name}, frame {m['frames']}"
                )
            if len(a) != len(b):
                raise ValueError("Different result lengths")
            for j, (p, q) in enumerate(zip(a, b)):
                if (
                    p.count != q.count
                    or p.pose_valid != q.pose_valid
                    or p.as_dict() != q.as_dict()
                ):
                    raise ValueError(
                        f"Landmarks or pose changed in {name}, frame {m['frames']}, face {j}"
                    )
                m["landmarks"] += p.count
                m["absent"] += int(p.count == 0)
            m["frames"] += 1
            m["observations"] += len(obs)
            if truth is not None:
                m["gt"] += len(truth)
                m["matched"] += len(match(truth, obs))
    if metrics["4k"]["landmarks"] != 40 * points:
        raise ValueError(f"Expected 10 faces x 4 frames x {points} landmarks")
    return dict(
        requested_points=points,
        reference=digest(reference),
        candidate=digest(candidate),
        scenes=metrics,
        totals={k: sum(r[k] for r in metrics.values()) for k in metrics["4k"]},
        detections_equal=True,
        landmarks_equal=True,
        pose_equal=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("--candidate", type=Path, default=ROOT / "build/libfdsdk.so")
    p.add_argument(
        "--groups",
        action="store_true",
        help="Also compare the three local group photo fixtures",
    )
    p.add_argument("--points", type=int, choices=(106, 240, 280), default=106)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    report = check(args.reference, args.candidate, args.groups, args.points)
    print(json.dumps(report["totals"]))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
