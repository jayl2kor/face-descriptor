"""Check for cumulative drift on cyclic, translated NV12 footage at 30 fps."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from fdsdk import ROOT, Detector, Mesh
from fdsdk.metrics import iou


def replay(inputs, model, people, frames):
    stem = "input" if people == 1 else "duo"
    raw = np.fromfile(inputs / f"{stem}-720.nv12", np.uint8).reshape(4, 1920, 720)
    cycle = [(im[:1280], im[1280:]) for im in raw]
    reference = []
    min_iou, max_shift, max_point = 1.0, 0.0, 0.0
    ids, changes, rechecks = [], 0, 0
    with (
        Detector("fast", input_long=96, hold_frames=0) as detector,
        Mesh(model, workers=1, detector=detector) as mesh,
    ):
        for i in range(frames):
            slot = i % len(cycle)
            frame = cycle[slot]
            result = detector.detect(frame, i * 33333, "nv12")
            faces = sorted(result, key=lambda f: f.y)
            points = mesh.predict_batch(frame, faces, 106, "nv12")
            if len(faces) != people or any(p.count != 106 for p in points):
                raise ValueError(f"Incomplete 106-point result at frame {i}")
            rechecks += result.times.calls > 1
            current = [f.id for f in faces]
            changes += int(i > 0 and current != ids)
            ids = current
            if i < len(cycle):
                reference.append([(f.xywh, p.xy.copy()) for f, p in zip(faces, points)])
            for (box, xy), f, p in zip(reference[slot], faces, points, strict=True):
                shift = np.linalg.norm(p.xy - xy, axis=1)
                if not np.all(np.isfinite(shift)):
                    raise ValueError(f"Nonfinite coordinates at frame {i}")
                max_shift = max(max_shift, float(shift.mean()))
                max_point = max(max_point, float(shift.max()))
                min_iou = min(min_iou, float(iou(box, f.xywh)))
    return dict(
        people=people,
        complete_frames=frames,
        id_change_frames=changes,
        extra_pass_frames=rechecks,
        min_box_iou=round(min_iou, 8),
        max_mean_shift_px=round(max_shift, 6),
        max_point_shift_px=round(max_point, 6),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "previous", type=Path, help="Directory with the previous libfdsdk.so"
    )
    parser.add_argument("previous_model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--current", type=Path, default=ROOT / "build-clang")
    parser.add_argument(
        "--current-model", type=Path, default=ROOT / "models/mesh-64.fd"
    )
    parser.add_argument("--frames", type=int, default=9000)
    args = parser.parse_args()
    if args.frames < 8:
        parser.error("At least two cycles are required")
    results = {}
    for label in ("previous", "current"):
        os.environ["FDSDK_LIB"] = str((getattr(args, label) / "libfdsdk.so").resolve())
        results[label] = [
            replay(args.inputs, getattr(args, label + "_model"), n, args.frames)
            for n in (1, 2)
        ]
    print(json.dumps(results, indent=2))
