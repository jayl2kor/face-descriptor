"""Compare the same 1/2-person Android inputs against two CPU builds."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import cv2
import numpy as np

from benchmark import digest
from fdsdk import Detector, Mesh, ROOT


def compare(inputs, before, after, workers, model):
    counts = {"frames": 0, "faces": 0, "points": 0}
    with ExitStack() as stack:
        engines = {}
        for edge in (96, 128, 160, 224, 320, 480):
            engines[edge] = []
            for lib in (before, after):
                os.environ["FDSDK_LIB"] = str(lib.resolve())
                det = stack.enter_context(
                    Detector("fast", input_long=edge, hold_frames=0)
                )
                mesh = stack.enter_context(
                    Mesh(ROOT / "models" / model, workers=workers, detector=det)
                )
                engines[edge].append((det, mesh))
        for n, stem in ((1, "input"), (2, "duo")):
            for width in (360, 720, 1080):
                h = width * 16 // 9
                raw = np.fromfile(inputs / f"{stem}-{width}.nv12", np.uint8).reshape(
                    4, -1, width
                )
                for fmt in ("nv12", "rgba"):
                    for pair in engines.values():
                        for det, _ in pair:
                            det.reset()
                    for i, nv in enumerate(raw):
                        frame = (
                            (nv[:h], nv[h:])
                            if fmt == "nv12"
                            else cv2.cvtColor(nv, cv2.COLOR_YUV2RGBA_NV12)
                        )
                        ts = i * 1_000_000 // 30
                        for edge, pair in engines.items():
                            case = width, n, fmt, i, edge, workers, model
                            results = []
                            for d, m in pair:
                                r = d.detect(frame, ts, fmt)
                                assert (
                                    r.count == r.available == n and not r.flags & ~2
                                ), case
                                assert all(
                                    f.last_detection_us == ts and f.source != 2
                                    for f in r
                                ), case
                                marks = m.predict_batch(frame, r, 106, fmt)
                                assert all(p.count == 106 for p in marks), case
                                results.append(
                                    (
                                        [f.as_dict() for f in r],
                                        [p.as_dict() for p in marks],
                                    )
                                )
                            assert results[0] == results[1], case
                            counts["frames"] += 1
                            counts["faces"] += n
                            counts["points"] += n * 106
    return dict(workers=workers, model=model, **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "candidate", "inputs"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(
        json.dumps(
            dict(
                base=digest(args.base),
                candidate=digest(args.candidate),
                equal=[
                    compare(args.inputs, args.base, args.candidate, workers, model)
                    for model in (
                        "mesh-112.fd",
                        "mesh-192-wsp.fd",
                        "mesh-192.fd",
                        "mesh.fd",
                    )
                    for workers in (1, 2)
                ],
            ),
            indent=2,
        )
    )
