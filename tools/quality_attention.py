"""Compare detections, 106-point coverage and motion on the same annotated frames."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

from benchmark import digest
from compare_106 import planes
from fdsdk import Detector, Mesh, ROOT
from fdsdk.metrics import match
from quality_106 import scenes


def summary(values):
    if not values:
        return None
    return dict(
        mean=round(float(np.mean(values)), 5),
        p95=round(float(np.percentile(values, 95)), 5),
        maximum=round(max(values), 5),
        pairs=len(values),
    )


def evaluate(before, after, edge, model_names, workers):
    stats = {}
    with ExitStack() as stack:
        detectors, models = [], []
        for lib, name in zip((before, after), model_names):
            os.environ["FDSDK_LIB"] = str(lib.resolve())
            d = stack.enter_context(Detector("fast", input_long=edge, max_faces=16))
            detectors.append(d)
            models.append(
                stack.enter_context(
                    Mesh(ROOT / "models" / name, workers=workers, detector=d)
                )
            )
        previous = None
        for name, im, truth in scenes():
            if name != previous:
                for d in detectors:
                    d.reset()
                previous = name
                last = {}
            row = stats.setdefault(
                name,
                dict(
                    frames=0,
                    truth=0,
                    matched=0,
                    found=0,
                    old=0,
                    landmarks=0,
                    lost=0,
                    gained=0,
                    matched_old=0,
                    matched_new=0,
                    matched_lost=0,
                    matched_gained=0,
                    delta_pct=[],
                    iris_pct=[],
                    old_motion_pct=[],
                    new_motion_pct=[],
                ),
            )
            ts = row["frames"] * 1_000_000 // 30
            frame = planes(im, "nv12")
            a, b = (d.detect(frame, ts, "nv12") for d in detectors)
            assert (a.flags, a.available, [f.as_dict() for f in a]) == (
                b.flags,
                b.available,
                [f.as_dict() for f in b],
            )
            obs = [f for f in b if f.source != 2 and f.last_detection_us == ts]
            old, new = (
                model.predict_batch(frame, obs, 106, "nv12") for model in models
            )
            found = match(truth, obs)
            row["frames"] += 1
            row["truth"] += len(truth)
            row["found"] += len(obs)
            row["matched"] += len(found)
            ids = {id(face): k for k, face in found.items()}
            current = {}
            for f, x, y in zip(obs, old, new, strict=True):
                u, v = x.count == 106, y.count == 106
                row["old"] += u
                row["landmarks"] += v
                row["lost"] += u and not v
                row["gained"] += v and not u
                if v:
                    assert np.isfinite(y.xy).all()
                if u and v:
                    distances = np.linalg.norm(x.xy - y.xy, axis=1) * (
                        100 / math.hypot(f.width, f.height)
                    )
                    row["delta_pct"].append(float(distances.mean()))
                    row["iris_pct"].append(float(distances[-2:].mean()))
                if id(f) not in ids:
                    continue
                uid = ids[id(f)]
                row["matched_old"] += u
                row["matched_new"] += v
                row["matched_lost"] += u and not v
                row["matched_gained"] += v and not u
                if not (u and v):
                    continue
                # Compare motion on common pairs only, after compensating known translations.
                box = truth[uid]
                current[uid] = np.stack([x.xy, y.xy]).astype(float) - box[:2]
                if uid in last:
                    change = np.linalg.norm(current[uid] - last[uid], axis=-1).mean(
                        axis=1
                    )
                    for key, value in zip(("old_motion_pct", "new_motion_pct"), change):
                        row[key].append(float(value * 100 / math.hypot(*box[2:])))
            last = current
    for row in stats.values():
        for key in ("delta_pct", "iris_pct", "old_motion_pct", "new_motion_pct"):
            row[key] = summary(row[key])
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--single-wsp",
        action="store_true",
        help="Compare 6505dc1 RGB and WSP models on one thread",
    )
    args = parser.parse_args()
    models = (
        ("mesh-192.fd", "mesh-192-wsp.fd")
        if args.single_wsp
        else ("mesh.fd", "mesh-192.fd")
    )
    workers = 1 if args.single_wsp else 2
    cv2.setNumThreads(1)
    print(
        json.dumps(
            dict(
                models=models,
                workers=workers,
                base=digest(args.base),
                candidate=digest(args.candidate),
                scenes={
                    edge: evaluate(args.base, args.candidate, edge, models, workers)
                    for edge in (224, 320, 480)
                },
            ),
            indent=2,
        )
    )
