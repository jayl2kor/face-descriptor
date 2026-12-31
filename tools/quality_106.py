"""Reference parity, controlled motion, and sensitivity to smaller mesh candidates."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from assets import pack_file
from benchmark import digest
from compare_106 import planes
from fdsdk import Detector, Mesh, ROOT
from fdsdk.metrics import match, scores
from two_core import scene
from validate import group_clip


def experiments(model, folder):
    # Trial models never replace the production model. Dequantize 16-weight
    # symmetric groups back to the original storage type for an accuracy probe.
    data = np.fromfile(model, dtype="<f2", offset=12)
    assert len(data) == 754951
    limit = len(data) - 567 * 513
    quantized = data.copy()
    groups = data[:limit].reshape(-1, 16).astype(np.float32)
    scale = np.max(np.abs(groups), axis=1, keepdims=True) / 127
    scale[scale == 0] = 1
    quantized[:limit] = (np.rint(groups / scale) * scale).ravel()
    # Replace repeated residual blocks with identity maps. This evaluates the
    # effect of pruning without attributing a speed measurement to the emulation.
    short = data.copy()
    ptr = 29 * 16
    prev = 16
    full = shortened = 128**2 * 27 * 16
    for side in (128, 64, 32, 16, 8, 4, 2):
        out = min(2048 // side, 128)
        mid = out // 2
        for j in range(4 if side == 128 else 5):
            down = side != 128 and j == 0
            inputs = 4 * prev if down else out
            cost = side * side * mid * (inputs + 9 + out)
            full += cost
            end = ptr + (inputs + 2) * mid + 10 * mid + (mid + 2) * out
            if j == 0:
                shortened += cost
            else:
                short[ptr:end] = 0
                short[end - out : end] = 1
            ptr = end
            prev = out
    assert ptr == limit
    for label, values in (("int8_probe", quantized), ("pruned_probe", short)):
        pack_file(folder / f"{label}.fd", b"FDM20002", values.tobytes())
    head = (1 + 106 * 2 + 6) * 512
    return dict(
        full_106_mac=full + head,
        pruned_106_mac=shortened + head,
        head_106_mac=head,
        full_280_mac=full + 567 * 512,
        exact_zero_feature_weights=int((data[:limit] == 0).sum()),
        feature_weights=limit,
    )


def scenes():
    for label, n in (
        ("regular", 10),
        ("small", 10),
        ("mixed", 10),
        ("large", 1),
        ("dark", 10),
        ("occluded", 10),
        ("roll", 10),
    ):
        for dx in (-12, 0, 12, 0):
            im, boxes = scene(
                3840,
                2160,
                n,
                label if label in ("regular", "small", "mixed", "large") else "regular",
                dx,
            )
            if label == "dark":
                im = (im.astype(np.uint16) * 2 // 5).astype(np.uint8)
            if label == "occluded":
                for x, y, w, h in boxes:
                    im[round(y + 0.68 * h) : round(y + h), round(x) : round(x + w)] = 70
            if label == "roll":
                for x, y, w, h in boxes:
                    cx, cy = round(x + w / 2), round(y + h / 2)
                    patch = im[cy - 300 : cy + 300, cx - 300 : cx + 300]
                    patch[:] = cv2.warpAffine(
                        patch,
                        cv2.getRotationMatrix2D((300, 300), 20, 1),
                        (600, 600),
                        borderMode=cv2.BORDER_REPLICATE,
                    )
            yield label, im, dict(enumerate(boxes))
    for _, _, _, im, gt in group_clip():
        yield "group", im, {f["id"]: f["box"] for f in gt}


def evaluate(before, after, edge, folder):
    with ExitStack() as stack:
        models = {}
        detectors = []
        for label, lib in (("before", before), ("after", after)):
            os.environ["FDSDK_LIB"] = str(lib.resolve())
            detectors.append(
                stack.enter_context(Detector("fast", input_long=edge, max_faces=16))
            )
            models[label] = stack.enter_context(
                Mesh() if label == "before" else Mesh(workers=2, detector=detectors[-1])
            )
        # Use a serial mesh for each experimental model. Only the production
        # candidate owns an extra inference thread.
        for label in ("int8_probe", "pruned_probe"):
            models[label] = stack.enter_context(Mesh(folder / f"{label}.fd"))
        stats = {}
        prev = None
        for name, im, truth in scenes():
            if name != prev:
                for d in detectors:
                    d.reset()
                last, streak = {}, {}
                prev = name
            m = stats.setdefault(
                name,
                dict(
                    frames=0,
                    gt=0,
                    observed=0,
                    tp=0,
                    complete=0,
                    marks=0,
                    max_missing_frames=0,
                    id_changes=0,
                    jitter=[],
                    face_106={k: 0 for k in models},
                    changed_presence={k: 0 for k in models},
                    nme_vs_before={k: [] for k in models},
                ),
            )
            frame = planes(im, "nv12")
            ts = m["frames"] * 1000000 // 30
            r0, r1 = [d.detect(frame, ts, "nv12") for d in detectors]
            assert (r0.flags, r0.available, [f.as_dict() for f in r0]) == (
                r1.flags,
                r1.available,
                [f.as_dict() for f in r1],
            )
            obs = [f for f in r1 if f.source != 2 and f.last_detection_us == ts]
            marks = {
                k: model.predict_batch(frame, obs, 106, "nv12")
                for k, model in models.items()
            }
            assert all(
                a.as_dict() == b.as_dict()
                and a.count == b.count
                and a.pose_valid == b.pose_valid
                for a, b in zip(marks["before"], marks["after"])
            )
            found = match(truth, obs)
            m["frames"] += 1
            m["gt"] += len(truth)
            m["observed"] += len(obs)
            m["tp"] += len(found)
            m["complete"] += int(
                len(found) == len(truth) and all(p.count == 106 for p in marks["after"])
            )
            for k, values in marks.items():
                for f, a, b in zip(obs, marks["before"], values):
                    m["face_106"][k] += int(b.count == 106)
                    m["changed_presence"][k] += int(a.count != b.count)
                    if a.count == b.count == 106:
                        delta = np.linalg.norm(a.xy - b.xy, axis=1).mean()
                        m["nme_vs_before"][k].append(
                            float(delta / math.hypot(f.width, f.height))
                        )
            for uid, box in truth.items():
                if uid not in found:
                    streak[uid] = streak.get(uid, 0) + 1
                    m["max_missing_frames"] = max(m["max_missing_frames"], streak[uid])
                    continue
                streak[uid] = 0
                f = found[uid]
                points = marks["after"][obs.index(f)]
                prev_entry = last.get(uid)
                if prev_entry:
                    m["id_changes"] += int(prev_entry[0] != f.id)
                xy = points.xy - np.array(box[:2]) if points.count else None
                if (
                    xy is not None
                    and prev_entry
                    and prev_entry[1] == m["frames"] - 1
                    and prev_entry[2] is not None
                ):
                    delta = np.linalg.norm(xy - prev_entry[2], axis=1).mean()
                    m["jitter"].append(float(delta / math.hypot(*box[2:])))
                last[uid] = (f.id, m["frames"], xy)
                m["marks"] += int(points.count == 106)
        for m in stats.values():
            m.update(scores(m["tp"], m["gt"], m["observed"], m["frames"]))
            values = m.pop("jitter")
            m["jitter_pairs"] = len(values)
            m["jitter_p95"] = float(np.percentile(values, 95)) if values else None
            for key, values in m["nme_vs_before"].items():
                m["nme_vs_before"][key] = {
                    "pairs": len(values),
                    "mean": float(np.mean(values)) if values else None,
                    "max": max(values, default=None),
                }
        return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("before", type=Path)
    p.add_argument("--candidate", type=Path, default=ROOT / "build/libfdsdk.so")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        report = dict(
            reference=digest(args.before),
            candidate=digest(args.candidate),
            mac=experiments(ROOT / "models/mesh.fd", folder),
            scenes={
                edge: evaluate(args.before, args.candidate, edge, folder)
                for edge in (320, 480)
            },
        )
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
