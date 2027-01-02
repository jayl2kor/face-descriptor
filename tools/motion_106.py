"""Measure motion-compensated 106-point jitter on independent affine video sequences."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from assets import ASSETS, ROOT
from bench_recall import compare
from benchmark import digest
from compare_106 import planes
from fdsdk import Detector, Mesh
from recall_106 import observe

FRAMES = 64
CASES = ("single", "pair", "large", "entry", "return")


def portraits():
    for item in json.loads((ROOT / "tests/data/compact.json").read_text()):
        if item["split"] != "motion":
            continue
        filename, _, checksum = ASSETS[item["asset"]]
        path = ROOT / filename
        if not path.exists() or digest(path) != checksum:
            raise ValueError(f"Run tools/assets.py {item['asset']} first")
        image = cv2.imread(str(path))
        for box in item["boxes"]:
            yield portrait(image, box)


def portrait(image, box):
    x, y, w, h = box
    center = x + w / 2, y + h / 2
    mat = cv2.getRotationMatrix2D(center, 0, 240 / w)
    mat[:, 2] += 239.5 - np.array(center)
    patch = cv2.warpAffine(image, mat, (480, 480), borderMode=cv2.BORDER_REPLICATE)
    return patch, h / w


def layout(case, i, who):
    # Use continuous motion, including subpixel translation, exposure,
    # rotation and scale change. The second person enters and leaves abruptly.
    t = 2 * np.pi * i / FRAMES
    if case == "return" and (16 <= i < 24 or 44 <= i < 50):
        return
    people = 2 if case == "pair" or (case == "entry" and 12 <= i < 52) else 1
    for j in range(people):
        a = t + j * 1.6 + who * 0.47
        if case in ("entry", "pair"):
            cx, cy = (0.68, 0.713) if j else (0.33, 0.283)
            side = 0.19 if case == "entry" and j else 0.31
        else:
            cx, cy = 0.50, 0.50
            side = 0.59 if case == "large" else 0.37
        yield (
            cx + 0.065 * np.sin(a),
            cy + 0.032 * np.cos(1.5 * a),
            side * (1 + 0.18 * np.cos(1.3 * a)),
            12 * np.sin(1.2 * a),
            0.91 + 0.12 * np.cos(2 * a),
        )


def scene(images, case, k, i, width):
    h = width * 16 // 9
    frame = np.full((h, width, 3), 87, np.uint8)
    if case == "return":
        # A static, textured background stays in the shot when the face leaves.
        samples = np.random.default_rng(664 + k).integers(56, 121, (16, 9), np.uint8)
        frame[:] = cv2.resize(samples, (width, h))[:, :, None]
    targets = []
    for j, (x, y, scale, angle, exposure) in enumerate(layout(case, i, k)):
        patch, ratio = images[(k + 3 * j) % len(images)]
        cx, cy, side = x * width, y * h, scale * width
        mat = cv2.getRotationMatrix2D((239.5, 239.5), angle, side / 240)
        mat[:, 2] += [cx - 240, cy - 240]
        left, right = max(0, int(cx - side)), min(width, int(cx + side))
        top, bottom = max(0, int(cy - side)), min(h, int(cy + side))
        local = mat.copy()
        local[:, 2] -= [left, top]
        pixels = cv2.warpAffine(
            patch, local, (right - left, bottom - top), borderMode=cv2.BORDER_REPLICATE
        )
        frame[top:bottom, left:right] = cv2.convertScaleAbs(pixels, alpha=exposure)
        box = [cx - side / 2, cy - side * ratio / 2, side, side * ratio]
        targets.append((box, cv2.invertAffineTransform(mat)))
    return planes(frame, "nv12"), targets


def aligned(coords, targets):
    # Unwarp SDK pixel centers to the stationary source. For a perfect track
    # these coordinates are constant regardless of zoom and roll.
    for j, (box, inv) in enumerate(targets):
        diag = 240 * np.hypot(1, box[3] / box[2])
        coords[:, j] = ((coords[:, j] - 0.5) @ inv[:, :2].T + inv[:, 2]) * (100 / diag)
    return coords


def summarize(rows):
    frames, expected, points, measurements = map(np.array, zip(*rows))
    ok = np.isfinite(points[..., 0, 0])
    common = ok.all(1)
    pairs = common[1:] & common[:-1] & (frames[1:, None] != 0)
    result = dict(
        frames=len(rows),
        expected=int(expected.sum()),
        common=int(common.sum()),
        adjacent=int(pairs.sum()),
        empty_frames=int((expected == 0).sum()),
    )
    for b, name in enumerate(("previous", "current")):
        errors = np.linalg.norm(np.diff(points[:, b], axis=0)[pairs], axis=-1)
        observed = ok[:, b].sum(1)
        meta = measurements[:, b].sum(0)
        result[name] = dict(
            matched=int(meta[0]),
            complete=int(observed.sum()),
            unmatched=int(meta[1]),
            false_on_empty=int(measurements[expected == 0, b, 1].sum()),
            full_frames=int(
                ((observed == expected) & (measurements[:, b, 1] == 0)).sum()
            ),
            extra_pass_frames=int(meta[2]),
            motion_pct=round(float(errors.mean()), 5),
            motion_p95_pct=round(float(np.percentile(errors, 95)), 5),
            iris_motion_pct=round(float(errors[:, -2:].mean()), 5),
        )
    return result


def run(args):
    images = list(portraits())
    specs = [(args.previous, args.previous_model), (args.current, args.current_model)]
    with ExitStack() as stack:
        pipes = []
        for folder, model in specs:
            os.environ["FDSDK_LIB"] = str((folder / "libfdsdk.so").resolve())
            d = stack.enter_context(Detector("fast", input_long=96, hold_frames=0))
            m = stack.enter_context(Mesh(model, workers=1, detector=d))
            pipes.append((d, m))
        stats = {}
        out = stack.enter_context(args.timings.open("w")) if args.timings else None
        tmp = Path(stack.enter_context(TemporaryDirectory())) / "motion.nv12"
        for case in CASES:
            rows = []
            timed = out is not None and case != "return"
            for k in range(len(images)):
                with tmp.open("wb") as stream:
                    for i in range(FRAMES):
                        frame, targets = scene(images, case, k, i, args.width)
                        if timed:
                            for plane in frame:
                                plane.tofile(stream)
                        pts, meta = zip(
                            *(observe(pipe, frame, i, targets) for pipe in pipes)
                        )
                        rows.append(
                            (i, len(targets), aligned(np.stack(pts), targets), meta)
                        )
                if timed:
                    n = 0 if case == "entry" else 2 if case == "pair" else 1
                    compare(
                        args,
                        out,
                        tmp,
                        args.width,
                        n,
                        "nv12",
                        96,
                        FRAMES,
                        0,
                        k,
                        case=case,
                        subject=k,
                    )
            stats[case] = summarize(rows)
    return dict(
        width=args.width,
        subjects=len(images),
        models=[digest(p) for _, p in specs],
        library_sha256=[digest(f / "libfdsdk.so") for f, _ in specs],
        results=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("previous_model", type=Path)
    p.add_argument("--current", type=Path, default=ROOT / "build-clang")
    p.add_argument("--current-model", type=Path, default=ROOT / "models/mesh-64.fd")
    p.add_argument("--width", type=int, choices=[360, 720, 1080], default=720)
    p.add_argument(
        "--timings", type=Path, help="Also replay the raw clips on one pinned CPU"
    )
    cv2.setNumThreads(1)
    print(json.dumps(run(p.parse_args()), indent=2, allow_nan=False))
