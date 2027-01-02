"""Replay independent portrait crops against the initial, previous and current builds."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import cv2
import numpy as np

from assets import ASSETS
from benchmark import digest
from compare_106 import planes
from fdsdk import Detector, Mesh, ROOT
from fdsdk.metrics import iou

CASES = {
    "single": (8, 10, 12, 16, 20, 25, 35),
    "pair": (8, 10, 12, 16, 20, 25, 35),
    "entry": (10, 16, 25),
    "dim": (25, 45, 60),
    "tilt": (25, 45, 60),
}


def portraits():
    result = []
    for item in json.loads((ROOT / "tests/data/recall.json").read_text()):
        if item["split"] != "test":
            continue
        filename, _, checksum = ASSETS[item["asset"]]
        path = ROOT / filename
        if not path.exists() or digest(path) != checksum:
            raise ValueError("Run tools/assets.py nasa2004 nasa2025 first")
        image = cv2.imread(str(path))
        for (x, y, w, h), marks in zip(item["boxes"], item["iris480"], strict=True):
            center = x + w / 2, y + h / 2
            mat = cv2.getRotationMatrix2D(center, 0, 240 / w)
            mat[:, 2] += 240 - np.array(center)
            patch = cv2.warpAffine(
                image, mat, (480, 480), borderMode=cv2.BORDER_REPLICATE
            )
            result.append((patch, h / w, np.array(marks)))
    return result


def place(frame, item, cx, cy, side, angle, dim=False):
    image, aspect, iris = item
    size = round(2 * side)
    mat = cv2.getRotationMatrix2D((240, 240), angle, side / 240)
    mat[:, 2] += size / 2 - 240
    patch = cv2.warpAffine(image, mat, (size, size), borderMode=cv2.BORDER_REPLICATE)
    if dim:
        patch = cv2.convertScaleAbs(cv2.GaussianBlur(patch, (0, 0), 0.9), alpha=0.46)
    x, y = round(cx - size / 2), round(cy - size / 2)
    left, top = max(0, x), max(0, y)
    right, bottom = min(x + size, frame.shape[1]), min(y + size, frame.shape[0])
    frame[top:bottom, left:right] = patch[top - y : bottom - y, left - x : right - x]
    # The nominal box follows translation and scale. The eye annotations
    # follow the full warp. Convert pixel indices to SDK center coordinates.
    box = [cx - side / 2, cy - aspect * side / 2, side, side * aspect]
    eyes = iris @ mat[:, :2].T + mat[:, 2] + [x + 0.5, y + 0.5]
    return box, eyes


def scenes(width):
    h = width * 16 // 9
    images = portraits()
    for k, src in enumerate(images):
        for name, percentages in CASES.items():
            for p in percentages:
                for i in range(8):
                    frame = np.full((h, width, 3), 87, np.uint8)
                    x = int((i - 4) * 0.007 * width)
                    y = int(np.sin(i) * 0.011 * width)
                    targets = []
                    if name in ("pair", "entry"):
                        targets.append(
                            place(
                                frame,
                                images[(k + 3) % len(images)],
                                0.31 * width - x,
                                0.305 * h + y,
                                0.33 * width,
                                -6,
                            )
                        )
                    if name != "entry" or 2 <= i < 6:
                        u, v = (0.67, 0.67) if targets else (0.5, 0.495)
                        angle = (-1) ** k * (32 if name == "tilt" else 8)
                        targets.append(
                            place(
                                frame,
                                src,
                                u * width + x,
                                v * h + y,
                                width * p / 100,
                                angle,
                                name == "dim",
                            )
                        )
                    yield name, p, i, planes(frame, "nv12"), targets


def observe(pipe, frame, i, targets):
    detector, mesh = pipe
    if i == 0:
        detector.reset()
    result = detector.detect(frame, i * 33333, "nv12")
    faces = list(result)
    if any(f.source == 2 or f.last_detection_us != i * 33333 for f in faces):
        raise AssertionError("Expected observations from this frame")
    marks = mesh.predict_batch(frame, faces, 106, "nv12") if faces else []
    coords = np.full((2, 106, 2), np.nan, np.float32)
    taken = set()
    for j, (box, _) in enumerate(targets):
        overlap, u = max(
            ((iou(box, f.xywh), u) for u, f in enumerate(faces) if u not in taken),
            default=(0, -1),
        )
        if overlap >= 0.5:
            taken.add(u)
            if marks[u].count == 106 and np.isfinite(marks[u].xy).all():
                coords[j] = marks[u].xy
    return coords, (len(taken), result.count - len(taken), result.times.calls > 1)


def summarize(rows):
    names, indices, n, boxes, eyes, coords, measurements = map(np.array, zip(*rows))
    coords = coords.transpose(1, 0, 2, 3, 4)
    valid = np.isfinite(coords[..., 0, 0])
    common = valid.all(0)
    diag = np.maximum(1, np.linalg.norm(boxes[..., 2:], axis=-1))
    reference = (
        np.linalg.norm(coords - coords[:1], axis=-1) * 100 / diag[None, :, :, None]
    )
    iris = (
        np.linalg.norm(coords[:, :, :, -2:] - eyes, axis=-1)
        * 100
        / diag[None, :, :, None]
    )
    relative = coords - boxes[None, :, :, None, :2]
    motion = (
        np.linalg.norm(np.diff(relative, axis=1), axis=-1)
        * 100
        / diag[None, 1:, :, None]
    )
    stats = {}
    for name in ("all", *CASES):
        pick = names == name if name != "all" else np.ones(len(names), bool)
        use = common & pick[:, None]
        adjacent = use[1:] & use[:-1] & (indices[1:, None] > 0)
        group = dict(
            frames=int(pick.sum()),
            expected=int(n[pick].sum()),
            common=int(use.sum()),
            adjacent=int(adjacent.sum()),
        )
        for j, key in enumerate(("initial", "previous", "current")):
            matched, extra, retry = measurements[pick, j].sum(0)
            shift = reference[j][use].mean(1)
            err = iris[j][use]
            group[key] = dict(
                matched=int(matched),
                complete=int(valid[j, pick].sum()),
                unmatched=int(extra),
                extra_pass_frames=int(retry),
                motion_pct=round(float(motion[j][adjacent].mean()), 5),
                shift_pct=round(float(shift.mean()), 5),
                shift_p95_pct=round(float(np.percentile(shift, 95)), 5),
                iris_pct=round(float(err.mean()), 5),
                iris_p95_pct=round(float(np.percentile(err, 95)), 5),
            )
        stats[name] = group
    return stats


def run(args):
    specs = [
        (args.initial, 320, ROOT / "models/mesh.fd"),
        (args.previous, 96, args.previous_model),
        (args.current, 96, args.current_model),
    ]
    with ExitStack() as stack:
        pipes = []
        for lib, edge, model in specs:
            os.environ["FDSDK_LIB"] = str(lib.resolve())
            detector = stack.enter_context(
                Detector("fast", input_long=edge, hold_frames=0)
            )
            pipes.append(
                (
                    detector,
                    stack.enter_context(Mesh(model, workers=1, detector=detector)),
                )
            )
        rows = []
        for name, _, i, frame, targets in scenes(args.width):
            coords, meta = zip(*(observe(pipe, frame, i, targets) for pipe in pipes))
            boxes, irises = zip(
                *(targets + [([0] * 4, np.zeros((2, 2)))] * (2 - len(targets)))
            )
            rows.append((name, i, len(targets), boxes, irises, coords, meta))
    return dict(
        width=args.width,
        models=[digest(p) for _, _, p in specs],
        library_sha256=[digest(lib) for lib, _, _ in specs],
        results=summarize(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("previous_model", type=Path)
    parser.add_argument(
        "--current-model", type=Path, default=ROOT / "models/mesh-64.fd"
    )
    parser.add_argument(
        "--current", type=Path, default=ROOT / "build-clang/libfdsdk.so"
    )
    parser.add_argument("--width", type=int, choices=[360, 720, 1080], default=720)
    cv2.setNumThreads(1)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))
