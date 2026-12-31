"""CPU-only calibration of the 112px face and iris regressors from the RGB network."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from assets import ASSETS, ROOT, pack_file
from program_106 import program


def samples(source, boxes, for_eyes):
    # Both streams use only the 12 subjects of NASA Group 22. Give the iris
    # teacher more eye detail by increasing the face size in its stream.
    rng = np.random.default_rng(106)
    scale = (1.08, 1.32) if for_eyes else (0.84, 1.1)
    dx, dy = (8, 9) if for_eyes else (9, 10)
    for i in range(6000 if for_eyes else 4092):
        x, y, w, h = boxes[i % len(boxes)]
        cx, cy = (x + w / 2) * 6, (y + h / 2) * 6
        matrix = cv2.getRotationMatrix2D(
            (cx, cy), rng.uniform(-15, 15), rng.uniform(*scale) * 128 / (6 * h)
        )
        matrix[:, 2] -= [
            cx - 128 + rng.uniform(-dx, dx),
            cy - 128 + rng.uniform(-dy, dy),
        ]
        crop = cv2.warpAffine(source, matrix, (256, 256))
        if rng.random() < 0.5:
            crop = cv2.flip(crop, 1)
        if rng.random() < 0.5:
            crop = cv2.GaussianBlur(crop, (5, 5), rng.uniform(0.25, 1.7))
        yield cv2.convertScaleAbs(
            crop, alpha=rng.uniform(0.65, 1.25), beta=rng.uniform(-15, 22)
        )


def collect(exe, ref, student, crops):
    # Bounded input buffer. Each accepted crop gives two face predictions,
    # a 288-value bottleneck and two sets of pooled eye features plus labels.
    with student.with_suffix(".bin").open("w+b") as out:
        with subprocess.Popen(
            [exe, ref, student], stdin=subprocess.PIPE, stdout=out
        ) as process:
            for crop in crops:
                process.stdin.write(crop.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Feature extraction failed")
        out.seek(0)
        rows = np.fromfile(out, dtype="<f4").reshape(-1, 499 * 2 + 288 + 2 * 2050)
    if len(rows) < 1000 or not np.isfinite(rows).all():
        raise ValueError("Invalid calibration features")
    print("Accepted crops", len(rows))
    return rows


def ridge(x, y, strength):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    x -= xm
    y -= ym
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += strength * gram.trace() / len(gram)
    w = np.linalg.solve(gram, x.T @ y)
    return np.vstack([ym - xm @ w, w]).T


def generate(exe, output):
    src, _, checksum = ASSETS["group2"]
    if hashlib.sha256((ROOT / src).read_bytes()).hexdigest() != checksum:
        raise ValueError("Run tools/assets.py group2 first")
    source = cv2.imread(str(ROOT / src))
    boxes = json.loads((ROOT / "tests/data/groups.json").read_text())[2]["boxes"]
    ref = ROOT / "models/mesh-192.fd"
    base = np.frombuffer(program(ref.read_bytes()), dtype="<f2")
    # Keep the luminance filter and face network. Replace the two full
    # eye networks by two trained x,y projections on aligned eye features.
    weights = np.concatenate([base[:160], base[608:175312]])
    head = base[413904 : 413904 + 427 * 289].copy().reshape(427, 289)
    indices = base[-499:].view("<u2")
    eyes = np.zeros((4, 2049), dtype="<f2")

    def save(path):
        if not (np.isfinite(head).all() and np.isfinite(eyes).all()):
            raise ValueError("Non-finite FP16 coefficients")
        pack_file(
            path,
            b"FDNA0106",
            b"".join(a.tobytes() for a in (weights, head, eyes, indices)),
        )

    with TemporaryDirectory() as temp:
        seed = Path(temp) / "seed.fd"
        save(seed)
        rows = collect(exe, ref, seed, samples(source, boxes, False))
        _, first = np.unique(indices, return_index=True)
        delta = rows[:, first] - rows[:, 499 + first]
        correction = ridge(rows[:, 998:1286], delta, 0.3)
        select = (first >= 1) & (first <= 208)
        head[select] = (head[select] + correction[select]).astype("<f2")
        # Retain the learned presence threshold, pose head and the non-public
        # eye window rows. Fit each iris on its final, calibrated eye window.
        save(seed)
        rows = collect(exe, ref, seed, samples(source, boxes, True))
        for i, eye in enumerate(np.split(rows[:, 1286:], 2, axis=1)):
            eyes[2 * i : 2 * i + 2] = ridge(eye[:, :2048], eye[:, 2048:], 10)
        save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extractor", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "models/mesh-112.fd")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    generate(args.extractor.resolve(), args.output)
