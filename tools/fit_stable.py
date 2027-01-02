"""Create aligned 80px views and fine-tune the existing lite model on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from assets import ROOT, ASSETS
from fdsdk import Mesh, Face

SEED_SHA256 = "c43fef9fd104d462edfb068c4c69f33c065664f3ddeec02d195b83a3b97a5080"


def training_groups(*, extra=False):
    filename = "compact.json" if extra else "recall.json"
    items = json.loads((ROOT / "tests/data" / filename).read_text())
    training = [g for g in items if g["split"] == "train"]
    if not extra:
        groups = json.loads((ROOT / "tests/data/groups.json").read_text())
        training.append(dict(asset="group2", boxes=np.array(groups[2]["boxes"]) * 6))
    for g in training:
        src, _, digest = ASSETS[g["asset"]]
        path = ROOT / src
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Run tools/assets.py {g['asset']} first")
        yield cv2.imread(str(path)), g["boxes"]


def photos(*, extra=False):
    out = []
    for im, boxes in training_groups(extra=extra):
        for x, y, w, h in boxes:
            M = cv2.getRotationMatrix2D((x + w / 2, y + h / 2), 0, 128 / h)
            M[:, 2] += [127.5 - (x + w / 2), 127.5 - (y + h / 2)]
            out.append(
                cv2.warpAffine(im, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
            )
    return out


def make(folder, extractor, part, *, src=None, side=80):
    """Use consistent targets for four jittered views of each labeled scene."""
    n = 2048
    if side not in (64, 80):
        raise ValueError("Expected 64px or 80px crops")
    compact = side == 64
    rng = np.random.default_rng((49381 if compact else 8159) + part)
    if src is None:
        src = photos()
    target = Face(64, 64, 128, 128, 1)
    idx = np.arange(n) % len(src)
    rng.shuffle(idx)
    raw = np.empty((n, 256, 256, 3), np.uint8)
    teacher = np.zeros((n, 106, 2), np.float32)
    grid = np.stack(np.meshgrid(np.arange(256), np.arange(256)), -1).astype("f4")
    with Mesh(ROOT / "models/mesh.fd") as m:
        for i, k in enumerate(idx):
            im = src[k]
            if rng.random() < 0.5:
                im = cv2.flip(im, 1)
            if rng.random() < 0.85:
                delta = rng.normal(0, rng.uniform(0.5, 5), (7, 7, 2)).astype("f4")
                xy = grid + cv2.resize(delta, (256, 256), interpolation=cv2.INTER_CUBIC)
                im = cv2.remap(
                    im, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            M = cv2.getRotationMatrix2D(
                (127.5, 127.5), rng.uniform(-10, 10), rng.uniform(0.92, 1.09)
            )
            M[0, :] *= rng.uniform(0.84, 1.16)
            M[:, 2] += [127.5, 127.5] - M @ np.array([127.5, 127.5, 1])
            if i % 8 == 0:
                M[:, 2] += rng.uniform(-40, 40, 2)
                M[int(i % 3 == 1), 2] += rng.choice([-1, 1]) * rng.uniform(73, 181)
            im = cv2.warpAffine(im, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
            raw[i] = im
            result = m.predict(im, target, 106)
            # The 192px teacher uses the same center in a 32px inset.
            if result.count == 106 and result.presence > 0.8:
                teacher[i] = result.xy - 32
    print(part, "original ready", np.count_nonzero(teacher[:, 0, 0]), flush=True)
    labels_raw = subprocess.run(
        [extractor, ROOT / "models/mesh-192.fd", "--labels"],
        input=raw.reshape(-1).data,
        stdout=subprocess.PIPE,
        check=True,
    )
    rgb = np.frombuffer(labels_raw.stdout, "<f4").reshape(n, 503)
    images, labels = [], []
    for i, (im, t, old) in enumerate(zip(raw, rgb, teacher, strict=True)):
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        # Only keep negatives when both teachers reject the crop.
        if i % 8 == 0 or (t[0] < 0 and old[0, 0] == 0):
            if t[0] > -1 or old[0, 0] != 0:
                continue
            for k in range(4):
                crop = cv2.resize(grey[64:192, 64:192], (side, side))
                if k == 1:
                    crop = cv2.flip(crop, 1)
                if k == 2:
                    crop = cv2.convertScaleAbs(crop, alpha=0.6)
                if k == 3:
                    crop[:] = rng.integers(0, 256)
                images.append(crop)
                labels.append(t)
            continue
        if t[0] < 1 or old[0, 0] == 0:
            continue
        # Preserve the dense eye windows and depth values from the 192px
        # model. Shift each window with the corresponding eight eye points.
        y = t.copy()
        main = y[1:209].reshape(104, 2)
        for eye, lo in enumerate((45, 53)):
            data = y[215 + 142 * eye : 357 + 142 * eye].reshape(71, 2)
            data += 0.8 * (old[lo : lo + 8] - main[lo : lo + 8]).mean(0)
        main[:] = 0.2 * main + 0.8 * old[:104]
        y[-4:] = 0.1 * y[-4:] + 0.9 * old[-2:].ravel()
        for j in range(4):
            tilt = 42 if compact else 38
            angle = (
                rng.normal(0, 8 if compact else 10)
                if j < 3
                else rng.uniform(-tilt, tilt)
            )
            scale = (
                rng.uniform(0.84, 1.24)
                if j == 3
                else rng.uniform(*((0.85, 1.15) if compact else (0.89, 1.14)))
            )
            delta = rng.uniform(-13, 13, 2) if j == 3 else rng.uniform(-8, 8, 2)
            mat = cv2.getRotationMatrix2D((127.5, 127.5), angle, scale * side / 128)
            mat[:, 2] += delta * side / 128 - (256 - side) / 2
            crop = cv2.warpAffine(
                grey, mat, (side, side), borderMode=cv2.BORDER_REPLICATE
            )
            if rng.random() < 0.4:
                crop = cv2.GaussianBlur(
                    crop,
                    (5, 5),
                    rng.uniform(0.24, 0.9) if compact else rng.uniform(0.28, 1.15),
                )
            if rng.random() < 0.18:
                dy = int(rng.integers(1, 14 if compact else 18))
                if j % 2:
                    crop[:dy] = crop[dy]
                else:
                    crop[-dy:] = crop[-dy - 1]
            if rng.random() < 0.4:
                lum = rng.uniform(-33, 33, (3, 3)).astype("f4")
                crop = crop.astype("f4") + cv2.resize(
                    lum, (side, side), interpolation=cv2.INTER_CUBIC
                )
            if rng.random() < 0.5:
                crop = crop + rng.normal(0, rng.uniform(0, 7), crop.shape).astype("f4")
            crop = np.clip(
                crop * rng.uniform(0.34 if j == 3 else 0.59, 1.28)
                + rng.uniform(-12, 24),
                0,
                255,
            ).astype("u1")
            # Transform each target with its image in 192px coordinates.
            v = y.copy()
            for a in [v[1:209], v[215:503]]:
                pts = a.reshape(-1, 2)
                pts[:] = (pts - 96) @ (mat[:, :2] * 128 / side).T + 96 + delta
            v[209:215] *= scale
            images.append(crop)
            labels.append(v)
    np.savez(folder / f"view{part}.npz", x=np.array(images), y=np.array(labels))
    print(part, "complete", len(images), flush=True)


def load_views(folder):
    import torch

    crops, labels = [], []
    for i in range(8):
        with np.load(folder / f"view{i}.npz") as data:
            crops.append(data["x"])
            labels.append(data["y"])
    x = torch.from_numpy(np.concatenate(crops))[:, None]
    y = torch.from_numpy(np.concatenate(labels))
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite teacher targets")
    print("training", x.shape, "positives", int((y[:, 0] > 0).sum()), flush=True)
    return x, y


def restore(path, *, digest=SEED_SHA256):
    import torch
    from fit_lite import Lite

    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Expected mesh-80.fd with SHA-256 {digest}")
    net = Lite()
    data = np.fromfile(path, dtype="<f2", offset=12, count=282271).astype(np.float32)
    offset = 0
    with torch.no_grad():
        for t in net.arrays():
            size = t.numel()
            t.copy_(torch.from_numpy(data[offset : offset + size]).reshape(t.shape))
            offset += size
    return net.to(memory_format=torch.channels_last)


def calibrate(net, eyes):
    """Adjust eye regressors on manually marked centers in the training split."""
    import torch
    from fit_lite import aligned
    from fit_near import ridge

    torch.set_num_threads(4)

    items = json.loads((ROOT / "tests/data/recall.json").read_text())
    labels = []
    for item in items:
        if item["split"] == "train":
            labels += item.get("iris256", [None] * len(item["boxes"]))
    # Geometric transforms use pixel index coordinates. Convert to the
    # SDK's 192px window with pixel centers offset by half a pixel.
    # Extra training images with no iris labels still contribute to the backbone.
    images = photos()
    labels.extend([None] * (len(images) - len(labels)))
    rng = np.random.default_rng(338)
    frames, targets = [], []
    for image, gt in zip(images, labels, strict=True):
        if gt is None:
            continue
        base = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for j in range(320):
            flipped = j % 2
            pts = np.array(gt) - 0.5
            grey = base
            if flipped:
                grey = cv2.flip(grey, 1)
                pts = pts[::-1].copy()
                pts[:, 0] = 255 - pts[:, 0]
            m = cv2.getRotationMatrix2D(
                (127.5, 127.5), rng.uniform(-20, 20), rng.uniform(0.84, 1.12)
            )
            m[:, 2] += rng.uniform(-8, 8, 2)
            targets.append(pts @ m[:, :2].T + m[:, 2] + 0.5 - 32)
            m[:, 2] -= 127.5
            m *= 80 / 128
            m[:, 2] += 39.5
            crop = cv2.warpAffine(grey, m, (80, 80), borderMode=cv2.BORDER_REPLICATE)
            if rng.random() < 0.55:
                crop = cv2.GaussianBlur(crop, (5, 5), rng.uniform(0.3, 1.0))
            crop = (
                crop * rng.uniform(0.4, 1.25)
                + rng.uniform(-10, 22)
                + rng.normal(0, rng.uniform(0, 5), crop.shape)
            )
            frames.append(np.clip(crop, 0, 255).astype("u1"))
    frames = torch.from_numpy(np.array(frames))[:, None]
    targets = torch.from_numpy(np.array(targets, dtype="f4"))
    corrected = eyes.astype("f4")
    with torch.no_grad():
        streams = [[], []]
        for batch, truth in zip(frames.split(128), targets.split(128), strict=True):
            pred, eye = net(batch.float() / 255)
            for i in (0, 1):
                start = 215 + i * 142
                features, target = aligned(
                    eye, pred[:, start : start + 142], truth[:, i], -1 if i else 1
                )
                ok = (pred[:, 0] > 1) & ((target >= 0) & (target <= 64)).all(1)
                streams[i].append(torch.cat([features[ok], target[ok]], 1))
    for i, stream in enumerate(streams):
        samples = torch.cat(stream).numpy()
        x, target = samples[:, :2048], samples[:, 2048:]
        weights = corrected[2 * i : 2 * i + 2]
        residual = target - (x @ weights[:, 1:].T + weights[:, 0])
        print("manual", len(samples), residual.mean(0), residual.std(0))
        # Fit residuals in each eye's own coordinates. The correction folds
        # into the four existing rows with no runtime model changes.
        weights += ridge(x, residual, 16)
    return corrected


def train(folder, seed, output):
    import torch
    from torch.nn import functional as F
    from fit_lite import fit_eyes

    torch.manual_seed(826)
    torch.set_num_threads(6)
    x, y = load_views(folder)
    net = restore(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00026, weight_decay=0.005)
    for ep in range(12):
        stats = []
        for ids in torch.randperm(len(x)).split(64):
            im = x[ids].float() / 255
            truth = y[ids]
            pred, _ = net(im)
            sel = truth[:, 0] > 0
            if not sel.any():
                continue
            err = pred[sel, 1:] - truth[sel, 1:499]
            pts = err[:, :208]

            def delta(e):
                return F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.85)

            geo = (
                delta(pts)
                + 0.22 * delta(pts[:, 90:122])
                + 0.18 * delta(pts[:, 148:])
                + 0.26 * delta(err[:, 214:])
                + 0.045 * err[:, 208:214].abs().mean()
            )
            score = F.smooth_l1_loss(pred[:, 0], truth[:, 0].clamp(-14, 21), beta=3.0)
            loss = geo + 0.045 * score
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=8.0)
            opt.step()
            stats.append(
                (
                    pts.abs().mean().item(),
                    ((pred[:, 0] > 0) != sel).float().mean().item(),
                    score.item(),
                )
            )
        if ep in (5, 8, 10):
            opt.param_groups[0]["lr"] *= 0.42
        print(ep + 1, np.mean(stats, 0), flush=True)
    eyes = fit_eyes(net, x, y)
    net.store(output, calibrate(net, eyes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / ".cache/stable")
    parser.add_argument(
        "--extractor", type=Path, default=ROOT / "build-clang/fd_near_features"
    )
    parser.add_argument(
        "--part",
        type=int,
        choices=range(8),
        help="Generate one of eight training shards instead of fitting",
    )
    parser.add_argument("--seed", type=Path, default=ROOT / ".cache/mesh-80-seed.fd")
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache/mesh-80-stable.fd"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.part is not None:
        args.folder.mkdir(parents=True, exist_ok=True)
        make(args.folder, args.extractor, args.part)
    else:
        train(args.folder, args.seed, args.output)
