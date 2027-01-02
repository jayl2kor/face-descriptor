"""Compress the v0.1.0-android.7 80px network and refit its face and iris heads on CPU."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assets import ROOT, pack_file
from fit_lite import fit_eyes
from fit_stable import calibrate, load_views, photos, restore

SEED_SHA256 = "b5adddf54d0bee1b7fdb389c73d1efe80c319c00888fcc71820a8ee71a126ffe"
RANK = 48
# Residuals in the 6x6 and 3x3 stages. Indices refer to Lite.stages.
REMOVED = {(4, 2), (5, 1)}


class ProgrammedLite(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.net = src
        # Split singular values evenly between the two trainable matrices.
        # The affine offset belongs to the second matrix only.
        w = src.head[:, 1:].numpy().astype("f8")
        u, s, v = np.linalg.svd(w, full_matrices=False)
        print("retained energy", (s[:RANK] ** 2).sum() / (s**2).sum())
        scale = np.sqrt(s[:RANK])
        self.decode = nn.Parameter(torch.tensor((u[:, :RANK] * scale).astype("f4")))
        self.encode = nn.Parameter(
            torch.tensor((v[:RANK] * scale[:, None]).astype("f4"))
        )
        self.offset = nn.Parameter(src.head[:, 0].detach().clone())
        self.mix = 0

    def forward(self, x):
        n = self.net
        u = F.prelu(F.conv2d(F.pad(x, (0, 1, 0, 1)), n.start, n.b, stride=2), n.a)
        for i, stage in enumerate(n.stages):
            for j, block in enumerate(stage):
                if (i, j) == (2, 1):
                    u = F.pad(u, (1,) * 4, mode="replicate")
                if (i, j) == (4, 0):
                    u = F.pad(u, (3,) * 4, mode="replicate")
                if (i, j) in REMOVED:
                    # Anneal to the identity over the first two epochs.
                    if self.mix:
                        u = torch.lerp(u, block(u), self.mix)
                else:
                    u = block(u)
                if (i, j) == (1, 0):
                    eye = u
        u = n.end(u).permute(0, 2, 3, 1).flatten(1)
        z = F.linear(F.linear(u, self.encode), self.decode, self.offset)
        return z.index_select(1, n.indices), eye

    def backbone(self):
        n = self.net
        yield from (n.b, n.start.permute(1, 2, 3, 0), n.a)
        for i, stage in enumerate([*n.stages, n.end]):
            for j, block in enumerate(stage):
                if (i, j) not in REMOVED:
                    yield from block.arrays()

    def store(self, path, eyes, filters, *, compact=False):
        n = self.net
        tensors = list(self.backbone())
        tensors.extend(
            [
                torch.cat((torch.zeros(RANK, 1), self.encode), 1),
                torch.cat((self.offset[:, None], self.decode), 1),
            ]
        )
        data = np.concatenate(
            [v.detach().numpy().ravel() for v in tensors]
            + [eyes.ravel(), filters.ravel()]
        ).astype("<f2")
        expected = 118945 if compact else 158153
        if data.size != expected or not np.isfinite(data).all():
            raise ValueError("Invalid programmed model size or weights")
        pack_file(
            path,
            b"FDSL0306" if compact else b"FDSL0206",
            data.tobytes() + n.indices.numpy().astype("<u2").tobytes(),
        )


def iris_samples(*, n=128, sigma=(0.040, 0.050)):
    """Generate jittered full-resolution grids using only labeled training eyes."""

    rng = np.random.default_rng(6586)
    labels = []
    for g in json.loads((ROOT / "tests/data/recall.json").read_text()):
        if g["split"] == "train":
            labels += g.get("iris256", [None] * len(g["boxes"]))
    xs, ys = np.meshgrid(np.arange(-7, 8), np.arange(-5, 6))
    grid = np.stack((xs, ys), -1).astype("f4") * 0.04
    patches = []
    targets = []
    images = photos()
    for image, marks in zip(images[: len(labels)], labels, strict=True):
        if marks is None:
            continue
        src = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gt = np.array(marks) - 0.5
        gap = np.linalg.norm(gt[1] - gt[0])
        angle = np.arctan2(*(gt[1] - gt[0])[::-1])
        for eye in gt:
            for scale in (0.34, 0.55, 0.8, 1.15, 1.9, 3.4):
                resized = cv2.resize(
                    src,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                )
                center = (eye + 0.5) * scale
                a = rng.normal(angle, 0.105, n)
                ux = np.stack((np.cos(a), np.sin(a)), 1)
                b = np.stack((ux, ux[:, ::-1] * [-1, 1]), 1) * (
                    scale * gap * rng.normal(0.465, 0.053, (n, 1, 1))
                )
                offset = rng.normal(0, sigma, (n, 2))
                coords = (
                    np.einsum("nwhi,nij->nwhj", grid - offset[:, None, None, :], b)
                    + center
                )
                v = resized[
                    coords[..., 1].astype(int), coords[..., 0].astype(int)
                ].astype("f4")
                v = v * rng.uniform(0.38, 1.1, (n, 1, 1)) + rng.normal(
                    0, rng.uniform(0, 6, (n, 1, 1)), v.shape
                )
                patches.extend((v, v[:, :, ::-1]))
                targets.extend((offset, offset * [-1, 1]))
    return np.vstack(patches), np.vstack(targets)


def iris_filters():
    # Same 15x11 dark-detail sampling and contrast normalization as refine_irises.
    patches, delta = iris_samples()
    x = patches.astype("f4").reshape(len(patches), -1)
    x = np.maximum(0, x.mean(1, keepdims=True) - x + 8)
    x -= x.mean(1, keepdims=True)
    x = (x / (np.sqrt((x * x).mean(1, keepdims=True)) + 9)).astype("f8")
    ridge = 0.015 * len(x) * np.eye(x.shape[1])
    return np.linalg.solve(x.T @ x + ridge, x.T @ delta).T


def train(folder, seed_path, output):
    torch.set_num_threads(6)
    torch.manual_seed(503)
    x, y = load_views(folder)
    seed = restore(seed_path, digest=SEED_SHA256)
    model = ProgrammedLite(seed)
    epochs = 16
    base_lr = 0.00023
    opt = torch.optim.AdamW(
        [
            dict(params=seed.parameters()),
            dict(
                params=[model.encode, model.decode, model.offset],
                weight_decay=0,
                lr=base_lr * 0.65,
            ),
        ],
        lr=base_lr,
        weight_decay=0.003,
    )
    for ep in range(epochs):
        start = time.perf_counter()
        stats = []
        for seen, ids in enumerate(torch.randperm(len(x)).split(96)):
            model.mix = max(0, 1 - (ep + seen * 96 / len(x)) / 2)
            im = x[ids].float() / 255
            truth = y[ids]
            pred, _ = model(im)
            sel = truth[:, 0] > 0
            err = pred[sel, 1:] - truth[sel, 1:499]
            pts = err[:, :208]

            def delta(e):
                return F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.7)

            geo = (
                delta(pts)
                + 0.30 * delta(pts[:, 90:122])
                + 0.25 * delta(pts[:, 148:])
                + 0.26 * delta(err[:, 214:])
                + 0.043 * err[:, 208:214].abs().mean()
            )
            score = F.smooth_l1_loss(pred[:, 0], truth[:, 0].clamp(-14, 21), beta=3.0)
            loss = geo + 0.045 * score
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=8.0)
            opt.step()
            stats.append(
                (
                    pts.abs().mean().item(),
                    ((pred[:, 0] > 0) != sel).float().mean().item(),
                    score.item(),
                )
            )
        if ep in (epochs - 7, epochs - 4, epochs - 2):
            for group in opt.param_groups:
                group["lr"] *= 0.42

        print(
            ep + 1, np.mean(stats, 0), round(time.perf_counter() - start, 2), flush=True
        )
    model.mix = 0
    eyes = fit_eyes(model, x, y)
    model.store(output, calibrate(model, eyes), iris_filters())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / ".cache/stable")
    parser.add_argument("--seed", type=Path, default=ROOT / ".cache/mesh-80-stable.fd")
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache/mesh-80-programmed.fd"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    train(args.folder, args.seed, args.output)
