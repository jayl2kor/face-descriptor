"""Transfer the released 80px network to the 64px architecture on CPU.

Set FDSDK_LIB to the android.8 host build when reproducing the release.
The calibration crops depend on its detection and fallback decisions.
"""

import argparse
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assets import ROOT
from fit_lite import Lite, fit_eyes
from fit_stable import calibrate, load_views, make, photos
from program_lite import ProgrammedLite, REMOVED, RANK, iris_samples

SEED_SHA256 = "a740d06ae85a70aa5e154125b029e4b46561e83173bfc69a29e691c7878b094b"
SIDE = 64
CHANNELS = 96
ANNEAL = 3
EPOCHS = 28


@torch.no_grad()
def restore(seed):
    """Read the packed backbone and both low-rank factors."""
    if hashlib.sha256(seed.read_bytes()).hexdigest() != SEED_SHA256:
        raise ValueError(f"Expected .8 mesh-80.fd with SHA-256 {SEED_SHA256}")
    model = ProgrammedLite(Lite())
    raw = np.fromfile(seed, dtype="<f2", offset=12).astype("f4")
    pos = 0
    for tensor in model.backbone():
        tensor.copy_(
            torch.from_numpy(raw[pos : pos + tensor.numel()]).reshape(tensor.shape)
        )
        pos += tensor.numel()
    model.encode.copy_(
        torch.from_numpy(raw[pos : pos + RANK * 289].reshape(RANK, 289)[:, 1:])
    )
    pos += RANK * 289
    head = torch.from_numpy(raw[pos : pos + 427 * (RANK + 1)].reshape(427, RANK + 1))
    model.offset.copy_(head[:, 0])
    model.decode.copy_(head[:, 1:])
    pos += 427 * (RANK + 1) + 4 * 2049
    assert pos + 330 + 499 == raw.size
    return model.to(memory_format=torch.channels_last)


class Compact(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.model = teacher
        self.mask = None

    def forward(self, x, *, original=False):
        if not original and x.shape[-1] != SIDE:
            x = F.interpolate(x, size=SIDE, mode="bilinear", align_corners=False)
        n = self.model.net
        u = F.prelu(F.conv2d(F.pad(x, (0, 1, 0, 1)), n.start, n.b, stride=2), n.a)
        for i, stage in enumerate(n.stages):
            for j, block in enumerate(stage):
                if (i, j) in REMOVED:
                    continue
                # Score channels on the original 80px grid. At 64px keep
                # the 8x8 and 4x4 maps intact until the final extension.
                if (i, j) == (2, 1) and original:
                    u = F.pad(u, (1,) * 4, mode="replicate")
                if (i, j) == (4, 0):
                    border = (12 - u.shape[-1]) // 2
                    u = F.pad(u, (border,) * 4, mode="replicate")
                u = block(u)
                if i >= 3 and self.mask is not None:
                    u = u * self.mask
                if (i, j) == (1, 0):
                    eye = u
        u = n.end(u).permute(0, 2, 3, 1).flatten(1)
        z = F.linear(
            F.linear(u, self.model.encode), self.model.decode, self.model.offset
        )
        return z.index_select(1, n.indices), eye

    def select(self, x, y):
        """Estimate channel importance with one shared differentiable mask."""
        self.mask = torch.ones((1, 128, 1, 1), requires_grad=True)
        grads = []
        for ids in torch.arange(1536).split(24):
            pred, _ = self(x[ids].float() / 255, original=True)
            target = y[ids, :209]
            good = target[:, 0] > 0
            delta = pred[good, 1:209] - target[good, 1:]
            loss = F.smooth_l1_loss(delta, torch.zeros_like(delta))
            grads.append(torch.autograd.grad(loss, self.mask)[0].detach().flatten())
        importance = torch.stack(grads).square().mean(0)
        self.mask = None
        # The first 64 positions carry the identity path from the preceding
        # block. All later residual branches must retain the same channel order.
        chosen = torch.topk(importance[64:], CHANNELS - 64).indices.sort().values + 64
        self.indices = torch.cat([torch.arange(64), chosen])
        self.prune = torch.ones((1, 128, 1, 1))
        self.prune[:, self.indices] = 0
        print(
            "selected",
            chosen.tolist(),
            float(importance[self.indices].sum() / importance.sum()),
        )

    def compact(self):
        def take(v, dim=0):
            return nn.Parameter(
                torch.index_select(v.detach(), dim, self.indices).contiguous()
            )

        n = self.model.net
        for i, stage in enumerate([*n.stages, n.end]):
            if i < 3:
                continue
            for j, b in enumerate(stage):
                if (i, j) in REMOVED:
                    continue
                if b.w.shape[1] == 128:
                    if not b.project:
                        b.bias = take(b.bias)
                        b.depth = take(b.depth)
                    b.w = take(b.w, 1)
                if b.w.shape[0] == 128:
                    b.offset = take(b.offset)
                    b.slope = take(b.slope)
                    b.w = take(b.w)
                b.delta = b.w.shape[0] - b.w.shape[1]
        self.mask = None
        self.to(memory_format=torch.channels_last)


@torch.no_grad()
def blend(model, x, y):
    """Use the released regressor for 20% of each confident positive target."""

    def predict(batch):
        crop = batch.float() / 255
        if batch.shape[-1] != 80:
            crop = F.interpolate(crop, size=80, mode="bilinear", align_corners=False)
        return model(crop)[0]

    ref = torch.cat([predict(z) for z in x.split(128)])
    good = (y[:, 0] > 0) & (ref[:, 0] > 1)
    y[good, 1:499] = torch.lerp(y[good, 1:499], ref[good, 1:], 0.20)


def loss_106(pred, truth):
    good = truth[:, 0] > 0
    err = pred[good, 1:] - truth[good, 1:499]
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
    return geo + 0.045 * score


def iris_mlp():
    """Fit one residual network shared by both eyes on marked training crops."""
    torch.set_num_threads(1)
    torch.manual_seed(627)
    patches, offset = iris_samples(n=96, sigma=(0.053, 0.055))
    x = torch.from_numpy(patches.reshape(-1, 165).astype("f4"))
    x = x - x.mean(1, keepdims=True)
    x = x / ((x**2).mean(1, keepdims=True).sqrt() + 9)
    target = torch.from_numpy(offset.astype("f4")) * 25
    head = nn.Sequential(nn.Linear(165, 12), nn.ReLU(), nn.Linear(12, 2))
    opt = torch.optim.AdamW(head.parameters(), lr=0.006, weight_decay=0.005)
    for ep in range(20):
        if ep == 12:
            opt.param_groups[0]["lr"] = 0.002
        for ids in torch.randperm(len(x)).split(512):
            loss = F.smooth_l1_loss(head(x[ids]), target[ids], beta=0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    # Input-major storage lets the runtime accumulate all 12 features together.
    return np.concatenate(
        [
            v.detach().numpy().ravel()
            for layer in (head[0], head[2])
            for v in (layer.weight.T, layer.bias)
        ]
    )


def calibration_views():
    """Reproject 256px teacher coordinates into detector-centered training crops."""
    from fdsdk import Detector, Face, Mesh
    from fdsdk.metrics import iou

    rng = np.random.default_rng(9185)
    face = Face(64, 64, 128, 128, 1)
    grid = np.stack(np.meshgrid(np.arange(256), np.arange(256)), -1).astype("f4")
    origin = np.array([127.5, 127.5])
    with (
        Mesh(ROOT / "models/mesh.fd") as teacher,
        Detector("fast", input_long=96, hold_frames=0) as detector,
        Detector("fast", input_long=320, hold_frames=0) as precise,
    ):
        for photo in photos() + photos(extra=True):
            for i in range(96):
                image = cv2.flip(photo, 1) if i % 2 else photo
                if i % 4 >= 2:
                    flow = rng.normal(0, rng.uniform(0.5, 5.2), (7, 7, 2)).astype("f4")
                    warp = grid + cv2.resize(
                        flow, (256, 256), interpolation=cv2.INTER_CUBIC
                    )
                    image = cv2.remap(
                        image,
                        warp,
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                ref = teacher.predict(image, face, 106)
                if ref.count != 106 or ref.presence < 0.95:
                    continue
                size = rng.uniform(70, 280) if i % 7 else rng.uniform(28, 87)
                center = np.array([144, 256]) + rng.uniform([-23, -90], [23, 90])
                tilt = 13 if i % 5 else 35
                mat = cv2.getRotationMatrix2D(
                    tuple(origin), rng.uniform(-tilt, tilt), size / 128
                )
                mat[0, :2] *= rng.uniform(0.94, 1.06)
                mat[:, 2] = center - 0.5 - mat[:, :2] @ origin
                frame = cv2.warpAffine(image, mat, (288, 512), borderValue=(93, 93, 93))
                if i % 9 == 2:
                    frame = cv2.GaussianBlur(frame, (5, 5), 1.1)
                frame = cv2.convertScaleAbs(
                    frame,
                    alpha=rng.uniform(0.50 if i % 6 == 3 else 0.73, 1.18),
                    beta=rng.uniform(-9, 12),
                )
                expected = [*(center - size / 2), size, size]
                det = precise if i % 8 == 7 else detector
                f = max(
                    det.detect(frame), key=lambda f: iou(expected, f.xywh), default=None
                )
                if f is None or iou(expected, f.xywh) < 0.37:
                    continue
                # Use the same roll, 0.88 crop multiplier and pixel centers as the SDK.
                angle = np.arctan2(f.points[3] - f.points[1], f.points[2] - f.points[0])
                c, s = np.cos(angle), np.sin(angle)
                basis = np.array([[c, -s], [s, c]])
                scale = 0.88 * max(f.width, f.height) / 128
                ctr = np.array([f.x + f.width / 2, f.y + f.height / 2])
                target = (ref.xy[:104] - 0.5) @ mat[:, :2].T + mat[:, 2] + 0.5
                truth = (target - ctr) @ basis / scale + 96.0
                crop = np.empty((2, 3))
                crop[:, :2] = basis * scale * (128 / SIDE)
                crop[:, 2] = ctr - 0.5 - crop[:, :2] @ np.full(2, (SIDE - 1) / 2)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                patch = cv2.warpAffine(
                    gray,
                    crop,
                    (SIDE, SIDE),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                yield patch, truth


@torch.no_grad()
def calibrate_geometry(net):
    """Fold average crop bias into the 104 XY offsets, preserving both eye heads."""
    for parameter in net.parameters():
        parameter.copy_(parameter.half().float())
    images, labels = zip(*calibration_views())
    x = torch.from_numpy(np.stack(images))[:, None]
    pred = torch.cat([net(batch.float() / 255)[0] for batch in x.split(128)]).numpy()
    residual = np.stack(labels) - pred[:, 1:209].reshape(-1, 104, 2)
    good = (pred[:, 0] > 2) & (np.linalg.norm(residual, axis=2).mean(1) < 6.0)
    if not good.any():
        raise ValueError("No usable detector crops")
    delta = residual[good].mean(0)
    delta[45:61] = 0
    offsets = net.model.offset[1:209]
    offsets.copy_(offsets.double() + torch.from_numpy(delta.ravel()))
    print("calibration crops", len(images), int(good.sum()), flush=True)


def train(args):
    torch.set_num_threads(6)
    torch.manual_seed(639)
    x, y = load_views(args.folder)
    src = restore(args.seed)
    net = Compact(src)
    net.select(x, y)
    blend(src, x, y)
    x = torch.cat(
        [
            F.interpolate(z.float(), size=SIDE, mode="bilinear", align_corners=False)
            .round()
            .byte()
            for z in x.split(512)
        ]
    )
    extra, extra_y = load_views(args.extra)
    blend(src, extra, extra_y)
    x = torch.cat((x, extra))
    y = torch.cat((y, extra_y))
    base_lr = 40 * 1e-5

    def optimizer():
        return torch.optim.AdamW(
            [
                dict(params=src.net.parameters()),
                dict(
                    params=[src.encode, src.decode, src.offset],
                    weight_decay=0,
                    lr=base_lr * 0.5,
                ),
            ],
            lr=base_lr,
            weight_decay=0.003,
        )

    opt = optimizer()
    for ep in range(EPOCHS):
        if ep == ANNEAL:
            net.compact()
            opt = optimizer()
        start = time.perf_counter()
        stats = []
        for seen, ids in enumerate(torch.randperm(len(x)).split(128)):
            p = ep + seen * 128 / len(x)
            if ep < ANNEAL:
                net.mask = 1 - net.prune * min(1, p / ANNEAL)
            if p > ANNEAL:
                k = (p - ANNEAL) / (EPOCHS - ANNEAL)
                lr = base_lr * (0.04 + 0.96 * (0.5 + 0.5 * math.cos(k * math.pi)))
                for i, g in enumerate(opt.param_groups):
                    g["lr"] = lr * (0.5 if i else 1)
            pred, _ = net(x[ids].float() / 255)
            loss = loss_106(pred, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=8.0)
            opt.step()
            stats.append(loss.item())
        print(ep + 1, np.mean(stats), round(time.perf_counter() - start, 2), flush=True)
    eyes = fit_eyes(net, x[::2], y[::2])
    eyes = calibrate(net, eyes)
    calibrate_geometry(net)
    src.store(args.output, eyes, iris_mlp(), compact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        default=ROOT / ".cache/stable",
        help="Eight 80px shards from fit_stable.py",
    )
    parser.add_argument("--extra", type=Path, default=ROOT / ".cache/compact64")
    parser.add_argument(
        "--extractor", type=Path, default=ROOT / "build-clang/fd_near_features"
    )
    parser.add_argument(
        "--part",
        type=int,
        choices=range(8),
        help="Generate one extra 64px shard instead of training",
    )
    parser.add_argument("--seed", type=Path, default=ROOT / "models/mesh-80.fd")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/mesh-64.fd")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.part is not None:
        args.extra.mkdir(parents=True, exist_ok=True)
        make(args.extra, args.extractor, args.part, src=photos(extra=True), side=SIDE)
    else:
        train(args)
