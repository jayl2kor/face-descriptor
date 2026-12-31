"""Offline CPU distillation of the 80px face and eye network. No runtime PyTorch dependency."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assets import ROOT, ASSETS, pack_file
from fit_near import ridge


def crops(n, seed):
    src, _, digest = ASSETS["group2"]
    if hashlib.sha256((ROOT / src).read_bytes()).hexdigest() != digest:
        raise ValueError("Run tools/assets.py group2 to prepare the training image")
    image = cv2.imread(str(ROOT / src))
    boxes = json.loads((ROOT / "tests/data/groups.json").read_text())[2]["boxes"]
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(256), np.arange(256)), axis=-1).astype(
        np.float32
    )
    for i in range(n):
        x, y, w, h = boxes[i % len(boxes)]
        cx, cy = (x + w / 2) * 6, (y + h / 2) * 6
        # Include loose, misaligned and empty regions for presence scores.
        shift = 10 if i % 11 else 40
        scale = rng.uniform(0.82, 1.32)
        shape = rng.uniform(0.82, 1.12)
        M = cv2.getRotationMatrix2D(
            (cx, cy), rng.uniform(-19, 19), scale * 128 / (h * 6)
        )
        M[:, 2] += (128 - cx, 128 - cy)
        M[0, :] *= shape
        M[0, 2] += 128 * (1 - shape)
        M[:, 2] += rng.uniform(-shift, shift, 2)
        if i % 19 == 0:
            M[:, 2] += rng.uniform(150, 230, 2)
        im = cv2.warpAffine(image, M, (256, 256))
        if rng.random() < 0.65:
            field = rng.normal(0, rng.uniform(1.5, 5.5), (7, 7, 2)).astype(np.float32)
            mapping = grid + cv2.resize(
                field, (256, 256), interpolation=cv2.INTER_CUBIC
            )
            im = cv2.remap(
                im, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        if rng.random() < 0.5:
            im = cv2.flip(im, 1)
        if rng.random() < 0.2:
            k = rng.integers(60, 90)
            im[:k] = im[k]
        if rng.random() < 0.18:
            k = rng.integers(160, 198)
            im[k:] = im[k]
        if rng.random() < 0.42:
            light = rng.uniform(-44, 44, (3, 3)).astype(np.float32)
            im = np.clip(
                im
                + cv2.resize(light, (256, 256), interpolation=cv2.INTER_CUBIC)[
                    :, :, None
                ],
                0,
                255,
            ).astype(np.uint8)
        if rng.random() < 0.45:
            im = cv2.GaussianBlur(im, (5, 5), rng.uniform(0.25, 1.6))
        if rng.random() < 0.12:
            k = rng.integers(92, 140)
            im[k : k + rng.integers(6, 18), 85:167] = rng.integers(50, 180)
        if i % 151 == 0:
            im[:] = rng.integers(0, 255)
        im = cv2.convertScaleAbs(
            im, alpha=rng.uniform(0.6, 1.35), beta=rng.uniform(-18, 25)
        )
        yield im


def collect(exe, folder):
    # Only group2 is used. Keep the original RGB crop for the teacher and
    # save the central 128x128 luminance plane for the student.
    with (
        (folder / "labels.f32").open("wb") as out,
        (folder / "input.u8").open("wb") as pixels,
    ):
        with subprocess.Popen(
            [exe, ROOT / "models/mesh-192.fd", "--labels"],
            stdin=subprocess.PIPE,
            stdout=out,
        ) as proc:
            for seed in range(1061, 1065):
                for im in crops(12288, seed):
                    proc.stdin.write(im.tobytes())
                    cv2.cvtColor(im[64:192, 64:192], cv2.COLOR_BGR2GRAY).tofile(pixels)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Could not obtain teacher targets")


class Block(nn.Module):
    def __init__(self, read, cin, cout, step=1, project=False):
        super().__init__()
        self.step = step
        self.project = project
        self.delta = cout - cin
        if not project:
            self.bias = nn.Parameter(read(cin))
            self.depth = nn.Parameter(
                read(9 * cin).reshape(1, 3, 3, cin).permute(3, 0, 1, 2).contiguous()
            )
        self.offset = nn.Parameter(read(cout))
        self.w = nn.Parameter(
            read(cin * cout)
            .reshape(-1, cin, 16)
            .transpose(1, 2)
            .reshape(cout, cin, 1, 1)
        )
        self.slope = nn.Parameter(read(cout))

    def forward(self, x):
        u = x
        if not self.project:
            if self.step == 2:
                u = F.pad(x, (0, 1, 0, 1))
                x = F.max_pool2d(x, 2)
                if self.delta:
                    x = F.pad(x, (0, 0, 0, 0, 0, self.delta))
            u = F.conv2d(
                u,
                self.depth,
                self.bias,
                self.step,
                1 if self.step == 1 else 0,
                groups=self.depth.shape[0],
            )
        u = F.conv2d(u, self.w, self.offset)
        return F.prelu(u if self.project else x + u, self.slope)

    def arrays(self):
        if not self.project:
            yield self.bias
            yield self.depth.permute(1, 2, 3, 0)
        yield self.offset
        yield self.w.view(-1, 16, self.w.shape[1]).transpose(1, 2)
        yield self.slope


class Lite(nn.Module):
    """Initialize the smaller graph from the existing half-precision weights."""

    def __init__(self):
        super().__init__()
        # Skip one residual at each of 32, 64 and 128 channels before
        # restoring the source model's final 12x12 feature grid.
        keep = (2, 1, 1, 1, 2, 2)
        src = np.fromfile(ROOT / "models/mesh-112.fd", dtype="<f2", offset=12)
        idx = 0

        def read(n):
            nonlocal idx
            idx += n
            return torch.from_numpy(src[idx - n : idx].astype(np.float32))

        self.b = nn.Parameter(read(16))
        self.start = nn.Parameter(
            read(144).reshape(1, 3, 3, 16).permute(3, 0, 1, 2).contiguous()
        )
        self.a = nn.Parameter(read(16))
        self.stages = nn.ModuleList()
        prev = 16
        for i, c in enumerate((16, 32, 64, 128, 128, 128)):
            blocks = [Block(read, prev, c, 2)] if i else []
            pair = [Block(read, c, c) for _ in range(2)]
            blocks.extend(pair[: keep[i]])
            self.stages.append(nn.Sequential(*blocks))
            prev = c
        self.end = nn.Sequential(
            Block(read, 128, 32, project=True), Block(read, 32, 32)
        )
        assert idx == 174864, idx
        self.register_buffer("head", read(427 * 289).reshape(427, 289))
        self.register_buffer(
            "indices", torch.from_numpy(src[-499:].view("<u2").astype(np.int64))
        )

    def forward(self, x):
        u = F.interpolate(x, size=80, mode="bilinear", align_corners=False)
        u = F.prelu(
            F.conv2d(F.pad(u, (0, 1, 0, 1)), self.start, self.b, stride=2), self.a
        )
        u = self.stages[0](u)
        eye = self.stages[1][0](u)
        u = self.stages[1][1:](eye)
        u = self.stages[2][0](u)
        u = F.pad(u, (1,) * 4, mode="replicate")
        u = self.stages[2][1:](u)
        u = self.stages[3](u)
        u = self.stages[4](F.pad(u, (3,) * 4, mode="replicate"))
        u = self.end(self.stages[5](u))
        u = u.permute(0, 2, 3, 1).flatten(1)
        z = F.linear(u, self.head[:, 1:], self.head[:, 0])
        return z.index_select(1, self.indices), eye

    def arrays(self):
        arrays = [self.b, self.start.permute(1, 2, 3, 0), self.a]
        for stage in [*self.stages, self.end]:
            for block in stage:
                arrays.extend(block.arrays())
        arrays.append(self.head)
        return arrays

    def store(self, path, eyes):
        data = np.concatenate(
            [t.detach().numpy().ravel() for t in self.arrays()] + [eyes.ravel()]
        ).astype("<f2")
        if data.size != 282271 or not np.isfinite(data).all():
            raise ValueError("Unexpected model size or non-finite weights")
        pack_file(
            path,
            b"FDSL0106",
            data.tobytes() + self.indices.numpy().astype("<u2").tobytes(),
        )


def train(x, y):
    batch, epochs = 64, 8
    torch.set_num_threads(6)
    torch.manual_seed(106)
    net = Lite().to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.005)

    # Only the convolutional stages learn. Keep the dense face projection fixed.
    for ep in range(epochs):
        stats = []
        for ids in torch.randperm(len(x)).split(batch):
            opt.zero_grad(set_to_none=True)
            im = x[ids].float() / 255
            truth = y[ids]
            pred, _ = net(im)
            visible = truth[:, 0] > 0
            delta = pred[visible, 1:] - truth[visible, 1:499]
            pts = delta[:, :208]
            landmarks = F.smooth_l1_loss(pts, torch.zeros_like(pts), beta=1.2)
            local = F.smooth_l1_loss(
                delta[:, 214:], torch.zeros_like(delta[:, 214:]), beta=1.2
            )
            orient = delta[:, 208:214].abs().mean()
            logits = pred[:, 0]
            score = F.smooth_l1_loss(logits, truth[:, 0], beta=4.0)
            loss = landmarks + 0.45 * local + 0.08 * orient + 0.06 * score
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
            opt.step()
            stats.append(
                [
                    loss.item(),
                    pts.abs().mean().item(),
                    ((logits >= 0) != visible).float().mean().item(),
                ]
            )
        print("epoch", ep + 1, np.mean(stats, 0), flush=True)
        if ep + 1 in (epochs // 2, epochs * 3 // 4, epochs - 1):
            opt.param_groups[0]["lr"] *= 0.4

    return net


def aligned(eye, points, xy, sign):
    points = points.reshape(-1, 71, 2)
    bank = sign * (points[:, 8] - points[:, 0])
    angle = torch.atan2(bank[:, 1], bank[:, 0])
    s, c = torch.sin(angle), torch.cos(angle)
    basis = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
    local = points @ basis
    lo, hi = local.amin(1), local.amax(1)
    step = 1.5 * (hi - lo) / 64
    center = (hi + lo) / 2
    # Match lite sample_eye at the centres of the 8x8 cells.
    a = torch.arange(8, dtype=torch.float32) * 8 - 28
    grid = torch.stack(torch.meshgrid(a, a, indexing="xy"), -1).reshape(1, -1, 2)
    grid = (grid * step[:, None] + center[:, None]) @ basis.transpose(1, 2)
    grid = (grid - 96) * (2.0 / 128)
    sampled = F.grid_sample(
        eye, grid.view(-1, 8, 8, 2), align_corners=False, padding_mode="border"
    )
    target = ((xy[:, None] @ basis)[:, 0] - center) / step + 32
    return sampled.permute(0, 2, 3, 1).reshape(-1, 2048), target


@torch.no_grad()
def fit_eyes(net, x, y):
    # Quantize the backbone as it will be stored before fitting the two
    # eye regressors on the student's own aligned feature windows.
    for parameter in net.parameters():
        parameter.copy_(parameter.half().float())
    torch.set_num_threads(5)
    streams = [[], []]
    for indices in torch.where(y[:, 0] > 2)[0].split(128):
        truth = y[indices]
        pred, eye = net(x[indices].float() / 255)
        good = pred[:, 0] > 1
        for i in (0, 1):
            start = 215 + i * 142
            pts = pred[good, start : start + 142]
            samples, target = aligned(
                eye[good], pts, truth[good, 499 + i * 2 : 501 + i * 2], -1 if i else 1
            )
            ok = ((target >= 0) & (target <= 64)).all(1)
            streams[i].append(torch.cat([samples[ok], target[ok]], 1))
    eyes = []
    for stream in streams:
        data = torch.cat(stream).numpy()
        print("accepted eye rows", len(data))
        eyes.append(ridge(data[:, :2048], data[:, 2048:], 6))
    return np.vstack(eyes).astype("<f2")


def distill(folder, output):
    x = torch.from_numpy(
        np.fromfile(folder / "input.u8", np.uint8).reshape(49152, 1, 128, 128)
    )
    y = torch.from_numpy(np.fromfile(folder / "labels.f32", "<f4").reshape(49152, 503))
    if not np.isfinite(y.numpy()).all():
        raise ValueError("Non-finite training label")
    net = train(x, y)
    eyes = fit_eyes(net, x, y)
    net.store(output, eyes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extractor", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / ".cache/mesh-80-seed.fd")
    args = p.parse_args()
    cv2.setNumThreads(1)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        collect(args.extractor.resolve(), folder)
        distill(folder, args.output)
