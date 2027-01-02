"""Fit a grayscale, single-level detector to current images. CPU only."""

import argparse
import copy
from hashlib import sha256
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assets import ROOT


def targets(boxes, w, h):
    """Encode each active cell relative to its stride-eight grid position."""
    g = torch.stack(
        torch.meshgrid(torch.arange(w // 8), torch.arange(h // 8), indexing="xy"),
        dim=-1,
    ).reshape(1, 1, -1, 2)
    out = []
    for boxes in boxes.split(1024):
        boxes = boxes[:, :, None, :] / 8
        xy = boxes[:, :, :, :2] - g
        size = boxes[:, :, :, 2:4].clamp(min=0.25)
        radius = (0.56 + 0.105 * size).clamp(max=1.06)
        dist = ((xy - 0.47) / radius).abs().amax(-1)
        dist[boxes[:, :, 0, 2] == 0] = 10.0
        near, idx = torch.min(dist, dim=1)
        data = boxes[:, :, 0][torch.arange(len(boxes))[:, None], idx]
        cell = g[0]
        obj = (near < 1.0).float()
        quality = (1.13 - near * 0.34).clamp(max=0.98) * obj
        xy = data[:, :, :2] - cell
        scale = data[:, :, 2:4].clamp(min=0.25).log()
        pts = data[:, :, 4:] - cell.repeat(1, 1, 5)
        out.append(
            torch.cat([obj[..., None], quality[..., None], xy, scale, pts], dim=-1)
        )
    return torch.cat(out)


def load(folder, parts):
    images = []
    t = []
    for k in range(parts):
        d = np.load(folder / f"scan-{k}.npz")
        x = torch.from_numpy(d["x"])
        images.append(x.flatten(1))
        t.append(targets(torch.from_numpy(d["y"]), x.shape[2], x.shape[1]))
    return [(torch.cat(images[i::2]), torch.cat(t[i::2])) for i in range(2)]


def bnpack(conv, bn):
    """Fold batch normalization into the preceding convolution for inference."""
    r = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = bn.bias - r * bn.running_mean
    if conv.bias is not None:
        b = b + r * conv.bias
    return [b, conv.weight * r[:, None, None, None]]


def point(w):
    return w.view(-1, 16, w.shape[1]).transpose(1, 2)


class Unit(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.p = nn.Conv2d(i, o, 1, bias=False)
        self.bn = nn.BatchNorm2d(o)
        self.dw = nn.Conv2d(o, o, 3, padding=1, groups=o, bias=False)
        self.final = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.final(self.dw(self.bn(self.p(x)))))

    def pack(self):
        p, w = bnpack(self.p, self.bn)
        b, k = bnpack(self.dw, self.final)
        return [p, point(w), b, k.permute(1, 2, 3, 0)]


class Scan(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(1, 16, 3, 2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.units = nn.ModuleList(
            [Unit(16, 16), Unit(16, 16), Unit(16, 32), Unit(32, 32)]
            + [Unit(32, 32) for _ in range(4)]
        )
        self.head = nn.Conv2d(32, 16, 1)
        self.register_buffer("sigma", torch.tensor([2.2, 1.8] + [0.5] * 14))
        self.register_buffer(
            "mean",
            torch.tensor(
                [
                    -3.0,
                    -2.6,
                    0.47,
                    0.47,
                    0.55,
                    0.87,
                    -0.05,
                    0.21,
                    0.95,
                    0.21,
                    0.45,
                    0.61,
                    0.07,
                    1.0,
                    0.88,
                    1.0,
                ]
            ),
        )
        # Project the initial color filters onto equal R,G,B luminance.
        source = ROOT / "models/yunet.fd"
        if (
            sha256(source.read_bytes()).hexdigest()
            != "65345452f941a58ca4ded430f9e63a650e38826b6747de3c2d6063a0f069cc33"
        ):
            raise ValueError("Expected the original YuNet model")
        raw = np.fromfile(source, offset=12, dtype="<f4")
        with torch.no_grad():
            w = (
                torch.from_numpy(raw[16:448])
                .reshape(3, 3, 3, 16)
                .sum(2)
                .permute(2, 0, 1)
            )
            w = w / w.square().sum((1, 2), keepdim=True).sqrt()
            self.c.weight.copy_(w[:, None])
            k = 448
            for layer in self.units[:4]:
                o, i = layer.p.weight.shape[:2]
                k += o
                w = (
                    torch.from_numpy(raw[k : k + i * o])
                    .reshape(-1, i, 16)
                    .transpose(1, 2)
                    .reshape(o, i)
                )
                k += i * o + o
                dw = torch.from_numpy(raw[k : k + 9 * o]).view(3, 3, o).permute(2, 0, 1)
                k += 9 * o
                layer.p.weight.copy_(F.normalize(w, dim=1)[:, :, None, None])
                layer.dw.weight.copy_(
                    F.normalize(dw.flatten(1), dim=1).view(o, 1, 3, 3)
                )

    def forward(self, x):
        x = F.relu(self.bn(self.c(x)))
        for i, layer in enumerate(self.units):
            x = layer(x)
            if i in (0, 4):
                x = F.max_pool2d(x, 2)
        return (
            self.head(x).permute(0, 2, 3, 1).reshape(len(x), -1, 16) * self.sigma
            + self.mean
        )

    def pack(self, filename):
        b, w = bnpack(self.c, self.bn)
        tensors = [b, w.permute(2, 3, 1, 0)]
        for u in self.units:
            tensors += u.pack()
        tensors += [
            self.head.bias * self.sigma + self.mean,
            point(self.head.weight * self.sigma[:, None, None, None]),
        ]
        data = np.concatenate([t.detach().numpy().ravel() for t in tensors])
        if (
            len(data) != 9296
            or not np.isfinite(data).all()
            or np.max(np.abs(data)) > 65504
        ):
            raise ValueError("Invalid video weights")
        data.astype("<f2").tofile(filename)


def loss_fn(pred, t):
    # Target quality is softer near the boundary of each cell.
    positive = t[..., 0]
    prob = pred[..., :2].sigmoid()
    p = prob[:, :, 0]
    d = pred[:, :, 1]
    normal = positive.sum().clamp(min=1)
    cls = F.binary_cross_entropy_with_logits(pred[:, :, 0], positive, reduction="none")
    cls_loss = ((p - positive).square() * cls * (1 + positive)).sum() / normal
    quality = F.binary_cross_entropy_with_logits(d, t[:, :, 1], reduction="none")
    obj = (quality * (positive + 0.16)).sum() / normal
    layer = F.smooth_l1_loss(pred[:, :, 2:], t[:, :, 2:], beta=0.09, reduction="none")
    s = (
        layer[:, :, :2].sum(-1) * 1.5
        + layer[:, :, 2:4].sum(-1) * 1.55
        + layer[:, :, 4:].mean(-1) * 3.0
    )
    box = (s * positive).sum() / normal
    return cls_loss + 0.45 * obj + box, torch.stack(
        (cls_loss.detach(), obj.detach(), box.detach())
    )


def batch(data, idx, wide):
    x, y = data[wide]
    shape = (48, 80) if wide else (80, 48)
    return x[idx].float().reshape(len(idx), 1, *shape) / 255, y[idx]


def train(folder, output, warmup, resume):
    torch.set_num_threads(8 if warmup else 6)
    torch.manual_seed(1809)
    data = load(folder, 4 if warmup else 12)
    net = Scan().to(memory_format=torch.channels_last)
    seed = folder / "warmup.pt"
    if not warmup:
        net.load_state_dict(torch.load(seed, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    ema = copy.deepcopy(net).requires_grad_(False)
    # Keep the tail of each orientation out of both gradient and EMA updates.
    n = len(data[0][0]) - 1024
    examples = n if warmup else 32768
    # Start with the first eight epochs of a 24-epoch cosine schedule.
    epochs, schedule, rate = (8, 24, 0.0032) if warmup else (25, 25, 0.0022)
    checkpoint = folder / ("warmup-state.pt" if warmup else "train-state.pt")
    start_epoch = 0
    if resume:
        saved = torch.load(checkpoint, weights_only=True)
        net.load_state_dict(saved["net"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["rng"])
        start_epoch = saved["epoch"]
    for epoch in range(start_epoch, epochs):
        net.train()
        start = time.time()
        loss = []
        batches = [torch.randperm(n)[:examples].split(128) for _ in range(2)]
        for i, k in enumerate(torch.randperm(len(batches[0]) * 2)):
            k = int(k)
            wide = k % 2
            idx = batches[wide][k // 2]
            p = epoch + i / (2 * len(batches[0]))
            lr = rate * (0.03 + 0.97 * (1 + math.cos(math.pi * p / schedule)) * 0.5)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, y = batch(data, idx, wide)
            pred = net(x.contiguous(memory_format=torch.channels_last))
            obj, terms = loss_fn(pred, y)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=4)
            opt.step()
            loss.append(terms)
            with torch.no_grad():
                decay = max(0.01, 2.0 / (i + 2.0)) if epoch == 0 else 0.01
                for target, source in zip(
                    ema.parameters(), net.parameters(), strict=True
                ):
                    target.lerp_(source, decay)
                for target, source in zip(ema.buffers(), net.buffers(), strict=True):
                    if target.is_floating_point():
                        target.lerp_(source, decay)

        print(
            epoch + 1,
            np.round(torch.stack(loss).mean(0).numpy(), 4),
            round(time.time() - start, 2),
            flush=True,
        )
        state = dict(
            epoch=epoch + 1,
            ema=ema.state_dict(),
            net=net.state_dict(),
            opt=opt.state_dict(),
            rng=torch.get_rng_state(),
        )
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(checkpoint)
    if warmup:
        torch.save(ema.state_dict(), seed)
    else:
        ema.pack(output)
        print(output, sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / ".cache/scan80")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/scan-80.f16")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Train the initial model on the first four shards",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume this phase from its latest completed epoch",
    )
    args = parser.parse_args()
    train(args.folder, args.output, args.warmup, args.resume)
