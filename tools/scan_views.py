"""Prepare teacher boxes, five keypoints and 80px frames for fit_scan.py."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from assets import ROOT, ASSETS
from fdsdk import Detector
from fit_stable import photos, training_groups


def label(detector, image):
    """Pick the central face of the 256px training crop, ignoring any neighbors."""
    face = min(
        detector.detect(image),
        key=lambda f: (f.x + 0.5 * f.width - 128) ** 2
        + (f.y + 0.5 * f.height - 128) ** 2,
    )
    if face.width <= 60 or face.height <= 89:
        raise ValueError("Expected a centered training portrait")
    cx, cy = face.x + 0.5 * face.width, face.y + 0.5 * face.height
    marks = np.array([cx, cy, *face.points[:]]).reshape(-1, 2) - 0.5
    return np.array([face.width, face.height]), marks


def sources():
    images = photos() + photos(extra=True)
    examples = []
    with Detector("fast", input_long=224, hold_frames=0) as d:
        for image in images:
            side, marks = label(d, image)
            for flip in (False, True):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                pts = marks.copy()
                if flip:
                    gray = cv2.flip(gray, 1)
                    pts[:, 0] = 255 - pts[:, 0]
                    pts = pts[[0, 2, 1, 3, 5, 4]]
                examples.append((gray, side, pts))
    back = []
    for name in ("group2", "nasa1994", "nasa1996", "nasa1998", "nasa2000", "nasa2009"):
        whole = cv2.imread(str(ROOT / ASSETS[name][0]), 0)
        back.append(whole[int(0.79 * len(whole)) :].copy())
    return examples, back


def compose(rng, src, bg, w, h):
    r = rng.random
    un = rng.uniform
    ri = rng.integers
    short = ri(40, 49) if r() < 0.42 else 45
    cw, ch = (short, h) if w < h else (w, short)
    style = r()
    if style < 0.18:
        scene = np.full((ch, cw), ri(12, 235), np.uint8)
    elif style < 0.53:
        k = ri(1, 22)
        scene = cv2.resize(
            ri(10, 225, (k, ri(1, 19)), np.uint8),
            (cw, ch),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        im = bg[ri(len(bg))]
        height = ri(48, min(len(im), im.shape[1] // 2))
        width = round(height * cw / ch)
        x, y = ri(im.shape[1] - width), ri(im.shape[0] - height)
        scene = cv2.resize(im[y : y + height, x : x + width], (cw, ch))
        if r() < 0.5:
            scene = cv2.flip(scene, 1)
        if r() < 0.5:
            scene = cv2.flip(scene, 0)
    # Supervision uses the face box and five keypoints of the full-resolution teacher.
    n = int(rng.choice(4, p=[0.13, 0.44, 0.39, 0.04]))
    targets = np.zeros((3, 14), np.float32)
    for j in range(n):
        face, side, marks = src[ri(len(src))]
        if n == 1:
            height = un(8, 33) if r() < 0.62 else un(30, 66)
            center = np.array([un(0.19, 0.81) * cw, un(0.18, 0.82) * ch])
        else:
            height = un(8, 33 if n == 2 else 22)
            center = np.array([(j + un(0.31, 0.69)) / n, un(0.2, 0.8)])
            if w < h:
                center = center[::-1]
            center = center * [cw, ch]
        if r() < 0.12:
            height = un(6, 12)
        relsize = height / side[1]
        # Keep most examples inside the frame, including very large faces.
        scale = np.array([un(0.83, 1.15), un(0.91, 1.09)]) * relsize
        size = side * scale
        margin = np.minimum(size * un(0.37, 0.57), np.array([cw, ch]) * 0.48)
        center = np.clip(center, margin, [cw, ch] - margin)
        if j:
            # Avoid occluding an annotated face.
            if np.any(
                np.linalg.norm(
                    (targets[:j, :2] - center) / np.maximum(size, targets[:j, 2:4]),
                    axis=1,
                )
                < 0.78
            ):
                continue
        angle = un(-42, 42) if r() < 0.25 else un(-19, 19)
        m = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1)
        m[:, :2] *= scale
        m[:, 2] = center - 0.5 - m[:, :2] @ marks[0]
        if r() < 0.36:
            cv2.warpAffine(
                face, m, (cw, ch), dst=scene, borderMode=cv2.BORDER_TRANSPARENT
            )
        else:
            # Feather some crops to avoid relying on the border around a face.
            patch = cv2.warpAffine(face, m, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
            dx = (np.arange(cw) + 0.5 - center[0]) / (size[0] * un(0.78, 1.20))
            dy = (np.arange(ch) + 0.5 - center[1]) / (size[1] * un(0.83, 1.25))
            alpha = np.clip((1 - (dx[None, :] ** 2 + dy[:, None] ** 2)) * 3.0, 0.0, 1.0)
            scene = (alpha * patch + (1 - alpha) * scene).astype("u1")
        targets[j, :4] = [*center, *size]
        targets[j, 4:] = (marks[1:] @ m[:, :2].T + m[:, 2] + 0.5).ravel()
    if r() < 0.16:
        scene = cv2.GaussianBlur(scene, (3, 3), un(0.29, 0.84))
    if r() < 0.6:
        gain = un(0.46, 1.48)
        bias = un(-50, 50) + 95 * (1 - gain)
        scene = np.clip(scene.astype("f4") * gain + bias, 0, 255).astype("u1")
    if r() < 0.30:
        noise = rng.normal(0, un(0, 10), (ch, cw))
        scene = np.clip(scene + noise, 0, 255).astype("u1")
    x, y = (w - cw) // 2, (h - ch) // 2
    if x or y:
        valid = targets[:, 2] > 0
        targets[valid, :2] += [x, y]
        targets[valid, 4:] += np.tile([x, y], 5)
    data = np.zeros((h, w), np.uint8)
    data[y : y + ch, x : x + cw] = scene
    return data, targets


def groups():
    # Keep all visible faces labeled when sampling natural scenes.
    crops = list(training_groups())
    crops[-1:-1] = training_groups(extra=True)
    out = []
    with Detector("fast", input_long=224, hold_frames=0) as d:
        for im, boxes in crops:
            all_boxes = []
            for x, y, w, h in boxes:
                center = (x + w / 2, y + h / 2)
                m = cv2.getRotationMatrix2D(center, 0, 128 / h)
                m[:, 2] += 127.5 - np.array(center)
                patch = cv2.warpAffine(
                    im, m, (256, 256), borderMode=cv2.BORDER_REPLICATE
                )
                size, marks = label(d, patch)
                inv = cv2.invertAffineTransform(m)
                orig = marks @ inv[:, :2].T + inv[:, 2]
                all_boxes.append([*orig[0], *(size * h / 128), *orig[1:].ravel()])
            out.append((cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), np.array(all_boxes)))
    return out


def natural(rng, data, w, h):
    r = rng.random
    un = rng.uniform
    ri = rng.integers
    image, boxes = data[ri(len(data))]
    who = ri(len(boxes))
    if r() < 0.08:
        cx, cy = un(0, image.shape[1]), un(0, image.shape[0])
    else:
        cx, cy = boxes[who, :2]
    short = ri(40, 49) if r() < 0.45 else 45
    cw, ch = (w, short) if w > h else (short, h)
    dst_x, dst_y = un(0.19, 0.81) * cw, un(0.17, 0.83) * ch
    angle = un(-35, 35) if r() < 0.22 else un(-15, 15)
    scale = un(29, 61) if r() < 0.42 else un(10, 33)
    gain = scale / boxes[who, 3]
    anis = np.array([un(0.87, 1.13), un(0.92, 1.08)]) * gain
    m = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
    m[:, :2] *= anis
    m[:, 2] = np.array([dst_x, dst_y]) - 0.5 - m[:, :2] @ [cx, cy]
    orig = cv2.warpAffine(image, m, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
    if r() < 0.5:
        orig = cv2.flip(orig, 1)
        m[0] *= -1
        m[0, 2] += cw - 1
        boxes = boxes[:, [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 12, 13, 10, 11]]
    xy = boxes[:, :2] @ m[:, :2].T + m[:, 2] + 0.5
    size = boxes[:, 2:4] * anis
    pts = boxes[:, 4:].reshape(-1, 5, 2) @ m[:, :2].T + m[:, 2] + 0.5
    mask = (
        (xy[:, 0] >= 0)
        & (xy[:, 1] >= 0)
        & (xy[:, 0] < cw)
        & (xy[:, 1] < ch)
        & (size[:, 1] > 5.0)
    )
    x, y = (w - cw) // 2, (h - ch) // 2
    labels = np.concatenate(
        [xy + [x, y], size, (pts + [x, y]).reshape(-1, 10)], axis=-1
    )[mask]
    if len(labels) > 8:
        return natural(rng, data, w, h)
    if r() < 0.20:
        orig = cv2.GaussianBlur(orig, (3, 3), un(0.27, 0.77))
    if r() < 0.8:
        gain = un(0.42, 1.5)
        bias = un(-48, 48) + 110 * (1 - gain)
        orig = np.clip(orig.astype("f4") * gain + bias, 0, 255).astype("u1")
    if r() < 0.24:
        orig = np.clip(orig + rng.normal(0, un(0, 9), orig.shape), 0, 255).astype("u1")
    if r() < 0.33:
        light = rng.normal(0, un(2, 25), (ri(1, 8), ri(2, 7))).astype("f4")
        orig = np.clip(
            orig + cv2.resize(light, (cw, ch), interpolation=cv2.INTER_CUBIC), 0, 255
        ).astype("u1")
    target = np.zeros((8, 14), np.float32)
    target[: len(labels)] = labels
    canvas = np.zeros((h, w), np.uint8)
    canvas[y : y + ch, x : x + cw] = orig
    return canvas, target


def make(folder, part):
    cv2.setNumThreads(1)
    n = 16384
    whole = part >= 8
    rng = np.random.default_rng((78201 if whole else 850621) + part)
    if whole:
        scenes = groups()
    else:
        src, bg = sources()
    w, h = (48, 80) if part % 2 == 0 else (80, 48)
    x = np.empty((n, h, w), np.uint8)
    y = np.empty((n, 8 if whole else 3, 14), np.float32)
    for i in range(n):
        x[i], y[i] = (
            natural(rng, scenes, w, h) if whole else compose(rng, src, bg, w, h)
        )
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / f"scan-{part}.npz", x=x, y=y)
    print("shard", part, n, "frames", int((y[:, :, 2] > 0).sum()), "faces")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=range(12), type=int)
    p.add_argument("--folder", type=Path, default=ROOT / ".cache/scan80")
    args = p.parse_args()
    make(args.folder, args.part)
