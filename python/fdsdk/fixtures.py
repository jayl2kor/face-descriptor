"""Controlled public-domain portrait placements for functional tests only."""

from functools import lru_cache
import cv2
import numpy as np
from . import ROOT


@lru_cache(maxsize=1)
def portrait():
    img = cv2.imread(str(ROOT / "tests/data/astronaut.png"))
    if img is None:
        raise FileNotFoundError("Run tools/assets.py portrait first")
    return img


def board(width=1920, height=1080, count=10, side=None, shift=(0, 0)):
    # Manual box on the original 512x512 image, cropped to include hair and context.
    src = portrait()[16:208, 128:320]
    canvas = np.full((height, width, 3), 87, np.uint8)
    size = round(side * 2 if side else min(width / 5, height / 3) * 0.90)
    patch = cv2.resize(
        src,
        (size, size),
        interpolation=cv2.INTER_AREA if size <= 192 else cv2.INTER_LINEAR,
    )
    boxes = []
    for i in range(count):
        x = int((i % 5 + 0.5) * width / 5 - size / 2) + shift[0]
        y = (
            int((i // 5 + 0.5) * height / (2 if count <= 10 else 3) - size / 2)
            + shift[1]
        )
        if x < 0 or y < 0 or x + size > width or y + size > height:
            raise ValueError("Placement outside canvas")
        canvas[y : y + size, x : x + size] = patch
        boxes.append(
            [
                x + 49 * size / 192,
                y + 46 * size / 192,
                96 * size / 192,
                115 * size / 192,
            ]
        )
    return canvas, boxes
