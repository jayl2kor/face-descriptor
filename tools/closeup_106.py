"""Replay large faces at different scales, including cropped foreheads and chins."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np

from compare_106 import planes
from fdsdk import Detector, Mesh, ROOT
from fdsdk.metrics import iou


def portraits():
    # The first two photographs show the same eight people. Exclude group2
    # because it supplied calibration crops for the landmark models.
    for item in json.loads((ROOT / "tests/data/groups.json").read_text())[:2]:
        image = cv2.imread(str(ROOT / ".cache" / (item["asset"] + ".jpg")))
        if image is None:
            raise FileNotFoundError("Run tools/assets.py group0 group1 first")
        for index, box in enumerate(item["boxes"]):
            yield (
                item["asset"] + "-" + str(index),
                image,
                np.array(box) * image.shape[1] / item["preview"][0],
            )


def cases():
    for width in (720, 1080):
        for fraction in (60, 75, 90):
            for roll in (-15, 0, 15):
                yield width, fraction, roll, "center"
        for edge in ("left", "top", "bottom", "both"):
            yield width, 115 if edge == "both" else 90, 0, edge


def render(src, box, width, fraction, roll, edge):
    height = width * 16 // 9
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    fw = width * fraction / 100
    fh = fw * h / w
    X, Y = width / 2, height / 2
    if edge == "left":
        X = fw * 0.35
    if edge == "top":
        Y = fh * 0.35
    if edge == "bottom":
        Y = height - fh * 0.35
    # Preserve real surroundings. The label follows the face centre and
    # original box dimensions, clipped to the visible part of the frame.
    matrix = cv2.getRotationMatrix2D((cx, cy), roll, fw / w)
    matrix[:, 2] += [X - cx, Y - cy]
    frame = cv2.warpAffine(src, matrix, (width, height), borderValue=(87, 87, 87))
    left, top = max(0, X - fw / 2), max(0, Y - fh / 2)
    return frame, [
        left,
        top,
        min(width, X + fw / 2) - left,
        min(height, Y + fh / 2) - top,
    ]


def evaluate(args):
    with ExitStack() as stack:
        components = []
        for edge in args.edges:
            d = stack.enter_context(Detector("fast", input_long=edge, hold_frames=0))
            m = stack.enter_context(Mesh(args.model, workers=1, detector=d))
            components.append((edge, d, m))
        rgb = stack.enter_context(Mesh(ROOT / "models/mesh-192.fd"))
        for label, src, bounds in portraits():
            for case in cases():
                width, percent, roll, clip = case
                im, truth = render(src, bounds, *case)
                frame = planes(im, "nv12")
                if args.frames:
                    with (args.frames / f"close-{width}.nv12").open("ab") as out:
                        for plane in frame:
                            plane.tofile(out)
                for edge, det, model in components:
                    det.reset()
                    result = det.detect(frame, 0, "nv12")
                    faces = list(result)
                    marks = model.predict_batch(frame, faces, 106, "nv12")
                    overlaps = [iou(truth, f.xywh) for f in faces]
                    idx = int(np.argmax(overlaps)) if overlaps else None
                    ok = idx is not None and bool(overlaps[idx] >= 0.5)
                    full = (
                        ok
                        and marks[idx].count == 106
                        and bool(np.isfinite(marks[idx].xy).all())
                    )
                    row = dict(
                        sample=label,
                        width=width,
                        percent=percent,
                        roll=roll,
                        clip=clip,
                        edge=edge,
                        detected=ok,
                        complete=full,
                        detections=len(faces),
                        retry=result.times.calls > 1,
                        iou=round(max(overlaps, default=0), 5),
                        distance=None,
                        iris=None,
                    )
                    if full:
                        ref = rgb.predict(frame, faces[idx], 106, "nv12")
                        if ref.count == 106:
                            delta = (
                                np.linalg.norm(marks[idx].xy - ref.xy, axis=1)
                                * 100
                                / np.hypot(faces[idx].width, faces[idx].height)
                            )
                            row.update(
                                distance=round(float(delta.mean()), 5),
                                iris=round(float(delta[-2:].mean()), 5),
                            )
                    yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/mesh-80.fd")
    parser.add_argument("--edges", type=int, nargs="+", default=[96, 224])
    parser.add_argument(
        "--frames", type=Path, help="Write NV12 cases for native replay"
    )
    args = parser.parse_args()
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
        for width in (720, 1080):
            (args.frames / f"close-{width}.nv12").touch(exist_ok=False)
    cv2.setNumThreads(1)
    for row in evaluate(args):
        print(json.dumps(row, separators=(",", ":")))
