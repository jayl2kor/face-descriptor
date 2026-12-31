"""Measure the 9:16 detector's size sensitivity on the bundled portrait."""

import argparse
import json

import cv2
import numpy as np

from fdsdk import Detector, Mesh, ROOT
from fdsdk.fixtures import portrait
from fdsdk.metrics import match
from compare_106 import planes


def probe(width, edge, model="mesh.fd"):
    height = width * 16 // 9
    source = portrait()[16:208, 128:320]
    rows = []
    with Detector("fast", input_long=edge, hold_frames=0) as detector:
        with Mesh(ROOT / "models" / model, workers=2, detector=detector) as mesh:
            for fraction in (5, 8, 10, 12, 15, 20, 30, 40, 48):
                side = round(width * fraction / 100)
                patch = cv2.resize(source, (2 * side, 2 * side))
                hits = complete = 0
                # Independent cold detections. Shift across the middle row so
                # the face overlaps both halves of the split network.
                for dx, dy in ((-9, -15), (-3, 8), (0, 0), (5, -7), (11, 14)):
                    x = width // 2 - side + dx
                    y = height // 2 - side + dy
                    image = np.full((height, width, 3), 87, np.uint8)
                    image[y : y + 2 * side, x : x + 2 * side] = patch
                    truth = [
                        x + side * 49 / 96,
                        y + side * 46 / 96,
                        side,
                        side * 115 / 96,
                    ]
                    nv12 = planes(image, "nv12")
                    result = detector.detect(nv12, fmt="nv12")
                    faces = list(result)
                    if match({0: truth}, faces):
                        hits += 1
                        marks = mesh.predict_batch(nv12, faces, fmt="nv12")
                        complete += int(len(marks) == 1 and marks[0].count == 106)
                rows.append(
                    dict(
                        width=width,
                        edge=edge,
                        face_percent=fraction,
                        face_px=side,
                        trials=5,
                        detected=hits,
                        complete=complete,
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("mesh.fd", "mesh-192.fd"), default="mesh.fd"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(
        json.dumps(
            [
                row
                for w in (720, 1080)
                for e in (224, 320, 480)
                for row in probe(w, e, args.model)
            ],
            indent=2,
        )
    )
