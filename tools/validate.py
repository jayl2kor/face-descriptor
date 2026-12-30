"""Evaluate labelled local frames or a separate public-photo camera-motion diagnostic."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import math

import cv2
import numpy as np
from fdsdk import Detector, Mesh, MODES, ROOT
from fdsdk.metrics import evaluate_video, match


def group_clip():
    item = json.loads((ROOT / "tests/data/groups.json").read_text())[2]
    source = cv2.imread(str(ROOT / ".cache/group2.jpg"))
    if source is None:
        raise FileNotFoundError("Run tools/assets.py group2")
    # Hold the camera still, then move the same group horizontally.
    base = cv2.resize(source, (1920, 1536), interpolation=cv2.INTER_AREA)
    for i in range(48):
        dx = 0 if i < 16 else round(85 * math.sin((i - 16) * 0.15))
        frame = cv2.warpAffine(
            base,
            np.float32([[1, 0, dx], [0, 1, -230]]),
            (1920, 1080),
            borderMode=cv2.BORDER_REPLICATE,
        )
        gt = [
            dict(id=j, box=[1.92 * x + dx, 1.92 * y - 230, 1.92 * w, 1.92 * h])
            for j, (x, y, w, h) in enumerate(item["boxes"])
        ]
        yield "group", round(i * 1e6 / 30), 1000 / 30, frame, gt


def labelled(path):
    with path.open() as file:
        for line in file:
            o = json.loads(line)
            image = cv2.imread(
                str(path.parent / o["file"]),
                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
            )
            if image is None:
                raise ValueError(f"Unable to decode {o['file']}")
            yield o["scene"], o["timestamp_us"], o["duration_ms"], image, o["faces"]


def angle_bin(value):
    if value is None:
        return "unknown"
    for edge in (15, 30, 45, 60, 75):
        if abs(value) < edge:
            return f"{edge - 15}-{edge}"
    return "75-90" if abs(value) <= 90 else "over90"


def run(mode, source, margin=0.3):
    group = defaultdict(lambda: [0, 0])
    errors = defaultdict(list)
    times = []
    with Detector(mode, max_faces=64) as detector:

        def frames():
            prev = None
            last_ts = -1
            mesh = None
            try:
                for scene, ts, duration, frame, objects in source:
                    if prev != scene:
                        detector.reset()
                        prev = scene
                        last_ts = -1
                    if ts <= last_ts or not duration > 0:
                        raise ValueError("Non-monotonic timestamp or invalid duration")
                    last_ts = ts
                    gt = {str(f["id"]): f["box"] for f in objects}
                    if len(gt) != len(objects):
                        raise ValueError("Repeated face ID")
                    for x, y, w, h in gt.values():
                        if not (
                            w > 0
                            and h > 0
                            and 0 <= x < x + w <= frame.shape[1]
                            and 0 <= y < y + h <= frame.shape[0]
                        ):
                            raise ValueError("Invalid ground truth")
                    result = detector.detect(frame, ts)
                    times.append(result.times.total_ms)
                    faces = match(gt, [f for f in result if f.source != 2])
                    for obj in objects:
                        key = str(obj["id"])
                        for axis in ("yaw", "pitch", "occlusion"):
                            val = obj.get(axis)
                            label = (
                                angle_bin(val)
                                if axis != "occlusion"
                                else str(val or "unknown")
                            )
                            counts = group[axis + "/" + label]
                            counts[0] += key in faces
                            counts[1] += 1
                        if key in faces and any(
                            obj.get(axis) is not None for axis in ("yaw", "pitch")
                        ):
                            if mesh is None:
                                mesh = Mesh()
                            points = mesh.predict(frame, faces[key])
                            if points.pose_valid:
                                for axis in ("yaw", "pitch"):
                                    if obj.get(axis) is not None:
                                        errors[axis].append(
                                            abs(getattr(points, axis) - obj[axis])
                                        )
                    mask = np.full_like(frame, 255)
                    ok = detector.redact(mask, result, margin)
                    yield scene, duration, gt, list(result), mask[:, :, 0], not ok
            finally:
                if mesh is not None:
                    mesh.close()

        result = evaluate_video(frames())
    if not times:
        raise ValueError("No labelled frames")
    return dict(
        name=mode,
        margin=margin,
        observed_hits_total=dict(group),
        pose_mae={
            axis: dict(n=len(e), degrees=sum(e) / len(e)) for axis, e in errors.items()
        },
        p50_p95_p99_ms=np.percentile(times, [50, 95, 99]).round(6).tolist(),
        **result,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=["fast", "balanced", "adaptive", "photo", "accurate"],
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for mode in args.modes:
        result = run(
            mode, labelled(args.labels) if args.labels else group_clip(), args.margin
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
