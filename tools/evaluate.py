"""Public-photo and controlled-placement diagnostics. No training or automatic downloads."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from fdsdk import Detector, ROOT
from fdsdk.fixtures import board, portrait
from fdsdk.metrics import match, scores, evaluate_video


def settings():
    return {
        "close": dict(mode="close"),
        "fast": dict(mode="fast"),
        "balanced": dict(mode="balanced"),
        "global640": dict(mode="photo"),
        "global960": dict(mode="accurate", tile_size=0, input_long=960),
        "tiles384": dict(mode="accurate", input_long=384, tile_size=384),
        "tiles640_no_overlap": dict(mode="accurate", tile_overlap=0.0),
        "accurate": dict(mode="accurate"),
        "reference_Q": dict(mode="accurate", input_long=960, square=1),
    }


def photos():
    for item in json.loads((ROOT / "tests/data/groups.json").read_text()):
        name = item["asset"]
        im = cv2.imread(str(ROOT / f".cache/{name}.jpg"))
        if im is None:
            raise FileNotFoundError("Run tools/assets.py group0 group1 group2 first")
        sx, sy = np.array(im.shape[1::-1]) / item["preview"]
        gt = {
            i: [x * sx, y * sy, w * sx, h * sy]
            for i, (x, y, w, h) in enumerate(item["boxes"])
        }
        yield name, im, gt


def group_rows():
    configs = settings()
    for suffix in ("half", "quant"):
        for mode in ("fast", "balanced"):
            configs[f"{mode}_{suffix}"] = dict(
                mode=mode, model=ROOT / f".cache/{suffix}.fd"
            )
    for asset, im, gt in photos():
        for name, options in configs.items():
            # Use identical 64-box output limits to avoid confusing a cap with recall.
            with Detector(**options, max_faces=64) as detector:
                r = detector.detect(im)
                yield dict(
                    name=name,
                    photo=asset,
                    score=round(detector.options.score, 3),
                    width=r.width,
                    height=r.height,
                    engine_bytes=detector.memory,
                    calls=r.times.calls,
                    flags=r.flags,
                    **scores(len(match(gt, r)), len(gt), r.count, 1),
                    tp_iou03=len(match(gt, r, 0.3)),
                )


def sizes():
    for height in (1080, 2160):
        width = height * 16 // 9
        tests = [(f"px{s}", s) for s in (6, 12, 24, 48, 96, 160)] + [
            (f"ratio1_{d}", height // d + 1) for d in (32, 20, 16, 10, 8)
        ]
        for name, options in settings().items():
            with Detector(**options, max_faces=64) as detector:
                for label, side in tests:
                    tp = tp3 = predictions = complete = 0
                    times = []
                    for move in ((0, 0), (5, 5), (-7, 9)):
                        im, boxes = board(width, height, 10, side, move)
                        gt = dict(enumerate(boxes))
                        r = detector.detect(im)
                        hits = len(match(gt, r))
                        tp += hits
                        complete += hits == len(gt)
                        tp3 += len(match(gt, r, 0.3))
                        predictions += r.count
                        times.append(r.times.total_ms)
                    yield dict(
                        name=name,
                        height=height,
                        test=label,
                        side=side,
                        **scores(tp, 30, predictions, 3),
                        tp_iou03=tp3,
                        complete_frames=complete,
                        median_ms=round(float(np.median(times)), 4),
                        calls=r.times.calls,
                        engine_bytes=detector.memory,
                    )


def video():
    # Deterministic placements, a moving pair, a new small face, a brief occlusion,
    # a dropped observation, and a cut. No real identities or pose ground truth.
    src = portrait()[16:208, 128:320]
    for i in range(84):
        scene = int(i >= 60)
        frame = np.full((1080, 1920, 3), 178 if scene else 87, np.uint8)
        gt = {}

        def place(key, x, y, side, blur=False):
            s = side * 2
            tile = cv2.resize(src, (s, s), interpolation=cv2.INTER_AREA)
            if blur:
                tile = cv2.blur(tile, (49, 11))
            frame[y : y + s, x : x + s] = tile
            gt[key] = [x + 49 * s / 192, y + 46 * s / 192, side, 115 * s / 192]

        if scene == 0:
            if not 28 <= i < 32:
                place(1, 40 + i * 23, 150, 128, i in (18, 19, 20))
            place(2, 1540 - i * 23, 460, 118)
            if 6 <= i <= 52:
                place(3, 400 + i * 9, 850, 48)
            if 11 <= i < 45:
                place(4, 1800 - i * 4, 690, 24)
        else:
            place(5, 100 + (i - 60) * 50, 500, 140)
            if i > 61:
                place(6, 1530, 180, 64)
        yield scene, i, frame, gt


def videos():
    configs = {
        "independent_fast": dict(mode="fast"),
        "track_fast": dict(mode="fast"),
        "balanced": dict(mode="balanced"),
        "adaptive": dict(mode="adaptive"),
        "accurate": dict(mode="accurate"),
        "reference_Q": dict(mode="accurate", input_long=960, square=1),
    }
    for interval in (1, 2, 3, 5):
        configs[f"refine_{interval}"] = dict(mode="fast", refine_interval=interval)
    for name, options in configs.items():
        times = []
        calls = 0
        with Detector(**options) as d:

            def rows():
                nonlocal calls
                for scene, i, im, gt in video():
                    r = d.detect(
                        im,
                        None if name.startswith("independent") else round(i * 1e6 / 30),
                    )
                    calls += r.times.calls
                    times.append(r.times.total_ms)
                    # Apply the C API to a white frame. Its zero-valued pixels give the actual mask.
                    mask = np.full_like(im, 255)
                    ok = d.redact(mask, r, margin=0.30)
                    yield scene, 1000 / 30, gt, list(r), mask[:, :, 0], not ok

            stats = evaluate_video(rows())
            yield dict(
                name=name,
                calls=calls,
                engine_bytes=d.memory,
                p50_p95_p99_ms=np.percentile(times, [50, 95, 99]).round(5).tolist(),
                **stats,
            )


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(
                    file, fieldnames=row.keys(), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
            file.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs/quality")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    save_csv(args.out / "groups.csv", group_rows())
    with (args.out / "video.jsonl").open("w") as f:
        for stats in videos():
            print(json.dumps(stats), file=f, flush=True)
    save_csv(args.out / "sizes.csv", sizes())


if __name__ == "__main__":
    main()
