"""Real-time pacing and per-minute cost/temperature summaries on an actual SDK path."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from fdsdk import Detector, MODES
from fdsdk.fixtures import board


def temperature():
    for file in Path("/sys/class/hwmon").glob("*/temp1_label"):
        if file.read_text().strip() == "Package id 0":
            return int((file.parent / "temp1_input").read_text()) / 1000
    return None


def rss():
    path = Path("/proc/self/statm")
    return (
        int(path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        if path.exists()
        else None
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--edge", type=int)
    parser.add_argument("--mode", choices=MODES, default="fast")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frames = [board(3840, 2160, shift=(d, 0))[0] for d in (-12, 0, 12, 0)]
    period = 1 / args.fps
    opts = {"input_long": args.edge} if args.edge else {}
    with Detector(args.mode, **opts) as detector:
        lib = Path(detector._lib._name)
        print(
            json.dumps(
                dict(
                    device=platform.platform(),
                    backend=detector.backend,
                    mode=args.mode,
                    edge=detector.options.input_long,
                    fps=args.fps,
                    minutes=args.minutes,
                    sdk_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
                    data="4K BGR moving board x10, 4-frame loop",
                )
            ),
            flush=True,
        )
        for i in range(100):
            detector.detect(frames[i % 4], round(1e6 * i * period))
        detector.reset()
        start = time.perf_counter()
        n = 0
        for minute in range(args.minutes):
            times = []
            incomplete = 0
            late = 0
            cpu = time.process_time()
            while n < (minute + 1) * 60 * args.fps:
                target = start + n * period
                wait = target - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                r = detector.detect(frames[n % 4], round(n * 1e6 * period))
                if time.perf_counter() > target + period:
                    late += 1
                incomplete += int(r.count != 10 or any(f.source == 2 for f in r))
                times.append([r.times.inference_ms, r.times.total_ms])
                n += 1
            print(
                json.dumps(
                    dict(
                        minute=minute + 1,
                        frames=n,
                        cpu_seconds=round(time.process_time() - cpu, 4),
                        elapsed_seconds=round(time.perf_counter() - start, 3),
                        p50_p95_p99_infer_e2e_ms=np.percentile(
                            times, [50, 95, 99], axis=0
                        )
                        .round(5)
                        .tolist(),
                        deadline_misses=late,
                        not_ten_observed=incomplete,
                        app_rss_bytes=rss(),
                        engine_bytes=detector.memory,
                        cpu_package_c=temperature(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
