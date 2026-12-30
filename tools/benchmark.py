"""Run the native benchmark in fresh processes. No download or networking."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import cv2
import numpy as np
from fdsdk import FORMATS, MODES, ROOT
from fdsdk.fixtures import board


def convert(im, fmt):
    if fmt == "bgr":
        return im
    if fmt == "bgra":
        return cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    if fmt == "nv12":
        n = im.shape[0] * im.shape[1]
        raw = cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420).ravel()
        u, v = np.split(raw[n:], 2)
        return np.concatenate([raw[:n], np.stack((u, v), axis=1).ravel()])
    raise ValueError(fmt)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["name"], row["height"], row["layout"], row["faces"])].append(row)
    for key, group in sorted(groups.items()):
        v = dict(zip(("name", "height", "format", "faces"), key))
        v.update(
            repeats=len(group),
            frames=sum(row["frames"] for row in group),
            engine_bytes=group[0]["engine_bytes"],
            peak=max(row["app_peak"] for row in group),
            rss_delta_max=max(row["rss_after"] - row["rss_before"] for row in group),
            min_count=min(row["count_min"] for row in group),
            max_count=max(row["count_max"] for row in group),
            overflow=sum(row["overflow_frames"] for row in group),
            predicted=sum(row["predicted_frames"] for row in group),
        )
        for k in ("init_ms", "first_ms", "fps", "cpu_one_core_pct"):
            v[k + "_median"] = round(float(np.median([row[k] for row in group])), 6)
        for k in ("preprocess", "inference", "track", "wall"):
            p95 = [row[k + "_ms"][2] for row in group]
            v[k + "_p95_median_ms"] = round(float(np.median(p95)), 6)
            v[k + "_p95_max_ms"] = max(p95)
        yield v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs/native")
    parser.add_argument("--exe", type=Path, default=ROOT / "build/fd_bench")
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if min(args.frames, args.repeats) < 1:
        parser.error("Need a positive number of frames and runs")
    cv2.setNumThreads(1)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = ROOT / "models/yunet.fd"
    proc = Path("/proc/cpuinfo")
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    meta = dict(
        machine=platform.platform(),
        processor=next(
            (
                line.split(":", 1)[-1].strip()
                for line in proc.read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
        if proc.exists()
        else platform.processor(),
        thread_affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        governor=gov.read_text().strip() if gov.exists() else None,
        protocol="native-v1",
        binary_sha256=digest(args.exe),
        shared_library_sha256=digest(args.exe.parent / "libfdsdk.so")
        if (args.exe.parent / "libfdsdk.so").exists()
        else None,
        model_sha256=digest(model),
        threads=1,
        batch=1,
        input="one repeated astronaut board, paced timestamps, unlimited supply",
        sdk_source={
            p.name: digest(p) for p in sorted((ROOT / "src").glob("*")) if p.is_file()
        },
    )
    (out / "machine.json").write_text(json.dumps(meta, indent=2) + "\n")
    cases = [
        ("fast", n, fmt)
        for n in ([0, 1, 5, 10, 12] if args.full else [10])
        for fmt in (["bgr", "bgra", "nv12"] if args.full else ["bgr"])
    ]
    if args.full:
        cases += [
            (mode, 10, fmt)
            for mode in ("close", "balanced", "adaptive")
            for fmt in ("bgr", "nv12")
        ]
    rows = []
    with tempfile.TemporaryDirectory() as td, (out / "native.jsonl").open("w") as log:
        raw = Path(td) / "frame.raw"
        for rep in range(args.repeats):
            for name, n, fmt in reversed(cases) if rep % 2 else cases:
                for height in (2160, 1080) if rep % 2 else (1080, 2160):
                    width = height * 16 // 9
                    im, _ = board(width, height, n)
                    convert(im, fmt).tofile(raw)
                    cmd = [
                        args.exe,
                        model,
                        raw,
                        width,
                        height,
                        FORMATS.index(fmt),
                        MODES.index(name),
                        args.frames,
                        args.warmup,
                    ]
                    v = json.loads(subprocess.check_output(list(map(str, cmd))))
                    v.update(name=name, layout=fmt, faces=n, run=rep + 1)
                    rows.append(v)
                    print(json.dumps(v, separators=(",", ":")), file=log, flush=True)
    table = list(summary(rows))
    with (out / "native.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"Completed {len(rows)} runs in {out}")


if __name__ == "__main__":
    main()
