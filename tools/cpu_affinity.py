"""Linux CPU affinity experiment. Each measurement uses an unmodified fd_bench."""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
from benchmark import convert, digest
from fdsdk import ROOT, MODES, FORMATS
from fdsdk.fixtures import board


def describe(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    state = {}
    for key in (
        "topology/core_id",
        "topology/thread_siblings_list",
        "cpufreq/scaling_governor",
        "cpufreq/cpuinfo_max_freq",
        "cpufreq/base_frequency",
    ):
        if (path / key).exists():
            state[key.split("/")[-1]] = (path / key).read_text().strip()
    return state


def write_summary(out, results):
    groups = defaultdict(list)
    for row in results:
        groups[row["affinity"], row["layout"], row["height"], row["profile"]].append(
            row
        )
    table = []
    for (label, fmt, height, profile), runs in groups.items():
        entry = dict(
            cpu=label,
            layout=fmt,
            height=height,
            profile=profile,
            runs=len(runs),
            frames=sum(r["frames"] for r in runs),
            count_min=min(r["count_min"] for r in runs),
            count_max=max(r["count_max"] for r in runs),
            predicted=sum(r["predicted_frames"] for r in runs),
            overflow=sum(r["overflow_frames"] for r in runs),
        )
        for metric in ("first_ms", "cpu_one_core_pct", "fps"):
            entry[metric] = statistics.median(r[metric] for r in runs)
        for metric in ("preprocess", "inference", "track", "wall"):
            for i, stat in ((1, "p50"), (2, "p95"), (3, "p99")):
                entry[f"{metric}_{stat}_ms"] = statistics.median(
                    r[metric + "_ms"][i] for r in runs
                )
            entry[metric + "_worst_p95_ms"] = max(r[metric + "_ms"][2] for r in runs)
        table.append(entry)
    with (out / "affinity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--performance", required=True, help="Two distinct physical P-core CPU IDs"
    )
    p.add_argument(
        "--efficiency", required=True, help="Two distinct physical E-core CPU IDs"
    )
    p.add_argument("--out", type=Path, default=ROOT / "runs/cpu")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--frames", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cpus = {}
    for name, items in [("P", args.performance), ("E", args.efficiency)]:
        pair = [int(s) for s in items.split(",")]
        if (
            len(set(pair)) != 2
            or len(pair) != 2
            or not set(pair) <= os.sched_getaffinity(0)
        ):
            p.error("Use two different CPUs available to this process per group")
        cpus[name + "1"] = pair[:1]
        cpus[name + "2"] = pair
    if len(set(cpus["P2"] + cpus["E2"])) != 4:
        p.error("CPU groups must not overlap")
    if args.frames < 1 or args.repeats < 1 or args.warmup < 0:
        p.error("Check repetitions, warm-up and sample count")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    exe = ROOT / "build/fd_bench"
    model = ROOT / "models/yunet.fd"
    meta = dict(
        platform=platform.platform(),
        cpus=cpus,
        cpu_info={c: describe(c) for c in cpus["P2"] + cpus["E2"]},
        model_sha256=digest(model),
        lib_sha256=digest(ROOT / "build/libfdsdk.so"),
        exe_sha256=digest(exe),
        input_hashes={},
        threads=1,
        source="repeated still frame, board(10), no pacing, 1000 calls per run by default",
    )
    cases = []
    for cpu in cpus:
        cases.append((cpu, "nv12", 2160, "fast", 320))
        if cpu.endswith("1"):
            cases.extend(
                [
                    (cpu, "bgr", 2160, "fast", 320),
                    (cpu, "nv12", 1080, "fast", 320),
                    (cpu, "nv12", 2160, "adaptive", 320),
                    (cpu, "nv12", 2160, "fast", 480),
                ]
            )
    results = []
    with tempfile.TemporaryDirectory() as tmp, (out / "affinity.jsonl").open("w") as f:
        for height, fmt in {(r[2], r[1]) for r in cases}:
            img, _ = board(height * 16 // 9, height, count=10)
            raw = Path(tmp) / f"{height}.{fmt}"
            convert(img, fmt).tofile(raw)
            meta["input_hashes"][raw.name] = digest(raw)
        (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        for repeat in range(args.repeats):
            for label, fmt, height, mode, edge in (
                reversed(cases) if repeat % 2 else cases
            ):
                raw = Path(tmp) / f"{height}.{fmt}"
                cmd = [
                    "taskset",
                    "-c",
                    ",".join(map(str, cpus[label])),
                    exe,
                    model,
                    raw,
                    height * 16 // 9,
                    height,
                    FORMATS.index(fmt),
                    MODES.index(mode),
                    args.frames,
                    args.warmup,
                    edge,
                ]
                result = json.loads(subprocess.check_output(list(map(str, cmd))))
                result.update(
                    affinity=label,
                    allowed_cpus=cpus[label],
                    run=repeat + 1,
                    layout=fmt,
                    profile=mode + str(edge),
                )
                results.append(result)
                print(json.dumps(result), file=f, flush=True)
    write_summary(out, results)


if __name__ == "__main__":
    main()
