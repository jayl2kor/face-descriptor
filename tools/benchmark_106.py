"""Measure the full camera-to-filter CPU budget on 1- and 10-face fixtures."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import cv2
from benchmark import digest
from cpu_quota import EXE, LIB, MODELS, SHIFTS, make_stream
from fdsdk import ROOT


def run_case(raw, faces, ids, edge, fps, slots, library=None):
    cmd = [
        "taskset",
        "-c",
        ",".join(map(str, ids)),
        EXE,
        *MODELS,
        raw,
        3840,
        2160,
        0,
        edge,
        slots,
        fps,
        faces,
        len(ids),
        faces,
    ]
    env = None
    if library is not None:
        if library.name != "libfdsdk.so" or not library.is_file():
            raise ValueError("Expected a Linux build directory containing libfdsdk.so")
        env = dict(os.environ, LD_LIBRARY_PATH=str(library.resolve().parent))
    r = json.loads(subprocess.check_output(list(map(str, cmd)), env=env))
    n = r["processed"]
    if (
        r["allowed_cpus"] != len(ids)
        or r["last_cpu"] not in ids
        or n + r["skipped"] != slots
        or r["mesh_ok"] > r["mesh_calls"]
        or r["all_106_frames"] > n
        or r["all_106_within_10ms"] > r["all_106_frames"]
        or r["failed_slots"] != slots - r["all_106_within_10ms"]
        or r["failed_slots"] < r["skipped"] + r["arrival_over_10ms"]
        or r["wall_over_10ms"] > r["arrival_over_10ms"]
    ):
        raise RuntimeError(f"Bad frame accounting or affinity: {r}")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--performance", required=True, help="Five physical P-core CPU IDs")
    p.add_argument("--efficiency", required=True, help="Five physical E-core CPU IDs")
    p.add_argument("--out", type=Path, default=ROOT / "runs/deadline")
    p.add_argument("--slots", type=int, default=300)
    p.add_argument("--unpaced", type=int, default=100)
    p.add_argument(
        "--enforce",
        action="store_true",
        help="Exit nonzero on any incomplete, skipped or late frame",
    )
    args = p.parse_args()
    cpus = {
        k: list(map(int, s.split(",")))
        for k, s in [("P", args.performance), ("E", args.efficiency)]
    }
    joined = cpus["P"] + cpus["E"]
    if (
        min(args.slots, args.unpaced) < 1
        or any(len(group) != 5 for group in cpus.values())
        or len(set(joined)) != 10
        or not set(joined) <= os.sched_getaffinity(0)
    ):
        p.error(
            "Use two groups of five distinct available CPUs and positive sample sizes"
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    fields = "cpu workers expected_faces edge fps_target slots processed skipped late count_min count_max mesh_calls mesh_ok predicted_frames overflow_frames all_106_frames wall_over_10ms arrival_over_10ms all_106_within_10ms failed_slots fps cpu_one_core_pct first_call_ms mesh_bytes".split()
    metrics = ["detect", "landmarks", "wall", "arrival"]
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        raw = {n: Path(tmp) / f"faces-{n}.nv12" for n in (1, 10)}
        for n, path in raw.items():
            make_stream(path, n)
        meta = dict(
            platform=platform.platform(),
            cpus=cpus,
            input="4K NV12, 10 or 1 face(s), shift in pixels",
            shift=SHIFTS,
            deadline_ms=10,
            sha256={p.name: digest(p) for p in [EXE, LIB, *MODELS, *raw.values()]},
        )
        (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (
            (out / "results.jsonl").open("w") as log,
            (out / "results.csv").open("w", newline="") as f,
        ):
            writer = csv.DictWriter(
                f,
                fieldnames=fields
                + [
                    f"{m}_{q}_ms" for m in metrics for q in ("p50", "p95", "p99", "max")
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            for rate, slots in [(0, args.unpaced), (30, args.slots)]:
                for n, w, edge in [
                    (1, 1, 320),
                    (10, 1, 320),
                    (10, 2, 320),
                    (10, 4, 320),
                    (10, 5, 320),
                    (10, 2, 480),
                ]:
                    for label, cores in cpus.items():
                        r = run_case(raw[n], n, cores[:w], edge, rate, slots)
                        r.update(cpu=label + str(w), affinity=cores[:w])
                        print(json.dumps(r), file=log, flush=True)
                        row = {k: r[k] for k in fields}
                        for m in metrics:
                            for stat, val in zip(r["quantiles"][1:], r[m + "_ms"][1:]):
                                row[f"{m}_{stat}_ms"] = val
                        writer.writerow(row)
                        f.flush()
                        failed |= r["failed_slots"] > 0 or r["first_call_ms"] > 10
                        print(
                            r["cpu"],
                            n,
                            edge,
                            rate,
                            "p95",
                            row["wall_p95_ms"],
                            "completed",
                            r["all_106_frames"],
                            "on time",
                            r["all_106_within_10ms"],
                            "of",
                            slots,
                            flush=True,
                        )
    if failed and args.enforce:
        raise SystemExit("10 ms all-face 106-point deadline not met")


if __name__ == "__main__":
    main()
