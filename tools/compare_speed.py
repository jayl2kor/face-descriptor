"""Paired, alternating before/after timing using the same live benchmark executable."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import tempfile

import cv2
from benchmark import digest
from benchmark_106 import run_case
from cpu_quota import EXE, LIB, MODELS, make_stream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("--candidate", type=Path, default=LIB)
    p.add_argument("--performance", required=True)
    p.add_argument("--efficiency", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slots", type=int, default=300)
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    groups = {
        k: list(map(int, v.split(",")))
        for k, v in (("P", args.performance), ("E", args.efficiency))
    }
    if (
        any(len(set(v)) < 2 for v in groups.values())
        or min(args.frames, args.slots, args.repeats) < 1
    ):
        p.error("Use at least two physical cores per group and positive frame counts")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    builds = [("before", args.reference), ("after", args.candidate)]
    with tempfile.TemporaryDirectory() as temp:
        sources = {n: Path(temp) / f"{n}.nv12" for n in (1, 10)}
        for n, path in sources.items():
            make_stream(path, n)
        meta = dict(
            libraries={name: digest(path) for name, path in builds},
            cpu_ids=groups,
            sha256={
                path.name: digest(path) for path in [EXE, *MODELS, *sources.values()]
            },
        )
        (out / "builds.json").write_text(json.dumps(meta, indent=2) + "\n")
        cases = [(1, 1, 320), (10, 1, 320), (10, 2, 320), (10, 2, 480)]
        if all(len(set(g)) >= 5 for g in groups.values()):
            cases.append((10, 5, 320))
        with (
            (out / "paired.jsonl").open("w") as raw,
            (out / "paired.csv").open("w", newline="") as summary,
        ):
            fields = "cpu faces edge fps trials slots before_p95 after_p95 reduction_pct before_max after_max before_fps after_fps before_skipped after_skipped before_under5 after_under5 before_under10 after_under10".split()
            writer = csv.DictWriter(summary, fields, lineterminator="\n")
            writer.writeheader()
            idx = 0
            for fps, slots, trials in [
                (0, args.frames, args.repeats),
                (30, args.slots, 1),
            ]:
                for faces, workers, edge in cases:
                    for group, cores in groups.items():
                        stats = {name: [] for name, _ in builds}
                        cpu = group + str(workers)
                        for trial in range(trials):
                            for name, lib in (
                                builds if (idx + trial) % 2 == 0 else builds[::-1]
                            ):
                                r = run_case(
                                    sources[faces],
                                    faces,
                                    cores[:workers],
                                    edge,
                                    fps,
                                    slots,
                                    lib,
                                )
                                if (
                                    r["all_106_frames"] != r["processed"]
                                    or r["mesh_ok"] != r["processed"] * faces
                                ):
                                    raise RuntimeError(
                                        "Incomplete observations or landmarks"
                                    )
                                r.update(build=name, cpu=cpu, trial=trial + 1)
                                stats[name].append(r)
                                print(json.dumps(r), file=raw, flush=True)
                        idx += 1
                        row = dict(
                            cpu=cpu,
                            faces=faces,
                            edge=edge,
                            fps=fps,
                            trials=trials,
                            slots=slots * trials,
                        )
                        for name, runs in stats.items():
                            row[name + "_p95"] = statistics.median(
                                r["wall_ms"][2] for r in runs
                            )
                            row[name + "_max"] = max(r["wall_ms"][4] for r in runs)
                            row[name + "_fps"] = statistics.median(
                                r["fps"] for r in runs
                            )
                            row[name + "_skipped"] = sum(r["skipped"] for r in runs)
                            row[name + "_under5"] = sum(
                                r["all_106_within_5ms"] for r in runs
                            )
                            row[name + "_under10"] = sum(
                                r["all_106_within_10ms"] for r in runs
                            )
                        row["reduction_pct"] = round(
                            100 * (1 - row["after_p95"] / row["before_p95"]), 2
                        )
                        writer.writerow(row)
                        summary.flush()
                        print(
                            cpu,
                            faces,
                            edge,
                            fps,
                            row["before_p95"],
                            row["after_p95"],
                            row["reduction_pct"],
                            flush=True,
                        )


if __name__ == "__main__":
    main()
