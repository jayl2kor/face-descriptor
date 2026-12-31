"""CPU-only, two physical cores, no catch-up drops, strict ten millisecond budget."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import cv2
import numpy as np

from benchmark import convert, digest
from cpu_quota import EXE, LIB, MODELS, SHIFTS
from fdsdk import ROOT
from fdsdk.fixtures import board, portrait


def scene(width, height, count, layout, dx):
    if layout == "regular":
        return board(width, height, count, shift=(dx, 0))
    if layout == "large":
        size = height - 32
        sizes = [size]
    else:
        sizes = [
            round(height * (0.09 if layout == "small" or j % 2 else 0.31))
            for j in range(count)
        ]
    img = np.full((height, width, 3), 87, np.uint8)
    boxes = []
    for i, side in enumerate(sizes):
        x = (
            (width - side) // 2
            if count == 1
            else round((i % 5 + 0.5) * width / 5 - side / 2)
        )
        x += dx
        y = (
            (height - side) // 2
            if count == 1
            else round((i // 5 + 0.5) * height / 2 - side / 2)
        )
        img[y : y + side, x : x + side] = cv2.resize(
            portrait()[16:208, 128:320], (side, side), interpolation=cv2.INTER_LINEAR
        )
        boxes.append(
            [
                x + 49 * side / 192,
                y + 46 * side / 192,
                96 * side / 192,
                115 * side / 192,
            ]
        )
    return img, boxes


def cases(baseline):
    for width in (3840, 1920):
        for faces in (1, 2, 5, 10):
            if baseline and width == 1920 and faces != 10:
                continue
            for edge in (320, 480):
                if baseline and edge == 480 and faces != 10:
                    continue
                for fps in (0, 30):
                    yield width, faces, "regular", edge, fps, True
    if not baseline:
        for layout, count in (
            ("large", 1),
            ("small", 10),
            ("mixed", 10),
            ("regular", 10),
        ):
            for edge in (320, 480):
                yield 3840, count, layout, edge, 0, False


def check(r, ids):
    n = r["slots"]
    if (
        r["allowed_cpus"] != 2
        or r["last_cpu"] not in ids
        or r["workers"] != 2
        or not r["process_every_frame"]
        or r["skipped"]
        or r["processed"] != n
        or r["mesh_ok"] > r["mesh_calls"]
        or r["all_106_frames"] > n
        or r["all_106_within_10ms"] > r["all_106_frames"]
        or r["failed_slots"] != n - r["all_106_within_10ms"]
        or r["failed_slots"] < r["arrival_over_10ms"]
        or r["wall_over_10ms"] > r["arrival_over_10ms"]
        or r["sdk_bytes"] != r["mesh_bytes"] + r["engine_bytes"]
        or r["memory_limit_bytes"] != 4_000_000
        or not r["all_106_within_10ms"]
        <= r["all_landmarks_within_10ms"]
        <= r["all_106_frames"]
        or r["landmarks_over_10ms"] > r["wall_over_10ms"]
        or r["landmarks_and_memory_pass"]
        != (
            r["first_complete"]
            and r["first_landmarks_ms"] <= 10
            and r["all_landmarks_within_10ms"] == n
            and r["sdk_bytes"] <= 4_000_000
        )
    ):
        raise RuntimeError(f"Invalid replay accounting or affinity: {r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cores", required=True, help="Two physical Linux cores, e.g. 14,12"
    )
    p.add_argument("--out", type=Path, default=ROOT / "runs/two-core")
    p.add_argument("--library", type=Path, default=LIB)
    p.add_argument("--slots", type=int, default=300)
    p.add_argument("--soak", type=int, default=1800, help="Additional 30 fps slots")
    p.add_argument("--baseline", action="store_true", help="Smaller comparison matrix")
    p.add_argument("--enforce", action="store_true")
    p.add_argument(
        "--pin-workers",
        action="store_true",
        help="Bind the caller and worker to distinct CPUs within the selected pair",
    )
    p.add_argument(
        "--enforce-landmarks",
        action="store_true",
        help="Require the first call and every subsequent full landmark batch within 10 ms, and at most 4 MB combined",
    )
    p.add_argument(
        "--ten-faces",
        action="store_true",
        help="Run only 4K moving ten-face replays at both 320 and 480",
    )
    args = p.parse_args()
    ids = list(map(int, args.cores.split(",")))
    if (
        len(set(ids)) != 2
        or len(ids) != 2
        or not set(ids) <= os.sched_getaffinity(0)
        or args.slots < 1
        or args.soak < 0
        or not args.library.is_file()
        or args.library.name != "libfdsdk.so"
    ):
        p.error(
            "Specify two distinct available cores, a built libfdsdk.so, and valid sample counts"
        )
    cpu = Path("/sys/devices/system/cpu")
    siblings = [
        (cpu / f"cpu{i}/topology/thread_siblings_list").read_text().strip() for i in ids
    ]
    if siblings[0] == siblings[1]:
        p.error("Do not select SMT siblings of one physical core")
    cv2.setNumThreads(1)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(args.library.resolve().parent))
    env["FD_REPLAY_PIN_WORKERS"] = "1" if args.pin_workers else "0"
    meta = dict(
        affinity=ids,
        pin_workers=args.pin_workers,
        siblings=siblings,
        platform=platform.platform(),
        cpu=next(
            (
                x.split(":", 1)[-1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            None,
        ),
        shifts=SHIFTS,
        sha256={f.name: digest(f) for f in [args.library, EXE, *MODELS]},
    )
    (out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    cols = "scene width expected_faces edge fps_target slots processed skipped late predicted_frames count_min count_max mesh_ok all_106_frames all_106_within_10ms failed_slots wall_over_10ms arrival_over_10ms first_call_ms fps cpu_one_core_pct engine_bytes mesh_bytes sdk_bytes paired_workspace first_complete first_landmarks_ms landmarks_over_10ms all_landmarks_within_10ms landmarks_and_memory_pass".split()
    timings = ("detect", "landmarks", "wall", "arrival")
    failed = False
    failed_landmarks = False
    plans = [(*case, args.slots) for case in cases(args.baseline)]
    if args.ten_faces:
        plans = [
            case for case in plans if case[:3] == (3840, 10, "regular") and case[5]
        ]
    if args.soak and not args.baseline:
        plans.append((3840, 10, "regular", 320, 30, True, args.soak))
    with (
        tempfile.TemporaryDirectory() as tmp,
        (out / "results.jsonl").open("w") as stream,
        (out / "results.csv").open("w", newline="") as summary,
    ):
        writer = csv.DictWriter(
            summary,
            cols
            + [
                f"{k}_{s}"
                for k in timings
                for s in ("mean", "p50", "p95", "p99", "max")
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for w, faces, layout, edge, fps, moving, n in plans:
            h = w * 9 // 16
            name = f"{layout}-{'motion' if moving else 'still'}"
            path = Path(tmp) / f"{name}-{w}-{faces}.nv12"
            if not path.exists():
                with path.open("wb") as raw:
                    for dx in SHIFTS if moving else [0]:
                        img, _ = scene(w, h, faces, layout, dx)
                        convert(img, "nv12").tofile(raw)
            command = [
                "taskset",
                "-c",
                args.cores,
                EXE,
                *MODELS,
                path,
                w,
                h,
                0,
                edge,
                n,
                fps,
                10,
                2,
                faces,
                "every",
            ]
            r = json.loads(subprocess.check_output(list(map(str, command)), env=env))
            check(r, ids)
            if args.pin_workers and (
                {r["pinned_caller"], r["pinned_worker"]} != set(ids)
                or r["last_cpu"] != r["pinned_caller"]
            ):
                raise RuntimeError("Worker CPU placement differs from requested pair")
            r.update(scene=name, raw_sha256=digest(path))
            print(json.dumps(r), file=stream, flush=True)
            row = {k: r[k] for k in cols}
            for key in timings:
                row.update(
                    {f"{key}_{q}": v for q, v in zip(r["quantiles"], r[key + "_ms"])}
                )
            writer.writerow(row)
            summary.flush()
            failed |= (
                r["failed_slots"] != 0
                or r["first_call_ms"] > 10
                or not r["first_complete"]
            )
            failed_landmarks |= not r["landmarks_and_memory_pass"]
            print(
                w,
                faces,
                name,
                edge,
                fps,
                n,
                round(row["wall_p95"], 2),
                r["failed_slots"],
                flush=True,
            )
    if failed_landmarks and args.enforce_landmarks:
        raise SystemExit("Missing or late landmarks, or SDK allocations over 4 MB")
    if failed and args.enforce:
        raise SystemExit("Incomplete or late 106-point result")


if __name__ == "__main__":
    main()
