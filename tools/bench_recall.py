"""Measure identical SDK workloads with two landmark models on a single pinned CPU."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2

from fdsdk import ROOT
from recall_106 import scenes


def compare(
    args,
    out,
    inputs,
    width,
    expected,
    fmt,
    edge,
    slots,
    fps,
    rep,
    *,
    height=None,
    **labels,
):
    builds = [
        ("previous", args.previous, args.previous_model),
        ("current", args.current, args.current_model),
    ]
    if not (rep + expected + width // 360) % 2:
        builds.reverse()
    for name, library, model in builds:
        command = [
            args.current / "fd_live_bench",
            ROOT / "models/yunet.fd",
            model,
            inputs,
            str(width),
            str(width * 16 // 9 if height is None else height),
            "0",
            str(edge),
            str(slots),
            str(fps),
            "10",
            "1",
            str(expected),
            "every",
            fmt,
        ]
        result = json.loads(
            subprocess.check_output(
                command, env={**os.environ, "LD_LIBRARY_PATH": str(library.resolve())}
            )
        )
        if result["allowed_cpus"] != 1 or result["workers"] != 1:
            raise ValueError("Run with taskset on one CPU")
        if (
            result["skipped"]
            or result["predicted_frames"]
            or result["hold_frames"]
            or result["slots"] != slots
        ):
            raise ValueError("Expected all frames with no prediction")
        if not labels and result["all_106_frames"] != slots:
            raise ValueError(f"Incomplete standard replay for {inputs}")
        print(
            json.dumps(
                dict(build=name, round=rep + 1, **labels, **result),
                separators=(",", ":"),
            ),
            file=out,
            flush=True,
        )


def standard(args):
    for name, widths, edges, reps, frames, fps, formats in [
        ("compare", [720, 1080, 360], [96], 4, 600, 0, ["nv12", "rgba"]),
        ("sizes", [720, 1080, 360], [224, 320, 480], 1, 600, 0, ["nv12"]),
        ("paced", [720, 1080, 360], [96], 1, 300, 30, ["nv12"]),
        ("paced-720-repeat", [720], [96], 4, 150, 30, ["nv12"]),
    ]:
        with (args.output / (name + ".jsonl")).open("w") as stream:
            for rep in range(reps):
                for fmt in formats:
                    for width in widths:
                        for n, stem in [(1, "input"), (2, "duo")]:
                            path = args.inputs / f"{stem}-{width}.nv12"
                            for edge in edges:
                                compare(
                                    args,
                                    stream,
                                    path,
                                    width,
                                    n,
                                    fmt,
                                    edge,
                                    frames,
                                    fps,
                                    rep,
                                )


def stress(args):
    # Same 20 subjects per condition, eight frames per subject. Keep misses
    # in the report because computing fewer landmark sets changes total time.
    width = 720
    with (
        TemporaryDirectory() as folder,
        (args.output / "stress.jsonl").open("w") as out,
    ):
        with ExitStack() as stack:
            files = {}
            for name, p, i, frame, targets in scenes(width):
                if name not in ("single", "pair") or p not in (10, 25, 35):
                    continue
                case = name, p, len(targets)
                if case not in files:
                    path = Path(folder) / f"{name}-{p}.nv12"
                    files[case] = stack.enter_context(path.open("wb"))
                for plane in frame:
                    plane.tofile(files[case])
        for (name, p, n), stream in files.items():
            for rep in range(2):
                compare(
                    args,
                    out,
                    stream.name,
                    width,
                    n,
                    "nv12",
                    96,
                    640,
                    0,
                    rep,
                    case=name,
                    face_width_pct=p,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "previous", type=Path, help="Directory with the previous libfdsdk.so"
    )
    parser.add_argument("previous_model", type=Path)
    parser.add_argument(
        "--current-model", type=Path, default=ROOT / "models/mesh-64.fd"
    )
    parser.add_argument(
        "inputs", type=Path, help="Directory with the Android NV12 inputs"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/compact64")
    parser.add_argument("--current", type=Path, default=ROOT / "build-clang")
    parser.add_argument("--stress-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if not args.stress_only:
        standard(args)
    stress(args)
