"""Verify the published .8/.9 host replays and print paired P50 ratios."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


BUILDS = ("previous", "current")
EDGES = {"previous": "LITE_80", "current": "LITE_64"}
# Number of independent input conditions, repetitions and frames in each run.
CASES = {
    "compare": (12, 4, 600),
    "paced": (6, 1, 300),
    "paced-720-repeat": (2, 4, 150),
    "sizes": (18, 1, 600),
    "paired-30fps": (6, 1, 304),
    "rotations-30fps": (24, 1, 304),
}


def require(condition, where):
    if not condition:
        raise ValueError(f"Inconsistent or incomplete results in {where}")


def verify(path, conditions, repeats, slots):
    paired = path.stem.endswith("-30fps")
    groups = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        build = row["build"]
        width, people = row["width"], row["expected_faces"]
        fmt, edge = row.get("input_format", "NV12"), row.get("edge", 96)
        angle = row.get("rotation", 0)
        key = (width, people, fmt, edge, angle)
        where = (path.name, key, build)
        require(build in BUILDS and people in (1, 2), where)
        require(width in (360, 720, 1080), where)
        if path.stem == "paced-720-repeat":
            require(width == 720, where)
        require(
            fmt in (("NV12", "RGBA") if path.stem == "compare" else ("NV12",)), where
        )
        require(edge in ((224, 320, 480) if path.stem == "sizes" else (96,)), where)
        rotations = (0, 90, 180, 270) if path.stem == "rotations-30fps" else (0,)
        require(angle in rotations, where)
        if paired:
            require(row["complete_frames"] == slots and row["fps"] == 30, where)
            value = row["wall_ms"]["p50"]
        else:
            require(row["workers"] == row["allowed_cpus"] == 1, where)
            require(
                row["hold_frames"] == row["skipped"] == row["predicted_frames"] == 0,
                where,
            )
            require(row["process_every_frame"] and row["first_complete"], where)
            require(
                row["processed"] == row["slots"] == row["all_106_frames"] == slots,
                where,
            )
            require(
                row["mesh_ok"] == slots * people
                and row["landmark_model"] == EDGES[build],
                where,
            )
            require(row["count_min"] == row["count_max"] == people, where)
            require(
                row["fps_target"] == (30 if path.stem.startswith("paced") else 0), where
            )
            require(0 < row["sdk_bytes"] <= 4_000_000, where)
            value = row["wall_ms"][1]
        require(math.isfinite(value) and value > 0, where)
        run = build, row.get("round", 1)
        require(run not in groups[key], where)
        groups[key][run] = value

    require(len(groups) == conditions, path)
    ratios = []
    for key, values in sorted(groups.items()):
        expected = {(b, r) for b in BUILDS for r in range(1, repeats + 1)}
        require(values.keys() == expected, (path.name, key))
        a, b = [
            median(v for (name, _), v in values.items() if name == version)
            for version in BUILDS
        ]
        ratios.append(b / a)
    print(
        f"{path.stem:18} {len(ratios):2} cases  {min(ratios):.1%} to {max(ratios):.1%}"
    )
    return ratios


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "benchmarks/compact64",
    )
    p.add_argument(
        "--target",
        type=float,
        default=2 / 3,
        help="Maximum current/previous P50 at the default preset",
    )
    args = p.parse_args()
    failed = []
    for name, spec in CASES.items():
        ratios = verify(args.folder / f"{name}.jsonl", *spec)
        if name != "sizes" and max(ratios) > args.target:
            failed.append(name)
    if failed:
        raise SystemExit("Above target: " + ", ".join(failed))
