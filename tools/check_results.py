"""A local performance regression check. It does not certify mobile performance."""

from pathlib import Path
import argparse
import csv
import json
from fdsdk import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--mode", choices=["fast", "close", "adaptive", "balanced"], default="fast"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Require 5x1000, all native fast paths and quality reports",
    )
    args = parser.parse_args()
    root = args.results
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    models = sum(
        (ROOT / "models" / name).stat().st_size for name in ("yunet.fd", "mesh.fd")
    )
    check(models <= 2_000_000, "model bytes")
    with (root / "native.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["name"] == args.mode]
    for height in (1080, 2160):
        for fmt in ("bgr", "nv12") if args.full else ("bgr",):
            check(
                any(
                    int(r["height"]) == height
                    and r["format"] == fmt
                    and int(r["faces"]) == 10
                    for r in cases
                ),
                f"missing {height} {fmt} 10",
            )
    for row in cases:
        name = "-".join(row[key] for key in ("name", "height", "format", "faces"))
        if args.full:
            check(
                int(row["repeats"]) >= 5 and int(row["frames"]) >= 5000,
                name + " sample size",
            )
        expected = min(int(row["faces"]), 10)
        check(
            int(row["min_count"]) == int(row["max_count"]) == expected, name + " count"
        )
        check(int(row["predicted"]) == 0, name + " prediction")
        check(
            int(row["overflow"])
            == (int(row["frames"]) if int(row["faces"]) > 10 else 0),
            name + " overflow",
        )
        for metric, target in (("inference", 2), ("track", 1), ("wall", 5)):
            check(float(row[metric + "_p95_max_ms"]) <= target, name + " " + metric)
        check(int(row["engine_bytes"]) <= 10_000_000, name + " engine memory")
    if args.full:
        with (root / "groups.csv").open() as f:
            photos = [r for r in csv.DictReader(f) if r["name"] == "accurate"]
        check(
            len(photos) == 3
            and sum(int(r["tp"]) for r in photos) == 28
            and not any(int(r["fp"]) for r in photos),
            "group-photo diagnostic",
        )
        for file in ("video.jsonl", "group-video-35.jsonl"):
            video = [
                json.loads(line) for line in (root / file).read_text().splitlines()
            ]
            adaptive = [row for row in video if row["name"] == "adaptive"]
            check(
                len(adaptive) == 1
                and adaptive[0]["exposed_95"] == 0
                and adaptive[0]["blackouts"] == 0,
                "adaptive coverage " + file,
            )
    print(
        json.dumps(
            dict(
                scope="local regression",
                mode=args.mode,
                cases=len(cases),
                model_bytes=models,
                failures=failures,
            ),
            indent=2,
        )
    )
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
