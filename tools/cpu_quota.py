"""Replay a 4K stream with Linux CPU affinity and CFS quotas. Local Docker only."""

import argparse
import csv
import json
import os
import subprocess
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
from benchmark import convert, digest
from fdsdk import MODES, ROOT
from fdsdk.fixtures import board

DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
EXE = ROOT / "build/fd_live_bench"
LIB = ROOT / "build/libfdsdk.so"
MODELS = [ROOT / "models/yunet.fd", ROOT / "models/mesh.fd"]
SHIFTS = [-12, 0, 12, 0]


def make_stream(path, faces=10):
    with path.open("wb") as stream:
        for dx in SHIFTS:
            img, _ = board(3840, 2160, faces, shift=(dx, 0))
            convert(img, "nv12").tofile(stream)


@contextmanager
def local_image(raw):
    # Only the benchmark, runtime dependencies, test input and SDK weights.
    # No network pulls, host directory mounts or persistent container.
    libs = subprocess.check_output(["ldd", EXE], text=True).split()
    with tempfile.TemporaryFile() as blob:
        with tarfile.open(fileobj=blob, mode="w", dereference=True) as tar:
            for path in [EXE, LIB, *MODELS, raw]:
                tar.add(path, "app/" + path.name)
            for path in libs:
                if path.startswith(("/lib/", "/lib64/", "/usr/lib/")):
                    tar.add(path, path.lstrip("/"))
        blob.seek(0)
        image = subprocess.check_output(
            DOCKER + ["image", "import", "--message", "fdsdk-" + uuid.uuid4().hex, "-"],
            stdin=blob,
            text=True,
        ).strip()
    try:
        yield image
    finally:
        subprocess.run(
            DOCKER + ["image", "rm", image], check=True, stdout=subprocess.DEVNULL
        )


def run(image, label, cpu, pct, profile, edge, mesh, slots, fps):
    period, quota = (10000, pct * 100) if pct < 100 else (100000, -1)
    with tempfile.TemporaryDirectory() as tmp:
        cid = Path(tmp) / "cid"
        cmd = DOCKER + [
            "run",
            "--cidfile",
            str(cid),
            "--rm",
            "--pull=never",
            "--network=none",
            "--cap-drop=ALL",
            "--read-only",
            "--security-opt=no-new-privileges",
            f"--user={os.getuid()}:{os.getgid()}",
            f"--cpuset-cpus={cpu}",
            "--env",
            "LD_LIBRARY_PATH=/app",
        ]
        if pct < 100:
            cmd += [f"--cpu-period={period}", f"--cpu-quota={quota}"]
        cmd += [
            image,
            "/app/fd_live_bench",
            "/app/yunet.fd",
            "/app/mesh.fd",
            "/app/input.nv12",
            "3840",
            "2160",
            str(MODES.index(profile)),
            str(edge),
            str(slots),
            str(fps),
            str(mesh),
            "1",
            str(mesh if mesh == 10 else 0),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            actual = None
            while proc.poll() is None:
                if cid.is_file():
                    key = cid.read_text().strip()
                    if len(key) == 64:
                        group = Path("/sys/fs/cgroup/cpu/docker") / key
                        try:
                            actual = tuple(
                                int((group / f"cpu.cfs_{key}_us").read_text())
                                for key in ("period", "quota")
                            )
                            if actual == (period, quota):
                                break
                        except FileNotFoundError:
                            pass
                time.sleep(0.02)
            data = proc.communicate()[0]
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        result = json.loads(data)
        if (
            actual != (period, quota)
            or result["allowed_cpus"] != 1
            or result["last_cpu"] != cpu
        ):
            raise RuntimeError(
                f"Check cgroupfs v1 and CPU restrictions: {actual} vs {(period, quota)}"
            )
    result.update(
        cpu=label,
        cpu_limit_pct=pct,
        cfs_period_us=actual[0],
        cfs_quota_us=actual[1],
        profile=profile + str(edge),
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--performance", type=int, required=True)
    parser.add_argument("--efficiency", type=int, required=True)
    parser.add_argument("--slots", type=int, default=300)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/cpu")
    parser.add_argument("--save-input", type=Path)
    parser.add_argument(
        "--all-106",
        action="store_true",
        help="Only measure all 10 faces with a 10 ms deadline at 30 fps on one E-core",
    )
    args = parser.parse_args()
    if (
        not {args.performance, args.efficiency} <= os.sched_getaffinity(0)
        or args.performance == args.efficiency
        or args.slots < 1
    ):
        parser.error("Select two distinct available CPU IDs and positive slots")
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for pct in [100, 50, 25]:
        cases.append(("E1", args.efficiency, pct, "fast", 320, 0, args.slots, 0))
    for mode, edge in [("fast", 320), ("fast", 480), ("adaptive", 320)]:
        for label, cpu, pct in [
            ("P1", args.performance, 100),
            ("E1", args.efficiency, 100),
            ("E1", args.efficiency, 50),
            ("E1", args.efficiency, 25),
        ]:
            cases.append((label, cpu, pct, mode, edge, 0, args.slots, 30))
    for dense in [1, 10]:
        for label, cpu in [("P1", args.performance), ("E1", args.efficiency)]:
            cases.append((label, cpu, 100, "fast", 320, dense, args.slots, 30))
    if args.all_106:
        cases = [
            ("E1", args.efficiency, pct, "fast", 320, 10, args.slots, 30)
            for pct in [100, 50, 25]
        ]
    fields = "cpu last_cpu cpu_limit_pct profile fps_target requested_mesh_faces processed skipped late fps cpu_one_core_pct count_min count_max mesh_calls mesh_ok extra_pass_frames".split()
    if args.all_106:
        fields += "all_106_frames wall_over_5ms arrival_over_5ms all_106_within_5ms wall_over_10ms arrival_over_10ms all_106_within_10ms failed_slots".split()
    times = ["detect", "landmarks", "wall", "arrival"]
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "input.nv12"
        make_stream(raw)
        if args.save_input:
            args.save_input.write_bytes(raw.read_bytes())
        meta = dict(
            sha256={p.name: digest(p) for p in [EXE, LIB, *MODELS, raw]},
            shift_px=SHIFTS,
            faces=10,
            input="3840x2160 NV12",
            docker=subprocess.check_output(
                DOCKER
                + [
                    "info",
                    "--format",
                    "{{.ServerVersion}} {{.CgroupDriver}} v{{.CgroupVersion}}",
                ],
                text=True,
            ).strip(),
        )
        (args.out / "quota-environment.json").write_text(
            json.dumps(meta, indent=2) + "\n"
        )
        with (
            local_image(raw) as image,
            (args.out / "quota.jsonl").open("w") as log,
            (args.out / "quota.csv").open("w", newline="") as csvfile,
        ):
            writer = csv.DictWriter(
                csvfile,
                fieldnames=fields
                + [f"{t}_{q}_ms" for t in times for q in ["p50", "p95", "p99", "max"]],
                lineterminator="\n",
            )
            writer.writeheader()
            for case in cases:
                result = run(image, *case)
                print(json.dumps(result), file=log, flush=True)
                row = {field: result[field] for field in fields}
                for t in times:
                    for i, stat in enumerate(result["quantiles"][1:], 1):
                        row[f"{t}_{stat}_ms"] = result[t + "_ms"][i]
                writer.writerow(row)
                csvfile.flush()
                print(
                    *case,
                    "fps",
                    row["fps"],
                    "p95",
                    row["arrival_p95_ms"],
                    "skipped",
                    row["skipped"],
                    "late",
                    row["late"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
