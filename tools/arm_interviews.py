"""Replay 720p NV12 interviews under QEMU. No emulated timings are reported.

The 256px model on fixed, high resolution head crops is a comparison model,
not a manual annotation. Coordinates are compared only where all three runs
return 106 points and the boxes match at IoU >= 0.5.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

import cv2
import numpy as np

from arm_workload import digest
from fdsdk import ROOT, Detector, Mesh
from fdsdk.metrics import iou
from interview_106 import WINDOWS, layout, resize, source


def reference(raw, windows):
    rows = np.full((len(raw), len(windows), 216), np.nan)
    height = raw.shape[1] * 2 // 3
    with (
        Detector("fast", input_long=320, hold_frames=0) as d,
        Mesh(ROOT / "models/mesh.fd", workers=1, detector=d) as m,
    ):
        for j, (x, y, right, bottom) in enumerate(windows):
            # Use the same fixed rectangle for the whole clip, independent
            # of the mobile detections. Keep chroma aligned on both axes.
            left, top = max(0, x - 48), max(0, y - 48)
            w = min(raw.shape[2], right + 48) - left
            h = min(height, bottom + 48) - top
            for i, frame in enumerate(raw):
                crop = resize(frame, (left, top, w, h), w, h)
                inside = [
                    f
                    for f in d.detect(crop, fmt="nv12")
                    if x <= left + f.x + 0.5 * f.width <= right
                    and y <= top + f.y + 0.5 * f.height <= bottom
                ]
                if not inside:
                    continue
                f = max(inside, key=lambda p: p.score)
                p = m.predict(crop, f, fmt="nv12")
                if p.count == 106:
                    rows[i, j, :4] = np.asarray(f.xywh) + [left, top, 0, 0]
                    rows[i, j, 4:] = (p.xy + [left, top]).ravel()
    return rows


def observe(args, files, stream, crop, w, h, ref):
    lib, mesh = files
    libs = f"{lib.parent.resolve()}:{args.sysroot.resolve()}/system/lib64"
    cmd = [
        args.qemu,
        "-cpu",
        args.cpu,
        "-L",
        args.sysroot,
        "-E",
        "LD_LIBRARY_PATH=" + libs,
        args.driver,
        ROOT / "models/yunet.fd",
        mesh,
        str(w),
        str(h),
    ]
    if lib.name != "libfdsdk.so":
        raise ValueError("Expected a directory containing libfdsdk.so for each build")
    stream.seek(0)
    data = subprocess.check_output(cmd, stdin=stream).splitlines()
    if len(data) != len(ref):
        raise ValueError("Truncated replay")
    x, y, cw, ch = crop
    map_scale = np.array([cw / w, ch / h])
    output = np.full_like(ref, np.nan)
    detected = complete = memory = 0
    for i, line in enumerate(data):
        row = json.loads(line)
        memory = max(memory, row["sdk_bytes"])
        observations = []
        for face in row["faces"]:
            coords = np.array(face).reshape(-1, 2) * map_scale
            coords[0] += [x, y]
            coords[2:] += [x, y]
            observations.append(coords.ravel())
        detected += len(observations)
        complete += sum(len(p) == 216 for p in observations)
        for j, r in enumerate(ref[i]):
            if not np.isfinite(r[0]) or not observations:
                continue
            overlap, k = max((iou(r[:4], p[:4]), k) for k, p in enumerate(observations))
            if overlap >= 0.5:
                p = observations.pop(k)
                output[i, j, : len(p)] = p
    metrics = dict(
        detected=detected,
        with_106=complete,
        sdk_bytes=memory,
        matched=int(np.isfinite(output[..., 0]).sum()),
        matched_with_106=int(np.isfinite(output[..., -1]).sum()),
    )
    return output, metrics


def compare(args, clip, case, raw, ref):
    crop, w, h = layout(clip, case, 720)
    with TemporaryFile() as stream:
        for frame in raw:
            for plane in resize(frame, crop, w, h):
                plane.tofile(stream)
        runs = [
            observe(args, files, stream, crop, w, h, ref)
            for files in (args.previous, args.current)
        ]
    common = np.isfinite(ref[..., -1])
    for obs, _ in runs:
        common &= np.isfinite(obs[..., -1])
    if not common.any():
        raise ValueError("No common observations")
    diag = np.linalg.norm(ref[common][:, 2:4], axis=1)
    for obs, metrics in runs:
        delta = (obs[common][:, 4:] - ref[common][:, 4:]).reshape(-1, 106, 2)
        err = np.linalg.norm(delta, axis=2).mean(1) * 100 / diag
        metrics.update(
            shift_pct=round(float(err.mean()), 5),
            shift_p95_pct=round(float(np.percentile(err, 95)), 5),
        )
    return dict(
        clip=clip,
        case=case,
        width=w,
        height=h,
        frames=len(raw),
        expected=len(raw) * len(WINDOWS[clip]),
        reference_with_106=int(np.isfinite(ref[..., -1]).sum()),
        common=int(common.sum()),
        previous=runs[0][1],
        current=runs[1][1],
    )


def run(args):
    pending = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for clip, windows in WINDOWS.items():
            raw = source(args.inputs, clip)
            ref = reference(raw, windows)
            cases = ["landscape"] if clip == "3check" else ["portrait"]
            if clip == "4check":
                cases += ["landscape", "landscape_zoom"]
            for case in cases:
                pending.append(pool.submit(compare, args, clip, case, raw, ref))
        results = [future.result() for future in pending]
    return dict(
        cpu=args.cpu,
        workers=1,
        hold_frames=0,
        edge=96,
        library_sha256=[digest(f[0]) for f in (args.previous, args.current)],
        model_sha256=[digest(f[1]) for f in (args.previous, args.current)],
        reference_sha256=digest(ROOT / "models/mesh.fd"),
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qemu", type=Path)
    p.add_argument("sysroot", type=Path)
    p.add_argument("driver", type=Path, help="observe_106.cpp built for Android ARM64")
    p.add_argument("inputs", type=Path, help="Raw clips used by interview_106.py")
    p.add_argument("--cpu", choices=["max", "cortex-a53"], required=True)
    p.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 7),
        default=1,
        help="Concurrent independent clips, one SDK worker per QEMU process",
    )
    for name in ("previous", "current"):
        p.add_argument(
            "--" + name, type=Path, nargs=2, metavar=("LIBRARY", "MESH"), required=True
        )
    cv2.setNumThreads(1)
    print(json.dumps(run(p.parse_args()), indent=2))
