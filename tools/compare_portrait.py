"""Interleave two CPU builds on the same frame, counterbalancing which runs first."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import numpy as np

from fdsdk import Detector, Mesh, ROOT


def run(args, width, edge):
    height = width * 16 // 9
    path = args.inputs / f"input-{width}.nv12"
    data = np.fromfile(path, np.uint8).reshape(4, height * 3 // 2, width)
    frames = [(p[:height], p[height:]) for p in data]
    caller, worker = sorted(os.sched_getaffinity(0))
    order = (0, 1, 1, 0, 1, 0, 0, 1)
    recorded = np.zeros((2, args.frames, 3))
    with ExitStack() as stack:
        models = []
        for lib, filename in ((args.base, "mesh.fd"), (args.next, "mesh-192.fd")):
            os.environ["FDSDK_LIB"] = str(lib.resolve())
            os.sched_setaffinity(0, {worker})
            detector = stack.enter_context(Detector("fast", input_long=edge))
            mesh = stack.enter_context(
                Mesh(ROOT / "models" / filename, workers=2, detector=detector)
            )
            models.append((detector, mesh))
            assert detector.memory + mesh.memory <= 4_000_000
        os.sched_setaffinity(0, {caller})
        for i in range(-20, args.frames):
            if i == 0:
                for detector, _ in models:
                    detector.reset()
                time.sleep(0.05)
                start = time.perf_counter_ns()
            if i >= 0:
                wait = start + i * 1_000_000_000 // 30 - time.perf_counter_ns()
                if wait > 0:
                    time.sleep(wait * 1e-9)
            image = frames[i % 4]
            stamp = (i if i >= 0 else i + 20) * 1_000_000 // 30
            first = order[i % 8]
            for j in (first, 1 - first):
                detector, mesh = models[j]
                t0 = time.perf_counter_ns()
                result = detector.detect(image, stamp, "nv12")
                t1 = time.perf_counter_ns()
                points = mesh.predict_batch(image, result, 106, "nv12")
                t2 = time.perf_counter_ns()
                assert result.available == result.count == 1 and not result.flags & ~2
                assert (
                    points[0].count == 106
                    and result.faces[0].last_detection_us == stamp
                )
                if i >= 0:
                    recorded[j, i] = [t1 - t0, t2 - t1, t2 - t0]
    os.sched_setaffinity(0, {caller, worker})

    def stats(a):
        values = a * 1e-6
        return np.round(
            [values.mean(), *np.percentile(values, [50, 95, 99]), values.max()], 6
        ).tolist()

    first_indices = np.resize(order, args.frames)
    for j, name in enumerate(("base", "next")):
        values = recorded[j]
        print(
            json.dumps(
                dict(
                    width=width,
                    height=height,
                    edge=edge,
                    build=name,
                    frames=len(values),
                    fps=30,
                    caller=caller,
                    worker=worker,
                    quantiles=["mean", "p50", "p95", "p99", "max"],
                    wall_ms=stats(values[:, 2]),
                    detect_ms=stats(values[:, 0]),
                    landmarks_ms=stats(values[:, 1]),
                    first_ms=stats(values[first_indices == j, 2]),
                    second_ms=stats(values[first_indices != j, 2]),
                    wall_over_10ms=int((values[:, 2] > 10_000_000).sum()),
                ),
                separators=(",", ":"),
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "next", "inputs"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 2 or args.frames < 8 or args.frames % 8:
        parser.error(
            "Use two physical cores via taskset and a positive multiple of eight frames"
        )
    for width in (720, 1080, 360):
        for edge in (224, 320, 480):
            run(args, width, edge)
