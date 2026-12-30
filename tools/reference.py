"""Compare converted graphs to their source tensors, then measure CPU controls."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

from ai_edge_litert.interpreter import Interpreter
import cv2
import numpy as np
import onnx
import onnxruntime as ort

from fdsdk import Detector, Mesh, ROOT
from fdsdk.fixtures import portrait


def quantiles(times):
    return dict(
        zip(
            ("mean", "p50", "p95", "p99"),
            np.round([np.mean(times), *np.percentile(times, [50, 95, 99])], 6).tolist(),
        )
    )


def measure(fn, n):
    for _ in range(100):
        fn()
    times = []
    for _ in range(n):
        start = perf_counter_ns()
        output = fn()
        times.append((perf_counter_ns() - start) / 1e6)
    return output, quantiles(times)


def check_yunet(w, h, n, exe):
    a = (
        (np.arange(h * w * 3, dtype=np.int32) * 37 % 256)
        .astype("f")
        .reshape(1, h, w, 3)
    )
    blob = np.ascontiguousarray(a.transpose(0, 3, 1, 2))
    model = ROOT / ".cache/yunet.onnx"
    config = onnx.load(model)
    del config.graph.value_info[:]
    for dim, value in zip(config.graph.input[0].type.tensor_type.shape.dim, blob.shape):
        dim.dim_value = value
    for node in config.graph.output:
        level = int(node.name.split("_")[-1])
        node.type.tensor_type.shape.dim[1].dim_value = w * h // (level * level)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        config.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [
        f"{head}_{stride}"
        for stride in (8, 16, 32)
        for head in ("cls", "obj", "bbox", "kps")
    ]

    def stack(outputs):
        return np.vstack(
            [np.concatenate(outputs[i : i + 4], axis=-1)[0] for i in range(0, 12, 4)]
        )

    ort_out, ort_time = measure(lambda: session.run(names, {"input": blob}), n)
    net = cv2.dnn.readNetFromONNX(str(model))
    net.setInput(blob)
    cv_out, cv_time = measure(lambda: net.forward(names), n)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "raw.f32"
        values = subprocess.check_output(
            [str(exe), str(ROOT / "models/yunet.fd"), str(w), str(h), str(path), str(n)]
        )
        native = np.fromfile(path, dtype="<f4").reshape(-1, 16)
        native_time = quantiles(np.fromstring(values, sep=" "))
    native[:, :2] = 1 / (1 + np.exp(-native[:, :2]))
    errors = [float(np.max(np.abs(stack(out) - native))) for out in (ort_out, cv_out)]
    if not max(errors) < 1e-4:
        raise AssertionError(f"graph parity failed at {w}x{h} with errors {errors}")
    return dict(
        model="YuNet",
        shape=[w, h],
        values=native.size,
        onnxruntime=ort_time,
        opencv=cv_time,
        native=native_time,
        max_abs_vs_ort=errors[0],
        max_abs_vs_opencv=errors[1],
    )


def aligned(frame, face):
    # Independent NumPy implementation of the rotation-aligned RGB crop.
    x, y, w, h = np.array(face.xywh, dtype=np.float32)
    p = np.array(face.points, dtype=np.float32)
    angle = np.arctan2(p[3] - p[1], p[2] - p[0])
    a, b = np.cos(angle), np.sin(angle)
    scale = np.float32(1.5 * max(w, h) / 256)

    def project(u, v):
        u, v = u - 128, v - 128
        return (
            x + w / 2 + scale * (u * a - v * b),
            y + h / 2 + scale * (u * b + v * a),
        )

    v, u = np.mgrid[:256, :256].astype("f") + 0.5
    px, py = project(u, v)
    px = (px - 0.5).clip(0, frame.shape[1] - 1)
    py = (py - 0.5).clip(0, frame.shape[0] - 1)
    i, j = px.astype(int), py.astype(int)
    ix, jy = (
        np.minimum(i + 1, frame.shape[1] - 1),
        np.minimum(j + 1, frame.shape[0] - 1),
    )
    fx, fy = (px - i)[..., None].astype("f"), (py - j)[..., None].astype("f")
    rgb = frame[:, :, ::-1].astype("f")
    top = rgb[j, i] + (rgb[j, ix] - rgb[j, i]) * fx
    bot = rgb[jy, i] + (rgb[jy, ix] - rgb[jy, i]) * fx
    return ((top + (bot - top) * fy) / 255)[None], project


def interpreter(name, blob):
    engine = Interpreter(model_path=str(ROOT / f".cache/{name}.tflite"), num_threads=1)
    engine.allocate_tensors()
    engine.set_tensor(engine.get_input_details()[0]["index"], blob)
    return engine


def check_mesh(n):
    frame = portrait()
    with Detector("fast") as detector, Mesh() as mesh:
        f = detector.detect(frame).faces[0]
        crop, project = aligned(frame, f)
        engine = interpreter("mesh", crop)
        _, runtime = measure(engine.invoke, n)
        expected = engine.get_tensor(engine.get_output_details()[0]["index"]).reshape(
            -1, 3
        )
        with open(ROOT / "models/landmark-map.csv") as file:
            indices = [int(r["mesh_v2_index"]) for r in csv.DictReader(file)]
        points = np.stack(project(*expected[indices, :2].T), axis=1)
        timing = {}
        errors = {}
        for count in (106, 240, 280):
            out, times = measure(lambda: mesh.predict(frame, f, count), n)
            errors[count] = float(np.max(np.abs(out.xy - points[:count])))
            timing[count] = times
            if not errors[count] < 0.005:
                raise AssertionError("landmark mapping or projection error")
        return dict(
            model="Mesh V2",
            shape=[256, 256],
            litert_invoke=runtime,
            native_crop_to_output=timing,
            max_abs_pixels=errors,
            workspace_and_weights=mesh.memory,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/fd_raw")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(
        json.dumps(
            dict(
                warmup=100,
                frames=args.frames,
                unit="ms",
                cpu_threads=1,
                opencv=cv2.__version__,
                onnxruntime=ort.__version__,
            )
        ),
        flush=True,
    )
    for w, h in ((320, 192), (320, 320), (640, 640)):
        print(json.dumps(check_yunet(w, h, args.frames, args.exe)), flush=True)
    print(json.dumps(check_mesh(args.frames)), flush=True)
    blaze = interpreter(
        "blaze",
        cv2.resize(portrait(), (128, 128))[None, :, :, ::-1].astype("f") / 127.5 - 1,
    )
    _, timing = measure(blaze.invoke, args.frames)
    print(
        json.dumps(
            dict(model="BlazeFace short-range", shape=[128, 128], litert_invoke=timing)
        )
    )


if __name__ == "__main__":
    main()
