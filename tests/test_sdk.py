import csv
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from fdsdk import Detector, Face, Mesh, ROOT, OVERFLOW, RESET, PREDICTION, PARTIAL_SCAN
from fdsdk.fixtures import board, portrait
from fdsdk.metrics import match, iou, evaluate_video, scores

cv2.setNumThreads(1)


@pytest.mark.parametrize(
    "mode", ["fast", "balanced", "close", "adaptive", "accurate", "photo"]
)
def test_image_independent(mode):
    im = portrait()
    with Detector(mode) as d:
        a = d.detect(im)
        assert a.count == 1 and a.faces[0].id == 0
        assert iou([177, 62, 96, 115], a.faces[0].xywh) > 0.65
        assert a.times.calls == 1 and d.memory < 10_000_000
        assert a.times.total_ms >= a.times.inference_ms > 0
        b = d.detect(im, 33333)
        d.detect(255 - im)
        c = d.detect(im, 66666)
        assert b.faces[0].id == c.faces[0].id != 0
        assert c.faces[0].last_detection_us == 66666


def test_format_stride_and_rotation():
    im = np.pad(portrait(), ((14, 14), (23, 105), (0, 0)), constant_values=70)
    h, w = im.shape[:2]
    with Detector("fast") as d:
        expected = d.detect(im).faces[0]
        for fmt, code in [
            ("bgra", cv2.COLOR_BGR2BGRA),
            ("rgba", cv2.COLOR_BGR2RGBA),
            ("rgb", cv2.COLOR_BGR2RGB),
        ]:
            arr = cv2.cvtColor(im, code)
            padded = np.pad(arr, ((0, 0), (0, 17), (0, 0)))[:, :w]
            np.testing.assert_allclose(
                d.detect(padded, fmt=fmt).faces[0].xywh, expected.xywh, atol=1e-4
            )
        for k in range(4):
            arr = np.ascontiguousarray(np.rot90(im, k))
            x, y, bw, bh = expected.xywh
            boxes = (
                [x, y, bw, bh],
                [y, w - x - bw, bh, bw],
                [w - x - bw, h - y - bh, bw, bh],
                [h - y - bh, x, bh, bw],
            )
            r = d.detect(arr, rotation=90 * k)
            assert r.count == 1
            np.testing.assert_allclose(r.faces[0].xywh, boxes[k], atol=0.01)
            raw = cv2.cvtColor(arr, cv2.COLOR_BGR2YUV_I420).ravel()
            hh, ww = arr.shape[:2]
            hw = ww * hh
            y = raw[:hw]
            u, v = (p.reshape(hh // 2, ww // 2) for p in np.split(raw[hw:], 2))
            y = np.pad(y.reshape(hh, ww), ((0, 0), (0, 5)))[:, :ww]
            for fmt, planes in [
                ("i420", (y, u, v)),
                ("nv12", (y, np.stack([u, v], axis=2))),
                ("nv21", (y, np.stack([v, u], axis=2).reshape(hh // 2, ww))),
            ]:
                result = d.detect(planes, fmt=fmt, rotation=90 * k)
                assert result.count == 1 and iou(boxes[k], result.faces[0].xywh) > 0.90


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
def test_ten_and_capacity(size):
    im, boxes = board(*size)
    with Detector("fast") as d:
        r = d.detect(im, 0)
        assert r.count == r.available == 10 and not r.flags & OVERFLOW
        assert len(match(dict(enumerate(boxes)), r)) == 10
        assert len({f.id for f in r}) == 10
        assert d.memory < 4_000_000
        im, _ = board(*size, 12)
        r = d.detect(im)
        assert r.count == 10 and r.available == 12 and r.flags & OVERFLOW
        assert not d.redact(im, r) and not im.any()
    with Detector("balanced", max_faces=12) as d:
        assert d.detect(board(*size, count=12)[0]).count == 12


def test_reset_recovery_and_misses():
    frame, _ = board(count=1)
    blank = np.full_like(frame, 87)
    with Detector("fast") as d:
        first = d.detect(frame, 0)
        original = first.faces[0].id
        assert first.flags & RESET
        for t in (33333, 66666):
            r = d.detect(blank, t)
            assert r.flags & PREDICTION and r.faces[0].last_detection_us == 0
            assert r.faces[0].source == 2 and r.faces[0].id == original
        assert d.detect(frame, 99999).faces[0].id == original
        for t in range(4, 7):
            r = d.detect(blank, t * 33333)
        assert r.count == 0
        a = d.detect(frame, 250000)
        assert a.faces[0].id != original
        assert d.detect(frame, 0).flags & RESET
        assert d.detect(frame, 900000).flags & RESET
        cut = d.detect(np.full_like(frame, 240), 933333)
        assert cut.count == 0 and cut.flags & RESET
        d.reset()
        assert d.detect(frame, 966666).flags & RESET


def test_options_and_partial_masking():
    with Detector("fast", min_face=300) as d:
        assert d.detect(portrait()).count == 0
    with Detector("fast", score=1.0) as d:
        assert d.detect(portrait()).count == 0
    with Detector("fast", tile_size=320, tile_budget=1) as d:
        im = portrait().copy()
        r = d.detect(im, 0)
        assert r.flags & PARTIAL_SCAN and r.times.calls == 2
        assert not d.redact(im, r) and not im.any()
        r = d.detect(portrait())
        assert not r.flags & PARTIAL_SCAN and r.times.calls == 5


def test_motion_and_roi():
    im, _ = board(count=1, side=48)
    blank = np.full_like(im, 87)
    for k in range(4):
        arr = np.ascontiguousarray(np.rot90(im, k))
        with Detector("adaptive") as d:
            r = d.detect(np.ascontiguousarray(np.rot90(blank, k)), 0, rotation=k * 90)
            assert r.times.calls == 2
            r = d.detect(arr, 33333, rotation=90 * k)
            assert r.count == 1 and r.faces[0].source == 4
            next_frame = d.detect(arr, 66666, rotation=90 * k)
            assert next_frame.count == 1 and next_frame.faces[0].source == 3
            assert next_frame.faces[0].id == r.faces[0].id


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_long": 130},
        {"score": float("nan")},
        {"max_faces": 65},
        {"tile_overlap": 0.9},
        {"motion_regions": 9},
        {"min_face": -1},
        {"hold_frames": 16},
        {"bad": "key"},
    ],
)
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        Detector(**kwargs)


def test_invalid_input_and_lifetime():
    with Detector("fast") as d:
        im = portrait()
        for frame in (im[:127], im[:, ::-1], im.astype("f"), im[:, ::2]):
            with pytest.raises(ValueError):
                d.detect(frame)
        with pytest.raises(ValueError):
            d.detect((im[:, :, 0],), fmt="nv12")
        with pytest.raises(ValueError):
            d.detect(im, rotation=30)
        with pytest.raises(ValueError):
            d.detect(im, -1)
        minimum = cv2.resize(im, (128, 128))
        assert d.detect(minimum).count == 1
        r = d.detect(im)
        bad = im.copy()
        r.faces[0].width = float("nan")
        assert not d.redact(bad, r) and not bad.any()
    d.close()
    with pytest.raises(ValueError):
        d.detect(im)


@pytest.mark.parametrize("name,engine", [("yunet", Detector), ("mesh", Mesh)])
def test_model_integrity(tmp_path, name, engine):
    blob = (ROOT / f"models/{name}.fd").read_bytes()
    path = tmp_path / "weights.fd"
    for contents in [
        b"",
        blob[:-1],
        blob + b"0",
        blob[:128] + bytes([blob[128] ^ 1]) + blob[129:],
    ]:
        path.write_bytes(contents)
        with pytest.raises(ValueError):
            engine(model=path)


def test_mesh_mapping_and_mask():
    im = portrait()
    with Detector("balanced") as d, Mesh() as mesh:
        r = d.detect(im)
        face = r.faces[0]
        prediction = mesh.predict(im, face, 280)
        assert prediction.presence > 0.95 and prediction.pose_valid
        assert d.memory + mesh.memory < 10_000_000
        assert np.isfinite([prediction.yaw, prediction.pitch, prediction.roll]).all()
        assert len(np.unique(prediction.xy, axis=0)) == 280
        for n in (106, 240):
            np.testing.assert_array_equal(
                mesh.predict(im, face, n).xy, prediction.xy[:n]
            )
        with (ROOT / "models/landmark-map.csv").open() as file:
            assert len({r["mesh_v2_index"] for r in csv.DictReader(file)}) == 280
        mask = np.full_like(im, 255)
        assert d.redact(mask, r)
        assert not mask[65:175, 182:265].any() and mask[400, 400].all()
        assert mesh.predict(np.zeros_like(im), face).count == 0
        with pytest.raises(ValueError):
            mesh.predict(im, face, 77)
        with pytest.raises(ValueError):
            mesh.predict(im, Face(), 280)


def test_evaluation_denominators():
    box = [0, 0, 4, 4]
    visible = np.full((4, 4), 255, np.uint8)
    v = evaluate_video([(1, 1000 / 30, {1: box}, [], visible, False)] * 3)
    w = evaluate_video([(1, 1000 / 30, {1: box, 2: box, 3: box}, [], visible, False)])
    assert v["exposed_95"] == w["exposed_95"] == 3
    assert v["longest"]["exposed_ms"] == pytest.approx(100)
    assert w["longest"]["exposed_ms"] == pytest.approx(1000 / 30)
    assert scores(0, 0, 0, 3)["recall"] is None
    a = Face(x=0, y=0, width=4, height=4, score=0.9, id=1)
    assert len(match({1: box}, [a, a])) == 1
    v = evaluate_video(
        [
            (1, 33, {1: box}, [], visible, False),
            (1, 33, {1: box}, [a], visible * 0, False),
        ]
    )
    assert v["delays_ms"]["first"] == [33] and v["tp"] == 1


def test_cli_files(tmp_path):
    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "fdsdk", *map(str, args)],
            capture_output=True,
            text=True,
        )

    output = tmp_path / "masked.png"
    command = [ROOT / "tests/data/astronaut.png", "--redact", output]
    run = cli(*command)
    assert run.returncode == 0, run.stderr
    assert not cv2.imread(str(output))[110, 221].any()
    assert cli(*command).returncode != 0
    source = tmp_path / "input.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (512, 512)
    )
    assert writer.isOpened()
    for im in (portrait(), portrait(), np.full_like(portrait(), 230)):
        writer.write(im)
    writer.release()
    log = tmp_path / "result.jsonl"
    target = tmp_path / "result.mp4"
    run = cli(source, "--redact", target, "--jsonl", log, "--landmarks", 106)
    assert run.returncode == 0, run.stderr
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 3 and records[2]["blackout"]
    assert len(records[0]["faces"][0]["landmarks"]["points"]) == 106
    cap = cv2.VideoCapture(str(target))
    ok, first = cap.read()
    assert ok and np.max(first[100:130, 210:240]) < 12
    cap.read()
    ok, last = cap.read()
    cap.release()
    assert ok and np.max(last) < 12
