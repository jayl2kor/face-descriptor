import json

import cv2
import numpy as np
import pytest

from fdsdk import Detector, Face, Mesh, ROOT
from fdsdk.fixtures import board, portrait

MODEL = ROOT / "models/mesh-192.fd"
WSP = ROOT / "models/mesh-192-wsp.fd"
NEAR = ROOT / "models/mesh-112.fd"
LITE = ROOT / "models/mesh-80.fd"


def test_attention_matches_source_face_and_iris_outputs():
    # With a centered 128px box, 1.5x context is an identity 192px crop.
    image = portrait()[16:208, 128:320].copy()
    face = Face(32, 32, 128, 128, 1)
    expected = np.array(
        json.loads((ROOT / "tests/data/attention-106.json").read_text())
    )
    with Mesh(MODEL, workers=2) as mesh:
        result = mesh.predict(image, face)
        assert result.count == 106 and result.pose_valid
        np.testing.assert_allclose(result.xy, expected, atol=0.003, rtol=0)
        for n in (240, 280):
            with pytest.raises(ValueError):
                mesh.predict(image, face, n)
            with pytest.raises(ValueError):
                mesh.predict_batch(image, [face], n)


@pytest.mark.parametrize("edge", [224, 320, 480])
@pytest.mark.parametrize("model", [MODEL, WSP])
def test_attention_split_and_multi_face_match_serial(edge, model):
    image, _ = board(3840, 2160, count=10)
    with Detector("fast", input_long=edge) as det, Mesh(model) as reference:
        with Mesh(model, workers=2, detector=det) as mesh:
            memory = det.memory + mesh.memory
            assert 0 < memory <= 4_000_000
            faces = list(det.detect(image, 0))
            assert len(faces) == 10
            for n in (1, 10, 2, 1):
                batch = mesh.predict_batch(image, faces[:n])
                for f, b in zip(faces, batch):
                    a = reference.predict(image, f)
                    assert a.count == b.count == 106
                    np.testing.assert_array_equal(a.xy, b.xy)
                    assert a.presence == b.presence
            assert det.memory + mesh.memory == memory
            blank = np.zeros_like(image)
            assert mesh.predict(blank, faces[0]).count == 0


@pytest.mark.parametrize("model", [MODEL, LITE])
def test_attention_model_integrity(tmp_path, model):
    data = bytearray(model.read_bytes())
    data[-1] ^= 1
    path = tmp_path / "damaged.fd"
    for body in (data, data[:-12], data + b"x"):
        path.write_bytes(body)
        with pytest.raises(ValueError):
            Mesh(path)


def test_small_face_retry_still_requires_visible_features():
    image = cv2.resize(portrait(), (192, 192))
    # With this loose detection the full context fails the presence check.
    # A tighter crop retains both eyes, the nose and the mouth.
    face = Face(49, 7, 70, 70, 1)
    with Mesh(MODEL, workers=2) as mesh:
        single = mesh.predict(image, face)
        assert single.count == 106 and single.presence > 0.9
        pair = mesh.predict_batch(image, [face, face])
        for p in pair:
            np.testing.assert_array_equal(p.xy, single.xy)
        blank = np.zeros_like(image)
        assert mesh.predict(blank, face).count == 0


def write_model(path, data):
    checksum = 2166136261
    for byte in data[12:]:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    data[8:12] = checksum.to_bytes(4, "little")
    path.write_bytes(data)


@pytest.mark.parametrize("model", [WSP, NEAR, LITE])
def test_rejects_out_of_range_head_with_valid_checksum(tmp_path, model):
    data = bytearray(model.read_bytes())
    data[-2:] = (427).to_bytes(2, "little")
    path = tmp_path / "bad-row.fd"
    write_model(path, data)
    with pytest.raises(ValueError):
        Mesh(path)


def test_programmed_iris_filter_is_local_and_bounded(tmp_path):
    data = bytearray(LITE.read_bytes())
    assert data[:8] == b"FDSL0206"
    # Zero just the two learned filter rows before the output index map.
    end = len(data) - 2 * 499
    size = 2 * 2 * 15 * 11
    data[end - size : end] = bytes(size)
    path = tmp_path / "uncorrected.fd"
    write_model(path, data)
    image = portrait()[16:208, 128:320].copy()
    face = Face(32, 32, 128, 128, 1)
    with Mesh(LITE) as calibrated, Mesh(path) as original:
        a = calibrated.predict(image, face)
        b = original.predict(image, face)
        assert a.count == b.count == 106
        np.testing.assert_array_equal(a.xy[:104], b.xy[:104])
        for eye, start in enumerate((45, 53)):
            width = a.xy[start + 4] - a.xy[start]
            delta = a.xy[104 + eye] - b.xy[104 + eye]
            assert np.linalg.norm(delta) > 0
            basis = np.array([width, [-width[1], width[0]]])
            local = basis @ delta / np.dot(width, width)
            assert np.max(np.abs(local)) <= 0.08001


def test_wsp_compact_boundary_and_rgb_fallback():
    image = portrait()[16:208, 128:320].copy()
    small = Face(49, 46, 95, 95, 1)
    large = Face(49, 46, 96, 96, 1)
    with Mesh(MODEL) as color, Mesh(WSP, workers=2) as wsp:
        a, b = wsp.predict_batch(image, [small, large])
        assert a.count == b.count == 106
        np.testing.assert_array_equal(a.xy, color.predict(image, small).xy)
        np.testing.assert_array_equal(b.xy, wsp.predict(image, large).xy)
        # Fewer context pixels may move individual landmarks. Guard the
        # overall face alignment and attention-based iris centres separately.
        delta = np.linalg.norm(b.xy - color.predict(image, large).xy, axis=1)
        assert delta.mean() < 5 and delta[-2:].max() < 3
        for fmt, conversion in (
            ("rgba", cv2.COLOR_BGR2RGBA),
            ("rgb", cv2.COLOR_BGR2RGB),
            ("bgra", cv2.COLOR_BGR2BGRA),
        ):
            pixels = cv2.cvtColor(image, conversion)
            padded = np.pad(pixels, ((0, 0), (0, 7), (0, 0)))[:, :192]
            result = wsp.predict(padded, large, fmt=fmt)
            np.testing.assert_allclose(result.xy, b.xy, rtol=0, atol=1e-3)


@pytest.mark.parametrize("model", [WSP, LITE])
def test_luma_formats_with_padding_and_tilt(model):
    image = cv2.resize(portrait(), (1024, 1024))
    h, w = image.shape[:2]
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).ravel()
    y = yuv[: h * w].reshape(h, w)
    y = np.pad(y, ((0, 0), (0, 13)))[:, :w]
    u, v = yuv[h * w :].reshape(2, h // 2, w // 2)
    face = Face(320, 96, 256, 256, 1)
    face.points[2] = 84
    face.points[3] = 11
    edge = Face(w - 160, h - 160, 160, 160, 1)
    with Mesh(model) as wsp:
        ref = wsp.predict_batch((y, u, v), [face, edge], fmt="i420")
        assert ref[0].count == 106
        for fmt, planes in (("nv12", (u, v)), ("nv21", (v, u))):
            uv = np.pad(np.dstack(planes), ((0, 0), (0, 7), (0, 0)))[:, : w // 2]
            actual = wsp.predict_batch((y, uv), [face, edge], fmt=fmt)
            for p, q in zip(ref, actual, strict=True):
                assert p.count == q.count and p.presence == q.presence
                np.testing.assert_array_equal(p.xy, q.xy)


@pytest.mark.parametrize("edge", [96, 128, 160, 224, 320, 480])
@pytest.mark.parametrize("model", [NEAR, LITE])
def test_near_two_people_and_separate_eye_locations(edge, model):
    image = cv2.imread(str(ROOT / "tests/data/duo.jpg"))[32:1312, 26:746].copy()
    with (
        Detector("fast", input_long=edge, hold_frames=0) as detector,
        Mesh(model, workers=1, detector=detector) as near,
        Mesh(model, workers=2) as pair,
        Mesh(MODEL) as ref,
    ):
        detected = detector.detect(image, 0)
        assert detected.count == detected.available == 2
        assert detected.times.calls == 1
        both = near.predict_batch(image, detected)
        assert detector.memory + near.memory <= 4_000_000
        for f, mark in zip(detected, both, strict=True):
            a = ref.predict(image, f)
            b = pair.predict(image, f)
            assert a.count == mark.count == b.count == 106
            np.testing.assert_allclose(b.xy, mark.xy, atol=1e-3, rtol=0)
            delta = np.linalg.norm(mark.xy - a.xy, axis=1) / np.hypot(f.width, f.height)
            assert np.mean(delta) < 0.035 and np.max(delta[-2:]) < 0.025
        assert near.predict(np.zeros_like(image), detected.faces[0]).count == 0


def test_near_rechecks_an_empty_coarse_scan_on_the_current_frame():
    im = np.full((1280, 720, 3), 87, np.uint8)
    im[496:784, 216:504] = cv2.resize(portrait()[16:208, 128:320], (288, 288))
    with Detector("fast", input_long=96, hold_frames=0) as d, Mesh(NEAR) as m:
        result = d.detect(im, 0)
        assert result.times.calls == 2 and result.count == 1
        face = result.faces[0]
        assert face.source == 3 and face.last_detection_us == 0
        assert m.predict(im, face).count == 106
        blank = d.detect(np.zeros_like(im), 33333)
        assert blank.times.calls == 2 and blank.count == 0


def test_near_rechecks_one_disappearing_face_without_reusing_its_points():
    frame = cv2.imread(str(ROOT / "tests/data/duo.jpg"))[32:1312, 26:746].copy()
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(NEAR, detector=d) as m,
    ):
        both = d.detect(frame, 0)
        assert both.times.calls == 1 and both.count == 2
        remaining_id = min(both, key=lambda face: face.y).id
        frame[650:1060, 140:500] = 100
        for ts, calls in ((33333, 2), (66666, 1)):
            result = d.detect(frame, ts)
            assert result.times.calls == calls and result.count == 1
            face = result.faces[0]
            assert face.id == remaining_id and face.last_detection_us == ts
            assert face.source != 2 and m.predict(frame, face).count == 106


@pytest.mark.parametrize("fraction", [0.60, 0.75, 0.90])
@pytest.mark.parametrize("angle", [-15, 0, 15])
def test_lite_large_portrait_and_blank(fraction, angle):
    # Manual 96 x 115 box from fixtures.board. Keep the natural background.
    scale = 720 * fraction / 96
    center = (225, 119.5)
    rotation = cv2.getRotationMatrix2D(center, angle, scale)
    rotation[:, 2] += [360 - center[0], 640 - center[1]]
    frame = cv2.warpAffine(portrait(), rotation, (720, 1280))
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(LITE, detector=d) as model,
        Mesh(MODEL) as teacher,
    ):
        result = d.detect(frame, 0)
        assert result.count == result.available == 1
        face = result.faces[0]
        assert face.source != 2 and face.last_detection_us == 0
        a = model.predict(frame, face)
        b = teacher.predict(frame, face)
        assert a.count == b.count == 106 and np.isfinite(a.xy).all()
        delta = np.linalg.norm(a.xy - b.xy, axis=1) / np.hypot(face.width, face.height)
        assert delta.mean() < 0.035 and delta[-2:].max() < 0.025
        assert model.predict(np.zeros_like(frame), face).count == 0


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_lite_recovers_a_small_second_face_on_entry_and_after_reset(rotation):
    crop = portrait()[16:208, 128:320]
    single = np.full((1280, 720, 3), 87, np.uint8)
    single[136:616, 12:492] = cv2.resize(crop, (480, 480))
    pair = single.copy()
    pair[890:1030, 450:590] = cv2.resize(crop, (140, 140))

    def camera(frame):
        # Store the same upright scene in each sensor orientation, with row padding.
        rotated = np.rot90(frame, rotation // 90)
        return np.pad(rotated, ((0, 0), (0, 13), (0, 0)))[:, :-13]

    single, pair = camera(single), camera(pair)
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(LITE, workers=1, detector=d) as mesh,
    ):
        base = d.detect(single, 0, rotation=rotation)
        assert base.count == 1 and base.times.calls == 1
        main_id = base.faces[0].id
        # A still-image call should neither seed nor erase the live search history.
        assert d.detect(pair, rotation=rotation).count == 2
        for i in (1, 2):
            result = d.detect(pair, i * 33333, rotation=rotation)
            assert result.count == 2 and result.times.calls == 2
            small, large = sorted(result, key=lambda f: f.width * f.height)
            assert large.id == main_id and small.source == 4
            assert all(f.last_detection_us == i * 33333 for f in result)
            assert all(
                m.count == 106 and np.isfinite(m.xy).all()
                for m in mesh.predict_batch(pair, result)
            )
        for i in (3, 4):
            remaining = d.detect(single, i * 33333, rotation=rotation)
            assert remaining.count == 1 and remaining.faces[0].id == main_id
        d.reset()
        cold = d.detect(pair, 0, rotation=rotation)
        assert cold.count == 2 and all(f.id != main_id for f in cold)
        assert d.memory + mesh.memory <= 4_000_000


def test_lite_landmarks_move_with_image_without_reusing_the_previous_points():
    crop = cv2.resize(portrait()[16:208, 128:320], (480, 480))
    aligned = []
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(LITE, workers=1, detector=d) as m,
    ):
        for i in range(8):
            x, y = 80 + i * 4, 420 + int(np.sin(i) * 7)
            frame = np.full((1280, 720, 3), 87, np.uint8)
            frame[y : y + 480, x : x + 480] = crop
            result = d.detect(frame, i * 33333)
            assert result.count == 1 and result.faces[0].source != 2
            mark = m.predict(frame, result.faces[0])
            assert mark.count == 106
            aligned.append(mark.xy - [x, y])
        # After removing the known translation the residual is below one
        # source pixel on average. A frozen overlay drifts by several pixels.
        assert np.linalg.norm(np.diff(aligned, axis=0), axis=-1).mean() < 1
        assert m.predict(np.zeros_like(frame), result.faces[0]).count == 0
        assert d.detect(np.zeros_like(frame), 8 * 33333).count == 0
