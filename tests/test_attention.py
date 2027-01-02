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
COMPACT = ROOT / "models/mesh-64.fd"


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
@pytest.mark.parametrize("model", [MODEL, WSP, COMPACT])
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


@pytest.mark.parametrize("model", [MODEL, LITE, COMPACT])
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


@pytest.mark.parametrize("model", [WSP, NEAR, LITE, COMPACT])
def test_rejects_out_of_range_head_with_valid_checksum(tmp_path, model):
    data = bytearray(model.read_bytes())
    data[-2:] = (427).to_bytes(2, "little")
    path = tmp_path / "bad-row.fd"
    write_model(path, data)
    with pytest.raises(ValueError):
        Mesh(path)


@pytest.mark.parametrize("model,magic", [(LITE, b"FDSL0206"), (COMPACT, b"FDSL0306")])
def test_programmed_iris_filter_is_local_and_bounded(tmp_path, model, magic):
    data = bytearray(model.read_bytes())
    assert data[:8] == magic
    # Zero only the local correction weights before the output index map.
    end = len(data) - 2 * 499
    size = 2 * (12 * (165 + 1) + 2 * 13 if model == COMPACT else 2 * 165)
    data[end - size : end] = bytes(size)
    path = tmp_path / "uncorrected.fd"
    write_model(path, data)
    image = portrait()[16:208, 128:320].copy()
    face = Face(32, 32, 128, 128, 1)
    with Mesh(model) as calibrated, Mesh(path) as original:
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


@pytest.mark.parametrize("model", [WSP, LITE, COMPACT])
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
@pytest.mark.parametrize("model", [NEAR, LITE, COMPACT])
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
@pytest.mark.parametrize("weights", [LITE, COMPACT])
def test_lite_large_portrait_and_blank(fraction, angle, weights):
    # Manual 96 x 115 box from fixtures.board. Keep the natural background.
    scale = 720 * fraction / 96
    center = (225, 119.5)
    rotation = cv2.getRotationMatrix2D(center, angle, scale)
    rotation[:, 2] += [360 - center[0], 640 - center[1]]
    frame = cv2.warpAffine(portrait(), rotation, (720, 1280))
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(weights, detector=d) as model,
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
@pytest.mark.parametrize("weights", [LITE, COMPACT])
def test_lite_recovers_a_small_second_face_on_entry_and_after_reset(rotation, weights):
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
        Mesh(weights, workers=1, detector=d) as mesh,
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
                for m in mesh.predict_batch(pair, result, rotation=rotation)
            )
        for i in (3, 4):
            remaining = d.detect(single, i * 33333, rotation=rotation)
            assert remaining.count == 1 and remaining.faces[0].id == main_id
        d.reset()
        cold = d.detect(pair, 0, rotation=rotation)
        assert cold.count == 2 and all(f.id != main_id for f in cold)
        assert d.memory + mesh.memory <= 4_000_000


@pytest.mark.parametrize("weights", [LITE, COMPACT])
def test_lite_landmarks_move_with_image_without_reusing_the_previous_points(weights):
    crop = cv2.resize(portrait()[16:208, 128:320], (480, 480))
    aligned = []
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(weights, workers=1, detector=d) as m,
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


@pytest.mark.parametrize("landscape", [False, True])
def test_compact_scan_resets_and_still_calls_do_not_consume_a_video_frame(landscape):
    scene = cv2.imread(str(ROOT / "tests/data/duo.jpg"))[32:1312, 26:746]
    if landscape:
        half = cv2.resize(scene, (360, 640))
        scene = np.hstack([half, half])[:405]
    frame = np.pad(scene, ((0, 0), (0, 13), (0, 0)))[:, :-13]
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as m,
    ):

        def check(ts, edge):
            r = d.detect(frame, ts) if ts is not None else d.detect(frame)
            dims = (r.times.model_width, r.times.model_height)
            if landscape:
                dims = dims[::-1]
            assert dims == ((48, 80) if edge == 80 else (64, 96))
            assert r.count == r.available == 2 and r.times.calls == 1
            if ts is not None:
                assert all(f.last_detection_us == ts and f.source == 0 for f in r)
            assert all(p.count == 106 for p in m.predict_batch(frame, r))

        check(0, 96)
        check(None, 96)
        check(33333, 96)
        check(None, 96)
        check(66666, 80)
        d.reset()
        check(99999, 96)
        check(133332, 96)
        check(166665, 80)
        check(501000, 96)
        assert d.memory + m.memory <= 4_000_000


def test_compact_scan_rechecks_a_lost_face_on_the_same_frame():
    frame = cv2.imread(str(ROOT / "tests/data/duo.jpg"))[32:1312, 26:746].copy()
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as m,
    ):
        for i in range(3):
            pair = d.detect(frame, i * 33333)
            assert pair.count == 2 and pair.times.calls == 1
        assert pair.times.model_height == 80
        survivor = min(pair, key=lambda f: f.y).id
        frame[650:1060, 140:500] = 100
        result = d.detect(frame, 99999)
        assert result.times.model_height == 80 and result.times.calls >= 2
        assert result.count == result.available == 1
        f = result.faces[0]
        assert f.id == survivor and f.last_detection_us == 99999 and f.source != 2
        assert m.predict(frame, f).count == 106
        assert d.detect(frame, 133332).times.model_height == 96
        assert d.memory + m.memory <= 4_000_000


@pytest.mark.parametrize("size", [240, 420])
def test_compact_scan_finds_a_dim_second_face_on_the_first_frame(size):
    crop = portrait()[16:208, 128:320]
    image = np.full((1280, 720, 3), 87, np.uint8)
    image[136 : 136 + size, 12 : 12 + size] = cv2.resize(crop, (size, size))
    image[890:986, 450:546] = cv2.convertScaleAbs(
        cv2.resize(crop, (96, 96)), alpha=0.65
    )
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as m,
    ):
        result = d.detect(image, 0)
        assert result.count == result.available == 2
        assert result.times.model_height == 96
        upper, lower = sorted(result, key=lambda f: f.y)
        assert upper.y + upper.height < 700
        assert 450 <= lower.x + lower.width / 2 <= 546
        assert 890 <= lower.y + lower.height / 2 <= 986
        assert all(p.count == 106 for p in m.predict_batch(image, result))
        assert d.memory + m.memory <= 4_000_000


def test_compact_scan_tracks_new_arrivals_and_clears_departures():
    crop = portrait()[16:208, 128:320]
    blank = np.full((1280, 720, 3), 87, np.uint8)
    one = blank.copy()
    one[136:616, 12:492] = cv2.resize(crop, (480, 480))
    pair = one.copy()
    pair[890:1030, 450:590] = cv2.resize(crop, (140, 140))
    frames = [one] * 4 + [pair] * 4 + [one] * 3 + [blank] * 2 + [one]
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as m,
    ):
        for i, image in enumerate(frames):
            result = d.detect(image, i * 33333)
            count = 2 if image is pair else 0 if image is blank else 1
            assert result.count == result.available == count
            if i in (4, 11):
                assert result.times.model_height == 80 and result.times.calls >= 2
            if count:
                main = max(result, key=lambda f: f.width)
                if i == 0:
                    initial = main.id
                elif i < 11:
                    assert main.id == initial
                else:
                    assert main.id != initial
                assert all(
                    f.last_detection_us == i * 33333 and f.source != 2 for f in result
                )
                assert all(p.count == 106 for p in m.predict_batch(image, result))
        assert d.memory + m.memory <= 4_000_000


def test_compact_scan_does_not_accumulate_bias_on_exact_translation():
    still = cv2.imread(str(ROOT / "tests/data/duo.jpg"))[32:1312, 26:746].copy()
    moved = np.roll(still, 8, axis=1)
    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as m,
    ):
        for i in range(96):
            image = moved if i % 2 else still
            result = d.detect(image, i * 33333)
            assert result.count == 2
            assert result.times.model_height == (96 if i < 2 else 80)
            faces = sorted(result, key=lambda f: f.y)
            points = m.predict_batch(image, faces)
            xy = np.stack([p.xy for p in points])
            assert xy.shape == (2, 106, 2)
            if i == 0:
                initial = xy.copy()
                ids = [f.id for f in faces]
            assert [f.id for f in faces] == ids
            assert np.max(np.abs(xy - initial - [8 * (i % 2), 0])) < 0.02


def test_compact_tracking_uses_the_same_grid_in_each_sensor_orientation():
    h, w = 640, 360
    src = np.full((h, w, 3), 85, np.uint8)
    src[180:460, 40:320] = cv2.resize(portrait()[16:208, 128:320], (280, 280))
    upright = []
    for i in range(14):
        transform = cv2.getRotationMatrix2D((w / 2, h / 2), i * 0.55, 1 + i * 0.007)
        transform[:, 2] += (i % 8, i // 2)
        upright.append(
            cv2.warpAffine(src, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
        )

    with (
        Detector("fast", input_long=96, hold_frames=0) as d,
        Mesh(COMPACT, workers=1, detector=d) as mesh,
    ):
        for k in range(4):
            d.reset()
            points = []
            rechecked = False
            for i, scene in enumerate(upright):
                image = np.rot90(scene, k).copy()
                result = d.detect(image, i * 33333, rotation=90 * k)
                assert result.count == 1
                t = result.times
                rechecked |= max(t.model_width, t.model_height) == 80 and t.calls > 1
                p = mesh.predict(image, result.faces[0], rotation=90 * k)
                assert p.count == 106
                x, y = p.xy.T
                # Project from the camera buffer back to the upright scene.
                x, y = [(x, y), (w - y, x), (w - x, h - y), (y, h - x)][k]
                points.append(np.column_stack((x, y)))
            assert rechecked
            if k == 0:
                reference = np.stack(points)
            else:
                np.testing.assert_allclose(points, reference, rtol=0, atol=0.1)
