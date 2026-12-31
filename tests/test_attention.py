import json

import cv2
import numpy as np
import pytest

from fdsdk import Detector, Face, Mesh, ROOT
from fdsdk.fixtures import board, portrait

MODEL = ROOT / "models/mesh-192.fd"
WSP = ROOT / "models/mesh-192-wsp.fd"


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


def test_attention_model_integrity(tmp_path):
    data = bytearray(MODEL.read_bytes())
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


def test_wsp_rejects_out_of_range_head_with_valid_checksum(tmp_path):
    data = bytearray(WSP.read_bytes())
    data[-2:] = (427).to_bytes(2, "little")
    checksum = 2166136261
    for byte in data[12:]:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    data[8:12] = checksum.to_bytes(4, "little")
    path = tmp_path / "bad-row.fd"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        Mesh(path)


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


def test_wsp_luma_formats_with_padding_and_tilt():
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
    with Mesh(WSP) as wsp:
        ref = wsp.predict_batch((y, u, v), [face, edge], fmt="i420")
        assert ref[0].count == 106
        for fmt, planes in (("nv12", (u, v)), ("nv21", (v, u))):
            uv = np.pad(np.dstack(planes), ((0, 0), (0, 7), (0, 0)))[:, : w // 2]
            actual = wsp.predict_batch((y, uv), [face, edge], fmt=fmt)
            for p, q in zip(ref, actual, strict=True):
                assert p.count == q.count and p.presence == q.presence
                np.testing.assert_array_equal(p.xy, q.xy)
