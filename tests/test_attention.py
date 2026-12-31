import json

import cv2
import numpy as np
import pytest

from fdsdk import Detector, Face, Mesh, ROOT
from fdsdk.fixtures import board, portrait

MODEL = ROOT / "models/mesh-192.fd"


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
def test_attention_split_and_multi_face_match_serial(edge):
    image, _ = board(3840, 2160, count=10)
    with Detector("fast", input_long=edge) as det, Mesh(MODEL) as reference:
        with Mesh(MODEL, workers=2, detector=det) as mesh:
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
