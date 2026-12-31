import cv2
import numpy as np
import pytest

from fdsdk import Detector, Face, Mesh
from fdsdk.fixtures import board, portrait


def test_two_workers_reuse_crop_and_feature_storage():
    with Mesh(workers=1) as first, Mesh(workers=2) as pair:
        assert 0 < pair.memory - first.memory < 660_000
        assert pair.memory < 3_100_000


@pytest.mark.parametrize("edge,short", [(224, 128), (320, 192), (480, 288)])
@pytest.mark.parametrize("width", [360, 720, 1080])
def test_single_face_across_worker_boundary(width, edge, short):
    height = width * 16 // 9
    frame = np.full((height, width, 3), 87, np.uint8)
    y = (height - width) // 2
    frame[y : y + width] = cv2.resize(portrait()[16:208, 128:320], (width, width))
    with Detector("fast", input_long=edge) as ref, Mesh() as serial:
        with (
            Detector("fast", input_long=edge) as det,
            Mesh(workers=2, detector=det) as pair,
        ):
            initial = det.memory + pair.memory
            assert initial <= 4_000_000
            for i, angle in enumerate((0, 90, 180, 270)):
                image = np.ascontiguousarray(np.rot90(frame, i))
                expected = ref.detect(image, i * 33333, rotation=angle)
                result = det.detect(image, i * 33333, rotation=angle)
                assert (result.times.model_width, result.times.model_height) == (
                    short,
                    edge,
                )
                assert result.count == result.available == expected.count == 1
                face = result.faces[0]
                assert bytes(face) == bytes(expected.faces[0])
                before = serial.predict(image, face, rotation=angle)
                after = pair.predict(image, face, rotation=angle)
                batch = pair.predict_batch(image, [face], rotation=angle)[0]
                assert before.count == after.count == batch.count == 106
                assert np.array_equal(before.xy, after.xy)
                assert np.array_equal(before.xy, batch.xy)
                assert det.memory + pair.memory == initial


@pytest.mark.parametrize("edge", [320, 480])
def test_paired_stream_reuses_storage_and_preserves_all_points(edge):
    im, _ = board(3840, 2160, 10)
    with Detector("fast", input_long=edge) as detector, Mesh() as reference:
        with Mesh(workers=2, detector=detector) as paired:
            initial = detector.memory + paired.memory
            assert 0 < initial <= 4_000_000
            with pytest.raises(ValueError, match="already paired"):
                Mesh(workers=2, detector=detector)
            for i, count in enumerate((106, 240, 280, 106)):
                faces = list(detector.detect(im, i * 33333))
                assert len(faces) == 10
                expected = reference.predict_batch(im, faces, count)
                actual = paired.predict_batch(im, faces, count)
                assert [p.count for p in actual] == [count] * 10
                assert [p.as_dict() for p in actual] == [p.as_dict() for p in expected]
                assert detector.memory + paired.memory == initial
        assert len(list(detector.detect(im))) == 10
        with Mesh(workers=2, detector=detector) as paired:
            detector.close()
            assert paired.predict_batch(im, faces)[-1].count == 106
        with pytest.raises(ValueError, match="open Detector"):
            Mesh(detector=detector)


def test_mesh_batch_is_ordered_and_reusable():
    im, _ = board(count=10)
    with Detector("fast") as detector, Mesh() as serial, Mesh(workers=3) as parallel:
        faces = list(detector.detect(im, 0))
        assert len(faces) == 10
        assert serial.memory < parallel.memory < 3 * serial.memory
        expected = [serial.predict(im, face, 280) for face in faces]
        assert all(p.count == 280 for p in expected)
        for n in (10, 1, 2, 0, 7, 3, 10):
            indices = list(reversed(range(n)))
            batch = parallel.predict_batch(im, [faces[i] for i in indices])
            assert len(batch) == n
            for i, actual in zip(indices, batch):
                np.testing.assert_array_equal(actual.xy, expected[i].xy[:106])
                assert actual.presence == expected[i].presence
        assert serial.predict_batch(im, faces[:1], 240)[0].count == 240
        hidden = parallel.predict_batch(np.zeros_like(im), faces[:2])
        assert [p.count for p in hidden] == [0, 0]


def test_mesh_batch_rejects_unobserved_and_bad_input():
    im = portrait()
    for workers in (0, 65, 1.5):
        with pytest.raises(ValueError):
            Mesh(workers=workers)
    with Detector("balanced") as d, Mesh(workers=2) as mesh:
        f = d.detect(im, 0).faces[0]
        stale = Face.from_buffer_copy(f)
        stale.source = 2
        for faces in ([f, stale], [f, Face()], [f] * 65):
            with pytest.raises(ValueError):
                mesh.predict_batch(im, faces)
        with pytest.raises(ValueError):
            mesh.predict_batch(im, [f], 5)
        assert mesh.predict_batch(im, [f, f])[1].count == 106


def test_interleaved_yuv_crop_matches_planar():
    im = portrait()
    h, w = im.shape[:2]
    yuv = cv2.cvtColor(im, cv2.COLOR_BGR2YUV_I420).ravel()
    y = yuv[: h * w].reshape(h, w)
    u, v = yuv[h * w :].reshape(2, h // 2, w // 2)
    with Detector("balanced") as d, Mesh(workers=2) as mesh:
        f = d.detect(im).faces[0]
        # Include a tilted crop and an ROI extending past the right and bottom edges.
        tilted = Face.from_buffer_copy(f)
        tilted.points[3] += 8
        edge = Face(x=w - 100, y=h - 100, width=100, height=100)
        faces = [f, tilted, edge]
        ref = mesh.predict_batch((y, u, v), faces, fmt="i420")
        assert ref[0].count == 106
        for fmt, planes in (("nv12", (u, v)), ("nv21", (v, u))):
            uv = np.dstack(planes)
            padded = np.pad(uv, ((0, 0), (0, 15), (0, 0)))[:, : w // 2]
            actual = mesh.predict_batch((y, padded), faces, fmt=fmt)
            for p, q in zip(ref, actual):
                assert p.count == q.count
                np.testing.assert_allclose(p.xy, q.xy, rtol=0, atol=1e-3)
                assert abs(p.presence - q.presence) < 1e-5
