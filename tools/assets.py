"""Download public inputs explicitly. Runtime code never fetches files."""

from pathlib import Path
import argparse
import hashlib
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "group0": (
        ".cache/group0.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/f/f1/NASA_Group_21.jpg",
        "ffdd2ee21317ddb89b0d2f99026d6db9b8ed06cb2db3c4620583179ec7d40bb8",
    ),
    "group1": (
        ".cache/group1.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/2/2a/2013_class_of_NASA_astronauts.jpg",
        "49c62e21368d39a29e74871184b3d6a5395cf4870c3094ca1a466576ccc9e76c",
    ),
    "group2": (
        ".cache/group2.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/7/77/2017_NASA_Astronaut_Candidate_Class_at_Ellington_Field_%2844253677894%29.jpg",
        "0c5acf2924bfe40a7441e0ea627a43d5ff6cecbbfad8dfd6bb9a779086e807a2",
    ),
    "nasa1994": (
        ".cache/nasa1994.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/1/18/NASA_Astronaut_Group_15.jpg",
        "db34d3a7fb583afb7d56bd693de7686c07c0576b91deb0bd37b3f4b36917a2cb",
    ),
    "nasa1996": (
        ".cache/nasa1996.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/b/b3/Group_portrait_of_1996_astronaut_candidates.jpg",
        "a01251ec7e312cace3a2824965994aae90ffe6e565b27e9eb9112f9bec954940",
    ),
    "nasa1998": (
        ".cache/nasa1998.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/3/39/Astronaut_class_of_1998.jpg",
        "55133407020de9c1ca32fdcacc361f51e34e99107b282c2f0898a808856555fc",
    ),
    "nasa2000": (
        ".cache/nasa2000.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/c/cc/NASA_Astronaut_Group_18.jpg",
        "3796646082835fbfe9fce86c487ca85d1a4b3266ee0b54763069aef4e4ed184e",
    ),
    "nasa2004": (
        ".cache/nasa2004.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/0/0f/2004_class_of_astronauts.jpg",
        "fb729afa0cd174f73a64c5407579a6f49058122d74235f45a3b8ceef9bde7fb3",
    ),
    "nasa2009": (
        ".cache/nasa2009.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/4/44/Astronaut_class_group_20.jpg",
        "d90bd897da3c3c5e893459a84040591c875cb63bd2fdfef4604f1652ad7032d5",
    ),
    "nasa2021": (
        ".cache/nasa2021.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/8/8c/Jsc2021e062834.jpg",
        "7776be3182800ce53320ba55be005c20874a7a14b4a6141564f3802802c6ad1a",
    ),
    "nasa2025": (
        ".cache/nasa2025.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/3/3f/2025_Astronaut_Candidate_Class.jpg",
        "260fbc9428b162a1a00bda67e3b5cff5ecd3d9a3d2d5ab51ff3aef3947127205",
    ),
    "canonical": (
        ".cache/canonical.obj",
        "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
        "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
    ),
    "yunet": (
        ".cache/yunet.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "portrait": (
        "tests/data/astronaut.png",
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png",
        "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    ),
    "blaze": (
        ".cache/blaze.tflite",
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
    "mesh": (
        ".cache/mesh.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "attention": (
        ".cache/face_landmark_with_attention.tflite",
        "https://storage.googleapis.com/mediapipe-assets/face_landmark_with_attention.tflite",
        "883b7411747bac657c30c462d305d312e9dec6adbf8b85e2f5d8d722fca9455d",
    ),
}


def fetch(name):
    filename, url, expected = ASSETS[name]
    path = ROOT / filename
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            data = response.read(12_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unrecognized file from {url}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch in {path}")
    return path


def pack_file(path, magic, blob):
    checksum = 2166136261
    for byte in blob:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    path.write_bytes(magic + checksum.to_bytes(4, "little") + blob)
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


def pack_yunet(source):
    """Reorder this exact model's fused Conv parameters for the native NHWC kernels."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(source).graph
    arrays = {a.name: numpy_helper.to_array(a) for a in graph.initializer}

    def conv(index):
        node = graph.node[index]
        assert node.op_type == "Conv"
        return [arrays[name] for name in node.input[1:]]

    def layer(indices, depth=False, first=False):
        weights, biases = (
            np.concatenate(t, axis=0) for t in zip(*(conv(i) for i in indices))
        )
        if depth:
            weights = weights[:, 0].transpose(1, 2, 0)
        elif first:
            weights = weights.transpose(2, 3, 1, 0)
        else:
            # Consecutive output blocks of 16 channels, then input channels.
            weights = weights.reshape(-1, 16, weights.shape[1]).transpose(0, 2, 1)
        return [biases.ravel(), weights.ravel()]

    chunks = layer([0], first=True)
    for i in (2, 6, 9, 12, 15, 19, 22, 26, 29, 33, 36, 39, 44, 49):
        chunks += layer([i]) + layer([i + 1], depth=True)
    for i in range(3):
        # Per-cell output [class, objectness, dx, dy, log w, log h, five xy pairs].
        heads = [k + 2 * i for k in (52, 64, 58, 70)]
        chunks += layer(heads) + layer([j + 1 for j in heads], depth=True)
    values = np.concatenate(chunks).astype("<f4")
    assert np.isfinite(values).all() and values.size == 53104
    dest = ROOT / "models/yunet.fd"
    pack_file(dest, b"FDYN0002", values.tobytes())
    pack_file(ROOT / ".cache/half.fd", b"FDYNH002", values.astype("<f2").tobytes())
    blocks = values.reshape(-1, 16)
    scales = np.max(np.abs(blocks), axis=1) / 127
    codes = (
        np.rint(blocks / np.where(scales == 0, 1, scales)[:, None])
        .clip(-127, 127)
        .astype("i1")
    )
    blob = b"".join(
        scale.tobytes() + row.tobytes() for scale, row in zip(scales, codes)
    )
    pack_file(ROOT / ".cache/quant.fd", b"FDYNQ002", blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", nargs="+", choices=list(ASSETS))
    for name in parser.parse_args().assets:
        path = fetch(name)
        if name == "yunet":
            pack_yunet(path)
        if name == "mesh":
            with ZipFile(path) as z:
                blob = z.read("face_landmarks_detector.tflite")
            if (
                hashlib.sha256(blob).hexdigest()
                != "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"
            ):
                raise ValueError("Face mesh model mismatch")
            (ROOT / ".cache/mesh.tflite").write_bytes(blob)
