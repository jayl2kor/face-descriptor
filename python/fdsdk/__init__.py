"""Local FDSDK bindings. One Detector per stream, with no network operations."""

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORMATS = ("bgr", "rgb", "bgra", "rgba", "nv12", "nv21", "i420")
MODES = ("fast", "balanced", "accurate", "close", "adaptive", "photo")
SOURCES = ("global", "tile", "predicted", "refined", "motion")
OVERFLOW, RESET, PREDICTION, PARTIAL_SCAN, INVALID_RESULT = 1, 2, 4, 8, 16
Int32 = C.c_int32
F = C.c_float
PTR = C.c_void_p


class Options(C.Structure):
    _fields_ = (
        [
            (k, Int32)
            for k in (
                "input_long",
                "square",
                "max_faces",
                "tile_size",
                "tile_budget",
                "refine_interval",
                "hold_frames",
            )
        ]
        + [(k, F) for k in ("score", "nms_iou", "min_face", "tile_overlap")]
        + [("motion_regions", Int32)]
    )


class Image(C.Structure):
    _fields_ = [
        ("planes", PTR * 3),
        ("strides", Int32 * 3),
        ("width", Int32),
        ("height", Int32),
        ("format", Int32),
        ("rotation", Int32),
    ]


class Face(C.Structure):
    _fields_ = [(k, F) for k in ("x", "y", "width", "height", "score")] + [
        ("points", F * 10),
        ("source", Int32),
        ("id", C.c_uint64),
        ("last_detection_us", C.c_int64),
    ]

    @property
    def xywh(self):
        return [self.x, self.y, self.width, self.height]

    def as_dict(self):
        return dict(
            box=self.xywh,
            score=self.score,
            points=list(self.points),
            id=self.id,
            source=SOURCES[self.source],
            last_detection_us=self.last_detection_us,
        )


class Times(C.Structure):
    _fields_ = [
        (k + "_ms", C.c_double)
        for k in (
            "acquire",
            "preprocess",
            "inference",
            "decode",
            "nms",
            "track",
            "delivery",
            "total",
        )
    ] + [(k, Int32) for k in ("calls", "model_width", "model_height", "candidates")]

    def as_dict(self):
        return {k: getattr(self, k) for k, _ in self._fields_}


class Result(C.Structure):
    _fields_ = [
        ("faces", Face * 64),
        ("times", Times),
        ("timestamp_us", C.c_int64),
        ("count", Int32),
        ("available", Int32),
        ("flags", Int32),
        ("width", Int32),
        ("height", Int32),
    ]

    def __iter__(self):
        return iter(self.faces[: self.count])

    def as_dict(self):
        return dict(
            faces=[f.as_dict() for f in self],
            available=self.available,
            flags=self.flags,
            timestamp_us=self.timestamp_us,
            times=self.times.as_dict(),
        )


def native():
    default = (
        "fdsdk.dll"
        if os.name == "nt"
        else "libfdsdk.dylib"
        if sys.platform == "darwin"
        else "libfdsdk.so"
    )
    lib = C.CDLL(str(os.environ.get("FDSDK_LIB", ROOT / "build" / default)))
    if lib.fd_abi_version() != 2:
        raise RuntimeError("Incompatible FDSDK ABI")
    args = {
        "fd_defaults": [Int32, C.POINTER(Options)],
        "fd_create": [C.c_char_p, C.POINTER(Options), C.POINTER(PTR)],
        "fd_destroy": [PTR],
        "fd_reset": [PTR],
        "fd_memory_bytes": [PTR],
        "fd_backend": [],
        "fd_detect": [PTR, C.POINTER(Image), C.POINTER(Result)],
        "fd_process": [PTR, C.POINTER(Image), C.c_int64, C.POINTER(Result)],
        "fd_redact_bgr": [PTR, Int32, Int32, Int32, C.POINTER(Result), F],
    }
    for fn, params in args.items():
        getattr(lib, fn).argtypes = params
    lib.fd_destroy.restype = lib.fd_reset.restype = None
    lib.fd_backend.restype = C.c_char_p
    lib.fd_memory_bytes.restype = C.c_size_t
    return lib


def image_view(frame, fmt="bgr", rotation=0):
    if fmt not in FORMATS or rotation not in (0, 90, 180, 270):
        raise ValueError("Bad format or rotation")
    planes = frame if isinstance(frame, (tuple, list)) else [frame]
    channels = {"bgr": 3, "rgb": 3, "bgra": 4, "rgba": 4}
    expected = 1 if fmt in channels else (3 if fmt == "i420" else 2)
    if len(planes) != expected:
        raise ValueError("Wrong plane count")
    if not all(
        isinstance(p, np.ndarray) and p.dtype == np.uint8 and p.ndim in (2, 3)
        for p in planes
    ):
        raise ValueError("Expected uint8 image planes")
    h, w = planes[0].shape[:2]
    if not (128 <= w <= 16384 and 128 <= h <= 16384):
        raise ValueError("Width and height must be 128 to 16384")
    view = Image(width=w, height=h, format=FORMATS.index(fmt), rotation=rotation)
    for i, p in enumerate(planes):
        if fmt in channels:
            shape = (h, w, channels[fmt])
        elif i == 0:
            shape = (h, w)
        elif fmt == "i420":
            shape = (h // 2, w // 2)
        else:
            shape = (h // 2, w) if p.ndim == 2 else (h // 2, w // 2, 2)
        if (
            p.shape != shape
            or not p[0].flags.c_contiguous
            or not p[0].nbytes <= p.strides[0] <= 2**31 - 1
        ):
            raise ValueError(f"Invalid plane {i}, expected {shape} with packed rows")
        view.planes[i] = p.ctypes.data
        view.strides[i] = p.strides[0]
    view.owner = planes
    return view


class Detector:
    def __init__(self, mode="balanced", model=ROOT / "models/yunet.fd", **kwargs):
        self._lib = native()
        self._ptr = PTR()
        self.options = Options()
        self._lib.fd_defaults(MODES.index(mode), C.byref(self.options))
        types = dict(Options._fields_)
        for key, value in kwargs.items():
            if key not in types:
                raise ValueError(f"Unknown option: {key}")
            if types[key] is Int32 and not (
                isinstance(value, int) and -(2**31) <= value < 2**31
            ):
                raise ValueError(f"Invalid integer: {key}")
            setattr(self.options, key, value)
        status = self._lib.fd_create(
            os.fsencode(model), C.byref(self.options), C.byref(self._ptr)
        )
        if status == 2:
            raise ValueError(f"Cannot load YuNet weights at {model}")
        if status:
            raise ValueError(f"Cannot create detector, status {status}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        if getattr(self, "_ptr", None):
            self._lib.fd_destroy(self._ptr)
            self._ptr = PTR()

    @property
    def memory(self):
        return self._lib.fd_memory_bytes(self._ptr)

    @property
    def backend(self):
        return self._lib.fd_backend().decode()

    def reset(self):
        self._lib.fd_reset(self._ptr)

    def detect(self, frame, timestamp_us=None, fmt="bgr", rotation=0):
        view = image_view(frame, fmt, rotation)
        out = Result()
        if timestamp_us is None:
            status = self._lib.fd_detect(self._ptr, C.byref(view), C.byref(out))
        else:
            if not isinstance(timestamp_us, int) or not 0 <= timestamp_us < 2**63:
                raise ValueError("Invalid timestamp")
            status = self._lib.fd_process(
                self._ptr, C.byref(view), timestamp_us, C.byref(out)
            )
        if status:
            raise ValueError(f"Detection failed, status {status}")
        return out

    def redact(self, bgr, result, margin=0.3):
        """Mutate this frame. Returns False if the entire frame had to be blocked."""
        if not bgr.flags.writeable:
            raise ValueError("Frame must be writable")
        im = image_view(bgr)
        return (
            self._lib.fd_redact_bgr(
                bgr.ctypes.data,
                im.width,
                im.height,
                im.strides[0],
                C.byref(result),
                margin,
            )
            == 0
        )


class Landmarks(C.Structure):
    _fields_ = [
        ("points", F * 560),
        ("presence", F),
        ("yaw", F),
        ("pitch", F),
        ("roll", F),
        ("count", Int32),
        ("pose_valid", Int32),
    ]

    @property
    def xy(self):
        return (
            np.ctypeslib.as_array(self.points)[: 2 * self.count].reshape(-1, 2).copy()
        )

    def as_dict(self):
        return dict(
            points=self.xy.tolist(),
            presence=self.presence,
            pose=[self.yaw, self.pitch, self.roll] if self.pose_valid else None,
        )


class Mesh:
    def __init__(self, model=ROOT / "models/mesh.fd", *, workers=1, detector=None):
        """With detector, share scratch and serialize calls across both handles."""
        if not isinstance(workers, int) or not 1 <= workers <= 64:
            raise ValueError("Choose between 1 and 64 workers")
        if detector is not None and (
            not isinstance(detector, Detector) or not detector._ptr
        ):
            raise ValueError("Pair with an open Detector")
        self._lib = detector._lib if detector is not None else native()
        self._ptr = PTR()
        self._lib.fd_mesh_create.argtypes = [C.c_char_p, C.POINTER(PTR)]
        self._lib.fd_mesh_destroy.argtypes = [PTR]
        self._lib.fd_mesh_destroy.restype = None
        self._lib.fd_mesh_memory_bytes.argtypes = [PTR]
        self._lib.fd_mesh_memory_bytes.restype = C.c_size_t
        self._lib.fd_landmarks.argtypes = [
            PTR,
            C.POINTER(Image),
            C.POINTER(Face),
            Int32,
            C.POINTER(Landmarks),
        ]
        if detector is not None:
            if not hasattr(self._lib, "fd_mesh_create_for_engine"):
                raise RuntimeError("Rebuild FDSDK with shared workspace support")
            create = self._lib.fd_mesh_create_for_engine
            create.argtypes = [PTR, C.c_char_p, Int32, C.POINTER(PTR)]
            status = create(
                detector._ptr, os.fsencode(model), workers, C.byref(self._ptr)
            )
            if status == 1:
                raise ValueError("Detector already paired with another mesh")
        elif workers == 1:
            status = self._lib.fd_mesh_create(os.fsencode(model), C.byref(self._ptr))
        else:
            if not hasattr(self._lib, "fd_mesh_create_workers"):
                raise RuntimeError("Rebuild FDSDK with parallel landmark support")
            create = self._lib.fd_mesh_create_workers
            create.argtypes = [C.c_char_p, Int32, C.POINTER(PTR)]
            status = create(os.fsencode(model), workers, C.byref(self._ptr))
        if status:
            raise ValueError(f"Cannot load face mesh at {model}")

    def close(self):
        if getattr(self, "_ptr", None):
            self._lib.fd_mesh_destroy(self._ptr)
            self._ptr = PTR()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    @property
    def memory(self):
        return self._lib.fd_mesh_memory_bytes(self._ptr)

    def predict(self, frame, face, count=106, fmt="bgr", rotation=0):
        if count not in (106, 240, 280):
            raise ValueError("Choose 106, 240 or 280 points")
        view = image_view(frame, fmt, rotation)
        out = Landmarks()
        if self._lib.fd_landmarks(
            self._ptr, C.byref(view), C.byref(face), count, C.byref(out)
        ):
            raise ValueError("Invalid face or image")
        return out

    def predict_batch(self, frame, faces, count=106, fmt="bgr", rotation=0):
        """One result per observed face in input order. Check each result's count."""
        faces = list(faces)
        if len(faces) > 64 or count not in (106, 240, 280):
            raise ValueError("Use up to 64 faces and 106, 240 or 280 points")
        if not hasattr(self._lib, "fd_landmarks_batch"):
            raise RuntimeError("Rebuild FDSDK with batch landmark support")
        batch = self._lib.fd_landmarks_batch
        batch.argtypes = [
            PTR,
            C.POINTER(Image),
            C.POINTER(Face),
            Int32,
            Int32,
            C.POINTER(Landmarks),
        ]
        view = image_view(frame, fmt, rotation)
        n = len(faces)
        observations = (Face * n)(*faces)
        out = (Landmarks * n)()
        if batch(self._ptr, C.byref(view), observations, n, count, out):
            raise ValueError("Expected valid, observed faces from the input image")
        return list(out)
