"""Smoke test the exact replay entry point used in the mobile benchmark."""

import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fdsdk import ROOT
from fdsdk.fixtures import board


@pytest.mark.parametrize("expected", [10, 9])
def test_no_drop_replay_deadlines(tmp_path, expected):
    lib = Path(os.environ.get("FDSDK_LIB", ROOT / "build/libfdsdk.so"))
    exe = lib.parent / "fd_live_bench"
    if sys.platform != "linux" or not exe.is_file():
        pytest.skip("requires a Linux FD_TOOLS build")
    image, _ = board(1920, 1080, 10)
    n = 1920 * 1080
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).ravel()
    path = tmp_path / "frame.nv12"
    np.concatenate((yuv[:n], yuv[n:].reshape(2, -1).T.ravel())).tofile(path)
    args = [
        exe,
        ROOT / "models/yunet.fd",
        ROOT / "models/mesh.fd",
        path,
        1920,
        1080,
        0,
        320,
        5,
        30,
        10,
        2,
        expected,
        "every",
    ]
    r = json.loads(subprocess.check_output(list(map(str, args))))
    assert r["processed"] == r["slots"] == 5 and r["skipped"] == 0
    assert r["hold_frames"] == 0
    assert r["process_every_frame"] and r["mesh_calls"] == r["mesh_ok"] == 50
    assert r["budget_ms"] == 10
    assert r["paired_workspace"]
    assert r["sdk_bytes"] == r["engine_bytes"] + r["mesh_bytes"]
    assert r["sdk_bytes"] <= r["memory_limit_bytes"] == 4_000_000
    assert r["first_complete"] == (expected == 10)
    assert 0 < r["first_landmarks_ms"] <= r["first_call_ms"]
    assert r["landmark_budget_ms"] == 3
    assert r["landmarks_over_10ms"] <= r["landmarks_over_3ms"] <= 5
    assert r["all_landmarks_within_3ms"] <= r["all_landmarks_within_10ms"]
    assert r["all_landmarks_within_3ms"] == (
        5 - r["landmarks_over_3ms"] if expected == 10 else 0
    )
    assert r["landmarks_3ms_and_memory_pass"] == (
        expected == 10 and r["first_landmarks_ms"] <= 3 and not r["landmarks_over_3ms"]
    )
    assert r["landmarks_over_10ms"] <= r["wall_over_10ms"]
    assert r["all_106_within_10ms"] <= r["all_landmarks_within_10ms"]
    assert r["all_landmarks_within_10ms"] == (
        5 - r["landmarks_over_10ms"] if expected == 10 else 0
    )
    assert r["landmarks_and_memory_pass"] == (
        expected == 10
        and r["first_landmarks_ms"] <= 10
        and not r["landmarks_over_10ms"]
    )
    assert r["failed_slots"] == 5 - r["all_106_within_10ms"]
    assert r["all_106_within_5ms"] <= r["all_106_within_10ms"] <= r["all_106_frames"]
    assert r["wall_over_10ms"] <= r["arrival_over_10ms"] <= r["arrival_over_5ms"]
    assert r["all_106_frames"] == (5 if expected == 10 else 0)
    assert r["failed_slots"] == (r["arrival_over_10ms"] if expected == 10 else 5)
