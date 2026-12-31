"""Rewrite the 192px model for single-plane luminance and shared face/eye regressions."""

import hashlib

import numpy as np

from assets import ROOT, pack_file

SOURCE = "92a619fb63a3722f89c4ed548d87e5c21fa405240c1445452ab2510b6f3e0950"


def program(src):
    if hashlib.sha256(src).hexdigest() != SOURCE:
        raise ValueError("Expected the original FDSDK 192px RGB model")
    w = np.frombuffer(src, dtype="<f2", offset=12)
    # For a neutral RGB input (L, L, L), sum the three filters into one
    # before rounding to storage precision. Keep the model's bias unchanged.
    rgb = w[16:448].reshape(9, 3, 16)
    mono = rgb.astype(np.float32).sum(axis=1).astype("<f2")
    # A vertex may be requested by the public map and the eye transformer.
    # Share only byte-identical rows, including their FP16 bias.
    head = 175152 + 2 * 119296
    rows = w[head : head + 499 * 289].reshape(499, 289)
    unique = {}
    indices = np.array(
        [unique.setdefault(row.tobytes(), len(unique)) for row in rows], dtype="<u2"
    )
    if len(unique) != 427:
        raise ValueError("Unexpected face regression layout")
    return b"".join(
        [
            w[:16].tobytes(),
            mono.tobytes(),
            # Keep the original first layer for small faces. Both stem
            # variants feed the same remaining layers and coordinate heads.
            w[:head].tobytes(),
            *unique.keys(),
            w[head + rows.size :].tobytes(),
            indices.tobytes(),
        ]
    )


if __name__ == "__main__":
    models = ROOT / "models"
    data = program((models / "mesh-192.fd").read_bytes())
    pack_file(models / "mesh-192-wsp.fd", b"FDWY0106", data)
