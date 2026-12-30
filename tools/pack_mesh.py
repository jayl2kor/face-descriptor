"""Repack Face Mesh V2 (Apache-2.0) for FDSDK, retaining exact selected channels."""

import csv
import hashlib

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from assets import ROOT, fetch, pack_file


def select_points(vertices):
    # The layout is our own. No geometric interpolation or duplicated predictions.
    groups = {
        "outline": [
            127,
            234,
            93,
            132,
            58,
            172,
            136,
            150,
            149,
            176,
            148,
            152,
            377,
            400,
            378,
            379,
            365,
            397,
            288,
            361,
            323,
            454,
            356,
            10,
            168,
        ],
        "brows": [
            70,
            63,
            105,
            66,
            107,
            55,
            65,
            52,
            53,
            46,
            300,
            293,
            334,
            296,
            336,
            285,
            295,
            282,
            283,
            276,
        ],
        "eyes": [
            33,
            160,
            159,
            158,
            133,
            153,
            145,
            144,
            362,
            385,
            386,
            387,
            263,
            373,
            374,
            380,
        ],
        "nose": [6, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 64, 294],
        "lips": [
            61,
            185,
            40,
            39,
            37,
            0,
            267,
            269,
            270,
            409,
            291,
            375,
            321,
            405,
            314,
            17,
            84,
            181,
            91,
            146,
            78,
            81,
            13,
            311,
            308,
            402,
            14,
            178,
            95,
            324,
        ],
        "iris_centers": [468, 473],
    }
    ids = [v for group in groups.values() for v in group]
    assert len(ids) == len(set(ids)) == 106
    extra = {
        "iris": [469, 470, 471, 472, 474, 475, 476, 477],
        "lips_detail": [
            191,
            80,
            82,
            312,
            310,
            415,
            318,
            317,
            87,
            88,
            76,
            184,
            74,
            73,
            72,
            11,
            302,
            303,
            304,
            408,
            306,
            307,
            320,
            404,
            315,
            16,
            85,
            180,
            90,
            77,
        ],
        "eyes_detail": [
            246,
            161,
            157,
            173,
            155,
            154,
            163,
            7,
            398,
            384,
            388,
            466,
            249,
            390,
            381,
            382,
            130,
            247,
            30,
            29,
            27,
            28,
            56,
            190,
            359,
            467,
            260,
            259,
            257,
            258,
            286,
            414,
        ],
        "brows_detail": [156, 124, 35, 111, 117, 193, 9, 417, 346, 340, 265, 353, 383],
    }
    groups.update(extra)
    ids = [v for values in groups.values() for v in values]
    assert len(ids) == len(set(ids))
    # Deterministic coverage of cheeks and forehead, computed once on a neutral template.
    groups["surface"] = []
    while len(ids) < 280:
        delta = vertices[:, None, :] - vertices[[i for i in ids if i < 468]][None, :, :]
        j = int(np.argmax(np.min((delta * delta).sum(2), axis=1)))
        ids.append(j)
        groups["surface"].append(j)
    assert len(set(ids)) == 280
    with open(ROOT / "models/landmark-map.csv", "w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["fdsdk_index", "mesh_v2_index", "region", "included_in_106"])
        for name, indices in groups.items():
            for index in indices:
                rows.writerow(
                    [ids.index(index), index, name, int(ids.index(index) < 106)]
                )
    return ids


def main():
    vertices = np.array(
        [
            s.split()[1:]
            for s in fetch("canonical").read_text().splitlines()
            if s.startswith("v ")
        ],
        dtype=np.float64,
    )
    ids = select_points(vertices)
    # Six auxiliary depths for rigid pose axes: outer eye pair, cheeks, forehead, chin.
    depth = [33, 263, 234, 454, 10, 152]
    print("Pose slots", [ids.index(j) for j in depth])
    indices = [3 * i + c for i in ids for c in (0, 1)] + [3 * i + 2 for i in depth]
    blob = (ROOT / ".cache/mesh.tflite").read_bytes()
    if (
        hashlib.sha256(blob).hexdigest()
        != "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"
    ):
        raise ValueError("Unknown source model")
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(blob))
    g = model.subgraphs[0]
    ops = fb.BuiltinOperator
    weights, packed = {}, []
    for op in g.operators:
        code = model.operatorCodes[op.opcodeIndex].builtinCode
        if code == ops.DEQUANTIZE:
            tensor = g.tensors[op.inputs[0]]
            data = model.buffers[tensor.buffer].data.view("<f2").reshape(tensor.shape)
            weights[op.outputs[0]] = data
        elif code == ops.PRELU:
            packed.append(weights[op.inputs[1]].ravel())
        elif code in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
            out = op.outputs[0]
            if out == 471:  # Auxiliary blendshape prediction is not used.
                continue
            w, b = weights[op.inputs[1]], weights[op.inputs[2]]
            if out == 473:
                w, b = w[indices], b[indices]
            if out in (472, 473) or code == ops.DEPTHWISE_CONV_2D:
                layout = w
            elif w.shape[1] == 3:
                layout = w.transpose(1, 2, 3, 0)
            elif w.shape[1] == 2:
                layout = w.reshape(len(w) // 16, 16, -1).transpose(0, 2, 1)
            else:
                group = min(len(w), 16)
                layout = w.reshape(-1, group, w.shape[-1]).transpose(0, 2, 1)
            packed.extend([b.ravel(), layout.ravel()])
    data = np.concatenate(packed).astype("<f2")
    assert np.isfinite(data).all()
    dest = ROOT / "models/mesh.fd"
    pack_file(dest, b"FDM20002", data.tobytes())
    print(
        "Mesh",
        data.size,
        "parameters",
        dest.stat().st_size,
        "bytes",
        hashlib.sha256(dest.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
