"""Extract a 106-point CPU graph from MediaPipe's 192px face and iris model."""

import csv
from functools import lru_cache

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from flatbuffers import flexbuffers

from assets import ROOT, fetch, pack_file


def main():
    src = fetch("attention").read_bytes()
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(src))
    graph = model.subgraphs[0]
    ops = fb.BuiltinOperator
    tensors = {}
    layers = {}
    windows = []
    for op in graph.operators:
        index = model.operatorCodes[op.opcodeIndex]
        code = max(index.deprecatedBuiltinCode, index.builtinCode)
        out = int(op.outputs[0])
        layers[out] = (code, op)
        if code == ops.DEQUANTIZE:
            t = graph.tensors[op.inputs[0]]
            tensors[out] = model.buffers[t.buffer].data.view("<f2").reshape(t.shape)
        if out in (197, 198):
            opt = flexbuffers.Loads(bytearray(op.customOptions))
            points = opt["subset_idxs"]
            assert len(points) == 71 and opt["scale_x"] == opt["scale_y"] == 1.5
            assert [
                points.index(opt[key])
                for key in ("left_rotation_idx", "right_rotation_idx")
            ] == ([0, 8] if out == 197 else [8, 0])
            windows.extend(points)

    def params(out):
        return [tensors[i] for i in layers[out][1].inputs[1:]]

    @lru_cache(maxsize=None)
    def ancestors(out, stop):
        if out == stop:
            return set()
        code, op = layers[out]
        if code == ops.DEQUANTIZE:
            return set()
        used = {out}
        for i in op.inputs:
            if i in layers:
                used.update(ancestors(int(i), stop))
        return used

    def features(out, stop):
        packed = []
        for i in sorted(ancestors(out, stop)):
            code, op = layers[i]
            if code == ops.PRELU:
                packed.append(params(i)[0].ravel())
            elif code in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
                w, b = params(i)
                if code == ops.DEPTHWISE_CONV_2D:
                    layout = w
                elif i == 3:
                    layout = w.transpose(1, 2, 3, 0)
                else:
                    assert w.shape[1:3] == (1, 1)
                    layout = w.reshape(-1, 16, w.shape[-1]).transpose(0, 2, 1)
                packed.extend([b.ravel(), layout.ravel()])
        return np.concatenate(packed)

    def regression(out, indices):
        w, b = params(out)
        return np.column_stack(
            (b[indices], w[indices].reshape(len(indices), -1))
        ).ravel()

    with (ROOT / "models/landmark-map.csv").open() as stream:
        ids = [int(row["mesh_v2_index"]) for row in csv.DictReader(stream)][:106]
    assert ids[-2:] == [468, 473] and max(ids[:-2]) < 468
    xy = [3 * i + j for i in ids[:-2] for j in (0, 1)]
    xyz = xy + [3 * i + 2 for i in (33, 263, 234, 454, 10, 152)]
    # The original eye windows use 71 vertices on each side. All are
    # predicted by the face branch, even the ones absent from the public map.
    xyz.extend(3 * i + j for i in windows for j in (0, 1))
    blocks = [
        features(183, 0),
        features(677, 200),
        features(681, 201),
        regression(710, [0]),
        regression(186, xyz),
        regression(690, [0, 1]),
        regression(696, [0, 1]),
    ]
    assert [len(block) for block in blocks] == [
        175152,
        119296,
        119296,
        289,
        498 * 289,
        258,
        258,
    ]
    data = np.concatenate(blocks).astype("<f2")
    assert np.isfinite(data).all()
    pack_file(ROOT / "models/mesh-192.fd", b"FDMA0106", data.tobytes())


if __name__ == "__main__":
    main()
