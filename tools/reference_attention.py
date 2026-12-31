"""Optional CPU oracle for the exported 192px network (mediapipe 0.10.21)."""

import csv
import json
import sys

import cv2
import mediapipe as mp
import numpy as np

from assets import ROOT, fetch
from fdsdk import Face, Mesh
from fdsdk.fixtures import portrait


def main():
    model = fetch("attention")
    text = f"""
    input_stream: "image"
    node {{
     calculator: "ImageToTensorCalculator"
     input_stream: "IMAGE:image"
     output_stream: "TENSORS:in"
     options {{ [mediapipe.ImageToTensorCalculatorOptions.ext] {{
       output_tensor_width: 192 output_tensor_height: 192
       output_tensor_float_range {{ min: 0.0 max: 1.0 }}
     }} }}
    }}
    node {{
     calculator: "TfLiteCustomOpResolverCalculator"
     output_side_packet: "OP_RESOLVER:ops"
    }}
    node {{
     calculator: "InferenceCalculator"
     input_stream: "TENSORS:in"
     input_side_packet: "OP_RESOLVER:ops"
     output_stream: "TENSORS:out"
     options {{ [mediapipe.InferenceCalculatorOptions.ext] {{
     model_path: "{model}"
     delegate {{xnnpack {{ num_threads: 1 }} }}
     }} }}
    }}
    node {{
     calculator: "SplitTensorVectorCalculator"
     input_stream: "out"
     output_stream: "base"
     output_stream: "left"
     output_stream: "right"
     options {{ [mediapipe.SplitVectorCalculatorOptions.ext] {{
     ranges {{begin: 0 end: 1}} ranges {{begin: 4 end: 5}} ranges {{begin: 5 end: 6}}
     }} }}
    }}
    """
    for name, n in [("base", 468), ("left", 5), ("right", 5)]:
        text += f"""
    output_stream: "{name}_xy"
    node {{
     calculator: "TensorsToLandmarksCalculator"
     input_stream: "TENSORS:{name}"
     output_stream: "LANDMARKS:{name}_xy"
     options {{ [mediapipe.TensorsToLandmarksCalculatorOptions.ext] {{
     num_landmarks: {n} input_image_width: 192 input_image_height: 192
     }} }}
    }}
    """
    result = {}
    graph = mp.CalculatorGraph(graph_config=text)

    def receive(name, packet):
        result[name] = np.array(
            [(p.x, p.y) for p in mp.packet_getter.get_proto(packet).landmark]
        )

    for key in ("base", "left", "right"):
        graph.observe_output_stream(key + "_xy", receive)
    graph.start_run()
    try:
        with (ROOT / "models/landmark-map.csv").open() as f:
            ids = [int(row["mesh_v2_index"]) for row in csv.DictReader(f)][:106]
        with Mesh(ROOT / "models/mesh-192.fd", workers=2) as m:
            for i, angle in enumerate((0, 15, -25, 5)):
                src = portrait()[16:208, 128:320].copy()
                src = cv2.warpAffine(
                    src, cv2.getRotationMatrix2D((96, 96), angle, 1.0), (192, 192)
                )
                graph.add_packet_to_input_stream(
                    "image",
                    mp.packet_creator.create_image_frame(
                        data=cv2.cvtColor(src, cv2.COLOR_BGR2RGB),
                        image_format=mp.ImageFormat.SRGB,
                    ).at(i),
                )
                graph.wait_until_idle()
                ref = np.concatenate(
                    [result[k + "_xy"] for k in ("base", "left", "right")]
                )[ids]
                p = m.predict(src, Face(32, 32, 128, 128, 1))
                delta = np.linalg.norm(ref - p.xy, axis=1)
                print(
                    f"{angle} degrees, max distance {delta.max():.8f} px",
                    file=sys.stderr,
                )
                if i == 0:
                    print(json.dumps(ref.round(5).tolist(), separators=(",", ":")))
                assert p.count == 106 and delta.max() < 0.003, (angle, delta.max())
    finally:
        graph.close()


if __name__ == "__main__":
    main()
