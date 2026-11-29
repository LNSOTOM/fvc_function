from __future__ import annotations

import os

import tensorrt as trt


def postprocess(network):
    count = int(os.environ.get("POLY_FORCE_LAST_N", "317"))
    first = max(0, network.num_layers - count)
    print(f"Forcing TensorRT layers [{first}, {network.num_layers}) to FP32")

    for index in range(first, network.num_layers):
        layer = network.get_layer(index)
        floating_outputs = [
            output_index
            for output_index in range(layer.num_outputs)
            if layer.get_output(output_index) is not None
            and layer.get_output(output_index).dtype in (trt.float16, trt.float32)
        ]
        if not floating_outputs:
            continue
        layer.precision = trt.float32