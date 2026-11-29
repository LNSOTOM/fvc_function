"""Export semantic logits from a PyTorch model to ONNX."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def export_onnx(model, example_input, output_path):
    """Export opset 17 with dynamic batch size and the example's spatial size."""
    import onnx

    destination = Path(output_path)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with TemporaryDirectory(dir=destination.parent) as directory:
            artifact = Path(directory) / destination.name
            with torch.no_grad():
                torch.onnx.export(
                    model, example_input, str(artifact),
                    opset_version=17,
                    dynamo=False,
                    input_names=["input"],
                    output_names=["logits"],
                    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                )
            onnx.checker.check_model(str(artifact))
            artifact.replace(destination)
    finally:
        for module, training in modes:
            module.training = training
    return output_path
