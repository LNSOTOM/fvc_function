"""Predict class IDs without adapting model weights."""

import torch


@torch.inference_mode()
def predict_classes(model, images):
    """Return argmax class IDs from a model that emits B×C×H×W logits."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        logits = model(images)
        return logits.argmax(dim=1)
    finally:
        for module, training in modes:
            module.training = training
