"""Expose semantic logits from a multi-output segmentation model."""

from torch import nn


class SemanticLogits(nn.Module):
    """Select semantic logits from the tensor or tuple emitted by the FVC U-Net."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images):
        output = self.model(images)
        return output[0] if isinstance(output, tuple) else output
