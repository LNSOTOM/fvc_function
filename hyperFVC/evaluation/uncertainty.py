"""Monte Carlo dropout uncertainty for FVC segmentation logits."""

import torch
from torch import Tensor, nn


def enable_mc_dropout(model: nn.Module) -> None:
    """Enable stochastic dropout without enabling batch normalization training."""
    dropout_types = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                     nn.AlphaDropout, nn.FeatureAlphaDropout)
    for module in model.modules():
        if isinstance(module, dropout_types):
            module.train()


@torch.no_grad()
def mc_dropout_prediction(
    model: nn.Module, image: Tensor, num_passes: int = 50,
) -> tuple[Tensor, Tensor]:
    """Return the per-class mean and sample standard deviation of model logits.

    The model must return a tensor shaped (batch, classes, height, width).
    Dropout uses the rates configured in the trained model. The model's
    original training and evaluation modes are restored after sampling.
    """
    if num_passes < 2:
        raise ValueError("Monte Carlo dropout needs at least two passes")
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        enable_mc_dropout(model)
        mean = model(image).clone()
        if mean.dtype in (torch.float16, torch.bfloat16):
            mean = mean.float()
        sum_squared = torch.zeros_like(mean)
        for count in range(2, num_passes + 1):
            logits = model(image).to(dtype=mean.dtype)
            delta = logits - mean
            mean.add_(delta / count)
            sum_squared.add_(delta * (logits - mean))
        return mean, sum_squared.div_(num_passes - 1).clamp_min_(0).sqrt_()
    finally:
        for module, training in modes:
            module.training = training


def mc_dropout_uncertainty(
    model: nn.Module,
    image: Tensor,
    num_passes: int = 50,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Average the logit standard deviations over classes to give a pixel map.

    A supplied (height, width) or (batch, height, width) validity mask is
    applied to the output. Pixels marked invalid are returned as NaN.
    """
    _, standard_deviation = mc_dropout_prediction(model, image, num_passes)
    uncertainty = standard_deviation.mean(dim=1)
    if valid_mask is not None:
        if valid_mask.shape not in (uncertainty.shape, uncertainty.shape[-2:]):
            raise ValueError("The validity mask must match the output spatial shape")
        uncertainty.masked_fill_(~valid_mask.to(device=uncertainty.device, dtype=torch.bool), torch.nan)
    return uncertainty
