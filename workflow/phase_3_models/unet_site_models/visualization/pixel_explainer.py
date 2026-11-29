"""Shared U-Net activation and selected-output-pixel interpretation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn


@dataclass
class PixelExplanation:
    """Results for one class logit at one output-map coordinate."""

    class_index: int
    y: int
    x: int
    logits: np.ndarray
    probabilities: np.ndarray
    prediction: np.ndarray
    input_attribution: np.ndarray
    band_attribution: np.ndarray
    activations: dict[str, np.ndarray]
    activation_attributions: dict[str, np.ndarray]
    channel_attributions: dict[str, np.ndarray]


def semantic_logits(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return the semantic logits from a semantic-only or multi-head U-Net output."""
    logits = output[0] if isinstance(output, tuple) else output
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise ValueError(
            "Expected semantic logits with shape (batch, classes, height, width); "
            f"got {type(logits).__name__} with shape {getattr(logits, 'shape', None)}."
        )
    return logits


def load_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Build the configured U-Net and load plain or Lightning checkpoint weights."""
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")

    from model.unet_module import UNetModule

    model = UNetModule()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint does not contain a state dictionary: {checkpoint_path}")

    if any(str(key).startswith("model.") for key in state):
        state = {
            key.removeprefix("model."): value
            for key, value in state.items()
            if key.startswith("model.")
        }
    incompatible = model.model.load_state_dict(state, strict=False)

    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(
            "Checkpoint is incompatible with the current SENSOR_PROFILE/configuration. "
            f"Missing keys: {incompatible.missing_keys[:10]}; "
            f"unexpected keys: {incompatible.unexpected_keys[:10]}."
        )
    return model.to(target_device).eval()


def load_raster_patch(
    raster_path: str | Path,
    patch_size: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, dict]:
    """Load a centered model-ready raster patch using the training band-selection rules."""
    import config_param
    from dataset.image_preprocessing import load_raw_multispectral_image

    raster_path = Path(raster_path).expanduser()
    if not raster_path.is_file():
        raise FileNotFoundError(f"Predictor raster does not exist: {raster_path}")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}.")

    image, profile = load_raw_multispectral_image(
        str(raster_path),
        target_channels=config_param.IN_CHANNELS,
        selected_band_indices=getattr(config_param, "SELECTED_BAND_INDICES", None),
        patch_size_override=patch_size,
    )
    if image.shape[0] != config_param.IN_CHANNELS:
        raise ValueError(
            f"Loaded {image.shape[0]} bands, but the configured model expects "
            f"{config_param.IN_CHANNELS}. Check SENSOR_PROFILE and BAND_INDICES."
        )

    image = np.asarray(image, dtype=np.float32)
    image[~np.isfinite(image)] = 0.0
    tensor = torch.from_numpy(image).unsqueeze(0).to(torch.device(device))
    return tensor, profile


def list_visualizable_layers(model: nn.Module) -> list[str]:
    """List leaf layers whose 4-D outputs can be inspected or ablated."""
    layer_names = []
    for name, module in model.named_modules():
        if not name or any(module.children()):
            continue
        if isinstance(
            module,
            (
                nn.Conv2d,
                nn.ConvTranspose2d,
                nn.MaxPool2d,
                nn.BatchNorm2d,
                nn.ReLU,
                nn.GELU,
            ),
        ):
            layer_names.append(name)
    return layer_names


def _module_lookup(model: nn.Module, layer_names: Iterable[str]) -> dict[str, nn.Module]:
    available = dict(model.named_modules())
    requested = list(dict.fromkeys(layer_names))
    missing = [name for name in requested if name not in available]
    if missing:
        raise ValueError(f"Unknown layer name(s): {missing}")
    return {name: available[name] for name in requested}


def explain_pixel(
    model: nn.Module,
    model_input: torch.Tensor,
    class_index: int,
    y: int,
    x: int,
    layer_names: Iterable[str] = (),
) -> PixelExplanation:
    """Backpropagate one semantic logit to inputs and selected layer activations."""
    if model_input.ndim != 4 or model_input.shape[0] != 1:
        raise ValueError(
            f"model_input must have shape (1, channels, height, width), got {tuple(model_input.shape)}."
        )

    modules = _module_lookup(model, layer_names)
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def capture(name: str):
        def hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor) and output.ndim == 4:
                output.retain_grad()
                captured[name] = output

        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(capture(name)))

    input_for_grad = model_input.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    try:
        logits = semantic_logits(model(input_for_grad))
        _, classes, height, width = logits.shape
        if not 0 <= class_index < classes:
            raise ValueError(f"class_index must be in [0, {classes - 1}], got {class_index}.")
        if not 0 <= y < height or not 0 <= x < width:
            raise ValueError(
                f"Output coordinate (y={y}, x={x}) is outside height={height}, width={width}."
            )

        probabilities = torch.softmax(logits, dim=1)
        target = logits[0, class_index, y, x]
        target.backward()

        if input_for_grad.grad is None:
            raise RuntimeError("The selected output pixel did not produce an input gradient.")
        input_contribution = (input_for_grad.grad * input_for_grad).detach().abs()[0]
        input_attribution = input_contribution.sum(dim=0).cpu().numpy()
        band_attribution = input_contribution.sum(dim=(1, 2)).cpu().numpy()
        band_total = float(band_attribution.sum())
        if band_total > 0:
            band_attribution = band_attribution / band_total

        activations: dict[str, np.ndarray] = {}
        activation_attributions: dict[str, np.ndarray] = {}
        channel_attributions: dict[str, np.ndarray] = {}
        for name, activation in captured.items():
            activations[name] = activation.detach()[0].cpu().numpy()
            if activation.grad is None:
                continue
            contribution = (activation.grad * activation).detach().abs()[0]
            activation_attributions[name] = contribution.sum(dim=0).cpu().numpy()
            channel_values = contribution.sum(dim=(1, 2)).cpu().numpy()
            channel_total = float(channel_values.sum())
            if channel_total > 0:
                channel_values = channel_values / channel_total
            channel_attributions[name] = channel_values

        return PixelExplanation(
            class_index=class_index,
            y=y,
            x=x,
            logits=logits.detach()[0].cpu().numpy(),
            probabilities=probabilities.detach()[0].cpu().numpy(),
            prediction=logits.detach().argmax(dim=1)[0].cpu().numpy(),
            input_attribution=input_attribution,
            band_attribution=band_attribution,
            activations=activations,
            activation_attributions=activation_attributions,
            channel_attributions=channel_attributions,
        )
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def ablate_activation_channel(
    model: nn.Module,
    model_input: torch.Tensor,
    layer_name: str,
    channel_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero one activation channel and return baseline and ablated semantic logits."""
    module = _module_lookup(model, [layer_name])[layer_name]
    baseline = semantic_logits(model(model_input)).detach()

    def ablate(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError(f"Layer {layer_name!r} does not produce a 4-D activation tensor.")
        if not 0 <= channel_index < output.shape[1]:
            raise ValueError(
                f"channel_index must be in [0, {output.shape[1] - 1}] for {layer_name}, "
                f"got {channel_index}."
            )
        modified = output.clone()
        modified[:, channel_index] = 0
        return modified

    handle = module.register_forward_hook(ablate)
    try:
        ablated = semantic_logits(model(model_input)).detach()
    finally:
        handle.remove()
    return baseline, ablated
