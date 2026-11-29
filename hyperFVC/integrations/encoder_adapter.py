"""Attach an existing spectral adapter to a compatible image encoder."""

from torch import nn


def with_spectral_adapter(adapter: nn.Module, encoder: nn.Module) -> nn.Sequential:
    """Return a module that projects input bands before calling the encoder."""
    return nn.Sequential(adapter, encoder)
