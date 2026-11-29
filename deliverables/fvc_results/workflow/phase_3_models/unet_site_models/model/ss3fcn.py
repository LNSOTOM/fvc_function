"""PyTorch reimplementation of the published SS3FCN hyperspectral baseline."""

from collections.abc import Sequence

import torch
from torch import nn


class _Conv3dBlock(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int],
        stride: tuple[int, int, int],
        padding: tuple[int, int, int],
    ) -> None:
        super().__init__(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )


class SS3FCN(nn.Module):
    """Dual-branch spectral-spatial fully convolutional network.

    This follows Zou et al. (2020): a shared spectral reduction stem feeds a
    3x3x3 spectral-spatial branch and a 1x1x3 spectral branch. The original
    implementation retains a short spectral axis at the classifier and sums
    class probabilities over it. Here, class logits are averaged over that
    axis so the repository's existing cross-entropy and focal losses can be
    applied directly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stem_kernel_size: int = 10,
        stem_stride: int = 5,
        spatial_channels: Sequence[int] = (64, 128, 256, 256),
        spectral_channels: Sequence[int] = (64, 128, 256, 512, 256),
    ) -> None:
        super().__init__()
        if in_channels < stem_kernel_size:
            raise ValueError(
                f"SS3FCN requires at least {stem_kernel_size} ordered input bands; "
                f"got {in_channels}."
            )
        if out_channels < 1:
            raise ValueError(f"out_channels must be positive; got {out_channels}.")
        if len(spatial_channels) != 4:
            raise ValueError("spatial_channels must contain four encoder widths.")
        if len(spectral_channels) != 5:
            raise ValueError("spectral_channels must contain five encoder widths.")
        if any(channel < 1 for channel in (*spatial_channels, *spectral_channels)):
            raise ValueError("All SS3FCN branch widths must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stem_kernel_size = stem_kernel_size
        self.stem_stride = stem_stride

        self.stem = _Conv3dBlock(
            1,
            64,
            kernel_size=(stem_kernel_size, 1, 1),
            stride=(stem_stride, 1, 1),
            padding=(0, 0, 0),
        )
        self.spatial_branch = self._make_branch(
            input_channels=64,
            widths=spatial_channels,
            kernel_size=(3, 3, 3),
            final_stride=2,
        )
        self.spectral_branch = self._make_branch(
            input_channels=64,
            widths=spectral_channels,
            kernel_size=(3, 1, 1),
            final_stride=1,
        )
        self.classifier = nn.Conv3d(
            spatial_channels[-1] + spectral_channels[-1],
            out_channels,
            kernel_size=1,
        )

        self.apply(self._initialize_weights)

    @staticmethod
    def _make_branch(
        input_channels: int,
        widths: Sequence[int],
        kernel_size: tuple[int, int, int],
        final_stride: int,
    ) -> nn.Sequential:
        layers = []
        for index, width in enumerate(widths):
            spectral_stride = final_stride if index == len(widths) - 1 else 2
            layers.append(
                _Conv3dBlock(
                    input_channels,
                    width,
                    kernel_size=kernel_size,
                    stride=(spectral_stride, 1, 1),
                    padding=(1, kernel_size[1] // 2, kernel_size[2] // 2),
                )
            )
            input_channels = width
        return nn.Sequential(*layers)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv3d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm3d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected input shape (batch, bands, height, width), got {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input bands, got {x.shape[1]}."
            )

        shared = self.stem(x.unsqueeze(1))
        spatial = self.spatial_branch(shared)
        spectral = self.spectral_branch(shared)
        if spatial.shape[2:] != spectral.shape[2:]:
            raise RuntimeError(
                "SS3FCN branches produced incompatible feature grids: "
                f"{tuple(spatial.shape[2:])} and {tuple(spectral.shape[2:])}."
            )

        logits = self.classifier(torch.cat((spatial, spectral), dim=1))
        return logits.mean(dim=2)
