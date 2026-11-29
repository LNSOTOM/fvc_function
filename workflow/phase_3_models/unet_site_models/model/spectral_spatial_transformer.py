"""Compact spectral-spatial transformer U-Net for dense hyperspectral segmentation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SpectralSpatialTransformerUNet(nn.Module):
    """Apply spectral-spatial 3D convolutions and spectral attention before a U-Net decoder."""

    def __init__(self, in_channels: int, out_channels: int, spectral_features: int = 16) -> None:
        super().__init__()
        if in_channels < 8:
            raise ValueError(
                "SpectralSpatialTransformerUNet requires at least 8 ordered input bands; "
                f"got {in_channels}."
            )
        if spectral_features % 4:
            raise ValueError("spectral_features must be divisible by four.")

        self.spectral_stem = nn.Sequential(
            nn.Conv3d(
                1, 8, kernel_size=(7, 3, 3), stride=(4, 2, 2), padding=(3, 1, 1), bias=False
            ),
            nn.BatchNorm3d(8),
            nn.GELU(),
            nn.Conv3d(
                8, spectral_features, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm3d(spectral_features),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=spectral_features,
            nhead=4,
            dim_feedforward=spectral_features * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spectral_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.encoder0 = _ConvBlock(spectral_features, 32)
        self.encoder1 = _ConvBlock(32, 64)
        self.encoder2 = _ConvBlock(64, 128)
        self.bottleneck = _ConvBlock(128, 192)
        self.decoder2 = _ConvBlock(192 + 128, 128)
        self.decoder1 = _ConvBlock(128 + 64, 64)
        self.decoder0 = _ConvBlock(64 + 32, 32)

        self.full_resolution_skip = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.refine = _ConvBlock(48, 32)
        self.classifier = nn.Conv2d(32, out_channels, kernel_size=1)

    @staticmethod
    def _sinusoidal_positions(length: int, width: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, width, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / width)
        )
        encoding = torch.zeros(length, width, device=device, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies[: encoding[:, 1::2].shape[1]])
        return encoding

    def _encode_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        batch, features, bands, height, width = x.shape
        tokens = x.permute(0, 3, 4, 2, 1).reshape(batch * height * width, bands, features)
        positions = self._sinusoidal_positions(bands, features, x.device)
        tokens = self.spectral_transformer(tokens + positions.unsqueeze(0))
        return tokens.mean(dim=1).reshape(batch, height, width, features).permute(0, 3, 1, 2)

    @staticmethod
    def _upsample_to(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected input shape (batch, bands, height, width), got {tuple(x.shape)}.")
        full_resolution = self.full_resolution_skip(x)
        spectral = self.spectral_stem(x.unsqueeze(1))
        spatial = self._encode_spectrum(spectral)

        skip0 = self.encoder0(spatial)
        skip1 = self.encoder1(F.max_pool2d(skip0, kernel_size=2, ceil_mode=True))
        skip2 = self.encoder2(F.max_pool2d(skip1, kernel_size=2, ceil_mode=True))
        x = self.bottleneck(F.max_pool2d(skip2, kernel_size=2, ceil_mode=True))
        x = self.decoder2(torch.cat((self._upsample_to(x, skip2), skip2), dim=1))
        x = self.decoder1(torch.cat((self._upsample_to(x, skip1), skip1), dim=1))
        x = self.decoder0(torch.cat((self._upsample_to(x, skip0), skip0), dim=1))
        x = F.interpolate(x, size=full_resolution.shape[-2:], mode="bilinear", align_corners=False)
        x = self.refine(torch.cat((x, full_resolution), dim=1))
        return self.classifier(x)
