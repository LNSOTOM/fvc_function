"""Spectral channel projection and transformer layers."""

import torch
from torch import nn

from .channel_attention import SpectralSE


class SpectralAdapter(nn.Module):
    def __init__(self, in_channels, out_channels, reduction_ratio=8, adapter_type="mlp", use_residual=True):
        super().__init__()
        self.se = SpectralSE(in_channels, reduction_ratio)
        self.last_band_weights = None
        self.use_residual = use_residual and (in_channels == out_channels)

        if adapter_type == "1x1":
            self.spectral_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            )
        elif adapter_type == "mlp":
            hidden = max(out_channels * 2, out_channels)
            self.spectral_conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            )
        elif adapter_type == "multiscale":
            # Multi-scale spectral processing for better discrimination
            hidden = max(out_channels * 2, out_channels)
            # Path 1: Direct 1x1 conv
            self.path1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.GELU(),
            )
            # Path 2: Deep spectral encoding
            self.path2 = nn.Sequential(
                nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, out_channels // 2, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels // 2),
                nn.GELU(),
            )
            self.fusion = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            )
            # Don't use lambda - create a flag for multiscale processing
            self.is_multiscale = True
        else:
            raise ValueError(f"adapter_type must be '1x1', 'mlp', or 'multiscale', got {adapter_type}")

        # Set flag for non-multiscale types
        if not hasattr(self, 'is_multiscale'):
            self.is_multiscale = False

        # Projection for residual if needed
        if self.use_residual and in_channels != out_channels:
            self.residual_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.residual_proj = None

    def forward(self, x):
        identity = x

        # Apply SE attention and get weights
        x_se, weights = self.se(x, return_weights=True)
        self.last_band_weights = weights  # [B, Cin] - store for analysis

        # Apply spectral convolution
        if self.is_multiscale:
            x_out = self.fusion(torch.cat([self.path1(x_se), self.path2(x_se)], dim=1))
        else:
            x_out = self.spectral_conv(x_se)

        # Add residual connection if enabled
        if self.use_residual:
            if self.residual_proj is not None:
                identity = self.residual_proj(identity)
            x_out = x_out + identity

        return x_out


class SpectralTransformer(nn.Module):
    """Transformer-style self-attention over spectral channels (bands).

    Important: implemented WITHOUT torch.nn.MultiheadAttention / SDPA kernels to
    avoid CUDA backend incompatibilities that can surface as
    "CUDA error: invalid configuration argument".

    Operates per-pixel: for each spatial location, attends across channels.
    Input/Output: (B, C, H, W) -> (B, C, H, W)
    """

    def __init__(self, num_bands: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.num_layers = num_layers
        self.scale = float(max(1, num_bands)) ** -0.5

        # QKV computed with 1x1 convs (channel mixing only)
        self.q_proj = nn.Conv2d(num_bands, num_bands, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(num_bands, num_bands, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(num_bands, num_bands, kernel_size=1, bias=False)

        self.out_proj = nn.Conv2d(num_bands, num_bands, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=num_bands)  # LN-like over channels

        # Simple FFN (channel-wise) like transformer MLP
        hidden = max(4, num_bands * 2)
        self.ffn = nn.Sequential(
            nn.Conv2d(num_bands, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden, num_bands, kernel_size=1, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Per-layer residual blocks
        for _ in range(self.num_layers):
            residual = x
            x_norm = self.norm(x)

            q = self.q_proj(x_norm)
            k = self.k_proj(x_norm)
            v = self.v_proj(x_norm)

            # Compute attention across channels (global per-image, not per-pixel).
            #
            # Why: per-pixel channel attention scales with N=B*H*W and quickly OOMs when
            # PATCH_SIZE=0 (full tiles). A global (B, C, C) channel-mixing attention keeps
            # the same intent (adaptive channel interactions) while removing the H*W factor.
            b, c, h, w = q.shape
            q_pool = q.mean(dim=(2, 3))  # (B, C)
            k_pool = k.mean(dim=(2, 3))  # (B, C)

            attn_logits = (q_pool.unsqueeze(-1) * k_pool.unsqueeze(1)) * self.scale  # (B, C, C)
            attn = torch.softmax(attn_logits, dim=-1)
            attn = self.dropout(attn)

            v_flat = v.view(b, c, h * w)  # (B, C, HW)
            out = torch.bmm(attn, v_flat).view(b, c, h, w)  # (B, C, H, W)
            out = self.out_proj(out)

            x = residual + out
            x = x + self.ffn(self.norm(x))

        return x
