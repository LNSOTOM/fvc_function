"""Spectral channel weighting and feature fusion."""

from torch import nn


class SpectralSE(nn.Module):
    def __init__(self, in_channels, reduction_ratio=4):
        """
        Args:
            in_channels: Number of input spectral channels
            reduction_ratio: Reduction factor for the bottleneck layer
        """
        super(SpectralSE, self).__init__()
        reduced_channels = max(in_channels // reduction_ratio, 1)

        # Global average pooling (spatial dimensions)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Spectral encoder: FC layers for channel recalibration
        self.fc = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, return_weights=False):
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
            return_weights: If True, returns (output, weights)
        Returns:
            If return_weights=False: Recalibrated tensor of shape (B, C, H, W)
            If return_weights=True: (recalibrated tensor, channel weights (B, C))
        """
        b, c, _, _ = x.size()

        # Squeeze: Global spatial pooling -> (B, C, 1, 1)
        y = self.gap(x)

        # Flatten to (B, C)
        y = y.view(b, c)

        # Excitation: Channel-wise weights -> (B, C)
        weights = self.fc(y)

        # Reshape to (B, C, 1, 1) for broadcasting
        weights_broadcast = weights.view(b, c, 1, 1)

        # Scale input by learned weights
        output = x * weights_broadcast.expand_as(x)

        if return_weights:
            return output, weights  # Return (B, C) weights for analysis
        return output


class SpectralFeatureFusion(nn.Module):
    def __init__(self, channels, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            # Channel attention for feature fusion
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // 4, channels, kernel_size=1),
                nn.Sigmoid()
            )

    def forward(self, x):
        if self.use_attention:
            attention = self.channel_attention(x)
            return x * attention
        return x
