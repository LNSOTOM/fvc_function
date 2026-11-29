"""U-Net for multispectral and hyperspectral segmentation."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from ..spectral.adapter import SpectralAdapter, SpectralTransformer
from ..spectral.channel_attention import SpectralFeatureFusion, SpectralSE


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_prob=0.3):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob),
        )

    def forward(self, x):
        return self.conv(x)

#%%
'''' Main UNetModel class implementing the U-Net architecture with Enhanced Spectral Attention'''
## UNetModel with hierarchical spectral SE attention and feature fusion for multispectral/hyperspectral data
class UNetModel(nn.Module):
    def __init__(self, in_channels, out_channels,
                 features=[64, 128, 256, 512, 1024], dropout_prob=0.3,  #gives 3 pooling ops: 256→128→64→32→16 (minimum 16×16)
                 use_spectral_adapter=True,
                 se_reduction_ratio=8,
                 adapter_out_channels=32,
                 adapter_type="mlp",
                 use_hierarchical_spectral_attention=True,
                 use_spectral_fusion=True,
                 use_structure_head=False,
                 structure_classes=5,
                 use_instance_head=False, *, amp_safe_stem=False,
                 use_spectral_transformer=False, spectral_transformer_layers=1,
                 spectral_transformer_dropout=0.1):
        """
        Args:
            in_channels: Number of input spectral channels (5 for multispectral, 100+ for hyperspectral)
            out_channels: Number of output classes
            features: List of feature dimensions for each encoder/decoder level
            dropout_prob: Dropout probability
            use_spectral_adapter: Whether to use spectral adapter with SE attention
            se_reduction_ratio: Reduction ratio for SE blocks
            adapter_out_channels: Output channels from spectral adapter
            adapter_type: Type of spectral adapter ('1x1', 'mlp', or 'multiscale')
            use_hierarchical_spectral_attention: Apply spectral attention at encoder levels
            use_spectral_fusion: Use spectral feature fusion modules
        """
        super(UNetModel, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.use_spectral_adapter = use_spectral_adapter
        self.use_hierarchical_spectral_attention = use_hierarchical_spectral_attention
        self.use_spectral_fusion = use_spectral_fusion
        self.amp_safe_stem = amp_safe_stem

        # Store for spectral attention analysis
        self.spectral_attention_weights = {}

        # Spectral Adapter: Process multispectral/hyperspectral input
        if use_spectral_adapter:
            self.spectral_adapter = SpectralAdapter(
                in_channels=in_channels,
                out_channels=adapter_out_channels,
                reduction_ratio=se_reduction_ratio,
                adapter_type=adapter_type,
                use_residual=True
            )

            self.use_spectral_transformer = use_spectral_transformer
            if self.use_spectral_transformer:
                self.spectral_transformer = SpectralTransformer(
                    num_bands=adapter_out_channels,
                    num_layers=spectral_transformer_layers,
                    dropout=spectral_transformer_dropout,
                )
            else:
                self.spectral_transformer = None

            # First encoder block takes adapted features
            encoder_in_channels = adapter_out_channels
        else:
            encoder_in_channels = in_channels
            self.use_spectral_transformer = False
            self.spectral_transformer = None

        # Hierarchical spectral attention modules for encoder levels
        if use_hierarchical_spectral_attention:
            self.spectral_attention_modules = nn.ModuleList()
            for feature in features:
                self.spectral_attention_modules.append(
                    SpectralSE(feature, reduction_ratio=se_reduction_ratio)
                )

        # Spectral fusion modules for encoder levels
        if use_spectral_fusion:
            self.spectral_fusion_modules = nn.ModuleList()
            for feature in features:
                self.spectral_fusion_modules.append(
                    SpectralFeatureFusion(feature, use_attention=True)
                )

        # Down part of UNET- Downsampling path (encoder)
        for idx, feature in enumerate(features):
            # Each DoubleConv block reduces the spatial dimensions and increases the number of channels
            self.downs.append(DoubleConv(encoder_in_channels, feature, dropout_prob))
            encoder_in_channels = feature

        # Up part of UNET - Upsampling path (decoder)
        for feature in reversed(features):
            # Upsampling followed by a DoubleConv block to increase spatial dimensions and decrease channels
            self.ups.append(
                nn.ConvTranspose2d(
                    feature * 2, feature, kernel_size=2, stride=2,
                )
            )
            self.ups.append(DoubleConv(feature * 2, feature, dropout_prob))

        # Bottom part of UNET - Bottleneck part (bridge between encoder and decoder)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout_prob)
        # Last top conv - Final convolution layer to map to output channels
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        self.use_structure_head = use_structure_head
        if use_structure_head:
            self.structure_head = nn.Conv2d(features[0], structure_classes, kernel_size=1)

        self.use_instance_head = use_instance_head
        if use_instance_head:
            self.center_head = nn.Conv2d(features[0], 1, kernel_size=1)
            self.offset_head = nn.Conv2d(features[0], 2, kernel_size=1)

    @staticmethod
    def _autocast_disabled_context(x):
        if torch.is_autocast_enabled() and x.device.type in {"cuda", "cpu"}:
            return torch.autocast(device_type=x.device.type, enabled=False)
        return nullcontext()

    def _run_encoder_block(self, x, idx):
        x = self.downs[idx](x)

        if self.use_hierarchical_spectral_attention:
            x_attn, attn_weights = self.spectral_attention_modules[idx](x, return_weights=True)
            self.spectral_attention_weights[f'encoder_{idx}'] = attn_weights
            x = x_attn

        if self.use_spectral_fusion:
            x = self.spectral_fusion_modules[idx](x)

        return x

    def forward(self, x):
        """
        Args:
            x: Input tensor (B, C_spectral, H, W)
        Returns:
            Output probability maps (B, num_classes, H, W)
        """
        skip_connections = []
        start_encoder_idx = 0

        # Apply spectral adapter if enabled
        if self.amp_safe_stem:
            with self._autocast_disabled_context(x):
                x = x.float()
                if self.use_spectral_adapter:
                    x = self.spectral_adapter(x)
                    if hasattr(self.spectral_adapter, 'last_band_weights'):
                        self.spectral_attention_weights['input'] = self.spectral_adapter.last_band_weights

                    if self.use_spectral_transformer and self.spectral_transformer is not None:
                        x = self.spectral_transformer(x)

                x = self._run_encoder_block(x, 0)
                skip_connections.append(x)
                x = self.pool(x)
                start_encoder_idx = 1
        elif self.use_spectral_adapter:
            x = self.spectral_adapter(x)
            # Store initial spectral weights
            if hasattr(self.spectral_adapter, 'last_band_weights'):
                self.spectral_attention_weights['input'] = self.spectral_adapter.last_band_weights

            if self.use_spectral_transformer and self.spectral_transformer is not None:
                x = self.spectral_transformer(x)

        # Downsample path - Forward pass through downsampling path with hierarchical attention
        for idx in range(start_encoder_idx, len(self.downs)):
            x = self._run_encoder_block(x, idx)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Upsample path with skip connections - Forward pass through upsampling path
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]

            if x.shape != skip_connection.shape:
                # x = F.interpolate(x, size=skip_connection.shape[2:])
                x = F.interpolate(x, size=skip_connection.shape[2:], mode='bilinear', align_corners=False)

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        decoder_features = x
        semantic = self.final_conv(decoder_features)

        if self.use_structure_head and self.use_instance_head:
            return (
                semantic,
                self.structure_head(decoder_features),
                torch.sigmoid(self.center_head(decoder_features)),
                self.offset_head(decoder_features),
            )
        if self.use_structure_head:
            return semantic, self.structure_head(decoder_features)
        if self.use_instance_head:
            return (
                semantic,
                torch.sigmoid(self.center_head(decoder_features)),
                self.offset_head(decoder_features),
            )
        return semantic
