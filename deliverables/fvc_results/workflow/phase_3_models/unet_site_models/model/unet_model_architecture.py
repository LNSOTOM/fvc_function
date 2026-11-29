#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  4 16:58:56 2023

@author: lauransotomayor
"""
# 1. Imports
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchsummary import summary
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from pytorch_lightning.loggers import TensorBoardLogger
import pytorch_lightning as pl
from PIL import Image
import tifffile as tiff
from pytorch_lightning.loggers import TensorBoardLogger  # Corrected import
import time

import numpy as np
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import torchvision

import math
from contextlib import nullcontext

from pytorch_lightning.loggers import TensorBoardLogger
import matplotlib.pyplot as plt
import rasterio

import config_param

import gc
def report_gpu():
    if torch.cuda.is_available():
        print(torch.cuda.list_gpu_processes())
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

#%%
######### SPECTRAL SQUEEZE-AND-EXCITATION MODULE #####################
'''Squeeze-and-Excitation module for spectral channel attention.
   Adaptively reweights spectral channels based on global spatial statistics.
   Produces per-sample channel weights of shape (B, C).
'''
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


#%%
######### SPECTRAL ADAPTER MODULE #####################
'''Enhanced spectral encoder/adapter for multispectral and hyperspectral inputs.
   Combines multi-scale spectral processing with SE attention and residual connections.
'''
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



#%%
######### SPECTRAL FEATURE FUSION MODULE #####################
'''Fuses spectral features at different encoder levels for enhanced discrimination.'''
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


#%%
######### 1_MODEL UNET ARCHITECTURE #####################
'''Basic building block for the U-Net consisting of two consecutive Conv-BatchNorm-ReLU-Dropout layers'''
# 2. Model Architecture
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
    def __init__(self, in_channels=config_param.IN_CHANNELS, out_channels=config_param.OUT_CHANNELS,
                 features=[64, 128, 256, 512, 1024], dropout_prob=0.3,  #gives 3 pooling ops: 256→128→64→32→16 (minimum 16×16)
                 use_spectral_adapter=True,
                 se_reduction_ratio=8,
                 adapter_out_channels=32,
                 adapter_type="mlp",
                 use_hierarchical_spectral_attention=True,
                 use_spectral_fusion=True,
                 use_structure_head=False,
                 structure_classes=5,
                 use_instance_head=False):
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
        self.amp_safe_stem = bool(getattr(config_param, "AMP_SAFE_STEM", False))
        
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

            self.use_spectral_transformer = bool(getattr(config_param, "USE_SPECTRAL_TRANSFORMER", False))
            if self.use_spectral_transformer:
                self.spectral_transformer = SpectralTransformer(
                    num_bands=adapter_out_channels,
                    num_layers=int(getattr(config_param, "SPECTRAL_TRANSFORMER_LAYERS", 1)),
                    dropout=float(getattr(config_param, "SPECTRAL_TRANSFORMER_DROPOUT", 0.1)),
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

def unet_model_print():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # moves the model to the selected device.
    model = UNetModel(
        in_channels=config_param.IN_CHANNELS, 
        out_channels=config_param.OUT_CHANNELS,
        use_spectral_adapter=True,
        se_reduction_ratio=4
    ).to(config_param.DEVICE)  # Move model to the appropriate device
    print(model)
    print(f"\n{'='*60}")
    print(f"Model Configuration:")
    print(f"  Input Channels (Spectral): {config_param.IN_CHANNELS}")
    print(f"  Output Channels (Classes): {config_param.OUT_CHANNELS}")
    print(f"  Spectral Adapter: Enabled with SE attention")
    print(f"  SE Reduction Ratio: 4")
    print(f"{'='*60}\n")

    # Print a summary with an example input
    summary(model, (config_param.IN_CHANNELS, 256, 256))  # Input: spectral channels x 256 x 256

# To run and print the model summary
if __name__ == "__main__":
    # Create a U-Net model with specified hyperparameters
    # Hyperparameters:
    #   - Number of Layers: 5 down-sampling and 5 up-sampling layers (excluding the bottleneck)
    #   - Learning Rate: 0.001
    #   - Optimizer: Adam
    #   - Loss Function: CrossEntropyLoss / FocalLoss
    #   - Number of Channels: Input: 5 (multispectral) or 100+ (hyperspectral), Output: 4, Features: [64, 128, 256, 512, 1024]
    #   - Spectral Adapter: SE attention for adaptive spectral channel weighting
    #   - SE Reduction Ratio: 4 (reduces channels by 4x in SE bottleneck)
    #   - Kernel Size: 3x3
    #   - Pooling Size: 2x2
    #   - Batch Size: Not specified here, typically chosen based on hardware and memory constraints
    unet_model_print()
