"""Compatibility entry point for the site-specific training scripts."""

import gc
from pathlib import Path
import sys

import torch

import config_param

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from hyperFVC.segmentation.unet import DoubleConv, UNetModel as PackageUNetModel
from hyperFVC.spectral.adapter import SpectralAdapter, SpectralTransformer
from hyperFVC.spectral.channel_attention import SpectralFeatureFusion, SpectralSE


def report_gpu():
    if torch.cuda.is_available():
        print(torch.cuda.list_gpu_processes())
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class UNetModel(PackageUNetModel):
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
        super().__init__(
            in_channels, out_channels, features, dropout_prob,
            use_spectral_adapter, se_reduction_ratio, adapter_out_channels,
            adapter_type, use_hierarchical_spectral_attention, use_spectral_fusion,
            use_structure_head, structure_classes, use_instance_head,
            amp_safe_stem=bool(getattr(config_param, "AMP_SAFE_STEM", False)),
            use_spectral_transformer=bool(getattr(config_param, "USE_SPECTRAL_TRANSFORMER", False)),
            spectral_transformer_layers=int(getattr(config_param, "SPECTRAL_TRANSFORMER_LAYERS", 1)),
            spectral_transformer_dropout=float(getattr(config_param, "SPECTRAL_TRANSFORMER_DROPOUT", 0.1)),
        )


def unet_model_print():
    from torchsummary import summary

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
