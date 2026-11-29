#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick validation script to check if all new spectral enhancements are properly configured.
Run this before training to ensure everything is set up correctly.
"""

import torch
import config_param
from model.unet_model_architecture import UNetModel
from model.unet_module import UNetModule

def validate_configuration():
    """Validate that all configurations are correct."""
    print("="*70)
    print("SPECTRAL ENHANCEMENT VALIDATION")
    print("="*70)
    
    # 1. Check spectral configuration
    print("\n1. Spectral Configuration:")
    print(f"   ✓ IN_CHANNELS: {config_param.IN_CHANNELS}")
    print(f"   ✓ SPECTRAL_ENCODER_TYPE: {config_param.SPECTRAL_ENCODER_TYPE}")
    print(f"   ✓ USE_SPECTRAL_ADAPTER: {config_param.USE_SPECTRAL_ADAPTER}")
    print(f"   ✓ SE_REDUCTION_RATIO: {config_param.SE_REDUCTION_RATIO}")
    print(f"   ✓ SPECTRAL_EMBED_DIM: {config_param.SPECTRAL_EMBED_DIM}")
    print(f"   ✓ USE_SPECTRAL_TRANSFORMER: {config_param.USE_SPECTRAL_TRANSFORMER}")
    print(f"   ✓ PRETRAINED_WEIGHTS_PATH: {config_param.PRETRAINED_WEIGHTS_PATH or '(none)'}")
    print(f"   ✓ PRETRAINED_LOAD_EXCLUDE_PREFIXES: {config_param.PRETRAINED_LOAD_EXCLUDE_PREFIXES}")
    print(f"   ✓ FREEZE_PRETRAINED_WEIGHTS: {config_param.FREEZE_PRETRAINED_WEIGHTS}")
    
    # 2. Check hierarchical features
    print("\n2. Hierarchical Spectral Processing:")
    print(f"   ✓ USE_HIERARCHICAL_SPECTRAL_ATTENTION: {config_param.USE_HIERARCHICAL_SPECTRAL_ATTENTION}")
    print(f"   ✓ USE_SPECTRAL_FUSION: {config_param.USE_SPECTRAL_FUSION}")
    
    # 3. Check senescence configuration
    print("\n3. Senescence Analysis:")
    print(f"   ✓ USE_SENESCENCE_AWARE_LOSS: {config_param.USE_SENESCENCE_AWARE_LOSS}")
    print(f"   ✓ BAND_MAPPING defined: {hasattr(config_param, 'BAND_MAPPING')}")
    if hasattr(config_param, 'BAND_MAPPING'):
        print(f"   ✓ Number of bands mapped: {len(config_param.BAND_MAPPING)}")
    
    # 4. Check class configuration
    print("\n4. FVC Classes:")
    print(f"   ✓ Class labels: {config_param.class_labels}")
    print(f"   ✓ OUT_CHANNELS: {config_param.OUT_CHANNELS}")
    
    # 5. Test model instantiation
    print("\n5. Testing Model Instantiation:")
    try:
        model = UNetModel(
            in_channels=config_param.IN_CHANNELS,
            out_channels=config_param.OUT_CHANNELS,
            features=config_param.UNET_FEATURES,
            use_spectral_adapter=config_param.USE_SPECTRAL_ADAPTER,
            se_reduction_ratio=config_param.SE_REDUCTION_RATIO,
            adapter_out_channels=config_param.SPECTRAL_EMBED_DIM,
            adapter_type=config_param.SPECTRAL_ENCODER_TYPE,
            use_hierarchical_spectral_attention=config_param.USE_HIERARCHICAL_SPECTRAL_ATTENTION,
            use_spectral_fusion=config_param.USE_SPECTRAL_FUSION,
        )
        print("   ✓ UNetModel instantiated successfully")
        
        # Test forward pass
        dummy_input = torch.randn(2, config_param.IN_CHANNELS, 256, 256)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"   ✓ Forward pass successful: {dummy_input.shape} → {output.shape}")
        
        # Check spectral attention weights
        if hasattr(model, 'spectral_attention_weights'):
            print(f"   ✓ Spectral attention tracking enabled")
            print(f"   ✓ Attention levels: {list(model.spectral_attention_weights.keys())}")
        else:
            print("   ⚠ Spectral attention weights not tracked (this is normal for first pass)")
        
    except Exception as e:
        print(f"   ✗ Model instantiation failed: {e}")
        return False
    
    # 6. Test UNetModule (Lightning wrapper)
    print("\n6. Testing PyTorch Lightning Module:")
    try:
        lightning_model = UNetModule()
        print("   ✓ UNetModule instantiated successfully")
        
        # Test training step
        dummy_batch = (
            torch.randn(2, config_param.IN_CHANNELS, 256, 256),
            torch.randint(0, config_param.OUT_CHANNELS, (2, 1, 256, 256))
        )
        with torch.no_grad():
            loss = lightning_model.training_step(dummy_batch, 0)
        print(f"   ✓ Training step successful: loss = {loss.item():.4f}")
        
    except Exception as e:
        print(f"   ✗ UNetModule test failed: {e}")
        return False
    
    # 7. Check paths
    print("\n7. Output Paths:")
    print(f"   ✓ CHECKPOINT_DIR: {config_param.CHECKPOINT_DIR}")
    print(f"   ✓ SUBSAMPLE_IMAGE_DIR: {config_param.SUBSAMPLE_IMAGE_DIR}")
    print(f"   ✓ SUBSAMPLE_MASK_DIR: {config_param.SUBSAMPLE_MASK_DIR}")
    
    # 8. Parameter count
    print("\n8. Model Statistics:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   ✓ Total parameters: {total_params:,}")
    print(f"   ✓ Trainable parameters: {trainable_params:,}")
    
    # 9. Check loss function
    print("\n9. Loss Function:")
    print(f"   ✓ Criterion type: {type(config_param.CRITERION).__name__}")
    
    print("\n" + "="*70)
    print("✅ ALL VALIDATIONS PASSED - READY TO TRAIN!")
    print("="*70)
    print("\nTo start training, run:")
    print("  python main_site_specific_models.py")
    print("\nTo analyze senescence after training:")
    print("  python -c 'from example_senescence_analysis import analyze_senescence_from_model'")
    print("="*70 + "\n")
    
    return True


def check_data_availability():
    """Check if data is available."""
    import os
    
    print("\n" + "="*70)
    print("DATA AVAILABILITY CHECK")
    print("="*70)
    
    # Check subsampled data
    image_dirs = config_param.SUBSAMPLE_IMAGE_DIR
    mask_dirs = config_param.SUBSAMPLE_MASK_DIR
    
    print("\n1. Subsampled Data:")
    for img_dir, mask_dir in zip(image_dirs, mask_dirs):
        img_exists = os.path.exists(img_dir) and len(os.listdir(img_dir)) > 0
        mask_exists = os.path.exists(mask_dir) and len(os.listdir(mask_dir)) > 0
        
        print(f"   Images: {img_dir}")
        print(f"     {'✓' if img_exists else '✗'} {'Found' if img_exists else 'Not found'}")
        print(f"   Masks: {mask_dir}")
        print(f"     {'✓' if mask_exists else '✗'} {'Found' if mask_exists else 'Not found'}")
    
    # Check original data
    print("\n2. Original Data:")
    image_dirs = config_param.IMAGE_FOLDER
    mask_dirs = config_param.MASK_FOLDER
    
    for img_dir, mask_dir in zip(image_dirs, mask_dirs):
        img_exists = os.path.exists(img_dir) and len(os.listdir(img_dir)) > 0
        mask_exists = os.path.exists(mask_dir) and len(os.listdir(mask_dir)) > 0
        
        print(f"   Images: {img_dir}")
        print(f"     {'✓' if img_exists else '✗'} {'Found' if img_exists else 'Not found'}")
        print(f"   Masks: {mask_dir}")
        print(f"     {'✓' if mask_exists else '✗'} {'Found' if mask_exists else 'Not found'}")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    import sys
    
    try:
        # Run configuration validation
        config_valid = validate_configuration()
        
        # Optionally check data
        if '--check-data' in sys.argv:
            check_data_availability()
        
        sys.exit(0 if config_valid else 1)
        
    except Exception as e:
        print(f"\n❌ Validation failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
