# Spectral Processing Improvements for FVC Discrimination

**Objective**: Improve the discrimination of ecologically meaningful vegetation states within existing FVC components by leveraging additional spectral information.

---

## 🎯 Key Improvements

### 1. **Enhanced Spectral Squeeze-and-Excitation (SE) Module**
- **Location**: [unet_model_architecture.py](model/unet_model_architecture.py#L47)
- **Improvements**:
  - Now returns attention weights for analysis (`return_weights` parameter)
  - Enables tracking which spectral bands are most important for classification
  - Weights stored as (B, C) tensors for post-hoc analysis

### 2. **Multi-Scale Spectral Adapter**
- **Location**: [unet_model_architecture.py](model/unet_model_architecture.py#L92)
- **New Features**:
  - **Three adapter types**:
    - `"1x1"`: Simple 1x1 convolution
    - `"mlp"`: Two-layer MLP with dropout (default)
    - `"multiscale"`: **NEW** - Dual-path processing for better spectral discrimination
  - **Residual connections**: Preserve original spectral information
  - **Enhanced dropout**: Prevent overfitting on spectral features

**Multiscale Processing**:
```
Input Spectral Features
    ├─→ Path 1: Direct 1x1 conv → 50% channels
    └─→ Path 2: Deep encoding → 50% channels
         └─→ Fusion layer → Output
```

### 3. **Hierarchical Spectral Attention**
- **Location**: [unet_model_architecture.py](model/unet_model_architecture.py#L279)
- **Capability**: 
  - Applies spectral attention at **each encoder level**
  - Enables scale-dependent spectral feature weighting
  - Different spectral bands can be emphasized at different spatial scales
  - Critical for multi-scale vegetation discrimination

**Architecture**:
```
Input → Spectral Adapter (SE attention)
         ↓
Encoder Level 0 → DoubleConv → SE Attention → Fusion → Skip Connection
         ↓ Pool
Encoder Level 1 → DoubleConv → SE Attention → Fusion → Skip Connection
         ↓ Pool
    ... (continues)
```

### 4. **Spectral Feature Fusion Module**
- **Location**: [unet_model_architecture.py](model/unet_model_architecture.py#L161)
- **Purpose**: 
  - Channel-wise attention for better feature integration
  - Preserves spectral information through encoder pathway
  - Adaptive weighting of spectral features at each level

### 5. **Spectral Attention Analysis Tools**
- **Location**: [spectral_analysis_utils.py](model/spectral_analysis_utils.py)
- **Capabilities**:
  - Visualize spectral band importance across network levels
  - Generate heatmaps of attention weights
  - Identify top discriminative bands for FVC classes
  - Track attention weight evolution during training

---

## 📊 New Configuration Parameters

Add to [config_param.py](config_param.py):

```python
# Spectral Adapter settings
USE_SPECTRAL_ADAPTER = True
SE_REDUCTION_RATIO = 8 if IN_CHANNELS > 10 else 4
SPECTRAL_EMBED_DIM = 32 if IN_CHANNELS > 10 else 64
SPECTRAL_ENCODER_TYPE = "mlp"  # "1x1", "mlp", or "multiscale"

# NEW: Hierarchical spectral attention
USE_HIERARCHICAL_SPECTRAL_ATTENTION = True  # Apply at all encoder levels
USE_SPECTRAL_FUSION = True  # Enhanced feature integration
```

---

## 🚀 Usage Examples

### Run commands (original vs adapter)

From `phase_3_models/unet_site_models`, run:

```bash
# 1) Original baseline (no spectral adapter, no hierarchical attention, no fusion)
SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# 2) Previous-style with adapter (input spectral adapter only)
SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# 3) Current enhanced spectral model (adapter + hierarchical attention + fusion)
SPECTRAL_EXPERIMENT_MODE=enhanced python main_site_specific_models.py
```

Tip: to make runs reproducible, save each run to a different `CHECKPOINT_DIR` in `config_param.py`.

### Run commands (PV vs NPV baseline, then FX10/FX17 with SWIR)

From `phase_3_models/unet_site_models`, run:

```bash
# A) Baseline proxy: multispectral 5 bands, no spectral adapter
SENSOR_PROFILE=fx10 BAND_OPTION=1 SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# A2) Baseline proxy: multispectral 10 bands, no spectral adapter
SENSOR_PROFILE=fx10 BAND_OPTION=2 SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# B) FX10 with SWIR/full hyperspectral bands, adapter-enabled previous-compatible mode
SENSOR_PROFILE=fx10 BAND_OPTION=all SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# C) FX17 with SWIR/full hyperspectral bands, adapter-enabled previous-compatible mode
SENSOR_PROFILE=fx17 BAND_OPTION=all SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# D) 10-band multispectral proxy with adapter-enabled previous-compatible mode
SENSOR_PROFILE=fx10 BAND_OPTION=2 SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py
```

Optional explicit band picks (instead of evenly distributed selection):

```bash
# Example: choose specific 5 bands by index
SENSOR_PROFILE=fx10 BAND_OPTION=1 BAND_INDICES=0,10,25,60,95 SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py
```

### Basic Training with Enhanced Spectral Processing

```python
from model.unet_model_architecture import UNetModel
import config_param

# Model automatically uses new features based on config
model = UNetModel(
    in_channels=config_param.IN_CHANNELS,
    out_channels=config_param.OUT_CHANNELS,
    use_spectral_adapter=True,
    adapter_type="multiscale",  # Try multiscale for better discrimination
    use_hierarchical_spectral_attention=True,
    use_spectral_fusion=True
)

# Train as usual - spectral attention happens automatically
```

### Analyzing Spectral Band Importance

```python
from model.spectral_analysis_utils import analyze_spectral_contribution_to_fvc

# After training
band_names = ['Blue', 'Green', 'Red', 'NIR', 'SWIR']  # Your bands
analyzer = analyze_spectral_contribution_to_fvc(
    model=model,
    dataloader=val_loader,
    band_names=band_names,
    num_samples=100,
    save_dir='./spectral_analysis'
)

# View results
analyzer.print_band_importance_summary()
```

### Accessing Attention Weights During Inference

```python
# Forward pass
output = model(images)

# Access spectral attention weights
if hasattr(model, 'spectral_attention_weights'):
    input_weights = model.spectral_attention_weights['input']  # (B, C)
    encoder_0_weights = model.spectral_attention_weights['encoder_0']  # (B, 64)
    # ... etc for each encoder level
```

---

## 🔬 Expected Benefits for FVC Classification

### 1. **Improved BE (Bare Earth) vs SI (Soil) Discrimination**
- Hierarchical attention allows different spectral signatures at different scales
- Multi-scale processing captures both texture and spectral properties
- Critical for separating similar bare surface types

### 2. **Better NPV (Non-Photosynthetic Vegetation) vs PV (Photosynthetic Vegetation)**
- Enhanced spectral processing emphasizes NIR and SWIR differences
- Attention weights reveal which bands are most important
- Residual connections preserve subtle spectral differences

### 3. **Enhanced Water Detection (if WI class is used)**
- Multi-scale spectral features capture water absorption signatures
- Hierarchical attention adapts to different water body sizes

### 4. **Spectral Interpretability**
- Track which bands contribute most to each class
- Understand model decisions through attention weights
- Validate that model uses ecologically meaningful spectral features

---

## 📈 Recommended Experiments

1. **Compare Adapter Types**:
   ```python
   # Test: "1x1" vs "mlp" vs "multiscale"
   SPECTRAL_ENCODER_TYPE = "multiscale"
   ```

2. **Ablation Study**:
   ```python
   # Test with/without hierarchical attention
   USE_HIERARCHICAL_SPECTRAL_ATTENTION = False
   USE_SPECTRAL_FUSION = False
   ```

3. **Analyze Band Importance**:
   - Run spectral analysis on validation set
   - Compare band importance across different FVC density levels (low/medium/dense)
   - Identify which bands are most critical for your specific ecosystem

4. **SE Reduction Ratio Tuning**:
   ```python
   # Try different ratios for your data
   SE_REDUCTION_RATIO = 4  # More expressive
   SE_REDUCTION_RATIO = 8  # More regularized
   ```

---

## 🎓 Technical Details

### Spectral Attention Flow

```
Input Image (B, 5, H, W)
    ↓
[Spectral Adapter]
    ├─ SE Attention: Learn channel weights
    ├─ Multi-scale encoding (if enabled)
    └─ Residual connection
    ↓
Adapted Features (B, 64, H, W)
    ↓
[Encoder Level 0]
    ├─ DoubleConv
    ├─ Hierarchical SE Attention (B, 64)
    └─ Spectral Fusion
    ↓
[Encoder Level 1] ... (repeat)
```

### Memory Overhead

- **Minimal**: SE modules add ~0.1% parameters
- **Hierarchical attention**: ~0.5% additional parameters
- **Spectral fusion**: ~0.3% additional parameters
- **Total overhead**: < 1% of base U-Net

### Computational Cost

- **SE attention**: Negligible (global pooling + 2 FC layers)
- **Multi-scale adapter**: ~10% increase in first layer
- **Overall**: < 5% training time increase

---

## 📝 Migration Guide

If you have existing models, you can:

1. **Enable new features gradually**:
   ```python
   # Start with hierarchical attention only
   USE_HIERARCHICAL_SPECTRAL_ATTENTION = True
   USE_SPECTRAL_FUSION = False
   SPECTRAL_ENCODER_TYPE = "mlp"  # Keep existing
   ```

2. **Compare performance**:
   - Train with old config → baseline
   - Train with new config → improved
   - Analyze attention weights to understand differences

3. **Fine-tune existing models**:
   - Load pretrained weights (adapter weights will be random)
   - Lower learning rate for fine-tuning
   - New spectral features will be learned quickly

---

## 🐛 Troubleshooting

**Issue**: `AttributeError: 'UNetModel' object has no attribute 'spectral_attention_weights'`
- **Solution**: Make sure you're using the updated `UNetModel` from [unet_model_architecture.py](model/unet_model_architecture.py)

**Issue**: Out of memory
- **Solution**: 
  - Reduce `SPECTRAL_EMBED_DIM` 
  - Use `SPECTRAL_ENCODER_TYPE = "1x1"` (lightest option)
  - Disable hierarchical attention on some levels

**Issue**: No improvement in metrics
- **Solution**:
  - Analyze attention weights - are they learning meaningful patterns?
  - Try `SPECTRAL_ENCODER_TYPE = "multiscale"`
  - Ensure `SE_REDUCTION_RATIO` is appropriate for your data

---

## 📚 References

- SE-Net: Hu et al. "Squeeze-and-Excitation Networks" (CVPR 2018)
- Multi-scale processing for remote sensing: Chen et al. (2017)
- Spectral attention for vegetation: Your implementation extends these concepts!

---

## ✅ Validation Checklist

- [ ] Config parameters updated in `config_param.py`
- [ ] Model architecture updated in `unet_model_architecture.py`
- [ ] UNetModule updated in `unet_module.py`
- [ ] Spectral analysis tools available in `spectral_analysis_utils.py`
- [ ] Run spectral analysis after training
- [ ] Compare old vs new model performance
- [ ] Validate attention weights make ecological sense

---

**Last Updated**: January 19, 2026
**Status**: ✅ Ready for testing and validation
