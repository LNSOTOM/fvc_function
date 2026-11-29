# Model upgrades: previous (fvc_composition) → current (fvc_function)

This document summarizes the main differences between:

- **Previous model codebase**: GitHub repo `LNSOTOM/fvc_composition`, folder `phase_3_models/unet_site_models`
  - https://github.com/LNSOTOM/fvc_composition/tree/main/phase_3_models/unet_site_models
- **Current model codebase**: this workspace (`fvc_function`), folder `phase_3_models/unet_site_models`

It is intended as a concise “lineage + upgrades” addendum that can be referenced in a paper or internal report.

For detailed spectral-module descriptions and usage snippets, also see:
- [SPECTRAL_IMPROVEMENTS_SUMMARY.md](SPECTRAL_IMPROVEMENTS_SUMMARY.md)

---

## TL;DR

- The **previous model** is a conventional U-Net with an **input-only spectral adapter** (SE + either `1x1` or `mlp` adapter) and optional logging of per-band weights.
- The **current model** expands the spectral modeling from a single front-end module into a **spectral-aware U-Net**, adding:
  - `multiscale` spectral adapter option
  - optional residual connection in the adapter
  - **hierarchical spectral attention** applied at multiple encoder levels
  - **spectral feature fusion** (optional)
  - more systematic storage of attention weights for analysis
- The **current config** is more explicitly designed for **variable-band inputs** (e.g., hyperspectral FX10/FX17) via channel auto-detection and hyperspectral-tuned defaults.

---

## Side-by-side summary (high level)

| Area | Previous repo (`fvc_composition`) | Current workspace (`fvc_function`) |
|---|---|---|
| Input spectral processing | Single SpectralAdapter at input | Enhanced SpectralAdapter + hierarchical attention + fusion |
| Adapter types | `"1x1"`, `"mlp"` | `"1x1"`, `"mlp"`, **`"multiscale"`** |
| Adapter regularization | none / minimal | dropout in `mlp` path, plus (optional) residual |
| Attention outputs | adapter stores `last_band_weights` | adapter stores `last_band_weights` + model tracks multi-level weights |
| Band count handling | typically fixed (e.g., 5-band multispectral) | auto-detect bands from first tile; hyperspectral-ready |
| UNet depth | typically 5 levels (features include 1024) | configured for 256×256 tiles with 4 encoder levels (no 1024 stage) |
| Loss extensions | standard segmentation loss (e.g., Focal) | optional *SenescenceAwareLoss* toggle (PV vs NPV emphasis) |

---

## Architecture upgrades (what changed in the network)

### 1) Spectral SE now supports returning weights

- Current: `SpectralSE.forward(..., return_weights=True)` returns `(output, weights)` and keeps weights in analysis-friendly shape.
- Previous: weights were computed internally; band weights were typically tracked at the adapter level.

Implementation (current):
- [model/unet_model_architecture.py](model/unet_model_architecture.py)

### 2) SpectralAdapter expanded (multiscale + residual + dropout)

Previous repo behavior:
- SpectralAdapter supports `adapter_type` in {`"1x1"`, `"mlp"`}
- Stores `last_band_weights` for interpretability

Current workspace behavior:
- Adds `adapter_type="multiscale"` (dual-path spectral encoding + fusion)
- Adds dropout inside the `mlp` branch
- Optional residual behavior (preserve spectral identity features)

Implementation (current):
- [model/unet_model_architecture.py](model/unet_model_architecture.py)

### 3) Hierarchical spectral attention (new)

Current model can apply spectral attention **at multiple encoder levels** rather than only at the input. This allows the model to reweight “spectral importance” differently at different spatial scales.

Implementation (current):
- [model/unet_model_architecture.py](model/unet_model_architecture.py)

Configuration (current):
- [config_param.py](config_param.py) (`USE_HIERARCHICAL_SPECTRAL_ATTENTION`)

### 4) Spectral feature fusion module (new)

Current model optionally applies an internal fusion/attention mechanism to help preserve and integrate spectral information deeper into the encoder.

Implementation (current):
- [model/unet_model_architecture.py](model/unet_model_architecture.py)

Configuration (current):
- [config_param.py](config_param.py) (`USE_SPECTRAL_FUSION`)

---

## Configuration upgrades (what changed in experiment knobs)

### 1) Band count is auto-detected (hyperspectral-friendly)

Current config attempts to detect the number of bands from the first `.tif` found in the configured image folders.

- [config_param.py](config_param.py) (`detect_image_channels`, `DETECTED_CHANNELS`, `IN_CHANNELS`)

This makes it easier to run the same training code on multispectral and hyperspectral stacks without hardcoding `IN_CHANNELS`.

### 2) New spectral toggles

Current config adds explicit flags for advanced spectral processing:

- `USE_HIERARCHICAL_SPECTRAL_ATTENTION`
- `USE_SPECTRAL_FUSION`
- `SPECTRAL_ENCODER_TYPE` now supports `"multiscale"`

See:
- [config_param.py](config_param.py)

### 3) UNet feature depth tuned for 256×256 tiles

Current config sets `UNET_FEATURES = [64, 128, 256, 512]` to avoid overly small bottlenecks when training on 256×256 patches.

See:
- [config_param.py](config_param.py)
- [model/unet_module.py](model/unet_module.py)

### 4) Optional senescence-aware loss (PV vs NPV emphasis)

Current config includes a switch to optionally apply a custom loss wrapper that upweights PV↔NPV confusions.

- [config_param.py](config_param.py) (`USE_SENESCENCE_AWARE_LOSS`)

Note: it is **disabled by default**.

---

## Training loop / runtime differences (operational)

Current workspace training loop includes:

- Mixed precision (`torch.cuda.amp`) and `GradScaler`
- `OneCycleLR` scheduler
- Optional gradient accumulation via `accumulation_steps`
- Optional multi-GPU via `torch.nn.DataParallel`

See:
- [metrics/loss_function_loop_blockcross_bestmodel.py](metrics/loss_function_loop_blockcross_bestmodel.py)

Entry point:
- [main_site_specific_models.py](main_site_specific_models.py)

---

## How to emulate the previous model behavior (ablation / compatibility)

To approximate the previous repo’s site-model architecture in the current codebase, set (in [config_param.py](config_param.py)):

- `USE_SPECTRAL_ADAPTER = True`
- `SPECTRAL_ENCODER_TYPE = "mlp"` (or `"1x1"`)
- `USE_HIERARCHICAL_SPECTRAL_ATTENTION = False`
- `USE_SPECTRAL_FUSION = False`

This keeps the “U-Net + input spectral adapter” pattern and disables the multi-level spectral additions.

### Quick run commands (5-band / 10-band / SWIR)

From `phase_3_models/unet_site_models`:

```bash
# 5-band multispectral baseline (no adapter)
SENSOR_PROFILE=fx10 BAND_OPTION=1 SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# 10-band multispectral baseline (no adapter)
SENSOR_PROFILE=fx10 BAND_OPTION=2 SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# 10-band multispectral, previous-compatible adapter mode
SENSOR_PROFILE=fx10 BAND_OPTION=2 SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# Full SWIR / hyperspectral FX10 and FX17, previous-compatible adapter mode
SENSOR_PROFILE=fx10 BAND_OPTION=all SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py
SENSOR_PROFILE=fx17 BAND_OPTION=all SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# MICA 10-band multispectral baseline (no adapter)
SENSOR_PROFILE=mica SPECTRAL_EXPERIMENT_MODE=no_spectral python main_site_specific_models.py

# MICA 10-band multispectral with adapter enabled (band attention available)
SENSOR_PROFILE=mica SPECTRAL_EXPERIMENT_MODE=previous_compat python main_site_specific_models.py

# Senescence analysis for MICA (traits-only in no_spectral mode)
SENSOR_PROFILE=mica SPECTRAL_EXPERIMENT_MODE=no_spectral SENESCENCE_MODE=10B python run_senescence_analysis.py all
```

---

## Notes / interpretation

- The architectural changes are primarily aimed at improving discrimination of spectrally subtle classes (e.g., PV vs NPV; soil/BE separation) by:
  1) increasing spectral encoder expressivity (`multiscale`), and
  2) allowing scale-dependent spectral reweighting (hierarchical attention).
- The analysis hooks (attention weight storage) are intended to support interpretability (which bands/scales contribute to predictions).
