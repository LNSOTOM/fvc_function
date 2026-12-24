[![hyperFVC — Map vegetation functional states from drone multispectral and hyperspectral imagery. For a source site (Site 1) and an external site (Site 13), FX10–FX17 and MicaSense rows show the reference tile, the predicted tile, UAS imagery, CNN M5 FVC predictions and Monte Carlo dropout uncertainty over a 91 × 61 m extent, then the spectral response of the predicted classes (mean reflectance with regional boxplots) for both sensors; classes are bare earth (BE), non-photosynthetic vegetation (NPV) and photosynthetic vegetation (PV).](docs/figures/fvc-function-header.webp?v=spectra)](https://lnsotom.github.io/fvc_function/)

<sub>**Header figure.** Source site: held-out tile 65 (Site 1). External site: zero-shot tile 15 (Site 13). Agreement is measured inside the reference tile. **Median SD** (Monte Carlo dropout column): the model predicts each pixel 50 times with dropout active; a pixel's uncertainty is the standard deviation of its 50 logits for each class, averaged over BE, NPV and PV. The caption gives the median of these values over the 91 × 61 m extent: the typical disagreement between passes, in logit units, not a probability of error. Higher values mean less stable predictions; low values do not guarantee correct labels. **Spectral response:** class mean reflectance (± SD over pixels) of the CNN M5 predicted classes on the 15 labelled Site 1 tiles, with boxplots of each tile's mean over the VIS, red-edge, NIR and SWIR regions (n = 15), as in the manuscript's Figure X.</sub>

# fvc_function

Fractional vegetation cover (FVC) semantic segmentation pipeline: UAS orthomosaics — RGB,
multispectral (MicaSense) and hyperspectral (Specim FX10/FX17) — are processed phase by
phase into spatially aligned tiles and reference labels, which then feed U-Net models for
FVC mapping and post-hoc spectral analysis.

```
UAS orthomosaics → aligned grid → tiles + predictor cubes
                → LabelMe annotations → FVC label rasters (BE / NPV / PV)
                → U-Net per sensor profile → FVC maps + uncertainty + spectral analysis
```

## Paper and guide

- **Paper:** Sotomayor, L.N., Lucieer, A., Haynes, R., Turner, D., Barthélemy, J., Kattenborn, T.
  *A CNN with spectral-channel adaptation for interpretable and edge-ready fractional vegetation
  cover mapping using UAS multispectral and imaging spectroscopy.* EarthArXiv preprint (in revision).
  [doi:10.31223/X5PV20](https://doi.org/10.31223/X5PV20)
- **Workflow guide and results viewer:** <https://lnsotom.github.io/fvc_function/>
- **Citation and license:** cite the paper above (see [CITATION.cff](CITATION.cff));
  the code is released under the [MIT License](LICENSE). Release `v1.0.1` is the
  version that accompanies the paper.

## Python API (`hyperFVC`)

Install from the repository root with Python 3.10 or newer:

```bash
python -m pip install -e .
hyperfvc variant M5
```

### Quick start

Build an M5 model for a five-band tensor. Supply trained weights for inference.

```python
from hyperFVC.configs import load_variant
from hyperFVC.segmentation.unet import UNetModel

preset = load_variant("M5")
model = UNetModel(in_channels=5, out_channels=3, **preset["model"])
```

### Inputs, classes and settings

- Pass normalized PyTorch inputs in `batch × bands × height × width` order.
  Match the band order, normalization and model settings to the checkpoint.
- The three-class presets use BE (bare earth), NPV (non-photosynthetic vegetation)
  and PV (photosynthetic vegetation), in that order. M3 and M5 suggest class
  weights `[1, 2, 1]`. Pass them to the loss when training, for example
  `FocalLoss(alpha=preset["class_weights"])`.
- The presets specify spectral features and class weights. Use the
  [research runbook](phase_3_models/README_RUNBOOK.md) for sensor profiles, data
  preparation, spatial partitions, training and deployment.

### API reference

| Module | Entry points |
|---|---|
| `hyperFVC.spectral` | `adapter.SpectralAdapter`, `adapter.SpectralTransformer`, `channel_attention.SpectralSE` |
| `hyperFVC.segmentation` | `unet.UNetModel`, `losses.DiceLoss`, `losses.FocalLoss` |
| `hyperFVC.labels3d` | `projection.transfer_labels`, `projection.drape_labels`, and `quality_control` diagnostics from `fvc3d` |
| `hyperFVC.evaluation` | `spatial_blocks.split_by_block` for preassigned blocks, `zero_shot.predict_classes`, `fine_tuning.configure_fine_tuning` |
| `hyperFVC.deployment.export` | `export_onnx` for a semantic model and example input |
| `hyperFVC.integrations` | `encoder_adapter.with_spectral_adapter`, `model_adapter.SemanticLogits` |

Install `.[labels3d]` for LiDAR label transfer or `.[onnx]` for ONNX export.
See [label-transfer inputs and classes](https://lnsotom.github.io/fvc_structure/#classes-data)
for the `fvc3d` growth-form workflow.

## Repository layout

```
fvc_function/
├── configs/paths.yaml               # Data, model-weight and output locations
├── utils/fvc_paths.py               # Path resolver used by Python and shell
├── scripts/                         # Phase driver scripts (+ lib/fvc_env.sh)
├── phase_1_image_processing/        # step_1 reprojection … step_5 band stacking
├── phase_2_reference_data/          # step_1 BE class … step_5 label downsampling
├── phase_3_models/                  # unet_site_models/, random_forest_baseline/, performance_metrics/
├── jetsonOrinAGX/                   # Edge benchmarks, ONNX → TensorRT export
├── docs/                            # Methods, reproduction map, environment
└── environment.yml, requirements.txt
```

## Pipeline phases

Phases run in order; each consumes the previous phase's outputs. Every phase README
documents its method, contents and usage.

| Phase | Does | Output |
|---|---|---|
| [1 — Image processing](phase_1_image_processing/README_phase1.md) | Reprojection, row-major grid build, orthomosaic clipping, global stats, band stacking | Aligned tiles + predictor cubes (GeoTIFF / ENVI) |
| [2 — Reference data](phase_2_reference_data/README_phase2.md) | LabelMe → shapefile, BE class from MSAVI/NDVI, water/shadow masking, majority-vote downsampling | Single-band multi-class label rasters (1 cm / 5 cm / 10 cm) |
| [3 — Modelling](phase_3_models/README_phase3.md) | U-Net training per sensor profile with block cross-validation, streaming inference, spectral and senescence analysis | Checkpoints, FVC maps, uncertainty rasters, metrics |

All grids resolve to the same ~30.7 m ground extent, so tile IDs correspond to the same
location across every sensor and resolution — this is what keeps labels registered to
predictors through the whole pipeline.

Deeper docs:

- Phase 3 — [runbook: training, inference, analysis, ONNX export](phase_3_models/README_RUNBOOK.md)
- Phase 3 — [predictor bands, mask values, sensor profiles](phase_3_models/unet_site_models/README_PREDICTORS_AND_MASKS.md) · [architecture and training upgrades](phase_3_models/unet_site_models/README_MODEL_UPGRADES.md) · [water-absorption band-exclusion ablation](phase_3_models/unet_site_models/WATER_BAND_ABLATION.md)
- All phases — [paper-ready methods](docs/METHODS.md) · [driver-script map](docs/REPRODUCTION.md) · [environment and Docker](docs/ENVIRONMENT.md)


## Configuration

All machine-specific locations live in one file, [configs/paths.yaml](configs/paths.yaml) —
no absolute paths are baked into the Python or the shell drivers. Each root declares an
environment-variable override and an ordered list of candidates; the first that exists wins.

```bash
mamba env create -f environment.yml
mamba activate fvc_function

python utils/fvc_paths.py --check      # confirm the data roots resolve
```

`--check` reports every root and site as `OK` / `MISSING` / `FAIL`, so a missing external
drive surfaces up front rather than part-way through a training run.

Override per run without editing anything:

```bash
# one-off, for a single run
FVC_DATA_ROOT=/mnt/mydisk/calperumResearch bash scripts/run_sensor_profiles_in_order.sh

# or for the whole session
export FVC_DATA_ROOT=/mnt/mydisk/calperumResearch
export FVC_UAS_ROOT=/mnt/mydisk/uas_data/Calperum
```

In your own code, ask for locations by name:

```python
from utils.fvc_paths import site, layout

predictors = layout("predictors", site="site1", grid="3072")
outputs    = layout("outputs",    site="site1", density="medium")
```

## Classes

| ID | Class | |
|---|---|---|
| 0 | `BE` | Bare earth |
| 1 | `NPV` | Non-photosynthetic vegetation |
| 2 | `PV` | Photosynthetic vegetation |
| 3 | `SI` | Shadow *(extended schema)* |
| 4 | `WI` | Water *(extended schema)* |

Extended at runtime with `FVC_EXTRA_CLASS_LABELS="SI,WI"` — no code edit. Pixels outside
valid annotation extents map to `-1` (training ignore index); NoData is written as `255`.

## Models

**Results viewer** — the [interactive paper viewer](https://lnsotom.github.io/fvc_function/paper-viewer.html)
covers the manuscript's methods and results, model comparisons, external validation,
spatial scale/patches, augmentation and spectral analysis, with links back to the code here.

**U-Net (site-specific)** — spectral U-Net with optional band-attention transformer, trained
per sensor profile (MicaSense 10-band and 5-band stacked, FX10, FX17, FX10+FX17) with
site-aware block cross-validation.

- [Phase 3 README](phase_3_models/README_phase3.md) · [runbook](phase_3_models/README_RUNBOOK.md)
- Streaming inference takes `--window-stride` (env `INFERENCE_WINDOW_STRIDE`). The default
  `0` places windows side by side, as in the paper. Half the tile size (`76` for 152 px
  models) blends overlapping windows and removes seams along window edges. That raised
  Site 13 external-validation accuracy from 0.727 to 0.752 for MicaSense 10 cm
  ([runbook](phase_3_models/README_RUNBOOK.md#streaming-inference-overlapping-windows)).

**Edge deployment** — ONNX export and TensorRT benchmarks on Jetson Orin AGX.

- [jetsonOrinAGX/README_jetsonOrinAGX.md](jetsonOrinAGX/README_jetsonOrinAGX.md) · [Docker setup](README_DOCKER.md)

**Instance segmentation** (Mask2Former, structure/instance heads) is developed on the
[`cool_dev`](https://github.com/LNSOTOM/fvc_function/tree/cool_dev) branch, not on `main`.

## Notes for paper writing

- This workflow does not redefine the FVC classes; it improves discrimination of
  ecologically meaningful vegetation states *within* existing FVC components by leveraging
  additional spectral information (e.g. red-edge and moisture-sensitive wavelengths).
- When reporting results, document: tile size and spatial resolution, number of bands used
  (`IN_CHANNELS`), class definitions (`class_labels`), ignore/NoData handling (`-1`), and
  cross-validation strategy (block-based splits).
