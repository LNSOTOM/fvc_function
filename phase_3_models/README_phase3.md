# Phase 3: Modelling

Tools for training, evaluating, and running fractional vegetation cover (FVC) segmentation models on the gridded tiles produced in Phases 1 and 2.

## Method

Spatially aligned predictor tiles and reference labels are used to train U-Net models with site-aware block cross-validation. The workflow involves:

1. Exporting non-overlapping patch pairs (predictor + label) from the tile grid
2. Training a U-Net with an FVC semantic head, optionally with spectral attention
3. Selecting the best checkpoint per cross-validation block by mean IoU
4. Running streaming inference over whole orthomosaics with uncertainty estimation

Models are trained per sensor profile (MicaSense 10-band, MicaSense 5-band stacked, Specim FX10, FX17, and FX10+FX17 stacks), so the same architecture is evaluated consistently across modalities.

## Model Evaluation

Model quality is assessed with block cross-validation rather than a random split, so that spatially adjacent tiles cannot leak between train and validation folds. Evaluation reports per-class IoU, F1, precision, and recall at tile, chip, site, class, and ecosystem levels.

Because class frequencies are strongly imbalanced (validation set: BE ≈ 55%, NPV ≈ 7%, PV ≈ 38%), weighted cross-entropy is used with inverse-frequency weights. A practical extension is Monte Carlo dropout inference to produce per-pixel uncertainty maps, allowing low-confidence regions to be flagged for manual review before predictions are used for area reporting.

## Contents

```
phase_3_models/
├── unet_site_models/                       # Site-specific U-Net (primary model)
│   ├── config_param.py                     # All flags, sensor profiles, class schemas
│   ├── main_site_specific_models.py        # Training entry point
│   ├── inference_FVCmapping.py             # Tile inference
│   ├── inference_FVCmapping_streaming.py   # Whole-orthomosaic streaming inference
│   ├── inference_uncertainties_mapping.py  # Monte Carlo uncertainty maps
│   ├── inference_raster_to_gpkg.py         # Raster predictions → GeoPackage
│   ├── run_senescence_analysis.py          # Post-hoc senescence analysis
│   ├── validate_setup.py                   # Pre-flight environment/data check
│   ├── dataset/
│   │   ├── calperum_dataset.py             # Loads paired image + FVC label tiles
│   │   ├── data_loaders_fold_blockcross_subsampling.py  # Block cross-validation folds
│   │   ├── export_nonoverlap_pairs.py      # Patch export from tile grid
│   │   ├── data_augmentation.py            # Augmentation pipeline
│   │   └── patch_ops.py                    # Runtime crop/pad
│   ├── model/
│   │   ├── unet_model_architecture.py      # UNetModel: FVC head + optional heads
│   │   ├── unet_module.py                  # Lightning module: losses, metrics
│   │   └── senescence_analysis.py          # Senescence scoring
│   ├── metrics/
│   │   ├── loss_functions.py               # Focal, weighted CE, Dice, combined
│   │   ├── evaluation_bestmodel.py         # Best-checkpoint evaluation
│   │   └── metrics_plots.py                # Metric figures
│   └── post_inference/
│       ├── cnn_class_mean_spectra.py       # Per-class mean spectra from predictions
│       ├── spectral_relevance_best_model.py # Band relevance analysis
│       └── growth_form_condition_analysis.py
├── random_forest_baseline/                 # Per-pixel Random Forest benchmark baseline (see its README)
└── performance_metrics/                    # Loss curves, IoU boxplots, F1 violin plots
```

The generic (all-sites) U-Net from the earlier RGB/multispectral study
([Sotomayor et al., 2025](https://doi.org/10.1007/s10980-025-02193-y)) is not part of this
workflow; its code is in [LNSOTOM/fvc_composition](https://github.com/LNSOTOM/fvc_composition).

## Usage

All paths resolve through [configs/paths.yaml](../configs/paths.yaml) — see [docs/REPRODUCTION.md](../docs/REPRODUCTION.md).

```bash
python utils/fvc_paths.py --check    # confirm the data roots resolve first
```

### Step 1: Patch export

```bash
bash scripts/prepare_site1_patch_training.sh          # MicaSense 304 px
bash scripts/prepare_fx10_fx17_76_training.sh         # FX10+FX17 76 px
```

### Step 2: Training

```bash
# Full sensor sweep (canonical entry point for reproducing the model set)
bash scripts/run_sensor_profiles_in_order.sh

# Or a single profile
SENSOR_PROFILE=mica_aug_spec_transformer \
  python phase_3_models/unet_site_models/main_site_specific_models.py
```

#### Controlled comparison experiments (reviewer-requested)

Two dedicated drivers retrain the best spec-transformer-weights variant under
controlled input conditions, using the SAME 152 px (30.4 m) patch footprints,
10 cm majority-vote masks, splits, and schedule as the hyperspectral s152
baseline. Adapter widths must also be matched explicitly for a controlled
input-representation comparison:

```bash
# Resolution control: MICA resampled 5 cm -> 10 cm on the hyperspectral grid.
# Isolates spatial resolution when comparing multispectral vs hyperspectral.
bash scripts/run_mica10_s152_resolution_control.sh

# Spectral-dimensionality control: PCA-compressed FX10+FX17 inputs
# (3 or 10 components, Float32 PCA-score tiles, NoData 0,
#  AUTO_SCALE_FLOAT_REFLECTANCE=0 so the reflectance heuristic is bypassed).
PCA_COMPONENTS=3  bash scripts/run_fx10_fx17_pca_s152.sh
PCA_COMPONENTS=10 bash scripts/run_fx10_fx17_pca_s152.sh

# Fresh PCA runs with a 32-channel adapter and transformer, matching full hyspec.
# Run sequentially on a single GPU. Existing 64-channel results are preserved.
PCA_COMPONENTS=3 SPECTRAL_EMBED_DIM=32 PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_pca_s152.sh
PCA_COMPONENTS=10 SPECTRAL_EMBED_DIM=32 PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_pca_s152.sh
OUTPUT_ROOT=/home/laura/Documents/data_model/outputs_ecosystems/medium/pca_32ch \
PCA_COMPONENTS=3 SPECTRAL_EMBED_DIM=32 bash scripts/run_fx10_fx17_pca_s152.sh &&
OUTPUT_ROOT=/home/laura/Documents/data_model/outputs_ecosystems/medium/pca_32ch \
PCA_COMPONENTS=10 SPECTRAL_EMBED_DIM=32 bash scripts/run_fx10_fx17_pca_s152.sh
```

The PCA driver retains a default embedding width of 64 for existing commands.
An explicit width of 32 uses new `_embed32` checkpoint, augmentation and log
directories unless paths are explicitly overridden. Only embedding width is
changed: PCA-3/PCA-10 retain their existing input-dependent SE reduction ratios,
class weights `[1,2,1]`, augmentation and split settings. This does not match
every adapter hyperparameter or remove the PCA fitting leakage noted below.
When explaining these new checkpoints, also set `SPECTRAL_EMBED_DIM=32`;
the earlier PCA checkpoints still require width 64.

### Plain U-Net PCA-10 baseline (training-only PCA)

The fold-specific PCA predictor tiles and model runs use a PCA basis fitted
only on each fold's training tiles. To compare PCA-10 or PCA-3 with a plain
U-Net, run the M1 configuration with augmentation enabled (one offline
augmentation per training image), no spectral adapter/transformer, and
unweighted focal loss:

```bash
PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_pca10_plain_unet_train_only.sh
bash scripts/run_fx10_fx17_pca10_plain_unet_train_only.sh

# Additional PCA-3 comparison; fits and exports a separate training-only
# PCA-3 basis for each fold before training.
PCA_COMPONENTS=3 SKIP_PCA_GENERATION=0 PRECHECK_ONLY=1 \
  bash scripts/run_fx10_fx17_pca10_plain_unet_train_only.sh
PCA_COMPONENTS=3 SKIP_PCA_GENERATION=0 \
  bash scripts/run_fx10_fx17_pca10_plain_unet_train_only.sh
```

The default script trains all three PCA-10 folds and writes to
`outputs_ecosystems/medium/pca10_plain_unet_train_only`. The PCA-10 transforms
are reused; PCA generation is skipped by default. The PCA-3 command writes
fold-specific predictors and model outputs to separate `pca3_train_only`
directories.

Completed matched block-cross-validation results (best checkpoint selected by
validation loss; test mIoU):

| Held-out block | PCA-3 + plain U-Net | PCA-10 + plain U-Net |
|---|---:|---:|
| 0 | 0.511 | 0.466 |
| 1 | 0.461 | 0.506 |
| 2 | 0.536 | 0.623 |
| **Mean ± SD** | **0.503 ± 0.038** | **0.532 ± 0.082** |

PCA-10 has the higher mean test mIoU by 0.029, while PCA-3 scores higher only
on block 0. PCA-10 also has higher mean NPV IoU (0.143 vs. 0.077); this is
consistent with its stronger NPV performance across blocks. The results do not
support a claim that PCA-3 is better overall.

To compare PCA-10 against the same plain U-Net using all 296 FX10+FX17
channels, run the matching three folds with the same augmentation:

```bash
PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_plain_unet_train_only.sh
bash scripts/run_fx10_fx17_plain_unet_train_only.sh
```

This reads the full-band tiles and reuses the PCA baseline's verified fold
splits. Outputs are saved under
`outputs_ecosystems/medium/fx10_fx17_plain_unet_train_only`.

Inputs for both come from clipping the corresponding ortho onto the
`152_crop304_ov76` reference grid with
`phase_1_image_processing/utils/clip_mica10_to_reference_patch_grid.py`
(`OUTPUT_TYPE=Float32 NODATA=0 OUTPUT_PREFIX=tiles_hyperspectral` for PCA
orthos). Validated DD0001 test-set results (best models across blocks):
MICA 10 cm MIoU 0.667 vs full 296-band hyperspectral 0.573 vs PCA-10 0.517
vs PCA-3 0.487 — resolution explains ~0.15 MIoU of the 5 cm MICA advantage
and sensor/radiometric characteristics the remaining ~0.09; PCA compression
mainly degrades NPV. Caveat: the PCA basis was fitted on the full ortho
(including test-tile areas), so PCA results are, if anything, optimistic.

### NPV focal-loss weight sensitivity

`scripts/run_npv_weight_sensitivity.py` fixes the existing M5 U-Net architecture
(spectral adapter + transformer, embedding width 32), all 296 hyperspectral
bands, 152-pixel patches, and the same three explicit source-site spatial folds.
Only the NPV coefficient changes: `[1,1,1]`, `[1,1.5,1]`, `[1,2,1]`, `[1,3,1]`.
The unit-weight case retains the M5 architecture; it is not the M1 plain U-Net.

All 12 runs train from scratch for 120 epochs with seed 42, focal gamma 2,
ignore index -1, batch size 4, learning rate 1e-4 and OneCycle scheduling.
The same existing full-band offline augmentation pool is reused within each
fold for every weight. Preflight verifies its original split membership,
complete training coverage, absence of spatial train/validation/test leakage,
and paired files. Split and augmentation SHA256 hashes are saved in
`experiment.json` and rechecked after each run. These pools come from the
completed local comparator experiment, but the trained architecture here is
the existing M5 U-Net, not that comparator.

```bash
PY=/home/laura/.local/share/mamba/envs/fvc_function/bin/python
OUT=/home/laura/Documents/data_model/outputs_ecosystems/medium/npv_weight_sensitivity_m5_s152_seed42
$PY scripts/run_npv_weight_sensitivity.py --output "$OUT" --precheck-only
$PY scripts/run_npv_weight_sensitivity.py --output "$OUT"
$PY scripts/run_npv_weight_sensitivity.py --output "$OUT" --summarize-only
```

The runner refuses to overwrite an existing experiment manifest and stops on
training failures. Use a separate output directory for smoke runs
(`--epochs 1 --weights 1.5 --folds 0`); these are not sensitivity results.
Completed runs save NPV precision, recall, F1 and IoU, macro F1 and mean IoU,
with per-fold values and fold means/sample standard deviations in
`per_fold_metrics.csv` and `weight_summary.csv`. Separate
`validation_per_fold_metrics.csv` and `validation_weight_summary.csv` contain
source-validation scores. Each checkpoint is selected by its own minimum
source validation loss; compare validation segmentation metrics, not raw
losses across differently weighted objectives, when choosing a weight.
Test summaries use the existing four-decimal metric files. Summaries reject
incomplete runs; report the sweep only after all 12 runs finish. Use source
validation results for weight selection, not held-out test or site-13 labels.
One seed and three folds do not quantify variation across training seeds.

### Spectral-spatial segmentation comparator

An additional full-band spectral-spatial transformer U-Net was trained as a
dense-segmentation comparator to the existing M5 model. It combines
spectral-spatial 3D convolutions, transformer attention over spectral tokens,
and a 2D U-Net decoder. This is a lightweight project implementation, not a
direct import or reproduction of HyperSeg's SpecTr.

The comparison uses the same 296-band inputs and identical train, validation,
and test tile lists for each of the three spatial folds. Both runs used
augmentation. The added model used the M1 unweighted focal-loss training
preset, while M5 used weighted focal loss `[1, 2, 1]`; therefore, this
comparison does not isolate architecture alone.

Best-validation-checkpoint test results (mean across folds):

| Model | Macro F1 | BE F1 | NPV F1 | PV F1 | mIoU | BE IoU | NPV IoU | PV IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M5: spectral adapter + transformer U-Net | 0.705 | 0.846 | 0.461 | 0.807 | 0.573 | 0.737 | 0.300 | 0.681 |
| Spectral-spatial transformer U-Net | 0.666 | 0.858 | 0.332 | 0.808 | 0.546 | 0.754 | 0.201 | 0.682 |

M5 has the higher macro F1 and mIoU, driven mainly by stronger NPV
performance. The additional model is slightly higher for BE and essentially
ties M5 for PV. These are descriptive three-fold means, not a significance
test.

To reproduce the added model's completed run:
```bash
PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_spectral_spatial_transformer_train_only.sh
bash scripts/run_fx10_fx17_spectral_spatial_transformer_train_only.sh
```

Use `FOLDS=0`, `FOLDS=1`, or `FOLDS=2` to run one held-out spatial block.
Checkpoints and fold metrics are saved under
`outputs_ecosystems/medium/fx10_fx17_spectral_spatial_transformer_train_only`.
Do not describe its results as HyperSeg/SpecTr results; it is a separate local
spectral-spatial comparator.

### Published SS3FCN spectral-spatial baseline

The repository includes a PyTorch reimplementation of SS3FCN as a published
spectral-spatial CNN baseline:

> Zou, L., Zhu, X., Wu, C., Liu, Y., and Qu, L. (2020).
> Spectral-spatial exploration for hyperspectral image classification via the
> fusion of fully convolutional networks. *IEEE Journal of Selected Topics in
> Applied Earth Observations and Remote Sensing*, 13, 659-674.
> https://doi.org/10.1109/JSTARS.2020.2968179

The implementation follows the author's dual-branch topology: a shared
spectral-reduction stem feeds a `3x3x3` spectral-spatial branch and a `1x1x3`
spectral branch before feature fusion and dense classification. The following
adaptations are required for this pipeline:

- PyTorch channel-first tensors and standard channel-wise `BatchNorm3d`;
- 296 ordered FX10+FX17 bands and a three-class BE/NPV/PV output head;
- averaging the remaining classifier spectral axis to produce dense logits
  compatible with the existing focal/cross-entropy losses;
- ignore label `-1`, supplied by the unchanged training criterion.

The baseline is trained from scratch on the same fold-specific tile lists as
the main model. The default runner uses the M1 baseline preset (offline
augmentation, unweighted focal loss, no spectral adapter/transformer), matching
the plain U-Net M1 baseline. Batch size comes from `config_param.py`
(`BATCH_SIZE`, default 4), the same as the U-Net baseline; set `BATCH_SIZE=1`
only if the published-width 3-D feature volumes exceed GPU memory:

```bash
PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_ss3fcn_train_only.sh
bash scripts/run_fx10_fx17_ss3fcn_train_only.sh
```

Use `FOLDS=0`, `FOLDS=1`, or `FOLDS=2` for an individual spatial fold. Use
`TRAINING_PRESET=m5_weighted` for an explicitly labelled weighted-loss
(`[1, 2, 1]`) variant. Outputs are saved under
`outputs_ecosystems/medium/fx10_fx17_ss3fcn_train_only`.

### Step 3: Inference

```bash
bash scripts/run_inference_tile.sh \
  --image-path "$(python utils/fvc_paths.py --layout predictors --set site=site1 --set grid=3072)" \
  --tile-name tiles_hyperspectral_65.dat

python phase_3_models/unet_site_models/inference_FVCmapping_streaming.py   # whole orthomosaic
```

### Step 4: Cross-site external validation (quantitative transfer evaluation)

To quantify cross-site transfer on an independent inference site (e.g.
SASMDD0013), a frozen source-site checkpoint is evaluated against manually
annotated reference tiles — no fine-tuning, no re-tuning:

1. **Select annotation tiles blind to model output** —
   `scripts/select_external_validation_tiles.py` ranks candidate tiles by an
   NDVI-like density proxy computed from the predictors only, and samples
   across density strata (`N_TILES=5 N_STRATA=5`; for MicaSense set
   `RED_BAND=6 NIR_BAND=10`). It writes `selected_external_tiles.txt` as the
   audit trail.
2. **Annotate the selected footprints** with the identical Phase 2 protocol,
   then majority-vote downsample onto the predictor grids
   (`downsampling_labels_majvote.py` with `REFERENCE_DIR` set per resolution).
3. **Run frozen inference + metrics** —
   `scripts/run_site2_external_validation.sh` streams the checkpoint over the
   selected tiles and calls
   `phase_3_models/unet_site_models/metrics/evaluate_external_validation.py`,
   which pairs predictions and masks by tile suffix, honors the `-1` ignore
   value, and reports per-class precision/recall/F1/IoU, MIoU, overall
   accuracy, a pooled confusion matrix, and a CSV.

The evaluator searches reference folders recursively, rejects duplicate tile
IDs, missing predictions, grid/CRS mismatches, and invalid predictions on
labelled pixels. The CSV includes per-tile macro F1 and mIoU; its companion
JSON preserves per-tile confusion matrices, pooled metrics, reference hashes,
checkpoint hashes, and prediction metadata. `MASK_TILE_MAP` can explicitly map
a relative reference filename without a tile ID to its verified predictor ID.

```bash
IMAGE_DIR=.../site2/predictors/... MASK_DIR=.../site2/masks/external_validation \
CHECKPOINT_PATH=.../block_1_epoch_67.pth TILE_LIST=.../selected_external_tiles.txt \
bash scripts/run_site2_external_validation.sh
```

For plain U-Net or SS3FCN checkpoints, set `SPECTRAL_EXPERIMENT_MODE=no_spectral`
and `USE_SPECTRAL_TRANSFORMER=0`; also set `MODEL_ARCHITECTURE=ss3fcn` for SS3FCN
(`unet` is the default). Use the checkpoint's matching `SENSOR_PROFILE` and
`TILE_SIZE`. The runner preserves the enhanced M5 defaults when these spectral
settings are not supplied. Use a separate `PRED_DIR` and `OUTPUT_CSV` for each
model/fold so predictions from different checkpoints are not mixed.

Anything adjusted using the external labels (fine-tuning, checkpoint
selection, normalisation) invalidates the external test; report few-shot
fine-tuning as a separate labelled-budget analysis.

#### SASMDD0013: five-tile MicaSense evaluation

Frozen source-site M5 MicaSense models were evaluated on tiles **2, 4, 7, 8,
15**, separately at each resolution. Checkpoints were selected by the lowest
recorded **source-site validation loss**, not by these external results:

| Resolution | Source run | Frozen checkpoint | Source validation loss | Inference window |
|---|---|---|---|---|
| 5 cm | `medium/before/MICA_aug_spec_transformer_weights_s304_crop608_robust` | `block_2_epoch_79.pth` | 0.0391 | 304 x 304 |
| 10 cm | `medium/MICA_10cm_aug_spec_transformer_weights_s152_crop304_robust` | `block_2_epoch_116.pth` | 0.0760 | 152 x 152 |

Both use the original ten-band int16 ENVI predictors, not the stretched
three-band composites. Each full reference footprint contains four inference
windows. No retraining, external-label tuning, dark-pixel postprocessing, or
resolution resampling was performed.

**Pooled labelled-pixel metrics** (not CV means or averages of tile scores):

| Resolution | Macro F1 | mIoU | Accuracy | BE F1 / IoU | NPV F1 / IoU | PV F1 / IoU | Labelled pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 cm | 0.6475 | 0.6022 | 0.9114 | 0.9541 / 0.9123 | 0.0624 / 0.0322 | 0.9260 / 0.8622 | 1,617,073 |
| 10 cm | 0.6087 | 0.5192 | 0.7271 | 0.8246 / 0.7015 | 0.1161 / 0.0616 | 0.8854 / 0.7944 | 404,979 |

References are under
`annotation_site2_SASMDD0013/composites_mica_5cm/mica05_labels` and
`annotation_site2_SASMDD0013/composites_mica_10cm/five_multispectral_draft_masks_10cm`
relative to `DATA_MODEL_ROOT`. The user confirmed all five masks at both
resolutions were manually corrected and verified; their original README files
still describe unreviewed colour-threshold drafts. This is a user-confirmed
review status, not independent verification of the annotation history.
The unnamed 5 cm `composite_draft_labels.tif` is explicitly mapped to tile 2
after checking its CRS, transform, and extent.

All labelled pixels were evaluated; `-1` pixels were excluded. These results
describe only five supplied footprints, not whole-site accuracy. Blind/random
tile selection is not established for this set. NPV transfer is poor at both
resolutions despite high BE/PV scores, and the different trained checkpoints
and reference grids mean this is not an isolated causal test of pixel size.

Reproduce from the repository root:

```bash
bash scripts/run_site13_mica05_external_validation.sh
bash scripts/run_site13_mica10_external_validation.sh
```

By default `DATA_MODEL_ROOT=/home/laura/Documents/data_model`. Predictions and
`external_validation_metrics.csv` / `.json` are saved under
`outputs_ecosystems/medium/site13_mica05_external_validation` and
`outputs_ecosystems/medium/site13_mica10_external_validation`. The selected tile
list is retained in each output directory. Existing predictions are reused
only when their checkpoint path, source path and inference window tags match;
use a fresh `PRED_DIR` if checkpoint/input contents or inference settings change.

#### Updated references: MSAVI offset 0.05, MicaSense and hyperspectral

The following evaluation uses the newer references, not the earlier masks
above. These combine vector-derived vegetation labels with MSAVI-threshold BE
(`be_offset=0.05`). The user confirmed that all classes were manually reviewed
and the offset was chosen independently of model predictions. Raster metadata
records that the threshold inputs were percentile-stretched composites; this
provenance should be disclosed rather than describing the masks as entirely
manual delineations or calibrated-reflectance MSAVI products.

Reference paths relative to `DATA_MODEL_ROOT/annotation_site2_SASMDD0013`:

- MicaSense 5 cm: `composites_mica_5cm/mica05_labels/msavi_offset_005`
  (only its immediate TIFFs, not the nested downsampled masks).
- MicaSense 10 cm:
  `composites_mica_5cm/mica05_labels/msavi_offset_005/downsample_10cm_mode_mica_304px`.
- Hyperspectral 10 cm:
  `composites_hyspec_10cm/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304`.

The frozen MicaSense checkpoints are unchanged. The hyperspectral model uses
`medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/block_1_epoch_67.pth`,
selected by minimum recorded source validation loss (0.1717), with 296 input
bands, 152-pixel inference windows and spectral embedding dimension 32.
The additional 304-pixel-trained hyperspectral model uses
`medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s304/block_2_epoch_96.pth`
(minimum recorded source validation loss 0.1887), with 304-pixel inference
windows and the same 296 bands and embedding dimension 32. This is a different
trained checkpoint, not simply a larger inference window for the 152 model.
No model was retrained or selected using these external labels.

| Frozen model | Macro F1 | mIoU | Accuracy | BE IoU | NPV IoU | PV IoU | Evaluated pixels | Labelled-pixel coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MicaSense 5 cm | 0.6543 | 0.6101 | 0.9159 | 0.9032 | 0.0374 | 0.8896 | 1,250,111 | 100% |
| MicaSense 10 cm | 0.6170 | 0.5320 | 0.7456 | 0.7080 | 0.0625 | 0.8255 | 364,073 | 100% |
| Hyperspectral 10 cm, s152 | 0.5334 | 0.4548 | 0.8714 | 0.8610 | 0.0048 | 0.4985 | 362,628 | 99.6031% |
| Hyperspectral 10 cm, s304 | 0.1711 | 0.1069 | 0.0857 | 0.0006 | 0.0361 | 0.2841 | 362,628 | 99.6031% |

Per-class F1 scores for the same evaluations:

| Frozen model | BE F1 | NPV F1 | PV F1 |
|---|---:|---:|---:|
| MicaSense 5 cm | 0.9492 | 0.0721 | 0.9416 |
| MicaSense 10 cm | 0.8290 | 0.1176 | 0.9044 |
| Hyperspectral 10 cm, s152 | 0.9253 | 0.0095 | 0.6653 |
| Hyperspectral 10 cm, s304 | 0.0012 | 0.0697 | 0.4425 |

The s304 checkpoint predicts predominantly NPV on these external tiles,
including 283,803 of 284,426 evaluated BE pixels. Its network tensors loaded
without missing or unexpected network keys (only the unused loss buffer
`criterion.weight` was absent). The two hyperspectral evaluations use identical
reference hashes and identical per-tile valid pixel supports. The reason for
the s304 model's poor transfer has not been established; these different
checkpoints do not isolate a causal patch-size effect.

All runs cover tile IDs 2, 4, 7, 8 and 15. The two 10 cm reference sets have
identical label arrays, but hyperspectral predictors have NoData at 1,445
labelled pixels (923 BE, 72 NPV, 450 PV). With explicit user approval, these
pixels were excluded after checking the source raster's selected-band validity
masks. Original reference files were not modified. Thus, the 10 cm scores have
slightly different pixel supports and are not an exact common-support comparison.
High overall accuracy does not imply successful NPV transfer.

```bash
bash scripts/run_site13_msavi_external_validation.sh
```

Results are stored separately under
`outputs_ecosystems/medium/site13_msavi_offset_005_external_validation` as
`mica05_metrics.csv`, `mica10_metrics.csv`, `hyspec10_metrics.csv`,
`hyspec10_s304_metrics.csv` and companion
JSON files, preserving the earlier evaluation. MicaSense prediction rasters
are reused after provenance checks; hyperspectral predictions are stored in
the new output directory. Set `OUTPUT_ROOT` to change the results directory.

The evaluator's `MASK_GLOB="*.tif"` prevents mixing nested resolutions.
`EXCLUDE_PREDICTOR_NODATA=1` explicitly permits verified source-NoData exclusions,
prints warnings and records coverage and excluded per-class counts in JSON
(per-tile coverage/counts also appear in CSV). It still rejects invalid
predictions on valid source pixels. The default remains strict full coverage.

## Classification Schemes

### FVC semantic classes (always active)

- **ID 0**: BE — bare earth
- **ID 1**: NPV — non-photosynthetic vegetation
- **ID 2**: PV — photosynthetic vegetation

Extended at runtime without editing code:

```bash
FVC_EXTRA_CLASS_LABELS="SI"     # + shadow = 3
FVC_EXTRA_CLASS_LABELS="SI,WI"  # + shadow = 3, water = 4
```

**Ignored value:** `-1` (pixels outside valid annotation extents; NoData written as `255`).

## Dependencies

```bash
mamba env create -f environment.yml && mamba activate fvc_function
```

Core requirements: `torch`, `pytorch-lightning`, `torchmetrics`, `albumentations`, `rasterio`, `geopandas`.

## Outputs

- **Checkpoints**: `[site1]/outputs_ecosystems/<density>/<run_name>/` — best model per CV block
- **Prediction rasters**: single-band `int16` class maps preserving the source CRS and transform
- **Uncertainty maps**: per-pixel Monte Carlo variance rasters
- **Metrics**: per-class IoU/F1 tables, loss curves, boxplots, violin plots
- **Spectral analysis**: per-class mean spectra and band relevance rankings
- **Pixel interpretation**: interactive notebook and web app for selected output-pixel
  gradients, spectral/channel attribution, and causal feature-channel ablation

## Notes

Key configuration lives in [unet_site_models/config_param.py](unet_site_models/config_param.py) and is driven entirely by environment variables — `SENSOR_PROFILE`, `PATCH_SIZE`, `BATCH_SIZE`, `NUM_EPOCHS`, `USE_SPECTRAL_TRANSFORMER`, `SPECTRAL_EXPERIMENT_MODE`, `PRETRAINED_WEIGHTS_PATH`, and the class-schema variables above.

Instance segmentation and the optional structure/instance heads are developed on
the [`cool_dev`](https://github.com/LNSOTOM/fvc_function/tree/cool_dev) branch.

Related documentation:
- [README_RUNBOOK.md](README_RUNBOOK.md) — concrete training, inference, analysis and ONNX export commands
- [../docs/METHODS.md](../docs/METHODS.md) — paper-ready method description for this phase
- [unet_site_models/README_PREDICTORS_AND_MASKS.md](unet_site_models/README_PREDICTORS_AND_MASKS.md) — predictor-band selection, mask-value rules, sensor profiles
- [unet_site_models/README_MODEL_UPGRADES.md](unet_site_models/README_MODEL_UPGRADES.md) — architecture and training upgrades
- [unet_site_models/visualization/README.md](unet_site_models/visualization/README.md) — output-pixel explainer notebook and web app
- [../docs/REPRODUCTION.md](../docs/REPRODUCTION.md) — full driver-script map by phase
