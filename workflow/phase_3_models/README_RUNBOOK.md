# Phase 3 runbook

Concrete commands for training, inference, analysis, and export. Method descriptions
live in [../docs/METHODS.md](../docs/METHODS.md); the driver-script map by phase is in
[../docs/REPRODUCTION.md](../docs/REPRODUCTION.md).

All paths resolve through [../configs/paths.yaml](../configs/paths.yaml) — run
`python utils/fvc_paths.py --check` first.

## Detailed run instructions

### Sensor-profile batch runs

Run the ordered sensor-profile script from the repository root:

```bash
cd /home/laura/Documents/code/fvc_function
```

Preflight only, without launching training:

```bash
PRECHECK_ONLY=1 bash scripts/run_sensor_profiles_in_order.sh
```

Resume the ordered batch from the `fx10_fx17_aug` profile:

```bash
START_AT=fx10_fx17_aug bash scripts/run_sensor_profiles_in_order.sh
```

Run the full ordered batch from the start:

```bash
bash scripts/run_sensor_profiles_in_order.sh
```

Run the FX10+FX17 `224px` spectral-weights profile with the best MICA preweights source:

Current recommendation: use the original MICA transformer source (`MICA_aug_spec_transformer_s304_crop608`) for FX10+FX17 hyperspectral transfer. The MICA shadow-augmentation checkpoint is useful for MICA/multispectral shadow handling, but it is not currently the preferred source for FX10+FX17 hyperspectral preweights. On validation tile `tiles_hyperspectral_96_r01_c01`, the original FX10+FX17 preweights model had better overall accuracy and NPV F1 than the MICA-shadow-preweights run (`OA 0.8780`, `NPV F1 0.3115` vs `OA 0.8069`, `NPV F1 0.2438`). The shadow-preweights run increased NPV recall (`0.6118` vs `0.4337`) but reduced precision too much (`0.1523` vs `0.2431`), so it over-expanded NPV on this hyperspectral tile.

```bash
cd /home/laura/Documents/code/fvc_function

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/sensor_profile_runs/fx10_fx17_aug_spectral_weights_s224_preweights_${RUN_STAMP}"
mkdir -p "$LOG_DIR"

ENV_PYTHON=/home/laura/.local/share/mamba/envs/fvc_function/bin/python
ENV_LIB_DIR=/home/laura/.local/share/mamba/envs/fvc_function/lib
export LD_LIBRARY_PATH="${ENV_LIB_DIR}:${LD_LIBRARY_PATH:-}"

env \
	PYTHONUNBUFFERED=1 \
	ENABLE_FAULTHANDLER=1 \
	FAULT_LOG="${LOG_DIR}/fx10_fx17_aug_spectral_weights_s224_preweights.fault.log" \
	CUDA_VISIBLE_DEVICES=0 \
	MP_START_METHOD=forkserver \
	TORCH_SHARING_STRATEGY=file_system \
	AUTO_EVAL_SINGLE_PROCESS=1 \
	USE_ONE_CYCLE=1 \
	AUTO_BALANCE_BLOCKS=1 \
	BLOCK_BALANCE_MAX_DIFF=1 \
	PATCH_SIZE=224 \
	NUM_EPOCHS=120 \
	USE_INT16_INPUT_STORAGE=1 \
	DISABLE_SUBSAMPLING=1 \
	GROUP_SPLIT_BY_TILE_ID=1 \
	FIXED_TRAIN_TILE_COUNT=8 \
	FIXED_VAL_TILE_COUNT=3 \
	FIXED_TEST_TILE_COUNT=4 \
	SPLIT_RANDOM_SEED=42 \
	TRAIN_ONLY_TILE_IDS_FILE=/home/laura/Documents/code/fvc_function/phase_3_models/unet_site_models/train_only_tiles.txt \
	AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0 \
	USE_AUGMENTED_DATA=1 \
	AUG_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_s224/aug \
	REUSE_EXISTING_AUG=1 \
	IMAGE_FOLDER_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304 \
	MASK_FOLDER_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304 \
	SENSOR_PROFILE=fx10_fx17_aug_spectral_weights \
	CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights \
	REGENERATE_AUG=0 \
	SPECTRAL_EXPERIMENT_MODE=enhanced \
	CLASS_WEIGHTS=1,2,1 \
	PRETRAINED_WEIGHTS_PATH=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608 \
	PRETRAINED_WEIGHTS_REQUIRED=1 \
	FREEZE_PRETRAINED_WEIGHTS=0 \
	"$ENV_PYTHON" phase_3_models/unet_site_models/main_site_specific_models.py \
	2>&1 | tee "${LOG_DIR}/fx10_fx17_aug_spectral_weights_s224_preweights.log"
```

Collect the sensor-profile metrics as a CSV sorted by mean IoU:

```bash
scripts/collect_sensor_metrics.py --format csv --sort miou > sensor_metrics.csv
```

To inspect existing preweights runs in the harmonic-ranked table with F1 columns:

```bash
scripts/collect_sensor_metrics.py --format markdown --sort harmonic --include-f1 --include-harmonic --include-preweights
```

### Train models

Edit paths and parameters in [phase_3_models/unet_site_models/config_param.py](../phase_3_models/unet_site_models/config_param.py), then run:

```bash
python phase_3_models/unet_site_models/main_site_specific_models.py
```

#### MICA (10-band multispectral) — current recommended commands

**Site1 clean 5 cm overlapping patch export (608 -> 304, 50% overlap)**

```bash
PATCH_ONLY=1 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=152 SENSOR=multispec \
bash scripts/prepare_site1_patch_training.sh
```

**Site1 clean 10 cm FX10 10-215 overlapping patch export (304 -> 152, 50% overlap)**

```bash
PATCH_ONLY=1 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_304px \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_304px \
CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10_215 \
bash scripts/prepare_site1_patch_training.sh
```

**Site1 clean 10 cm FX17 7-96 overlapping patch export (304 -> 152, 50% overlap)**

```bash
PATCH_ONLY=1 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px \
CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx17_trim \
bash scripts/prepare_site1_patch_training.sh
```

**Site1 clean 10 cm FX10+FX17 215 trim overlapping patch export (304 -> 152, 50% overlap)**

```bash
PATCH_ONLY=1 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px \
CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10_fx17_215_trim \
bash scripts/prepare_site1_patch_training.sh
```

**Optional: Site1 clean equal-grid export (4x4)**

```bash
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
SENSOR=multispec GRID_ROWS=4 GRID_COLS=4 PATCH_SIZE_PX=0 OVERWRITE_EXPORT=1 RUN_TRAIN=0 \
bash scripts/prepare_site1_patch_training.sh
```

**Train multispec on exported 304 patches with augmentation**

```bash
RUN_TRAIN=1 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=152 SENSOR=multispec \
bash scripts/prepare_site1_patch_training.sh
```

**Train multispec on exported 304 patches without augmentation**

```bash
RUN_TRAIN=1 USE_AUGMENTED_DATA=0 REGENERATE_AUG=0 \
SRC_IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
SRC_MASK_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=152 SENSOR=multispec \
bash scripts/prepare_site1_patch_training.sh
```

**Train multispec directly from 608 source tiles with augmentation**

```bash
RUN_TRAIN=1 SENSOR=multispec bash scripts/prepare_site1_patch_training.sh
```

**Train multispec directly from 608 source tiles without augmentation**

```bash
RUN_TRAIN=1 USE_AUGMENTED_DATA=0 REGENERATE_AUG=0 SENSOR=multispec bash scripts/prepare_site1_patch_training.sh
```

**Notes**

- Exported multispec training uses the `608 -> 304` overlapping patch export first, then trains on the resulting `tiles_304_crop608_ov152` image/mask pairs.
- Exported hyspec training uses the `304 -> 152` overlapping patch export first, then trains on the resulting `tiles_152_crop304_ov76` FX10, FX17, or FX10+FX17 image/mask pairs.
- Direct-source multispec training skips export and reads the `608` source tiles directly, but the dataset still uses runtime crop/pad with `TRAIN_PATCH_SIZE=256` by default.
- Augmentation is enabled by default in `prepare_site1_patch_training.sh` via `USE_AUGMENTED_DATA=1`, `REGENERATE_AUG=1`, and `NUM_AUG_PER_IMAGE=1` unless you override them.

**Profile suffix reference**

These suffixes apply consistently across the multispec, FX10, FX17, and FX10+FX17 runners in `scripts/run_sensor_profiles_in_order.sh`.

| Suffix | Example profile | Offline augmentation | Spectral mode | Spectral transformer | Class weights |
| --- | --- | --- | --- | --- | --- |
| none | `fx10` | off | `no_spectral` | off | default |
| `_aug` | `fx10_aug` | on | `no_spectral` | off | default |
| `_aug_spectral` | `fx10_aug_spectral` | on | `enhanced` | off | default |
| `_aug_spectral_weights` | `fx10_aug_spectral_weights` | on | `enhanced` | off | `1,2,1` |
| `_aug_spec_transformer` | `fx10_aug_spec_transformer` | on | `enhanced` | on | default |
| `_aug_spec_transformer_weights` | `fx10_aug_spec_transformer_weights` | on | `enhanced` | on | `1,2,1` |

Notes for the table above:

- Offline augmentation means the runner uses `USE_AUGMENTED_DATA=1` and the offline augmented training set rather than the original-only training samples.
- The active augmentation pipeline is intentionally conservative: horizontal flip, vertical flip, random 90-degree rotation, and mild no-data-safe brightness/contrast jitter.
- For hyperspectral data, radiometric jitter is applied coherently across all bands using the same `alpha` and `beta` for the full spectral vector of each valid pixel: `R' = alpha * R + beta`, with `alpha` sampled from `0.95-1.05`. For reflectance scaled to `0-1`, `beta` is sampled from `-0.01-0.01`; for integer or scaled reflectance rasters, the same fraction is applied in the raster's native value scale. No-data pixels are left unchanged.
- Noise injection, per-band spectral jitter, elastic deformation, and arbitrary-angle rotations are avoided to reduce the risk of distorting diagnostic spectral signatures or class boundaries.
- The baseline `_aug` profiles force augmentation regeneration with `REGENERATE_AUG=1` and `NUM_AUG_PER_IMAGE=1`.
- The spectral and transformer `_aug` variants usually reuse the existing augmented dataset with `REGENERATE_AUG=0` unless augmentation files are missing or invalid.

**Baseline (no spectral adapter)**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
SENSOR_PROFILE=mica \
SPECTRAL_EXPERIMENT_MODE=no_spectral \
python phase_3_models/unet_site_models/main_site_specific_models.py
```

**Optional: enable spectral adapter (for band-attention interpretability)**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
SENSOR_PROFILE=mica \
SPECTRAL_EXPERIMENT_MODE=previous_compat \
python phase_3_models/unet_site_models/main_site_specific_models.py
```

**Transfer MICA spectral-transformer weights to FX10/FX17 hyperspectral training**

Use this when starting an FX10 or FX10+FX17 hyperspectral run from a trained MICA multispectral checkpoint directory. Compatible encoder/decoder/head weights are loaded and frozen; the spectral adapter and spectral transformer are excluded so the hyperspectral front-end can learn from the new wavelength space.

```bash
PRETRAINED_WEIGHTS_PATH=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_weights \
PRETRAINED_LOAD_EXCLUDE_PREFIXES=model.spectral_adapter,model.spectral_transformer \
FREEZE_PRETRAINED_WEIGHTS=1 \
SENSOR_PROFILE=fx10_aug_spec_transformer_weights \
SPECTRAL_EXPERIMENT_MODE=enhanced \
USE_SPECTRAL_TRANSFORMER=1 \
CLASS_WEIGHTS=1,2,1 \
python phase_3_models/unet_site_models/main_site_specific_models.py
```

**Notes**

- `PATCH_SIZE` controls runtime crop/pad. If unset, the code auto-selects a safe size based on your tiles (so batches stack without errors). You can override:
	- `PATCH_SIZE=0` to disable crop/pad (only safe if all tiles are identical pixel size)
	- `PATCH_SIZE=52` (example) to force a fixed patch size

**Outputs saved under `CHECKPOINT_DIR`** (per run)

- Loss summary: `average_training_validation_loss_plot_across_blocks.png`
- Evaluation plots (best + final):
	- `violin_boxplot_f1score_across_blocks_best.png`, `boxplot_iou_across_blocks_best.png`
	- `violin_boxplot_f1score_across_blocks_final.png`, `boxplot_iou_across_blocks_final.png`
- Confusion matrices (per block) and averaged confusion matrices

#### Senescence analysis (MICA)

For MICA 10-band imagery, run senescence analysis in 10-band mode:

```bash
SENSOR_PROFILE=mica \
SPECTRAL_EXPERIMENT_MODE=no_spectral \
SENESCENCE_MODE=10B \
python phase_3_models/unet_site_models/run_senescence_analysis.py all --num_workers 2
```

Tip: with `SPECTRAL_EXPERIMENT_MODE=no_spectral` the senescence report is **trait-based** (NDVI/NDRE/PSRI/etc.). Band-attention plots require an adapter-enabled model.

Outputs are written under the configured `CHECKPOINT_DIR`.

### Run senescence analysis (post-hoc)

After training, run:

```bash
python phase_3_models/unet_site_models/run_senescence_analysis.py 1
```

or all blocks:

```bash
python phase_3_models/unet_site_models/run_senescence_analysis.py all
```

### Streaming inference: overlapping windows

`inference_FVCmapping_streaming.py` predicts a large raster one window at a time
(window = the model's tile size, e.g. 152 or 304 px). Two options control how windows are placed:

| Option | Env var | Default | Effect |
|---|---|---|---|
| `--window-stride N` | `INFERENCE_WINDOW_STRIDE` | `0` | `0` (or `N` = tile size): windows side by side with no overlap. This is the original behaviour; it reproduces the saved predictions pixel for pixel. `0 < N < tile size`: windows overlap, and each pixel's class comes from the average softmax of every window covering it. |
| `--feather-power P` | `INFERENCE_FEATHER_POWER` | `1.5` | Only with overlap. Weights each window's pixels by distance from its edge (raised to `P`), so window centres count more than window edges. |

**Why overlap:** a pixel near a window edge has no spatial context beyond that edge (the
model sees zero padding). Without overlap the MicaSense models predict NPV along every
window edge. On Site 13 tile 15 at 10 cm, 57% of pixels within 6 px of an edge are NPV,
against 22% inside windows and about 5% in the reference. With overlap every pixel is
predicted near the centre of at least one window, and the grid lines disappear.

**Which gives better results:** overlap at half the tile size (`--window-stride 76` for
152 px models, `152` for 304 px models). It was never worse in the Site 13 external
validation (frozen Site 1 checkpoints, tiles 2, 4, 7, 8, 15, pooled):

| Model (reference masks) | Overall accuracy, no overlap | Overall accuracy, half-tile overlap |
|---|---|---|
| FX10–FX17 152 px (MSAVI) | 0.8714 | 0.8727 |
| MicaSense 10 cm 152 px (draft) | 0.7271 | 0.7523 |
| MicaSense 5 cm 304 px (5 cm MSAVI, not the mask version used in the paper) | 0.9206 | 0.9352 |

The gain is large for MicaSense and small for FX10–FX17. A 304 px model on 304 px tiles
has one window per tile, so the stride changes nothing there. Only feather power 1.5 has
been tested. Overlap costs about 4 times the compute at half-tile stride. The paper's
external-validation numbers used no overlap; keep `0` to reproduce them.

```bash
# overlap for a single run
python phase_3_models/unet_site_models/inference_FVCmapping_streaming.py ... --window-stride 76

# external validation drivers pass WINDOW_STRIDE through (use a fresh PRED_DIR;
# existing predictions made with another stride are refused)
WINDOW_STRIDE=76 PRED_DIR=/path/to/new_folder \
bash scripts/run_site13_mica10_external_validation.sh
```

### Run growth-form condition analysis (post-inference)

After inference has written `stitched_prediction.tif`, run the growth-form workflow to summarise FVC class composition by growth form and write condition proxy outputs:

```bash
python phase_3_models/unet_site_models/post_inference/growth_form_condition_analysis.py \
	--fvc-prediction /path/to/stitched_prediction.tif \
	--growth-form /path/to/growth_form.tif \
	--output-dir /path/to/post_inference/growth_form_condition \
	--growth-form-labels "1:mallee,2:shrub,3:grass_hummock"
```

For FX10+FX17 combined cubes, add the reflectance cube to compute trait-relevant indices with automatic wavelength-based band selection. This enables SWIR targets such as `1240 nm` and `1600 nm` when the stacked ENVI cube contains wavelength metadata:

```bash
python phase_3_models/unet_site_models/post_inference/growth_form_condition_analysis.py \
	--fvc-prediction /path/to/stitched_prediction.tif \
	--growth-form /path/to/growth_form.tif \
	--reflectance-cube /path/to/FX10_FX17_subset_envi.dat \
	--output-dir /path/to/post_inference/growth_form_condition \
	--growth-form-labels "1:mallee,2:shrub,3:grass_hummock" \
	--index-target-wavelengths "green:550,red:670,red_edge:705,nir:860,swir_water:1240,swir_msi:1600,water_900:900,water_970:970"
```

The selected wavelength and band provenance is written to:

```text
spectral_index_band_selection.csv
```

### Run FX10+FX17 s304 CNN class mean spectra

For the Site 1 FX10+FX17 `s304` spectral-weights model, first run inference for the target ENVI tile so `inference_outputs/<tile>/stitched_prediction.tif` exists:

```bash
cd /home/laura/Documents/code/fvc_function

CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_weights_s304
IMAGE_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px

LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib:$LD_LIBRARY_PATH \
CHECKPOINT_DIR_OVERRIDE="$CHECKPOINT_DIR" \
INFERENCE_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
INFERENCE_BLOCK_NUM=1 \
FVC_DETECTED_CHANNELS=290 \
FVC_OUT_CHANNELS=3 \
bash scripts/run_inference_tile.sh \
	--image-path "$IMAGE_DIR" \
	--tile-name tiles_hyperspectral_55.dat \
	--profile fx10_fx17_aug_spectral_weights \
	--patch-size 304 \
	--tile-size 304 \
	--backend pytorch
```

Then calculate mean reflectance spectra by predicted FVC class across all stitched predictions currently under that checkpoint directory:

```bash
LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib:$LD_LIBRARY_PATH \
MPLBACKEND=Agg \
/home/laura/.local/share/mamba/envs/fvc_function/bin/python \
phase_3_models/unet_site_models/post_inference/cnn_class_mean_spectra.py \
	--model-dir "$CHECKPOINT_DIR" \
	--predictor-dir "$IMAGE_DIR" \
	--class-label 0:BE \
	--class-label 1:NPV \
	--class-label 2:PV \
	--reflectance-scale 10000 \
	--output-csv "$CHECKPOINT_DIR/post_inference/cnn_class_mean_spectra.csv" \
	--output-png "$CHECKPOINT_DIR/post_inference/cnn_class_mean_spectra.png"
```

This also writes `cnn_class_mean_spectra_boxplots.png`, with sampled class-wise reflectance boxplots near `550,670,860,1240,1600 nm`. The boxplot y-axis is shared across all wavelength panels and defaults to `0` through the maximum sampled reflectance so the panels remain comparable without wasting vertical space. Adjust targets with `--boxplot-wavelengths` and axis limits with `--boxplot-ymin` / `--boxplot-ymax` if needed.


## ONNX export

Standalone CLI: `phase_3_models/unet_site_models/export_checkpoint_to_onnx.py`. Wrappers `scripts/export_hyspec_best_onnx_docker.sh` and `scripts/export_mica_best_onnx_docker.sh` call it via env vars (host-direct branch is used when not inside Docker).

One-time env prep on this machine:

```bash
/home/laura/.local/share/mamba/envs/fvc_function/bin/pip install onnxscript   # required by torch.onnx.export
```

Use `LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib:$LD_LIBRARY_PATH` so matplotlib finds the env's libstdc++ (needs `CXXABI_1.3.15`).

The exporter resolves the best checkpoint per block using `best_model_paths_and_validation_losses.txt`, but `--block` defaults to 1. If a different block has the lowest val loss, override with `--checkpoint-path /path/to/block_<N>_epoch_<M>.pth`.

### Hyspec — `FX10_FX17_215_trim_aug_spec_transformer_weights_s152`

`IN_CHANNELS=296` for this checkpoint (not the raw 215 bands; this is the post-spectral-stem feature count seen by the spectral adapter). Pass `--detected-channels 296`, otherwise loading fails with a `spectral_adapter` size mismatch (`copying a param with shape torch.Size([37, 296])` vs current `[26, 215]`).

```bash
LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib:$LD_LIBRARY_PATH \
/home/laura/.local/share/mamba/envs/fvc_function/bin/python \
  phase_3_models/unet_site_models/export_checkpoint_to_onnx.py \
  --checkpoint-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152 \
  --image-folder /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76 \
  --mask-folder  /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76 \
  --tile-size 152 \
  --sensor-profile fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
  --spectral-experiment-mode enhanced \
  --use-spectral-transformer \
  --use-int16-input-storage \
  --detected-channels 296 \
  --out-channels 3 \
  --force
```

Output: `<checkpoint_dir>/onnx_exports/block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx` (large weights are saved alongside as `.onnx.data` — keep both files together).

### MICA — `MICA_aug_spec_transformer_weights_s304_crop608_robust`

`IN_CHANNELS=10`. Best block by val loss is **block 2 (epoch 79, val_loss 0.0391)**, not block 1. Pass `--checkpoint-path` explicitly, otherwise the exporter picks `block_1_epoch_98.pth` (val_loss 0.0895).

```bash
LD_LIBRARY_PATH=/home/laura/.local/share/mamba/envs/fvc_function/lib:$LD_LIBRARY_PATH \
/home/laura/.local/share/mamba/envs/fvc_function/bin/python \
  phase_3_models/unet_site_models/export_checkpoint_to_onnx.py \
  --checkpoint-dir  /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust \
  --checkpoint-path /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth \
  --image-folder /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152 \
  --mask-folder  /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152 \
  --tile-size 304 \
  --sensor-profile mica_aug_spec_transformer_weights \
  --spectral-experiment-mode enhanced \
  --use-spectral-transformer \
  --use-int16-input-storage \
  --detected-channels 10 \
  --out-channels 3 \
  --force
```

Output: `<checkpoint_dir>/onnx_exports/block_2_epoch_79_mica_aug_spec_transformer_weights_tile304.onnx`.

### Picking the right `--detected-channels`

If you don't know the trained channel count, run the export without `--detected-channels` first — the size-mismatch traceback prints both expected and current shapes, e.g. `copying a param with shape torch.Size([37, 296])` → use `--detected-channels 296`.
