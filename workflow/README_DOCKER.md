# Docker and Brev GPU workflow

This repository can be run in Docker as a reproducible GPU workflow: build a GPU image, mount the project at `/workspace`, mount the data disk into the same absolute path expected by the scripts, then launch preparation, training, evaluation, or inference with environment variables.

## Supervisor overview

The Docker deployment packages the full FVC training environment into a reproducible GPU container. The code stays on the host and is mounted into the container at `/workspace`, while the dataset stays on the host data volume and is mounted into the absolute data path expected by the pipeline. This keeps code, data, dependencies, and GPU runtime clearly separated: the same checked-out repository can be run on a local workstation, Brev, or another NVIDIA Docker host as long as the data mount points to the expected folder structure.

The framework is designed to support different sensors, class definitions, and experiment variants rather than a single fixed model run. Sensor behavior is selected through configuration profiles and environment variables such as `SENSOR_PROFILE`, `PATCH_SIZE`, `IMAGE_FOLDER_OVERRIDE`, `MASK_FOLDER_OVERRIDE`, `CHECKPOINT_DIR_OVERRIDE`, and `CLASS_WEIGHTS`. This allows the same training entrypoint to run RGB/multispectral/hyperspectral-style inputs, individual sensor profiles such as MICA, FX10, FX17, combined FX10+FX17 stacks, and variants with augmentation, spectral modules, class weighting, transformer blocks, or pretrained weights.

For a new sensor or class setup, the important requirement is that the predictor tiles and mask tiles are exported into aligned folders with matching tile IDs, shared geometry, and the expected label encoding. Once those folders exist, the Docker workflow can point the training scripts at them through profile settings or environment overrides without rebuilding the image. Model outputs, logs, augmentation products, and checkpoints are written back to the mounted host data volume, so experiments remain inspectable outside the container.

## Load or stage data

Stage the host data volume so Docker can see the same absolute path used by the pipeline:

```bash
HOST_DATA_ROOT=/data/fvc_function \
  docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

Inside the container, the host data appears at:

```text
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001
```

The raw and prepared data tree should contain predictor rasters, reference masks, and output folders for checkpoints. For a new sensor or new class setup, the minimum data contract is:

- predictor tiles in ENVI or GeoTIFF-compatible raster format,
- one mask tile per predictor tile,
- matching tile IDs between predictors and masks,
- shared CRS, transform, resolution, and pixel grid,
- mask values using class IDs such as `0`, `1`, `2`, with invalid or unlabeled pixels encoded as `-1`.

## Prepare predictors and masks

Use the phase 1 and phase 2 scripts to create aligned model-ready rasters. For the current Site 1 hyperspectral workflow, this includes exporting FX10 and FX17 subsets, stacking FX10+FX17 when needed, downsampling labels, and creating patch folders:

```bash
cd /workspace

PYTHON_BIN=/opt/conda/bin/python \
TARGET_LAYOUT_10CM=304 \
RUN_5CM=0 \
RUN_10CM_FX10=1 \
RUN_10CM_FX17=1 \
RUN_10CM_STACK=1 \
bash scripts/downsample_site1_labels_low_offset.sh
```

Create non-overlapping `224` px patch folders from the `304` px source tiles:

```bash
ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=224 PATCH_OVERLAP_PX=0 SENSOR=fx10_fx17 \
bash scripts/prepare_site1_patch_training.sh
```

Other sensors follow the same pattern: prepare aligned predictor and mask folders, then point a sensor profile or environment override at those folders.

## Validate

Run a fast configuration check before starting long GPU jobs:

```bash
cd /workspace
python phase_3_models/unet_site_models/validate_setup.py
```

For the ordered sensor sweep, run a precheck without training:

```bash
PRECHECK_ONLY=1 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_sensor_profiles_in_order.sh
```

## Train

Training is selected by sensor profile and experiment toggles rather than by editing model code. A normal ordered HySpec sweep can be launched with:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_sensor_profiles_in_order.sh
```

For the direct FX10+FX17 215-trim 152 px spectral-transformer weighted preweights experiments, use the checked-in helper:

```bash
PREWEIGHTS_EXPERIMENT=matched_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

or:

```bash
PREWEIGHTS_EXPERIMENT=transformer_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

For the frozen MICA transformer-source first approach:

```bash
PREWEIGHTS_EXPERIMENT=transformer_source_frozen \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

To rerun only the MICA augmented spectral-transformer `s304_crop608` variant with the shadow-robust multispectral augmentation enabled, use the focused helper. It keeps the original `MICA_aug_spec_transformer_s304_crop608` outputs unchanged and writes to `MICA_aug_spec_transformer_s304_crop608_shadow_aug`:

```bash
docker exec -it fvc-function-container /bin/bash -lc '
cd /workspace &&
PRECHECK_ONLY=1 bash scripts/run_mica_shadow_aug_transformer_s304.sh
'
```

Launch training after the precheck passes:

```bash
docker exec -it fvc-function-container /bin/bash -lc '
cd /workspace &&
CUDA_VISIBLE_DEVICES=0 bash scripts/run_mica_shadow_aug_transformer_s304.sh
'
```

The same training entrypoint can support different sensors, class definitions, and variants through environment variables such as `SENSOR_PROFILE`, `PATCH_SIZE`, `IMAGE_FOLDER_OVERRIDE`, `MASK_FOLDER_OVERRIDE`, `CHECKPOINT_DIR_OVERRIDE`, `CLASS_WEIGHTS`, `FVC_EXTRA_CLASS_LABELS`, `USE_AUGMENTED_DATA`, `SPECTRAL_EXPERIMENT_MODE`, `USE_SPECTRAL_TRANSFORMER`, and `PRETRAINED_WEIGHTS_PATH`.

## Test/evaluate

Model evaluation is part of the training workflow. Each block split includes train, validation, and test loaders; the run writes checkpoints, validation losses, and test metrics into the selected checkpoint directory and log folder.

Check the selected best checkpoints:

```bash
cat /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/<experiment_name>/best_model_paths_and_validation_losses.txt
```

Find and inspect recent logs:

```bash
ls -td logs/sensor_profile_runs/* | head
tail -n 80 logs/sensor_profile_runs/<run_folder>/*.log
```

The evaluation output reports per-block validation and test metrics such as loss, pixel accuracy, class IoU, and mean IoU.

## Run inference

For one raster tile, use the inference wrapper inside the container:

```bash
cd /workspace

bash scripts/run_inference_tile.sh \
  --python /opt/conda/bin/python \
  --image-path /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304 \
  --tile-name <tile_file.dat> \
  --profile fx10_fx17_aug_spectral_weights \
  --patch-size 224 \
  --tile-size 224 \
  --backend pytorch
```

For best-checkpoint inference across prepared inputs, use:

```bash
cd /workspace

/opt/conda/bin/python phase_3_models/unet_site_models/run_best_model_inference.py \
  --experiment fx10 \
  --fx10-input /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304 \
  --block-num 1 \
  --tile-size 224 \
  --use-int16-input-storage \
  --backend pytorch
```

Inference outputs are written under the selected checkpoint directory unless `--output-root` is supplied. Use `--checkpoint-path` for a specific `.pth` file, or let the script resolve the best checkpoint from `best_model_paths_and_validation_losses.txt`.

### Verified FX10+FX17 inference smoke test

Use this to confirm that a trained FX10+FX17 model can load and write a prediction GeoTIFF. This command runs PyTorch inference inside the container on one prepared HySpec tile:

```bash
docker exec fvc-function-container bash -lc '
cd /workspace &&
IMAGE_FOLDER=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304 &&
SENSOR_PROFILE=fx10_fx17_aug_spectral_weights \
SPECTRAL_EXPERIMENT_MODE=enhanced \
USE_INT16_INPUT_STORAGE=1 \
FVC_DETECTED_CHANNELS=290 \
FVC_OUT_CHANNELS=3 \
CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights \
INFERENCE_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights \
INFERENCE_BLOCK_NUM=1 \
INFERENCE_IMAGE_PATH="$IMAGE_FOLDER" \
INFERENCE_TILE_NAME=tiles_hyperspectral_96_r01_c01.dat \
INFERENCE_TILE_SIZE=224 \
PATCH_SIZE=224 \
INFERENCE_BACKEND=pytorch \
/opt/conda/bin/python phase_3_models/unet_site_models/inference_FVCmapping.py
'
```

Expected output:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights/inference_outputs/tiles_hyperspectral_96_r01_c01/stitched_prediction.tif
```

Check it from the host:

```bash
ls -lh /data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights/inference_outputs/tiles_hyperspectral_96_r01_c01/stitched_prediction.tif
```

For the matched-source or frozen preweights runs, change both checkpoint variables to the target directory:

```bash
CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights_mica_aug_spectral_weights
INFERENCE_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights_mica_aug_spectral_weights
```

or:

```bash
CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights_frozen
INFERENCE_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights_frozen
```

Keep `FVC_DETECTED_CHANNELS=290` for these FX10+FX17 HySpec checkpoints. Use `INFERENCE_BACKEND=pytorch` for Brev smoke tests; exported ONNX files are intended for Jetson/TensorRT conversion rather than ONNX Runtime validation in this container.

### Verified MICA transformer inference smoke test

Use this command to run PyTorch inference for the MICA transformer checkpoint on one prepared multispectral tile:

```bash
docker exec -w /workspace \
  -e SENSOR_PROFILE=mica_aug_spec_transformer \
  -e SPECTRAL_EXPERIMENT_MODE=enhanced \
  -e USE_SPECTRAL_TRANSFORMER=1 \
  -e USE_INT16_INPUT_STORAGE=1 \
  -e FVC_DETECTED_CHANNELS=10 \
  -e FVC_OUT_CHANNELS=3 \
  -e IMAGE_FOLDER_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152 \
  -e MASK_FOLDER_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152 \
  -e CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608 \
  -e INFERENCE_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608 \
  -e INFERENCE_BLOCK_NUM=1 \
  -e INFERENCE_IMAGE_PATH=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152 \
  -e INFERENCE_TILE_NAME=tiles_multispectral_96_r01_c01.dat \
  -e INFERENCE_TILE_SIZE=304 \
  -e PATCH_SIZE=304 \
  -e INFERENCE_BACKEND=pytorch \
  fvc-function-container /opt/conda/bin/python phase_3_models/unet_site_models/inference_FVCmapping.py
```

Expected output:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608/inference_outputs/tiles_multispectral_96_r01_c01/stitched_prediction.tif
```

## Whole-orthomosaic streaming inference

Use `phase_3_models/unet_site_models/inference_FVCmapping_streaming.py` for large orthomosaics. It reads one raster window, predicts that window, and writes directly into a single-band `uint8` GeoTIFF mask instead of storing every tile and the stitched output in memory. Output nodata is `255`, and valid predicted classes remain `0`, `1`, and `2`. By default it also writes a Cloud-Optimized GeoTIFF copy next to the mask using the suffix `_cog.tif`.

This command is the verified FX10+FX17 smoke test on one prepared tile. Replace `--input-raster` with a full `.dat`, `.tif`, or orthomosaic path for the whole-raster run:

```bash
docker exec fvc-function-container bash -lc '
cd /workspace &&
IMAGE_FOLDER=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304 &&
OUTPUT_MASK=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights/inference_outputs_streaming/tiles_hyperspectral_96_r01_c01_streaming.tif &&
OUTPUT_GPKG=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights/inference_outputs_streaming/tiles_hyperspectral_96_r01_c01_streaming.gpkg &&
SENSOR_PROFILE=fx10_fx17_aug_spectral_weights \
SPECTRAL_EXPERIMENT_MODE=enhanced \
USE_INT16_INPUT_STORAGE=1 \
FVC_DETECTED_CHANNELS=290 \
FVC_OUT_CHANNELS=3 \
CHECKPOINT_DIR_OVERRIDE=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights \
INFERENCE_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights \
INFERENCE_BLOCK_NUM=1 \
INFERENCE_IMAGE_PATH="$IMAGE_FOLDER/tiles_hyperspectral_96_r01_c01.dat" \
INFERENCE_TILE_SIZE=224 \
PATCH_SIZE=224 \
INFERENCE_BACKEND=pytorch \
/opt/conda/bin/python phase_3_models/unet_site_models/inference_FVCmapping_streaming.py \
  --input-raster "$IMAGE_FOLDER/tiles_hyperspectral_96_r01_c01.dat" \
  --output-mask "$OUTPUT_MASK" \
  --output-gpkg "$OUTPUT_GPKG" \
  --tile-size 224 \
  --overwrite
'
```

Use `--output-cog /path/to/output_cog.tif` to choose a custom COG path, or `--no-output-cog` to skip the COG copy. When `--output-gpkg` is set, polygon class names are automatic: the exporter reads `CLASS_*` tags from the prediction mask, falling back to `BE`, `NPV`, and `PV`. Keep `INFERENCE_BACKEND=pytorch` in the Brev container; ONNX exports are for Jetson/TensorRT deployment.

To convert an existing prediction mask to GeoPackage without rerunning inference, use:

```bash
docker exec fvc-function-container bash -lc '
cd /workspace &&
/opt/conda/bin/python phase_3_models/unet_site_models/inference_raster_to_gpkg.py \
  --input-mask /path/to/prediction_mask.tif \
  --output-gpkg /path/to/prediction_polygons.gpkg \
  --overwrite
'
```

## Export ONNX for Jetson

Use ONNX export when preparing a trained PyTorch checkpoint for Jetson/TensorRT deployment. The export step only needs the checkpoint and model configuration; it does not need to run ONNX Runtime on the Brev container. This is useful because the Jetson/TensorRT conversion should normally happen on the Jetson device or a matching JetPack/TensorRT environment.

Start the persistent Docker container with the Brev data mount:

```bash
HOST_DATA_ROOT=/data/fvc_function \
docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

The `scripts/export_mica_best_onnx_docker.sh` and `scripts/export_hyspec_best_onnx_docker.sh` wrappers can be run from the Ubuntu host or from inside `fvc-function-container`. From the host they start/use Docker automatically; inside the container they call `/opt/conda/bin/python` directly.

### MICA transformer model

For the best MICA transformer checkpoint in `MICA_aug_spec_transformer_s304_crop608`, use the wrapper:

```bash
HOST_DATA_ROOT=/data/fvc_function \
bash scripts/export_mica_best_onnx_docker.sh
```

This exports the best block-1 checkpoint to:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608/onnx_exports/block_1_epoch_116_mica_aug_spec_transformer_tile304.onnx
```

The wrapper uses `SENSOR_PROFILE=mica_aug_spec_transformer` and enables `--use-spectral-transformer`, because that checkpoint was trained with the spectral transformer architecture.

### MICA spectral-weights model

For the best non-transformer spectral-weights checkpoint in `MICA_aug_spectral_weights_s304_crop608`, use the MICA wrapper with profile overrides:

```bash
HOST_DATA_ROOT=/data/fvc_function \
MICA_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spectral_weights_s304_crop608 \
MICA_SENSOR_PROFILE=mica_aug_spectral_weights \
MICA_USE_TRANSFORMER=0 \
bash scripts/export_mica_best_onnx_docker.sh
```

This exports to:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spectral_weights_s304_crop608/onnx_exports/block_1_epoch_104_mica_aug_spectral_weights_tile304.onnx
```

Do not pass `--use-spectral-transformer` for this model. The exporter must match the training architecture, otherwise checkpoint keys will not line up with the model graph.

After export, check the artifact from the host:

```bash
ls -lh /data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug*_s304_crop608/onnx_exports/*.onnx
```

### HySpec FX10+FX17 model

For the best FX10+FX17 `s224` spectral-weights preweights checkpoint, use:

```bash
HOST_DATA_ROOT=/data/fvc_function \
bash scripts/export_hyspec_best_onnx_docker.sh
```

By default this exports from:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights
```

and writes an ONNX file under that checkpoint directory's `onnx_exports/` folder. The default HySpec export uses `SENSOR_PROFILE=fx10_fx17_aug_spectral_weights`, `tile-size=224`, `detected-channels=10`, and does not enable the spectral transformer.

To export the frozen preweights run instead:

```bash
HOST_DATA_ROOT=/data/fvc_function \
HYSPEC_CHECKPOINT_DIR=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights_frozen \
bash scripts/export_hyspec_best_onnx_docker.sh
```

## Additional reference

The sections below keep the longer Docker, Brev, GPU, preweights, monitoring, and command-reference details.

## What the Docker setup provides

- Image: `fvc_function:latest`
- Work directory in container: `/workspace`
- Project mount: current repo -> `/workspace`
- Data mount inside container: `/media/laura/8402326D023263F8`
- Python inside container: `/opt/conda/bin/python`
- GPU runtime: NVIDIA Docker device reservation
- Main Compose file: `docker-compose.gpu.yml`
- Persistent dev container name: `fvc-function-container`

The training scripts still use the original absolute dataset paths, so the container mount keeps `/media/laura/8402326D023263F8/...` visible inside Docker.

## Quick start on Brev

Use this section if you are starting from a fresh Brev instance over SSH.

### 1. SSH into Brev

```bash
ssh <your-brev-ssh-command>
```

### 2. Clone the repository

Using HTTPS:

```bash
cd /workspace
git clone https://github.com/<your-user-or-org>/fvc_function.git
cd fvc_function
```

Using SSH:

```bash
cd /workspace
git clone git@github.com:<your-user-or-org>/fvc_function.git
cd fvc_function
```

If you need a specific branch:

```bash
cd /workspace
git clone --branch <branch-name> https://github.com/<your-user-or-org>/fvc_function.git
cd fvc_function
```

If the repository is private, make sure your Brev instance has GitHub SSH keys or a GitHub token configured.

### 3. Confirm the data location

If your Brev data is already at the same path used locally, use:

```bash
ls /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001
```

If the data is somewhere else on Brev, set `HOST_DATA_ROOT` when running Docker. Example:

```bash
export HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8
ls "$HOST_DATA_ROOT/calperumResearch/site1_1_DD0001"
```

### 4. Build the image

```bash
docker compose -f docker-compose.gpu.yml build
```

### 5. Validate setup

Default data path:

```bash
docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

Custom Brev data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
  docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

### 5b. Optional: create the 304px stacked HySpec data and patch folders

Skip this if these folders already exist on the mounted data disk:

- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px`
- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_304px`
- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px`
- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px`
- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px`
- `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px`

Open a dev container:

```bash
docker compose -f docker-compose.gpu.yml run --rm fvc-dev bash
```

If using a custom Brev data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
  docker compose -f docker-compose.gpu.yml run --rm fvc-dev bash
```

Inside the container, create the `304px` FX10 and FX17 ENVI subset tiles:

```bash
cd /workspace

env CLIP_MODE=fixed256 /opt/conda/bin/python phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py \
  --sensor fx10 \
  --mosaic /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat \
  --grid /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_307.shp \
  --out-raw /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_raw_envi_304px \
  --out-subset /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px \
  --fixed-size 304 \
  --fx10-band-min 10 \
  --fx10-band-max 205

env CLIP_MODE=fixed256 /opt/conda/bin/python phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py \
  --sensor fx17 \
  --mosaic /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat \
  --grid /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX17_307.shp \
  --out-raw /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_raw_envi_304px \
  --out-subset /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_304px \
  --fixed-size 304 \
  --fx17-band-min 3 \
  --fx17-band-max 96
```

Stack FX10 + FX17 onto the aligned FX10 grid:

```bash
/opt/conda/bin/python utils/stack_fx10_fx17_tiles_envi.py \
  --fx10-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px \
  --fx17-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_304px \
  --output-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px \
  --overwrite
```

Create the matching `304px` 10 cm labels:

```bash
PYTHON_BIN=/opt/conda/bin/python \
TARGET_LAYOUT_10CM=304 \
RUN_5CM=0 \
RUN_10CM_FX10=1 \
RUN_10CM_FX17=1 \
RUN_10CM_STACK=1 \
bash scripts/downsample_site1_labels_low_offset.sh
```

If the 5 cm multispectral label source is also missing, set `RUN_5CM=1` in the command above.

Convert the Site 1 dual multispectral orthomosaic from 10-band `float32` COG reflectance to model-ready scaled `int16` ENVI:

```bash
docker exec -w /workspace fvc-function-container /opt/conda/bin/python \
  phase_1_image_processing/utils/convert_float_ortho_to_int16_envi.py \
  --input /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/imagery/orthomosaic/20220519_SASMDD0001_dual_ortho_05_cog.tif \
  --output /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/imagery/orthomosaic/20220519_SASMDD0001_dual_ortho_05_int16.dat \
  --expected-dtype float32 \
  --scale-factor 10000 \
  --nodata-out -1 \
  --interleave pixel \
  --overwrite
```

For float64 orthomosaics, use the same command with `--expected-dtype float64`.

Create the `s152` patch folders from the `304px` FX10, FX17, and stacked HySpec tiles:

```bash
ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10 \
bash scripts/prepare_site1_patch_training.sh

ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx17 \
bash scripts/prepare_site1_patch_training.sh

ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10_fx17 \
bash scripts/prepare_site1_patch_training.sh
```

Create the `s224` patch folders used by the current training sweep. These are non-overlapping `224` crops from the `304px` source, so the output folder names match `tiles_224_crop304/...`:

```bash
ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=224 PATCH_OVERLAP_PX=0 SENSOR=fx10 \
bash scripts/prepare_site1_patch_training.sh

ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=224 PATCH_OVERLAP_PX=0 SENSOR=fx17 \
bash scripts/prepare_site1_patch_training.sh

ENV_PYTHON=/opt/conda/bin/python ENV_LIB_DIR=/opt/conda/lib \
PATCH_ONLY=1 CROP_SIZE_PX=304 PATCH_SIZE_PX=224 PATCH_OVERLAP_PX=0 SENSOR=fx10_fx17 \
bash scripts/prepare_site1_patch_training.sh
```

The `s304` training profiles use the `304px` source folders directly; no patch export is needed for `s304` after the predictor and mask folders above exist.

### 6. Precheck the 224 + 304 hyperspectral sweep

Default data path:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train run --rm fvc-sensor-sweep
```

Custom Brev data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train run --rm fvc-sensor-sweep
```

### 7. Run the 224 + 304 hyperspectral sweep

One GPU:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Multiple GPUs:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Custom Brev data path plus one GPU:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### 7b. Run the full sweep from the beginning at MICA

Use this if you want to train everything from the first MICA profile, then all `s152`, `s224`, and `s304` HySpec profiles.

From the beginning with default single GPU:

```bash
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Equivalent: leave `START_AT` empty to start at the first profile in the script:

```bash
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Multi-GPU full sweep:

```bash
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=0 \
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Full sweep with Brev custom data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Full-sweep precheck only:

```bash
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train run --rm fvc-sensor-sweep
```

If you want the script to add one `_preweights` run after the full normal sweep, use:

```bash
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### 8. Optional: run senescence after training

Only run senescence profiles after the matching checkpoint folders are populated.

Inside the dev container:

```bash
docker compose -f docker-compose.gpu.yml up -d fvc-dev
docker compose -f docker-compose.gpu.yml exec fvc-dev bash
```

Then run, for example:

```bash
cd /workspace
START_AT=fx10_s224 \
PROFILE_FILTER=s224 \
CUDA_VISIBLE_DEVICES=0 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash scripts/run_senescence_profiles_in_order.sh
```

For 304px senescence only:

```bash
cd /workspace
START_AT=fx10_s304 \
PROFILE_FILTER=s304 \
CUDA_VISIBLE_DEVICES=0 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash scripts/run_senescence_profiles_in_order.sh
```

For a precheck only:

```bash
cd /workspace
START_AT=fx10_s224 \
PROFILE_FILTER=s224 \
PRECHECK_ONLY=1 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash scripts/run_senescence_profiles_in_order.sh
```

## Services

`docker-compose.gpu.yml` defines these services:

- `fvc-dev` — long-running interactive shell container.
- `fvc-validate` — runs `phase_3_models/unet_site_models/validate_setup.py`.
- `fvc-sensor-sweep` — runs `scripts/run_sensor_profiles_in_order.sh`.
- `fvc-train` — legacy validation/training service kept for compatibility.

## Brev SSH workflow

### 1. SSH into Brev

Use the SSH command from the Brev instance page:

```bash
ssh <your-brev-ssh-command>
```

### 2. Get the repository onto Brev

```bash
git clone <your-repo-url> fvc_function
cd fvc_function
```

If the repo is not on GitHub, copy it to Brev by `rsync`, `scp`, or VS Code Remote SSH.

### 3. Put the data on Brev

The scripts expect this path inside the container:

```bash
/media/laura/8402326D023263F8
```

You have two options.

#### Option A: recreate the same path on the Brev host

Put the dataset on the Brev host at:

```bash
/media/laura/8402326D023263F8
```

Then run Compose normally.

#### Option B: data is stored elsewhere on Brev

If your Brev data is under another path, pass `HOST_DATA_ROOT`.

Recommended Brev host path:

```bash
/data/fvc_function
```

The code repository stays separate at:

```bash
/home/ubuntu/projects/fvc_function
```

The expected host-side data tree starts at:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/...
```

Run with:

```bash
HOST_DATA_ROOT=/data/fvc_function \
  docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

If you deliberately store the data somewhere else, use that path as `HOST_DATA_ROOT` instead. For example:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
  docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

Inside the container, it will still appear as:

```bash
/media/laura/8402326D023263F8
```

This keeps the existing absolute paths in `run_sensor_profiles_in_order.sh` working.

## Build the Docker image

From the repository root:

```bash
docker compose -f docker-compose.gpu.yml build
```

The Docker image keeps the geospatial stack on conda-forge and installs the matched CUDA PyTorch wheel stack separately. This avoids mixing conda-forge CPU PyTorch with CUDA torchvision while preserving GDAL/rasterio/geopandas/PDAL compatibility.

## Validate the container

```bash
docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

If your data is in a different Brev host path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
  docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

## Start an interactive container

Start the long-running `fvc-dev` service first; `docker exec` only works after this container exists.

```bash
docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

On Brev with the data root staged at `/data/fvc_function`, use:

```bash
HOST_DATA_ROOT=/data/fvc_function \
  docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

Enter the container with Compose:

```bash
docker compose -f docker-compose.gpu.yml exec fvc-dev bash
```

Or enter it with a direct Docker command:

```bash
docker exec -it fvc-function-container /bin/bash
```

Use `sudo docker exec ...` only if the host requires sudo for Docker. If Docker says `No such container: fvc-function-container`, start `fvc-dev` with the `up -d` command above first.

Inside the container:

```bash
cd /workspace
```

Quick environment check:

```bash
python - <<'PY'
import torch, torchvision, rasterio
print(torch.__version__, torch.cuda.is_available())
print(torchvision.__version__)
print(rasterio.__version__)
PY
```

Validate the project configuration:

```bash
python phase_3_models/unet_site_models/validate_setup.py
```

If the data tree has not been populated yet, validation is expected to fail on paths under:

```text
/media/laura/8402326D023263F8/calperumResearch/...
```

With `HOST_DATA_ROOT=/data/fvc_function`, that path maps to this host location:

```text
/data/fvc_function/calperumResearch/...
```

Stop it when finished:

```bash
docker compose -f docker-compose.gpu.yml down
```

## GPU options

Docker exposes all GPUs by default:

```bash
NVIDIA_VISIBLE_DEVICES=all
```

PyTorch uses GPU 0 by default:

```bash
CUDA_VISIBLE_DEVICES=0
```

### One GPU

```bash
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Multiple GPUs

Example for GPUs 0 and 1:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Example for GPUs 0,1,2,3:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Example with many GPUs:

```bash
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Note: the current training script launches profiles sequentially. Multiple visible GPUs are useful only if the model code uses multiple GPUs internally, for example through `DataParallel` or distributed logic.

## Does training split tensors/model across GPUs?

Yes, but only when more than one GPU is visible to PyTorch.

The training loop already uses PyTorch `DataParallel` automatically:

```python
if torch.cuda.device_count() > 1:
  model = torch.nn.DataParallel(model)
```

That means:

- `CUDA_VISIBLE_DEVICES=0` -> one GPU is visible -> no `DataParallel`.
- `CUDA_VISIBLE_DEVICES=0,1` -> two GPUs are visible -> `DataParallel` wraps the model.
- `CUDA_VISIBLE_DEVICES=0,1,2,3` -> four GPUs are visible -> `DataParallel` wraps the model across four GPUs.

`DataParallel` splits each input batch across the visible GPUs, computes gradients on each GPU, then gathers/updates through the main GPU. It does not run different experiment profiles at the same time. The bash sweep is still sequential.

### Do we need multi-GPU?

Not necessarily.

Use one GPU when:

- the model fits in memory,
- training speed is acceptable,
- you want the simplest and most stable setup.

Use multiple GPUs when:

- one GPU is too slow,
- one GPU runs out of memory and you can increase global `BATCH_SIZE`,
- Brev provides several GPUs and you want faster per-profile training.

For this repo, one GPU is the safer default because the sweep already runs many profiles sequentially and earlier `_preweights` work hit a segfault. Multi-GPU is optional for speeding up a single profile.

### Batch size with multiple GPUs

`DataParallel` splits the batch dimension. The current default is:

```bash
BATCH_SIZE=4
```

If you expose four GPUs with `CUDA_VISIBLE_DEVICES=0,1,2,3`, each GPU may receive about one sample per batch. If you want better GPU utilization, test larger global batch sizes:

```bash
BATCH_SIZE=8 CUDA_VISIBLE_DEVICES=0,1 docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

```bash
BATCH_SIZE=16 CUDA_VISIBLE_DEVICES=0,1,2,3 docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Increase `BATCH_SIZE` only if memory allows and folds still have enough samples. If you see loader warnings about train samples being smaller than `BATCH_SIZE`, reduce it.

## Run the 224 + 304 hyperspectral sweep

The default `fvc-sensor-sweep` service uses:

```bash
START_AT=fx10_s224
RUN_HYSPEC_PREWEIGHTS=0
PRECHECK_ONLY=0
```

Run it with one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Run it with multiple GPUs:

```bash
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Run it with a Brev host data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

This runs the normal `s224` and `s304` hyperspectral profiles for:

- `fx10`
- `fx10_aug`
- `fx10_aug_spectral`
- `fx10_aug_spectral_weights`
- `fx10_aug_spec_transformer`
- `fx10_aug_spec_transformer_weights`
- `fx17`
- `fx17_aug`
- `fx17_aug_spectral`
- `fx17_aug_spectral_weights`
- `fx17_aug_spec_transformer`
- `fx17_aug_spec_transformer_weights`
- `fx10_fx17`
- `fx10_fx17_aug`
- `fx10_fx17_aug_spectral`
- `fx10_fx17_aug_spectral_weights`
- `fx10_fx17_aug_spec_transformer`
- `fx10_fx17_aug_spec_transformer_weights`

for both `s224` and `s304`.

## Preflight only

Check folders and setup without launching training:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
  docker compose -f docker-compose.gpu.yml --profile train run --rm fvc-sensor-sweep
```

With Brev host data:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
  docker compose -f docker-compose.gpu.yml --profile train run --rm fvc-sensor-sweep
```

## Run with best preweights at the end

By default, the Docker sweep disables preweights:

```bash
RUN_HYSPEC_PREWEIGHTS=0
```

To run the normal sweep and then one preweights run using the best completed HySpec profile:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

To run preweights for all completed HySpec profiles:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=all \
MICA_PREWEIGHTS_SOURCE_MODE=best \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Caution: a previous host run segfaulted during a `_preweights` profile. If you only want the normal `s224` and `s304` models first, keep `RUN_HYSPEC_PREWEIGHTS=0`.

## Pretrained-weights command examples

The sensor sweep can run a second `_preweights` training pass after normal HySpec profiles finish. This is controlled by these environment variables:

- `RUN_HYSPEC_PREWEIGHTS=1` — enable preweights runs.
- `RUN_HYSPEC_PREWEIGHTS=0` — disable preweights runs.
- `HYSPEC_PREWEIGHTS_MODE=best` — run preweights only for the best completed HySpec profile.
- `HYSPEC_PREWEIGHTS_MODE=all` — run preweights for all completed HySpec profiles.
- `MICA_PREWEIGHTS_SOURCE_MODE=best` — choose the best completed MICA checkpoint source by average best-validation MIoU.
- `MICA_PREWEIGHTS_SOURCE_MODE=matching` — use the MICA checkpoint source matching the profile type.
- `HYSPEC_PRETRAINED_WEIGHTS_PATH=<path>` — force a specific pretrained checkpoint directory or checkpoint file.
- `HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1` — fail if pretrained weights cannot be loaded.
- `HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0` — fine-tune loaded weights.
- `HYSPEC_FREEZE_PRETRAINED_WEIGHTS=1` — freeze loaded compatible weights.

### 224 + 304 sweep, then best preweights run

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Full MICA + HySpec sweep, then best preweights run

```bash
START_AT=mica_s304_crop608 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Run preweights for all completed HySpec profiles

This can be much longer because it may add one `_preweights` run per completed HySpec profile.

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=all \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Force a specific MICA pretrained checkpoint directory

Use this when you already know which MICA checkpoint source should initialize the HySpec preweights run.

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_PATH=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_s304_crop608 \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Force a specific MICA checkpoint file

Use a specific `.pth` file if you do not want the script to choose the best/latest block checkpoint from a directory.

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_PATH=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_s304_crop608/block_1_epoch_120.pth \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Freeze pretrained weights

Use this if you want the compatible pretrained layers loaded and frozen while training only the remaining trainable parameters.

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=1 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Multi-GPU preweights run

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Brev custom data path with preweights

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

### Direct command inside `fvc-dev`

If you are already inside the dev container:

```bash
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
HYSPEC_PRETRAINED_WEIGHTS_REQUIRED=1 \
HYSPEC_FREEZE_PRETRAINED_WEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash /workspace/scripts/run_sensor_profiles_in_order.sh
```

### Direct Docker preweights path mapping

When the dev container is started with:

```bash
HOST_DATA_ROOT=/data/fvc_function docker compose -f docker-compose.gpu.yml up -d fvc-dev
```

the model output path inside Docker:

```text
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights
```

is written on the host at:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights
```

The pretrained MICA source path inside Docker:

```text
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608
```

must exist on the host at:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608
```

For this Docker workflow, replace host-local paths from previous runs as follows:

- `/home/laura/Documents/code/fvc_function` -> `/workspace`
- `/home/laura/.local/share/mamba/envs/fvc_function/bin/python` -> `/opt/conda/bin/python`
- `/home/laura/.local/share/mamba/envs/fvc_function/lib` -> `/opt/conda/lib`
- `/home/laura/Documents/code/fvc_function/phase_3_models/unet_site_models/train_only_tiles.txt` -> `/workspace/phase_3_models/unet_site_models/train_only_tiles.txt`

The raw or imported data may be staged on the host under:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/inputs/data/medium
```

The training command itself reads the exported predictor and mask folders, for example:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/...
/data/fvc_function/calperumResearch/site1_1_DD0001/inputs/masks/tiles_224_crop304/...
```

For the direct FX10+FX17 215-trim 152 px spectral-transformer weighted preweights run inside `fvc-dev`, use the checked-in helper instead of pasting the full environment block.

The helper supports these pretrained-source experiments through `PREWEIGHTS_EXPERIMENT`:

- `matched_source` uses `MICA_aug_spectral_weights_s304_crop608` and writes to `FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights_mica_aug_spectral_weights` by default.
- `transformer_source` uses `MICA_aug_spec_transformer_s304_crop608` and writes to `FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights` by default.
- `transformer_shadow_aug_source` uses the three-class `MICA_aug_spec_transformer_s304_crop608_shadow_aug` checkpoint and writes to `FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights_mica_shadow_aug` by default.

For FX10+FX17 hyperspectral transfer, prefer `transformer_source` unless you are explicitly testing the shadow-transfer variant. The MICA shadow-augmentation checkpoint improves the MICA/multispectral shadow case, but on tile `tiles_hyperspectral_96_r01_c01` it over-expanded NPV after transfer to FX10+FX17: original preweights `OA=0.8780`, `NPV F1=0.3115`; shadow-preweights `OA=0.8069`, `NPV F1=0.2438`. This suggests the shadow method should stay MICA-specific for now rather than being the default hyperspectral pretraining source.

Run the matched-source experiment:

```bash
cd /workspace
PREWEIGHTS_EXPERIMENT=matched_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

Run the transformer-source experiment:

```bash
cd /workspace
PREWEIGHTS_EXPERIMENT=transformer_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

Run the transformer-source experiment initialized from the shadow-augmentation MICA model:

```bash
cd /workspace
PREWEIGHTS_EXPERIMENT=transformer_shadow_aug_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
```

From the host, launch the matched-source experiment in the existing dev container with:

```bash
docker exec -d fvc-function-container bash -lc '
cd /workspace &&
PREWEIGHTS_EXPERIMENT=matched_source \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_fx10_fx17_s152_preweights_direct.sh
'
```

The helper writes logs under `logs/sensor_profile_runs/` and prints the chosen pretrained source, checkpoint output directory, and augmentation directory before training starts. With `HOST_DATA_ROOT=/data/fvc_function`, the matched-source output path inside Docker:

```text
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights_mica_aug_spectral_weights
```

is written on the host at:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights_mica_aug_spectral_weights
```

The transformer-source output path inside Docker:

```text
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights
```

is written on the host at:

```text
/data/fvc_function/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152_preweights
```

For this FX10+FX17 215-trim 152 px dataset, the helper defaults `FIXED_TEST_TILE_COUNT=3` because train-only tile protection can leave only three candidate test tiles in a fold.

## Direct command inside `fvc-dev`

If you are already inside the `fvc-dev` container, you can run the training scripts directly with environment variables:

```bash
export PYTHONPATH=/workspace
CUDA_VISIBLE_DEVICES=<gpu_ids> \
START_AT=<profile_name> \
RUN_HYSPEC_PREWEIGHTS=<0_or_1> \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash /workspace/scripts/run_sensor_profiles_in_order.sh
```

In this project, `START_AT` replaces the explicit config file. It selects the first profile in the ordered sensor sweep. `CUDA_VISIBLE_DEVICES` selects GPUs; there is no separate positional GPU-count argument.

Normal 224 + 304 sweep:

```bash
export PYTHONPATH=/workspace

START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash /workspace/scripts/run_sensor_profiles_in_order.sh
```

Preflight only:

```bash
export PYTHONPATH=/workspace

START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
PRECHECK_ONLY=1 \
CUDA_VISIBLE_DEVICES=0 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash /workspace/scripts/run_sensor_profiles_in_order.sh
```

Best preweights mode:

```bash
export PYTHONPATH=/workspace

START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=1 \
HYSPEC_PREWEIGHTS_MODE=best \
MICA_PREWEIGHTS_SOURCE_MODE=best \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 \
ENV_PYTHON=/opt/conda/bin/python \
ENV_LIB_DIR=/opt/conda/lib \
bash /workspace/scripts/run_sensor_profiles_in_order.sh
```

## Useful monitoring commands

Find the latest run logs:

```bash
ls -td logs/sensor_profile_runs/* | head
```

Tail the latest active log:

```bash
logdir=$(ls -td logs/sensor_profile_runs/* | head -n 1)
latest=$(find "$logdir" -maxdepth 1 -name '*.log' ! -name '*.fault.log' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)
tail -f "$latest"
```

Check running training processes inside the container:

```bash
pgrep -af 'run_sensor_profiles_in_order.sh|main_site_specific_models.py'
```

Check GPU use:

```bash
nvidia-smi
```

## Avoid clobbering outputs

Do not run the same sweep on the host and in Brev/Docker against the same output folders at the same time.

Default output root:

```bash
/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium
```

If you want a separate Brev output root, pass `OUTPUT_ROOT`:

```bash
OUTPUT_ROOT=/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium_brev \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

## Quick command summary

Build:

```bash
docker compose -f docker-compose.gpu.yml build
```

Validate:

```bash
docker compose -f docker-compose.gpu.yml run --rm fvc-validate
```

Open dev container:

```bash
HOST_DATA_ROOT=/data/fvc_function docker compose -f docker-compose.gpu.yml up -d fvc-dev
docker exec -it fvc-function-container /bin/bash
```

Equivalent Compose entry command:

```bash
docker compose -f docker-compose.gpu.yml exec fvc-dev bash
```

Run 224 + 304 normal sweep:

```bash
START_AT=fx10_s224 RUN_HYSPEC_PREWEIGHTS=0 CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```

Run on Brev with custom host data path:

```bash
HOST_DATA_ROOT=/workspace/data_disk/8402326D023263F8 \
START_AT=fx10_s224 \
RUN_HYSPEC_PREWEIGHTS=0 \
CUDA_VISIBLE_DEVICES=0 \
  docker compose -f docker-compose.gpu.yml --profile train up fvc-sensor-sweep
```
