#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
ANNOTATIONS="${DATA_MODEL_ROOT}/annotation_site2_SASMDD0013"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/site13_msavi_offset_005_external_validation}"
mkdir -p "${OUTPUT_ROOT}"

export MASK_GLOB='*.tif'
export REFERENCE_PROVENANCE="Vector-derived vegetation and MSAVI-threshold BE (offset 0.05); user confirmed all classes manually reviewed and offset chosen independently of model predictions."

for resolution in 05 10; do
  if [[ "${resolution}" == 05 ]]; then
    mask_dir="${ANNOTATIONS}/composites_mica_5cm/mica05_labels/msavi_offset_005"
    export MASK_TILE_MAP='{"SASMDD0013_20240310_mica05_tiles2_fvc_msavi.tif":"2","SASMDD0013_20240310_mica05_tiles4_fvc_msavi.tif":"4","SASMDD0013_20240310_mica05_tiles7_fvc_msavi.tif":"7","SASMDD0013_20240310_mica05_tiles8_fvc_msavi.tif":"8","SASMDD0013_20240310_mica05_tiles15_fvc_msavi.tif":"15"}'
    image_dir="${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/mica_05/tiles_multispectral_int16_envi_608px"
    checkpoint="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/before/MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth"
    tile_size=304
  else
    mask_dir="${ANNOTATIONS}/composites_mica_5cm/mica05_labels/msavi_offset_005/downsample_10cm_mode_mica_304px"
    export MASK_TILE_MAP='{}'
    image_dir="${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/mica_10/tiles_multispectral_int16_envi_304px"
    checkpoint="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/MICA_10cm_aug_spec_transformer_weights_s152_crop304_robust/block_2_epoch_116.pth"
    tile_size=152
  fi
  env MASK_DIR="${mask_dir}" IMAGE_DIR="${image_dir}" CHECKPOINT_PATH="${checkpoint}" \
    TILE_SIZE="${tile_size}" \
    PRED_DIR="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/site13_mica${resolution}_external_validation" \
    OUTPUT_CSV="${OUTPUT_ROOT}/mica${resolution}_metrics.csv" \
    bash "${ROOT}/scripts/run_site13_mica10_external_validation.sh"
done

TILE_LIST="${OUTPUT_ROOT}/selected_hyperspectral_tiles.txt"
printf 'tiles_hyperspectral_%s.dat\n' 2 4 7 8 15 > "${TILE_LIST}"
for tile_size in 152 304; do
  if [[ "${tile_size}" == 152 ]]; then
    checkpoint="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/block_1_epoch_67.pth"
    output_name=hyspec10
  else
    checkpoint="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s304/block_2_epoch_96.pth"
    output_name=hyspec10_s304
  fi
env \
  IMAGE_DIR="${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/hyspec/FX10_FX17_215_trim_envi_304px" \
  IMAGE_FOLDER_OVERRIDE="${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/hyspec/FX10_FX17_215_trim_envi_304px" \
  MASK_DIR="${ANNOTATIONS}/composites_hyspec_10cm/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304" \
  MASK_TILE_MAP='{}' \
  EXCLUDE_PREDICTOR_NODATA=1 \
  CHECKPOINT_PATH="${checkpoint}" \
  PRED_DIR="${OUTPUT_ROOT}/${output_name}_predictions" TILE_LIST="${TILE_LIST}" \
  OUTPUT_CSV="${OUTPUT_ROOT}/${output_name}_metrics.csv" \
  SENSOR_PROFILE="fx10_fx17_215_trim_aug_spec_transformer_weights_s${tile_size}" \
  MODEL_VARIANT= MODEL_ARCHITECTURE=unet \
  CHANNELS=296 TILE_SIZE="${tile_size}" SPECTRAL_EMBED_DIM=32 \
  FVC_CLASS_LABELS=BE=0,NPV=1,PV=2 CLASS_LABELS=BE:0,NPV:1,PV:2 \
  INFERENCE_DARK_MASK_THRESHOLD=0 AUTO_ALIGN_INFERENCE_RESOLUTION=0 \
  bash "${ROOT}/scripts/run_site2_external_validation.sh"
done
