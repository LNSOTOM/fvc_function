#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
MODEL_ROOT="${DATA_MODEL_ROOT}/outputs_ecosystems/medium/MICA_10cm_aug_spec_transformer_weights_s152_crop304_robust"
PRED_DIR="${PRED_DIR:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/site13_mica10_external_validation}"
mkdir -p "${PRED_DIR}"

# These five tiles were supplied for external evaluation, not chosen by model performance.
TILE_LIST="${PRED_DIR}/selected_external_tiles.txt"
printf 'tiles_multispectral_%s.dat\n' 2 4 7 8 15 > "${TILE_LIST}"

env \
  IMAGE_DIR="${IMAGE_DIR:-${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/mica_10/tiles_multispectral_int16_envi_304px}" \
  MASK_DIR="${MASK_DIR:-${DATA_MODEL_ROOT}/annotation_site2_SASMDD0013/composites_mica_10cm/five_multispectral_draft_masks_10cm}" \
  CHECKPOINT_PATH="${CHECKPOINT_PATH:-${MODEL_ROOT}/block_2_epoch_116.pth}" \
  PRED_DIR="${PRED_DIR}" \
  TILE_LIST="${TILE_LIST}" \
  SENSOR_PROFILE=mica_aug_spec_transformer_weights \
  MODEL_VARIANT= MODEL_ARCHITECTURE=unet \
  IMAGE_FOLDER_OVERRIDE="${IMAGE_DIR:-${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/mica_10/tiles_multispectral_int16_envi_304px}" \
  CHANNELS=10 TILE_SIZE="${TILE_SIZE:-152}" SPECTRAL_EMBED_DIM=64 \
  FVC_CLASS_LABELS=BE=0,NPV=1,PV=2 CLASS_LABELS=BE:0,NPV:1,PV:2 \
  INFERENCE_DARK_MASK_THRESHOLD=0 \
  AUTO_ALIGN_INFERENCE_RESOLUTION=0 \
  REFERENCE_PROVENANCE="${REFERENCE_PROVENANCE:-User confirmed all five masks manually corrected and verified; original draft README files are outdated.}" \
  bash "${ROOT}/scripts/run_site2_external_validation.sh"
