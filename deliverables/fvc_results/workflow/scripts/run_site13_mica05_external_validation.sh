#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"

# The unnamed reference has the exact CRS, transform and extent of tile 2.
env \
  IMAGE_DIR="${IMAGE_DIR:-${DATA_MODEL_ROOT}/predictors/site2_SASMDD0013/mica_05/tiles_multispectral_int16_envi_608px}" \
  MASK_DIR="${MASK_DIR:-${DATA_MODEL_ROOT}/annotation_site2_SASMDD0013/composites_mica_5cm/mica05_labels}" \
  MASK_TILE_MAP='{"composite_draft_labels/composite_draft_labels.tif":"2"}' \
  CHECKPOINT_PATH="${CHECKPOINT_PATH:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/before/MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth}" \
  PRED_DIR="${PRED_DIR:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/site13_mica05_external_validation}" \
  TILE_SIZE=304 \
  bash "${ROOT}/scripts/run_site13_mica10_external_validation.sh"
