#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
PYTHON="${PYTHON:-python}"
SOURCE_DIR="${SOURCE_DIR:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
MASK_DIR="${MASK_DIR:-${DATA_MODEL_ROOT}/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"
SPLIT_ROOT="${SPLIT_ROOT:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca10_train_only_envi_152_crop304_ov76}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/fx10_fx17_random_forest_train_only}"
FOLDS="${FOLDS:-0 1 2}"

"${PYTHON}" "${SCRIPT_DIR}/run_random_forest_baseline.py" \
  --image-dir "${SOURCE_DIR}" \
  --mask-dir "${MASK_DIR}" \
  --split-root "${SPLIT_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --folds ${FOLDS} \
  --trees "${TREES:-300}" \
  --max-features "${MAX_FEATURES:-sqrt}" \
  --min-samples-leaf "${MIN_SAMPLES_LEAF:-2}" \
  --max-samples-per-class "${MAX_SAMPLES_PER_CLASS:-50000}" \
  --prediction-batch-size "${PREDICTION_BATCH_SIZE:-200000}" \
  --seed "${SEED:-42}" \
  --jobs "${JOBS:--1}"
