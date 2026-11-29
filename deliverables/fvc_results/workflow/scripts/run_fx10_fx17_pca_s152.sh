#!/usr/bin/env bash
# =============================================================================
# PCA band-reduction experiment: train the fx10_fx17_215_trim s152
# spec-transformer-weights variant on PCA-compressed FX10+FX17 inputs
# (3 or 10 components) using the SAME 152_crop304_ov76 patch footprints and
# 10 cm majority-vote masks as the full 296-band hyperspectral baseline.
#
# Inputs are Float32 PCA-score tiles clipped from the notebook orthos with
# phase_1_image_processing/utils/clip_mica10_to_reference_patch_grid.py
# (OUTPUT_TYPE=Float32 NODATA=0 OUTPUT_PREFIX=tiles_hyperspectral).
#
# Usage:
#   PCA_COMPONENTS=3  PRECHECK_ONLY=1 bash scripts/run_fx10_fx17_pca_s152.sh
#   PCA_COMPONENTS=3  bash scripts/run_fx10_fx17_pca_s152.sh
#   PCA_COMPONENTS=10 bash scripts/run_fx10_fx17_pca_s152.sh
#   PCA_COMPONENTS=3 SPECTRAL_EMBED_DIM=32 bash scripts/run_fx10_fx17_pca_s152.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-/home/laura/.local/share/mamba/envs/fvc_function}"
ENV_PYTHON="${ENV_PYTHON:-${ENV_PREFIX}/bin/python}"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt"

PCA_COMPONENTS="${PCA_COMPONENTS:-3}"
case "${PCA_COMPONENTS}" in
  3|10) ;;
  *) echo "PCA_COMPONENTS must be 3 or 10, got ${PCA_COMPONENTS}" >&2; exit 1 ;;
esac
MODEL_VARIANT="${MODEL_VARIANT:-}"
MODEL_ARCHITECTURE="${MODEL_ARCHITECTURE:-unet}"
USE_PROFILE_CRITERION="${USE_PROFILE_CRITERION:-0}"
SENSOR_PROFILE="${SENSOR_PROFILE:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-enhanced}"
USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER:-1}"
CLASS_WEIGHTS="${CLASS_WEIGHTS-1,2,1}"
FVC_DETECTED_CHANNELS="${FVC_DETECTED_CHANNELS:-${PCA_COMPONENTS}}"

DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
SPECTRAL_EMBED_DIM="${SPECTRAL_EMBED_DIM:-64}"
if [[ ! "${SPECTRAL_EMBED_DIM}" =~ ^[0-9]+$ ]] || (( SPECTRAL_EMBED_DIM < 2 || SPECTRAL_EMBED_DIM % 2 != 0 )); then
  echo "SPECTRAL_EMBED_DIM must be an even integer >= 2, got ${SPECTRAL_EMBED_DIM}" >&2
  exit 1
fi
embedding_suffix=""
if [[ "${SPECTRAL_EMBED_DIM}" != "64" ]]; then
  embedding_suffix="_embed${SPECTRAL_EMBED_DIM}"
fi
VARIANT="${VARIANT:-FX10_FX17_215_trim_pca${PCA_COMPONENTS}_aug_spec_transformer_weights_s152${embedding_suffix}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium}"
CHECKPOINT_DIR="${CHECKPOINT_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}}"
AUG_DIR="${AUG_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}/aug}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/sensor_profile_runs/${VARIANT}_${RUN_STAMP}}"
LOG_FILE="${LOG_DIR}/${VARIANT}.log"
FAULT_LOG="${LOG_DIR}/${VARIANT}.fault.log"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

PCA_IMAGE_DIR="${IMAGE_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca${PCA_COMPONENTS}_envi_152_crop304_ov76}"
PCA_MASK_DIR="${MASK_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"

# Pillow bundles a libjpeg without the 12-bit symbols the env's libtiff needs,
# and torch pulls in an older libstdc++; preload the env copies of both.
export LD_PRELOAD="${ENV_PREFIX}/lib/libstdc++.so.6 ${ENV_PREFIX}/lib/libjpeg.so.8${LD_PRELOAD:+ ${LD_PRELOAD}}"

require_file() {
  if [[ ! -f "$1" ]]; then echo "Missing $2: $1" >&2; exit 1; fi
}

require_nonempty_dir() {
  local path="$1" label="$2" pattern="$3" matches=()
  shopt -s nullglob; matches=("${path}"/${pattern}); shopt -u nullglob
  if [[ ! -d "${path}" ]]; then echo "Missing ${label}: ${path}" >&2; exit 1; fi
  if [[ ${#matches[@]} -eq 0 ]]; then echo "${label} has no ${pattern} entries: ${path}" >&2; exit 1; fi
}

echo "Running preflight for ${VARIANT} (${FVC_DETECTED_CHANNELS}-channel input)..."
require_file "${TRAIN_SCRIPT}" "training script"
require_file "${TRAIN_ONLY_FILE}" "train-only tile list"
require_file "${ENV_PYTHON}" "Python interpreter"
require_nonempty_dir "${PCA_IMAGE_DIR}" "PCA${PCA_COMPONENTS} image folder" "*.dat"
require_nonempty_dir "${PCA_MASK_DIR}" "mask folder" "*.tif"
mkdir -p "${CHECKPOINT_DIR}" "${AUG_DIR}" "${LOG_DIR}"

echo "Variant:        ${VARIANT}"
echo "Sensor profile: ${SENSOR_PROFILE}"
echo "Architecture:   ${MODEL_ARCHITECTURE}"
echo "Profile loss:   ${USE_PROFILE_CRITERION}"
echo "Input channels: ${FVC_DETECTED_CHANNELS}"
echo "Adapter/transformer width (if enabled): ${SPECTRAL_EMBED_DIM}"
echo "Image dir:      ${PCA_IMAGE_DIR}"
echo "Mask dir:       ${PCA_MASK_DIR}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Log file:       ${LOG_FILE}"
echo "Preflight checks passed."

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching training."
  exit 0
fi

echo "==== [${VARIANT}] $(date --iso-8601=seconds) ====" | tee -a "${LOG_FILE}"

(
  cd "${ROOT}"
  env \
    PYTHONUNBUFFERED=1 \
    ENABLE_FAULTHANDLER=1 \
    FAULT_LOG="${FAULT_LOG}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    MP_START_METHOD="${MP_START_METHOD:-forkserver}" \
    TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}" \
    AUTO_EVAL_SINGLE_PROCESS="${AUTO_EVAL_SINGLE_PROCESS:-1}" \
    USE_ONE_CYCLE="${USE_ONE_CYCLE:-1}" \
    AUTO_BALANCE_BLOCKS="${AUTO_BALANCE_BLOCKS:-1}" \
    BLOCK_BALANCE_MAX_DIFF="${BLOCK_BALANCE_MAX_DIFF:-1}" \
    PATCH_SIZE="${PATCH_SIZE:-0}" \
    NUM_EPOCHS="${NUM_EPOCHS:-120}" \
    USE_INT16_INPUT_STORAGE=0 \
    AUTO_SCALE_FLOAT_REFLECTANCE=0 \
    DISABLE_SUBSAMPLING="${DISABLE_SUBSAMPLING:-1}" \
    GROUP_SPLIT_BY_TILE_ID="${GROUP_SPLIT_BY_TILE_ID:-1}" \
    FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-8}" \
    FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-3}" \
    FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-4}" \
    SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
    TRAIN_ONLY_TILE_IDS_FILE="${TRAIN_ONLY_TILE_IDS_FILE:-${TRAIN_ONLY_FILE}}" \
    AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY="${AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY:-0}" \
    USE_AUGMENTED_DATA=1 \
    NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE:-1}" \
    ENABLE_SHADOW_ROBUST_AUGMENTATION="${ENABLE_SHADOW_ROBUST_AUGMENTATION:-0}" \
    REGENERATE_AUG="${REGENERATE_AUG:-1}" \
    REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-0}" \
    AUG_DIR_OVERRIDE="${AUG_DIR}" \
    IMAGE_FOLDER_OVERRIDE="${PCA_IMAGE_DIR}" \
    MASK_FOLDER_OVERRIDE="${PCA_MASK_DIR}" \
    SENSOR_PROFILE="${SENSOR_PROFILE}" \
    MODEL_VARIANT="${MODEL_VARIANT}" \
    MODEL_ARCHITECTURE="${MODEL_ARCHITECTURE}" \
    USE_PROFILE_CRITERION="${USE_PROFILE_CRITERION}" \
    SPECTRAL_EMBED_DIM="${SPECTRAL_EMBED_DIM}" \
    CHECKPOINT_DIR_OVERRIDE="${CHECKPOINT_DIR}" \
    SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE}" \
    USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER}" \
    CLASS_WEIGHTS="${CLASS_WEIGHTS}" \
    FVC_DETECTED_CHANNELS="${FVC_DETECTED_CHANNELS}" \
    FVC_OUT_CHANNELS="${FVC_OUT_CHANNELS:-3}" \
    BAND_OPTION="${BAND_OPTION:-all}" \
    "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
) 2>&1 | tee -a "${LOG_FILE}"
