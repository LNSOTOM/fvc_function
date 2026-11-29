#!/usr/bin/env bash
# =============================================================================
# Resolution-control experiment: retrain the chapter's best MICA variant
# (mica_aug_spec_transformer_weights, shadow-robust aug) on MICA resampled to
# 10 cm, using the SAME patch footprints and masks as the hyperspectral
# FX10_FX17_215_trim s152 model. This isolates spatial resolution as the
# variable when comparing multispectral vs hyperspectral performance.
#
# Inputs default to the local data_model copies:
#   images: MICA 10 cm tiles clipped onto the hyspec/mask 152_crop304_ov76 grid
#           (phase_1_image_processing/utils/clip_mica10_to_reference_patch_grid.py)
#   masks:  10 cm majority-vote masks (multispectral-named symlinks)
#
# Usage:
#   PRECHECK_ONLY=1 bash scripts/run_mica10_s152_resolution_control.sh
#   bash scripts/run_mica10_s152_resolution_control.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-/home/laura/.local/share/mamba/envs/fvc_function}"
ENV_PYTHON="${ENV_PYTHON:-${ENV_PREFIX}/bin/python}"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt"

DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
VARIANT="${VARIANT:-MICA_10cm_aug_spec_transformer_weights_s152_crop304_robust}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium}"
CHECKPOINT_DIR="${CHECKPOINT_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}}"
AUG_DIR="${AUG_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}/aug}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/sensor_profile_runs/${VARIANT}_${RUN_STAMP}}"
LOG_FILE="${LOG_DIR}/${VARIANT}.log"
FAULT_LOG="${LOG_DIR}/${VARIANT}.fault.log"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

MICA_IMAGE_DIR="${IMAGE_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/predictors/mica_10/tiles_multispectral_int16_envi_152_crop304_ov76}"
MICA_MASK_DIR="${MASK_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_multispec_from_5cm_152_crop304_ov76_mica10}"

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

echo "Running preflight for ${VARIANT} (MICA 10 cm resolution-control)..."
require_file "${TRAIN_SCRIPT}" "training script"
require_file "${TRAIN_ONLY_FILE}" "train-only tile list"
require_file "${ENV_PYTHON}" "Python interpreter"
require_nonempty_dir "${MICA_IMAGE_DIR}" "MICA 10 cm image folder" "*.dat"
require_nonempty_dir "${MICA_MASK_DIR}" "MICA 10 cm mask folder" "*.tif"
mkdir -p "${CHECKPOINT_DIR}" "${AUG_DIR}" "${LOG_DIR}"

echo "Variant:        ${VARIANT}"
echo "Sensor profile: mica_aug_spec_transformer_weights"
echo "Image dir:      ${MICA_IMAGE_DIR}"
echo "Mask dir:       ${MICA_MASK_DIR}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Aug dir:        ${AUG_DIR}"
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
    USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE:-1}" \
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
    ENABLE_SHADOW_ROBUST_AUGMENTATION="${ENABLE_SHADOW_ROBUST_AUGMENTATION:-1}" \
    FORCE_SHADOW_ROBUST_AUGMENTATION="${FORCE_SHADOW_ROBUST_AUGMENTATION:-0}" \
    REGENERATE_AUG="${REGENERATE_AUG:-1}" \
    REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-0}" \
    AUG_DIR_OVERRIDE="${AUG_DIR}" \
    IMAGE_FOLDER_OVERRIDE="${MICA_IMAGE_DIR}" \
    MASK_FOLDER_OVERRIDE="${MICA_MASK_DIR}" \
    SENSOR_PROFILE=mica_aug_spec_transformer_weights \
    CHECKPOINT_DIR_OVERRIDE="${CHECKPOINT_DIR}" \
    SPECTRAL_EXPERIMENT_MODE=enhanced \
    USE_SPECTRAL_TRANSFORMER=1 \
    CLASS_WEIGHTS="${CLASS_WEIGHTS:-1,2,1}" \
    FVC_DETECTED_CHANNELS="${FVC_DETECTED_CHANNELS:-10}" \
    FVC_OUT_CHANNELS="${FVC_OUT_CHANNELS:-3}" \
    BAND_OPTION="${BAND_OPTION:-all}" \
    "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
) 2>&1 | tee -a "${LOG_FILE}"
