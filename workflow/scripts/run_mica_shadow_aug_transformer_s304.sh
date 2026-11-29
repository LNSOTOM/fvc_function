#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt"

if [[ -z "${ENV_PYTHON:-}" ]]; then
  if [[ -x /opt/conda/bin/python ]]; then
    ENV_PYTHON=/opt/conda/bin/python
  else
    ENV_PYTHON=${PYTHON_BIN}
  fi
fi

VARIANT="MICA_aug_spec_transformer_s304_crop608_robust"
OUTPUT_ROOT="${OUTPUT_ROOT:-${FVC_SITE_SITE1}/outputs_ecosystems/medium}"
CHECKPOINT_DIR="${CHECKPOINT_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}}"
AUG_DIR="${AUG_DIR_OVERRIDE:-${OUTPUT_ROOT}/${VARIANT}/aug}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/sensor_profile_runs/${VARIANT}_${RUN_STAMP}}"
LOG_FILE="${LOG_DIR}/${VARIANT}.log"
FAULT_LOG="${LOG_DIR}/${VARIANT}.fault.log"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

MICA_IMAGE_DIR="${IMAGE_FOLDER_OVERRIDE:-${FVC_SITE_SITE1}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152}"
MICA_MASK_DIR="${MASK_FOLDER_OVERRIDE:-${FVC_SITE_SITE1}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

require_nonempty_dir() {
  local path="$1"
  local label="$2"
  local pattern="$3"
  local matches=()
  shopt -s nullglob
  matches=("${path}"/${pattern})
  shopt -u nullglob

  if [[ ! -d "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "${label} exists but has no ${pattern} entries: ${path}" >&2
    exit 1
  fi
}

preflight_checks() {
  echo "Running preflight for ${VARIANT} shadow-robust augmentation experiment..."
  require_file "${TRAIN_SCRIPT}" "training script"
  require_file "${TRAIN_ONLY_FILE}" "train-only tile list"
  require_file "${ENV_PYTHON}" "Python interpreter"
  require_nonempty_dir "${MICA_IMAGE_DIR}" "MICA image folder" "*.dat"
  require_nonempty_dir "${MICA_MASK_DIR}" "MICA mask folder" "*.tif"
  mkdir -p "${CHECKPOINT_DIR}" "${AUG_DIR}" "${LOG_DIR}"

  echo "Variant: ${VARIANT}"
  echo "Sensor profile: mica_aug_spec_transformer"
  echo "Checkpoint dir: ${CHECKPOINT_DIR}"
  echo "Augmentation dir: ${AUG_DIR}"
  echo "Image dir: ${MICA_IMAGE_DIR}"
  echo "Mask dir: ${MICA_MASK_DIR}"
  echo "Python: ${ENV_PYTHON}"
  echo "Preflight checks passed."
}

preflight_checks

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
    ENABLE_SHADOW_ROBUST_AUGMENTATION=1 \
    FORCE_SHADOW_ROBUST_AUGMENTATION="${FORCE_SHADOW_ROBUST_AUGMENTATION:-0}" \
    REGENERATE_AUG="${REGENERATE_AUG:-1}" \
    REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-0}" \
    AUG_DIR_OVERRIDE="${AUG_DIR}" \
    IMAGE_FOLDER_OVERRIDE="${MICA_IMAGE_DIR}" \
    MASK_FOLDER_OVERRIDE="${MICA_MASK_DIR}" \
    SENSOR_PROFILE=mica_aug_spec_transformer \
    CHECKPOINT_DIR_OVERRIDE="${CHECKPOINT_DIR}" \
    SPECTRAL_EXPERIMENT_MODE=enhanced \
    USE_SPECTRAL_TRANSFORMER=1 \
    FVC_DETECTED_CHANNELS="${FVC_DETECTED_CHANNELS:-10}" \
    FVC_OUT_CHANNELS="${FVC_OUT_CHANNELS:-3}" \
    BAND_OPTION="${BAND_OPTION:-all}" \
    "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
) 2>&1 | tee -a "${LOG_FILE}"