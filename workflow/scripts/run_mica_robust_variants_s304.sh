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

OUTPUT_ROOT="${OUTPUT_ROOT:-${FVC_SITE_SITE1}/outputs_ecosystems/medium}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/sensor_profile_runs/mica_robust_variants_s304_crop608_${RUN_STAMP}}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
PROFILE_FILTER="${PROFILE_FILTER:-}"
START_AT="${START_AT:-}"
_start_running=0

reset_start_state() {
  if [[ -z "${START_AT}" ]]; then
    _start_running=1
  else
    _start_running=0
  fi
}

reset_start_state

MICA_IMAGE_DIR="${IMAGE_FOLDER_OVERRIDE:-${FVC_SITE_SITE1}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152}"
MICA_MASK_DIR="${MASK_FOLDER_OVERRIDE:-${FVC_SITE_SITE1}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152}"

ROBUST_VARIANTS=(
  "MICA_aug_s304_crop608_robust|mica_aug|no_spectral|0|0|1"
  "MICA_aug_spectral_s304_crop608_robust|mica_aug_spectral|enhanced|0|0|0"
  "MICA_aug_spectral_weights_s304_crop608_robust|mica_aug_spectral_weights|enhanced|0|1|0"
  "MICA_aug_spec_transformer_s304_crop608_robust|mica_aug_spec_transformer|enhanced|1|0|0"
  "MICA_aug_spec_transformer_weights_s304_crop608_robust|mica_aug_spec_transformer_weights|enhanced|1|1|0"
)

SHARED_AUG_VARIANT="MICA_aug_s304_crop608_robust"
SHARED_AUG_DIR="${OUTPUT_ROOT}/${SHARED_AUG_VARIANT}/aug"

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

should_run_variant() {
  local variant="$1"
  if [[ -n "${PROFILE_FILTER}" && "${variant}" != *"${PROFILE_FILTER}"* ]]; then
    echo "Skipping ${variant}: does not match PROFILE_FILTER=${PROFILE_FILTER}"
    return 1
  fi
  if [[ "${_start_running}" -eq 0 ]]; then
    if [[ "${variant}" == "${START_AT}" ]]; then
      _start_running=1
    else
      echo "Skipping ${variant} until START_AT=${START_AT}"
      return 1
    fi
  fi
  return 0
}

weighted_class_env() {
  if [[ -n "${CLASS_WEIGHTS:-}" ]]; then
    printf '%s\n' "CLASS_WEIGHTS=${CLASS_WEIGHTS}"
  elif [[ -z "${FVC_CLASS_LABELS:-${CLASS_LABELS:-}}" && -z "${FVC_EXTRA_CLASS_LABELS:-${EXTRA_CLASS_LABELS:-}}" ]]; then
    printf '%s\n' "CLASS_WEIGHTS=1,2,1"
  fi
}

preflight_checks() {
  echo "Running preflight for MICA shadow-robust spectral/transformer variants..."
  require_file "${TRAIN_SCRIPT}" "training script"
  require_file "${TRAIN_ONLY_FILE}" "train-only tile list"
  require_file "${ENV_PYTHON}" "Python interpreter"
  require_nonempty_dir "${MICA_IMAGE_DIR}" "MICA image folder" "*.dat"
  require_nonempty_dir "${MICA_MASK_DIR}" "MICA mask folder" "*.tif"
  mkdir -p "${LOG_DIR}"

  local variant_entry variant checkpoint_dir aug_dir
  for variant_entry in "${ROBUST_VARIANTS[@]}"; do
    IFS="|" read -r variant _ _ _ _ _ <<< "${variant_entry}"
    if ! should_run_variant "${variant}"; then
      continue
    fi
    checkpoint_dir="${OUTPUT_ROOT}/${variant}"
    aug_dir="${SHARED_AUG_DIR}"
    mkdir -p "${checkpoint_dir}" "${aug_dir}"
    echo "Variant: ${variant}"
    echo "  checkpoint: ${checkpoint_dir}"
    echo "  aug:        ${aug_dir}"
  done

  echo "Image dir: ${MICA_IMAGE_DIR}"
  echo "Mask dir: ${MICA_MASK_DIR}"
  echo "Python: ${ENV_PYTHON}"
  echo "Preflight checks passed."
}

run_variant() {
  local variant="$1"
  local sensor_profile="$2"
  local spectral_mode="$3"
  local use_transformer="$4"
  local use_weights="$5"
  local regenerate_aug="$6"
  local checkpoint_dir="${OUTPUT_ROOT}/${variant}"
  local aug_dir="${SHARED_AUG_DIR}"
  local log_file="${LOG_DIR}/${variant}.log"
  local fault_log="${LOG_DIR}/${variant}.fault.log"
  local -a class_weight_args=()
  local reuse_existing_aug=1

  if [[ "${regenerate_aug}" == "1" ]]; then
    reuse_existing_aug=0
  fi

  if [[ "${use_weights}" == "1" ]]; then
    mapfile -t class_weight_args < <(weighted_class_env)
  fi

  echo "==== [${variant}] $(date --iso-8601=seconds) ====" | tee -a "${log_file}"
  (
    cd "${ROOT}"
    env \
      PYTHONUNBUFFERED=1 \
      ENABLE_FAULTHANDLER=1 \
      FAULT_LOG="${fault_log}" \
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
      NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE:-2}" \
      ENABLE_SHADOW_ROBUST_AUGMENTATION="${ENABLE_SHADOW_ROBUST_AUGMENTATION:-1}" \
      ENABLE_CLASS_AWARE_SHADOW_AUGMENTATION="${ENABLE_CLASS_AWARE_SHADOW_AUGMENTATION:-0}" \
      FORCE_SHADOW_ROBUST_AUGMENTATION="${FORCE_SHADOW_ROBUST_AUGMENTATION:-0}" \
      REGENERATE_AUG="${REGENERATE_AUG:-${regenerate_aug}}" \
      REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-${reuse_existing_aug}}" \
      AUG_DIR_OVERRIDE="${aug_dir}" \
      IMAGE_FOLDER_OVERRIDE="${MICA_IMAGE_DIR}" \
      MASK_FOLDER_OVERRIDE="${MICA_MASK_DIR}" \
      SENSOR_PROFILE="${sensor_profile}" \
      CHECKPOINT_DIR_OVERRIDE="${checkpoint_dir}" \
      SPECTRAL_EXPERIMENT_MODE="${spectral_mode}" \
      USE_SPECTRAL_TRANSFORMER="${use_transformer}" \
      FVC_DETECTED_CHANNELS="${FVC_DETECTED_CHANNELS:-10}" \
      FVC_OUT_CHANNELS="${FVC_OUT_CHANNELS:-3}" \
      BAND_OPTION="${BAND_OPTION:-all}" \
      "${class_weight_args[@]}" \
      "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  ) 2>&1 | tee -a "${log_file}"
}

reset_start_state
preflight_checks

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching training."
  exit 0
fi

reset_start_state
for variant_entry in "${ROBUST_VARIANTS[@]}"; do
  IFS="|" read -r variant sensor_profile spectral_mode use_transformer use_weights regenerate_aug <<< "${variant_entry}"
  if ! should_run_variant "${variant}"; then
    continue
  fi
  run_variant "${variant}" "${sensor_profile}" "${spectral_mode}" "${use_transformer}" "${use_weights}" "${regenerate_aug}"
done