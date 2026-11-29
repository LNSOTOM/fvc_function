#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt"
ENV_PYTHON="${ENV_PYTHON:-${PYTHON_BIN}}"
ENV_LIB_DIR="${ENV_LIB_DIR:-$(dirname "$(dirname "${ENV_PYTHON}")")/lib}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/sensor_profile_runs/${RUN_STAMP}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${FVC_SITE_SITE1}/outputs_ecosystems/medium}"
START_AT="${START_AT:-}"
PROFILE_FILTER="${PROFILE_FILTER:-}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
MICA_INPUT_MODE="${MICA_INPUT_MODE:-exported304}"
FX10_INPUT_MODE="${FX10_INPUT_MODE:-exported152}"
FX17_INPUT_MODE="${FX17_INPUT_MODE:-exported152}"
FX10_FX17_INPUT_MODE="${FX10_FX17_INPUT_MODE:-exported152}"
_start_running=0
LAST_PROFILE_SKIPPED=0
declare -a HYSPEC_PREWEIGHTS_PROFILE_NAMES=()
declare -a HYSPEC_PREWEIGHTS_CHECKPOINT_DIRS=()
declare -a HYSPEC_PREWEIGHTS_MICA_SOURCES=()
declare -a HYSPEC_PREWEIGHTS_ARGS=()
declare -a MICA_PREWEIGHTS_PROFILE_NAMES=()
declare -a MICA_PREWEIGHTS_CHECKPOINT_DIRS=()

mkdir -p "${LOG_DIR}"

if [[ -z "${START_AT}" ]]; then
  _start_running=1
fi

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}:${LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}"
fi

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

ensure_dir() {
  local path="$1"
  if [[ ! -d "${path}" ]]; then
    mkdir -p "${path}"
    echo "Created output directory: ${path}"
  fi
}

resolve_mica_inputs() {
  case "${MICA_INPUT_MODE}" in
    exported304)
      MICA_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152"
      MICA_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152"
      MICA_RUNTIME_PATCH_SIZE="0"
      MICA_OUTPUT_SCALE="s304_crop608"
      MICA_INPUT_DESCRIPTION="614 grid exported as 608 crop -> 304 patches"
      ;;
    source614)
      MICA_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
      MICA_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid"
      MICA_RUNTIME_PATCH_SIZE="${MICA_SOURCE_PATCH_SIZE:-304}"
      MICA_OUTPUT_SCALE="s304_from614"
      MICA_INPUT_DESCRIPTION="614 grid source with runtime 304 crop"
      ;;
    *)
      echo "Unsupported MICA_INPUT_MODE=${MICA_INPUT_MODE}. Use exported304 or source614." >&2
      exit 1
      ;;
  esac
}

resolve_fx10_inputs() {
  case "${FX10_INPUT_MODE}" in
    exported152)
      FX10_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_10_205_envi_152_crop304_ov76"
      FX10_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_152_crop304_ov76"
      FX10_RUNTIME_PATCH_SIZE="0"
      ;;
    source224)
      FX10_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304"
      FX10_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_224_crop304"
      FX10_RUNTIME_PATCH_SIZE="0"
      ;;
    source304)
      FX10_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px"
      FX10_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px"
      FX10_RUNTIME_PATCH_SIZE="${FX10_SOURCE_PATCH_SIZE:-304}"
      ;;
    *)
      echo "Unsupported FX10_INPUT_MODE=${FX10_INPUT_MODE}. Use exported152, source224 or source304." >&2
      exit 1
      ;;
  esac
}

resolve_fx17_inputs() {
  case "${FX17_INPUT_MODE}" in
    exported152)
      FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX17_7_96_envi_152_crop304_ov76"
      FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_152_crop304_ov76"
      FX17_RUNTIME_PATCH_SIZE="0"
      ;;
    source224)
      FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_7_96_envi_224_crop304"
      FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_224_crop304"
      FX17_RUNTIME_PATCH_SIZE="0"
      ;;
    source304)
      FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px"
      FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px"
      FX17_RUNTIME_PATCH_SIZE="${FX17_SOURCE_PATCH_SIZE:-304}"
      ;;
    *)
      echo "Unsupported FX17_INPUT_MODE=${FX17_INPUT_MODE}. Use exported152, source224 or source304." >&2
      exit 1
      ;;
  esac
}

resolve_fx10_fx17_inputs() {
  case "${FX10_FX17_INPUT_MODE}" in
    exported152)
      FX10_FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_trim_envi_152_crop304_ov76"
      FX10_FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_152_crop304_ov76"
      FX10_FX17_RUNTIME_PATCH_SIZE="0"
      ;;
    source224)
      FX10_FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_trim_envi_224_crop304"
      FX10_FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304"
      FX10_FX17_RUNTIME_PATCH_SIZE="0"
      ;;
    source304)
      FX10_FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px"
      FX10_FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px"
      FX10_FX17_RUNTIME_PATCH_SIZE="${FX10_FX17_SOURCE_PATCH_SIZE:-304}"
      ;;
    *)
      echo "Unsupported FX10_FX17_INPUT_MODE=${FX10_FX17_INPUT_MODE}. Use exported152, source224 or source304." >&2
      exit 1
      ;;
  esac
}

resolve_mica_inputs
resolve_fx10_inputs
resolve_fx17_inputs
resolve_fx10_fx17_inputs

preflight_checks() {
  local output_root="${OUTPUT_ROOT}"
  local mica_image_dir="${MICA_IMAGE_DIR}"
  local mica_mask_dir="${MICA_MASK_DIR}"
  local fx10_image_dir="${FX10_IMAGE_DIR}"
  local fx10_mask_dir="${FX10_MASK_DIR}"
  local fx17_image_dir="${FX17_IMAGE_DIR}"
  local fx17_mask_dir="${FX17_MASK_DIR}"
  local fx10_fx17_image_dir="${FX10_FX17_IMAGE_DIR}"
  local fx10_fx17_mask_dir="${FX10_FX17_MASK_DIR}"

  echo "Running preflight checks..."
  echo "MICA input mode: ${MICA_INPUT_MODE}"
  echo "MICA source: ${MICA_INPUT_DESCRIPTION}"
  echo "MICA runtime PATCH_SIZE: ${MICA_RUNTIME_PATCH_SIZE}"
  echo "FX10 input mode: ${FX10_INPUT_MODE}"
  echo "FX17 input mode: ${FX17_INPUT_MODE}"
  echo "FX10_FX17 input mode: ${FX10_FX17_INPUT_MODE}"
  if [[ -n "${PROFILE_FILTER}" ]]; then
    echo "Profile filter: ${PROFILE_FILTER}"
  fi
  require_file "${TRAIN_SCRIPT}" "training script"
  require_file "${TRAIN_ONLY_FILE}" "train-only tile list"
  require_nonempty_dir "${mica_image_dir}" "MICA image folder" "*.dat"
  require_nonempty_dir "${mica_mask_dir}" "MICA mask folder" "*.tif"
  require_nonempty_dir "${fx10_image_dir}" "FX10 image folder" "*.dat"
  require_nonempty_dir "${fx10_mask_dir}" "FX10 mask folder" "*.tif"
  require_nonempty_dir "${fx17_image_dir}" "FX17 image folder" "*.dat"
  require_nonempty_dir "${fx17_mask_dir}" "FX17 mask folder" "*.tif"
  require_nonempty_dir "${fx10_fx17_image_dir}" "FX10_FX17 image folder" "*.dat"
  require_nonempty_dir "${fx10_fx17_mask_dir}" "FX10_FX17 mask folder" "*.tif"

  ensure_dir "${output_root}"
  ensure_dir "${output_root}/MICA_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/MICA_${MICA_OUTPUT_SCALE}/aug"
  ensure_dir "${output_root}/MICA_aug_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/MICA_aug_${MICA_OUTPUT_SCALE}/aug"
  ensure_dir "${output_root}/MICA_aug_spectral_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/MICA_aug_spectral_weights_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/MICA_aug_spec_transformer_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/MICA_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE}"
  ensure_dir "${output_root}/FX10_s152"
  ensure_dir "${output_root}/FX10_s152/aug"
  ensure_dir "${output_root}/FX10_aug_s152"
  ensure_dir "${output_root}/FX10_aug_s152/aug"
  ensure_dir "${output_root}/FX10_aug_spectral_s152"
  ensure_dir "${output_root}/FX10_aug_spectral_weights_s152"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_s152"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_weights_s152"
  ensure_dir "${output_root}/FX10_215_s152"
  ensure_dir "${output_root}/FX10_215_s152/aug"
  ensure_dir "${output_root}/FX10_215_aug_s152"
  ensure_dir "${output_root}/FX10_215_aug_s152/aug"
  ensure_dir "${output_root}/FX10_215_aug_spectral_s152"
  ensure_dir "${output_root}/FX10_215_aug_spectral_weights_s152"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_s152"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_weights_s152"
  ensure_dir "${output_root}/FX17_trim_s152"
  ensure_dir "${output_root}/FX17_trim_s152/aug"
  ensure_dir "${output_root}/FX17_trim_aug_s152"
  ensure_dir "${output_root}/FX17_trim_aug_s152/aug"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_s152"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_weights_s152"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_s152"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_weights_s152"

  ensure_dir "${output_root}/FX10_FX17_trim_s152"
  ensure_dir "${output_root}/FX10_FX17_trim_s152/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s152"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s152/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_s152"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_weights_s152"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_s152"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_weights_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s152/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s152/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_weights_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_s152"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_weights_s152"

  ensure_dir "${output_root}/FX10_s304"
  ensure_dir "${output_root}/FX10_s304/aug"
  ensure_dir "${output_root}/FX10_aug_s304"
  ensure_dir "${output_root}/FX10_aug_s304/aug"
  ensure_dir "${output_root}/FX10_aug_spectral_s304"
  ensure_dir "${output_root}/FX10_aug_spectral_weights_s304"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_s304"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_weights_s304"
  ensure_dir "${output_root}/FX10_215_s304"
  ensure_dir "${output_root}/FX10_215_s304/aug"
  ensure_dir "${output_root}/FX10_215_aug_s304"
  ensure_dir "${output_root}/FX10_215_aug_s304/aug"
  ensure_dir "${output_root}/FX10_215_aug_spectral_s304"
  ensure_dir "${output_root}/FX10_215_aug_spectral_weights_s304"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_s304"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_weights_s304"
  ensure_dir "${output_root}/FX17_trim_s304"
  ensure_dir "${output_root}/FX17_trim_s304/aug"
  ensure_dir "${output_root}/FX17_trim_aug_s304"
  ensure_dir "${output_root}/FX17_trim_aug_s304/aug"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_s304"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_weights_s304"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_s304"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_weights_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_s304/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s304/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_weights_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_s304"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_weights_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s304/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s304/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_weights_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_s304"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_weights_s304"
  ensure_dir "${output_root}/FX10_s224"
  ensure_dir "${output_root}/FX10_s224/aug"
  ensure_dir "${output_root}/FX10_aug_s224"
  ensure_dir "${output_root}/FX10_aug_s224/aug"
  ensure_dir "${output_root}/FX10_aug_spectral_s224"
  ensure_dir "${output_root}/FX10_aug_spectral_weights_s224"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_s224"
  ensure_dir "${output_root}/FX10_aug_spec_transformer_weights_s224"
  ensure_dir "${output_root}/FX10_215_s224"
  ensure_dir "${output_root}/FX10_215_s224/aug"
  ensure_dir "${output_root}/FX10_215_aug_s224"
  ensure_dir "${output_root}/FX10_215_aug_s224/aug"
  ensure_dir "${output_root}/FX10_215_aug_spectral_s224"
  ensure_dir "${output_root}/FX10_215_aug_spectral_weights_s224"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_s224"
  ensure_dir "${output_root}/FX10_215_aug_spec_transformer_weights_s224"
  ensure_dir "${output_root}/FX17_trim_s224"
  ensure_dir "${output_root}/FX17_trim_s224/aug"
  ensure_dir "${output_root}/FX17_trim_aug_s224"
  ensure_dir "${output_root}/FX17_trim_aug_s224/aug"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_s224"
  ensure_dir "${output_root}/FX17_trim_aug_spectral_weights_s224"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_s224"
  ensure_dir "${output_root}/FX17_trim_aug_spec_transformer_weights_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_s224/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_s224/aug"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spectral_weights_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_s224"
  ensure_dir "${output_root}/FX10_FX17_trim_aug_spec_transformer_weights_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_s224/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_s224/aug"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spectral_weights_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_s224"
  ensure_dir "${output_root}/FX10_FX17_215_trim_aug_spec_transformer_weights_s224"

  echo "Preflight checks passed."
}

preflight_checks

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching training runs."
  exit 0
fi

_run_profile_once() {
  local profile_name="$1"
  shift

  LAST_PROFILE_SKIPPED=0
  if [[ -n "${PROFILE_FILTER}" && "${profile_name}" != *"${PROFILE_FILTER}"* ]]; then
    echo "Skipping ${profile_name}: does not match PROFILE_FILTER=${PROFILE_FILTER}"
    LAST_PROFILE_SKIPPED=1
    return 0
  fi
  if [[ "${_start_running}" -eq 0 ]]; then
    if [[ "${profile_name}" == "${START_AT}" ]]; then
      _start_running=1
    else
      echo "Skipping ${profile_name} until START_AT=${START_AT}"
      LAST_PROFILE_SKIPPED=1
      return 0
    fi
  fi

  local log_file="${LOG_DIR}/${profile_name}.log"
  local fault_log="${LOG_DIR}/${profile_name}.fault.log"
  local pretrained_path=""
  for arg in "$@"; do
    case "${arg}" in
      PRETRAINED_WEIGHTS_PATH=*) pretrained_path="${arg#PRETRAINED_WEIGHTS_PATH=}" ;;
    esac
  done

  echo "==== [${profile_name}] $(date --iso-8601=seconds) ====" | tee -a "${log_file}"
  if [[ -n "${pretrained_path}" ]]; then
    echo "Using pretrained checkpoint source: ${pretrained_path}" | tee -a "${log_file}"
  fi
  (
    cd "${ROOT}"
    env \
      PYTHONUNBUFFERED=1 \
      ENABLE_FAULTHANDLER=1 \
      FAULT_LOG="${fault_log}" \
      "$@" "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  ) 2>&1 | tee -a "${log_file}"
}

_mica_preweights_source_for_profile() {
  local profile_name="$1"
  if [[ "${profile_name}" == *aug_spec_transformer_weights* ]]; then
    echo "${OUTPUT_ROOT}/MICA_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE}"
  elif [[ "${profile_name}" == *aug_spec_transformer* ]]; then
    echo "${OUTPUT_ROOT}/MICA_aug_spec_transformer_${MICA_OUTPUT_SCALE}"
  elif [[ "${profile_name}" == *aug_spectral_weights* ]]; then
    echo "${OUTPUT_ROOT}/MICA_aug_spectral_weights_${MICA_OUTPUT_SCALE}"
  elif [[ "${profile_name}" == *aug_spectral* ]]; then
    echo "${OUTPUT_ROOT}/MICA_aug_spectral_${MICA_OUTPUT_SCALE}"
  elif [[ "${profile_name}" == *aug* ]]; then
    echo "${OUTPUT_ROOT}/MICA_aug_${MICA_OUTPUT_SCALE}"
  else
    echo "${OUTPUT_ROOT}/MICA_${MICA_OUTPUT_SCALE}"
  fi
}

_checkpoint_dir_for_profile() {
  local profile_name="$1"
  shift
  local checkpoint_dir=""
  for arg in "$@"; do
    case "${arg}" in
      CHECKPOINT_DIR_OVERRIDE=*) checkpoint_dir="${arg#CHECKPOINT_DIR_OVERRIDE=}" ;;
    esac
  done
  if [[ -z "${checkpoint_dir}" ]]; then
    checkpoint_dir="${OUTPUT_ROOT}/${profile_name}"
  fi
  echo "${checkpoint_dir}"
}

_is_hyspec_profile() {
  local profile_name="$1"
  case "${profile_name}" in
    fx10*|fx17*|fx10_fx17*) [[ "${profile_name}" != *_preweights ]] ;;
    *) false ;;
  esac
}

_is_mica_profile() {
  local profile_name="$1"
  case "${profile_name}" in
    mica*) [[ "${profile_name}" != *_preweights ]] ;;
    *) false ;;
  esac
}

_register_mica_profile_for_preweights() {
  local profile_name="$1"
  shift

  if [[ "${RUN_HYSPEC_PREWEIGHTS:-1}" != "1" ]]; then
    return 0
  fi
  if ! _is_mica_profile "${profile_name}"; then
    return 0
  fi

  MICA_PREWEIGHTS_PROFILE_NAMES+=("${profile_name}")
  MICA_PREWEIGHTS_CHECKPOINT_DIRS+=("$(_checkpoint_dir_for_profile "${profile_name}" "$@")")
}

_register_hyspec_profile_for_preweights() {
  local profile_name="$1"
  shift

  if [[ "${RUN_HYSPEC_PREWEIGHTS:-1}" != "1" ]]; then
    return 0
  fi
  if ! _is_hyspec_profile "${profile_name}"; then
    return 0
  fi

  local args_quoted=""
  printf -v args_quoted "%q " "$@"
  HYSPEC_PREWEIGHTS_PROFILE_NAMES+=("${profile_name}")
  HYSPEC_PREWEIGHTS_CHECKPOINT_DIRS+=("$(_checkpoint_dir_for_profile "${profile_name}" "$@")")
  HYSPEC_PREWEIGHTS_MICA_SOURCES+=("$(_mica_preweights_source_for_profile "${profile_name}")")
  HYSPEC_PREWEIGHTS_ARGS+=("${args_quoted}")
}

_average_best_validation_miou() {
  local checkpoint_dir="$1"
  "${ENV_PYTHON}" - "${checkpoint_dir}" <<'PY'
import glob
import json
import math
import os
import sys

checkpoint_dir = sys.argv[1]
metrics_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "block_*_best_val_metrics.json")))
values = []
for metrics_path in metrics_paths:
    try:
        with open(metrics_path, "r") as handle:
            metrics = json.load(handle)
        value = float(metrics.get("miou", float("nan")))
    except Exception:
        continue
    if math.isfinite(value):
        values.append(value)

if not values:
    sys.exit(1)

print(f"{sum(values) / len(values):.12g}")
PY
}

_run_hyspec_preweights_for_index() {
  local idx="$1"
  local selected_mica_pretrain_dir="$2"
  local profile_name="${HYSPEC_PREWEIGHTS_PROFILE_NAMES[$idx]}"
  local checkpoint_dir="${HYSPEC_PREWEIGHTS_CHECKPOINT_DIRS[$idx]}"
  local preweights_checkpoint_dir="${checkpoint_dir}_preweights"
  local args_quoted="${HYSPEC_PREWEIGHTS_ARGS[$idx]}"
  local -a original_args=()

  eval "original_args=(${args_quoted})"
  _run_profile_once \
    "${profile_name}_preweights" \
    "${original_args[@]}" \
    CHECKPOINT_DIR_OVERRIDE="${preweights_checkpoint_dir}" \
    PRETRAINED_WEIGHTS_PATH="${HYSPEC_PRETRAINED_WEIGHTS_PATH:-${PRETRAINED_WEIGHTS_PATH:-${selected_mica_pretrain_dir}}}" \
    PRETRAINED_WEIGHTS_REQUIRED="${HYSPEC_PRETRAINED_WEIGHTS_REQUIRED:-${PRETRAINED_WEIGHTS_REQUIRED:-1}}" \
    FREEZE_PRETRAINED_WEIGHTS="${HYSPEC_FREEZE_PRETRAINED_WEIGHTS:-${FREEZE_PRETRAINED_WEIGHTS:-0}}"
}

_select_mica_preweights_source() {
  local fallback_mica_source="$1"
  local mode="${MICA_PREWEIGHTS_SOURCE_MODE:-best}"
  local idx
  local score
  local best_idx=""
  local best_score=""

  case "${mode}" in
    best)
      for idx in "${!MICA_PREWEIGHTS_PROFILE_NAMES[@]}"; do
        if score="$(_average_best_validation_miou "${MICA_PREWEIGHTS_CHECKPOINT_DIRS[$idx]}")"; then
          echo "Completed MICA profile ${MICA_PREWEIGHTS_PROFILE_NAMES[$idx]} average best-validation MIoU: ${score}" >&2
          if [[ -z "${best_score}" ]] || awk -v a="${score}" -v b="${best_score}" 'BEGIN {exit !(a > b)}'; then
            best_score="${score}"
            best_idx="${idx}"
          fi
        else
          echo "Skipping MICA preweights source ${MICA_PREWEIGHTS_PROFILE_NAMES[$idx]}: no completed best-validation metrics found." >&2
        fi
      done
      if [[ -n "${best_idx}" ]]; then
        echo "Selected MICA pretrained source: ${MICA_PREWEIGHTS_PROFILE_NAMES[$best_idx]} (average best-validation MIoU ${best_score})." >&2
        echo "${MICA_PREWEIGHTS_CHECKPOINT_DIRS[$best_idx]}"
        return 0
      fi
      echo "No completed MICA best-validation metrics found; falling back to matching MICA source: ${fallback_mica_source}" >&2
      echo "${fallback_mica_source}"
      ;;
    matching)
      echo "${fallback_mica_source}"
      ;;
    *)
      echo "Unsupported MICA_PREWEIGHTS_SOURCE_MODE=${mode}. Use best or matching." >&2
      return 2
      ;;
  esac
}

run_hyspec_preweights_after_sweep() {
  if [[ "${RUN_HYSPEC_PREWEIGHTS:-1}" != "1" ]]; then
    return 0
  fi

  local mode="${HYSPEC_PREWEIGHTS_MODE:-best}"
  local idx
  local score
  local best_idx=""
  local best_score=""

  case "${mode}" in
    best)
      for idx in "${!HYSPEC_PREWEIGHTS_PROFILE_NAMES[@]}"; do
        if score="$(_average_best_validation_miou "${HYSPEC_PREWEIGHTS_CHECKPOINT_DIRS[$idx]}")"; then
          echo "Completed hyspec profile ${HYSPEC_PREWEIGHTS_PROFILE_NAMES[$idx]} average best-validation MIoU: ${score}"
          if [[ -z "${best_score}" ]] || awk -v a="${score}" -v b="${best_score}" 'BEGIN {exit !(a > b)}'; then
            best_score="${score}"
            best_idx="${idx}"
          fi
        else
          echo "Skipping preweights candidate ${HYSPEC_PREWEIGHTS_PROFILE_NAMES[$idx]}: no completed best-validation metrics found."
        fi
      done
      if [[ -z "${best_idx}" ]]; then
        echo "No completed hyspec best-validation metrics found; no preweights run launched."
        return 0
      fi
      echo "Best completed hyspec profile: ${HYSPEC_PREWEIGHTS_PROFILE_NAMES[$best_idx]} (average best-validation MIoU ${best_score})."
      local selected_mica_source
      selected_mica_source="$(_select_mica_preweights_source "${HYSPEC_PREWEIGHTS_MICA_SOURCES[$best_idx]}")"
      _run_hyspec_preweights_for_index "${best_idx}" "${selected_mica_source}"
      ;;
    all)
      for idx in "${!HYSPEC_PREWEIGHTS_PROFILE_NAMES[@]}"; do
        if _average_best_validation_miou "${HYSPEC_PREWEIGHTS_CHECKPOINT_DIRS[$idx]}" >/dev/null; then
          local selected_mica_source
          selected_mica_source="$(_select_mica_preweights_source "${HYSPEC_PREWEIGHTS_MICA_SOURCES[$idx]}")"
          _run_hyspec_preweights_for_index "${idx}" "${selected_mica_source}"
        else
          echo "Skipping preweights candidate ${HYSPEC_PREWEIGHTS_PROFILE_NAMES[$idx]}: no completed best-validation metrics found."
        fi
      done
      ;;
    none|off|0)
      return 0
      ;;
    *)
      echo "Unsupported HYSPEC_PREWEIGHTS_MODE=${mode}. Use best, all, or none." >&2
      return 2
      ;;
  esac
}

run_profile() {
  local profile_name="$1"
  shift
  local -a profile_args=("$@")

  if [[ "${profile_name}" == fx17_trim* || "${profile_name}" == fx10_fx17_trim* ]]; then
    local idx
    for idx in "${!profile_args[@]}"; do
      case "${profile_args[$idx]}" in
        SENSOR_PROFILE=fx17_trim*|SENSOR_PROFILE=fx10_fx17_trim*)
          profile_args[$idx]="SENSOR_PROFILE=${profile_name}"
          break
          ;;
      esac
    done
  fi

  _run_profile_once "${profile_name}" "${profile_args[@]}"
  if [[ "${LAST_PROFILE_SKIPPED}" -eq 0 ]]; then
    _register_mica_profile_for_preweights "${profile_name}" "${profile_args[@]}"
    _register_hyspec_profile_for_preweights "${profile_name}" "${profile_args[@]}"
  fi
}

COMMON_ENV=(
  CUDA_VISIBLE_DEVICES=0
  MP_START_METHOD=${MP_START_METHOD:-forkserver}
  TORCH_SHARING_STRATEGY=${TORCH_SHARING_STRATEGY:-file_system}
  AUTO_EVAL_SINGLE_PROCESS=${AUTO_EVAL_SINGLE_PROCESS:-1}
  USE_ONE_CYCLE=1
  AUTO_BALANCE_BLOCKS=${AUTO_BALANCE_BLOCKS:-1}
  BLOCK_BALANCE_MAX_DIFF=${BLOCK_BALANCE_MAX_DIFF:-1}
  PATCH_SIZE=0
  NUM_EPOCHS=120
  USE_INT16_INPUT_STORAGE=1
  DISABLE_SUBSAMPLING=1
  GROUP_SPLIT_BY_TILE_ID=${GROUP_SPLIT_BY_TILE_ID:-1}
  FIXED_TRAIN_TILE_COUNT=${FIXED_TRAIN_TILE_COUNT:-8}
  FIXED_VAL_TILE_COUNT=${FIXED_VAL_TILE_COUNT:-3}
  FIXED_TEST_TILE_COUNT=${FIXED_TEST_TILE_COUNT:-4}
  SPLIT_RANDOM_SEED=42
)

AUG_ENV=(
  TRAIN_ONLY_TILE_IDS_FILE=${TRAIN_ONLY_FILE}
  AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0
  USE_AUGMENTED_DATA=1
)

MICA_PATCH_ENV=(
  PATCH_SIZE=${MICA_RUNTIME_PATCH_SIZE}
)

FX10_PATCH_ENV=(
  PATCH_SIZE=${FX10_RUNTIME_PATCH_SIZE}
)

FX17_PATCH_ENV=(
  PATCH_SIZE=${FX17_RUNTIME_PATCH_SIZE}
)

FX10_FX17_PATCH_ENV=(
  PATCH_SIZE=${FX10_FX17_RUNTIME_PATCH_SIZE}
)

MICA_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${MICA_IMAGE_DIR}
  MASK_FOLDER_OVERRIDE=${MICA_MASK_DIR}
)

MICA_AUG_DIR_ENV=(
  AUG_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_${MICA_OUTPUT_SCALE}/aug
)

MICA_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_${MICA_OUTPUT_SCALE}/aug
  REUSE_EXISTING_AUG=1
)

FX10_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FX10_IMAGE_DIR}
  MASK_FOLDER_OVERRIDE=${FX10_MASK_DIR}
)

FX17_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FX17_IMAGE_DIR}
  MASK_FOLDER_OVERRIDE=${FX17_MASK_DIR}
)

FX10_FX17_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FX10_FX17_IMAGE_DIR}
  MASK_FOLDER_OVERRIDE=${FX10_FX17_MASK_DIR}
)

FX10_FX17_215_S152_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76
)

FX10_215_S152_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_10_215_envi_152_crop304_ov76
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_152_crop304_ov76
)

FX10_215_S224_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_215_envi_224_crop304
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_224_crop304
)

FX10_215_S304_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_304px
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_304px
)

FX10_S304_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px
)

FX17_S304_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px
)

FX10_FX17_S304_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px
)

FX10_FX17_215_S304_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px
)

FX10_S224_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_224_crop304
)

FX17_S224_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_7_96_envi_224_crop304
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_224_crop304
)

FX10_FX17_S224_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_trim_envi_224_crop304
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304
)

FX10_FX17_215_S224_INPUT_ENV=(
  IMAGE_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_215_trim_envi_224_crop304
  MASK_FOLDER_OVERRIDE=${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_224_crop304
)

S304_PATCH_ENV=(
  PATCH_SIZE=304
)

FX10_S152_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s152/aug
  REUSE_EXISTING_AUG=1
)

FX17_S152_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s152/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_S152_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s152/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_215_S152_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s152/aug
  REUSE_EXISTING_AUG=1
)

FX10_S224_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s224/aug
  REUSE_EXISTING_AUG=1
)

FX17_S224_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s224/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_S224_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s224/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_215_S224_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s224/aug
  REUSE_EXISTING_AUG=1
)

FX10_S304_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s304/aug
  REUSE_EXISTING_AUG=1
)

FX17_S304_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s304/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_S304_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s304/aug
  REUSE_EXISTING_AUG=1
)

FX10_FX17_215_S304_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s304/aug
  REUSE_EXISTING_AUG=1
)

FX10_215_S152_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s152/aug
  REUSE_EXISTING_AUG=1
)

FX10_215_S224_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s224/aug
  REUSE_EXISTING_AUG=1
)

FX10_215_S304_SHARED_AUG_ENV=(
  AUG_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s304/aug
  REUSE_EXISTING_AUG=1
)

S224_PATCH_ENV=(
  PATCH_SIZE=224
)

# Weighted profiles default to the original three-class BE/NPV/PV weights.
# For custom schemas, pass CLASS_WEIGHTS with one value per FVC_CLASS_LABELS class.
# If FVC_CLASS_LABELS is set but CLASS_WEIGHTS is not, do not inject the
# three-class default because it would be wrong for four, five, seven, etc. classes.
WEIGHTED_CLASS_ENV=()
if [[ -n "${CLASS_WEIGHTS:-}" ]]; then
  WEIGHTED_CLASS_ENV=(CLASS_WEIGHTS=${CLASS_WEIGHTS})
elif [[ -z "${FVC_CLASS_LABELS:-${CLASS_LABELS:-}}" && -z "${FVC_EXTRA_CLASS_LABELS:-${EXTRA_CLASS_LABELS:-}}" ]]; then
  WEIGHTED_CLASS_ENV=(CLASS_WEIGHTS=1,2,1)
else
  echo "Custom class labels detected; weighted profiles will run without CLASS_WEIGHTS unless CLASS_WEIGHTS is provided."
fi

run_profile \
  mica_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_${MICA_OUTPUT_SCALE} \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  mica_aug_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${MICA_AUG_DIR_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica_aug \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_${MICA_OUTPUT_SCALE} \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  mica_aug_spectral_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${MICA_SHARED_AUG_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_spectral_${MICA_OUTPUT_SCALE} \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  mica_aug_spectral_weights_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${MICA_SHARED_AUG_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_spectral_weights_${MICA_OUTPUT_SCALE} \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  mica_aug_spec_transformer_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${MICA_SHARED_AUG_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_spec_transformer_${MICA_OUTPUT_SCALE} \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  mica_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE} \
  "${COMMON_ENV[@]}" \
  "${MICA_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${MICA_SHARED_AUG_ENV[@]}" \
  "${MICA_INPUT_ENV[@]}" \
  SENSOR_PROFILE=mica_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${OUTPUT_ROOT}/MICA_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE} \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_s152 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s152 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_spectral_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_aug_spectral_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_aug_spec_transformer_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_aug_spec_transformer_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_s152 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s152 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_spectral_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_215_aug_spectral_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_weights_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_aug_spec_transformer_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_215_aug_spec_transformer_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_weights_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_s152 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s152 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_spectral_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx17_trim_aug_spectral_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_aug_spec_transformer_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx17_trim_aug_spec_transformer_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_s152 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s152 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_spectral_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_trim_aug_spectral_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_aug_spec_transformer_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_trim_aug_spec_transformer_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_s152 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s152 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_spectral_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_215_trim_aug_spectral_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_weights_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
  "${COMMON_ENV[@]}" \
  "${FX10_FX17_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S152_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

# -- source-224 experiments --------------------------------------------------
run_profile \
  fx10_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_s224 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s224 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_spectral_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_aug_spectral_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_aug_spec_transformer_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_aug_spec_transformer_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_s224 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s224 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_spectral_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_215_aug_spectral_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_weights_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_aug_spec_transformer_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_215_aug_spec_transformer_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_weights_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_s224 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s224 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_spectral_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx17_trim_aug_spectral_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_aug_spec_transformer_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx17_trim_aug_spec_transformer_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_s224 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s224 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_spectral_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_trim_aug_spectral_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_aug_spec_transformer_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_trim_aug_spec_transformer_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_s224 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s224 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_spectral_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_215_trim_aug_spectral_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_weights_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_weights_s224 \
  "${COMMON_ENV[@]}" \
  "${S224_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S224_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_weights_s224 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s224 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

# -- source-304 experiments --------------------------------------------------
run_profile \
  fx10_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_s304 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_s304 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_aug_spectral_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_aug_spectral_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spectral_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_aug_spec_transformer_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_aug_spec_transformer_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_aug_spec_transformer_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_s304 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_s304 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_215_aug_spectral_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_215_aug_spectral_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spectral_weights_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spectral_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_215_aug_spec_transformer_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_215_aug_spec_transformer_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_215_aug_spec_transformer_weights_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_215_aug_spec_transformer_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_s304 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_s304 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx17_trim_aug_spectral_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx17_trim_aug_spectral_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spectral_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx17_trim_aug_spec_transformer_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx17_trim_aug_spec_transformer_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX17_trim_aug_spec_transformer_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_s304 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_s304 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_trim_aug_spectral_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_trim_aug_spectral_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spectral_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spectral_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_trim_aug_spec_transformer_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_trim_aug_spec_transformer_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_trim_aug_spec_transformer_weights \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_trim_aug_spec_transformer_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_s304 \
  USE_AUGMENTED_DATA=0 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_s304 \
  NUM_AUG_PER_IMAGE=1 \
  REGENERATE_AUG=1 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral

run_profile \
  fx10_fx17_215_trim_aug_spectral_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced

run_profile \
  fx10_fx17_215_trim_aug_spectral_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spectral_weights_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spectral_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  "${WEIGHTED_CLASS_ENV[@]}"

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1

run_profile \
  fx10_fx17_215_trim_aug_spec_transformer_weights_s304 \
  "${COMMON_ENV[@]}" \
  "${S304_PATCH_ENV[@]}" \
  "${AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_SHARED_AUG_ENV[@]}" \
  "${FX10_FX17_215_S304_INPUT_ENV[@]}" \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_spec_transformer_weights_s304 \
  CHECKPOINT_DIR_OVERRIDE=${FVC_SITE_SITE1}/outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s304 \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER=1 \
  "${WEIGHTED_CLASS_ENV[@]}"

run_hyspec_preweights_after_sweep

echo "All requested sensor profiles completed. Logs: ${LOG_DIR}"