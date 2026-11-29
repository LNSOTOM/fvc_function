#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SENESCENCE_SCRIPT="${ROOT}/phase_3_models/unet_site_models/run_senescence_analysis.py"
ENV_PYTHON="${PYTHON_BIN}"
ENV_LIB_DIR="$(dirname "$(dirname "${PYTHON_BIN}")")/lib"
OUTPUT_ROOT="${FVC_SITE_SITE1}/outputs_ecosystems/medium"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/senescence_profile_runs/${RUN_STAMP}}"
START_AT="${START_AT:-}"
PROFILE_FILTER="${PROFILE_FILTER:-}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
NUM_WORKERS="${NUM_WORKERS:-2}"
BATCH_SIZE="${BATCH_SIZE:-}"
MICA_INPUT_MODE="${MICA_INPUT_MODE:-exported304}"
FX10_INPUT_MODE="${FX10_INPUT_MODE:-exported152}"
FX17_INPUT_MODE="${FX17_INPUT_MODE:-exported152}"
FX10_FX17_INPUT_MODE="${FX10_FX17_INPUT_MODE:-exported152}"
_start_running=0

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

has_checkpoint_artifacts() {
  local checkpoint_dir="$1"
  if [[ ! -d "${checkpoint_dir}" ]]; then
    return 1
  fi
  if [[ -f "${checkpoint_dir}/best_model_paths_and_validation_losses.txt" ]]; then
    return 0
  fi
  compgen -G "${checkpoint_dir}/block_*_epoch_*.pth" > /dev/null
}

resolve_mica_inputs() {
  case "${MICA_INPUT_MODE}" in
    exported304)
      MICA_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152"
      MICA_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152"
      MICA_OUTPUT_SCALE="s304_crop608"
      ;;
    source614)
      MICA_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
      MICA_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid"
      MICA_OUTPUT_SCALE="s304_from614"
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
      ;;
    source224)
      FX10_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304"
      FX10_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_224_crop304"
      ;;
    source304)
      FX10_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px"
      FX10_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px"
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
      ;;
    source224)
      FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_7_96_envi_224_crop304"
      FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_224_crop304"
      ;;
    source304)
      FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px"
      FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px"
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
      ;;
    source224)
      FX10_FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_trim_envi_224_crop304"
      FX10_FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304"
      ;;
    source304)
      FX10_FX17_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px"
      FX10_FX17_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px"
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

FX10_S224_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304"
FX10_S224_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_224_crop304"
FX17_S224_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_7_96_envi_224_crop304"
FX17_S224_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_224_crop304"
FX10_FX17_S224_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_trim_envi_224_crop304"
FX10_FX17_S224_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304"
FX10_S304_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px"
FX10_S304_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px"
FX17_S304_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px"
FX17_S304_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px"
FX10_FX17_S304_IMAGE_DIR="${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px"
FX10_FX17_S304_MASK_DIR="${FVC_SITE_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px"

preflight_checks() {
  echo "Running senescence preflight checks..."
  echo "MICA input mode: ${MICA_INPUT_MODE}"
  echo "FX10 input mode: ${FX10_INPUT_MODE}"
  echo "FX17 input mode: ${FX17_INPUT_MODE}"
  echo "FX10_FX17 input mode: ${FX10_FX17_INPUT_MODE}"
  if [[ -n "${PROFILE_FILTER}" ]]; then
    echo "Profile filter: ${PROFILE_FILTER}"
  fi
  require_file "${SENESCENCE_SCRIPT}" "senescence analysis script"

  require_nonempty_dir "${MICA_IMAGE_DIR}" "MICA image folder" "*.dat"
  require_nonempty_dir "${MICA_MASK_DIR}" "MICA mask folder" "*.tif"
  require_nonempty_dir "${FX10_IMAGE_DIR}" "FX10 image folder" "*.dat"
  require_nonempty_dir "${FX10_MASK_DIR}" "FX10 mask folder" "*.tif"
  require_nonempty_dir "${FX17_IMAGE_DIR}" "FX17 image folder" "*.dat"
  require_nonempty_dir "${FX17_MASK_DIR}" "FX17 mask folder" "*.tif"
  require_nonempty_dir "${FX10_FX17_IMAGE_DIR}" "FX10_FX17 image folder" "*.dat"
  require_nonempty_dir "${FX10_FX17_MASK_DIR}" "FX10_FX17 mask folder" "*.tif"
  require_nonempty_dir "${FX10_S224_IMAGE_DIR}" "FX10 s224 image folder" "*.dat"
  require_nonempty_dir "${FX10_S224_MASK_DIR}" "FX10 s224 mask folder" "*.tif"
  require_nonempty_dir "${FX17_S224_IMAGE_DIR}" "FX17 s224 image folder" "*.dat"
  require_nonempty_dir "${FX17_S224_MASK_DIR}" "FX17 s224 mask folder" "*.tif"
  require_nonempty_dir "${FX10_FX17_S224_IMAGE_DIR}" "FX10_FX17 s224 image folder" "*.dat"
  require_nonempty_dir "${FX10_FX17_S224_MASK_DIR}" "FX10_FX17 s224 mask folder" "*.tif"
  require_nonempty_dir "${FX10_S304_IMAGE_DIR}" "FX10 s304 image folder" "*.dat"
  require_nonempty_dir "${FX10_S304_MASK_DIR}" "FX10 s304 mask folder" "*.tif"
  require_nonempty_dir "${FX17_S304_IMAGE_DIR}" "FX17 s304 image folder" "*.dat"
  require_nonempty_dir "${FX17_S304_MASK_DIR}" "FX17 s304 mask folder" "*.tif"
  require_nonempty_dir "${FX10_FX17_S304_IMAGE_DIR}" "FX10_FX17 s304 image folder" "*.dat"
  require_nonempty_dir "${FX10_FX17_S304_MASK_DIR}" "FX10_FX17 s304 mask folder" "*.tif"
  echo "Preflight checks passed."
}

preflight_checks

if [[ "${PRECHECK_ONLY}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching senescence runs."
  exit 0
fi

run_profile() {
  local profile_name="$1"
  local sensor_profile="$2"
  local spectral_mode="$3"
  local senescence_mode="$4"
  local checkpoint_dir="$5"
  local image_dir="$6"
  local mask_dir="$7"
  local use_transformer="$8"

  if [[ "${profile_name}" == fx17_trim* || "${profile_name}" == fx10_fx17_trim* ]]; then
    sensor_profile="${profile_name}"
  fi

  if [[ -n "${PROFILE_FILTER}" && "${profile_name}" != *"${PROFILE_FILTER}"* ]]; then
    echo "Skipping ${profile_name}: does not match PROFILE_FILTER=${PROFILE_FILTER}"
    return 0
  fi

  if [[ "${_start_running}" -eq 0 ]]; then
    if [[ "${profile_name}" == "${START_AT}" ]]; then
      _start_running=1
    else
      echo "Skipping ${profile_name} until START_AT=${START_AT}"
      return 0
    fi
  fi

  if ! has_checkpoint_artifacts "${checkpoint_dir}"; then
    echo "Skipping ${profile_name}: no checkpoint artifacts found in ${checkpoint_dir}" | tee -a "${LOG_DIR}/skipped.log"
    return 0
  fi

  local log_file="${LOG_DIR}/${profile_name}.log"
  local fault_log="${LOG_DIR}/${profile_name}.fault.log"
  local -a cmd=(
    env
    PYTHONUNBUFFERED=1
    ENABLE_FAULTHANDLER=1
    FAULT_LOG="${fault_log}"
    DISABLE_SUBSAMPLING=1
    SENESCENCE_USE_FULL_DATA=1
    USE_INT16_INPUT_STORAGE=1
    IMAGE_FOLDER_OVERRIDE="${image_dir}"
    MASK_FOLDER_OVERRIDE="${mask_dir}"
    CHECKPOINT_DIR_OVERRIDE="${checkpoint_dir}"
    SENSOR_PROFILE="${sensor_profile}"
    SPECTRAL_EXPERIMENT_MODE="${spectral_mode}"
    SENESCENCE_MODE="${senescence_mode}"
    USE_SPECTRAL_TRANSFORMER="${use_transformer}"
    "${ENV_PYTHON}"
    "${SENESCENCE_SCRIPT}"
    all
    --num_workers
    "${NUM_WORKERS}"
  )

  if [[ -n "${BATCH_SIZE}" ]]; then
    cmd+=(--batch_size "${BATCH_SIZE}")
  fi

  echo "==== [${profile_name}] $(date --iso-8601=seconds) ====" | tee -a "${log_file}"
  (
    cd "${ROOT}"
    "${cmd[@]}"
  ) 2>&1 | tee -a "${log_file}"
}

run_profile mica_${MICA_OUTPUT_SCALE} mica no_spectral 10B "${OUTPUT_ROOT}/MICA_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 0
run_profile mica_aug_${MICA_OUTPUT_SCALE} mica_aug no_spectral 10B "${OUTPUT_ROOT}/MICA_aug_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 0
run_profile mica_aug_spectral_${MICA_OUTPUT_SCALE} mica_aug_spectral enhanced 10B "${OUTPUT_ROOT}/MICA_aug_spectral_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 0
run_profile mica_aug_spectral_weights_${MICA_OUTPUT_SCALE} mica_aug_spectral_weights enhanced 10B "${OUTPUT_ROOT}/MICA_aug_spectral_weights_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 0
run_profile mica_aug_spec_transformer_${MICA_OUTPUT_SCALE} mica_aug_spec_transformer enhanced 10B "${OUTPUT_ROOT}/MICA_aug_spec_transformer_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 1
run_profile mica_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE} mica_aug_spec_transformer_weights enhanced 10B "${OUTPUT_ROOT}/MICA_aug_spec_transformer_weights_${MICA_OUTPUT_SCALE}" "${MICA_IMAGE_DIR}" "${MICA_MASK_DIR}" 1

run_profile fx10_s152 fx10 no_spectral FX10 "${OUTPUT_ROOT}/FX10_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 0
run_profile fx10_aug_s152 fx10_aug no_spectral FX10 "${OUTPUT_ROOT}/FX10_aug_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 0
run_profile fx10_aug_spectral_s152 fx10_aug_spectral enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 0
run_profile fx10_aug_spectral_weights_s152 fx10_aug_spectral_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_weights_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 0
run_profile fx10_aug_spec_transformer_s152 fx10_aug_spec_transformer enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 1
run_profile fx10_aug_spec_transformer_weights_s152 fx10_aug_spec_transformer_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_weights_s152" "${FX10_IMAGE_DIR}" "${FX10_MASK_DIR}" 1

run_profile fx17_trim_s152 fx17_trim no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 0
run_profile fx17_trim_aug_s152 fx17_trim_aug no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_aug_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_s152 fx17_trim_aug_spectral enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_weights_s152 fx17_trim_aug_spectral_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_weights_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 0
run_profile fx17_trim_aug_spec_transformer_s152 fx17_trim_aug_spec_transformer enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 1
run_profile fx17_trim_aug_spec_transformer_weights_s152 fx17_trim_aug_spec_transformer_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_weights_s152" "${FX17_IMAGE_DIR}" "${FX17_MASK_DIR}" 1

run_profile fx10_fx17_trim_s152 fx10_fx17_trim no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_s152 fx10_fx17_trim_aug no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_s152 fx10_fx17_trim_aug_spectral enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_weights_s152 fx10_fx17_trim_aug_spectral_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_weights_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spec_transformer_s152 fx10_fx17_trim_aug_spec_transformer enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 1
run_profile fx10_fx17_trim_aug_spec_transformer_weights_s152 fx10_fx17_trim_aug_spec_transformer_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_weights_s152" "${FX10_FX17_IMAGE_DIR}" "${FX10_FX17_MASK_DIR}" 1

run_profile fx10_s224 fx10 no_spectral FX10 "${OUTPUT_ROOT}/FX10_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 0
run_profile fx10_aug_s224 fx10_aug no_spectral FX10 "${OUTPUT_ROOT}/FX10_aug_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 0
run_profile fx10_aug_spectral_s224 fx10_aug_spectral enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 0
run_profile fx10_aug_spectral_weights_s224 fx10_aug_spectral_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_weights_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 0
run_profile fx10_aug_spec_transformer_s224 fx10_aug_spec_transformer enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 1
run_profile fx10_aug_spec_transformer_weights_s224 fx10_aug_spec_transformer_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_weights_s224" "${FX10_S224_IMAGE_DIR}" "${FX10_S224_MASK_DIR}" 1

run_profile fx17_trim_s224 fx17_trim no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 0
run_profile fx17_trim_aug_s224 fx17_trim_aug no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_aug_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_s224 fx17_trim_aug_spectral enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_weights_s224 fx17_trim_aug_spectral_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_weights_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 0
run_profile fx17_trim_aug_spec_transformer_s224 fx17_trim_aug_spec_transformer enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 1
run_profile fx17_trim_aug_spec_transformer_weights_s224 fx17_trim_aug_spec_transformer_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_weights_s224" "${FX17_S224_IMAGE_DIR}" "${FX17_S224_MASK_DIR}" 1

run_profile fx10_fx17_trim_s224 fx10_fx17_trim no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_s224 fx10_fx17_trim_aug no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_s224 fx10_fx17_trim_aug_spectral enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_weights_s224 fx10_fx17_trim_aug_spectral_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_weights_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spec_transformer_s224 fx10_fx17_trim_aug_spec_transformer enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 1
run_profile fx10_fx17_trim_aug_spec_transformer_weights_s224 fx10_fx17_trim_aug_spec_transformer_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_weights_s224" "${FX10_FX17_S224_IMAGE_DIR}" "${FX10_FX17_S224_MASK_DIR}" 1

run_profile fx10_s304 fx10 no_spectral FX10 "${OUTPUT_ROOT}/FX10_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 0
run_profile fx10_aug_s304 fx10_aug no_spectral FX10 "${OUTPUT_ROOT}/FX10_aug_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 0
run_profile fx10_aug_spectral_s304 fx10_aug_spectral enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 0
run_profile fx10_aug_spectral_weights_s304 fx10_aug_spectral_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spectral_weights_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 0
run_profile fx10_aug_spec_transformer_s304 fx10_aug_spec_transformer enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 1
run_profile fx10_aug_spec_transformer_weights_s304 fx10_aug_spec_transformer_weights enhanced FX10 "${OUTPUT_ROOT}/FX10_aug_spec_transformer_weights_s304" "${FX10_S304_IMAGE_DIR}" "${FX10_S304_MASK_DIR}" 1

run_profile fx17_trim_s304 fx17_trim no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 0
run_profile fx17_trim_aug_s304 fx17_trim_aug no_spectral FX17 "${OUTPUT_ROOT}/FX17_trim_aug_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_s304 fx17_trim_aug_spectral enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 0
run_profile fx17_trim_aug_spectral_weights_s304 fx17_trim_aug_spectral_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spectral_weights_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 0
run_profile fx17_trim_aug_spec_transformer_s304 fx17_trim_aug_spec_transformer enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 1
run_profile fx17_trim_aug_spec_transformer_weights_s304 fx17_trim_aug_spec_transformer_weights enhanced FX17 "${OUTPUT_ROOT}/FX17_trim_aug_spec_transformer_weights_s304" "${FX17_S304_IMAGE_DIR}" "${FX17_S304_MASK_DIR}" 1

run_profile fx10_fx17_trim_s304 fx10_fx17_trim no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_s304 fx10_fx17_trim_aug no_spectral FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_s304 fx10_fx17_trim_aug_spectral enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spectral_weights_s304 fx10_fx17_trim_aug_spectral_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spectral_weights_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 0
run_profile fx10_fx17_trim_aug_spec_transformer_s304 fx10_fx17_trim_aug_spec_transformer enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 1
run_profile fx10_fx17_trim_aug_spec_transformer_weights_s304 fx10_fx17_trim_aug_spec_transformer_weights enhanced FX10+FX17 "${OUTPUT_ROOT}/FX10_FX17_trim_aug_spec_transformer_weights_s304" "${FX10_FX17_S304_IMAGE_DIR}" "${FX10_FX17_S304_MASK_DIR}" 1

echo "All requested senescence profiles completed. Logs: ${LOG_DIR}"