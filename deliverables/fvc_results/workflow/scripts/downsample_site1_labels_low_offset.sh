#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"
SCRIPT_PATH="${ROOT}/phase_2_reference_data/step_5_downsampling_labels/downsampling_labels_majvote.py"
SITE_ROOT="${FVC_SITE_SITE1}"

TARGET_LAYOUT_10CM_RAW="${TARGET_LAYOUT_10CM:-304}"
case "$(printf '%s' "${TARGET_LAYOUT_10CM_RAW}" | tr '[:upper:]' '[:lower:]')" in
  307|307px)
    TARGET_LAYOUT_10CM="307"
    REF_10CM_SUFFIX="307px"
    STAGE_SUFFIX=""
    OUT_10CM_FX10_NAME="downsample_10cm_mode_fx10_215_from_5cm_307px"
    OUT_10CM_FX17_NAME="downsample_10cm_mode_fx17_from_5cm_307px"
    OUT_10CM_STACK_NAME="downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_307px"
    ;;
  304|304px)
    TARGET_LAYOUT_10CM="304"
    REF_10CM_SUFFIX="304px"
    STAGE_SUFFIX="_304"
    OUT_10CM_FX10_NAME="downsample_10cm_mode_fx10_215_from_5cm_304px"
    OUT_10CM_FX17_NAME="downsample_10cm_mode_fx17_from_5cm_304px"
    OUT_10CM_STACK_NAME="downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px"
    ;;
  *)
    echo "Unsupported TARGET_LAYOUT_10CM=${TARGET_LAYOUT_10CM_RAW}. Use 307, 307px, 304 or 304px." >&2
    exit 1
    ;;
esac

INPUT_1CM_DIR="${INPUT_1CM_DIR:-${SITE_ROOT}/inputs/masks/tiles_3072/raw/fvc_class/annotation_raster_1cm_clean}"
MASK_OUTPUT_ROOT="${MASK_OUTPUT_ROOT:-${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class}"
OUT_5CM_DIR="${OUT_5CM_DIR:-${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid}"
OUT_10CM_FX10_DIR="${OUT_10CM_FX10_DIR:-${MASK_OUTPUT_ROOT}/${OUT_10CM_FX10_NAME}}"
OUT_10CM_FX17_DIR="${OUT_10CM_FX17_DIR:-${MASK_OUTPUT_ROOT}/${OUT_10CM_FX17_NAME}}"
OUT_10CM_STACK_DIR="${OUT_10CM_STACK_DIR:-${MASK_OUTPUT_ROOT}/${OUT_10CM_STACK_NAME}}"

REF_5CM_DIR="${REF_5CM_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid}"
REF_10CM_FX10_DIR="${REF_10CM_FX10_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_${REF_10CM_SUFFIX}}"
REF_10CM_FX17_DIR="${REF_10CM_FX17_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_${REF_10CM_SUFFIX}}"
REF_10CM_STACK_DIR="${REF_10CM_STACK_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_${REF_10CM_SUFFIX}}"

RUN_5CM="${RUN_5CM:-0}"
RUN_10CM_FX10="${RUN_10CM_FX10:-1}"
RUN_10CM_FX17="${RUN_10CM_FX17:-1}"
RUN_10CM_STACK="${RUN_10CM_STACK:-1}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

if [[ ! -f "${SCRIPT_PATH}" ]]; then
  echo "Missing script: ${SCRIPT_PATH}" >&2
  exit 1
fi

require_dir() {
  local label="$1"
  local path="$2"
  if [[ ! -d "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

run_stage() {
  local stage_name="$1"
  local input_dir="$2"
  local output_dir="$3"
  local target_resolution="$4"
  local reference_dir="$5"
  local output_prefix="$6"

  echo "============================================================"
  echo "Running ${stage_name}"
  echo "  input_dir:       ${input_dir}"
  echo "  output_dir:      ${output_dir}"
  echo "  target_res:      ${target_resolution}"
  echo "  reference_dir:   ${reference_dir}"
  echo "  output_prefix:   ${output_prefix}"

  require_dir "input dir for ${stage_name}" "${input_dir}"
  require_dir "reference dir for ${stage_name}" "${reference_dir}"
  mkdir -p "${output_dir}"

  (
    cd "${ROOT}"
    env \
      SITE_NAME="${stage_name}" \
      INPUT_DIR="${input_dir}" \
      OUTPUT_DIR="${output_dir}" \
      TARGET_RESOLUTION="${target_resolution}" \
      CRS="EPSG:7854" \
      REFERENCE_DIR="${reference_dir}" \
      RESAMPLING_METHOD="mode" \
      OUTPUT_PREFIX="${output_prefix}" \
      REQUIRE_REFERENCE=1 \
      VALIDATE_GRID=1 \
      WRITE_INTEGER_STATS=1 \
      RUN_POST_CHECK=1 \
      POST_CHECK_MAX=5 \
      "${PYTHON_BIN}" "${SCRIPT_PATH}"
  )
}

if [[ "${RUN_5CM}" == "1" ]]; then
  run_stage \
    "DD0001_1cm_to_5cm_low_offset" \
    "${INPUT_1CM_DIR}" \
    "${OUT_5CM_DIR}" \
    "0.05" \
    "${REF_5CM_DIR}" \
    "mask_tiles_multispectral"
fi

if [[ "${RUN_10CM_FX10}" == "1" ]]; then
  run_stage \
    "DD0001_5cm_to_10cm_fx10_low_offset${STAGE_SUFFIX}" \
    "${OUT_5CM_DIR}" \
    "${OUT_10CM_FX10_DIR}" \
    "0.1" \
    "${REF_10CM_FX10_DIR}" \
    "mask_tiles_hyperspectral"
fi

if [[ "${RUN_10CM_FX17}" == "1" ]]; then
  run_stage \
    "DD0001_5cm_to_10cm_fx17_low_offset${STAGE_SUFFIX}" \
    "${OUT_5CM_DIR}" \
    "${OUT_10CM_FX17_DIR}" \
    "0.1" \
    "${REF_10CM_FX17_DIR}" \
    "mask_tiles_hyperspectral"
fi

if [[ "${RUN_10CM_STACK}" == "1" ]]; then
  run_stage \
    "DD0001_5cm_to_10cm_fx10_fx17_low_offset${STAGE_SUFFIX}" \
    "${OUT_5CM_DIR}" \
    "${OUT_10CM_STACK_DIR}" \
    "0.1" \
    "${REF_10CM_STACK_DIR}" \
    "mask_tiles_hyperspectral"
fi

cat <<EOF
Finished low-offset label downsampling.

10 cm layout: ${TARGET_LAYOUT_10CM}px

Default outputs:
  5 cm multispectral: ${OUT_5CM_DIR}
  10 cm FX10:         ${OUT_10CM_FX10_DIR}
  10 cm FX17:         ${OUT_10CM_FX17_DIR}
  10 cm FX10+FX17:    ${OUT_10CM_STACK_DIR}

This workflow minimizes offset by:
  1. downsampling 1 cm labels to exact 5 cm predictor tiles with majority vote
  2. downsampling those 5 cm masks to exact 10 cm predictor tiles with majority vote

Examples:
  bash scripts/downsample_site1_labels_low_offset.sh
  TARGET_LAYOUT_10CM=304 bash scripts/downsample_site1_labels_low_offset.sh
  TARGET_LAYOUT_10CM=304 RUN_10CM_FX10=0 bash scripts/downsample_site1_labels_low_offset.sh
  RUN_10CM_FX10=0 RUN_10CM_FX17=1 RUN_10CM_STACK=1 bash scripts/downsample_site1_labels_low_offset.sh
  RUN_5CM=0 RUN_10CM_FX10=1 RUN_10CM_FX17=0 bash scripts/downsample_site1_labels_low_offset.sh
EOF