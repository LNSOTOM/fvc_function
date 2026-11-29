#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"

BUILD_GRIDS_SCRIPT="${ROOT}/scripts/build_site1_alignment_grids.sh"
REGEN_MULTISPEC_SCRIPT="${ROOT}/scripts/regenerate_site1_multispec_5cm_614.sh"
DOWNSAMPLE_SCRIPT="${ROOT}/scripts/downsample_site1_labels_low_offset.sh"
HYSPEC_RUNNER="${ROOT}/phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py"
STACK_SCRIPT="${ROOT}/utils/stack_fx10_fx17_tiles_envi.py"

SITE_ROOT="${SITE_ROOT:-${FVC_SITE_SITE1}}"
GRID_DIR="${GRID_DIR:-${SITE_ROOT}/inputs/masks/tiles_3072/pv_class/annotations/gridding}"

MS_614_GRID="${MS_614_GRID:-${GRID_DIR}/grid_annotation_614.shp}"
FX10_307_GRID="${FX10_307_GRID:-${GRID_DIR}/grid_annotation_hyspecFX10_307.shp}"
FX17_307_GRID="${FX17_307_GRID:-${GRID_DIR}/grid_annotation_hyspecFX17_307.shp}"

MS_5CM_ENVI_DIR="${MS_5CM_ENVI_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid}"
MS_5CM_TIF_DIR="${MS_5CM_TIF_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_614grid}"

FX10_MOSAIC="${FX10_MOSAIC:-${SITE_ROOT}/hypspec/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat}"
FX10_RAW_DIR="${FX10_RAW_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_raw_envi_307px}"
FX10_SUBSET_DIR="${FX10_SUBSET_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_307px}"
FX10_BAND_MIN="${FX10_BAND_MIN:-10}"
FX10_BAND_MAX="${FX10_BAND_MAX:-205}"

FX17_MOSAIC="${FX17_MOSAIC:-${SITE_ROOT}/hypspec/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat}"
FX17_RAW_DIR="${FX17_RAW_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX17_raw_envi_307px}"
FX17_SUBSET_DIR="${FX17_SUBSET_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_307px}"
FX17_BAND_MIN="${FX17_BAND_MIN:-3}"
FX17_BAND_MAX="${FX17_BAND_MAX:-96}"

STACK_OUTPUT_DIR="${STACK_OUTPUT_DIR:-${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_307px}"
HYSPEC_FIXED_SIZE="${HYSPEC_FIXED_SIZE:-307}"

RUN_BUILD_GRIDS="${RUN_BUILD_GRIDS:-1}"
RUN_REGEN_MULTISPEC="${RUN_REGEN_MULTISPEC:-1}"
RUN_REGEN_FX10="${RUN_REGEN_FX10:-1}"
RUN_REGEN_FX17="${RUN_REGEN_FX17:-1}"
RUN_REGEN_STACK="${RUN_REGEN_STACK:-1}"
RUN_DOWNSAMPLE="${RUN_DOWNSAMPLE:-1}"
RUN_10CM_STACK_IN_DOWNSAMPLE="${RUN_10CM_STACK_IN_DOWNSAMPLE:-1}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

for path in \
  "${BUILD_GRIDS_SCRIPT}" \
  "${REGEN_MULTISPEC_SCRIPT}" \
  "${DOWNSAMPLE_SCRIPT}" \
  "${HYSPEC_RUNNER}" \
  "${STACK_SCRIPT}" \
  "${FX10_MOSAIC}" \
  "${FX17_MOSAIC}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 1
  fi
done

run_cmd() {
  echo
  echo "+ $*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

echo "Refreshing site1 derived grids, predictors, and low-offset labels"
echo "  site_root:        ${SITE_ROOT}"
echo "  grid_dir:         ${GRID_DIR}"
echo "  python:           ${PYTHON_BIN}"
echo "  hyspec_size:      ${HYSPEC_FIXED_SIZE}px"
echo "  fx10_bands:       ${FX10_BAND_MIN}..${FX10_BAND_MAX}"
echo "  fx17_bands:       ${FX17_BAND_MIN}..${FX17_BAND_MAX}"
echo "  dry_run:          ${DRY_RUN}"

if [[ "${RUN_BUILD_GRIDS}" == "1" ]]; then
  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    GRID_DIR="${GRID_DIR}" \
    RUN_MS_614=1 \
    RUN_FX10_307=1 \
    RUN_FX17_307=1 \
    bash "${BUILD_GRIDS_SCRIPT}"
fi

if [[ "${RUN_REGEN_MULTISPEC}" == "1" ]]; then
  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    GRID_SHAPEFILE_PATH="${MS_614_GRID}" \
    OUTPUT_RASTER_FOLDER_ENVI="${MS_5CM_ENVI_DIR}" \
    OUTPUT_RASTER_FOLDER_TIF="${MS_5CM_TIF_DIR}" \
    bash "${REGEN_MULTISPEC_SCRIPT}"
fi

if [[ "${RUN_REGEN_FX10}" == "1" ]]; then
  run_cmd env \
    CLIP_MODE=fixed256 \
    "${PYTHON_BIN}" \
    "${HYSPEC_RUNNER}" \
    --sensor fx10 \
    --mosaic "${FX10_MOSAIC}" \
    --grid "${FX10_307_GRID}" \
    --out-raw "${FX10_RAW_DIR}" \
    --out-subset "${FX10_SUBSET_DIR}" \
    --fixed-size "${HYSPEC_FIXED_SIZE}" \
    --fx10-band-min "${FX10_BAND_MIN}" \
    --fx10-band-max "${FX10_BAND_MAX}"
fi

if [[ "${RUN_REGEN_FX17}" == "1" ]]; then
  run_cmd env \
    CLIP_MODE=fixed256 \
    "${PYTHON_BIN}" \
    "${HYSPEC_RUNNER}" \
    --sensor fx17 \
    --mosaic "${FX17_MOSAIC}" \
    --grid "${FX17_307_GRID}" \
    --out-raw "${FX17_RAW_DIR}" \
    --out-subset "${FX17_SUBSET_DIR}" \
    --fixed-size "${HYSPEC_FIXED_SIZE}" \
    --fx17-band-min "${FX17_BAND_MIN}" \
    --fx17-band-max "${FX17_BAND_MAX}"
fi

if [[ "${RUN_REGEN_STACK}" == "1" ]]; then
  run_cmd "${PYTHON_BIN}" \
    "${STACK_SCRIPT}" \
    --fx10-dir "${FX10_SUBSET_DIR}" \
    --fx17-dir "${FX17_SUBSET_DIR}" \
    --output-dir "${STACK_OUTPUT_DIR}" \
    --overwrite
fi

if [[ "${RUN_DOWNSAMPLE}" == "1" ]]; then
  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    REF_5CM_DIR="${MS_5CM_ENVI_DIR}" \
    REF_10CM_FX10_DIR="${FX10_SUBSET_DIR}" \
    REF_10CM_FX17_DIR="${FX17_SUBSET_DIR}" \
    REF_10CM_STACK_DIR="${STACK_OUTPUT_DIR}" \
    RUN_10CM_STACK="${RUN_10CM_STACK_IN_DOWNSAMPLE}" \
    bash "${DOWNSAMPLE_SCRIPT}"
fi

cat <<EOF
Finished site1 alignment refresh workflow.

Derived grids:
  ${MS_614_GRID}
  ${FX10_307_GRID}
  ${FX17_307_GRID}

Regenerated predictor outputs:
  ${MS_5CM_ENVI_DIR}
  ${FX10_SUBSET_DIR}
  ${FX17_SUBSET_DIR}
  ${STACK_OUTPUT_DIR}

Downsampling refs used:
  5 cm: ${MS_5CM_ENVI_DIR}
  10 cm FX10: ${FX10_SUBSET_DIR}
  10 cm FX17: ${FX17_SUBSET_DIR}
  10 cm FX10+FX17: ${STACK_OUTPUT_DIR}

Examples:
  DRY_RUN=1 bash scripts/refresh_site1_alignment_and_labels.sh
  bash scripts/refresh_site1_alignment_and_labels.sh
  RUN_DOWNSAMPLE=0 bash scripts/refresh_site1_alignment_and_labels.sh
EOF