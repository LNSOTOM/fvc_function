#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"
GRID_SCRIPT="${ROOT}/phase_1_image_processing/utils/build_aligned_grid_from_raster.py"

MS_5CM_RASTER="${MS_5CM_RASTER:-${FVC_SITE_SITE1_ALT}/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif}"
FX10_RASTER="${FX10_RASTER:-${FVC_SITE_SITE1}/hypspec/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat}"
FX17_RASTER="${FX17_RASTER:-${FVC_SITE_SITE1}/hypspec/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat}"

GRID_DIR="${GRID_DIR:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/pv_class/annotations/gridding}"
SITE_PARENT_GRID="${SITE_PARENT_GRID:-${GRID_DIR}/grid_annotation_3072.shp}"
FX10_PARENT_GRID="${FX10_PARENT_GRID:-${GRID_DIR}/grid_annotation_hyspecFX10_3072.shp}"
MS_614_PARENT_GRID="${MS_614_PARENT_GRID:-${FX10_PARENT_GRID}}"
FX10_307_PARENT_GRID="${FX10_307_PARENT_GRID:-${FX10_PARENT_GRID}}"
FX17_307_PARENT_GRID="${FX17_307_PARENT_GRID:-${FX10_PARENT_GRID}}"
ANNOTATED_FIELD="${ANNOTATED_FIELD:-annotated}"
ID_FIELD="${ID_FIELD:-id}"
SOURCE_ID_FIELD="${SOURCE_ID_FIELD:-id}"

RUN_MS_614="${RUN_MS_614:-1}"
RUN_FX10_307="${RUN_FX10_307:-1}"
RUN_FX17_307="${RUN_FX17_307:-1}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

if [[ ! -f "${GRID_SCRIPT}" ]]; then
  echo "Missing grid script: ${GRID_SCRIPT}" >&2
  exit 1
fi

run_grid() {
  local raster="$1"
  local output_shp="$2"
  local tile_px="$3"
  local source_grid="$4"

  if [[ ! -f "${raster}" ]]; then
    echo "Missing raster: ${raster}" >&2
    exit 1
  fi

  if [[ ! -f "${source_grid}" ]]; then
    echo "Missing source grid: ${source_grid}" >&2
    exit 1
  fi

  echo "Building $(basename "${output_shp}") from $(basename "${raster}") ..."
  (
    cd "${ROOT}"
    "${PYTHON_BIN}" "${GRID_SCRIPT}" \
      --raster "${raster}" \
      --output-shp "${output_shp}" \
      --tile-width-px "${tile_px}" \
      --source-grid "${source_grid}" \
      --annotated-field "${ANNOTATED_FIELD}" \
      --id-field "${ID_FIELD}" \
      --source-id-field "${SOURCE_ID_FIELD}"
  )
}

if [[ "${RUN_MS_614}" == "1" ]]; then
  run_grid \
    "${MS_5CM_RASTER}" \
    "${GRID_DIR}/grid_annotation_614.shp" \
    614 \
    "${MS_614_PARENT_GRID}"
fi

if [[ "${RUN_FX10_307}" == "1" ]]; then
  run_grid \
    "${FX10_RASTER}" \
    "${GRID_DIR}/grid_annotation_hyspecFX10_307.shp" \
    307 \
    "${FX10_307_PARENT_GRID}"
fi

if [[ "${RUN_FX17_307}" == "1" ]]; then
  run_grid \
    "${FX17_RASTER}" \
    "${GRID_DIR}/grid_annotation_hyspecFX17_307.shp" \
    307 \
    "${FX17_307_PARENT_GRID}"
fi

cat <<EOF
Finished.

Default outputs:
  ${GRID_DIR}/grid_annotation_614.shp
  ${GRID_DIR}/grid_annotation_hyspecFX10_307.shp
  ${GRID_DIR}/grid_annotation_hyspecFX17_307.shp

Default parent grid for all derived outputs:
  ${FX10_PARENT_GRID}

Run only one grid, for example:
  RUN_MS_614=1 RUN_FX10_307=0 RUN_FX17_307=0 bash scripts/build_site1_alignment_grids.sh
EOF