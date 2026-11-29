#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"
SCRIPT_PATH="${ROOT}/phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_envi.py"

INPUT_RASTER_PATH="${INPUT_RASTER_PATH:-${FVC_SITE_SITE1_ALT}/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif}"
GRID_SHAPEFILE_PATH="${GRID_SHAPEFILE_PATH:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_614.shp}"
OUTPUT_RASTER_FOLDER_ENVI="${OUTPUT_RASTER_FOLDER_ENVI:-${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid}"
OUTPUT_RASTER_FOLDER_TIF="${OUTPUT_RASTER_FOLDER_TIF:-${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_614grid}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

for path in "${INPUT_RASTER_PATH}" "${GRID_SHAPEFILE_PATH}" "${SCRIPT_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 1
  fi
done

echo "Regenerating site1 5 cm multispectral predictors from grid_annotation_614.shp"
echo "  input raster:  ${INPUT_RASTER_PATH}"
echo "  grid shp:      ${GRID_SHAPEFILE_PATH}"
echo "  ENVI output:   ${OUTPUT_RASTER_FOLDER_ENVI}"
echo "  GeoTIFF output:${OUTPUT_RASTER_FOLDER_TIF}"

(
  cd "${ROOT}"
  env \
    INPUT_RASTER_PATH="${INPUT_RASTER_PATH}" \
    GRID_SHAPEFILE_PATH="${GRID_SHAPEFILE_PATH}" \
    OUTPUT_RASTER_FOLDER_ENVI="${OUTPUT_RASTER_FOLDER_ENVI}" \
    OUTPUT_RASTER_FOLDER_TIF="${OUTPUT_RASTER_FOLDER_TIF}" \
    GRID_ID_FIELD="id" \
    ANNOTATED_FIELD="annotated" \
    ANNOTATED_VALUE="1" \
    "${PYTHON_BIN}" "${SCRIPT_PATH}"
)

cat <<EOF
Finished regenerating 5 cm multispectral predictors.

Outputs:
  ${OUTPUT_RASTER_FOLDER_ENVI}
  ${OUTPUT_RASTER_FOLDER_TIF}
EOF