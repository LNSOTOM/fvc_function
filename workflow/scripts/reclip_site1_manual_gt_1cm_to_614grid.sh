#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"
SCRIPT_PATH="${ROOT}/phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256_mask.py"

INPUT_RASTER_PATH="${INPUT_RASTER_PATH:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/annotation_raster_1cm_multispec_clean}"
CLIP_GRID_SHAPEFILE_PATH="${CLIP_GRID_SHAPEFILE_PATH:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_614.shp}"
OUTPUT_RASTER_FOLDER="${OUTPUT_RASTER_FOLDER:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/annotation_raster_1cm_multispec_clean_614grid}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

for path in "${SCRIPT_PATH}" "${CLIP_GRID_SHAPEFILE_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 1
  fi
done

if [[ ! -d "${INPUT_RASTER_PATH}" && ! -f "${INPUT_RASTER_PATH}" ]]; then
  echo "Missing input raster path: ${INPUT_RASTER_PATH}" >&2
  exit 1
fi

echo "Reclipping site1 manual GT 1 cm masks to the 614 grid"
echo "  input:   ${INPUT_RASTER_PATH}"
echo "  grid:    ${CLIP_GRID_SHAPEFILE_PATH}"
echo "  output:  ${OUTPUT_RASTER_FOLDER}"

(
  cd "${ROOT}"
  env \
    INPUT_RASTER_PATH="${INPUT_RASTER_PATH}" \
    CLIP_GRID_SHAPEFILE_PATH="${CLIP_GRID_SHAPEFILE_PATH}" \
    OUTPUT_RASTER_FOLDER="${OUTPUT_RASTER_FOLDER}" \
    GRID_ID_FIELD="id" \
    ANNOTATED_FIELD="annotated" \
    ANNOTATED_VALUE="1" \
    FORCE_SPATIAL_MATCH=1 \
    "${PYTHON_BIN}" "${SCRIPT_PATH}"
)

cat <<EOF
Finished reclipping manual GT 1 cm masks to the 614 grid.

Output folder:
  ${OUTPUT_RASTER_FOLDER}
EOF