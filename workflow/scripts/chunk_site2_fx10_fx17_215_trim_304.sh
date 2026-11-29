#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"

ORIGINAL_STACK_PATH="${FVC_SITE_SITE2_ALT}/20240310/imagery/hyspec/fx10_fx17/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm.dat"
REPAIRED_STACK_PATH="${FVC_SITE_SITE2_ALT}/20240310/imagery/hyspec/fx10_fx17/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm_scanline_repaired.dat"
if [[ -z "${STACK_PATH:-}" && -f "${REPAIRED_STACK_PATH}" ]]; then
  STACK_PATH="${REPAIRED_STACK_PATH}"
else
  STACK_PATH="${STACK_PATH:-$ORIGINAL_STACK_PATH}"
fi
GRID_SHAPEFILE="${GRID_SHAPEFILE:-${FVC_SITE_SITE2}/inputs/masks/tiles_3072/raw/annotations/gridding/grid_annotation_hyspecFX10_3072.shp}"
OUTPUT_DIR="${OUTPUT_DIR:-${FVC_SITE_SITE2}/predictors/tiles_304/hyspec/FX10_FX17_215_trim_envi_10cm}"
CLIPPER_PATH="${ROOT}/phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py"

GRID_ID_FIELD="${GRID_ID_FIELD:-id}"
ANNOTATED_FIELD="${ANNOTATED_FIELD:-annotated}"
ANNOTATED_VALUE="${ANNOTATED_VALUE:-1}"
FIXED_SIZE="${FIXED_SIZE:-304}"
FILL_VALUE="${FILL_VALUE:--1}"
INTERLEAVE="${INTERLEAVE:-BSQ}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-tiles_hyperspectral}"
ONLY_GRID_IDS="${ONLY_GRID_IDS:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

for path in "${STACK_PATH}" "${GRID_SHAPEFILE}" "${CLIPPER_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 1
  fi
done

ENV_PROJ_LIB="$(dirname "${PYTHON_BIN}")/../share/proj"
if [[ -z "${PROJ_LIB:-}" && -f "${ENV_PROJ_LIB}/proj.db" ]]; then
  export PROJ_LIB="$(cd "${ENV_PROJ_LIB}" && pwd)"
elif [[ -z "${PROJ_LIB:-}" && -d /usr/share/proj ]]; then
  export PROJ_LIB=/usr/share/proj
fi

echo "Cropping Site2 FX10_FX17_215_trim stack to ${FIXED_SIZE}x${FIXED_SIZE} ENVI tiles"
echo "  stack:  ${STACK_PATH}"
echo "  grid:   ${GRID_SHAPEFILE}"
echo "  output: ${OUTPUT_DIR}"

(
  cd "${ROOT}"
  env \
    STACK_PATH="${STACK_PATH}" \
    GRID_SHAPEFILE="${GRID_SHAPEFILE}" \
    OUTPUT_DIR="${OUTPUT_DIR}" \
    CLIPPER_PATH="${CLIPPER_PATH}" \
    GRID_ID_FIELD="${GRID_ID_FIELD}" \
    ANNOTATED_FIELD="${ANNOTATED_FIELD}" \
    ANNOTATED_VALUE="${ANNOTATED_VALUE}" \
    FIXED_SIZE="${FIXED_SIZE}" \
    FILL_VALUE="${FILL_VALUE}" \
    INTERLEAVE="${INTERLEAVE}" \
    OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    ONLY_GRID_IDS="${ONLY_GRID_IDS}" \
    "${PYTHON_BIN}" - <<'PY'
import importlib.util
import os
import sys
from pathlib import Path


def parse_id_whitelist(value: str) -> set[int] | None:
    value = value.strip()
    if not value:
        return None
    return {int(part.strip()) for part in value.split(",") if part.strip()}


clipper_path = Path(os.environ["CLIPPER_PATH"])
stack_path = Path(os.environ["STACK_PATH"])
grid_path = Path(os.environ["GRID_SHAPEFILE"])
output_dir = Path(os.environ["OUTPUT_DIR"])
output_prefix = os.environ["OUTPUT_PREFIX"]

spec = importlib.util.spec_from_file_location("site2_fixed304_clipper", clipper_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load clipper: {clipper_path}")
clipper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = clipper
spec.loader.exec_module(clipper)

output_dir.mkdir(parents=True, exist_ok=True)
for dat_path in output_dir.glob(f"{output_prefix}_*.dat"):
    for sidecar in (dat_path, dat_path.with_suffix(".hdr"), dat_path.with_suffix(dat_path.suffix + ".aux.xml")):
        if sidecar.exists():
            sidecar.unlink()

clipper.clip_raster_by_annotated_grid(
    input_raster_path=str(stack_path),
    clip_grid_shp_path=str(grid_path),
    output_raster_folder=str(output_dir),
    grid_id_field=os.environ["GRID_ID_FIELD"],
    annotated_field=os.environ["ANNOTATED_FIELD"],
    annotated_value=int(os.environ["ANNOTATED_VALUE"]),
    filter_grid_shp_path=None,
    output_type=None,
    output_prefix=output_prefix,
    output_format="ENVI",
    output_extension=".dat",
    fixed_output_size=int(os.environ["FIXED_SIZE"]),
    fixed_output_fill_value=int(os.environ["FILL_VALUE"]),
    grid_id_whitelist=parse_id_whitelist(os.environ.get("ONLY_GRID_IDS", "")),
    output_creation_options=[f"INTERLEAVE={os.environ['INTERLEAVE'].upper()}"],
)
print(f"Finished Site2 304 tiling: {output_dir}")
PY
)