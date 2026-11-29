#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

DEFAULT_ENV_PYTHON="${PYTHON_BIN}"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_ENV_PYTHON}"

INPUT_STACK="${INPUT_STACK:-${FVC_SITE_SITE2_ALT}/20240310/imagery/hyspec/fx10_fx17/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm.dat}"
OUTPUT_STACK="${OUTPUT_STACK:-${FVC_SITE_SITE2_ALT}/20240310/imagery/hyspec/fx10_fx17/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm_scanline_repaired.dat}"
FX10_OUTPUT_BAND_START="${FX10_OUTPUT_BAND_START:-${BAND_START:-1}}"
FX10_OUTPUT_BAND_END="${FX10_OUTPUT_BAND_END:-${BAND_END:-206}}"
MAX_GAP_ROWS="${MAX_GAP_ROWS:-3}"
NODATA_VALUE="${NODATA_VALUE:--1}"
OVERWRITE="${OVERWRITE:-1}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python interpreter not found: ${PYTHON_BIN}" >&2
    exit 1
  fi
fi

if [[ ! -f "${INPUT_STACK}" ]]; then
  echo "Missing input stack: ${INPUT_STACK}" >&2
  exit 1
fi

ENV_PROJ_LIB="$(dirname "${PYTHON_BIN}")/../share/proj"
if [[ -z "${PROJ_LIB:-}" && -f "${ENV_PROJ_LIB}/proj.db" ]]; then
  export PROJ_LIB="$(cd "${ENV_PROJ_LIB}" && pwd)"
elif [[ -z "${PROJ_LIB:-}" && -d /usr/share/proj ]]; then
  export PROJ_LIB=/usr/share/proj
fi

echo "Repairing thin FX10 nodata scanline gaps"
echo "  input:  ${INPUT_STACK}"
echo "  output: ${OUTPUT_STACK}"
echo "  source bands: FX10 10-215; FX17 7-96 remains unchanged"
echo "  output bands repaired: ${FX10_OUTPUT_BAND_START}-${FX10_OUTPUT_BAND_END} (FX10 source 10-215 in the combined stack)"
echo "  max gap rows: ${MAX_GAP_ROWS}"

env \
  INPUT_STACK="${INPUT_STACK}" \
  OUTPUT_STACK="${OUTPUT_STACK}" \
  FX10_OUTPUT_BAND_START="${FX10_OUTPUT_BAND_START}" \
  FX10_OUTPUT_BAND_END="${FX10_OUTPUT_BAND_END}" \
  MAX_GAP_ROWS="${MAX_GAP_ROWS}" \
  NODATA_VALUE="${NODATA_VALUE}" \
  OVERWRITE="${OVERWRITE}" \
  "${PYTHON_BIN}" - <<'PY'
import os
import re
from pathlib import Path

import numpy as np
from osgeo import gdal


gdal.UseExceptions()


def hdr_path(path: Path) -> Path:
    return path.with_suffix(".hdr")


input_stack = Path(os.environ["INPUT_STACK"])
output_stack = Path(os.environ["OUTPUT_STACK"])
band_start = int(os.environ["FX10_OUTPUT_BAND_START"])
band_end = int(os.environ["FX10_OUTPUT_BAND_END"])
max_gap_rows = int(os.environ["MAX_GAP_ROWS"])
nodata_value = int(os.environ["NODATA_VALUE"])
overwrite = os.environ.get("OVERWRITE", "0").strip().lower() in {"1", "true", "yes", "y"}

input_hdr = hdr_path(input_stack)
if input_hdr.exists():
    hdr_text = input_hdr.read_text(errors="ignore")
    range_match = re.search(r"source band ranges\s*=\s*\{([^}]*)\}", hdr_text, re.I | re.S)
    if range_match and not re.search(r"FX10\s+10-215\s*,\s*FX17\s+7-96", range_match.group(1), re.I):
        raise ValueError(f"Unexpected source band ranges in {input_hdr}: {range_match.group(1).strip()}")

if output_stack.exists():
    if not overwrite:
        raise SystemExit(f"Output exists; set OVERWRITE=1 to replace: {output_stack}")
    output_stack.unlink()
    output_hdr = hdr_path(output_stack)
    if output_hdr.exists():
        output_hdr.unlink()

src = gdal.Open(str(input_stack), gdal.GA_ReadOnly)
if src is None:
    raise RuntimeError(f"Could not open input stack: {input_stack}")

if band_start < 1 or band_end > src.RasterCount or band_end < band_start:
    raise ValueError(f"Invalid band range {band_start}-{band_end} for {src.RasterCount}-band input.")

output_stack.parent.mkdir(parents=True, exist_ok=True)
driver = gdal.GetDriverByName("ENVI")
dst = driver.CreateCopy(str(output_stack), src, strict=0, options=["INTERLEAVE=BSQ"])
if dst is None:
    raise RuntimeError(f"Could not create output stack: {output_stack}")
dst.FlushCache()

total_filled = 0
bands_changed = 0
for band_index in range(band_start, band_end + 1):
    band = dst.GetRasterBand(band_index)
    arr = band.ReadAsArray().astype(np.int32, copy=False)
    valid = arr != nodata_value

    height, width = arr.shape
    no_neighbor = max_gap_rows + 1
    above_dist = np.full((height, width), no_neighbor, dtype=np.uint16)
    below_dist = np.full((height, width), no_neighbor, dtype=np.uint16)
    above_value = np.zeros((height, width), dtype=np.int32)
    below_value = np.zeros((height, width), dtype=np.int32)

    last_dist = np.full(width, no_neighbor, dtype=np.uint16)
    last_value = np.zeros(width, dtype=np.int32)
    for row in range(height):
        last_dist = np.minimum(last_dist + 1, no_neighbor).astype(np.uint16, copy=False)
        row_valid = valid[row]
        last_dist[row_valid] = 0
        last_value[row_valid] = arr[row, row_valid]
        above_dist[row] = last_dist
        above_value[row] = last_value

    last_dist = np.full(width, no_neighbor, dtype=np.uint16)
    last_value = np.zeros(width, dtype=np.int32)
    for row in range(height - 1, -1, -1):
        last_dist = np.minimum(last_dist + 1, no_neighbor).astype(np.uint16, copy=False)
        row_valid = valid[row]
        last_dist[row_valid] = 0
        last_value[row_valid] = arr[row, row_valid]
        below_dist[row] = last_dist
        below_value[row] = last_value

    gap_rows = above_dist.astype(np.int32) + below_dist.astype(np.int32) - 1
    fill_mask = (
        ~valid
        & (above_dist > 0)
        & (below_dist > 0)
        & (above_dist <= max_gap_rows)
        & (below_dist <= max_gap_rows)
        & (gap_rows <= max_gap_rows)
    )
    filled = int(fill_mask.sum())
    if filled:
        numerator = (
            above_value[fill_mask] * below_dist[fill_mask].astype(np.int32)
            + below_value[fill_mask] * above_dist[fill_mask].astype(np.int32)
        )
        denominator = above_dist[fill_mask].astype(np.int32) + below_dist[fill_mask].astype(np.int32)
        arr[fill_mask] = np.rint(numerator / denominator).astype(np.int32)
        band.WriteArray(arr.astype(np.int16, copy=False))
        bands_changed += 1
        total_filled += filled
    band.SetNoDataValue(nodata_value)
    band.FlushCache()
    if filled:
        print(f"band {band_index}: filled {filled} pixels")

dst.FlushCache()
dst = None
src = None

if input_hdr.exists():
    hdr_path(output_stack).write_text(input_hdr.read_text(errors="ignore"))

print(f"Filled {total_filled} pixels across {bands_changed} bands.")
print(f"Wrote repaired stack: {output_stack}")
PY