#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

# Generate Site2 s224 hyperspectral patches from the existing 304 source tiles.
# Default layout writes a single top-left 224x224 corner crop per source tile
# (suffix _r00_c00). Set PATCH_ROWS / PATCH_COLS (comma-separated pixel offsets)
# to generate a multi-window grid; offsets [0,80] x [0,80] give full 304x304
# coverage with overlap=144 (stride=80).
#
# Source pattern:
#   <SRC_ROOT>/tiles_hyperspectral_<ID>.dat   (304x304x296 int16, nodata=-1, res 0.1m)
# Destination pattern:
#   <DST_ROOT>/tiles_hyperspectral_<ID>_r<row_idx>_c<col_idx>.dat
#   row_idx / col_idx are 0-based indices into PATCH_ROWS / PATCH_COLS.

ENV_PYTHON="${ENV_PYTHON:-${PYTHON_BIN}}"
SITE2_ROOT="${SITE2_ROOT:-${FVC_SITE_SITE2}}"
SRC_DIR="${SRC_DIR:-${SITE2_ROOT}/predictors/tiles_304/hyspec/FX10_FX17_215_trim_envi_10cm}"
DST_DIR="${DST_DIR:-${SITE2_ROOT}/predictors/tiles_224_crop304/hyspec/FX10_FX17_215_trim_224x2x2_crop304}"
PATCH_SIZE_PX="${PATCH_SIZE_PX:-224}"
# Either PATCH_ROW/PATCH_COL (single window, legacy) or PATCH_ROWS/PATCH_COLS
# (comma-separated offsets, multi-window grid).
PATCH_ROW="${PATCH_ROW:-0}"
PATCH_COL="${PATCH_COL:-0}"
PATCH_ROWS="${PATCH_ROWS:-0,80}"
PATCH_COLS="${PATCH_COLS:-0,80}"
ONLY_GRID_IDS="${ONLY_GRID_IDS:-}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "Source dir missing: ${SRC_DIR}" >&2
  exit 1
fi

mkdir -p "${DST_DIR}"

echo "Cropping Site2 hyspec patches"
echo "  src:        ${SRC_DIR}"
echo "  dst:        ${DST_DIR}"
echo "  patch:      ${PATCH_SIZE_PX}x${PATCH_SIZE_PX}"
echo "  rows:       ${PATCH_ROWS}"
echo "  cols:       ${PATCH_COLS}"
echo "  overwrite:  ${OVERWRITE}"
[[ -n "${ONLY_GRID_IDS}" ]] && echo "  only IDs:   ${ONLY_GRID_IDS}"

env \
  SRC_DIR="${SRC_DIR}" \
  DST_DIR="${DST_DIR}" \
  PATCH_SIZE_PX="${PATCH_SIZE_PX}" \
  PATCH_ROWS="${PATCH_ROWS}" \
  PATCH_COLS="${PATCH_COLS}" \
  ONLY_GRID_IDS="${ONLY_GRID_IDS}" \
  OVERWRITE="${OVERWRITE}" \
  DRY_RUN="${DRY_RUN}" \
  "${ENV_PYTHON}" - <<'PY'
import os
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


src_dir = Path(os.environ["SRC_DIR"])
dst_dir = Path(os.environ["DST_DIR"])
patch = int(os.environ["PATCH_SIZE_PX"])
row_offsets = [int(v.strip()) for v in os.environ["PATCH_ROWS"].split(",") if v.strip()]
col_offsets = [int(v.strip()) for v in os.environ["PATCH_COLS"].split(",") if v.strip()]
if not row_offsets or not col_offsets:
    raise SystemExit("PATCH_ROWS and PATCH_COLS must contain at least one offset each")
overwrite = os.environ.get("OVERWRITE", "0").lower() in {"1", "true", "yes", "y", "on"}
dry_run = os.environ.get("DRY_RUN", "0").lower() in {"1", "true", "yes", "y", "on"}

whitelist_raw = os.environ.get("ONLY_GRID_IDS", "").strip()
whitelist = None
if whitelist_raw:
    whitelist = {int(p.strip()) for p in whitelist_raw.split(",") if p.strip()}

id_re = re.compile(r"tiles_hyperspectral_(\d+)\.dat$")
sources = sorted(src_dir.glob("tiles_hyperspectral_*.dat"))
if not sources:
    raise SystemExit(f"No source tiles found in {src_dir}")

processed = 0
skipped = 0
for src in sources:
    m = id_re.search(src.name)
    if not m:
        continue
    tile_id = int(m.group(1))
    if whitelist is not None and tile_id not in whitelist:
        continue

    with rasterio.open(src) as ds:
        src_profile = ds.profile.copy()
        src_width, src_height = ds.width, ds.height
        for row_idx, row_off in enumerate(row_offsets):
            for col_idx, col_off in enumerate(col_offsets):
                if src_width < col_off + patch or src_height < row_off + patch:
                    raise SystemExit(
                        f"Source {src.name} ({src_width}x{src_height}) too small for "
                        f"{patch}x{patch} crop at row={row_off} col={col_off}"
                    )
                dst = dst_dir / f"tiles_hyperspectral_{tile_id}_r{row_idx:02d}_c{col_idx:02d}.dat"
                if dst.exists() and not overwrite:
                    skipped += 1
                    continue
                window = Window(col_off, row_off, patch, patch)
                data = ds.read(window=window)
                transform = ds.window_transform(window)
                profile = src_profile.copy()
                profile.update(
                    driver="ENVI",
                    width=patch,
                    height=patch,
                    transform=transform,
                    interleave="bsq",
                )
                profile.pop("compress", None)
                profile.pop("tiled", None)
                if dry_run:
                    print(f"DRY: {src.name} -> {dst.name}  bands={data.shape[0]} off=({row_off},{col_off})")
                    processed += 1
                    continue
                for sidecar in (dst, dst.with_suffix(".hdr"), dst.with_suffix(dst.suffix + ".aux.xml")):
                    if sidecar.exists():
                        sidecar.unlink()
                with rasterio.open(dst, "w", **profile) as out:
                    out.write(data)
                processed += 1

print(f"Done. processed={processed} skipped_existing={skipped} dst={dst_dir}")
PY
