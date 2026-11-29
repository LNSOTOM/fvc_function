#!/usr/bin/env python3
"""Tile an ortho into fixed-size, non-overlapping ENVI tiles on its own grid.

Generates a regular row-major grid anchored at the raster origin and writes
one ENVI tile per full cell (edge remainders are dropped). Tile IDs follow
row-major spatial order (top-left -> right, then next row), matching the
project convention.

Environment variables:
  INPUT_ORTHO     path to the source ENVI/GeoTIFF ortho
  OUTPUT_DIR      output directory
  TILE_SIZE       tile size in pixels (default 304)
  OUTPUT_PREFIX   output name prefix (default tiles_multispectral)
  NODATA          nodata value (default -1)
  ID_START        first tile id (default 1)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from osgeo import gdal

try:
    from envi_hdr_propagation import append_missing_hdr_lines, extract_propagated_lines, source_hdr_for
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from envi_hdr_propagation import append_missing_hdr_lines, extract_propagated_lines, source_hdr_for

gdal.UseExceptions()


def _env(name, default):
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


def main() -> int:
    input_ortho = Path(_env("INPUT_ORTHO", ""))
    output_dir = Path(_env("OUTPUT_DIR", ""))
    tile_size = int(_env("TILE_SIZE", "304"))
    prefix = _env("OUTPUT_PREFIX", "tiles_multispectral")
    nodata = float(_env("NODATA", "-1"))
    id_start = int(_env("ID_START", "1"))

    if not input_ortho.exists():
        print(f"❌ INPUT_ORTHO not found: {input_ortho}")
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)

    ds = gdal.Open(str(input_ortho))
    cols, rows = ds.RasterXSize, ds.RasterYSize
    n_cols = cols // tile_size
    n_rows = rows // tile_size
    print(f"Input {cols}x{rows}px -> grid {n_rows} rows x {n_cols} cols of {tile_size}px "
          f"({n_rows * n_cols} tiles, dropping {cols - n_cols * tile_size}px right / "
          f"{rows - n_rows * tile_size}px bottom remainder)")

    tile_id = id_start
    src_hdr = source_hdr_for(input_ortho)
    hdr_lines = extract_propagated_lines(src_hdr) if src_hdr else []
    for r in range(n_rows):
        for c in range(n_cols):
            out = output_dir / f"{prefix}_{tile_id}.dat"
            gdal.Translate(
                str(out),
                ds,
                format="ENVI",
                srcWin=[c * tile_size, r * tile_size, tile_size, tile_size],
                noData=nodata,
            )
            append_missing_hdr_lines(out.with_suffix(".hdr"), hdr_lines)
            tile_id += 1
    ds = None
    print(f"✅ Wrote {tile_id - id_start} tiles to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
