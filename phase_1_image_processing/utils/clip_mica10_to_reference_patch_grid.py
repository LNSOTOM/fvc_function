#!/usr/bin/env python3
"""Clip a 10 cm MicaSense ortho onto an existing reference patch grid.

For every reference tile (for example the FX10_FX17 ``152_crop304_ov76``
predictor or mask patches), this clips the MICA 10 cm orthomosaic onto that
tile's EXACT grid (bounds, width/height, pixel size) with nearest-neighbour
resampling, so the outputs share the same footprint as the 5 cm
``304_crop608_ov152`` MICA patches and stay pixel-aligned with the 10 cm masks.

Outputs are ENVI int16 tiles named ``tiles_multispectral_<suffix>.dat`` where
``<suffix>`` (for example ``109_r00_c01``) is taken from the reference tile
name.

Environment variables:
  INPUT_ORTHO     path to the 10 cm MICA ENVI ortho (.dat)
  REFERENCE_DIR   directory with reference tiles (.dat or .tif)
  OUTPUT_DIR      output directory for the clipped ENVI tiles
  OUTPUT_PREFIX   output name prefix (default: tiles_multispectral)
  RESAMPLING      gdalwarp resampling (default: near)
  OUTPUT_TYPE     gdal output type: Int16 or Float32 (default: Int16)
  NODATA          nodata value for src and dst (default: -1)
  OUTPUT_SCALE    integer pixel-scale multiplier vs the reference grid
                  (default 1; e.g. 2 writes 608 px 5 cm tiles from a
                  304 px 10 cm reference, same bounds)
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from osgeo import gdal

try:
    from envi_hdr_propagation import append_missing_hdr_lines, extract_propagated_lines, source_hdr_for
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from envi_hdr_propagation import append_missing_hdr_lines, extract_propagated_lines, source_hdr_for

gdal.UseExceptions()

SUFFIX_RE = re.compile(r"(?:mask_)?tiles_(?:hyperspectral|multispectral)_(\d+(?:_r\d+_c\d+)?)$")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def list_reference_tiles(reference_dir: Path) -> list[tuple[str, Path]]:
    tiles = []
    for path in sorted(reference_dir.iterdir()):
        if path.suffix.lower() not in {".dat", ".tif", ".tiff", ".img"}:
            continue
        match = SUFFIX_RE.match(path.stem)
        if match:
            tiles.append((match.group(1), path))
    return tiles


def main() -> int:
    input_ortho = Path(_env(
        "INPUT_ORTHO",
        "/home/laura/Documents/data_model/imagery/mica/20220519_SASMDD0001_dual_ortho_10_int16.dat",
    ))
    reference_dir = Path(_env(
        "REFERENCE_DIR",
        "/home/laura/Documents/data_model/masks/tiles_152_crop304_ov76/raw/fvc_class/"
        "downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76",
    ))
    output_dir = Path(_env(
        "OUTPUT_DIR",
        "/home/laura/Documents/data_model/predictors/mica_10/"
        "tiles_multispectral_int16_envi_152_crop304_ov76",
    ))
    output_prefix = _env("OUTPUT_PREFIX", "tiles_multispectral")
    resampling = _env("RESAMPLING", "near")
    output_type_name = _env("OUTPUT_TYPE", "Int16")
    output_type = gdal.GDT_Float32 if output_type_name.lower() == "float32" else gdal.GDT_Int16
    nodata = float(_env("NODATA", "-1"))
    output_scale = int(_env("OUTPUT_SCALE", "1"))

    if not input_ortho.exists():
        print(f"❌ Input ortho not found: {input_ortho}")
        return 1
    if not reference_dir.is_dir():
        print(f"❌ Reference dir not found: {reference_dir}")
        return 1

    tiles = list_reference_tiles(reference_dir)
    if not tiles:
        print(f"❌ No reference tiles found in {reference_dir}")
        return 1

    src = gdal.Open(str(input_ortho))
    src_gt = src.GetGeoTransform()
    src_left = src_gt[0]
    src_top = src_gt[3]
    src_right = src_left + src.RasterXSize * src_gt[1]
    src_bottom = src_top + src.RasterYSize * src_gt[5]
    # Keep the ortho's CRS on outputs; the grids are co-registered, so this is
    # a pure clip (no datum shift) even if reference tiles carry another tag.
    src_srs = src.GetProjection()
    src = None

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input ortho:   {input_ortho}")
    print(f"Reference dir: {reference_dir} ({len(tiles)} tiles)")
    print(f"Output dir:    {output_dir}")

    written = 0
    skipped = 0
    src_hdr = source_hdr_for(input_ortho)
    hdr_lines = extract_propagated_lines(src_hdr) if src_hdr else []
    for suffix, ref_path in tiles:
        ref_ds = gdal.Open(str(ref_path))
        gt = ref_ds.GetGeoTransform()
        left, top = gt[0], gt[3]
        right = left + ref_ds.RasterXSize * gt[1]
        bottom = top + ref_ds.RasterYSize * gt[5]
        width, height = ref_ds.RasterXSize * output_scale, ref_ds.RasterYSize * output_scale
        ref_ds = None

        if left < src_left - 1e-6 or right > src_right + 1e-6 \
                or bottom < src_bottom - 1e-6 or top > src_top + 1e-6:
            print(f"  ⚠️  {suffix}: reference extent outside ortho, skipping")
            skipped += 1
            continue

        out_path = output_dir / f"{output_prefix}_{suffix}.dat"
        gdal.Warp(
            str(out_path),
            str(input_ortho),
            format="ENVI",
            srcSRS=src_srs,
            dstSRS=src_srs,
            outputBounds=(left, bottom, right, top),
            width=width,
            height=height,
            resampleAlg=resampling,
            outputType=output_type,
            srcNodata=nodata,
            dstNodata=nodata,
        )
        append_missing_hdr_lines(out_path.with_suffix(".hdr"), hdr_lines)
        written += 1

    print(f"✅ Wrote {written} tiles, skipped {skipped}")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
