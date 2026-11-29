#!/usr/bin/env python3
"""FX10 pipeline: crop original mosaic -> 256 ENVI tiles (raw bands) -> subset bands.

Goal
- Crop directly from the *original* FX10 mosaic into 256x256 tiles.
- Preserve raw values and dtype (e.g., Int16) and keep all bands (e.g., 1..224).
- Then subset those 256 tiles to a band range (e.g., 10..205) into a second folder.

This script is intentionally minimal: it wires together the existing clipper and
band-subsetter.

Example
python phase_1_image_processing/utils/run_fx10_mosaic_to_256_then_subset.py \
  --mosaic /data/.../FX10__..._Mosaic_refl.dat \
  --grid /data/.../grid_annotation_hyspecFX10_256.shp \
  --out-raw /data/.../tiles_256/hyspec/FX10_raw_envi \
  --out-subset /data/.../tiles_256/hyspec/FX10_420_950_envi \
    --band-min 10 --band-max 205 \
  --only-grid-ids 65
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules to keep dataclasses happy
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mosaic", required=True, help="Path to original FX10 mosaic raster (ENVI .dat preferred)")
    ap.add_argument("--grid", required=True, help="Path to 256 grid shapefile (must have id + annotated)")
    ap.add_argument("--out-raw", required=True, help="Output folder for raw 256 ENVI tiles (bands 1..N)")
    ap.add_argument("--out-subset", required=True, help="Output folder for subset ENVI tiles")
    ap.add_argument("--band-min", type=int, required=True, help="Subset start band (1-based, inclusive)")
    ap.add_argument("--band-max", type=int, required=True, help="Subset end band (1-based, inclusive)")
    ap.add_argument("--annotated-field", default="annotated")
    ap.add_argument("--annotated-value", type=int, default=1)
    ap.add_argument("--grid-id-field", default="id")
    ap.add_argument("--clip-mode", choices=["fixed256", "extent"], default="fixed256")
    ap.add_argument(
        "--only-grid-ids",
        default=None,
        help="Optional: comma-separated grid ids to process (e.g., 65 or 65,96)",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]

    clipper_path = repo_root / (
        "phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/"
        "2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py"
    )
    stacker_path = repo_root / (
        "phase_1_image_processing/step_5_stackBands_predictors/5_4_stack_hyspec_by_wavelength_ranges_envi.py"
    )

    clipper = _load_module("fx10_256_clipper", clipper_path)
    stacker = _load_module("fx10_band_subsetter", stacker_path)

    only_ids = None
    if args.only_grid_ids:
        only_ids = {int(x.strip()) for x in str(args.only_grid_ids).split(",") if x.strip()}

    fixed_output_size = 256 if args.clip_mode == "fixed256" else None

    # 1) Crop mosaic -> 256 raw ENVI tiles (keep all bands)
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=args.mosaic,
        clip_grid_shp_path=args.grid,
        output_raster_folder=args.out_raw,
        grid_id_field=args.grid_id_field,
        annotated_field=args.annotated_field,
        annotated_value=args.annotated_value,
        filter_grid_shp_path=None,
        output_type=None,  # preserve dtype
        output_prefix="tiles_hyperspectral",
        output_format="ENVI",
        output_extension=".dat",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=0 if fixed_output_size is not None else None,
        grid_id_whitelist=only_ids,
    )

    # 2) Subset raw 256 ENVI tiles -> band range
    band_range = stacker.BandRangeSpec(name=f"{args.band_min}_{args.band_max}", band_min=args.band_min, band_max=args.band_max)

    only_filenames = None
    if only_ids:
        only_filenames = {f"tiles_hyperspectral_{gid}.dat" for gid in only_ids}

    stacker.stack_envi_tiles_by_band_range(
        input_dir=args.out_raw,
        output_dir=args.out_subset,
        band_range=band_range,
        only_filenames=only_filenames,
    )


if __name__ == "__main__":
    main()
