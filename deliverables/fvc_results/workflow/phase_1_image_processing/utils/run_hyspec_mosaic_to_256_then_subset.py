#!/usr/bin/env python3
"""Crop hyperspectral mosaic -> fixed-size ENVI tiles (raw bands) -> subset bands.

This wires together:
- The 256 clipper:
  phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/
    2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py
- The ENVI band subsetter:
  phase_1_image_processing/step_5_stackBands_predictors/
    5_4_stack_hyspec_by_wavelength_ranges_envi.py

Requirements / intent
- Cropping uses fixed-size window read/write (no resampling) when:
    - `--fixed-size <px>` is provided, OR
    - `CLIP_MODE=fixed256` (default), which yields 256x256
- Raw tiles keep ALL bands available in the mosaic (e.g., FX10=1..224, FX17=1..112)
- Subset tiles select the training band ranges:
    FX10: 10..205
    FX17: 3..96

Example (only grid id 65)
python phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py \
  --sensor fx10 \
  --mosaic /data/.../FX10__..._Mosaic_refl.dat \
  --grid /data/.../grid_annotation_hyspecFX10_256.shp \
  --out-raw /data/.../tiles_256/hyspec/FX10_raw_envi \
  --out-subset /data/.../tiles_256/hyspec/FX10_10_196_envi \
    --fixed-size 307 \
  --only-grid-ids 65

Example (both sensors)
python phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py \
  --sensor both \
  --fx10-mosaic /data/.../FX10__..._Mosaic_refl.dat \
  --fx17-mosaic /data/.../FX17__..._Mosaic_refl.dat \
  --grid /data/.../grid_annotation_hyspecFX10_256.shp \
  --fx10-out-raw /data/.../tiles_256/hyspec/FX10_raw_envi \
    --fx10-out-subset /data/.../tiles_256/hyspec/FX10_10_205_envi \
  --fx17-out-raw /data/.../tiles_256/hyspec/FX17_raw_envi \
  --fx17-out-subset /data/.../tiles_256/hyspec/FX17_3_96_envi
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    # Register so dataclasses and pickling logic work reliably.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_only_ids(s: str | None) -> set[int] | None:
    if not s:
        return None
    ids = {int(x.strip()) for x in str(s).split(",") if x.strip()}
    return ids or None


def _run_one(
    *,
    sensor: str,
    mosaic: str,
    grid: str,
    out_raw: str,
    out_subset: str,
    band_min: int,
    band_max: int,
    only_ids: set[int] | None,
    fixed_size: int | None,
):
    repo_root = Path(__file__).resolve().parents[2]

    clipper_path = repo_root / (
        "phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/"
        "2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py"
    )
    stacker_path = repo_root / (
        "phase_1_image_processing/step_5_stackBands_predictors/5_4_stack_hyspec_by_wavelength_ranges_envi.py"
    )

    clipper = _load_module("hyspec_256_clipper", clipper_path)
    stacker = _load_module("hyspec_band_subsetter", stacker_path)

    clip_mode = os.getenv("CLIP_MODE", "fixed256").strip().lower()
    if fixed_size is not None:
        fixed_output_size = int(fixed_size)
    else:
        fixed_output_size = 256 if clip_mode == "fixed256" else None

    print(f"[{sensor}] clip_mode={clip_mode} fixed_output_size={fixed_output_size} mosaic={mosaic}")

    # 1) Crop mosaic -> 256 raw ENVI tiles (keeps ALL source bands)
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=mosaic,
        clip_grid_shp_path=grid,
        output_raster_folder=out_raw,
        grid_id_field="id",
        annotated_field="annotated",
        annotated_value=1,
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
    band_range = stacker.BandRangeSpec(name=f"{band_min}_{band_max}", band_min=int(band_min), band_max=int(band_max))

    only_filenames = None
    if only_ids:
        only_filenames = {f"tiles_hyperspectral_{gid}.dat" for gid in only_ids}

    stacker.stack_envi_tiles_by_band_range(
        input_dir=out_raw,
        output_dir=out_subset,
        band_range=band_range,
        only_filenames=only_filenames,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", choices=["fx10", "fx17", "both"], required=True)

    ap.add_argument("--mosaic", help="Mosaic path when running a single sensor")
    ap.add_argument("--out-raw", help="Raw output folder when running a single sensor")
    ap.add_argument("--out-subset", help="Subset output folder when running a single sensor")

    ap.add_argument("--fx10-mosaic")
    ap.add_argument("--fx10-out-raw")
    ap.add_argument("--fx10-out-subset")

    ap.add_argument("--fx17-mosaic")
    ap.add_argument("--fx17-out-raw")
    ap.add_argument("--fx17-out-subset")

    ap.add_argument("--grid", required=True)
    ap.add_argument("--only-grid-ids", default=None, help="Optional comma-separated grid ids to process (e.g., 65 or 65,96)")
    ap.add_argument(
        "--fixed-size",
        type=int,
        default=None,
        help="Optional fixed crop size in pixels (e.g., 307 for 307x307). Overrides CLIP_MODE.",
    )

    # Allow overrides, but default to requested training ranges
    ap.add_argument("--fx10-band-min", type=int, default=10)
    ap.add_argument("--fx10-band-max", type=int, default=205)
    ap.add_argument("--fx17-band-min", type=int, default=3)
    ap.add_argument("--fx17-band-max", type=int, default=96)

    args = ap.parse_args()

    only_ids = _parse_only_ids(args.only_grid_ids)

    if args.sensor in {"fx10", "fx17"}:
        if not (args.mosaic and args.out_raw and args.out_subset):
            raise SystemExit("For --sensor fx10|fx17, you must provide --mosaic, --out-raw, --out-subset")
        if args.sensor == "fx10":
            _run_one(
                sensor="fx10",
                mosaic=args.mosaic,
                grid=args.grid,
                out_raw=args.out_raw,
                out_subset=args.out_subset,
                band_min=args.fx10_band_min,
                band_max=args.fx10_band_max,
                only_ids=only_ids,
                fixed_size=args.fixed_size,
            )
        else:
            _run_one(
                sensor="fx17",
                mosaic=args.mosaic,
                grid=args.grid,
                out_raw=args.out_raw,
                out_subset=args.out_subset,
                band_min=args.fx17_band_min,
                band_max=args.fx17_band_max,
                only_ids=only_ids,
                fixed_size=args.fixed_size,
            )
        return

    # both
    missing = [
        name
        for name, val in [
            ("--fx10-mosaic", args.fx10_mosaic),
            ("--fx10-out-raw", args.fx10_out_raw),
            ("--fx10-out-subset", args.fx10_out_subset),
            ("--fx17-mosaic", args.fx17_mosaic),
            ("--fx17-out-raw", args.fx17_out_raw),
            ("--fx17-out-subset", args.fx17_out_subset),
        ]
        if not val
    ]
    if missing:
        raise SystemExit("For --sensor both you must provide: " + ", ".join(missing))

    _run_one(
        sensor="fx10",
        mosaic=args.fx10_mosaic,
        grid=args.grid,
        out_raw=args.fx10_out_raw,
        out_subset=args.fx10_out_subset,
        band_min=args.fx10_band_min,
        band_max=args.fx10_band_max,
        only_ids=only_ids,
        fixed_size=args.fixed_size,
    )
    _run_one(
        sensor="fx17",
        mosaic=args.fx17_mosaic,
        grid=args.grid,
        out_raw=args.fx17_out_raw,
        out_subset=args.fx17_out_subset,
        band_min=args.fx17_band_min,
        band_max=args.fx17_band_max,
        only_ids=only_ids,
        fixed_size=args.fixed_size,
    )


if __name__ == "__main__":
    main()
