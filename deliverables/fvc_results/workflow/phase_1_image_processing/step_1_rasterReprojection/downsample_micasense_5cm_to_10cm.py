#!/usr/bin/env python3
"""Downsample a MicaSense ENVI orthomosaic from 5 cm to 10 cm.

The default input is the mounted Windows I: drive path for SASMDD0001. The
output is an ENVI ``.dat`` raster beside the input, with a matching ``.hdr``.
Average resampling is used because the input is scaled reflectance int16 data.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


DEFAULT_WINDOWS_INPUT = (
    r"I:\calperumResearch\SASMDD0001\20220519\micasense_dual\level_1"
    r"\data_int16\20220519_SASMDD0001_dual_ortho_05_int16.dat"
)


def windows_path_to_wsl(path: str | os.PathLike[str]) -> Path:
    """Convert ``I:\\...`` style paths to WSL ``/mnt/i/...`` paths."""
    path_text = str(path)
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", path_text)
    if match:
        drive, rest = match.groups()
        return Path("/mnt") / drive.lower() / Path(rest.replace("\\", "/"))
    return Path(path_text)


def default_output_path(input_path: Path) -> Path:
    """Build the default 10 cm output path from a 5 cm input filename."""
    name = input_path.name
    replacements = [
        ("_05_int16.dat", "_10_int16.dat"),
        ("_05.dat", "_10.dat"),
        ("05_int16.dat", "10_int16.dat"),
    ]
    for old, new in replacements:
        if old in name:
            return input_path.with_name(name.replace(old, new))
    return input_path.with_name(f"{input_path.stem}_10cm{input_path.suffix}")


def output_grid_for_resolution(src: rasterio.io.DatasetReader, target_resolution: float):
    """Return transform, width, and height for the same bounds at target resolution."""
    left, bottom, right, top = src.bounds
    width = int(math.ceil((right - left) / target_resolution))
    height = int(math.ceil((top - bottom) / target_resolution))
    transform = from_origin(left, top, target_resolution, target_resolution)
    return transform, width, height


def round_to_dtype(values: np.ndarray, dtype: str | np.dtype, nodata: float | None) -> np.ndarray:
    """Round average-resampled values back to the source integer dtype."""
    out_dtype = np.dtype(dtype)
    if not np.issubdtype(out_dtype, np.integer):
        return values.astype(out_dtype, copy=False)

    info = np.iinfo(out_dtype)
    rounded = np.rint(values)
    if nodata is not None:
        rounded = np.where(values == nodata, nodata, rounded)
    return np.clip(rounded, info.min, info.max).astype(out_dtype, copy=False)


def copy_envi_tags(src: rasterio.io.DatasetReader, dst: rasterio.io.DatasetWriter) -> None:
    """Copy dataset and ENVI metadata tags that rasterio can preserve safely."""
    if src.tags():
        dst.update_tags(**src.tags())

    envi_tags = src.tags(ns="ENVI")
    if envi_tags:
        structural_keys = {
            "samples",
            "lines",
            "bands",
            "header_offset",
            "header offset",
            "file_type",
            "file type",
            "data_type",
            "data type",
            "description",
            "map_info",
            "map info",
        }
        safe_tags = {key: value for key, value in envi_tags.items() if key.lower() not in structural_keys}
        if safe_tags:
            dst.update_tags(ns="ENVI", **safe_tags)


def downsample_micasense_5cm_to_10cm(
    input_path: Path,
    output_path: Path,
    *,
    target_resolution: float = 0.10,
    resampling: Resampling = Resampling.average,
    overwrite: bool = False,
    dry_run: bool = False,
) -> Path:
    """Downsample a scaled int16 MicaSense ENVI raster to 10 cm."""
    input_path = windows_path_to_wsl(input_path)
    output_path = windows_path_to_wsl(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input raster not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Output path must be different from the input path; refusing to overwrite the source raster."
        )
    if output_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_path}")

    with rasterio.open(input_path) as src:
        dst_transform, dst_width, dst_height = output_grid_for_resolution(src, target_resolution)
        profile = src.profile.copy()
        profile.update(
            driver="ENVI",
            width=dst_width,
            height=dst_height,
            transform=dst_transform,
            dtype=src.dtypes[0],
            nodata=src.nodata,
            interleave=src.profile.get("interleave", src.tags(ns="ENVI").get("interleave", "band")),
        )

        print("Input:")
        print(f"  path:   {input_path}")
        print(f"  size:   {src.width} x {src.height}")
        print(f"  bands:  {src.count}")
        print(f"  dtype:  {src.dtypes[0]}")
        print(f"  nodata: {src.nodata}")
        print(f"  res:    {src.res}")
        print("Output:")
        print(f"  path:   {output_path}")
        print(f"  size:   {dst_width} x {dst_height}")
        print(f"  dtype:  {profile['dtype']}")
        print(f"  res:    ({target_resolution}, {target_resolution})")

        if dry_run:
            print("Dry run only; no output written.")
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            copy_envi_tags(src, dst)
            for band_idx in range(1, src.count + 1):
                destination = np.full((dst_height, dst_width), src.nodata, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, band_idx),
                    destination=destination,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs=src.crs,
                    dst_nodata=src.nodata,
                    resampling=resampling,
                )
                dst.write(round_to_dtype(destination, src.dtypes[band_idx - 1], src.nodata), band_idx)
                print(f"Wrote band {band_idx}/{src.count}")

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Downsample a 5 cm MicaSense ENVI int16 orthomosaic to 10 cm ENVI int16."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_WINDOWS_INPUT,
        help="Input .dat path. Windows drive paths like I:\\... are converted to /mnt/i/...",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .dat path. Defaults to the input filename with 05 replaced by 10.",
    )
    parser.add_argument("--target-resolution", type=float, default=0.10, help="Output pixel size in metres.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned work without writing output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = windows_path_to_wsl(args.input)
    output_path = windows_path_to_wsl(args.output) if args.output else default_output_path(input_path)
    downsample_micasense_5cm_to_10cm(
        input_path,
        output_path,
        target_resolution=args.target_resolution,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
