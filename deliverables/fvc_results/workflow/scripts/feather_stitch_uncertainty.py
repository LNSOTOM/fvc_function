#!/usr/bin/env python3
"""Feather-blend overlapping uncertainty patches into a smoother stitched raster.

This is intended for visualization outputs where overlap seam lines are visible
after simple equal-weight averaging. It keeps the raw per-patch uncertainty
values, but weights patch centres more strongly than patch edges during the
stitch.
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path

import numpy as np
import rasterio


def read_uncertainty(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        array = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None and np.isfinite(nodata):
        array[array == nodata] = np.nan
    array[~np.isfinite(array)] = np.nan
    return array


def feather_weights(size: int, power: float) -> np.ndarray:
    coords = np.linspace(-1.0, 1.0, num=size, dtype=np.float32)
    ramp = 1.0 - np.abs(coords)
    ramp = np.clip(ramp, 0.0, 1.0)
    weights = np.outer(ramp, ramp)
    if power != 1.0:
        weights = np.power(weights, float(power), dtype=np.float32)
    min_weight = np.float32(1e-3)
    weights = np.maximum(weights, min_weight)
    return weights.astype(np.float32, copy=False)


def downsample_mean(array: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return array
    height, width = array.shape
    if height % factor != 0 or width % factor != 0:
        raise ValueError(
            f"Cannot downsample shape {array.shape} by integer factor {factor}; dimensions must divide evenly."
        )
    reshaped = array.reshape(height // factor, factor, width // factor, factor)
    return np.nanmean(np.nanmean(reshaped, axis=3), axis=1)


def write_output(path: Path, array: np.ndarray, reference_path: Path, *, nodata_value: float = np.nan) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(reference_path) as ref:
        profile = ref.profile.copy()
    profile.update(count=1, dtype=rasterio.float32, nodata=nodata_value, compress="DEFLATE", predictor=3)
    for key in ("INTERLEAVE", "interleave", "photometric", "PHOTOMETRIC"):
        profile.pop(key, None)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(np.float32), 1)


def stitch_patches(
    patch_paths: list[Path],
    *,
    patch_size: int,
    stride: int,
    out_height: int,
    out_width: int,
    feather_power: float,
) -> np.ndarray:
    expected_count = math.ceil((out_height - patch_size) / stride + 1) * math.ceil((out_width - patch_size) / stride + 1)
    if len(patch_paths) != expected_count:
        raise ValueError(f"Expected {expected_count} patches, found {len(patch_paths)}")

    value_sum = np.zeros((out_height, out_width), dtype=np.float32)
    weight_sum = np.zeros((out_height, out_width), dtype=np.float32)
    weights = feather_weights(patch_size, feather_power)

    index = 0
    for row_off in range(0, out_height - patch_size + 1, stride):
        for col_off in range(0, out_width - patch_size + 1, stride):
            patch = read_uncertainty(patch_paths[index])
            index += 1
            if patch.shape != (patch_size, patch_size):
                raise ValueError(f"Patch {patch_paths[index - 1]} has shape {patch.shape}, expected {(patch_size, patch_size)}")
            valid = np.isfinite(patch)
            if not np.any(valid):
                continue
            patch_weights = weights * valid.astype(np.float32)
            row_slice = slice(row_off, row_off + patch_size)
            col_slice = slice(col_off, col_off + patch_size)
            value_sum[row_slice, col_slice] += np.nan_to_num(patch, nan=0.0) * patch_weights
            weight_sum[row_slice, col_slice] += patch_weights

    stitched = np.full((out_height, out_width), np.nan, dtype=np.float32)
    valid = weight_sum > 0
    stitched[valid] = value_sum[valid] / weight_sum[valid]
    return stitched


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feather-blend overlapping uncertainty patches into a stitched raster.")
    parser.add_argument("--patch-glob", required=True, help="Glob for uncertainty patches, ordered lexicographically.")
    parser.add_argument("--reference-raster", required=True, help="Reference raster used for georeferencing output.")
    parser.add_argument("--output", required=True, help="Output stitched uncertainty raster.")
    parser.add_argument("--patch-size", type=int, required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--out-height", type=int, required=True)
    parser.add_argument("--out-width", type=int, required=True)
    parser.add_argument("--feather-power", type=float, default=1.5, help="Larger values emphasize patch centres more strongly.")
    parser.add_argument("--downsample-factor", type=int, default=1, help="Optional integer mean downsample factor after stitching.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    patch_paths = [Path(path) for path in sorted(glob.glob(args.patch_glob))]
    if not patch_paths:
        raise FileNotFoundError(f"No files matched --patch-glob={args.patch_glob!r}")
    stitched = stitch_patches(
        patch_paths,
        patch_size=int(args.patch_size),
        stride=int(args.stride),
        out_height=int(args.out_height),
        out_width=int(args.out_width),
        feather_power=float(args.feather_power),
    )
    stitched = downsample_mean(stitched, int(args.downsample_factor))
    write_output(Path(args.output), stitched, Path(args.reference_raster))
    print(f"wrote_smoothed_uncertainty={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())