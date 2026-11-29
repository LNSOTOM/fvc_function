#!/usr/bin/env python3
"""Check whether a prediction raster matches a reference mask orientation.

This utility compares a predicted class raster against a reference mask and
reports whether the native orientation is the best match, or whether a rotated
or flipped variant fits substantially better.

It can also resample the prediction onto the mask grid with nearest-neighbor
when their transforms or shapes differ.

Example:
    python check_mask_prediction_orientation.py \
        --mask /path/to/mask.tif \
        --prediction /path/to/stitched_prediction.tif
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


@dataclass
class RasterInfo:
    array: np.ndarray
    transform: object
    crs: object
    nodata: object
    shape: tuple[int, int]
    bounds: tuple[float, float, float, float]


def _parse_ignore_values(raw_values: list[str]) -> list[float]:
    parsed = []
    for raw in raw_values:
        text = raw.strip().lower()
        if not text:
            continue
        if text == "nan":
            parsed.append(float("nan"))
        else:
            parsed.append(float(raw))
    return parsed


def _read_single_band(path: str) -> RasterInfo:
    with rasterio.open(path) as src:
        array = src.read(1)
        return RasterInfo(
            array=array,
            transform=src.transform,
            crs=src.crs,
            nodata=src.nodata,
            shape=(src.height, src.width),
            bounds=src.bounds,
        )


def _values_close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def _transform_close(left, right, tol: float = 1e-9) -> bool:
    return all(_values_close(a, b, tol=tol) for a, b in zip(left, right))


def _same_grid(mask: RasterInfo, prediction: RasterInfo) -> bool:
    return (
        mask.shape == prediction.shape
        and mask.crs == prediction.crs
        and _transform_close(mask.transform, prediction.transform)
    )


def _align_prediction_to_mask(mask: RasterInfo, prediction: RasterInfo) -> np.ndarray:
    destination = np.zeros(mask.shape, dtype=prediction.array.dtype)
    reproject(
        source=prediction.array,
        destination=destination,
        src_transform=prediction.transform,
        src_crs=prediction.crs,
        src_nodata=prediction.nodata,
        dst_transform=mask.transform,
        dst_crs=mask.crs,
        dst_nodata=prediction.nodata,
        resampling=Resampling.nearest,
    )
    return destination


def _valid_mask(array: np.ndarray, nodata, ignore_values: list[float]) -> np.ndarray:
    valid = np.ones(array.shape, dtype=bool)

    if np.issubdtype(array.dtype, np.floating):
        valid &= ~np.isnan(array)

    if nodata is not None:
        if isinstance(nodata, float) and math.isnan(nodata):
            valid &= ~np.isnan(array)
        else:
            valid &= array != nodata

    for ignore_value in ignore_values:
        if isinstance(ignore_value, float) and math.isnan(ignore_value):
            valid &= ~np.isnan(array)
        else:
            valid &= array != ignore_value

    return valid


def _compute_scores(mask_array: np.ndarray, pred_array: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {
            "valid_pixels": 0,
            "agreement": float("nan"),
            "miou": float("nan"),
        }

    mask_values = mask_array[valid]
    pred_values = pred_array[valid]
    agreement = float(np.mean(mask_values == pred_values))

    classes = sorted(set(np.unique(mask_values).tolist()) | set(np.unique(pred_values).tolist()))
    ious = []
    for cls in classes:
        mask_cls = mask_values == cls
        pred_cls = pred_values == cls
        union = np.logical_or(mask_cls, pred_cls).sum()
        if union == 0:
            continue
        inter = np.logical_and(mask_cls, pred_cls).sum()
        ious.append(float(inter) / float(union))

    miou = float(np.mean(ious)) if ious else float("nan")
    return {
        "valid_pixels": valid_count,
        "agreement": agreement,
        "miou": miou,
    }


def _variants(array: np.ndarray) -> list[tuple[str, np.ndarray]]:
    return [
        ("identity", array),
        ("rot90", np.rot90(array, 1)),
        ("rot180", np.rot90(array, 2)),
        ("rot270", np.rot90(array, 3)),
        ("flip_ud", np.flipud(array)),
        ("flip_lr", np.fliplr(array)),
        ("rot90_flip_ud", np.flipud(np.rot90(array, 1))),
        ("rot90_flip_lr", np.fliplr(np.rot90(array, 1))),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check prediction/mask orientation agreement")
    parser.add_argument("--mask", required=True, help="Reference mask raster path")
    parser.add_argument("--prediction", required=True, help="Prediction raster path")
    parser.add_argument(
        "--ignore-value",
        action="append",
        default=["-1"],
        help="Value to ignore during comparison. Can be given multiple times. Default: -1",
    )
    parser.add_argument(
        "--skip-reproject",
        action="store_true",
        help="Skip reprojecting prediction to the mask grid when grids differ",
    )
    args = parser.parse_args()

    ignore_values = _parse_ignore_values(args.ignore_value)
    mask = _read_single_band(args.mask)
    prediction = _read_single_band(args.prediction)

    print("Mask metadata")
    print(f"  shape: {mask.shape}")
    print(f"  crs: {mask.crs}")
    print(f"  transform: {mask.transform}")
    print(f"  bounds: {mask.bounds}")
    print(f"  nodata: {mask.nodata}")
    print("Prediction metadata")
    print(f"  shape: {prediction.shape}")
    print(f"  crs: {prediction.crs}")
    print(f"  transform: {prediction.transform}")
    print(f"  bounds: {prediction.bounds}")
    print(f"  nodata: {prediction.nodata}")

    grid_match = _same_grid(mask, prediction)
    print(f"Same grid: {grid_match}")

    if grid_match:
        aligned_prediction = prediction.array
    elif args.skip_reproject:
        aligned_prediction = prediction.array
        print("Prediction was not reprojected; comparison will only be meaningful if shapes already match.")
    else:
        if mask.crs is None or prediction.crs is None:
            raise ValueError("Cannot reproject when either raster has no CRS. Use --skip-reproject if intentional.")
        aligned_prediction = _align_prediction_to_mask(mask, prediction)
        print("Prediction was reprojected to the mask grid with nearest-neighbor resampling.")

    mask_valid = _valid_mask(mask.array, mask.nodata, ignore_values)

    results = []
    for variant_name, variant_array in _variants(aligned_prediction):
        if variant_array.shape != mask.array.shape:
            print(
                f"Skipping variant {variant_name}: shape {variant_array.shape} does not match mask shape {mask.array.shape}."
            )
            continue

        pred_valid = _valid_mask(variant_array, prediction.nodata, ignore_values)
        valid = mask_valid & pred_valid
        scores = _compute_scores(mask.array, variant_array, valid)
        results.append((variant_name, scores))

    if not results:
        raise ValueError("No comparable orientation variants were available.")

    results.sort(key=lambda item: (item[1]["miou"], item[1]["agreement"]), reverse=True)

    print("\nOrientation scores")
    for variant_name, scores in results:
        agreement = scores["agreement"]
        miou = scores["miou"]
        valid_pixels = scores["valid_pixels"]
        print(
            f"  {variant_name:14s} agreement={agreement:.4f} miou={miou:.4f} valid_pixels={valid_pixels}"
        )

    best_variant, best_scores = results[0]
    native_scores = next(scores for name, scores in results if name == "identity")

    print("\nBest orientation")
    print(
        f"  {best_variant} agreement={best_scores['agreement']:.4f} miou={best_scores['miou']:.4f}"
    )
    print("Native orientation")
    print(
        f"  identity agreement={native_scores['agreement']:.4f} miou={native_scores['miou']:.4f}"
    )

    if best_variant == "identity":
        print("\nConclusion: the prediction already matches the mask orientation best in its native layout.")
    else:
        print(
            "\nConclusion: a transformed prediction matches better than the native layout, "
            f"which suggests an orientation mismatch. Best variant: {best_variant}."
        )


if __name__ == "__main__":
    main()