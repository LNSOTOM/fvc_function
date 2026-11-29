#!/usr/bin/env python3
"""Audit MicaSense float-to-int16 reflectance scaling.

The project stores MicaSense reflectance as int16 counts, normally
``round(float_reflectance * 10000)`` with nodata ``-1``. This script reports
the decoded reflectance distribution and, when the original float raster is
provided, compares decoded tile values back to the source raster window.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds


RASTER_SUFFIXES = (".dat", ".img", ".bsq", ".bil", ".bip", ".tif", ".tiff")
DEFAULT_TILE_DIR = Path(
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/"
    "tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
)
DEFAULT_SOURCE_RASTER = Path(
    "/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/micasense_dual/"
    "level_1/20220519_SASMDD0001_dual_ortho_05.tif"
)
DEFAULT_OUTPUT_CSV = Path("logs/micasense_reflectance_scale_audit.csv")


def _resolve_raster_path(path: Path) -> Path:
    if path.suffix.lower() != ".hdr":
        return path
    for suffix in (".dat", ".img", ".bsq", ".bil", ".bip"):
        candidate = path.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return path


def _iter_rasters(tile_dir: Path) -> list[Path]:
    rasters = [path for path in tile_dir.iterdir() if path.suffix.lower() in RASTER_SUFFIXES]
    return sorted(rasters, key=_natural_sort_key)


def _natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.name)
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def _parse_scale_from_header(path: Path) -> float | None:
    header_path = path.with_suffix(".hdr")
    if not header_path.exists():
        return None
    try:
        text = header_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = re.search(r"(?im)^\s*reflectance[_ ]scale[_ ]factor\s*=\s*([-+0-9.eE]+)\s*$", text)
    if not match:
        return None
    return float(match.group(1))


def _reflectance_scale(path: Path, dataset, default: float) -> tuple[float, str]:
    tag_candidates = []
    for domain in (None, "ENVI"):
        try:
            tags = dataset.tags() if domain is None else dataset.tags(ns=domain)
        except Exception:
            tags = {}
        tag_candidates.extend(tags.items())

    for key, value in tag_candidates:
        if key.strip().lower().replace(" ", "_") == "reflectance_scale_factor":
            try:
                return float(value), f"metadata:{key}"
            except ValueError:
                pass

    header_scale = _parse_scale_from_header(path)
    if header_scale is not None:
        return header_scale, "header:reflectance_scale_factor"

    return float(default), "default"


def _band_names(dataset) -> list[str]:
    names = []
    for index, description in enumerate(dataset.descriptions, start=1):
        if description:
            names.append(description)
        else:
            names.append(f"band_{index}")
    return names


def _stats(values: np.ndarray, prefix: str) -> dict[str, float | int]:
    if values.size == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_min": np.nan,
            f"{prefix}_p01": np.nan,
            f"{prefix}_p05": np.nan,
            f"{prefix}_mean": np.nan,
            f"{prefix}_p50": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_p99": np.nan,
            f"{prefix}_max": np.nan,
        }
    percentiles = np.percentile(values, [1, 5, 50, 95, 99])
    return {
        f"{prefix}_count": int(values.size),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_p01": float(percentiles[0]),
        f"{prefix}_p05": float(percentiles[1]),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_p50": float(percentiles[2]),
        f"{prefix}_p95": float(percentiles[3]),
        f"{prefix}_p99": float(percentiles[4]),
        f"{prefix}_max": float(np.max(values)),
    }


def _source_window_for_tile(source, tile) -> tuple:
    bounds = tile.bounds
    if source.crs and tile.crs and source.crs != tile.crs:
        bounds = transform_bounds(tile.crs, source.crs, *bounds, densify_pts=21)
    window = from_bounds(*bounds, transform=source.transform)
    return window.round_offsets().round_lengths()


def _read_source_match(source, tile) -> np.ndarray:
    window = _source_window_for_tile(source, tile)
    return source.read(
        window=window,
        out_shape=(source.count, tile.height, tile.width),
        resampling=Resampling.nearest,
        boundless=False,
    )


def _comparison_stats(decoded: np.ndarray, source_values: np.ndarray, valid_mask: np.ndarray) -> dict[str, float | int]:
    source_valid = np.isfinite(source_values) & (source_values >= 0)
    comparison_mask = valid_mask & source_valid
    if not np.any(comparison_mask):
        return {
            "source_compare_pixels": 0,
            "source_absdiff_mean": np.nan,
            "source_absdiff_p95": np.nan,
            "source_absdiff_max": np.nan,
        }
    absdiff = np.abs(decoded[comparison_mask] - source_values[comparison_mask])
    return {
        "source_compare_pixels": int(absdiff.size),
        "source_absdiff_mean": float(np.mean(absdiff)),
        "source_absdiff_p95": float(np.percentile(absdiff, 95)),
        "source_absdiff_max": float(np.max(absdiff)),
    }


def audit_tile(tile_path: Path, *, default_scale: float, nodata: float | None, source=None) -> list[dict]:
    tile_path = _resolve_raster_path(tile_path)
    rows = []
    with rasterio.open(tile_path) as tile:
        scale_factor, scale_source = _reflectance_scale(tile_path, tile, default_scale)
        tile_nodata = tile.nodata if nodata is None else nodata
        raw = tile.read()
        band_names = _band_names(tile)
        source_data = _read_source_match(source, tile) if source is not None else None

        for band_index in range(raw.shape[0]):
            band = raw[band_index]
            valid_mask = np.isfinite(band)
            if tile_nodata is not None:
                valid_mask &= band != tile_nodata
            valid_raw = band[valid_mask]
            decoded = band.astype(np.float32, copy=False) / float(scale_factor)
            valid_decoded = decoded[valid_mask]
            row = {
                "tile": tile_path.name,
                "band": band_index + 1,
                "band_name": band_names[band_index],
                "dtype": str(band.dtype),
                "nodata": tile_nodata,
                "scale_factor": scale_factor,
                "scale_source": scale_source,
                "valid_fraction": float(valid_raw.size / band.size),
                "zero_fraction_valid": float(np.mean(valid_raw == 0)) if valid_raw.size else np.nan,
                "saturated_fraction_valid": float(np.mean(valid_raw >= np.iinfo(np.int16).max)) if valid_raw.size else np.nan,
            }
            row.update(_stats(valid_raw.astype(np.float32, copy=False), "raw"))
            row.update(_stats(valid_decoded, "reflectance"))

            if source_data is not None:
                row.update(_comparison_stats(decoded, source_data[band_index], valid_mask))
            rows.append(row)
    return rows


def write_csv(rows: Iterable[dict], output_csv: Path) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict], output_csv: Path) -> None:
    print(f"Wrote audit CSV: {output_csv}")
    if not rows:
        print("No raster rows audited.")
        return

    scales = sorted({(row["scale_factor"], row["scale_source"]) for row in rows})
    print("Scale factors:")
    for scale_factor, scale_source in scales:
        print(f"  {scale_factor:g} ({scale_source})")

    reflectance_means = np.asarray([row["reflectance_mean"] for row in rows], dtype=np.float64)
    reflectance_p95 = np.asarray([row["reflectance_p95"] for row in rows], dtype=np.float64)
    valid_fractions = np.asarray([row["valid_fraction"] for row in rows], dtype=np.float64)
    saturated_fractions = np.asarray([row["saturated_fraction_valid"] for row in rows], dtype=np.float64)
    print(
        "Decoded reflectance across audited band-tile rows: "
        f"mean median={np.nanmedian(reflectance_means):.5f}, "
        f"p95 median={np.nanmedian(reflectance_p95):.5f}, "
        f"valid median={np.nanmedian(valid_fractions):.3f}, "
        f"saturated max={np.nanmax(saturated_fractions):.6f}"
    )

    compare_rows = [row for row in rows if "source_compare_pixels" in row and row["source_compare_pixels"]]
    if compare_rows:
        max_absdiff = np.nanmax([row["source_absdiff_max"] for row in compare_rows])
        p95_absdiff = np.nanmedian([row["source_absdiff_p95"] for row in compare_rows])
        print(
            "Source comparison absolute difference after decoding: "
            f"median p95={p95_absdiff:.8f}, max={max_absdiff:.8f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-dir", type=Path, default=DEFAULT_TILE_DIR, help="Directory of exported int16 MicaSense tiles.")
    parser.add_argument("--tile", action="append", type=Path, default=[], help="Specific tile path to audit; can be repeated.")
    parser.add_argument("--source-raster", type=Path, default=DEFAULT_SOURCE_RASTER, help="Original float MicaSense raster for conversion comparison.")
    parser.add_argument("--no-source-compare", action="store_true", help="Skip comparison against the original float source raster.")
    parser.add_argument("--default-scale", type=float, default=10000.0, help="Fallback reflectance scale if metadata is missing.")
    parser.add_argument("--nodata", type=float, default=-1.0, help="Tile nodata value; default is the project int16 convention (-1).")
    parser.add_argument("--max-tiles", type=int, default=10, help="Maximum tiles to audit when --tile is not supplied; use 0 for all.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="CSV path for per-band audit statistics.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tile_paths = [_resolve_raster_path(path) for path in args.tile]
    if not tile_paths:
        if not args.tile_dir.is_dir():
            raise FileNotFoundError(f"Tile directory does not exist: {args.tile_dir}")
        tile_paths = _iter_rasters(args.tile_dir)
        if args.max_tiles > 0:
            tile_paths = tile_paths[: args.max_tiles]
    if not tile_paths:
        raise FileNotFoundError("No raster tiles found to audit.")

    source_context = None
    source = None
    if not args.no_source_compare:
        if args.source_raster.exists():
            source_context = rasterio.open(args.source_raster)
            source = source_context.__enter__()
        else:
            print(f"Source raster not found; continuing without source comparison: {args.source_raster}")

    try:
        rows = []
        for tile_path in tile_paths:
            rows.extend(audit_tile(tile_path, default_scale=args.default_scale, nodata=args.nodata, source=source))
        write_csv(rows, args.output_csv)
        print_summary(rows, args.output_csv)
    finally:
        if source_context is not None:
            source_context.__exit__(None, None, None)


if __name__ == "__main__":
    main()