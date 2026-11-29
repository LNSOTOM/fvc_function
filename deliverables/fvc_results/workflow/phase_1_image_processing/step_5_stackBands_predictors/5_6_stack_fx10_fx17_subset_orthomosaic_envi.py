#!/usr/bin/env python3
"""Stack selected FX10 and FX17 orthomosaic bands into one ENVI cube.

This is the full-orthomosaic equivalent of the tiling subset workflow:
- FX10 bands 10..215 by default
- FX17 bands 7..96 by default

FX17 is aligned to the FX10 grid with a VRT when needed, and the output is
written window by window so the full raster is never loaded into memory. The
output dtype follows the FX10 source dtype.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

from osgeo import gdal


gdal.UseExceptions()

SPECTRAL_LIST_KEYS = ["wavelength", "fwhm", "band names", "bbl"]


def _load_base_stacker():
    base_path = Path(__file__).with_name("5_5_stack_fx10_fx17_orthomosaic_envi.py")
    spec = importlib.util.spec_from_file_location("fx10_fx17_ortho_base_stacker", str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load base stacker: {base_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_base_stacker()


def _subset_tokens(tokens: list[str], band_indices: list[int]) -> list[str]:
    if not tokens:
        return []
    if max(band_indices, default=0) <= len(tokens):
        return [tokens[index - 1] for index in band_indices]
    if len(tokens) >= len(band_indices):
        return tokens[: len(band_indices)]
    return []


def _band_names_from_hdr(hdr_text: str, band_indices: list[int], prefix: str) -> list[str]:
    tokens = BASE._parse_envi_list_tokens(BASE._extract_envi_block(hdr_text, "band names"))
    selected_tokens = _subset_tokens(tokens, band_indices)
    if len(selected_tokens) == len(band_indices):
        return [f'"{prefix}_{token.strip().strip(chr(34)).strip(chr(39))}"' for token in selected_tokens]
    return [f'"{prefix}_Band_{index:03d}"' for index in band_indices]


def _wavelength_tokens_from_band_names(hdr_text: str, band_indices: list[int]) -> list[str]:
    tokens = BASE._parse_envi_list_tokens(BASE._extract_envi_block(hdr_text, "band names"))
    selected_tokens = _subset_tokens(tokens, band_indices)
    wavelengths = []
    for token in selected_tokens:
        clean_token = token.strip().strip(chr(34)).strip(chr(39))
        match = re.search(r"\(([-+]?[0-9]*\.?[0-9]+)\)\s*$", clean_token)
        if match is None:
            return []
        wavelengths.append(match.group(1))
    return wavelengths if len(wavelengths) == len(band_indices) else []


def _combined_subset_hdr_text(
    *,
    output_hdr_text: str,
    fx10_hdr_text: str,
    fx17_hdr_text: str,
    fx10_band_indices: list[int],
    fx17_band_indices: list[int],
) -> str:
    text = output_hdr_text
    fx10_count = len(fx10_band_indices)
    fx17_count = len(fx17_band_indices)
    total_count = fx10_count + fx17_count

    for key in SPECTRAL_LIST_KEYS:
        fx10_tokens = BASE._parse_envi_list_tokens(BASE._extract_envi_block(fx10_hdr_text, key))
        fx17_tokens = BASE._parse_envi_list_tokens(BASE._extract_envi_block(fx17_hdr_text, key))

        if key == "band names":
            fx10_tokens = _band_names_from_hdr(fx10_hdr_text, fx10_band_indices, "FX10")
            fx17_tokens = _band_names_from_hdr(fx17_hdr_text, fx17_band_indices, "FX17")
        elif key == "wavelength":
            fx10_tokens = _subset_tokens(fx10_tokens, fx10_band_indices) or _wavelength_tokens_from_band_names(
                fx10_hdr_text,
                fx10_band_indices,
            )
            fx17_tokens = _subset_tokens(fx17_tokens, fx17_band_indices) or _wavelength_tokens_from_band_names(
                fx17_hdr_text,
                fx17_band_indices,
            )
        else:
            fx10_tokens = _subset_tokens(fx10_tokens, fx10_band_indices)
            fx17_tokens = _subset_tokens(fx17_tokens, fx17_band_indices)

        combined = []
        if fx10_tokens:
            combined.extend(fx10_tokens)
        if fx17_tokens:
            combined.extend(fx17_tokens)
        if combined:
            text = BASE._replace_or_append_block(text, key, BASE._format_envi_list_block(key, combined))

    fx10_units = BASE._get_scalar_value(BASE._extract_envi_block(fx10_hdr_text, "wavelength units"))
    fx17_units = BASE._get_scalar_value(BASE._extract_envi_block(fx17_hdr_text, "wavelength units"))
    units = fx10_units or fx17_units
    if units:
        text = BASE._replace_or_append_block(text, "wavelength units", f"wavelength units = {units}")
    elif BASE._extract_envi_block(text, "wavelength"):
        text = BASE._replace_or_append_block(text, "wavelength units", "wavelength units = Nanometers")

    default_bands = BASE._choose_output_default_bands(total_count)
    if default_bands:
        text = BASE._replace_or_append_block(
            text,
            "default bands",
            f"default bands = {{{', '.join(str(band) for band in default_bands)}}}",
        )

    text = BASE._replace_or_append_block(text, "sensor stack", "sensor stack = {FX10, FX17}")
    text = BASE._replace_or_append_block(text, "source sensors", "source sensors = {FX10, FX17}")
    text = BASE._replace_or_append_block(text, "source band counts", f"source band counts = {{{fx10_count}, {fx17_count}}}")
    text = BASE._replace_or_append_block(
        text,
        "source band ranges",
        f"source band ranges = {{FX10 {fx10_band_indices[0]}-{fx10_band_indices[-1]}, FX17 {fx17_band_indices[0]}-{fx17_band_indices[-1]}}}",
    )
    return text


def _resolve_band_indices(source_ds, sensor_name: str, band_min: int, band_max: int) -> list[int]:
    band_min = int(band_min)
    band_max = int(band_max)
    source_count = int(source_ds.RasterCount)
    if band_min < 1 or band_max < 1:
        raise ValueError(f"{sensor_name} band range must use 1-based bands >= 1.")
    if band_max < band_min:
        raise ValueError(f"{sensor_name} band max must be >= band min.")
    if band_max > source_count:
        raise ValueError(f"{sensor_name} requested bands {band_min}-{band_max}, but source has {source_count} bands.")
    return list(range(band_min, band_max + 1))


def stack_subset_orthomosaics(
    *,
    fx10_path: Path,
    fx17_path: Path,
    output_path: Path,
    fx10_band_min: int,
    fx10_band_max: int,
    fx17_band_min: int,
    fx17_band_max: int,
    overwrite: bool,
    resample_alg: str,
    interleave: str,
    chunk_size: int,
) -> Path:
    if output_path.exists() and not overwrite:
        print(f"Output exists, skipping: {output_path}")
        return output_path
    if output_path.exists():
        output_path.unlink()
        hdr_path = BASE._hdr_path(output_path)
        if hdr_path.exists():
            hdr_path.unlink()

    fx10_ds = gdal.Open(str(fx10_path), gdal.GA_ReadOnly)
    fx17_ds = gdal.Open(str(fx17_path), gdal.GA_ReadOnly)
    if fx10_ds is None:
        raise RuntimeError(f"Unable to open FX10 raster: {fx10_path}")
    if fx17_ds is None:
        raise RuntimeError(f"Unable to open FX17 raster: {fx17_path}")

    aligned_vrt = None
    aligned_vrt_path = ""
    out_ds = None
    try:
        fx17_read_ds = fx17_ds
        if not BASE._same_grid(fx10_ds, fx17_ds):
            print(f"Aligning FX17 to FX10 grid with {resample_alg} VRT.")
            aligned_vrt, aligned_vrt_path = BASE._build_aligned_vrt(fx17_ds, fx10_ds, resample_alg=resample_alg)
            fx17_read_ds = aligned_vrt

        fx10_band_indices = _resolve_band_indices(fx10_ds, "FX10", fx10_band_min, fx10_band_max)
        fx17_band_indices = _resolve_band_indices(fx17_read_ds, "FX17", fx17_band_min, fx17_band_max)
        total_count = len(fx10_band_indices) + len(fx17_band_indices)
        xsize = int(fx10_ds.RasterXSize)
        ysize = int(fx10_ds.RasterYSize)
        output_dtype = fx10_ds.GetRasterBand(1).DataType

        print(
            f"Stacking FX10 bands {fx10_band_indices[0]}-{fx10_band_indices[-1]} "
            f"({len(fx10_band_indices)}) and FX17 bands {fx17_band_indices[0]}-{fx17_band_indices[-1]} "
            f"({len(fx17_band_indices)})."
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        driver = gdal.GetDriverByName("ENVI")
        out_ds = driver.Create(
            str(output_path),
            xsize,
            ysize,
            total_count,
            output_dtype,
            options=[f"INTERLEAVE={str(interleave).upper()}"] if interleave else None,
        )
        if out_ds is None:
            raise RuntimeError(f"Failed to create output raster: {output_path}")

        out_ds.SetGeoTransform(fx10_ds.GetGeoTransform())
        out_ds.SetProjection(fx10_ds.GetProjection())

        output_band_index = 1
        for source_ds, prefix, band_indices in ((fx10_ds, "FX10", fx10_band_indices), (fx17_read_ds, "FX17", fx17_band_indices)):
            for source_band_index in band_indices:
                source_band = source_ds.GetRasterBand(source_band_index)
                output_band = out_ds.GetRasterBand(output_band_index)
                source_desc = (source_band.GetDescription() or f"Band_{source_band_index:03d}").strip()
                BASE._copy_band_metadata(source_band, output_band, f"{prefix}_{source_desc}")
                print(f"Writing {prefix} band {source_band_index}/{source_ds.RasterCount} -> output band {output_band_index}/{total_count}")
                BASE._copy_band_windows(source_band, output_band, xsize=xsize, ysize=ysize, chunk_size=chunk_size)
                output_band.FlushCache()
                output_band_index += 1

        out_ds.FlushCache()
        out_ds = None

        output_hdr = BASE._hdr_path(output_path)
        fx10_hdr = BASE._hdr_path(fx10_path)
        fx17_hdr = BASE._hdr_path(fx17_path)
        if output_hdr.exists() and fx10_hdr.exists() and fx17_hdr.exists():
            merged_hdr = _combined_subset_hdr_text(
                output_hdr_text=BASE._read_text(output_hdr),
                fx10_hdr_text=BASE._read_text(fx10_hdr),
                fx17_hdr_text=BASE._read_text(fx17_hdr),
                fx10_band_indices=fx10_band_indices,
                fx17_band_indices=fx17_band_indices,
            )
            BASE._write_text(output_hdr, merged_hdr)

        print(f"Done. Stacked subset orthomosaic written to: {output_path}")
        return output_path
    finally:
        out_ds = None
        aligned_vrt = None
        if aligned_vrt_path:
            try:
                gdal.Unlink(aligned_vrt_path)
            except Exception:
                pass
        fx10_ds = None
        fx17_ds = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fx10", required=True, help="Raw FX10 orthomosaic path, preferably ENVI .dat with .hdr.")
    parser.add_argument("--fx17", required=True, help="Raw FX17 orthomosaic path, preferably ENVI .dat with .hdr.")
    parser.add_argument("--output", required=True, help="Output stacked subset ENVI .dat path.")
    parser.add_argument("--fx10-band-min", type=int, default=10, help="First 1-based FX10 band to stack, inclusive.")
    parser.add_argument("--fx10-band-max", type=int, default=215, help="Last 1-based FX10 band to stack, inclusive.")
    parser.add_argument("--fx17-band-min", type=int, default=7, help="First 1-based FX17 band to stack, inclusive.")
    parser.add_argument("--fx17-band-max", type=int, default=96, help="Last 1-based FX17 band to stack, inclusive.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output .dat/.hdr if present.")
    parser.add_argument("--resample-alg", default="bilinear", choices=["nearest", "bilinear", "cubic"], help="FX17-to-FX10 alignment resampling.")
    parser.add_argument("--interleave", default="BSQ", choices=["BSQ", "BIL", "BIP", "bsq", "bil", "bip"], help="Output ENVI interleave.")
    parser.add_argument("--chunk-size", type=int, default=512, help="Pixel chunk size for windowed band copies.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stack_subset_orthomosaics(
        fx10_path=Path(args.fx10),
        fx17_path=Path(args.fx17),
        output_path=Path(args.output),
        fx10_band_min=args.fx10_band_min,
        fx10_band_max=args.fx10_band_max,
        fx17_band_min=args.fx17_band_min,
        fx17_band_max=args.fx17_band_max,
        overwrite=args.overwrite,
        resample_alg=args.resample_alg,
        interleave=args.interleave,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()