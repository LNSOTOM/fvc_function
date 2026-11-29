#!/usr/bin/env python3
"""Stack large FX10 and FX17 orthomosaics into one ENVI cube.

The tile stacker in ``utils/stack_fx10_fx17_tiles_envi.py`` is useful after
tiling. This script is for full orthomosaics: it aligns FX17 to the FX10 grid
with a lightweight VRT when needed, then writes the stacked output window by
window so the full raster is never loaded into memory.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from osgeo import gdal


gdal.UseExceptions()

SPECTRAL_LIST_KEYS = ["wavelength", "fwhm", "band names", "bbl"]
PREFERRED_STACK_DEFAULT_BANDS = [83, 50, 19]


def _hdr_path(data_path: Path) -> Path:
    return data_path.with_suffix(".hdr")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _extract_envi_block(text: str, key: str) -> str | None:
    key_re = re.escape(key)
    list_match = re.search(rf"(?is)(^\s*{key_re}\s*=\s*\{{.*?\}}\s*)", text, flags=re.MULTILINE)
    if list_match:
        return list_match.group(1).rstrip() + "\n"

    scalar_match = re.search(rf"(?im)(^\s*{key_re}\s*=\s*[^\n\r]+\s*)$", text, flags=re.MULTILINE)
    if scalar_match:
        return scalar_match.group(1).rstrip() + "\n"
    return None


def _replace_or_append_block(text: str, key: str, new_block: str) -> str:
    key_re = re.escape(key)
    list_pat = re.compile(rf"(?is)(^\s*{key_re}\s*=\s*\{{.*?\}}\s*)", re.MULTILINE)
    scalar_pat = re.compile(rf"(?im)(^\s*{key_re}\s*=\s*[^\n\r]+\s*)$", re.MULTILINE)

    if list_pat.search(text):
        return list_pat.sub(new_block.rstrip() + "\n", text, count=1)
    if scalar_pat.search(text):
        return scalar_pat.sub(new_block.rstrip() + "\n", text, count=1)
    if not text.endswith("\n"):
        text += "\n"
    return text + new_block.rstrip() + "\n"


def _parse_envi_list_tokens(block_text: str | None) -> list[str]:
    if not block_text:
        return []
    match = re.search(r"\{(.*)\}", block_text, flags=re.DOTALL)
    if not match:
        return []
    body = match.group(1).replace("\n", " ")
    parts = [part.strip() for part in body.split(",")]
    return [part for part in parts if part]


def _format_envi_list_block(key: str, tokens: list[str], wrap: int = 8) -> str:
    lines = [f"{key} = {{"]
    for index in range(0, len(tokens), wrap):
        chunk = tokens[index:index + wrap]
        suffix = "," if index + wrap < len(tokens) else ""
        lines.append("  " + ", ".join(chunk) + suffix)
    lines.append("}")
    return "\n".join(lines) + "\n"


def _get_scalar_value(block_text: str | None) -> str | None:
    if not block_text or "=" not in block_text:
        return None
    return block_text.split("=", 1)[1].strip()


def _choose_output_default_bands(total_count: int) -> list[int] | None:
    if all(1 <= band <= total_count for band in PREFERRED_STACK_DEFAULT_BANDS):
        return list(PREFERRED_STACK_DEFAULT_BANDS)
    return None


def _band_names_from_hdr(hdr_text: str, band_count: int, prefix: str) -> list[str]:
    tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "band names"))
    if len(tokens) >= band_count:
        return [f'"{prefix}_{token.strip().strip(chr(34)).strip(chr(39))}"' for token in tokens[:band_count]]
    return [f'"{prefix}_Band_{index:03d}"' for index in range(1, band_count + 1)]


def _combined_hdr_text(*, output_hdr_text: str, fx10_hdr_text: str, fx17_hdr_text: str, fx10_count: int, fx17_count: int) -> str:
    text = output_hdr_text
    total_count = int(fx10_count) + int(fx17_count)

    for key in SPECTRAL_LIST_KEYS:
        fx10_tokens = _parse_envi_list_tokens(_extract_envi_block(fx10_hdr_text, key))
        fx17_tokens = _parse_envi_list_tokens(_extract_envi_block(fx17_hdr_text, key))

        if key == "band names":
            fx10_tokens = _band_names_from_hdr(fx10_hdr_text, fx10_count, "FX10")
            fx17_tokens = _band_names_from_hdr(fx17_hdr_text, fx17_count, "FX17")

        combined = []
        if fx10_tokens:
            combined.extend(fx10_tokens[:fx10_count])
        if fx17_tokens:
            combined.extend(fx17_tokens[:fx17_count])
        if combined:
            text = _replace_or_append_block(text, key, _format_envi_list_block(key, combined))

    fx10_units = _get_scalar_value(_extract_envi_block(fx10_hdr_text, "wavelength units"))
    fx17_units = _get_scalar_value(_extract_envi_block(fx17_hdr_text, "wavelength units"))
    units = fx10_units or fx17_units
    if units:
        text = _replace_or_append_block(text, "wavelength units", f"wavelength units = {units}")

    default_bands = _choose_output_default_bands(total_count)
    if default_bands:
        text = _replace_or_append_block(text, "default bands", f"default bands = {{{', '.join(str(band) for band in default_bands)}}}")

    text = _replace_or_append_block(text, "sensor stack", "sensor stack = {FX10, FX17}")
    text = _replace_or_append_block(text, "source sensors", "source sensors = {FX10, FX17}")
    text = _replace_or_append_block(text, "source band counts", f"source band counts = {{{fx10_count}, {fx17_count}}}")
    return text


def _same_grid(reference_ds, source_ds, tolerance: float = 1e-8) -> bool:
    if (reference_ds.GetProjection() or "") != (source_ds.GetProjection() or ""):
        return False
    ref_gt = reference_ds.GetGeoTransform()
    src_gt = source_ds.GetGeoTransform()
    if not all(abs(a - b) <= tolerance for a, b in zip(ref_gt, src_gt)):
        return False
    return (
        int(reference_ds.RasterXSize) == int(source_ds.RasterXSize)
        and int(reference_ds.RasterYSize) == int(source_ds.RasterYSize)
    )


def _build_aligned_vrt(source_ds, reference_ds, *, resample_alg: str) -> tuple[object, str]:
    ref_gt = reference_ds.GetGeoTransform()
    xsize = int(reference_ds.RasterXSize)
    ysize = int(reference_ds.RasterYSize)
    xmin = ref_gt[0]
    ymax = ref_gt[3]
    xmax = xmin + ref_gt[1] * xsize
    ymin = ymax + ref_gt[5] * ysize
    vrt_path = f"/vsimem/fx17_aligned_to_fx10_{os.getpid()}.vrt"

    vrt_ds = gdal.Warp(
        vrt_path,
        source_ds,
        format="VRT",
        dstSRS=reference_ds.GetProjection(),
        outputBounds=(xmin, ymin, xmax, ymax),
        width=xsize,
        height=ysize,
        resampleAlg=resample_alg,
        outputType=source_ds.GetRasterBand(1).DataType,
    )
    if vrt_ds is None:
        raise RuntimeError("Failed to build aligned FX17 VRT.")
    return vrt_ds, vrt_path


def _copy_band_metadata(source_band, output_band, description: str) -> None:
    output_band.SetDescription(description)
    nodata = source_band.GetNoDataValue()
    if nodata is not None:
        output_band.SetNoDataValue(nodata)
    scale = source_band.GetScale()
    if scale is not None:
        output_band.SetScale(scale)
    offset = source_band.GetOffset()
    if offset is not None:
        output_band.SetOffset(offset)
    unit = source_band.GetUnitType() or ""
    if unit.strip():
        output_band.SetUnitType(unit)
    metadata = source_band.GetMetadata() or {}
    if metadata:
        output_band.SetMetadata(metadata)


def _copy_band_windows(source_band, output_band, *, xsize: int, ysize: int, chunk_size: int) -> None:
    chunk_size = max(64, int(chunk_size))
    for yoff in range(0, ysize, chunk_size):
        rows = min(chunk_size, ysize - yoff)
        for xoff in range(0, xsize, chunk_size):
            cols = min(chunk_size, xsize - xoff)
            data = source_band.ReadAsArray(xoff, yoff, cols, rows)
            output_band.WriteArray(data, xoff, yoff)


def stack_orthomosaics(
    *,
    fx10_path: Path,
    fx17_path: Path,
    output_path: Path,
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
        hdr = _hdr_path(output_path)
        if hdr.exists():
            hdr.unlink()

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
        if not _same_grid(fx10_ds, fx17_ds):
            print(f"Aligning FX17 to FX10 grid with {resample_alg} VRT.")
            aligned_vrt, aligned_vrt_path = _build_aligned_vrt(fx17_ds, fx10_ds, resample_alg=resample_alg)
            fx17_read_ds = aligned_vrt

        fx10_count = int(fx10_ds.RasterCount)
        fx17_count = int(fx17_read_ds.RasterCount)
        total_count = fx10_count + fx17_count
        xsize = int(fx10_ds.RasterXSize)
        ysize = int(fx10_ds.RasterYSize)
        output_dtype = fx10_ds.GetRasterBand(1).DataType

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
        for source_ds, prefix in ((fx10_ds, "FX10"), (fx17_read_ds, "FX17")):
            for source_band_index in range(1, int(source_ds.RasterCount) + 1):
                source_band = source_ds.GetRasterBand(source_band_index)
                output_band = out_ds.GetRasterBand(output_band_index)
                source_desc = (source_band.GetDescription() or f"Band_{source_band_index:03d}").strip()
                _copy_band_metadata(source_band, output_band, f"{prefix}_{source_desc}")
                print(f"Writing {prefix} band {source_band_index}/{source_ds.RasterCount} -> output band {output_band_index}/{total_count}")
                _copy_band_windows(source_band, output_band, xsize=xsize, ysize=ysize, chunk_size=chunk_size)
                output_band.FlushCache()
                output_band_index += 1

        out_ds.FlushCache()
        out_ds = None

        output_hdr = _hdr_path(output_path)
        fx10_hdr = _hdr_path(fx10_path)
        fx17_hdr = _hdr_path(fx17_path)
        if output_hdr.exists() and fx10_hdr.exists() and fx17_hdr.exists():
            merged_hdr = _combined_hdr_text(
                output_hdr_text=_read_text(output_hdr),
                fx10_hdr_text=_read_text(fx10_hdr),
                fx17_hdr_text=_read_text(fx17_hdr),
                fx10_count=fx10_count,
                fx17_count=fx17_count,
            )
            _write_text(output_hdr, merged_hdr)

        print(f"Done. Stacked orthomosaic written to: {output_path}")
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
    parser.add_argument("--fx10", required=True, help="FX10 orthomosaic path, preferably ENVI .dat with .hdr.")
    parser.add_argument("--fx17", required=True, help="FX17 orthomosaic path, preferably ENVI .dat with .hdr.")
    parser.add_argument("--output", required=True, help="Output stacked ENVI .dat path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output .dat/.hdr if present.")
    parser.add_argument("--resample-alg", default="bilinear", choices=["nearest", "bilinear", "cubic"], help="FX17-to-FX10 alignment resampling.")
    parser.add_argument("--interleave", default="BSQ", choices=["BSQ", "BIL", "BIP", "bsq", "bil", "bip"], help="Output ENVI interleave.")
    parser.add_argument("--chunk-size", type=int, default=512, help="Pixel chunk size for windowed band copies.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stack_orthomosaics(
        fx10_path=Path(args.fx10),
        fx17_path=Path(args.fx17),
        output_path=Path(args.output),
        overwrite=args.overwrite,
        resample_alg=args.resample_alg,
        interleave=args.interleave,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()