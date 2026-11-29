#!/usr/bin/env python3
"""Rebuild FX10 420-950nm ENVI predictor tiles from FX10 GeoTIFF tiles.

Why this exists
- For DD0013 we found GeoTIFF hyperspectral tiles with valid values in the NIR,
  but the derived ENVI tiles had a zero-filled tail of bands.
- This script rebuilds the ENVI tiles directly from the known-good GeoTIFF tiles,
  and injects spectral metadata (wavelength/fwhm/band names/units/default bands)
  from a trusted ENVI header (typically the orthomosaic .hdr).

Outputs
- ENVI tiles (.dat + .hdr) with 196 bands (band indices 10..205 of the 224-band FX10 stack)
- Optional 10cm resampled ENVI tiles via GDAL Warp (bilinear)

Notes
- Band indices are 1-based for GDAL.
- This script intentionally only edits spectral/display metadata in the .hdr.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
from osgeo import gdal


gdal.UseExceptions()


SPECTRAL_KEYS = [
    "wavelength",
    "fwhm",
    "band names",
    "wavelength units",
    "default bands",
    "bbl",
]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _extract_envi_block(hdr_text: str, key: str) -> str | None:
    """Return the full `key = ...` block text.

    Handles both scalar form:
      key = value
    and list form:
      key = { ... }
    """
    key_re = re.escape(key)

    # List block with braces (multiline)
    m = re.search(rf"(?is)(^\s*{key_re}\s*=\s*\{{.*?\}}\s*)", hdr_text)
    if m:
        return m.group(1).rstrip() + "\n"

    # Scalar single line
    m = re.search(rf"(?im)(^\s*{key_re}\s*=\s*[^\n\r]+\s*)$", hdr_text)
    if m:
        return m.group(1).rstrip() + "\n"

    return None


def _replace_or_append_block(hdr_text: str, key: str, new_block: str) -> str:
    key_re = re.escape(key)

    # Replace list form
    list_pat = re.compile(rf"(?is)(^\s*{key_re}\s*=\s*\{{.*?\}}\s*)", re.MULTILINE)
    if list_pat.search(hdr_text):
        return list_pat.sub(new_block.rstrip() + "\n", hdr_text, count=1)

    # Replace scalar form
    scalar_pat = re.compile(rf"(?im)(^\s*{key_re}\s*=\s*[^\n\r]+\s*)$", re.MULTILINE)
    if scalar_pat.search(hdr_text):
        return scalar_pat.sub(new_block.rstrip() + "\n", hdr_text, count=1)

    # Append
    if not hdr_text.endswith("\n"):
        hdr_text += "\n"
    return hdr_text + new_block.rstrip() + "\n"


def _parse_envi_list_tokens(block_text: str) -> list[str]:
    """Parse tokens inside `{}`; splits by commas, preserves whitespace inside tokens."""
    m = re.search(r"\{(.*)\}", block_text, flags=re.DOTALL)
    if not m:
        return []
    body = m.group(1)
    # Remove newlines to simplify splitting; commas separate tokens.
    body = body.replace("\n", " ")
    parts = [p.strip() for p in body.split(",")]
    return [p for p in parts if p]


def _format_envi_list_block(key: str, tokens: list[str], *, indent: str = "  ") -> str:
    # Keep it simple: wrap with one token per line-ish by grouping.
    # ENVI accepts arbitrary whitespace.
    joined = ", ".join(tokens)
    # Try to wrap at ~110 chars.
    lines: list[str] = []
    line = ""
    for tok in tokens:
        cand = (line + (", " if line else "") + tok)
        if len(cand) > 110 and line:
            lines.append(line)
            line = tok
        else:
            line = cand
    if line:
        lines.append(line)

    inner = "\n".join(f"{indent}{ln}" for ln in lines)
    return f"{key} = {{\n{inner}\n}}\n"


def _subset_spectral_blocks(
    src_hdr_text: str,
    band_min: int,
    band_max: int,
) -> dict[str, str]:
    """Return spectral blocks (as text) subset to bands band_min..band_max (1-based, inclusive)."""
    n = band_max - band_min + 1
    out: dict[str, str] = {}

    for key in SPECTRAL_KEYS:
        block = _extract_envi_block(src_hdr_text, key)
        if not block:
            continue

        if "{" not in block:
            # Scalar block
            out[key] = block
            continue

        toks = _parse_envi_list_tokens(block)
        if not toks:
            continue

        # Subset tokens if token count looks like full-band list.
        if len(toks) >= band_max:
            toks2 = toks[band_min - 1 : band_max]
        else:
            # Unexpected length; keep as-is.
            toks2 = toks

        # Special case: default bands is a list of indices (not per-band values)
        if key.lower() == "default bands":
            # Try to shift indices into the subset coordinate system.
            try:
                idxs = [int(re.sub(r"[^0-9]", "", t)) for t in toks if re.search(r"\d", t)]
                shifted = [i - (band_min - 1) for i in idxs if band_min <= i <= band_max]
                if shifted:
                    toks2 = [str(i) for i in shifted]
                else:
                    toks2 = toks
            except Exception:
                toks2 = toks

        out[key] = _format_envi_list_block(key, toks2)

        # Ensure we keep a sane wavelength units field for QGIS.
        if key.lower() == "wavelength units":
            # It is scalar in most headers; if it was list-form, leave.
            pass

    # If wavelength units scalar exists, prefer it.
    wlu = _extract_envi_block(src_hdr_text, "wavelength units")
    if wlu and "{" not in wlu:
        out["wavelength units"] = wlu

    # Hard-set default bands for 196-band FX10 subset if missing.
    if "default bands" not in out and n == 196:
        out["default bands"] = "default bands = {142, 81, 51}\n"

    return out


def _envi_hdr_path(envi_dat_path: Path) -> Path:
    return envi_dat_path.with_suffix(".hdr")


def _translate_geotiff_to_envi_subset(
    *,
    src_tif: Path,
    dst_dat: Path,
    band_min: int,
    band_max: int,
    interleave: str,
    overwrite: bool,
) -> None:
    if dst_dat.exists() and not overwrite:
        return

    src_ds = gdal.Open(str(src_tif))
    if src_ds is None:
        raise RuntimeError(f"Unable to open: {src_tif}")

    band_count = int(src_ds.RasterCount or 0)
    if band_count <= 0:
        raise RuntimeError(f"No bands in: {src_tif}")

    start = max(1, int(band_min))
    end = min(band_count, int(band_max))
    if start > end:
        raise ValueError(f"Requested bands {band_min}-{band_max} outside 1-{band_count}: {src_tif}")

    band_list = list(range(start, end + 1))

    dst_dat.parent.mkdir(parents=True, exist_ok=True)

    opts = gdal.TranslateOptions(
        format="ENVI",
        bandList=band_list,
        creationOptions=[f"INTERLEAVE={interleave}"],
    )

    out_ds = gdal.Translate(str(dst_dat), src_ds, options=opts)
    if out_ds is None:
        raise RuntimeError(f"gdal.Translate failed: {dst_dat}")

    try:
        out_ds.FlushCache()
    finally:
        out_ds = None
        src_ds = None


def _warp_envi_to_resolution(
    *,
    src_dat: Path,
    dst_dat: Path,
    x_res: float,
    y_res: float,
    resample_alg: str,
    interleave: str,
    overwrite: bool,
) -> None:
    if dst_dat.exists() and not overwrite:
        return

    src_ds = gdal.Open(str(src_dat))
    if src_ds is None:
        raise RuntimeError(f"Unable to open: {src_dat}")

    dst_dat.parent.mkdir(parents=True, exist_ok=True)

    opts = gdal.WarpOptions(
        format="ENVI",
        xRes=float(x_res),
        yRes=float(y_res),
        resampleAlg=str(resample_alg),
        creationOptions=[f"INTERLEAVE={interleave}"],
    )

    out_ds = gdal.Warp(str(dst_dat), src_ds, options=opts)
    if out_ds is None:
        raise RuntimeError(f"gdal.Warp failed: {dst_dat}")

    try:
        out_ds.FlushCache()
    finally:
        out_ds = None
        src_ds = None


def _inject_spectral_blocks(dst_hdr: Path, blocks: dict[str, str]) -> None:
    if not dst_hdr.exists():
        raise FileNotFoundError(f"Missing output header: {dst_hdr}")

    text = _read_text(dst_hdr)
    for key, block in blocks.items():
        text = _replace_or_append_block(text, key, block)

    _write_text(dst_hdr, text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild FX10 420-950nm ENVI tiles from FX10 GeoTIFF tiles, and optionally resample to 10cm."
    )
    parser.add_argument("--input-tiles-dir", required=True, help="Directory containing FX10 GeoTIFF tiles (tiles_hyperspectral_*.tif)")
    parser.add_argument("--output-envi-dir", required=True, help="Output directory for 6cm ENVI 420-950 tiles (.dat/.hdr)")
    parser.add_argument(
        "--spectral-hdr-source",
        required=True,
        help="Path to a trusted ENVI header (.hdr) containing full spectral metadata (e.g., the FX10 orthomosaic header)",
    )
    parser.add_argument("--band-min", type=int, default=10, help="1-based start band index (default: 10)")
    parser.add_argument("--band-max", type=int, default=205, help="1-based end band index inclusive (default: 205)")
    parser.add_argument("--interleave", default="BSQ", help="ENVI interleave to write (default: BSQ)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    parser.add_argument("--resample-10cm-dir", default=None, help="If set, also write 10cm ENVI tiles to this directory")
    parser.add_argument("--x-res", type=float, default=0.1, help="Resample output x resolution in meters (default: 0.1)")
    parser.add_argument("--y-res", type=float, default=None, help="Resample output y resolution in meters (default: same as x-res)")
    parser.add_argument("--resample-alg", default="bilinear", help="Resampling algorithm (default: bilinear)")

    args = parser.parse_args()

    in_dir = Path(args.input_tiles_dir)
    out_dir = Path(args.output_envi_dir)
    spectral_hdr = Path(args.spectral_hdr_source)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input tiles dir not found: {in_dir}")
    if not spectral_hdr.exists():
        raise FileNotFoundError(f"Spectral header not found: {spectral_hdr}")

    interleave = str(args.interleave).strip().upper() or "BSQ"

    src_hdr_text = _read_text(spectral_hdr)
    spectral_blocks = _subset_spectral_blocks(src_hdr_text, band_min=args.band_min, band_max=args.band_max)

    tifs = sorted(in_dir.glob("tiles_hyperspectral_*.tif"))
    if not tifs:
        raise RuntimeError(f"No tiles_hyperspectral_*.tif found in {in_dir}")

    print(f"Input tiles: {in_dir} ({len(tifs)} files)")
    print(f"Output ENVI (6cm): {out_dir}")
    print(f"Spectral header source: {spectral_hdr}")
    print(f"Band subset: {args.band_min}-{args.band_max} (n={args.band_max-args.band_min+1})")

    for tif in tifs:
        dst_dat = out_dir / (tif.stem + ".dat")
        _translate_geotiff_to_envi_subset(
            src_tif=tif,
            dst_dat=dst_dat,
            band_min=args.band_min,
            band_max=args.band_max,
            interleave=interleave,
            overwrite=args.overwrite,
        )
        _inject_spectral_blocks(_envi_hdr_path(dst_dat), spectral_blocks)

    if args.resample_10cm_dir:
        out10 = Path(args.resample_10cm_dir)
        y_res = float(args.y_res) if args.y_res is not None else float(args.x_res)
        print(f"Resample outputs -> {out10} at {args.x_res:g}m x {y_res:g}m ({args.resample_alg})")

        dats = sorted(out_dir.glob("tiles_hyperspectral_*.dat"))
        for dat in dats:
            dst_dat = out10 / dat.name
            _warp_envi_to_resolution(
                src_dat=dat,
                dst_dat=dst_dat,
                x_res=float(args.x_res),
                y_res=y_res,
                resample_alg=str(args.resample_alg),
                interleave=interleave,
                overwrite=args.overwrite,
            )
            _inject_spectral_blocks(_envi_hdr_path(dst_dat), spectral_blocks)

    print("Done.")


if __name__ == "__main__":
    main()
