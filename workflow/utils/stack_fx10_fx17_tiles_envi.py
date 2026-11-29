#!/usr/bin/env python3
"""Stack matching FX10 and FX17 ENVI tiles into a single ENVI cube.

The script pairs tiles by canonical stem, for example:
  tiles_hyperspectral_109.dat

For each pair it writes an ENVI output tile containing:
- all FX10 bands first
- selected FX17 bands second

It preserves the spatial grid from the source tiles and writes combined ENVI
spectral metadata (`wavelength`, `fwhm`, `band names`, `bbl`) when available.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from osgeo import gdal


gdal.UseExceptions()


INPUT_EXTS = {".dat", ".img", ".bsq", ".bil", ".bip"}
SPECTRAL_LIST_KEYS = ["wavelength", "fwhm", "band names", "bbl"]
SPECTRAL_SCALAR_KEYS = ["wavelength units"]
# Preferred stacked viewer defaults: FX10 Band 92 -> output band 83,
# plus stacked output bands 50 and 19 for green and blue.
PREFERRED_STACK_DEFAULT_BANDS = [83, 50, 19]
DEFAULT_BAND_COLOR_LABELS = ["Red", "Green", "Blue"]


def _tile_stem(path: Path) -> str:
    base = path.stem
    match = re.match(r"^(tiles_hyperspectral_\d+)(?:_.*)?$", base)
    return match.group(1) if match else base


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


def _add_default_band_color_labels(tokens: list[str], default_bands: list[int] | None) -> list[str]:
    if not default_bands:
        return tokens

    labeled = list(tokens)
    for band_index, color_label in zip(default_bands, DEFAULT_BAND_COLOR_LABELS):
        token_index = band_index - 1
        if not 0 <= token_index < len(labeled):
            continue
        token = labeled[token_index]
        quote = '"' if token.strip().startswith('"') and token.strip().endswith('"') else ""
        name = token.strip().strip(chr(34)).strip(chr(39))
        name = re.sub(r"\s+\((?:Red|Green|Blue)\)$", "", name, flags=re.IGNORECASE)
        labeled[token_index] = f'{quote}{name} ({color_label}){quote}'
    return labeled


def _apply_rgb_color_interpretation(out_ds, default_bands: list[int] | None) -> None:
    if out_ds is None or not default_bands or len(default_bands) < 3:
        return

    total_bands = int(out_ds.RasterCount or 0)
    red_idx, green_idx, blue_idx = default_bands[:3]
    if not all(1 <= idx <= total_bands for idx in (red_idx, green_idx, blue_idx)):
        return

    roles = {
        red_idx: gdal.GCI_RedBand,
        green_idx: gdal.GCI_GreenBand,
        blue_idx: gdal.GCI_BlueBand,
    }
    for band_index in range(1, total_bands + 1):
        try:
            band = out_ds.GetRasterBand(band_index)
            if band is not None:
                band.SetColorInterpretation(roles.get(band_index, gdal.GCI_Undefined))
        except Exception:
            pass


def _find_tiles(folder: Path) -> dict[str, Path]:
    tiles: dict[str, Path] = {}
    for child in sorted(folder.iterdir()):
        if child.suffix.lower() not in INPUT_EXTS or not child.is_file():
            continue
        tiles[_tile_stem(child)] = child
    return tiles


def _select_tokens(tokens: list[str], band_indices: list[int]) -> list[str]:
    selected = []
    for band_index in band_indices:
        token_index = band_index - 1
        if 0 <= token_index < len(tokens):
            selected.append(tokens[token_index])
    return selected


def _band_names_from_hdr(hdr_text: str, band_indices: list[int], prefix: str) -> list[str]:
    tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "band names"))
    selected_tokens = _select_tokens(tokens, band_indices)
    if len(selected_tokens) == len(band_indices):
        wavelength_tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "wavelength"))
        selected_wavelengths = _select_tokens(wavelength_tokens, band_indices)
        names = []
        for token, wavelength in zip(selected_tokens, selected_wavelengths):
            name = token.strip().strip(chr(34)).strip(chr(39))
            lower_name = name.lower()
            if wavelength and " nanomet" not in lower_name and " nm" not in lower_name:
                name = f"{name} ({wavelength} nanometres)"
            names.append(f'"{prefix}_{name}"')
        return names
    return [f'"{prefix}_Band_{band_index:03d}"' for band_index in band_indices]


def _wavelength_tokens_from_band_names(hdr_text: str, band_indices: list[int]) -> list[str]:
    name_tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "band names"))
    selected_names = _select_tokens(name_tokens, band_indices)
    wavelengths = []
    for token in selected_names:
        match = re.search(
            r"\(([-+]?\d+(?:\.\d+)?)\s*(?:nanometres|nanometers|nm)\)",
            token,
            flags=re.IGNORECASE,
        )
        if not match:
            return []
        wavelengths.append(match.group(1))
    return wavelengths


def _source_band_range_label(hdr_text: str, band_indices: list[int]) -> str:
    source_tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "source bands"))
    selected_source_tokens = _select_tokens(source_tokens, band_indices)
    selected_source_bands = []
    for token in selected_source_tokens:
        try:
            selected_source_bands.append(int(str(token).strip()))
        except ValueError:
            selected_source_bands = []
            break
    if len(selected_source_bands) == len(band_indices):
        return f"{selected_source_bands[0]}-{selected_source_bands[-1]}"

    name_tokens = _parse_envi_list_tokens(_extract_envi_block(hdr_text, "band names"))
    selected_name_tokens = _select_tokens(name_tokens, band_indices)
    named_bands = []
    for token in selected_name_tokens:
        match = re.search(r"(?:^|_)Band\s+(\d+)", token, flags=re.IGNORECASE)
        if not match:
            named_bands = []
            break
        named_bands.append(int(match.group(1)))
    if len(named_bands) == len(band_indices):
        return f"{named_bands[0]}-{named_bands[-1]}"

    return f"{band_indices[0]}-{band_indices[-1]}"


def _combined_hdr_text(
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
    default_bands = _choose_output_default_bands(total_count)

    for key in SPECTRAL_LIST_KEYS:
        fx10_tokens = _parse_envi_list_tokens(_extract_envi_block(fx10_hdr_text, key))
        fx17_tokens = _parse_envi_list_tokens(_extract_envi_block(fx17_hdr_text, key))

        if key == "band names":
            fx10_tokens = _band_names_from_hdr(fx10_hdr_text, fx10_band_indices, "FX10")
            fx17_tokens = _band_names_from_hdr(fx17_hdr_text, fx17_band_indices, "FX17")
        else:
            fx10_tokens = _select_tokens(fx10_tokens, fx10_band_indices)
            fx17_tokens = _select_tokens(fx17_tokens, fx17_band_indices)
            if key == "wavelength":
                if len(fx10_tokens) != fx10_count:
                    fx10_tokens = _wavelength_tokens_from_band_names(fx10_hdr_text, fx10_band_indices)
                if len(fx17_tokens) != fx17_count:
                    fx17_tokens = _wavelength_tokens_from_band_names(fx17_hdr_text, fx17_band_indices)

        combined = []
        if fx10_tokens:
            combined.extend(fx10_tokens)
        if fx17_tokens:
            combined.extend(fx17_tokens)
        if len(combined) == total_count:
            if key == "band names":
                combined = _add_default_band_color_labels(combined, default_bands)
            text = _replace_or_append_block(text, key, _format_envi_list_block(key, combined))

    fx10_units = _get_scalar_value(_extract_envi_block(fx10_hdr_text, "wavelength units"))
    fx17_units = _get_scalar_value(_extract_envi_block(fx17_hdr_text, "wavelength units"))
    units = fx10_units or fx17_units
    if units:
        text = _replace_or_append_block(text, "wavelength units", f"wavelength units = {units}")

    if default_bands:
        text = _replace_or_append_block(
            text,
            "default bands",
            f"default bands = {{{', '.join(str(band) for band in default_bands)}}}",
        )

    text = _replace_or_append_block(text, "sensor stack", "sensor stack = {FX10, FX17}")
    text = _replace_or_append_block(text, "source sensors", "source sensors = {FX10, FX17}")
    text = _replace_or_append_block(text, "source band counts", f"source band counts = {{{fx10_count}, {fx17_count}}}")
    fx10_source_range = _source_band_range_label(fx10_hdr_text, fx10_band_indices)
    fx17_source_range = _source_band_range_label(fx17_hdr_text, fx17_band_indices)
    text = _replace_or_append_block(
        text,
        "source band ranges",
        f"source band ranges = {{FX10:{fx10_source_range}, FX17:{fx17_source_range}}}",
    )
    return text


def _resolve_band_indices(total_count: int, band_min: int | None, band_max: int | None, sensor_name: str) -> list[int]:
    start = 1 if band_min is None else int(band_min)
    end = total_count if band_max is None else int(band_max)
    if start < 1 or end < 1:
        raise ValueError(f"{sensor_name} band range must use 1-based bands >= 1")
    if end < start:
        raise ValueError(f"{sensor_name} band max must be >= band min")
    if start > total_count:
        raise ValueError(f"{sensor_name} band min {start} is outside available 1-{total_count}")
    end = min(end, total_count)
    return list(range(start, end + 1))


def _assert_compatible(fx10_ds, fx17_ds, fx10_path: Path, fx17_path: Path) -> None:
    if fx10_ds.RasterXSize != fx17_ds.RasterXSize or fx10_ds.RasterYSize != fx17_ds.RasterYSize:
        raise ValueError(
            f"Spatial size mismatch for {fx10_path.name} vs {fx17_path.name}: "
            f"FX10=({fx10_ds.RasterXSize},{fx10_ds.RasterYSize}) "
            f"FX17=({fx17_ds.RasterXSize},{fx17_ds.RasterYSize})"
        )

    if (fx10_ds.GetProjection() or "") != (fx17_ds.GetProjection() or ""):
        raise ValueError(f"Projection mismatch for {fx10_path.name} vs {fx17_path.name}")


def _is_same_grid(reference_ds, source_ds, tolerance: float = 1e-8) -> bool:
    ref_gt = reference_ds.GetGeoTransform()
    src_gt = source_ds.GetGeoTransform()
    return all(abs(a - b) <= tolerance for a, b in zip(ref_gt, src_gt))


def _warp_to_reference_grid(source_ds, reference_ds, resample_alg: str):
    ref_gt = reference_ds.GetGeoTransform()
    xsize = reference_ds.RasterXSize
    ysize = reference_ds.RasterYSize
    xmin = ref_gt[0]
    ymax = ref_gt[3]
    xmax = xmin + ref_gt[1] * xsize
    ymin = ymax + ref_gt[5] * ysize

    warped = gdal.Warp(
        "",
        source_ds,
        format="MEM",
        dstSRS=reference_ds.GetProjection(),
        outputBounds=(xmin, ymin, xmax, ymax),
        width=xsize,
        height=ysize,
        resampleAlg=resample_alg,
        outputType=source_ds.GetRasterBand(1).DataType,
    )
    if warped is None:
        raise RuntimeError("Failed to warp source dataset onto reference grid.")
    return warped


def stack_pair(
    fx10_path: Path,
    fx17_path: Path,
    output_path: Path,
    overwrite: bool,
    resample_alg: str,
    fx10_band_min: int | None = None,
    fx10_band_max: int | None = None,
    fx17_band_min: int | None = None,
    fx17_band_max: int | None = None,
) -> None:
    if output_path.exists() and not overwrite:
        return
    if output_path.exists() and overwrite:
        for path in (output_path, _hdr_path(output_path), output_path.with_suffix(output_path.suffix + ".aux.xml")):
            if path.exists():
                path.unlink()

    fx10_ds = gdal.Open(str(fx10_path), gdal.GA_ReadOnly)
    fx17_ds = gdal.Open(str(fx17_path), gdal.GA_ReadOnly)
    warped_fx17_ds = None
    if fx10_ds is None or fx17_ds is None:
        raise RuntimeError(f"Unable to open source pair: {fx10_path.name}, {fx17_path.name}")

    try:
        _assert_compatible(fx10_ds, fx17_ds, fx10_path, fx17_path)

        if not _is_same_grid(fx10_ds, fx17_ds):
            print(
                f"  Resampling {fx17_path.name} onto FX10 grid "
                f"with {resample_alg} interpolation before stacking."
            )
            warped_fx17_ds = _warp_to_reference_grid(fx17_ds, fx10_ds, resample_alg=resample_alg)
            fx17_read_ds = warped_fx17_ds
        else:
            fx17_read_ds = fx17_ds

        fx10_band_indices = _resolve_band_indices(int(fx10_ds.RasterCount), fx10_band_min, fx10_band_max, "FX10")
        fx17_band_indices = _resolve_band_indices(int(fx17_read_ds.RasterCount), fx17_band_min, fx17_band_max, "FX17")
        fx10_count = len(fx10_band_indices)
        fx17_count = len(fx17_band_indices)
        total_count = fx10_count + fx17_count
        xsize = fx10_ds.RasterXSize
        ysize = fx10_ds.RasterYSize
        dtype = fx10_ds.GetRasterBand(1).DataType
        default_bands = _choose_output_default_bands(total_count)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        driver = gdal.GetDriverByName("ENVI")
        out_ds = driver.Create(str(output_path), xsize, ysize, total_count, dtype, options=["INTERLEAVE=BSQ"])
        if out_ds is None:
            raise RuntimeError(f"Failed to create output raster: {output_path}")

        try:
            out_ds.SetGeoTransform(fx10_ds.GetGeoTransform())
            out_ds.SetProjection(fx10_ds.GetProjection())

            output_band_index = 1
            for source_ds, prefix, source_band_indices in (
                (fx10_ds, "FX10", fx10_band_indices),
                (fx17_read_ds, "FX17", fx17_band_indices),
            ):
                for band_index in source_band_indices:
                    source_band = source_ds.GetRasterBand(band_index)
                    out_band = out_ds.GetRasterBand(output_band_index)
                    out_band.WriteArray(source_band.ReadAsArray())
                    nodata = source_band.GetNoDataValue()
                    if nodata is not None:
                        out_band.SetNoDataValue(nodata)
                    desc = source_band.GetDescription()
                    if desc and str(desc).strip():
                        out_band.SetDescription(f"{prefix}_{str(desc).strip()}")
                    else:
                        out_band.SetDescription(f"{prefix}_Band_{band_index:03d}")
                    output_band_index += 1

            _apply_rgb_color_interpretation(out_ds, default_bands)

            out_ds.FlushCache()
        finally:
            out_ds = None

        output_hdr = _hdr_path(output_path)
        fx10_hdr = _hdr_path(fx10_path)
        fx17_hdr = _hdr_path(fx17_path)
        if output_hdr.exists() and fx10_hdr.exists() and fx17_hdr.exists():
            merged = _combined_hdr_text(
                output_hdr_text=_read_text(output_hdr),
                fx10_hdr_text=_read_text(fx10_hdr),
                fx17_hdr_text=_read_text(fx17_hdr),
                fx10_band_indices=fx10_band_indices,
                fx17_band_indices=fx17_band_indices,
            )
            _write_text(output_hdr, merged)
    finally:
        warped_fx17_ds = None
        fx10_ds = None
        fx17_ds = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fx10-dir",
        default="/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_307px",
        help="Folder containing FX10 ENVI tiles (.dat + .hdr).",
    )
    parser.add_argument(
        "--fx17-dir",
        default="/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_307px",
        help="Folder containing FX17 ENVI tiles (.dat + .hdr).",
    )
    parser.add_argument(
        "--output-dir",
        default="/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_614px",
        help="Output folder for stacked ENVI tiles.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output tiles if they already exist.",
    )
    parser.add_argument(
        "--resample-alg",
        default="bilinear",
        choices=["nearest", "bilinear", "cubic"],
        help="Interpolation used when FX17 tiles need to be aligned to the FX10 grid.",
    )
    parser.add_argument("--fx10-band-min", type=int, default=None, help="Optional 1-based inclusive first FX10 source band to stack.")
    parser.add_argument("--fx10-band-max", type=int, default=None, help="Optional 1-based inclusive last FX10 source band to stack.")
    parser.add_argument("--fx17-band-min", type=int, default=None, help="Optional 1-based inclusive first FX17 source band to stack.")
    parser.add_argument("--fx17-band-max", type=int, default=None, help="Optional 1-based inclusive last FX17 source band to stack.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fx10_dir = Path(args.fx10_dir)
    fx17_dir = Path(args.fx17_dir)
    output_dir = Path(args.output_dir)

    if not fx10_dir.is_dir():
        raise FileNotFoundError(f"FX10 directory not found: {fx10_dir}")
    if not fx17_dir.is_dir():
        raise FileNotFoundError(f"FX17 directory not found: {fx17_dir}")

    fx10_tiles = _find_tiles(fx10_dir)
    fx17_tiles = _find_tiles(fx17_dir)

    common_tiles = sorted(set(fx10_tiles) & set(fx17_tiles))
    missing_fx17 = sorted(set(fx10_tiles) - set(fx17_tiles))
    missing_fx10 = sorted(set(fx17_tiles) - set(fx10_tiles))

    print(f"FX10 tiles: {len(fx10_tiles)}")
    print(f"FX17 tiles: {len(fx17_tiles)}")
    print(f"Matched tiles: {len(common_tiles)}")
    if missing_fx17:
        print(f"Missing in FX17: {missing_fx17}")
    if missing_fx10:
        print(f"Missing in FX10: {missing_fx10}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for tile_id in common_tiles:
        output_path = output_dir / f"{tile_id}.dat"
        print(f"Stacking {tile_id} -> {output_path.name}")
        stack_pair(
            fx10_tiles[tile_id],
            fx17_tiles[tile_id],
            output_path,
            overwrite=args.overwrite,
            resample_alg=args.resample_alg,
            fx10_band_min=args.fx10_band_min,
            fx10_band_max=args.fx10_band_max,
            fx17_band_min=args.fx17_band_min,
            fx17_band_max=args.fx17_band_max,
        )

    print(f"Done. Stacked tiles written to: {output_dir}")


if __name__ == "__main__":
    main()