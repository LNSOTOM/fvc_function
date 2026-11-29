#%%
"""Subset hyperspectral ENVI tiles.

This script:
- Reads ENVI tiles (e.g., .dat + .hdr) from a folder.
- Parses `wavelength` (and optionally `wavelength units`) from the .hdr.
- Can select bands by:
    - wavelength range (nm), OR
    - explicit band index range (1-based, inclusive).
- Writes a new ENVI tile with only those bands.
- Updates the output .hdr so spectral fields match the selected subset.

Common use cases:
- FX10: bands 10–205
- FX17: bands 3–96

Notes
- If wavelength units are micrometers (um), they are converted to nm for selection.
- For band-index selection, GDAL band indices are 1-based.
- If the .hdr lacks a wavelength list, band-index selection can still run, but the
    output .hdr may not contain a valid wavelength list for spectral profiling.
"""

from __future__ import annotations

import argparse
import os
import re
import math
from dataclasses import dataclass
from typing import Iterable

from osgeo import gdal


gdal.UseExceptions()


@dataclass(frozen=True)
class RangeSpec:
    name: str
    nm_min: float
    nm_max: float
    include_min: bool = True
    include_max: bool = True


@dataclass(frozen=True)
class BandRangeSpec:
    name: str
    band_min: int
    band_max: int


_SPECTRAL_KEYS = [
    "wavelength",
    "fwhm",
    "band names",
    "wavelength units",
    "spectra names",
    "bbl",
]


_INPUT_RASTER_EXTS = {".dat", ".bsq", ".bil", ".bip", ".img", ".tif", ".tiff"}


def _tile_stem(fname: str) -> str:
    """Return the canonical tile stem `tiles_hyperspectral_<id>` if possible."""
    base = os.path.splitext(os.path.basename(fname))[0]
    m = re.match(r"^(tiles_hyperspectral_\d+)(?:_.*)?$", base)
    return m.group(1) if m else base


def _envi_output_data_filename(fname: str) -> str:
    """Output ENVI rasters as `.dat` to match project convention."""
    return _tile_stem(fname) + ".dat"


def _canonical_tile_filename(fname: str) -> str:
    """Preserve project naming convention: tiles_hyperspectral_<id>.<ext>.

    If the input filename already contains a suffix (e.g., tiles_hyperspectral_96_420_900nm.dat),
    strip it back to tiles_hyperspectral_96.dat.
    """
    base, ext = os.path.splitext(fname)
    m = re.match(r"^(tiles_hyperspectral_\d+)(?:_.*)?$", base)
    if m and ext:
        return m.group(1) + ext
    return fname


def _envi_hdr_path(envi_path: str) -> str:
    root, ext = os.path.splitext(envi_path)
    if ext.lower() == ".hdr":
        return envi_path
    return root + ".hdr"


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _extract_envi_block(text: str, key_lower: str) -> str | None:
    """Extract full `key = value` block (value may span `{...}` across lines)."""
    # ENVI headers often look like:
    # wavelength = { 400.1, 401.2,
    #                402.3 }
    # Case-insensitive match for key at line start.
    pattern = re.compile(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.*)$")
    m = pattern.search(text)
    if not m:
        return None

    start = m.start()
    first_line_value = m.group(1)

    # If block opens brace but doesn't close on same line, capture until closing brace.
    if "{" in first_line_value and "}" not in first_line_value:
        # Find the opening brace on the matched line first, then the matching '}' after it.
        brace_open = text.find("{", m.start(1), m.end(0))
        if brace_open == -1:
            brace_open = text.find("{", m.end(0))
        if brace_open == -1:
            return text[start : text.find("\n", m.end(0)) + 1]
        brace_close = text.find("}", brace_open)
        if brace_close == -1:
            # Malformed header; take until end of file
            return text[start:]
        # Include content through end of line that contains the closing brace.
        end_line = text.find("\n", brace_close)
        if end_line == -1:
            end_line = len(text)
        else:
            end_line += 1
        return text[start:end_line]

    # Single-line block
    end_line = text.find("\n", m.end(0))
    if end_line == -1:
        end_line = len(text)
    else:
        end_line += 1
    return text[start:end_line]


def _remove_envi_blocks(text: str, keys_lower: Iterable[str]) -> str:
    out = text
    for k in keys_lower:
        block = _extract_envi_block(out, k)
        if block is None:
            continue
        out = out.replace(block, "")
    return out


def _parse_braced_list(block: str) -> list[str] | None:
    """Parse `{...}` list from a block like `wavelength = {...}` into raw string tokens."""
    if block is None:
        return None
    # Find first {...}
    m = re.search(r"\{(.*)\}", block, flags=re.S)
    if not m:
        return None
    inner = m.group(1)
    # Split on commas, but keep tokens as strings
    tokens = [t.strip() for t in inner.replace("\n", " ").split(",")]
    return [t for t in tokens if t]


def _format_envi_list(key: str, values: list[str], wrap: int = 10) -> str:
    """Format ENVI header list block with braces."""
    if not values:
        return ""
    lines = []
    lines.append(f"{key} = {{")
    for i in range(0, len(values), wrap):
        chunk = values[i : i + wrap]
        lines.append("  " + ", ".join(chunk) + ("," if i + wrap < len(values) else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _band_name_has_wavelength(name: str) -> bool:
    value = str(name).lower()
    return " nanomet" in value or " nm" in value


def _append_wavelength_to_band_names(
    band_names: list[str],
    wavelengths_nm: list[float],
    band_idxs: list[int],
) -> list[str]:
    updated: list[str] = []
    for token, source_band in zip(band_names, band_idxs):
        if _band_name_has_wavelength(token):
            updated.append(token)
            continue
        if 1 <= source_band <= len(wavelengths_nm) and math.isfinite(wavelengths_nm[source_band - 1]):
            name = str(token).strip().strip('"\'')
            updated.append(f"{name} ({wavelengths_nm[source_band - 1]:.5f} nanometres)")
        else:
            updated.append(token)
    return updated


def _wavelength_units_to_scale(units_block: str | None) -> float:
    """Return multiplier to convert header wavelengths to nm."""
    if not units_block:
        return 1.0
    s = units_block.split("=", 1)[-1].strip().strip("{}\"'").strip().lower()
    if "mic" in s or "um" in s or "\u00b5m" in s:
        return 1000.0
    return 1.0


def _select_band_indices_from_wavelengths(
    wavelengths: list[float],
    *,
    nm_min: float,
    nm_max: float,
    include_min: bool,
    include_max: bool,
) -> list[int]:
    idxs: list[int] = []
    for i, wl in enumerate(wavelengths, start=1):  # 1-based
        if include_min:
            ok_min = wl >= nm_min
        else:
            ok_min = wl > nm_min
        if include_max:
            ok_max = wl <= nm_max
        else:
            ok_max = wl < nm_max
        if ok_min and ok_max:
            idxs.append(i)
    return idxs


def _as_floats(tokens: list[str]) -> list[float]:
    out: list[float] = []
    for t in tokens:
        try:
            out.append(float(t))
        except Exception:
            out.append(float("nan"))
    return out


def _normalise_envi_wavelength_units(hdr_text: str) -> str:
    units_value = _get_envi_scalar_value(hdr_text, "wavelength units")
    if units_value:
        u = units_value.strip().strip("{}\"'").strip().lower()
        if u in {"nanometres", "nanometers", "nanometre", "nanometer", "nm"}:
            return _set_envi_scalar_value(hdr_text, "wavelength units", "nanometres")
        if u not in {"unknown", "nan", "none", ""}:
            return hdr_text

    wl_block = _extract_envi_block(hdr_text, "wavelength")
    wl_tokens = _parse_braced_list(wl_block) if wl_block else None
    if not wl_tokens:
        return hdr_text

    wl_values = [v for v in _as_floats(wl_tokens) if math.isfinite(v)]
    if not wl_values:
        return hdr_text

    if min(wl_values) >= 300.0 and max(wl_values) <= 2500.0:
        return _set_envi_scalar_value(hdr_text, "wavelength units", "nanometres")

    return hdr_text


def _parse_int_list(block: str | None) -> list[int] | None:
    tokens = _parse_braced_list(block) if block else None
    if not tokens:
        return None

    values: list[int] = []
    for token in tokens:
        try:
            values.append(int(round(float(token))))
        except Exception:
            continue
    return values or None


def _derive_default_bands_from_wavelengths(hdr_text: str, band_idxs: list[int]) -> list[int] | None:
    wl_block = _extract_envi_block(hdr_text, "wavelength")
    wl_tokens = _parse_braced_list(wl_block) if wl_block else None
    if not wl_tokens:
        return None

    scale = _wavelength_units_to_scale(_extract_envi_block(hdr_text, "wavelength units"))
    full_wavelengths = [v * scale for v in _as_floats(wl_tokens)]
    subset_wavelengths = []
    for src_idx in band_idxs:
        if 1 <= src_idx <= len(full_wavelengths):
            subset_wavelengths.append(full_wavelengths[src_idx - 1])
        else:
            subset_wavelengths.append(float("nan"))

    finite_wls = [w for w in subset_wavelengths if math.isfinite(w)]
    if not finite_wls:
        return None

    wl_min = min(finite_wls)
    wl_max = max(finite_wls)

    # Choose a sensible *viewer default* triplet based on spectral coverage.
    # QGIS/ENVI will label these as R/G/B even if they are not true visible bands.
    #
    # - If the subset spans visible wavelengths, default to an approximate true-color composite.
    # - If the subset is NIR/SWIR only (e.g., FX17 ~951–1711nm), default to a false-color
    #   composite that is useful for vegetation/moisture contrast.
    if wl_min <= 700.0 and wl_max >= 450.0:
        # True-color-ish: R~650, G~550, B~450
        preferred_nm = (650.0, 550.0, 450.0)
    elif wl_min >= 900.0:
        # SWIR/NIR false-color: R~1600, G~1300, B~1000
        preferred_nm = (1600.0, 1300.0, 1000.0)
    else:
        # Mixed range without strong blue coverage: vegetation false-color.
        preferred_nm = (800.0, 650.0, 550.0)
    chosen: list[int] = []
    used_positions: set[int] = set()
    for target_nm in preferred_nm:
        best_position: int | None = None
        best_diff: float | None = None
        for position, wavelength_nm in enumerate(subset_wavelengths, start=1):
            if position in used_positions or not math.isfinite(wavelength_nm):
                continue
            diff = abs(wavelength_nm - target_nm)
            if best_diff is None or diff < best_diff:
                best_position = position
                best_diff = diff
        if best_position is not None:
            used_positions.add(best_position)
            chosen.append(best_position)

    return chosen if len(chosen) == 3 else None


def _select_default_bands_for_subset(hdr_text: str, band_idxs: list[int]) -> list[int] | None:
    source_defaults = _parse_int_list(_extract_envi_block(hdr_text, "default bands"))
    if source_defaults:
        subset_position_by_source_band = {
            int(source_band_idx): subset_position
            for subset_position, source_band_idx in enumerate(band_idxs, start=1)
        }
        remapped = [
            subset_position_by_source_band[source_band_idx]
            for source_band_idx in source_defaults
            if source_band_idx in subset_position_by_source_band
        ]
        if len(remapped) >= 3:
            return remapped[:3]

    derived = _derive_default_bands_from_wavelengths(hdr_text, band_idxs)
    if derived:
        return derived

    if len(band_idxs) >= 3:
        return [max(1, int(round(len(band_idxs) * ratio))) for ratio in (0.77, 0.41, 0.26)]

    return None


def _copy_dataset_and_band_metadata_subset(src_ds, dst_ds, src_band_idxs: list[int]) -> None:
    """Best-effort copy of dataset metadata + per-band descriptions/metadata.

    Helps QGIS show detailed band information ("More information").
    src_band_idxs are 1-based indices in the source dataset mapping to bands 1..N
    in the destination dataset.
    """
    if src_ds is None or dst_ds is None:
        return

    # Copy dataset metadata (all domains). Some producers store rich "Band_1=..." info
    # in non-default metadata domains.
    try:
        domains = src_ds.GetMetadataDomainList() or []
        # Ensure default domain is included
        domains = list(dict.fromkeys(["", *domains]))
        for dom in domains:
            try:
                md = src_ds.GetMetadata(dom) or {}
                if md:
                    dst_ds.SetMetadata(md, dom)
            except Exception:
                continue
    except Exception:
        pass

    try:
        dst_band_count = int(dst_ds.RasterCount or 0)
        for j in range(1, dst_band_count + 1):
            if j - 1 >= len(src_band_idxs):
                break
            i = int(src_band_idxs[j - 1])
            if i < 1:
                continue
            sb = src_ds.GetRasterBand(i)
            db = dst_ds.GetRasterBand(j)
            if sb is None or db is None:
                continue
            try:
                desc = sb.GetDescription() or ""
                if desc.strip():
                    db.SetDescription(desc)
            except Exception:
                pass
            # Copy band metadata (all domains)
            try:
                bdomains = sb.GetMetadataDomainList() or []
                bdomains = list(dict.fromkeys(["", *bdomains]))
                for dom in bdomains:
                    try:
                        bmd = sb.GetMetadata(dom) or {}
                        if bmd:
                            db.SetMetadata(bmd, dom)
                    except Exception:
                        continue
            except Exception:
                pass

            # Copy common band attributes that affect how values are interpreted.
            try:
                ndv = sb.GetNoDataValue()
                if ndv is not None:
                    db.SetNoDataValue(ndv)
            except Exception:
                pass
            try:
                unit = sb.GetUnitType() or ""
                if unit.strip():
                    db.SetUnitType(unit)
            except Exception:
                pass
            try:
                scale = sb.GetScale()
                if scale is not None:
                    db.SetScale(scale)
            except Exception:
                pass
            try:
                offset = sb.GetOffset()
                if offset is not None:
                    db.SetOffset(offset)
            except Exception:
                pass
    except Exception:
        pass


def _format_envi_int_list(key: str, values: list[int], wrap: int = 25) -> str:
    """Format an ENVI int list block with braces."""
    if not values:
        return ""
    as_str = [str(int(v)) for v in values]
    return _format_envi_list(key, as_str, wrap=wrap)


def _set_envi_block(hdr_text: str, key_lower: str, new_block: str) -> str:
    """Replace or append a full ENVI `key = value` block (supports braced lists)."""
    return _replace_or_append_envi_block(hdr_text, key_lower, new_block)


def _apply_output_band_descriptions_from_header(dst_ds, input_hdr_text: str, band_idxs: list[int]) -> None:
    """Set output per-band descriptions from the input ENVI header.

    QGIS always numbers bands as Band 001..N (position in the output). This makes
    the *description* clearly reflect the original source band (e.g., Band 10 ...).
    """
    if dst_ds is None:
        return

    band_names = _parse_braced_list(_extract_envi_block(input_hdr_text, "band names"))
    wl_tokens = _parse_braced_list(_extract_envi_block(input_hdr_text, "wavelength"))
    scale = _wavelength_units_to_scale(_extract_envi_block(input_hdr_text, "wavelength units"))
    wl_vals = _as_floats(wl_tokens) if wl_tokens else []
    wl_nm = [v * scale for v in wl_vals] if wl_vals else []

    try:
        dst_band_count = int(dst_ds.RasterCount or 0)
    except Exception:
        return

    for j in range(1, dst_band_count + 1):
        if j - 1 >= len(band_idxs):
            break
        src_i = int(band_idxs[j - 1])
        if src_i < 1:
            continue

        b = None
        try:
            b = dst_ds.GetRasterBand(j)
        except Exception:
            b = None
        if b is None:
            continue

        # If metadata copy already provided a meaningful description, prefer it.
        # However, older outputs may have plain descriptions like "Band 10" without
        # wavelength units; in that case, augment using the header wavelength list.
        try:
            existing = (b.GetDescription() or "").strip()
        except Exception:
            existing = ""
        existing_lower = existing.lower()
        has_wavelength_units = (" nanomet" in existing_lower) or (" nm" in existing_lower)

        wl_txt = None
        if wl_nm and 1 <= src_i <= len(wl_nm) and math.isfinite(wl_nm[src_i - 1]):
            wl_txt = f"{wl_nm[src_i - 1]:.5f} nanometres"

        if existing and has_wavelength_units:
            continue
        if existing and wl_txt and not has_wavelength_units:
            try:
                b.SetDescription(f"{existing} ({wl_txt})")
            except Exception:
                pass
            continue

        desc: str | None = None

        if band_names and 1 <= src_i <= len(band_names):
            # Strip optional quotes for nicer display
            desc = str(band_names[src_i - 1]).strip().strip("\"'")

        if not desc:
            desc = f"Band {src_i}" + (f" ({wl_txt})" if wl_txt else "")

        try:
            b.SetDescription(desc)
        except Exception:
            continue


def _subset_envi_spectral_blocks(
    *,
    input_hdr_text: str,
    output_hdr_text: str,
    band_idxs: list[int],
) -> str:
    """Return output header text with spectral lists replaced by subset versions."""

    wl_block = _extract_envi_block(input_hdr_text, "wavelength")
    wl_tokens = _parse_braced_list(wl_block) if wl_block else None
    wl_scale = _wavelength_units_to_scale(_extract_envi_block(input_hdr_text, "wavelength units"))
    wavelengths_nm = [value * wl_scale for value in _as_floats(wl_tokens)] if wl_tokens else []

    def subset_block(key: str) -> str | None:
        blk = _extract_envi_block(input_hdr_text, key.lower())
        toks = _parse_braced_list(blk) if blk else None
        if not toks:
            return None
        sub = [toks[i - 1] for i in band_idxs if 1 <= i <= len(toks)]
        if key == "band names" and wavelengths_nm:
            sub = _append_wavelength_to_band_names(sub, wavelengths_nm, band_idxs)
        return _format_envi_list(key, sub)

    units_block = _extract_envi_block(input_hdr_text, "wavelength units")

    new_blocks: list[str] = []
    for key in ("wavelength", "fwhm", "band names", "bbl"):
        nb = subset_block(key)
        if nb:
            new_blocks.append(nb)

    if units_block:
        new_blocks.append(units_block.strip() + "\n")

    output_hdr_text2 = _remove_envi_blocks(output_hdr_text, [k.lower() for k in _SPECTRAL_KEYS])
    if new_blocks:
        output_hdr_text2 = output_hdr_text2.rstrip() + "\n\n" + "".join(new_blocks)
    return output_hdr_text2


def _copy_envi_spectral_blocks(
    *,
    input_hdr_text: str,
    output_hdr_text: str,
) -> str:
    """Copy spectral metadata blocks from input header to output header."""
    band_block = _extract_envi_block(input_hdr_text, "band names")
    band_tokens = _parse_braced_list(band_block) if band_block else None
    band_idxs = list(range(1, len(band_tokens) + 1)) if band_tokens else []
    if not band_idxs:
        return output_hdr_text
    return _subset_envi_spectral_blocks(
        input_hdr_text=input_hdr_text,
        output_hdr_text=output_hdr_text,
        band_idxs=band_idxs,
    )


def _get_envi_scalar_value(hdr_text: str, key_lower: str) -> str | None:
    m = re.search(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.+?)\s*$", hdr_text)
    if not m:
        return None
    return m.group(1).strip().strip("{}\"'")


def _set_envi_scalar_value(hdr_text: str, key_lower: str, value: str) -> str:
    pattern = re.compile(rf"(?im)^(\s*{re.escape(key_lower)}\s*=\s*).*$")
    if pattern.search(hdr_text):
        return pattern.sub(lambda m: f"{m.group(1)}{value}", hdr_text, count=1)
    # Append if missing
    return hdr_text.rstrip() + f"\n{key_lower} = {value}\n"


def _replace_or_append_envi_block(hdr_text: str, key_lower: str, new_block: str) -> str:
    old_block = _extract_envi_block(hdr_text, key_lower)
    if old_block is not None:
        return hdr_text.replace(old_block, new_block)
    return hdr_text.rstrip() + "\n" + new_block


def _subset_spectral_blocks_inplace(hdr_text: str, band_idxs: list[int]) -> str:
    """Subset spectral list blocks in the same header text, keeping other keys intact."""
    out = hdr_text
    wl_block = _extract_envi_block(hdr_text, "wavelength")
    wl_tokens = _parse_braced_list(wl_block) if wl_block else None
    wl_scale = _wavelength_units_to_scale(_extract_envi_block(hdr_text, "wavelength units"))
    wavelengths_nm = [value * wl_scale for value in _as_floats(wl_tokens)] if wl_tokens else []
    for key in ("wavelength", "fwhm", "band names", "bbl"):
        blk = _extract_envi_block(hdr_text, key)
        toks = _parse_braced_list(blk) if blk else None
        if not toks:
            continue
        sub = [toks[i - 1] for i in band_idxs if 1 <= i <= len(toks)]
        if key == "band names" and wavelengths_nm:
            sub = _append_wavelength_to_band_names(sub, wavelengths_nm, band_idxs)
        new_block = _format_envi_list(key, sub)
        out = _replace_or_append_envi_block(out, key, new_block)
    # Keep wavelength units (not subset)
    return out


def stack_envi_tiles_by_wavelength_range(
    *,
    input_dir: str,
    output_dir: str,
    range_spec: RangeSpec,
    envi_interleave: str = "BSQ",
    only_filenames: set[str] | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    input_files = sorted(
        f
        for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
        and os.path.splitext(f)[1].lower() in _INPUT_RASTER_EXTS
        and (only_filenames is None or f in only_filenames)
    )

    if not input_files:
        raise RuntimeError(f"No ENVI raster files found in: {input_dir}")

    for fname in input_files:
        in_path = os.path.join(input_dir, fname)
        in_hdr = _envi_hdr_path(in_path)
        if not os.path.exists(in_hdr):
            print(f"SKIP {fname}: missing .hdr")
            continue

        hdr_text = _read_text(in_hdr)
        wavelength_block = _extract_envi_block(hdr_text, "wavelength")
        if wavelength_block is None:
            print(f"SKIP {fname}: no wavelength block")
            continue

        wl_tokens = _parse_braced_list(wavelength_block)
        if not wl_tokens:
            print(f"SKIP {fname}: empty wavelength list")
            continue

        units_block = _extract_envi_block(hdr_text, "wavelength units")
        scale = _wavelength_units_to_scale(units_block)
        wl_vals = _as_floats(wl_tokens)
        wl_nm = [v * scale for v in wl_vals]

        band_idxs = _select_band_indices_from_wavelengths(
            wl_nm,
            nm_min=range_spec.nm_min,
            nm_max=range_spec.nm_max,
            include_min=range_spec.include_min,
            include_max=range_spec.include_max,
        )

        if not band_idxs:
            print(f"SKIP {fname}: no bands in range {range_spec.nm_min}-{range_spec.nm_max} nm")
            continue

        out_path = os.path.join(output_dir, _envi_output_data_filename(fname))

        src_ds = gdal.Open(in_path)
        if src_ds is None:
            print(f"SKIP {fname}: GDAL cannot open")
            continue

        try:
            src_samples = int(src_ds.RasterXSize)
            src_lines = int(src_ds.RasterYSize)
        except Exception:
            src_samples = 0
            src_lines = 0

        src_band1 = None
        src_dtype = None
        src_nodata = None
        try:
            src_band1 = src_ds.GetRasterBand(1)
            if src_band1 is not None:
                src_dtype = src_band1.DataType
                src_nodata = src_band1.GetNoDataValue()
        except Exception:
            src_dtype = None
            src_nodata = None

        # Translate with selected band list.
        interleave_for_file = str(envi_interleave).strip().upper() if envi_interleave else "BSQ"
        if not interleave_for_file:
            interleave_for_file = "BSQ"
        translate_opts = gdal.TranslateOptions(
            format="ENVI",
            bandList=band_idxs,
            outputType=src_dtype,
            noData=src_nodata,
            creationOptions=[f"INTERLEAVE={interleave_for_file}"],
        )

        out_ds = gdal.Translate(out_path, src_ds, options=translate_opts)
        if out_ds is None:
            print(f"FAIL {fname}: gdal.Translate failed")
            src_ds = None
            continue

        # Preserve detailed band metadata/descriptions for QGIS "More information".
        _copy_dataset_and_band_metadata_subset(src_ds, out_ds, band_idxs)
        _apply_output_band_descriptions_from_header(out_ds, hdr_text, band_idxs)

        src_ds = None
        out_ds.FlushCache()
        out_ds = None

        # Update output header spectral lists (subset to selected indices)
        out_hdr = _envi_hdr_path(out_path)
        if not os.path.exists(out_hdr):
            print(f"WARN {os.path.basename(out_path)}: missing output .hdr")
            continue

        # Base output header on input header to preserve all metadata, but update core
        # dimensional + spectral fields to match the subset.
        new_hdr = hdr_text
        if src_samples > 0:
            new_hdr = _set_envi_scalar_value(new_hdr, "samples", str(src_samples))
        if src_lines > 0:
            new_hdr = _set_envi_scalar_value(new_hdr, "lines", str(src_lines))
        new_hdr = _set_envi_scalar_value(new_hdr, "bands", str(int(len(band_idxs))))
        new_hdr = _set_envi_scalar_value(new_hdr, "interleave", interleave_for_file.lower())
        new_hdr = _subset_spectral_blocks_inplace(new_hdr, band_idxs)
        new_hdr = _normalise_envi_wavelength_units(new_hdr)
        new_hdr = _set_envi_block(new_hdr, "source bands", _format_envi_int_list("source bands", band_idxs))
        default_bands = _select_default_bands_for_subset(hdr_text, band_idxs)
        if default_bands:
            new_hdr = _set_envi_scalar_value(
                new_hdr,
                "default bands",
                "{" + ", ".join(str(v) for v in default_bands) + "}",
            )
        _write_text(out_hdr, new_hdr)

        print(
            f"OK {fname} -> {os.path.basename(out_path)} | bands {len(band_idxs)}/{len(wl_tokens)} in {range_spec.nm_min}-{range_spec.nm_max} nm"
        )


def stack_envi_tiles_by_band_range(
    *,
    input_dir: str,
    output_dir: str,
    band_range: BandRangeSpec,
    envi_interleave: str = "BSQ",
    only_filenames: set[str] | None = None,
) -> None:
    """Subset ENVI tiles by explicit band indices (1-based, inclusive)."""
    if band_range.band_min < 1 or band_range.band_max < 1:
        raise ValueError("band_min/band_max must be >= 1 (GDAL uses 1-based bands)")
    if band_range.band_max < band_range.band_min:
        raise ValueError("band_max must be >= band_min")

    os.makedirs(output_dir, exist_ok=True)

    input_files = sorted(
        f
        for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
        and os.path.splitext(f)[1].lower() in _INPUT_RASTER_EXTS
        and (only_filenames is None or f in only_filenames)
    )

    if not input_files:
        raise RuntimeError(f"No ENVI raster files found in: {input_dir}")

    for fname in input_files:
        in_path = os.path.join(input_dir, fname)
        in_hdr = _envi_hdr_path(in_path)

        src_ds = gdal.Open(in_path)
        if src_ds is None:
            print(f"SKIP {fname}: GDAL cannot open")
            continue
        src_samples = int(src_ds.RasterXSize)
        src_lines = int(src_ds.RasterYSize)
        band_count = int(src_ds.RasterCount or 0)
        if band_count <= 0:
            print(f"SKIP {fname}: no bands")
            src_ds = None
            continue

        start = max(1, int(band_range.band_min))
        end = min(band_count, int(band_range.band_max))
        if start > end:
            print(f"SKIP {fname}: requested bands {band_range.band_min}-{band_range.band_max} outside 1-{band_count}")
            src_ds = None
            continue

        band_idxs = list(range(start, end + 1))

        out_path = os.path.join(output_dir, _envi_output_data_filename(fname))

        # Prefer preserving interleave from the original header (if present).
        # Always default to BSQ so ENVI is valid.
        interleave_for_file = str(envi_interleave).strip().upper() if envi_interleave else "BSQ"
        in_hdr_text: str | None = None
        if os.path.exists(in_hdr):
            in_hdr_text = _read_text(in_hdr)
            hdr_interleave = _get_envi_scalar_value(in_hdr_text, "interleave")
            if hdr_interleave:
                interleave_for_file = str(hdr_interleave).strip().upper()

        if not interleave_for_file:
            interleave_for_file = "BSQ"

        translate_opts = gdal.TranslateOptions(
            format="ENVI",
            bandList=band_idxs,
            outputType=src_ds.GetRasterBand(1).DataType if src_ds.GetRasterBand(1) is not None else None,
            noData=src_ds.GetRasterBand(1).GetNoDataValue() if src_ds.GetRasterBand(1) is not None else None,
            creationOptions=[f"INTERLEAVE={interleave_for_file}"] if interleave_for_file else None,
        )

        out_ds = gdal.Translate(out_path, src_ds, options=translate_opts)
        if out_ds is None:
            print(f"FAIL {fname}: gdal.Translate failed")
            src_ds = None
            continue

        # Preserve detailed band metadata/descriptions for QGIS "More information".
        _copy_dataset_and_band_metadata_subset(src_ds, out_ds, band_idxs)
        if in_hdr_text is not None:
            _apply_output_band_descriptions_from_header(out_ds, in_hdr_text, band_idxs)

        src_ds = None
        out_ds.FlushCache()
        out_ds = None

        out_hdr = _envi_hdr_path(out_path)
        if not os.path.exists(out_hdr):
            print(f"WARN {os.path.basename(out_path)}: missing output .hdr")
            continue

        if in_hdr_text is not None:
            # Base the output header on the ORIGINAL header text to preserve all metadata,
            # then update only the required dimensional/spectral fields.
            new_hdr = in_hdr_text
            new_hdr = _set_envi_scalar_value(new_hdr, "samples", str(src_samples))
            new_hdr = _set_envi_scalar_value(new_hdr, "lines", str(src_lines))
            new_hdr = _set_envi_scalar_value(new_hdr, "bands", str(int(len(band_idxs))))
            new_hdr = _set_envi_scalar_value(new_hdr, "interleave", interleave_for_file.lower())
            new_hdr = _subset_spectral_blocks_inplace(new_hdr, band_idxs)
            new_hdr = _normalise_envi_wavelength_units(new_hdr)
            new_hdr = _set_envi_block(new_hdr, "source bands", _format_envi_int_list("source bands", band_idxs))
            default_bands = _select_default_bands_for_subset(in_hdr_text, band_idxs)
            if default_bands:
                new_hdr = _set_envi_scalar_value(
                    new_hdr,
                    "default bands",
                    "{" + ", ".join(str(v) for v in default_bands) + "}",
                )
            _write_text(out_hdr, new_hdr)
            final_hdr = _normalise_envi_wavelength_units(_read_text(out_hdr))
            if final_hdr != new_hdr:
                _write_text(out_hdr, final_hdr)
        else:
            # For GeoTIFF inputs, there is no ENVI header to preserve. Still write a
            # minimal mapping and ensure key fields exist in the GDAL-generated header.
            try:
                out_hdr_text = _read_text(out_hdr)
                out_hdr_text = _set_envi_scalar_value(out_hdr_text, "interleave", interleave_for_file.lower())
                out_hdr_text = _set_envi_block(
                    out_hdr_text,
                    "source bands",
                    _format_envi_int_list("source bands", band_idxs),
                )
                out_hdr_text = _normalise_envi_wavelength_units(out_hdr_text)
                _write_text(out_hdr, out_hdr_text)
            except Exception:
                print(f"WARN {fname}: missing input .hdr; output .hdr is GDAL-generated")

        print(f"OK {fname} -> {os.path.basename(out_path)} | bands {start}-{end} (n={len(band_idxs)}) of {band_count}")


def resample_envi_tiles(
    *,
    input_dir: str,
    output_dir: str,
    x_res: float,
    y_res: float | None = None,
    resample_alg: str = "bilinear",
    envi_interleave: str = "BSQ",
    only_filenames: set[str] | None = None,
) -> None:
    """Resample ENVI tiles to a target resolution while preserving spectral metadata."""
    if x_res <= 0:
        raise ValueError("x_res must be > 0")
    if y_res is None:
        y_res = x_res
    if y_res <= 0:
        raise ValueError("y_res must be > 0")

    os.makedirs(output_dir, exist_ok=True)

    input_files = sorted(
        f
        for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
        and os.path.splitext(f)[1].lower() in _INPUT_RASTER_EXTS
        and (only_filenames is None or f in only_filenames)
    )

    if not input_files:
        raise RuntimeError(f"No ENVI raster files found in: {input_dir}")

    for fname in input_files:
        in_path = os.path.join(input_dir, fname)
        in_hdr = _envi_hdr_path(in_path)
        out_path = os.path.join(output_dir, _envi_output_data_filename(fname))

        src_ds = gdal.Open(in_path)
        if src_ds is None:
            print(f"SKIP {fname}: GDAL cannot open")
            continue

        interleave_for_file = str(envi_interleave).strip().upper() if envi_interleave else "BSQ"
        in_hdr_text: str | None = None
        if os.path.exists(in_hdr):
            in_hdr_text = _read_text(in_hdr)
            hdr_interleave = _get_envi_scalar_value(in_hdr_text, "interleave")
            if hdr_interleave:
                interleave_for_file = str(hdr_interleave).strip().upper()
        if not interleave_for_file:
            interleave_for_file = "BSQ"

        warp_opts = gdal.WarpOptions(
            format="ENVI",
            xRes=float(x_res),
            yRes=float(y_res),
            resampleAlg=resample_alg,
            creationOptions=[f"INTERLEAVE={interleave_for_file}"],
        )
        out_ds = gdal.Warp(out_path, src_ds, options=warp_opts)
        if out_ds is None:
            print(f"FAIL {fname}: gdal.Warp failed")
            src_ds = None
            continue

        _copy_dataset_and_band_metadata_subset(
            src_ds,
            out_ds,
            list(range(1, int(src_ds.RasterCount) + 1)),
        )

        src_ds = None
        out_ds.FlushCache()
        out_ds = None

        out_hdr = _envi_hdr_path(out_path)
        if not os.path.exists(out_hdr):
            print(f"WARN {os.path.basename(out_path)}: missing output .hdr")
            continue

        out_hdr_text = _read_text(out_hdr)
        if in_hdr_text is not None:
            new_hdr = _copy_envi_spectral_blocks(
                input_hdr_text=in_hdr_text,
                output_hdr_text=out_hdr_text,
            )
            new_hdr = _set_envi_scalar_value(new_hdr, "interleave", interleave_for_file.lower())
            new_hdr = _normalise_envi_wavelength_units(new_hdr)
            default_bands = _select_default_bands_for_subset(
                in_hdr_text,
                list(range(1, int(_get_envi_scalar_value(in_hdr_text, "bands") or 0) + 1)),
            )
            if default_bands:
                new_hdr = _set_envi_scalar_value(
                    new_hdr,
                    "default bands",
                    "{" + ", ".join(str(v) for v in default_bands) + "}",
                )
            _write_text(out_hdr, new_hdr)
        print(
            f"OK {fname} -> {os.path.basename(out_path)} | resampled to {x_res:g}m x {y_res:g}m with {resample_alg}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Subset hyperspectral tiles and write ENVI outputs.")
    p.add_argument("--mode", choices=["band-range", "wavelength-range"], default="band-range")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--band-min", type=int, help="For --mode band-range")
    p.add_argument("--band-max", type=int, help="For --mode band-range")
    p.add_argument("--nm-min", type=float, help="For --mode wavelength-range")
    p.add_argument("--nm-max", type=float, help="For --mode wavelength-range")
    p.add_argument("--only", default=None, help="Optional comma-separated input filenames to process")
    p.add_argument("--interleave", default="BSQ")
    args = p.parse_args()

    only_filenames = None
    if args.only:
        only_filenames = {x.strip() for x in str(args.only).split(",") if x.strip()}

    if args.mode == "band-range":
        if args.band_min is None or args.band_max is None:
            raise SystemExit("--band-min and --band-max are required for --mode band-range")
        band_range = BandRangeSpec(name=f"{args.band_min}_{args.band_max}", band_min=int(args.band_min), band_max=int(args.band_max))
        stack_envi_tiles_by_band_range(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            band_range=band_range,
            envi_interleave=args.interleave,
            only_filenames=only_filenames,
        )
    else:
        if args.nm_min is None or args.nm_max is None:
            raise SystemExit("--nm-min and --nm-max are required for --mode wavelength-range")
        range_spec = RangeSpec(name=f"{args.nm_min:g}_{args.nm_max:g}", nm_min=float(args.nm_min), nm_max=float(args.nm_max))
        stack_envi_tiles_by_wavelength_range(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            range_spec=range_spec,
            envi_interleave=args.interleave,
            only_filenames=only_filenames,
        )

# %%
