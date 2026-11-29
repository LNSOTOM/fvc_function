#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wavelength-based band selection for hyperspectral water-absorption ablations.

This module provides reusable, metadata-driven band selection so experiments
never hard-code band indices. The main use case is the examiner-requested
ablation that removes interpolated atmospheric water-absorption wavelengths
(default 1320.9–1419.62 nm) from the combined FX10+FX17 reflectance stack
(296 bands: FX10 206 bands 421.345–978.565 nm followed by FX17 90 bands
978.850–1604.130 nm).

Key entry points:
- find_envi_header(path):              locate a representative .hdr file
- read_wavelengths_nm(hdr_path):       wavelengths converted to nanometres
- run_spectral_qa_checks(...):         duplicates / ordering / flagged bands
- compute_water_band_exclusion(...):   retained + excluded indices
- save_band_selection_metadata(...):   persist exclusion mask + wavelengths
- format_exclusion_report(...):        human-readable summary for logs

CLI usage (reports indices without training):
    python wavelength_band_selection.py /path/to/tiles_or_header.hdr \
        --range-nm 1320.9 1419.62 [--scan-tile] [--save-dir OUT]
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

try:
    from read_envi_metadata import parse_envi_header
except ImportError:  # package-style import when called from elsewhere
    from phase_3_models.unet_site_models.read_envi_metadata import parse_envi_header


DEFAULT_WATER_BAND_RANGE_NM = (1320.9, 1419.62)

# Expected combined-stack layout used only for verification reporting
# (FX10 retained original bands 10–215, FX17 retained original bands 7–96).
EXPECTED_FX10_FX17_LAYOUT = {
    "total_bands": 296,
    "fx10_bands": 206,
    "fx17_bands": 90,
    "fx10_range_nm": (421.345, 978.565),
    "fx17_range_nm": (978.850, 1604.130),
    "fx10_first_original_band": 10,  # 1-based original FX10 band number
    "fx17_first_original_band": 7,   # 1-based original FX17 band number
}


# ---------------------------------------------------------------------------
# Header discovery and parsing
# ---------------------------------------------------------------------------

def find_envi_header(path):
    """Return a representative .hdr path for a header file, data file, or folder."""
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() == ".hdr":
            return p
        candidate = p.with_suffix(p.suffix + ".hdr")
        if candidate.exists():
            return candidate
        candidate = p.with_suffix(".hdr")
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"No ENVI header found next to data file: {p}")
    if p.is_dir():
        hdrs = sorted(p.glob("*.hdr"))
        if not hdrs:
            raise FileNotFoundError(f"No .hdr files found in {p}")
        return hdrs[0]
    raise FileNotFoundError(f"Path does not exist: {p}")


def _parse_bad_band_list(hdr_path):
    """Parse the optional ENVI ``bbl`` (bad band list) field. 1=good, 0=bad."""
    content = Path(hdr_path).read_text(errors="replace")
    match = re.search(r"\bbbl\s*=\s*\{([^}]+)\}", content, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    values = [v.strip() for v in match.group(1).replace("\n", "").split(",") if v.strip()]
    return [float(v) != 0.0 for v in values]


def read_wavelengths_nm(hdr_path):
    """
    Read band-centre wavelengths from an ENVI header and convert to nanometres.

    Returns:
        wavelengths_nm (np.ndarray), metadata (dict with band_names, units,
        bbl, original units, etc.)
    """
    hdr_path = find_envi_header(hdr_path)
    metadata = parse_envi_header(hdr_path)

    wavelengths = metadata.get("wavelengths")
    if not wavelengths:
        raise ValueError(f"No wavelength list found in ENVI header: {hdr_path}")
    wavelengths = np.asarray(wavelengths, dtype=np.float64)

    units = str(metadata.get("wavelength_units", "")).strip().lower()
    converted_from = None
    if units.startswith(("micro", "um", "µm")):
        wavelengths = wavelengths * 1000.0
        converted_from = "micrometres"
    elif units in {"", "unknown"} and np.nanmax(wavelengths) < 100.0:
        # No unit declared but magnitudes are micrometre-like
        wavelengths = wavelengths * 1000.0
        converted_from = "micrometres (inferred from magnitude)"

    info = {
        "hdr_path": str(hdr_path),
        "band_names": metadata.get("band_names"),
        "wavelength_units_raw": metadata.get("wavelength_units"),
        "converted_from": converted_from,
        "bbl_good": _parse_bad_band_list(hdr_path),
        "num_bands_header": metadata.get("bands"),
    }
    return wavelengths, info


# ---------------------------------------------------------------------------
# QA checks
# ---------------------------------------------------------------------------

def run_spectral_qa_checks(wavelengths_nm, band_names=None, bbl_good=None):
    """
    Check wavelength metadata quality before band selection.

    Returns a dict with:
        duplicated_wavelength_indices, non_monotonic_indices,
        interpolated_band_indices (from band names, i.e. flagged during
        reflectance preprocessing), bad_band_indices (from the ENVI bbl field,
        i.e. flagged during sensor calibration), warnings (list of strings).
    """
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    warnings = []

    if not np.all(np.isfinite(wl)):
        warnings.append("Non-finite wavelength values present in header metadata.")

    # Duplicates
    _, inverse, counts = np.unique(wl, return_inverse=True, return_counts=True)
    duplicated = np.flatnonzero(counts[inverse] > 1).tolist()
    if duplicated:
        warnings.append(f"{len(duplicated)} bands share duplicated wavelengths.")

    # Ordering (combined FX10+FX17 stacks should be strictly increasing,
    # including across the sensor junction)
    diffs = np.diff(wl)
    non_monotonic = (np.flatnonzero(diffs <= 0) + 1).tolist()
    if non_monotonic:
        warnings.append(
            f"Wavelengths are not strictly increasing at indices {non_monotonic[:10]}"
            f"{'...' if len(non_monotonic) > 10 else ''}."
        )

    # Bands flagged as interpolated/bad in band-name metadata
    # (these were interpolated during reflectance preprocessing)
    interpolated = []
    name_flagged_bad = []
    if band_names:
        for i, name in enumerate(band_names):
            lowered = str(name).lower()
            if "interpolat" in lowered:
                interpolated.append(i)
            if "bad" in lowered:
                name_flagged_bad.append(i)

    # Bands flagged in the ENVI bbl field (sensor-calibration bad-band list)
    bbl_bad = []
    if bbl_good is not None:
        bbl_bad = [i for i, good in enumerate(bbl_good) if not good]
        if len(bbl_good) != len(wl):
            warnings.append(
                f"bbl length ({len(bbl_good)}) does not match wavelength count ({len(wl)})."
            )

    return {
        "duplicated_wavelength_indices": duplicated,
        "non_monotonic_indices": non_monotonic,
        "interpolated_band_indices": interpolated,
        "name_flagged_bad_indices": name_flagged_bad,
        "bbl_bad_band_indices": bbl_bad,
        "warnings": warnings,
    }


def detect_sensor_segments(wavelengths_nm, spacing_jump_factor=1.8):
    """
    Detect contiguous sensor segments (e.g. FX10 vs FX17) from sampling-interval
    changes. Returns a list of dicts with start/end indices and wavelength range.
    """
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    if wl.size < 3:
        return [{"start": 0, "end": int(wl.size) - 1,
                 "min_nm": float(wl.min()), "max_nm": float(wl.max())}]

    diffs = np.diff(wl)
    boundaries = [0]
    for i in range(1, diffs.size):
        prev, cur = diffs[i - 1], diffs[i]
        if prev > 0 and cur > 0 and (cur / prev > spacing_jump_factor or prev / cur > spacing_jump_factor):
            boundaries.append(i + 1)
    boundaries.append(wl.size)

    # Merge sliver segments (e.g. the single band straddling a sensor junction,
    # where the FX10→FX17 gap is smaller than either sensor's spacing) into the
    # following segment.
    spans = list(zip(boundaries[:-1], boundaries[1:]))
    merged = [[s, e] for s, e in spans]
    i = 0
    while i < len(merged):
        s, e = merged[i]
        if (e - s) < 3:
            if i + 1 < len(merged):
                merged[i + 1][0] = s
                merged.pop(i)
                continue
            if i > 0:
                merged[i - 1][1] = e
                merged.pop(i)
                continue
        i += 1

    segments = []
    for s, e in merged:
        segments.append({
            "start": int(s),
            "end": int(e - 1),
            "num_bands": int(e - s),
            "min_nm": float(wl[s]),
            "max_nm": float(wl[e - 1]),
            "mean_spacing_nm": float(np.mean(np.diff(wl[s:e]))) if e - s > 1 else None,
        })
    return segments


def verify_fx10_fx17_layout(wavelengths_nm, expected=EXPECTED_FX10_FX17_LAYOUT, tol_nm=0.5):
    """
    Verify the combined FX10→FX17 ordering and 296-band configuration.
    Returns (ok: bool, messages: list[str]).
    """
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    messages = []
    ok = True

    if wl.size != expected["total_bands"]:
        ok = False
        messages.append(
            f"Expected {expected['total_bands']} combined bands, header has {wl.size}."
        )
        return ok, messages

    n_fx10 = expected["fx10_bands"]
    fx10 = wl[:n_fx10]
    fx17 = wl[n_fx10:]

    lo10, hi10 = expected["fx10_range_nm"]
    lo17, hi17 = expected["fx17_range_nm"]
    if abs(fx10[0] - lo10) > tol_nm or abs(fx10[-1] - hi10) > tol_nm:
        ok = False
        messages.append(
            f"FX10 segment range {fx10[0]:.3f}–{fx10[-1]:.3f} nm does not match "
            f"expected {lo10}–{hi10} nm."
        )
    if abs(fx17[0] - lo17) > tol_nm or abs(fx17[-1] - hi17) > tol_nm:
        ok = False
        messages.append(
            f"FX17 segment range {fx17[0]:.3f}–{fx17[-1]:.3f} nm does not match "
            f"expected {lo17}–{hi17} nm."
        )
    if ok:
        messages.append(
            f"Verified FX10 ({n_fx10} bands, {fx10[0]:.3f}–{fx10[-1]:.3f} nm) followed by "
            f"FX17 ({expected['fx17_bands']} bands, {fx17[0]:.3f}–{fx17[-1]:.3f} nm)."
        )
    return ok, messages


# ---------------------------------------------------------------------------
# Water-band exclusion
# ---------------------------------------------------------------------------

def compute_water_band_exclusion(wavelengths_nm, range_nm=DEFAULT_WATER_BAND_RANGE_NM):
    """
    Compute the retained/excluded band split for a water-absorption interval.

    Bands whose centre wavelength w satisfies range_nm[0] <= w <= range_nm[1]
    are excluded. The remaining bands keep their original order; nothing is
    interpolated or resampled.

    Returns a dict with:
        retained_indices (list[int], 0-based), excluded_indices_0based,
        excluded_indices_1based, keep_mask (list[bool]),
        retained_wavelengths_nm, excluded_wavelengths_nm, range_nm
    """
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    lo, hi = float(range_nm[0]), float(range_nm[1])
    if lo > hi:
        raise ValueError(f"Invalid water-band range: {lo} > {hi}")

    exclude_mask = (wl >= lo) & (wl <= hi)
    keep_mask = ~exclude_mask
    retained = np.flatnonzero(keep_mask)
    excluded = np.flatnonzero(exclude_mask)

    return {
        "range_nm": [lo, hi],
        "num_bands_total": int(wl.size),
        "num_bands_retained": int(retained.size),
        "num_bands_excluded": int(excluded.size),
        "retained_indices": retained.tolist(),
        "excluded_indices_0based": excluded.tolist(),
        "excluded_indices_1based": (excluded + 1).tolist(),
        "keep_mask": keep_mask.tolist(),
        "retained_wavelengths_nm": wl[retained].tolist(),
        "excluded_wavelengths_nm": wl[excluded].tolist(),
    }


def _fx17_original_band_numbers(excluded_indices_0based,
                                expected=EXPECTED_FX10_FX17_LAYOUT):
    """Map combined-stack indices to original per-sensor band numbers (1-based)."""
    mapping = []
    n_fx10 = expected["fx10_bands"]
    for idx in excluded_indices_0based:
        if idx < n_fx10:
            mapping.append({
                "combined_index_0based": idx,
                "sensor": "FX10",
                "original_band_1based": expected["fx10_first_original_band"] + idx,
            })
        else:
            mapping.append({
                "combined_index_0based": idx,
                "sensor": "FX17",
                "original_band_1based": expected["fx17_first_original_band"] + (idx - n_fx10),
            })
    return mapping


def format_exclusion_report(exclusion, wavelengths_nm, qa=None, layout_messages=None):
    """Build a multi-line human-readable report of the band exclusion."""
    lines = []
    lo, hi = exclusion["range_nm"]
    lines.append("Water-absorption band exclusion report")
    lines.append(f"  Exclusion interval: {lo}–{hi} nm")
    lines.append(
        f"  Bands: total={exclusion['num_bands_total']}, "
        f"retained={exclusion['num_bands_retained']}, "
        f"excluded={exclusion['num_bands_excluded']}"
    )
    if layout_messages:
        for msg in layout_messages:
            lines.append(f"  Layout: {msg}")
    excluded0 = exclusion["excluded_indices_0based"]
    excluded1 = exclusion["excluded_indices_1based"]
    lines.append(f"  Excluded combined indices (0-based): {excluded0}")
    lines.append(f"  Excluded combined indices (1-based): {excluded1}")
    if exclusion["excluded_wavelengths_nm"]:
        lines.append(
            "  Excluded wavelengths (nm): "
            + ", ".join(f"{w:.2f}" for w in exclusion["excluded_wavelengths_nm"])
        )
    if len(np.asarray(wavelengths_nm)) == EXPECTED_FX10_FX17_LAYOUT["total_bands"]:
        sensor_map = _fx17_original_band_numbers(excluded0)
        by_sensor = {}
        for item in sensor_map:
            by_sensor.setdefault(item["sensor"], []).append(item["original_band_1based"])
        for sensor, bands in by_sensor.items():
            lines.append(f"  Excluded original {sensor} bands (1-based): {bands}")
    if qa:
        if qa["interpolated_band_indices"]:
            lines.append(
                f"  Bands flagged 'interpolated' in band names (preprocessing): "
                f"{qa['interpolated_band_indices']}"
            )
        if qa["bbl_bad_band_indices"]:
            lines.append(
                f"  Bands flagged bad in ENVI bbl (sensor calibration): "
                f"{qa['bbl_bad_band_indices']}"
            )
        for w in qa["warnings"]:
            lines.append(f"  QA warning: {w}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_band_selection_metadata(out_dir, exclusion, wavelengths_nm, info=None, qa=None,
                                 filename="water_band_exclusion.json"):
    """
    Save the exclusion mask, retained wavelength list and provenance to
    ``out_dir`` as JSON (plus an .npz with array data for programmatic reuse).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "description": "Water-absorption band-exclusion metadata",
        "water_band_range_nm": exclusion["range_nm"],
        "num_bands_total": exclusion["num_bands_total"],
        "num_bands_retained": exclusion["num_bands_retained"],
        "num_bands_excluded": exclusion["num_bands_excluded"],
        "retained_indices_0based": exclusion["retained_indices"],
        "excluded_indices_0based": exclusion["excluded_indices_0based"],
        "excluded_indices_1based": exclusion["excluded_indices_1based"],
        "keep_mask": exclusion["keep_mask"],
        "retained_wavelengths_nm": exclusion["retained_wavelengths_nm"],
        "excluded_wavelengths_nm": exclusion["excluded_wavelengths_nm"],
        "all_wavelengths_nm": np.asarray(wavelengths_nm, dtype=float).tolist(),
        "source_header": (info or {}).get("hdr_path"),
        "wavelength_units_raw": (info or {}).get("wavelength_units_raw"),
        "converted_from": (info or {}).get("converted_from"),
        "qa": qa,
    }

    json_path = out_dir / filename
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    npz_path = out_dir / (Path(filename).stem + ".npz")
    np.savez(
        npz_path,
        keep_mask=np.asarray(exclusion["keep_mask"], dtype=bool),
        retained_indices=np.asarray(exclusion["retained_indices"], dtype=int),
        excluded_indices=np.asarray(exclusion["excluded_indices_0based"], dtype=int),
        retained_wavelengths_nm=np.asarray(exclusion["retained_wavelengths_nm"], dtype=float),
        all_wavelengths_nm=np.asarray(wavelengths_nm, dtype=float),
        water_band_range_nm=np.asarray(exclusion["range_nm"], dtype=float),
    )
    return str(json_path)


# ---------------------------------------------------------------------------
# High-level convenience used by config_param.py
# ---------------------------------------------------------------------------

def resolve_water_band_selection(hdr_source, range_nm=DEFAULT_WATER_BAND_RANGE_NM,
                                 verbose=True):
    """
    One-call helper: parse header, run QA, compute exclusion, return everything.

    Returns dict with keys: wavelengths_nm, info, qa, exclusion, layout_ok,
    layout_messages, report (string).
    """
    wavelengths_nm, info = read_wavelengths_nm(hdr_source)
    qa = run_spectral_qa_checks(
        wavelengths_nm, band_names=info.get("band_names"), bbl_good=info.get("bbl_good")
    )
    layout_ok, layout_messages = verify_fx10_fx17_layout(wavelengths_nm)
    exclusion = compute_water_band_exclusion(wavelengths_nm, range_nm)
    report = format_exclusion_report(
        exclusion, wavelengths_nm, qa=qa, layout_messages=layout_messages
    )
    if verbose:
        print(report)
    return {
        "wavelengths_nm": wavelengths_nm,
        "info": info,
        "qa": qa,
        "exclusion": exclusion,
        "layout_ok": layout_ok,
        "layout_messages": layout_messages,
        "report": report,
    }


def _scan_tile_for_nonfinite(hdr_path, max_bands=None):
    """Open the ENVI data file next to the header and report non-finite values."""
    import rasterio

    hdr_path = Path(hdr_path)
    data_path = None
    for ext in (".dat", ".img", ""):
        candidate = hdr_path.with_suffix(ext) if ext else hdr_path.with_suffix("")
        if candidate.exists() and candidate.is_file():
            data_path = candidate
            break
    if data_path is None:
        raise FileNotFoundError(f"No ENVI data file found next to {hdr_path}")

    with rasterio.open(data_path) as src:
        n_bands = src.count if max_bands is None else min(src.count, max_bands)
        bad_bands = []
        for b in range(1, n_bands + 1):
            band = src.read(b)
            if np.issubdtype(band.dtype, np.floating) and not np.all(np.isfinite(band)):
                bad_bands.append(b - 1)
        return {"data_path": str(data_path), "bands_scanned": n_bands,
                "bands_with_nonfinite_values_0based": bad_bands}


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Report water-absorption band exclusion for an ENVI stack."
    )
    parser.add_argument("source", help="ENVI .hdr file, data file, or tile folder")
    parser.add_argument("--range-nm", nargs=2, type=float,
                        default=list(DEFAULT_WATER_BAND_RANGE_NM),
                        metavar=("LO", "HI"),
                        help="Water-absorption wavelength interval in nm")
    parser.add_argument("--save-dir", default=None,
                        help="Directory to save exclusion metadata JSON/NPZ")
    parser.add_argument("--scan-tile", action="store_true",
                        help="Also scan one tile for non-finite reflectance values")
    args = parser.parse_args()

    result = resolve_water_band_selection(args.source, tuple(args.range_nm), verbose=True)

    if args.scan_tile:
        scan = _scan_tile_for_nonfinite(result["info"]["hdr_path"])
        print(f"Non-finite scan of {scan['data_path']} "
              f"({scan['bands_scanned']} bands): "
              f"bands with non-finite values (0-based) = "
              f"{scan['bands_with_nonfinite_values_0based'] or 'none'}")

    if args.save_dir:
        path = save_band_selection_metadata(
            args.save_dir, result["exclusion"], result["wavelengths_nm"],
            info=result["info"], qa=result["qa"],
        )
        print(f"Saved band-selection metadata to {path}")

    print("\nBAND_INDICES env value for training with the reduced stack:")
    print(",".join(str(i) for i in result["exclusion"]["retained_indices"]))


if __name__ == "__main__":
    main()
