#!/usr/bin/env python3
"""Update ENVI .hdr `default bands` based on wavelength coverage.

Why
- QGIS/ENVI auto-rendering uses `default bands` to pick 3 channels for display.
- For hyperspectral tiles, the first 3 bands are rarely meaningful.
- FX17 (~951–1700nm) has no visible RGB; this script sets a sensible false-color triplet.

What it does
- Reads each `.hdr` in a folder.
- Parses `wavelength` and optional `wavelength units`.
- Chooses 3 band indices (1-based) based on spectral coverage:
  - Visible present: targets ~650/550/450nm (true-color-ish)
  - NIR/SWIR-only: targets ~1600/1300/1000nm (false-color)
  - Mixed: targets ~800/650/550nm
- Writes/updates `default bands = {r, g, b}` in-place.

This only edits headers; it does not touch `.dat` raster values.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path


def _extract_block(text: str, key_lower: str) -> str | None:
    pattern = re.compile(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.*)$")
    m = pattern.search(text)
    if not m:
        return None

    start = m.start()
    first_val = m.group(1)
    if "{" in first_val and "}" not in first_val:
        brace_open = text.find("{", m.start(1), m.end(0))
        if brace_open == -1:
            brace_open = text.find("{", m.end(0))
        if brace_open == -1:
            end_line = text.find("\n", m.end(0))
            return text[start:] if end_line == -1 else text[start : end_line + 1]
        brace_close = text.find("}", brace_open)
        if brace_close == -1:
            return text[start:]
        end_line = text.find("\n", brace_close)
        return text[start:] if end_line == -1 else text[start : end_line + 1]

    end_line = text.find("\n", m.end(0))
    return text[start:] if end_line == -1 else text[start : end_line + 1]


def _parse_braced_list(block: str | None) -> list[str] | None:
    if not block:
        return None
    m = re.search(r"\{(.*)\}", block, flags=re.S)
    if not m:
        return None
    inner = m.group(1)
    tokens = [t.strip() for t in inner.replace("\n", " ").split(",")]
    return [t for t in tokens if t]


def _as_floats(tokens: list[str]) -> list[float]:
    out: list[float] = []
    for t in tokens:
        try:
            out.append(float(t))
        except Exception:
            out.append(float("nan"))
    return out


def _units_scale(units_block: str | None) -> float:
    if not units_block:
        return 1.0
    s = units_block.split("=", 1)[-1].strip().strip("{}\"'").strip().lower()
    if "mic" in s or "um" in s or "\u00b5m" in s:
        return 1000.0
    return 1.0


def _choose_default_bands(wavelengths_nm: list[float]) -> list[int] | None:
    finite = [(i, w) for i, w in enumerate(wavelengths_nm, start=1) if math.isfinite(w)]
    if len(finite) < 3:
        return None

    wl_min = min(w for _, w in finite)
    wl_max = max(w for _, w in finite)

    if wl_min <= 700.0 and wl_max >= 450.0:
        preferred = (650.0, 550.0, 450.0)
    elif wl_min >= 900.0:
        preferred = (1600.0, 1300.0, 1000.0)
    else:
        preferred = (800.0, 650.0, 550.0)

    chosen: list[int] = []
    used: set[int] = set()
    for target in preferred:
        best_i: int | None = None
        best_diff: float | None = None
        for i, w in finite:
            if i in used:
                continue
            diff = abs(w - target)
            if best_diff is None or diff < best_diff:
                best_i = i
                best_diff = diff
        if best_i is not None:
            used.add(best_i)
            chosen.append(best_i)

    return chosen if len(chosen) == 3 else None


def _set_scalar(text: str, key_lower: str, value: str) -> str:
    pattern = re.compile(rf"(?im)^(\s*{re.escape(key_lower)}\s*=\s*).*$")
    if pattern.search(text):
        return pattern.sub(lambda m: f"{m.group(1)}{value}", text, count=1)
    return text.rstrip() + f"\n{key_lower} = {value}\n"


def _parse_int_csv(s: str) -> list[int]:
    values: list[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def _parse_int_list_block(text: str, key_lower: str) -> list[int] | None:
    block = _extract_block(text, key_lower)
    toks = _parse_braced_list(block)
    if not toks:
        return None
    out: list[int] = []
    for t in toks:
        try:
            out.append(int(round(float(t))))
        except Exception:
            continue
    return out or None


def _remap_source_bands_to_subset_positions(text: str, source_band_numbers: list[int]) -> list[int] | None:
    """Map original/source band numbers -> subset band positions (1-based).

    Requires `source bands = { ... }` in the header (written by our subsetting pipeline).
    """
    source_bands = _parse_int_list_block(text, "source bands")
    if not source_bands:
        return None
    pos_by_source = {int(src): i for i, src in enumerate(source_bands, start=1)}
    remapped: list[int] = []
    for src in source_band_numbers:
        if int(src) in pos_by_source:
            remapped.append(pos_by_source[int(src)])
    return remapped or None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Update ENVI .hdr default bands based on wavelength coverage.")
    p.add_argument("--dir", required=True, help="Folder containing ENVI .hdr files")
    p.add_argument(
        "--set-default-bands",
        default=None,
        help=(
            "Override: comma-separated band indices to use as defaults (e.g. '96,90,50'). "
            "By default these are interpreted as subset band positions unless --as-source-bands is set."
        ),
    )
    p.add_argument(
        "--as-source-bands",
        action="store_true",
        help=(
            "Interpret --set-default-bands as *source/original* band numbers and remap via the header's "
            "`source bands` list to valid subset positions. Also writes `default source bands`."
        ),
    )
    p.add_argument("--dry-run", action="store_true", help="Print changes but do not write")
    args = p.parse_args(argv)

    folder = Path(args.dir)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    hdr_files = sorted(folder.glob("*.hdr"))
    if not hdr_files:
        raise SystemExit(f"No .hdr files found in: {folder}")

    changed = 0
    for hdr in hdr_files:
        text = hdr.read_text(encoding="utf-8", errors="ignore")
        defaults: list[int] | None = None
        new_text = text

        if args.set_default_bands:
            requested = _parse_int_csv(args.set_default_bands)
            if args.as_source_bands:
                remapped = _remap_source_bands_to_subset_positions(text, requested)
                if remapped and len(remapped) >= 3:
                    defaults = remapped[:3]
                    new_text = _set_scalar(
                        new_text,
                        "default source bands",
                        "{" + ", ".join(str(i) for i in requested[:3]) + "}",
                    )
                else:
                    # Can't remap; skip to avoid writing invalid indices.
                    continue
            else:
                if len(requested) >= 3:
                    defaults = requested[:3]
                else:
                    continue
        else:
            wl_block = _extract_block(text, "wavelength")
            wl_tokens = _parse_braced_list(wl_block)
            if not wl_tokens:
                continue
            scale = _units_scale(_extract_block(text, "wavelength units"))
            wl_nm = [v * scale for v in _as_floats(wl_tokens)]

            defaults = _choose_default_bands(wl_nm)
            if not defaults:
                continue

        new_text = _set_scalar(new_text, "default bands", "{" + ", ".join(str(i) for i in defaults) + "}")
        if new_text != text:
            changed += 1
            if args.dry_run:
                msg = f"Would update {hdr.name}: default bands = {defaults}"
                if args.set_default_bands and args.as_source_bands:
                    msg += f" (from source bands {args.set_default_bands})"
                print(msg)
            else:
                hdr.write_text(new_text, encoding="utf-8")

    print(f"Updated {changed} header(s) in {folder}")


if __name__ == "__main__":
    main()
