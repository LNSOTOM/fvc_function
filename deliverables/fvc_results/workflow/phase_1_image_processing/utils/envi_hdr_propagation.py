"""Shared helper: propagate key ENVI header lines from a source .hdr to tile .hdr files.

GDAL's ENVI driver forwards band names automatically but drops dataset-level
lines such as ``reflectance scale factor`` and ``wavelength``. This appends
them to generated tile headers so spectral metadata survives tiling.
"""

from __future__ import annotations

import re
from pathlib import Path

_PROPAGATED_KEYS = ("reflectance scale factor", "wavelength units", "wavelength", "data ignore value")


def source_hdr_for(raster_path: Path) -> Path | None:
    for candidate in (raster_path.with_suffix(".hdr"), Path(str(raster_path) + ".hdr")):
        if candidate.exists():
            return candidate
    return None


def extract_propagated_lines(src_hdr: Path) -> list[str]:
    text = src_hdr.read_text()
    lines = []
    for key in _PROPAGATED_KEYS:
        # match "key = value" or multi-line "key = { ... }" blocks
        match = re.search(rf"^{re.escape(key)}\s*=\s*(\{{.*?\}}|[^\n]*)$", text, re.M | re.S)
        if match:
            lines.append(match.group(0).strip())
    return lines


def append_missing_hdr_lines(tile_hdr: Path, lines: list[str]) -> None:
    if not lines or not tile_hdr.exists():
        return
    text = tile_hdr.read_text()
    additions = [line for line in lines if line.split("=")[0].strip() not in text]
    if additions:
        tile_hdr.write_text(text.rstrip("\n") + "\n" + "\n".join(additions) + "\n")
