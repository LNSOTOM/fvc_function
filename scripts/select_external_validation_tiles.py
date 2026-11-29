#!/usr/bin/env python3
"""Stratified, prediction-blind selection of tiles for external validation.

Ranks candidate predictor tiles by a vegetation-density proxy (NDVI-like
ratio from two bands) computed from the PREDICTOR data only — never from
model predictions — then samples tiles from each quantile stratum so the
external validation set spans the site's density range.

Environment variables / defaults:
  TILE_DIR        directory of predictor tiles (.dat/.tif)
  N_TILES         number of tiles to select (default 8)
  N_STRATA        number of density strata (default 4)
  RED_BAND        1-based red band index (default 53 for FX10 stacks)
  NIR_BAND        1-based NIR band index (default 150 for FX10 stacks)
  SEED            random seed (default 42)

Prints the selected tile names and writes selected_external_tiles.txt
into TILE_DIR's parent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import rasterio


def _env(name, default):
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


def main() -> int:
    tile_dir = Path(_env("TILE_DIR", ""))
    if not tile_dir.is_dir():
        print(f"❌ TILE_DIR not found: {tile_dir}")
        return 1
    n_tiles = int(_env("N_TILES", "8"))
    n_strata = int(_env("N_STRATA", "4"))
    red_band = int(_env("RED_BAND", "53"))
    nir_band = int(_env("NIR_BAND", "150"))
    seed = int(_env("SEED", "42"))

    tiles = sorted(p for p in tile_dir.iterdir() if p.suffix.lower() in {".dat", ".tif", ".img"})
    if not tiles:
        print(f"❌ No predictor tiles in {tile_dir}")
        return 1

    scores = []
    for t in tiles:
        with rasterio.open(t) as src:
            r_idx = min(red_band, src.count)
            n_idx = min(nir_band, src.count)
            red = src.read(r_idx).astype(np.float64)
            nir = src.read(n_idx).astype(np.float64)
        valid = np.isfinite(red) & np.isfinite(nir) & ((np.abs(red) + np.abs(nir)) > 0)
        if valid.sum() < 100:
            continue
        ndvi = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-9)
        scores.append((t.name, float(np.nanmean(ndvi)), float(valid.mean())))

    scores.sort(key=lambda x: x[1])
    names = [s[0] for s in scores]
    strata = np.array_split(np.arange(len(names)), n_strata)
    rng = np.random.default_rng(seed)
    per_stratum = max(1, n_tiles // n_strata)

    selected = []
    for stratum in strata:
        take = min(per_stratum, len(stratum))
        selected.extend(names[i] for i in rng.choice(stratum, size=take, replace=False))
    selected = selected[:n_tiles]

    out_file = tile_dir.parent / "selected_external_tiles.txt"
    out_file.write_text("\n".join(sorted(selected)) + "\n")
    print(f"Scored {len(scores)} tiles; selected {len(selected)} across {n_strata} density strata (seed={seed}):")
    for name in sorted(selected):
        score = next(s for s in scores if s[0] == name)
        print(f"  {name}  mean_ndvi={score[1]:.3f}  valid_frac={score[2]:.2f}")
    print(f"Written to: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
