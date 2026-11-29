#!/usr/bin/env python3
"""Crop FX17 mosaic into fixed-size raw ENVI tiles, then subset (stack) bands.

Python equivalent of the provided bash snippet:
- SITE_ROOT
- FX17_MOSAIC
- GRID
- FX17_RAW / FX17_SUB
- mkdir -p
- CLIP_MODE=fixed256 python ... --fixed-size 307 --fx17-band-min 3 --fx17-band-max 96

Notes:
- This script is intentionally minimal and keeps the paths and options explicit.
- `subprocess.run(..., check=True)` is the equivalent of `set -e`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="run_fx17_crop_raw_then_subset_307px.py",
        description=(
            "Crop FX17 mosaic into fixed-size raw ENVI tiles, then subset (stack) bands. "
            "Defaults match the original bash snippet."
        ),
    )
    parser.add_argument(
        "--site-root",
        default="/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001",
        help="Base folder containing hypspec mosaic + inputs/outputs tree.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command that would run, but do not execute it.",
    )
    args = parser.parse_args(argv)

    site_root = Path(args.site_root)

    fx17_mosaic = site_root / "hypspec" / "FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat"
    grid = (
        site_root
        / "inputs"
        / "masks"
        / "tiles_3072"
        / "pv_class"
        / "annotations"
        / "gridding"
        / "grid_annotation_hyspecFX10_3072.shp"
    )

    fx17_raw = site_root / "inputs" / "predictors" / "tiles_3072" / "hyspec" / "FX17_raw_envi_307px"
    fx17_sub = site_root / "inputs" / "predictors" / "tiles_3072" / "hyspec" / "FX17_3_96_envi_307px"

    fx17_raw.mkdir(parents=True, exist_ok=True)
    fx17_sub.mkdir(parents=True, exist_ok=True)

    script = Path("phase_1_image_processing/utils/run_hyspec_mosaic_to_256_then_subset.py")

    cmd = [
        sys.executable,
        str(script),
        "--sensor",
        "fx17",
        "--mosaic",
        str(fx17_mosaic),
        "--grid",
        str(grid),
        "--out-raw",
        str(fx17_raw),
        "--out-subset",
        str(fx17_sub),
        "--fixed-size",
        "307",
        "--fx17-band-min",
        "3",
        "--fx17-band-max",
        "96",
    ]

    env = os.environ.copy()
    env["CLIP_MODE"] = "fixed256"

    print("Command:")
    print(" ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
