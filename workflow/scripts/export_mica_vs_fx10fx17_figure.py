#!/usr/bin/env python3
"""Export the Tile 65 MICA vs FX10-FX17 footprint comparison for the manuscript."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    "/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001/"
    "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/"
    "inference_tile65_stitched_patch304/tile65_stitched_patch152_mica304_comparison.png"
)
DEFAULT_OUTPUT = REPO_ROOT / "docs/inference_mica_vs_fx10fx17.png"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Copy the existing Tile 65 MICA vs FX10-FX17 comparison figure into docs/."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Existing comparison PNG to export.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Manuscript figure path to write.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output if it already exists.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.source.exists():
        raise FileNotFoundError(f"Source figure does not exist: {args.source}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists; pass --overwrite to replace it: {args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source, args.output)
    print(f"Exported: {args.output}")
    print(f"Source: {args.source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())