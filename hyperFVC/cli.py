"""Inspect FVC presets and prepare aligned imagery from a terminal."""

import argparse
import json
from pathlib import Path

from .configs import VARIANTS, load_variant


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    variant = commands.add_parser("variant", help="Print an M1–M5 preset as JSON")
    variant.add_argument("name", type=str.upper, choices=VARIANTS)

    grid = commands.add_parser("reference-grid", help="Save a shared tile grid as JSON")
    source = grid.add_mutually_exclusive_group(required=True)
    source.add_argument("--raster", help="Build a row-major grid on this raster")
    source.add_argument("--reference-tile", action="append", nargs=2, metavar=("ID", "RASTER"),
                        help="Import a recorded tile footprint; repeat for each tile")
    grid.add_argument("--tile-size", type=int, help="Tile width and height in source pixels for --raster")
    grid.add_argument("--start-id", type=int, default=1)
    grid.add_argument("--output", type=Path, required=True)

    clip = commands.add_parser("clip-orthomosaic", help="Clip a raster onto the shared grid")
    clip.add_argument("--input", required=True)
    clip.add_argument("--grid", required=True)
    clip.add_argument("--output-dir", required=True)
    clip.add_argument("--resolution", type=float, required=True, help="Output pixel size in the grid CRS units")
    clip.add_argument("--tile-ids", nargs="+")
    clip.add_argument("--bands", type=int, nargs="+", help="One-based source bands; default: all")
    clip.add_argument("--prefix", default="tile")
    clip.add_argument("--resampling", choices=("nearest", "bilinear", "cubic"), default="nearest")

    plot = commands.add_parser("plot-grid", help="Draw the grid over three imagery bands")
    plot.add_argument("--input", required=True)
    plot.add_argument("--grid", required=True)
    plot.add_argument("--output", required=True)
    plot.add_argument("--bands", type=int, nargs=3, required=True, metavar=("R", "G", "B"))
    plot.add_argument("--tile-ids", nargs="+")

    args = parser.parse_args(argv)
    if args.command == "variant":
        print(json.dumps(load_variant(args.name), indent=2))
        return

    try:
        from .imagery import build_reference_grid, clip_orthomosaic, plot_reference_grid, reference_grid_from_tiles
    except ModuleNotFoundError as exc:
        if exc.name in {"rasterio", "numpy"}:
            parser.error("Install imagery support with pip install 'hyperFVC[imagery]'")
        raise

    try:
        if args.command == "reference-grid":
            if args.raster:
                if args.tile_size is None:
                    grid.error("--raster requires --tile-size")
                manifest = build_reference_grid(args.raster, args.tile_size, start_id=args.start_id)
            else:
                if args.tile_size is not None:
                    grid.error("--tile-size applies only to --raster")
                tiles = dict(args.reference_tile)
                if len(tiles) != len(args.reference_tile):
                    grid.error("Reference tile IDs must be unique")
                manifest = reference_grid_from_tiles(tiles)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as output:
                json.dump(manifest, output, indent=2)
                output.write("\n")
            print(args.output)
        elif args.command == "clip-orthomosaic":
            for path in clip_orthomosaic(
                args.input, args.grid, args.output_dir, resolution=args.resolution,
                tile_ids=args.tile_ids, bands=args.bands, prefix=args.prefix, resampling=args.resampling,
            ):
                print(path)
        else:
            print(plot_reference_grid(args.input, args.grid, args.output, bands=args.bands, tile_ids=args.tile_ids))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except ModuleNotFoundError as exc:
        if exc.name == "matplotlib":
            plot.error("Install plotting support with pip install 'hyperFVC[imagery]'")
        raise


if __name__ == "__main__":
    main()
