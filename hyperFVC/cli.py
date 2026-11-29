"""Inspect FVC ablation presets from a terminal."""

import argparse
import json

from .configs import VARIANTS, load_variant


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    variant = commands.add_parser("variant", help="Print an M1–M5 preset as JSON")
    variant.add_argument("name", type=str.upper, choices=VARIANTS)
    args = parser.parse_args(argv)
    print(json.dumps(load_variant(args.name), indent=2))


if __name__ == "__main__":
    main()
