"""Load the package's M1–M5 ablation presets."""

import json
from importlib.resources import files


VARIANTS = ("M1", "M2", "M3", "M4", "M5")


def load_variant(name: str) -> dict:
    """Return the model flags and optional BE/NPV/PV loss weights."""
    name = name.upper()
    if name not in VARIANTS:
        raise ValueError(f"Expected an M1–M5 preset, got {name!r}")
    return json.loads(files(__package__).joinpath("m1_to_m5", f"{name}.json").read_text())
