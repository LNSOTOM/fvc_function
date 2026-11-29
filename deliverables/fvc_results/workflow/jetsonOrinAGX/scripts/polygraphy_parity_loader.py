from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def load_data():
    project_root = Path(os.environ.get("POLY_PROJECT_ROOT", Path.cwd())).resolve()
    sensor = os.environ.get("POLY_SENSOR", "MICA")
    sample = os.environ.get("POLY_SAMPLE")
    refs_dir = project_root / "jetsonOrinAGX" / "parity_references" / sensor

    if sample is None:
        manifest = json.loads((refs_dir / "manifest.json").read_text())
        sample = next(
            item["name"]
            for item in manifest["items"]
            if (refs_dir / f"{item['name']}_input.npy").exists()
        )

    x = np.load(refs_dir / f"{sample}_input.npy").astype(np.float32)
    yield {"input": x}