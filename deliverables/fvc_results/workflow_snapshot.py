"""Record the workflow source files and extract saved notebook figures for the viewer."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path

from io_compat import snapshot_bytes


SOURCE_DIRS = {
    "phase_1_image_processing", "phase_2_reference_data", "phase_3_models",
    "scripts", "utils", "configs", "docs", "jetsonOrinAGX",
}
SOURCE_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".toml", ".md", ".txt", ".ipynb"}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def notebook_image(notebook: Path, repo: Path, cell_number: int, destination: Path) -> dict:
    """Save the first PNG output of a notebook cell (1-based) under ``destination/assets``."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    index = cell_number - 1
    for output_index, output in enumerate(cells[index].get("outputs", [])):
        encoded = output.get("data", {}).get("image/png")
        if encoded is None:
            continue
        image = base64.b64decode(encoded if isinstance(encoded, str) else "".join(encoded))
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"{notebook}: cell {cell_number}: invalid saved PNG.")
        relative = Path("assets") / notebook.stem / f"cell_{index:03d}_output_{output_index:02d}.png"
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image)
        return {"kind": "image", "path": relative.as_posix(),
                "sha256": hashlib.sha256(image).hexdigest(),
                "source": notebook.relative_to(repo).as_posix(), "cell": cell_number}
    raise ValueError(f"{notebook}: cell {cell_number} has no saved PNG output.")


def snapshot(repo: Path, destination: Path | None = None) -> list[dict]:
    """Record the tracked workflow source files (path and checksums).

    The repository itself keeps no copy: the viewer reads these files from the
    repository root. With ``destination`` (e.g. when exporting the site), the
    snapshot is also written to ``destination / "workflow"``.
    """
    tracked = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "-z"], text=True
    ).split("\0")
    records = []
    for name in sorted(filter(None, tracked)):
        relative = Path(name)
        if relative.parts[0] not in SOURCE_DIRS and len(relative.parts) > 1:
            continue
        if relative.suffix not in SOURCE_SUFFIXES and relative.name not in {"Dockerfile", "LICENSE", "COPYING"}:
            continue
        source = repo / relative
        if not source.is_file():
            raise FileNotFoundError(f"Tracked workflow file is missing: {source}")
        data = snapshot_bytes(source.read_bytes(), relative)
        if destination is not None:
            target = destination / "workflow" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        records.append({"path": relative.as_posix(),
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "snapshot_sha256": hashlib.sha256(data).hexdigest(),
                        "notebook_outputs_stripped": relative.suffix == ".ipynb"})
    return records
