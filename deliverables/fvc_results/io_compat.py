"""Filesystem reads that also work when this app runs under Pyodide (WASM).

Locally (`marimo run app.py`), reads hit disk directly. Exported with
`marimo export html-wasm` and deployed as static files (e.g. GitHub Pages),
the same relative path is fetched over HTTP from wherever this app's own
files are served from, so callers don't need an if/else per read site.
"""

from __future__ import annotations

import sys
from pathlib import Path

IS_PYODIDE = sys.platform == "emscripten"


def _remote_url(root: Path, path: Path) -> str:
    import marimo as mo

    notebook_location = mo.notebook_location()
    if notebook_location is None:
        raise RuntimeError("Could not determine the notebook URL.")
    return str(notebook_location / path.relative_to(root).as_posix())


async def read_bytes(root: Path, path: Path) -> bytes:
    if not IS_PYODIDE:
        return path.read_bytes()
    import pyodide.http

    url = _remote_url(root, path)
    response = await pyodide.http.pyfetch(url)
    if not response.ok:
        raise FileNotFoundError(f"{url} (HTTP {response.status})")
    return await response.bytes()


def source_root(root: Path) -> Path:
    """Where the workflow source files are read from.

    An exported site serves a ``workflow/`` copy next to the viewer (always so in
    the browser). In the repository there is no copy: the files are read from the
    repository root, two levels above ``deliverables/fvc_results``.
    """
    copy = root / "workflow"
    if IS_PYODIDE or copy.is_dir():
        return copy
    return root.parents[1]


def snapshot_bytes(data: bytes, relative: Path) -> bytes:
    """A workflow file as it appears in an exported snapshot: notebooks without
    outputs, README links rewritten for the viewer folder, everything else as is."""
    import json

    if relative.suffix == ".ipynb":
        value = json.loads(data.decode("utf-8"))
        for cell in value["cells"]:
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if relative == Path("README.md"):
        return data.decode("utf-8").replace(
            "(deliverables/fvc_results/README.md)", "(../README.md)"
        ).encode("utf-8")
    return data


async def read_source(root: Path, relative: str) -> bytes:
    """A workflow source file in snapshot form, from the site copy or the repository."""
    base = source_root(root)
    data = await read_bytes(root, base / relative)
    return data if base == root / "workflow" else snapshot_bytes(data, Path(relative))


async def read_text(root: Path, path: Path, encoding: str = "utf-8") -> str:
    return (await read_bytes(root, path)).decode(encoding)


async def is_file(root: Path, path: Path) -> bool:
    if not IS_PYODIDE:
        return path.is_file()
    import pyodide.http

    response = await pyodide.http.pyfetch(_remote_url(root, path))
    return response.ok
