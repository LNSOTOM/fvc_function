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


async def read_text(root: Path, path: Path, encoding: str = "utf-8") -> str:
    return (await read_bytes(root, path)).decode(encoding)


async def is_file(root: Path, path: Path) -> bool:
    if not IS_PYODIDE:
        return path.is_file()
    import pyodide.http

    response = await pyodide.http.pyfetch(_remote_url(root, path))
    return response.ok
