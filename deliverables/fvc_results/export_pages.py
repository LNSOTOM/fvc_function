"""Build the interactive GitHub Pages artifact for the hyperFVC viewer."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from workflow_snapshot import snapshot


OUTPUT_MAX_BYTES = "40000000"


def copy_runtime_files(root: Path, output: Path) -> None:
    (output / "paper").mkdir()
    shutil.copy2(root / "paper/manifest.json", output / "paper/manifest.json")
    shutil.copy2(
        root / "paper/elsarticle-template-harv.tex",
        output / "paper/elsarticle-template-harv.tex",
    )
    shutil.copytree(root / "paper/figures", output / "paper/figures")

    (output / "data").mkdir()
    shutil.copy2(root / "data/reuse.json", output / "data/reuse.json")
    snapshot(root.parents[1], output)          # workflow source, copied at build time only

    reuse = json.loads((root / "data/reuse.json").read_text(encoding="utf-8"))
    for example in reuse["examples"].values():
        relative_path = Path(example["path"])
        destination = output / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative_path, destination)


def build(output: Path) -> None:
    root = Path(__file__).resolve().parent
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    env = os.environ.copy()
    env["MARIMO_OUTPUT_MAX_BYTES"] = OUTPUT_MAX_BYTES
    subprocess.run(
        [
            sys.executable,
            "-m",
            "marimo",
            "export",
            "html-wasm",
            "app.py",
            "-o",
            str(output),
            "--mode",
            "run",
            "--no-show-code",
            "--force",
        ],
        cwd=root,
        env=env,
        check=True,
    )

    index_path = output / "index.html"
    index = index_path.read_text(encoding="utf-8")
    index_path.write_text(
        index.replace("../public/wheels/", "./public/wheels/"),
        encoding="utf-8",
    )
    copy_runtime_files(root, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
