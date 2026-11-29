"""Capture the manuscript and referenced figures for the standalone viewer."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from paper import FIGURES, TABLES, digest, paper_table
from paper_sections import REVIEWED_TEX_SHA256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.manuscript_dir.resolve()
    destination = Path(__file__).resolve().parent / "paper"
    tex_file = source / "elsarticle-template-harv.tex"
    pdf_file = source / "elsarticle-template-harv.pdf"
    tex = tex_file.read_text(encoding="utf-8")
    if digest(tex_file) != REVIEWED_TEX_SHA256:
        raise ValueError("Manuscript has changed; review paper_sections.py and update its reviewed hash first.")
    for key in TABLES:
        paper_table(tex, key)
    figures = {}
    for key, (name, label) in FIGURES.items():
        if rf"\includegraphics" not in tex or f"{{{name}}}" not in tex or rf"\label{{{label}}}" not in tex:
            raise ValueError(f"Figure {name} or label {label} is absent from the manuscript.")
        original = source / name
        target = destination / "figures" / Path(name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        figures[key] = {"source": name, "label": label,
                        "path": target.relative_to(destination).as_posix(), "sha256": digest(target)}
    for original in (tex_file, pdf_file):
        shutil.copyfile(original, destination / original.name)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tex_sha256": digest(destination / tex_file.name),
        "pdf_sha256": digest(destination / pdf_file.name),
        "tex_modified_utc": datetime.fromtimestamp(tex_file.stat().st_mtime, timezone.utc).isoformat(),
        "pdf_modified_utc": datetime.fromtimestamp(pdf_file.stat().st_mtime, timezone.utc).isoformat(),
        "figures": figures,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Captured manuscript, PDF and {len(figures)} figures; verified {len(TABLES)} tables.")


if __name__ == "__main__":
    main()
