"""Generate a standalone source-and-results package without executing notebooks."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from results import table_rows


NOTEBOOK_ROOT = Path("phase_3_models/unet_site_models/notebooks")
TOPICS = {
    "Models": ("sensor_metrics",),
    "Spatial scale & patches": ("resolution_control", "tile54"),
    "Augmentation": ("augmentation",),
    "Spectral analysis": (
        "spectra", "spectral", "pca", "longwave", "functional_proxy", "pixel_explainer",
    ),
    "Workflow": ("pipeline_mask",),
}
SOURCE_DIRS = {
    "phase_1_image_processing", "phase_2_reference_data", "phase_3_models",
    "scripts", "utils", "configs", "docs", "future_work", "jetsonOrinAGX",
}
SOURCE_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".toml", ".md", ".txt", ".ipynb"}


def joined(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "".join(value)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tags(name: str, heading: str) -> list[str]:
    text = (name + " " + heading).lower()
    result = [topic for topic, words in TOPICS.items() if any(w in text for w in words)]
    if any(w in text for w in ("site2", "site13", "external", "zero-shot", "zero_shot")):
        result.append("External validation")
    return result or ["Workflow"]


def extract_notebook(path: Path, repo: Path, destination: Path) -> dict:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    heading = path.stem
    title = path.stem
    title_found = False
    for index, cell in enumerate(notebook["cells"]):
        source = joined(cell.get("source", []))
        if cell["cell_type"] == "markdown":
            headings = [line.lstrip("# ").strip() for line in source.splitlines() if line.startswith("#")]
            if headings:
                heading = headings[0]
                if not title_found:
                    title = heading
                    title_found = True
            continue
        artifacts = []
        for output_index, output in enumerate(cell.get("outputs", [])):
            data = output.get("data", {})
            prefix = f"{path.stem}/cell_{index:03d}_output_{output_index:02d}"
            if "image/png" in data:
                image = base64.b64decode(joined(data["image/png"]), validate=False)
                if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError(f"{path}: cell {index}: invalid saved PNG.")
                relative = Path("assets") / (prefix + ".png")
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(image)
                artifacts.append({"kind": "image", "path": relative.as_posix(),
                                  "sha256": hashlib.sha256(image).hexdigest()})
            elif "text/html" in data and "<table" in joined(data["text/html"]).lower():
                artifacts.append({"kind": "table", "rows": table_rows(joined(data["text/html"]))})
            elif output.get("output_type") == "error":
                artifacts.append({"kind": "error", "text":
                                  f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"})
            elif "text/plain" in data:
                text = joined(data["text/plain"])
                if not text.startswith("<Figure"):
                    artifacts.append({"kind": "text", "text": text})
            # Execution logs are deliberately not included in the visual deliverable.
        if artifacts:
            cells.append({
                "cell": index + 1, "heading": heading,
                "execution_count": cell.get("execution_count"),
                "topics": tags(path.stem, heading), "artifacts": artifacts,
            })
    return {"source": path.relative_to(repo).as_posix(), "name": path.name,
            "title": title, "topics": tags(path.stem, title), "cells": cells}


def snapshot(repo: Path, destination: Path) -> list[dict]:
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
        target = destination / "workflow" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative.suffix == ".ipynb":
            value = json.loads(source.read_text(encoding="utf-8"))
            for cell in value["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"] = []
                    cell["execution_count"] = None
            write_json(target, value)
        else:
            shutil.copyfile(source, target)
            if relative == Path("README.md"):
                target.write_text(
                    target.read_text(encoding="utf-8").replace(
                        "(deliverables/fvc_results/README.md)", "(../README.md)"
                    ),
                    encoding="utf-8",
                )
        records.append({"path": relative.as_posix(),
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "snapshot_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "notebook_outputs_stripped": relative.suffix == ".ipynb"})
    return records


def windows_dataset(root: str, powershell: str) -> dict:
    literal = "'" + root.replace("'", "''") + "'"
    command = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = ROOT_LITERAL
$medium = Join-Path $root 'outputs_ecosystems\medium'
if (!(Test-Path -LiteralPath $medium)) { throw "Missing data results: $medium" }
$runs = @()
foreach ($directory in (Get-ChildItem -LiteralPath $medium -Directory)) {
    if ($directory.Name -eq 'before') {
        $runs += @(Get-ChildItem -LiteralPath $directory.FullName -Directory)
    } else { $runs += $directory }
}
$metrics = @()
$files = @($runs | ForEach-Object {
    Get-ChildItem -LiteralPath $_.FullName -File -Filter 'block_*_best_val_metrics.json'
})
[Console]::Error.WriteLine("Reading $($files.Count) metric headers from $($runs.Count) runs.")
$hasher = [System.Security.Cryptography.SHA256]::Create()
foreach ($file in $files) {
    $reader = [System.IO.StreamReader]::new($file.FullName)
    try {
        $buffer = [char[]]::new(65536)
        $count = $reader.ReadBlock($buffer, 0, $buffer.Length)
        $prefix = [string]::new($buffer, 0, $count)
        $marker = [regex]::Match($prefix, '"all_preds"\s*:')
        if ($marker.Success) {
            $prefix = $prefix.Substring(0, $marker.Index).TrimEnd().TrimEnd(',') + '}'
        } elseif ($reader.Peek() -ne -1) {
            throw "Metric header exceeds 64 KiB or uses an unsupported field order: $($file.FullName)"
        }
        $j = $prefix | ConvertFrom-Json
    } finally { $reader.Dispose() }
    $rel = $file.FullName.Substring($medium.Length + 1).Replace('\', '/')
    $archive = if ($rel.StartsWith('before/')) { 'historical (before)' } else { 'current' }
    $metrics += @{
        source = $rel; run = $file.Directory.Name; archive = $archive
        values = ($j | Select-Object accuracy,precision,recall,f1,iou,miou,unique_classes,confusion_matrix)
        source_bytes = $file.Length
        header_sha256 = [BitConverter]::ToString(
            $hasher.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($prefix))
        ).Replace('-', '').ToLower()
    }
}
$tables = @()
$skipped = @()
$csvDirectories = @($medium)
$level = @($runs | ForEach-Object { $_.FullName })
for ($depth = 0; $depth -lt 3; $depth++) {
    $csvDirectories += $level
    $next = @()
    if ($depth -lt 2) {
        foreach ($directory in $level) {
            $next += @(Get-ChildItem -LiteralPath $directory -Directory |
                Where-Object { $_.Name -notmatch '^(aug|images|masks|tensorboard|checkpoints|__pycache__)$' } |
                Select-Object -ExpandProperty FullName)
        }
    }
    $level = $next
}
$csvs = @($csvDirectories | ForEach-Object {
    Get-ChildItem -LiteralPath $_ -File -Filter '*.csv'
})
[Console]::Error.WriteLine("Reading selected summaries from $($csvs.Count) CSV files.")
foreach ($file in $csvs) {
    $rel = $file.FullName.Substring($medium.Length + 1).Replace('\', '/')
    if ($file.Length -gt 2MB -or $file.Name -notmatch 'metrics|summary|comparison|delta|separability|band_selection') {
        $skipped += $rel
        continue
    }
    $tables += @{
        source = $rel; csv = [System.IO.File]::ReadAllText($file.FullName)
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLower()
    }
}
$layout = @()
foreach ($part in @('predictors', 'masks')) {
    $base = Join-Path $root $part
    if (!(Test-Path -LiteralPath $base)) { throw "Missing data directory: $base" }
    $layout += @(Get-ChildItem -LiteralPath $base -Directory -Recurse -Depth 2 |
        ForEach-Object { $_.FullName.Substring($root.Length + 1).Replace('\', '/') })
}
$hasher.Dispose()
[Console]::Error.WriteLine("Collected $($metrics.Count) metrics and $($tables.Count) tables.")
@{root=$root; metrics=@($metrics); tables=@($tables); skipped=@($skipped); layout=@($layout);
  directories=@(Get-ChildItem -LiteralPath $root -Directory | ForEach-Object { $_.Name.ToString() })
} | ConvertTo-Json -Depth 15 -Compress
""".replace("ROOT_LITERAL", literal)
    completed = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True,
    )
    dataset = json.loads(completed.stdout.lstrip("\ufeff"))
    for metric in dataset["metrics"]:
        values = metric["values"]
        for key in ("accuracy", "miou"):
            if (
                not isinstance(values[key], (float, int))
                or not math.isfinite(values[key])
                or not 0 <= values[key] <= 1
            ):
                raise ValueError(f"{metric['source']}: invalid {key}")
        for key in ("iou", "f1"):
            if len(values[key]) != 3 or any(
                not isinstance(v, (float, int)) or not math.isfinite(v) or not 0 <= v <= 1
                for v in values[key]
            ):
                raise ValueError(f"{metric['source']}: expected three finite BE/NPV/PV {key} values")
        # The project class-index order is 0=BE, 1=NPV, 2=PV.
        if values.get("unique_classes") not in (None, [0, 1, 2]):
            raise ValueError(f"{metric['source']}: unexpected class order")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--windows-data-root", required=True)
    parser.add_argument("--powershell", default=(
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    ))
    args = parser.parse_args()
    repo = args.repo.resolve()
    destination = Path(__file__).resolve().parent
    dataset = windows_dataset(args.windows_data_root, args.powershell)
    print("Extracting saved notebook outputs.", flush=True)
    notebooks = [
        extract_notebook(path, repo, destination)
        for path in sorted((repo / NOTEBOOK_ROOT).glob("*.ipynb"))
    ]
    if not notebooks or not dataset["metrics"]:
        raise ValueError("Expected both notebooks and dataset metrics; refusing an empty bundle.")
    print("Copying tracked workflow source.", flush=True)
    sources = snapshot(repo, destination)
    bundle = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_dirty": bool(subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()),
        "notebooks": notebooks, "dataset": dataset, "workflow_files": sources,
        "limits": [
            "Notebook figures/tables are saved historical outputs, not recomputed results.",
            "Truncated notebook tables remain truncated; use original CSV tables where available.",
            "Best-validation metrics are fold-level values, not independent test performance.",
            "Do not pool historical/current, validation/test, zero-shot/fine-tuned, or unequal grids.",
            "Raw imagery, labels, model weights, and original output directories remain external.",
            "Workflow source is consolidated, not newly validated end-to-end on this machine.",
            "Spectral proxies and attention scores are not calibrated biochemical measurements.",
            "Tetracorder is a reading reference only; no Tetracorder implementation is included.",
        ],
    }
    write_json(destination / "data/bundle.json", bundle)
    print(f"Packaged {len(sources)} workflow files, {len(notebooks)} notebooks, "
          f"{len(dataset['metrics'])} fold metrics and {len(dataset['tables'])} CSV tables.")


if __name__ == "__main__":
    main()
