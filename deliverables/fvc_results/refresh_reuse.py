"""Refresh reusable source and capture checkpoint metadata without loading models."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from build_bundle import extract_notebook, snapshot, write_json
from reuse import MODULES, RF


def windows_checkpoints(data_root: str, powershell: str) -> list[dict]:
    literal = "'" + data_root.replace("'", "''") + "'"
    command = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = ROOT_LITERAL
$medium = Join-Path $root 'outputs_ecosystems\medium'
if (!(Test-Path -LiteralPath $medium)) { throw "Missing $medium" }
$runs = @()
foreach ($directory in (Get-ChildItem -LiteralPath $medium -Directory)) {
    if ($directory.Name -eq 'before') {
        $runs += @(Get-ChildItem -LiteralPath $directory.FullName -Directory)
    } else { $runs += $directory }
}
$records = @()
foreach ($run in $runs) {
    $directories = @($run)
    $directories += @(Get-ChildItem -LiteralPath $run.FullName -Directory |
        Where-Object { $_.Name -match '^fold_\d+$|^(onnx_exports|trt_engines|checkpoints)$' })
    $files = @()
    foreach ($directory in $directories) {
        $files += @(Get-ChildItem -LiteralPath $directory.FullName -File |
            Where-Object { $_.Extension -in '.joblib','.pth','.pt','.onnx','.engine','.plan' })
    }
    if (!$files.Count) { continue }
    $selection = Join-Path $run.FullName 'best_model_paths_and_validation_losses.txt'
    $selectionText = ''
    if (Test-Path -LiteralPath $selection) {
        if ((Get-Item -LiteralPath $selection).Length -gt 65536) { throw "Oversize selection manifest: $selection" }
        $selectionText = [System.IO.File]::ReadAllText($selection)
    }
    $provenance = $null
    $experiment = Join-Path $run.FullName 'experiment.json'
    if ($run.Name -match 'random_forest' -and (Test-Path -LiteralPath $experiment)) {
        if ((Get-Item -LiteralPath $experiment).Length -gt 65536) { throw "Oversize RF provenance: $experiment" }
        $j = [System.IO.File]::ReadAllText($experiment) | ConvertFrom-Json
        $provenance = @{sklearn_version=$j.sklearn_version.ToString(); parameters=$j.parameters}
    }
    $family = if ($run.Name -match 'random_forest') { 'Random Forest' } else { 'CNN' }
    $records += @{
        run=$run.Name; location=$run.FullName; family=$family; origin='Windows data drive'
        selection_manifest=$selectionText; provenance=$provenance
        files=@($files | ForEach-Object {
            @{name=$_.FullName.Substring($run.FullName.Length + 1);
              bytes=$_.Length; modified_utc=$_.LastWriteTimeUtc.ToString('o')}
        })
    }
}
ConvertTo-Json -InputObject @($records) -Depth 10 -Compress
""".replace("ROOT_LITERAL", literal)
    completed = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True,
    )
    return json.loads(completed.stdout.lstrip("\ufeff"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--windows-data-root")
    parser.add_argument("--powershell", default=(
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    ))
    args = parser.parse_args()
    repo = args.repo.resolve()
    root = Path(__file__).resolve().parent
    modules = {}
    for key, module in MODULES.items():
        source = repo / module["path"]
        if not source.is_file():
            raise FileNotFoundError(f"Reusable source is missing: {source}")
        symbols = []
        if source.suffix == ".py":
            tree = ast.parse(source.read_text(encoding="utf-8"))
            symbols = [
                {"name": node.name, "line": node.lineno}
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not node.name.startswith("_")
            ]
        modules[key] = {"symbols": symbols, "original_path": str(source)}
    workflow = snapshot(repo)
    snapshot_sha = {record["path"]: record["snapshot_sha256"] for record in workflow}
    for key, module in MODULES.items():
        modules[key]["sha256"] = snapshot_sha[module["path"]]

    local = repo / RF / "Data/Model_pkls"
    models = sorted(local.glob("random_forest_fold_*.joblib"))
    checkpoints = []
    if models:
        checkpoints.append({
            "run": "FX10-FX17 RF local fold models",
            "family": "Random Forest", "origin": "Original repository (not bundled)",
            "location": str(local), "selection_manifest": "", "provenance": None,
            "files": [
                {"name": path.name, "bytes": path.stat().st_size,
                 "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
                for path in models
            ],
        })
    if args.windows_data_root:
        checkpoints.extend(windows_checkpoints(args.windows_data_root, args.powershell))

    rf_notebook = extract_notebook(
        repo / RF / "Scripts/rf_baseline_data_exploration.ipynb", repo, root
    )
    archive = json.loads((root / "data/bundle.json").read_text(encoding="utf-8"))
    augmentation = next(
        n for n in archive["notebooks"] if n["name"] == "augmentation_inspection.ipynb"
    )
    examples = {}
    for key, notebook, cell_number in (
        ("rf", rf_notebook, 12), ("rf_zero", rf_notebook, 16),
        ("augmentation", augmentation, 8),
    ):
        cell = next(cell for cell in notebook["cells"] if cell["cell"] == cell_number)
        artifact = next(item for item in cell["artifacts"] if item["kind"] == "image")
        examples[key] = {**artifact, "source": notebook["source"], "cell": cell_number}

    # Keep the existing archive's source manifest consistent with the refreshed snapshot.
    bundle_path = root / "data/bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["workflow_files"] = workflow
    bundle["workflow_refreshed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(bundle_path, bundle)
    manifest = {
        "schema_version": 1, "captured_at": datetime.now(timezone.utc).isoformat(),
        "modules": modules, "checkpoints": checkpoints, "examples": examples,
        "local_rf_status": "present at capture" if models else "no local fold model files found",
        "windows_status": (
            "inspected at capture" if args.windows_data_root else "not inspected (no --windows-data-root)"
        ),
        "scope": "Run folders plus immediate fold/onnx_exports/trt_engines/checkpoints children; no recursive augmentation scan.",
    }
    write_json(root / "data/reuse.json", manifest)
    print(f"Captured {len(modules)} modules, {len(workflow)} source files and "
          f"{len(checkpoints)} checkpoint locations. No model binaries copied or loaded.")


if __name__ == "__main__":
    main()
