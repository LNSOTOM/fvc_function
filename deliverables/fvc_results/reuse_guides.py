"""Notebook-style teaching examples; commands are displayed, never executed."""

from __future__ import annotations

from pathlib import Path

from io_compat import read_text
from reuse import MODULES


RF_TRAIN = """python future_work/random_forest_baseline/Scripts/run_random_forest_baseline.py \\
  --image-dir /path/to/296_band_predictors \\
  --mask-dir /path/to/aligned_masks \\
  --split-root /path/to/original_fold_splits \\
  --output-dir /path/to/new_rf_run \\
  --folds 0 1 2 --trees 300 --max-features sqrt \\
  --min-samples-leaf 2 --max-samples-per-class 50000"""

RF_ZERO = """python future_work/random_forest_baseline/Scripts/evaluate_random_forest_zero_shot.py \\
  --model-dir /path/to/trusted_rf_fold_models \\
  --image /path/to/external_296_band_tile.dat \\
  --mask /path/to/external_reference.tif \\
  --folds 0 1 2 --output-dir /path/to/new_zero_shot_results"""

EXAMPLES = {
    "paths": (
        "python",
        'from utils.fvc_paths import layout\n'
        'predictors = layout("predictors", site="site1", grid="3072", required=True)\n'
        'print(predictors)',
    ),
    "architecture": (
        "python",
        "# From workflow/phase_3_models/unet_site_models\n"
        "from model.unet_model_architecture import SpectralAdapter\n"
        "adapter = SpectralAdapter(in_channels=296, out_channels=32)\n"
        "# 296 ordered reflectance bands -> 32 learned channels",
    ),
    "augmentation": (
        "python",
        "# From workflow/phase_3_models/unet_site_models\n"
        "from dataset.data_augmentation import get_train_augmentation\n"
        "transforms = get_train_augmentation()\n"
        "# Review the active sensor flags before transforming paired inputs.",
    ),
    "ss3fcn": (
        "python",
        "# From workflow/phase_3_models/unet_site_models\n"
        "from model.ss3fcn import SS3FCN\n"
        "model = SS3FCN(in_channels=296, out_channels=3)\n"
        "# This constructs the architecture; it does not load a trained model.",
    ),
    "rf_train": ("bash", RF_TRAIN),
    "rf_zero": ("bash", RF_ZERO),
    "rf_checkpoints": ("bash", RF_ZERO),
}

PAPER_EXAMPLES = {
    "labels": "study_sites", "resample_labels": "study_sites", "resolution": "within_site",
    "patches": "patches", "config": "ablation_npv", "architecture": "importance",
    "training": "ablation_npv", "weights": "ablation_npv", "pca": "spectra",
    "ss3fcn": "within_site", "inference": "within_site", "uncertainty": "uncertainty",
    "external": "transfer", "spectra": "spectra", "indices": "indices",
    "importance": "importance", "permutation": "importance", "stratified": "spectra",
    "onnx": "deployment", "trt": "deployment", "trt_precision": "deployment",
    "trt_parity": "deployment",
}
# "classes" (spectral separability) is a Methods-topic figure shown directly in
# paper_sections.METHODS; it is deliberately not reused here as a reuse-guide
# illustration for the labelling modules, which actually rasterise/downsample
# the annotated tiles shown in "study_sites", not spectral separability.

def figure_modules(figure_key: str) -> tuple[str, ...]:
    """Reusable modules whose guide illustrates this manuscript figure, for
    cross-linking a Results/Methods figure back to 'Reuse code & checkpoints'."""
    return tuple(key for key, fig in PAPER_EXAMPLES.items() if fig == figure_key)


async def example_code(root: Path, key: str) -> tuple[str, str, str]:
    if key in EXAMPLES:
        language, code = EXAMPLES[key]
        return language, code, "Example only: replace paths/settings and use the modelling environment."
    path = MODULES[key]["path"]
    content = await read_text(root, root / "workflow" / path)
    if path.endswith(".py") and "ArgumentParser(" in content:
        return "bash", f"python {path} --help", (
            "Start by inspecting the supported arguments; this is not a configured scientific run."
        )
    if path.endswith(".sh"):
        return "bash", f"# Set the documented input/output overrides first.\nbash {path}", (
            "This driver may export data or start training. Inspect it and configure paths before running."
        )
    return "python", (
        "from pathlib import Path\n"
        f'module = Path("{path}")\n'
        'print(module.read_text(encoding="utf-8"))'
    ), "Source-inspection cell: review the documented entry points before constructing a run."


def visual_example(reuse: dict, paper: dict, key: str) -> dict | None:
    if key in {"rf_train", "rf_zero", "rf_checkpoints", "augmentation"}:
        example = reuse["examples"]["rf_zero" if key == "rf_zero" else
                                     "rf" if key.startswith("rf_") else "augmentation"]
        return {
            "path": example["path"],
            "caption": (
                f"Saved notebook example: {example['source']}, cell {example['cell']}. "
                "Historical illustration only; not rerun by this guide and not a new paper result."
            ),
        }
    if key in PAPER_EXAMPLES:
        figure = paper["manifest"]["figures"][PAPER_EXAMPLES[key]]
        return {
            "path": "paper/" + figure["path"],
            "caption": (
                f"Paper context: {figure['label']}. This illustrates the related analysis, "
                "not a freshly computed output or validation of current module defaults."
            ),
        }
    return None
