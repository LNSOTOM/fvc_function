#!/usr/bin/env python3
"""Zero-shot cross-site evaluation of saved Random Forest fold models.

Applies each saved fold model (random_forest_fold_<fold>.joblib) to explicit
predictor/mask raster pairs from an independent site, without any target-site
training, and reports per-fold and aggregate class-wise metrics using the same
confusion-matrix definitions as the within-site baseline.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np

SCRIPT_PATH = Path(__file__).resolve().with_name("run_random_forest_baseline.py")
SPEC = importlib.util.spec_from_file_location("run_random_forest_baseline", SCRIPT_PATH)
rf_baseline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(rf_baseline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with random_forest_fold_<fold>.joblib files.")
    parser.add_argument("--image", type=Path, nargs="+", required=True, help="Predictor rasters, paired in order with --mask.")
    parser.add_argument("--mask", type=Path, nargs="+", required=True, help="Reference mask rasters, paired in order.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--prediction-batch-size", type=int, default=200_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if len(args.image) != len(args.mask):
        parser.error("--image and --mask counts must match.")
    pairs = list(zip(args.image, args.mask))
    for image_path, mask_path in pairs:
        if not image_path.is_file():
            parser.error(f"Predictor not found: {image_path}")
        if not mask_path.is_file():
            parser.error(f"Mask not found: {mask_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    fold_metrics = {}
    for fold in args.folds:
        model_path = args.model_dir / f"random_forest_fold_{fold}.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Saved model not found: {model_path}")
        model = joblib.load(model_path)
        metrics = rf_baseline.evaluate_pairs(model, pairs, args.prediction_batch_size)
        fold_metrics[str(fold)] = metrics
        rows.append(rf_baseline.flatten_metrics(fold, "zero_shot", metrics))
        print(
            f"fold {fold}: macroF1={metrics['macro_f1']:.4f} mIoU={metrics['miou']:.4f} "
            f"NPV_F1={metrics['f1'][1]:.4f} BE_F1={metrics['f1'][0]:.4f} PV_F1={metrics['f1'][2]:.4f}"
        )

    rf_baseline.write_csv(args.output_dir / "zero_shot_per_fold_metrics.csv", rows)
    metric_names = [name for name in rows[0] if name not in {"fold", "split"} and "support" not in name]
    summary = []
    for metric_name in metric_names:
        values = np.array([float(row[metric_name]) for row in rows])
        summary.append(
            {
                "metric": metric_name,
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        )
    rf_baseline.write_csv(args.output_dir / "zero_shot_summary.csv", summary)
    (args.output_dir / "zero_shot_metrics.json").write_text(
        json.dumps(
            {
                "model_dir": str(args.model_dir),
                "pairs": [[str(i), str(m)] for i, m in pairs],
                "folds": fold_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
