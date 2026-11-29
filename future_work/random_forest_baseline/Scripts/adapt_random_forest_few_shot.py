#!/usr/bin/env python3
"""Few-shot target-site adaptation of a saved Random Forest fold model.

Mirrors the CNN few-shot protocol: target-site tiles 2 and 4 provide the
adaptation supervision, tile 7 is used for validation-based selection of the
adaptation strength, and tiles 8 and 15 are the spatially held-out evaluation.

Three settings are compared on the same held-out tiles:
  zero_shot     the frozen source-site model, unchanged
  warm_start    the source model augmented with additional trees trained only
                on target-site pixels (the RF analogue of fine-tuning); the
                number of added trees is selected on the validation tile
  target_only   a fresh model trained only on the target-site adaptation tiles
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

SCRIPT_PATH = Path(__file__).resolve().with_name("run_random_forest_baseline.py")
SPEC = importlib.util.spec_from_file_location("run_random_forest_baseline", SCRIPT_PATH)
rf_baseline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(rf_baseline)


def sample_pixels(pairs, max_per_class, seed):
    rng = np.random.default_rng(seed)
    per_class = {0: [], 1: [], 2: []}
    for image_path, mask_path in pairs:
        spectra, labels = rf_baseline.load_labelled_pixels(image_path, mask_path)
        for class_index in per_class:
            per_class[class_index].append(spectra[labels == class_index])
    features, labels = [], []
    for class_index, chunks in per_class.items():
        pixels = np.concatenate(chunks)
        if len(pixels) > max_per_class:
            pixels = pixels[rng.choice(len(pixels), size=max_per_class, replace=False)]
        features.append(pixels)
        labels.append(np.full(len(pixels), class_index, dtype=np.int64))
    features = np.concatenate(features)
    labels = np.concatenate(labels)
    order = rng.permutation(len(labels))
    return features[order], labels[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Saved source-site fold model (.joblib).")
    parser.add_argument("--adapt-image", type=Path, nargs="+", required=True)
    parser.add_argument("--adapt-mask", type=Path, nargs="+", required=True)
    parser.add_argument("--val-image", type=Path, nargs="+", required=True)
    parser.add_argument("--val-mask", type=Path, nargs="+", required=True)
    parser.add_argument("--test-image", type=Path, nargs="+", required=True)
    parser.add_argument("--test-mask", type=Path, nargs="+", required=True)
    parser.add_argument("--added-trees", type=int, nargs="+", default=[50, 100, 200, 300])
    parser.add_argument("--max-samples-per-class", type=int, default=50_000)
    parser.add_argument("--prediction-batch-size", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    adapt_pairs = list(zip(args.adapt_image, args.adapt_mask))
    val_pairs = list(zip(args.val_image, args.val_mask))
    test_pairs = list(zip(args.test_image, args.test_mask))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_model = joblib.load(args.model_path)
    features, labels = sample_pixels(adapt_pairs, args.max_samples_per_class, args.seed)
    counts = dict(zip(*[x.tolist() for x in np.unique(labels, return_counts=True)]))
    print(f"Adaptation pixels per class: {counts}")

    results = {}
    results["zero_shot"] = rf_baseline.evaluate_pairs(source_model, test_pairs, args.prediction_batch_size)
    print(f"zero_shot      test: macroF1={results['zero_shot']['macro_f1']:.4f} NPV_F1={results['zero_shot']['f1'][1]:.4f}")

    # warm-start: add target-site trees to the frozen source ensemble
    validation_scores = {}
    candidates = {}
    for added in args.added_trees:
        model = copy.deepcopy(source_model)
        model.set_params(warm_start=True, n_estimators=source_model.n_estimators + added, n_jobs=args.jobs)
        model.fit(features, labels)
        val_metrics = rf_baseline.evaluate_pairs(model, val_pairs, args.prediction_batch_size)
        validation_scores[added] = val_metrics["f1"][1]
        candidates[added] = model
        print(f"warm_start +{added:>3} trees  val: NPV_F1={val_metrics['f1'][1]:.4f} macroF1={val_metrics['macro_f1']:.4f}")
    best_added = max(validation_scores, key=validation_scores.get)
    results["warm_start"] = rf_baseline.evaluate_pairs(candidates[best_added], test_pairs, args.prediction_batch_size)
    results["warm_start"]["added_trees"] = best_added
    print(f"warm_start(+{best_added}) test: macroF1={results['warm_start']['macro_f1']:.4f} NPV_F1={results['warm_start']['f1'][1]:.4f}")

    target_model = RandomForestClassifier(
        n_estimators=300, max_features="sqrt", min_samples_leaf=2,
        class_weight=None, random_state=args.seed, n_jobs=args.jobs,
    )
    target_model.fit(features, labels)
    results["target_only"] = rf_baseline.evaluate_pairs(target_model, test_pairs, args.prediction_batch_size)
    print(f"target_only    test: macroF1={results['target_only']['macro_f1']:.4f} NPV_F1={results['target_only']['f1'][1]:.4f}")

    manifest = {
        "model_path": str(args.model_path),
        "adapt_tiles": [str(p) for p in args.adapt_image],
        "val_tiles": [str(p) for p in args.val_image],
        "test_tiles": [str(p) for p in args.test_image],
        "validation_npv_f1_by_added_trees": validation_scores,
        "selected_added_trees": best_added,
        "results": results,
    }
    (args.output_dir / "few_shot_adaptation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir / 'few_shot_adaptation.json'}")


if __name__ == "__main__":
    main()
