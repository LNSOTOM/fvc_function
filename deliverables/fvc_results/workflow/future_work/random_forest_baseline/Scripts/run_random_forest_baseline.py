#!/usr/bin/env python3
"""Prototype a fold-matched per-pixel Random Forest baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rasterio
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix


CLASS_NAMES = ("BE", "NPV", "PV")


def read_split(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Split list not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"image_file", "mask_file"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain image_file and mask_file columns.")
    return rows


def split_path(split_root: Path, fold: int, split: str) -> Path:
    candidates = (
        split_root / f"fold_{fold}" / "split_tile_lists" / f"block_0_{split}_tiles.txt",
        split_root / f"block_{fold}_{split}_tiles.txt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find the fold {fold} {split} split under {split_root}."
    )


def load_labelled_pixels(
    image_path: Path,
    mask_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(image_path) as source:
        image = source.read().astype(np.float32, copy=False)
        image_nodata = source.nodata
    with rasterio.open(mask_path) as source:
        mask = source.read(1)
        mask_nodata = source.nodata

    if image.shape[1:] != mask.shape:
        raise ValueError(
            f"Grid shape mismatch for {image_path.name} and {mask_path.name}: "
            f"{image.shape[1:]} versus {mask.shape}."
        )

    spectra = image.reshape(image.shape[0], -1).T
    labels = mask.reshape(-1)
    valid = np.isfinite(spectra).all(axis=1) & np.isfinite(labels)
    if image_nodata is not None:
        if np.isnan(image_nodata):
            valid &= np.isfinite(spectra).all(axis=1)
        else:
            valid &= np.any(spectra != image_nodata, axis=1)
    if mask_nodata is not None:
        if np.isnan(mask_nodata):
            valid &= np.isfinite(labels)
        else:
            valid &= labels != mask_nodata
    valid &= (labels >= 0) & (labels < len(CLASS_NAMES))
    return spectra[valid], labels[valid].astype(np.int64, copy=False)


def resolve_rows(
    rows: list[dict[str, str]],
    image_dir: Path,
    mask_dir: Path,
) -> list[tuple[Path, Path]]:
    pairs = []
    for row in rows:
        image_path = image_dir / row["image_file"]
        mask_path = mask_dir / row["mask_file"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Predictor tile not found: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Reference mask not found: {mask_path}")
        pairs.append((image_path, mask_path))
    return pairs


def sample_training_pixels(
    pairs: list[tuple[Path, Path]],
    max_samples_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    samples_by_class: dict[int, list[np.ndarray]] = {
        class_index: [] for class_index in range(len(CLASS_NAMES))
    }
    observed = {class_name: 0 for class_name in CLASS_NAMES}

    for image_path, mask_path in pairs:
        spectra, labels = load_labelled_pixels(image_path, mask_path)
        for class_index, class_name in enumerate(CLASS_NAMES):
            class_pixels = spectra[labels == class_index]
            observed[class_name] += len(class_pixels)
            if len(class_pixels) > max_samples_per_class:
                indices = rng.choice(
                    len(class_pixels), size=max_samples_per_class, replace=False
                )
                class_pixels = class_pixels[indices]
            samples_by_class[class_index].append(class_pixels)

    selected_samples = []
    selected_labels = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_parts = samples_by_class[class_index]
        if not class_parts:
            raise ValueError(f"No {class_name} training pixels were found.")
        class_samples = np.concatenate(class_parts)
        if len(class_samples) > max_samples_per_class:
            indices = rng.choice(
                len(class_samples), size=max_samples_per_class, replace=False
            )
            class_samples = class_samples[indices]
        selected_samples.append(class_samples)
        selected_labels.append(
            np.full(len(class_samples), class_index, dtype=np.int64)
        )

    features = np.concatenate(selected_samples)
    labels = np.concatenate(selected_labels)
    order = rng.permutation(len(labels))
    return features[order], labels[order], observed


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, Any]:
    matrix = matrix.astype(np.int64, copy=False)
    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    reference = matrix.sum(axis=1).astype(np.float64)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        reference,
        out=np.zeros_like(true_positive),
        where=reference > 0,
    )
    f1_denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        f1_denominator,
        out=np.zeros_like(true_positive),
        where=f1_denominator > 0,
    )
    union = reference + predicted - true_positive
    iou = np.divide(
        true_positive,
        union,
        out=np.zeros_like(true_positive),
        where=union > 0,
    )
    total = matrix.sum()
    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "miou": float(iou.mean()),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "iou": iou.tolist(),
        "support": reference.astype(np.int64).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_pairs(
    model: RandomForestClassifier,
    pairs: list[tuple[Path, Path]],
    prediction_batch_size: int,
) -> dict[str, Any]:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for image_path, mask_path in pairs:
        spectra, labels = load_labelled_pixels(image_path, mask_path)
        predictions = []
        for start in range(0, len(spectra), prediction_batch_size):
            predictions.append(
                model.predict(spectra[start : start + prediction_batch_size])
            )
        predicted = np.concatenate(predictions) if predictions else np.empty(0)
        matrix += confusion_matrix(
            labels, predicted, labels=np.arange(len(CLASS_NAMES))
        )
    return metrics_from_confusion(matrix)


def flatten_metrics(fold: int, split: str, metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "fold": fold,
        "split": split,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "miou": metrics["miou"],
    }
    for index, class_name in enumerate(CLASS_NAMES):
        prefix = class_name.lower()
        for metric_name in ("precision", "recall", "f1", "iou", "support"):
            row[f"{prefix}_{metric_name}"] = metrics[metric_name][index]
    return row


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_test_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test_rows = [row for row in rows if row["split"] == "test"]
    metric_names = [
        name for name in test_rows[0] if name not in {"fold", "split"} and "support" not in name
    ]
    summary = []
    for metric_name in metric_names:
        values = np.array([float(row[metric_name]) for row in test_rows])
        summary.append(
            {
                "metric": metric_name,
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        )
    return summary


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "model": "RandomForestClassifier",
        "classes": list(CLASS_NAMES),
        "sklearn_version": sklearn.__version__,
        "parameters": {
            "n_estimators": args.trees,
            "max_features": args.max_features,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": args.class_weight,
            "max_samples_per_class": args.max_samples_per_class,
            "seed": args.seed,
        },
        "folds": {},
    }

    for fold in args.folds:
        split_files = {
            split: split_path(args.split_root, fold, split)
            for split in ("train", "val", "test")
        }
        split_rows = {split: read_split(path) for split, path in split_files.items()}
        pairs = {
            split: resolve_rows(rows, args.image_dir, args.mask_dir)
            for split, rows in split_rows.items()
        }
        train_names = {row["image_file"] for row in split_rows["train"]}
        val_names = {row["image_file"] for row in split_rows["val"]}
        test_names = {row["image_file"] for row in split_rows["test"]}
        if train_names & val_names or train_names & test_names or val_names & test_names:
            raise ValueError(f"Fold {fold} contains overlapping train/val/test tiles.")

        features, labels, observed = sample_training_pixels(
            pairs["train"], args.max_samples_per_class, args.seed + fold
        )
        model = RandomForestClassifier(
            n_estimators=args.trees,
            max_features=args.max_features,
            min_samples_leaf=args.min_samples_leaf,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            random_state=args.seed + fold,
            n_jobs=args.jobs,
        )
        model.fit(features, labels)

        fold_results = {}
        for split in ("val", "test"):
            metrics = evaluate_pairs(model, pairs[split], args.prediction_batch_size)
            fold_results[split] = metrics
            all_rows.append(flatten_metrics(fold, split, metrics))

        if not args.skip_model_save:
            joblib.dump(
                model,
                args.output_dir / f"random_forest_fold_{fold}.joblib",
                compress=3,
            )
        (args.output_dir / f"metrics_fold_{fold}.json").write_text(
            json.dumps(fold_results, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest["folds"][str(fold)] = {
            "training_pixels_observed": observed,
            "training_pixels_used": {
                class_name: int((labels == index).sum())
                for index, class_name in enumerate(CLASS_NAMES)
            },
            "split_sha256": {
                split: file_sha256(path) for split, path in split_files.items()
            },
            "tile_counts": {
                split: len(rows) for split, rows in split_rows.items()
            },
        }

    write_csv(args.output_dir / "per_fold_metrics.csv", all_rows)
    write_csv(
        args.output_dir / "test_summary.csv",
        summarize_test_rows(all_rows),
    )
    (args.output_dir / "experiment.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-features", default="sqrt")
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--max-samples-per-class", type=int, default=50_000)
    parser.add_argument("--prediction-batch-size", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced", "balanced_subsample"),
        default="none",
        help="Random Forest class_weight; default none matches the unweighted comparison baselines.",
    )
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--skip-model-save", action="store_true")
    args = parser.parse_args()
    if args.trees < 1 or args.min_samples_leaf < 1 or args.max_samples_per_class < 1:
        parser.error("Tree and sample counts must be positive.")
    return args


if __name__ == "__main__":
    run(parse_args())
