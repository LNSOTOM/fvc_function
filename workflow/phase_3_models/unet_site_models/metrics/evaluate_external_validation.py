#!/usr/bin/env python3
"""External validation: compare frozen-model prediction rasters against
independently annotated reference masks, tile by tile.

Pairs files by tile suffix, honors the project ignore value (-1 and the
mask's NoData), and reports per-class precision/recall/F1/IoU, MIoU,
overall accuracy, and a pooled confusion matrix. Pure numpy/rasterio —
independent of the training dataloader, so it can run anywhere.

Environment variables:
  PRED_DIR      directory of prediction rasters (class-index GeoTIFFs)
  MASK_DIR      directory of external reference masks (class-index GeoTIFFs)
  CLASS_LABELS  e.g. "BE:0,NPV:1,PV:2" (default)
  OUTPUT_CSV    optional path for per-tile + summary CSV
  MASK_TILE_MAP optional JSON mapping of relative mask paths to explicit tile IDs
  MASK_GLOB     reference search pattern (default "**/*.tif"; "*.tif" excludes subfolders)
  EXCLUDE_PREDICTOR_NODATA optional "1" to exclude verified source-NoData pixels, reporting coverage
  REFERENCE_PROVENANCE optional user-supplied annotation review statement

Pairing: a prediction named <anything>_<suffix>.tif matches a mask named
mask_tiles_(hyperspectral|multispectral)_<suffix>.tif where <suffix> is
the tile id (e.g. 25 or 25_r01_c02).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import rasterio

SUFFIX_RE = re.compile(r"_(\d+(?:_r\d+_c\d+)?)(?:_|\.|$)")


def _env(name, default):
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


def _parse_labels(text):
    labels = {}
    for item in text.split(","):
        name, value = item.split(":")
        labels[name.strip()] = int(value)
    return labels


def _tile_suffix(stem: str):
    matches = SUFFIX_RE.findall(stem + ".")
    return matches[-1] if matches else None


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(cm):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    present = cm.sum(axis=1) > 0
    if not present.any():
        raise ValueError("No valid reference pixels were evaluated.")
    return {
        "valid_px": int(cm.sum()),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "iou": iou.tolist(),
        "macro_f1": float(f1[present].mean()),
        "miou": float(iou[present].mean()),
        "reference_support": cm.sum(axis=1).tolist(),
        "confusion_matrix": cm.tolist(),
    }


def main() -> int:
    pred_dir = Path(_env("PRED_DIR", ""))
    mask_dir = Path(_env("MASK_DIR", ""))
    class_labels = _parse_labels(_env("CLASS_LABELS", "BE:0,NPV:1,PV:2"))
    output_csv = _env("OUTPUT_CSV", "")
    if not pred_dir.is_dir() or not mask_dir.is_dir():
        print(f"❌ PRED_DIR ({pred_dir}) or MASK_DIR ({mask_dir}) missing")
        return 1

    n_classes = max(class_labels.values()) + 1
    if sorted(class_labels.values()) != list(range(n_classes)):
        raise ValueError("CLASS_LABELS must have unique contiguous indices starting at zero.")
    names = sorted(class_labels, key=class_labels.get)

    masks = {}
    mask_tile_map = json.loads(_env("MASK_TILE_MAP", "{}"))
    for m in sorted(mask_dir.glob(_env("MASK_GLOB", "**/*.tif"))):
        suffix = mask_tile_map.get(m.relative_to(mask_dir).as_posix(), _tile_suffix(m.stem))
        if not suffix:
            raise ValueError(f"No tile ID for reference {m}; supply MASK_TILE_MAP.")
        if suffix in masks:
            raise ValueError(f"Multiple reference masks for tile {suffix}: {masks[suffix]}, {m}")
        masks[suffix] = m

    pooled = np.zeros((n_classes, n_classes), dtype=np.int64)
    rows = []
    matched = 0
    seen_predictions = set()
    for p in sorted(pred_dir.glob("*.tif")):
        suffix = _tile_suffix(p.stem)
        if suffix is None or suffix not in masks:
            continue
        if suffix in seen_predictions:
            raise ValueError(f"Multiple predictions for tile {suffix}; use a directory with one prediction per tile.")
        seen_predictions.add(suffix)
        matched += 1
        with rasterio.open(p) as ds_p, rasterio.open(masks[suffix]) as ds_m:
            if (ds_p.width, ds_p.height) != (ds_m.width, ds_m.height):
                raise ValueError(f"{suffix}: prediction/reference size mismatch.")
            if ds_p.crs is None or ds_p.crs != ds_m.crs or not ds_p.transform.almost_equals(ds_m.transform):
                raise ValueError(f"{suffix}: prediction/reference CRS or grid transform mismatch.")
            pred = ds_p.read(1).astype(np.int64)
            ref = ds_m.read(1).astype(np.int64)
            nodata = ds_m.nodata
            pred_valid = ds_p.read_masks(1) > 0
            prediction_metadata = ds_p.tags()
        valid = (ref >= 0) & (ref < n_classes)
        if nodata is not None:
            valid &= ref != int(nodata)
        invalid_predictions = valid & (~pred_valid | (pred < 0) | (pred >= n_classes))
        labelled_px = int(valid.sum())
        excluded_support = np.zeros(n_classes, dtype=np.int64)
        if invalid_predictions.any() and _env("EXCLUDE_PREDICTOR_NODATA", "0") == "1":
            source_path = prediction_metadata.get("source_raster")
            if not source_path:
                raise ValueError(f"{suffix}: cannot verify predictor NoData without source_raster metadata.")
            with rasterio.open(source_path) as source:
                if (source.shape != ref.shape or source.crs != ds_m.crs
                        or not source.transform.almost_equals(ds_m.transform)):
                    raise ValueError(f"{suffix}: source predictor/reference grid mismatch.")
                band_indexes = [int(index) for index in prediction_metadata["inference_input_bands"].split(",")]
                source_nodata = (source.read_masks(indexes=band_indexes) == 0).any(axis=0)
            if (invalid_predictions & ~source_nodata).any():
                raise ValueError(f"{suffix}: invalid predictions exist on valid predictor pixels.")
            excluded_support = np.bincount(ref[invalid_predictions], minlength=n_classes)
            print(
                f"WARNING: {suffix}: excluding {int(excluded_support.sum())} labelled pixels "
                f"on verified predictor NoData; class counts={excluded_support.tolist()}",
                file=sys.stderr,
            )
            valid &= ~invalid_predictions
            invalid_predictions = np.zeros_like(valid)
        if invalid_predictions.any():
            raise ValueError(
                f"{suffix}: {int(invalid_predictions.sum())} labelled pixels have invalid predictions."
            )
        if valid.sum() == 0:
            raise ValueError(f"{suffix}: no valid reference pixels.")
        cm = np.bincount(ref[valid] * n_classes + pred[valid], minlength=n_classes ** 2).reshape(n_classes, n_classes)
        pooled += cm
        acc = np.trace(cm) / cm.sum()
        rows.append({
            "tile": suffix, **_metrics(cm),
            "labelled_px": labelled_px,
            "excluded_predictor_nodata_px": int(excluded_support.sum()),
            "excluded_predictor_nodata_support": excluded_support.tolist(),
            "coverage": float(cm.sum() / labelled_px),
            "reference_path": str(masks[suffix].resolve()),
            "reference_sha256": _sha256_file(masks[suffix]),
            "prediction_path": str(p.resolve()),
            "prediction_metadata": prediction_metadata,
        })
        print(f"  {suffix}: {int(cm.sum())} px, acc={acc:.4f}")

    if matched == 0:
        print("❌ No prediction/mask pairs matched by tile suffix")
        return 1
    missing = set(masks) - seen_predictions
    if missing:
        raise ValueError(f"Missing predictions for reference tiles: {sorted(missing)}")

    pooled_metrics = _metrics(pooled)
    pooled_metrics["labelled_px"] = sum(row["labelled_px"] for row in rows)
    pooled_metrics["excluded_predictor_nodata_px"] = sum(row["excluded_predictor_nodata_px"] for row in rows)
    pooled_metrics["excluded_predictor_nodata_support"] = np.sum(
        [row["excluded_predictor_nodata_support"] for row in rows], axis=0
    ).tolist()
    pooled_metrics["coverage"] = pooled_metrics["valid_px"] / pooled_metrics["labelled_px"]
    precision = pooled_metrics["precision"]
    recall = pooled_metrics["recall"]
    f1 = pooled_metrics["f1"]
    iou = pooled_metrics["iou"]
    present = pooled.sum(axis=1) > 0
    accuracy = pooled_metrics["accuracy"]
    miou = pooled_metrics["miou"]

    print("\n=== External validation (pooled over tiles) ===")
    print(f"Tiles compared: {len(rows)} | Valid pixels: {pooled.sum():,}")
    print(f"Overall accuracy: {accuracy:.4f}")
    print(f"Labelled-pixel prediction coverage: {pooled_metrics['coverage']:.4%}")
    print("Per-class:")
    for i, name in enumerate(names):
        flag = "" if present[i] else " (absent in reference)"
        print(f"  {name}: precision={precision[i]:.4f} recall={recall[i]:.4f} F1={f1[i]:.4f} IoU={iou[i]:.4f}{flag}")
    print(f"MIoU (present classes): {miou:.4f}")
    print(f"Macro F1 (present classes): {pooled_metrics['macro_f1']:.4f}")
    print("Confusion matrix (rows=reference, cols=prediction):")
    header = " ".join(f"{n:>10}" for n in names)
    print(f"{'':>6}{header}")
    for i, name in enumerate(names):
        print(f"{name:>6}" + " ".join(f"{pooled[i, j]:>10}" for j in range(n_classes)))

    if output_csv:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.writer(fh)
            tile_columns = ["tile", "valid_px", "accuracy", "macro_f1", "miou"]
            tile_columns += [f"{name}_{metric}" for metric in ("f1", "iou") for name in names]
            tile_columns += ["labelled_px", "excluded_predictor_nodata_px", "coverage"]
            writer.writerow(tile_columns)
            for row in rows:
                writer.writerow(
                    [row[key] for key in ("tile", "valid_px", "accuracy", "macro_f1", "miou")]
                    + row["f1"] + row["iou"]
                    + [row[key] for key in ("labelled_px", "excluded_predictor_nodata_px", "coverage")]
                )
            writer.writerow([])
            writer.writerow(["class", "precision", "recall", "f1", "iou"])
            for i, name in enumerate(names):
                writer.writerow([name, f"{precision[i]:.4f}", f"{recall[i]:.4f}", f"{f1[i]:.4f}", f"{iou[i]:.4f}"])
            writer.writerow(["overall_accuracy", f"{accuracy:.4f}", "miou", f"{miou:.4f}", ""])
        print(f"CSV written to: {out}")
        json_path = out.with_suffix(".json")
        checkpoint_paths = {
            row["prediction_metadata"]["checkpoint"]
            for row in rows if "checkpoint" in row["prediction_metadata"]
        }
        json_path.write_text(
            json.dumps(
                {"class_names": names, "tiles": rows, "pooled": pooled_metrics,
                 "checkpoints_sha256": {path: _sha256_file(path) for path in sorted(checkpoint_paths)},
                 "reference_provenance": _env("REFERENCE_PROVENANCE", "Not supplied"),
                 "mask_dir": str(mask_dir), "prediction_dir": str(pred_dir)},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"JSON written to: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
