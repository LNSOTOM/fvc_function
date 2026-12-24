#!/usr/bin/env python3
"""Do MC-dropout uncertainty measures flag classification errors?

Compares the uncertainty bands written by
``inference_tile_uncertainty_streaming.py --measures ...`` against the errors of the
deterministic prediction on held-out (or zero-shot) tiles with reference labels.

Manifest: CSV with columns site, sensor, group, tile, prediction, uncertainty, mask.
Labels 0/1/2 (BE/NPV/PV) are scored; other mask values, prediction nodata (255) and
non-finite uncertainty are excluded. The uncertainty raster's band descriptions name the
measures.

For each measure (pooled over the pixels of all tiles of a site and sensor):
    auroc_error        P(uncertainty of a wrong pixel > that of a correct pixel); 0.5 = no
                       information, < 0.5 = higher on correct pixels
    mean_correct, mean_wrong
    aurc, e_aurc       area under the risk-coverage curve (pixels ranked from least to most
                       uncertain; risk = error rate of the retained pixels) and its excess
                       over the oracle ranking; lower is better
    acc_cov80, acc_cov50  accuracy of the 80% / 50% least uncertain pixels
    auroc_error_npv    auroc_error over pixels labelled NPV only
Per tile: the same AUROC, plus the tile's error rate and median uncertainty; across tiles,
spearman_tile is the rank correlation between median uncertainty and error rate.

    python phase_3_models/unet_site_models/metrics/evaluate_uncertainty_measures.py \\
        --manifest manifest.csv --output-dir metrics/
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from scipy.stats import rankdata, spearmanr

CLASSES = (0, 1, 2)
NPV = 1


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    n_pos = int(positive.sum())
    n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(scores: np.ndarray, error: np.ndarray) -> dict[str, float]:
    order = np.argsort(scores, kind="stable")              # least uncertain first
    cumulative = np.cumsum(error[order])
    retained = np.arange(1, error.size + 1)
    risk = cumulative / retained
    oracle = np.cumsum(np.sort(error)) / retained          # all correct pixels first
    accuracy_at = lambda fraction: float(1 - risk[max(1, int(round(fraction * error.size))) - 1])
    return {"aurc": float(risk.mean()), "e_aurc": float(risk.mean() - oracle.mean()),
            "acc_cov80": accuracy_at(0.8), "acc_cov50": accuracy_at(0.5)}


def load_tile(row: dict[str, str]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    with rasterio.open(row["prediction"]) as src:
        prediction = src.read(1)
    with rasterio.open(row["mask"]) as src:
        mask = src.read(1)
    with rasterio.open(row["uncertainty"]) as src:
        values = src.read().astype(np.float64)
        names = [d or f"band_{i + 1}" for i, d in enumerate(src.descriptions)]
        if src.count == 1 and names == ["band_1"]:
            names = ["logit_std"]
    if not (prediction.shape == mask.shape == values.shape[1:]):
        raise ValueError(f"Shape mismatch for tile {row['tile']}: {prediction.shape}, {mask.shape}, {values.shape}")
    valid = np.isin(mask, CLASSES) & (prediction != 255) & np.all(np.isfinite(values), axis=0)
    return names, values[:, valid], (prediction[valid] != mask[valid]), mask[valid]


def summarise(names, values, error, labels) -> dict[str, dict[str, float]]:
    out = {}
    for name, scores in zip(names, values):
        stats = {"auroc_error": auroc(scores, error),
                 "mean_correct": float(scores[~error].mean()) if (~error).any() else float("nan"),
                 "mean_wrong": float(scores[error].mean()) if error.any() else float("nan")}
        stats.update(risk_coverage(scores, error))
        npv = labels == NPV
        stats["auroc_error_npv"] = auroc(scores[npv], error[npv]) if npv.any() else float("nan")
        out[name] = stats
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, newline="") as handle:
        rows = list(csv.DictReader(handle))
    pooled = defaultdict(lambda: {"values": [], "error": [], "labels": [], "names": None})
    tile_rows = []
    for row in rows:
        names, values, error, labels = load_tile(row)
        key = (row["site"], row["sensor"])
        bucket = pooled[key]
        if bucket["names"] not in (None, names):
            raise ValueError(f"Inconsistent measures for {key}: {bucket['names']} vs {names}")
        bucket["names"] = names
        bucket["values"].append(values); bucket["error"].append(error); bucket["labels"].append(labels)
        for name, scores in zip(names, values):
            tile_rows.append({"site": row["site"], "sensor": row["sensor"], "group": row["group"],
                              "tile": row["tile"], "measure": name, "pixels": int(error.size),
                              "error_rate": float(error.mean()), "median": float(np.median(scores)),
                              "auroc_error": auroc(scores, error)})

    pooled_rows = []
    for (site, sensor), bucket in sorted(pooled.items()):
        values = np.concatenate(bucket["values"], axis=1)
        error = np.concatenate(bucket["error"])
        labels = np.concatenate(bucket["labels"])
        stats = summarise(bucket["names"], values, error, labels)
        for name, s in stats.items():
            tiles = [t for t in tile_rows if t["site"] == site and t["sensor"] == sensor and t["measure"] == name]
            rho = spearmanr([t["median"] for t in tiles], [t["error_rate"] for t in tiles]).statistic \
                if len(tiles) > 2 else float("nan")
            pooled_rows.append({"site": site, "sensor": sensor, "measure": name, "tiles": len(tiles),
                                "pixels": int(error.size), "error_rate": float(error.mean()), **s,
                                "spearman_tile": float(rho),
                                "tile_auroc_min": float(np.nanmin([t["auroc_error"] for t in tiles])),
                                "tile_auroc_max": float(np.nanmax([t["auroc_error"] for t in tiles]))})

    for name, table in (("uncertainty_measures_pooled.csv", pooled_rows), ("uncertainty_measures_tiles.csv", tile_rows)):
        with open(args.output_dir / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader(); writer.writerows(table)
    (args.output_dir / "uncertainty_measures_pooled.json").write_text(json.dumps(pooled_rows, indent=2))
    for r in pooled_rows:
        print(f"{r['site']:7s} {r['sensor']:10s} {r['measure']:19s} tiles {r['tiles']:2d} err {r['error_rate']:.3f} "
              f"AUROC {r['auroc_error']:.3f} [{r['tile_auroc_min']:.2f}-{r['tile_auroc_max']:.2f}] "
              f"E-AURC {r['e_aurc']:.4f} acc@80% {r['acc_cov80']:.3f} acc@50% {r['acc_cov50']:.3f} "
              f"NPV-AUROC {r['auroc_error_npv']:.3f} rho_tile {r['spearman_tile']:+.2f}")


if __name__ == "__main__":
    main()
