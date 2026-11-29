#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparison analysis for the water-absorption band-exclusion ablation.

Compares Experiment A (baseline, all 296 bands) against Experiment B
(water-absorption bands excluded) trained by scripts/run_water_band_ablation.sh.

Outputs (to --out-dir):
  1. mean_class_spectra.png        PV/NPV/BE mean reflectance ± 1 std with the
                                   excluded water-absorption region highlighted
  2. band_retention_diagram.png    original 296-band vs reduced input layout
  3. metric_comparison.png         class-wise IoU and F1 for both experiments
  4. confusion_matrices.png        row-normalised confusion matrices + change,
                                   highlighting NPV–BE discrimination
  5. band_correlation.png          band-correlation matrices for original and
                                   reduced inputs (sampled pixels)
  plus delta_metrics.csv and summary.md (ΔIoU = IoU_excluded − IoU_baseline,
  per-seed consistency when multiple seed runs exist).

Usage:
  python water_band_ablation_analysis.py \
      --baseline-dir /path/to/FX10_FX17_215_water_bands_baseline \
      --excluded-dir /path/to/FX10_FX17_215_water_bands_excluded \
      [--image-dir TILES] [--mask-dir MASKS] [--out-dir OUT]

Seed replicates are picked up automatically from sibling directories named
<dir>_seed<N>.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavelength_band_selection import (
    DEFAULT_WATER_BAND_RANGE_NM,
    compute_water_band_exclusion,
    read_wavelengths_nm,
)

CLASS_NAMES = ["BE", "NPV", "PV"]
CLASS_COLORS = {"BE": "#b08b53", "NPV": "#d4a017", "PV": "#2e8b57"}


# ---------------------------------------------------------------------------
# Metric loading
# ---------------------------------------------------------------------------

def _run_dirs(base_dir):
    """Return the run directory plus any sibling seed replicates."""
    base = Path(base_dir)
    dirs = []
    if base.is_dir():
        dirs.append(base)
    dirs.extend(sorted(Path(p) for p in glob.glob(f"{base}_seed*") if os.path.isdir(p)))
    return dirs


def _load_json_metrics(run_dir):
    """Load per-block best validation metrics JSONs from one run directory."""
    records = []
    for path in sorted(Path(run_dir).glob("block_*_best_val_metrics.json")):
        with open(path) as f:
            payload = json.load(f)
        if "iou" in payload:
            records.append({"path": str(path), **payload})
    return records


def _parse_txt_metrics(run_dir):
    """Fallback: parse best_model_metrics_block_*.txt files."""
    records = []
    float_list = re.compile(r"[-+]?\d*\.?\d+")
    for path in sorted(Path(run_dir).glob("best_model_metrics_block_*.txt")):
        rec = {"path": str(path)}
        for line in Path(path).read_text().splitlines():
            if line.startswith("Accuracy:"):
                rec["accuracy"] = float(float_list.findall(line)[0])
            elif line.startswith("F1 Score:"):
                rec["f1"] = [float(v) for v in float_list.findall(line)]
            elif line.startswith("IoU:"):
                rec["iou"] = [float(v) for v in float_list.findall(line)]
            elif line.startswith("MIoU:"):
                rec["miou"] = float(float_list.findall(line)[0])
        if "iou" in rec:
            records.append(rec)
    return records


def load_experiment_metrics(base_dir):
    """
    Aggregate metrics across blocks and seed replicates.

    Returns dict with per-class arrays of IoU/F1 (one row per block × seed),
    accuracy list, and summed confusion matrix (if available).
    """
    all_records = []
    conf_total = None
    for run_dir in _run_dirs(base_dir):
        records = _load_json_metrics(run_dir) or _parse_txt_metrics(run_dir)
        for rec in records:
            all_records.append(rec)
            cm = rec.get("confusion_matrix")
            if cm:
                cm = np.asarray(cm, dtype=np.float64)
                conf_total = cm if conf_total is None else conf_total + cm

    if not all_records:
        raise FileNotFoundError(
            f"No metrics found under {base_dir} (or seed replicates). "
            "Expected block_*_best_val_metrics.json or best_model_metrics_block_*.txt."
        )

    iou = np.array([rec["iou"][: len(CLASS_NAMES)] for rec in all_records])
    f1 = np.array([rec["f1"][: len(CLASS_NAMES)] for rec in all_records if "f1" in rec])
    accuracy = np.array([rec["accuracy"] for rec in all_records if "accuracy" in rec])
    miou = np.array([rec.get("miou", np.mean(rec["iou"][: len(CLASS_NAMES)])) for rec in all_records])
    return {
        "records": all_records,
        "iou": iou,
        "f1": f1,
        "accuracy": accuracy,
        "miou": miou,
        "confusion_matrix": conf_total,
        "n_runs": len(all_records),
    }


# ---------------------------------------------------------------------------
# Spectral sampling (for spectra + correlation figures)
# ---------------------------------------------------------------------------

def sample_class_spectra(image_dir, mask_dir, max_tiles=6, max_pixels_per_class=4000,
                         seed=42):
    """Sample per-class reflectance spectra from paired tiles."""
    import rasterio

    rng = np.random.default_rng(seed)
    image_paths = sorted(
        p for p in Path(image_dir).iterdir()
        if p.suffix.lower() in {".dat", ".img", ".tif", ".tiff"}
    )[:max_tiles]

    mask_lookup = {}
    for p in Path(mask_dir).iterdir():
        if p.suffix.lower() in {".tif", ".tiff"}:
            m = re.search(r"(\d+(?:_r\d+_c\d+)?)\.(?:tif|tiff)$", p.name, re.IGNORECASE) \
                or re.search(r"_(\d+)\.(?:tif|tiff)$", p.name, re.IGNORECASE)
            if m:
                mask_lookup[m.group(1)] = p

    per_class = {name: [] for name in CLASS_NAMES}
    for img_path in image_paths:
        m = re.search(r"(\d+(?:_r\d+_c\d+)?)\.(?:dat|img|tif|tiff)$", img_path.name, re.IGNORECASE) \
            or re.search(r"_(\d+)\.(?:dat|img|tif|tiff)$", img_path.name, re.IGNORECASE)
        mask_path = mask_lookup.get(m.group(1)) if m else None
        if mask_path is None:
            continue
        with rasterio.open(img_path) as src:
            image = src.read().astype(np.float32)
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
        h = min(image.shape[1], mask.shape[0])
        w = min(image.shape[2], mask.shape[1])
        image, mask = image[:, :h, :w], mask[:h, :w]
        finite = np.all(np.isfinite(image), axis=0)
        for cls_idx, name in enumerate(CLASS_NAMES):
            rows, cols = np.nonzero((mask == cls_idx) & finite)
            if rows.size == 0:
                continue
            take = min(rows.size, max_pixels_per_class)
            pick = rng.choice(rows.size, size=take, replace=False)
            per_class[name].append(image[:, rows[pick], cols[pick]].T)

    return {
        name: (np.concatenate(chunks, axis=0) if chunks else None)
        for name, chunks in per_class.items()
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_mean_class_spectra(spectra, wavelengths_nm, range_nm, out_path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name in CLASS_NAMES:
        values = spectra.get(name)
        if values is None:
            continue
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        ax.plot(wavelengths_nm, mean, label=f"{name} (n={values.shape[0]})",
                color=CLASS_COLORS[name], lw=1.4)
        ax.fill_between(wavelengths_nm, mean - std, mean + std,
                        color=CLASS_COLORS[name], alpha=0.18)
    ax.axvspan(range_nm[0], range_nm[1], color="steelblue", alpha=0.25,
               label=f"Excluded water-absorption region\n({range_nm[0]}–{range_nm[1]} nm)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (scaled counts)")
    ax.set_title("Mean class reflectance spectra (±1 std) — FX10+FX17 combined stack")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_band_retention(wavelengths_nm, exclusion, out_path):
    keep_mask = np.asarray(exclusion["keep_mask"], dtype=bool)
    wl = np.asarray(wavelengths_nm)
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.2), sharex=True)
    for wavelength in wl:
        axes[0].axvline(wavelength, color="k", lw=0.5, alpha=0.5)
    axes[0].set_title(f"Experiment A — original input ({wl.size} bands)")
    for wavelength in wl[keep_mask]:
        axes[1].axvline(wavelength, color="k", lw=0.5, alpha=0.5)
    axes[1].axvspan(exclusion["range_nm"][0], exclusion["range_nm"][1],
                    color="steelblue", alpha=0.3)
    axes[1].set_title(
        f"Experiment B — reduced input ({int(keep_mask.sum())} bands, "
        f"{exclusion['num_bands_excluded']} excluded in "
        f"{exclusion['range_nm'][0]}–{exclusion['range_nm'][1]} nm)"
    )
    axes[1].set_xlabel("Wavelength (nm)")
    for ax in axes:
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_metric_comparison(metrics_a, metrics_b, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    for ax, key, label in zip(axes, ("iou", "f1"), ("IoU", "F1-score")):
        a_vals, b_vals = metrics_a[key], metrics_b[key]
        if a_vals.size == 0 or b_vals.size == 0:
            ax.set_visible(False)
            continue
        a_mean, a_std = a_vals.mean(axis=0), a_vals.std(axis=0)
        b_mean, b_std = b_vals.mean(axis=0), b_vals.std(axis=0)
        ax.bar(x - width / 2, a_mean, width, yerr=a_std, capsize=3,
               label="A: all 296 bands", color="#4878a8")
        ax.bar(x + width / 2, b_mean, width, yerr=b_std, capsize=3,
               label="B: water bands excluded", color="#c44e52")
        for i in range(len(CLASS_NAMES)):
            delta = b_mean[i] - a_mean[i]
            ax.annotate(f"Δ={delta:+.3f}", (x[i], max(a_mean[i], b_mean[i]) + 0.02),
                        ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        ax.set_title(f"Class-wise {label} (mean ± std across blocks/seeds)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def _row_normalise(cm):
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return cm / row_sums


def plot_confusion_matrices(cm_a, cm_b, out_path):
    """Confusion matrices for both experiments plus the change matrix.

    Rows = predicted class, columns = true class (matches the training
    pipeline's torchmetrics ConfusionMatrix(preds, trues) argument order).
    """
    norm_a, norm_b = _row_normalise(cm_a), _row_normalise(cm_b)
    diff = norm_b - norm_a
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    panels = [
        (norm_a, "A: all 296 bands", "Blues", (0, 1)),
        (norm_b, "B: water bands excluded", "Blues", (0, 1)),
        (diff, "Change (B − A)", "RdBu_r", (-np.abs(diff).max() or 0.01,
                                            np.abs(diff).max() or 0.01)),
    ]
    for ax, (matrix, title, cmap, (vmin, vmax)) in zip(axes, panels):
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("True class")
        ax.set_ylabel("Predicted class")
        ax.set_title(title, fontsize=10)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if abs(matrix[i, j]) > 0.5 * max(abs(vmin), abs(vmax)) else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Row-normalised confusion matrices — NPV/BE discrimination focus", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_band_correlation(spectra, wavelengths_nm, exclusion, out_path,
                          max_pixels=12000, seed=42):
    """Band-correlation matrices for the original and reduced spectral inputs."""
    chunks = [v for v in spectra.values() if v is not None]
    if not chunks:
        return False
    pixels = np.concatenate(chunks, axis=0)
    if pixels.shape[0] > max_pixels:
        rng = np.random.default_rng(seed)
        pixels = pixels[rng.choice(pixels.shape[0], size=max_pixels, replace=False)]

    keep_mask = np.asarray(exclusion["keep_mask"], dtype=bool)
    corr_full = np.corrcoef(pixels.T)
    corr_reduced = np.corrcoef(pixels[:, keep_mask].T)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, corr, title in (
        (axes[0], corr_full, f"Original input ({corr_full.shape[0]} bands)"),
        (axes[1], corr_reduced, f"Reduced input ({corr_reduced.shape[0]} bands)"),
    ):
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Band index (stack order)")
        ax.set_ylabel("Band index (stack order)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    excl = exclusion["excluded_indices_0based"]
    if excl:
        lo, hi = excl[0], excl[-1]
        for coord in (lo, hi):
            axes[0].axvline(coord, color="k", lw=0.6, ls="--")
            axes[0].axhline(coord, color="k", lw=0.6, ls="--")
    fig.suptitle("Band-correlation matrices (sampled labelled pixels)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Tables / summary
# ---------------------------------------------------------------------------

def write_delta_table(metrics_a, metrics_b, out_csv):
    lines = ["metric,class,baseline_mean,baseline_std,excluded_mean,excluded_std,delta"]
    for key, label in (("iou", "IoU"), ("f1", "F1")):
        a_vals, b_vals = metrics_a[key], metrics_b[key]
        if a_vals.size == 0 or b_vals.size == 0:
            continue
        for i, name in enumerate(CLASS_NAMES):
            lines.append(
                f"{label},{name},{a_vals[:, i].mean():.4f},{a_vals[:, i].std():.4f},"
                f"{b_vals[:, i].mean():.4f},{b_vals[:, i].std():.4f},"
                f"{b_vals[:, i].mean() - a_vals[:, i].mean():+.4f}"
            )
    lines.append(
        f"IoU,mean,{metrics_a['miou'].mean():.4f},{metrics_a['miou'].std():.4f},"
        f"{metrics_b['miou'].mean():.4f},{metrics_b['miou'].std():.4f},"
        f"{metrics_b['miou'].mean() - metrics_a['miou'].mean():+.4f}"
    )
    if metrics_a["accuracy"].size and metrics_b["accuracy"].size:
        lines.append(
            f"OverallAccuracy,all,{metrics_a['accuracy'].mean():.4f},"
            f"{metrics_a['accuracy'].std():.4f},{metrics_b['accuracy'].mean():.4f},"
            f"{metrics_b['accuracy'].std():.4f},"
            f"{metrics_b['accuracy'].mean() - metrics_a['accuracy'].mean():+.4f}"
        )
    Path(out_csv).write_text("\n".join(lines) + "\n")


def write_summary(metrics_a, metrics_b, exclusion, out_md):
    npv = CLASS_NAMES.index("NPV")
    be = CLASS_NAMES.index("BE")
    delta_iou = metrics_b["iou"].mean(axis=0) - metrics_a["iou"].mean(axis=0)

    npv_be_shift = None
    if metrics_a["confusion_matrix"] is not None and metrics_b["confusion_matrix"] is not None:
        # Fraction of true-NPV pixels predicted as BE (preds are rows, trues are columns)
        norm_a = _row_normalise(metrics_a["confusion_matrix"].T)
        norm_b = _row_normalise(metrics_b["confusion_matrix"].T)
        npv_be_shift = norm_b[npv, be] - norm_a[npv, be]

    per_run_delta = None
    if metrics_a["iou"].shape == metrics_b["iou"].shape and metrics_a["iou"].shape[0] > 1:
        per_run_delta = metrics_b["iou"] - metrics_a["iou"]

    lines = [
        "# Water-absorption band-exclusion ablation — summary",
        "",
        f"- Excluded interval: {exclusion['range_nm'][0]}–{exclusion['range_nm'][1]} nm "
        f"({exclusion['num_bands_excluded']} of {exclusion['num_bands_total']} bands)",
        f"- Excluded combined indices (0-based): {exclusion['excluded_indices_0based']}",
        f"- Runs aggregated: baseline n={metrics_a['n_runs']}, excluded n={metrics_b['n_runs']}",
        "",
        "## ΔIoU (excluded − baseline)",
        "",
    ]
    for i, name in enumerate(CLASS_NAMES):
        lines.append(f"- {name}: {delta_iou[i]:+.4f}")
    lines.append(f"- Mean IoU: {metrics_b['miou'].mean() - metrics_a['miou'].mean():+.4f}")
    if npv_be_shift is not None:
        lines += [
            "",
            "## NPV→BE confusion",
            "",
            f"- Change in fraction of true-NPV pixels predicted as BE: {npv_be_shift:+.4f} "
            "(negative = less NPV misclassified as bare earth after exclusion)",
        ]
    if per_run_delta is not None:
        signs = np.sign(per_run_delta[:, npv])
        consistent = bool(np.all(signs == signs[0]) and signs[0] != 0)
        lines += [
            "",
            "## Seed/block consistency",
            "",
            f"- NPV ΔIoU per run: {[f'{v:+.4f}' for v in per_run_delta[:, npv]]}",
            f"- Direction consistent across runs: {'yes' if consistent else 'no'}",
        ]
    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- Differences within the across-run standard deviation should be treated as",
        "  spectral redundancy rather than improvement or degradation.",
        "- Reduced input dimensionality does not by itself demonstrate decorrelation;",
        "  compare the band-correlation figures before making that claim.",
        "- Do not use spectral continuity as a justification for retaining the",
        "  interpolated wavelengths.",
    ]
    Path(out_md).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-dir", required=True,
                        help="Checkpoint/metrics dir of Experiment A (all bands)")
    parser.add_argument("--excluded-dir", required=True,
                        help="Checkpoint/metrics dir of Experiment B (water bands excluded)")
    parser.add_argument("--image-dir", default=None,
                        help="Tile folder (ENVI) for spectra/correlation figures")
    parser.add_argument("--mask-dir", default=None,
                        help="Mask folder matching --image-dir")
    parser.add_argument("--range-nm", nargs=2, type=float,
                        default=list(DEFAULT_WATER_BAND_RANGE_NM))
    parser.add_argument("--out-dir", default=None,
                        help="Output folder (default: <excluded-dir>/ablation_analysis)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir or (Path(args.excluded_dir) / "ablation_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_a = load_experiment_metrics(args.baseline_dir)
    metrics_b = load_experiment_metrics(args.excluded_dir)
    print(f"Loaded {metrics_a['n_runs']} baseline and {metrics_b['n_runs']} excluded run records.")

    # Exclusion metadata: prefer the JSON persisted during Experiment B
    exclusion = None
    wavelengths = None
    for run_dir in _run_dirs(args.excluded_dir):
        meta_path = Path(run_dir) / "water_band_exclusion.json"
        if meta_path.exists():
            with open(meta_path) as f:
                payload = json.load(f)
            exclusion = {
                "range_nm": payload["water_band_range_nm"],
                "num_bands_total": payload["num_bands_total"],
                "num_bands_excluded": payload["num_bands_excluded"],
                "num_bands_retained": payload["num_bands_retained"],
                "excluded_indices_0based": payload["excluded_indices_0based"],
                "retained_indices": payload["retained_indices_0based"],
                "keep_mask": payload["keep_mask"],
            }
            wavelengths = np.asarray(payload["all_wavelengths_nm"])
            print(f"Using exclusion metadata from {meta_path}")
            break
    if exclusion is None and args.image_dir:
        wavelengths, _ = read_wavelengths_nm(args.image_dir)
        exclusion = compute_water_band_exclusion(wavelengths, tuple(args.range_nm))
        print("Recomputed exclusion metadata from the ENVI header.")
    if exclusion is None:
        raise FileNotFoundError(
            "No water_band_exclusion.json found and no --image-dir provided; "
            "cannot build spectral figures."
        )

    # Tables and summary
    write_delta_table(metrics_a, metrics_b, out_dir / "delta_metrics.csv")
    write_summary(metrics_a, metrics_b, exclusion, out_dir / "summary.md")
    print(f"Wrote {out_dir / 'delta_metrics.csv'} and {out_dir / 'summary.md'}")

    # Figures
    plot_band_retention(wavelengths, exclusion, out_dir / "band_retention_diagram.png")
    plot_metric_comparison(metrics_a, metrics_b, out_dir / "metric_comparison.png")
    if metrics_a["confusion_matrix"] is not None and metrics_b["confusion_matrix"] is not None:
        plot_confusion_matrices(metrics_a["confusion_matrix"],
                                metrics_b["confusion_matrix"],
                                out_dir / "confusion_matrices.png")
    else:
        print("Confusion matrices unavailable in metric files; skipped that figure.")

    if args.image_dir and args.mask_dir:
        print("Sampling class spectra from tiles (this reads imagery)...")
        spectra = sample_class_spectra(args.image_dir, args.mask_dir)
        if any(v is not None for v in spectra.values()):
            plot_mean_class_spectra(spectra, wavelengths, exclusion["range_nm"],
                                    out_dir / "mean_class_spectra.png")
            plot_band_correlation(spectra, wavelengths, exclusion,
                                  out_dir / "band_correlation.png")
        else:
            print("No labelled pixels sampled; spectra/correlation figures skipped.")
    else:
        print("--image-dir/--mask-dir not given; spectra and correlation figures skipped.")

    print(f"Analysis complete. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
