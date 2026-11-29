#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FX17 long-wavelength spectral-quality analysis (no CNN retraining).

Addresses the examiner's comment that NPV has a prominent absorption feature
centred near 1725 nm whose expression extends into 1670–1700 nm, and that the
FX17's longest wavelengths (beyond the 1604.13 nm modelling cutoff) may carry
usable NPV signal that band averaging could de-noise.

Steps implemented:
  1. Export actual FX17 spectra for PV, NPV and BE from labelled pixels,
     keeping tiles/regions separate so between-sample variability is honest.
  2. Compare the long-wave region (default 1500–1719 nm): per-class mean
     reflectance ± variability, spectral smoothness (roughness and local SNR),
     with the 1670–1700 nm window and the 1604.13 nm modelling cutoff marked.
  3. Band averaging within the highlight window: average k neighbouring bands
     (k = 1, 2, 4, ...) and test whether between-sample variation decreases
     while NPV–BE separability (Cohen's d) remains detectable.

The input must be ENVI/GeoTIFF rasters whose headers contain wavelengths —
ideally the *full-range* FX17 reflectance (bands beyond 1604 nm included).
When run on the trimmed 296-band product, the analysis stops at 1604.13 nm
and says so explicitly.

Usage:
  python fx17_longwave_spectral_analysis.py \
      --image-dir /path/to/envi_tiles --mask-dir /path/to/masks \
      [--range-nm 1500 1719] [--highlight-nm 1670 1700] \
      [--cutoff-nm 1604.13] [--avg-windows 2,4,8] [--out-dir OUT]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

# Keep the notebook-friendly backend when running under Jupyter; headless Agg otherwise.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavelength_band_selection import read_wavelengths_nm

CLASS_NAMES = ["BE", "NPV", "PV"]
CLASS_COLORS = {"BE": "#b08b53", "NPV": "#d4a017", "PV": "#2e8b57"}


# ---------------------------------------------------------------------------
# Sampling (per-region class spectra)
# ---------------------------------------------------------------------------

def _tile_key(name):
    m = re.search(r"(\d+(?:_r\d+_c\d+)?)\.(?:dat|img|tif|tiff)$", name, re.IGNORECASE)
    return m.group(1) if m else None


def sample_region_spectra(image_dir, mask_dir, max_tiles=20,
                          max_pixels_per_class=3000, seed=42, mosaic=None):
    """
    Sample labelled spectra, returning per-region (per-tile) arrays:
      {class: [ (tile_id, pixels[n, bands]) , ... ]}

    If ``mosaic`` is given, spectra are read from that single georeferenced
    raster through the bounds of each mask tile (each mask tile = one region);
    otherwise images are paired with masks by tile ID from ``image_dir``.
    """
    import rasterio
    from rasterio.windows import from_bounds

    rng = np.random.default_rng(seed)

    mask_paths = sorted(
        p for p in Path(mask_dir).iterdir()
        if p.suffix.lower() in {".tif", ".tiff"} and _tile_key(p.name)
    )

    per_class = {name: [] for name in CLASS_NAMES}

    if mosaic is not None:
        with rasterio.open(mosaic) as src:
            nodata = src.nodata
            used = 0
            for mask_path in mask_paths:
                if used >= max_tiles:
                    break
                with rasterio.open(mask_path) as msrc:
                    mask = msrc.read(1)
                    bounds = msrc.bounds
                try:
                    window = from_bounds(*bounds, src.transform)
                except Exception:
                    continue
                image = src.read(window=window, boundless=True,
                                 fill_value=nodata if nodata is not None else 0)
                image = image.astype(np.float32)
                h = min(image.shape[1], mask.shape[0])
                w = min(image.shape[2], mask.shape[1])
                image, mask_c = image[:, :h, :w], mask[:h, :w]
                valid = np.all(np.isfinite(image), axis=0)
                if nodata is not None:
                    valid &= ~np.all(image == nodata, axis=0)
                got_any = False
                for cls_idx, name in enumerate(CLASS_NAMES):
                    rows, cols = np.nonzero((mask_c == cls_idx) & valid)
                    if rows.size < 10:
                        continue
                    take = min(rows.size, max_pixels_per_class)
                    pick = rng.choice(rows.size, size=take, replace=False)
                    per_class[name].append(
                        (_tile_key(mask_path.name), image[:, rows[pick], cols[pick]].T)
                    )
                    got_any = True
                if got_any:
                    used += 1
        return per_class

    image_paths = sorted(
        p for p in Path(image_dir).iterdir()
        if p.suffix.lower() in {".dat", ".img", ".tif", ".tiff"}
    )[:max_tiles]

    mask_lookup = {_tile_key(p.name): p for p in mask_paths}

    for img_path in image_paths:
        key = _tile_key(img_path.name)
        mask_path = mask_lookup.get(key)
        if mask_path is None:
            continue
        with rasterio.open(img_path) as src:
            image = src.read().astype(np.float32)
            img_nodata = src.nodata
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
        h = min(image.shape[1], mask.shape[0])
        w = min(image.shape[2], mask.shape[1])
        image, mask = image[:, :h, :w], mask[:h, :w]
        valid = np.all(np.isfinite(image), axis=0)
        if img_nodata is not None:
            valid &= ~np.all(image == img_nodata, axis=0)
        for cls_idx, name in enumerate(CLASS_NAMES):
            rows, cols = np.nonzero((mask == cls_idx) & valid)
            if rows.size < 10:
                continue
            take = min(rows.size, max_pixels_per_class)
            pick = rng.choice(rows.size, size=take, replace=False)
            per_class[name].append((key, image[:, rows[pick], cols[pick]].T))
    return per_class


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def region_mean_matrix(entries, band_slice):
    """Stack per-region mean spectra → array [n_regions, n_bands]."""
    return np.array([pix[:, band_slice].mean(axis=0) for _, pix in entries])


def roughness(spectra_regions):
    """Mean |second difference| of region-mean spectra (per band interior)."""
    second_diff = np.abs(np.diff(spectra_regions, n=2, axis=1))
    return second_diff.mean(axis=0)


def local_snr(spectra_regions, window=5):
    """Mean / detrended-std in a moving window along wavelength, averaged over regions."""
    n_regions, n_bands = spectra_regions.shape
    half = window // 2
    snr = np.full(n_bands, np.nan)
    for b in range(half, n_bands - half):
        seg = spectra_regions[:, b - half:b + half + 1]
        x = np.arange(seg.shape[1])
        resid = []
        for row in seg:
            coeffs = np.polyfit(x, row, 1)
            resid.append(row - np.polyval(coeffs, x))
        resid = np.asarray(resid)
        noise = resid.std()
        snr[b] = seg.mean() / noise if noise > 0 else np.nan
    return snr


def cohens_d(a, b):
    """Cohen's d with pooled std (a, b: 1-D samples)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan


def average_adjacent(values, k):
    """Average groups of k adjacent bands along the last axis (drop remainder)."""
    n = values.shape[-1] // k * k
    trimmed = values[..., :n]
    return trimmed.reshape(*values.shape[:-1], n // k, k).mean(axis=-1)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", default=None,
                        help="Folder of ENVI tiles paired to masks by tile ID")
    parser.add_argument("--mosaic", default=None,
                        help="Single georeferenced full-range FX17 raster; spectra "
                             "are sampled through the georeferenced mask tiles")
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--range-nm", nargs=2, type=float, default=[1500.0, 1719.0])
    parser.add_argument("--highlight-nm", nargs=2, type=float, default=[1670.0, 1700.0])
    parser.add_argument("--cutoff-nm", type=float, default=1604.13,
                        help="Existing modelling cutoff to mark on figures")
    parser.add_argument("--avg-windows", default="2,4,8",
                        help="Comma-separated band-averaging window sizes")
    parser.add_argument("--max-tiles", type=int, default=20)
    parser.add_argument("--out-dir", default="fx17_longwave_analysis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.image_dir and not args.mosaic:
        raise SystemExit("Provide --image-dir (tile mode) or --mosaic (mosaic mode).")

    wavelengths, info = read_wavelengths_nm(args.mosaic or args.image_dir)
    lo, hi = args.range_nm
    band_idx = np.flatnonzero((wavelengths >= lo) & (wavelengths <= hi))
    if band_idx.size == 0:
        raise SystemExit(
            f"No bands found in {lo}-{hi} nm. This product's wavelengths end at "
            f"{wavelengths.max():.2f} nm — provide the full-range FX17 reflectance."
        )
    wl = wavelengths[band_idx]
    band_slice = slice(band_idx[0], band_idx[-1] + 1)

    max_wl = wavelengths.max()
    covers_highlight = max_wl >= args.highlight_nm[0]
    print(f"Header: {info['hdr_path']}")
    print(f"Analysis bands: {band_idx.size} in {wl.min():.2f}-{wl.max():.2f} nm "
          f"(product maximum {max_wl:.2f} nm)")
    if not covers_highlight:
        print(f"⚠️ Product does not reach the {args.highlight_nm[0]:.0f}-"
              f"{args.highlight_nm[1]:.0f} nm window; Step 3 band averaging will "
              "use the longest available bands instead and the summary will flag this.")

    print("Sampling labelled spectra per region (Step 1)...")
    per_class = sample_region_spectra(args.image_dir, args.mask_dir,
                                      max_tiles=args.max_tiles, mosaic=args.mosaic)
    for name in CLASS_NAMES:
        n_regions = len(per_class[name])
        n_pixels = sum(p.shape[0] for _, p in per_class[name])
        print(f"  {name}: {n_regions} regions, {n_pixels} pixels")
        if n_regions < 2:
            print(f"  ⚠️ Fewer than 2 regions for {name}; variability estimates weak.")

    # ---------------- Step 2: spectra, variability, smoothness ----------------
    region_means = {
        name: region_mean_matrix(per_class[name], band_slice)
        for name in CLASS_NAMES if per_class[name]
    }

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    for name, matrix in region_means.items():
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        axes[0].plot(wl, mean, color=CLASS_COLORS[name], lw=1.5,
                     label=f"{name} ({matrix.shape[0]} regions)")
        axes[0].fill_between(wl, mean - std, mean + std,
                             color=CLASS_COLORS[name], alpha=0.2)
        for row in matrix:
            axes[0].plot(wl, row, color=CLASS_COLORS[name], lw=0.4, alpha=0.35)
    axes[0].set_ylabel("Reflectance (scaled counts)")
    axes[0].set_title("Step 2 — FX17 long-wave spectra: region means (thin) and "
                      "class mean ±1 std (thick)")

    for name, matrix in region_means.items():
        axes[1].plot(wl[1:-1], roughness(matrix), color=CLASS_COLORS[name],
                     lw=1.2, label=name)
    axes[1].set_ylabel("Roughness |Δ²reflectance|")
    axes[1].set_title("Spectral smoothness (lower = smoother)")

    for name, matrix in region_means.items():
        axes[2].plot(wl, local_snr(matrix), color=CLASS_COLORS[name], lw=1.2, label=name)
    axes[2].set_ylabel("Local SNR (5-band window)")
    axes[2].set_xlabel("Wavelength (nm)")
    axes[2].set_title("Local signal-to-noise (detrended)")

    for ax in axes:
        ax.axvline(args.cutoff_nm, color="k", ls="--", lw=1,
                   label=f"modelling cutoff {args.cutoff_nm} nm")
        if covers_highlight:
            ax.axvspan(args.highlight_nm[0], min(args.highlight_nm[1], wl.max()),
                       color="purple", alpha=0.12)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fx17_longwave_spectra_smoothness.png", dpi=250)
    plt.close(fig)

    # ---------------- Step 3: band averaging vs separability ----------------
    if covers_highlight:
        hl_lo, hl_hi = args.highlight_nm
    else:
        # Fall back to the longest available ~30 nm window
        hl_hi = float(wl.max())
        hl_lo = hl_hi - (args.highlight_nm[1] - args.highlight_nm[0])
    hl_idx_rel = np.flatnonzero((wl >= hl_lo) & (wl <= hl_hi))

    rows = ["window_nm,avg_k,n_bands,comparison,cohens_d_regionlevel,"
            "between_region_std_NPV,between_region_std_BE"]
    fig, ax = plt.subplots(figsize=(9, 5))
    windows = [1] + [int(k) for k in args.avg_windows.split(",") if k.strip()]
    offsets = np.linspace(-0.25, 0.25, len(windows))
    for k, off in zip(windows, offsets):
        d_values = []
        npv = region_means.get("NPV")
        be = region_means.get("BE")
        if npv is None or be is None or hl_idx_rel.size < k:
            continue
        npv_avg = average_adjacent(npv[:, hl_idx_rel], k)
        be_avg = average_adjacent(be[:, hl_idx_rel], k)
        for b in range(npv_avg.shape[1]):
            d_values.append(cohens_d(npv_avg[:, b], be_avg[:, b]))
        d_values = np.asarray(d_values, dtype=float)
        ax.bar(np.arange(len(d_values)) + off, d_values, width=0.5 / len(windows),
               label=f"avg k={k} ({len(d_values)} bands)")
        rows.append(
            f"{hl_lo:.1f}-{hl_hi:.1f},{k},{len(d_values)},NPV_vs_BE,"
            f"{np.nanmean(np.abs(d_values)):.3f},"
            f"{npv_avg.std(axis=0).mean():.3f},{be_avg.std(axis=0).mean():.3f}"
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel(f"Averaged band index within {hl_lo:.0f}-{hl_hi:.0f} nm")
    ax.set_ylabel("Cohen's d (NPV − BE, region level)")
    title_extra = "" if covers_highlight else "  [fallback window: product ends before 1670 nm]"
    ax.set_title(f"Step 3 — NPV–BE separability vs band averaging{title_extra}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fx17_band_averaging_separability.png", dpi=250)
    plt.close(fig)

    (out_dir / "band_averaging_separability.csv").write_text("\n".join(rows) + "\n")

    # ---------------- Summary ----------------
    lines = [
        "# FX17 long-wavelength spectral-quality analysis",
        "",
        f"- Product: {info['hdr_path']}",
        f"- Analysed range: {wl.min():.2f}-{wl.max():.2f} nm "
        f"({band_idx.size} bands); modelling cutoff {args.cutoff_nm} nm",
        f"- Target window: {args.highlight_nm[0]:.0f}-{args.highlight_nm[1]:.0f} nm "
        f"(NPV ~1725 nm lignocellulose feature shoulder)",
        "",
    ]
    if not covers_highlight:
        lines += [
            f"**⚠️ This product ends at {max_wl:.2f} nm — it does not contain the "
            f"{args.highlight_nm[0]:.0f}-{args.highlight_nm[1]:.0f} nm window.** "
            "Step 3 used the longest available bands as a fallback. To answer the "
            "examiner's question directly, rerun this script on the full-range "
            "FX17 reflectance (bands beyond the 1604.13 nm trim).",
            "",
        ]
    for name, matrix in region_means.items():
        lines.append(f"- {name}: {matrix.shape[0]} independent regions sampled")
    lines += [
        "",
        "Interpretation notes:",
        "- Compare roughness/SNR beyond vs below the cutoff: rising roughness and",
        "  falling SNR quantify why the longest wavelengths were trimmed.",
        "- If band averaging reduces between-region std while region-level |d|",
        "  (NPV vs BE) stays or grows, the 1670-1700 nm range carries usable,",
        "  de-noisable NPV signal; if |d| collapses, the trim is well justified.",
        "- Region-level statistics (per-tile means) avoid pseudo-replication from",
        "  spatially autocorrelated pixels.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

    print(f"Done. Outputs in {out_dir}/ "
          "(fx17_longwave_spectra_smoothness.png, fx17_band_averaging_separability.png, "
          "band_averaging_separability.csv, summary.md)")


if __name__ == "__main__":
    main()
