#%%
import argparse
import os
import re

import fiona
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from scipy.stats import t


DEFAULT_RASTER_PATH = (
    "/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001/inputs/predictors/"
    "tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_608grid/"
    "tiles_multispectral_25.dat"
)
DEFAULT_MASK_PATH = (
    "/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001/inputs/masks/"
    "tiles_3070/raw/fvc_class/annotation_shp/mask_fvc_3070.25.shp"
)
DEFAULT_OUTPUT_DIR = (
    "/home/laura/Documents/code/fvc_function/phase_2_reference_data/"
    "step_2_fvc_classes_combined"
)

CLASS_LABELS = {0: "BE", 1: "NPV", 2: "PV", 3: "SI", 4: "WI"}
CLASS_COLORS = {
    "BE": "#dae22f",
    "NPV": "#6332ea",
    "PV": "#e346ee",
    "SI": "#6da4d4",
    "WI": "#68e8d3",
}


# Multispectral highlighted wavelengths in nm.
FALLBACK_WAVELENGTHS = [475.0, 560.0, 668.0, 717.0, 842.0]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot mean spectral reflectance per class with 95% confidence intervals "
            "shown as triangle markers for a single tile (raster + shapefile mask)."
        )
    )
    parser.add_argument("--raster-path", default=DEFAULT_RASTER_PATH, help="Input ENVI raster (.dat).")
    parser.add_argument("--mask-path", default=DEFAULT_MASK_PATH, help="Input class shapefile (.shp).")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save outputs.")
    parser.add_argument(
        "--class-field",
        default="class",
        help="Shapefile attribute field containing class values (default: class).",
    )
    parser.add_argument(
        "--all-touched",
        action="store_true",
        help="Rasterize polygons with all_touched=True.",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=10000.0,
        help="Scale factor for integer reflectance values when auto-scaling triggers.",
    )
    parser.add_argument(
        "--disable-auto-scale",
        action="store_true",
        help="Disable automatic conversion from int reflectance (e.g. /10000).",
    )
    return parser.parse_args()


def parse_envi_wavelengths(src, fallback_wavelengths):
    tags = src.tags(ns="ENVI")
    wavelength_text = tags.get("wavelength", "")
    if not wavelength_text:
        return fallback_wavelengths[: src.count]

    tokens = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", wavelength_text)
    values = [float(tok) for tok in tokens]
    if len(values) >= src.count:
        return values[: src.count]
    return fallback_wavelengths[: src.count]


def class_name_to_id(value):
    if value is None:
        return None

    if isinstance(value, (int, np.integer)):
        class_id = int(value)
        return class_id if class_id in CLASS_LABELS else None

    if isinstance(value, float) and np.isfinite(value):
        class_id = int(value)
        return class_id if class_id in CLASS_LABELS else None

    label = str(value).strip().lower()
    mapping = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "be": 0,
        "npv": 1,
        "pv": 2,
        "si": 3,
        "wi": 4,
    }
    return mapping.get(label)


def resolve_class_field(feature_properties, preferred_field):
    if preferred_field in feature_properties:
        return preferred_field

    candidates = ["class", "Class", "label", "Label", "fvc_class", "class_name"]
    for candidate in candidates:
        if candidate in feature_properties:
            return candidate
    raise KeyError(
        f"Could not find class field. Tried '{preferred_field}' and {candidates}. "
        f"Available fields: {list(feature_properties.keys())}"
    )


def load_class_geometries(mask_path, class_field, raster_crs):
    class_geometries = {class_id: [] for class_id in CLASS_LABELS}

    with fiona.open(mask_path, "r") as src_vec:
        vector_crs = src_vec.crs_wkt or src_vec.crs
        first_feature = next(iter(src_vec), None)
        if first_feature is None:
            raise ValueError(f"No features found in shapefile: {mask_path}")

        resolved_field = resolve_class_field(first_feature["properties"], class_field)

        # Re-open so we can iterate all features after peeking.
        with fiona.open(mask_path, "r") as src_vec_all:
            for feat in src_vec_all:
                geom = feat.get("geometry")
                if geom is None:
                    continue

                class_id = class_name_to_id(feat["properties"].get(resolved_field))
                if class_id is None:
                    continue

                if vector_crs and raster_crs and str(vector_crs) != str(raster_crs):
                    geom = transform_geom(vector_crs, raster_crs, geom)
                class_geometries[class_id].append(geom)

    return class_geometries


def maybe_scale_reflectance(bands, disable_auto_scale, scale_factor):
    if disable_auto_scale:
        return bands

    finite = bands[np.isfinite(bands)]
    if finite.size == 0:
        return bands

    # Typical reflectance should be in ~0-1. If values are very large, scale down.
    if np.nanpercentile(finite, 99) > 2.0:
        return bands / scale_factor
    return bands


def compute_class_stats(bands, class_mask, confidence_level=0.95):
    means = []
    cis = []
    counts = []

    for band_idx in range(bands.shape[0]):
        band_vals = bands[band_idx]
        vals = band_vals[class_mask & np.isfinite(band_vals)]
        n = vals.size
        counts.append(int(n))

        if n == 0:
            means.append(np.nan)
            cis.append(np.nan)
            continue

        mean = float(np.nanmean(vals))
        means.append(mean)

        if n < 2:
            cis.append(np.nan)
            continue

        std = float(np.nanstd(vals, ddof=1))
        tcrit = float(t.ppf((1.0 + confidence_level) / 2.0, df=n - 1))
        ci = tcrit * (std / np.sqrt(n))
        cis.append(float(ci))

    return np.array(means), np.array(cis), np.array(counts)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with rasterio.open(args.raster_path) as src:
        bands = src.read(out_dtype="float32")
        nodata = src.nodata
        if nodata is not None:
            bands[bands == nodata] = np.nan

        bands = maybe_scale_reflectance(
            bands, disable_auto_scale=args.disable_auto_scale, scale_factor=args.scale_factor
        )

        wavelengths = parse_envi_wavelengths(src, FALLBACK_WAVELENGTHS)
        out_shape = (src.height, src.width)
        transform = src.transform
        raster_crs = src.crs

    class_geometries = load_class_geometries(args.mask_path, args.class_field, raster_crs)

    stats_rows = []
    mean_reflectance = {}
    confidence_intervals = {}

    for class_id, class_name in CLASS_LABELS.items():
        geoms = class_geometries[class_id]
        if not geoms:
            print(f"Class {class_name}: no geometries found in mask.")
            continue

        class_mask = rasterize(
            [(geom, 1) for geom in geoms],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            all_touched=args.all_touched,
            dtype=np.uint8,
        ).astype(bool)

        means, cis, counts = compute_class_stats(bands, class_mask, confidence_level=0.95)
        mean_reflectance[class_name] = means
        confidence_intervals[class_name] = cis

        for wl, mean, ci, n in zip(wavelengths, means, cis, counts):
            stats_rows.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "wavelength_nm": float(wl),
                    "mean_reflectance": float(mean) if np.isfinite(mean) else np.nan,
                    "ci95": float(ci) if np.isfinite(ci) else np.nan,
                    "pixel_count": int(n),
                }
            )

    if not mean_reflectance:
        raise RuntimeError("No class statistics were computed. Check mask class values and class field.")

    fig, ax = plt.subplots(figsize=(12, 8))

    for wl in wavelengths:
        ax.axvline(wl, linestyle="--", linewidth=0.8, color="#d9d9d9", alpha=0.7, zorder=0)

    for class_name in [CLASS_LABELS[k] for k in sorted(CLASS_LABELS.keys())]:
        if class_name not in mean_reflectance:
            continue

        color = CLASS_COLORS[class_name]
        means = mean_reflectance[class_name]
        cis = confidence_intervals[class_name]

        ax.plot(wavelengths, means, color=color, linewidth=2.2, marker="o", label=class_name)

        finite_ci = np.isfinite(cis)
        if np.any(finite_ci):
            ax.errorbar(
                np.array(wavelengths)[finite_ci],
                means[finite_ci],
                yerr=cis[finite_ci],
                fmt="none",
                ecolor=color,
                elinewidth=1.1,
                alpha=0.75,
                capsize=0,
            )
            ax.scatter(
                np.array(wavelengths)[finite_ci],
                (means + cis)[finite_ci],
                marker="^",
                s=54,
                facecolors="none",
                edgecolors=color,
                linewidths=1.3,
                zorder=4,
            )
            ax.scatter(
                np.array(wavelengths)[finite_ci],
                (means - cis)[finite_ci],
                marker="v",
                s=54,
                facecolors="none",
                edgecolors=color,
                linewidths=1.3,
                zorder=4,
            )

    ax.set_xticks(wavelengths)
    ax.set_xticklabels([f"{int(round(wl))}" for wl in wavelengths])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("Tile 25: Mean Spectral Reflectance with 95% CI Triangles")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Class", loc="upper left")
    fig.tight_layout()

    plot_path = os.path.join(args.output_dir, "tile25_mean_reflectance_ci_triangles.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    csv_path = os.path.join(args.output_dir, "tile25_reflectance_stats_ci95.csv")
    import csv

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "wavelength_nm", "mean_reflectance", "ci95", "pixel_count"],
        )
        writer.writeheader()
        writer.writerows(stats_rows)

    print(f"Saved plot: {plot_path}")
    print(f"Saved stats: {csv_path}")


if __name__ == "__main__":
    main()

# %%
