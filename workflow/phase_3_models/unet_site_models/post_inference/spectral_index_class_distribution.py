#!/usr/bin/env python3
"""Class-wise spectral-index distributions from FVC prediction tiles.

This implements the post-inference workflow:
  1. read predicted FVC classes from inference_outputs/<tile>/stitched_prediction.tif
  2. read the matching original reflectance cube from the predictor tile folder
  3. calculate spectral indices from reflectance bands
  4. summarize each index by predicted class within each tile
  5. write CSV summaries and boxplots using tiles as replicates
"""

from __future__ import annotations

import argparse
import math
import re
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt


DEFAULT_MODEL_DIR = Path(
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium/"
    "FX10_FX17_215_trim_aug_spec_transformer_weights_s152"
)
DEFAULT_PREDICTOR_DIR = Path(
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/"
    "tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px"
)

CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}
CLASS_COLORS = {"BE": "#8c6d31", "NPV": "#c17f1a", "PV": "#2f7d32"}
NODATA_CLASS = 255
PREDICTION_CLASS_IDS = np.array(sorted(CLASS_NAMES), dtype=np.uint8)

DEFAULT_PREDICTION_GLOB = "inference_tile*/tiles_hyperspectral_*_wholesrc304_*_prediction.tif"
TILE_STEM_RE = re.compile(r"^(tiles_hyperspectral_\d+)")

INDEX_DEFINITIONS = {
    "NDVI": {"red": 668.0, "nir": 842.0},
    "kNDVI": {"red": 668.0, "nir": 842.0},
    "NDRE": {"red_edge": 717.0, "nir": 842.0},
    "PSRI": {"red": 668.0, "green": 560.0, "nir": 842.0},
    "NDMI": {"nir": 861.0, "swir": 1597.0},
    "MSI": {"nir": 861.0, "swir": 1597.0},
    "BSI": {"blue": 480.0, "red": 668.0, "nir": 861.0, "swir": 1597.0},
}

NDVI_VARIANT_CHOICES = ("kndvi", "ndvi", "both")
DEFAULT_NDVI_VARIANT = "kndvi"

INDEX_PLOT_LABELS = {
    "NDVI": "Greenness / PV activity (NDVI)",
    "kNDVI": "Greenness / PV activity (kernel NDVI, tanh(NDVI^2))",
    "NDRE": "Red-edge / chlorophyll-sensitive response",
    "PSRI": "Pigment transition / senescence proxy",
    "MSI": "Moisture stress / dry-material influence",
    "BSI": "Bare substrate / soil background",
}


def plot_index_names(ndvi_variant: str) -> tuple[str, ...]:
    variant = (ndvi_variant or DEFAULT_NDVI_VARIANT).lower()
    if variant not in NDVI_VARIANT_CHOICES:
        raise ValueError(f"Unsupported ndvi-variant: {ndvi_variant!r}. Choose from {NDVI_VARIANT_CHOICES}.")
    if variant == "ndvi":
        head: tuple[str, ...] = ("NDVI",)
    elif variant == "kndvi":
        head = ("kNDVI",)
    else:
        head = ("NDVI", "kNDVI")
    return head + ("NDRE", "PSRI", "MSI", "BSI")


# Default plotted index list (used when no CLI override is supplied).
PLOT_INDEX_NAMES = plot_index_names(DEFAULT_NDVI_VARIANT)


def _extract_envi_list(header_text: str, key: str) -> list[str]:
    match = re.search(rf"(?is)^\s*{re.escape(key)}\s*=\s*\{{(.*?)\}}", header_text, flags=re.M)
    if not match:
        return []
    return [item.strip() for item in re.split(r",|\n", match.group(1)) if item.strip()]


def _parse_wavelength_from_text(value: str) -> float | None:
    parenthesized = re.search(
        r"\(([-+]?\d+(?:\.\d+)?)\s*(?:nanometres|nanometers|nm)\)",
        value,
        flags=re.I,
    )
    if parenthesized:
        return float(parenthesized.group(1))

    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", value)
    if not numbers:
        return None
    return float(numbers[-1])


def read_wavelengths(tile_path: Path, band_count: int) -> np.ndarray:
    header_path = tile_path.with_suffix(".hdr")
    if header_path.exists():
        header_text = header_path.read_text(errors="ignore")

        wavelength_values = _extract_envi_list(header_text, "wavelength")
        wavelengths = []
        for value in wavelength_values:
            parsed = _parse_wavelength_from_text(value)
            if parsed is not None:
                wavelengths.append(parsed)
        if len(wavelengths) == band_count:
            return np.asarray(wavelengths, dtype=np.float32)

        band_names = _extract_envi_list(header_text, "band names")
        wavelengths = []
        for value in band_names:
            parsed = _parse_wavelength_from_text(value)
            if parsed is not None:
                wavelengths.append(parsed)
        if len(wavelengths) == band_count:
            return np.asarray(wavelengths, dtype=np.float32)

    with rasterio.open(tile_path) as src:
        wavelengths = []
        for description in src.descriptions:
            parsed = _parse_wavelength_from_text(description or "")
            if parsed is not None:
                wavelengths.append(parsed)
        if len(wavelengths) == band_count:
            return np.asarray(wavelengths, dtype=np.float32)

    raise ValueError(f"Could not read {band_count} wavelengths for {tile_path}")


def nearest_band(wavelengths: np.ndarray, target_nm: float) -> tuple[int, float]:
    index = int(np.argmin(np.abs(wavelengths - float(target_nm))))
    return index + 1, float(wavelengths[index])


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.full(numerator.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-8)
    out[valid] = numerator[valid] / denominator[valid]
    return out


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return safe_divide(a - b, a + b)


def discover_prediction_tiles(prediction_dir: Path, glob_pattern: str = DEFAULT_PREDICTION_GLOB) -> list[Path]:
    return sorted(prediction_dir.glob(glob_pattern))


def tile_stem_from_prediction(prediction_path: Path) -> str:
    match = TILE_STEM_RE.match(prediction_path.name)
    if match:
        return match.group(1)
    return prediction_path.parent.name


def stitch_patch_predictions(
    prediction_dir: Path,
    tile_stem: str,
    source_shape: tuple[int, int],
    predictor_profile: dict,
) -> tuple[np.ndarray, dict, list[Path]] | None:
    patch_re = re.compile(rf"^{re.escape(tile_stem)}_r(\d+)_c(\d+)_.*_prediction\.tif$")
    patch_jobs = []
    for path in sorted(prediction_dir.glob(f"{tile_stem}_r*_c*_*_prediction.tif")):
        match = patch_re.match(path.name)
        if not match:
            continue
        patch_jobs.append((int(match.group(1)), int(match.group(2)), path))
    if not patch_jobs:
        return None

    with rasterio.open(patch_jobs[0][2]) as src:
        patch_shape = (src.height, src.width)
    if patch_shape[0] != patch_shape[1]:
        raise ValueError(f"Patch prediction shape is not square for {tile_stem}: {patch_shape}")
    patch_size = patch_shape[0]
    grid_rows = max(row for row, _, _ in patch_jobs) + 1
    grid_cols = max(col for _, col, _ in patch_jobs) + 1
    if grid_rows != grid_cols:
        raise ValueError(f"Patch prediction grid is not square for {tile_stem}: {grid_rows}x{grid_cols}")
    grid_n = grid_rows
    if grid_n == 1:
        row_starts = [0]
        col_starts = [0]
    else:
        row_stride = (source_shape[0] - patch_size) / float(grid_n - 1)
        col_stride = (source_shape[1] - patch_size) / float(grid_n - 1)
        if not np.isclose(row_stride, round(row_stride)) or not np.isclose(col_stride, round(col_stride)):
            raise ValueError(
                f"Cannot infer integer patch stride for {tile_stem}: "
                f"source={source_shape}, patch={patch_shape}, grid={grid_n}"
            )
        row_starts = [int(round(row_stride * idx)) for idx in range(grid_n)]
        col_starts = [int(round(col_stride * idx)) for idx in range(grid_n)]

    votes = np.zeros((len(PREDICTION_CLASS_IDS), source_shape[0], source_shape[1]), dtype=np.uint16)
    class_to_index = {int(class_id): index for index, class_id in enumerate(PREDICTION_CLASS_IDS.tolist())}
    for row_idx, col_idx, path in patch_jobs:
        with rasterio.open(path) as src:
            patch = src.read(1)
        if patch.shape != patch_shape:
            raise ValueError(f"Patch prediction shape mismatch for {path}: {patch.shape} vs {patch_shape}")
        row_start = row_starts[row_idx]
        col_start = col_starts[col_idx]
        row_slice = slice(row_start, row_start + patch_size)
        col_slice = slice(col_start, col_start + patch_size)
        for class_id in PREDICTION_CLASS_IDS.tolist():
            votes[class_to_index[int(class_id)], row_slice, col_slice] += (patch == class_id).astype(np.uint16)

    vote_totals = votes.sum(axis=0)
    stitched = np.full(source_shape, NODATA_CLASS, dtype=np.uint8)
    has_votes = vote_totals > 0
    stitched[has_votes] = PREDICTION_CLASS_IDS[np.argmax(votes[:, has_votes], axis=0)]
    prediction_profile = predictor_profile.copy()
    prediction_profile.update(count=1, dtype="uint8", nodata=NODATA_CLASS)
    return stitched, prediction_profile, [path for _, _, path in patch_jobs]


def load_prediction_for_tile(
    prediction_path: Path,
    tile_stem: str,
    source_shape: tuple[int, int],
    predictor_profile: dict,
) -> tuple[np.ndarray, dict, str]:
    stitched = stitch_patch_predictions(prediction_path.parent, tile_stem, source_shape, predictor_profile)
    if stitched is not None:
        prediction, profile, patches = stitched
        return prediction, profile, f"stitched {len(patches)} patch predictions from {prediction_path.parent}"

    with rasterio.open(prediction_path) as src:
        prediction = src.read(1)
        prediction_profile = src.profile.copy()
    return prediction, prediction_profile, str(prediction_path)


def find_predictor_tile(predictor_dir: Path, tile_stem: str) -> Path:
    for suffix in (".dat", ".tif", ".tiff"):
        candidate = predictor_dir / f"{tile_stem}{suffix}"
        if candidate.exists():
            return candidate
    matches = sorted(predictor_dir.glob(f"{tile_stem}.*"))
    matches = [p for p in matches if p.suffix.lower() in (".dat", ".tif", ".tiff")]
    if matches:
        return matches[0]
    patches: list[Path] = []
    for ext in (".dat", ".tif", ".tiff"):
        patches.extend(sorted(predictor_dir.glob(f"{tile_stem}_*{ext}")))
    patches = [p for p in patches if p.suffix.lower() in (".dat", ".tif", ".tiff")]
    if patches:
        return _build_patch_vrt(tile_stem, patches)
    raise FileNotFoundError(f"No predictor tile found for {tile_stem} in {predictor_dir}")


def find_mask_tile(mask_dir: Path | None, tile_stem: str) -> Path | None:
    """Locate the reference-mask raster matching ``tile_stem``.

    Accepts both single-file (``<stem>.tif``) and patch-grid layouts where
    mask files are named ``mask_<stem>_rRR_cCC.tif``. Returns ``None`` if
    nothing is found so callers can treat the mask as optional.
    """
    if mask_dir is None or not mask_dir.exists():
        return None
    suffixes = (".tif", ".tiff", ".dat")
    prefixes = ("", "mask_")
    for prefix in prefixes:
        for suffix in suffixes:
            candidate = mask_dir / f"{prefix}{tile_stem}{suffix}"
            if candidate.exists():
                return candidate
    for prefix in prefixes:
        patches: list[Path] = []
        for ext in suffixes:
            patches.extend(sorted(mask_dir.glob(f"{prefix}{tile_stem}_*{ext}")))
        patches = [p for p in patches if p.suffix.lower() in suffixes]
        if patches:
            return _build_patch_vrt(f"{tile_stem}__mask", patches)
    return None


_VRT_CACHE_DIR: Path | None = None


def _build_patch_vrt(tile_stem: str, patches: list[Path]) -> Path:
    """Mosaic patch-grid predictor files into a VRT and return its path.

    A sibling ``.hdr`` is copied from the first patch so the ENVI wavelengths
    can be discovered by ``read_wavelengths``.
    """
    from osgeo import gdal

    global _VRT_CACHE_DIR
    if _VRT_CACHE_DIR is None:
        _VRT_CACHE_DIR = Path(tempfile.mkdtemp(prefix="spectral_idx_vrt_"))
    vrt_path = _VRT_CACHE_DIR / f"{tile_stem}.vrt"
    ds = gdal.BuildVRT(str(vrt_path), [str(p) for p in patches])
    if ds is None:
        raise RuntimeError(f"gdal.BuildVRT failed for {tile_stem} from {patches}")
    ds = None  # flush/close
    hdr_src = patches[0].with_suffix(".hdr")
    if hdr_src.exists():
        vrt_path.with_suffix(".hdr").write_text(hdr_src.read_text(errors="ignore"))
    print(f"  Built VRT mosaic from {len(patches)} patches: {vrt_path}")
    return vrt_path


def build_band_selection(wavelengths: np.ndarray) -> pd.DataFrame:
    rows = []
    for index_name, targets in INDEX_DEFINITIONS.items():
        for role, target_nm in targets.items():
            band_number, actual_nm = nearest_band(wavelengths, target_nm)
            rows.append(
                {
                    "index": index_name,
                    "role": role,
                    "target_nm": target_nm,
                    "band_number_1based": band_number,
                    "actual_nm": actual_nm,
                    "delta_nm": actual_nm - target_nm,
                }
            )
    return pd.DataFrame(rows)


def fill_missing_inside_footprint(values: np.ndarray, footprint: np.ndarray) -> np.ndarray:
    missing = footprint & ~np.isfinite(values)
    if not np.any(missing):
        return values
    valid = footprint & np.isfinite(values)
    if not np.any(valid):
        return values
    filled = values.copy()
    _, nearest = distance_transform_edt(~valid, return_distances=True, return_indices=True)
    filled[missing] = values[nearest[0][missing], nearest[1][missing]]
    return filled


def read_required_bands(tile_path: Path, wavelengths: np.ndarray, reflectance_scale: float) -> dict[str, np.ndarray]:
    required_targets = {
        "blue": 480.0,
        "green": 560.0,
        "red": 668.0,
        "red_edge": 717.0,
        "nir": 842.0,
        "nir861": 861.0,
        "swir1597": 1597.0,
    }

    with rasterio.open(tile_path) as src:
        bands = {}
        predictor_footprint = np.zeros((src.height, src.width), dtype=bool)
        for role, target_nm in required_targets.items():
            band_number, _ = nearest_band(wavelengths, target_nm)
            arr = src.read(band_number).astype(np.float32)
            valid = np.isfinite(arr)
            if src.nodata is not None:
                valid &= arr != src.nodata
            predictor_footprint |= valid
            arr = np.where(valid, arr, np.nan).astype(np.float32)
            if reflectance_scale and reflectance_scale != 1.0:
                arr = arr / float(reflectance_scale)
            bands[role] = arr
        for role, arr in bands.items():
            bands[role] = fill_missing_inside_footprint(arr, predictor_footprint)
    return bands


def compute_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    blue = bands["blue"]
    red = bands["red"]
    green = bands["green"]
    red_edge = bands["red_edge"]
    nir = bands["nir"]
    nir861 = bands["nir861"]
    swir1597 = bands["swir1597"]
    bsi_bright = swir1597 + red
    bsi_dark = nir861 + blue

    ndvi = normalized_difference(nir, red)
    # kNDVI with the standard sigma = (NIR + red) / 2 simplification reduces to tanh(NDVI^2),
    # i.e. kNDVI = tanh( ((NIR - red) / (2 * sigma))^2 ) when sigma = (NIR + red)/2.
    kndvi = np.where(np.isfinite(ndvi), np.tanh(np.square(ndvi)), np.nan).astype(np.float32)

    return {
        "NDVI": ndvi,
        "kNDVI": kndvi,
        "NDRE": normalized_difference(nir, red_edge),
        "PSRI": safe_divide(red - green, nir),
        "NDMI": normalized_difference(nir861, swir1597),
        "MSI": safe_divide(swir1597, nir861),
        "BSI": normalized_difference(bsi_bright, bsi_dark),
    }


def robust_norm(values: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    normalized = values.astype(np.float32).copy()
    valid = np.isfinite(normalized)
    if not np.any(valid):
        return normalized
    lower, upper = np.nanpercentile(normalized[valid], [p_low, p_high])
    normalized = (normalized - lower) / (upper - lower + 1e-8)
    return np.clip(normalized, 0.0, 1.0)


def save_single_band_geotiff(path: Path, values: np.ndarray, profile: dict, nodata: float = -9999.0) -> None:
    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=nodata,
        compress="lzw",
    )
    output_values = np.where(np.isfinite(values), values, nodata).astype(np.float32)
    with rasterio.open(path, "w", **output_profile) as dst:
        dst.write(output_values, 1)


def save_class_geotiff(path: Path, prediction: np.ndarray, profile: dict) -> None:
    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=NODATA_CLASS,
        compress="lzw",
    )
    with rasterio.open(path, "w", **output_profile) as dst:
        dst.write(prediction.astype(np.uint8), 1)


def write_tile_preview(
    tile_stem: str,
    prediction: np.ndarray,
    indices: dict[str, np.ndarray],
    output_dir: Path,
    plot_indices: tuple[str, ...] = PLOT_INDEX_NAMES,
) -> Path:
    preview_path = output_dir / f"{tile_stem}_spectral_index_preview.png"
    class_preview = prediction.astype(np.float32)
    class_preview[class_preview == NODATA_CLASS] = np.nan

    plot_items = [
        ("Predicted FVC", class_preview, "BE / NPV / PV", "class"),
    ]
    plot_items.extend(
        (index_name, robust_norm(indices[index_name]), INDEX_PLOT_LABELS[index_name], "continuous")
        for index_name in plot_indices
        if index_name in indices
    )

    class_cmap = ListedColormap(["#bdbdbd", "#f39c12", "#33a02c"])
    ncols = 3
    nrows = math.ceil(len(plot_items) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows), constrained_layout=True)
    for axis, (name, values, subtitle, plot_type) in zip(axes.ravel(), plot_items):
        if plot_type == "class":
            image = axis.imshow(values, cmap=class_cmap, vmin=0, vmax=2)
            colorbar = plt.colorbar(image, ax=axis, fraction=0.046, pad=0.04, ticks=[0, 1, 2])
            colorbar.ax.set_yticklabels([CLASS_NAMES[0], CLASS_NAMES[1], CLASS_NAMES[2]])
        else:
            image = axis.imshow(values, cmap="viridis")
            plt.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_title(f"{name}\n{subtitle}", fontsize=10)
        axis.axis("off")
    for axis in axes.ravel()[len(plot_items):]:
        axis.axis("off")

    figure.suptitle(f"FX10+FX17 spectral-index maps: {tile_stem}", fontsize=14)
    figure.savefig(preview_path, dpi=200)
    plt.close(figure)
    return preview_path


def write_tile_maps(
    tile_stem: str,
    prediction: np.ndarray,
    indices: dict[str, np.ndarray],
    predictor_profile: dict,
    prediction_profile: dict,
    output_dir: Path,
    plot_indices: tuple[str, ...] = PLOT_INDEX_NAMES,
) -> Path:
    tile_output_dir = output_dir / "maps" / tile_stem
    tile_output_dir.mkdir(parents=True, exist_ok=True)

    for index_name, values in indices.items():
        save_single_band_geotiff(tile_output_dir / f"{index_name}.tif", values, predictor_profile)
    save_class_geotiff(tile_output_dir / "predicted_fvc_class.tif", prediction, prediction_profile)
    return write_tile_preview(tile_stem, prediction, indices, tile_output_dir, plot_indices=plot_indices)


def write_pixel_violin_plots(
    pixel_samples: pd.DataFrame,
    output_dir: Path,
    plot_indices: tuple[str, ...] = PLOT_INDEX_NAMES,
) -> None:
    if pixel_samples.empty:
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    class_order = [CLASS_NAMES[class_id] for class_id in sorted(CLASS_NAMES)]
    available_indices = set(pixel_samples["index"].unique())
    index_names = [index_name for index_name in plot_indices if index_name in available_indices]

    def normalize_groups(groups: list[np.ndarray]) -> list[np.ndarray]:
        finite_values = np.concatenate([values[np.isfinite(values)] for values in groups if values.size > 0])
        if finite_values.size == 0:
            return groups
        lower = float(np.nanmin(finite_values))
        upper = float(np.nanmax(finite_values))
        if upper <= lower:
            return [np.zeros_like(values, dtype=float) for values in groups]
        return [np.clip((values - lower) / (upper - lower), 0.0, 1.0) for values in groups]

    def grouped_values(index_name: str, normalize: bool = False) -> tuple[list[int], list[np.ndarray], list[str]]:
        subset = pixel_samples[pixel_samples["index"] == index_name]
        groups = [
            subset.loc[subset["class_name"] == class_name, "value"].dropna().to_numpy(dtype=float)
            for class_name in class_order
        ]
        if normalize:
            groups = normalize_groups(groups)
        positions = [idx + 1 for idx, values in enumerate(groups) if values.size > 0]
        values_for_plot = [values for values in groups if values.size > 0]
        labels_for_plot = [class_order[idx] for idx, values in enumerate(groups) if values.size > 0]
        return positions, values_for_plot, labels_for_plot

    def robust_ylim(groups: list[np.ndarray]) -> tuple[float, float] | None:
        finite_values = np.concatenate([values[np.isfinite(values)] for values in groups if values.size > 0])
        if finite_values.size == 0:
            return None
        lower, upper = np.nanpercentile(finite_values, [1, 99])
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            lower = float(np.nanmin(finite_values))
            upper = float(np.nanmax(finite_values))
        if upper <= lower:
            lower -= 0.5
            upper += 0.5
        padding = (upper - lower) * 0.12
        return lower - padding, upper + padding

    def draw_distribution_axis(ax, index_name: str, compact: bool, normalize: bool = False) -> None:
        positions, values_for_plot, labels_for_plot = grouped_values(index_name, normalize=normalize)
        if values_for_plot:
            violin = ax.violinplot(values_for_plot, positions=positions, showmedians=True, widths=0.78)
            for body, class_name in zip(violin["bodies"], labels_for_plot):
                body.set_facecolor(CLASS_COLORS.get(class_name, "#666666"))
                body.set_edgecolor("#333333")
                body.set_alpha(0.34)
            violin["cmedians"].set_color("#222222")
            violin["cmedians"].set_linewidth(1.4)
            ax.boxplot(
                values_for_plot,
                positions=positions,
                widths=0.18,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 1.0, "alpha": 0.85},
                medianprops={"color": "#222222", "linewidth": 1.3},
                whiskerprops={"color": "#444444", "linewidth": 0.9},
                capprops={"color": "#444444", "linewidth": 0.9},
            )
            if normalize:
                ax.set_ylim(0.0, 1.0)
            else:
                y_limits = robust_ylim(values_for_plot)
                if y_limits is not None:
                    ax.set_ylim(*y_limits)
            for position, class_name, values in zip(positions, labels_for_plot, values_for_plot):
                finite_values = values[np.isfinite(values)]
                if finite_values.size == 0:
                    continue
                median_value = float(np.nanmedian(finite_values))
                ax.scatter([position], [median_value], s=28, color="white", edgecolor="#222222", zorder=4)
                annotation = f"n={finite_values.size}"
                if not compact:
                    annotation = f"n={finite_values.size}\nmed={median_value:.3f}"
                ax.text(position, ax.get_ylim()[1], annotation, ha="center", va="top", fontsize=8)
        if not normalize:
            ax.axhline(0.0, color="#777777", linewidth=0.8, linestyle="--", alpha=0.55)
        value_label = "normalized 0-1" if normalize else "raw"
        ax.set_title(
            f"{index_name} {value_label} hyperspectral index values, grouped by CNN-predicted FVC",
            fontsize=10,
        )
        ax.set_xlabel("CNN-predicted FVC class")
        ax.set_ylabel("Normalized spectral-index value" if normalize else "Spectral-index value")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels_for_plot)
        ax.grid(axis="y", alpha=0.25)

    fig, axes = plt.subplots(len(index_names), 1, figsize=(8.2, 3.2 * len(index_names)), squeeze=False)
    for row_index, index_name in enumerate(index_names):
        draw_distribution_axis(axes[row_index, 0], index_name, compact=True)
    fig.suptitle("Pixel-sampled spectral-index distributions by CNN-predicted FVC class", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(plot_dir / "spectral_index_pixel_violins_by_class.png", dpi=200)
    fig.savefig(plot_dir / "spectral_index_pixel_distributions_by_predicted_class_raw.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(len(index_names), 1, figsize=(8.2, 3.2 * len(index_names)), squeeze=False)
    for row_index, index_name in enumerate(index_names):
        draw_distribution_axis(axes[row_index, 0], index_name, compact=True, normalize=True)
    fig.suptitle("Normalized 0-1 pixel-sampled spectral-index distributions by CNN-predicted FVC class", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(plot_dir / "spectral_index_pixel_distributions_by_predicted_class.png", dpi=200)
    fig.savefig(plot_dir / "spectral_index_pixel_distributions_by_predicted_class_0_1.png", dpi=200)
    plt.close(fig)

    for index_name in index_names:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        draw_distribution_axis(ax, index_name, compact=False)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{index_name.lower()}_pixel_violin_by_class.png", dpi=200)
        fig.savefig(plot_dir / f"{index_name.lower()}_pixel_distribution_by_predicted_class.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        draw_distribution_axis(ax, index_name, compact=False, normalize=True)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{index_name.lower()}_pixel_distribution_by_predicted_class_0_1.png", dpi=200)
        plt.close(fig)


def summarize_tile(
    tile_stem: str,
    prediction_path: Path,
    predictor_path: Path,
    reflectance_scale: float,
    output_dir: Path,
    save_maps: bool,
    pixel_sample_per_class: int,
    rng: np.random.Generator,
    plot_indices: tuple[str, ...] = PLOT_INDEX_NAMES,
    mask_path: Path | None = None,
) -> tuple[list[dict], pd.DataFrame, list[dict]]:
    with rasterio.open(predictor_path) as src:
        band_count = src.count
        source_shape = (src.height, src.width)
        predictor_profile = src.profile.copy()

    prediction, prediction_profile, prediction_source = load_prediction_for_tile(
        prediction_path=prediction_path,
        tile_stem=tile_stem,
        source_shape=source_shape,
        predictor_profile=predictor_profile,
    )
    print(f"  Prediction source: {prediction_source}")

    if prediction.shape != source_shape:
        raise ValueError(
            f"Prediction/source shape mismatch for {tile_stem}: {prediction.shape} vs {source_shape}"
        )

    wavelengths = read_wavelengths(predictor_path, band_count)
    band_selection = build_band_selection(wavelengths)
    bands = read_required_bands(predictor_path, wavelengths, reflectance_scale)
    indices = compute_indices(bands)

    analysis_mask = np.ones(source_shape, dtype=bool)
    if mask_path is not None:
        with rasterio.open(mask_path) as src:
            ref_mask = src.read(1)
            ref_nodata = src.nodata
        if ref_mask.shape != source_shape:
            raise ValueError(
                f"Reference mask/predictor shape mismatch for {tile_stem}: "
                f"{ref_mask.shape} vs {source_shape}"
            )
        mask_valid = np.ones(ref_mask.shape, dtype=bool)
        if np.issubdtype(ref_mask.dtype, np.floating):
            mask_valid &= np.isfinite(ref_mask)
        if ref_nodata is not None:
            mask_valid &= ref_mask != ref_nodata
        for ignore_value in (-1, 255):
            try:
                mask_valid &= ref_mask != ignore_value
            except (TypeError, ValueError):
                pass
        analysis_mask &= mask_valid
    for index_name in indices:
        indices[index_name] = np.where(analysis_mask, indices[index_name], np.nan).astype(np.float32)

    if save_maps:
        preview_path = write_tile_maps(
            tile_stem=tile_stem,
            prediction=prediction,
            indices=indices,
            predictor_profile=predictor_profile,
            prediction_profile=prediction_profile,
            output_dir=output_dir,
            plot_indices=plot_indices,
        )
        print(f"  Saved maps and preview: {preview_path}")

    records = []
    pixel_sample_records = []
    for class_id, class_name in CLASS_NAMES.items():
        class_mask = (prediction == class_id) & analysis_mask & (prediction != NODATA_CLASS)
        for index_name, values in indices.items():
            selected = values[class_mask]
            selected = selected[np.isfinite(selected)]
            if selected.size == 0:
                stats = {"count": 0, "mean": math.nan, "std": math.nan, "median": math.nan, "p05": math.nan, "p25": math.nan, "p75": math.nan, "p95": math.nan}
            else:
                stats = {
                    "count": int(selected.size),
                    "mean": float(np.mean(selected)),
                    "std": float(np.std(selected, ddof=1)) if selected.size > 1 else 0.0,
                    "median": float(np.median(selected)),
                    "p05": float(np.percentile(selected, 5)),
                    "p25": float(np.percentile(selected, 25)),
                    "p75": float(np.percentile(selected, 75)),
                    "p95": float(np.percentile(selected, 95)),
                }

            records.append(
                {
                    "tile": tile_stem,
                    "class_id": class_id,
                    "class_name": class_name,
                    "index": index_name,
                    **stats,
                }
            )

            if pixel_sample_per_class > 0 and selected.size > 0:
                sample_count = min(pixel_sample_per_class, int(selected.size))
                sample_indices = rng.choice(selected.size, size=sample_count, replace=False)
                for value in selected[sample_indices]:
                    pixel_sample_records.append(
                        {
                            "tile": tile_stem,
                            "class_id": class_id,
                            "class_name": class_name,
                            "index": index_name,
                            "value": float(value),
                        }
                    )

    return records, band_selection.assign(tile=tile_stem), pixel_sample_records


def write_boxplots(
    summary: pd.DataFrame,
    output_dir: Path,
    plot_indices: tuple[str, ...] = PLOT_INDEX_NAMES,
) -> None:
    plot_data = summary[(summary["count"] > 0) & np.isfinite(summary["median"])].copy()
    if plot_data.empty:
        print("No finite class/index medians available for plots.")
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    class_order = [CLASS_NAMES[class_id] for class_id in sorted(CLASS_NAMES)]

    available_indices = set(plot_data["index"].unique())
    index_names = [index_name for index_name in plot_indices if index_name in available_indices]
    fig, axes = plt.subplots(len(index_names), 1, figsize=(7.5, 3.0 * len(index_names)), squeeze=False)
    for row_index, index_name in enumerate(index_names):
        ax = axes[row_index, 0]
        subset = plot_data[plot_data["index"] == index_name]
        subset.boxplot(column="median", by="class_name", ax=ax, grid=False, positions=range(1, len(class_order) + 1))
        ax.set_title(index_name)
        ax.set_xlabel("Predicted FVC class")
        ax.set_ylabel("Tile median")
        ax.set_xticklabels(class_order)
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(plot_dir / "spectral_index_boxplots_by_class.png", dpi=200)
    plt.close(fig)

    for index_name in index_names:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        subset = plot_data[plot_data["index"] == index_name]
        subset.boxplot(column="median", by="class_name", ax=ax, grid=False, positions=range(1, len(class_order) + 1))
        ax.set_title(index_name)
        ax.set_xlabel("Predicted FVC class")
        ax.set_ylabel("Tile median")
        ax.set_xticklabels(class_order)
        fig.suptitle("")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{index_name.lower()}_boxplot_by_class.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(len(index_names), 1, figsize=(7.5, 3.0 * len(index_names)), squeeze=False)
    for row_index, index_name in enumerate(index_names):
        ax = axes[row_index, 0]
        subset = plot_data[plot_data["index"] == index_name]
        groups = [
            subset.loc[subset["class_name"] == class_name, "median"].dropna().to_numpy(dtype=float)
            for class_name in class_order
        ]
        positions = [idx + 1 for idx, values in enumerate(groups) if values.size > 0]
        values_for_plot = [values for values in groups if values.size > 0]
        labels_for_plot = [class_order[idx] for idx, values in enumerate(groups) if values.size > 0]
        if values_for_plot:
            ax.violinplot(values_for_plot, positions=positions, showmedians=True, widths=0.75)
            for position, values in zip(positions, values_for_plot):
                ax.scatter(np.full(values.shape, position), values, s=18, color="black", alpha=0.65, zorder=3)
        ax.set_title(index_name)
        ax.set_xlabel("Predicted FVC class")
        ax.set_ylabel("Tile median")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels_for_plot)
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(plot_dir / "spectral_index_violins_by_class.png", dpi=200)
    plt.close(fig)

    for index_name in index_names:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        subset = plot_data[plot_data["index"] == index_name]
        groups = [
            subset.loc[subset["class_name"] == class_name, "median"].dropna().to_numpy(dtype=float)
            for class_name in class_order
        ]
        positions = [idx + 1 for idx, values in enumerate(groups) if values.size > 0]
        values_for_plot = [values for values in groups if values.size > 0]
        labels_for_plot = [class_order[idx] for idx, values in enumerate(groups) if values.size > 0]
        if values_for_plot:
            ax.violinplot(values_for_plot, positions=positions, showmedians=True, widths=0.75)
            for position, values in zip(positions, values_for_plot):
                ax.scatter(np.full(values.shape, position), values, s=18, color="black", alpha=0.65, zorder=3)
        ax.set_title(index_name)
        ax.set_xlabel("Predicted FVC class")
        ax.set_ylabel("Tile median")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels_for_plot)
        fig.suptitle("")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{index_name.lower()}_violin_by_class.png", dpi=200)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--prediction-dir", type=Path, default=None)
    parser.add_argument(
        "--prediction-glob",
        default=DEFAULT_PREDICTION_GLOB,
        help="Glob pattern (relative to --prediction-dir) for locating per-tile prediction rasters.",
    )
    parser.add_argument("--predictor-dir", type=Path, default=DEFAULT_PREDICTOR_DIR)
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help=(
            "Optional reference-mask directory. When provided, pixels marked as ignore "
            "(-1/255 or nodata) are excluded from per-class index statistics so the "
            "saved CSVs match the notebook preview footprint."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reflectance-scale", type=float, default=10000.0)
    parser.add_argument("--tile-limit", type=int, default=0, help="Optional limit for quick tests; 0 means all tiles.")
    parser.add_argument("--no-save-maps", action="store_true", help="Skip per-tile GeoTIFF map and preview exports.")
    parser.add_argument(
        "--pixel-sample-per-class",
        type=int,
        default=5000,
        help="Pixels sampled per tile/class/index for visible diagnostic violin plots; 0 disables pixel-level violins.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--ndvi-variant",
        choices=NDVI_VARIANT_CHOICES,
        default=DEFAULT_NDVI_VARIANT,
        help=(
            "Which greenness index to use in the plotted/preview figures. "
            "'kndvi' (default) uses kernel NDVI tanh(NDVI^2); 'ndvi' uses standard NDVI; "
            "'both' plots both. Both indices are always computed and saved to CSV/GeoTIFF "
            "regardless of this choice."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = args.model_dir
    prediction_dir = args.prediction_dir or model_dir
    output_dir = args.output_dir or model_dir / "post_inference" / "spectral_index_distributions"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_indices = plot_index_names(args.ndvi_variant)
    print(f"Plotted indices ({args.ndvi_variant}): {', '.join(plot_indices)}")

    prediction_tiles = discover_prediction_tiles(prediction_dir, args.prediction_glob)
    if args.tile_limit > 0:
        prediction_tiles = prediction_tiles[: args.tile_limit]
    if not prediction_tiles:
        raise FileNotFoundError(
            f"No prediction rasters matching {args.prediction_glob!r} found under {prediction_dir}"
        )

    all_records = []
    all_pixel_sample_records = []
    band_selection_frames = []
    rng = np.random.default_rng(args.random_seed)
    for prediction_path in prediction_tiles:
        tile_stem = tile_stem_from_prediction(prediction_path)
        predictor_path = find_predictor_tile(args.predictor_dir, tile_stem)
        mask_path = find_mask_tile(args.mask_dir, tile_stem)
        print(f"Processing {tile_stem}")
        if args.mask_dir is not None and mask_path is None:
            print(f"  Warning: no reference mask found for {tile_stem} in {args.mask_dir}")
        records, band_selection, pixel_sample_records = summarize_tile(
            tile_stem=tile_stem,
            prediction_path=prediction_path,
            predictor_path=predictor_path,
            reflectance_scale=args.reflectance_scale,
            output_dir=output_dir,
            save_maps=not args.no_save_maps,
            pixel_sample_per_class=args.pixel_sample_per_class,
            rng=rng,
            plot_indices=plot_indices,
            mask_path=mask_path,
        )
        all_records.extend(records)
        all_pixel_sample_records.extend(pixel_sample_records)
        band_selection_frames.append(band_selection)

    summary = pd.DataFrame(all_records)
    summary_path = output_dir / "tile_class_index_summary.csv"
    summary.to_csv(summary_path, index=False)

    wide = summary.pivot_table(
        index=["tile", "class_id", "class_name"],
        columns="index",
        values="median",
        aggfunc="first",
    ).reset_index()
    wide_path = output_dir / "tile_class_index_medians_wide.csv"
    wide.to_csv(wide_path, index=False)

    band_selection_df = pd.concat(band_selection_frames, ignore_index=True)
    band_selection_path = output_dir / "index_band_selection.csv"
    band_selection_df.to_csv(band_selection_path, index=False)

    write_boxplots(summary, output_dir, plot_indices=plot_indices)

    if all_pixel_sample_records:
        pixel_samples = pd.DataFrame(all_pixel_sample_records)
        pixel_samples_path = output_dir / "pixel_index_samples.csv"
        pixel_samples.to_csv(pixel_samples_path, index=False)
        write_pixel_violin_plots(pixel_samples, output_dir, plot_indices=plot_indices)
    else:
        pixel_samples_path = None

    print("\nDone")
    print(f"Summary CSV: {summary_path}")
    print(f"Wide median CSV: {wide_path}")
    print(f"Band selection CSV: {band_selection_path}")
    if pixel_samples_path is not None:
        print(f"Pixel sample CSV: {pixel_samples_path}")
    print(f"Plots: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()