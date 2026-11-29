#!/usr/bin/env python3
"""Generate Figure X for MicaSense and HYSPEC s152 spectral summaries."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import os

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    from IPython.display import display
except ImportError:
    def display(value) -> None:
        print(value)


REPO_ROOT = globals().get("REPO_ROOT", Path.cwd())
if not (REPO_ROOT / "phase_3_models").exists():
    REPO_ROOT = Path("/home/laura/Documents/code/fvc_function")
SITE_ROOT = globals().get(
    "SITE_ROOT",
    Path(os.environ.get("SITE_ROOT", "/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001")).expanduser(),
)
CLASS_NAMES = globals().get("CLASS_NAMES", {0: "BE", 1: "NPV", 2: "PV"})
CLASS_COLORS = globals().get("CLASS_COLORS", {0: "#dae22f", 1: "#6332ea", 2: "#e346ee"})
CLASS_IDS = globals().get("CLASS_IDS", [0, 1, 2])
OUTPUT_DIR = globals().get(
    "OUTPUT_DIR",
    SITE_ROOT / "outputs_ecosystems/medium/all_tile_cnn_prediction_spectra",
)
OUTPUT_CSV = globals().get(
    "OUTPUT_CSV",
    OUTPUT_DIR / "all_tile_cnn_prediction_folder_average_spectra.csv",
)
OUTPUT_TILE_CSV = globals().get(
    "OUTPUT_TILE_CSV",
    OUTPUT_DIR / "all_tile_cnn_prediction_tile_mean_spectra.csv",
)
OUTPUT_STITCHED_TILE_CSV = OUTPUT_DIR / "all_tile_cnn_prediction_stitched_tile_mean_spectra.csv"
OUTPUT_STITCHED_CLASS_CSV = OUTPUT_DIR / "all_tile_cnn_prediction_stitched_class_mean_spectra.csv"

FIGURE_X_REFLECTANCE_YMAX = float(os.environ.get("FIGURE_X_REFLECTANCE_YMAX", str(globals().get("REFLECTANCE_YMAX", 0.6))))
FIGURE_X_OUTPUT_DIR = OUTPUT_DIR / "figure_x"
FIGURE_X_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_X_OUTPUT_PNG = FIGURE_X_OUTPUT_DIR / "all_tile_figure_x_mica_hyspec_s152_six_panel.png"
FIGURE_X_SEPARABILITY_CSV = FIGURE_X_OUTPUT_DIR / "all_tile_figure_x_mica_hyspec_s152_pairwise_separability.csv"
FIGURE_X_BOXPLOT_STATS_CSV = FIGURE_X_OUTPUT_DIR / "all_tile_figure_x_mica_hyspec_s152_boxplot_stats.csv"
FIGURE_X_REGIONS = {
    "VIS": (400.0, 700.0),
    "Red-edge": (700.0, 750.0),
    "NIR": (750.0, 950.0),
    "SWIR": (950.0, 1600.0),
}
MICA_FIGURE_X_REGIONS = {
    "VIS": (400.0, 700.0),
    "Red-edge": (700.0, 750.0),
    "NIR": (750.0, 850.0),
}
PAIRWISE_PAIRS = ["BE vs NPV", "BE vs PV", "NPV vs PV"]
PAIRWISE_CMAP = plt.get_cmap("rainbow_r")
PAIRWISE_COLORS = dict(zip(PAIRWISE_PAIRS, PAIRWISE_CMAP(np.linspace(0.05, 0.95, len(PAIRWISE_PAIRS)))))
FIGURE_X_FONT_SIZE = 14
FIGURE_X_TITLE_FONT_SIZE = 14
FIGURE_X_SUPTITLE_FONT_SIZE = 16
plt.rcParams.update(
    {
        "font.size": FIGURE_X_FONT_SIZE,
        "axes.titlesize": FIGURE_X_TITLE_FONT_SIZE,
        "axes.labelsize": FIGURE_X_FONT_SIZE,
        "xtick.labelsize": FIGURE_X_FONT_SIZE,
        "ytick.labelsize": FIGURE_X_FONT_SIZE,
        "legend.fontsize": FIGURE_X_FONT_SIZE,
    }
)


def _figure_x_load_table(name: str, csv_path: Path, required: bool = True, prefer_globals: bool = True) -> pd.DataFrame:
    if prefer_globals and name in globals():
        return globals()[name]
    if not csv_path.exists():
        if required:
            raise FileNotFoundError(
                f"Figure X needs {name!r} from earlier notebook cells, or this CSV on disk: {csv_path}"
            )
        return pd.DataFrame()
    frame = pd.read_csv(csv_path)
    globals()[name] = frame
    return frame


def _figure_x_prepare_spectra(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["class_id"] = frame["class_id"].astype(int)
    frame["wavelength"] = frame["wavelength"].astype(float)
    frame["mean_reflectance"] = frame["mean_reflectance"].astype(float)
    frame["sd_reflectance"] = frame["sd_reflectance"].astype(float)
    if "Scale" not in frame.columns:
        frame["Scale"] = frame["Label"].str.extract(r"s(\d+)", expand=False).fillna("")
    frame["Scale"] = frame["Scale"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    frame["Source"] = source
    return frame


figure_x_tile_spectra = _figure_x_prepare_spectra(
    _figure_x_load_table("figure_x_tile_spectra", OUTPUT_STITCHED_TILE_CSV, prefer_globals=False),
    "stitched 15-tile source-tile mean",
)
figure_x_spectra = _figure_x_prepare_spectra(
    _figure_x_load_table("figure_x_class_spectra", OUTPUT_STITCHED_CLASS_CSV, prefer_globals=False),
    "stitched 15-tile class mean",
).drop_duplicates(
    subset=["Label", "class_id", "wavelength"],
    keep="first",
)
tile_spectra = figure_x_tile_spectra.copy()
mica_labels = [label for label in figure_x_spectra["Label"].drop_duplicates() if "micasense" in label.lower() and "s304" in label.lower() and "stitched" in label.lower()]
if not mica_labels:
    mica_labels = [label for label in figure_x_spectra["Label"].drop_duplicates() if "micasense" in label.lower() and "s304" in label.lower()]
if not mica_labels:
    mica_labels = [label for label in figure_x_spectra["Label"].drop_duplicates() if "micasense" in label.lower()]
hyspec_labels = [label for label in figure_x_spectra["Label"].drop_duplicates() if "hyspec" in label.lower() and "s152" in label.lower() and "stitched" in label.lower()]
if not hyspec_labels:
    hyspec_labels = [label for label in figure_x_spectra["Label"].drop_duplicates() if "hyspec" in label.lower() and "s152" in label.lower()]
if not mica_labels:
    raise ValueError("No MicaSense s304 label found in Figure X spectra inputs.")
if not hyspec_labels:
    raise ValueError("No HYSPEC s152 label found in Figure X spectra inputs.")

mica_label = mica_labels[0]
hyspec_labels = sorted(hyspec_labels, key=lambda label: label.lower())[:1]
figure_x_labels = [mica_label, *hyspec_labels]
figure_x_class_ids = [int(class_id) for class_id in CLASS_IDS]
figure_x_metadata = pd.DataFrame(
    [
        {"Item": "Panel a/c/e MicaSense source", "Value": mica_label + " (stitched 608-px footprint; 15 tiles)"},
        {"Item": "Panel b/d/f HYSPEC source", "Value": ", ".join(hyspec_labels) + " (s152 3x3 patch stitching to 304-px footprint; 15 tiles)"},
        {"Item": "Pairwise palette", "Value": f"rainbow_r ({', '.join(PAIRWISE_PAIRS)})"},
    ]
)


def _regions_for_spectra(spectra: pd.DataFrame, regions: dict[str, tuple[float, float]] = FIGURE_X_REGIONS) -> dict[str, tuple[float, float]]:
    wavelengths = spectra["wavelength"].to_numpy(dtype=float)
    return {
        region_name: (start_nm, end_nm)
        for region_name, (start_nm, end_nm) in regions.items()
        if np.any((wavelengths >= start_nm) & (wavelengths < end_nm))
    }


def _plot_class_spectra(axis, spectra: pd.DataFrame, title: str, line_style: str = "-", label_prefix: str = "") -> None:
    for class_id in figure_x_class_ids:
        class_frame = spectra[spectra["class_id"] == class_id].sort_values("wavelength")
        class_frame = class_frame[np.isfinite(class_frame["mean_reflectance"])]
        if class_frame.empty:
            continue
        wavelength_values = class_frame["wavelength"].to_numpy(dtype=float)
        means = class_frame["mean_reflectance"].to_numpy(dtype=float)
        standard_deviations = class_frame["sd_reflectance"].to_numpy(dtype=float)
        color = CLASS_COLORS.get(int(class_id), "#666666")
        class_label = CLASS_NAMES.get(class_id, f"class_{class_id}")
        axis.plot(
            wavelength_values,
            means,
            linestyle=line_style,
            color=color,
            linewidth=1.7,
            label=f"{label_prefix}{class_label}" if label_prefix else class_label,
        )
        if len(wavelength_values) > 2:
            lower = np.maximum(0.0, means - standard_deviations)
            upper = np.minimum(FIGURE_X_REFLECTANCE_YMAX, means + standard_deviations)
            axis.fill_between(wavelength_values, lower, upper, color=color, alpha=0.09, linewidth=0)
    axis.set_title(title, loc="left", fontweight="bold", pad=8)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Mean reflectance")
    axis.set_ylim(0, FIGURE_X_REFLECTANCE_YMAX)
    axis.grid(alpha=0.25)
    axis.tick_params(axis="both", labelsize=FIGURE_X_FONT_SIZE)


def _pairwise_separability(spectra: pd.DataFrame) -> pd.DataFrame:
    pivot_mean = spectra.pivot(index="wavelength", columns="class_id", values="mean_reflectance")
    pivot_sd = spectra.pivot(index="wavelength", columns="class_id", values="sd_reflectance")
    rows = []
    for left_class, right_class in combinations(figure_x_class_ids, 2):
        if left_class not in pivot_mean or right_class not in pivot_mean:
            continue
        pooled_sd = np.sqrt((np.square(pivot_sd[left_class]) + np.square(pivot_sd[right_class])) / 2.0)
        separability = (pivot_mean[left_class] - pivot_mean[right_class]).abs() / pooled_sd.replace(0, np.nan)
        pair_label = f"{CLASS_NAMES.get(left_class, left_class)} vs {CLASS_NAMES.get(right_class, right_class)}"
        for wavelength_value, separability_value in separability.items():
            rows.append(
                {
                    "Pair": pair_label,
                    "WavelengthNm": float(wavelength_value),
                    "StandardizedMeanDifference": float(separability_value),
                }
            )
    return pd.DataFrame(rows)


def _spectra_at_nearest_wavelengths(spectra: pd.DataFrame, target_wavelengths: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    spectra = spectra[np.isfinite(spectra["wavelength"])].copy()
    native_wavelengths = np.sort(spectra["wavelength"].drop_duplicates().to_numpy(dtype=float))
    rows = []
    mapping_rows = []
    for target_wavelength in np.sort(np.asarray(target_wavelengths, dtype=float)):
        nearest_wavelength = float(native_wavelengths[np.argmin(np.abs(native_wavelengths - target_wavelength))])
        sampled = spectra[np.isclose(spectra["wavelength"].to_numpy(dtype=float), nearest_wavelength)].copy()
        sampled["NativeWavelengthNm"] = nearest_wavelength
        sampled["TargetWavelengthNm"] = float(target_wavelength)
        sampled["WavelengthDeltaNm"] = abs(nearest_wavelength - float(target_wavelength))
        sampled["wavelength"] = float(target_wavelength)
        rows.append(sampled)
        mapping_rows.append(
            {
                "WavelengthNm": float(target_wavelength),
                "NativeWavelengthNm": nearest_wavelength,
                "WavelengthDeltaNm": abs(nearest_wavelength - float(target_wavelength)),
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(mapping_rows)


def _mica_region_values(label: str) -> tuple[dict[tuple[str, int], np.ndarray], dict[str, tuple[float, float]]]:
    label_tiles = tile_spectra[(tile_spectra["Label"] == label) & np.isfinite(tile_spectra["mean_reflectance"])].copy()
    regions = _regions_for_spectra(label_tiles, MICA_FIGURE_X_REGIONS)
    values_by_region_class = {}
    for region_name, (start_nm, end_nm) in regions.items():
        region_frame = label_tiles[(label_tiles["wavelength"] >= start_nm) & (label_tiles["wavelength"] < end_nm)]
        region_tile_means = region_frame.groupby(["BaseTile", "class_id"], as_index=False).agg(
            region_mean_reflectance=("mean_reflectance", "mean"),
        )
        for class_id in figure_x_class_ids:
            values = region_tile_means.loc[region_tile_means["class_id"] == class_id, "region_mean_reflectance"].to_numpy(dtype=np.float32)
            values_by_region_class[(region_name, class_id)] = values[np.isfinite(values)]
    return values_by_region_class, regions


def _hyspec_region_values(labels: list[str]) -> tuple[dict[tuple[str, int, str], np.ndarray], dict[str, tuple[float, float]]]:
    hyspec_frame = tile_spectra[tile_spectra["Label"].isin(labels) & np.isfinite(tile_spectra["mean_reflectance"])].copy()
    regions = _regions_for_spectra(hyspec_frame)
    values_by_region_class_scale = {}
    for label in labels:
        label_frame = hyspec_frame[hyspec_frame["Label"] == label]
        scale = str(label_frame["Scale"].dropna().iloc[0]) if not label_frame.empty else "152"
        for region_name, (start_nm, end_nm) in regions.items():
            region_frame = label_frame[(label_frame["wavelength"] >= start_nm) & (label_frame["wavelength"] < end_nm)]
            region_tile_means = region_frame.groupby(["BaseTile", "class_id"], as_index=False).agg(
                region_mean_reflectance=("mean_reflectance", "mean"),
            )
            for class_id in figure_x_class_ids:
                values = region_tile_means.loc[region_tile_means["class_id"] == class_id, "region_mean_reflectance"].to_numpy(dtype=np.float32)
                values_by_region_class_scale[(region_name, class_id, scale)] = values[np.isfinite(values)]
    return values_by_region_class_scale, regions


figure_x_boxplot_rows = []


def _iqr_boxplot(
    axis,
    values: np.ndarray,
    position: float,
    width: float,
    panel: str,
    sensor: str,
    region_name: str,
    class_id: int,
    scale: str = "",
) -> None:
    values = values[np.isfinite(values)].astype(float, copy=False)
    if values.size == 0:
        return
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)
    outliers = values[(values < lower_bound) | (values > upper_bound)]
    figure_x_boxplot_rows.append(
        {
            "Panel": panel,
            "Sensor": sensor,
            "Scale": scale,
            "Region": region_name,
            "ClassId": int(class_id),
            "Class": CLASS_NAMES.get(class_id, f"class_{class_id}"),
            "N": int(values.size),
            "upper_bound": upper_bound,
            "q3": q3,
            "median": median,
            "q1": q1,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "Outliers": int(outliers.size),
        }
    )
    medianprops = {"linewidth": 1.5, "linestyle": "-", "color": "#fc3468"}
    meanprops = {
        "marker": "D",
        "markerfacecolor": "indianred",
        "markeredgecolor": "black",
        "markersize": 4.5,
    }
    axis.boxplot(
        [values],
        positions=[position],
        widths=width,
        whis=1.5,
        showmeans=True,
        showfliers=True,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.0},
        medianprops=medianprops,
        meanprops=meanprops,
        whiskerprops={"color": "black", "linewidth": 0.8},
        capprops={"color": "black", "linewidth": 0.8},
        flierprops={
            "marker": "o",
            "markerfacecolor": "black",
            "markeredgecolor": "black",
            "markersize": 2.2,
            "alpha": 0.55,
        },
    )


def _region_midpoint(start_nm: float, end_nm: float) -> float:
    return (float(start_nm) + float(end_nm)) / 2.0


def _set_wavelength_axis(axis, x_limits: tuple[float, float], tick_step: float | None = None, ticks: list[float] | None = None, padding: float = 0.0) -> None:
    axis.set_xlim(float(x_limits[0]) - padding, float(x_limits[1]) + padding)
    axis.set_xlabel("Wavelength (nm)")
    if ticks is None:
        if tick_step is None:
            raise ValueError("tick_step is required when ticks are not provided")
        ticks = np.arange(x_limits[0], x_limits[1] + 0.1, tick_step)
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{int(tick)}" for tick in ticks], fontsize=FIGURE_X_FONT_SIZE)
    axis.tick_params(axis="both", labelsize=FIGURE_X_FONT_SIZE)


def _plot_mica_violin(axis, values_by_region_class: dict[tuple[str, int], np.ndarray], regions: dict[str, tuple[float, float]]) -> None:
    offsets = np.linspace(-0.24, 0.24, len(figure_x_class_ids))
    tick_positions = []
    tick_labels = []
    for region_index, (region_name, (start_nm, end_nm)) in enumerate(regions.items(), start=1):
        tick_positions.append(region_index)
        tick_labels.append(f"{region_name}\n({start_nm:.0f}-{end_nm:.0f} nm)")
        for class_offset, class_id in zip(offsets, figure_x_class_ids):
            values = values_by_region_class.get((region_name, class_id), np.asarray([], dtype=np.float32))
            if values.size == 0:
                continue
            position = region_index + float(class_offset)
            violin = axis.violinplot([values.astype(float)], positions=[position], widths=0.18, showmedians=False)
            for body in violin["bodies"]:
                body.set_facecolor(CLASS_COLORS.get(int(class_id), "#666666"))
                body.set_edgecolor("#333333")
                body.set_alpha(0.45)
            _iqr_boxplot(axis, values, position, 0.105, "c", "MicaSense", region_name, int(class_id), "304")
    axis.set_title("(c) MicaSense reflectance by region", loc="left", fontweight="bold", pad=8)
    axis.set_xticks(tick_positions)
    axis.set_xticklabels(tick_labels)
    axis.set_ylabel("Stitched-tile mean reflectance")
    axis.set_ylim(0, FIGURE_X_REFLECTANCE_YMAX)
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="both", labelsize=FIGURE_X_FONT_SIZE)


def _plot_hyspec_violin(axis, values_by_region_class_scale: dict[tuple[str, int, str], np.ndarray], regions: dict[str, tuple[float, float]], scales: list[str]) -> None:
    combinations_to_plot = [(class_id, scale) for class_id in figure_x_class_ids for scale in scales]
    offsets = np.linspace(-0.24, 0.24, len(combinations_to_plot))
    tick_positions = []
    tick_labels = []
    for region_index, (region_name, (start_nm, end_nm)) in enumerate(regions.items(), start=1):
        tick_positions.append(region_index)
        tick_labels.append(f"{region_name}\n({start_nm:.0f}-{end_nm:.0f} nm)")
        for class_offset, (class_id, scale) in zip(offsets, combinations_to_plot):
            values = values_by_region_class_scale.get((region_name, class_id, scale), np.asarray([], dtype=np.float32))
            if values.size == 0:
                continue
            position = region_index + float(class_offset)
            violin = axis.violinplot([values.astype(float)], positions=[position], widths=0.16, showmedians=False)
            for body in violin["bodies"]:
                body.set_facecolor(CLASS_COLORS.get(int(class_id), "#666666"))
                body.set_edgecolor("#333333")
                body.set_alpha(0.45)
            _iqr_boxplot(axis, values, position, 0.100, "d", "HYSPEC", region_name, int(class_id), str(scale))
    axis.set_title("(d) HYSPEC s152 reflectance by region", loc="left", fontweight="bold", pad=8)
    axis.set_xticks(tick_positions)
    axis.set_xticklabels(tick_labels)
    axis.set_ylabel("Stitched-tile mean reflectance")
    axis.set_ylim(0, FIGURE_X_REFLECTANCE_YMAX)
    axis.grid(axis="y", alpha=0.25)
    axis.tick_params(axis="both", labelsize=FIGURE_X_FONT_SIZE)


def _plot_pairwise(
    axis,
    separability: pd.DataFrame,
    title: str,
    scale_label: str = "",
    line_style: str = "-",
    marker: str | None = None,
    linewidth: float = 1.5,
    alpha: float = 1.0,
) -> None:
    for pair_label, pair_frame in separability.groupby("Pair", sort=False):
        axis.plot(
            pair_frame["WavelengthNm"].to_numpy(dtype=float),
            pair_frame["StandardizedMeanDifference"].to_numpy(dtype=float),
            color=PAIRWISE_COLORS.get(pair_label, "#666666"),
            linestyle=line_style,
            marker=marker,
            markersize=4.0 if marker else 0,
            linewidth=linewidth,
            alpha=alpha,
            label=f"{scale_label} {pair_label}".strip(),
        )
    axis.set_title(title, loc="left", fontweight="bold", pad=8)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Standardised mean difference")
    axis.grid(alpha=0.25)
    axis.tick_params(axis="both", labelsize=FIGURE_X_FONT_SIZE)


mica_spectra = figure_x_spectra[figure_x_spectra["Label"] == mica_label]
hyspec_scales = [str(figure_x_spectra.loc[figure_x_spectra["Label"] == label, "Scale"].dropna().iloc[0]) for label in hyspec_labels]
hyspec_styles = {scale: "-" for scale in hyspec_scales}
mica_region_values, mica_regions = _mica_region_values(mica_label)
hyspec_region_values, hyspec_regions = _hyspec_region_values(hyspec_labels)
MICA_WAVELENGTH_X_LIMITS = (400.0, 900.0)
HYSPEC_WAVELENGTH_X_LIMITS = (400.0, 1700.0)

figure_x_separability_frames = []
for label in figure_x_labels:
    label_spectra = figure_x_spectra[figure_x_spectra["Label"] == label]
    separability = _pairwise_separability(label_spectra)
    separability["Label"] = label
    separability["SourceLabel"] = label
    separability["Sensor"] = label_spectra["Sensor"].dropna().iloc[0] if "Sensor" in label_spectra and not label_spectra["Sensor"].dropna().empty else ""
    separability["Scale"] = label_spectra["Scale"].dropna().iloc[0] if "Scale" in label_spectra and not label_spectra["Scale"].dropna().empty else ""
    separability["Sampling"] = "native sensor bands"
    separability["NativeWavelengthNm"] = separability["WavelengthNm"]
    separability["WavelengthDeltaNm"] = 0.0
    figure_x_separability_frames.append(separability)

mica_target_wavelengths = mica_spectra["wavelength"].drop_duplicates().sort_values().to_numpy(dtype=float)
hyspec_mica_band_pairwise_frames = []
for hyspec_label in hyspec_labels:
    hyspec_spectra = figure_x_spectra[figure_x_spectra["Label"] == hyspec_label]
    scale = str(hyspec_spectra["Scale"].dropna().iloc[0]) if not hyspec_spectra.empty else "152"
    hyspec_mica_band_spectra, hyspec_mica_band_mapping = _spectra_at_nearest_wavelengths(hyspec_spectra, mica_target_wavelengths)
    hyspec_mica_band_pairwise = _pairwise_separability(hyspec_mica_band_spectra).merge(
        hyspec_mica_band_mapping,
        on="WavelengthNm",
        how="left",
    )
    hyspec_mica_band_pairwise["Label"] = f"{hyspec_label} sampled at MicaSense bands"
    hyspec_mica_band_pairwise["SourceLabel"] = hyspec_label
    hyspec_mica_band_pairwise["Sensor"] = "HYSPEC"
    hyspec_mica_band_pairwise["Scale"] = scale
    hyspec_mica_band_pairwise["Sampling"] = "nearest HYSPEC band to MicaSense wavelength"
    hyspec_mica_band_pairwise_frames.append(hyspec_mica_band_pairwise)
    figure_x_separability_frames.append(hyspec_mica_band_pairwise)
hyspec_mica_band_pairwise = pd.concat(hyspec_mica_band_pairwise_frames, ignore_index=True)
figure_x_separability = pd.concat(figure_x_separability_frames, ignore_index=True)
figure_x_separability.to_csv(FIGURE_X_SEPARABILITY_CSV, index=False)

figure, axes = plt.subplots(3, 2, figsize=(18.5, 17.2), constrained_layout=True)
axis_a, axis_b = axes[0]
axis_c, axis_d = axes[1]
axis_e, axis_f = axes[2]
class_line_handles = [
    Line2D([0], [0], color=CLASS_COLORS.get(class_id, "#666666"), linewidth=1.8, label=CLASS_NAMES.get(class_id, f"class_{class_id}"))
    for class_id in figure_x_class_ids
]

_plot_class_spectra(axis_a, mica_spectra, "(a) MicaSense s304 stitched-footprint responses", line_style="-")

for hyspec_label in hyspec_labels:
    hyspec_spectra = figure_x_spectra[figure_x_spectra["Label"] == hyspec_label]
    scale = str(hyspec_spectra["Scale"].dropna().iloc[0]) if not hyspec_spectra.empty else "152"
    _plot_class_spectra(
        axis_b,
        hyspec_spectra,
        "(b) HYSPEC s152 stitched-footprint responses",
        line_style=hyspec_styles.get(scale, "-"),
    )

_plot_mica_violin(axis_c, mica_region_values, MICA_FIGURE_X_REGIONS)
_plot_hyspec_violin(axis_d, hyspec_region_values, FIGURE_X_REGIONS, hyspec_scales)
figure_x_boxplot_stats = pd.DataFrame(figure_x_boxplot_rows)
figure_x_boxplot_stats.to_csv(FIGURE_X_BOXPLOT_STATS_CSV, index=False)

mica_pairwise = figure_x_separability[
    (figure_x_separability["Label"] == mica_label)
    & (figure_x_separability["Sampling"] == "native sensor bands")
]
_plot_pairwise(axis_e, mica_pairwise, "(e) MicaSense s304 stitched-footprint separability")
HYSPEC_PAIRWISE_PANEL_TITLE = "(f) HYSPEC s152 separability\nnative + MicaSense-band samples"

for hyspec_label in hyspec_labels:
    hyspec_pairwise = figure_x_separability[
        (figure_x_separability["Label"] == hyspec_label)
        & (figure_x_separability["Sampling"] == "native sensor bands")
    ]
    scale = str(hyspec_pairwise["Scale"].dropna().iloc[0]) if not hyspec_pairwise.empty else "152"
    _plot_pairwise(
        axis_f,
        hyspec_pairwise,
        HYSPEC_PAIRWISE_PANEL_TITLE,
        scale_label=f"s{scale}",
    )
    sampled_pairwise = hyspec_mica_band_pairwise[hyspec_mica_band_pairwise["SourceLabel"] == hyspec_label]
    _plot_pairwise(
        axis_f,
        sampled_pairwise,
        HYSPEC_PAIRWISE_PANEL_TITLE,
        scale_label=f"s{scale} at Mica bands",
        line_style="--",
        marker="o",
        linewidth=1.1,
        alpha=0.9,
    )

pairwise_ymax = float(np.nanmax(figure_x_separability["StandardizedMeanDifference"].to_numpy(dtype=float)))
pairwise_ymax = max(1.0, np.ceil(pairwise_ymax / 0.5) * 0.5)
pairwise_y_bottom = -0.02 * pairwise_ymax
pairwise_yticks = np.arange(0.0, pairwise_ymax + 0.001, 1.0)
for pairwise_axis in (axis_e, axis_f):
    pairwise_axis.set_ylim(pairwise_y_bottom, pairwise_ymax)
    pairwise_axis.set_yticks(pairwise_yticks)

for wavelength_axis in (axis_a, axis_e):
    _set_wavelength_axis(wavelength_axis, MICA_WAVELENGTH_X_LIMITS, 50.0)
for wavelength_axis in (axis_b, axis_f):
    _set_wavelength_axis(
        wavelength_axis,
        HYSPEC_WAVELENGTH_X_LIMITS,
        ticks=list(range(400, 1701, 100)),
        padding=0.0,
    )
pairwise_handles = [
    Line2D([0], [0], color=PAIRWISE_COLORS.get(pair_label, "#666666"), linewidth=1.5, label=pair_label)
    for pair_label in PAIRWISE_PAIRS
]
sampling_handles = [
    Line2D([0], [0], color="#444444", linewidth=1.5, linestyle="-", label="native bands"),
    Line2D([0], [0], color="#444444", linewidth=1.1, linestyle="--", marker="o", markersize=4.0, label="HYSPEC at MicaSense bands"),
]

class_handles = [
    Patch(facecolor=CLASS_COLORS.get(class_id, "#666666"), edgecolor="#333333", alpha=0.55, label=CLASS_NAMES.get(class_id, f"class_{class_id}"))
    for class_id in figure_x_class_ids
]
iqr_handle = Line2D([0], [0], color="black", marker="o", linestyle="-", linewidth=1.0, markersize=3, label="1.5 IQR whiskers/outliers")
mean_handle = Line2D([0], [0], color="black", marker="D", markerfacecolor="indianred", linestyle="None", markersize=4.5, label="mean")
median_handle = Line2D([0], [0], color="#fc3468", linewidth=1.5, label="median")
figure.legend(
    handles=class_handles + [iqr_handle, mean_handle, median_handle],
    frameon=False,
    ncol=len(class_handles) + 3,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.02),
    fontsize=FIGURE_X_FONT_SIZE,
)
figure.legend(
    handles=pairwise_handles + sampling_handles,
    frameon=False,
    ncol=len(pairwise_handles) + len(sampling_handles),
    loc="lower center",
    bbox_to_anchor=(0.5, -0.015),
    fontsize=FIGURE_X_FONT_SIZE,
)
figure.suptitle(
    "Spectral response, regional reflectance, and separability of predicted FVC classes",
    fontsize=FIGURE_X_SUPTITLE_FONT_SIZE,
    fontweight="bold",
    y=1.045,
)
figure.savefig(FIGURE_X_OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.close(figure)

figure_x_inputs = pd.DataFrame(
    [
        {"Input": "MicaSense label", "Path": mica_label},
        {"Input": "HYSPEC label", "Path": ", ".join(hyspec_labels)},
        {"Input": "Stitched class spectra CSV", "Path": str(OUTPUT_STITCHED_CLASS_CSV)},
        {"Input": "Stitched tile spectra CSV", "Path": str(OUTPUT_STITCHED_TILE_CSV)},
        {"Input": "Figure output PNG", "Path": str(FIGURE_X_OUTPUT_PNG)},
        {"Input": "Pairwise separability CSV", "Path": str(FIGURE_X_SEPARABILITY_CSV)},
        {"Input": "Boxplot statistics CSV", "Path": str(FIGURE_X_BOXPLOT_STATS_CSV)},
    ]
)
print(f"Saved Figure X to: {FIGURE_X_OUTPUT_PNG}")
print(f"Saved pairwise separability, including MicaSense and HYSPEC s152, to: {FIGURE_X_SEPARABILITY_CSV}")
print(f"Saved boxplot statistics to: {FIGURE_X_BOXPLOT_STATS_CSV}")
display(figure_x_metadata)
display(figure_x_inputs)
display(figure_x_boxplot_stats.round(3))
display(figure_x_separability.groupby(["Label", "Pair"], as_index=False).size().head(12))
