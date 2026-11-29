#!/usr/bin/env python3
"""Plot spectral relevance for the selected MicaSense and HYSPEC models."""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

try:
    from IPython.display import display
except ImportError:

    def display(value) -> None:
        print(value)


REPO_ROOT = Path(os.environ.get("REPO_ROOT", "/home/laura/Documents/code/fvc_function")).expanduser()
MODEL_DIR = REPO_ROOT / "phase_3_models/unet_site_models"
ENV_PYTHON = Path(os.environ.get("ENV_PYTHON", "/home/laura/.local/share/mamba/envs/fvc_function/bin/python")).expanduser()
SITE_ROOT = Path(os.environ.get("SITE_ROOT", "/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001")).expanduser()

CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}
CLASS_COLORS = {0: "#dae22f", 1: "#6332ea", 2: "#e346ee"}
SPECTRAL_REGIONS = {
    "VIS": (400.0, 700.0),
    "Red-edge": (700.0, 750.0),
    "NIR": (750.0, 950.0),
    "SWIR": (950.0, 1600.0),
}
MICA_SPECTRAL_REGIONS = {
    "VIS": (400.0, 700.0),
    "Red-edge": (700.0, 750.0),
    "NIR": (750.0, 850.0),
}

SPECTRAL_RELEVANCE_SCRIPT = MODEL_DIR / "post_inference/spectral_relevance_best_model.py"
SPECTRAL_RELEVANCE_DEVICE = os.environ.get("SPECTRAL_RELEVANCE_DEVICE", "cpu").strip().lower()
SPECTRAL_RELEVANCE_RUN_GRADIENTS = os.environ.get("SPECTRAL_RELEVANCE_RUN_GRADIENTS", "0").strip().lower() in {"1", "true", "yes", "on"}
SPECTRAL_RELEVANCE_FORCE_REFRESH = os.environ.get("SPECTRAL_RELEVANCE_FORCE_REFRESH", "0").strip().lower() in {"1", "true", "yes", "on"}
SPECTRAL_RELEVANCE_CROP_SIZE = int(os.environ.get("SPECTRAL_RELEVANCE_CROP_SIZE", "76"))
SPECTRAL_RELEVANCE_CPU_THREADS = int(os.environ.get("SPECTRAL_RELEVANCE_CPU_THREADS", "4"))
CLASS_WEIGHTS = os.environ.get("CLASS_WEIGHTS", "1,2,1")

COMPARISON_DIR_NAME = "mica_hyspec_overall_spectral_relevance_comparison"
COMPARISON_GATE_NAME = "mica_hyspec_overall_spectral_relevance_comparison.png"
COMPARISON_CLASS_NAME = "mica_hyspec_overall_class_spectral_relevance_comparison.png"
SUMMARY_NAME = "mica_hyspec_overall_spectral_relevance_summary.csv"
RASTER_SUFFIXES = {".dat", ".img", ".tif", ".tiff"}
OVERALL_PLOT_FONT_SIZE = 18
OVERALL_PLOT_LINEWIDTH = 2.6
OVERALL_PLOT_TOP_MARKER_SIZE = 80


@dataclass(frozen=True)
class RelevanceSpec:
    key: str
    label: str
    sensor: str
    checkpoint_dir: Path
    predictor_tile: Path
    mask_tile: Path
    inference_dir: Path
    prediction_stem: str
    overall_predictor_dir: Path
    overall_prediction_dir: Path
    tile_size: int
    crop_size: int
    reflectance_scale: float
    regions: dict[str, tuple[float, float]]
    expected_overall_tiles: int = 15

    @property
    def output_dir(self) -> Path:
        return self.checkpoint_dir / "post_inference" / f"{self.key}_overall_spectral_relevance"

    @property
    def output_stem(self) -> str:
        return f"{self.key}_overall_best_model"

    @property
    def relevance_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_spectral_relevance.csv"

    @property
    def class_relevance_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_spectral_relevance_by_class.csv"

    @property
    def tile_class_relevance_csv(self) -> Path:
        return self.output_dir / f"{self.output_stem}_spectral_relevance_by_tile_class.csv"

    @property
    def relevance_png(self) -> Path:
        return self.output_dir / f"{self.output_stem}_spectral_relevance.png"

    @property
    def class_relevance_png(self) -> Path:
        return self.output_dir / f"{self.output_stem}_spectral_relevance_by_class.png"

    @property
    def comparison_dir(self) -> Path:
        return self.checkpoint_dir / "post_inference" / COMPARISON_DIR_NAME


def _checkpoint_tag_from_path(path: Path) -> str:
    match = re.search(r"block_(\d+)_epoch_(\d+)", path.stem)
    return f"block{match.group(1)}_epoch{match.group(2)}" if match else path.stem


def _best_checkpoint(checkpoint_dir: Path) -> Path:
    summary_file = checkpoint_dir / "best_model_paths_and_validation_losses.txt"
    rows = []
    if summary_file.exists():
        flat = re.sub(r"\s+", " ", summary_file.read_text())
        pattern = re.compile(r"Best model for Block (?P<block>\d+) saved at: (?P<path>\S+\.pth) with validation loss: (?P<loss>[0-9.eE+-]+)")
        for match in pattern.finditer(flat):
            raw_path = Path(match.group("path"))
            candidates = [raw_path, checkpoint_dir / raw_path.name]
            for candidate in candidates:
                if candidate.exists():
                    rows.append({"Checkpoint": candidate, "ValLoss": float(match.group("loss"))})
                    break
    if rows:
        return Path(pd.DataFrame(rows).sort_values("ValLoss").iloc[0]["Checkpoint"])

    candidates = sorted(
        checkpoint_dir.glob("block_*_epoch_*.pth"),
        key=lambda path: int(re.search(r"_epoch_(\d+)\.pth$", path.name).group(1)),
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    return candidates[-1]


def _best_prediction(spec: RelevanceSpec, checkpoint_path: Path) -> Path:
    checkpoint_tag = _checkpoint_tag_from_path(checkpoint_path)
    expected = spec.inference_dir / f"{spec.prediction_stem}_{spec.checkpoint_dir.name}_{checkpoint_tag}_prediction.tif"
    if expected.exists():
        return expected

    candidates = sorted(
        path
        for path in spec.inference_dir.glob(f"{spec.prediction_stem}_{spec.checkpoint_dir.name}_*_prediction.tif")
        if "uncertainty" not in path.stem.lower()
    )
    if not candidates:
        raise FileNotFoundError(f"No prediction mask found for {spec.label} under {spec.inference_dir}")
    return candidates[-1]


def _tile_id(path: Path) -> str:
    match = re.search(r"(?:^|_)(?:tile|tiles_(?:hyper|multi)spectral_)(\d+)(?:_|$)", path.stem)
    if not match:
        raise ValueError(f"Could not parse tile ID from {path.name}")
    return match.group(1)


def _raster_files(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Raster directory does not exist: {directory}")
    return [path for path in sorted(directory.iterdir()) if path.is_file() and path.suffix.lower() in RASTER_SUFFIXES]


def _overall_stitched_pairs(spec: RelevanceSpec) -> list[tuple[str, Path, Path]]:
    predictors = {}
    for predictor_path in _raster_files(spec.overall_predictor_dir):
        predictors[_tile_id(predictor_path)] = predictor_path

    pairs = []
    for prediction_path in _raster_files(spec.overall_prediction_dir):
        if not prediction_path.stem.endswith("_stitched"):
            continue
        tile_id = _tile_id(prediction_path)
        predictor_path = predictors.get(tile_id)
        if predictor_path is None:
            continue
        with rasterio.open(predictor_path) as predictor_src, rasterio.open(prediction_path) as prediction_src:
            predictor_shape = (predictor_src.height, predictor_src.width)
            prediction_shape = (prediction_src.height, prediction_src.width)
        if predictor_shape != prediction_shape:
            raise ValueError(
                f"Overall predictor/prediction grids do not match for {spec.label} tile {tile_id}: "
                f"{predictor_shape} vs {prediction_shape}"
            )
        pairs.append((tile_id, predictor_path, prediction_path))

    pairs = sorted(pairs, key=lambda item: int(item[0]))
    if len(pairs) != int(spec.expected_overall_tiles):
        raise ValueError(f"{spec.label} expected {spec.expected_overall_tiles} stitched pairs, found {len(pairs)}")
    return pairs


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(values.shape, np.nan, dtype=np.float64)
    max_value = np.nanmax(np.abs(values[finite]))
    if max_value <= 0:
        return np.zeros(values.shape, dtype=np.float64)
    return values / max_value


def _read_reflectance_cube(path: Path, reflectance_scale: float) -> tuple[np.ndarray, float | int | None]:
    with rasterio.open(path) as src:
        cube = src.read().astype(np.float32)
        nodata = src.nodata
    if reflectance_scale and reflectance_scale != 1.0:
        cube /= float(reflectance_scale)
        if nodata is not None:
            nodata = float(nodata) / float(reflectance_scale)
    if nodata is not None and np.isfinite(nodata):
        cube = np.where(cube == nodata, np.nan, cube)
    return np.where(np.isfinite(cube), cube, np.nan), nodata


def _read_prediction_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        prediction = src.read(1)
        if src.nodata is not None:
            prediction = np.where(prediction == src.nodata, -1, prediction)
    return prediction


def _class_gate_reflectance_relevance_for_pair(
    relevance: pd.DataFrame,
    spec: RelevanceSpec,
    predictor_tile: Path,
    prediction_mask: Path,
    base_tile: str,
) -> pd.DataFrame:
    cube, _ = _read_reflectance_cube(predictor_tile, spec.reflectance_scale)
    prediction = _read_prediction_mask(prediction_mask)
    if cube.shape[1:] != prediction.shape:
        raise ValueError(f"Predictor/prediction grids do not match for {spec.label}: {cube.shape[1:]} vs {prediction.shape}")

    rows = []
    for class_id, class_name in CLASS_NAMES.items():
        class_mask = prediction == int(class_id)
        if not np.any(class_mask):
            continue
        class_mean = np.nanmean(cube[:, class_mask], axis=1)
        for band_index, wavelength_nm in enumerate(relevance["WavelengthNm"].to_numpy(dtype=np.float64)):
            rows.append(
                {
                    "Label": spec.label,
                    "Sensor": spec.sensor,
                    "BaseTile": f"tile{base_tile}",
                    "ClassId": int(class_id),
                    "Class": class_name,
                    "Band": int(relevance.iloc[band_index]["Band"]),
                    "WavelengthNm": float(wavelength_nm),
                    "MeanReflectance": float(class_mean[band_index]),
                    "NPixels": int(np.count_nonzero(class_mask)),
                    "PredictorTile": str(predictor_tile),
                    "PredictionMask": str(prediction_mask),
                }
            )
    return pd.DataFrame(rows)


def _overall_class_gate_reflectance_relevance(relevance: pd.DataFrame, spec: RelevanceSpec) -> pd.DataFrame:
    tile_frames = [
        _class_gate_reflectance_relevance_for_pair(relevance, spec, predictor_tile, prediction_mask, tile_id)
        for tile_id, predictor_tile, prediction_mask in _overall_stitched_pairs(spec)
    ]
    tile_relevance = pd.concat(tile_frames, ignore_index=True)
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    tile_relevance.to_csv(spec.tile_class_relevance_csv, index=False)

    class_relevance = tile_relevance.groupby(
        ["Label", "Sensor", "ClassId", "Class", "Band", "WavelengthNm"],
        as_index=False,
    ).agg(
        MeanReflectance=("MeanReflectance", "mean"),
        SDReflectance=("MeanReflectance", "std"),
        NTiles=("BaseTile", "nunique"),
        NPixels=("NPixels", "sum"),
    )
    class_relevance["SDReflectance"] = class_relevance["SDReflectance"].fillna(0.0)
    gate_lookup = relevance[["Band", "InputSpectralGateNorm"]].copy()
    class_relevance = class_relevance.merge(gate_lookup, on="Band", how="left")
    class_relevance["GateReflectanceRelevanceRaw"] = class_relevance["MeanReflectance"] * class_relevance["InputSpectralGateNorm"]
    class_relevance["GateReflectanceRelevance"] = np.nan
    for class_id in CLASS_NAMES:
        class_mask = class_relevance["ClassId"] == int(class_id)
        class_relevance.loc[class_mask, "GateReflectanceRelevance"] = _normalize(
            class_relevance.loc[class_mask, "GateReflectanceRelevanceRaw"].to_numpy(dtype=np.float64)
        )
    return class_relevance


def _shade_spectral_regions(axis, regions: dict[str, tuple[float, float]]) -> None:
    for index, (region_name, (start_nm, end_nm)) in enumerate(regions.items()):
        axis.axvspan(start_nm, end_nm, color="#eeeeee" if index % 2 == 0 else "#f7f7f7", alpha=0.45, zorder=0)
        axis.text(
            (start_nm + end_nm) / 2,
            0.98,
            region_name,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=OVERALL_PLOT_FONT_SIZE,
            color="#555555",
        )


def _run_relevance_helper(spec: RelevanceSpec, checkpoint_path: Path, prediction_mask: Path) -> None:
    if spec.relevance_csv.exists() and not SPECTRAL_RELEVANCE_FORCE_REFRESH:
        return

    run_env = os.environ.copy()
    run_env["MPLBACKEND"] = "Agg"
    command = [
        str(ENV_PYTHON),
        str(SPECTRAL_RELEVANCE_SCRIPT),
        "--model-dir", str(MODEL_DIR),
        "--predictor-tile", str(spec.predictor_tile),
        "--prediction-mask", str(prediction_mask),
        "--mask-tile", str(spec.mask_tile),
        "--checkpoint-dir", str(spec.checkpoint_dir),
        "--checkpoint-path", str(checkpoint_path),
        "--output-dir", str(spec.output_dir),
        "--output-stem", spec.output_stem,
        "--tile-size", str(spec.tile_size),
        "--crop-size", str(spec.crop_size),
        "--reflectance-scale", str(spec.reflectance_scale),
        "--class-weights", str(CLASS_WEIGHTS),
        "--device", SPECTRAL_RELEVANCE_DEVICE,
        "--cpu-threads", str(SPECTRAL_RELEVANCE_CPU_THREADS),
    ]
    if not SPECTRAL_RELEVANCE_RUN_GRADIENTS:
        command.append("--skip-gradients")

    result = subprocess.run(
        command,
        cwd=MODEL_DIR,
        env=run_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout[-6000:])
    if result.returncode != 0:
        raise RuntimeError(f"Spectral relevance refresh failed for {spec.label} with return code {result.returncode}")


def _load_sensor_relevance(spec: RelevanceSpec) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    checkpoint_path = _best_checkpoint(spec.checkpoint_dir)
    prediction_mask = _best_prediction(spec, checkpoint_path)
    _run_relevance_helper(spec, checkpoint_path, prediction_mask)
    if not spec.relevance_csv.exists():
        raise FileNotFoundError(f"Spectral relevance table was not created: {spec.relevance_csv}")

    relevance = pd.read_csv(spec.relevance_csv)
    relevance["Label"] = spec.label
    relevance["Sensor"] = spec.sensor
    relevance["Checkpoint"] = str(checkpoint_path)
    relevance["PredictionMask"] = str(prediction_mask)
    relevance["PredictorTile"] = str(spec.predictor_tile)
    relevance["CropSize"] = int(spec.crop_size)

    class_relevance = _overall_class_gate_reflectance_relevance(relevance, spec)
    class_relevance.to_csv(spec.class_relevance_csv, index=False)
    return relevance, class_relevance, checkpoint_path, prediction_mask


def _plot_integrated_relevance(relevance_frames: list[pd.DataFrame], specs: list[RelevanceSpec]) -> list[Path]:
    figure, axes = plt.subplots(len(specs), 1, figsize=(13.5, 4.2 * len(specs)), constrained_layout=True, squeeze=False)
    for axis, relevance, spec in zip(axes.ravel(), relevance_frames, specs):
        _shade_spectral_regions(axis, spec.regions)
        axis.plot(relevance["WavelengthNm"], relevance["InputSpectralGateNorm"], color="#1f77b4", linewidth=OVERALL_PLOT_LINEWIDTH)
        top_gate = relevance.sort_values("InputSpectralGate", ascending=False).head(min(10, len(relevance)))
        axis.scatter(top_gate["WavelengthNm"], top_gate["InputSpectralGateNorm"], color="#d62728", s=OVERALL_PLOT_TOP_MARKER_SIZE, zorder=3, label="top gate bands")
        axis.set_title(f"{spec.label}: learned input spectral gate", loc="left", fontweight="bold", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.set_xlabel("Wavelength (nm)", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.set_ylabel("Normalised gate weight", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.tick_params(axis="both", labelsize=OVERALL_PLOT_FONT_SIZE)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, loc="upper right", fontsize=OVERALL_PLOT_FONT_SIZE, markerscale=1.35, handlelength=2.8, handletextpad=0.9)
    figure.suptitle("Overall spectral relevance for MicaSense and HYSPEC models", fontsize=OVERALL_PLOT_FONT_SIZE, fontweight="bold")
    output_paths = []
    for spec in specs:
        spec.comparison_dir.mkdir(parents=True, exist_ok=True)
        output_path = spec.comparison_dir / COMPARISON_GATE_NAME
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
    plt.close(figure)
    return output_paths


def _plot_single_class_relevance(class_relevance: pd.DataFrame, spec: RelevanceSpec) -> None:
    figure, axis = plt.subplots(1, 1, figsize=(13.5, 4.2), constrained_layout=True)
    _shade_spectral_regions(axis, spec.regions)
    for class_id, class_name in CLASS_NAMES.items():
        subset = class_relevance[class_relevance["ClassId"] == int(class_id)]
        if subset.empty:
            continue
        axis.plot(
            subset["WavelengthNm"],
            subset["GateReflectanceRelevance"],
            color=CLASS_COLORS.get(class_id, "#666666"),
            linewidth=OVERALL_PLOT_LINEWIDTH,
            label=class_name,
        )
    axis.set_title(f"{spec.label}: gate-weighted class reflectance relevance", loc="left", fontweight="bold", fontsize=OVERALL_PLOT_FONT_SIZE)
    axis.set_xlabel("Wavelength (nm)", fontsize=OVERALL_PLOT_FONT_SIZE)
    axis.set_ylabel("Normalised relevance", fontsize=OVERALL_PLOT_FONT_SIZE)
    axis.tick_params(axis="both", labelsize=OVERALL_PLOT_FONT_SIZE)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, ncol=len(CLASS_NAMES), loc="upper right", fontsize=OVERALL_PLOT_FONT_SIZE, handlelength=2.8, handletextpad=0.9)
    figure.savefig(spec.class_relevance_png, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _plot_class_relevance(class_frames: list[pd.DataFrame], specs: list[RelevanceSpec]) -> list[Path]:
    figure, axes = plt.subplots(len(specs), 1, figsize=(13.5, 4.2 * len(specs)), constrained_layout=True, squeeze=False)
    for axis, class_relevance, spec in zip(axes.ravel(), class_frames, specs):
        _plot_single_class_relevance(class_relevance, spec)
        _shade_spectral_regions(axis, spec.regions)
        for class_id, class_name in CLASS_NAMES.items():
            subset = class_relevance[class_relevance["ClassId"] == int(class_id)]
            if subset.empty:
                continue
            axis.plot(
                subset["WavelengthNm"],
                subset["GateReflectanceRelevance"],
                color=CLASS_COLORS.get(class_id, "#666666"),
                linewidth=OVERALL_PLOT_LINEWIDTH,
                label=class_name,
            )
        axis.set_title(f"{spec.label}: gate-weighted class reflectance relevance", loc="left", fontweight="bold", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.set_xlabel("Wavelength (nm)", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.set_ylabel("Normalised relevance", fontsize=OVERALL_PLOT_FONT_SIZE)
        axis.tick_params(axis="both", labelsize=OVERALL_PLOT_FONT_SIZE)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, ncol=len(CLASS_NAMES), loc="upper right", fontsize=OVERALL_PLOT_FONT_SIZE, handlelength=2.8, handletextpad=0.9)
    figure.suptitle("Overall class-wise spectral relevance for predicted FVC classes", fontsize=OVERALL_PLOT_FONT_SIZE, fontweight="bold")
    output_paths = []
    for spec in specs:
        spec.comparison_dir.mkdir(parents=True, exist_ok=True)
        output_path = spec.comparison_dir / COMPARISON_CLASS_NAME
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        output_paths.append(output_path)
    plt.close(figure)
    return output_paths


def _summary_table(relevance_frames: list[pd.DataFrame], class_frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for relevance in relevance_frames:
        sensor = str(relevance["Sensor"].iloc[0])
        label = str(relevance["Label"].iloc[0])
        for _, row in relevance.sort_values("InputSpectralGate", ascending=False).head(10).iterrows():
            rows.append(
                {
                    "Label": label,
                    "Sensor": sensor,
                    "Metric": "InputSpectralGate",
                    "Class": "all",
                    "Band": int(row["Band"]),
                    "WavelengthNm": float(row["WavelengthNm"]),
                    "Value": float(row["InputSpectralGate"]),
                    "NormalizedValue": float(row["InputSpectralGateNorm"]),
                }
            )
    for class_relevance in class_frames:
        for class_name, class_frame in class_relevance.groupby("Class", sort=False):
            for _, row in class_frame.sort_values("GateReflectanceRelevance", ascending=False).head(5).iterrows():
                rows.append(
                    {
                        "Label": str(row["Label"]),
                        "Sensor": str(row["Sensor"]),
                        "Metric": "GateReflectanceRelevance",
                        "Class": str(class_name),
                        "Band": int(row["Band"]),
                        "WavelengthNm": float(row["WavelengthNm"]),
                        "Value": float(row["GateReflectanceRelevance"]),
                        "NormalizedValue": float(row["GateReflectanceRelevance"]),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    specs = [
        RelevanceSpec(
            key="mica_s304",
            label="MicaSense s304 overall stitched 15 tiles",
            sensor="MicaSense",
            checkpoint_dir=SITE_ROOT / "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust",
            predictor_tile=SITE_ROOT / "inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152/tiles_multispectral_54_r01_c01.dat",
            mask_tile=SITE_ROOT / "inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152/mask_tiles_multispectral_54_r01_c01.tif",
            inference_dir=SITE_ROOT / "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/inference_tile54",
            prediction_stem="tiles_multispectral_54_r01_c01",
            overall_predictor_dir=SITE_ROOT / "inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_608grid",
            overall_prediction_dir=SITE_ROOT / "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/inference_all_tiles_stitched_patch304",
            tile_size=304,
            crop_size=SPECTRAL_RELEVANCE_CROP_SIZE,
            reflectance_scale=10000.0,
            regions=MICA_SPECTRAL_REGIONS,
        ),
        RelevanceSpec(
            key="hyspec_s152",
            label="HYSPEC s152 overall stitched 15 tiles",
            sensor="HYSPEC",
            checkpoint_dir=SITE_ROOT / "outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152",
            predictor_tile=SITE_ROOT / "inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76/tiles_hyperspectral_54_r01_c01.dat",
            mask_tile=SITE_ROOT / "inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76/mask_tiles_hyperspectral_54_r01_c01.tif",
            inference_dir=SITE_ROOT / "outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/inference_tile54",
            prediction_stem="tiles_hyperspectral_54_r01_c01",
            overall_predictor_dir=SITE_ROOT / "inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px",
            overall_prediction_dir=SITE_ROOT / "outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/inference_all_tiles_stitched_patch152",
            tile_size=152,
            crop_size=SPECTRAL_RELEVANCE_CROP_SIZE,
            reflectance_scale=10000.0,
            regions=SPECTRAL_REGIONS,
        ),
    ]

    relevance_frames = []
    class_frames = []
    metadata_rows = []
    for spec in specs:
        relevance, class_relevance, checkpoint_path, prediction_mask = _load_sensor_relevance(spec)
        relevance_frames.append(relevance)
        class_frames.append(class_relevance)
        metadata_rows.append(
            {
                "Label": spec.label,
                "Sensor": spec.sensor,
                "Checkpoint": str(checkpoint_path),
                "PredictorTile": str(spec.predictor_tile),
                "PredictionMask": str(prediction_mask),
                "OverallPredictorDir": str(spec.overall_predictor_dir),
                "OverallPredictionDir": str(spec.overall_prediction_dir),
                "RelevanceCSV": str(spec.relevance_csv),
                "ClassRelevanceCSV": str(spec.class_relevance_csv),
                "TileClassRelevanceCSV": str(spec.tile_class_relevance_csv),
                "OverallTiles": int(class_relevance["NTiles"].max()) if "NTiles" in class_relevance else 0,
                "Bands": int(len(relevance)),
            }
        )

    comparison_gate_paths = _plot_integrated_relevance(relevance_frames, specs)
    comparison_class_paths = _plot_class_relevance(class_frames, specs)
    summary = _summary_table(relevance_frames, class_frames)
    summary_paths = []
    for spec in specs:
        spec.comparison_dir.mkdir(parents=True, exist_ok=True)
        summary_path = spec.comparison_dir / SUMMARY_NAME
        summary.to_csv(summary_path, index=False)
        summary_paths.append(summary_path)

    print("Saved overall MicaSense/HYSPEC spectral gate comparison to:")
    for path in comparison_gate_paths:
        print(f"  {path}")
    print("Saved overall MicaSense/HYSPEC class relevance comparison to:")
    for path in comparison_class_paths:
        print(f"  {path}")
    print("Saved top-band summary to:")
    for path in summary_paths:
        print(f"  {path}")
    print("Saved per-sensor class relevance plots to:")
    for spec in specs:
        print(f"  {spec.class_relevance_png}")
    display(pd.DataFrame(metadata_rows))
    display(summary.round(5))


if __name__ == "__main__":
    main()
