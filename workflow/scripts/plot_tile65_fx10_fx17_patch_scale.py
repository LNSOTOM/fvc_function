#!/usr/bin/env python3
"""Build a Tile 65 qualitative FX10-FX17 patch-scale figure.

The top row uses the 304 px FX10-FX17 predictor for RGB and the matching 304 px
reference mask. Prediction panels are stitched into a 304 x 304 frame from each
scale's own patch grid: 152 px uses 3 x 3 patches, 224 px uses 2 x 2 patches,
and 304 px uses the single 304 px tile.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "phase_3_models/unet_site_models"
DEFAULT_ENV_PYTHON = Path(os.environ.get("ENV_PYTHON", "/home/laura/.local/share/mamba/envs/fvc_function/bin/python"))
DEFAULT_SITE_ROOT = Path("/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001")
DEFAULT_TILE_ID = 65
CONTEXT_SIZE = 304
RGB_BANDS_1BASED = (83, 50, 19)
AUTO_CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}
CLASS_COLORS = {-1: "#b7b7b7", 0: "#dae22f", 1: "#6332ea", 2: "#e346ee", 255: "#b7b7b7"}
NODATA_CLASS = 255
UNCERTAINTY_CMAP = sns.color_palette("coolwarm", as_cmap=True)
UNCERTAINTY_CMAP.set_bad(CLASS_COLORS[-1])
FIGURE_FONT_SIZE = 18
LEGEND_MARKER_SIZE = 32


@dataclass(frozen=True)
class ScaleConfig:
    predictor_dir: Path
    patch_size: int
    grid_n: int
    stride: int
    naming: str


@dataclass(frozen=True)
class VariantConfig:
    label: str
    suffix: str
    sensor_profile_suffix: str
    spectral_mode: str
    use_transformer: bool
    class_weights: str | None = None


VARIANTS = {
    "M1": VariantConfig("M1", "aug", "aug", "no_spectral", False),
    "M3": VariantConfig("M3", "aug_spectral_weights", "aug_spectral_weights", "enhanced", False, "1,2,1"),
    "M5": VariantConfig("M5", "aug_spec_transformer_weights", "aug_spec_transformer_weights", "enhanced", True, "1,2,1"),
}
CLASS_IDS = np.array(AUTO_CLASS_IDS, dtype=np.uint8)
CLASS_TO_INDEX = {int(class_id): index for index, class_id in enumerate(CLASS_IDS.tolist())}


def scale_configs(site_root: Path) -> dict[str, ScaleConfig]:
    return {
        "152": ScaleConfig(
            site_root / "inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76",
            patch_size=152,
            grid_n=3,
            stride=76,
            naming="grid",
        ),
        "224": ScaleConfig(
            site_root / "inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_215_trim_224x2x2_crop304",
            patch_size=224,
            grid_n=2,
            stride=80,
            naming="grid",
        ),
        "304": ScaleConfig(
            site_root / "inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px",
            patch_size=304,
            grid_n=1,
            stride=0,
            naming="single",
        ),
    }


def bool_arg(raw_value: str) -> bool:
    value = str(raw_value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {raw_value!r}")


def read_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def read_image_chw(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def robust_rgb(image_chw: np.ndarray, bands_1based: tuple[int, int, int] = RGB_BANDS_1BASED) -> np.ndarray:
    bands = [band - 1 for band in bands_1based]
    bands = [band for band in bands if 0 <= band < image_chw.shape[0]]
    if len(bands) < 3:
        bands = np.linspace(0, image_chw.shape[0] - 1, num=min(3, image_chw.shape[0]), dtype=int).tolist()
    rgb = np.moveaxis(image_chw[bands[:3]].astype(np.float32), 0, -1)
    out = np.zeros_like(rgb, dtype=np.float32)
    for channel_index in range(rgb.shape[-1]):
        channel = rgb[..., channel_index]
        finite = np.isfinite(channel)
        if not np.any(finite):
            continue
        lo, hi = np.nanpercentile(channel[finite], [2, 98])
        if hi <= lo:
            hi = lo + 1
        out[..., channel_index] = np.clip((channel - lo) / (hi - lo), 0, 1)
    return out


def class_cmap_and_norm() -> tuple[ListedColormap, BoundaryNorm]:
    ordered_values = [-1, *AUTO_CLASS_IDS, NODATA_CLASS]
    colors = [CLASS_COLORS.get(value, "#000000") for value in ordered_values]
    cmap = ListedColormap(colors)
    boundaries = [ordered_values[0] - 0.5] + [value + 0.5 for value in ordered_values]
    norm = BoundaryNorm(boundaries, cmap.N)
    return cmap, norm


def legend_handles() -> list[plt.Line2D]:
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=CLASS_COLORS[-1], label="ignore/nodata", markersize=LEGEND_MARKER_SIZE),
    ]
    handles.extend(
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=CLASS_COLORS[class_id],
            label=CLASS_NAMES.get(class_id, f"class_{class_id}"),
            markersize=LEGEND_MARKER_SIZE,
        )
        for class_id in AUTO_CLASS_IDS
    )
    return handles


def checkpoint_tag(path: Path) -> str:
    match = re.search(r"block[_-]?(\d+).*epoch[_-]?(\d+)", path.stem)
    return f"block{match.group(1)}_epoch{match.group(2)}" if match else path.stem


def checkpoint_dir(site_root: Path, variant: VariantConfig, scale: str) -> Path:
    return site_root / "outputs_ecosystems/medium" / f"FX10_FX17_215_trim_{variant.suffix}_s{scale}"


def parse_best_models_file(directory: Path) -> pd.DataFrame:
    best_file = directory / "best_model_paths_and_validation_losses.txt"
    rows = []
    if not best_file.exists():
        return pd.DataFrame(rows)
    for line in best_file.read_text(errors="ignore").splitlines():
        if ".pth" not in line:
            continue
        checkpoint_match = re.search(r"([^\s,;]+\.pth)", line)
        if checkpoint_match is None:
            continue
        raw_path = Path(checkpoint_match.group(1))
        path = raw_path if raw_path.is_absolute() else directory / raw_path.name
        remapped_path = directory / path.name
        if not path.exists() and remapped_path.exists():
            path = remapped_path
        loss_match = re.search(r"validation loss:\s*([0-9.eE+-]+)", line, flags=re.IGNORECASE)
        val_loss = float(loss_match.group(1)) if loss_match else float("nan")
        block_match = re.search(r"block[_-]?(\d+)", path.name)
        rows.append({"Block": int(block_match.group(1)) if block_match else np.nan, "Checkpoint": path, "ValLoss": val_loss})
    return pd.DataFrame(rows)


def fallback_latest_checkpoint(directory: Path, block_num: int) -> Path | None:
    candidates = sorted(directory.glob(f"block_{block_num}_epoch_*.pth"))
    if not candidates:
        candidates = sorted(directory.glob(f"block{block_num}_epoch*.pth"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: int(re.search(r"epoch[_-]?(\d+)", path.stem).group(1)))


def resolve_best_checkpoint(directory: Path) -> tuple[Path, pd.DataFrame]:
    summary = parse_best_models_file(directory)
    if not summary.empty:
        valid = summary[summary["Checkpoint"].apply(lambda path: Path(path).exists())]
        if not valid.empty and valid["ValLoss"].notna().any():
            best_row = valid.sort_values("ValLoss").iloc[0]
            return Path(best_row["Checkpoint"]), summary
        if not valid.empty:
            return Path(valid.iloc[0]["Checkpoint"]), summary

    fallback_rows = []
    for block_num in (1, 2, 3):
        path = fallback_latest_checkpoint(directory, block_num)
        if path is not None:
            fallback_rows.append({"Block": block_num, "Checkpoint": path, "ValLoss": float("nan")})
    if not fallback_rows:
        raise FileNotFoundError(f"No checkpoints found in {directory}")
    fallback_df = pd.DataFrame(fallback_rows)
    best_path = max(
        (row["Checkpoint"] for _, row in fallback_df.iterrows()),
        key=lambda path: int(re.search(r"epoch[_-]?(\d+)", path.stem).group(1)),
    )
    return best_path, fallback_df


def patch_stem(tile_id: int, config: ScaleConfig, row_idx: int, col_idx: int) -> str:
    if config.naming == "single":
        return f"tiles_hyperspectral_{tile_id}"
    return f"tiles_hyperspectral_{tile_id}_r{row_idx:02d}_c{col_idx:02d}"


def prediction_suffix(directory: Path, tag: str) -> str:
    return f"{directory.name}_{tag}_prediction.tif"


def find_existing_prediction(directory: Path, stem: str, expected_output: Path, tile_id: int) -> Path:
    if expected_output.exists():
        return expected_output
    pattern = f"{stem}_{directory.name}_*_prediction.tif"
    for subdir in ("inference_all_predictor_tiles", f"inference_tile{tile_id}", "inference_tile54"):
        for candidate in sorted((directory / subdir).glob(pattern)):
            if candidate.exists():
                return candidate
    return expected_output


def uncertainty_path(output_mask: Path) -> Path:
    return output_mask.with_name(f"{output_mask.stem}_raw_epistemic_uncertainty_mean_mc_dropout_std.tif")


def build_inference_env(
    repo_root: Path,
    directory: Path,
    checkpoint_path: Path,
    variant: VariantConfig,
    scale: str,
    tile_size: int,
    *,
    pytorch_backend: bool,
) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath_parts = [str(MODEL_DIR), str(repo_root)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            "SENSOR_PROFILE": f"fx10_fx17_215_trim_{variant.sensor_profile_suffix}_s{scale}",
            "CHECKPOINT_DIR_OVERRIDE": str(directory),
            "INFERENCE_CHECKPOINT_PATH": str(checkpoint_path),
            "FVC_DETECTED_CHANNELS": "296",
            "FVC_OUT_CHANNELS": "3",
            "SPECTRAL_EXPERIMENT_MODE": variant.spectral_mode,
            "USE_SPECTRAL_TRANSFORMER": "1" if variant.use_transformer else "0",
            "USE_INT16_INPUT_STORAGE": "1",
            "PATCH_SIZE": str(tile_size),
            "INFERENCE_TILE_SIZE": str(tile_size),
        }
    )
    if pytorch_backend:
        env["INFERENCE_BACKEND"] = "pytorch"
    if variant.class_weights is not None:
        env["CLASS_WEIGHTS"] = os.environ.get("CLASS_WEIGHTS", variant.class_weights)
    else:
        env.pop("CLASS_WEIGHTS", None)
    return env


def run_subprocess(command: list[str], env: dict[str, str], cwd: Path, *, label: str) -> None:
    print(f"Running {label}: {' '.join(command)}", flush=True)
    proc = subprocess.run(command, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        print(proc.stdout[-5000:])
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    if proc.stdout.strip():
        print(proc.stdout[-2000:])


def run_prediction(
    env_python: Path,
    repo_root: Path,
    input_tile: Path,
    checkpoint_path: Path,
    directory: Path,
    output_mask: Path,
    variant: VariantConfig,
    scale: str,
    tile_size: int,
) -> None:
    env = build_inference_env(repo_root, directory, checkpoint_path, variant, scale, tile_size, pytorch_backend=True)
    command = [
        str(env_python),
        str(MODEL_DIR / "inference_FVCmapping_streaming.py"),
        "--input-raster",
        str(input_tile),
        "--output-mask",
        str(output_mask),
        "--checkpoint-path",
        str(checkpoint_path),
        "--tile-size",
        str(tile_size),
        "--block-size",
        str(tile_size),
        "--overwrite",
        "--no-output-cog",
    ]
    run_subprocess(command, env, repo_root, label=f"prediction {directory.name} {input_tile.name}")


def run_uncertainty(
    env_python: Path,
    repo_root: Path,
    input_tile: Path,
    checkpoint_path: Path,
    directory: Path,
    output_uncertainty: Path,
    variant: VariantConfig,
    scale: str,
    tile_size: int,
    num_passes: int,
) -> None:
    env = build_inference_env(repo_root, directory, checkpoint_path, variant, scale, tile_size, pytorch_backend=True)
    command = [
        str(env_python),
        str(MODEL_DIR / "inference_tile_uncertainty_streaming.py"),
        "--input-raster",
        str(input_tile),
        "--checkpoint-path",
        str(checkpoint_path),
        "--output-uncertainty",
        str(output_uncertainty),
        "--uncertainty-script",
        str(MODEL_DIR / "inference_uncertainties_mapping.py"),
        "--tile-size",
        str(tile_size),
        "--block-size",
        str(tile_size),
        "--num-passes",
        str(num_passes),
        "--overwrite",
    ]
    run_subprocess(command, env, repo_root, label=f"uncertainty {directory.name} {input_tile.name}")


def collect_prediction_result(args: argparse.Namespace, scale: str, variant: VariantConfig, config: ScaleConfig) -> dict:
    directory = checkpoint_dir(args.site_root, variant, scale)
    result = {
        "scale": scale,
        "variant": variant.label,
        "checkpoint_dir": directory,
        "tag": None,
        "status": "missing",
        "stitched": None,
        "patches": [],
        "missing": [],
        "jobs": [],
    }
    if not directory.exists():
        result["status"] = "no-checkpoint-dir"
        return result
    try:
        checkpoint_path, _ = resolve_best_checkpoint(directory)
    except Exception as exc:
        result["status"] = f"checkpoint-error: {exc}"
        return result
    tag = checkpoint_tag(checkpoint_path)
    result["tag"] = tag

    output_dir = directory / ("inference_all_predictor_tiles" if config.grid_n > 1 else f"inference_tile{args.tile_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    starts = [config.stride * index for index in range(config.grid_n)] if config.grid_n > 1 else [0]
    for row_idx, row_start in enumerate(starts):
        for col_idx, col_start in enumerate(starts):
            stem = patch_stem(args.tile_id, config, row_idx, col_idx)
            predictor_path = config.predictor_dir / f"{stem}.dat"
            expected_output = output_dir / f"{stem}_{prediction_suffix(directory, tag)}"
            output_mask = find_existing_prediction(directory, stem, expected_output, args.tile_id)
            result["jobs"].append(
                {
                    "row_start": row_start,
                    "col_start": col_start,
                    "predictor": predictor_path,
                    "output_mask": output_mask,
                    "uncertainty": uncertainty_path(output_mask),
                }
            )

    for job in result["jobs"]:
        if job["output_mask"].exists():
            continue
        if not job["predictor"].exists():
            result["missing"].append(str(job["predictor"]))
            continue
        if not args.run_inference:
            result["missing"].append(str(job["output_mask"]))
            continue
        run_prediction(
            args.env_python,
            REPO_ROOT,
            job["predictor"],
            checkpoint_path,
            directory,
            job["output_mask"],
            variant,
            scale,
            config.patch_size,
        )

    available = [job for job in result["jobs"] if job["output_mask"].exists()]
    result["patches"] = [str(job["output_mask"]) for job in available]
    if not available:
        result["status"] = "no-predictions"
        return result

    votes = np.zeros((len(CLASS_IDS), CONTEXT_SIZE, CONTEXT_SIZE), dtype=np.uint16)
    for job in available:
        prediction_patch = read_mask(job["output_mask"])
        if prediction_patch.shape != (config.patch_size, config.patch_size):
            result["status"] = f"shape-mismatch {prediction_patch.shape}"
            return result
        row_slice = slice(job["row_start"], job["row_start"] + config.patch_size)
        col_slice = slice(job["col_start"], job["col_start"] + config.patch_size)
        for class_id in CLASS_IDS.tolist():
            votes[CLASS_TO_INDEX[class_id], row_slice, col_slice] += (prediction_patch == class_id).astype(np.uint16)
    vote_totals = votes.sum(axis=0)
    stitched = np.full((CONTEXT_SIZE, CONTEXT_SIZE), NODATA_CLASS, dtype=np.uint8)
    has_votes = vote_totals > 0
    stitched[has_votes] = CLASS_IDS[np.argmax(votes[:, has_votes], axis=0)]
    result["stitched"] = stitched
    result["status"] = "ok" if len(available) == len(result["jobs"]) else f"partial ({len(available)}/{len(result['jobs'])})"
    return result


def read_uncertainty(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        uncertainty = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        uncertainty[uncertainty == nodata] = np.nan
    uncertainty[~np.isfinite(uncertainty)] = np.nan
    return uncertainty


def stitch_uncertainty(args: argparse.Namespace, prediction_result: dict, config: ScaleConfig) -> dict:
    scale = prediction_result["scale"]
    if prediction_result["variant"] != "M5" or prediction_result["tag"] is None:
        return {"scale": scale, "status": "not-run", "stitched": None, "patches": [], "missing": []}
    directory = prediction_result["checkpoint_dir"]
    checkpoint_path, _ = resolve_best_checkpoint(directory)
    missing = []
    available = []
    variant = VARIANTS["M5"]

    for job in prediction_result["jobs"]:
        path = job["uncertainty"]
        if not path.exists():
            if not args.run_uncertainty:
                missing.append(str(path))
                continue
            if not job["predictor"].exists() or not job["output_mask"].exists():
                missing.append(str(path))
                continue
            run_uncertainty(
                args.env_python,
                REPO_ROOT,
                job["predictor"],
                checkpoint_path,
                directory,
                path,
                variant,
                scale,
                config.patch_size,
                args.num_passes,
            )
        if path.exists():
            available.append({**job, "uncertainty": path})

    if not available:
        return {"scale": scale, "status": "no-uncertainty", "stitched": None, "patches": [], "missing": missing}

    uncertainty_sum = np.zeros((CONTEXT_SIZE, CONTEXT_SIZE), dtype=np.float32)
    uncertainty_count = np.zeros((CONTEXT_SIZE, CONTEXT_SIZE), dtype=np.uint16)
    for job in available:
        uncertainty_patch = read_uncertainty(job["uncertainty"])
        if uncertainty_patch.shape != (config.patch_size, config.patch_size):
            return {"scale": scale, "status": f"shape-mismatch {uncertainty_patch.shape}", "stitched": None, "patches": [], "missing": missing}
        valid = np.isfinite(uncertainty_patch)
        row_slice = slice(job["row_start"], job["row_start"] + config.patch_size)
        col_slice = slice(job["col_start"], job["col_start"] + config.patch_size)
        sum_view = uncertainty_sum[row_slice, col_slice]
        count_view = uncertainty_count[row_slice, col_slice]
        sum_view[valid] += uncertainty_patch[valid]
        count_view[valid] += 1
    stitched = np.full((CONTEXT_SIZE, CONTEXT_SIZE), np.nan, dtype=np.float32)
    valid = uncertainty_count > 0
    stitched[valid] = uncertainty_sum[valid] / uncertainty_count[valid]
    status = "ok" if len(available) == len(prediction_result["jobs"]) else f"partial ({len(available)}/{len(prediction_result['jobs'])})"
    return {"scale": scale, "status": status, "stitched": stitched, "patches": [str(job["uncertainty"]) for job in available], "missing": missing}


def report_rows(predictions: dict[tuple[str, str], dict], uncertainties: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for (scale, variant), result in predictions.items():
        rows.append(
            {
                "Scale": scale,
                "Variant": variant,
                "CheckpointDir": result["checkpoint_dir"].name,
                "Tag": result["tag"],
                "PatchesAvailable": len(result["patches"]),
                "Status": result["status"],
                "Missing": "; ".join(Path(path).name for path in result["missing"][:4]),
            }
        )
    for scale, result in uncertainties.items():
        rows.append(
            {
                "Scale": scale,
                "Variant": "M5 MC uncertainty",
                "CheckpointDir": predictions[(scale, "M5")]["checkpoint_dir"].name,
                "Tag": predictions[(scale, "M5")]["tag"],
                "PatchesAvailable": len(result["patches"]),
                "Status": result["status"],
                "Missing": "; ".join(Path(path).name for path in result["missing"][:4]),
            }
        )
    return pd.DataFrame(rows)


def make_figure(args: argparse.Namespace, predictions: dict[tuple[str, str], dict], uncertainties: dict[str, dict], configs: dict[str, ScaleConfig]) -> tuple[Path, Path]:
    figure_dir = args.figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    rgb_source = configs["304"].predictor_dir / f"tiles_hyperspectral_{args.tile_id}.dat"
    mask_source = args.site_root / "inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px" / f"mask_tiles_hyperspectral_{args.tile_id}.tif"
    rgb = robust_rgb(read_image_chw(rgb_source), bands_1based=tuple(args.rgb_bands))
    reference = read_mask(mask_source)

    uncertainty_arrays = [result["stitched"] for result in uncertainties.values() if result["stitched"] is not None]
    finite_arrays = [array[np.isfinite(array)].ravel() for array in uncertainty_arrays if np.any(np.isfinite(array))]
    uncertainty_values = np.concatenate(finite_arrays) if finite_arrays else np.array([], dtype=np.float32)
    uncertainty_mean = float(np.nanmean(uncertainty_values)) if uncertainty_values.size else 0.0
    uncertainty_q99 = float(np.nanpercentile(uncertainty_values, 99)) if uncertainty_values.size else 1.0
    uncertainty_max = float(np.nanmax(uncertainty_values)) if uncertainty_values.size else 1.0
    if not np.isfinite(uncertainty_mean) or uncertainty_mean < 0:
        uncertainty_mean = 0.0
    if not np.isfinite(uncertainty_q99) or uncertainty_q99 <= 0:
        uncertainty_q99 = 1.0
    if not np.isfinite(uncertainty_max) or uncertainty_max <= 0:
        uncertainty_max = uncertainty_q99
    uncertainty_norm = Normalize(vmin=0.0, vmax=uncertainty_q99)

    cmap, norm = class_cmap_and_norm()
    fig, axes = plt.subplots(4, 4, figsize=(20.5, 21.5), constrained_layout=False)
    axes[0, 0].imshow(rgb, interpolation="nearest")
    axes[0, 0].set_title("FX10-FX17 (304 px)", fontsize=FIGURE_FONT_SIZE, fontweight="bold")
    axes[0, 1].imshow(reference, cmap=cmap, norm=norm, interpolation="nearest")
    axes[0, 1].set_title("Reference mask (304 px)", fontsize=FIGURE_FONT_SIZE, fontweight="bold")
    axes[0, 2].set_axis_off()
    axes[0, 2].legend(handles=legend_handles(), loc="center", frameon=False, fontsize=FIGURE_FONT_SIZE, title="FVC classes", title_fontsize=FIGURE_FONT_SIZE)
    axes[0, 3].set_title("M5 MC-dropout std scale", fontsize=FIGURE_FONT_SIZE, fontweight="bold")
    axes[0, 3].set_axis_off()
    colorbar_axis = axes[0, 3].inset_axes([0.08, 0.42, 0.84, 0.12])
    colorbar = fig.colorbar(ScalarMappable(norm=uncertainty_norm, cmap=UNCERTAINTY_CMAP), cax=colorbar_axis, orientation="horizontal")
    colorbar_ticks = [0.0]
    colorbar_labels = ["0"]
    if 0.0 < uncertainty_mean < uncertainty_q99:
        colorbar_ticks.append(uncertainty_mean)
        colorbar_labels.append(f"mean {uncertainty_mean:.3f}")
    colorbar_ticks.append(uncertainty_q99)
    colorbar_labels.append(f"q99 {uncertainty_q99:.3f}")
    colorbar.set_ticks(colorbar_ticks)
    colorbar.set_ticklabels(colorbar_labels)
    colorbar.ax.tick_params(labelsize=FIGURE_FONT_SIZE)
    colorbar.ax.xaxis.label.set_size(FIGURE_FONT_SIZE)
    axes[0, 3].text(0.5, 0.18, f"max {uncertainty_max:.3f}", transform=axes[0, 3].transAxes, ha="center", va="center", fontsize=FIGURE_FONT_SIZE)
    for axis in axes[0, :2]:
        axis.set_axis_off()

    column_titles = ["M1", "M3", "M5", "M5 MC uncertainty"]
    for row_index, scale in enumerate(configs, start=1):
        for col_index, title in enumerate(column_titles):
            axis = axes[row_index, col_index]
            if row_index == 1:
                axis.set_title(title, fontsize=FIGURE_FONT_SIZE, fontweight="bold")
            axis.set_axis_off()
        axes[row_index, 0].text(-0.10, 0.5, f"{scale}px", transform=axes[row_index, 0].transAxes, ha="right", va="center", fontsize=FIGURE_FONT_SIZE, fontweight="bold", rotation=90)

        for col_index, variant_label in enumerate(("M1", "M3", "M5")):
            axis = axes[row_index, col_index]
            result = predictions[(scale, variant_label)]
            if result["stitched"] is not None:
                axis.imshow(result["stitched"], cmap=cmap, norm=norm, interpolation="nearest")
                if result["status"] != "ok":
                    axis.text(0.5, 0.04, result["status"], transform=axis.transAxes, ha="center", va="bottom", fontsize=FIGURE_FONT_SIZE, color="black", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2})
            else:
                axis.imshow(np.full((CONTEXT_SIZE, CONTEXT_SIZE), NODATA_CLASS, dtype=np.uint8), cmap=cmap, norm=norm, interpolation="nearest")
                axis.text(0.5, 0.5, result["status"], transform=axis.transAxes, ha="center", va="center", fontsize=FIGURE_FONT_SIZE, color="black", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3})

        uncertainty_axis = axes[row_index, 3]
        uncertainty_result = uncertainties[scale]
        if uncertainty_result["stitched"] is not None:
            uncertainty_axis.imshow(uncertainty_result["stitched"], cmap=UNCERTAINTY_CMAP, norm=uncertainty_norm, interpolation="nearest")
            if uncertainty_result["status"] != "ok":
                uncertainty_axis.text(0.5, 0.04, uncertainty_result["status"], transform=uncertainty_axis.transAxes, ha="center", va="bottom", fontsize=FIGURE_FONT_SIZE, color="black", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2})
        else:
            uncertainty_axis.imshow(np.zeros((CONTEXT_SIZE, CONTEXT_SIZE), dtype=np.float32), cmap=UNCERTAINTY_CMAP, norm=uncertainty_norm, interpolation="nearest")
            uncertainty_axis.text(0.5, 0.5, uncertainty_result["status"], transform=uncertainty_axis.transAxes, ha="center", va="center", fontsize=FIGURE_FONT_SIZE, color="black", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3})

    fig.subplots_adjust(left=0.055, right=0.97, top=0.955, bottom=0.025, wspace=0.025, hspace=0.075)
    png_path = figure_dir / f"tile{args.tile_id}_fx10_fx17_patch_scale_m1_m3_m5_mc_uncertainty.png"
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the Tile 65 FX10-FX17 patch-scale qualitative figure.")
    parser.add_argument("--tile-id", type=int, default=DEFAULT_TILE_ID)
    parser.add_argument("--site-root", type=Path, default=DEFAULT_SITE_ROOT)
    parser.add_argument("--env-python", type=Path, default=DEFAULT_ENV_PYTHON)
    parser.add_argument("--figure-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--run-inference", type=bool_arg, default=False, nargs="?", const=True, help="Generate missing M1/M3/M5 prediction rasters before plotting.")
    parser.add_argument("--run-uncertainty", type=bool_arg, default=False, nargs="?", const=True, help="Generate missing M5 MC-dropout uncertainty rasters before plotting.")
    parser.add_argument("--num-passes", type=int, default=50, help="MC-dropout passes for uncertainty generation.")
    parser.add_argument("--rgb-bands", type=int, nargs=3, default=RGB_BANDS_1BASED, metavar=("R", "G", "B"), help="1-based bands used for the 304 px RGB panel.")
    parser.add_argument("--report-csv", type=Path, default=None, help="Optional CSV path for the panel availability report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configs = scale_configs(args.site_root)
    predictions = {
        (scale, variant.label): collect_prediction_result(args, scale, variant, config)
        for scale, config in configs.items()
        for variant in VARIANTS.values()
    }
    uncertainties = {
        scale: stitch_uncertainty(args, predictions[(scale, "M5")], config)
        for scale, config in configs.items()
    }
    report = report_rows(predictions, uncertainties)
    print(f"Tile {args.tile_id} FX10-FX17 qualitative patch-scale inputs")
    print(report.to_string(index=False))
    report_csv = args.report_csv or args.figure_dir / f"tile{args.tile_id}_fx10_fx17_patch_scale_report.csv"
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(report_csv, index=False)

    png_path, pdf_path = make_figure(args, predictions, uncertainties, configs)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved report: {report_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())