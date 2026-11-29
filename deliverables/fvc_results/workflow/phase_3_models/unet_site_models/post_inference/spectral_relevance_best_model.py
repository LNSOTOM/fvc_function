#!/usr/bin/env python3
"""Plot per-wavelength spectral relevance for a trained Tile54 model."""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
from pathlib import Path


def _infer_python_env_root() -> str | None:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and Path(conda_prefix, "lib").is_dir():
        return conda_prefix

    exe_path = Path(sys.executable).resolve()
    if exe_path.parent.name == "bin":
        candidate = exe_path.parent.parent
        if (candidate / "lib").is_dir():
            return str(candidate)

    return None


def _bootstrap_env_libs() -> None:
    if os.environ.get("_FVC_ENV_LIBS_BOOTSTRAPPED") == "1":
        return

    env_root = _infer_python_env_root()
    if not env_root:
        return

    lib_dir = str(Path(env_root) / "lib")
    current_entries = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":") if entry]
    if current_entries[:1] == [lib_dir]:
        return

    os.environ["LD_LIBRARY_PATH"] = ":".join([lib_dir] + [entry for entry in current_entries if entry != lib_dir])
    os.environ["_FVC_ENV_LIBS_BOOTSTRAPPED"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


def _preload_env_shared_libs() -> None:
    env_root = _infer_python_env_root()
    if not env_root:
        return
    lib_dir = Path(env_root) / "lib"
    for lib_name in ("libjpeg.so.8", "libtiff.so.6"):
        lib_path = lib_dir / lib_name
        if not lib_path.exists():
            continue
        try:
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue


_bootstrap_env_libs()
_preload_env_shared_libs()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402

from cnn_class_mean_spectra import read_wavelengths  # noqa: E402


CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}
CLASS_COLORS = {0: "#dae22f", 1: "#6332ea", 2: "#e346ee"}
SPECTRAL_REGIONS = {
    "VIS": (400.0, 700.0),
    "Red-edge": (700.0, 750.0),
    "NIR": (750.0, 950.0),
    "SWIR": (950.0, 1600.0),
}


def _checkpoint_tag(path: Path) -> str:
    match = re.search(r"block_(\d+)_epoch_(\d+)", path.stem)
    if match:
        return f"block{match.group(1)}_epoch{match.group(2)}"
    return path.stem


def _model_runtime_from_checkpoint(checkpoint_dir: Path, class_weights: str) -> dict[str, str | int | None]:
    raw_profile = checkpoint_dir.name.lower()
    profile = raw_profile
    if raw_profile.startswith("mica_aug_spec_transformer_weights"):
        profile = "mica_aug_spec_transformer_weights"
    elif raw_profile.startswith("mica_aug_spec_transformer"):
        profile = "mica_aug_spec_transformer"
    elif raw_profile.startswith("mica_aug_spectral_weights"):
        profile = "mica_aug_spectral_weights"
    elif raw_profile.startswith("mica_aug_spectral"):
        profile = "mica_aug_spectral"
    elif raw_profile.startswith("mica_aug"):
        profile = "mica_aug"
    use_transformer = int("spec_transformer" in raw_profile)
    spectral_mode = "enhanced" if ("spectral" in raw_profile or "spec_transformer" in raw_profile) else "no_spectral"
    return {
        "sensor_profile": profile,
        "use_spectral_transformer": use_transformer,
        "spectral_experiment_mode": spectral_mode,
        "class_weights": class_weights if "weights" in profile else None,
    }


def _detect_mask_class_ids(mask_tile: Path | None) -> tuple[int, ...]:
    if mask_tile is None or not mask_tile.exists():
        return (0, 1, 2)

    with rasterio.open(mask_tile) as src:
        nodata = src.nodata
        values = np.unique(src.read(1))

    class_ids = []
    for value in values.tolist():
        class_id = int(value)
        if nodata is not None and class_id == int(nodata):
            continue
        if class_id in {-1, 255}:
            continue
        class_ids.append(class_id)

    return tuple(sorted(class_ids)) if class_ids else (0, 1, 2)


def _configure_runtime(args: argparse.Namespace, band_count: int, class_ids: tuple[int, ...]) -> None:
    runtime = _model_runtime_from_checkpoint(args.checkpoint_dir, args.class_weights)
    os.environ.update(
        {
            "SENSOR_PROFILE": str(runtime["sensor_profile"]),
            "CHECKPOINT_DIR_OVERRIDE": str(args.checkpoint_dir),
            "IMAGE_FOLDER_OVERRIDE": str(args.predictor_tile.parent),
            "MASK_FOLDER_OVERRIDE": str(args.mask_tile.parent if args.mask_tile else args.predictor_tile.parent),
            "INFERENCE_CHECKPOINT_PATH": str(args.checkpoint_path),
            "INFERENCE_IMAGE_PATH": str(args.predictor_tile),
            "INFERENCE_TILE_SIZE": str(args.tile_size),
            "PATCH_SIZE": "0",
            "USE_INT16_INPUT_STORAGE": "1",
            "FVC_DETECTED_CHANNELS": str(band_count),
            "FVC_OUT_CHANNELS": str(max(class_ids) + 1),
            "BAND_OPTION": "all",
            "SPECTRAL_EXPERIMENT_MODE": str(runtime["spectral_experiment_mode"]),
            "USE_SPECTRAL_TRANSFORMER": str(runtime["use_spectral_transformer"]),
        }
    )
    if runtime["class_weights"] is None:
        os.environ.pop("CLASS_WEIGHTS", None)
    else:
        os.environ["CLASS_WEIGHTS"] = str(runtime["class_weights"])


def _read_prediction_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        mask = src.read(1)
        if src.nodata is not None:
            mask = np.where(mask == src.nodata, -1, mask)
    return mask


def _read_reflectance_cube(path: Path, reflectance_scale: float) -> tuple[np.ndarray, np.ndarray, float | int | None]:
    with rasterio.open(path) as src:
        wavelengths = read_wavelengths(path, src.count, None)
        cube = src.read().astype(np.float32)
        nodata = src.nodata
    if reflectance_scale and reflectance_scale != 1.0:
        cube /= float(reflectance_scale)
        if nodata is not None:
            nodata = float(nodata) / float(reflectance_scale)
    return cube, wavelengths, nodata


def _center_crop(array: np.ndarray, crop_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = array.shape[-2:]
    crop_size = min(int(crop_size), height, width)
    row0 = max(0, (height - crop_size) // 2)
    col0 = max(0, (width - crop_size) // 2)
    return array[..., row0 : row0 + crop_size, col0 : col0 + crop_size], (row0, col0)


def _prepare_cube(cube: np.ndarray, nodata: float | int | None) -> np.ndarray:
    prepared = cube.astype(np.float32, copy=True)
    invalid = ~np.isfinite(prepared)
    if nodata is not None and np.isfinite(nodata):
        invalid |= prepared == nodata
    prepared[invalid] = 0.0
    return prepared


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(values.shape, np.nan, dtype=np.float64)
    max_value = np.nanmax(np.abs(values[finite]))
    if max_value <= 0:
        return np.zeros(values.shape, dtype=np.float64)
    return values / max_value


def _shade_regions(axis) -> None:
    for index, (region_name, (start_nm, end_nm)) in enumerate(SPECTRAL_REGIONS.items()):
        axis.axvspan(start_nm, end_nm, color="#eeeeee" if index % 2 == 0 else "#f7f7f7", alpha=0.45, zorder=0)
        axis.text((start_nm + end_nm) / 2, 0.98, region_name, transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#555555")


def _load_model(args: argparse.Namespace, model_dir: Path, device: torch.device):
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from model.unet_module import UNetModule

    model = UNetModule()
    checkpoint_state = torch.load(args.checkpoint_path, map_location="cpu")
    if isinstance(checkpoint_state, dict) and "state_dict" in checkpoint_state:
        checkpoint_state = checkpoint_state["state_dict"]
    if any(str(key).startswith("model.") for key in checkpoint_state):
        incompatible = model.load_state_dict(checkpoint_state, strict=False)
    else:
        incompatible = model.model.load_state_dict(checkpoint_state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print("Checkpoint/model load used strict=False.")
        print(f"Missing keys: {len(incompatible.missing_keys)} | Unexpected keys: {len(incompatible.unexpected_keys)}")
    return model.to(device).eval()


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    cube, wavelengths, nodata = _read_reflectance_cube(args.predictor_tile, args.reflectance_scale)
    prediction = _read_prediction_mask(args.prediction_mask)
    if cube.shape[1:] != prediction.shape:
        raise ValueError(f"Predictor/prediction grids do not match: {cube.shape[1:]} vs {prediction.shape}")

    class_ids = _detect_mask_class_ids(args.mask_tile)
    _configure_runtime(args, cube.shape[0], class_ids)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(args.cpu_threads)))

    model = _load_model(args, args.model_dir, device)

    cube_crop, (row0, col0) = _center_crop(_prepare_cube(cube, nodata), args.crop_size)
    prediction_crop, _ = _center_crop(prediction, args.crop_size)
    model_input = torch.from_numpy(cube_crop[None]).to(device).float()

    with torch.no_grad():
        _ = model(model_input)

    unet_model = model.model if hasattr(model, "model") else model
    input_gate = unet_model.spectral_attention_weights.get("input") if hasattr(unet_model, "spectral_attention_weights") else None
    if input_gate is None:
        raise ValueError("Model did not expose input spectral attention weights after forward pass.")
    if input_gate.ndim == 4:
        input_gate = input_gate[:, :, 0, 0]
    spectral_gate = input_gate.detach().mean(dim=0).cpu().numpy()

    class_sensitivity: dict[int, np.ndarray] = {}
    if not args.skip_gradients:
        grad_input = model_input.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        grad_logits = model(grad_input)
        for class_id in class_ids:
            class_mask_np = prediction_crop == class_id
            if not np.any(class_mask_np):
                class_sensitivity[class_id] = np.full(len(wavelengths), np.nan, dtype=np.float32)
                continue
            class_mask = torch.from_numpy(class_mask_np).to(device)
            class_score = grad_logits[:, int(class_id), :, :][0][class_mask].mean()
            grads = torch.autograd.grad(class_score, grad_input, retain_graph=True)[0]
            class_sensitivity[class_id] = grads.detach().abs().mean(dim=(0, 2, 3)).cpu().numpy()
        model.zero_grad(set_to_none=True)

    rows = []
    gate_norm = _normalize(spectral_gate)
    for band_index, wavelength_nm in enumerate(wavelengths):
        row = {
            "Band": int(band_index + 1),
            "WavelengthNm": float(wavelength_nm),
            "InputSpectralGate": float(spectral_gate[band_index]),
            "InputSpectralGateNorm": float(gate_norm[band_index]),
        }
        sensitivity_values = []
        for class_id in class_ids:
            if class_id not in class_sensitivity:
                continue
            class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
            raw_value = float(class_sensitivity[class_id][band_index])
            norm_value = float(_normalize(class_sensitivity[class_id])[band_index])
            row[f"{class_name}LogitSensitivity"] = raw_value
            row[f"{class_name}LogitSensitivityNorm"] = norm_value
            sensitivity_values.append(raw_value)
        row["MeanClassLogitSensitivity"] = float(np.nanmean(sensitivity_values)) if sensitivity_values else np.nan
        rows.append(row)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"{args.output_stem}_spectral_relevance.csv"
    output_png = output_dir / f"{args.output_stem}_spectral_relevance.png"
    relevance = pd.DataFrame(rows)
    relevance.to_csv(output_csv, index=False)

    if class_sensitivity:
        figure, axes = plt.subplots(2, 1, figsize=(13.5, 7.8), sharex=True, constrained_layout=True)
        gate_axis, sensitivity_axis = axes
    else:
        figure, gate_axis = plt.subplots(1, 1, figsize=(13.5, 4.8), constrained_layout=True)
        sensitivity_axis = None

    _shade_regions(gate_axis)
    gate_axis.plot(wavelengths, relevance["InputSpectralGateNorm"], color="#1f77b4", linewidth=1.8)
    top_gate = relevance.sort_values("InputSpectralGate", ascending=False).head(10)
    gate_axis.scatter(top_gate["WavelengthNm"], top_gate["InputSpectralGateNorm"], color="#d62728", s=24, zorder=3, label="top gate bands")
    gate_axis.set_title("Best model learned input spectral gate", loc="left", fontweight="bold")
    gate_axis.set_ylabel("Normalized gate weight")
    gate_axis.grid(alpha=0.25)
    gate_axis.legend(frameon=False, loc="upper right")

    if sensitivity_axis is not None:
        _shade_regions(sensitivity_axis)
        for class_id in class_ids:
            class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
            sensitivity_axis.plot(
                wavelengths,
                _normalize(class_sensitivity[class_id]),
                color=CLASS_COLORS.get(class_id, "#666666"),
                linewidth=1.5,
                label=class_name,
            )
        sensitivity_axis.set_title("Predicted-class logit sensitivity to each wavelength", loc="left", fontweight="bold")
        sensitivity_axis.set_xlabel("Wavelength (nm)")
        sensitivity_axis.set_ylabel("Normalized |gradient|")
        sensitivity_axis.grid(alpha=0.25)
        sensitivity_axis.legend(frameon=False, ncol=len(class_ids), loc="upper right")
    else:
        gate_axis.set_xlabel("Wavelength (nm)")
    figure.suptitle(
        f"Spectral relevance for {args.checkpoint_dir.name} ({_checkpoint_tag(args.checkpoint_path)})\n"
        f"Crop row {row0}, col {col0}, size {cube_crop.shape[-1]} px; device={device}",
        fontsize=14,
        fontweight="bold",
    )
    figure.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved spectral relevance plot to: {output_png}")
    print(f"Saved spectral relevance table to: {output_csv}")
    sort_column = "MeanClassLogitSensitivity" if class_sensitivity else "InputSpectralGate"
    print(relevance.sort_values(sort_column, ascending=False).head(12).round(5).to_string(index=False))
    return output_png, output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--predictor-tile", type=Path, required=True)
    parser.add_argument("--prediction-mask", type=Path, required=True)
    parser.add_argument("--mask-tile", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-stem", required=True)
    parser.add_argument("--tile-size", type=int, default=152)
    parser.add_argument("--crop-size", type=int, default=76)
    parser.add_argument("--reflectance-scale", type=float, default=10000.0)
    parser.add_argument("--class-weights", default="1,2,1")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--skip-gradients", action="store_true", help="Plot only the learned input spectral gate; avoids slower class-gradient sensitivity.")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())