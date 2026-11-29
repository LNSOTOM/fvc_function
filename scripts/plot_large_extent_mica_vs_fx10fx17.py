#!/usr/bin/env python3
"""Build a large-extent Tile 65 MICA vs FX10-FX17 comparison figure."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from rasterio.merge import merge
from rasterio.windows import Window, from_bounds, transform as window_transform


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "phase_3_models/unet_site_models"
DEFAULT_SITE_ROOT = Path("/media/laura/8402326D023263F81/calperumResearch/site1_1_DD0001")
DEFAULT_ENV_PYTHON = Path("/home/laura/.local/share/mamba/envs/fvc_function/bin/python")
DEFAULT_TILE_ID = 65
BASE_TILE_SIZE_M = 30.4
CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}
CLASS_COLORS = {-1: "#b7b7b7", 0: "#dae22f", 1: "#6332ea", 2: "#e346ee", 255: "#b7b7b7"}
NODATA_CLASS = 255
CLASS_IDS = np.array((0, 1, 2), dtype=np.uint8)
FIGURE_FONT_SIZE = 18
LEGEND_MARKER_SIZE = 18
HYSPEC_RGB_BANDS_1BASED = (83, 50, 19)
MICA_RGB_BANDS_1BASED = (10, 6, 2)
DEFAULT_SCALE_BAR_METERS = 10.0


def read_image_chw(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def read_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def raster_width_meters(path: Path) -> float:
    with rasterio.open(path) as src:
        return float(src.width * abs(src.transform.a))


def raster_height_meters(path: Path) -> float:
    with rasterio.open(path) as src:
        return float(src.height * abs(src.transform.e))


def crop_window(src, bounds: tuple[float, float, float, float]) -> Window:
    window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
    col_off = max(0, int(window.col_off))
    row_off = max(0, int(window.row_off))
    width = min(int(window.width), src.width - col_off)
    height = min(int(window.height), src.height - row_off)
    if width <= 0 or height <= 0:
        raise ValueError(f"Crop bounds do not overlap {src.name}: {bounds}")
    return Window(col_off=col_off, row_off=row_off, width=width, height=height)


def crop_raster(input_path: Path, output_path: Path, bounds: tuple[float, float, float, float], *, overwrite: bool) -> Path:
    if output_path.exists() and not overwrite:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(input_path) as src:
        window = crop_window(src, bounds)
        data = src.read(window=window)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=data.shape[1],
            width=data.shape[2],
            transform=window_transform(window, src.transform),
            compress="DEFLATE",
            BIGTIFF="IF_SAFER",
        )
        for key in ("INTERLEAVE", "interleave"):
            profile.pop(key, None)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data)
            dst.update_tags(source_raster=str(input_path), crop_bounds=",".join(f"{value:.3f}" for value in bounds))
    return output_path


def robust_rgb(image_chw: np.ndarray, bands_1based: tuple[int, int, int]) -> np.ndarray:
    bands = [band - 1 for band in bands_1based if 0 <= band - 1 < image_chw.shape[0]]
    if len(bands) < 3:
        bands = np.linspace(0, image_chw.shape[0] - 1, num=min(3, image_chw.shape[0]), dtype=int).tolist()
    rgb = np.moveaxis(image_chw[bands[:3]].astype(np.float32), 0, -1)
    out = np.zeros_like(rgb, dtype=np.float32)
    for channel_index in range(rgb.shape[-1]):
        channel = rgb[..., channel_index]
        valid = np.isfinite(channel)
        if not np.any(valid):
            continue
        lo, hi = np.nanpercentile(channel[valid], [2, 98])
        if hi <= lo:
            hi = lo + 1
        stretched = np.clip((channel - lo) / (hi - lo), 0, 1)
        stretched[~valid] = 0
        out[..., channel_index] = stretched
    return out


def checkpoint_tag(checkpoint_path: Path) -> str:
    match = re.search(r"block[_-]?(\d+).*epoch[_-]?(\d+)", checkpoint_path.stem)
    if match:
        return f"block{match.group(1)}_epoch{match.group(2)}"
    return checkpoint_path.stem


def local_checkpoint_path(raw_path: Path, checkpoint_dir: Path) -> Path:
    if raw_path.exists():
        return raw_path
    remapped = checkpoint_dir / raw_path.name
    if remapped.exists():
        return remapped
    return raw_path


def resolve_best_checkpoint(checkpoint_dir: Path) -> Path:
    summary_path = checkpoint_dir / "best_model_paths_and_validation_losses.txt"
    candidates: list[tuple[float, Path]] = []
    if summary_path.exists():
        pattern = re.compile(r"saved at:\s*(?P<path>.+?)\s+with validation loss:\s*(?P<loss>[0-9.eE+-]+)")
        for line in summary_path.read_text(errors="ignore").splitlines():
            match = pattern.search(line)
            if match:
                candidates.append((float(match.group("loss")), local_checkpoint_path(Path(match.group("path")), checkpoint_dir)))
    valid = [(loss, path) for loss, path in candidates if path.exists()]
    if valid:
        return min(valid, key=lambda item: item[0])[1]

    fallback = sorted(checkpoint_dir.glob("block_*_epoch_*.pth"))
    if not fallback:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    return max(fallback, key=lambda path: int(re.search(r"epoch[_-]?(\d+)", path.stem).group(1)))


def tile_center(tile_path: Path) -> tuple[float, float]:
    with rasterio.open(tile_path) as src:
        bounds = src.bounds
    return (bounds.left + bounds.right) / 2, (bounds.bottom + bounds.top) / 2


def crop_bounds_around_tile(tile_path: Path, crop_width_tiles: float, crop_height_tiles: float) -> tuple[float, float, float, float]:
    center_x, center_y = tile_center(tile_path)
    crop_width_m = BASE_TILE_SIZE_M * float(crop_width_tiles)
    crop_height_m = BASE_TILE_SIZE_M * float(crop_height_tiles)
    half_width = crop_width_m / 2
    half_height = crop_height_m / 2
    return center_x - half_width, center_y - half_height, center_x + half_width, center_y + half_height


def build_inference_env(
    checkpoint_dir: Path,
    checkpoint_path: Path,
    *,
    sensor_profile: str,
    channels: int,
    tile_size: int,
) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath_parts = [str(MODEL_DIR), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
            "SENSOR_PROFILE": sensor_profile,
            "CHECKPOINT_DIR_OVERRIDE": str(checkpoint_dir),
            "INFERENCE_CHECKPOINT_PATH": str(checkpoint_path),
            "FVC_DETECTED_CHANNELS": str(channels),
            "FVC_OUT_CHANNELS": "3",
            "SPECTRAL_EXPERIMENT_MODE": "enhanced",
            "USE_SPECTRAL_TRANSFORMER": "1",
            "CLASS_WEIGHTS": os.environ.get("CLASS_WEIGHTS", "1,2,1"),
            "USE_INT16_INPUT_STORAGE": "1",
            "PATCH_SIZE": str(tile_size),
            "INFERENCE_TILE_SIZE": str(tile_size),
            "INFERENCE_BACKEND": "pytorch",
            "BAND_OPTION": "all",
        }
    )
    return env


def run_crop_prediction(
    env_python: Path,
    input_raster: Path,
    output_mask: Path,
    checkpoint_dir: Path,
    *,
    sensor_profile: str,
    channels: int,
    tile_size: int,
    overwrite: bool,
) -> Path:
    if output_mask.exists() and not overwrite:
        return output_mask
    checkpoint_path = resolve_best_checkpoint(checkpoint_dir)
    env = build_inference_env(
        checkpoint_dir,
        checkpoint_path,
        sensor_profile=sensor_profile,
        channels=channels,
        tile_size=tile_size,
    )
    command = [
        str(env_python),
        str(MODEL_DIR / "inference_FVCmapping_streaming.py"),
        "--input-raster",
        str(input_raster),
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
    print(f"Running crop inference: {input_raster.name} -> {output_mask.name} ({checkpoint_tag(checkpoint_path)})", flush=True)
    proc = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        print(proc.stdout[-5000:])
        raise RuntimeError(f"Crop inference failed for {input_raster} with exit code {proc.returncode}")
    if proc.stdout.strip():
        print(proc.stdout[-2000:])
    return output_mask


def class_cmap_and_norm() -> tuple[ListedColormap, BoundaryNorm]:
    ordered_values = [-1, 0, 1, 2, NODATA_CLASS]
    colors = [CLASS_COLORS[value] for value in ordered_values]
    cmap = ListedColormap(colors)
    boundaries = [ordered_values[0] - 0.5] + [value + 0.5 for value in ordered_values]
    return cmap, BoundaryNorm(boundaries, cmap.N)


def legend_handles() -> list[plt.Line2D]:
    handles = []
    handles.extend(
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=CLASS_COLORS[class_id], label=CLASS_NAMES[class_id], markersize=LEGEND_MARKER_SIZE)
        for class_id in (0, 1, 2)
    )
    return handles


def add_bottom_scale_bar(fig, reference_axis, crop_width_m: float, scale_length_m: float) -> None:
    if crop_width_m <= 0 or scale_length_m <= 0:
        return
    scale_length_m = min(float(scale_length_m), float(crop_width_m))
    axis_box = reference_axis.get_position()
    bar_width = min(axis_box.width * (scale_length_m / crop_width_m), 0.10)
    left_anchor = 0.02
    bar_axis = fig.add_axes([left_anchor, 0.030, bar_width, 0.032])
    segment_length = scale_length_m / 2
    for idx in range(2):
        face = "black" if idx % 2 == 0 else "white"
        bar_axis.add_patch(
            plt.Rectangle((idx * segment_length, 0.52), segment_length, 0.24, facecolor=face, edgecolor="black", linewidth=1.2)
        )
    tick_values = [0.0, segment_length, scale_length_m]
    for tick_value in tick_values:
        bar_axis.plot([tick_value, tick_value], [0.47, 0.81], color="black", linewidth=1.6, solid_capstyle="butt")
    tick_labels = ["0", f"{segment_length:g}", f"{scale_length_m:g} m"]
    for tick_value, tick_label in zip(tick_values, tick_labels):
        bar_axis.text(tick_value, 0.18, tick_label, ha="center", va="top", fontsize=14, color="black")
    bar_axis.set_xlim(0, scale_length_m)
    bar_axis.set_ylim(0, 1)
    bar_axis.set_axis_off()


def stitch_mica_rgb(site_root: Path, tile_id: int, bands_1based: tuple[int, int, int]) -> np.ndarray:
    predictor_dir = site_root / "inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152"
    canvas = np.zeros((608, 608, 3), dtype=np.float32)
    counts = np.zeros((608, 608, 1), dtype=np.uint16)
    for row_idx in range(3):
        for col_idx in range(3):
            row_start = row_idx * 152
            col_start = col_idx * 152
            path = predictor_dir / f"tiles_multispectral_{tile_id}_r{row_idx:02d}_c{col_idx:02d}.dat"
            if not path.exists():
                raise FileNotFoundError(f"Missing MicaSense source patch: {path}")
            patch_rgb = robust_rgb(read_image_chw(path), bands_1based)
            row_slice = slice(row_start, row_start + 304)
            col_slice = slice(col_start, col_start + 304)
            canvas[row_slice, col_slice] += patch_rgb
            counts[row_slice, col_slice] += 1
    return np.divide(canvas, counts, out=np.zeros_like(canvas), where=counts > 0)


def merge_rasters(paths: list[Path], indexes: list[int] | int | None = None, nodata: int | float | None = None) -> np.ndarray:
    sources = [rasterio.open(path) for path in paths]
    try:
        mosaic, _ = merge(sources, indexes=indexes, nodata=nodata)
    finally:
        for source in sources:
            source.close()
    return mosaic


def merge_rgb(paths: list[Path], bands_1based: tuple[int, int, int]) -> np.ndarray:
    with rasterio.open(paths[0]) as src:
        nodata = src.nodata
    rgb_chw = merge_rasters(paths, indexes=list(bands_1based), nodata=nodata).astype(np.float32)
    if nodata is not None:
        rgb_chw[rgb_chw == nodata] = np.nan
    rgb_chw[rgb_chw <= -30000] = np.nan
    return robust_rgb(rgb_chw, (1, 2, 3))


def merge_class_masks(paths: list[Path]) -> np.ndarray:
    merged = merge_rasters(paths, indexes=[1], nodata=NODATA_CLASS)[0]
    out = np.full(merged.shape, NODATA_CLASS, dtype=np.uint8)
    for class_id in CLASS_IDS.tolist():
        out[merged == class_id] = class_id
    return out


def merge_class_masks_in_bounds(paths: list[Path], bounds) -> np.ndarray:
    if hasattr(bounds, "left"):
        left, bottom, right, top = bounds.left, bounds.bottom, bounds.right, bounds.top
    else:
        left, bottom, right, top = bounds
    sources = [rasterio.open(path) for path in paths]
    try:
        merged, _ = merge(
            sources,
            indexes=[1],
            nodata=None,
            bounds=(left, bottom, right, top),
        )
    finally:
        for source in sources:
            source.close()
    raw = merged[0]
    out = np.full(raw.shape, NODATA_CLASS, dtype=np.uint8)
    for class_id in CLASS_IDS.tolist():
        out[raw == class_id] = class_id
    return out


def resize_nearest(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == target_shape:
        return mask
    src_h, src_w = mask.shape
    dst_h, dst_w = target_shape
    row_idx = np.minimum((np.arange(dst_h) * (src_h / dst_h)).astype(np.int64), src_h - 1)
    col_idx = np.minimum((np.arange(dst_w) * (src_w / dst_w)).astype(np.int64), src_w - 1)
    return mask[row_idx][:, col_idx]


def flip_horizontal(array: np.ndarray) -> np.ndarray:
    return np.flip(array, axis=1)


def orient_horizontal(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        if array.shape[0] > array.shape[1]:
            return np.rot90(array, k=1)
        return array
    if array.ndim == 3:
        if array.shape[0] > array.shape[1]:
            return np.rot90(array, k=1, axes=(0, 1))
        return array
    return array


def mask_to_rgba(mask: np.ndarray, alpha_by_class: dict[int, float]) -> np.ndarray:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for class_id in CLASS_IDS.tolist():
        class_pixels = mask == class_id
        if not np.any(class_pixels):
            continue
        r, g, b, _ = to_rgba(CLASS_COLORS[class_id])
        rgba[class_pixels, 0] = r
        rgba[class_pixels, 1] = g
        rgba[class_pixels, 2] = b
        rgba[class_pixels, 3] = float(alpha_by_class.get(int(class_id), 0.0))
    return rgba


def draw_mask_outlines(axis, mask: np.ndarray, linewidth: float = 0.5) -> None:
    for class_id in CLASS_IDS.tolist():
        class_mask = mask == class_id
        if not np.any(class_mask):
            continue
        r, g, b, _ = to_rgba(CLASS_COLORS[class_id])
        darker = (r * 0.55, g * 0.55, b * 0.55, 1.0)
        axis.contour(
            class_mask.astype(np.uint8),
            levels=[0.5],
            colors=[darker],
            linewidths=linewidth,
            alpha=1.0,
        )


def plot_ground_truth_overlay(axis, rgb: np.ndarray, reference_mask: np.ndarray) -> None:
    axis.imshow(rgb, interpolation="nearest")
    axis.imshow(mask_to_rgba(reference_mask, {0: 0.40, 1: 0.40, 2: 0.40}), interpolation="nearest")


def plot_prediction_overlay_with_outlines(axis, rgb: np.ndarray, prediction: np.ndarray, reference_mask: np.ndarray) -> None:
    axis.imshow(rgb, interpolation="nearest")
    axis.imshow(mask_to_rgba(prediction, {0: 0.0, 1: 0.58, 2: 0.58}), interpolation="nearest")
    draw_mask_outlines(axis, reference_mask, linewidth=0.5)


def center_crop(array: np.ndarray, fraction: float) -> np.ndarray:
    if not (0 < fraction <= 1):
        return array
    h, w = array.shape[:2]
    crop_h = max(1, int(h * fraction))
    crop_w = max(1, int(w * fraction))
    start_y = max(0, (h - crop_h) // 2)
    start_x = max(0, (w - crop_w) // 2)
    end_y = start_y + crop_h
    end_x = start_x + crop_w
    if array.ndim == 2:
        return array[start_y:end_y, start_x:end_x]
    return array[start_y:end_y, start_x:end_x, :]


def plot_rgb_with_outline_zoom(axis, rgb: np.ndarray, reference_mask: np.ndarray, zoom_fraction: float = 0.45) -> None:
    rgb_zoom = center_crop(rgb, zoom_fraction)
    ref_zoom = center_crop(reference_mask, zoom_fraction)
    axis.imshow(rgb_zoom, interpolation="nearest")
    draw_mask_outlines(axis, ref_zoom, linewidth=0.55)


def discover_tile_ids(folder: Path, pattern: str) -> list[int]:
    tile_ids = []
    for path in sorted(folder.glob(pattern)):
        stem = path.stem
        for part in stem.replace("_", " ").split():
            if part.startswith("tile") and part[4:].isdigit():
                tile_ids.append(int(part[4:]))
                break
    if not tile_ids:
        raise FileNotFoundError(f"No stitched tile rasters found in {folder} with pattern {pattern}")
    return tile_ids


def hyspec_predictor_paths(site_root: Path, tile_ids: list[int]) -> list[Path]:
    predictor_dir = site_root / "inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px"
    paths = [predictor_dir / f"tiles_hyperspectral_{tile_id}.dat" for tile_id in tile_ids]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing FX10-FX17 predictor tiles: {missing[:4]}")
    return paths


def mica_predictor_patch_paths(site_root: Path, tile_ids: list[int]) -> list[Path]:
    predictor_dir = site_root / "inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152"
    paths = [
        predictor_dir / f"tiles_multispectral_{tile_id}_r{row_idx:02d}_c{col_idx:02d}.dat"
        for tile_id in tile_ids
        for row_idx in range(3)
        for col_idx in range(3)
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing MICA predictor patches: {missing[:4]}")
    return paths


def stitch_hyspec_s152_prediction(prediction_dir: Path, tile_id: int) -> np.ndarray:
    votes = np.zeros((len(CLASS_IDS), 304, 304), dtype=np.uint16)
    class_to_index = {int(class_id): index for index, class_id in enumerate(CLASS_IDS.tolist())}
    for row_idx in range(3):
        for col_idx in range(3):
            row_start = row_idx * 76
            col_start = col_idx * 76
            path = prediction_dir / (
                f"tiles_hyperspectral_{tile_id}_r{row_idx:02d}_c{col_idx:02d}_"
                "FX10_FX17_215_trim_aug_spec_transformer_weights_s152_block1_epoch67_prediction.tif"
            )
            if not path.exists():
                raise FileNotFoundError(f"Missing FX10-FX17 s152 prediction patch: {path}")
            patch = read_mask(path)
            if patch.shape != (152, 152):
                raise ValueError(f"Expected 152x152 FX10-FX17 prediction patch, got {patch.shape}: {path}")
            row_slice = slice(row_start, row_start + 152)
            col_slice = slice(col_start, col_start + 152)
            for class_id in CLASS_IDS.tolist():
                votes[class_to_index[class_id], row_slice, col_slice] += (patch == class_id).astype(np.uint16)

    vote_totals = votes.sum(axis=0)
    stitched = np.full((304, 304), NODATA_CLASS, dtype=np.uint8)
    has_votes = vote_totals > 0
    stitched[has_votes] = CLASS_IDS[np.argmax(votes[:, has_votes], axis=0)]
    return stitched


def default_paths(site_root: Path, tile_id: int) -> dict[str, Path]:
    output_root = site_root / "outputs_ecosystems/medium"
    return {
        "hyspec_rgb": site_root / "inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px" / f"tiles_hyperspectral_{tile_id}.dat",
        "hyspec_ortho": site_root / "hypspec/SASMDD0001_FX10_FX17_215_trim_ortho_refl.dat",
        "mica_ortho": site_root.parent / "SASMDD0001/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif",
        "hyspec_checkpoint_dir": output_root / "FX10_FX17_215_trim_aug_spec_transformer_weights_s152",
        "mica_checkpoint_dir": output_root / "MICA_aug_spec_transformer_weights_s304_crop608_robust",
        "crop_work_dir": output_root / "orthomosaic_crop_mica_vs_fx10fx17",
        "hyspec_prediction_dir": site_root
        / "outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/inference_all_predictor_tiles",
        "hyspec_stitched_dir": site_root
        / "outputs_ecosystems/medium/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/inference_all_tiles_stitched_patch152",
        "mica_stitched_dir": site_root
        / "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/inference_all_tiles_stitched_patch304",
        "mica_prediction": site_root
        / "outputs_ecosystems/medium/MICA_aug_spec_transformer_weights_s304_crop608_robust/inference_tile65_stitched_patch304"
        / f"tile{tile_id}_micasense_304px_grid3x3_block2_epoch79_stitched.tif",
        "hyspec_reference_mask_dir": site_root
        / "inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px",
    }


def make_figure(args: argparse.Namespace) -> tuple[Path, Path]:
    paths = default_paths(args.site_root, args.tile_id)
    required_labels = ["hyspec_rgb", "hyspec_ortho", "mica_ortho", "hyspec_checkpoint_dir", "mica_checkpoint_dir"]
    for label in required_labels:
        path = paths[label]
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")

    crop_dir = args.work_dir or paths["crop_work_dir"]
    crop_width_tiles = args.crop_width_tiles if args.crop_width_tiles is not None else args.crop_tiles
    crop_height_tiles = args.crop_height_tiles if args.crop_height_tiles is not None else args.crop_tiles
    crop_label = f"{crop_width_tiles:g}x{crop_height_tiles:g}tiles"
    crop_bounds = crop_bounds_around_tile(paths["hyspec_rgb"], crop_width_tiles, crop_height_tiles)
    hyspec_crop = crop_raster(paths["hyspec_ortho"], crop_dir / f"tile{args.tile_id}_fx10fx17_orthomosaic_{crop_label}.tif", crop_bounds, overwrite=args.overwrite)
    mica_crop = crop_raster(paths["mica_ortho"], crop_dir / f"tile{args.tile_id}_mica_orthomosaic_{crop_label}.tif", crop_bounds, overwrite=args.overwrite)

    hyspec_prediction_path = crop_dir / f"tile{args.tile_id}_fx10fx17_m5_s152_{crop_label}_prediction.tif"
    mica_prediction_path = crop_dir / f"tile{args.tile_id}_mica_m5_s304_{crop_label}_prediction.tif"
    if not args.skip_inference:
        run_crop_prediction(
            args.env_python,
            hyspec_crop,
            hyspec_prediction_path,
            paths["hyspec_checkpoint_dir"],
            sensor_profile="fx10_fx17_215_trim_aug_spec_transformer_weights_s152",
            channels=296,
            tile_size=152,
            overwrite=args.overwrite,
        )
        run_crop_prediction(
            args.env_python,
            mica_crop,
            mica_prediction_path,
            paths["mica_checkpoint_dir"],
            sensor_profile="mica_aug_spec_transformer_weights",
            channels=10,
            tile_size=304,
            overwrite=args.overwrite,
        )
    for label, path in {"hyspec prediction": hyspec_prediction_path, "MICA prediction": mica_prediction_path}.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}. Re-run without --skip-inference to create it.")

    hyspec_rgb = robust_rgb(read_image_chw(hyspec_crop), tuple(args.hyspec_rgb_bands))
    hyspec_prediction = read_mask(hyspec_prediction_path)
    mica_rgb = robust_rgb(read_image_chw(mica_crop), tuple(args.mica_rgb_bands))
    mica_prediction = read_mask(mica_prediction_path)
    crop_width_m = raster_width_meters(hyspec_crop)

    reference_mask_dir = paths["hyspec_reference_mask_dir"]
    reference_mask_paths = sorted(reference_mask_dir.glob("mask_tiles_hyperspectral_*.tif"))
    if not reference_mask_paths:
        raise FileNotFoundError(f"No reference masks found in {reference_mask_dir}")
    hyspec_reference_mask = merge_class_masks_in_bounds(reference_mask_paths, crop_bounds)
    hyspec_reference_mask = resize_nearest(hyspec_reference_mask, hyspec_prediction.shape)
    mica_reference_mask = resize_nearest(hyspec_reference_mask, mica_prediction.shape)

    hyspec_rgb = flip_horizontal(hyspec_rgb)
    hyspec_prediction = flip_horizontal(hyspec_prediction)
    hyspec_reference_mask = flip_horizontal(hyspec_reference_mask)
    mica_rgb = flip_horizontal(mica_rgb)
    mica_prediction = flip_horizontal(mica_prediction)
    mica_reference_mask = flip_horizontal(mica_reference_mask)

    cmap, norm = class_cmap_and_norm()
    h_rgb_h = orient_horizontal(hyspec_rgb)
    h_pred_h = orient_horizontal(hyspec_prediction)
    h_ref_h = orient_horizontal(hyspec_reference_mask)
    m_rgb_h = orient_horizontal(mica_rgb)
    m_pred_h = orient_horizontal(mica_prediction)
    m_ref_h = orient_horizontal(mica_reference_mask)

    fig = plt.figure(figsize=(8.2, 20), constrained_layout=False)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 1.0, 1.0], width_ratios=[3.0, 1.0])
    ax1 = fig.add_subplot(gs[0, :])
    ax2_left = fig.add_subplot(gs[1, 0])
    ax2_right = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[2, :])
    ax4_left = fig.add_subplot(gs[3, 0])
    ax4_right = fig.add_subplot(gs[3, 1])

    plot_prediction_overlay_with_outlines(ax1, h_rgb_h, h_pred_h, h_ref_h)
    ax2_left.imshow(center_crop(m_pred_h, 0.72), cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
    plot_rgb_with_outline_zoom(ax2_right, m_rgb_h, m_ref_h, zoom_fraction=0.42)
    plot_prediction_overlay_with_outlines(ax3, m_rgb_h, m_pred_h, m_ref_h)
    ax4_left.imshow(center_crop(h_pred_h, 0.72), cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
    plot_rgb_with_outline_zoom(ax4_right, h_rgb_h, h_ref_h, zoom_fraction=0.42)

    for axis in (ax1, ax2_left, ax2_right, ax3, ax4_left, ax4_right):
        axis.set_aspect("auto")
        axis.set_axis_off()

    # Reduce row-2 and row-4 total horizontal span while keeping row heights equal.
    for left_axis, right_axis in ((ax2_left, ax2_right), (ax4_left, ax4_right)):
        left_pos = left_axis.get_position()
        right_pos = right_axis.get_position()
        row_left = left_pos.x0
        row_right = right_pos.x1
        row_width = row_right - row_left
        shrink = 0.86
        new_total = row_width * shrink
        new_right = row_left + new_total
        split = 3.0 / 4.0
        left_axis.set_position([row_left, left_pos.y0, new_total * split, left_pos.height])
        right_axis.set_position([row_left + new_total * split, right_pos.y0, new_total * (1.0 - split), right_pos.height])

    fig.legend(
        handles=legend_handles(),
        loc="lower right",
        ncol=3,
        frameon=False,
        fontsize=16,
        bbox_to_anchor=(0.995, 0.058),
        handletextpad=0.3,
        columnspacing=0.8,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.985, bottom=0.12, hspace=0.01, wspace=0.02)

    add_bottom_scale_bar(fig, ax4_left, crop_width_m, args.scale_bar_meters)

    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=300, bbox_inches="tight")
    pdf_path = args.output_png.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return args.output_png, pdf_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot large-extent Tile 65 MICA vs FX10-FX17 comparison.")
    parser.add_argument("--tile-id", type=int, default=DEFAULT_TILE_ID)
    parser.add_argument("--site-root", type=Path, default=DEFAULT_SITE_ROOT)
    parser.add_argument("--env-python", type=Path, default=DEFAULT_ENV_PYTHON)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output-png", type=Path, default=REPO_ROOT / "docs/inference_mica_vs_fx10fx17_large_extent.png")
    parser.add_argument("--hyspec-rgb-bands", type=int, nargs=3, default=HYSPEC_RGB_BANDS_1BASED, metavar=("R", "G", "B"))
    parser.add_argument("--mica-rgb-bands", type=int, nargs=3, default=MICA_RGB_BANDS_1BASED, metavar=("R", "G", "B"))
    parser.add_argument("--crop-tiles", type=float, default=2.0, help="Fallback crop width/height in 30.4 m base-tile units.")
    parser.add_argument("--crop-width-tiles", type=float, default=2.0, help="Crop width in 30.4 m base-tile units.")
    parser.add_argument("--crop-height-tiles", type=float, default=4.0, help="Crop height in 30.4 m base-tile units for a tall map-like extent.")
    parser.add_argument("--scale-bar-meters", type=float, default=DEFAULT_SCALE_BAR_METERS, help="Bottom scale-bar length in meters.")
    parser.add_argument("--skip-inference", action="store_true", help="Only plot existing crop prediction masks.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate crop rasters and prediction masks.")
    return parser


def main() -> int:
    png_path, pdf_path = make_figure(build_parser().parse_args())
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())