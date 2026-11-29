#!/usr/bin/env python3
"""Region-level spectral permutation importance for a trained FVC model.

Verifies the wavelength regions highlighted by the learned input spectral gate
(Fig. 11) with a model-agnostic test: for each named spectral region, the
pixel values of all bands in that region are jointly permuted across valid
pixels (destroying the image<->label association while preserving the region's
band statistics and inter-band correlation), and the drop in class-wise F1 /
IoU relative to the unperturbed input is recorded.

Importance of region S for class c:
    PI_c(S) = F1_c(original) - mean_r F1_c(permuted_r(S))
"""

from __future__ import annotations

import argparse
import ctypes
import json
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

# Mutually exclusive named regions; checked in order, first match wins.
# The water-absorption interval matches WATER_BAND_ABLATION.md (inclusive).
REGION_RULES: list[tuple[str, float, float, bool]] = [
    ("Water absorption", 1320.9, 1419.62, True),
    ("VIS", 400.0, 700.0, False),
    ("Red-edge", 700.0, 750.0, False),
    ("NIR", 750.0, 1000.0, False),
    ("SWIR", 1000.0, 1700.0, False),
]


def assign_regions(wavelengths: np.ndarray) -> dict[str, np.ndarray]:
    """Assign each band to exactly one named spectral region."""
    assignments: dict[str, list[int]] = {name: [] for name, *_ in REGION_RULES}
    for band_index, wavelength in enumerate(np.asarray(wavelengths, dtype=np.float64)):
        for name, start, end, inclusive in REGION_RULES:
            inside = start <= wavelength <= end if inclusive else start <= wavelength < end
            if inside:
                assignments[name].append(band_index)
                break
    return {name: np.asarray(indices, dtype=np.int64) for name, indices in assignments.items() if indices}


def _best_checkpoint(checkpoint_dir: Path) -> Path:
    """Checkpoint with the lowest validation loss (same rule as the Fig. 11 pipeline)."""
    summary_file = checkpoint_dir / "best_model_paths_and_validation_losses.txt"
    rows = []
    if summary_file.exists():
        flat = re.sub(r"\s+", " ", summary_file.read_text())
        pattern = re.compile(
            r"Best model for Block (?P<block>\d+) saved at: (?P<path>\S+\.pth) with validation loss: (?P<loss>[0-9.eE+-]+)"
        )
        for match in pattern.finditer(flat):
            raw_path = Path(match.group("path"))
            for candidate in (raw_path, checkpoint_dir / raw_path.name):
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


def _configure_runtime(args: argparse.Namespace, checkpoint_path: Path, band_count: int) -> None:
    """Same environment contract as post_inference/spectral_relevance_best_model.py."""
    profile = args.checkpoint_dir.name.lower()
    os.environ.update(
        {
            "SENSOR_PROFILE": profile,
            "CHECKPOINT_DIR_OVERRIDE": str(args.checkpoint_dir),
            "IMAGE_FOLDER_OVERRIDE": str(args.image_dir),
            "MASK_FOLDER_OVERRIDE": str(args.mask_dir),
            "INFERENCE_CHECKPOINT_PATH": str(checkpoint_path),
            "INFERENCE_TILE_SIZE": str(args.tile_size),
            "PATCH_SIZE": "0",
            "USE_INT16_INPUT_STORAGE": "1",
            "FVC_DETECTED_CHANNELS": str(band_count),
            "FVC_OUT_CHANNELS": str(len(CLASS_NAMES)),
            "BAND_OPTION": "all",
            "SPECTRAL_EXPERIMENT_MODE": "enhanced" if "spec" in profile else "no_spectral",
            "USE_SPECTRAL_TRANSFORMER": "1" if "spec_transformer" in profile else "0",
        }
    )
    if "weights" in profile:
        os.environ["CLASS_WEIGHTS"] = args.class_weights
    else:
        os.environ.pop("CLASS_WEIGHTS", None)


def _load_model(checkpoint_path: Path, model_dir: Path, device: torch.device):
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from model.unet_module import UNetModule

    model = UNetModule()
    checkpoint_state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint_state, dict) and "state_dict" in checkpoint_state:
        checkpoint_state = checkpoint_state["state_dict"]
    if any(str(key).startswith("model.") for key in checkpoint_state):
        incompatible = model.load_state_dict(checkpoint_state, strict=False)
    else:
        incompatible = model.model.load_state_dict(checkpoint_state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            f"Checkpoint load used strict=False "
            f"(missing: {len(incompatible.missing_keys)}, unexpected: {len(incompatible.unexpected_keys)})"
        )
    return model.to(device).eval()


def _paired_tiles(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for image_path in sorted(image_dir.glob("*.dat")):
        mask_path = mask_dir / f"mask_{image_path.stem}.tif"
        if mask_path.exists():
            pairs.append((image_path, mask_path))
    if not pairs:
        raise FileNotFoundError(f"No paired image/mask tiles between {image_dir} and {mask_dir}")
    return pairs


def _read_pair(image_path: Path, mask_path: Path, reflectance_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rasterio.open(image_path) as src:
        cube = src.read().astype(np.float32)
        nodata = src.nodata
    invalid = ~np.isfinite(cube)
    if nodata is not None and np.isfinite(nodata):
        invalid |= cube == np.float32(nodata)
    valid_pixels = ~invalid.any(axis=0)
    cube[invalid] = 0.0
    if reflectance_scale and reflectance_scale != 1.0:
        cube /= np.float32(reflectance_scale)
    with rasterio.open(mask_path) as src:
        mask = src.read(1).astype(np.int64)
        if src.nodata is not None:
            mask = np.where(mask == int(src.nodata), -1, mask)
    return cube, mask, valid_pixels


def _confusion_update(cm: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> None:
    valid = (mask >= 0) & (mask < len(CLASS_NAMES))
    if not np.any(valid):
        return
    index = mask[valid] * len(CLASS_NAMES) + prediction[valid]
    cm += np.bincount(index, minlength=len(CLASS_NAMES) ** 2).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


def _metrics_from_cm(cm: np.ndarray) -> dict[str, float]:
    metrics: dict[str, float] = {"OA": float(np.trace(cm) / max(cm.sum(), 1))}
    for class_id, class_name in CLASS_NAMES.items():
        tp = float(cm[class_id, class_id])
        fp = float(cm[:, class_id].sum() - tp)
        fn = float(cm[class_id, :].sum() - tp)
        metrics[f"F1_{class_name}"] = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        metrics[f"IoU_{class_name}"] = tp / max(tp + fp + fn, 1e-9)
    return metrics


def wavelength_windows(wavelengths: np.ndarray, window_nm: float, boundaries_nm: list[float]) -> dict[str, np.ndarray]:
    """Contiguous ~window_nm windows that never span a sensor or water-absorption boundary."""
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    edges = sorted(b for b in boundaries_nm if wavelengths.min() < b < wavelengths.max())
    segment_edges = [wavelengths.min() - 1e-6, *edges, wavelengths.max() + 1e-6]
    windows: dict[str, np.ndarray] = {}
    for seg_start, seg_end in zip(segment_edges[:-1], segment_edges[1:]):
        in_segment = np.flatnonzero((wavelengths > seg_start) & (wavelengths <= seg_end))
        if in_segment.size == 0:
            continue
        seg_wl = wavelengths[in_segment]
        n_windows = max(int(round((seg_wl.max() - seg_wl.min()) / window_nm)), 1)
        bin_edges = np.linspace(seg_wl.min() - 1e-6, seg_wl.max() + 1e-6, n_windows + 1)
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            bands = in_segment[(seg_wl > lo) & (seg_wl <= hi)]
            if bands.size:
                windows[f"{wavelengths[bands[0]]:.0f}-{wavelengths[bands[-1]]:.0f}nm"] = bands.astype(np.int64)
    return windows


def per_band_regions(wavelengths: np.ndarray, ranges_nm: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """One single-band region per band whose wavelength falls in any of the given ranges."""
    regions: dict[str, np.ndarray] = {}
    for band_index, wavelength in enumerate(np.asarray(wavelengths, dtype=np.float64)):
        if any(lo <= wavelength <= hi for lo, hi in ranges_nm):
            regions[f"band{band_index + 1}_{wavelength:.1f}nm"] = np.asarray([band_index], dtype=np.int64)
    return regions


def run(args: argparse.Namespace) -> None:
    pairs = _paired_tiles(args.image_dir, args.mask_dir)
    if args.max_tiles > 0:
        pairs = pairs[: args.max_tiles]
    with rasterio.open(pairs[0][0]) as src:
        band_count = src.count
    wavelengths = read_wavelengths(pairs[0][0], band_count, None)
    if args.per_band_ranges:
        ranges = [tuple(float(v) for v in part.split(",")) for part in args.per_band_ranges.split(";")]
        regions = per_band_regions(wavelengths, ranges)
        mode = "per-band"
    elif args.window_nm > 0:
        boundaries = [float(v) for v in args.window_boundaries.split(",") if v.strip()]
        regions = wavelength_windows(wavelengths, args.window_nm, boundaries)
        mode = "window"
    else:
        regions = assign_regions(wavelengths)
        mode = "region"

    checkpoint_path = _best_checkpoint(args.checkpoint_dir)
    _configure_runtime(args, checkpoint_path, band_count)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model = _load_model(checkpoint_path, args.model_dir, device)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Tiles: {len(pairs)} | Bands: {band_count} | Device: {device}")
    if mode == "window":
        print(f"Wavelength windows (~{args.window_nm:g} nm): {len(regions)}")
    elif mode == "per-band":
        print(f"Per-band regions: {len(regions)} single bands")
    else:
        for name, bands in regions.items():
            print(
                f"  {name}: {len(bands)} bands, "
                f"{wavelengths[bands].min():.1f}-{wavelengths[bands].max():.1f} nm"
            )

    # condition 0 = baseline, then one condition per (region, repeat)
    conditions: list[tuple[str, int]] = [("baseline", 0)]
    for region_name in regions:
        for repeat in range(1, args.repeats + 1):
            conditions.append((region_name, repeat))
    confusions = [np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64) for _ in conditions]

    for tile_index, (image_path, mask_path) in enumerate(pairs):
        cube, mask, valid_pixels = _read_pair(image_path, mask_path, args.reflectance_scale)
        channels, height, width = cube.shape
        flat = cube.reshape(channels, height * width)
        valid_idx = np.flatnonzero(valid_pixels.reshape(-1))
        # one spatial permutation per repeat, shared by all regions for comparability
        permutations = {
            repeat: np.random.default_rng([args.seed, repeat, tile_index]).permutation(valid_idx)
            for repeat in range(1, args.repeats + 1)
        }

        # build variants chunk-by-chunk to bound memory when there are many conditions
        with torch.no_grad():
            for start in range(0, len(conditions), args.chunk):
                chunk_conditions = conditions[start : start + args.chunk]
                batch = np.empty((len(chunk_conditions), channels, height, width), dtype=np.float32)
                for offset, (region_name, repeat) in enumerate(chunk_conditions):
                    batch[offset] = cube
                    if region_name == "baseline":
                        continue
                    bands = regions[region_name]
                    variant_flat = batch[offset].reshape(channels, height * width)
                    # joint permutation: same pixel shuffle for every band in the region
                    variant_flat[np.ix_(bands, valid_idx)] = flat[np.ix_(bands, permutations[repeat])]
                logits = model(torch.from_numpy(batch).to(device).float())
                predictions = logits.argmax(dim=1).cpu().numpy()
                for offset, prediction in enumerate(predictions):
                    _confusion_update(confusions[start + offset], prediction, mask)
        if (tile_index + 1) % 20 == 0 or tile_index + 1 == len(pairs):
            print(f"  processed {tile_index + 1}/{len(pairs)} tiles")

    rows = []
    for (region_name, repeat), cm in zip(conditions, confusions):
        row = {"Region": region_name, "Repeat": repeat, **_metrics_from_cm(cm)}
        rows.append(row)
    results = pd.DataFrame(rows)
    baseline = results[results["Region"] == "baseline"].iloc[0]

    metric_columns = [c for c in results.columns if c.startswith(("F1_", "IoU_"))] + ["OA"]
    deltas = results[results["Region"] != "baseline"].copy()
    for column in metric_columns:
        deltas[f"d{column}"] = baseline[column] - deltas[column]
    summary = deltas.groupby("Region", sort=False).agg(
        **{f"d{c}_mean": (f"d{c}", "mean") for c in metric_columns},
        **{f"d{c}_std": (f"d{c}", "std") for c in metric_columns},
        Repeats=("Repeat", "count"),
    ).reset_index()
    summary["NBands"] = summary["Region"].map(lambda name: len(regions[name]))
    summary["WavelengthStartNm"] = summary["Region"].map(lambda name: float(wavelengths[regions[name]].min()))
    summary["WavelengthEndNm"] = summary["Region"].map(lambda name: float(wavelengths[regions[name]].max()))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "permutation_importance_runs.csv", index=False)
    summary.to_csv(output_dir / "permutation_importance_summary.csv", index=False)
    (output_dir / "permutation_importance_metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "image_dir": str(args.image_dir),
                "mask_dir": str(args.mask_dir),
                "n_tiles": len(pairs),
                "n_bands": int(band_count),
                "repeats": int(args.repeats),
                "seed": int(args.seed),
                "reflectance_scale": float(args.reflectance_scale),
                "mode": mode,
                "window_nm": float(args.window_nm),
                "per_band_ranges": args.per_band_ranges,
                "regions": {
                    name: {
                        "n_bands": int(len(bands)),
                        "wavelength_nm": [float(wavelengths[bands].min()), float(wavelengths[bands].max())],
                    }
                    for name, bands in regions.items()
                },
                "baseline": {column: float(baseline[column]) for column in metric_columns},
            },
            indent=2,
        )
    )

    figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    if mode in ("window", "per-band"):
        centers = ((summary["WavelengthStartNm"] + summary["WavelengthEndNm"]) / 2.0).to_numpy()
        order = np.argsort(centers)
        for class_id, class_name in CLASS_NAMES.items():
            mean = summary[f"dF1_{class_name}_mean"].to_numpy()[order]
            std = summary[f"dF1_{class_name}_std"].to_numpy()[order]
            axis.plot(centers[order], mean, color=CLASS_COLORS[class_id], linewidth=1.8,
                      marker="o", markersize=3,
                      label=f"{class_name} (baseline F1 {baseline[f'F1_{class_name}']:.2f})")
            axis.fill_between(centers[order], mean - std, mean + std, color=CLASS_COLORS[class_id], alpha=0.2)
        axis.set_xlabel("Window centre wavelength (nm)" if mode == "window" else "Band wavelength (nm)", fontsize=12)
        title_what = f"~{args.window_nm:g} nm window" if mode == "window" else "Per-band"
    else:
        region_names = list(summary["Region"])
        x = np.arange(len(region_names))
        width = 0.26
        for j, (class_id, class_name) in enumerate(CLASS_NAMES.items()):
            mean = summary[f"dF1_{class_name}_mean"].to_numpy()
            std = summary[f"dF1_{class_name}_std"].to_numpy()
            axis.bar(
                x + (j - 1) * width,
                mean,
                width,
                yerr=std,
                capsize=3,
                color=CLASS_COLORS[class_id],
                label=f"{class_name} (baseline F1 {baseline[f'F1_{class_name}']:.2f})",
            )
        labels = [
            f"{name}\n{row.WavelengthStartNm:.0f}-{row.WavelengthEndNm:.0f} nm ({row.NBands} bands)"
            for name, row in zip(region_names, summary.itertuples())
        ]
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=10)
        title_what = "Spectral-region"
    axis.axhline(0.0, color="#444444", linewidth=0.8)
    axis.set_ylabel("$\\Delta$F1 (baseline $-$ permuted)", fontsize=12)
    axis.set_title(
        f"{title_what} permutation importance - {args.checkpoint_dir.name}\n"
        f"{len(pairs)} tiles, {args.repeats} repeats, joint within-window pixel permutation",
        fontsize=12,
    )
    axis.grid(alpha=0.25, axis="y")
    axis.legend(frameon=False, fontsize=10)
    figure.savefig(output_dir / "permutation_importance_dF1.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(f"\nBaseline: OA {baseline['OA']:.3f} | " + " | ".join(f"F1_{n} {baseline[f'F1_{n}']:.3f}" for n in CLASS_NAMES.values()))
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved outputs to: {output_dir}")


def parse_args() -> argparse.Namespace:
    data_root = Path("/home/laura/Documents/data_model")
    default_checkpoint_dir = data_root / "outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=default_checkpoint_dir)
    parser.add_argument("--image-dir", type=Path, default=data_root / "predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76")
    parser.add_argument("--mask-dir", type=Path, default=data_root / "masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    # Site 1 training tiles are int-like reflectance counts (~0..10000); the model
    # was trained on that range, so inputs are fed unscaled by default.
    parser.add_argument("--reflectance-scale", type=float, default=1.0)
    parser.add_argument("--tile-size", type=int, default=152)
    parser.add_argument("--max-tiles", type=int, default=0, help="0 = use every paired tile")
    parser.add_argument("--chunk", type=int, default=4, help="Variants per forward pass")
    parser.add_argument("--class-weights", default="1,2,1")
    parser.add_argument("--window-nm", type=float, default=0.0,
                        help="If > 0, use contiguous ~window-nm wavelength windows instead of named regions")
    parser.add_argument("--window-boundaries", default="978.7,1320.9,1419.62",
                        help="Comma-separated wavelengths (nm) that windows must not span "
                             "(FX10/FX17 sensor boundary and water-absorption interval edges)")
    parser.add_argument("--per-band-ranges", default="",
                        help="Semicolon-separated 'start,end' nm ranges; every band inside is permuted "
                             "individually (overrides --window-nm)")
    args = parser.parse_args()
    if args.output_dir is None:
        if args.per_band_ranges:
            suffix = "_perband"
        elif args.window_nm > 0:
            suffix = f"_window{args.window_nm:g}nm"
        else:
            suffix = ""
        args.output_dir = args.checkpoint_dir / "post_inference" / f"spectral_permutation_importance{suffix}"
    return args


if __name__ == "__main__":
    run(parse_args())
