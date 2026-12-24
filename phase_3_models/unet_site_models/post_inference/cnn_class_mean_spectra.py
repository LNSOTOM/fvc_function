#!/usr/bin/env python3
"""Mean hyperspectral reflectance spectra by CNN-predicted FVC class.

The script reads a hyperspectral reflectance raster, a single-band prediction
raster on the same grid, and either a wavelength CSV or ENVI/raster wavelength
metadata. It writes a long-form CSV and a PNG plot with class means plus one
standard deviation envelopes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import re
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)


# The repository's inference scripts write 0 = BE, 1 = NPV, 2 = PV (255 = nodata), the same
# coding as the reference masks. Pass --class-labels for predictions coded otherwise.
DEFAULT_CLASS_LABELS = {0: "BE", 1: "NPV", 2: "PV"}
DEFAULT_OUTPUT_CSV = Path("cnn_class_mean_spectra.csv")
DEFAULT_OUTPUT_PNG = Path("cnn_class_mean_spectra.png")
RASTER_SUFFIXES = (".tif", ".tiff", ".dat", ".img", ".bsq", ".bil", ".bip")
DEFAULT_BOXPLOT_WAVELENGTHS = (550.0, 670.0, 860.0, 1240.0, 1600.0)
DEFAULT_DISTRIBUTION_Y_PAD_FRACTION = 0.05


@dataclass(frozen=True)
class InputPair:
    tile: str
    hyperspectral_path: Path
    prediction_path: Path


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


def read_wavelengths(raster_path: Path, band_count: int, wavelength_csv: Path | None) -> np.ndarray:
    if wavelength_csv is not None:
        wavelengths_frame = pd.read_csv(wavelength_csv)
        if "wavelength" in wavelengths_frame.columns:
            wavelengths = wavelengths_frame["wavelength"].to_numpy(dtype=np.float32)
        elif len(wavelengths_frame.columns) == 1:
            wavelengths = wavelengths_frame.iloc[:, 0].to_numpy(dtype=np.float32)
        else:
            raise ValueError(
                f"{wavelength_csv} must contain a 'wavelength' column or exactly one column."
            )
        if len(wavelengths) != band_count:
            raise ValueError(
                f"Number of wavelengths ({len(wavelengths)}) does not match raster bands ({band_count})."
            )
        return wavelengths

    header_path = raster_path.with_suffix(".hdr")
    if header_path.exists():
        header_text = header_path.read_text(encoding="utf-8", errors="ignore")
        for key in ("wavelength", "band names"):
            parsed = [
                wavelength
                for value in _extract_envi_list(header_text, key)
                if (wavelength := _parse_wavelength_from_text(value)) is not None
            ]
            if len(parsed) == band_count:
                return np.asarray(parsed, dtype=np.float32)

    with rasterio.open(raster_path) as src:
        parsed = [
            wavelength
            for description in src.descriptions
            if (wavelength := _parse_wavelength_from_text(description or "")) is not None
        ]
        if len(parsed) == band_count:
            return np.asarray(parsed, dtype=np.float32)

    raise ValueError(
        f"Could not resolve {band_count} wavelengths. Provide --wavelength-csv or ENVI wavelength metadata."
    )


def parse_class_labels(values: list[str]) -> dict[int, str]:
    if not values:
        return dict(DEFAULT_CLASS_LABELS)

    labels: dict[int, str] = {}
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError(f"Class label '{item}' must use VALUE:NAME format.")
            class_value_text, class_name = item.split(":", 1)
            class_value = int(class_value_text.strip())
            class_name = class_name.strip()
            if not class_name:
                raise ValueError(f"Class label '{item}' has an empty class name.")
            labels[class_value] = class_name

    if not labels:
        raise ValueError("At least one class label is required.")
    return labels


def parse_wavelength_targets(value: str) -> list[float]:
    targets = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        targets.append(float(item))
    if not targets:
        raise ValueError("At least one boxplot wavelength target is required.")
    return targets


def nearest_wavelength_bands(wavelengths: np.ndarray, targets: list[float]) -> list[dict]:
    selected = []
    seen_band_indexes = set()
    for target_nm in targets:
        band_index = int(np.argmin(np.abs(wavelengths - float(target_nm))))
        if band_index in seen_band_indexes:
            continue
        seen_band_indexes.add(band_index)
        selected.append(
            {
                "target_nm": float(target_nm),
                "band_index": band_index,
                "actual_nm": float(wavelengths[band_index]),
            }
        )
    return selected


def _deduplicate_paths(paths: list[Path]) -> list[Path]:
    seen = set()
    unique = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def discover_prediction_rasters(prediction_source: Path) -> list[Path]:
    if prediction_source.is_file():
        return [prediction_source]
    if not prediction_source.exists():
        raise FileNotFoundError(f"Prediction path does not exist: {prediction_source}")

    search_roots = []
    inference_outputs = prediction_source / "inference_outputs"
    if inference_outputs.is_dir():
        search_roots.append(inference_outputs)
    search_roots.append(prediction_source)

    stitched_matches = []
    fallback_matches = []
    for root in search_roots:
        for suffix in RASTER_SUFFIXES:
            stitched_matches.extend(sorted(root.glob(f"*/stitched_prediction{suffix}")))
            stitched_matches.extend(sorted(root.glob(f"stitched_prediction{suffix}")))
            stitched_matches.extend(sorted(root.rglob(f"stitched_prediction{suffix}")))
            fallback_matches.extend(sorted(root.rglob(f"*prediction*{suffix}")))
            fallback_matches.extend(sorted(root.rglob(f"*pred*{suffix}")))

    matches = _deduplicate_paths(stitched_matches) or _deduplicate_paths(
        [
            path
            for path in fallback_matches
            if not re.match(r"tile_\d+_prediction$", path.stem)
            and path.stem != "predicted_fvc_class"
            and "uncertainty" not in path.stem.lower()
            and "post_inference" not in path.parts
        ]
    )
    if not matches:
        expected = prediction_source / "inference_outputs" / "<tile>" / "stitched_prediction.tif"
        raise FileNotFoundError(
            f"No prediction rasters found under {prediction_source}. Expected files like {expected} "
            "or ENVI/GeoTIFF names matching stitched_prediction.*, *prediction.*, or *pred.*. Run inference first or pass "
            "--prediction directly to a single prediction raster."
        )
    return matches


def _tile_stem_from_prediction(prediction_path: Path) -> str:
    if prediction_path.stem == "stitched_prediction":
        return prediction_path.parent.name
    return prediction_path.stem


def find_hyperspectral_for_prediction(predictor_dir: Path, prediction_path: Path) -> Path:
    tile_stem = _tile_stem_from_prediction(prediction_path)
    prediction_text = str(prediction_path).lower()
    with rasterio.open(prediction_path) as prediction_src:
        prediction_shape = (prediction_src.height, prediction_src.width)

    def size_hint_score(candidate: Path) -> int:
        candidate_text = str(candidate).lower()
        if "s152" in prediction_text:
            return int("tiles_152" in candidate_text or "_152" in candidate_text)
        if "s224" in prediction_text:
            return int("tiles_224" in candidate_text or "_224" in candidate_text)
        if "s304" in prediction_text:
            return int("304px" in candidate_text or "tiles_3072" in candidate_text or "tiles_304" in candidate_text)
        return 1

    def matches_prediction_size(candidate: Path) -> bool:
        return size_hint_score(candidate) > 0

    def matches_prediction_shape(candidate: Path) -> bool:
        with rasterio.open(candidate) as candidate_src:
            return (candidate_src.height, candidate_src.width) == prediction_shape

    def is_candidate_match(candidate: Path) -> bool:
        return matches_prediction_size(candidate) and matches_prediction_shape(candidate)

    for suffix in RASTER_SUFFIXES:
        candidate = predictor_dir / f"{tile_stem}{suffix}"
        if candidate.exists() and is_candidate_match(candidate):
            return candidate

    for candidate in sorted(predictor_dir.glob(f"**/{tile_stem}.*")):
        if candidate.suffix.lower() in RASTER_SUFFIXES and is_candidate_match(candidate):
            return candidate

    prefix_matches = []
    prediction_stem = prediction_path.stem
    for suffix in RASTER_SUFFIXES:
        for candidate in predictor_dir.glob(f"**/*{suffix}"):
            if prediction_stem.startswith(f"{candidate.stem}_") and is_candidate_match(candidate):
                prefix_matches.append(candidate)
    if prefix_matches:
        return sorted(prefix_matches, key=lambda candidate: (-len(candidate.stem), str(candidate)))[0]

    predictor_root = next((parent for parent in [predictor_dir, *predictor_dir.parents] if parent.name == "predictors"), None)
    if predictor_root is not None:
        for suffix in RASTER_SUFFIXES:
            for candidate in predictor_root.glob(f"**/*{suffix}"):
                if prediction_stem.startswith(f"{candidate.stem}_") and is_candidate_match(candidate):
                    prefix_matches.append(candidate)
        if prefix_matches:
            def candidate_score(candidate: Path) -> tuple[int, int, str]:
                candidate_text = str(candidate).lower()
                score = size_hint_score(candidate) * 2
                if "fx10_fx17_215_trim" in prediction_text and "fx10_fx17_215_trim" in candidate_text:
                    score += 4
                return score, len(candidate.stem), str(candidate)

            return sorted(prefix_matches, key=lambda candidate: (-candidate_score(candidate)[0], -candidate_score(candidate)[1], candidate_score(candidate)[2]))[0]

    raise FileNotFoundError(
        f"No hyperspectral predictor found for prediction tile '{tile_stem}' under {predictor_dir}."
    )


def build_input_pairs(hyperspectral_source: Path, prediction_source: Path) -> list[InputPair]:
    prediction_paths = discover_prediction_rasters(prediction_source)

    if hyperspectral_source.is_file():
        if len(prediction_paths) != 1:
            raise ValueError(
                "A single --hyperspectral raster can only be used with a single --prediction raster. "
                "Use --predictor-dir for folder-to-folder processing."
            )
        return [
            InputPair(
                tile=hyperspectral_source.stem,
                hyperspectral_path=hyperspectral_source,
                prediction_path=prediction_paths[0],
            )
        ]

    if not hyperspectral_source.is_dir():
        raise FileNotFoundError(f"Hyperspectral path does not exist: {hyperspectral_source}")

    pairs = []
    skipped_predictions = []
    for prediction_path in prediction_paths:
        try:
            hyperspectral_path = find_hyperspectral_for_prediction(hyperspectral_source, prediction_path)
        except FileNotFoundError as exc:
            skipped_predictions.append((prediction_path, exc))
            continue
        pairs.append(
            InputPair(
                tile=hyperspectral_path.stem,
                hyperspectral_path=hyperspectral_path,
                prediction_path=prediction_path,
            )
        )
    if not pairs and skipped_predictions:
        raise skipped_predictions[0][1]
    for prediction_path, exc in skipped_predictions:
        print(f"Skipping unmatched prediction raster {prediction_path}: {exc}")
    return pairs


def _valid_reflectance_mask(
    cube: np.ndarray,
    nodata: float | int | None,
    min_reflectance: float | None,
    max_reflectance: float | None,
) -> np.ndarray:
    valid_mask = np.all(np.isfinite(cube), axis=0)

    if nodata is not None and np.isfinite(nodata):
        valid_mask &= np.all(cube != nodata, axis=0)

    if min_reflectance is not None:
        valid_mask &= np.all(cube >= float(min_reflectance), axis=0)
    if max_reflectance is not None:
        valid_mask &= np.all(cube <= float(max_reflectance), axis=0)

    return valid_mask


def _update_priority_sample(
    sample_values: dict[tuple[int, int], np.ndarray],
    sample_priorities: dict[tuple[int, int], np.ndarray],
    key: tuple[int, int],
    values: np.ndarray,
    max_count: int,
    rng: np.random.Generator,
) -> None:
    values = values[np.isfinite(values)].astype(np.float32, copy=False)
    if values.size == 0 or max_count <= 0:
        return

    priorities = rng.random(values.size, dtype=np.float32)
    old_values = sample_values.get(key)
    old_priorities = sample_priorities.get(key)
    if old_values is not None and old_priorities is not None:
        values = np.concatenate([old_values, values])
        priorities = np.concatenate([old_priorities, priorities])

    if values.size > max_count:
        keep = np.argpartition(priorities, max_count - 1)[:max_count]
        values = values[keep]
        priorities = priorities[keep]

    sample_values[key] = values
    sample_priorities[key] = priorities


def _accumulate_pair(
    input_pair: InputPair,
    wavelengths: np.ndarray,
    class_labels: dict[int, str],
    reflectance_scale: float,
    min_reflectance: float | None,
    max_reflectance: float | None,
    sums: dict[int, np.ndarray],
    sum_squares: dict[int, np.ndarray],
    counts: dict[int, int],
    boxplot_bands: list[dict],
    sample_values: dict[tuple[int, int], np.ndarray],
    sample_priorities: dict[tuple[int, int], np.ndarray],
    pixel_sample_per_class: int,
    rng: np.random.Generator,
) -> None:
    with rasterio.open(input_pair.hyperspectral_path) as hyperspectral_src, rasterio.open(input_pair.prediction_path) as prediction_src:
        if hyperspectral_src.height != prediction_src.height or hyperspectral_src.width != prediction_src.width:
            raise ValueError(
                "Hyperspectral raster and prediction raster must have the same rows and columns: "
                f"{(hyperspectral_src.height, hyperspectral_src.width)} vs "
                f"{(prediction_src.height, prediction_src.width)} for {input_pair.tile}"
            )
        if hyperspectral_src.count != len(wavelengths):
            raise ValueError(
                f"Number of wavelengths ({len(wavelengths)}) does not match raster bands ({hyperspectral_src.count})."
            )

        for _, window in hyperspectral_src.block_windows(1):
            cube = hyperspectral_src.read(window=window).astype(np.float32)
            nodata = hyperspectral_src.nodata
            if reflectance_scale and reflectance_scale != 1.0:
                cube /= float(reflectance_scale)
                if nodata is not None:
                    nodata = float(nodata) / float(reflectance_scale)

            prediction = prediction_src.read(1, window=window)
            valid_reflectance = _valid_reflectance_mask(
                cube,
                nodata,
                min_reflectance,
                max_reflectance,
            )

            for class_value in class_labels:
                class_mask = (prediction == class_value) & valid_reflectance
                class_pixel_count = int(np.count_nonzero(class_mask))
                if class_pixel_count == 0:
                    continue

                pixels = cube[:, class_mask].astype(np.float64)
                sums[class_value] += pixels.sum(axis=1)
                sum_squares[class_value] += np.square(pixels).sum(axis=1)
                counts[class_value] += class_pixel_count

                for band in boxplot_bands:
                    band_index = int(band["band_index"])
                    _update_priority_sample(
                        sample_values,
                        sample_priorities,
                        (class_value, band_index),
                        cube[band_index, class_mask],
                        pixel_sample_per_class,
                        rng,
                    )


def summarize_mean_spectra(
    input_pairs: list[InputPair],
    wavelengths: np.ndarray,
    class_labels: dict[int, str],
    reflectance_scale: float,
    min_reflectance: float | None,
    max_reflectance: float | None,
    boxplot_bands: list[dict],
    pixel_sample_per_class: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[tuple[int, int], np.ndarray]]:
    band_count = len(wavelengths)
    sums = {class_value: np.zeros(band_count, dtype=np.float64) for class_value in class_labels}
    sum_squares = {class_value: np.zeros(band_count, dtype=np.float64) for class_value in class_labels}
    counts = {class_value: 0 for class_value in class_labels}
    sample_values: dict[tuple[int, int], np.ndarray] = {}
    sample_priorities: dict[tuple[int, int], np.ndarray] = {}

    for input_pair in input_pairs:
        print(f"Processing {input_pair.tile}")
        _accumulate_pair(
            input_pair=input_pair,
            wavelengths=wavelengths,
            class_labels=class_labels,
            reflectance_scale=reflectance_scale,
            min_reflectance=min_reflectance,
            max_reflectance=max_reflectance,
            sums=sums,
            sum_squares=sum_squares,
            counts=counts,
            boxplot_bands=boxplot_bands,
            sample_values=sample_values,
            sample_priorities=sample_priorities,
            pixel_sample_per_class=pixel_sample_per_class,
            rng=rng,
        )

    records = []
    for class_value, class_name in class_labels.items():
        class_count = counts[class_value]
        if class_count == 0:
            mean_spectrum = np.full(len(wavelengths), math.nan, dtype=np.float64)
            sd_spectrum = np.full(len(wavelengths), math.nan, dtype=np.float64)
        else:
            mean_spectrum = sums[class_value] / class_count
            variance = (sum_squares[class_value] / class_count) - np.square(mean_spectrum)
            sd_spectrum = np.sqrt(np.maximum(variance, 0.0))

        for wavelength, mean_value, sd_value in zip(wavelengths, mean_spectrum, sd_spectrum):
            records.append(
                {
                    "class_id": class_value,
                    "class": class_name,
                    "wavelength": float(wavelength),
                    "mean_reflectance": float(mean_value),
                    "sd_reflectance": float(sd_value),
                    "n_pixels": class_count,
                }
            )

    return pd.DataFrame(records), sample_values


def write_plot(spectral_df: pd.DataFrame, class_labels: dict[int, str], output_png: Path, show: bool) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))

    for class_value, class_name in class_labels.items():
        class_frame = spectral_df[spectral_df["class_id"] == class_value]
        class_frame = class_frame[np.isfinite(class_frame["mean_reflectance"])]
        if class_frame.empty:
            print(f"No valid pixels for class {class_value}:{class_name}; skipping plot line.")
            continue

        wavelengths = class_frame["wavelength"].to_numpy(dtype=float)
        means = class_frame["mean_reflectance"].to_numpy(dtype=float)
        standard_deviations = class_frame["sd_reflectance"].to_numpy(dtype=float)

        axis.plot(wavelengths, means, label=class_name)
        axis.fill_between(
            wavelengths,
            means - standard_deviations,
            means + standard_deviations,
            alpha=0.2,
        )

    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Reflectance")
    axis.set_title("Mean hyperspectral reflectance by CNN-predicted FVC class")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_png, dpi=300)

    if show:
        plt.show()
    plt.close(figure)


def _distribution_y_limits(
    sample_values: dict[tuple[int, int], np.ndarray],
    y_min: float,
    y_max: float | None,
    y_pad_fraction: float,
) -> tuple[float, float]:
    finite_maxes = [float(np.nanmax(values)) for values in sample_values.values() if values.size > 0]
    plot_y_max = float(y_max) if y_max is not None else (max(finite_maxes) if finite_maxes else 1.0)
    if y_max is None:
        y_range = max(plot_y_max - y_min, 1e-6)
        plot_y_max += y_range * max(0.0, float(y_pad_fraction))
    if plot_y_max <= y_min:
        plot_y_max = y_min + 1.0
    return y_min, plot_y_max


def write_boxplot(
    sample_values: dict[tuple[int, int], np.ndarray],
    boxplot_bands: list[dict],
    class_labels: dict[int, str],
    output_boxplot: Path,
    y_min: float,
    y_max: float | None,
    y_pad_fraction: float,
) -> None:
    if not boxplot_bands:
        return

    plot_y_min, plot_y_max = _distribution_y_limits(sample_values, y_min, y_max, y_pad_fraction)

    figure, axes = plt.subplots(
        len(boxplot_bands),
        1,
        figsize=(7.5, max(3.0, 2.4 * len(boxplot_bands))),
        squeeze=False,
    )
    class_items = list(class_labels.items())

    for row_index, band in enumerate(boxplot_bands):
        axis = axes[row_index, 0]
        band_index = int(band["band_index"])
        groups = []
        labels = []
        for class_value, class_name in class_items:
            values = sample_values.get((class_value, band_index), np.asarray([], dtype=np.float32))
            if values.size == 0:
                continue
            groups.append(values.astype(float))
            labels.append(class_name)

        if groups:
            axis.boxplot(groups, tick_labels=labels, showfliers=False)
        axis.set_title(f"Reflectance near {band['target_nm']:.0f} nm (band {band_index + 1}, {band['actual_nm']:.1f} nm)")
        axis.set_xlabel("Predicted FVC class")
        axis.set_ylabel("Reflectance")
        axis.set_ylim(plot_y_min, plot_y_max)
        axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_boxplot, dpi=300)
    plt.close(figure)


def write_violin_plot(
    sample_values: dict[tuple[int, int], np.ndarray],
    boxplot_bands: list[dict],
    class_labels: dict[int, str],
    output_violin: Path,
    y_min: float,
    y_max: float | None,
    y_pad_fraction: float,
) -> None:
    if not boxplot_bands:
        return

    plot_y_min, plot_y_max = _distribution_y_limits(sample_values, y_min, y_max, y_pad_fraction)
    figure, axes = plt.subplots(
        len(boxplot_bands),
        1,
        figsize=(7.5, max(3.0, 2.4 * len(boxplot_bands))),
        squeeze=False,
    )
    class_items = list(class_labels.items())

    for row_index, band in enumerate(boxplot_bands):
        axis = axes[row_index, 0]
        band_index = int(band["band_index"])
        groups = []
        labels = []
        positions = []
        for position, (class_value, class_name) in enumerate(class_items, start=1):
            values = sample_values.get((class_value, band_index), np.asarray([], dtype=np.float32))
            if values.size == 0:
                continue
            groups.append(values.astype(float))
            labels.append(class_name)
            positions.append(position)

        if groups:
            axis.violinplot(groups, positions=positions, showmedians=True, widths=0.8)
            axis.boxplot(groups, positions=positions, widths=0.18, showfliers=False)
        axis.set_title(f"Reflectance near {band['target_nm']:.0f} nm (band {band_index + 1}, {band['actual_nm']:.1f} nm)")
        axis.set_xlabel("Predicted FVC class")
        axis.set_ylabel("Reflectance")
        axis.set_ylim(plot_y_min, plot_y_max)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels)
        axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_violin, dpi=300)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyperspectral", type=Path, default=None, help="Hyperspectral reflectance raster or predictor directory.")
    parser.add_argument("--predictor-dir", type=Path, default=None, help="Alias for a hyperspectral predictor directory.")
    parser.add_argument(
        "--prediction",
        type=Path,
        default=None,
        help="Single-band CNN prediction raster, prediction directory, or model directory containing inference_outputs.",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Alias for a model/output directory containing inference_outputs.")
    parser.add_argument("--wavelength-csv", type=Path, default=None, help="CSV with a wavelength column.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    parser.add_argument(
        "--class-label",
        action="append",
        default=[],
        help="Class mapping as VALUE:NAME. May be repeated or comma-separated. Default: 0:BE,1:NPV,2:PV (as written by the inference scripts).",
    )
    parser.add_argument(
        "--reflectance-scale",
        type=float,
        default=1.0,
        help="Divide raster values by this value before summarizing; use 10000 for scaled int reflectance.",
    )
    parser.add_argument("--min-reflectance", type=float, default=0.0)
    parser.add_argument("--max-reflectance", type=float, default=1.5)
    parser.add_argument(
        "--output-boxplot",
        type=Path,
        default=None,
        help="PNG path for sampled reflectance boxplots at selected wavelengths. Defaults to OUTPUT_PNG stem + '_boxplots.png'.",
    )
    parser.add_argument(
        "--output-violin",
        type=Path,
        default=None,
        help="PNG path for sampled reflectance violin plots at selected wavelengths. Defaults to OUTPUT_PNG stem + '_violins.png'.",
    )
    parser.add_argument(
        "--boxplot-wavelengths",
        default=",".join(str(value).rstrip("0").rstrip(".") for value in DEFAULT_BOXPLOT_WAVELENGTHS),
        help="Comma-separated wavelength targets for class reflectance boxplots.",
    )
    parser.add_argument(
        "--pixel-sample-per-class",
        type=int,
        default=5000,
        help="Maximum sampled pixels per class and selected wavelength for boxplots; 0 disables boxplots.",
    )
    parser.add_argument("--boxplot-ymin", type=float, default=0.0, help="Lower y-axis limit for reflectance boxplots.")
    parser.add_argument(
        "--boxplot-ymax",
        type=float,
        default=None,
        help="Upper y-axis limit for reflectance boxplots. Defaults to the maximum sampled reflectance across selected wavelengths.",
    )
    parser.add_argument(
        "--distribution-y-pad-fraction",
        type=float,
        default=DEFAULT_DISTRIBUTION_Y_PAD_FRACTION,
        help="Headroom added above the maximum sampled reflectance when distribution plot y-max is automatic.",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot interactively after saving it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_labels = parse_class_labels(args.class_label)

    hyperspectral_source = args.hyperspectral or args.predictor_dir
    prediction_source = args.prediction or args.model_dir
    if hyperspectral_source is None:
        raise ValueError("Provide --hyperspectral or --predictor-dir.")
    if prediction_source is None:
        raise ValueError("Provide --prediction or --model-dir.")

    input_pairs = build_input_pairs(hyperspectral_source, prediction_source)

    with rasterio.open(input_pairs[0].hyperspectral_path) as src:
        band_count = src.count
    wavelengths = read_wavelengths(input_pairs[0].hyperspectral_path, band_count, args.wavelength_csv)
    boxplot_bands = nearest_wavelength_bands(wavelengths, parse_wavelength_targets(args.boxplot_wavelengths))
    rng = np.random.default_rng(42)

    spectral_df, sample_values = summarize_mean_spectra(
        input_pairs=input_pairs,
        wavelengths=wavelengths,
        class_labels=class_labels,
        reflectance_scale=args.reflectance_scale,
        min_reflectance=args.min_reflectance,
        max_reflectance=args.max_reflectance,
        boxplot_bands=boxplot_bands,
        pixel_sample_per_class=args.pixel_sample_per_class,
        rng=rng,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    spectral_df.to_csv(args.output_csv, index=False)
    write_plot(spectral_df, class_labels, args.output_png, args.show)
    output_boxplot = args.output_boxplot or args.output_png.with_name(f"{args.output_png.stem}_boxplots{args.output_png.suffix}")
    output_violin = args.output_violin or args.output_png.with_name(f"{args.output_png.stem}_violins{args.output_png.suffix}")
    if args.pixel_sample_per_class > 0:
        output_boxplot.parent.mkdir(parents=True, exist_ok=True)
        output_violin.parent.mkdir(parents=True, exist_ok=True)
        write_boxplot(
            sample_values,
            boxplot_bands,
            class_labels,
            output_boxplot,
            args.boxplot_ymin,
            args.boxplot_ymax,
            args.distribution_y_pad_fraction,
        )
        write_violin_plot(
            sample_values,
            boxplot_bands,
            class_labels,
            output_violin,
            args.boxplot_ymin,
            args.boxplot_ymax,
            args.distribution_y_pad_fraction,
        )

    print(f"Processed {len(input_pairs)} input pair(s).")
    print(f"Wrote spectral summary: {args.output_csv}")
    print(f"Wrote spectral plot: {args.output_png}")
    if args.pixel_sample_per_class > 0:
        print(f"Wrote reflectance boxplots: {output_boxplot}")
        print(f"Wrote reflectance violins: {output_violin}")


if __name__ == "__main__":
    main()