#!/usr/bin/env python3
"""Uncertainty-stratified and confusion-stratified mean reflectance spectra.

For each CNN-predicted FVC class, valid pixels are split into high- and
low-uncertainty strata using class-wise quantiles of the Monte Carlo dropout
uncertainty raster, and mean reflectance spectra with one standard deviation
envelopes are written for each stratum. If a reference mask is provided,
confusion pairs (predicted class -> reference class) are summarised the same
way, together with their mean uncertainty, to trace which land-cover mixtures
drive classification difficulty.

Inputs are pixel-aligned rasters on the same grid: a multi-band reflectance
raster, a single-band prediction raster, a single-band uncertainty raster, and
optionally a single-band reference mask. Repeat the arguments to process
multiple tiles; paths are paired in order.

Example:
  python uncertainty_stratified_spectra.py \
    --hyperspectral tiles/tile_65.tif tiles/tile_76.tif \
    --prediction preds/tile_65_pred.tif preds/tile_76_pred.tif \
    --uncertainty unc/tile_65_unc.tif unc/tile_76_unc.tif \
    --reference-mask masks/tile_65_mask.tif masks/tile_76_mask.tif \
    --reflectance-scale 10000 \
    --output-dir uncertainty_spectra
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio


# The repository's inference scripts write 0 = BE, 1 = NPV, 2 = PV (255 = nodata), the same
# coding as the reference masks. Pass --class-labels for predictions coded otherwise.
DEFAULT_CLASS_LABELS = {0: "BE", 1: "NPV", 2: "PV"}
DEFAULT_MASK_CLASS_LABELS = {0: "BE", 1: "NPV", 2: "PV"}
STRATUM_COLORS = {"high": "#d62728", "low": "#1f77b4"}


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
        frame = pd.read_csv(wavelength_csv)
        if "wavelength" in frame.columns:
            wavelengths = frame["wavelength"].to_numpy(dtype=np.float32)
        elif len(frame.columns) == 1:
            wavelengths = frame.iloc[:, 0].to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"{wavelength_csv} must contain a 'wavelength' column or exactly one column.")
        if len(wavelengths) != band_count:
            raise ValueError(f"Number of wavelengths ({len(wavelengths)}) does not match raster bands ({band_count}).")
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

    raise ValueError(f"Could not resolve {band_count} wavelengths. Provide --wavelength-csv or ENVI wavelength metadata.")


def parse_class_labels(values: list[str] | None, default: dict[int, str]) -> dict[int, str]:
    if not values:
        return dict(default)
    labels: dict[int, str] = {}
    for value in values:
        key, _, name = value.partition(":")
        labels[int(key)] = name.strip() or str(key)
    return labels


@dataclass
class SpectraAccumulator:
    band_count: int
    total: np.ndarray = field(init=False)
    total_sq: np.ndarray = field(init=False)
    count: int = 0
    uncertainty_total: float = 0.0

    def __post_init__(self) -> None:
        self.total = np.zeros(self.band_count, dtype=np.float64)
        self.total_sq = np.zeros(self.band_count, dtype=np.float64)

    def add(self, spectra: np.ndarray, uncertainty: np.ndarray) -> None:
        if spectra.size == 0:
            return
        self.total += spectra.sum(axis=0, dtype=np.float64)
        self.total_sq += np.square(spectra, dtype=np.float64).sum(axis=0)
        self.count += int(spectra.shape[0])
        self.uncertainty_total += float(uncertainty.sum(dtype=np.float64))

    def mean(self) -> np.ndarray:
        return self.total / max(self.count, 1)

    def std(self) -> np.ndarray:
        mean = self.mean()
        variance = np.maximum(self.total_sq / max(self.count, 1) - np.square(mean), 0.0)
        return np.sqrt(variance)

    def mean_uncertainty(self) -> float:
        return self.uncertainty_total / max(self.count, 1)


def _read_single_band(path: Path) -> tuple[np.ndarray, float | None]:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float64), src.nodata


def _valid_reflectance_mask(
    cube: np.ndarray,
    nodata: float | None,
    min_reflectance: float,
    max_reflectance: float,
) -> np.ndarray:
    valid = np.all(np.isfinite(cube), axis=0)
    if nodata is not None and np.isfinite(nodata):
        valid &= np.all(cube != nodata, axis=0)
    valid &= np.all(cube >= min_reflectance, axis=0)
    valid &= np.all(cube <= max_reflectance, axis=0)
    return valid


def _load_tile(
    hyperspectral_path: Path,
    prediction_path: Path,
    uncertainty_path: Path | None,
    mask_path: Path | None,
    reflectance_scale: float,
    min_reflectance: float,
    max_reflectance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    with rasterio.open(hyperspectral_path) as src:
        cube = src.read().astype(np.float64)
        nodata = src.nodata
    if reflectance_scale and reflectance_scale != 1.0:
        cube /= float(reflectance_scale)
        if nodata is not None:
            nodata = float(nodata) / float(reflectance_scale)

    prediction, prediction_nodata = _read_single_band(prediction_path)
    if uncertainty_path is not None:
        uncertainty, uncertainty_nodata = _read_single_band(uncertainty_path)
    else:
        uncertainty = np.zeros(prediction.shape, dtype=np.float64)
        uncertainty_nodata = None
    reference = None
    if mask_path is not None:
        reference, reference_nodata = _read_single_band(mask_path)
        if reference_nodata is not None:
            reference[reference == reference_nodata] = np.nan

    for raster, name in ((prediction, "prediction"), (uncertainty, "uncertainty")):
        if raster.shape != cube.shape[1:]:
            raise ValueError(f"{name} raster {raster.shape} does not match reflectance grid {cube.shape[1:]}.")
    if reference is not None and reference.shape != cube.shape[1:]:
        raise ValueError(f"reference mask {reference.shape} does not match reflectance grid {cube.shape[1:]}.")

    valid = _valid_reflectance_mask(cube, nodata, min_reflectance, max_reflectance)
    valid &= np.isfinite(uncertainty)
    if uncertainty_nodata is not None and np.isfinite(uncertainty_nodata):
        valid &= uncertainty != uncertainty_nodata
    if prediction_nodata is not None and np.isfinite(prediction_nodata):
        valid &= prediction != prediction_nodata
    return cube, prediction, uncertainty, reference, valid


def run(args: argparse.Namespace) -> None:
    class_labels = parse_class_labels(args.class_labels, DEFAULT_CLASS_LABELS)
    mask_labels = parse_class_labels(args.mask_class_labels, DEFAULT_MASK_CLASS_LABELS)
    mask_paths: list[Path | None] = list(args.reference_mask or [])
    if mask_paths and len(mask_paths) != len(args.hyperspectral):
        raise ValueError("--reference-mask count must match --hyperspectral count.")
    if not mask_paths:
        mask_paths = [None] * len(args.hyperspectral)
    uncertainty_paths: list[Path | None] = list(args.uncertainty or [])
    if uncertainty_paths and len(uncertainty_paths) != len(args.hyperspectral):
        raise ValueError("--uncertainty count must match --hyperspectral count.")
    if not uncertainty_paths:
        uncertainty_paths = [None] * len(args.hyperspectral)
    if len(args.prediction) != len(args.hyperspectral):
        raise ValueError("--prediction count must match --hyperspectral count.")

    tiles = []
    has_uncertainty = any(path is not None for path in uncertainty_paths)
    class_uncertainties: dict[int, list[np.ndarray]] = defaultdict(list)
    wavelengths: np.ndarray | None = None
    for hyperspectral_path, prediction_path, uncertainty_path, mask_path in zip(
        args.hyperspectral, args.prediction, uncertainty_paths, mask_paths
    ):
        cube, prediction, uncertainty, reference, valid = _load_tile(
            hyperspectral_path,
            prediction_path,
            uncertainty_path,
            mask_path,
            args.reflectance_scale,
            args.min_reflectance,
            args.max_reflectance,
        )
        if wavelengths is None:
            wavelengths = read_wavelengths(hyperspectral_path, cube.shape[0], args.wavelength_csv)
        tiles.append((cube, prediction, uncertainty, reference, valid))
        if has_uncertainty:
            for class_value in class_labels:
                selected = (prediction == class_value) & valid
                if selected.any():
                    class_uncertainties[class_value].append(uncertainty[selected])

    assert wavelengths is not None
    band_count = len(wavelengths)
    thresholds: dict[int, tuple[float, float]] = {}
    for class_value, chunks in class_uncertainties.items():
        pooled = np.concatenate(chunks)
        thresholds[class_value] = (
            float(np.quantile(pooled, args.low_quantile)),
            float(np.quantile(pooled, args.high_quantile)),
        )

    strata: dict[tuple[int, str], SpectraAccumulator] = defaultdict(lambda: SpectraAccumulator(band_count))
    confusion: dict[tuple[int, int], SpectraAccumulator] = defaultdict(lambda: SpectraAccumulator(band_count))
    for cube, prediction, uncertainty, reference, valid in tiles:
        flat_cube = cube.reshape(band_count, -1).T
        flat_prediction = prediction.ravel()
        flat_uncertainty = uncertainty.ravel()
        flat_valid = valid.ravel()
        flat_reference = reference.ravel() if reference is not None else None
        for class_value in class_labels:
            in_class = (flat_prediction == class_value) & flat_valid
            if class_value in thresholds:
                low_threshold, high_threshold = thresholds[class_value]
                for stratum, selected in (
                    ("low", in_class & (flat_uncertainty <= low_threshold)),
                    ("high", in_class & (flat_uncertainty >= high_threshold)),
                ):
                    strata[(class_value, stratum)].add(flat_cube[selected], flat_uncertainty[selected])
            if flat_reference is not None:
                referenced = in_class & np.isfinite(flat_reference)
                for reference_value in np.unique(flat_reference[referenced]).astype(int):
                    pair = referenced & (flat_reference == reference_value)
                    confusion[(class_value, reference_value)].add(flat_cube[pair], flat_uncertainty[pair])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if strata:
        stratum_rows = []
        for (class_value, stratum), accumulator in sorted(strata.items()):
            mean = accumulator.mean()
            std = accumulator.std()
            for band_index in range(band_count):
                stratum_rows.append(
                    {
                        "class": class_labels.get(class_value, str(class_value)),
                        "stratum": f"{stratum}_uncertainty",
                        "wavelength_nm": float(wavelengths[band_index]),
                        "mean_reflectance": float(mean[band_index]),
                        "sd_reflectance": float(std[band_index]),
                        "pixel_count": accumulator.count,
                        "mean_uncertainty": accumulator.mean_uncertainty(),
                    }
                )
        pd.DataFrame(stratum_rows).to_csv(output_dir / "uncertainty_stratified_spectra.csv", index=False)

        figure, axes = plt.subplots(1, len(class_labels), figsize=(5.4 * len(class_labels), 4.2), sharey=True)
        axes = np.atleast_1d(axes)
        for axis, (class_value, class_name) in zip(axes, sorted(class_labels.items())):
            for stratum in ("low", "high"):
                accumulator = strata.get((class_value, stratum))
                if accumulator is None or accumulator.count == 0:
                    continue
                mean = accumulator.mean()
                std = accumulator.std()
                color = STRATUM_COLORS[stratum]
                label = f"{stratum} uncertainty (n={accumulator.count}, U={accumulator.mean_uncertainty():.3f})"
                axis.plot(wavelengths, mean, color=color, label=label)
                axis.fill_between(wavelengths, mean - std, mean + std, color=color, alpha=0.2)
            axis.set_title(f"Predicted {class_name}")
            axis.set_xlabel("Wavelength (nm)")
            axis.legend(fontsize=8)
        axes[0].set_ylabel("Reflectance")
        figure.tight_layout()
        figure.savefig(output_dir / "uncertainty_stratified_spectra.png", dpi=300)
        plt.close(figure)

    if confusion:
        confusion_rows = []
        for (predicted_value, reference_value), accumulator in sorted(confusion.items()):
            mean = accumulator.mean()
            std = accumulator.std()
            pair_name = (
                f"{class_labels.get(predicted_value, predicted_value)}->"
                f"{mask_labels.get(reference_value, reference_value)}"
            )
            for band_index in range(band_count):
                confusion_rows.append(
                    {
                        "pair": pair_name,
                        "predicted": class_labels.get(predicted_value, str(predicted_value)),
                        "reference": mask_labels.get(reference_value, str(reference_value)),
                        "wavelength_nm": float(wavelengths[band_index]),
                        "mean_reflectance": float(mean[band_index]),
                        "sd_reflectance": float(std[band_index]),
                        "pixel_count": accumulator.count,
                        "mean_uncertainty": accumulator.mean_uncertainty() if has_uncertainty else float("nan"),
                    }
                )
        confusion_frame = pd.DataFrame(confusion_rows)
        confusion_frame.to_csv(output_dir / "confusion_pair_spectra.csv", index=False)

        summary = (
            confusion_frame.groupby("pair", as_index=False)
            .first()[["pair", "pixel_count", "mean_uncertainty"]]
            .sort_values("pixel_count", ascending=False)
        )
        summary.to_csv(output_dir / "confusion_pair_summary.csv", index=False)

        top_pairs = summary.head(args.max_confusion_pairs)["pair"].tolist()
        figure, axis = plt.subplots(figsize=(7.2, 4.6))
        for pair_name in top_pairs:
            pair_frame = confusion_frame[confusion_frame["pair"] == pair_name]
            count = int(pair_frame["pixel_count"].iloc[0])
            mean_uncertainty = float(pair_frame["mean_uncertainty"].iloc[0])
            label = f"{pair_name} (n={count}, U={mean_uncertainty:.3f})" if has_uncertainty else f"{pair_name} (n={count})"
            axis.plot(
                pair_frame["wavelength_nm"],
                pair_frame["mean_reflectance"],
                label=label,
            )
        axis.set_xlabel("Wavelength (nm)")
        axis.set_ylabel("Reflectance")
        axis.set_title("Mean spectra by prediction-reference confusion pair")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / "confusion_pair_spectra.png", dpi=300)
        plt.close(figure)

    if thresholds:
        threshold_rows = [
            {
                "class": class_labels.get(class_value, str(class_value)),
                "low_quantile": args.low_quantile,
                "high_quantile": args.high_quantile,
                "low_threshold": low_threshold,
                "high_threshold": high_threshold,
            }
            for class_value, (low_threshold, high_threshold) in sorted(thresholds.items())
        ]
        pd.DataFrame(threshold_rows).to_csv(output_dir / "uncertainty_thresholds.csv", index=False)
    print(f"Wrote outputs to {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hyperspectral", type=Path, nargs="+", required=True, help="Reflectance raster(s).")
    parser.add_argument("--prediction", type=Path, nargs="+", required=True, help="Predicted-class raster(s), paired in order.")
    parser.add_argument("--uncertainty", type=Path, nargs="*", default=None, help="Optional MC-dropout uncertainty raster(s), paired in order; omit for confusion-only analysis.")
    parser.add_argument("--reference-mask", type=Path, nargs="*", default=None, help="Optional reference mask raster(s) for confusion pairs.")
    parser.add_argument("--wavelength-csv", type=Path, default=None, help="CSV with a wavelength column.")
    parser.add_argument(
        "--class-labels",
        nargs="*",
        default=None,
        help="Prediction class labels as value:name pairs (default 0:BE 1:NPV 2:PV, as written by the inference scripts).",
    )
    parser.add_argument(
        "--mask-class-labels",
        nargs="*",
        default=None,
        help="Reference mask labels as value:name pairs, e.g. 0:BE 1:NPV 2:PV.",
    )
    parser.add_argument(
        "--reflectance-scale",
        type=float,
        default=1.0,
        help="Divide reflectance values by this value; use 10000 for scaled int reflectance.",
    )
    parser.add_argument("--min-reflectance", type=float, default=0.0)
    parser.add_argument("--max-reflectance", type=float, default=1.5)
    parser.add_argument("--low-quantile", type=float, default=0.25, help="Class-wise quantile defining low-uncertainty pixels.")
    parser.add_argument("--high-quantile", type=float, default=0.75, help="Class-wise quantile defining high-uncertainty pixels.")
    parser.add_argument("--max-confusion-pairs", type=int, default=6, help="Number of confusion pairs plotted.")
    parser.add_argument("--output-dir", type=Path, default=Path("uncertainty_stratified_spectra"))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
