#!/usr/bin/env python3
"""Mean hyperspectral reflectance spectra by FVC mask class.

This script reads hyperspectral reflectance ENVI/GeoTIFF tiles and matching
single-band FVC mask rasters on the same grid. It writes class-wise mean spectra,
class pixel counts per tile, and a PNG plot with one standard deviation envelopes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio


DEFAULT_CLASS_LABELS = {0: "BE", 1: "NPV", 2: "PV"}
DEFAULT_OUTPUT_CSV = Path("mask_class_mean_spectra.csv")
DEFAULT_OUTPUT_PIXEL_COUNTS = Path("mask_class_pixel_counts.csv")
DEFAULT_OUTPUT_PNG = Path("mask_class_mean_spectra.png")
RASTER_SUFFIXES = (".tif", ".tiff", ".dat", ".img", ".bsq", ".bil", ".bip")


@dataclass(frozen=True)
class InputPair:
    tile: str
    hyperspectral_path: Path
    mask_path: Path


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


def parse_ignore_values(value: str) -> set[int]:
    ignore_values = set()
    for item in value.split(","):
        item = item.strip()
        if item:
            ignore_values.add(int(item))
    return ignore_values


def _tile_stem_from_hyperspectral(path: Path) -> str:
    return path.stem


def _candidate_mask_names(tile_stem: str, suffix: str) -> list[str]:
    return [
        f"mask_{tile_stem}{suffix}",
        f"{tile_stem}{suffix}",
        f"mask_{tile_stem.replace('tiles_', '')}{suffix}",
    ]


def find_mask_for_tile(mask_dir: Path, tile_stem: str) -> Path:
    for suffix in RASTER_SUFFIXES:
        for name in _candidate_mask_names(tile_stem, suffix):
            candidate = mask_dir / name
            if candidate.exists():
                return candidate

    for candidate in sorted(mask_dir.glob(f"**/*{tile_stem}*")):
        if candidate.suffix.lower() in RASTER_SUFFIXES:
            return candidate

    raise FileNotFoundError(f"No mask raster found for tile '{tile_stem}' under {mask_dir}.")


def build_input_pairs(hyperspectral_source: Path, mask_source: Path) -> list[InputPair]:
    if hyperspectral_source.is_file():
        if mask_source.is_dir():
            mask_path = find_mask_for_tile(mask_source, hyperspectral_source.stem)
        elif mask_source.is_file():
            mask_path = mask_source
        else:
            raise FileNotFoundError(f"Mask path does not exist: {mask_source}")
        return [InputPair(tile=hyperspectral_source.stem, hyperspectral_path=hyperspectral_source, mask_path=mask_path)]

    if not hyperspectral_source.is_dir():
        raise FileNotFoundError(f"Hyperspectral path does not exist: {hyperspectral_source}")
    if not mask_source.is_dir():
        raise ValueError("A hyperspectral directory requires --mask-dir to be a directory.")

    pairs = []
    for hyperspectral_path in sorted(hyperspectral_source.iterdir()):
        if not hyperspectral_path.is_file() or hyperspectral_path.suffix.lower() not in RASTER_SUFFIXES:
            continue
        tile_stem = _tile_stem_from_hyperspectral(hyperspectral_path)
        pairs.append(InputPair(tile=tile_stem, hyperspectral_path=hyperspectral_path, mask_path=find_mask_for_tile(mask_source, tile_stem)))

    if not pairs:
        raise FileNotFoundError(f"No hyperspectral rasters found under {hyperspectral_source}.")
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


def _accumulate_pair(
    input_pair: InputPair,
    wavelengths: np.ndarray,
    class_labels: dict[int, str],
    ignore_values: set[int],
    reflectance_scale: float,
    min_reflectance: float | None,
    max_reflectance: float | None,
    sums: dict[int, np.ndarray],
    sum_squares: dict[int, np.ndarray],
    counts: dict[int, int],
    tile_count_records: list[dict],
) -> None:
    with rasterio.open(input_pair.hyperspectral_path) as hyperspectral_src, rasterio.open(input_pair.mask_path) as mask_src:
        if hyperspectral_src.height != mask_src.height or hyperspectral_src.width != mask_src.width:
            raise ValueError(
                "Hyperspectral raster and mask raster must have the same rows and columns: "
                f"{(hyperspectral_src.height, hyperspectral_src.width)} vs "
                f"{(mask_src.height, mask_src.width)} for {input_pair.tile}"
            )
        if hyperspectral_src.count != len(wavelengths):
            raise ValueError(f"Number of wavelengths ({len(wavelengths)}) does not match raster bands ({hyperspectral_src.count}).")

        mask_nodata = mask_src.nodata
        pair_ignore_values = set(ignore_values)
        if mask_nodata is not None and np.isfinite(mask_nodata):
            pair_ignore_values.add(int(mask_nodata))

        for _, window in hyperspectral_src.block_windows(1):
            cube = hyperspectral_src.read(window=window).astype(np.float32)
            nodata = hyperspectral_src.nodata
            if reflectance_scale and reflectance_scale != 1.0:
                cube /= float(reflectance_scale)
                if nodata is not None:
                    nodata = float(nodata) / float(reflectance_scale)

            mask = mask_src.read(1, window=window)
            valid_reflectance = _valid_reflectance_mask(cube, nodata, min_reflectance, max_reflectance)
            if pair_ignore_values:
                valid_mask_values = ~np.isin(mask, list(pair_ignore_values))
            else:
                valid_mask_values = np.ones(mask.shape, dtype=bool)

            for class_value in class_labels:
                class_mask = (mask == class_value) & valid_mask_values & valid_reflectance
                class_pixel_count = int(np.count_nonzero(class_mask))
                if class_pixel_count == 0:
                    continue

                pixels = cube[:, class_mask].astype(np.float64)
                sums[class_value] += pixels.sum(axis=1)
                sum_squares[class_value] += np.square(pixels).sum(axis=1)
                counts[class_value] += class_pixel_count
                tile_count_records.append(
                    {
                        "tile": input_pair.tile,
                        "class_id": class_value,
                        "class": class_labels[class_value],
                        "n_pixels": class_pixel_count,
                    }
                )


def summarize_mean_spectra(
    input_pairs: list[InputPair],
    wavelengths: np.ndarray,
    class_labels: dict[int, str],
    ignore_values: set[int],
    reflectance_scale: float,
    min_reflectance: float | None,
    max_reflectance: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    band_count = len(wavelengths)
    sums = {class_value: np.zeros(band_count, dtype=np.float64) for class_value in class_labels}
    sum_squares = {class_value: np.zeros(band_count, dtype=np.float64) for class_value in class_labels}
    counts = {class_value: 0 for class_value in class_labels}
    tile_count_records: list[dict] = []

    for input_pair in input_pairs:
        print(f"Processing {input_pair.tile}")
        _accumulate_pair(
            input_pair=input_pair,
            wavelengths=wavelengths,
            class_labels=class_labels,
            ignore_values=ignore_values,
            reflectance_scale=reflectance_scale,
            min_reflectance=min_reflectance,
            max_reflectance=max_reflectance,
            sums=sums,
            sum_squares=sum_squares,
            counts=counts,
            tile_count_records=tile_count_records,
        )

    records = []
    for class_value, class_name in class_labels.items():
        class_count = counts[class_value]
        if class_count == 0:
            mean_spectrum = np.full(band_count, np.nan, dtype=np.float64)
            sd_spectrum = np.full(band_count, np.nan, dtype=np.float64)
        else:
            mean_spectrum = sums[class_value] / class_count
            variance = (sum_squares[class_value] / class_count) - np.square(mean_spectrum)
            sd_spectrum = np.sqrt(np.maximum(variance, 0.0))

        for band_index, (wavelength, mean_value, sd_value) in enumerate(zip(wavelengths, mean_spectrum, sd_spectrum), start=1):
            records.append(
                {
                    "class_id": class_value,
                    "class": class_name,
                    "band_index": band_index,
                    "wavelength": float(wavelength),
                    "mean_reflectance": float(mean_value),
                    "sd_reflectance": float(sd_value),
                    "n_pixels": class_count,
                }
            )

    tile_counts = pd.DataFrame(tile_count_records)
    if not tile_counts.empty:
        tile_counts = tile_counts.groupby(["tile", "class_id", "class"], as_index=False)["n_pixels"].sum()
    return pd.DataFrame(records), tile_counts


def write_plot(
    spectral_df: pd.DataFrame,
    class_labels: dict[int, str],
    output_png: Path,
    title: str,
    join_lines: list[float],
    show: bool,
) -> None:
    figure, axis = plt.subplots(figsize=(11, 6))

    for class_value, class_name in class_labels.items():
        class_frame = spectral_df[spectral_df["class_id"] == class_value]
        class_frame = class_frame[np.isfinite(class_frame["mean_reflectance"])]
        if class_frame.empty:
            print(f"No valid pixels for class {class_value}:{class_name}; skipping plot line.")
            continue

        wavelengths = class_frame["wavelength"].to_numpy(dtype=float)
        means = class_frame["mean_reflectance"].to_numpy(dtype=float)
        standard_deviations = class_frame["sd_reflectance"].to_numpy(dtype=float)
        n_pixels = int(class_frame["n_pixels"].iloc[0])

        axis.plot(wavelengths, means, label=f"{class_name} (n={n_pixels:,})")
        axis.fill_between(
            wavelengths,
            np.maximum(means - standard_deviations, 0.0),
            means + standard_deviations,
            alpha=0.15,
            linewidth=0,
        )

    if join_lines:
        for index, wavelength in enumerate(join_lines):
            axis.axvline(float(wavelength), color="0.35", linestyle="--" if index == 0 else ":", linewidth=1.0, alpha=0.7)

    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Reflectance")
    axis.set_title(title)
    axis.legend(loc="best")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_png, dpi=180)

    if show:
        plt.show()
    plt.close(figure)


def parse_join_lines(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyperspectral", type=Path, default=None, help="Hyperspectral reflectance raster or predictor directory.")
    parser.add_argument("--predictor-dir", type=Path, default=None, help="Alias for a hyperspectral predictor directory.")
    parser.add_argument("--mask", type=Path, default=None, help="Single-band FVC mask raster or mask directory.")
    parser.add_argument("--mask-dir", type=Path, default=None, help="Alias for an FVC mask directory.")
    parser.add_argument("--wavelength-csv", type=Path, default=None, help="CSV with a wavelength column.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-pixel-counts", type=Path, default=DEFAULT_OUTPUT_PIXEL_COUNTS)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    parser.add_argument(
        "--class-label",
        action="append",
        default=[],
        help="Class mapping as VALUE:NAME. May be repeated or comma-separated. Default: 0:BE,1:NPV,2:PV.",
    )
    parser.add_argument(
        "--ignore-value",
        default="-1,255",
        help="Comma-separated mask values to ignore. Mask nodata is always ignored as well.",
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
        "--join-lines",
        default="",
        help="Optional comma-separated wavelengths to mark with vertical lines, e.g. 950.485,978.850.",
    )
    parser.add_argument("--title", default="Mean hyperspectral reflectance by FVC mask class")
    parser.add_argument("--show", action="store_true", help="Display the plot interactively after saving it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_labels = parse_class_labels(args.class_label)
    ignore_values = parse_ignore_values(args.ignore_value)

    hyperspectral_source = args.hyperspectral or args.predictor_dir
    mask_source = args.mask or args.mask_dir
    if hyperspectral_source is None:
        raise ValueError("Provide --hyperspectral or --predictor-dir.")
    if mask_source is None:
        raise ValueError("Provide --mask or --mask-dir.")

    input_pairs = build_input_pairs(hyperspectral_source, mask_source)

    with rasterio.open(input_pairs[0].hyperspectral_path) as src:
        band_count = src.count
    wavelengths = read_wavelengths(input_pairs[0].hyperspectral_path, band_count, args.wavelength_csv)

    spectral_df, tile_counts_df = summarize_mean_spectra(
        input_pairs=input_pairs,
        wavelengths=wavelengths,
        class_labels=class_labels,
        ignore_values=ignore_values,
        reflectance_scale=args.reflectance_scale,
        min_reflectance=args.min_reflectance,
        max_reflectance=args.max_reflectance,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_pixel_counts.parent.mkdir(parents=True, exist_ok=True)
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    spectral_df.to_csv(args.output_csv, index=False)
    tile_counts_df.to_csv(args.output_pixel_counts, index=False)
    write_plot(spectral_df, class_labels, args.output_png, args.title, parse_join_lines(args.join_lines), args.show)

    print(f"Processed {len(input_pairs)} input pair(s).")
    print(f"Wrote spectral summary: {args.output_csv}")
    print(f"Wrote pixel counts: {args.output_pixel_counts}")
    print(f"Wrote spectral plot: {args.output_png}")


if __name__ == "__main__":
    main()