#!/usr/bin/env python3
"""Post-inference growth-form condition analysis.

This script overlays a hard FVC prediction raster (PV / NPV / BE) with an
independent growth-form raster (for example mallee / shrub / grass hummock).
It does not train or change the FVC model; it stratifies model outputs for
ecological interpretation after inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


DEFAULT_FVC_LABELS = {
    0: "BE",
    1: "NPV",
    2: "PV",
}

DEFAULT_GROWTH_FORM_LABELS = {
    1: "mallee",
    2: "shrub",
    3: "grass_hummock",
}

DEFAULT_CLASS_SCORE_WEIGHTS = {
    0: -1.0,  # BE
    1: 0.5,   # NPV
    2: 1.0,   # PV
}

INDEX_REQUIRED_BANDS = {
    "NDVI": ("nir", "red"),
    "NDRE": ("nir", "red_edge"),
    "PSRI": ("red", "green", "red_edge"),
    "NDWI": ("nir", "swir_water"),
    "MSI": ("swir_msi", "nir"),
    "PRI": ("green_531", "green_570"),
    "CI_RE": ("nir", "red_edge"),
    "PWI": ("water_900", "water_970"),
}

DEFAULT_INDEX_NAMES = ["NDVI", "NDRE", "PSRI", "NDWI", "MSI", "PRI", "CI_RE", "PWI"]

DEFAULT_BAND_TARGETS_NM = {
    "green": 550.0,
    "green_531": 531.0,
    "green_570": 570.0,
    "red": 670.0,
    "red_edge": 705.0,
    "nir": 860.0,
    "swir_water": 1240.0,
    "swir_msi": 1600.0,
    "water_900": 900.0,
    "water_970": 970.0,
}


@dataclass(frozen=True)
class RasterData:
    array: np.ndarray
    profile: dict
    transform: object
    crs: object
    nodata: float | int | None


def _parse_label_map(raw: str | None, default: dict[int, str]) -> dict[int, str]:
    if raw is None or raw.strip() == "":
        return dict(default)

    labels: dict[int, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid label map entry '{item}'. Expected format like '1:mallee,2:shrub'."
            )
        value, label = item.split(":", 1)
        labels[int(value.strip())] = label.strip().replace(" ", "_")
    return labels


def _parse_score_weights(raw: str | None) -> dict[int, float]:
    if raw is None or raw.strip() == "":
        return dict(DEFAULT_CLASS_SCORE_WEIGHTS)

    weights: dict[int, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid score weight entry '{item}'. Expected format like '0:-1,1:0.5,2:1'."
            )
        value, weight = item.split(":", 1)
        weights[int(value.strip())] = float(weight.strip())
    return weights


def _parse_band_map(raw: str | None) -> dict[str, int]:
    if raw is None or raw.strip() == "":
        return {}

    band_map: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid band map entry '{item}'. Expected format like 'red:12,nir:45'."
            )
        name, band_number = item.split(":", 1)
        band_map[name.strip().lower()] = int(band_number.strip())
    return band_map


def _parse_target_wavelengths(raw: str | None) -> dict[str, float]:
    targets = dict(DEFAULT_BAND_TARGETS_NM)
    if raw is None or raw.strip() == "":
        return targets

    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid target wavelength entry '{item}'. Expected format like 'red:668,nir:842'."
            )
        role, wavelength_nm = item.split(":", 1)
        targets[role.strip().lower()] = float(wavelength_nm.strip())
    return targets


def _extract_braced_list(text: str, key: str) -> list[str]:
    match = re.search(rf"(?is)^\s*{re.escape(key)}\s*=\s*\{{(.*?)\}}", text, flags=re.MULTILINE)
    if not match:
        return []
    body = match.group(1).replace("\n", " ")
    return [part.strip() for part in body.split(",") if part.strip()]


def _parse_wavelength_tokens(tokens: list[object]) -> list[float]:
    wavelengths: list[float] = []
    for token in tokens:
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(token))
        if match:
            wavelengths.append(float(match.group(0)))
    return wavelengths


def _normalize_wavelength_units(wavelengths: list[float], units: str | None) -> np.ndarray:
    values = np.asarray(wavelengths, dtype=np.float32)
    units_norm = (units or "").strip().lower()
    if "microm" in units_norm or units_norm in {"um", "µm"}:
        values = values * 1000.0
    elif not units_norm and values.size and float(np.nanmedian(values)) < 100.0:
        values = values * 1000.0
    return values


def _hdr_path_for_raster(path: str | Path) -> Path | None:
    raster_path = Path(path)
    candidates = [raster_path.with_suffix(".hdr"), Path(str(raster_path) + ".hdr")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _wavelengths_from_header(path: str | Path) -> tuple[np.ndarray | None, str | None]:
    hdr_path = _hdr_path_for_raster(path)
    if hdr_path is None:
        return None, None
    text = hdr_path.read_text(encoding="utf-8", errors="ignore")
    tokens = _extract_braced_list(text, "wavelength")
    if not tokens:
        return None, None
    units_match = re.search(r"(?im)^\s*wavelength\s+units\s*=\s*([^\n\r]+)", text)
    units = units_match.group(1).strip() if units_match else None
    return _normalize_wavelength_units(_parse_wavelength_tokens(tokens), units), units


def _wavelengths_from_raster_metadata(src, path: str | Path) -> tuple[np.ndarray | None, str | None]:
    for namespace in ("ENVI", None):
        tags = src.tags(ns=namespace) if namespace else src.tags()
        wavelength_raw = tags.get("wavelength") or tags.get("WAVELENGTH")
        if wavelength_raw:
            tokens = _extract_braced_list(f"wavelength = {{{wavelength_raw}}}", "wavelength")
            if not tokens:
                tokens = [part.strip() for part in str(wavelength_raw).split(",")]
            units = tags.get("wavelength units") or tags.get("WAVELENGTH_UNITS")
            wavelengths = _normalize_wavelength_units(_parse_wavelength_tokens(tokens), units)
            if wavelengths.size:
                return wavelengths, units

    header_wavelengths, header_units = _wavelengths_from_header(path)
    if header_wavelengths is not None and header_wavelengths.size:
        return header_wavelengths, header_units

    description_values = _parse_wavelength_tokens([item for item in src.descriptions if item])
    if len(description_values) == src.count:
        return _normalize_wavelength_units(description_values, None), None

    return None, None


def _auto_band_map_from_wavelengths(
    reflectance_cube: str | Path,
    required_bands: list[str],
    target_wavelengths_nm: dict[str, float],
    max_distance_nm: float,
) -> tuple[dict[str, int], list[dict[str, object]]]:
    with rasterio.open(reflectance_cube) as src:
        wavelengths_nm, units = _wavelengths_from_raster_metadata(src, reflectance_cube)
        if wavelengths_nm is None or wavelengths_nm.size == 0:
            raise ValueError(
                f"Could not auto-detect wavelengths for {reflectance_cube}. "
                "Provide --index-bands explicitly, e.g. 'green:6,red:12,red_edge:20,nir:45,swir_water:100,swir_msi:120'."
            )
        if wavelengths_nm.size != src.count:
            raise ValueError(
                f"Wavelength metadata has {wavelengths_nm.size} entries but raster has {src.count} bands. "
                "Provide --index-bands explicitly."
            )

    band_map: dict[str, int] = {}
    records: list[dict[str, object]] = []
    for band_role in required_bands:
        if band_role not in target_wavelengths_nm:
            raise ValueError(f"No target wavelength configured for required band role '{band_role}'.")
        target_nm = float(target_wavelengths_nm[band_role])
        nearest_idx = int(np.argmin(np.abs(wavelengths_nm - target_nm)))
        selected_nm = float(wavelengths_nm[nearest_idx])
        distance_nm = abs(selected_nm - target_nm)
        within_tolerance = distance_nm <= max_distance_nm
        if within_tolerance:
            band_map[band_role] = nearest_idx + 1
        records.append(
            {
                "band_role": band_role,
                "target_nm": target_nm,
                "selected_band": nearest_idx + 1,
                "selected_nm": selected_nm,
                "distance_nm": distance_nm,
                "wavelength_units": units or "unknown",
                "within_tolerance": within_tolerance,
                "status": "selected" if within_tolerance else "nearest_band_outside_tolerance",
            }
        )
    return band_map, records


def _read_single_band(path: str | Path) -> RasterData:
    with rasterio.open(path) as src:
        array = src.read(1)
        return RasterData(
            array=array,
            profile=src.profile.copy(),
            transform=src.transform,
            crs=src.crs,
            nodata=src.nodata,
        )


def _same_grid(a: RasterData, b: RasterData) -> bool:
    return (
        a.array.shape == b.array.shape
        and a.crs == b.crs
        and np.allclose(tuple(a.transform), tuple(b.transform), rtol=0, atol=1e-9)
    )


def _align_growth_form_to_fvc(growth_form: RasterData, fvc_prediction: RasterData) -> np.ndarray:
    if _same_grid(growth_form, fvc_prediction):
        return growth_form.array

    destination = np.full(
        fvc_prediction.array.shape,
        growth_form.nodata if growth_form.nodata is not None else 0,
        dtype=growth_form.array.dtype,
    )
    reproject(
        source=growth_form.array,
        destination=destination,
        src_transform=growth_form.transform,
        src_crs=growth_form.crs,
        src_nodata=growth_form.nodata,
        dst_transform=fvc_prediction.transform,
        dst_crs=fvc_prediction.crs,
        dst_nodata=growth_form.nodata if growth_form.nodata is not None else 0,
        resampling=Resampling.nearest,
    )
    return destination


def _align_continuous_band_to_fvc(
    source_array: np.ndarray,
    source_transform,
    source_crs,
    source_nodata: float | int | None,
    fvc_prediction: RasterData,
) -> np.ndarray:
    destination = np.full(fvc_prediction.array.shape, np.nan, dtype=np.float32)
    reproject(
        source=source_array.astype(np.float32, copy=False),
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        src_nodata=source_nodata,
        dst_transform=fvc_prediction.transform,
        dst_crs=fvc_prediction.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return destination


def _valid_mask(array: np.ndarray, nodata: float | int | None) -> np.ndarray:
    if nodata is None:
        return np.ones(array.shape, dtype=bool)
    if np.issubdtype(array.dtype, np.floating) and np.isnan(nodata):
        return ~np.isnan(array)
    return array != nodata


def _condition_score(class_counts: dict[int, int], score_weights: dict[int, float]) -> float | None:
    total = sum(class_counts.values())
    if total <= 0:
        return None
    weighted = sum(class_counts.get(class_value, 0) * weight for class_value, weight in score_weights.items())
    return weighted / total


def _summarize_by_growth_form(
    fvc_array: np.ndarray,
    growth_array: np.ndarray,
    fvc_labels: dict[int, str],
    growth_form_labels: dict[int, str],
    score_weights: dict[int, float],
    fvc_nodata: float | int | None,
    growth_nodata: float | int | None,
) -> list[dict[str, object]]:
    valid = _valid_mask(fvc_array, fvc_nodata) & _valid_mask(growth_array, growth_nodata)
    rows: list[dict[str, object]] = []

    for growth_value, growth_label in sorted(growth_form_labels.items()):
        growth_mask = valid & (growth_array == growth_value)
        total_pixels = int(growth_mask.sum())
        if total_pixels == 0:
            rows.append(
                {
                    "growth_form_value": growth_value,
                    "growth_form": growth_label,
                    "total_pixels": 0,
                    "condition_score": None,
                }
            )
            continue

        class_counts: dict[int, int] = {}
        row: dict[str, object] = {
            "growth_form_value": growth_value,
            "growth_form": growth_label,
            "total_pixels": total_pixels,
        }
        for fvc_value, fvc_label in sorted(fvc_labels.items()):
            count = int((growth_mask & (fvc_array == fvc_value)).sum())
            fraction = count / total_pixels if total_pixels else 0.0
            class_counts[fvc_value] = count
            row[f"{fvc_label}_pixels"] = count
            row[f"{fvc_label}_fraction"] = fraction

        pv_value = next((value for value, label in fvc_labels.items() if label.upper() == "PV"), None)
        npv_value = next((value for value, label in fvc_labels.items() if label.upper() == "NPV"), None)
        be_value = next((value for value, label in fvc_labels.items() if label.upper() == "BE"), None)

        pv_count = class_counts.get(pv_value, 0) if pv_value is not None else 0
        npv_count = class_counts.get(npv_value, 0) if npv_value is not None else 0
        be_count = class_counts.get(be_value, 0) if be_value is not None else 0
        row["vegetation_fraction"] = (pv_count + npv_count) / total_pixels
        row["bare_fraction"] = be_count / total_pixels
        row["pv_npv_ratio"] = pv_count / npv_count if npv_count else None
        row["npv_dominance_proxy"] = npv_count / (pv_count + npv_count) if (pv_count + npv_count) else None
        row["condition_score"] = _condition_score(class_counts, score_weights)
        rows.append(row)

    return rows


def _write_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(rows: list[dict[str, object]], output_path: Path) -> None:
    with output_path.open("w") as f:
        json.dump(rows, f, indent=2)


def _write_raster(array: np.ndarray, profile: dict, output_path: Path, dtype: str, nodata: float | int | None) -> None:
    write_profile = dict(profile)
    write_profile.update(driver="GTiff", count=1, dtype=dtype, nodata=nodata)
    write_profile.pop("photometric", None)
    write_profile.pop("interleave", None)
    write_profile.pop("compress", None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **write_profile) as dst:
        dst.write(array.astype(dtype, copy=False), 1)


def _condition_by_growth_form_raster(
    growth_array: np.ndarray,
    rows: list[dict[str, object]],
    growth_nodata: float | int | None,
) -> np.ndarray:
    output = np.full(growth_array.shape, -9999.0, dtype=np.float32)
    valid_growth = _valid_mask(growth_array, growth_nodata)
    for row in rows:
        score = row.get("condition_score")
        if score is None:
            continue
        output[valid_growth & (growth_array == row["growth_form_value"])] = float(score)
    return output


def _pixel_condition_raster(
    fvc_array: np.ndarray,
    fvc_nodata: float | int | None,
    score_weights: dict[int, float],
) -> np.ndarray:
    output = np.full(fvc_array.shape, -9999.0, dtype=np.float32)
    valid = _valid_mask(fvc_array, fvc_nodata)
    for class_value, weight in score_weights.items():
        output[valid & (fvc_array == class_value)] = float(weight)
    return output


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(numerator.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-6)
    result[valid] = numerator[valid] / denominator[valid]
    return result


def _compute_index(name: str, bands: dict[str, np.ndarray]) -> np.ndarray:
    index_name = name.upper()
    if index_name == "NDVI":
        return _safe_divide(bands["nir"] - bands["red"], bands["nir"] + bands["red"])
    if index_name == "NDRE":
        return _safe_divide(bands["nir"] - bands["red_edge"], bands["nir"] + bands["red_edge"])
    if index_name == "PSRI":
        return _safe_divide(bands["red"] - bands["green"], bands["red_edge"])
    if index_name == "NDWI":
        return _safe_divide(bands["nir"] - bands["swir_water"], bands["nir"] + bands["swir_water"])
    if index_name == "MSI":
        return _safe_divide(bands["swir_msi"], bands["nir"])
    if index_name == "PRI":
        return _safe_divide(bands["green_531"] - bands["green_570"], bands["green_531"] + bands["green_570"])
    if index_name == "CI_RE":
        return _safe_divide(bands["nir"], bands["red_edge"]) - 1.0
    if index_name == "PWI":
        return _safe_divide(bands["water_900"], bands["water_970"])
    raise ValueError(f"Unsupported spectral index '{name}'. Supported: {sorted(INDEX_REQUIRED_BANDS)}")


def _load_aligned_reflectance_bands(
    reflectance_cube: str | Path,
    band_map: dict[str, int],
    fvc_prediction: RasterData,
) -> dict[str, np.ndarray]:
    aligned_bands: dict[str, np.ndarray] = {}
    with rasterio.open(reflectance_cube) as src:
        for band_name, band_number in sorted(band_map.items()):
            if band_number < 1 or band_number > src.count:
                raise ValueError(
                    f"Band '{band_name}' uses raster band {band_number}, but {reflectance_cube} has {src.count} bands."
                )
            band = src.read(band_number)
            if (
                band.shape == fvc_prediction.array.shape
                and src.crs == fvc_prediction.crs
                and np.allclose(tuple(src.transform), tuple(fvc_prediction.transform), rtol=0, atol=1e-9)
            ):
                aligned_bands[band_name] = band.astype(np.float32, copy=False)
            else:
                aligned_bands[band_name] = _align_continuous_band_to_fvc(
                    band,
                    src.transform,
                    src.crs,
                    src.nodata,
                    fvc_prediction,
                )
    return aligned_bands


def _compute_spectral_indices(
    reflectance_cube: str | Path,
    band_map: dict[str, int],
    index_names: list[str],
    fvc_prediction: RasterData,
) -> dict[str, np.ndarray]:
    required_bands = sorted(
        {
            band_name
            for index_name in index_names
            for band_name in INDEX_REQUIRED_BANDS[index_name.upper()]
        }
    )
    missing_bands = [band_name for band_name in required_bands if band_name not in band_map]
    if missing_bands:
        raise ValueError(
            "Missing band mappings for spectral indices: "
            f"{missing_bands}. Provide --index-bands like 'red:10,green:6,red_edge:20,nir:40,swir:120'."
        )

    aligned_bands = _load_aligned_reflectance_bands(
        reflectance_cube,
        {band_name: band_map[band_name] for band_name in required_bands},
        fvc_prediction,
    )
    return {index_name.upper(): _compute_index(index_name, aligned_bands) for index_name in index_names}


def _parse_index_names(raw: str | None) -> list[str]:
    if raw is None or raw.strip() == "":
        return list(DEFAULT_INDEX_NAMES)
    index_names = [item.strip().upper() for item in raw.split(",") if item.strip()]
    unsupported = [name for name in index_names if name not in INDEX_REQUIRED_BANDS]
    if unsupported:
        raise ValueError(f"Unsupported spectral indices: {unsupported}. Supported: {sorted(INDEX_REQUIRED_BANDS)}")
    return index_names


def _index_stats(values: np.ndarray) -> dict[str, object]:
    valid_values = values[np.isfinite(values)]
    if valid_values.size == 0:
        return {
            "valid_pixels": 0,
            "mean": None,
            "std": None,
            "p10": None,
            "p50": None,
            "p90": None,
        }
    return {
        "valid_pixels": int(valid_values.size),
        "mean": float(np.mean(valid_values)),
        "std": float(np.std(valid_values)),
        "p10": float(np.percentile(valid_values, 10)),
        "p50": float(np.percentile(valid_values, 50)),
        "p90": float(np.percentile(valid_values, 90)),
    }


def _summarize_indices_by_growth_form(
    spectral_indices: dict[str, np.ndarray],
    growth_array: np.ndarray,
    growth_form_labels: dict[int, str],
    growth_nodata: float | int | None,
) -> list[dict[str, object]]:
    valid_growth = _valid_mask(growth_array, growth_nodata)
    rows: list[dict[str, object]] = []
    for growth_value, growth_label in sorted(growth_form_labels.items()):
        growth_mask = valid_growth & (growth_array == growth_value)
        for index_name, index_array in sorted(spectral_indices.items()):
            stats = _index_stats(index_array[growth_mask])
            rows.append(
                {
                    "growth_form_value": growth_value,
                    "growth_form": growth_label,
                    "index": index_name,
                    **stats,
                }
            )
    return rows


def _summarize_indices_by_growth_form_and_fvc(
    spectral_indices: dict[str, np.ndarray],
    fvc_array: np.ndarray,
    growth_array: np.ndarray,
    fvc_labels: dict[int, str],
    growth_form_labels: dict[int, str],
    fvc_nodata: float | int | None,
    growth_nodata: float | int | None,
) -> list[dict[str, object]]:
    valid = _valid_mask(fvc_array, fvc_nodata) & _valid_mask(growth_array, growth_nodata)
    rows: list[dict[str, object]] = []
    for growth_value, growth_label in sorted(growth_form_labels.items()):
        for fvc_value, fvc_label in sorted(fvc_labels.items()):
            mask = valid & (growth_array == growth_value) & (fvc_array == fvc_value)
            for index_name, index_array in sorted(spectral_indices.items()):
                stats = _index_stats(index_array[mask])
                rows.append(
                    {
                        "growth_form_value": growth_value,
                        "growth_form": growth_label,
                        "fvc_value": fvc_value,
                        "fvc_class": fvc_label,
                        "index": index_name,
                        **stats,
                    }
                )
    return rows


def run_analysis(args: argparse.Namespace) -> None:
    fvc_prediction = _read_single_band(args.fvc_prediction)
    growth_form = _read_single_band(args.growth_form)
    growth_aligned = _align_growth_form_to_fvc(growth_form, fvc_prediction)

    fvc_labels = _parse_label_map(args.fvc_labels, DEFAULT_FVC_LABELS)
    growth_form_labels = _parse_label_map(args.growth_form_labels, DEFAULT_GROWTH_FORM_LABELS)
    score_weights = _parse_score_weights(args.score_weights)

    rows = _summarize_by_growth_form(
        fvc_array=fvc_prediction.array,
        growth_array=growth_aligned,
        fvc_labels=fvc_labels,
        growth_form_labels=growth_form_labels,
        score_weights=score_weights,
        fvc_nodata=fvc_prediction.nodata,
        growth_nodata=growth_form.nodata,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_summary_csv(rows, output_dir / "growth_form_fvc_summary.csv")
    _write_json(rows, output_dir / "growth_form_fvc_summary.json")

    _write_raster(
        growth_aligned,
        fvc_prediction.profile,
        output_dir / "growth_form_aligned_to_fvc.tif",
        dtype=str(growth_aligned.dtype),
        nodata=growth_form.nodata,
    )
    _write_raster(
        _condition_by_growth_form_raster(growth_aligned, rows, growth_form.nodata),
        fvc_prediction.profile,
        output_dir / "condition_proxy_by_growth_form.tif",
        dtype="float32",
        nodata=-9999.0,
    )
    _write_raster(
        _pixel_condition_raster(fvc_prediction.array, fvc_prediction.nodata, score_weights),
        fvc_prediction.profile,
        output_dir / "condition_proxy_by_fvc_pixel.tif",
        dtype="float32",
        nodata=-9999.0,
    )

    if args.reflectance_cube:
        index_names = _parse_index_names(args.indices)
        required_bands = sorted(
            {
                band_name
                for index_name in index_names
                for band_name in INDEX_REQUIRED_BANDS[index_name.upper()]
            }
        )
        band_map = _parse_band_map(args.index_bands)
        band_selection_records = []
        if band_map:
            band_selection_records = [
                {
                    "band_role": role,
                    "target_nm": None,
                    "selected_band": band_number,
                    "selected_nm": None,
                    "distance_nm": None,
                    "wavelength_units": "manual",
                }
                for role, band_number in sorted(band_map.items())
            ]
        else:
            band_map, band_selection_records = _auto_band_map_from_wavelengths(
                reflectance_cube=args.reflectance_cube,
                required_bands=required_bands,
                target_wavelengths_nm=_parse_target_wavelengths(args.index_target_wavelengths),
                max_distance_nm=float(args.max_index_band_distance_nm),
            )
            available_index_names = [
                index_name
                for index_name in index_names
                if all(band_name in band_map for band_name in INDEX_REQUIRED_BANDS[index_name.upper()])
            ]
            skipped_index_names = [index_name for index_name in index_names if index_name not in available_index_names]
            for index_name in skipped_index_names:
                band_selection_records.append(
                    {
                        "band_role": None,
                        "target_nm": None,
                        "selected_band": None,
                        "selected_nm": None,
                        "distance_nm": None,
                        "wavelength_units": "auto",
                        "within_tolerance": False,
                        "status": f"skipped_index_{index_name}_missing_required_bands",
                    }
                )
            index_names = available_index_names
            if not index_names:
                raise ValueError(
                    "No spectral indices could be computed from available wavelength metadata. "
                    "Increase --max-index-band-distance-nm, limit --indices, or provide --index-bands explicitly."
                )

        spectral_indices = _compute_spectral_indices(
            reflectance_cube=args.reflectance_cube,
            band_map=band_map,
            index_names=index_names,
            fvc_prediction=fvc_prediction,
        )

        index_dir = output_dir / "spectral_indices"
        index_dir.mkdir(parents=True, exist_ok=True)
        for index_name, index_array in sorted(spectral_indices.items()):
            _write_raster(
                index_array,
                fvc_prediction.profile,
                index_dir / f"{index_name.lower()}.tif",
                dtype="float32",
                nodata=np.nan,
            )

        index_growth_rows = _summarize_indices_by_growth_form(
            spectral_indices=spectral_indices,
            growth_array=growth_aligned,
            growth_form_labels=growth_form_labels,
            growth_nodata=growth_form.nodata,
        )
        index_growth_fvc_rows = _summarize_indices_by_growth_form_and_fvc(
            spectral_indices=spectral_indices,
            fvc_array=fvc_prediction.array,
            growth_array=growth_aligned,
            fvc_labels=fvc_labels,
            growth_form_labels=growth_form_labels,
            fvc_nodata=fvc_prediction.nodata,
            growth_nodata=growth_form.nodata,
        )
        _write_summary_csv(index_growth_rows, output_dir / "growth_form_spectral_indices_summary.csv")
        _write_json(index_growth_rows, output_dir / "growth_form_spectral_indices_summary.json")
        _write_summary_csv(index_growth_fvc_rows, output_dir / "growth_form_fvc_spectral_indices_summary.csv")
        _write_json(index_growth_fvc_rows, output_dir / "growth_form_fvc_spectral_indices_summary.json")
        _write_summary_csv(band_selection_records, output_dir / "spectral_index_band_selection.csv")
        _write_json(band_selection_records, output_dir / "spectral_index_band_selection.json")

    print(f"Growth-form condition analysis complete: {output_dir}")
    print(f"Summary table: {output_dir / 'growth_form_fvc_summary.csv'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Overlay FVC predictions with a growth-form raster for post-inference condition analysis."
    )
    parser.add_argument("--fvc-prediction", required=True, help="Path to stitched_prediction.tif from FVC inference.")
    parser.add_argument("--growth-form", required=True, help="Path to categorical growth-form raster.")
    parser.add_argument("--output-dir", required=True, help="Directory for summary tables and output rasters.")
    parser.add_argument(
        "--fvc-labels",
        default=None,
        help="Comma-separated class labels, e.g. '0:BE,1:NPV,2:PV'. Defaults to BE/NPV/PV.",
    )
    parser.add_argument(
        "--growth-form-labels",
        default=None,
        help="Comma-separated growth-form labels, e.g. '1:mallee,2:shrub,3:grass_hummock'.",
    )
    parser.add_argument(
        "--score-weights",
        default=None,
        help="Comma-separated FVC class weights for condition proxy, e.g. '0:-1,1:0.5,2:1'.",
    )
    parser.add_argument(
        "--reflectance-cube",
        default=None,
        help="Optional original reflectance raster/cube used to compute trait-relevant spectral indices.",
    )
    parser.add_argument(
        "--index-bands",
        default=None,
        help=(
            "Optional comma-separated 1-based raster band numbers. If omitted, bands are auto-selected "
            "from wavelength metadata. Example: 'green:6,red:12,red_edge:20,nir:45,swir_water:100,swir_msi:120'."
        ),
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="Optional comma-separated indices to compute. Defaults to NDVI,NDRE,PSRI,NDWI,MSI,PRI,CI_RE,PWI.",
    )
    parser.add_argument(
        "--index-target-wavelengths",
        default=None,
        help=(
            "Optional target wavelengths in nm for automatic band selection, "
            "e.g. 'red:668,red_edge:705,nir:842,swir_water:1240,swir_msi:1600'."
        ),
    )
    parser.add_argument(
        "--max-index-band-distance-nm",
        type=float,
        default=35.0,
        help="Maximum allowed distance between an index target wavelength and nearest available band.",
    )
    return parser


def main() -> None:
    run_analysis(build_parser().parse_args())


if __name__ == "__main__":
    main()