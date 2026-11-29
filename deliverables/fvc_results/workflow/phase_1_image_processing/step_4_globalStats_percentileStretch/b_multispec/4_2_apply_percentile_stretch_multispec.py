## PHASE 1_Image Processing
# STEP 4
# Step 4_2: Apply percentile stretch to MULTISPECTRAL
import json
import os
import time

import numpy as np
import rasterio


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


# Defaults (overridable via environment variables)
DEFAULT_STATS_JSON_PATH = (
    "/home/laura/Documents/code/fvc_function/phase_1_image_processing/step_4_globalStats_percentileStretch/c_stats_outputs_json/site1_DD0001_statistics_multispectral_5cm.json"
)
DEFAULT_INPUT_FOLDER = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/"
    "predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
)
DEFAULT_OUTPUT_FOLDER = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/"
    "predictors/tiles_3070/multispec/res_05/raw/global_stats/tiles_multispectral"
)
DEFAULT_OUTPUT_FORMAT = "GTiff"  # auto | GTiff | ENVI


def apply_percentile_stretch_to_band(band_data, stats, nodata_value=None):
    band_float = band_data.astype(np.float32, copy=True)

    invalid = ~np.isfinite(band_float)
    if nodata_value is not None:
        invalid |= band_float == nodata_value

    valid = band_float[~invalid]
    if valid.size == 0:
        return band_data.copy()

    lower_percentile_value = stats["mean"] - 2 * stats["std"]
    upper_percentile_value = stats["mean"] + 2 * stats["std"]
    lower_percentile_value = max(lower_percentile_value, stats["min"])
    upper_percentile_value = min(upper_percentile_value, stats["max"])

    actual_lower_percentile = float(np.percentile(valid, 1))
    actual_upper_percentile = float(np.percentile(valid, 99))

    if actual_upper_percentile <= actual_lower_percentile:
        return band_data.copy()

    # Auto-align stats scale (e.g., stats in 0-1 reflectance vs int16 ENVI values).
    if actual_upper_percentile > 10 and upper_percentile_value <= 2:
        scale_factor = actual_upper_percentile / max(upper_percentile_value, 1e-6)
        lower_percentile_value *= scale_factor
        upper_percentile_value *= scale_factor

    stretched = band_float.copy()
    stretched_valid = np.interp(
        valid,
        [actual_lower_percentile, actual_upper_percentile],
        [lower_percentile_value, upper_percentile_value],
    )
    stretched[~invalid] = stretched_valid

    if np.issubdtype(band_data.dtype, np.integer):
        info = np.iinfo(band_data.dtype)
        stretched = np.clip(stretched, info.min, info.max)
        stretched = np.rint(stretched)

    if nodata_value is not None:
        stretched[invalid] = nodata_value

    return stretched.astype(band_data.dtype)


def resolve_output_format(requested_format: str, src_driver: str) -> str:
    value = (requested_format or "auto").strip().lower()
    if value == "auto":
        return "ENVI" if str(src_driver).upper() == "ENVI" else "GTiff"
    if value in {"gtiff", "tif", "tiff"}:
        return "GTiff"
    if value in {"envi", "dat"}:
        return "ENVI"
    raise ValueError(
        f"Unsupported OUTPUT_FORMAT={requested_format}. Use auto, GTiff or ENVI."
    )


def build_output_filename(input_filename: str, output_driver: str) -> str:
    stem, _ = os.path.splitext(input_filename)
    ext = ".dat" if output_driver == "ENVI" else ".tif"
    return f"globStat_percentile_{stem}{ext}"


def run_percentile_stretch(
    stats_json_path: str,
    input_folder: str,
    output_folder: str,
    requested_output_format: str,
) -> None:
    with open(stats_json_path, "r", encoding="utf-8") as infile:
        data = json.load(infile)
    reference_image_stats = data["band_statistics"]

    os.makedirs(output_folder, exist_ok=True)
    supported_extensions = (".tif", ".tiff", ".dat")
    input_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_extensions)]
    input_files.sort()

    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Requested output format: {requested_output_format}")
    print(f"Found {len(input_files)} raster files")
    if not input_files:
        raise FileNotFoundError(
            "No input rasters found. Expected extensions: .tif, .tiff, .dat"
        )

    for filename in input_files:
        input_path = os.path.join(input_folder, filename)

        with rasterio.open(input_path) as src:
            output_driver = resolve_output_format(requested_output_format, src.driver)
            meta = src.meta.copy()
            meta["driver"] = output_driver
            if output_driver == "GTiff":
                meta.setdefault("compress", "lzw")
            else:
                meta.pop("compress", None)

            output_filename = build_output_filename(filename, output_driver)
            output_path = os.path.join(output_folder, output_filename)
            with rasterio.open(output_path, "w", **meta) as dest:
                for band_index in range(1, src.count + 1):
                    band_data = src.read(band_index)
                    band_stats = reference_image_stats[band_index - 1]
                    stretched_band = apply_percentile_stretch_to_band(
                        band_data,
                        band_stats,
                        nodata_value=src.nodata,
                    )
                    dest.write(stretched_band, band_index)

        print(f"Processed: {filename} -> {output_filename} [{output_driver}]")


def run_dask_stats_demo(image_path: str) -> None:
    """Optional demo block. Disabled by default to avoid large graph warnings."""
    import dask.array as da

    start = time.perf_counter()
    with rasterio.open(image_path) as src:
        stats = []
        for band_num in range(1, src.count + 1):
            band = src.read(band_num)
            dask_band = da.from_array(band, chunks=(1024, 1024))
            min_v, max_v, mean_v, std_v = da.compute(
                da.nanmin(dask_band),
                da.nanmax(dask_band),
                da.nanmean(dask_band),
                da.nanstd(dask_band),
            )
            stats.append({"min": float(min_v), "max": float(max_v), "mean": float(mean_v), "std": float(std_v)})

    overall = {
        "overall_mean": float(np.mean([stat["mean"] for stat in stats])),
        "overall_std": float(np.mean([stat["std"] for stat in stats])),
        "overall_min": float(min(stat["min"] for stat in stats)),
        "overall_max": float(max(stat["max"] for stat in stats)),
    }
    print(
        f"Dask demo overall: Mean={overall['overall_mean']:.2f}, Std={overall['overall_std']:.2f}, "
        f"Min={overall['overall_min']:.2f}, Max={overall['overall_max']:.2f}"
    )
    print(f"Dask demo elapsed: {time.perf_counter() - start:.3f} seconds")


def main() -> None:
    stats_json_path = os.getenv("STATS_JSON_PATH", DEFAULT_STATS_JSON_PATH)
    input_folder = os.getenv("INPUT_FOLDER", DEFAULT_INPUT_FOLDER)
    output_folder = os.getenv("OUTPUT_FOLDER", DEFAULT_OUTPUT_FOLDER)
    output_format = os.getenv("OUTPUT_FORMAT", DEFAULT_OUTPUT_FORMAT)

    run_percentile_stretch(stats_json_path, input_folder, output_folder, output_format)

    # Disabled by default. Enable only when you explicitly want the demo:
    # RUN_DASK_DEMO=1 python .../4_2_apply_percentile_stretch_multispec.py
    if _env_bool("RUN_DASK_DEMO", False):
        image_path = os.getenv(
            "DASK_IMAGE_PATH",
            "/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/"
            "micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif",
        )
        run_dask_stats_demo(image_path)


if __name__ == "__main__":
    main()
