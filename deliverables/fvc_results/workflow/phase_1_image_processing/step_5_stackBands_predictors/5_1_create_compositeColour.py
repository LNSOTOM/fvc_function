
#%%
## PHASE 1_Image Processing
# STEP 5
# Step 5_1: Stack bands to create 8-bit composite colour rasters.
import os
from pathlib import Path

import numpy as np
import rasterio


DEFAULT_INPUT_FOLDER = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/"
    "predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_608grid"
)
SUPPORTED_INPUT_SUFFIXES = {".tif", ".tiff", ".dat"}

input_folder = os.environ.get("INPUT_FOLDER", DEFAULT_INPUT_FOLDER)
output_folder = os.environ.get(
    "OUTPUT_FOLDER",
    os.path.join(
        os.path.dirname(input_folder),
        f"{os.path.basename(input_folder)}_composite_colour_3b_tif",
    ),
)

nodata_value_input = -32767.0
nodata_value_uint8 = 0


def normalize_convert_band(band, nodata_value_float32):
    band = band.astype(np.float64, copy=True)
    invalid_mask = np.isnan(band)

    if nodata_value_float32 is not None:
        invalid_mask |= band == nodata_value_float32

    band[invalid_mask] = np.nan

    if not np.isfinite(band).any():
        return np.zeros(band.shape, dtype=np.uint8)

    p1, p99 = np.nanpercentile(band, [1, 99])

    if not np.isfinite(p1) or not np.isfinite(p99):
        return np.zeros(band.shape, dtype=np.uint8)

    if p1 == p99:
        band_scaled = np.full(band.shape, fill_value=128, dtype=np.float64)
    else:
        band_scaled = np.clip((band - p1) / (p99 - p1) * 254, 0, 254) + 1

    band_scaled = np.where(np.isnan(band_scaled), nodata_value_uint8, band_scaled)
    band_scaled = np.nan_to_num(band_scaled, nan=nodata_value_uint8)
    return band_scaled.astype(np.uint8)


def iter_input_rasters(folder_path):
    for entry in sorted(Path(folder_path).iterdir()):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_INPUT_SUFFIXES:
            yield entry


def infer_nodata_value(src):
    if src.nodata is not None:
        return src.nodata
    return -1 if src.count > 100 else nodata_value_input


def select_rgb_bands(src, source_path):
    if 10 <= src.count < 100:
        return (10, 6, 2), "RGB_bands_10-6-2"

    if src.count >= 111:
        is_fx17 = "FX17" in str(source_path.parent) or src.count <= 112
        if is_fx17:
            return (111, 81, 51), "RGB_bands_111-81-51"

        if src.count >= 151:
            return (151, 81, 51), "RGB_bands_151-81-51"

        raise ValueError(f"FX10 requires at least 151 bands (has {src.count}).")

    raise ValueError(f"Insufficient bands (has {src.count}).")


def get_band_description(src, band_num):
    if src.descriptions and len(src.descriptions) >= band_num:
        description = src.descriptions[band_num - 1]
        if description:
            return description

    return src.tags().get(f"Band_{band_num}", f"Band {band_num}")


def get_band_wavelength(src, band_num):
    return src.tags(band_num).get("wavelength", "N/A")


def build_output_path(input_path):
    return Path(output_folder) / f"composite_percentile_{input_path.stem}.tif"


def process_raster(input_path):
    output_path = build_output_path(input_path)

    with rasterio.open(input_path) as src:
        nodata_input = infer_nodata_value(src)
        band_numbers, band_info = select_rgb_bands(src, input_path)
        red_band, green_band, blue_band = band_numbers
        bands_uint8 = [normalize_convert_band(src.read(band_num), nodata_input) for band_num in band_numbers]

        out_meta = src.profile.copy()
        out_meta.update(
            driver="GTiff",
            dtype="uint8",
            count=3,
            nodata=nodata_value_uint8,
            compress="lzw",
        )
        out_meta.pop("interleave", None)

        with rasterio.open(output_path, "w", **out_meta) as dest:
            for index, band in enumerate(bands_uint8, start=1):
                dest.write(band, index)

            band_descriptions = [get_band_description(src, band_num) for band_num in band_numbers]
            wavelengths = [get_band_wavelength(src, band_num) for band_num in band_numbers]

            dest.set_band_description(1, band_descriptions[0])
            dest.set_band_description(2, band_descriptions[1])
            dest.set_band_description(3, band_descriptions[2])
            dest.update_tags(
                BAND_MAPPING=band_info,
                INPUT_DRIVER=src.driver,
                RED_BAND=str(red_band),
                GREEN_BAND=str(green_band),
                BLUE_BAND=str(blue_band),
                RED_WAVELENGTH=str(wavelengths[0]),
                GREEN_WAVELENGTH=str(wavelengths[1]),
                BLUE_WAVELENGTH=str(wavelengths[2]),
                RED_NAME=band_descriptions[0],
                GREEN_NAME=band_descriptions[1],
                BLUE_NAME=band_descriptions[2],
            )

    wavelength_info = f"R:{wavelengths[0]}/G:{wavelengths[1]}/B:{wavelengths[2]} nm"
    print(f"Processed and saved: {output_path.name} ({band_info}, {wavelength_info})")


def main():
    input_path = Path(input_folder)
    if not input_path.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    os.makedirs(output_folder, exist_ok=True)
    raster_paths = list(iter_input_rasters(input_path))

    if not raster_paths:
        raise RuntimeError(f"No supported raster files found in: {input_folder}")

    for raster_path in raster_paths:
        try:
            process_raster(raster_path)
        except Exception as exc:
            print(f"Error processing {raster_path.name}: {exc}")

    print("Completed processing all eligible files.")


if __name__ == "__main__":
    main()
# %%
