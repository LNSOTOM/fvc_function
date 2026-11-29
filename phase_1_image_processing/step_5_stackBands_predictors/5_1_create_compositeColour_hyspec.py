## PHASE 1_Image Processing
#STEP 5
# Step 5_1: Stack Bands to Create Composite Colour (3b from float to 8bit)
# improve previous code with fill nan values
import rasterio
import numpy as np
import os


# Define your input and output folders
## Original multispectral (10 bands)
# input_folder = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/predictors/tiles_3072/raw/tiles_multispectral'
# output_folder = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/predictors/tiles_3072/raw/composite_colour_raster_3b'

## Hyperspectral FX10 tiles
# input_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX10'
# output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX10_composite_colour_3b'

## Hyperspectral FX17 tiles
input_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX17'
output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX17_composite_colour_3b'

# Define the nodata values for input and output
nodata_value_input = -32767.0
nodata_value_uint8 = 0

# Ensure the output directory exists
os.makedirs(output_folder, exist_ok=True)

# Function to normalize and convert a band using the 99th percentile
def normalize_convert_band(band, nodata_value_float32):
    # Create a copy to avoid modifying original
    band = band.astype(np.float64)
    
    # Replace nodata values with NaN for processing
    band[band == nodata_value_float32] = np.nan
    
    # Calculate the 1st and 99th percentiles while ignoring NaN values
    p1, p99 = np.nanpercentile(band, [1, 99])
    
    # Handle case where p1 == p99 to avoid division by zero
    if p1 == p99:
        band_scaled = np.full(band.shape, fill_value=128, dtype=np.float64)  # Mid-point of 0-255
    else:
        # Normalize the band to the 0-255 range based on the 1st and 99th percentiles
        band_scaled = np.clip((band - p1) / (p99 - p1) * 254, 0, 254) + 1

    # Replace all NaN values with nodata_value_uint8 BEFORE converting to uint8
    band_scaled = np.where(np.isnan(band_scaled), nodata_value_uint8, band_scaled)
    
    # Fill any remaining NaN values (safety check)
    band_scaled = np.nan_to_num(band_scaled, nan=nodata_value_uint8)

    return band_scaled.astype(np.uint8)


# Process each file in the input directory
for filename in os.listdir(input_folder):
    if not filename.endswith('.tif'):
        continue  # Skip non-TIF files

    input_path = os.path.join(input_folder, filename)
    output_filename = f"composite_percentile_{filename}"
    output_path = os.path.join(output_folder, output_filename)

    try:
        with rasterio.open(input_path) as src:
            # Auto-detect NoData value from source, or use defaults
            if src.nodata is not None:
                nodata_input = src.nodata
            else:
                # Default: -32767 for multispectral, -1 for hyperspectral
                nodata_input = -1 if src.count > 100 else nodata_value_input
                src.nodata = nodata_input

            # Original multispectral: bands [2, 6, 10] for 10-band data
            if src.count >= 10 and src.count < 100:
                normalized_band2 = normalize_convert_band(src.read(2), nodata_input)
                normalized_band6 = normalize_convert_band(src.read(6), nodata_input)
                normalized_band10 = normalize_convert_band(src.read(10), nodata_input)
                bands_uint8 = [normalized_band10, normalized_band6, normalized_band2]
                band_info = "RGB_bands_10-6-2"
                red_band, green_band, blue_band = 10, 6, 2
            
            # Hyperspectral: different band combinations for FX10 vs FX17
            elif src.count >= 111:  # FX17 has 112 bands, FX10 has 462 bands
                # Detect if FX17 or FX10 based on folder path
                is_fx17 = 'FX17' in input_folder
                
                normalized_band51 = normalize_convert_band(src.read(51), nodata_input)  # Blue (both)
                normalized_band81 = normalize_convert_band(src.read(81), nodata_input)  # Green (both)
                
                if is_fx17:
                    # FX17: Red=111, Green=81, Blue=51 (112 bands total)
                    normalized_red = normalize_convert_band(src.read(111), nodata_input)  # Red
                    bands_uint8 = [normalized_red, normalized_band81, normalized_band51]
                    band_info = "RGB_bands_111-81-51"
                    red_band, green_band, blue_band = 111, 81, 51
                else:
                    # FX10: Red=151, Green=81, Blue=51 (462 bands total)
                    if src.count >= 151:
                        normalized_red = normalize_convert_band(src.read(151), nodata_input)  # Red
                        bands_uint8 = [normalized_red, normalized_band81, normalized_band51]
                        band_info = "RGB_bands_151-81-51"
                        red_band, green_band, blue_band = 151, 81, 51
                    else:
                        print(f"Skipping {filename}: FX10 requires 151 bands (has {src.count}).")
                        continue
            
            else:
                print(f"Skipping {filename}: Insufficient bands (has {src.count}).")
                continue

            # Update the metadata for output
            out_meta = src.meta.copy()
            out_meta.update({
                'dtype': 'uint8',
                'count': 3,
                'nodata': nodata_value_uint8
            })

            # Write the processed bands to a new raster
            with rasterio.open(output_path, 'w', **out_meta) as dest:
                for i, band in enumerate(bands_uint8, start=1):
                    dest.write(band, i)
                
                # Extract band descriptions and wavelength info from source
                band_nums = [red_band, green_band, blue_band]
                band_descriptions = []
                wavelengths = []
                
                for band_num in band_nums:
                    # Get the original band description from source
                    desc = src.descriptions[band_num - 1] if src.descriptions and len(src.descriptions) >= band_num else f'Band {band_num}'
                    band_descriptions.append(desc)
                    
                    # Try to get wavelength from band-specific tags
                    wl_tag = src.tags(band_num).get('wavelength', None)
                    wavelengths.append(wl_tag if wl_tag else 'N/A')
                
                # Set band descriptions using original naming convention
                dest.set_band_description(1, band_descriptions[0])  # Red
                dest.set_band_description(2, band_descriptions[1])  # Green
                dest.set_band_description(3, band_descriptions[2])  # Blue
                
                # Add custom tags with detailed band mapping info
                dest.update_tags(
                    BAND_MAPPING=band_info,
                    RED_BAND=str(red_band),
                    GREEN_BAND=str(green_band),
                    BLUE_BAND=str(blue_band),
                    RED_WAVELENGTH=str(wavelengths[0]),
                    GREEN_WAVELENGTH=str(wavelengths[1]),
                    BLUE_WAVELENGTH=str(wavelengths[2]),
                    RED_NAME=band_descriptions[0],
                    GREEN_NAME=band_descriptions[1],
                    BLUE_NAME=band_descriptions[2]
                )

            wavelength_info = f"R:{wavelengths[0]}/G:{wavelengths[1]}/B:{wavelengths[2]} nm"
            print(f"Processed and saved: {output_filename} ({band_info}, {wavelength_info})")

    except Exception as e:
        print(f"Error processing {filename}: {e}")

print("Completed processing all eligible files.")