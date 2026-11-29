#%%
## all files (medium site)

"""
Batch downsamples and remaps structure classification rasters.

This script correctly downsamples 3072x3072 (1cm) rasters to
614x614 (5cm) rasters, which is the correct resolution for the
nnU-Net pipeline configured with voxel_size=0.05.
"""
import os
import subprocess
from osgeo import gdal
import rasterio
import re 
from pathlib import Path 


def find_reference_raster(reference_dir, tile_id):
    """Find matching reference tile by common naming conventions."""
    reference_dir = Path(reference_dir)
    candidates = [
        reference_dir / f"tiles_multispectral_{tile_id}.tif",
        reference_dir / f"tiles_hyperspectral_{tile_id}.tif",
        reference_dir / f"mask_tiles_multispectral_{tile_id}.tif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None

def gdal_downsample_structure(
    input_raster,
    output_raster,
    target_resolution,
    crs,
    grid_feature=None,
    nodata=None,
    remap_values=None,
    reference_raster=None,
):
    """
    Downsample a SINGLE structure classification raster using GDAL.
    Uses -tr to set a new target resolution.
    """
    output_dir = os.path.dirname(output_raster)
    os.makedirs(output_dir, exist_ok=True)

    if grid_feature is not None:
        geom = grid_feature.GetGeometryRef()
        minX, maxX, minY, maxY = geom.GetEnvelope()
        projWin = [minX, maxY, maxX, minY]
        clipped_raster = os.path.join(output_dir, "clipped_temp.tif")
        gdal.Translate(
            clipped_raster,
            input_raster,
            options=gdal.TranslateOptions(format="GTiff", outputType=gdal.GDT_Byte, projWin=projWin),
        )
        input_for_warp = clipped_raster
    else:
        input_for_warp = input_raster

    ds = gdal.Open(input_for_warp)
    if ds is None:
        raise FileNotFoundError(f"❌ Could not open {input_for_warp}")

    # Read nodata value and data type from source
    band = ds.GetRasterBand(1)
    nodata_val = band.GetNoDataValue()
    data_type = band.DataType
    
    # Determine output data type and nodata handling
    if nodata_val is None:
        # Source uses NaN for nodata - keep as Float32 to preserve NaN
        output_type = "Float32"
        use_nodata_flag = False  # Don't specify nodata, let NaN be NaN
        print(f"  📌 Source has NaN values, keeping Float32 format to preserve NaN as NoData")
    else:
        # Source has explicit nodata value
        if nodata is None:
            nodata = int(nodata_val)
        output_type = "Byte"
        use_nodata_flag = True
        print(f"  📌 Using NoData value from source: {nodata}")

    gt = ds.GetGeoTransform()
    orig_left, orig_top = gt[0], gt[3]
    orig_right = orig_left + ds.RasterXSize * gt[1]
    orig_bottom = orig_top + ds.RasterYSize * gt[5]
    ds = None # Close

    # Optional per-tile reference grid (e.g., FX10 predictor tile) for tighter alignment
    ref_left = ref_bottom = ref_right = ref_top = None
    out_width = out_height = None
    if reference_raster and os.path.exists(reference_raster):
        ref_ds = gdal.Open(reference_raster)
        if ref_ds is None:
            raise FileNotFoundError(f"❌ Could not open reference raster: {reference_raster}")
        ref_gt = ref_ds.GetGeoTransform()
        ref_left, ref_top = ref_gt[0], ref_gt[3]
        ref_right = ref_left + ref_ds.RasterXSize * ref_gt[1]
        ref_bottom = ref_top + ref_ds.RasterYSize * ref_gt[5]
        out_width = ref_ds.RasterXSize
        out_height = ref_ds.RasterYSize
        ref_ds = None

    gdal_command = [
        "gdalwarp",
        "-overwrite",
        "-q",
        "-s_srs", crs,
        "-t_srs", crs,
        
        "-r", "nearest", # 'nearest' is correct for classification
        "-ot", output_type,
        "-of", "GTiff",
        "-co", "COMPRESS=LZW",
        "-co", "PREDICTOR=2",
        "-co", "BIGTIFF=YES",
        "-co", "TILED=YES",
        "-co", "BLOCKXSIZE=3072",
        "-co", "BLOCKYSIZE=3072",
    ]
    
    # Target grid settings
    if ref_left is not None:
        gdal_command.extend([
            "-te", str(ref_left), str(ref_bottom), str(ref_right), str(ref_top),
            "-ts", str(out_width), str(out_height),
        ])
        print(f"  📌 Aligning to reference tile: {reference_raster}")
    else:
        gdal_command.extend([
            "-tr", str(target_resolution), str(target_resolution),
            "-te", str(orig_left), str(orig_bottom), str(orig_right), str(orig_top),
        ])

    # Only add nodata flags if we have an explicit nodata value
    if use_nodata_flag:
        gdal_command.extend(["-srcnodata", str(nodata), "-dstnodata", str(nodata)])
    
    gdal_command.extend([input_for_warp, output_raster])

    try:
        result = subprocess.run(gdal_command, check=True, capture_output=True, text=True)
        # Get output shape for logging
        with rasterio.open(output_raster) as out_ds:
            out_shape = (out_ds.height, out_ds.width)
        print(f"  ✅ Downsampled raster saved to: {output_raster}")
        print(f"  📐 Output dimensions: {out_shape}")
    except subprocess.CalledProcessError as e:
        print(f"  ❌ gdalwarp failed for {input_raster}")
        print("  STDERR:\n", e.stderr)
        raise

    if remap_values and use_nodata_flag:
        try:
            with rasterio.open(output_raster, "r+") as dst:
                band = dst.read(1)
                band_remapped = band.copy()
                for src_val, dst_val in remap_values.items():
                    band_remapped[band == src_val] = dst_val
                band_remapped[band == nodata] = nodata # Ensure nodata stays nodata
                dst.write(band_remapped, 1)
                dst.nodata = nodata
            print(f"  ✅ Applied remap: {remap_values}")
        except Exception as e:
            print(f"  ❌ Failed to remap values for {output_raster}: {e}")
            raise

    if grid_feature is not None and os.path.exists(clipped_raster):
        os.remove(clipped_raster)
        print("  🧹 Removed temporary clip file.")


def batch_downsample_and_remap(
    input_dir,
    output_dir,
    target_resolution,
    crs,
    remap_values,
    grid_feature=None,
    reference_dir=None,
):
    """
    Finds all mask files in input_dir and runs gdal_downsample_structure on them.
    """
    print(f"Scanning for masks in: {input_dir}")
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_files = list(input_dir.glob("mask_fvc_3072.*.tif"))
    
    if not mask_files:
        print(f"🚨 No mask files found matching 'mask_fvc_3072.*.tif' in {input_dir}")
        return

    print(f"Found {len(mask_files)} mask files to process.")
    print("=" * 60)

    tile_id_re = re.compile(r"mask_fvc_3072\.(\d+)\.tif")
    processed_count = 0
    failed_count = 0

    for input_path in sorted(mask_files):
        match = tile_id_re.search(input_path.name)
        if not match:
            print(f"⚠️ Skipping: Could not extract tile ID from {input_path.name}")
            failed_count += 1
            continue
        
        tile_id = match.group(1)
        print(f"\n🔄 Processing Tile ID: {tile_id} (File: {input_path.name})")

        output_path = output_dir / input_path.name

        reference_raster = None
        if reference_dir:
            reference_path = find_reference_raster(reference_dir, tile_id)
            if reference_path is not None:
                reference_raster = str(reference_path)
            else:
                print(f"  ⚠️ Reference not found for tile {tile_id}, using source extent")

        try:
            gdal_downsample_structure(
                input_raster=str(input_path),
                output_raster=str(output_path),
                target_resolution=target_resolution,
                crs=crs,
                grid_feature=grid_feature,
                nodata=None,  # Auto-detect from source
                remap_values=remap_values,
                reference_raster=reference_raster,
            )
            processed_count += 1
        except Exception as e:
            print(f"❌ FAILED for Tile ID: {tile_id}")
            print(f"   Error: {e}")
            failed_count += 1

    print("\n" + "=" * 60)
    print(f"📊 Batch Processing Summary:")
    print(f"   ✅ Successfully processed: {processed_count}")
    print(f"   ❌ Failed: {failed_count}")
    print(f"   📂 Output directory: {output_dir}")
    print(f"   📊 Raster values: {remap_values}, 255=NoData")

# --- Configuration ---

# == Medium site (DD0001) ==
SITE_NAME = "DD0001_Medium"
# input_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow"
# output_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/downsample_10cm_nearest"

#NO SHADOW
input_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm"
output_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_5cm_nearest_multispec"
# output_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_10cm_nearest_fx10"

#NO SHADOW OR BE
# input_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/fvc_class/mask_fvc_noshadowbe/inference_1cm"
# output_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/fvc_class/mask_fvc_noshadowbe/inference_1cm/downsample_10cm_nearest"

# input_dir = "/media/laura/laura_usb/uas_data/DD0001/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster"
# output_dir = "/media/laura/laura_usb/uas_data/DD0001/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster/downsample_5cm_nearest"

# == Low site (DD0011) ==
# SITE_NAME = "DD0011_Low"
# input_dir = "/media/laura/laura_usb/uas_data/DD0011/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster"
# output_dir = "/media/laura/laura_usb/uas_data/DD0011/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster/downsample_5cm_nearest"

# == Dense site (DD0012) ==
# SITE_NAME = "DD0012_Dense"
# input_dir = "/media/laura/laura_usb/uas_data/DD0012/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster"
# output_dir = "/media/laura/laura_usb/uas_data/DD0012/imagery/inputs/masks/tiles_3072/raw/structure_class/annotation_raster/downsample_5cm_nearest"


# --- Shared Settings ---
target_resolution = 0.05 # This is 5cm
crs = "EPSG:7854" # GDA2020 / MGA zone 54
grid_feature = None # No clipping
value_remap = None  # No remapping
reference_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral"

# target_resolution = 0.1 # This is 10cm
# crs = "EPSG:7854" # GDA2020 / MGA zone 54
# grid_feature = None # No clipping
# value_remap = None  # No remapping
# reference_dir = "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX10"


# --- Run Batch Processing ---
print(f"--- Starting Batch Job for Site: {SITE_NAME} ---")
batch_downsample_and_remap(
    input_dir,
    output_dir,
    target_resolution,
    crs,
    remap_values=value_remap,
    grid_feature=grid_feature,
    reference_dir=reference_dir,
)

#%%
def post_check_alignment(output_dir, reference_dir, target_resolution, max_checks=5):
    """Small post-check: compare output tile alignment against FX10 reference tiles."""
    print("\n--- Post-check: output vs reference alignment ---")

    output_files = sorted(Path(output_dir).glob("mask_fvc_3072.*.tif"))
    if not output_files:
        print("No output files found for post-check.")
        return

    tile_id_re = re.compile(r"mask_fvc_3072\.(\d+)\.tif")
    checked = 0

    for out_path in output_files:
        if checked >= max_checks:
            break

        match = tile_id_re.search(out_path.name)
        if not match:
            continue

        tile_id = match.group(1)
        
        ref_path = find_reference_raster(reference_dir, tile_id)
   
        if ref_path is None:
            print(f"  ⚠️ Tile {tile_id}: reference not found")
            continue

        with rasterio.open(out_path) as out_ds, rasterio.open(ref_path) as ref_ds:
            ref_res = abs(ref_ds.transform.a)
            dx = out_ds.transform.c - ref_ds.transform.c
            dy = out_ds.transform.f - ref_ds.transform.f

            d_left = out_ds.bounds.left - ref_ds.bounds.left
            d_bottom = out_ds.bounds.bottom - ref_ds.bounds.bottom
            d_right = out_ds.bounds.right - ref_ds.bounds.right
            d_top = out_ds.bounds.top - ref_ds.bounds.top

            px_dx = dx / ref_res
            px_dy = dy / ref_res

            print(
                f"  Tile {tile_id}: "
                f"origin_offset=({px_dx:.4f}px, {px_dy:.4f}px), "
                f"bounds_delta=({d_left:.6f}, {d_bottom:.6f}, {d_right:.6f}, {d_top:.6f})"
            )

        checked += 1

    if checked == 0:
        print("No comparable output/reference tile pairs found.")


post_check_alignment(
    output_dir=output_dir,
    reference_dir=reference_dir,
    target_resolution=target_resolution,
    max_checks=5,
)

#%%
### 🔍 Validate output (optional)
# print("\n--- Validating first output file (if exists) ---")
# try:
#     first_output = next(Path(output_dir).glob("mask_fvc_3072.*.tif"))
#     print(f"Checking: {first_output}")
#     with rasterio.open(first_output) as src:
#         print(f"Width: {src.width}")
#         print(f"Height: {src.height}")
#         print(f"CRS: {src.crs}")
#         print(f"NoData: {src.nodata}")
#         unique_vals = sorted(list(set(src.read(1).flatten())))
#         print(f"Unique values: {unique_vals}")
#         print("Legend: 64=Forb, 65=Woody debris/stem, 66=Grass, 67=Shrub, 68=Mallee, 255=NoData")
# except StopIteration:
#     print("No output files found to validate.")
# except Exception as e:
#     print(f"Could not validate output file: {e}")
# %%
