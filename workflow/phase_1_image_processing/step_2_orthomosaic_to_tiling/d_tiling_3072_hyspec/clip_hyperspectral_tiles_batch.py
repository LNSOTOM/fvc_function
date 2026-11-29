#%%
# #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clip Hyperspectral Mosaic to 256x256 Tiles - BATCH MODE

This script processes hyperspectral ENVI format data and clips it into tiles
based on multiple shapefile grids with annotated features. It loops through
all gridding_* folders automatically.
"""

import os
import glob
from osgeo import gdal, ogr


def clip_raster_by_annotated_grid(input_raster_file, grid_shp_path, output_raster_folder, 
                                  grid_id_field, annotated_field, annotated_value):
    """
    Clip a hyperspectral raster into tiles based on annotated grid features.
    
    Args:
        input_raster_file: Path to input hyperspectral mosaic (.dat or .tif)
        grid_shp_path: Path to grid shapefile with annotations
        output_raster_folder: Output directory for clipped tiles
        grid_id_field: Field name containing grid IDs
        annotated_field: Field name for filtering (e.g., 'annotated')
        annotated_value: Value to filter by (e.g., 1 for annotated tiles)
    
    Returns:
        Number of tiles created
    """
    # Ensure the output folder exists
    if not os.path.exists(output_raster_folder):
        os.makedirs(output_raster_folder)
        print(f"📁 Created output directory: {output_raster_folder}")

    # Open the grid shapefile and raster
    print(f"📂 Opening grid shapefile: {grid_shp_path}")
    grid_ds = ogr.Open(grid_shp_path)
    
    print(f"📂 Opening hyperspectral raster: {input_raster_file}")
    raster_ds = gdal.Open(input_raster_file)

    if not grid_ds or not raster_ds:
        raise ValueError("Could not open the files.")

    # Get raster information
    num_bands = raster_ds.RasterCount
    print(f"🌈 Hyperspectral raster has {num_bands} bands")

    grid_layer = grid_ds.GetLayer()
    total_features = grid_layer.GetFeatureCount()
    print(f"📊 Grid has {total_features} total features")

    # Apply attribute filter to select grid features with specified 'annotated' value
    filter_expression = f"{annotated_field} = {annotated_value}"
    grid_layer.SetAttributeFilter(filter_expression)
    
    filtered_count = grid_layer.GetFeatureCount()
    print(f"✅ Found {filtered_count} annotated features (filter: {filter_expression})")

    # Loop through each filtered grid feature
    tile_count = 0
    for grid_feature in grid_layer:
        # Get the ID of the current grid feature
        grid_id = grid_feature.GetField(grid_id_field)

        # Prepare the output raster path
        output_raster_path = os.path.join(output_raster_folder, f"tiles_hyperspectral_{grid_id}.tif")

        # Clip raster
        print(f"  Clipping tile {tile_count + 1}/{filtered_count}: {os.path.basename(output_raster_path)}")
        clip_raster_feature(input_raster_path, grid_feature, output_raster_path)
        tile_count += 1

    print(f"\n✅ Raster clipping completed! Created {tile_count} hyperspectral tiles.")
    print(f"📁 Output location: {output_raster_folder}")
    
    return tile_count


def clip_raster_feature(input_raster_path, grid_feature, output_path):
    """
    Clip a single grid feature from the raster.
    
    Args:
        input_raster_path: Path to input raster
        grid_feature: OGR feature defining the clip extent
        output_path: Path for output clipped raster
    """
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError("Unable to open input raster.")

    # Fetch the geometry of the grid feature and its envelope
    geom = grid_feature.GetGeometryRef()
    minX, maxX, minY, maxY = geom.GetEnvelope()

    # Get the original data type and NoData value from source raster
    src_band = src_ds.GetRasterBand(1)
    original_dtype = src_band.DataType
    nodata_value = src_band.GetNoDataValue()

    # Define translation options for clipping
    # Preserve original data type (Integer 16-bit signed for hyperspectral)
    translate_options = gdal.TranslateOptions(
        format="GTiff",
        outputType=original_dtype,  # Preserve original data type
        projWin=[minX, maxY, maxX, minY],
        noData=nodata_value,  # Preserve NoData value
        creationOptions=['COMPRESS=LZW', 'TILED=YES', 'BIGTIFF=IF_SAFER']
    )

    # Perform the clip and save the output
    dst_ds = gdal.Translate(output_path, src_ds, options=translate_options)
    
    # Ensure NoData is set for all bands in output
    if dst_ds is not None and nodata_value is not None:
        for band_idx in range(1, dst_ds.RasterCount + 1):
            band = dst_ds.GetRasterBand(band_idx)
            band.SetNoDataValue(nodata_value)
        dst_ds.FlushCache()
        dst_ds = None


def get_raster_info(raster_path):
    """
    Get basic information about the hyperspectral raster.
    
    Args:
        raster_path: Path to raster file
    
    Returns:
        Dictionary with raster metadata
    """
    ds = gdal.Open(raster_path)
    if ds is None:
        return None
    
    info = {
        'width': ds.RasterXSize,
        'height': ds.RasterYSize,
        'bands': ds.RasterCount,
        'projection': ds.GetProjection(),
        'geotransform': ds.GetGeoTransform()
    }
    
    # Get pixel size
    gt = ds.GetGeoTransform()
    info['pixel_size_x'] = abs(gt[1])
    info['pixel_size_y'] = abs(gt[5])
    
    # Get band info
    band = ds.GetRasterBand(1)
    info['data_type'] = gdal.GetDataTypeName(band.DataType)
    info['no_data'] = band.GetNoDataValue()
    
    ds = None
    return info


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Hyperspectral data paths - FX10
# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/hyspec/FX10/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat'
# All output goes into single folder
#FX10
# output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/hyspec/FX10'

# Hyperspectral data paths - FX17
input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/hyspec/FX17/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat'
# FX17
output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/hyspec/FX17'


# Base paths for batch processing
base_gridding_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding'


# Grid configuration
grid_id_field = "id"           # Field containing tile IDs
annotated_field = "annotated"  # Field for filtering annotated tiles
annotated_value = 1            # Value indicating annotated tiles (1 = yes)


# ==============================================================================
# MAIN EXECUTION - BATCH MODE
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("HYPERSPECTRAL TILE CLIPPING TO 256x256 - BATCH MODE")
    print("SITE 1 DD0001 - All Gridding Folders")
    print("="*70)
    
    # Check if input raster exists
    if not os.path.exists(input_raster_path):
        print(f"❌ Error: Input raster not found: {input_raster_path}")
        exit(1)
    
    # Get raster information
    print("\n📊 Raster Information:")
    print("-" * 70)
    raster_info = get_raster_info(input_raster_path)
    if raster_info:
        print(f"  Dimensions: {raster_info['width']} × {raster_info['height']} pixels")
        print(f"  Bands: {raster_info['bands']}")
        print(f"  Pixel size: {raster_info['pixel_size_x']:.4f} × {raster_info['pixel_size_y']:.4f} m")
        print(f"  Data type: {raster_info['data_type']}")
        if raster_info['no_data'] is not None:
            print(f"  NoData value: {raster_info['no_data']}")
    
    # Check if base gridding path exists
    if not os.path.exists(base_gridding_path):
        print(f"\n❌ Error: Base gridding path not found: {base_gridding_path}")
        exit(1)
    
    # Find all gridding_* folders
    gridding_folders = sorted(glob.glob(os.path.join(base_gridding_path, 'gridding_*')))
    
    if not gridding_folders:
        print(f"\n❌ Error: No gridding_* folders found in {base_gridding_path}")
        exit(1)
    
    print(f"\n📁 Found {len(gridding_folders)} gridding folders:")
    for folder in gridding_folders:
        print(f"   - {os.path.basename(folder)}")
    
    print("\n" + "="*70)
    print("STARTING BATCH PROCESSING")
    print("="*70)
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    print(f"\n📁 All output will be saved to: {output_folder}\n")
    
    total_tiles_created = 0
    successful_grids = 0
    failed_grids = []
    
    for idx, folder in enumerate(gridding_folders, 1):
        folder_name = os.path.basename(folder)
        
        grid_shapefile_path = os.path.join(folder, 'grid_annotation_256.shp')
        
        print(f"\n{'='*70}")
        print(f"📂 [{idx}/{len(gridding_folders)}] Processing: {folder_name}")
        print(f"   Grid: {grid_shapefile_path}")
        print(f"   Output: {output_folder}")
        print("="*70)
        
        if not os.path.exists(grid_shapefile_path):
            print(f"⚠️  Skipping {folder_name}: grid_annotation_256.shp not found")
            failed_grids.append((folder_name, "Shapefile not found"))
            continue
        
        # Run clipping for this grid
        try:
            tiles_created = clip_raster_by_annotated_grid(
                input_raster_file=input_raster_path,
                grid_shp_path=grid_shapefile_path,
                output_raster_folder=output_folder,
                grid_id_field=grid_id_field,
                annotated_field=annotated_field,
                annotated_value=annotated_value
            )
            
            total_tiles_created += tiles_created
            successful_grids += 1
            print(f"✅ {folder_name}: Successfully created {tiles_created} tiles")
            
        except Exception as e:
            print(f"❌ Error processing {folder_name}: {e}")
            failed_grids.append((folder_name, str(e)))
            continue
    
    # Final summary
    print("\n" + "="*70)
    print("BATCH PROCESSING COMPLETE")
    print("="*70)
    print(f"📊 Summary:")
    print(f"   Total gridding folders found: {len(gridding_folders)}")
    print(f"   ✅ Successfully processed: {successful_grids}")
    print(f"   ❌ Failed: {len(failed_grids)}")
    print(f"   🎯 Total tiles created: {total_tiles_created}")
    print(f"   📁 Output directory: {output_folder}")
    
    if failed_grids:
        print(f"\n⚠️  Failed grids:")
        for grid_name, error in failed_grids:
            print(f"   - {grid_name}: {error}")
    
    print("="*70)


  # %%