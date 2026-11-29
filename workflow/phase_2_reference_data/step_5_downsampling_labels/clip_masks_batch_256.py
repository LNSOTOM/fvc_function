#%%
# #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clip Downsampled FVC Masks to 256x256 Tiles - BATCH MODE

This script clips downsampled (10cm resolution) FVC masks into 256x256 tiles
based on multiple shapefile grids with annotated features. It loops through
all gridding_* folders automatically.
"""

import os
import glob
from osgeo import gdal, ogr


def clip_raster_by_annotated_grid(input_mask_file, grid_shp_path, output_raster_folder, 
                                  grid_id_field, annotated_field, annotated_value):
    """
    Clip a mask raster into tiles based on annotated grid features.
    
    Args:
        input_mask_file: Path to single input mask file (.tif)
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

    # Check if input mask file exists
    if not os.path.exists(input_mask_file):
        print(f"  ⚠️  Input mask not found: {input_mask_file}")
        return 0

    # Open the grid shapefile
    print(f"📂 Opening grid shapefile: {grid_shp_path}")
    grid_ds = ogr.Open(grid_shp_path)
    
    if not grid_ds:
        raise ValueError(f"Could not open grid shapefile: {grid_shp_path}")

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
        # Get the ID of the current grid feature (256 tile ID)
        grid_id = grid_feature.GetField(grid_id_field)

        # Prepare the output raster path
        output_raster_path = os.path.join(output_raster_folder, f"mask_tiles_hyperspectral_{grid_id}.tif")

        # Clip raster
        print(f"  Clipping tile {tile_count + 1}/{filtered_count}: mask_tiles_hyperspectral_{grid_id}.tif")
        clip_raster_feature(input_mask_file, grid_feature, output_raster_path)
        tile_count += 1

    print(f"\n✅ Raster clipping completed! Created {tile_count} mask tiles.")
    print(f"📁 Output location: {output_raster_folder}")
    
    return tile_count


def clip_raster_feature(input_raster_path, grid_feature, output_path):
    """
    Clip a single grid feature from the mask raster.
    
    Args:
        input_raster_path: Path to input mask raster
        grid_feature: OGR feature defining the clip extent
        output_path: Path for output clipped raster
    """
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError(f"Unable to open input raster: {input_raster_path}")

    # Fetch the geometry of the grid feature and its envelope
    geom = grid_feature.GetGeometryRef()
    minX, maxX, minY, maxY = geom.GetEnvelope()

    # Get the original data type and NoData value from source raster
    src_band = src_ds.GetRasterBand(1)
    original_dtype = src_band.DataType
    nodata_value = src_band.GetNoDataValue()

    # Define translation options for clipping
    translate_options = gdal.TranslateOptions(
        format="GTiff",
        outputType=original_dtype,  # Preserve original data type
        projWin=[minX, maxY, maxX, minY],
        noData=nodata_value,  # Preserve NoData value
        creationOptions=['COMPRESS=LZW', 'TILED=YES', 'PREDICTOR=2']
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
    Get basic information about a raster file.
    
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

# Input downsampled masks (10cm resolution)
input_masks_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/downsample_10cm_nearest'

# Base paths for batch processing
base_gridding_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding'
# All output goes into single folder
output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/mask_fvcnoshadow'

# Grid configuration
grid_id_field = "id"           # Field containing tile IDs
annotated_field = "annotated"  # Field for filtering annotated tiles
annotated_value = 1            # Value indicating annotated tiles (1 = yes)


# ==============================================================================
# MAIN EXECUTION - BATCH MODE
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("FVC MASK CLIPPING TO 256x256 - BATCH MODE")
    print("SITE 1 DD0001 - All Gridding Folders")
    print("="*70)
    
    # Check if input masks folder exists
    if not os.path.exists(input_masks_path):
        print(f"❌ Error: Input masks folder not found: {input_masks_path}")
        exit(1)
    
    # Count input mask files
    input_mask_files = glob.glob(os.path.join(input_masks_path, 'mask_fvc_3072.*.tif'))
    print(f"\n📊 Input Masks Information:")
    print("-" * 70)
    print(f"  Total input masks found: {len(input_mask_files)}")
    
    # Get info from first mask file
    if input_mask_files:
        sample_info = get_raster_info(input_mask_files[0])
        if sample_info:
            print(f"  Sample dimensions: {sample_info['width']} × {sample_info['height']} pixels")
            print(f"  Pixel size: {sample_info['pixel_size_x']:.4f} × {sample_info['pixel_size_y']:.4f} m")
            print(f"  Data type: {sample_info['data_type']}")
            if sample_info['no_data'] is not None:
                print(f"  NoData value: {sample_info['no_data']}")
    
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
        # Extract the tile number from folder name (e.g., gridding_109 -> 109)
        tile_number = folder_name.split('_')[1]
        
        grid_shapefile_path = os.path.join(folder, 'grid_annotation_256.shp')
        # Find the corresponding mask file for this 3072 tile
        input_mask_file = os.path.join(input_masks_path, f"mask_fvc_3072.{tile_number}.tif")
        
        print(f"\n{'='*70}")
        print(f"📂 [{idx}/{len(gridding_folders)}] Processing: {folder_name}")
        print(f"   Input mask: {os.path.basename(input_mask_file)}")
        print(f"   Grid: {grid_shapefile_path}")
        print(f"   Output: {output_folder}")
        print("="*70)
        
        if not os.path.exists(grid_shapefile_path):
            print(f"⚠️  Skipping {folder_name}: grid_annotation_256.shp not found")
            failed_grids.append((folder_name, "Shapefile not found"))
            continue
        
        if not os.path.exists(input_mask_file):
            print(f"⚠️  Skipping {folder_name}: Input mask {os.path.basename(input_mask_file)} not found")
            failed_grids.append((folder_name, "Input mask not found"))
            continue
        
        # Run clipping for this grid
        try:
            tiles_created = clip_raster_by_annotated_grid(
                input_mask_file=input_mask_file,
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
    print(f"   🎯 Total mask tiles created: {total_tiles_created}")
    print(f"   📁 Output directory: {output_folder}")
    
    if failed_grids:
        print(f"\n⚠️  Failed grids:")
        for grid_name, error in failed_grids:
            print(f"   - {grid_name}: {error}")
    
    print("="*70)

# %%
