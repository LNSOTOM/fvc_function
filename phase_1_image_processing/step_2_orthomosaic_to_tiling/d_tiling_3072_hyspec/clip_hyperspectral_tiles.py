
#%%
# #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clip Hyperspectral Mosaic to 3072x3072 Tiles Based on Annotated Grid

This script processes hyperspectral ENVI format data and clips it into tiles
based on a shapefile grid with annotated features.
"""

import os
from osgeo import gdal, ogr


def clip_raster_by_annotated_grid(input_raster_path, grid_shp_path, output_raster_folder, 
                                  grid_id_field, annotated_field, annotated_value):
    """
    Clip a hyperspectral raster into tiles based on annotated grid features.
    
    Args:
        input_raster_path: Path to input hyperspectral raster (.dat or .tif)
        grid_shp_path: Path to grid shapefile with annotations
        output_raster_folder: Output directory for clipped tiles
        grid_id_field: Field name containing grid IDs
        annotated_field: Field name for filtering (e.g., 'annotated')
        annotated_value: Value to filter by (e.g., 1 for annotated tiles)
    """
    # Ensure the output folder exists
    if not os.path.exists(output_raster_folder):
        os.makedirs(output_raster_folder)
        print(f"📁 Created output directory: {output_raster_folder}")

    # Open the grid shapefile and raster
    print(f"📂 Opening grid shapefile: {grid_shp_path}")
    grid_ds = ogr.Open(grid_shp_path)
    
    print(f"📂 Opening hyperspectral raster: {input_raster_path}")
    raster_ds = gdal.Open(input_raster_path)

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
# grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_3072.shp'
# output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX10'
###  #256 tiles
input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/hyspec/FX10/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat'
grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/gridding_26/grid_annotation_256.shp'
output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/hyspec/FX10'



# Hyperspectral data paths - FX17
# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/hyspec/FX17/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat'
# grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_3072.shp'
# output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/FX17'

# Grid configuration
grid_id_field = "id"           # Field containing tile IDs
annotated_field = "annotated"  # Field for filtering annotated tiles
annotated_value = 1            # Value indicating annotated tiles (1 = yes)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("HYPERSPECTRAL TILE CLIPPING - SITE 1 DD0001")
    print("="*70)
    
    # Check if input files exist
    if not os.path.exists(input_raster_path):
        print(f"❌ Error: Input raster not found: {input_raster_path}")
        exit(1)
    
    if not os.path.exists(grid_shapefile_path):
        print(f"❌ Error: Grid shapefile not found: {grid_shapefile_path}")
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
    
    print("\n" + "="*70)
    print("STARTING TILE CLIPPING")
    print("="*70 + "\n")
    
    # Run clipping
    clip_raster_by_annotated_grid(
        input_raster_path=input_raster_path,
        grid_shp_path=grid_shapefile_path,
        output_raster_folder=output_raster_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value
    )
    
    print("\n" + "="*70)
    print("PROCESSING COMPLETE")
    print("="*70)

# %%
