#%%
## PHASE 1_Image Processing
#STEP 2
# Step 2_2: Split orthomosaic raster to 3072x3072 px --> 10m x 10m (option b)
######### to get raster multispectral with annotated grid
import os
import re
import math
from osgeo import gdal, ogr, osr


def _env_str(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_int(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return int(default)
    return int(value)


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}

def list_input_rasters(input_raster_path):
    """Return raster files from a file path or from all .tif files in a folder."""
    if os.path.isfile(input_raster_path):
        return [input_raster_path]

    if os.path.isdir(input_raster_path):
        rasters = [
            os.path.join(input_raster_path, f)
            for f in sorted(os.listdir(input_raster_path))
            if f.lower().endswith('.tif')
        ]
        if not rasters:
            raise ValueError(f"No .tif rasters found in folder: {input_raster_path}")
        return rasters

    raise ValueError(f"Input raster path does not exist: {input_raster_path}")


def extract_trailing_id(name):
    """Extract trailing numeric ID from a raster base name (e.g., tiles_multispectral_123)."""
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else None


def get_raster_extent_geom(input_raster_path):
    """Create OGR polygon geometry from raster extent."""
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError(f"Unable to open input raster: {input_raster_path}")

    gt = src_ds.GetGeoTransform()
    x_min = gt[0]
    y_max = gt[3]
    x_max = x_min + gt[1] * src_ds.RasterXSize
    y_min = y_max + gt[5] * src_ds.RasterYSize

    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint(x_min, y_min)
    ring.AddPoint(x_max, y_min)
    ring.AddPoint(x_max, y_max)
    ring.AddPoint(x_min, y_max)
    ring.AddPoint(x_min, y_min)
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly


def _feature_matches_annotation(feature, filter_geoms):
    if not filter_geoms:
        return True
    geom = feature.GetGeometryRef()
    if geom is None:
        return False
    for filter_geom in filter_geoms:
        if geom.Intersects(filter_geom):
            return True
    return False


def clip_raster_by_annotated_grid(
    input_raster_path,
    clip_grid_shp_path,
    output_raster_folder,
    grid_id_field,
    annotated_field=None,
    annotated_value=None,
    filter_grid_shp_path=None,
    force_spatial_match=False,
):
    # Ensure the output folder exists
    if not os.path.exists(output_raster_folder):
        os.makedirs(output_raster_folder)

    # Open the clipping grid shapefile (e.g., 256 m grid)
    grid_ds = ogr.Open(clip_grid_shp_path)

    if not grid_ds:
        raise ValueError("Could not open the grid shapefile.")

    input_rasters = list_input_rasters(input_raster_path)

    grid_layer = grid_ds.GetLayer()

    filter_geoms = []
    if filter_grid_shp_path:
        filter_ds = ogr.Open(filter_grid_shp_path)
        if not filter_ds:
            raise ValueError("Could not open filter grid shapefile.")
        filter_layer = filter_ds.GetLayer()
        if annotated_field is not None and annotated_value is not None:
            filter_layer.SetAttributeFilter(f"{annotated_field} = {annotated_value}")
        else:
            filter_layer.SetAttributeFilter(None)
        filter_layer.ResetReading()
        for feature in filter_layer:
            geom = feature.GetGeometryRef()
            if geom is not None:
                filter_geoms.append(geom.Clone())

    # Apply optional attribute filter on the clipping grid; if None, use all grid polygons
    if annotated_field is not None and annotated_value is not None:
        grid_layer.SetAttributeFilter(f"{annotated_field} = {annotated_value}")
    else:
        grid_layer.SetAttributeFilter(None)

    total_written = 0

    # Single-raster mode: use raster as reference and clip only intersecting annotated polygons.
    if len(input_rasters) == 1:
        input_raster = input_rasters[0]
        raster_geom = get_raster_extent_geom(input_raster)
        grid_layer.ResetReading()
        for grid_feature in grid_layer:
            if not _feature_matches_annotation(grid_feature, filter_geoms):
                continue
            candidate_geom = grid_feature.GetGeometryRef()
            if candidate_geom is None or not raster_geom.Intersects(candidate_geom):
                continue
            
            # Crop grid feature to raster extent (ensure output never exceeds raster bounds)
            clipped_geom = raster_geom.Intersection(candidate_geom)
            if clipped_geom is None or clipped_geom.IsEmpty() or clipped_geom.GetArea() <= 0:
                continue
            
            grid_id = grid_feature.GetField(grid_id_field)
            output_raster_path = os.path.join(output_raster_folder, f"mask_tiles_multispectral_{grid_id}.tif")
            clip_raster_geom(input_raster, clipped_geom, output_raster_path)
            total_written += 1

        print(f"Raster clipping completed for single raster. Wrote {total_written} tiles.")
        return

    # Multi-raster mode: collect filtered clip features from clipping grid.
    feature_geom_by_id = {}
    filtered_features = []
    grid_layer.ResetReading()
    for grid_feature in grid_layer:
        if not _feature_matches_annotation(grid_feature, filter_geoms):
            continue
        grid_id = grid_feature.GetField(grid_id_field)
        geom = grid_feature.GetGeometryRef()
        if geom is not None:
            geom_clone = geom.Clone()
            feature_geom_by_id[int(grid_id)] = geom_clone
            filtered_features.append((int(grid_id), geom_clone))

    raster_ids = set()
    for raster_path in input_rasters:
        raster_name = os.path.splitext(os.path.basename(raster_path))[0]
        rid = extract_trailing_id(raster_name)
        if rid is not None:
            raster_ids.add(rid)

    clip_ids = set(feature_geom_by_id.keys())
    id_overlap = raster_ids & clip_ids

    skipped_no_id = 0
    skipped_no_match = 0
    spatial_fallback_used = 0
    written_grid_ids = set()

    for raster_path in input_rasters:
        raster_name = os.path.splitext(os.path.basename(raster_path))[0]
        raster_id = extract_trailing_id(raster_name)
        raster_geom = get_raster_extent_geom(raster_path)

        # Use ID-based mapping only when there is meaningful ID overlap and spatial
        # fallback has not been explicitly requested.
        if id_overlap and not force_spatial_match:
            if raster_id is None:
                skipped_no_id += 1
                continue
            geom = feature_geom_by_id.get(raster_id)
            if geom is None:
                skipped_no_match += 1
                continue
            if not raster_geom.Intersects(geom):
                skipped_no_match += 1
                continue
            # Crop grid feature to raster extent
            clipped_geom = raster_geom.Intersection(geom)
            if clipped_geom is None or clipped_geom.IsEmpty() or clipped_geom.GetArea() <= 0:
                skipped_no_match += 1
                continue
            output_raster_path = os.path.join(output_raster_folder, f"mask_tiles_multispectral_{raster_id}.tif")
            clip_raster_geom(raster_path, clipped_geom, output_raster_path)
            total_written += 1
            written_grid_ids.add(raster_id)
            continue

        # Spatial mode for non-matching indexing schemes (e.g., 3072 raster tiles vs 256 grid IDs).
        matched_any = False
        for candidate_id, candidate_geom in filtered_features:
            if candidate_id in written_grid_ids:
                continue
            if not raster_geom.Intersects(candidate_geom):
                continue
            overlap_geom = raster_geom.Intersection(candidate_geom)
            if overlap_geom is None or overlap_geom.IsEmpty() or overlap_geom.GetArea() <= 0:
                continue

            output_raster_path = os.path.join(output_raster_folder, f"mask_tiles_multispectral_{candidate_id}.tif")
            clip_raster_geom(raster_path, overlap_geom, output_raster_path)
            total_written += 1
            spatial_fallback_used += 1
            written_grid_ids.add(candidate_id)
            matched_any = True

        if not matched_any:
            skipped_no_match += 1

    print(
        f"Raster clipping completed for {len(input_rasters)} raster(s). "
        f"Wrote {total_written} tiles, skipped {skipped_no_id} (no trailing id), "
        f"skipped {skipped_no_match} (no id/spatial match), "
        f"spatial fallback used {spatial_fallback_used}."
    )
    if total_written < len(filtered_features):
        print(
            f"Note: Filtered grid has {len(filtered_features)} features. "
            f"To write all filtered tiles, use a single orthomosaic raster as input instead of a pre-tiled folder."
        )

def clip_raster_feature(input_raster_path, grid_feature, output_path):
    # Fetch the geometry of the grid feature and its envelope
    geom = grid_feature.GetGeometryRef()
    clip_raster_geom(input_raster_path, geom, output_path)


def clip_raster_geom(input_raster_path, geom, output_path, snap_to_pixel_grid=False):
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError("Unable to open input raster.")

    if geom is None:
        raise RuntimeError("Grid geometry is missing.")

    # Reproject geometry to raster CRS if needed
    raster_wkt = src_ds.GetProjection()
    layer_srs = geom.GetSpatialReference()
    if raster_wkt and layer_srs is not None:
        raster_srs = osr.SpatialReference()
        raster_srs.ImportFromWkt(raster_wkt)
        if not layer_srs.IsSame(raster_srs):
            geom = geom.Clone()
            transform = osr.CoordinateTransformation(layer_srs, raster_srs)
            geom.Transform(transform)

    minX, maxX, minY, maxY = geom.GetEnvelope()

    gt = src_ds.GetGeoTransform()
    has_rotation = (abs(gt[2]) > 1e-12) or (abs(gt[4]) > 1e-12)
    source_dtype = src_ds.GetRasterBand(1).DataType

    # Preferred path: window clipping in pixel coordinates (no resampling drift)
    if not has_rotation:
        origin_x = gt[0]
        origin_y = gt[3]
        pixel_w = gt[1]
        pixel_h = abs(gt[5])

        # Use rounded edge indices so adjacent polygons sharing an edge map to
        # the same pixel boundary (prevents 1-pixel overlap between tiles).
        min_col = int(round((minX - origin_x) / pixel_w))
        max_col = int(round((maxX - origin_x) / pixel_w))
        min_row = int(round((origin_y - maxY) / pixel_h))
        max_row = int(round((origin_y - minY) / pixel_h))

        x_size = max_col - min_col
        y_size = max_row - min_row

        if x_size <= 0 or y_size <= 0:
            raise RuntimeError("Computed empty srcWin for clipping window.")

        translate_options = gdal.TranslateOptions(
            format="GTiff",
            outputType=source_dtype,
            srcWin=[min_col, min_row, x_size, y_size],
        )
        gdal.Translate(output_path, src_ds, options=translate_options)
        return

    if snap_to_pixel_grid:
        # Optional: snap clip bounds to source pixel grid to avoid sub-pixel offsets
        origin_x = gt[0]
        origin_y = gt[3]
        pixel_w = gt[1]
        pixel_h = abs(gt[5])

        min_col = math.floor((minX - origin_x) / pixel_w)
        max_col = math.ceil((maxX - origin_x) / pixel_w)
        min_row = math.floor((origin_y - maxY) / pixel_h)
        max_row = math.ceil((origin_y - minY) / pixel_h)

        minX = origin_x + min_col * pixel_w
        maxX = origin_x + max_col * pixel_w
        maxY = origin_y - min_row * pixel_h
        minY = origin_y - max_row * pixel_h

    # Define translation options for clipping
    translate_options = gdal.TranslateOptions(
        format="GTiff",
        outputType=source_dtype,
        projWin=[minX, maxY, maxX, minY],
    )

    # Perform the clip and save the output
    gdal.Translate(output_path, src_ds, options=translate_options)




#site1_1 - supersite - DD0001 [MEDIUM] DONE
# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral'
# clip_grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_extraLabels_256.shp'
# filter_grid_shapefile_path = None
# ## Optional secondary filter geometry source (keep None for raster+clip-shp-only workflow):
# ## filter_grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_extraLabels_3072.shp'
# ## grid_shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/griding/grid_annotation_3072.shp'
# output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/multispec/10bands'

# 5 CM RES
# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_5cm_nearest'
# clip_grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_extraLabels_256.shp'
# filter_grid_shapefile_path = None
# ## Optional secondary filter geometry source (keep None for raster+clip-shp-only workflow):
# ## filter_grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_extraLabels_3072.shp'
# ## grid_shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/griding/grid_annotation_3072.shp'
# output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/mask_fvc_noshadow/downsample_5cm_nearest'


def main():
    input_raster_path = _env_str(
        "INPUT_RASTER_PATH",
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_10cm_nearest_fx10",
    )
    clip_grid_shapefile_path = _env_str(
        "CLIP_GRID_SHAPEFILE_PATH",
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_extraLabels_256.shp",
    )
    filter_grid_shapefile_path = _env_str("FILTER_GRID_SHAPEFILE_PATH", None)
    output_raster_folder = _env_str(
        "OUTPUT_RASTER_FOLDER",
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/mask_fvc_noshadow/downsample_10cm_nearest_fx10",
    )

    grid_id_field = _env_str("GRID_ID_FIELD", "id")
    annotated_field = _env_str("ANNOTATED_FIELD", "annotated")
    annotated_value = _env_int("ANNOTATED_VALUE", 1)
    force_spatial_match = _env_bool("FORCE_SPATIAL_MATCH", False)

    clip_raster_by_annotated_grid(
        input_raster_path,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_raster_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shapefile_path,
        force_spatial_match=force_spatial_match,
    )


if __name__ == "__main__":
    main()



# %%
