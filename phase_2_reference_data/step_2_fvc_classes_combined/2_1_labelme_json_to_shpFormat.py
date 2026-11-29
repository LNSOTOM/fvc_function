#%%
## PHASE 2_Reference data
#STEP 2
# Step 2_1: Convert JSON (from LABELME) to vector data for QGIS filter (shpFormat)
########### option c) with extra label description
import base64
import io
import os
import json
import numpy as np
import rasterio
from rasterio.features import shapes as rio_shapes
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, shape as shapely_shape
import geopandas as gpd


def pixel_to_geo(points, transform):
    """Convert pixel coordinates to geographic coordinates using the affine transform."""
    return [(transform * point)[:2] for point in points]


def rectangle_points_to_polygon(points):
    """Convert LabelMe rectangle (two diagonal corners) to a 4-corner polygon."""
    (x1, y1), (x2, y2) = points
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


SUPPORTED_SHAPE_TYPES = {"polygon", "rectangle", "mask"}

DUPLICATE_IOU_THRESHOLD = 0.85  # shapes with IoU above this are considered duplicates


def mask_to_polygons(feature, raster_transform):
    """Decode a LabelMe 'mask' shape (base64 PNG) into geographic Shapely polygons.

    LabelMe stores the binary mask as a grayscale PNG in feature['mask'] and
    the top-left pixel offset in feature['points'][0].
    """
    from PIL import Image  # soft import; PIL is available via rasterio env

    (x_min, y_min), _ = feature['points']
    x_min, y_min = int(round(x_min)), int(round(y_min))

    mask_bytes = base64.b64decode(feature['mask'])
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert('L')
    binary = (np.array(mask_img) > 0).astype(np.uint8)

    h, w = binary.shape
    # Build a local pixel-space transform offset by the bbox top-left
    local_transform = from_bounds(
        x_min, y_min + h, x_min + w, y_min, w, h
    )

    polys = []
    for geom_dict, val in rio_shapes(binary, mask=binary, transform=local_transform):
        if val == 0:
            continue
        poly = shapely_shape(geom_dict)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        # Convert local pixel polygon to geographic coords using raster_transform
        # local_transform maps pixel bbox -> pixel offsets, then raster_transform maps to geo
        # but rio_shapes with a pixel-offset transform already yields pixel-space coords;
        # we still need to apply the raster affine to convert to geographic CRS.
        exterior = [raster_transform * (pt[0], pt[1]) for pt in poly.exterior.coords]
        geo_poly = Polygon(exterior)
        if not geo_poly.is_valid:
            geo_poly = geo_poly.buffer(0)
        if not geo_poly.is_empty:
            polys.append(geo_poly)
    return polys


def compute_iou(poly_a, poly_b):
    """Return intersection-over-union for two Shapely polygons."""
    try:
        inter = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
        return inter / union if union > 0 else 0.0
    except Exception:
        return 0.0


def deduplicate_features(polygons, labels, descriptions, group_ids, shape_types,
                         centroids_x, centroids_y, iou_threshold):
    """Remove duplicate features (same label, IoU > threshold). Keep the largest polygon."""
    n = len(polygons)
    keep = [True] * n
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1, n):
            if not keep[j]:
                continue
            if labels[i] != labels[j]:
                continue
            iou = compute_iou(polygons[i], polygons[j])
            if iou >= iou_threshold:
                # Drop the smaller one
                if polygons[i].area >= polygons[j].area:
                    keep[j] = False
                else:
                    keep[i] = False
                    break

    idx = [i for i in range(n) if keep[i]]
    return (
        [polygons[i] for i in idx],
        [labels[i] for i in idx],
        [descriptions[i] for i in idx],
        [group_ids[i] for i in idx],
        [shape_types[i] for i in idx],
        [centroids_x[i] for i in idx],
        [centroids_y[i] for i in idx],
    )


def json_to_shapefile(json_path, composite_path, shapefile_path):
    base_filename = os.path.splitext(os.path.basename(composite_path))[0]
    output_filename = f"pv_class_{base_filename}.shp"
    output_path = os.path.join(shapefile_path, output_filename)
    os.makedirs(shapefile_path, exist_ok=True)

    with open(json_path, 'r') as file:
        data = json.load(file)

    with rasterio.open(composite_path) as src:
        raster_crs = src.crs
        transform = src.transform

    polygons = []
    labels = []
    descriptions = []
    group_ids = []
    centroids_x = []
    centroids_y = []
    shape_types = []

    skipped = 0
    for feature in data['shapes']:
        shape_type = feature['shape_type']
        if shape_type not in SUPPORTED_SHAPE_TYPES:
            print(f"  Skipping unsupported shape_type '{shape_type}' (label={feature.get('label', '?')})")
            skipped += 1
            continue

        label = feature.get('label', '')
        description = feature.get('description', 'No description')
        group_id = feature.get('group_id', None)

        if shape_type == 'mask':
            decoded_polys = mask_to_polygons(feature, transform)
            for poly in decoded_polys:
                polygons.append(poly)
                labels.append(label)
                descriptions.append(description)
                group_ids.append(group_id)
                shape_types.append(shape_type)
                centroids_x.append(poly.centroid.x)
                centroids_y.append(poly.centroid.y)
            continue

        if shape_type == 'rectangle':
            pixel_points = rectangle_points_to_polygon(feature['points'])
        else:
            pixel_points = feature['points']

        geo_points = pixel_to_geo(pixel_points, transform)
        polygon = Polygon(geo_points)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        polygons.append(polygon)
        labels.append(label)
        descriptions.append(description)
        group_ids.append(group_id)
        shape_types.append(shape_type)
        centroid = polygon.centroid
        centroids_x.append(centroid.x)
        centroids_y.append(centroid.y)

    if skipped:
        print(f"  Total skipped (unsupported shape types): {skipped}")

    before_dedup = len(polygons)
    (polygons, labels, descriptions, group_ids, shape_types,
     centroids_x, centroids_y) = deduplicate_features(
        polygons, labels, descriptions, group_ids, shape_types,
        centroids_x, centroids_y, DUPLICATE_IOU_THRESHOLD
    )
    removed = before_dedup - len(polygons)
    if removed:
        print(f"  Removed {removed} duplicate features (IoU >= {DUPLICATE_IOU_THRESHOLD})")

    n_poly = sum(1 for s in shape_types if s == 'polygon')
    n_rect = sum(1 for s in shape_types if s == 'rectangle')
    n_mask = sum(1 for s in shape_types if s == 'mask')
    print(f"  Exported {len(polygons)} features ({n_poly} polygons, {n_rect} rectangles, {n_mask} masks)")

    gdf = gpd.GeoDataFrame({
        'geometry': polygons,
        'id': group_ids,
        'class': labels,
        'structure': descriptions,
        'shape_type': shape_types,
        'x': centroids_x,
        'y': centroids_y
    }, crs=raster_crs)

    # Ensuring data types
    gdf['id'] = gdf['id'].astype('Int64')
    gdf['class'] = gdf['class'].astype(str).str.slice(0, 50)
    gdf['structure'] = gdf['structure'].astype(str).str.slice(0, 128)
    gdf['shape_type'] = gdf['shape_type'].astype(str).str.slice(0, 20)
    gdf['x'] = gdf['x'].astype(float)
    gdf['y'] = gdf['y'].astype(float)

    gdf.to_file(output_path)
    print(f"  Saved: {output_path}")


# file paths
# composite_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/predictors/tiles_3072/raw/composite_colour_raster_3b/composite_percentile_tiles_multispectral.22.tif'
composite_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid_composite_colour_3b_tif/composite_percentile_tiles_multispectral_157.tif'
# rgb_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/predictors/tiles_3072/raw/tiles_rgb/tiles_rgb_3072.17.tif'
# rgb_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/predictors/tiles_3072/raw/tiles_rgb/tiles_rgb_3072.16.tif'


# json_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_json/composite_percentile_tiles_multispectral.22.json'
json_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid_composite_colour_3b_tif/json_format/composite_percentile_tiles_multispectral_157.json'

# json_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_json/tiles_rgb_3072.17.json'
# json_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_json/tiles_rgb_3072.16.json'


# shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_shp/extra_description'
shapefile_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3070/raw/fvc_class/new_multispec_hyspec'
# shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_shp/tiles_rgb_3072.17'
# shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_shp/tiles_rgb_3072.16'



json_to_shapefile(json_path, composite_path, shapefile_path)

# %%
########## plot
# import geopandas as gpd
# import matplotlib.pyplot as plt

# # Assuming shapefile_path is the directory where the shapefile is saved
# # and output_filename is the name of the shapefile created from JSON annotations
# output_filename = 'globStat_percentile_tiles_rgb_fobs.125_annotated.shp'
# # output_filename = 'globStat_percentile_tiles_rgb_fobs.125_poly_annotated.shp'
# shapefile_full_path = os.path.join(shapefile_path, output_filename)

# # Read the shapefile
# gdf = gpd.read_file(shapefile_full_path)

# # Plot the shapefile
# fig, ax = plt.subplots(figsize=(10, 10))  # Adjust figure size as needed
# gdf.plot(ax=ax)

# # Setting plot titles and labels, if needed
# ax.set_title('Shapefile Plot')
# ax.set_xlabel('Longitude')
# ax.set_ylabel('Latitude')

# plt.show()


# # %%
# # plot_labelme_shp_outputs
# import geopandas as gpd


# # shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/glob_stats/tiles_rgb_large_2048/pv_class/globStat_percentile_tiles_rgb_fobs.125_poly_annotated.shp'
# shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/annotation_shp/pv_class_composite_percentile_tiles_multispectral.22.shp'



# annotated_shp = gpd.read_file(shapefile_path)
# annotated_shp.head()

# check database dimensions
# print('Examples:{}\nFeatures: {}'.format(annotated_shp.shape[0], annotated_shp.shape[1]))