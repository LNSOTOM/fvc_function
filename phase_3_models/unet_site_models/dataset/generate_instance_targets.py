#!/usr/bin/env python3
"""
Generate center heatmap and offset map targets for instance segmentation.
Run once before training with USE_INSTANCE_HEAD=1:
  python dataset/generate_instance_targets.py
"""
import os
import re
import glob
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import gaussian_filter

SITE1_SHP_DIR    = "/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_1_DD0001/inputs/masks/tiles_3072/raw/structure_class/annotations_shp"
SITE1_REF_DIR    = "/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_1_DD0001/inputs/masks/tiles_3072/raw/structure_class/annotation_raster_5cm"
SITE1_CENTER_DIR = "/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_1_DD0001/inputs/masks/tiles_3072/raw/structure_class/instance_center_heatmap"
SITE1_OFFSET_DIR = "/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_1_DD0001/inputs/masks/tiles_3072/raw/structure_class/instance_offset_map"

SIGMA = 8  # Gaussian sigma in pixels (5 cm res → 40 cm radius)


def _tile_id(path):
    m = re.search(r'\.(\d+)\.(shp|tif)', os.path.basename(path), re.IGNORECASE)
    return int(m.group(1)) if m else None


def generate_tile(shp_path, ref_path, center_out, offset_out, sigma=SIGMA):
    gdf = gpd.read_file(shp_path)
    with rasterio.open(ref_path) as ref:
        H, W = ref.height, ref.width
        transform = ref.transform
        profile = ref.profile.copy()

    center_heatmap = np.zeros((H, W), dtype=np.float32)
    offset_x = np.zeros((H, W), dtype=np.float32)   # col offset (dx)
    offset_y = np.zeros((H, W), dtype=np.float32)   # row offset (dy)

    for _, row in gdf.iterrows():
        try:
            mask = geometry_mask([row.geometry], transform=transform,
                                  out_shape=(H, W), invert=True, all_touched=True)
        except Exception:
            continue
        if not mask.any():
            continue

        # Centroid geographic → pixel coords
        cx, cy = float(row['x']), float(row['y'])
        row_c, col_c = rasterio.transform.rowcol(transform, cx, cy)
        row_c = int(np.clip(row_c, 0, H - 1))
        col_c = int(np.clip(col_c, 0, W - 1))

        # Gaussian at centroid
        point_map = np.zeros((H, W), dtype=np.float32)
        point_map[row_c, col_c] = 1.0
        blurred = gaussian_filter(point_map, sigma=sigma)
        if blurred.max() > 0:
            blurred /= blurred.max()
        center_heatmap = np.maximum(center_heatmap, blurred)

        # Pixel-to-center offsets for this instance
        rows_px, cols_px = np.where(mask)
        offset_x[mask] = col_c - cols_px
        offset_y[mask] = row_c - rows_px

    # Save center heatmap (single band float32)
    cp = profile.copy()
    cp.update(count=1, dtype='float32', nodata=None, compress='lzw')
    with rasterio.open(center_out, 'w', **cp) as dst:
        dst.write(center_heatmap, 1)

    # Save offset map (2-band float32: band1=dx, band2=dy)
    op = profile.copy()
    op.update(count=2, dtype='float32', nodata=0.0, compress='lzw')
    with rasterio.open(offset_out, 'w', **op) as dst:
        dst.write(offset_x, 1)
        dst.write(offset_y, 2)

    return len(gdf)


def main():
    os.makedirs(SITE1_CENTER_DIR, exist_ok=True)
    os.makedirs(SITE1_OFFSET_DIR, exist_ok=True)

    shp_files = sorted(glob.glob(os.path.join(SITE1_SHP_DIR, "*.shp")))
    print(f"Found {len(shp_files)} shapefiles")

    done, skipped = 0, 0
    for shp_path in shp_files:
        tid = _tile_id(shp_path)
        if tid is None:
            skipped += 1
            continue
        ref_path = os.path.join(SITE1_REF_DIR, f"mask_structure_3072.{tid}.tif")
        if not os.path.exists(ref_path):
            print(f"  Skipping tile {tid}: no reference raster at {ref_path}")
            skipped += 1
            continue
        center_out = os.path.join(SITE1_CENTER_DIR, f"center_3072.{tid}.tif")
        offset_out = os.path.join(SITE1_OFFSET_DIR, f"offset_3072.{tid}.tif")
        print(f"  Processing tile {tid}...", end=" ", flush=True)
        n = generate_tile(shp_path, ref_path, center_out, offset_out)
        print(f"{n} instances")
        done += 1

    print(f"\nComplete: {done} tiles processed, {skipped} skipped")


if __name__ == "__main__":
    main()
