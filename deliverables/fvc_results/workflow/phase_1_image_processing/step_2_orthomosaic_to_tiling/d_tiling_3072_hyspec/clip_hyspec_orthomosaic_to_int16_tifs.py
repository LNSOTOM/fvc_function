#!/usr/bin/env python3
"""Clip a hyperspectral orthomosaic by grid features and write int16 GeoTIFF tiles.

This is intended for workflows where the original orthomosaic is floating-point
reflectance and inference should instead consume int16 reflectance-count tiles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr


gdal.UseExceptions()
ogr.UseExceptions()


def _convert_reflectance_to_int16(array: np.ndarray, scale_factor: float, nodata_value: int) -> np.ndarray:
    src = np.asarray(array)
    if src.ndim == 2:
        src = src[np.newaxis, ...]

    out = np.full(src.shape, nodata_value, dtype=np.int16)
    finite_mask = np.isfinite(src)
    valid_mask = finite_mask & (src >= 0)
    if np.any(valid_mask):
        scaled = np.rint(src[valid_mask] * scale_factor)
        scaled = np.clip(scaled, 0, np.iinfo(np.int16).max)
        out[valid_mask] = scaled.astype(np.int16)
    return out


def _write_int16_geotiff(output_path: Path, reference_ds, array: np.ndarray, nodata_value: int) -> None:
    if array.ndim == 2:
        band_count = 1
        height, width = array.shape
    else:
        band_count, height, width = array.shape

    driver = gdal.GetDriverByName("GTiff")
    out_ds = driver.Create(
        str(output_path),
        width,
        height,
        band_count,
        gdal.GDT_Int16,
        options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
    )
    if out_ds is None:
        raise RuntimeError(f"Failed to create output dataset: {output_path}")

    geotransform = reference_ds.GetGeoTransform(can_return_null=True)
    if geotransform:
        out_ds.SetGeoTransform(geotransform)

    projection = reference_ds.GetProjection()
    if projection:
        out_ds.SetProjection(projection)

    for band_idx in range(1, band_count + 1):
        band = out_ds.GetRasterBand(band_idx)
        band_array = array if band_count == 1 else array[band_idx - 1]
        band.WriteArray(band_array)
        band.SetNoDataValue(nodata_value)

    out_ds.FlushCache()
    out_ds = None


def clip_orthomosaic_to_int16_tifs(
    input_raster_path: str,
    grid_shp_path: str,
    output_dir: str,
    *,
    grid_id_field: str,
    annotated_field: str,
    annotated_value: int,
    scale_factor: float,
    overwrite: bool,
    nodata_value: int,
) -> int:
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError(f"Unable to open input raster: {input_raster_path}")

    grid_ds = ogr.Open(grid_shp_path)
    if grid_ds is None:
        raise RuntimeError(f"Unable to open grid shapefile: {grid_shp_path}")

    grid_layer = grid_ds.GetLayer()
    grid_layer.SetAttributeFilter(f"{annotated_field} = {annotated_value}")
    try:
        grid_srs = grid_layer.GetSpatialRef()
    except RuntimeError:
        grid_srs = None
    projwin_srs_wkt = grid_srs.ExportToWkt() if grid_srs is not None else None

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Input raster: {input_raster_path}")
    print(f"Grid shapefile: {grid_shp_path}")
    print(f"Output folder: {output_dir}")
    print(f"Features to clip: {grid_layer.GetFeatureCount()}")
    print(f"Source bands: {src_ds.RasterCount}")
    print(f"Source dtype: {gdal.GetDataTypeName(src_ds.GetRasterBand(1).DataType)}")

    written = 0
    for feature in grid_layer:
        grid_id = feature.GetField(grid_id_field)
        tile_path = output_path / f"tiles_hyperspectral_{grid_id}.tif"
        if tile_path.exists() and not overwrite:
            print(f"Skipping existing tile: {tile_path.name}")
            continue

        geom = feature.GetGeometryRef()
        min_x, max_x, min_y, max_y = geom.GetEnvelope()
        clipped_ds = gdal.Translate(
            "",
            src_ds,
            options=gdal.TranslateOptions(
                format="MEM",
                projWin=[min_x, max_y, max_x, min_y],
                projWinSRS=projwin_srs_wkt,
            ),
        )
        if clipped_ds is None:
            raise RuntimeError(f"Failed to clip tile for feature id={grid_id}")

        clipped_array = clipped_ds.ReadAsArray()
        if clipped_array is None:
            raise RuntimeError(f"Failed to read clipped data for feature id={grid_id}")

        int16_array = _convert_reflectance_to_int16(
            clipped_array,
            scale_factor=scale_factor,
            nodata_value=nodata_value,
        )
        _write_int16_geotiff(tile_path, clipped_ds, int16_array, nodata_value)

        written += 1
        print(f"Wrote {tile_path.name}: bands={int16_array.shape[0]} shape={int16_array.shape[-2:]} dtype=int16")

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Clip a hyperspectral orthomosaic to int16 GeoTIFF tiles.")
    parser.add_argument("--input-raster", required=True)
    parser.add_argument("--grid-shp", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--grid-id-field", default="id")
    parser.add_argument("--annotated-field", default="annotated")
    parser.add_argument("--annotated-value", type=int, default=1)
    parser.add_argument("--scale-factor", type=float, default=10000.0)
    parser.add_argument("--nodata-value", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    written = clip_orthomosaic_to_int16_tifs(
        input_raster_path=args.input_raster,
        grid_shp_path=args.grid_shp,
        output_dir=args.output_dir,
        grid_id_field=args.grid_id_field,
        annotated_field=args.annotated_field,
        annotated_value=args.annotated_value,
        scale_factor=args.scale_factor,
        overwrite=args.overwrite,
        nodata_value=args.nodata_value,
    )
    print(f"Completed. Wrote {written} tiles.")


if __name__ == "__main__":
    main()