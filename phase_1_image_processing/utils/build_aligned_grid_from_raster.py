#!/usr/bin/env python3
"""Build a row-major grid shapefile aligned to a raster's top-left origin.

The output grid uses a tile size expressed in raster pixels. When a source grid
is provided, the script copies the source annotated value onto each output cell
based on the cell centroid location, with max-overlap fallback for boundary
cases.
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Iterable

from osgeo import gdal, ogr, osr

gdal.UseExceptions()


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _delete_shapefile(path: str) -> None:
    base, _ = os.path.splitext(path)
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".fix"):
        candidate = base + ext
        if os.path.exists(candidate):
            os.remove(candidate)


def _raster_grid_spec(raster_path: str, tile_width_px: int, tile_height_px: int) -> dict:
    ds = gdal.Open(raster_path)
    if ds is None:
        raise SystemExit(f"Unable to open raster: {raster_path}")

    gt = ds.GetGeoTransform()
    projection = ds.GetProjection()
    raster_width = ds.RasterXSize
    raster_height = ds.RasterYSize

    pixel_width = float(gt[1])
    pixel_height = abs(float(gt[5]))
    origin_x = float(gt[0])
    origin_y = float(gt[3])

    cols = int(math.ceil(raster_width / tile_width_px))
    rows = int(math.ceil(raster_height / tile_height_px))

    ds = None
    return {
        "origin_x": origin_x,
        "origin_y": origin_y,
        "pixel_width": pixel_width,
        "pixel_height": pixel_height,
        "tile_width_px": tile_width_px,
        "tile_height_px": tile_height_px,
        "tile_width_units": tile_width_px * pixel_width,
        "tile_height_units": tile_height_px * pixel_height,
        "cols": cols,
        "rows": rows,
        "projection": projection,
        "raster_width": raster_width,
        "raster_height": raster_height,
    }


def _make_polygon(x_left: float, y_top: float, x_right: float, y_bottom: float) -> ogr.Geometry:
    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint(x_left, y_top)
    ring.AddPoint(x_right, y_top)
    ring.AddPoint(x_right, y_bottom)
    ring.AddPoint(x_left, y_bottom)
    ring.AddPoint(x_left, y_top)

    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon


def _iter_grid_cells(spec: dict) -> Iterable[tuple[int, ogr.Geometry]]:
    tile_width = spec["tile_width_units"]
    tile_height = spec["tile_height_units"]
    origin_x = spec["origin_x"]
    origin_y = spec["origin_y"]
    cols = spec["cols"]
    rows = spec["rows"]

    next_id = 0
    for row in range(rows):
        y_top = origin_y - row * tile_height
        y_bottom = y_top - tile_height
        for col in range(cols):
            x_left = origin_x + col * tile_width
            x_right = x_left + tile_width
            polygon = _make_polygon(x_left, y_top, x_right, y_bottom)
            yield next_id, polygon
            next_id += 1


def _load_source_features(
    source_grid: str,
    annotated_field: str,
    source_id_field: str | None,
) -> list[tuple[ogr.Geometry, int, int | None]]:
    if not os.path.exists(source_grid):
        raise SystemExit(f"Source grid does not exist: {source_grid}")

    loaded: list[tuple[ogr.Geometry, int, int | None]] = []

    src_ds = ogr.Open(source_grid)
    if src_ds is None:
        raise SystemExit(f"Unable to open source grid: {source_grid}")

    layer = src_ds.GetLayer()
    layer_defn = layer.GetLayerDefn()
    field_names = [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())]
    if annotated_field not in field_names:
        raise SystemExit(
            f"Annotated field '{annotated_field}' not found in {source_grid}: {sorted(field_names)}"
        )
    if source_id_field and source_id_field not in field_names:
        raise SystemExit(
            f"Source ID field '{source_id_field}' not found in {source_grid}: {sorted(field_names)}"
        )

    for feature in layer:
        geom = feature.GetGeometryRef()
        if geom is None or geom.IsEmpty():
            continue
        source_id = None
        if source_id_field:
            source_id = int(feature.GetField(source_id_field))
        loaded.append((geom.Clone(), int(feature.GetField(annotated_field) or 0), source_id))

    src_ds = None
    return loaded


def _match_source_feature(
    cell: ogr.Geometry,
    source_features: list[tuple[ogr.Geometry, int, int | None]],
) -> tuple[int, int | None]:
    if not source_features:
        return 0, None

    centroid = cell.Centroid()
    for src_poly, annotated, source_id in source_features:
        if src_poly.Contains(centroid) or src_poly.Intersects(centroid):
            return annotated, source_id

    best_value = 0
    best_source_id = None
    best_overlap = -1.0
    for src_poly, annotated, source_id in source_features:
        intersection = cell.Intersection(src_poly)
        overlap = 0.0 if intersection is None else intersection.GetArea()
        if overlap > best_overlap:
            best_overlap = overlap
            best_value = annotated
            best_source_id = source_id
    return best_value, best_source_id


def _source_features_by_exact_id(
    source_features: list[tuple[ogr.Geometry, int, int | None]],
    expected_count: int,
) -> dict[int, tuple[int, int]] | None:
    source_map: dict[int, tuple[int, int]] = {}
    for _geom, annotated, source_id in source_features:
        if source_id is None:
            return None
        source_map[int(source_id)] = (int(annotated), int(source_id))

    expected_ids = set(range(int(expected_count)))
    if set(source_map.keys()) != expected_ids:
        return None

    return source_map


def _create_output_layer(output_shp: str, projection_wkt: str, id_field: str, annotated_field: str):
    driver = ogr.GetDriverByName("ESRI Shapefile")
    if driver is None:
        raise SystemExit("ESRI Shapefile driver is not available in OGR")

    ds = driver.CreateDataSource(output_shp)
    if ds is None:
        raise SystemExit(f"Unable to create output shapefile: {output_shp}")

    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection_wkt)

    layer_name = os.path.splitext(os.path.basename(output_shp))[0]
    layer = ds.CreateLayer(layer_name, srs, geom_type=ogr.wkbPolygon)
    if layer is None:
        raise SystemExit(f"Unable to create output layer: {output_shp}")

    id_defn = ogr.FieldDefn(id_field, ogr.OFTInteger64)
    id_defn.SetWidth(10)
    layer.CreateField(id_defn)

    annotated_defn = ogr.FieldDefn(annotated_field, ogr.OFTInteger64)
    annotated_defn.SetWidth(10)
    layer.CreateField(annotated_defn)

    return ds, layer


def build_grid(
    raster_path: str,
    output_shp: str,
    tile_width_px: int,
    tile_height_px: int,
    source_grid: str | None,
    annotated_field: str,
    id_field: str,
    source_id_field: str | None,
) -> None:
    spec = _raster_grid_spec(raster_path, tile_width_px, tile_height_px)
    feature_count = spec["cols"] * spec["rows"]
    source_features = _load_source_features(source_grid, annotated_field, source_id_field) if source_grid else []
    source_features_exact = None
    if source_features and source_id_field:
        source_features_exact = _source_features_by_exact_id(source_features, feature_count)

    if os.path.exists(output_shp):
        _delete_shapefile(output_shp)
    _ensure_parent_dir(output_shp)

    out_ds, out_layer = _create_output_layer(output_shp, spec["projection"], id_field, annotated_field)

    annotated_count = 0
    layer_defn = out_layer.GetLayerDefn()
    for cell_id, polygon in _iter_grid_cells(spec):
        if source_features_exact is not None:
            annotated, source_id = source_features_exact[int(cell_id)]
        else:
            annotated, source_id = _match_source_feature(polygon, source_features)
        if annotated == 1:
            annotated_count += 1

        feature = ogr.Feature(layer_defn)
        output_id = cell_id if source_id is None else source_id
        feature.SetField(id_field, int(output_id))
        feature.SetField(annotated_field, int(annotated))
        feature.SetGeometry(polygon)
        out_layer.CreateFeature(feature)
        feature = None
        polygon = None

    print("=" * 72)
    print("GRID CREATED")
    print(f"Raster:            {raster_path}")
    print(f"Output:            {output_shp}")
    print(f"Tile size (px):    {tile_width_px} x {tile_height_px}")
    print(f"Raster size (px):  {spec['raster_width']} x {spec['raster_height']}")
    print(f"Grid shape:        {spec['cols']} cols x {spec['rows']} rows")
    print(f"Feature count:     {spec['cols'] * spec['rows']}")
    if source_grid:
        print(f"Annotated source:  {source_grid}")
        if source_id_field:
            print(f"ID source field:   {source_id_field}")
        if source_features_exact is not None:
            print("Copy mode:         exact source cell-id copy")
        else:
            print("Copy mode:         spatial centroid/overlap match")
        print(f"Annotated count:   {annotated_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an aligned shapefile grid from a raster")
    parser.add_argument("--raster", required=True, help="Reference raster path")
    parser.add_argument("--output-shp", required=True, help="Output shapefile path")
    parser.add_argument("--tile-width-px", type=int, required=True, help="Tile width in pixels")
    parser.add_argument("--tile-height-px", type=int, help="Tile height in pixels; defaults to tile width")
    parser.add_argument(
        "--source-id-field",
        default=None,
        help="Optional source-grid field to copy onto the output ID field",
    )
    parser.add_argument(
        "--source-grid",
        default=None,
        help="Optional existing grid shapefile used to copy annotated values",
    )
    parser.add_argument("--annotated-field", default="annotated", help="Annotated field name")
    parser.add_argument("--id-field", default="id", help="ID field name")
    args = parser.parse_args()

    tile_height_px = args.tile_height_px if args.tile_height_px is not None else args.tile_width_px
    if args.tile_width_px <= 0 or tile_height_px <= 0:
        raise SystemExit("Tile width and height must be positive integers")

    build_grid(
        raster_path=args.raster,
        output_shp=args.output_shp,
        tile_width_px=args.tile_width_px,
        tile_height_px=tile_height_px,
        source_grid=args.source_grid,
        annotated_field=args.annotated_field,
        id_field=args.id_field,
        source_id_field=args.source_id_field,
    )


if __name__ == "__main__":
    main()