#!/usr/bin/env python3
"""Convert an FVC class-mask raster to polygon GeoPackage."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes, sieve
from shapely.geometry import shape


logging.basicConfig(level=logging.INFO)

DEFAULT_CLASS_NAMES = {
    0: "BE",
    1: "NPV",
    2: "PV",
}


def parse_valid_classes(raw_value: str | None) -> list[int] | None:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return None
    classes = []
    for part in raw_value.split(","):
        part = part.strip()
        if part:
            classes.append(int(part))
    if not classes:
        return None
    return sorted(set(classes))


def parse_class_names(raw_value: str | None) -> dict[int, str]:
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return dict(DEFAULT_CLASS_NAMES)

    names: dict[int, str] = {}
    for part in raw_value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("--class-names must use 'id:name' pairs, e.g. '0:BE,1:NPV,2:PV'.")
        class_id_raw, class_name = [value.strip() for value in part.split(":", 1)]
        names[int(class_id_raw)] = class_name
    return names


def _parse_raster_class_tags(src) -> dict[int, str]:
    tags = {}
    for tag_dict in (src.tags(), src.tags(1)):
        for key, value in tag_dict.items():
            if not key.upper().startswith("CLASS_"):
                continue
            try:
                class_id = int(key.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            tags[class_id] = str(value)
    return tags


def _resolve_valid_classes(src, valid_classes: Iterable[int] | None, nodata_value: int | None) -> list[int]:
    if valid_classes is not None:
        classes = [int(value) for value in valid_classes]
    else:
        values = set()
        for _, value in shapes(rasterio.band(src, 1), transform=src.transform, connectivity=8):
            class_id = int(value)
            if nodata_value is not None and class_id == int(nodata_value):
                continue
            values.add(class_id)
        classes = sorted(values)

    if nodata_value is not None:
        classes = [class_id for class_id in classes if class_id != int(nodata_value)]
    return sorted(set(classes))


def _iter_polygon_features(
    src,
    *,
    valid_classes: set[int],
    nodata_value: int | None,
    include_class_zero: bool,
    min_polygon_area: float,
    class_names: dict[int, str],
):
    for geom, value in shapes(rasterio.band(src, 1), transform=src.transform, connectivity=8):
        class_id = int(value)
        if nodata_value is not None and class_id == int(nodata_value):
            continue
        if class_id == 0 and not include_class_zero:
            continue
        if class_id not in valid_classes:
            continue

        geometry = shape(geom)
        area = float(geometry.area)
        if min_polygon_area > 0 and area <= min_polygon_area:
            continue

        yield {
            "geometry": geometry,
            "class_id": class_id,
            "class_name": class_names.get(class_id, f"class_{class_id}"),
            "area_native": area,
        }


def _append_gpkg_batch(
    features: list[dict],
    *,
    crs,
    output_gpkg: Path,
    layer_name: str,
    append: bool,
) -> None:
    gdf = gpd.GeoDataFrame(features, geometry="geometry", crs=crs)
    mode = "a" if append else "w"
    gdf.to_file(output_gpkg, layer=layer_name, driver="GPKG", mode=mode)


def _write_empty_gpkg(output_gpkg: Path, layer_name: str, crs) -> None:
    gdf = gpd.GeoDataFrame(
        {"class_id": [], "class_name": [], "area_native": []},
        geometry=gpd.GeoSeries([], crs=crs),
        crs=crs,
    )
    gdf.to_file(output_gpkg, layer=layer_name, driver="GPKG")


def _write_sieved_mask(src, sieve_size: int, nodata_value: int | None) -> np.ndarray:
    mask = src.read(1)
    valid_mask = np.ones(mask.shape, dtype=bool)
    if nodata_value is not None:
        valid_mask &= mask != int(nodata_value)
    return sieve(mask, size=int(sieve_size), mask=valid_mask, connectivity=8).astype(mask.dtype, copy=False)


def export_mask_to_gpkg(
    input_mask: str | Path,
    output_gpkg: str | Path,
    *,
    layer_name: str = "fvc_predictions",
    valid_classes: Iterable[int] | None = None,
    class_names: dict[int, str] | None = None,
    include_class_zero: bool = True,
    min_polygon_area: float = 0.0,
    nodata_value: int | None = None,
    batch_size: int = 5000,
    overwrite: bool = False,
    sieve_size: int = 0,
) -> Path:
    input_mask = Path(input_mask)
    output_gpkg = Path(output_gpkg)

    if output_gpkg.exists() and not overwrite:
        raise FileExistsError(f"Output GeoPackage already exists: {output_gpkg}. Pass --overwrite to replace it.")
    if output_gpkg.exists():
        output_gpkg.unlink()
    output_gpkg.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_mask) as src:
        resolved_nodata = nodata_value
        if resolved_nodata is None and src.nodata is not None:
            resolved_nodata = int(src.nodata)

        resolved_class_names = dict(DEFAULT_CLASS_NAMES)
        resolved_class_names.update(_parse_raster_class_tags(src))
        if class_names:
            resolved_class_names.update({int(key): str(value) for key, value in class_names.items()})

        if sieve_size > 0:
            mask = _write_sieved_mask(src, sieve_size=sieve_size, nodata_value=resolved_nodata)
            source_for_shapes = mask
            class_values = sorted(int(value) for value in np.unique(mask))
            if resolved_nodata is not None:
                class_values = [value for value in class_values if value != int(resolved_nodata)]
            resolved_valid_classes = sorted(set(int(value) for value in (valid_classes or class_values)))
            shape_iter = shapes(source_for_shapes, transform=src.transform, connectivity=8)
        else:
            resolved_valid_classes = _resolve_valid_classes(src, valid_classes, resolved_nodata)
            shape_iter = shapes(rasterio.band(src, 1), transform=src.transform, connectivity=8)

        if not include_class_zero:
            resolved_valid_classes = [class_id for class_id in resolved_valid_classes if class_id != 0]

        valid_class_set = set(resolved_valid_classes)
        logging.info("Polygonizing %s to %s", input_mask, output_gpkg)
        logging.info("Valid classes: %s", resolved_valid_classes)

        batch: list[dict] = []
        wrote_any = False
        feature_count = 0
        class_counts: dict[int, int] = {}

        for geom, value in shape_iter:
            class_id = int(value)
            if resolved_nodata is not None and class_id == int(resolved_nodata):
                continue
            if class_id == 0 and not include_class_zero:
                continue
            if class_id not in valid_class_set:
                continue

            geometry = shape(geom)
            area = float(geometry.area)
            if min_polygon_area > 0 and area <= min_polygon_area:
                continue

            batch.append(
                {
                    "geometry": geometry,
                    "class_id": class_id,
                    "class_name": resolved_class_names.get(class_id, f"class_{class_id}"),
                    "area_native": area,
                }
            )
            feature_count += 1
            class_counts[class_id] = class_counts.get(class_id, 0) + 1

            if len(batch) >= int(batch_size):
                _append_gpkg_batch(
                    batch,
                    crs=src.crs,
                    output_gpkg=output_gpkg,
                    layer_name=layer_name,
                    append=wrote_any,
                )
                wrote_any = True
                batch = []

        if batch:
            _append_gpkg_batch(
                batch,
                crs=src.crs,
                output_gpkg=output_gpkg,
                layer_name=layer_name,
                append=wrote_any,
            )
            wrote_any = True

        if not wrote_any:
            _write_empty_gpkg(output_gpkg, layer_name, src.crs)

    logging.info("Wrote %s features to %s layer=%s", feature_count, output_gpkg, layer_name)
    logging.info("Polygon features by class: %s", class_counts)
    return output_gpkg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert an FVC class-mask raster to polygon GeoPackage.")
    parser.add_argument("--input-mask", required=True, help="Input single-band class-mask GeoTIFF.")
    parser.add_argument("--output-gpkg", required=True, help="Output GeoPackage path.")
    parser.add_argument("--layer-name", default="fvc_predictions", help="GeoPackage layer name.")
    parser.add_argument("--valid-classes", default="", help="Comma-separated class ids to export. Defaults to all non-nodata classes.")
    parser.add_argument("--class-names", default="", help="Optional comma-separated id:name overrides. By default class names come from raster CLASS_* tags, falling back to BE/NPV/PV.")
    parser.add_argument("--include-class-zero", action="store_true", default=True, help="Include class 0 polygons.")
    parser.add_argument("--exclude-class-zero", action="store_false", dest="include_class_zero", help="Skip class 0 polygons.")
    parser.add_argument("--min-polygon-area", type=float, default=0.0, help="Drop polygons with native CRS area at or below this value.")
    parser.add_argument("--nodata", type=int, default=None, help="Nodata class id. Defaults to raster nodata tag.")
    parser.add_argument("--batch-size", type=int, default=5000, help="Feature batch size for GeoPackage writes.")
    parser.add_argument("--sieve-size", type=int, default=0, help="Optional raster sieve size before polygonizing. Reads the full mask into memory.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing GeoPackage.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    export_mask_to_gpkg(
        args.input_mask,
        args.output_gpkg,
        layer_name=args.layer_name,
        valid_classes=parse_valid_classes(args.valid_classes),
        class_names=parse_class_names(args.class_names),
        include_class_zero=args.include_class_zero,
        min_polygon_area=args.min_polygon_area,
        nodata_value=args.nodata,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        sieve_size=args.sieve_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())