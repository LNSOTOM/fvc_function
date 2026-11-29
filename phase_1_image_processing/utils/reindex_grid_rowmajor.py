#!/usr/bin/env python3
"""Reindex a grid shapefile in row-major spatial order (top-left → right, then next row).

This is useful when you want tile filenames like:
  tiles_multispectral_<id>.tif
  mask_tiles_multispectral_<id>.tif
where <id> increases left-to-right across the top row, then continues on the next row.

The ordering is derived from geometry centroids in the layer CRS:
  sort key = (-centroid_y, centroid_x)

Writes a NEW shapefile (recommended) so you don't destroy the original.

Example:
  python phase_1_image_processing/utils/reindex_grid_rowmajor.py \
    --in-shp  /data/.../grid_annotation_extraLabels_256.shp \
    --out-shp /data/.../grid_annotation_extraLabels_256_rowmajor.shp \
    --id-field id \
    --start 1
"""

from __future__ import annotations

import argparse
import os

import fiona
from shapely.geometry import shape, mapping


def _ensure_dir(path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


def _delete_shapefile(path: str) -> None:
    """Delete a shapefile and its sidecars if present."""
    base, _ = os.path.splitext(path)
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".fix"):
        candidate = base + ext
        if os.path.exists(candidate):
            try:
                os.remove(candidate)
            except OSError:
                pass


def _parse_simple_where(where: str | None):
    """Parse a minimal filter expression of the form: field = value.

    Supports:
      - annotated = 1
      - annotated=1
      - name = "foo"  (or 'foo')
    """
    if not where:
        return None
    if "=" not in where:
        raise ValueError(f"Unsupported --where expression (expected field = value): {where!r}")
    left, right = where.split("=", 1)
    field = left.strip()
    raw_value = right.strip()
    if (raw_value.startswith("\"") and raw_value.endswith("\"")) or (
        raw_value.startswith("'") and raw_value.endswith("'")
    ):
        value = raw_value[1:-1]
    else:
        try:
            value = int(raw_value)
        except ValueError:
            try:
                value = float(raw_value)
            except ValueError:
                value = raw_value
    return field, value


def reindex_rowmajor(
    in_shp: str,
    out_shp: str,
    id_field: str,
    start: int = 1,
    where: str | None = None,
) -> None:
    if not os.path.exists(in_shp):
        raise SystemExit(f"Input shapefile does not exist: {in_shp}")

    where_parsed = _parse_simple_where(where)

    with fiona.open(in_shp, "r") as src:
        meta = src.meta.copy()
        schema = meta.get("schema", {})
        properties_schema = schema.get("properties", {})

        if id_field not in properties_schema:
            raise SystemExit(
                f"Field '{id_field}' not found in shapefile fields: {sorted(properties_schema.keys())}"
            )

        if where_parsed is not None:
            filter_field, filter_value = where_parsed
            if filter_field not in properties_schema:
                raise SystemExit(
                    f"Filter field '{filter_field}' not found in shapefile fields: {sorted(properties_schema.keys())}"
                )

        # Collect features with centroid coordinates
        features = []
        for feat in src:
            props = feat.get("properties") or {}
            if where_parsed is not None:
                filter_field, filter_value = where_parsed
                if props.get(filter_field) != filter_value:
                    continue

            geom = feat.get("geometry")
            if geom is None:
                continue
            try:
                shp = shape(geom)
            except Exception:
                continue
            if shp.is_empty:
                continue
            c = shp.centroid
            features.append((float(c.x), float(c.y), feat))

    if not features:
        raise SystemExit("No valid geometries found in input layer.")

    # Sort: top to bottom (Y desc), left to right (X asc)
    features.sort(key=lambda t: (-t[1], t[0]))

    # Prepare output (delete if exists)
    if os.path.exists(out_shp):
        _delete_shapefile(out_shp)

    _ensure_dir(out_shp)
    # Write output with same schema/CRS
    with fiona.open(out_shp, "w", **meta) as dst:
        next_id = start
        for _, __, feat in features:
            props = dict(feat.get("properties") or {})
            props[id_field] = int(next_id)
            next_id += 1

            out_feat = {
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": props,
            }
            dst.write(out_feat)

    print("=" * 70)
    print("ROW-MAJOR REINDEX COMPLETE")
    print(f"Input:  {in_shp}")
    print(f"Output: {out_shp}")
    print(f"Field:  {id_field}")
    print(f"Start:  {start}")
    if where:
        print(f"Where:  {where}")
    print(f"Count:  {len(features)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Reindex grid shapefile in row-major order")
    p.add_argument("--in-shp", required=True, help="Input grid shapefile")
    p.add_argument("--out-shp", required=True, help="Output reindexed shapefile")
    p.add_argument("--id-field", default="id", help="Field to overwrite with row-major ids")
    p.add_argument("--start", type=int, default=1, help="Starting id (default: 1)")
    p.add_argument(
        "--where",
        default=None,
        help='Optional OGR attribute filter, e.g. "annotated = 1" (default: no filter)',
    )
    args = p.parse_args()

    reindex_rowmajor(args.in_shp, args.out_shp, args.id_field, start=args.start, where=args.where)


if __name__ == "__main__":
    main()
