#!/usr/bin/env python3
"""Rasterize FVC polygons over an MSAVI-derived BE mask on a reference grid."""

import argparse
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize


CLASS_IDS = {"be": 0, "npv": 1, "pv": 2}
IGNORE = -1
TILE_PATTERN = re.compile(r"_tiles(\d+)$")


def msavi_bare_earth(nir, red, valid, offset=0.0):
    """Use the supplied mean-weighted, half-up threshold, minus an optional offset."""
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("BE offset must be finite and nonnegative.")
    nir = nir.astype(np.float32, copy=False)
    red = red.astype(np.float32, copy=False)
    valid = valid & np.isfinite(nir) & np.isfinite(red)
    radicand = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    radicand = np.where(
        np.isfinite(radicand), np.maximum(radicand, 0.0), np.nan
    )
    index = (2.0 * nir + 1.0 - np.sqrt(radicand)) / 2.0
    valid = valid & np.isfinite(index)
    if not np.any(valid):
        raise ValueError("No valid pixels available for the MSAVI threshold.")
    values = index[valid]
    weighted = (2 * np.mean(values) + np.median(values)) / 3
    rounded = Decimal(float(weighted)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    # Decimal subtraction avoids float drift such as 0.08 - 0.05 = 0.030000000000000002.
    threshold = float(rounded - Decimal(str(offset)))
    return valid & (index <= threshold), valid, threshold


def convert_labels(
    vector_path,
    reference_path,
    output_path,
    *,
    nir_band,
    red_band,
    layer=None,
    class_field="class",
    overwrite=False,
    be_offset=0.0,
):
    """Write signed labels: NPV > PV > BE; unknown pixels remain -1."""
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    labels = gpd.read_file(vector_path, layer=layer)
    if labels.empty:
        raise ValueError("The annotation layer is empty.")
    if class_field not in labels:
        raise ValueError(f"Missing class field: {class_field}")
    if labels.crs is None:
        raise ValueError("The annotations have no CRS.")
    classes = labels[class_field].astype("string").str.strip().str.lower()
    unknown = classes.isna() | ~classes.isin(CLASS_IDS)
    if unknown.any():
        raise ValueError(
            f"Unsupported or missing classes: {labels.loc[unknown, class_field].tolist()}"
        )
    bad_geometry = (
        labels.geometry.isna() | labels.geometry.is_empty | ~labels.geometry.is_valid
    )
    if bad_geometry.any():
        raise ValueError(
            f"Empty or invalid annotation geometries at rows "
            f"{labels.index[bad_geometry].tolist()}"
        )
    if not labels.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("Annotations must contain only polygons or multipolygons.")

    with rasterio.open(reference_path) as src:
        if src.crs is None:
            raise ValueError("The reference raster has no CRS.")
        if (
            nir_band == red_band
            or not 1 <= nir_band <= src.count
            or not 1 <= red_band <= src.count
        ):
            raise ValueError("NIR and Red must be distinct, valid 1-based bands.")
        nir = src.read(nir_band, masked=True)
        red = src.read(red_band, masked=True)
        valid = ~np.ma.getmaskarray(nir) & ~np.ma.getmaskarray(red)
        be, valid, threshold = msavi_bare_earth(
            nir.data, red.data, valid, offset=be_offset
        )
        labels = labels.to_crs(src.crs)
        result = np.full(src.shape, IGNORE, dtype=np.int8)
        result[be] = CLASS_IDS["be"]
        annotated = np.zeros(src.shape, dtype=bool)
        # Rasterio replaces earlier values: burn NPV last, regardless of row order.
        for name in ("be", "pv", "npv"):
            geometries = labels.loc[classes == name, "geometry"]
            if geometries.empty:
                continue
            coverage = rasterize(
                ((geometry, 1) for geometry in geometries),
                out_shape=src.shape,
                transform=src.transform,
                fill=0,
                dtype="uint8",
                all_touched=False,
            ).astype(bool)
            annotated |= coverage & valid
            result[coverage & valid] = CLASS_IDS[name]
        if not annotated.any():
            raise ValueError("No annotation pixels intersect the valid reference grid.")
        profile = src.profile.copy()
        profile.update(
            driver="GTiff", count=1, dtype="int8", nodata=IGNORE, compress="lzw"
        )
        # RGB/YCbCr profile options are not appropriate for a single-band label.
        profile.pop("photometric", None)
        profile.pop("interleave", None)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(result, 1)
        dst.set_band_description(1, "FVC: BE=0, NPV=1, PV=2; ignore=-1")
        dst.update_tags(
            class_mapping="BE=0,NPV=1,PV=2",
            overlap_priority="NPV>PV>BE",
            be_method="MSAVI <= round_half_up((2*mean+median)/3, 2) - be_offset",
            be_threshold=str(threshold),
            be_offset=str(be_offset),
            nir_band=str(nir_band),
            red_band=str(red_band),
            vector_source=str(Path(vector_path).resolve()),
            reference_source=str(Path(reference_path).resolve()),
        )
    values, counts = np.unique(result, return_counts=True)
    return threshold, dict(zip(values.tolist(), counts.tolist()))


def batch_jobs(vector_dir, reference_dir, output_dir, reference_template):
    """Pair each '*_tilesN' vector with reference_template.format(tile=N)."""
    jobs, missing = [], []
    vectors = sorted(
        p for ext in ("*.gpkg", "*.shp") for p in Path(vector_dir).glob(ext)
    )
    for vector in vectors:
        match = TILE_PATTERN.search(vector.stem)
        if not match:
            missing.append(f"{vector.name}: no '_tilesN' suffix")
            continue
        reference = Path(reference_dir) / reference_template.format(tile=match[1])
        if not reference.exists():
            missing.append(f"{vector.name}: missing {reference.name}")
            continue
        output = Path(output_dir) / f"{vector.stem}_fvc_msavi.tif"
        jobs.append((vector, reference, output))
    if missing:
        raise FileNotFoundError("Unmatched vectors:\n  " + "\n  ".join(missing))
    if not jobs:
        raise FileNotFoundError(f"No .gpkg or .shp files found in {vector_dir}")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector", type=Path, help="Shapefile or GeoPackage")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vector-dir", type=Path, help="Batch: folder of *_tilesN vectors")
    parser.add_argument("--reference-dir", type=Path, help="Batch: reference raster folder")
    parser.add_argument("--output-dir", type=Path, help="Batch: defaults to --vector-dir")
    parser.add_argument(
        "--reference-template",
        default="composite_percentile_tiles_multispectral_{tile}.tif",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--layer", help="GeoPackage layer name")
    parser.add_argument("--class-field", default="class")
    parser.add_argument("--nir-band", required=True, type=int, help="1-based NIR band")
    parser.add_argument("--red-band", required=True, type=int, help="1-based Red band")
    parser.add_argument(
        "--be-offset",
        type=float,
        default=0.0,
        help="Subtract from the MSAVI BE threshold to reduce BE cover (e.g. 0.05)",
    )
    args = parser.parse_args()
    if args.vector_dir:
        if args.vector or args.reference or args.output or args.layer:
            parser.error("--vector-dir cannot be combined with single-file options")
        if not args.reference_dir:
            parser.error("--reference-dir is required with --vector-dir")
        jobs = batch_jobs(
            args.vector_dir,
            args.reference_dir,
            args.output_dir or args.vector_dir,
            args.reference_template,
        )
    elif args.vector and args.reference and args.output:
        jobs = [(args.vector, args.reference, args.output)]
    else:
        parser.error("Use --vector/--reference/--output or --vector-dir/--reference-dir")
    for vector, reference, output in jobs:
        threshold, counts = convert_labels(
            vector,
            reference,
            output,
            nir_band=args.nir_band,
            red_band=args.red_band,
            layer=args.layer,
            class_field=args.class_field,
            overwrite=args.overwrite,
            be_offset=args.be_offset,
        )
        print(f"Saved: {output}")
        print(f"  MSAVI BE threshold: {threshold:.2f}")
        print(f"  Pixel counts (-1=ignore, 0=BE, 1=NPV, 2=PV): {counts}")


if __name__ == "__main__":
    main()
