#%%
## PHASE 1_Image Processing
#STEP 2
# Step 2_2: Split orthomosaic raster to 3072x3072 px --> 10m x 10m (option b)
######### to get raster multispectral with annotated grid
import os
import re
import math
import numpy as np
from osgeo import gdal, gdal_array, ogr, osr


_SPECTRAL_KEYS = [
    "wavelength",
    "fwhm",
    "band names",
    "wavelength units",
    "spectra names",
    "bbl",
    "default bands",
]


def _envi_hdr_path(raster_path: str) -> str:
    root, ext = os.path.splitext(raster_path)
    if ext.lower() == ".hdr":
        return raster_path
    return root + ".hdr"


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _extract_envi_block(text: str, key_lower: str) -> str | None:
    """Extract full `key = value` block (value may span `{...}` across lines)."""
    pattern = re.compile(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.*)$")
    m = pattern.search(text)
    if not m:
        return None

    start = m.start()
    first_line_value = m.group(1)

    if "{" in first_line_value and "}" not in first_line_value:
        brace_open = text.find("{", m.start(1), m.end(0))
        if brace_open == -1:
            brace_open = text.find("{", m.end(0))
        if brace_open == -1:
            end_line = text.find("\n", m.end(0))
            return text[start : (end_line + 1 if end_line != -1 else len(text))]
        brace_close = text.find("}", brace_open)
        if brace_close == -1:
            return text[start:]
        end_line = text.find("\n", brace_close)
        if end_line == -1:
            end_line = len(text)
        else:
            end_line += 1
        return text[start:end_line]

    end_line = text.find("\n", m.end(0))
    if end_line == -1:
        end_line = len(text)
    else:
        end_line += 1
    return text[start:end_line]


def _remove_envi_blocks(text: str, keys_lower) -> str:
    out = text
    for k in keys_lower:
        block = _extract_envi_block(out, str(k).lower())
        if block is None:
            continue
        out = out.replace(block, "")
    return out


def _get_envi_scalar_value(hdr_text: str, key_lower: str) -> str | None:
    m = re.search(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.+?)\s*$", hdr_text)
    if not m:
        return None
    return m.group(1).strip().strip("{}\"'")


def _set_envi_scalar_value(hdr_text: str, key_lower: str, value: str) -> str:
    pattern = re.compile(rf"(?im)^(\s*{re.escape(key_lower)}\s*=\s*).*$")
    if pattern.search(hdr_text):
        return pattern.sub(lambda m: f"{m.group(1)}{value}", hdr_text, count=1)
    return hdr_text.rstrip() + f"\n{key_lower} = {value}\n"


def _copy_envi_spectral_header_blocks(src_data_path: str, dst_data_path: str, *, interleave: str | None = None) -> None:
    """Copy ENVI spectral metadata blocks from source .hdr to destination .hdr.

    Used when clipping from an ENVI mosaic into new ENVI tiles (same band count).
    """
    src_hdr = _envi_hdr_path(src_data_path)
    dst_hdr = _envi_hdr_path(dst_data_path)
    if not (os.path.exists(src_hdr) and os.path.exists(dst_hdr)):
        return

    src_text = _read_text(src_hdr)
    dst_text = _read_text(dst_hdr)

    blocks = []
    for key in _SPECTRAL_KEYS:
        blk = _extract_envi_block(src_text, key)
        if blk:
            blocks.append(blk.strip() + "\n")

    dst_text2 = _remove_envi_blocks(dst_text, _SPECTRAL_KEYS)
    if blocks:
        dst_text2 = dst_text2.rstrip() + "\n\n" + "".join(blocks)
    if interleave:
        dst_text2 = _set_envi_scalar_value(dst_text2, "interleave", str(interleave).strip().lower())
    _write_text(dst_hdr, dst_text2)


def _is_float_gdal_type(gdal_type):
    return gdal_type in {gdal.GDT_Float32, gdal.GDT_Float64}


def _resolve_fill_value(gdal_type, nodata_value=None, fixed_output_fill_value=None):
    if fixed_output_fill_value is not None:
        return fixed_output_fill_value
    if nodata_value is not None:
        return nodata_value
    if _is_float_gdal_type(gdal_type):
        return np.nan
    return 0


def _default_creation_options(output_format):
    if str(output_format).strip().lower() == "gtiff":
        return ['COMPRESS=LZW', 'TILED=YES', 'BIGTIFF=IF_SAFER']
    return []


def _copy_dataset_and_band_metadata(src_ds, dst_ds) -> None:
    if src_ds is None or dst_ds is None:
        return
    try:
        domains = src_ds.GetMetadataDomainList() or []
        domains = list(dict.fromkeys(["", *domains]))
        for dom in domains:
            try:
                md = src_ds.GetMetadata(dom) or {}
                if md:
                    dst_ds.SetMetadata(md, dom)
            except Exception:
                continue
    except Exception:
        pass

    try:
        band_count = int(src_ds.RasterCount or 0)
        for i in range(1, band_count + 1):
            sb = src_ds.GetRasterBand(i)
            db = dst_ds.GetRasterBand(i)
            if sb is None or db is None:
                continue
            try:
                desc = sb.GetDescription() or ""
                if desc.strip():
                    db.SetDescription(desc)
            except Exception:
                pass
            try:
                bdomains = sb.GetMetadataDomainList() or []
                bdomains = list(dict.fromkeys(["", *bdomains]))
                for dom in bdomains:
                    try:
                        bmd = sb.GetMetadata(dom) or {}
                        if bmd:
                            db.SetMetadata(bmd, dom)
                    except Exception:
                        continue
            except Exception:
                pass
            try:
                ndv = sb.GetNoDataValue()
                if ndv is not None:
                    db.SetNoDataValue(ndv)
            except Exception:
                pass
            try:
                scale = sb.GetScale()
                if scale is not None:
                    db.SetScale(scale)
            except Exception:
                pass
            try:
                offset = sb.GetOffset()
                if offset is not None:
                    db.SetOffset(offset)
            except Exception:
                pass
            try:
                unit = sb.GetUnitType() or ""
                if unit.strip():
                    db.SetUnitType(unit)
            except Exception:
                pass
    except Exception:
        pass


def _clip_raster_geom_fixed_size(
    src_ds,
    geom,
    output_path,
    output_size,
    *,
    output_type=None,
    output_format="GTiff",
    fixed_output_fill_value=None,
    creation_options=None,
    preserve_metadata=True,
    preserve_envi_spectral=True,
    envi_interleave=None,
):
    gt = src_ds.GetGeoTransform()
    has_rotation = (abs(gt[2]) > 1e-12) or (abs(gt[4]) > 1e-12)
    if has_rotation:
        raise RuntimeError("Fixed-size export currently requires north-up rasters without rotation.")

    minX, maxX, minY, maxY = geom.GetEnvelope()
    center_x = 0.5 * (minX + maxX)
    center_y = 0.5 * (minY + maxY)

    pixel_w = gt[1]
    pixel_h = abs(gt[5])
    origin_x = gt[0]
    origin_y = gt[3]

    center_col = (center_x - origin_x) / pixel_w
    center_row = (origin_y - center_y) / pixel_h

    col_off = int(math.floor(center_col - (output_size / 2.0)))
    row_off = int(math.floor(center_row - (output_size / 2.0)))

    src_col_off = max(0, col_off)
    src_row_off = max(0, row_off)
    dst_col_off = max(0, -col_off)
    dst_row_off = max(0, -row_off)

    read_width = min(src_ds.RasterXSize - src_col_off, output_size - dst_col_off)
    read_height = min(src_ds.RasterYSize - src_row_off, output_size - dst_row_off)

    out_type = output_type if output_type is not None else src_ds.GetRasterBand(1).DataType
    np_dtype = np.dtype(gdal_array.GDALTypeCodeToNumericTypeCode(out_type))
    band_count = src_ds.RasterCount
    src_nodata = src_ds.GetRasterBand(1).GetNoDataValue()
    fill_value = _resolve_fill_value(out_type, src_nodata, fixed_output_fill_value)

    out_array = np.full((band_count, output_size, output_size), fill_value, dtype=np_dtype)

    if read_width > 0 and read_height > 0:
        read_array = src_ds.ReadAsArray(src_col_off, src_row_off, read_width, read_height)
        if read_array is None:
            raise RuntimeError(f"Failed reading source array for {output_path}")
        if band_count == 1:
            read_array = read_array[np.newaxis, ...]
        if read_array.dtype != np_dtype:
            read_array = read_array.astype(np_dtype, copy=False)
        out_array[
            :,
            dst_row_off:dst_row_off + read_height,
            dst_col_off:dst_col_off + read_width,
        ] = read_array

    driver = gdal.GetDriverByName(output_format)
    if driver is None:
        raise RuntimeError(f"Unsupported GDAL output format: {output_format}")

    creation_options = creation_options if creation_options is not None else _default_creation_options(output_format)
    dst_ds = driver.Create(
        output_path,
        output_size,
        output_size,
        band_count,
        out_type,
        options=creation_options,
    )
    if dst_ds is None:
        raise RuntimeError(f"Failed to create output dataset: {output_path}")

    top_left_x, top_left_y = gdal.ApplyGeoTransform(gt, col_off, row_off)
    out_gt = list(gt)
    out_gt[0] = top_left_x
    out_gt[3] = top_left_y
    dst_ds.SetGeoTransform(tuple(out_gt))

    projection = src_ds.GetProjection()
    if projection:
        dst_ds.SetProjection(projection)

    if preserve_metadata:
        _copy_dataset_and_band_metadata(src_ds, dst_ds)

    for band_idx in range(1, band_count + 1):
        out_band = dst_ds.GetRasterBand(band_idx)
        out_band.WriteArray(out_array[band_idx - 1])
        src_band = src_ds.GetRasterBand(band_idx)
        band_nodata = src_band.GetNoDataValue()
        if band_nodata is not None:
            try:
                out_band.SetNoDataValue(band_nodata)
            except Exception:
                pass

    dst_ds.FlushCache()
    dst_ds = None

    if preserve_envi_spectral and str(output_format).strip().lower() == "envi":
        _copy_envi_spectral_header_blocks(
            src_ds.GetDescription(),
            output_path,
            interleave=envi_interleave,
        )

def list_input_rasters(input_raster_path):
    """Return raster datasets from a file path or from files in a folder.

    Supports GeoTIFF (.tif) and ENVI data files (.dat/.img). For ENVI, the
    *data* file should be used (not the .hdr), since both GDAL and rasterio
    tooling often expects opening the data file.
    """
    if os.path.isfile(input_raster_path):
        return [input_raster_path]

    if os.path.isdir(input_raster_path):
        rasters = [
            os.path.join(input_raster_path, f)
            for f in sorted(os.listdir(input_raster_path))
            if f.lower().endswith(('.tif', '.dat', '.img'))
        ]
        if not rasters:
            raise ValueError(
                "No raster datasets found in folder (expected .tif/.dat/.img): "
                f"{input_raster_path}"
            )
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
    output_type=gdal.GDT_Float32,
    output_prefix=None,
    output_format="GTiff",
    output_extension=None,
    fixed_output_size=None,
    fixed_output_fill_value=None,
    grid_id_whitelist=None,
    output_creation_options=None,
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

    prefix = str(output_prefix).strip() if output_prefix else "tiles_multispectral"

    output_format = str(output_format).strip() if output_format else "GTiff"
    if output_extension is None:
        output_extension = ".tif" if output_format.lower() == "gtiff" else ".dat"
    output_extension = str(output_extension)
    if not output_extension.startswith("."):
        output_extension = "." + output_extension

    total_written = 0

    def _safe_int_id(value):
        try:
            return int(value)
        except Exception:
            return None

    # Single-raster mode: use raster as reference and clip only intersecting annotated polygons.
    if len(input_rasters) == 1:
        input_raster = input_rasters[0]
        raster_geom = get_raster_extent_geom(input_raster)
        grid_layer.ResetReading()

        interleave = None
        if str(output_format).strip().lower() == "envi":
            src_hdr = _envi_hdr_path(input_raster)
            if os.path.exists(src_hdr):
                try:
                    interleave = _get_envi_scalar_value(_read_text(src_hdr), "interleave")
                except Exception:
                    interleave = None
            if not interleave:
                interleave = "bsq"
            if output_creation_options is None:
                output_creation_options = [f"INTERLEAVE={str(interleave).strip().upper()}"]

        # Collect + sort features by ID for deterministic processing order
        sorted_features = []
        for grid_feature in grid_layer:
            grid_id_val = grid_feature.GetField(grid_id_field)
            grid_id_int = _safe_int_id(grid_id_val)
            if grid_id_int is None:
                continue
            sorted_features.append((grid_id_int, grid_feature.Clone()))
        sorted_features.sort(key=lambda x: x[0])

        for grid_id_int, grid_feature in sorted_features:
            if grid_id_whitelist is not None and grid_id_int not in set(grid_id_whitelist):
                continue
            if not _feature_matches_annotation(grid_feature, filter_geoms):
                continue
            candidate_geom = grid_feature.GetGeometryRef()
            if candidate_geom is None or not raster_geom.Intersects(candidate_geom):
                continue
            output_raster_path = os.path.join(output_raster_folder, f"{prefix}_{grid_id_int}{output_extension}")
            clip_raster_feature(
                input_raster,
                grid_feature,
                output_raster_path,
                output_type=output_type,
                output_format=output_format,
                fixed_output_size=fixed_output_size,
                fixed_output_fill_value=fixed_output_fill_value,
                creation_options=output_creation_options,
                preserve_metadata=True,
                preserve_envi_spectral=True,
                envi_interleave=interleave,
            )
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
        grid_id_int = _safe_int_id(grid_id)
        if grid_id_int is None:
            continue
        if grid_id_whitelist is not None and grid_id_int not in set(grid_id_whitelist):
            continue
        geom = grid_feature.GetGeometryRef()
        if geom is not None:
            geom_clone = geom.Clone()
            feature_geom_by_id[grid_id_int] = geom_clone
            filtered_features.append((grid_id_int, geom_clone))

    # Deterministic ordering
    filtered_features.sort(key=lambda x: x[0])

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

        # Use ID-based mapping only when there is meaningful ID overlap.
        if id_overlap:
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
            output_raster_path = os.path.join(output_raster_folder, f"{prefix}_{raster_id}{output_extension}")
            clip_raster_geom(
                raster_path,
                geom,
                output_raster_path,
                output_type=output_type,
                output_format=output_format,
                fixed_output_size=fixed_output_size,
                fixed_output_fill_value=fixed_output_fill_value,
            )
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

            output_raster_path = os.path.join(output_raster_folder, f"{prefix}_{candidate_id}{output_extension}")
            clip_raster_geom(
                raster_path,
                candidate_geom,
                output_raster_path,
                output_type=output_type,
                output_format=output_format,
                fixed_output_size=fixed_output_size,
                fixed_output_fill_value=fixed_output_fill_value,
            )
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

def clip_raster_feature(
    input_raster_path,
    grid_feature,
    output_path,
    output_type=gdal.GDT_Float32,
    output_format="GTiff",
    fixed_output_size=None,
    fixed_output_fill_value=None,
    creation_options=None,
    preserve_metadata=True,
    preserve_envi_spectral=True,
    envi_interleave=None,
):
    # Fetch the geometry of the grid feature and its envelope
    geom = grid_feature.GetGeometryRef()
    clip_raster_geom(
        input_raster_path,
        geom,
        output_path,
        output_type=output_type,
        output_format=output_format,
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=fixed_output_fill_value,
        creation_options=creation_options,
        preserve_metadata=preserve_metadata,
        preserve_envi_spectral=preserve_envi_spectral,
        envi_interleave=envi_interleave,
    )


def clip_raster_geom(
    input_raster_path,
    geom,
    output_path,
    snap_to_pixel_grid=False,
    output_type=gdal.GDT_Float32,
    output_format="GTiff",
    fixed_output_size=None,
    fixed_output_fill_value=None,
    creation_options=None,
    preserve_metadata=True,
    preserve_envi_spectral=True,
    envi_interleave=None,
):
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

    if fixed_output_size is not None:
        _clip_raster_geom_fixed_size(
            src_ds,
            geom,
            output_path,
            int(fixed_output_size),
            output_type=output_type,
            output_format=output_format,
            fixed_output_fill_value=fixed_output_fill_value,
            creation_options=creation_options,
            preserve_metadata=preserve_metadata,
            preserve_envi_spectral=preserve_envi_spectral,
            envi_interleave=envi_interleave,
        )
        return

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

        translate_kwargs = {
            "format": output_format,
            "srcWin": [min_col, min_row, x_size, y_size],
        }
        if output_type is not None:
            translate_kwargs["outputType"] = output_type
        translate_options = gdal.TranslateOptions(**translate_kwargs)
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
    translate_kwargs = {
        "format": output_format,
        "projWin": [minX, maxY, maxX, minY],
    }
    if output_type is not None:
        translate_kwargs["outputType"] = output_type
    translate_options = gdal.TranslateOptions(**translate_kwargs)

    # Perform the clip and save the output
    gdal.Translate(output_path, src_ds, options=translate_options)




if __name__ == "__main__":
    # Example usage (kept here for reference). Adjust paths as needed.
    input_raster_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/"
        "mask_fvc_noshadow/inference_1cm/downsample_5cm_nearest"
    )
    clip_grid_shapefile_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/"
        "annotations/gridding/grid_annotation_extraLabels_256.shp"
    )
    filter_grid_shapefile_path = None
    output_raster_folder = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/"
        "mask_fvc_noshadow/downsample_5cm_nearest"
    )

    grid_id_field = "id"
    annotated_field = "annotated"
    annotated_value = 1

    clip_raster_by_annotated_grid(
        input_raster_path,
        clip_grid_shapefile_path,
        output_raster_folder,
        grid_id_field,
        annotated_field,
        annotated_value,
        filter_grid_shapefile_path,
    )

