#%%
## PHASE 1_Image Processing
#STEP 2
# Step 2_2: Split orthomosaic raster to 3072x3072 px --> 10m x 10m (option b)
######### to get raster multispectral with annotated grid
import os
import numpy as np
from osgeo import gdal, ogr, osr


def _env_str(name: str, default: str | None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return int(default)
    return int(value)


def _detect_input_raster_kind(input_raster_path: str) -> str:
    """Return "ENVI" or "GTIFF" (best-effort) based on GDAL driver and file extension."""
    ext = os.path.splitext(str(input_raster_path))[1].lower()
    if ext in {".dat", ".bsq", ".bil", ".bip", ".hdr"}:
        return "ENVI"

    ds = gdal.Open(input_raster_path)
    if ds is None:
        raise RuntimeError(f"Unable to open input raster: {input_raster_path}")
    drv = (ds.GetDriver().ShortName or "").upper()
    ds = None
    if drv == "ENVI":
        return "ENVI"
    return "GTIFF"


def _crs_to_text(wkt: str) -> str:
    if not wkt:
        return "<no CRS>"
    srs = osr.SpatialReference()
    try:
        srs.ImportFromWkt(wkt)
    except Exception:
        return "<unreadable CRS>"

    name = (srs.GetName() or "").strip()
    epsg = None
    try:
        srs.AutoIdentifyEPSG()
        epsg = srs.GetAuthorityCode(None)
    except Exception:
        epsg = None
    if epsg:
        return f"EPSG:{epsg}" + (f" ({name})" if name else "")
    return name or "<CRS without EPSG>"


def _ds_crs_text(ds) -> str:
    if ds is None:
        return "<no dataset>"
    return _crs_to_text(ds.GetProjection())


def _normalize_wkt_with_epsg(wkt: str) -> str:
    if not wkt:
        return wkt
    srs = osr.SpatialReference()
    try:
        srs.ImportFromWkt(wkt)
        srs.AutoIdentifyEPSG()
        return srs.ExportToWkt()
    except Exception:
        return wkt


def _extract_envi_spectral_metadata(envi_md: dict) -> dict:
    """Keep only spectral-profile-related keys so we don't overwrite georeferencing/map info."""
    if not envi_md:
        return {}

    # ENVI keys vary in capitalization depending on producer.
    keep_keys = {
        "wavelength",
        "fwhm",
        "band names",
        "wavelength units",
        "spectra names",
        "bbl",
        "default bands",
    }

    out = {}
    for k, v in envi_md.items():
        if not k:
            continue
        kk = str(k).strip().lower()
        if kk in keep_keys:
            out[k] = v
    return out


def _envi_hdr_path_for_raster(input_raster_path: str) -> str:
    p = str(input_raster_path)
    root, ext = os.path.splitext(p)
    if ext.lower() == ".hdr":
        return p
    return root + ".hdr"


def _read_envi_header_blocks(hdr_path: str, keys_lower: set[str]) -> dict[str, str]:
    """Return mapping key->full 'key = value' block text (may span multiple lines)."""
    try:
        with open(hdr_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return {}

    blocks: dict[str, str] = {}
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if "=" not in line:
            i += 1
            continue
        k, rest = line.split("=", 1)
        key = k.strip()
        key_lower = key.lower()
        if key_lower not in keys_lower:
            i += 1
            continue

        block_lines = [line]
        # If value opens a brace and doesn't close on the same line, consume until closing brace.
        if "{" in rest and "}" not in rest:
            i += 1
            while i < n:
                block_lines.append(lines[i])
                if "}" in lines[i]:
                    break
                i += 1
        blocks[key_lower] = "".join(block_lines)
        i += 1

    return blocks


def _replace_or_append_envi_header_blocks(dst_hdr_path: str, blocks_by_key_lower: dict[str, str]) -> None:
    if not blocks_by_key_lower:
        return

    try:
        with open(dst_hdr_path, "r", encoding="utf-8", errors="ignore") as f:
            dst_lines = f.readlines()
    except Exception:
        return

    keys_lower = set(blocks_by_key_lower.keys())

    # Remove any existing occurrences of these keys (including multi-line brace blocks).
    new_lines: list[str] = []
    i = 0
    n = len(dst_lines)
    while i < n:
        line = dst_lines[i]
        if "=" not in line:
            new_lines.append(line)
            i += 1
            continue
        k, rest = line.split("=", 1)
        key_lower = k.strip().lower()
        if key_lower not in keys_lower:
            new_lines.append(line)
            i += 1
            continue

        # Skip this key's existing block
        if "{" in rest and "}" not in rest:
            i += 1
            while i < n:
                if "}" in dst_lines[i]:
                    i += 1
                    break
                i += 1
        else:
            i += 1

    # Append copied blocks near the end.
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] = new_lines[-1] + "\n"
    new_lines.append("\n")
    for _key_lower, block in blocks_by_key_lower.items():
        if block and not block.endswith("\n"):
            block = block + "\n"
        new_lines.append(block)

    try:
        with open(dst_hdr_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception:
        return


def _replace_or_append_envi_scalar(dst_hdr_path: str, key: str, value: str) -> None:
    try:
        with open(dst_hdr_path, "r", encoding="utf-8", errors="ignore") as f:
            dst_lines = f.readlines()
    except Exception:
        return

    key_lower = key.strip().lower()
    new_lines = []
    replaced = False
    for line in dst_lines:
        if "=" in line:
            current_key = line.split("=", 1)[0].strip().lower()
            if current_key == key_lower:
                if not replaced:
                    new_lines.append(f"{key} = {value}\n")
                    replaced = True
                continue
        new_lines.append(line)

    if not replaced:
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] = new_lines[-1] + "\n"
        new_lines.append(f"{key} = {value}\n")

    try:
        with open(dst_hdr_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception:
        return


def _remove_existing_output_sidecars(output_path: str) -> None:
    candidates = {
        output_path,
        output_path + ".aux.xml",
    }

    root, ext = os.path.splitext(output_path)
    if ext.lower() != ".hdr":
        candidates.add(root + ".hdr")

    for candidate in candidates:
        try:
            if os.path.exists(candidate):
                os.remove(candidate)
        except Exception:
            pass


def _default_envi_rgb_bands(reference_ds, output_path: str) -> tuple[int, int, int] | None:
    del output_path
    return _infer_default_rgb_bands(reference_ds)


def _parse_envi_list(value) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    if "{" in text and "}" in text:
        text = text[text.find("{") + 1 : text.rfind("}")]
    text = text.replace("\n", " ")
    return [part.strip().strip('"').strip("'") for part in text.split(",") if part.strip()]


def _parse_default_bands_value(value, band_count: int) -> tuple[int, int, int] | None:
    parsed = []
    for token in _parse_envi_list(value):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            continue
        idx = int(digits)
        if 1 <= idx <= band_count:
            parsed.append(idx)
        if len(parsed) == 3:
            return tuple(parsed)
    return None


def _band_labels_from_dataset(reference_ds) -> list[str]:
    if reference_ds is None:
        return []

    labels = []
    band_count = int(reference_ds.RasterCount or 0)
    for band_idx in range(1, band_count + 1):
        label = ""
        try:
            band = reference_ds.GetRasterBand(band_idx)
            if band is not None:
                label = (band.GetDescription() or "").strip()
                if not label:
                    band_md = band.GetMetadata() or {}
                    for key in ("band_name", "Band_1", "name", "description"):
                        value = band_md.get(key) or band_md.get(key.upper())
                        if value:
                            label = str(value).strip()
                            break
        except Exception:
            label = ""
        labels.append(label)
    return labels


def _pick_band_by_label(labels: list[str], include_terms: tuple[str, ...], exclude_terms: tuple[str, ...] = ()) -> int | None:
    for idx, label in enumerate(labels, start=1):
        normalized = label.strip().lower()
        if not normalized:
            continue
        if any(exclude in normalized for exclude in exclude_terms):
            continue
        if any(term in normalized for term in include_terms):
            return idx
    return None


def _pick_band_by_wavelength(wavelengths: list[str], target_nm: float) -> int | None:
    best_idx = None
    best_diff = None
    for idx, token in enumerate(wavelengths, start=1):
        try:
            value = float(token)
        except Exception:
            continue
        diff = abs(value - target_nm)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best_idx = idx
    return best_idx


def _infer_default_rgb_bands(reference_ds) -> tuple[int, int, int] | None:
    band_count = int(reference_ds.RasterCount or 0) if reference_ds is not None else 0
    if band_count < 3:
        return None

    try:
        src_envi_md = reference_ds.GetMetadata("ENVI") or {}
    except Exception:
        src_envi_md = {}

    for key in ("default bands", "DEFAULT_BANDS", "default_bands"):
        rgb_bands = _parse_default_bands_value(src_envi_md.get(key), band_count)
        if rgb_bands is not None:
            return rgb_bands

    labels = _parse_envi_list(src_envi_md.get("band names") or src_envi_md.get("BAND NAMES"))
    if len(labels) != band_count:
        labels = _band_labels_from_dataset(reference_ds)

    red_idx = _pick_band_by_label(labels, ("red",), exclude_terms=("edge",))
    green_idx = _pick_band_by_label(labels, ("green",))
    blue_idx = _pick_band_by_label(labels, ("blue",))

    if red_idx and green_idx and blue_idx:
        return (red_idx, green_idx, blue_idx)

    wavelengths = _parse_envi_list(src_envi_md.get("wavelength") or src_envi_md.get("WAVELENGTH"))
    if len(wavelengths) == band_count:
        red_idx = red_idx or _pick_band_by_wavelength(wavelengths, 668.0)
        green_idx = green_idx or _pick_band_by_wavelength(wavelengths, 560.0)
        blue_idx = blue_idx or _pick_band_by_wavelength(wavelengths, 475.0)

    if red_idx and green_idx and blue_idx:
        return (red_idx, green_idx, blue_idx)

    return (3, 2, 1)


def _apply_rgb_band_roles(out_ds, rgb_bands: tuple[int, int, int] | None) -> None:
    if out_ds is None or rgb_bands is None:
        return

    band_count = int(out_ds.RasterCount or 0)
    red_idx, green_idx, blue_idx = rgb_bands
    if not all(1 <= idx <= band_count for idx in (red_idx, green_idx, blue_idx)):
        return

    roles = {
        red_idx: gdal.GCI_RedBand,
        green_idx: gdal.GCI_GreenBand,
        blue_idx: gdal.GCI_BlueBand,
    }
    for band_idx in range(1, band_count + 1):
        try:
            out_band = out_ds.GetRasterBand(band_idx)
            if out_band is not None:
                out_band.SetColorInterpretation(roles.get(band_idx, gdal.GCI_Undefined))
        except Exception:
            pass


def _parse_output_type(value):
    """Map common strings to GDAL data type constants; returns None if not provided."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip().lower()
    if s in {"source", "src", "same"}:
        return None
    mapping = {
        "byte": gdal.GDT_Byte,
        "uint16": gdal.GDT_UInt16,
        "int16": gdal.GDT_Int16,
        "uint32": gdal.GDT_UInt32,
        "int32": gdal.GDT_Int32,
        "float32": gdal.GDT_Float32,
        "float64": gdal.GDT_Float64,
    }
    if s not in mapping:
        raise ValueError(f"Unknown output_type: {value}")
    return mapping[s]


def _is_float_gdal_type(gdal_type) -> bool:
    return gdal_type in {gdal.GDT_Float32, gdal.GDT_Float64}


def _convert_float_reflectance_array_to_int16(array, scale_factor=10000.0, nodata_value=-1):
    """Convert 0..1-style float reflectance data into int16 reflectance counts."""
    src = np.asarray(array)
    if src.ndim == 2:
        src = src[np.newaxis, ...]

    out = np.full(src.shape, nodata_value, dtype=np.int16)
    finite_mask = np.isfinite(src)
    valid_mask = finite_mask & (src >= 0)
    if np.any(valid_mask):
        scaled = np.rint(src[valid_mask] * float(scale_factor))
        scaled = np.clip(scaled, 0, np.iinfo(np.int16).max)
        out[valid_mask] = scaled.astype(np.int16)

    if array.ndim == 2:
        return out[0]
    return out


def _write_array_dataset(output_path, array, reference_ds, output_format_u, creation_options, out_type):
    if array.ndim == 2:
        band_count = 1
        y_size, x_size = array.shape
    else:
        band_count, y_size, x_size = array.shape

    driver_name = "ENVI" if output_format_u == "ENVI" else "GTiff"
    driver = gdal.GetDriverByName(driver_name)
    _remove_existing_output_sidecars(output_path)
    out_ds = driver.Create(output_path, x_size, y_size, band_count, out_type, options=creation_options)
    if out_ds is None:
        raise RuntimeError(f"Failed to create output dataset: {output_path}")

    try:
        geotransform = reference_ds.GetGeoTransform(can_return_null=True)
        if geotransform:
            out_ds.SetGeoTransform(geotransform)
    except Exception:
        pass

    try:
        projection = reference_ds.GetProjection()
        if projection:
            out_ds.SetProjection(projection)
    except Exception:
        pass

    for band_idx in range(1, band_count + 1):
        out_band = out_ds.GetRasterBand(band_idx)
        band_array = array if band_count == 1 else array[band_idx - 1]
        out_band.WriteArray(band_array)
        if out_type == gdal.GDT_Int16:
            try:
                out_band.SetNoDataValue(-1)
            except Exception:
                pass

    return out_ds


def _write_reflectance_scale_metadata(out_ds, *, reflectance_scale_factor: float, nodata_value: int) -> None:
    if out_ds is None:
        return

    try:
        band_count = int(out_ds.RasterCount or 0)
        for band_index in range(1, band_count + 1):
            band = out_ds.GetRasterBand(band_index)
            if band is not None:
                band.SetNoDataValue(int(nodata_value))
    except Exception:
        pass

    scale_text = str(float(reflectance_scale_factor))
    nodata_text = str(int(nodata_value))
    metadata_items = {
        "reflectance_scale_factor": scale_text,
        "output_nodata": nodata_text,
    }
    for domain in (None, "ENVI"):
        for key, value in metadata_items.items():
            try:
                if domain is None:
                    out_ds.SetMetadataItem(key, value)
                else:
                    out_ds.SetMetadataItem(key, value, domain)
            except Exception:
                pass


def _copy_dataset_and_band_metadata(src_ds, out_ds) -> None:
    """Best-effort copy of metadata + band descriptions.

    This helps QGIS show the same detailed per-band 'More information'
    (e.g. Band_1 = ... (xxx nanometres)).
    """
    if src_ds is None or out_ds is None:
        return

    try:
        domains = src_ds.GetMetadataDomainList() or []
        domains = list(dict.fromkeys(["", *domains]))
        for domain in domains:
            try:
                md = src_ds.GetMetadata(domain) or {}
                safe_md = {}
                for key, value in md.items():
                    if not key:
                        continue
                    key_upper = str(key).strip().upper()
                    if key_upper.startswith("STATISTICS_"):
                        continue
                    safe_md[key] = value
                if safe_md:
                    out_ds.SetMetadata(safe_md, domain)
            except Exception:
                continue
    except Exception:
        pass

    try:
        src_band_count = int(src_ds.RasterCount or 0)
        out_band_count = int(out_ds.RasterCount or 0)
        n = min(src_band_count, out_band_count)
        for i in range(1, n + 1):
            sb = src_ds.GetRasterBand(i)
            ob = out_ds.GetRasterBand(i)
            if sb is None or ob is None:
                continue
            try:
                desc = sb.GetDescription() or ""
                if desc.strip():
                    ob.SetDescription(desc)
            except Exception:
                pass
            try:
                bmd = sb.GetMetadata() or {}
                safe_bmd = {}
                for key, value in bmd.items():
                    if not key:
                        continue
                    key_upper = str(key).strip().upper()
                    if key_upper.startswith("STATISTICS_"):
                        continue
                    safe_bmd[key] = value
                if safe_bmd:
                    ob.SetMetadata(safe_bmd)
            except Exception:
                pass
            try:
                bdomains = sb.GetMetadataDomainList() or []
                bdomains = list(dict.fromkeys(["", *bdomains]))
                for domain in bdomains:
                    try:
                        bmd = sb.GetMetadata(domain) or {}
                        safe_bmd = {}
                        for key, value in bmd.items():
                            if not key:
                                continue
                            key_upper = str(key).strip().upper()
                            if key_upper.startswith("STATISTICS_"):
                                continue
                            safe_bmd[key] = value
                        if safe_bmd:
                            ob.SetMetadata(safe_bmd, domain)
                    except Exception:
                        continue
            except Exception:
                pass
            try:
                unit_type = sb.GetUnitType() or ""
                if unit_type.strip():
                    ob.SetUnitType(unit_type)
            except Exception:
                pass
            try:
                ndv = sb.GetNoDataValue()
                if ndv is not None:
                    ob.SetNoDataValue(ndv)
            except Exception:
                pass
            try:
                scale = sb.GetScale()
                if scale is not None:
                    ob.SetScale(scale)
            except Exception:
                pass
            try:
                offset = sb.GetOffset()
                if offset is not None:
                    ob.SetOffset(offset)
            except Exception:
                pass
            try:
                color_interp = sb.GetColorInterpretation()
                if color_interp is not None:
                    ob.SetColorInterpretation(color_interp)
            except Exception:
                pass
    except Exception:
        pass


def _envi_extension_from_input(input_raster_path: str) -> str:
    ext = os.path.splitext(str(input_raster_path))[1].lower()
    if ext in {".dat", ".bsq", ".bil", ".bip"}:
        return ext
    return ".dat"


def _default_filename_prefix_for_raster(input_raster_path: str) -> str:
    path_lower = str(input_raster_path).strip().lower().replace("\\", "/")
    if "hypspec/fx10" in path_lower or "hypspec/fx17" in path_lower:
        return "tiles_hyperspectral_"
    if "micasense_dual" in path_lower:
        return "tiles_multispectral_"
    return "tiles_multispectral_"

def clip_raster_by_annotated_grid_multi(
    input_raster_path,
    grid_shp_path,
    output_targets,
    grid_id_field,
    annotated_field,
    annotated_value,
):
    """Clip a raster by annotated grid features, writing multiple output formats.

    output_targets: list of dicts like:
            {"folder": "/path/out", "format": "ENVI", "envi_interleave": "BSQ", "filename_prefix": "tiles_multispectral_"}
            {"folder": "/path/out", "format": "GTiff", "filename_prefix": "tiles_multispectral_"}
    """
    if not output_targets:
        raise ValueError("output_targets must be a non-empty list")

    for target in output_targets:
        folder = target.get("folder")
        if not folder:
            raise ValueError("Each output target must include a 'folder' key")
        os.makedirs(folder, exist_ok=True)

    grid_ds = ogr.Open(grid_shp_path)
    raster_ds = gdal.Open(input_raster_path)
    if not grid_ds or not raster_ds:
        raise ValueError("Could not open the files.")

    grid_layer = grid_ds.GetLayer()
    grid_layer.SetAttributeFilter(f"{annotated_field} = {annotated_value}")

    # CRS check (prints once)
    raster_crs = _ds_crs_text(raster_ds)
    grid_srs = grid_layer.GetSpatialRef()
    grid_crs = _crs_to_text(grid_srs.ExportToWkt()) if grid_srs is not None else "<no CRS>"
    print(f"Raster CRS: {raster_crs}")
    print(f"Grid CRS:  {grid_crs}")

    projwin_srs_wkt = grid_srs.ExportToWkt() if grid_srs is not None else None
    if (raster_ds.GetProjection() or "").strip() and grid_srs is not None:
        try:
            raster_srs = osr.SpatialReference()
            raster_srs.ImportFromWkt(raster_ds.GetProjection())
            if not raster_srs.IsSame(grid_srs):
                print(
                    "NOTE: Raster CRS and Grid CRS do not match; clipping will interpret the window in Grid CRS via projWinSRS."
                )
        except Exception:
            pass

    for grid_feature in grid_layer:
        grid_id = grid_feature.GetField(grid_id_field)

        for target in output_targets:
            fmt = str(target.get("format", "GTiff")).upper()
            folder = target["folder"]
            filename_prefix = str(target.get("filename_prefix", "tiles_hyperspectral_")).strip()
            envi_interleave = target.get("envi_interleave", "BSQ")
            output_type = _parse_output_type(target.get("output_type"))
            scale_float_reflectance_to_int16 = bool(target.get("scale_float_reflectance_to_int16", False))
            reflectance_scale_factor = float(target.get("reflectance_scale_factor", 10000.0))

            if fmt == "ENVI":
                # ENVI driver writes a pair: <name>.dat + <name>.hdr
                envi_ext = str(target.get("envi_extension", ".dat")).strip().lower()
                if not envi_ext.startswith("."):
                    envi_ext = f".{envi_ext}"
                output_raster_path = os.path.join(folder, f"{filename_prefix}{grid_id}{envi_ext}")
            else:
                output_raster_path = os.path.join(folder, f"{filename_prefix}{grid_id}.tif")

            clip_raster_feature(
                input_raster_path,
                grid_feature,
                output_raster_path,
                output_format=fmt,
                envi_interleave=envi_interleave,
                projwin_srs_wkt=projwin_srs_wkt,
                forced_output_type=output_type,
                scale_float_reflectance_to_int16=scale_float_reflectance_to_int16,
                reflectance_scale_factor=reflectance_scale_factor,
            )

    print("Raster clipping completed.")

def clip_raster_by_annotated_grid(
    input_raster_path,
    grid_shp_path,
    output_raster_folder,
    grid_id_field,
    annotated_field,
    annotated_value,
    output_format="GTiff",
    envi_interleave="BSQ",
):
    clip_raster_by_annotated_grid_multi(
        input_raster_path=input_raster_path,
        grid_shp_path=grid_shp_path,
        output_targets=[
            {
                "folder": output_raster_folder,
                "format": output_format,
                "envi_interleave": envi_interleave,
            }
        ],
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
    )

def clip_raster_feature(
    input_raster_path,
    grid_feature,
    output_path,
    output_format="GTiff",
    envi_interleave="BSQ",
    projwin_srs_wkt=None,
    forced_output_type=None,
    scale_float_reflectance_to_int16=False,
    reflectance_scale_factor=10000.0,
):
    src_ds = gdal.Open(input_raster_path)
    if src_ds is None:
        raise RuntimeError("Unable to open input raster.")

    # Preserve source datatype when possible (important for hyperspectral ENVI products)
    src_band = src_ds.GetRasterBand(1)
    src_dtype = src_band.DataType if src_band is not None else None

    # Attempt to carry over ENVI spectral metadata (e.g., wavelength lists) into the output
    src_envi_md = src_ds.GetMetadata("ENVI") or {}
    src_envi_spectral_md = _extract_envi_spectral_metadata(src_envi_md)

    # Fetch the geometry of the grid feature and its envelope
    geom = grid_feature.GetGeometryRef()
    minX, maxX, minY, maxY = geom.GetEnvelope()

    # Define translation options for clipping
    output_format_u = str(output_format).upper()
    creation_options = []
    if output_format_u == "ENVI":
        # Common ENVI interleave choices: BSQ, BIL, BIP
        # If the source declares an interleave, prefer it.
        src_interleave = None
        for k in ("interleave", "INTERLEAVE"):
            if k in src_envi_md:
                src_interleave = str(src_envi_md[k]).strip().upper()
                break
        interleave = src_interleave or str(envi_interleave).strip().upper()
        creation_options = [f"INTERLEAVE={interleave}"]

    # Output datatype policy:
    # - If forced_output_type is provided, use it.
    # - Else preserve source dtype when available.
    # - Else fall back to Float32.
    out_type = forced_output_type
    if out_type is None:
        out_type = src_dtype if src_dtype is not None else gdal.GDT_Float32

    needs_reflectance_int16_conversion = (
        out_type == gdal.GDT_Int16
        and scale_float_reflectance_to_int16
        and _is_float_gdal_type(src_dtype)
    )

    if needs_reflectance_int16_conversion:
        mem_translate_options = gdal.TranslateOptions(
            format="MEM",
            projWin=[minX, maxY, maxX, minY],
            projWinSRS=projwin_srs_wkt,
        )
        clipped_ds = gdal.Translate("", src_ds, options=mem_translate_options)
        if clipped_ds is None:
            raise RuntimeError(f"gdal.Translate failed for in-memory clip: {output_path}")

        clipped_array = clipped_ds.ReadAsArray()
        if clipped_array is None:
            raise RuntimeError(f"Failed to read clipped data for output: {output_path}")

        converted_array = _convert_float_reflectance_array_to_int16(
            clipped_array,
            scale_factor=reflectance_scale_factor,
            nodata_value=-1,
        )
        out_ds = _write_array_dataset(
            output_path,
            converted_array,
            clipped_ds,
            output_format_u,
            creation_options,
            out_type,
        )
        print(
            f"Converted float reflectance clip to Int16 using scale factor {reflectance_scale_factor:g}: {output_path}"
        )
    else:
        translate_options = gdal.TranslateOptions(
            format="ENVI" if output_format_u == "ENVI" else "GTiff",
            outputType=out_type,
            projWin=[minX, maxY, maxX, minY],
            projWinSRS=projwin_srs_wkt,
            creationOptions=creation_options,
        )

        # Perform the clip and save the output
        _remove_existing_output_sidecars(output_path)
        out_ds = gdal.Translate(output_path, src_ds, options=translate_options)
        if out_ds is None:
            raise RuntimeError(f"gdal.Translate failed for output: {output_path}")

    # Normalize CRS to include EPSG authority when possible (helps keep GTiff/ENVI consistent)
    try:
        src_wkt = src_ds.GetProjection()
        norm_wkt = _normalize_wkt_with_epsg(src_wkt)
        if norm_wkt:
            out_ds.SetProjection(norm_wkt)
    except Exception:
        pass

    # Write ENVI spectral metadata only (avoid overwriting map info / coordinate system fields)
    if output_format_u == "ENVI" and src_envi_spectral_md:
        try:
            for k, v in src_envi_spectral_md.items():
                out_ds.SetMetadataItem(str(k), str(v), "ENVI")
        except Exception:
            pass

    # Preserve detailed dataset/band metadata for both ENVI and GeoTIFF outputs.
    _copy_dataset_and_band_metadata(src_ds, out_ds)

    if needs_reflectance_int16_conversion:
        _write_reflectance_scale_metadata(
            out_ds,
            reflectance_scale_factor=reflectance_scale_factor,
            nodata_value=-1,
        )

    rgb_bands = _infer_default_rgb_bands(src_ds)
    _apply_rgb_band_roles(out_ds, rgb_bands)

    try:
        out_ds.FlushCache()
    except Exception:
        pass

    out_ds = None

    # Fallback: copy spectral fields directly into the output .hdr (ENVI tools rely on them for profiles)
    if output_format_u == "ENVI":
        src_hdr_path = _envi_hdr_path_for_raster(input_raster_path)
        dst_hdr_path = os.path.splitext(str(output_path))[0] + ".hdr"
        spectral_keys = {
            "wavelength",
            "fwhm",
            "band names",
            "wavelength units",
            "spectra names",
            "bbl",
            "default bands",
        }
        blocks = _read_envi_header_blocks(src_hdr_path, spectral_keys)
        _replace_or_append_envi_header_blocks(dst_hdr_path, blocks)

        if "default bands" not in {key.strip().lower() for key in blocks.keys()}:
            default_bands = _default_envi_rgb_bands(src_ds, output_path)
        else:
            default_bands = None
        if default_bands is not None:
            _replace_or_append_envi_scalar(
                dst_hdr_path,
                "default bands",
                "{" + ", ".join(str(x) for x in default_bands) + "}",
            )
        if needs_reflectance_int16_conversion:
            _replace_or_append_envi_scalar(
                dst_hdr_path,
                "reflectance_scale_factor",
                str(float(reflectance_scale_factor)),
            )
            _replace_or_append_envi_scalar(dst_hdr_path, "output_nodata", "-1")



## MULTISPEC DATA
#site1_1 - supersite - DD0001 [MEDIUM] DONE
# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/20220519_SASMDD0001_dual_ortho_05.tif'
# grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# # grid_shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/griding/grid_annotation_3072.shp'
# output_raster_folder_tif = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral'



# Only used when the input raster is ENVI (.dat/.bsq/.bil/.bip). Safe to leave defined.
# output_raster_folder_envi = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/_ENVI_OUT'

# input_raster_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral/tiles_multispectral_65.tif'
# grid_shapefile_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_256.shp'
# # grid_shapefile_path = '/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_supersite_DD0001/inputs/masks/tiles_3072/raw/pv_class/annotations/griding/grid_annotation_3072.shp'
# output_raster_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/multispec/10bands'


### HYSPEC DATA
#FX10 hyperspectral - site1_1 - supersite - DD0001 [MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX10__20240316_Calperum_SASMDD0001_Mosaic_refl.dat'
# grid_shapefile_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_envi'
# output_raster_folder_tif = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10'

def main() -> None:
    input_raster_path = _env_str(
        "INPUT_RASTER_PATH",
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX17__20240316_Calperum_SASMDD0001_Mosaic_refl.dat",
    )
    grid_shapefile_path = _env_str(
        "GRID_SHAPEFILE_PATH",
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp",
    )
    output_raster_folder_envi = _env_str(
        "OUTPUT_RASTER_FOLDER_ENVI",
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_envi",
    )
    output_raster_folder_tif = _env_str(
        "OUTPUT_RASTER_FOLDER_TIF",
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17",
    )

#MICA05 multispectral - site1_1 - supersite - DD0001 [MEDIUM] DONE
# input_raster_path = '/media/laura/Extreme SSD/qgis/calperumResearch/site1_1_DD0001/orthomosaic/20220519_SASMDD001_dual_ortho_01_bilinear.tif'
# grid_shapefile_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_01/raw/tiles_multispectral_int16_envi'
# output_raster_folder_tif = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_01/raw/tiles_multispectral_int16'


#MICA05 multispectral - site1_1 - supersite - DD0001 [MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif'
# grid_shapefile_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi'
# output_raster_folder_tif = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16'

### HYSPEC DATA
# #FX10 hyperspectral - site2_1 - supersite - DD0013 [LOW/MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX10/Calperum_FX10_flight5_mosaic_CC_Registered_refl'
# grid_shapefile_path = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX10_envi'
# output_raster_folder_tif = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX10'

#FX107hyperspectral - site2_1 - supersite - DD0013 [LOW/MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX17/Calperum_FX17_flight5_mosaic_CC_Registered_refl'
# grid_shapefile_path = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX17_envi'
# output_raster_folder_tif = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX17'

#FX10 hyperspectral - site2_1 - supersite - DD0013 [LOW/MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX10/Calperum_FX10_flight5_mosaic_CC_Registered_refl'
# grid_shapefile_path = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX10_envi'
# output_raster_folder_tif = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX10'

# FX107hyperspectral - site2_1 - supersite - DD0013 [LOW/MEDIUM] DONE
# input_raster_path = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/hypspec/FX17/Calperum_FX17_flight5_mosaic_CC_Registered_refl'
# grid_shapefile_path = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
# output_raster_folder_envi = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX17_envi'
# output_raster_folder_tif = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX17'



    grid_id_field = _env_str("GRID_ID_FIELD", "id")
    annotated_field = _env_str("ANNOTATED_FIELD", "annotated")
    annotated_value = _env_int("ANNOTATED_VALUE", 1)

    # Output logic:
    # - Always write GeoTIFF.
    # - Also write ENVI when output_raster_folder_envi is provided.
    # - For ENVI inputs (.dat/.bsq/.bil/.bip), preserve the original ENVI extension.
    # - For GeoTIFF inputs, create ENVI tiles as .dat by default.
    input_kind = _detect_input_raster_kind(input_raster_path)
    filename_prefix = _default_filename_prefix_for_raster(input_raster_path)
    output_targets = []
    if output_raster_folder_envi:
        output_targets.append(
            {
                "folder": output_raster_folder_envi,
                "format": "ENVI",
                "filename_prefix": filename_prefix,
                "envi_interleave": "BSQ",
                "envi_extension": _envi_extension_from_input(input_raster_path) if input_kind == "ENVI" else ".dat",
                "output_type": "int16",
                "scale_float_reflectance_to_int16": True,
                "reflectance_scale_factor": 10000.0,
            }
        )

    output_targets.append(
        {
            "folder": output_raster_folder_tif,
            "format": "GTiff",
            "filename_prefix": filename_prefix,
            "output_type": "int16",
            "scale_float_reflectance_to_int16": True,
            "reflectance_scale_factor": 10000.0,
        }
    )

    clip_raster_by_annotated_grid_multi(
        input_raster_path=input_raster_path,
        grid_shp_path=grid_shapefile_path,
        output_targets=output_targets,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
    )


if __name__ == "__main__":
    main()


# %%
