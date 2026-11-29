#%%
## PHASE 1_Image Processing
#STEP 2
# Step 2_2: Split orthomosaic raster to 3072x3072 px --> 10m x 10m (option b)
######### to get raster multispectral with annotated grid
from concurrent.futures import ThreadPoolExecutor
import os
from osgeo import gdal, ogr, osr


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

    # Append copied spectral blocks near the end.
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


def _default_output_prefix(input_kind: str) -> str:
    # Naming convention:
    # - multispectral GeoTIFF tiles: tiles_multispectral_<id>.tif
    # - hyperspectral ENVI tiles: tiles_hyperspectral_<id>.(dat/hdr) (and optional .tif)
    return "tiles_hyperspectral" if str(input_kind).upper() == "ENVI" else "tiles_multispectral"


def _envi_extension_from_input(input_raster_path: str) -> str:
    ext = os.path.splitext(str(input_raster_path))[1].lower()
    if ext in {".dat", ".bsq", ".bil", ".bip"}:
        return ext
    return ".dat"

def clip_raster_by_annotated_grid_multi(
    input_raster_path,
    grid_shp_path,
    output_targets,
    grid_id_field,
    annotated_field,
    annotated_value,
    output_prefix=None,
):
    """Clip a raster by annotated grid features, writing multiple output formats.

    output_targets: list of dicts like:
      {"folder": "/path/out", "format": "ENVI", "envi_interleave": "BSQ"}
      {"folder": "/path/out", "format": "GTiff"}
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

    input_kind = _detect_input_raster_kind(input_raster_path)
    prefix = str(output_prefix).strip() if output_prefix else _default_output_prefix(input_kind)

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
            envi_interleave = target.get("envi_interleave", "BSQ")
            output_type = _parse_output_type(target.get("output_type"))

            if fmt == "ENVI":
                # ENVI driver writes a pair: <name>.dat + <name>.hdr
                envi_ext = str(target.get("envi_extension", ".dat")).strip().lower()
                if not envi_ext.startswith("."):
                    envi_ext = f".{envi_ext}"
                output_raster_path = os.path.join(folder, f"{prefix}_{grid_id}{envi_ext}")
            else:
                output_raster_path = os.path.join(folder, f"{prefix}_{grid_id}.tif")

            clip_raster_feature(
                input_raster_path,
                grid_feature,
                output_raster_path,
                output_format=fmt,
                envi_interleave=envi_interleave,
                projwin_srs_wkt=projwin_srs_wkt,
                forced_output_type=output_type,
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
    output_prefix=None,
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
        output_prefix=output_prefix,
    )

def clip_raster_feature(
    input_raster_path,
    grid_feature,
    output_path,
    output_format="GTiff",
    envi_interleave="BSQ",
    projwin_srs_wkt=None,
    forced_output_type=None,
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

    translate_options = gdal.TranslateOptions(
        format="ENVI" if output_format_u == "ENVI" else "GTiff",
        outputType=out_type,
        projWin=[minX, maxY, maxX, minY],
        projWinSRS=projwin_srs_wkt,
        creationOptions=creation_options,
    )

    # Perform the clip and save the output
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
        }
        blocks = _read_envi_header_blocks(src_hdr_path, spectral_keys)
        _replace_or_append_envi_header_blocks(dst_hdr_path, blocks)




if __name__ == "__main__":
    # Example usage (kept for reference). Adjust paths as needed.
    input_raster_path = "/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif"
    grid_shapefile_path = (
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/"
        "annotations/gridding/grid_annotation_hyspecFX10_3072.shp"
    )
    output_raster_folder_tif = (
        "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/"
        "multispec/res_05/raw/tiles_multispectral_int16"
    )

    
    # site2_1 - supersite - DD0013 [LOW/MEDIUM] DONE
    # input_raster_path = '/data/calperumResearch/site2_2_DD0013/imagery/multispec/res_05/20240310_SASMDD0013_multispec_ortho_05_subset_cog.tif'
    # grid_shapefile_path = (
    #     '/data/calperumResearch/site2_2_DD0013/imagery/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_hyspecFX10_3072.shp'
    # )
    # output_raster_folder_tif = (
    #     '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral'
    # )


    # Optional: set this if you want ENVI outputs when the input is ENVI.
    output_raster_folder_envi = None

    grid_id_field = "id"
    annotated_field = "annotated"
    annotated_value = 1

    # Output logic:
    # - If input is GeoTIFF: write GeoTIFF only.
    # - If input is ENVI: write ENVI (same extension) + GeoTIFF.
    input_kind = _detect_input_raster_kind(input_raster_path)
    output_targets = []
    if input_kind == "ENVI" and output_raster_folder_envi:
        output_targets.append(
            {
                "folder": output_raster_folder_envi,
                "format": "ENVI",
                "envi_interleave": "BSQ",
                "envi_extension": _envi_extension_from_input(input_raster_path),
            }
        )

    output_targets.append(
        {
            "folder": output_raster_folder_tif,
            "format": "GTiff",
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


# %%
