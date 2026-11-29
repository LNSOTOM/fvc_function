#%%
## all files (medium site)

"""
Batch downsamples and remaps structure classification rasters.

This script downsamples categorical annotation masks with majority-vote
resampling. For 10 cm model masks, the default path is direct 1 cm -> 10 cm
resampling from the original annotation mask. Avoid chaining 1 cm -> 5 cm
-> 10 cm for final 10 cm labels because majority vote is not associative:
two sequential votes can produce a different class than one vote over the
full 10 cm footprint.
"""
import os
from osgeo import gdal
import rasterio
import re 
from pathlib import Path 
import math
import numpy as np


def _env_str(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_float(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return float(default)
    return float(value)


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_class_labels(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return dict(default)

    labels = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"{name} entries must use NAME:VALUE, got {item!r}")
        label_name, label_value = item.split(":", 1)
        labels[label_name.strip()] = int(label_value.strip())
    if not labels:
        raise ValueError(f"{name} must define at least one NAME:VALUE pair")
    return labels


def _pretty_float(x, decimals=6, int_tol=1e-6):
    """Pretty-print floats for logs (trim trailing zeros, snap near-integers)."""
    try:
        xf = float(x)
    except Exception:
        return str(x)

    if math.isfinite(xf) and abs(xf - round(xf)) <= int_tol:
        return str(int(round(xf)))

    s = f"{xf:.{int(decimals)}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _pretty_tuple(values, decimals=6, int_tol=1e-6, wrap=False):
    s = ",".join(_pretty_float(v, decimals=decimals, int_tol=int_tol) for v in values)
    return f"({s})" if wrap else s


def find_reference_raster(reference_dir, tile_id):
    """Find matching reference tile by common naming conventions."""
    reference_dir = Path(reference_dir)
    candidates = [
        reference_dir / f"tiles_multispectral_{tile_id}.tif",
        reference_dir / f"tiles_multispectral_{tile_id}.dat",
        reference_dir / f"tiles_multispectral_{tile_id}.img",
        # Hyperspectral predictors may be GeoTIFF or ENVI (hdr + data).
        # NOTE: rasterio cannot open the ENVI .hdr directly; you must open the data file.
        reference_dir / f"tiles_hyperspectral_{tile_id}.tif",
        reference_dir / f"tiles_hyperspectral_{tile_id}.dat",
        reference_dir / f"tiles_hyperspectral_{tile_id}.img",
        reference_dir / f"mask_tiles_multispectral_{tile_id}.tif",
        reference_dir / f"mask_tiles_hyperspectral_{tile_id}.tif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _list_input_masks(input_dir: Path):
    """List mask rasters in a directory supporting multiple naming conventions."""
    patterns = [
        "mask_fvc_3072.*.tif",
        "mask_tiles_multispectral_*.tif",
        "mask_tiles_hyperspectral_*.tif",
        "*_tiles*_fvc_msavi.tif",
    ]
    files = []
    for pat in patterns:
        files.extend(input_dir.glob(pat))

    # De-duplicate while preserving determinism
    files = sorted({p.resolve(): p for p in files}.values())
    return files


def _extract_tile_id_from_mask_name(filename: str) -> str | None:
    """Extract the numeric tile id from supported mask filenames."""
    patterns = [
        r"^mask_fvc_3072\.(\d+)\.tif$",
        r"^mask_tiles_multispectral_(\d+)\.tif$",
        r"^mask_tiles_hyperspectral_(\d+)\.tif$",
        r"^.+_tiles(\d+)_fvc_msavi\.tif$",
    ]
    for pat in patterns:
        m = re.match(pat, filename)
        if m:
            return m.group(1)
    return None

def gdal_downsample_structure(
    input_raster,
    output_raster,
    target_resolution,
    crs,
    grid_feature=None,
    nodata=None,
    resampling_method="mode",
    remap_values=None,
    reference_raster=None,
    align_mode="preserve_origin",
    validate_grid=True,
    write_integer_stats=True,
):
    """
    Downsample a SINGLE structure classification raster using GDAL.
    Uses -tr to set a new target resolution.
    """
    output_dir = os.path.dirname(output_raster)
    os.makedirs(output_dir, exist_ok=True)

    if grid_feature is not None:
        geom = grid_feature.GetGeometryRef()
        minX, maxX, minY, maxY = geom.GetEnvelope()
        projWin = [minX, maxY, maxX, minY]
        clipped_raster = os.path.join(output_dir, "clipped_temp.tif")
        gdal.Translate(
            clipped_raster,
            input_raster,
            options=gdal.TranslateOptions(format="GTiff", outputType=gdal.GDT_Byte, projWin=projWin),
        )
        input_for_warp = clipped_raster
    else:
        input_for_warp = input_raster

    ds = gdal.Open(input_for_warp)
    if ds is None:
        raise FileNotFoundError(f"❌ Could not open {input_for_warp}")

    # Read nodata value and data type from source
    band = ds.GetRasterBand(1)
    nodata_val = band.GetNoDataValue()

    # Determine output data type and nodata handling.
    # For label rasters, `mode` (majority vote) should stay on integer outputs.
    # If nodata is negative (for example -1), Byte would clamp it to 0 and merge
    # nodata with class 0, so use signed Int8 in that case.
    resampling_method = str(resampling_method).lower()
    if resampling_method not in {"nearest", "mode"}:
        raise ValueError(f"Unsupported resampling_method={resampling_method!r}. Use 'nearest' or 'mode'.")

    if resampling_method == "mode":
        use_nodata_flag = True

        if nodata is None:
            if nodata_val is not None:
                nodata = int(nodata_val)
            else:
                # Common NoData convention for classification masks in this repo
                nodata = 255

        output_type = "Int8" if int(nodata) < 0 else "Byte"

        # If the source has an explicit nodata use it; otherwise treat NaN as nodata
        # so it doesn't participate in the majority vote.
        src_nodata = str(int(nodata_val)) if nodata_val is not None else "nan"
        dst_nodata = str(int(nodata))
        print(f"  📌 Resampling=mode (majority vote), NoData src={src_nodata}, dst={dst_nodata}")
    else:
        # `nearest` path: preserve existing behavior for NaN nodata rasters.
        if nodata_val is None:
            # Source uses NaN for nodata - keep as Float32 to preserve NaN
            output_type = "Float32"
            use_nodata_flag = False  # Don't specify nodata, let NaN be NaN
            src_nodata = None
            dst_nodata = None
            print("  📌 Source has NaN values, keeping Float32 to preserve NaN as NoData")
        else:
            # Source has explicit nodata value
            if nodata is None:
                nodata = int(nodata_val)
            output_type = "Int8" if int(nodata) < 0 else "Byte"
            use_nodata_flag = True
            src_nodata = str(int(nodata))
            dst_nodata = str(int(nodata))
            print(f"  📌 Using NoData value from source: {nodata}")

    gt = ds.GetGeoTransform()
    orig_left, orig_top = gt[0], gt[3]
    orig_right = orig_left + ds.RasterXSize * gt[1]
    orig_bottom = orig_top + ds.RasterYSize * gt[5]
    ds = None # Close

    def _expand_bounds_preserve_origin(left, bottom, right, top, res):
        """Expand bounds to an integer number of pixels while preserving origin.

        For 1cm -> 5cm downsampling, you typically want the 5cm grid to be a
        clean subset of the 1cm grid. That requires keeping the source origin
        (left/top) fixed, and expanding right/bottom as needed so width/height
        are integer multiples of `res`. This avoids the common “few pixels”
        shift introduced by target-aligned-pixels anchoring to a global grid.
        """
        res = float(res)
        if res <= 0:
            raise ValueError(f"target_resolution must be > 0, got {res}")

        width = float(right - left)
        height = float(top - bottom)
        snapped_width = math.ceil(width / res) * res
        snapped_height = math.ceil(height / res) * res

        snapped_right = float(left) + snapped_width
        snapped_bottom = float(top) - snapped_height
        return float(left), snapped_bottom, snapped_right, float(top)

    def _snap_bounds_to_resolution(left, bottom, right, top, res):
        """Snap bounds to a global resolution grid (gdalwarp -tap behavior)."""
        res = float(res)
        if res <= 0:
            raise ValueError(f"target_resolution must be > 0, got {res}")
        snapped_left = math.floor(left / res) * res
        snapped_bottom = math.floor(bottom / res) * res
        snapped_right = math.ceil(right / res) * res
        snapped_top = math.ceil(top / res) * res
        return snapped_left, snapped_bottom, snapped_right, snapped_top

    # Optional per-tile reference grid (e.g., FX10 predictor tile) for tighter alignment
    ref_left = ref_bottom = ref_right = ref_top = None
    out_width = out_height = None
    if reference_raster and os.path.exists(reference_raster):
        ref_ds = gdal.Open(reference_raster)
        if ref_ds is None:
            raise FileNotFoundError(f"❌ Could not open reference raster: {reference_raster}")
        ref_gt = ref_ds.GetGeoTransform()
        ref_left, ref_top = ref_gt[0], ref_gt[3]
        ref_right = ref_left + ref_ds.RasterXSize * ref_gt[1]
        ref_bottom = ref_top + ref_ds.RasterYSize * ref_gt[5]
        ref_res_x = abs(ref_gt[1])
        ref_res_y = abs(ref_gt[5])
        # When a reference is provided, ALWAYS match its grid exactly.
        out_width = ref_ds.RasterXSize
        out_height = ref_ds.RasterYSize
        if abs(ref_res_x - float(target_resolution)) > 1e-9 or abs(ref_res_y - float(target_resolution)) > 1e-9:
            print(
                f"  📌 Using reference grid resolution={_pretty_tuple((ref_res_x, ref_res_y), decimals=6)} "
                f"(overrides target_resolution={target_resolution})"
            )
        ref_ds = None

    # --- Warp (Python GDAL API) ---
    gdal_resample_alg = gdal.GRA_Mode if resampling_method == "mode" else gdal.GRA_NearestNeighbour
    creation_options = [
        "COMPRESS=LZW",
        # "PREDICTOR=2",
        "BIGTIFF=YES",
        "TILED=YES",
        "BLOCKXSIZE=256",
        "BLOCKYSIZE=256",
    ]

    output_type_norm = output_type.lower()
    if output_type_norm == "byte":
        gdal_output_type = gdal.GDT_Byte
    elif output_type_norm == "int8":
        if hasattr(gdal, "GDT_Int8"):
            gdal_output_type = gdal.GDT_Int8
        else:
            gdal_output_type = gdal.GDT_Byte
            creation_options.append("PIXELTYPE=SIGNEDBYTE")
    elif output_type_norm == "int16":
        gdal_output_type = gdal.GDT_Int16
    else:
        gdal_output_type = gdal.GDT_Float32

    warp_kwargs = {
        "format": "GTiff",
        "srcSRS": crs,
        "dstSRS": crs,
        "resampleAlg": gdal_resample_alg,
        "outputType": gdal_output_type,
        "creationOptions": creation_options,
    }

    align_mode_norm = str(align_mode).strip().lower()
    use_tap = align_mode_norm in {"tap", "targetalignedpixels", "target_aligned_pixels", "global"}
    if use_tap and ref_left is None:
        # Equivalent to gdalwarp -tap (may shift origin to a global grid)
        warp_kwargs["targetAlignedPixels"] = True

    # Target grid settings
    if ref_left is not None:
        warp_kwargs.update(
            {
                "outputBounds": (ref_left, ref_bottom, ref_right, ref_top),
                "width": int(out_width),
                "height": int(out_height),
            }
        )
        print(f"  📌 Aligning to reference tile: {reference_raster}")
    else:
        target_res = float(target_resolution)
        if use_tap:
            snapped_left, snapped_bottom, snapped_right, snapped_top = _snap_bounds_to_resolution(
                orig_left, orig_bottom, orig_right, orig_top, target_res
            )
            warp_kwargs.update(
                {
                    "xRes": target_res,
                    "yRes": target_res,
                    "outputBounds": (snapped_left, snapped_bottom, snapped_right, snapped_top),
                }
            )
            print(
                "  📌 Snapped output bounds to global target grid (-tap): "
                f"({snapped_left}, {snapped_bottom}, {snapped_right}, {snapped_top})"
            )
        else:
            # Preserve origin EXACTLY by fixing bounds and providing width/height.
            # This prevents GDAL from shifting the origin due to xRes/yRes rounding.
            width_m = float(orig_right - orig_left)
            height_m = float(orig_top - orig_bottom)
            out_width = int(math.ceil(width_m / target_res))
            out_height = int(math.ceil(height_m / target_res))
            snapped_left = float(orig_left)
            snapped_top = float(orig_top)
            snapped_right = snapped_left + out_width * target_res
            snapped_bottom = snapped_top - out_height * target_res
            warp_kwargs.update(
                {
                    "outputBounds": (snapped_left, snapped_bottom, snapped_right, snapped_top),
                    "width": out_width,
                    "height": out_height,
                }
            )
            print(
                "  📌 Preserve origin: "
                f"origin=({snapped_left}, {snapped_top}), size=({out_width}, {out_height}), res={target_res}"
            )

    if use_nodata_flag:
        src_nd = float("nan") if str(src_nodata).lower() == "nan" else float(src_nodata)
        dst_nd = float(dst_nodata)
        warp_kwargs.update({"srcNodata": src_nd, "dstNodata": dst_nd})

    direct_mode = False
    if resampling_method == "mode" and reference_raster and os.path.exists(reference_raster):
        with rasterio.open(input_for_warp) as source, rasterio.open(reference_raster) as reference:
            direct_mode = (
                source.crs == reference.crs == rasterio.crs.CRS.from_user_input(crs)
                and source.transform.b == source.transform.d == 0
                and reference.transform.b == reference.transform.d == 0
                and source.transform.a > 0 and source.transform.e < 0
                and reference.transform.a > 0 and reference.transform.e < 0
                and source.width % reference.width == 0
                and source.height % reference.height == 0
                and np.allclose(source.bounds, reference.bounds, atol=1e-9, rtol=0)
                and source.nodata is not None
                and source.nodata == nodata
            )
            reference_transform = reference.transform.to_gdal()
            reference_projection = reference.crs.to_wkt()

    if direct_mode:
        # Warp transforms can cross an exact pixel boundary by numerical noise.
        # RasterIO mode uses exact integer blocks when no reprojection is needed.
        result = gdal.Translate(
            output_raster,
            input_for_warp,
            options=gdal.TranslateOptions(
                format="GTiff",
                width=int(out_width),
                height=int(out_height),
                resampleAlg="mode",
                outputType=gdal_output_type,
                creationOptions=creation_options,
            ),
        )
        if result is None:
            raise RuntimeError(f"gdal.Translate failed for {input_raster}")
        result.SetGeoTransform(reference_transform)
        result.SetProjection(reference_projection)
        result = None
        print("  Exact aligned integer-block majority vote (no warp transform).")
    else:
        warp_opts = gdal.WarpOptions(**warp_kwargs)
        warp_result = gdal.Warp(destNameOrDestDS=output_raster, srcDSOrSrcDSTab=input_for_warp, options=warp_opts)
        if warp_result is None:
            raise RuntimeError(f"❌ gdal.Warp failed for {input_raster}")
        warp_result = None  # close

    if write_integer_stats:
        # QGIS sometimes prints min/max with many decimals even for integer rasters.
        # Writing explicit integer STATISTICS_* tags often makes the UI show clean 0/1/2.
        try:
            with rasterio.open(output_raster, "r+") as ds:
                dtype = ds.dtypes[0]
                if dtype.startswith(("uint", "int")):
                    arr = ds.read(1, masked=True)
                    if arr.count() > 0:
                        mn = float(arr.min())
                        mx = float(arr.max())
                        if abs(mn - round(mn)) <= 1e-6 and abs(mx - round(mx)) <= 1e-6:
                            mn_i = int(round(mn))
                            mx_i = int(round(mx))
                            ds.update_tags(1, STATISTICS_MINIMUM=str(mn_i), STATISTICS_MAXIMUM=str(mx_i))
        except Exception:
            # Non-fatal: statistics tags are just for nicer display in GIS.
            pass

    if validate_grid and reference_raster and os.path.exists(reference_raster):
        # Safeguard: ensure output grid exactly matches the reference grid.
        # Use a small tolerance for float representation of transforms.
        with rasterio.open(output_raster) as out_ds, rasterio.open(reference_raster) as ref_ds:
            out_w, out_h = out_ds.width, out_ds.height
            ref_w, ref_h = ref_ds.width, ref_ds.height
            out_t = out_ds.transform
            ref_t = ref_ds.transform

            print("  🔎 Grid validation (output vs reference)")
            print(f"     output width/height: {out_w} x {out_h}")
            print(f"     output transform: {_pretty_tuple(tuple(out_t), decimals=0)}")
            print(f"     reference width/height: {ref_w} x {ref_h}")
            print(f"     reference transform: {_pretty_tuple(tuple(ref_t), decimals=0)}")

            assert (out_w, out_h) == (ref_w, ref_h), (
                f"❌ Grid mismatch: output size {(out_w, out_h)} != reference size {(ref_w, ref_h)}\n"
                f"   output={output_raster}\n   reference={reference_raster}"
            )

            tol = 1e-9
            out_coeffs = tuple(out_t)
            ref_coeffs = tuple(ref_t)
            max_abs = max(abs(a - b) for a, b in zip(out_coeffs, ref_coeffs))
            assert max_abs <= tol, (
                "❌ Grid mismatch: output transform != reference transform\n"
                f"   max_abs_diff={max_abs} (tol={tol})\n"
                f"   output={tuple(out_t)}\n   reference={tuple(ref_t)}\n"
                f"   output={output_raster}\n   reference={reference_raster}"
            )

    with rasterio.open(output_raster) as out_ds:
        out_shape = (out_ds.height, out_ds.width)
    print(f"  ✅ Downsampled raster saved to: {output_raster}")
    print(f"  📐 Output dimensions: {out_shape}")

    if remap_values and use_nodata_flag:
        try:
            with rasterio.open(output_raster, "r+") as dst:
                band = dst.read(1)
                band_remapped = band.copy()
                for src_val, dst_val in remap_values.items():
                    band_remapped[band == src_val] = dst_val
                band_remapped[band == nodata] = nodata # Ensure nodata stays nodata
                dst.write(band_remapped, 1)
                dst.nodata = nodata
            print(f"  ✅ Applied remap: {remap_values}")
        except Exception as e:
            print(f"  ❌ Failed to remap values for {output_raster}: {e}")
            raise

    if grid_feature is not None and os.path.exists(clipped_raster):
        os.remove(clipped_raster)
        print("  🧹 Removed temporary clip file.")


def batch_downsample_and_remap(
    input_dir,
    output_dir,
    target_resolution,
    crs,
    remap_values,
    grid_feature=None,
    reference_dir=None,
    resampling_method="mode",
    validate_grid=True,
    write_integer_stats=True,
    output_prefix="mask_tiles_multispectral",
    require_reference=False,
):
    """
    Finds all mask files in input_dir and runs gdal_downsample_structure on them.
    """
    print(f"Scanning for masks in: {input_dir}")
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_files = _list_input_masks(input_dir)
    
    if not mask_files:
        print(
            "🚨 No mask files found matching any of: "
            "mask_fvc_3072.*.tif | mask_tiles_multispectral_*.tif | mask_tiles_hyperspectral_*.tif "
            "| *_tilesN_fvc_msavi.tif "
            f"in {input_dir}"
        )
        return

    print(f"Found {len(mask_files)} mask files to process.")
    print("=" * 60)

    processed_count = 0
    failed_count = 0

    output_prefix = str(output_prefix).strip()
    if not output_prefix:
        raise ValueError("output_prefix must be a non-empty string")

    for input_path in sorted(mask_files):
        tile_id = _extract_tile_id_from_mask_name(input_path.name)
        if tile_id is None:
            print(f"⚠️ Skipping: Could not extract tile ID from {input_path.name}")
            failed_count += 1
            continue

        print(f"\n🔄 Processing Tile ID: {tile_id} (File: {input_path.name})")

        output_name = f"{output_prefix}_{tile_id}.tif"
        output_path = output_dir / output_name

        reference_raster = None
        if reference_dir:
            reference_path = find_reference_raster(reference_dir, tile_id)
            if reference_path is not None:
                reference_raster = str(reference_path)
            else:
                message = f"Reference not found for tile {tile_id} in {reference_dir}"
                if require_reference:
                    print(f"  ❌ {message}")
                    failed_count += 1
                    continue
                print(f"  ⚠️ {message}, using source extent")

        try:
            gdal_downsample_structure(
                input_raster=str(input_path),
                output_raster=str(output_path),
                target_resolution=target_resolution,
                crs=crs,
                grid_feature=grid_feature,
                nodata=None,  # Auto-detect from source
                resampling_method=resampling_method,
                remap_values=remap_values,
                reference_raster=reference_raster,
                validate_grid=validate_grid,
                write_integer_stats=write_integer_stats,
            )
            processed_count += 1
        except Exception as e:
            print(f"❌ FAILED for Tile ID: {tile_id}")
            print(f"   Error: {e}")
            failed_count += 1

    print("\n" + "=" * 60)
    print("📊 Batch Processing Summary:")
    print(f"   ✅ Successfully processed: {processed_count}")
    print(f"   ❌ Failed: {failed_count}")
    print(f"   📂 Output directory: {output_dir}")
    print(f"   📊 Raster values: {remap_values}; NoData auto-detected from source")

# --- Configuration ---

# == Medium site (DD0001) ==
SITE_NAME = _env_str("SITE_NAME", "DD0001_Medium")

DEFAULT_1CM_MASK_DIR = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/"
    "tiles_3072/mask_fvc_noshadow/annotation_raster_1cm_clean"
)
DEFAULT_10CM_DIRECT_OUTPUT_DIR = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/"
    "tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_1cm_304px"
)
LEGACY_10CM_FROM_5CM_DIR = (
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/"
    "tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_304px"
)
DEFAULT_COMPARISON_CLASS_LABELS = {"BE": 0, "PV": 2, "NPV": 1}

input_dir = _env_str(
    "INPUT_DIR",
    DEFAULT_1CM_MASK_DIR,
)
output_dir = _env_str(
    "OUTPUT_DIR",
    DEFAULT_10CM_DIRECT_OUTPUT_DIR,
)


# --- Shared Settings --- MULTISPEC
# target_resolution = 0.05 # This is 5cm
# crs = "EPSG:7854" # GDA2020 / MGA zone 54
# grid_feature = None # No clipping
# value_remap = None  # No remapping
# reference_dir = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
# resampling_method = "mode"  # majority vote for labels (vs "nearest")
# output_prefix = "mask_tiles_multispectral"


# --- Shared Settings ---
target_resolution = _env_float("TARGET_RESOLUTION", 0.1) # This is 10cm by default
crs = _env_str("CRS", "EPSG:7854") # GDA2020 / MGA zone 54
grid_feature = None # No clipping
value_remap = None  # No remapping
reference_dir = _env_str(
    "REFERENCE_DIR",
    "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_304px",
)

# --- Shared Settings --- FX17
# target_resolution = 0.1 # This is 10cm
# crs = "EPSG:7854" # GDA2020 / MGA zone 54
# grid_feature = None # No clipping
# value_remap = None  # No remapping
# reference_dir = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px"
# resampling_method = "mode"  # majority vote for labels (vs "nearest")
# output_prefix = "mask_tiles_hyperspectral"

# target_resolution = _env_float("TARGET_RESOLUTION", 0.1) # This is 10cm
# crs = _env_str("CRS", "EPSG:7854") # GDA2020 / MGA zone 54
# grid_feature = None # No clipping
# value_remap = None  # No remapping
# reference_dir = _env_str(
#     "REFERENCE_DIR",
#     "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px"
# )
resampling_method = _env_str("RESAMPLING_METHOD", "mode")  # majority vote for labels (vs "nearest")
output_prefix = _env_str("OUTPUT_PREFIX", "mask_tiles_multispectral")
validate_grid = _env_bool("VALIDATE_GRID", True)
write_integer_stats = _env_bool("WRITE_INTEGER_STATS", True)
require_reference = _env_bool("REQUIRE_REFERENCE", False)
chained_comparison_dir = _env_str("CHAINED_COMPARISON_DIR", LEGACY_10CM_FROM_5CM_DIR)
comparison_class_labels = _env_class_labels("COMPARISON_CLASS_LABELS", DEFAULT_COMPARISON_CLASS_LABELS)
write_disagreement_maps = _env_bool("WRITE_DISAGREEMENT_MAPS", True)
disagreement_map_dir = _env_str("DISAGREEMENT_MAP_DIR", str(Path(output_dir) / "disagreement_vs_chained"))


# --- Run Batch Processing ---
print(f"--- Starting Batch Job for Site: {SITE_NAME} ---")
print("Downsampling rationale: generating 10cm masks directly from 1cm annotations with majority vote.")
print("This avoids compounded/non-associative votes from a chained 1cm -> 5cm -> 10cm workflow.")
batch_downsample_and_remap(
    input_dir,
    output_dir,
    target_resolution,
    crs,
    remap_values=value_remap,
    grid_feature=grid_feature,
    reference_dir=reference_dir,
    resampling_method=resampling_method,
    validate_grid=validate_grid,
    write_integer_stats=write_integer_stats,
    output_prefix=output_prefix,
    require_reference=require_reference,
)

#%%
def post_check_alignment(output_dir, reference_dir, target_resolution, output_prefix, max_checks=5):
    """Small post-check: compare output tile alignment against FX10 reference tiles."""
    print("\n--- Post-check: output vs reference alignment ---")

    output_files = sorted(Path(output_dir).glob(f"{output_prefix}_*.tif"))
    if not output_files:
        print("No output files found for post-check.")
        return

    tile_id_re = re.compile(r"(\d+)")
    checked = 0

    for out_path in output_files:
        if checked >= max_checks:
            break

        match = tile_id_re.search(out_path.name)
        if not match:
            continue

        tile_id = match.group(1)
        
        ref_path = find_reference_raster(reference_dir, tile_id)
   
        if ref_path is None:
            print(f"  ⚠️ Tile {tile_id}: reference not found")
            continue

        with rasterio.open(out_path) as out_ds, rasterio.open(ref_path) as ref_ds:
            ref_res = abs(ref_ds.transform.a)
            dx = out_ds.transform.c - ref_ds.transform.c
            dy = out_ds.transform.f - ref_ds.transform.f

            d_left = out_ds.bounds.left - ref_ds.bounds.left
            d_bottom = out_ds.bounds.bottom - ref_ds.bounds.bottom
            d_right = out_ds.bounds.right - ref_ds.bounds.right
            d_top = out_ds.bounds.top - ref_ds.bounds.top

            px_dx = dx / ref_res
            px_dy = dy / ref_res

            print(
                f"  Tile {tile_id}: "
                f"origin_offset=({px_dx:.4f}px, {px_dy:.4f}px), "
                f"bounds_delta=({d_left:.6f}, {d_bottom:.6f}, {d_right:.6f}, {d_top:.6f})"
            )

        checked += 1

    if checked == 0:
        print("No comparable output/reference tile pairs found.")


if _env_bool("RUN_POST_CHECK", True):
    post_check_alignment(
        output_dir=output_dir,
        reference_dir=reference_dir,
        target_resolution=target_resolution,
        output_prefix=output_prefix,
        max_checks=int(_env_float("POST_CHECK_MAX", 5)),
    )

#%%
def compare_direct_vs_chained_outputs(
    direct_dir,
    chained_dir,
    output_prefix,
    max_checks=5,
    class_labels=None,
    write_disagreement_maps=False,
    disagreement_map_dir=None,
    fallback_nodata_values=(255, -1),
):
    """Compare direct 1cm->10cm labels against chained 5cm->10cm labels.

    Report the reviewer-facing metrics needed to decide whether sequential
    resampling materially changes the final 10cm masks:
      * pixel agreement (%)
      * class-wise IoU for BE, PV, NPV
      * class proportions (%) for direct vs chained masks
      * optional spatial disagreement maps
    """
    direct_dir = Path(direct_dir)
    chained_dir = Path(chained_dir)
    class_labels = dict(class_labels or DEFAULT_COMPARISON_CLASS_LABELS)
    if write_disagreement_maps:
        disagreement_map_dir = Path(disagreement_map_dir or (direct_dir / "disagreement_vs_chained"))
        disagreement_map_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Post-check: direct 1cm->10cm vs chained 5cm->10cm masks ---")
    print("Decision metrics: pixel agreement, class-wise IoU, class proportions, disagreement maps.")
    print(f"Class labels: {class_labels}")
    if direct_dir.resolve() == chained_dir.resolve():
        print("Direct and chained comparison directories are the same; skipping comparison.")
        return
    if not chained_dir.exists():
        print(f"Chained comparison directory does not exist: {chained_dir}")
        return

    direct_files = sorted(direct_dir.glob(f"{output_prefix}_*.tif"))
    if not direct_files:
        print(f"No direct output files found in: {direct_dir}")
        return

    compared = 0
    total_valid = 0
    total_agree = 0
    class_totals = {
        name: {"intersection": 0, "union": 0, "direct_count": 0, "chained_count": 0}
        for name in class_labels
    }

    for direct_path in direct_files:
        if compared >= max_checks:
            break

        chained_path = chained_dir / direct_path.name
        if not chained_path.exists():
            print(f"  ⚠️ Missing chained match for {direct_path.name}")
            continue

        with rasterio.open(direct_path) as direct_ds, rasterio.open(chained_path) as chained_ds:
            if (direct_ds.width, direct_ds.height) != (chained_ds.width, chained_ds.height):
                print(
                    f"  ⚠️ Shape mismatch for {direct_path.name}: "
                    f"direct={(direct_ds.width, direct_ds.height)} chained={(chained_ds.width, chained_ds.height)}"
                )
                continue

            max_transform_diff = max(
                abs(a - b) for a, b in zip(tuple(direct_ds.transform), tuple(chained_ds.transform))
            )
            if max_transform_diff > 1e-9:
                print(
                    f"  ⚠️ Transform mismatch for {direct_path.name}: "
                    f"max_abs_diff={max_transform_diff:.12g}"
                )
                continue

            direct = direct_ds.read(1)
            chained = chained_ds.read(1)
            nodata_values = set(fallback_nodata_values)
            if direct_ds.nodata is not None:
                nodata_values.add(direct_ds.nodata)
            if chained_ds.nodata is not None:
                nodata_values.add(chained_ds.nodata)

            valid = np.ones(direct.shape, dtype=bool)
            for nodata_value in nodata_values:
                valid &= direct != nodata_value
                valid &= chained != nodata_value

            valid_count = int(valid.sum())
            agreement = valid & (direct == chained)
            agree_count = int(agreement.sum())
            disagreement = valid & (direct != chained)
            different_count = int(disagreement.sum())
            agreement_pct = (agree_count / valid_count * 100) if valid_count else 0.0

            print(
                f"  {direct_path.name}: pixel_agreement={agreement_pct:.3f}% "
                f"({agree_count:,}/{valid_count:,}); disagreement_pixels={different_count:,}"
            )

            for class_name, class_value in class_labels.items():
                direct_class = valid & (direct == class_value)
                chained_class = valid & (chained == class_value)
                intersection = int((direct_class & chained_class).sum())
                union = int((direct_class | chained_class).sum())
                direct_count = int(direct_class.sum())
                chained_count = int(chained_class.sum())
                iou_pct = (intersection / union * 100) if union else 100.0
                direct_pct = (direct_count / valid_count * 100) if valid_count else 0.0
                chained_pct = (chained_count / valid_count * 100) if valid_count else 0.0
                delta_pct = chained_pct - direct_pct

                class_totals[class_name]["intersection"] += intersection
                class_totals[class_name]["union"] += union
                class_totals[class_name]["direct_count"] += direct_count
                class_totals[class_name]["chained_count"] += chained_count

                print(
                    f"     {class_name}: IoU={iou_pct:.3f}%, "
                    f"direct_prop={direct_pct:.3f}%, chained_prop={chained_pct:.3f}%, "
                    f"chained_minus_direct={delta_pct:+.3f} pp"
                )

            if write_disagreement_maps:
                disagreement_profile = direct_ds.profile.copy()
                disagreement_profile.update(
                    dtype="uint8",
                    count=1,
                    nodata=255,
                    compress="lzw",
                    tiled=True,
                    blockxsize=min(256, direct_ds.width),
                    blockysize=min(256, direct_ds.height),
                )
                disagreement_map = np.full(direct.shape, 255, dtype=np.uint8)
                disagreement_map[valid & (direct == chained)] = 0
                disagreement_map[disagreement] = 1
                disagreement_path = disagreement_map_dir / direct_path.name.replace(".tif", "_direct_vs_chained_disagreement.tif")
                with rasterio.open(disagreement_path, "w", **disagreement_profile) as dst:
                    dst.write(disagreement_map, 1)
                    dst.update_tags(1, legend="0=agreement, 1=disagreement, 255=nodata")
                print(f"     disagreement_map={disagreement_path}")

            total_valid += valid_count
            total_agree += agree_count
            compared += 1

    if compared == 0:
        print("No comparable direct/chained mask pairs found.")
        return

    total_agreement_pct = (total_agree / total_valid * 100) if total_valid else 0.0
    total_different = total_valid - total_agree
    total_disagreement_pct = (total_different / total_valid * 100) if total_valid else 0.0
    print(
        f"Compared {compared} tile(s): pixel_agreement={total_agreement_pct:.3f}% "
        f"({total_agree:,}/{total_valid:,}); disagreement={total_disagreement_pct:.3f}% "
        f"({total_different:,} pixels)."
    )
    print("Aggregate class-wise comparison:")
    for class_name, stats in class_totals.items():
        intersection = stats["intersection"]
        union = stats["union"]
        direct_count = stats["direct_count"]
        chained_count = stats["chained_count"]
        iou_pct = (intersection / union * 100) if union else 100.0
        direct_pct = (direct_count / total_valid * 100) if total_valid else 0.0
        chained_pct = (chained_count / total_valid * 100) if total_valid else 0.0
        delta_pct = chained_pct - direct_pct
        print(
            f"  {class_name}: IoU={iou_pct:.3f}%, "
            f"direct_prop={direct_pct:.3f}%, chained_prop={chained_pct:.3f}%, "
            f"chained_minus_direct={delta_pct:+.3f} pp"
        )
    print(
        "Interpretation: use these metrics to decide whether the chained workflow has a material effect. "
        "Low pixel agreement, low class IoU, or systematic class-proportion shifts indicate that the "
        "sequential majority vote is changing the labels. Disagreement maps show where those changes occur."
    )


if _env_bool("RUN_CHAINED_COMPARISON", True):
    compare_direct_vs_chained_outputs(
        direct_dir=output_dir,
        chained_dir=chained_comparison_dir,
        output_prefix=output_prefix,
        max_checks=int(_env_float("CHAINED_COMPARISON_MAX", 5)),
        class_labels=comparison_class_labels,
        write_disagreement_maps=write_disagreement_maps,
        disagreement_map_dir=disagreement_map_dir,
    )

#%%
### 🔍 Validate output (optional)
# print("\n--- Validating first output file (if exists) ---")
# try:
#     first_output = next(Path(output_dir).glob("mask_fvc_3072.*.tif"))
#     print(f"Checking: {first_output}")
#     with rasterio.open(first_output) as src:
#         print(f"Width: {src.width}")
#         print(f"Height: {src.height}")
#         print(f"CRS: {src.crs}")
#         print(f"NoData: {src.nodata}")
#         unique_vals = sorted(list(set(src.read(1).flatten())))
#         print(f"Unique values: {unique_vals}")
#         print("Legend: 64=Forb, 65=Woody debris/stem, 66=Grass, 67=Shrub, 68=Mallee, 255=NoData")
# except StopIteration:
#     print("No output files found to validate.")
# except Exception as e:
#     print(f"Could not validate output file: {e}")
# %%
# Ad-hoc offset check (optional) — keep disabled during batch runs.
if False:
    import rasterio
    from pathlib import Path

    a = Path('/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/mask_fvc_3072.109.tif')
    bs = [
        Path('/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_5cm_mode_multispec/mask_fvc_3072.109.tif'),
        Path('/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_5cm_nearest_multispec/mask_fvc_3072.109.tif'),
        Path('/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_10cm_modeMath_fx10/mask_fvc_3072.109.tif'),
    ]

    if not a.exists():
        raise SystemExit(f"Missing A: {a}")

    with rasterio.open(a) as A:
        print('A:', a)
        print('  res:', A.res)
        print('  origin (c,f):', (A.transform.c, A.transform.f))
        print('  bounds:', A.bounds)

        for b in bs:
            if not b.exists():
                print('\nB missing:', b)
                continue
            with rasterio.open(b) as B:
                dx = B.transform.c - A.transform.c
                dy = B.transform.f - A.transform.f
                print('\nB:', b)
                print('  res:', B.res)
                print('  origin (c,f):', (B.transform.c, B.transform.f))
                print('  bounds:', B.bounds)
                print('  origin delta (map units):', (dx, dy))
                print('  origin delta (A pixels):', (dx / A.res[0], dy / A.res[1]))
# %%
