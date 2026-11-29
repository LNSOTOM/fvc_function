"""Export fixed-size image+mask pairs to disk, keeping naming conventions.

This script reads rasters (any size, e.g., 3072x3072 or already 256x256),
center-crops/pads them to a fixed patch size (default 256), and writes
cropped outputs while preserving the filename convention.

- images: tiles_hyperspectral_<id>.tif/.dat or tiles_multispectral_<id>.tif/.dat
- masks:  mask_tiles_hyperspectral_<id>.tif / mask_tiles_multispectral_<id>.tif

Inputs can be GeoTIFF (e.g., multispectral .tif) or ENVI rasters (e.g., hyperspectral .dat
with a matching .hdr next to it). By default, outputs are GeoTIFF. Image outputs can also be
written as ENVI `.dat/.hdr` while preserving source spectral metadata.

Cropping is center-crop. Padding is symmetric with constant values.

Tip:
    If you train/validate directly from these already-exported 256×256 outputs,
    you can disable any additional runtime crop/pad in the dataloader by setting
    `PATCH_SIZE=0` (or a negative value).

Usage example:
  python export_256_pairs.py \
    --image-dir /path/to/images \
    --mask-dir /path/to/masks \
    --out-image-dir /path/to/out_images \
    --out-mask-dir /path/to/out_masks

"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np
import rasterio
from rasterio.windows import Window

try:
    from osgeo import gdal
except Exception:
    gdal = None


_ENVI_EXCLUDED_HEADER_KEYS = {
    "description",
    "samples",
    "lines",
    "bands",
    "header offset",
    "file type",
    "data type",
    "interleave",
    "byte order",
    "map info",
    "coordinate system string",
}


def _extract_tile_id(stem: str) -> Optional[int]:
    """Extract trailing integer id from a filename stem."""
    # e.g. tiles_hyperspectral_9944 -> 9944
    digits = []
    for ch in reversed(stem):
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if not digits:
        return None
    return int("".join(reversed(digits)))


def _infer_pair_from_image_name(image_filename: str):
    """Infer (sensor_token, prefix, tile_id).

    sensor_token is one of: 'tiles_hyperspectral_' or 'tiles_multispectral_'
    prefix is anything before the token (e.g., 'aug')
    """
    stem = os.path.splitext(image_filename)[0]
    if "tiles_hyperspectral_" in stem:
        prefix, tail = stem.split("tiles_hyperspectral_", 1)
        tile_id = _extract_tile_id(tail)
        return "hyperspectral", prefix, tile_id
    if "tiles_multispectral_" in stem:
        prefix, tail = stem.split("tiles_multispectral_", 1)
        tile_id = _extract_tile_id(tail)
        return "multispectral", prefix, tile_id
    return None, None, None


def _find_existing_mask_path(mask_dir: str, sensor: str, prefix: str, tile_id: int) -> Optional[str]:
    """Find a mask file in mask_dir for a given (sensor, prefix, tile_id).

    Prefers .tif masks, but will fall back to .dat if needed.
    """
    base = f"{prefix}mask_tiles_{sensor}_{tile_id}"
    candidates = [
        os.path.join(mask_dir, base + ".tif"),
        os.path.join(mask_dir, base + ".tiff"),
        os.path.join(mask_dir, base + ".dat"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _dtype_safe_fill_value(dtype, desired_value):
    """Return a fill/nodata value representable by dtype.

    - Keeps floats as floats.
    - Clips integer values into dtype range.
    """
    np_dtype = np.dtype(dtype)
    if np.issubdtype(np_dtype, np.floating):
        return float(desired_value)

    if np.issubdtype(np_dtype, np.integer):
        info = np.iinfo(np_dtype)
        value_int = int(desired_value)
        if value_int < info.min:
            return int(info.min)
        if value_int > info.max:
            return int(info.max)
        return value_int

    # Fallback: let numpy try casting
    return np_dtype.type(desired_value)


def _detect_raster_kind(path: str) -> str:
    ext = os.path.splitext(str(path))[1].lower()
    if ext in {".dat", ".bsq", ".bil", ".bip", ".hdr", ".img"}:
        return "ENVI"
    return "GTiff"


def _default_extension_for_driver(driver_name: str, source_path: str) -> str:
    driver_upper = str(driver_name).strip().upper()
    if driver_upper == "ENVI":
        src_ext = os.path.splitext(str(source_path))[1].lower()
        return src_ext if src_ext in {".dat", ".bsq", ".bil", ".bip", ".img"} else ".dat"
    return ".tif"


def _envi_hdr_path_for_raster(path: str) -> str:
    root, ext = os.path.splitext(str(path))
    if ext.lower() == ".hdr":
        return str(path)
    return root + ".hdr"


def _read_envi_header_blocks(hdr_path: str, keys_lower: Optional[set[str]] = None) -> dict[str, str]:
    try:
        with open(hdr_path, "r", encoding="utf-8", errors="ignore") as handle:
            lines = handle.readlines()
    except Exception:
        return {}

    blocks: dict[str, str] = {}
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        if "=" not in line:
            idx += 1
            continue
        key, rest = line.split("=", 1)
        key_lower = key.strip().lower()
        if keys_lower is not None and key_lower not in keys_lower:
            idx += 1
            continue

        block_lines = [line]
        if "{" in rest and "}" not in rest:
            idx += 1
            while idx < total:
                block_lines.append(lines[idx])
                if "}" in lines[idx]:
                    break
                idx += 1
        blocks[key_lower] = "".join(block_lines)
        idx += 1
    return blocks


def _replace_or_append_envi_header_blocks(dst_hdr_path: str, blocks_by_key_lower: dict[str, str]) -> None:
    if not blocks_by_key_lower:
        return

    try:
        with open(dst_hdr_path, "r", encoding="utf-8", errors="ignore") as handle:
            dst_lines = handle.readlines()
    except Exception:
        return

    keys_lower = set(blocks_by_key_lower.keys())
    new_lines = []
    idx = 0
    total = len(dst_lines)
    while idx < total:
        line = dst_lines[idx]
        if "=" not in line:
            new_lines.append(line)
            idx += 1
            continue
        key, rest = line.split("=", 1)
        key_lower = key.strip().lower()
        if key_lower not in keys_lower:
            new_lines.append(line)
            idx += 1
            continue
        if "{" in rest and "}" not in rest:
            idx += 1
            while idx < total:
                if "}" in dst_lines[idx]:
                    idx += 1
                    break
                idx += 1
        else:
            idx += 1

    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] = new_lines[-1] + "\n"
    new_lines.append("\n")
    for block in blocks_by_key_lower.values():
        if block and not block.endswith("\n"):
            block = block + "\n"
        new_lines.append(block)

    try:
        with open(dst_hdr_path, "w", encoding="utf-8") as handle:
            handle.writelines(new_lines)
    except Exception:
        return


def _copy_tags_all_namespaces(src, dst, band_index: Optional[int] = None) -> None:
    try:
        namespaces = list(src.tag_namespaces())
    except Exception:
        namespaces = []
    namespaces = [ns for ns in namespaces if ns is not None]
    if "" not in namespaces:
        namespaces = [""] + namespaces

    for ns in namespaces:
        try:
            tags = src.tags(band_index, ns=ns) if band_index is not None else src.tags(ns=ns)
        except Exception:
            continue
        if not tags:
            continue
        try:
            if ns == "":
                if band_index is not None:
                    dst.update_tags(band_index, **tags)
                else:
                    dst.update_tags(**tags)
            else:
                if band_index is not None:
                    dst.update_tags(band_index, ns=ns, **tags)
                else:
                    dst.update_tags(ns=ns, **tags)
        except Exception:
            continue


def _copy_rasterio_metadata(src, dst) -> None:
    _copy_tags_all_namespaces(src, dst)
    try:
        descriptions = list(src.descriptions or [])
    except Exception:
        descriptions = []
    for idx, desc in enumerate(descriptions, start=1):
        if desc:
            try:
                dst.set_band_description(idx, desc)
            except Exception:
                pass
    for idx in range(1, src.count + 1):
        _copy_tags_all_namespaces(src, dst, band_index=idx)


def _resolve_band_descriptions(src) -> list[str]:
    descriptions = [desc if desc is not None else "" for desc in (src.descriptions or ())]
    if any(desc.strip() for desc in descriptions):
        return descriptions

    dataset_tags = src.tags()
    resolved = []
    for idx in range(1, src.count + 1):
        candidate = dataset_tags.get(f"Band_{idx}") or dataset_tags.get(f"band_{idx}") or ""
        resolved.append(str(candidate).strip().strip('"'))
    return resolved


def _persist_band_descriptions_with_gdal(dst_path: str, descriptions: list[str]) -> None:
    if gdal is None:
        return
    try:
        ds = gdal.Open(dst_path, gdal.GA_Update)
        if ds is None:
            return
        band_count = int(ds.RasterCount or 0)
        for idx in range(1, min(len(descriptions), band_count) + 1):
            desc = str(descriptions[idx - 1]).strip()
            if not desc:
                continue
            band = ds.GetRasterBand(idx)
            if band is None:
                continue
            band.SetDescription(desc)
        ds.FlushCache()
        ds = None
    except Exception:
        return


def _preserve_envi_header_metadata(src_path: str, dst_path: str) -> None:
    src_hdr = _envi_hdr_path_for_raster(src_path)
    dst_hdr = _envi_hdr_path_for_raster(dst_path)
    blocks = {
        key: block
        for key, block in _read_envi_header_blocks(src_hdr).items()
        if key not in _ENVI_EXCLUDED_HEADER_KEYS
    }
    _replace_or_append_envi_header_blocks(dst_hdr, blocks)


def _build_image_profile(image_profile: dict, *, size: int, transform, image_driver: str) -> dict:
    updated = image_profile.copy()
    updated.update(
        height=size,
        width=size,
        transform=transform,
        driver=image_driver,
    )
    driver_upper = str(image_driver).strip().upper()
    if driver_upper == "GTIFF":
        updated.update(compress="LZW", tiled=True)
    else:
        updated.pop("compress", None)
        updated.pop("tiled", None)
    return updated


def _infer_mask_name(image_basename: str) -> Optional[str]:
    """Infer mask filename from an image filename, matching CalperumDataset logic."""
    if "tiles_hyperspectral_" in image_basename:
        base = image_basename.split("tiles_hyperspectral_")[-1]
        prefix = image_basename.split("tiles_hyperspectral_")[0]
        if prefix.startswith("aug"):
            return prefix + "mask_tiles_hyperspectral_" + base
        return "mask_tiles_hyperspectral_" + base

    if "tiles_multispectral_" in image_basename:
        base = image_basename.split("tiles_multispectral_")[-1]
        prefix = image_basename.split("tiles_multispectral_")[0]
        if prefix.startswith("aug"):
            return prefix + "mask_tiles_multispectral_" + base
        return "mask_tiles_multispectral_" + base

    return None


def _center_window_allow_oob(width: int, height: int, size: int) -> Window:
    """Return a size x size window centered on the raster, allowing out-of-bounds offsets.

    Using out-of-bounds (negative) offsets lets us rely on rasterio's boundless read for padding,
    which keeps crop coordinates identical for image+mask.
    """
    col_off = int(np.floor((width - size) / 2.0))
    row_off = int(np.floor((height - size) / 2.0))
    return Window(col_off=col_off, row_off=row_off, width=size, height=size)


def export_crop_pad_pair(
    image_src_path: str,
    mask_src_path: str,
    image_dst_path: str,
    mask_dst_path: str,
    *,
    size: int = 256,
    image_fill_value: float = 0.0,
    mask_fill_value: float = -1.0,
    mask_nodata_value: float = -1.0,
    image_driver: str = "GTiff",
) -> None:
    """Export a matched image+mask pair cropped/padded to size x size.

    The crop window is computed once (from the image), then applied to both reads.
    Padding is handled by rasterio's boundless read (fill_value).
    """
    with rasterio.open(image_src_path) as img_src:
        win = _center_window_allow_oob(img_src.width, img_src.height, size)
        img_fill = _dtype_safe_fill_value(img_src.dtypes[0], image_fill_value)
        image_data = img_src.read(window=win, boundless=True, fill_value=img_fill)
        image_profile = img_src.profile.copy()
        image_transform = img_src.window_transform(win)
        image_descriptions = _resolve_band_descriptions(img_src)
        img_width = img_src.width
        img_height = img_src.height
        img_transform = img_src.transform

    with rasterio.open(mask_src_path) as mask_src:
        # Warn (but still proceed) if rasters don't look aligned
        if (
            mask_src.width != img_width
            or mask_src.height != img_height
            or mask_src.transform != img_transform
        ):
            print(
                f"⚠️ Warning: image/mask grids differ for {os.path.basename(image_src_path)}. "
                "Cropping will be done in image pixel coordinates; verify alignment."
            )
        msk_fill = _dtype_safe_fill_value(mask_src.dtypes[0], mask_fill_value)
        mask_data = mask_src.read(1, window=win, boundless=True, fill_value=msk_fill)
        mask_profile = mask_src.profile.copy()

    # Write image
    image_profile = _build_image_profile(
        image_profile,
        size=size,
        transform=image_transform,
        image_driver=image_driver,
    )
    os.makedirs(os.path.dirname(image_dst_path), exist_ok=True)
    with rasterio.open(image_dst_path, "w", **image_profile) as dst:
        dst.write(image_data)
        _copy_rasterio_metadata(img_src, dst)

    _persist_band_descriptions_with_gdal(image_dst_path, image_descriptions)

    if str(image_driver).strip().upper() == "ENVI":
        _preserve_envi_header_metadata(image_src_path, image_dst_path)

    # Write mask
    msk_nodata = _dtype_safe_fill_value(mask_profile.get("dtype", mask_data.dtype), mask_nodata_value)
    mask_profile.update(
        height=size,
        width=size,
        count=1,
        transform=image_transform,
        driver="GTiff",
        compress="LZW",
        tiled=True,
        nodata=msk_nodata,
    )

    if np.issubdtype(mask_data.dtype, np.floating):
        mask_data = np.where(np.isnan(mask_data), msk_nodata, mask_data)

    os.makedirs(os.path.dirname(mask_dst_path), exist_ok=True)
    with rasterio.open(mask_dst_path, "w", **mask_profile) as dst:
        dst.write(mask_data, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export cropped/padded image+mask pairs")
    parser.add_argument("--image-dir", required=True, help="Input directory with tiles_*.tif images")
    parser.add_argument("--mask-dir", required=True, help="Input directory with mask_tiles_*.tif masks")
    parser.add_argument("--out-image-dir", required=True, help="Output directory for cropped images")
    parser.add_argument("--out-mask-dir", required=True, help="Output directory for cropped masks")
    parser.add_argument("--size", type=int, default=256, help="Patch size (default: 256)")
    parser.add_argument(
        "--image-format",
        default="GTiff",
        choices=["GTiff", "ENVI"],
        help="Output format for images (default: GTiff)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite outputs if they exist")
    args = parser.parse_args()

    allowed_ext = {".tif", ".tiff", ".dat"}
    image_files = sorted(
        [
            f
            for f in os.listdir(args.image_dir)
            if os.path.splitext(f.lower())[1] in allowed_ext
        ]
    )
    if not image_files:
        raise SystemExit(f"No .tif images found in {args.image_dir}")

    total = 0
    skipped = 0
    missing_masks = 0

    for image_name in image_files:
        sensor, prefix, tile_id = _infer_pair_from_image_name(image_name)
        if sensor is None or tile_id is None:
            continue

        src_img = os.path.join(args.image_dir, image_name)
        src_msk = _find_existing_mask_path(args.mask_dir, sensor, prefix, tile_id)
        if src_msk is None:
            missing_masks += 1
            expected = f"{prefix}mask_tiles_{sensor}_{tile_id}.tif"
            print(f"⚠️ Missing mask for {image_name}: expected {expected}")
            continue

        image_ext = _default_extension_for_driver(args.image_format, src_img)
        out_image_name = f"{prefix}tiles_{sensor}_{tile_id}{image_ext}"
        out_mask_name = f"{prefix}mask_tiles_{sensor}_{tile_id}.tif"
        dst_img = os.path.join(args.out_image_dir, out_image_name)
        dst_msk = os.path.join(args.out_mask_dir, out_mask_name)

        if not args.overwrite and (os.path.exists(dst_img) or os.path.exists(dst_msk)):
            skipped += 1
            continue

        export_crop_pad_pair(
            src_img,
            src_msk,
            dst_img,
            dst_msk,
            size=args.size,
            image_driver=args.image_format,
        )
        total += 1

        if total % 100 == 0:
            print(f"✅ Exported {total} pairs...")

    print("=" * 70)
    print("EXPORT COMPLETE")
    print(f"Pairs exported: {total}")
    print(f"Skipped (existing outputs): {skipped}")
    print(f"Missing masks: {missing_masks}")
    print(f"Out images: {args.out_image_dir}")
    print(f"Out masks:  {args.out_mask_dir}")


if __name__ == "__main__":
    main()
