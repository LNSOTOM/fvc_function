"""Export image/mask patch pairs from larger tiles.

This utility slices each source image/mask pair into either:

- a regular non-overlapping grid
- an equal grid split across the full tile
- a sliding-window grid with optional overlap

and writes outputs while preserving the parent tile ID in the child filename.
That keeps downstream tile-id based filters working for train-only and
augmentation exclusion rules.

Example child names:

- images: tiles_hyperspectral_25_r00_c01.tif/.dat
- masks:  mask_tiles_hyperspectral_25_r00_c01.tif

Important:
- With strict non-overlapping windows and no padding, a 307x307 tile exported at
    size 128 produces 4 patches (2x2) and drops the border remainder.
- Use --cover-all to pad the source raster extent to the next multiple of the
    patch size. For 307x307 and size 128, that produces 9 patches (3x3) with the
    edge patches partially padded.
- Use --grid-rows and --grid-cols to split the whole source tile into an equal
    grid, such as 4x4. In grid mode, the exporter covers the full raster extent
    and pads smaller edge cells to a common output size when necessary.
- This script only exports patch pairs. The current training split code will
    still treat child patches as independent samples, so parent-aware grouped
    splitting should be considered separately if leakage is a concern.
- For sliding-window export, you can optionally center-crop the source tile
    first, then extract overlapping windows from that cropped extent.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Iterator, Optional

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
    stem = os.path.splitext(image_filename)[0]
    if "tiles_hyperspectral_" in stem:
        prefix, tail = stem.split("tiles_hyperspectral_", 1)
        parent_stem = tail.split("_r", 1)[0] if "_r" in tail else tail
        tile_id = _extract_tile_id(parent_stem)
        return "hyperspectral", prefix, tail, tile_id
    if "tiles_multispectral_" in stem:
        prefix, tail = stem.split("tiles_multispectral_", 1)
        parent_stem = tail.split("_r", 1)[0] if "_r" in tail else tail
        tile_id = _extract_tile_id(parent_stem)
        return "multispectral", prefix, tail, tile_id
    return None, None, None, None


def _find_existing_mask_path(mask_dir: str, sensor: str, prefix: str, tile_suffix: str) -> Optional[str]:
    base = f"{prefix}mask_tiles_{sensor}_{tile_suffix}"
    candidates = [
        os.path.join(mask_dir, base + ".tif"),
        os.path.join(mask_dir, base + ".tiff"),
        os.path.join(mask_dir, base + ".dat"),
        os.path.join(mask_dir, base + ".img"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _dtype_safe_fill_value(dtype, desired_value):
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
    return np_dtype.type(desired_value)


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


def _iter_patch_windows(width: int, height: int, size: int, cover_all: bool) -> Iterator[tuple[int, int, Window]]:
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")

    if cover_all:
        rows = max(1, math.ceil(height / size))
        cols = max(1, math.ceil(width / size))
    else:
        rows = height // size
        cols = width // size

    for row_idx in range(rows):
        for col_idx in range(cols):
            yield row_idx, col_idx, Window(
                col_off=col_idx * size,
                row_off=row_idx * size,
                width=size,
                height=size,
            )


def _resolve_center_crop_window(width: int, height: int, crop_size: int | None) -> Window:
    if crop_size is None or crop_size <= 0:
        return Window(col_off=0, row_off=0, width=width, height=height)
    if crop_size > width or crop_size > height:
        raise ValueError(
            f"crop_size={crop_size} exceeds source dimensions {(height, width)}"
        )

    row_off = (height - crop_size) // 2
    col_off = (width - crop_size) // 2
    return Window(col_off=col_off, row_off=row_off, width=crop_size, height=crop_size)


def _iter_overlapping_patch_windows(width: int, height: int, size: int, overlap: int) -> Iterator[tuple[int, int, Window]]:
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= size:
        raise ValueError(f"overlap={overlap} must be smaller than size={size}")
    if width < size or height < size:
        raise ValueError(f"Input {(height, width)} smaller than size={size}")

    stride = size - overlap
    row_positions = list(range(0, height - size + 1, stride))
    col_positions = list(range(0, width - size + 1, stride))

    last_row = height - size
    last_col = width - size
    if row_positions[-1] != last_row:
        row_positions.append(last_row)
    if col_positions[-1] != last_col:
        col_positions.append(last_col)

    for row_idx, row_off in enumerate(row_positions):
        for col_idx, col_off in enumerate(col_positions):
            yield row_idx, col_idx, Window(
                col_off=col_off,
                row_off=row_off,
                width=size,
                height=size,
            )


def _iter_equal_grid_windows(width: int, height: int, grid_rows: int, grid_cols: int) -> Iterator[tuple[int, int, Window]]:
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError(f"grid_rows and grid_cols must be > 0, got {grid_rows}x{grid_cols}")

    row_edges = [int(round(i * height / grid_rows)) for i in range(grid_rows + 1)]
    col_edges = [int(round(i * width / grid_cols)) for i in range(grid_cols + 1)]
    row_edges[-1] = height
    col_edges[-1] = width

    for row_idx in range(grid_rows):
        row_off = row_edges[row_idx]
        row_next = row_edges[row_idx + 1]
        for col_idx in range(grid_cols):
            col_off = col_edges[col_idx]
            col_next = col_edges[col_idx + 1]
            yield row_idx, col_idx, Window(
                col_off=col_off,
                row_off=row_off,
                width=col_next - col_off,
                height=row_next - row_off,
            )


def _resolve_output_size(
    windows: list[tuple[int, int, Window]],
    requested_size: int,
) -> int:
    if requested_size > 0:
        return requested_size

    max_width = max(int(math.ceil(win.width)) for _, _, win in windows)
    max_height = max(int(math.ceil(win.height)) for _, _, win in windows)
    return max(max_width, max_height)


def _pad_chw_to_square(data: np.ndarray, size: int, fill_value) -> np.ndarray:
    if data.ndim != 3:
        raise ValueError(f"Expected CHW array, got shape {data.shape}")
    channels, height, width = data.shape
    if height == size and width == size:
        return data

    padded = np.full((channels, size, size), fill_value, dtype=data.dtype)
    padded[:, :height, :width] = data
    return padded


def _pad_hw_to_square(data: np.ndarray, size: int, fill_value) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError(f"Expected HW array, got shape {data.shape}")
    height, width = data.shape
    if height == size and width == size:
        return data

    padded = np.full((size, size), fill_value, dtype=data.dtype)
    padded[:height, :width] = data
    return padded


def export_nonoverlap_pair_grid(
    image_src_path: str,
    mask_src_path: str,
    image_dst_dir: str,
    mask_dst_dir: str,
    *,
    size: int = 128,
    cover_all: bool = False,
    overwrite: bool = False,
    image_fill_value: float = 0.0,
    mask_fill_value: float = -1.0,
    mask_nodata_value: float = -1.0,
    image_driver: str = "GTiff",
    grid_rows: int | None = None,
    grid_cols: int | None = None,
    crop_size: int | None = None,
    overlap: int = 0,
    fail_on_padding: bool = False,
):
    image_name = os.path.basename(image_src_path)
    sensor, prefix, tile_suffix, tile_id = _infer_pair_from_image_name(image_name)
    if sensor is None or tile_id is None:
        raise ValueError(f"Unrecognized image naming pattern: {image_name}")

    os.makedirs(image_dst_dir, exist_ok=True)
    os.makedirs(mask_dst_dir, exist_ok=True)

    written = []
    with rasterio.open(image_src_path) as img_src, rasterio.open(mask_src_path) as mask_src:
        image_fill = _dtype_safe_fill_value(img_src.dtypes[0], image_fill_value)
        mask_fill = _dtype_safe_fill_value(mask_src.dtypes[0], mask_fill_value)
        mask_nodata = _dtype_safe_fill_value(mask_src.dtypes[0], mask_nodata_value)

        if (
            mask_src.width != img_src.width
            or mask_src.height != img_src.height
            or mask_src.transform != img_src.transform
        ):
            print(
                f"Warning: image/mask grids differ for {image_name}. "
                "Windows will follow image pixel coordinates; verify alignment."
            )

        if (grid_rows is None) != (grid_cols is None):
            raise ValueError("Set both grid_rows and grid_cols together")

        crop_window = _resolve_center_crop_window(img_src.width, img_src.height, crop_size)
        crop_width = int(math.ceil(crop_window.width))
        crop_height = int(math.ceil(crop_window.height))

        if grid_rows is not None and grid_cols is not None:
            windows = list(_iter_equal_grid_windows(crop_width, crop_height, grid_rows, grid_cols))
            output_size = _resolve_output_size(windows, size)
        elif overlap > 0:
            windows = list(_iter_overlapping_patch_windows(crop_width, crop_height, size, overlap))
            output_size = size
        else:
            windows = list(_iter_patch_windows(crop_width, crop_height, size, cover_all))
            output_size = size

        for row_idx, col_idx, win in windows:
            abs_win = Window(
                col_off=crop_window.col_off + win.col_off,
                row_off=crop_window.row_off + win.row_off,
                width=win.width,
                height=win.height,
            )
            child_suffix = f"{tile_suffix}_r{row_idx:02d}_c{col_idx:02d}"
            image_ext = _default_extension_for_driver(image_driver, image_src_path)
            out_image_name = f"{prefix}tiles_{sensor}_{child_suffix}{image_ext}"
            out_mask_name = f"{prefix}mask_tiles_{sensor}_{child_suffix}.tif"
            dst_img = os.path.join(image_dst_dir, out_image_name)
            dst_msk = os.path.join(mask_dst_dir, out_mask_name)

            if not overwrite and os.path.exists(dst_img) and os.path.exists(dst_msk):
                written.append((tile_id, row_idx, col_idx, int(abs_win.row_off), int(abs_win.col_off), dst_img, dst_msk, True))
                continue

            # rasterio replaces in-bounds nodata with fill_value, so only pass it for boundless padding.
            if cover_all:
                image_data = img_src.read(window=abs_win, boundless=True, fill_value=image_fill)
                mask_data = mask_src.read(1, window=abs_win, boundless=True, fill_value=mask_fill)
            else:
                image_data = img_src.read(window=abs_win)
                mask_data = mask_src.read(1, window=abs_win)
            if fail_on_padding and (
                image_data.shape[1] != output_size
                or image_data.shape[2] != output_size
                or mask_data.shape[0] != output_size
                or mask_data.shape[1] != output_size
            ):
                raise ValueError(
                    "Patch export would require padding; choose a crop/patch size that "
                    "divides the cropped extent exactly or disable --fail-on-padding. "
                    f"tile={image_name}, row={row_idx}, col={col_idx}, "
                    f"image_shape={image_data.shape}, mask_shape={mask_data.shape}, "
                    f"output_size={output_size}"
                )
            image_data = _pad_chw_to_square(image_data, output_size, image_fill)
            mask_data = _pad_hw_to_square(mask_data, output_size, mask_fill)
            transform = img_src.window_transform(abs_win)
            image_descriptions = _resolve_band_descriptions(img_src)

            image_profile = _build_image_profile(
                img_src.profile.copy(),
                size=output_size,
                transform=transform,
                image_driver=image_driver,
            )

            mask_profile = mask_src.profile.copy()
            mask_profile.update(
                height=output_size,
                width=output_size,
                count=1,
                transform=transform,
                driver="GTiff",
                compress="LZW",
                tiled=True,
                nodata=mask_nodata,
            )

            if np.issubdtype(mask_data.dtype, np.floating):
                mask_data = np.where(np.isnan(mask_data), mask_nodata, mask_data)

            with rasterio.open(dst_img, "w", **image_profile) as dst:
                dst.write(image_data)
                _copy_rasterio_metadata(img_src, dst)

            _persist_band_descriptions_with_gdal(dst_img, image_descriptions)

            if str(image_driver).strip().upper() == "ENVI":
                _preserve_envi_header_metadata(image_src_path, dst_img)

            with rasterio.open(dst_msk, "w", **mask_profile) as dst:
                dst.write(mask_data, 1)

            written.append((tile_id, row_idx, col_idx, int(abs_win.row_off), int(abs_win.col_off), dst_img, dst_msk, False))

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Export image/mask patch pairs")
    parser.add_argument("--image-dir", required=True, help="Input directory with source image tiles")
    parser.add_argument("--mask-dir", required=True, help="Input directory with source mask tiles")
    parser.add_argument("--out-image-dir", required=True, help="Output directory for exported image patches")
    parser.add_argument("--out-mask-dir", required=True, help="Output directory for exported mask patches")
    parser.add_argument(
        "--size",
        type=int,
        default=128,
        help="Patch size in pixels (default: 128). Use 0 with --grid-rows/--grid-cols to auto-size from the grid.",
    )
    parser.add_argument("--grid-rows", type=int, default=0, help="Optional number of equal row splits across the full tile")
    parser.add_argument("--grid-cols", type=int, default=0, help="Optional number of equal column splits across the full tile")
    parser.add_argument(
        "--crop-size",
        type=int,
        default=0,
        help="Optional center-crop size in pixels before patch extraction (default: disabled).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="Optional overlap in pixels between neighboring windows (default: 0, non-overlapping).",
    )
    parser.add_argument(
        "--image-format",
        default="GTiff",
        choices=["GTiff", "ENVI"],
        help="Output format for predictor patches (default: GTiff)",
    )
    parser.add_argument(
        "--cover-all",
        action="store_true",
        help="Pad at the raster edges so the entire source extent is covered by non-overlapping patches",
    )
    parser.add_argument(
        "--fail-on-padding",
        action="store_true",
        help="Fail if any output patch would need synthetic padding.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite outputs if they already exist")
    parser.add_argument(
        "--metadata-csv",
        default="",
        help="Optional CSV path to write parent/child patch metadata",
    )
    args = parser.parse_args()

    if args.grid_rows < 0 or args.grid_cols < 0:
        raise SystemExit("--grid-rows and --grid-cols must be >= 0")
    if args.crop_size < 0:
        raise SystemExit("--crop-size must be >= 0")
    if args.overlap < 0:
        raise SystemExit("--overlap must be >= 0")
    if bool(args.grid_rows) != bool(args.grid_cols):
        raise SystemExit("Set both --grid-rows and --grid-cols together")
    if args.grid_rows == 0 and args.size <= 0:
        raise SystemExit("--size must be > 0 when not using --grid-rows/--grid-cols")
    if args.grid_rows > 0 and args.overlap > 0:
        raise SystemExit("--overlap cannot be combined with --grid-rows/--grid-cols")
    if args.overlap > 0 and args.cover_all:
        raise SystemExit("--cover-all cannot be combined with --overlap")
    if args.overlap >= args.size and args.grid_rows == 0:
        raise SystemExit("--overlap must be smaller than --size")

    allowed_ext = {".tif", ".tiff", ".dat", ".img"}
    image_files = sorted(
        [
            f
            for f in os.listdir(args.image_dir)
            if os.path.splitext(f.lower())[1] in allowed_ext
        ]
    )
    if not image_files:
        raise SystemExit(f"No source image tiles found in {args.image_dir}")

    metadata_rows = []
    total_written = 0
    total_skipped = 0
    missing_masks = 0

    for image_name in image_files:
        sensor, prefix, tile_suffix, tile_id = _infer_pair_from_image_name(image_name)
        if sensor is None or tile_id is None:
            continue

        src_img = os.path.join(args.image_dir, image_name)
        src_msk = _find_existing_mask_path(args.mask_dir, sensor, prefix, tile_suffix)
        if src_msk is None:
            missing_masks += 1
            print(f"Missing mask for {image_name}")
            continue

        written = export_nonoverlap_pair_grid(
            src_img,
            src_msk,
            args.out_image_dir,
            args.out_mask_dir,
            size=args.size,
            cover_all=args.cover_all,
            overwrite=args.overwrite,
            image_driver=args.image_format,
            grid_rows=args.grid_rows or None,
            grid_cols=args.grid_cols or None,
            crop_size=args.crop_size or None,
            overlap=args.overlap,
            fail_on_padding=args.fail_on_padding,
        )

        for parent_tile_id, row_idx, col_idx, row_off, col_off, dst_img, dst_msk, existed in written:
            metadata_rows.append(
                {
                    "parent_tile_id": parent_tile_id,
                    "patch_row": row_idx,
                    "patch_col": col_idx,
                    "source_row_off": row_off,
                    "source_col_off": col_off,
                    "image_file": os.path.basename(dst_img),
                    "mask_file": os.path.basename(dst_msk),
                    "source_image": os.path.basename(src_img),
                    "source_mask": os.path.basename(src_msk),
                }
            )
            if existed:
                total_skipped += 1
            else:
                total_written += 1

    if args.metadata_csv:
        os.makedirs(os.path.dirname(args.metadata_csv) or ".", exist_ok=True)
        with open(args.metadata_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "parent_tile_id",
                    "patch_row",
                    "patch_col",
                    "source_row_off",
                    "source_col_off",
                    "image_file",
                    "mask_file",
                    "source_image",
                    "source_mask",
                ],
            )
            writer.writeheader()
            writer.writerows(metadata_rows)

    print(
        f"Done. Wrote {total_written} patch pairs, skipped {total_skipped} existing pairs, "
        f"missing masks for {missing_masks} source tiles."
    )


if __name__ == "__main__":
    main()