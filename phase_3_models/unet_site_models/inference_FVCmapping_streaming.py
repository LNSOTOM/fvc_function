#!/usr/bin/env python3
"""Memory-safe FVC inference for full orthomosaics.

This entrypoint streams one raster window at a time, runs model inference, and
writes the predicted class mask directly to disk. It is intended for large
orthomosaics where the tile-list/stitch workflow in inference_FVCmapping.py can
hold too much data in memory.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.shutil import copy as rio_copy
from rasterio.windows import Window


logging.basicConfig(level=logging.INFO)

config_param = None
_PREDICTION_COLORMAP = None
_coerce_inference_storage_dtype = None
_get_model_band_indexes = None
_open_aligned_inference_source = None
_prepare_inference_backend = None
_resolve_envi_header_to_data_path = None
_resolve_inference_input_path = None
_resolve_inference_tile_size = None
_resolve_model_checkpoint_path = None
_validate_input_raster = None
maybe_scale_float_reflectance_image = None


def _import_runtime_modules() -> None:
    global config_param
    global _PREDICTION_COLORMAP
    global _coerce_inference_storage_dtype
    global _get_model_band_indexes
    global _open_aligned_inference_source
    global _prepare_inference_backend
    global _resolve_envi_header_to_data_path
    global _resolve_inference_input_path
    global _resolve_inference_tile_size
    global _resolve_model_checkpoint_path
    global _validate_input_raster
    global maybe_scale_float_reflectance_image

    if config_param is not None:
        return

    import config_param as config_module
    from dataset.image_preprocessing import (
        _resolve_envi_header_to_data_path as resolve_envi_header_to_data_path,
        maybe_scale_float_reflectance_image as scale_float_reflectance_image,
    )
    from inference_FVCmapping import (
        _coerce_inference_storage_dtype as coerce_inference_storage_dtype,
        _get_model_band_indexes as get_model_band_indexes,
        _open_aligned_inference_source as open_aligned_inference_source,
        _prepare_inference_backend as prepare_inference_backend,
        _PREDICTION_COLORMAP as prediction_colormap,
        _resolve_inference_input_path as resolve_inference_input_path,
        _resolve_inference_tile_size as resolve_inference_tile_size,
        _resolve_model_checkpoint_path as resolve_model_checkpoint_path,
        _validate_input_raster as validate_input_raster,
    )

    config_param = config_module
    _PREDICTION_COLORMAP = prediction_colormap
    _coerce_inference_storage_dtype = coerce_inference_storage_dtype
    _get_model_band_indexes = get_model_band_indexes
    _open_aligned_inference_source = open_aligned_inference_source
    _prepare_inference_backend = prepare_inference_backend
    _resolve_envi_header_to_data_path = resolve_envi_header_to_data_path
    _resolve_inference_input_path = resolve_inference_input_path
    _resolve_inference_tile_size = resolve_inference_tile_size
    _resolve_model_checkpoint_path = resolve_model_checkpoint_path
    _validate_input_raster = validate_input_raster
    maybe_scale_float_reflectance_image = scale_float_reflectance_image


def _normalize_block_size(value: int) -> int:
    value = max(16, min(512, int(value)))
    value = (value // 16) * 16
    return value if value >= 16 else 16


def _count_windows(width: int, height: int, window_size: int) -> int:
    return math.ceil(width / window_size) * math.ceil(height / window_size)


def _iter_windows(width: int, height: int, window_size: int):
    for row_off in range(0, height, window_size):
        for col_off in range(0, width, window_size):
            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=min(window_size, width - col_off),
                height=min(window_size, height - row_off),
            )


def _build_valid_data_mask(src, window: Window, band_indexes: list[int]) -> np.ndarray:
    band_masks = src.read_masks(indexes=band_indexes, window=window)
    valid_data_mask = np.all(band_masks > 0, axis=0)

    source_nodata = src.nodata
    if source_nodata is None:
        return valid_data_mask

    tile = src.read(indexes=band_indexes, window=window)
    if np.issubdtype(tile.dtype, np.floating) and np.isnan(source_nodata):
        valid_data_mask &= np.all(~np.isnan(tile), axis=0)
    else:
        valid_data_mask &= np.all(tile != source_nodata, axis=0)
    if np.issubdtype(tile.dtype, np.floating):
        valid_data_mask &= np.all(np.isfinite(tile), axis=0)

    return valid_data_mask


def _pad_tile(tile: np.ndarray, tile_size: int) -> np.ndarray:
    if tile.shape[1] == tile_size and tile.shape[2] == tile_size:
        return tile
    padded = np.zeros((tile.shape[0], tile_size, tile_size), dtype=tile.dtype)
    padded[:, : tile.shape[1], : tile.shape[2]] = tile
    return padded


def _predict_tile(model, tile: np.ndarray, *, backend: str, device, tile_size: int) -> np.ndarray:
    tile = _pad_tile(tile, tile_size)
    tile_batch = np.expand_dims(tile.astype(np.float32, copy=False), axis=0)

    if backend == "onnx":
        input_name = model.get_inputs()[0].name
        output_name = model.get_outputs()[0].name
        logits = model.run([output_name], {input_name: tile_batch})[0]
    else:
        tile_tensor = torch.from_numpy(tile_batch).contiguous().to(device)
        with torch.no_grad():
            logits = model(tile_tensor).detach().cpu().numpy()

    return np.argmax(logits, axis=1)[0].astype(np.uint8, copy=False)


def _write_colormap_and_tags(dst) -> None:
    dst.write_colormap(1, _PREDICTION_COLORMAP)
    dst.set_band_description(1, "FVC class prediction")
    class_name_by_index = {
        int(index): str(name)
        for name, index in getattr(config_param, "class_labels", {}).items()
    }
    if class_name_by_index:
        tags = {f"CLASS_{index}": name for index, name in sorted(class_name_by_index.items())}
        dst.update_tags(**tags)
        dst.update_tags(1, **tags)


def _update_counts(class_counts: dict[int, int], pred: np.ndarray, nodata_value: int) -> None:
    values, counts = np.unique(pred, return_counts=True)
    for value, count in zip(values.tolist(), counts.tolist()):
        value = int(value)
        if value == nodata_value:
            continue
        class_counts[value] = class_counts.get(value, 0) + int(count)


def _parse_class_ids(raw_value: str) -> set[int] | None:
    raw_value = str(raw_value or "").strip()
    if not raw_value:
        return None
    class_ids = set()
    for item in raw_value.split(","):
        token = item.strip()
        if not token:
            continue
        class_ids.add(int(token))
    return class_ids


def _dark_pixel_mask(tile: np.ndarray, valid_mask: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= 0 or tile.ndim != 3 or not np.any(valid_mask):
        return np.zeros(valid_mask.shape, dtype=bool)

    tile_float = tile.astype(np.float32, copy=False)
    brightness = np.nanmedian(tile_float, axis=0)
    dark_mask = valid_mask & np.isfinite(brightness) & (brightness <= float(threshold))
    return dark_mask


def _apply_dark_pixel_postprocess(
    pred: np.ndarray,
    dark_mask: np.ndarray,
    nodata_value: int,
    target_classes: set[int] | None,
) -> int:
    if not np.any(dark_mask):
        return 0
    if target_classes is None:
        postprocess_mask = dark_mask
    else:
        postprocess_mask = dark_mask & np.isin(pred, list(target_classes))
    changed = int(np.count_nonzero(postprocess_mask))
    if changed:
        pred[postprocess_mask] = np.uint8(nodata_value)
    return changed


def _copy_cog(
    source_path: Path,
    cog_path: Path,
    *,
    block_size: int,
    overwrite: bool,
    compress: str,
    level: str,
    predictor: int,
    overviews: str,
) -> None:
    if cog_path.exists() and not overwrite:
        raise FileExistsError(f"Output COG already exists: {cog_path}. Pass --overwrite to replace it.")
    if cog_path.exists():
        cog_path.unlink()
    cog_path.parent.mkdir(parents=True, exist_ok=True)
    rio_copy(
        source_path,
        cog_path,
        driver="COG",
        COMPRESS=str(compress).upper(),
        LEVEL=str(level),
        PREDICTOR=str(predictor),
        BLOCKSIZE=str(block_size),
        BIGTIFF="IF_SAFER",
        RESAMPLING="NEAREST",
        OVERVIEWS=str(overviews).upper(),
        OVERVIEW_COMPRESS=str(compress).upper(),
        OVERVIEW_PREDICTOR=str(predictor),
    )


def _default_cog_path(output_mask: Path) -> Path:
    suffix = output_mask.suffix or ".tif"
    return output_mask.with_name(f"{output_mask.stem}_cog{suffix}")


def run_streaming_inference(args: argparse.Namespace) -> Path:
    _import_runtime_modules()

    input_path = _resolve_inference_input_path(args.input_raster)
    input_path = _resolve_envi_header_to_data_path(input_path)
    _validate_input_raster(input_path)

    output_mask = Path(args.output_mask)
    if output_mask.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_mask}. Pass --overwrite to replace it.")
    output_mask.parent.mkdir(parents=True, exist_ok=True)

    tile_size = int(args.tile_size or _resolve_inference_tile_size())
    block_size = _normalize_block_size(args.block_size or tile_size)
    nodata_value = int(args.mask_nodata)

    checkpoint_path = args.checkpoint_path or _resolve_model_checkpoint_path()
    backend, inference_model, backend_artifact_path = _prepare_inference_backend(
        checkpoint_path,
        tile_size,
        config_param.DEVICE,
    )

    logging.info("Streaming inference input: %s", input_path)
    logging.info("Backend: %s", backend)
    logging.info("Backend artifact: %s", backend_artifact_path)
    logging.info("Tile size: %d", tile_size)

    class_counts: dict[int, int] = {}
    dark_postprocess_count = 0
    dark_mask_threshold = float(args.dark_mask_threshold)
    dark_mask_target_classes = _parse_class_ids(args.dark_mask_target_classes)
    if dark_mask_threshold > 0:
        target_label = (
            "all predicted classes"
            if dark_mask_target_classes is None
            else ",".join(str(value) for value in sorted(dark_mask_target_classes))
        )
        logging.info(
            "Dark-pixel postprocess enabled: median band value <= %.3f, target classes=%s, output nodata=%d",
            dark_mask_threshold,
            target_label,
            nodata_value,
        )

    with rasterio.open(input_path) as base_src:
        src, aligned_src = _open_aligned_inference_source(base_src)
        try:
            band_indexes = _get_model_band_indexes(src)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                count=1,
                dtype=rasterio.uint8,
                nodata=nodata_value,
                compress="DEFLATE",
                predictor=2,
                tiled=True,
                blockxsize=block_size,
                blockysize=block_size,
                BIGTIFF="IF_SAFER",
                photometric="palette",
            )
            for key in ("INTERLEAVE", "interleave"):
                profile.pop(key, None)

            total_windows = _count_windows(src.width, src.height, tile_size)
            logging.info(
                "Writing %s windows=%d size=%dx%d bands=%s",
                output_mask,
                total_windows,
                src.width,
                src.height,
                band_indexes,
            )

            with rasterio.open(output_mask, "w", **profile) as dst:
                _write_colormap_and_tags(dst)
                dst.update_tags(
                    source_raster=str(input_path),
                    checkpoint=str(checkpoint_path),
                    backend=str(backend),
                    backend_artifact=str(backend_artifact_path),
                    inference_tile_size=str(tile_size),
                    inference_input_bands=",".join(str(index) for index in band_indexes),
                )

                for window_idx, window in enumerate(_iter_windows(src.width, src.height, tile_size), start=1):
                    valid_height = int(window.height)
                    valid_width = int(window.width)
                    valid_mask = _build_valid_data_mask(src, window, band_indexes)

                    if not np.any(valid_mask):
                        pred = np.full((valid_height, valid_width), nodata_value, dtype=np.uint8)
                    else:
                        tile = src.read(indexes=band_indexes, window=window)
                        tile = maybe_scale_float_reflectance_image(tile)
                        tile = _coerce_inference_storage_dtype(tile)
                        dark_mask = _dark_pixel_mask(tile, valid_mask, dark_mask_threshold)
                        if not np.all(valid_mask):
                            tile = tile.astype(np.float32, copy=False)
                            tile[:, ~valid_mask] = 0

                        pred_full = _predict_tile(
                            inference_model,
                            tile,
                            backend=backend,
                            device=config_param.DEVICE,
                            tile_size=tile_size,
                        )
                        pred = pred_full[:valid_height, :valid_width]
                        pred = np.clip(pred, 0, config_param.OUT_CHANNELS - 1).astype(np.uint8, copy=False)
                        pred[~valid_mask] = np.uint8(nodata_value)
                        dark_postprocess_count += _apply_dark_pixel_postprocess(
                            pred,
                            dark_mask,
                            nodata_value,
                            dark_mask_target_classes,
                        )

                    dst.write(pred, 1, window=window)
                    _update_counts(class_counts, pred, nodata_value)

                    if window_idx == 1 or window_idx % int(args.log_every) == 0 or window_idx == total_windows:
                        logging.info("Processed window %d/%d", window_idx, total_windows)
        finally:
            if aligned_src is not None:
                aligned_src.close()

    logging.info("Wrote streaming prediction mask: %s", output_mask)
    logging.info("Class counts: %s", class_counts)
    if dark_mask_threshold > 0:
        logging.info("Dark-pixel postprocess nodata pixels: %d", dark_postprocess_count)

    output_cog = str(args.output_cog or "").strip()
    if not args.no_output_cog and not output_cog:
        output_cog = str(_default_cog_path(output_mask))

    if output_cog:
        cog_path = Path(output_cog)
        cog_block_size = _normalize_block_size(args.cog_block_size or block_size)
        _copy_cog(
            output_mask,
            cog_path,
            block_size=cog_block_size,
            overwrite=args.overwrite,
            compress=args.cog_compress,
            level=args.cog_level,
            predictor=int(args.cog_predictor),
            overviews=args.cog_overviews,
        )
        logging.info("Wrote COG copy: %s", cog_path)

    if args.output_gpkg:
        from inference_raster_to_gpkg import export_mask_to_gpkg, parse_valid_classes

        class_names = {
            int(index): str(name)
            for name, index in getattr(config_param, "class_labels", {}).items()
        }
        valid_classes = parse_valid_classes(args.gpkg_valid_classes)
        if valid_classes is None:
            valid_classes = list(range(int(config_param.OUT_CHANNELS)))

        gpkg_path = export_mask_to_gpkg(
            output_mask,
            args.output_gpkg,
            layer_name=args.gpkg_layer_name,
            valid_classes=valid_classes,
            class_names=class_names,
            include_class_zero=not args.gpkg_exclude_class_zero,
            min_polygon_area=float(args.gpkg_min_polygon_area),
            nodata_value=nodata_value,
            batch_size=int(args.gpkg_batch_size),
            overwrite=args.overwrite,
        )
        logging.info("Wrote GeoPackage polygons: %s", gpkg_path)

    return output_mask


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run memory-safe FVC inference over a full orthomosaic.")
    parser.add_argument("--input-raster", default=os.getenv("INFERENCE_IMAGE_PATH", ""), help="Input raster path or directory.")
    parser.add_argument("--output-mask", required=True, help="Output class-mask GeoTIFF path.")
    parser.add_argument("--output-cog", default=os.getenv("INFERENCE_OUTPUT_COG", ""), help="Output Cloud-Optimized GeoTIFF path. Defaults to '<output-mask>_cog.tif'.")
    parser.add_argument("--no-output-cog", action="store_true", help="Do not write the default Cloud-Optimized GeoTIFF copy.")
    parser.add_argument("--cog-compress", default=os.getenv("INFERENCE_COG_COMPRESS", "DEFLATE"), help="COG compression codec. Default: DEFLATE.")
    parser.add_argument("--cog-level", default=os.getenv("INFERENCE_COG_LEVEL", "9"), help="COG compression level where supported. Default: 9.")
    parser.add_argument("--cog-predictor", type=int, default=int(os.getenv("INFERENCE_COG_PREDICTOR", "2")), help="COG predictor. Use 1 for compact categorical masks; default: 2.")
    parser.add_argument("--cog-overviews", default=os.getenv("INFERENCE_COG_OVERVIEWS", "AUTO"), choices=["AUTO", "NONE", "IGNORE_EXISTING", "FORCE_USE_EXISTING"], help="COG overview behavior. Use NONE for the smallest storage copy; default: AUTO.")
    parser.add_argument("--cog-block-size", type=int, default=int(os.getenv("INFERENCE_COG_BLOCK_SIZE", "0") or 0), help="COG block size. Defaults to the output mask block size.")
    parser.add_argument("--output-gpkg", default="", help="Optional output polygon GeoPackage path.")
    parser.add_argument("--checkpoint-path", default=os.getenv("INFERENCE_CHECKPOINT_PATH", ""), help="Optional explicit .pth checkpoint.")
    parser.add_argument("--tile-size", type=int, default=int(os.getenv("INFERENCE_TILE_SIZE", "0") or 0), help="Window/tile size. Defaults to INFERENCE_TILE_SIZE/PATCH_SIZE.")
    parser.add_argument("--block-size", type=int, default=0, help="GeoTIFF block size. Defaults to tile size.")
    parser.add_argument("--mask-nodata", type=int, default=255, help="Nodata value for output mask.")
    parser.add_argument("--dark-mask-threshold", type=float, default=float(os.getenv("INFERENCE_DARK_MASK_THRESHOLD", "0") or 0), help="Optional median-band brightness threshold. Pixels at or below this value are written as nodata after prediction. Set 0 to disable.")
    parser.add_argument("--dark-mask-target-classes", default=os.getenv("INFERENCE_DARK_MASK_TARGET_CLASSES", ""), help="Comma-separated predicted class ids to mask when --dark-mask-threshold is enabled. Empty masks all classes; use '1' to mask only NPV.")
    parser.add_argument("--gpkg-layer-name", default="fvc_predictions", help="GeoPackage layer name when --output-gpkg is set.")
    parser.add_argument("--gpkg-valid-classes", default="", help="Comma-separated class ids to export to GPKG. Defaults to model output classes.")
    parser.add_argument("--gpkg-exclude-class-zero", action="store_true", help="Skip class 0 polygons in --output-gpkg.")
    parser.add_argument("--gpkg-min-polygon-area", type=float, default=0.0, help="Drop GPKG polygons with native CRS area at or below this value.")
    parser.add_argument("--gpkg-batch-size", type=int, default=5000, help="Feature batch size for GeoPackage writes.")
    parser.add_argument("--log-every", type=int, default=25, help="Progress log interval in windows.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input_raster:
        raise ValueError("--input-raster or INFERENCE_IMAGE_PATH is required.")
    run_streaming_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())