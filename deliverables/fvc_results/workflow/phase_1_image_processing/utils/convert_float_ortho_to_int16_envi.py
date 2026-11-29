#!/usr/bin/env python3
"""Convert large float orthomosaics to scaled int16 ENVI without loading all data.

Defaults match the project predictor convention:
- reflectance scale factor: 10000
- output nodata: -1
- output format: ENVI .dat + .hdr
- output interleave: pixel/BIP
- optional target-resolution resampling uses GDAL WarpedVRT and can use
    GDAL's internal thread pool via ``--num-threads``

Use ``--expected-dtype float32`` for multispectral float32 orthomosaics and
``--expected-dtype float64`` for float64 products that need the same conversion.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window


logging.basicConfig(level=logging.INFO)


def _iter_windows(width: int, height: int, chunk_size: int):
    chunk_size = max(64, int(chunk_size))
    for row_off in range(0, height, chunk_size):
        win_h = min(chunk_size, height - row_off)
        for col_off in range(0, width, chunk_size):
            win_w = min(chunk_size, width - col_off)
            yield Window(col_off=col_off, row_off=row_off, width=win_w, height=win_h)


def _source_dtype_summary(src) -> str:
    return ",".join(sorted(set(str(dtype) for dtype in src.dtypes)))


def _check_expected_dtype(src, expected_dtype: str, strict: bool) -> None:
    expected_dtype = str(expected_dtype or "auto").lower()
    if expected_dtype == "auto":
        return

    source_dtypes = {str(dtype).lower() for dtype in src.dtypes}
    if source_dtypes == {expected_dtype}:
        return

    message = f"Input dtype is {_source_dtype_summary(src)}, but --expected-dtype is {expected_dtype}."
    if strict:
        raise TypeError(message)
    logging.warning(message)


def _convert_block(data: np.ndarray, *, scale_factor: float, nodata_in, nodata_out: int) -> np.ndarray:
    invalid = ~np.isfinite(data)
    if nodata_in is not None:
        if np.issubdtype(data.dtype, np.floating) and np.isnan(nodata_in):
            invalid |= np.isnan(data)
        else:
            invalid |= data == nodata_in

    scaled = np.where(
        invalid,
        nodata_out,
        np.clip(np.round(data.astype(np.float64, copy=False) * float(scale_factor)), -32768, 32767),
    )
    return scaled.astype(np.int16, copy=False)


def _output_profile(src, *, output_driver: str, nodata_out: int, interleave: str) -> dict:
    profile = src.profile.copy()
    profile.update(driver=output_driver, dtype="int16", nodata=int(nodata_out))
    if output_driver.upper() == "ENVI":
        envi_interleave = {
            "band": "bsq",
            "line": "bil",
            "pixel": "bip",
            "bsq": "bsq",
            "bil": "bil",
            "bip": "bip",
        }.get(str(interleave).lower(), str(interleave).lower())
        profile.update(interleave=envi_interleave)
        for key in ("compress", "tiled", "blockxsize", "blockysize", "predictor", "photometric"):
            profile.pop(key, None)
    return profile


def convert_float_ortho_to_int16(
    *,
    input_path: str | Path,
    output_path: str | Path,
    scale_factor: float,
    nodata_out: int,
    nodata_in,
    expected_dtype: str,
    strict_dtype: bool,
    interleave: str,
    chunk_size: int,
    target_resolution: float | None,
    resampling: str,
    num_threads: str,
    warp_mem_limit: int,
    band_batch_size: int,
    overwrite: bool,
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output_path}. Pass --overwrite to replace it.")
    if output_path.exists():
        output_path.unlink()
        hdr_path = output_path.with_suffix(".hdr")
        if hdr_path.exists():
            hdr_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        _check_expected_dtype(src, expected_dtype=expected_dtype, strict=strict_dtype)
        resolved_nodata_in = src.nodata if nodata_in is None else nodata_in
        read_context = nullcontext(src)

        if target_resolution is not None:
            if target_resolution <= 0:
                raise ValueError("--target-resolution must be greater than 0")
            transform, width, height = calculate_default_transform(
                src.crs,
                src.crs,
                src.width,
                src.height,
                *src.bounds,
                resolution=(float(target_resolution), float(target_resolution)),
            )
            read_context = WarpedVRT(
                src,
                crs=src.crs,
                transform=transform,
                width=width,
                height=height,
                resampling=Resampling[str(resampling).lower()],
                src_nodata=resolved_nodata_in,
                nodata=resolved_nodata_in,
                warp_mem_limit=int(warp_mem_limit),
                NUM_THREADS=str(num_threads),
            )

        logging.info("Input: %s", input_path)
        logging.info("Input dtypes: %s bands=%d size=%dx%d res=%s", _source_dtype_summary(src), src.count, src.width, src.height, src.res)

        with read_context as read_src:
            profile = _output_profile(read_src, output_driver="ENVI", nodata_out=nodata_out, interleave=interleave)
            logging.info(
                "Output: %s size=%dx%d res=%s scale_factor=%s nodata_out=%s interleave=%s",
                output_path,
                read_src.width,
                read_src.height,
                read_src.res,
                scale_factor,
                nodata_out,
                interleave,
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                if src.descriptions:
                    for band_index, description in enumerate(src.descriptions, start=1):
                        if description:
                            dst.set_band_description(band_index, description)

                total_windows = 0
                for window in _iter_windows(read_src.width, read_src.height, chunk_size):
                    for band_start in range(1, read_src.count + 1, max(1, int(band_batch_size))):
                        band_stop = min(read_src.count, band_start + max(1, int(band_batch_size)) - 1)
                        band_indexes = list(range(band_start, band_stop + 1))
                        data = read_src.read(indexes=band_indexes, window=window)
                        dst.write(
                            _convert_block(
                                data,
                                scale_factor=scale_factor,
                                nodata_in=resolved_nodata_in,
                                nodata_out=nodata_out,
                            ),
                            indexes=band_indexes,
                            window=window,
                        )
                        logging.info("Processed window %d bands %d-%d", total_windows + 1, band_start, band_stop)
                    total_windows += 1
                    logging.info("Processed window %d", total_windows)

                dst.update_tags(
                    source_raster=str(input_path),
                    source_dtype=_source_dtype_summary(src),
                    source_nodata="" if resolved_nodata_in is None else str(resolved_nodata_in),
                    source_resolution=str(src.res),
                    target_resolution="" if target_resolution is None else str(float(target_resolution)),
                    resampling="" if target_resolution is None else str(resampling).lower(),
                    num_threads=str(num_threads),
                    warp_mem_limit=str(int(warp_mem_limit)),
                    reflectance_scale_factor=str(float(scale_factor)),
                    output_nodata=str(int(nodata_out)),
                )
                dst.update_tags(ns="ENVI", reflectance_scale_factor=str(float(scale_factor)))

    logging.info("Done. Wrote int16 ENVI raster: %s", output_path)
    return output_path


def _parse_nodata_in(raw_value: str):
    raw_value = str(raw_value or "").strip()
    if not raw_value:
        return None
    if raw_value.lower() == "nan":
        return float("nan")
    return float(raw_value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input float orthomosaic path.")
    parser.add_argument("--output", required=True, help="Output ENVI .dat path.")
    parser.add_argument("--expected-dtype", default="auto", choices=["auto", "float32", "float64"], help="Expected input dtype for checks/logging.")
    parser.add_argument("--strict-dtype", action="store_true", help="Fail if the input dtype does not match --expected-dtype.")
    parser.add_argument("--scale-factor", type=float, default=10000.0, help="Reflectance scale factor before int16 cast.")
    parser.add_argument("--nodata-out", type=int, default=-1, help="Output int16 nodata value.")
    parser.add_argument("--nodata-in", default="", help="Optional input nodata override. Use 'nan' for NaN nodata.")
    parser.add_argument("--interleave", default="pixel", choices=["band", "line", "pixel", "bsq", "bil", "bip"], help="ENVI output interleave; pixel means BIP.")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Window size in pixels for streaming conversion.")
    parser.add_argument("--target-resolution", type=float, default=None, help="Optional output pixel size in source CRS units, e.g. 0.10 for 10 cm.")
    parser.add_argument("--resampling", default="bilinear", choices=["nearest", "bilinear", "cubic", "average"], help="Resampling method used with --target-resolution.")
    parser.add_argument("--num-threads", default="ALL_CPUS", help="GDAL warp threads for --target-resolution, e.g. ALL_CPUS or 8.")
    parser.add_argument("--warp-mem-limit", type=int, default=512, help="GDAL warp memory limit in MB for --target-resolution.")
    parser.add_argument("--band-batch-size", type=int, default=16, help="Number of bands to read/write per window batch.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output .dat/.hdr.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    convert_float_ortho_to_int16(
        input_path=args.input,
        output_path=args.output,
        scale_factor=args.scale_factor,
        nodata_out=args.nodata_out,
        nodata_in=_parse_nodata_in(args.nodata_in),
        expected_dtype=args.expected_dtype,
        strict_dtype=args.strict_dtype,
        interleave=args.interleave,
        chunk_size=args.chunk_size,
        target_resolution=args.target_resolution,
        resampling=args.resampling,
        num_threads=args.num_threads,
        warp_mem_limit=args.warp_mem_limit,
        band_batch_size=args.band_batch_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()