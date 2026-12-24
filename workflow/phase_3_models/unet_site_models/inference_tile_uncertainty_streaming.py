#!/usr/bin/env python3
"""Stream raw epistemic uncertainty (MC-dropout std) for one raster tile.

This script reuses ``mc_dropout_prediction`` from ``inference_uncertainties_mapping.py``
without importing that file's notebook-style top-level analysis blocks.

``--measures`` selects the output bands. The default, ``logit_std``, is the measure used
in the manuscript: the standard deviation of the logits across passes, averaged over
classes (one band, unchanged). The probability-based measures apply softmax to each pass's
logits p_t and, with p_mean the mean over the T passes and H the entropy in nats:

    predictive_entropy   H(p_mean)                      total uncertainty
    expected_entropy     mean_t H(p_t)                  ambiguity the passes agree on (aleatoric proxy)
    mutual_information   H(p_mean) - mean_t H(p_t)      disagreement between passes (epistemic)

Several measures are computed from the same passes and written as one band each, in the
order given. With overlapping windows each band is blended with the same feathered weights.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import rasterio
import torch

import inference_FVCmapping_streaming as streaming


def _iter_windows(width: int, height: int, window_size: int, stride: int | None = None):
    step = window_size if stride is None else max(1, int(stride))
    for row_off in range(0, height, step):
        for col_off in range(0, width, step):
            yield rasterio.windows.Window(
                col_off=col_off,
                row_off=row_off,
                width=min(window_size, width - col_off),
                height=min(window_size, height - row_off),
            )


def _feather_weights(height: int, width: int, power: float) -> np.ndarray:
    row_coords = np.linspace(-1.0, 1.0, num=height, dtype=np.float32)
    col_coords = np.linspace(-1.0, 1.0, num=width, dtype=np.float32)
    row_ramp = np.clip(1.0 - np.abs(row_coords), 0.0, 1.0)
    col_ramp = np.clip(1.0 - np.abs(col_coords), 0.0, 1.0)
    weights = np.outer(row_ramp, col_ramp)
    if power != 1.0:
        weights = np.power(weights, float(power), dtype=np.float32)
    return np.maximum(weights, np.float32(1e-3)).astype(np.float32, copy=False)


MEASURES = ("logit_std", "predictive_entropy", "expected_entropy", "mutual_information")
MEASURE_TAGS = {
    "logit_std": "mean_mc_dropout_std_across_classes",
    "predictive_entropy": "entropy_of_mean_softmax_nats",
    "expected_entropy": "mean_softmax_entropy_across_passes_nats",
    "mutual_information": "predictive_minus_expected_entropy_nats",
}


def _parse_measures(text: str) -> list[str]:
    measures = [item.strip() for item in str(text).split(",") if item.strip()]
    unknown = sorted(set(measures) - set(MEASURES))
    if not measures or unknown or len(set(measures)) != len(measures):
        raise ValueError(f"--measures takes a comma-separated subset of {', '.join(MEASURES)}; got {text!r}")
    return measures


def _entropy(probabilities: torch.Tensor, dim: int) -> torch.Tensor:
    return -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=dim)


def _mc_dropout_measures(enable_mc_dropout, model, tile_tensor, num_passes: int, measures: list[str]) -> np.ndarray:
    """All requested measures from one set of MC-dropout passes, as (len(measures), H, W)."""
    if num_passes < 2:
        raise ValueError("MC dropout needs at least two passes")
    model.eval()
    enable_mc_dropout(model)
    with torch.no_grad():
        logits = torch.stack([model(tile_tensor)[0].float() for _ in range(num_passes)])  # [T, C, H, W]
    probabilities = torch.softmax(logits, dim=1)
    predictive = _entropy(probabilities.mean(dim=0), dim=0)
    expected = _entropy(probabilities, dim=1).mean(dim=0)
    values = {
        "logit_std": logits.std(dim=0).mean(dim=0),
        "predictive_entropy": predictive,
        "expected_entropy": expected,
        "mutual_information": (predictive - expected).clamp_min(0),
    }
    return np.stack([values[name].cpu().numpy().astype(np.float32) for name in measures])


def _load_mc_dropout_functions(uncertainty_script: Path):
    source = uncertainty_script.read_text()
    module = ast.parse(source, filename=str(uncertainty_script))
    function_nodes = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in {"enable_mc_dropout", "mc_dropout_prediction"}
    ]
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=function_nodes, type_ignores=[]), str(uncertainty_script), "exec"), namespace)
    return namespace["enable_mc_dropout"], namespace["mc_dropout_prediction"]


def run_tile_uncertainty(args: argparse.Namespace) -> Path:
    streaming._import_runtime_modules()
    config_param = streaming.config_param
    enable_mc_dropout, mc_dropout_prediction = _load_mc_dropout_functions(Path(args.uncertainty_script))
    measures = _parse_measures(args.measures)
    legacy = measures == ["logit_std"]   # the manuscript's output, computed exactly as before

    input_path = streaming._resolve_inference_input_path(str(args.input_raster))
    input_path = streaming._resolve_envi_header_to_data_path(input_path)
    streaming._validate_input_raster(input_path)

    output_uncertainty = Path(args.output_uncertainty)
    if output_uncertainty.exists() and not args.overwrite:
        raise FileExistsError(f"Output uncertainty already exists: {output_uncertainty}. Pass --overwrite to replace it.")
    output_uncertainty.parent.mkdir(parents=True, exist_ok=True)

    tile_size = int(args.tile_size or streaming._resolve_inference_tile_size())
    block_size = streaming._normalize_block_size(args.block_size or tile_size)
    window_stride = int(args.window_stride or tile_size)
    window_stride = max(1, min(window_stride, tile_size))
    feather_mode = window_stride < tile_size
    backend, inference_model, backend_artifact_path = streaming._prepare_inference_backend(
        str(args.checkpoint_path),
        tile_size,
        config_param.DEVICE,
    )
    if backend != "pytorch":
        raise RuntimeError(f"MC-dropout uncertainty requires the pytorch backend, got {backend!r}")

    with rasterio.open(input_path) as base_src:
        src, aligned_src = streaming._open_aligned_inference_source(base_src)
        try:
            band_indexes = streaming._get_model_band_indexes(src)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                count=len(measures),
                dtype=rasterio.float32,
                nodata=np.nan,
                compress="DEFLATE",
                predictor=3,
                tiled=True,
                blockxsize=block_size,
                blockysize=block_size,
                BIGTIFF="IF_SAFER",
            )
            for key in ("INTERLEAVE", "interleave", "photometric", "PHOTOMETRIC"):
                profile.pop(key, None)

            with rasterio.open(output_uncertainty, "w", **profile) as dst:
                dst.update_tags(
                    source_raster=str(input_path),
                    checkpoint=str(args.checkpoint_path),
                    backend=str(backend),
                    backend_artifact=str(backend_artifact_path),
                    inference_tile_size=str(tile_size),
                    inference_input_bands=",".join(str(index) for index in band_indexes),
                    uncertainty=",".join(MEASURE_TAGS[name] for name in measures),
                    mc_dropout_passes=str(args.num_passes),
                    feather_mode=str(feather_mode),
                    window_stride=str(window_stride),
                )

                if not legacy:
                    dst.update_tags(measures=",".join(measures))
                    dst.descriptions = tuple(measures)
                if feather_mode:
                    value_sum = np.zeros((len(measures), src.height, src.width), dtype=np.float32)
                    weight_sum = np.zeros((src.height, src.width), dtype=np.float32)

                for window in _iter_windows(src.width, src.height, tile_size, stride=window_stride):
                    valid_height = int(window.height)
                    valid_width = int(window.width)
                    valid_mask = streaming._build_valid_data_mask(src, window, band_indexes)
                    uncertainty = np.full((len(measures), valid_height, valid_width), np.nan, dtype=np.float32)
                    if np.any(valid_mask):
                        tile = src.read(indexes=band_indexes, window=window)
                        tile = streaming.maybe_scale_float_reflectance_image(tile)
                        tile = streaming._coerce_inference_storage_dtype(tile)
                        if not np.all(valid_mask):
                            tile = tile.astype(np.float32, copy=False)
                            tile[:, ~valid_mask] = 0
                        padded_tile = streaming._pad_tile(tile, tile_size)
                        tile_batch = np.expand_dims(padded_tile.astype(np.float32, copy=False), axis=0)
                        tile_tensor = torch.from_numpy(tile_batch).contiguous().to(config_param.DEVICE)
                        if legacy:
                            _, std_pred = mc_dropout_prediction(inference_model, tile_tensor, num_passes=args.num_passes)
                            uncertainty_full = torch.mean(std_pred, dim=1).detach().cpu().numpy()[0].astype(np.float32)[None]
                        else:
                            uncertainty_full = _mc_dropout_measures(enable_mc_dropout, inference_model, tile_tensor,
                                                                    args.num_passes, measures)
                        uncertainty = uncertainty_full[:, :valid_height, :valid_width]
                        uncertainty[:, ~valid_mask] = np.nan

                    if feather_mode:
                        window_weights = _feather_weights(valid_height, valid_width, float(args.feather_power))
                        window_weights = window_weights * valid_mask.astype(np.float32)
                        row_slice = slice(int(window.row_off), int(window.row_off) + valid_height)
                        col_slice = slice(int(window.col_off), int(window.col_off) + valid_width)
                        value_sum[:, row_slice, col_slice] += np.nan_to_num(uncertainty, nan=0.0) * window_weights
                        weight_sum[row_slice, col_slice] += window_weights
                    else:
                        dst.write(uncertainty, window=window)

                if feather_mode:
                    output = np.full((len(measures), src.height, src.width), np.nan, dtype=np.float32)
                    valid = weight_sum > 0
                    output[:, valid] = value_sum[:, valid] / weight_sum[valid]
                    dst.write(output)
        finally:
            if aligned_src is not None:
                aligned_src.close()

    print(f"wrote_uncertainty={output_uncertainty}")
    return output_uncertainty


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream raw epistemic uncertainty (MC-dropout std) for one raster tile.")
    parser.add_argument("--input-raster", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-uncertainty", required=True)
    parser.add_argument("--uncertainty-script", default=str(Path(__file__).with_name("inference_uncertainties_mapping.py")))
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=0)
    parser.add_argument("--window-stride", type=int, default=0, help="Stride between inference windows; defaults to the tile size.")
    parser.add_argument("--feather-power", type=float, default=1.5, help="Center-weighting applied when window stride is smaller than the tile size.")
    parser.add_argument("--num-passes", type=int, default=50)
    parser.add_argument("--measures", default="logit_std",
                        help="Comma-separated output bands: " + ", ".join(MEASURES) + ". Default logit_std "
                             "(the manuscript's measure, one band).")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    run_tile_uncertainty(build_parser().parse_args())


if __name__ == "__main__":
    main()