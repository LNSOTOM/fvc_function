"""Experimental direct PyTorch -> TensorRT benchmark for MICA.

This script tests whether Torch-TensorRT can produce a valid and faster MICA
FP16 path than the current ONNX -> trtexec -> Polygraphy workflow. It loads the
same PyTorch checkpoint architecture used by the parity export, compiles it with
Torch-TensorRT, runs the saved parity reference inputs, and reports finite/NaN
statistics plus latency.

Run on the Jetson in an environment with matching PyTorch, TensorRT, CUDA, and
Torch-TensorRT builds installed.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_tensorrt


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("torch-tensorrt-mica")

HERE = Path(__file__).resolve().parent
JETSON_DIR = HERE.parent
PROJECT_ROOT = JETSON_DIR.parent
MODEL_DIR = PROJECT_ROOT / "phase_3_models" / "unet_site_models"
sys.path.insert(0, str(MODEL_DIR))


@dataclass
class SampleResult:
    sample: str
    input_shape: str
    output_shape: str
    latency_mean_ms: float
    max_abs_err: float | None
    mean_abs_err: float | None
    argmax_agree_pct: float
    finite_argmax_agree_pct: float | None
    finite_fraction: float
    nan_fraction: float
    inf_fraction: float
    valid_pixel_fraction: float


class ForwardOnlyModel(torch.nn.Module):
    """Small wrapper around UNetModel to avoid compiling Lightning bookkeeping."""

    def __init__(self, core_model: torch.nn.Module):
        super().__init__()
        self.core_model = core_model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dtype != torch.float32:
            inputs = inputs.float()
        return self.core_model(inputs)


def _torch_dtype(name: str) -> torch.dtype:
    normalized = name.strip().lower()
    if normalized == "fp16":
        return torch.float16
    if normalized == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def _enabled_precisions(name: str) -> set[torch.dtype]:
    normalized = name.strip().lower()
    if normalized == "mixed":
        return {torch.float16, torch.float32}
    return {_torch_dtype(normalized)}


def _split_cli_items(values: list[str]) -> list[str]:
    items: list[str] = []
    for value in values:
        items.extend(part.strip() for part in value.split(","))
    return [item for item in items if item]


def _slug_cli_items(items: list[str]) -> str:
    if not items:
        return ""
    joined = "_".join(item.replace("core_model.", "").replace(".", "-") for item in items)
    return "_torchfallback_" + joined[:80]


def _set_model_env(args: argparse.Namespace) -> None:
    os.environ.setdefault("SENSOR_PROFILE", args.sensor_profile)
    os.environ.setdefault("USE_SPECTRAL_TRANSFORMER", "1")
    os.environ.setdefault("FVC_DETECTED_CHANNELS", str(args.channels))
    os.environ.setdefault("FVC_OUT_CHANNELS", "3")
    config_scratch = args.output_dir / "config_scratch"
    os.environ.setdefault("SUBSAMPLE_IMAGE_DIR_OVERRIDE", str(config_scratch / "subsample_images"))
    os.environ.setdefault("SUBSAMPLE_MASK_DIR_OVERRIDE", str(config_scratch / "subsample_masks"))
    os.environ.setdefault("CHECKPOINT_DIR_OVERRIDE", str(config_scratch / "checkpoints"))
    os.environ.setdefault("AUG_DIR_OVERRIDE", str(config_scratch / "aug"))
    os.environ.setdefault("INDICES_SAVE_PATH_OVERRIDE", str(config_scratch / "subsampled_indices.json"))
    os.environ.setdefault("COMBINED_INDICES_SAVE_PATH_OVERRIDE", str(config_scratch / "combined_indices.json"))


def _install_lightning_import_stubs() -> None:
    lightning_stub = types.ModuleType("pytorch_lightning")
    lightning_stub.LightningModule = torch.nn.Module

    loggers_stub = types.ModuleType("pytorch_lightning.loggers")

    class TensorBoardLogger:  # noqa: WPS431 - import shim only
        def __init__(self, *args: Any, **kwargs: Any):
            pass

    loggers_stub.TensorBoardLogger = TensorBoardLogger
    lightning_stub.loggers = loggers_stub
    sys.modules["pytorch_lightning"] = lightning_stub
    sys.modules["pytorch_lightning.loggers"] = loggers_stub
    sys.modules.setdefault("rasterio", types.ModuleType("rasterio"))


def _import_model():
    _install_lightning_import_stubs()
    import config_param  # noqa: WPS433
    from model.unet_model_architecture import UNetModel  # noqa: WPS433

    return config_param, UNetModel


def _checkpoint_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a state-dict-like object.")
    for key in ("state_dict", "model_state_dict"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            checkpoint = nested
            break
    return {
        parameter_name.removeprefix("module.").removeprefix("model.").removeprefix("core_model."): parameter_value
        for parameter_name, parameter_value in checkpoint.items()
        if isinstance(parameter_value, torch.Tensor)
    }


def _load_model(
    checkpoint_path: Path,
    device: torch.device,
    config_param: Any,
    model_class: type[torch.nn.Module],
) -> torch.nn.Module:
    model = model_class(
        in_channels=config_param.IN_CHANNELS,
        out_channels=config_param.OUT_CHANNELS,
        features=config_param.UNET_FEATURES,
        use_spectral_adapter=config_param.USE_SPECTRAL_ADAPTER,
        se_reduction_ratio=config_param.SE_REDUCTION_RATIO,
        adapter_out_channels=config_param.SPECTRAL_EMBED_DIM,
        adapter_type=config_param.SPECTRAL_ENCODER_TYPE,
        use_hierarchical_spectral_attention=config_param.USE_HIERARCHICAL_SPECTRAL_ATTENTION,
        use_spectral_fusion=config_param.USE_SPECTRAL_FUSION,
    ).to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    state_dict = _checkpoint_state_dict(checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []) or [])
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if missing or unexpected:
        log.warning("Loaded with strict=False (missing=%d, unexpected=%d)", len(missing), len(unexpected))
    forward_model = ForwardOnlyModel(model).to(device).eval()
    return forward_model


def _sample_names(refs_dir: Path) -> list[str]:
    manifest_path = refs_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        names = [item["name"] for item in manifest.get("items", [])]
    else:
        names = [path.name.removesuffix("_input.npy") for path in sorted(refs_dir.glob("*_input.npy"))]
    return [name for name in names if (refs_dir / f"{name}_input.npy").exists()]


def _load_reference(refs_dir: Path, sample: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_array = np.load(refs_dir / f"{sample}_input.npy").astype(np.float32, copy=False)
    pt_logits = np.load(refs_dir / f"{sample}_logits_pt.npy")
    pt_argmax = np.load(refs_dir / f"{sample}_argmax_pt.npy")
    return input_array, pt_logits, pt_argmax


def _finite_argmax(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite_logits = np.isfinite(logits)
    valid_pixels = finite_logits.all(axis=1)
    safe_logits = np.where(finite_logits, logits, -np.inf)
    argmax = safe_logits.argmax(axis=1).astype(np.int16)
    return np.where(valid_pixels, argmax, -1), valid_pixels


def _compare_outputs(output_array: np.ndarray, pt_logits: np.ndarray, pt_argmax: np.ndarray) -> dict[str, float | None]:
    finite_values = np.isfinite(output_array)
    nan_values = np.isnan(output_array)
    inf_values = np.isinf(output_array)
    valid_argmax, valid_pixels = _finite_argmax(output_array)
    pt_valid_argmax, pt_valid_pixels = _finite_argmax(pt_logits)
    raw_argmax = output_array.argmax(axis=1).astype(pt_argmax.dtype, copy=False)

    comparable_values = finite_values & np.isfinite(pt_logits)
    if comparable_values.any():
        abs_err = np.abs(output_array[comparable_values] - pt_logits[comparable_values])
        max_abs_err = float(abs_err.max())
        mean_abs_err = float(abs_err.mean())
    else:
        max_abs_err = None
        mean_abs_err = None

    finite_pixels = valid_pixels & pt_valid_pixels
    finite_argmax_agree = None
    if finite_pixels.any():
        finite_argmax_agree = float((valid_argmax[finite_pixels] == pt_valid_argmax[finite_pixels]).mean() * 100.0)

    return {
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "argmax_agree_pct": float((raw_argmax == pt_argmax).mean() * 100.0),
        "finite_argmax_agree_pct": finite_argmax_agree,
        "finite_fraction": float(finite_values.mean()),
        "nan_fraction": float(nan_values.mean()),
        "inf_fraction": float(inf_values.mean()),
        "valid_pixel_fraction": float(valid_pixels.mean()),
    }


def _benchmark_model(
    compiled_model: torch.nn.Module,
    input_tensor: torch.Tensor,
    warmup: int,
    iterations: int,
) -> tuple[torch.Tensor, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            compiled_model(input_tensor)
        if input_tensor.is_cuda:
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            output_tensor = None
            for _ in range(iterations):
                output_tensor = compiled_model(input_tensor)
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = float(start_event.elapsed_time(end_event) / iterations)
        else:
            start_time = time.perf_counter()
            output_tensor = None
            for _ in range(iterations):
                output_tensor = compiled_model(input_tensor)
            latency_ms = float((time.perf_counter() - start_time) * 1000.0 / iterations)

    if output_tensor is None:
        raise RuntimeError("No output produced during benchmark.")
    if isinstance(output_tensor, (tuple, list)):
        output_tensor = output_tensor[0]
    return output_tensor, latency_ms


def _compile_with_torch_tensorrt(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.nn.Module, float, str]:
    input_spec = torch_tensorrt.Input(
        min_shape=(1, args.channels, args.min_tile_size, args.min_tile_size),
        opt_shape=(1, args.channels, args.tile_size, args.tile_size),
        max_shape=(1, args.channels, args.max_tile_size, args.max_tile_size),
        dtype=torch.float32,
    )
    enabled_precisions = _enabled_precisions(args.precision)

    compile_target: torch.nn.Module | torch.jit.ScriptModule = model
    if args.ir == "ts":
        compile_target = torch.jit.trace(model, example_input)

    torch_executed_modules = _split_cli_items(args.torch_executed_modules)
    compile_kwargs: dict[str, Any] = {
        "ir": args.ir,
        "inputs": [input_spec],
        "enabled_precisions": enabled_precisions,
        "use_fp32_acc": args.use_fp32_acc,
        "optimization_level": args.optimization_level,
    }
    if args.min_block_size is not None:
        compile_kwargs["min_block_size"] = args.min_block_size
    if torch_executed_modules:
        compile_kwargs["require_full_compilation"] = False
        compile_kwargs["torch_executed_modules"] = torch_executed_modules

    log.info(
        "Compiling with Torch-TensorRT ir=%s precision=%s use_fp32_acc=%s optimization_level=%s torch_executed_modules=%s",
        args.ir,
        args.precision,
        args.use_fp32_acc,
        args.optimization_level,
        torch_executed_modules,
    )
    start_time = time.perf_counter()
    compiled_model = torch_tensorrt.compile(compile_target, **compile_kwargs)
    compile_seconds = time.perf_counter() - start_time
    version = getattr(torch_tensorrt, "__version__", "unknown")
    return compiled_model, compile_seconds, str(version)


def _write_outputs(output_dir: Path, prefix: str, payload: dict[str, Any], rows: list[SampleResult]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    csv_path = output_dir / f"{prefix}.csv"
    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    log.info("Wrote %s and %s", json_path.relative_to(PROJECT_ROOT), csv_path.relative_to(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile MICA directly with Torch-TensorRT and compare against saved PyTorch parity references."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to the MICA .pth checkpoint.")
    parser.add_argument("--sensor", default="MICA", help="Parity reference sensor folder name.")
    parser.add_argument("--sensor-profile", default="mica_aug_spec_transformer_weights")
    parser.add_argument("--tile-size", type=int, default=304)
    parser.add_argument("--min-tile-size", type=int, default=304)
    parser.add_argument("--max-tile-size", type=int, default=304)
    parser.add_argument("--channels", type=int, default=10)
    parser.add_argument("--precision", choices=["fp16", "fp32", "mixed"], default="fp16")
    parser.add_argument("--ir", choices=["dynamo", "ts"], default="dynamo")
    parser.add_argument("--use-fp32-acc", action="store_true", help="Use FP32 accumulation in TensorRT where supported.")
    parser.add_argument("--optimization-level", type=int, default=None, help="TensorRT builder optimization level.")
    parser.add_argument("--min-block-size", type=int, default=None, help="Minimum contiguous TRT-convertible ops per partition.")
    parser.add_argument(
        "--torch-executed-modules",
        nargs="*",
        default=[],
        help="Module names to leave in PyTorch instead of TensorRT, e.g. core_model.spectral_transformer.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit parity samples; 0 means all samples.")
    parser.add_argument(
        "--refs-dir",
        type=Path,
        default=JETSON_DIR / "parity_references" / "MICA",
        help="Directory containing *_input.npy, *_logits_pt.npy, and *_argmax_pt.npy files.",
    )
    parser.add_argument("--output-dir", type=Path, default=JETSON_DIR / "benchmarks" / "torch_tensorrt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _set_model_env(args)
    config_param, module_class = _import_model()
    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    if int(getattr(config_param, "IN_CHANNELS", args.channels)) != args.channels:
        log.warning("config_param.IN_CHANNELS=%s but --channels=%s", config_param.IN_CHANNELS, args.channels)

    samples = _sample_names(args.refs_dir)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise FileNotFoundError(f"No parity reference inputs found in {args.refs_dir}")

    first_input, _, _ = _load_reference(args.refs_dir, samples[0])
    example_input = torch.as_tensor(first_input, dtype=torch.float32, device=device)
    model = _load_model(args.checkpoint, device, config_param, module_class)
    compiled_model, compile_seconds, torch_tensorrt_version = _compile_with_torch_tensorrt(
        model,
        example_input,
        args,
    )

    rows: list[SampleResult] = []
    for sample in samples:
        input_array, pt_logits, pt_argmax = _load_reference(args.refs_dir, sample)
        input_tensor = torch.as_tensor(input_array, dtype=torch.float32, device=device)
        output_tensor, latency_ms = _benchmark_model(compiled_model, input_tensor, args.warmup, args.iterations)
        output_array = output_tensor.detach().cpu().numpy()
        metrics = _compare_outputs(output_array, pt_logits, pt_argmax)
        rows.append(
            SampleResult(
                sample=sample,
                input_shape="x".join(str(value) for value in input_array.shape),
                output_shape="x".join(str(value) for value in output_array.shape),
                latency_mean_ms=latency_ms,
                **metrics,
            )
        )
        log.info(
            "%s: latency=%.3f ms finite=%.4f nan=%.4f valid_pixels=%.4f finite_argmax=%s",
            sample,
            latency_ms,
            metrics["finite_fraction"],
            metrics["nan_fraction"],
            metrics["valid_pixel_fraction"],
            metrics["finite_argmax_agree_pct"],
        )

    torch_executed_modules = _split_cli_items(args.torch_executed_modules)
    suffix = "_fp32acc" if args.use_fp32_acc else ""
    suffix += _slug_cli_items(torch_executed_modules)
    prefix = f"torch_tensorrt_{args.sensor.lower()}_{args.precision}{suffix}_{args.ir}"
    payload = {
        "sensor": args.sensor,
        "sensor_profile": args.sensor_profile,
        "checkpoint": str(args.checkpoint),
        "precision": args.precision,
        "ir": args.ir,
        "use_fp32_acc": args.use_fp32_acc,
        "optimization_level": args.optimization_level,
        "min_block_size": args.min_block_size,
        "torch_executed_modules": torch_executed_modules,
        "tile_size": args.tile_size,
        "channels": args.channels,
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_tensorrt_version": torch_tensorrt_version,
        "compile_seconds": round(compile_seconds, 3),
        "results": [asdict(row) for row in rows],
    }
    _write_outputs(args.output_dir, prefix, payload, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())