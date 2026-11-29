#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
from glob import glob
from pathlib import Path


EXPERIMENT_PRESETS = {
    "multispectral": {
        "sensor_profile": "mica_aug_spec_transformer",
        "output_name": "multispectral",
    },
    "fx10": {
        "sensor_profile": "fx10_aug_spec_transformer",
        "output_name": "FX10",
    },
    "fx17": {
        "sensor_profile": "fx17_aug_spec_transformer",
        "output_name": "FX17",
    },
}

SUPPORTED_INPUT_EXTENSIONS = {".tif", ".tiff", ".dat", ".img", ".bsq", ".bil", ".bip"}


def _find_best_checkpoint(checkpoint_dir: str, block_num: int) -> str | None:
    best_models_file = os.path.join(checkpoint_dir, "best_model_paths_and_validation_losses.txt")
    if os.path.exists(best_models_file):
        with open(best_models_file, "r") as handle:
            for line in handle:
                if f"Block {block_num}" not in line:
                    continue
                match = re.search(r"saved at: (.+?) with validation loss", line)
                if match:
                    checkpoint_path = match.group(1).strip()
                    if os.path.exists(checkpoint_path):
                        return checkpoint_path

    pattern = os.path.join(checkpoint_dir, f"block_{block_num}_epoch_*.pth")
    candidates = glob(pattern)
    if not candidates:
        return None

    epoch_re = re.compile(r"block_(\d+)_epoch_(\d+)\.pth$")

    def epoch_key(path: str) -> int:
        match = epoch_re.search(path)
        if not match:
            return -1
        return int(match.group(2))

    return sorted(candidates, key=epoch_key)[-1]


def _apply_env(experiment_key: str, args: argparse.Namespace) -> None:
    preset = EXPERIMENT_PRESETS[experiment_key]
    os.environ["SENSOR_PROFILE"] = preset["sensor_profile"]
    os.environ["SPECTRAL_EXPERIMENT_MODE"] = args.spectral_experiment_mode
    os.environ["USE_SPECTRAL_TRANSFORMER"] = "1" if args.use_spectral_transformer else "0"
    if args.use_int16_input_storage:
        os.environ["USE_INT16_INPUT_STORAGE"] = "1"
    else:
        os.environ.pop("USE_INT16_INPUT_STORAGE", None)
    os.environ["INFERENCE_BACKEND"] = args.backend
    os.environ["INFERENCE_ONNX_FORCE_EXPORT"] = "1" if args.onnx_force_export else "0"
    if args.onnx_path:
        os.environ["INFERENCE_ONNX_PATH"] = args.onnx_path
    else:
        os.environ.pop("INFERENCE_ONNX_PATH", None)


def _import_runtime_modules():
    from inference_FVCmapping import _prepare_inference_backend, run_large_area_inference
    import config_param

    return _prepare_inference_backend, run_large_area_inference, config_param


def _get_input_path_for_experiment(experiment_key: str, args: argparse.Namespace) -> str:
    if experiment_key == "multispectral":
        return args.multispectral_input
    if experiment_key == "fx10":
        return args.fx10_input
    if experiment_key == "fx17":
        return args.fx17_input
    raise ValueError(f"Unsupported experiment: {experiment_key}")


def _resolve_input_paths(input_path: str) -> list[str]:
    path = Path(input_path)
    if path.is_file():
        return [str(path)]

    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    files = [
        str(candidate)
        for candidate in sorted(path.iterdir())
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(
            f"No supported raster files found in directory: {input_path}. "
            f"Expected one of {sorted(SUPPORTED_INPUT_EXTENSIONS)}"
        )
    return files


def _run_single_experiment(experiment_key: str, args: argparse.Namespace) -> None:
    _apply_env(experiment_key, args)
    _prepare_inference_backend, run_large_area_inference, config_param = _import_runtime_modules()

    input_path = _get_input_path_for_experiment(experiment_key, args)
    if not input_path:
        raise ValueError(f"Missing input path for experiment '{experiment_key}'.")
    input_paths = _resolve_input_paths(input_path)

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = _find_best_checkpoint(config_param.CHECKPOINT_DIR, args.block_num)
    if checkpoint_path is None:
        raise FileNotFoundError(
            f"Could not find a best checkpoint for block {args.block_num} in {config_param.CHECKPOINT_DIR}"
        )

    output_root = args.output_root or os.path.join(
        config_param.CHECKPOINT_DIR,
        "inference_outputs_best_models",
    )

    print(f"Running inference for {experiment_key}")
    print(f"  SENSOR_PROFILE: {config_param.SENSOR_PROFILE}")
    print(f"  Backend: {args.backend}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Input root: {input_path}")
    print(f"  Tiles found: {len(input_paths)}")
    print(f"  Output root: {output_root}")

    backend, inference_model, backend_artifact_path = _prepare_inference_backend(
        checkpoint_path,
        args.tile_size,
        config_param.DEVICE,
    )
    print(f"  Backend artifact: {backend_artifact_path}")

    for tile_path in input_paths:
        tile_name = Path(tile_path).stem
        output_dir = os.path.join(
            output_root,
            EXPERIMENT_PRESETS[experiment_key]["output_name"],
            f"block_{args.block_num}",
            tile_name,
        )
        os.makedirs(output_dir, exist_ok=True)
        print(f"  Tile: {tile_path}")
        print(f"  Output: {output_dir}")
        run_large_area_inference(
            model=inference_model,
            img_path=tile_path,
            save_dir=output_dir,
            tile_size=args.tile_size,
            device=config_param.DEVICE,
            backend=backend,
        )


def _run_all_experiments(args: argparse.Namespace) -> None:
    script_path = Path(__file__).resolve()
    for experiment_key in EXPERIMENT_PRESETS:
        input_path = _get_input_path_for_experiment(experiment_key, args)
        if not input_path:
            print(f"Skipping {experiment_key}: no input path provided.")
            continue

        command = [
            sys.executable,
            str(script_path),
            "--experiment",
            experiment_key,
            "--block-num",
            str(args.block_num),
            "--tile-size",
            str(args.tile_size),
            "--output-root",
            args.output_root,
            "--spectral-experiment-mode",
            args.spectral_experiment_mode,
            "--backend",
            args.backend,
        ]
        if args.use_spectral_transformer:
            command.append("--use-spectral-transformer")
        if args.use_int16_input_storage:
            command.append("--use-int16-input-storage")
        if args.onnx_force_export:
            command.append("--onnx-force-export")
        if args.checkpoint_path:
            command.extend(["--checkpoint-path", args.checkpoint_path])
        if args.onnx_path:
            base_onnx_path = Path(args.onnx_path)
            experiment_onnx_path = base_onnx_path.with_name(
                f"{base_onnx_path.stem}_{experiment_key}{base_onnx_path.suffix or '.onnx'}"
            )
            command.extend(["--onnx-path", str(experiment_onnx_path)])
        if args.multispectral_input:
            command.extend(["--multispectral-input", args.multispectral_input])
        if args.fx10_input:
            command.extend(["--fx10-input", args.fx10_input])
        if args.fx17_input:
            command.extend(["--fx17-input", args.fx17_input])

        print(f"Launching {experiment_key}: {' '.join(command)}")
        subprocess.run(command, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run best-model inference for multispectral, FX10, and FX17 experiments."
    )
    parser.add_argument(
        "--experiment",
        choices=["all", *EXPERIMENT_PRESETS.keys()],
        default="all",
        help="Which experiment to run. Use 'all' to run separate inference jobs for all provided inputs.",
    )
    parser.add_argument("--multispectral-input", help="Path to the multispectral raster for inference.")
    parser.add_argument("--fx10-input", help="Path to the FX10 raster for inference.")
    parser.add_argument("--fx17-input", help="Path to the FX17 raster for inference.")
    parser.add_argument("--checkpoint-path", help="Optional explicit checkpoint path override.")
    parser.add_argument("--block-num", type=int, default=1, help="Block number whose best checkpoint should be used.")
    parser.add_argument("--tile-size", type=int, default=256, help="Inference tile size.")
    parser.add_argument(
        "--output-root",
        default=None,
        help=(
            "Root directory for inference outputs. Defaults to "
            "<CHECKPOINT_DIR>/inference_outputs_best_models for the selected experiment."
        ),
    )
    parser.add_argument(
        "--spectral-experiment-mode",
        default="enhanced",
        choices=["enhanced", "previous_compat", "no_spectral"],
        help="Spectral experiment mode to use during inference.",
    )
    parser.add_argument(
        "--use-spectral-transformer",
        action="store_true",
        help="Enable the spectral transformer during inference.",
    )
    parser.add_argument(
        "--use-int16-input-storage",
        action="store_true",
        help="Keep int16 hyperspectral tiles as int16 in the dataset pipeline before conversion at model input.",
    )
    parser.add_argument(
        "--backend",
        default="pytorch",
        choices=["pytorch", "onnx"],
        help="Inference backend. ONNX exports the checkpoint once and then runs inference with ONNX Runtime.",
    )
    parser.add_argument(
        "--onnx-path",
        help="Optional ONNX model path override. If omitted, an ONNX file is created under the checkpoint directory.",
    )
    parser.add_argument(
        "--onnx-force-export",
        action="store_true",
        help="Re-export the ONNX model even if the target ONNX file already exists.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.experiment == "all":
        _run_all_experiments(args)
        return

    _run_single_experiment(args.experiment, args)


if __name__ == "__main__":
    main()