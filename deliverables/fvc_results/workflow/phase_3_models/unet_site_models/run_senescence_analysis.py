#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick script to run senescence analysis on trained models.
"""

import os
import re
import csv
import sys
import ctypes
from pathlib import Path
from glob import glob


def _infer_python_env_root() -> str | None:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and Path(conda_prefix, "lib").is_dir():
        return conda_prefix

    exe_path = Path(sys.executable).resolve()
    if exe_path.parent.name == "bin":
        candidate = exe_path.parent.parent
        if (candidate / "lib").is_dir():
            return str(candidate)

    return None


def _bootstrap_env_libs() -> None:
    """Re-exec with the active env lib directory first in LD_LIBRARY_PATH."""
    if os.environ.get("_FVC_ENV_LIBS_BOOTSTRAPPED") == "1":
        return

    env_root = _infer_python_env_root()
    if not env_root:
        return

    lib_dir = str(Path(env_root) / "lib")
    current_entries = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":") if entry]
    if current_entries[:1] == [lib_dir]:
        return

    updated_entries = [lib_dir] + [entry for entry in current_entries if entry != lib_dir]
    os.environ["LD_LIBRARY_PATH"] = ":".join(updated_entries)
    os.environ["_FVC_ENV_LIBS_BOOTSTRAPPED"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


def _preload_env_shared_libs() -> None:
    """Preload env-shipped JPEG/TIFF libs so rasterio resolves against the right ABI."""
    env_root = _infer_python_env_root()
    if not env_root:
        return

    lib_dir = Path(env_root) / "lib"
    for lib_name in ("libjpeg.so.8", "libtiff.so.6"):
        lib_path = lib_dir / lib_name
        if not lib_path.exists():
            continue
        try:
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _resolve_analysis_device(torch_module):
    requested = os.environ.get("SENESCENCE_DEVICE", "cuda").strip().lower()
    if requested == "cuda" and not torch_module.cuda.is_available():
        print("⚠️ SENESCENCE_DEVICE=cuda requested but CUDA is unavailable; falling back to CPU.")
        requested = "cpu"
    if requested not in {"cuda", "cpu"}:
        raise ValueError("SENESCENCE_DEVICE must be either 'cuda' or 'cpu'.")
    return torch_module.device(requested)


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message and "cuda" in message


def _resolve_checkpoint_dir_path(checkpoint_dir: str, fallback_dirs: list[str] | None = None) -> str:
    path = Path(checkpoint_dir)
    if path.exists():
        return str(path)

    parent = path.parent
    if parent.is_dir():
        for child in parent.iterdir():
            if child.is_dir() and child.name.lower() == path.name.lower():
                return str(child)

    for fallback in fallback_dirs or []:
        if not fallback:
            continue
        fallback_path = Path(fallback)
        if fallback_path.exists():
            if fallback_path.is_dir() and fallback_path.name.lower() == path.name.lower():
                return str(fallback_path)
            if fallback_path.is_dir():
                candidate = fallback_path / path.name
                if candidate.exists() and candidate.is_dir():
                    return str(candidate)
                for child in fallback_path.iterdir():
                    if child.is_dir() and child.name.lower() == path.name.lower():
                        return str(child)

    return checkpoint_dir


_bootstrap_env_libs()
_preload_env_shared_libs()


def _apply_env_overrides(args) -> None:
    """Apply CLI overrides to environment BEFORE importing config/model code."""
    if getattr(args, "sensor_profile", None):
        os.environ["SENSOR_PROFILE"] = args.sensor_profile
    if getattr(args, "spectral_experiment_mode", None):
        os.environ["SPECTRAL_EXPERIMENT_MODE"] = args.spectral_experiment_mode
    if getattr(args, "senescence_mode", None):
        os.environ["SENESCENCE_MODE"] = args.senescence_mode


def _import_runtime_modules():
    """Import modules after env vars are set."""
    import torch
    from torch.utils.data import DataLoader

    from model.unet_module import UNetModule
    from dataset.calperum_dataset import CalperumDataset
    from example_senescence_analysis import analyze_senescence_from_model
    import config_param

    return torch, DataLoader, UNetModule, CalperumDataset, analyze_senescence_from_model, config_param


def _find_latest_block_checkpoint(checkpoint_dir: str, block_num: int) -> str | None:
    """Fallback: pick the latest saved epoch checkpoint for the given block."""
    pattern = os.path.join(checkpoint_dir, f"block_{block_num}_epoch_*.pth")
    candidates = glob(pattern)
    if not candidates:
        return None

    epoch_re = re.compile(r"block_(\d+)_epoch_(\d+)\.pth$")

    def key_fn(path: str):
        m = epoch_re.search(path)
        if not m:
            return (-1, -1)
        return (int(m.group(1)), int(m.group(2)))

    # Filter to this block, then sort by epoch
    block_candidates = [p for p in candidates if key_fn(p)[0] == block_num]
    if not block_candidates:
        return None
    return sorted(block_candidates, key=lambda p: key_fn(p)[1])[-1]


def _has_checkpoint_artifacts(checkpoint_dir: str) -> bool:
    path = Path(checkpoint_dir)
    if not path.is_dir():
        return False

    if (path / 'best_model_paths_and_validation_losses.txt').exists():
        return True

    return any(path.glob('block_*_epoch_*.pth'))


def run_senescence_analysis(block_num=1, checkpoint_dir: str | None = None, batch_size: int | None = None, num_workers: int = 4):
    """
    Run senescence analysis on a specific block's best model.
    
    Args:
        block_num: Which block to analyze (1, 2, or 3)
    """
    print(f"\n{'='*70}")
    print(f"RUNNING SENESCENCE ANALYSIS FOR BLOCK {block_num}")
    print(f"{'='*70}\n")
    
    torch, DataLoader, UNetModule, CalperumDataset, analyze_senescence_from_model, config_param = _import_runtime_modules()

    requested_checkpoint_dir = checkpoint_dir or config_param.CHECKPOINT_DIR
    checkpoint_dir = _resolve_checkpoint_dir_path(
        requested_checkpoint_dir,
        fallback_dirs=[
            config_param.CHECKPOINT_DIR,
            str(Path(config_param.CHECKPOINT_DIR).parent),
        ],
    )

    # If the requested/resolved directory exists but is an empty/wrong experiment
    # folder, prefer the active profile's configured checkpoint directory.
    if not _has_checkpoint_artifacts(checkpoint_dir) and _has_checkpoint_artifacts(config_param.CHECKPOINT_DIR):
        if Path(checkpoint_dir).resolve() != Path(config_param.CHECKPOINT_DIR).resolve():
            print(
                f"↪ Checkpoint dir has no checkpoint artifacts: {checkpoint_dir}\n"
                f"  Falling back to config CHECKPOINT_DIR: {config_param.CHECKPOINT_DIR}"
            )
            checkpoint_dir = config_param.CHECKPOINT_DIR

    if checkpoint_dir != requested_checkpoint_dir:
        print(f"↪ Resolved checkpoint_dir: {requested_checkpoint_dir} -> {checkpoint_dir}")

    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1) Find the best model for this block from the metadata file
    best_models_file = os.path.join(checkpoint_dir, 'best_model_paths_and_validation_losses.txt')
    
    # Read which epoch was best for this block
    checkpoint_path = None
    if os.path.exists(best_models_file):
        with open(best_models_file, 'r') as f:
            for line in f:
                if f'Block {block_num}' in line:
                    # Extract path from line like: "Best model for Block 1 saved at: /path/to/block_1_epoch_5.pth with validation loss: 0.1024"
                    checkpoint_path = line.split('saved at: ')[1].split(' with validation')[0].strip()
                    break
    
    # Fallback: use latest saved checkpoint for this block (or last epoch if present)
    if checkpoint_path is None:
        # Prefer last epoch if it was saved, otherwise pick latest epoch checkpoint.
        last_epoch = getattr(config_param, "NUM_EPOCHS", 5)
        preferred = os.path.join(checkpoint_dir, f'block_{block_num}_epoch_{last_epoch}.pth')
        checkpoint_path = preferred if os.path.exists(preferred) else _find_latest_block_checkpoint(checkpoint_dir, block_num)

    if checkpoint_path is None:
        print(f"❌ No checkpoint found for Block {block_num} in: {checkpoint_dir}")
        print("   Expected either:")
        print("     - best_model_paths_and_validation_losses.txt with an entry for this block, or")
        print("     - block_<N>_epoch_<E>.pth files in the checkpoint directory")
        return
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Model checkpoint not found: {checkpoint_path}")
        return
    
    print(f"📂 Using checkpoint dir: {checkpoint_dir}")
    print(f"📂 Loading model from: {checkpoint_path}")
    
    analysis_device = _resolve_analysis_device(torch)

    # Load model
    model = UNetModule()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Checkpoint is saved directly as state_dict, not wrapped in a dictionary
    # Transformer experiments add extra keys; load non-strict and warn clearly.
    incompatible = model.load_state_dict(checkpoint, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print("⚠️ Warning: checkpoint/model key mismatch while loading state_dict.")
        if incompatible.missing_keys:
            print(f"  Missing keys (in model, not in checkpoint): {len(incompatible.missing_keys)}")
        if incompatible.unexpected_keys:
            print(f"  Unexpected keys (in checkpoint, not in model): {len(incompatible.unexpected_keys)}")
            if any("spectral_transformer" in k for k in incompatible.unexpected_keys):
                print(
                    "  Detected spectral_transformer weights in checkpoint. "
                    "If this was a transformer experiment, re-run with USE_SPECTRAL_TRANSFORMER=1 "
                    "so the model architecture matches the checkpoint."
                )
    try:
        model = model.to(analysis_device)
    except Exception as exc:
        if analysis_device.type != "cuda" or not _is_cuda_oom(exc):
            raise
        print("⚠️ CUDA OOM while moving model to GPU; retrying on CPU for senescence analysis.")
        torch.cuda.empty_cache()
        analysis_device = torch.device("cpu")
        model = model.to(analysis_device)
    model.eval()

    print(f"🖥️ Analysis device: {analysis_device}")
    
    print("✅ Model loaded successfully\n")
    
    # 2. Create validation dataloader
    print("📊 Loading validation data...")

    use_full_data = _env_flag("DISABLE_SUBSAMPLING", False) or _env_flag("SENESCENCE_USE_FULL_DATA", False)
    image_folders = config_param.IMAGE_FOLDER if use_full_data else config_param.SUBSAMPLE_IMAGE_DIR
    mask_folders = config_param.MASK_FOLDER if use_full_data else config_param.SUBSAMPLE_MASK_DIR
    data_source_label = "IMAGE_FOLDER/MASK_FOLDER" if use_full_data else "SUBSAMPLE_IMAGE_DIR/SUBSAMPLE_MASK_DIR"
    print(f"📁 Validation data source: {data_source_label}")

    val_dataset = CalperumDataset(
        image_folders=image_folders,
        mask_folders=mask_folders,
        transform=None  # No augmentation for validation
    )
    
    bs = int(batch_size) if batch_size is not None else int(getattr(config_param, "BATCH_SIZE", 4))
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=analysis_device.type == "cuda"
    )
    
    print(f"✅ Loaded {len(val_dataset)} validation samples\n")
    
    # 3. Run senescence analysis
    save_dir = os.path.join(checkpoint_dir, f'senescence_analysis_block_{block_num}')
    
    print("🔬 Analyzing senescence spectral signatures...")
    print(f"💾 Results will be saved to: {save_dir}\n")
    
    results = analyze_senescence_from_model(
        model=model,
        dataloader=val_loader,
        save_dir=save_dir
    )
    
    print("\n✅ Senescence analysis complete!")
    print(f"📁 Check results in: {save_dir}/senescence_spectral_analysis.png\n")
    
    return results


def run_all_blocks(checkpoint_dir: str | None = None, batch_size: int | None = None, num_workers: int = 4):
    """Run senescence analysis for all blocks defined by config_param.NUM_BLOCKS."""
    print("\n" + "="*70)
    print("RUNNING SENESCENCE ANALYSIS FOR ALL BLOCKS")
    print("="*70)

    # Import config after env is set
    _, _, _, _, _, config_param = _import_runtime_modules()
    num_blocks = int(getattr(config_param, "NUM_BLOCKS", 3))
    requested_checkpoint_dir = checkpoint_dir or config_param.CHECKPOINT_DIR
    checkpoint_dir = _resolve_checkpoint_dir_path(
        requested_checkpoint_dir,
        fallback_dirs=[
            config_param.CHECKPOINT_DIR,
            str(Path(config_param.CHECKPOINT_DIR).parent),
        ],
    )

    if checkpoint_dir != requested_checkpoint_dir:
        print(f"↪ Resolved checkpoint_dir: {requested_checkpoint_dir} -> {checkpoint_dir}")
    
    all_results = {}
    for block in range(1, num_blocks + 1):
        results = run_senescence_analysis(
            block_num=block,
            checkpoint_dir=checkpoint_dir,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        if results:
            all_results[f'block_{block}'] = results
        print("\n" + "-"*70 + "\n")

    if all_results:
        summary_path = _save_cross_block_summary(all_results, checkpoint_dir)
        print(f"📋 Cross-block senescence summary saved to: {summary_path}")
    
    print("✅ All blocks analyzed!")
    return all_results


def _save_cross_block_summary(all_results: dict, checkpoint_dir: str) -> str:
    core_traits = [
        "NDVI",
        "NDRE",
        "PSRI",
        "PWI_900_970",
        "NDWI_860_1240",
        "MSI_1600_817",
        "f1450_depth",
        "f1450_area",
        "ANMB1450",
        "NPVSI_BLUE_NIR",
        "NPVSI_BLUE_RE",
        "NPVSI_BLUE_SWIR_RE",
    ]
    rows = []
    for block_name, results in sorted(all_results.items()):
        row = {
            "block": block_name,
            "transition_fraction": results.get("transition_fraction"),
        }
        for trait in core_traits:
            be_key = f"{trait}_BE_mean"
            pv_key = f"{trait}_PV_mean"
            npv_key = f"{trait}_NPV_mean"
            row[be_key] = results.get(be_key)
            row[pv_key] = results.get(pv_key)
            row[npv_key] = results.get(npv_key)
            if pv_key in results and npv_key in results:
                row[f"{trait}_NPV_minus_PV"] = float(results[npv_key] - results[pv_key])
            else:
                row[f"{trait}_NPV_minus_PV"] = None
            if be_key in results and npv_key in results:
                row[f"{trait}_NPV_minus_BE"] = float(results[npv_key] - results[be_key])
            else:
                row[f"{trait}_NPV_minus_BE"] = None
        rows.append(row)

    output_path = os.path.join(checkpoint_dir, 'senescence_analysis_all_blocks_summary.csv')
    os.makedirs(checkpoint_dir, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(output_path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run senescence analysis on trained models.")
    parser.add_argument(
        "block",
        nargs="?",
        default="1",
        help="Block number (1..N) or 'all'",
    )
    parser.add_argument(
        "--sensor_profile",
        default=None,
        help="Override SENSOR_PROFILE (e.g. mica, fx10, fx17)",
    )
    parser.add_argument(
        "--spectral_experiment_mode",
        default=None,
        help="Override SPECTRAL_EXPERIMENT_MODE (e.g. no_spectral, enhanced, previous_compat)",
    )
    parser.add_argument(
        "--senescence_mode",
        default=None,
        help="Override SENESCENCE_MODE (e.g. 10B, MICA, MULTISPEC, FX10, FX17, FX10+FX17)",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default=None,
        help="Override checkpoint directory (defaults to config_param.CHECKPOINT_DIR)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch size for senescence dataloader",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="num_workers for dataloader",
    )

    args = parser.parse_args()
    _apply_env_overrides(args)

    if str(args.block).lower() == "all":
        run_all_blocks(
            checkpoint_dir=args.checkpoint_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        block_num = int(args.block)
        run_senescence_analysis(
            block_num=block_num,
            checkpoint_dir=args.checkpoint_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
