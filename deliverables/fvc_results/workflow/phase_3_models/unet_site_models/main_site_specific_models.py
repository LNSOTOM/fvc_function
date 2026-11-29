import os
import sys
import ctypes
from pathlib import Path
import glob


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

# Optional: change multiprocessing start method to avoid GDAL/rasterio segfaults
# when DataLoader uses multiple workers (Linux default is usually 'fork').
# Usage examples:
#   MP_START_METHOD=spawn python ...
#   MP_START_METHOD=forkserver python ...
# Optional torch sharing strategy:
#   TORCH_SHARING_STRATEGY=file_system  (or: file_descriptor)
if __name__ == "__main__":
    _bootstrap_env_libs()
    _preload_env_shared_libs()

    _mp_start_method = os.getenv("MP_START_METHOD", "").strip().lower()
    if _mp_start_method:
        try:
            import multiprocessing as _mp

            _mp.set_start_method(_mp_start_method, force=True)
            print(f"Multiprocessing start method set to '{_mp_start_method}'.")

            # If using forkserver, start the server *now* (before importing native
            # libs like rasterio/GDAL) so worker processes don't inherit a
            # partially-initialized GDAL state from the parent.
            if _mp_start_method == "forkserver":
                try:
                    import multiprocessing.forkserver as _fs

                    _fs.ensure_running()
                    print("Forkserver is running (started early).")
                except Exception as e:
                    print(f"Warning: could not ensure forkserver is running. Reason: {e}")
        except Exception as e:
            print(f"Warning: could not set MP_START_METHOD={_mp_start_method}. Reason: {e}")

    _sharing = os.getenv("TORCH_SHARING_STRATEGY", "").strip().lower()
    if _sharing:
        try:
            import torch.multiprocessing as _tmp

            _tmp.set_sharing_strategy(_sharing)
            print(f"Torch sharing strategy set to '{_sharing}'.")
        except Exception as e:
            print(f"Warning: could not set TORCH_SHARING_STRATEGY={_sharing}. Reason: {e}")

    # Optional: dump Python tracebacks on fatal signals (helps debug segfaults).
    _enable_faulthandler = os.getenv("ENABLE_FAULTHANDLER", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if _enable_faulthandler:
        try:
            import faulthandler
            import signal

            fault_log = os.getenv("FAULT_LOG", "fault.log").strip() or "fault.log"
            _fault_fp = open(fault_log, "a", buffering=1)
            faulthandler.enable(file=_fault_fp, all_threads=True)
            # Register common fatal signals when available.
            for _sig in (getattr(signal, "SIGSEGV", None), getattr(signal, "SIGABRT", None), getattr(signal, "SIGBUS", None)):
                if _sig is not None:
                    try:
                        faulthandler.register(_sig, file=_fault_fp, all_threads=True)
                    except Exception:
                        pass
            print(f"Faulthandler enabled (writing to {fault_log}).")
        except Exception as e:
            print(f"Warning: could not enable faulthandler. Reason: {e}")

    # CRITICAL: Set GPU environment variables BEFORE importing torch
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '0')  # Enable async for multi-GPU
    # Respect user-provided CUDA_VISIBLE_DEVICES; default to the previous 7-GPU setup.
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,7')  # Use 7 GPUs (0-5,7), excluding GPU 6

    import torch
    import numpy as np
    import rasterio
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger

    from model.unet_module import UNetModule

    from dataset.image_preprocessing import load_raw_multispectral_image
    from dataset.calperum_dataset import CalperumDataset
    from dataset.data_loaders_fold_blockcross_subsampling import (
        combine_and_process_paths, get_dataset_splits, save_subsampled_data, plot_with_coordinates, extract_coordinates,
        block_cross_validation
    )

    from metrics.evaluation_bestmodel import ModelEvaluator, initialize_all_metrics 
    from metrics.loss_function_loop_blockcross_bestmodel import run_training_loop
    from metrics.metrics_plots import save_f1_violin_boxplot, save_iou_boxplot
    import config_param

    from rasterio.transform import Affine
    from map.plot_blocks_folds import plot_blocks_folds 

    import json
    from sklearn.cluster import KMeans
    import json
    from torchmetrics.classification import ConfusionMatrix
    import pandas as pd
    from collections import Counter

    # Optional deterministic seeding for repeated-run experiments (e.g. the
    # water-band ablation). Off unless GLOBAL_SEED is set, so existing runs
    # keep their previous behavior.
    _global_seed_raw = os.getenv("GLOBAL_SEED", "").strip()
    if _global_seed_raw:
        _global_seed = int(_global_seed_raw)
        pl.seed_everything(_global_seed, workers=True)
        print(f"GLOBAL_SEED={_global_seed}: seeded python/numpy/torch via pl.seed_everything.")


    def print_gpu_memory_usage(stage=""):
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        cached = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"{stage} - Allocated memory: {allocated:.2f} GB, Cached memory: {cached:.2f}")

    def log_message(message, log_file):
        log_directory = os.path.dirname(log_file)
        if not os.path.exists(log_directory):
            os.makedirs(log_directory, exist_ok=True)

        print(message)
        with open(log_file, 'a') as f:
            f.write(message + '\n')

    def class_names_for_plots():
        names = list(getattr(config_param, 'CLASS_NAMES', []))
        out_channels = int(getattr(config_param, 'OUT_CHANNELS', len(names) or 1))
        if len(names) < out_channels:
            names.extend([f"Class {i}" for i in range(len(names), out_channels)])
        return names[:out_channels]

    def setup_logging_and_checkpoints():
        ## logs outputs site-specific-models:
        # tb_logs_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low' #low
        # tb_logs_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium' #medium
        # tb_logs_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense' #dense    
        # tb_logs_path = '/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense' #dense
        # tb_logs_path = '/home/laura/dense_aug' #dense_aug'
        tb_logs_path = config_param.CHECKPOINT_DIR  # Use config directory
        os.makedirs(tb_logs_path, exist_ok=True)
        logger = TensorBoardLogger(save_dir=tb_logs_path, name="UNetModel_5b_v100")

        os.makedirs(config_param.CHECKPOINT_DIR, exist_ok=True)
        checkpoint_callback = ModelCheckpoint(
            monitor='val_loss',
            dirpath=config_param.CHECKPOINT_DIR,
            filename='unet_segmentation_{epoch:02d}_{val_loss:.2f}',
            save_top_k=1,
            mode='min'
        )
        return logger, checkpoint_callback

    def _checkpoint_state_dict(checkpoint):
        if not isinstance(checkpoint, dict):
            raise ValueError("Pretrained checkpoint did not contain a state_dict-like dictionary.")

        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            checkpoint = checkpoint["state_dict"]

        normalized = {}
        for key, value in checkpoint.items():
            normalized_key = key[len("module."):] if key.startswith("module.") else key
            normalized[normalized_key] = value
        return normalized

    def _latest_block_checkpoint(checkpoint_dir, block_num):
        pattern = os.path.join(checkpoint_dir, f"block_{block_num}_epoch_*.pth")
        candidates = glob.glob(pattern)
        if not candidates:
            return None

        def _epoch_number(path):
            name = os.path.basename(path)
            try:
                return int(name.rsplit("_epoch_", 1)[1].split(".", 1)[0])
            except Exception:
                return -1

        return max(candidates, key=_epoch_number)

    def _best_block_checkpoint(checkpoint_dir, block_num):
        best_models_file = os.path.join(checkpoint_dir, "best_model_paths_and_validation_losses.txt")
        if not os.path.exists(best_models_file):
            return None

        with open(best_models_file, "r") as f:
            for line in f:
                if f"Block {block_num}" not in line or "saved at:" not in line:
                    continue
                checkpoint_path = line.split("saved at:", 1)[1].split(" with validation", 1)[0].strip()
                if os.path.exists(checkpoint_path):
                    return checkpoint_path
        return None

    def _resolve_pretrained_weights_path(pretrained_path, block_idx):
        block_num = block_idx + 1 if block_idx is not None else 1
        try:
            pretrained_path = pretrained_path.format(
                block=block_num,
                block_num=block_num,
                block_idx=block_idx if block_idx is not None else 0,
            )
        except (KeyError, IndexError, ValueError):
            pass

        if os.path.isdir(pretrained_path):
            return (
                _best_block_checkpoint(pretrained_path, block_num)
                or _latest_block_checkpoint(pretrained_path, block_num)
                or pretrained_path
            )
        return pretrained_path

    def _load_pretrained_weights(model, block_idx=None):
        pretrained_path = getattr(config_param, "PRETRAINED_WEIGHTS_PATH", "")
        if not pretrained_path:
            return []

        pretrained_path = _resolve_pretrained_weights_path(pretrained_path, block_idx)

        if not os.path.exists(pretrained_path):
            message = f"Pretrained checkpoint not found: {pretrained_path}"
            if getattr(config_param, "PRETRAINED_WEIGHTS_REQUIRED", False):
                raise FileNotFoundError(message)
            print(f"Warning: {message}; continuing with random initialization.")
            return []

        checkpoint = torch.load(pretrained_path, map_location="cpu")
        pretrained_state = _checkpoint_state_dict(checkpoint)
        model_state = model.state_dict()

        compatible_state = {}
        skipped_excluded = []
        skipped_shape = []
        skipped_missing = []
        load_exclude_prefixes = tuple(getattr(config_param, "PRETRAINED_LOAD_EXCLUDE_PREFIXES", ()) or ())
        for key, value in pretrained_state.items():
            if load_exclude_prefixes and key.startswith(load_exclude_prefixes):
                skipped_excluded.append(key)
                continue
            if key not in model_state:
                skipped_missing.append(key)
                continue
            if model_state[key].shape != value.shape:
                skipped_shape.append((key, tuple(value.shape), tuple(model_state[key].shape)))
                continue
            compatible_state[key] = value

        if not compatible_state:
            raise ValueError(
                f"No shape-compatible pretrained tensors found in {pretrained_path}. "
                "Check SENSOR_PROFILE, SPECTRAL_EMBED_DIM, OUT_CHANNELS, and UNET_FEATURES."
            )

        model_state.update(compatible_state)
        model.load_state_dict(model_state)
        print(
            f"Loaded {len(compatible_state)} pretrained tensors from {pretrained_path} "
            f"({len(skipped_excluded)} excluded, {len(skipped_shape)} shape-mismatched, "
            f"{len(skipped_missing)} missing in target)."
        )
        if skipped_excluded:
            print("Excluded pretrained tensors skipped (first 10):")
            for key in skipped_excluded[:10]:
                print(f"  {key}")
        if skipped_shape:
            print("Shape-mismatched pretrained tensors skipped (first 10):")
            for key, source_shape, target_shape in skipped_shape[:10]:
                print(f"  {key}: checkpoint {source_shape} -> model {target_shape}")

        return list(compatible_state.keys())

    def _freeze_loaded_pretrained_weights(model, loaded_keys):
        if not loaded_keys or not getattr(config_param, "FREEZE_PRETRAINED_WEIGHTS", False):
            return

        exclude_prefixes = tuple(getattr(config_param, "PRETRAINED_FREEZE_EXCLUDE_PREFIXES", ()) or ())
        loaded_key_set = set(loaded_keys)
        frozen_params = 0
        trainable_loaded_params = 0

        for name, parameter in model.named_parameters():
            matching_keys = {name, f"{name}.weight", f"{name}.bias"}
            was_loaded = bool(loaded_key_set.intersection(matching_keys))
            if not was_loaded:
                continue
            if exclude_prefixes and name.startswith(exclude_prefixes):
                trainable_loaded_params += parameter.numel()
                continue
            parameter.requires_grad = False
            frozen_params += parameter.numel()

        print(
            f"Froze {frozen_params:,} parameters loaded from pretrained weights "
            f"({trainable_loaded_params:,} loaded parameters left trainable by exclusion)."
        )

    def setup_model_and_optimizer(block_idx=None):
        model = UNetModule().to(config_param.DEVICE)
        loaded_pretrained_keys = _load_pretrained_weights(model, block_idx=block_idx)
        _freeze_loaded_pretrained_weights(model, loaded_pretrained_keys)
        trainable_parameters = [p for p in model.parameters() if p.requires_grad]
        if not trainable_parameters:
            raise ValueError("No trainable parameters remain after applying pretrained freeze settings.")
        use_discriminative_lr_raw = os.getenv(
            "USE_DISCRIMINATIVE_LR",
            os.getenv("USE_STAGE2_DISCRIMINATIVE_LR", "0"),
        )
        use_discriminative_lr = use_discriminative_lr_raw.strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        if use_discriminative_lr:
            unet = model.model
            stage_lrs = {
                "spectral_adapter": float(os.getenv("STAGE2_ADAPTER_LR", "1e-4").strip()),
                "spectral_transformer": float(os.getenv("STAGE2_TRANSFORMER_LR", "5e-5").strip()),
                "encoder": float(os.getenv("STAGE2_ENCODER_LR", "1e-5").strip()),
                "decoder": float(os.getenv("STAGE2_DECODER_LR", "5e-5").strip()),
                "segmentation_head": float(os.getenv("STAGE2_SEGMENTATION_HEAD_LR", "5e-5").strip()),
                "other": float(os.getenv("STAGE2_OTHER_LR", str(config_param.LEARNING_RATE)).strip()),
            }
            seen_param_ids = set()
            param_groups = []

            def add_group(name, modules):
                params = []
                for module in modules:
                    if module is None:
                        continue
                    for parameter in module.parameters():
                        if not parameter.requires_grad:
                            continue
                        parameter_id = id(parameter)
                        if parameter_id in seen_param_ids:
                            continue
                        seen_param_ids.add(parameter_id)
                        params.append(parameter)
                if params:
                    param_groups.append({"params": params, "lr": stage_lrs[name], "name": name})

            add_group("spectral_adapter", [getattr(unet, "spectral_adapter", None)])
            add_group("spectral_transformer", [getattr(unet, "spectral_transformer", None)])
            add_group("encoder", [
                getattr(unet, "downs", None),
                getattr(unet, "bottleneck", None),
                getattr(unet, "spectral_attention_modules", None),
                getattr(unet, "spectral_fusion_modules", None),
            ])
            add_group("decoder", [getattr(unet, "ups", None)])
            add_group("segmentation_head", [getattr(unet, "final_conv", None)])

            remaining_params = []
            for parameter in model.parameters():
                if parameter.requires_grad and id(parameter) not in seen_param_ids:
                    seen_param_ids.add(id(parameter))
                    remaining_params.append(parameter)
            if remaining_params:
                param_groups.append({"params": remaining_params, "lr": stage_lrs["other"], "name": "other"})

            optimizer = torch.optim.AdamW(
                param_groups,
                betas=config_param.BETAS,
                weight_decay=config_param.WEIGHT_DECAY,
            )
            print("Using AdamW discriminative learning rates:")
            for group in optimizer.param_groups:
                group_params = sum(parameter.numel() for parameter in group["params"])
                print(f"  {group.get('name', 'unnamed')}: lr={group['lr']:.2e}, params={group_params:,}")
        else:
            optimizer = config_param.OPTIMIZER(
                trainable_parameters,
                lr=config_param.LEARNING_RATE,
                betas=config_param.BETAS,
                weight_decay=config_param.WEIGHT_DECAY
            )
        criterion = config_param.CRITERION
        return model, optimizer, criterion

    def save_model(model, model_checkpoint_path):
        torch.save(model.state_dict(), model_checkpoint_path)
        print(f"Model saved to {model_checkpoint_path}")

    def save_loss_metrics(train_losses, val_losses, output_dir):
        metrics_file_path = os.path.join(output_dir, 'loss_metrics.txt')
        with open(metrics_file_path, 'w') as f:
            for block_idx, (train_loss_list, val_loss_list) in enumerate(zip(train_losses, val_losses)):
                avg_train_loss_block = np.mean(train_loss_list)
                avg_val_loss_block = np.mean(val_loss_list)

                f.write(f"Block {block_idx + 1} Loss Metrics:\n")
                f.write(f"Training Losses per Epoch: {', '.join([f'{loss:.4f}' for loss in train_loss_list])}\n")
                f.write(f"Validation Losses per Epoch: {', '.join([f'{loss:.4f}' for loss in val_loss_list])}\n")
                f.write(f"Average Training Loss: {avg_train_loss_block:.4f}\n")
                f.write(f"Average Validation Loss: {avg_val_loss_block:.4f}\n\n")

            avg_train_loss_across_blocks = np.mean([np.mean(train_loss_list) for train_loss_list in train_losses])
            avg_val_loss_across_blocks = np.mean([np.mean(val_loss_list) for val_loss_list in val_losses])

            f.write("Average Loss Across All Blocks:\n")
            f.write(f"Overall Average Training Loss: {avg_train_loss_across_blocks:.4f}\n")
            f.write(f"Overall Average Validation Loss: {avg_val_loss_across_blocks:.4f}\n")

        print(f"Loss metrics saved at {metrics_file_path}")

    def save_average_loss_plot(train_losses, val_losses, max_epochs, output_dir):
        avg_train_loss_per_epoch = np.mean(train_losses, axis=0)
        avg_val_loss_per_epoch = np.mean(val_losses, axis=0)

        plt.figure(figsize=(10, 6))
        epochs = np.arange(1, max_epochs + 1)
        plt.plot(epochs, avg_train_loss_per_epoch, color='#fc3468', label='Average Train Loss Across All Blocks')
        plt.plot(epochs, avg_val_loss_per_epoch, color='blue', label='Average Validation Loss Across All Blocks')
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.title('Epoch vs. Average Loss Across All Blocks')
        plt.legend()
        plt.grid(True, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)

        # Fixed axes so plots are comparable across runs/sites.
        # Add a small right-side padding so the last epoch isn't glued to the border.
        plt.xlim(0, max_epochs + 1)
        plt.ylim(0.0, 1.05)

        if max_epochs >= 50:
            x_step = 10
        elif max_epochs >= 20:
            x_step = 5
        else:
            x_step = 1
        plt.xticks(np.arange(0, max_epochs + 1, x_step))

        # Y ticks: use uniform spacing so low-loss changes are easier to read,
        # and keep a little headroom above 1.000.
        y_ticks = [round(x, 1) for x in np.arange(0.0, 1.01, 0.1)]
        plt.yticks(y_ticks)
        ax = plt.gca()
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter('%.3f'))

        plot_file = os.path.join(output_dir, 'average_training_validation_loss_plot_across_blocks.png')
        plt.savefig(plot_file, dpi=300)
        # plt.show()
        plt.close()
        print(f"Average loss plot across all blocks saved as {plot_file}")

    def save_final_model_metrics(metrics, block_idx, output_dir):
        final_metrics_file_path = os.path.join(output_dir, f'final_model_metrics_block_{block_idx + 1}.txt')
        with open(final_metrics_file_path, 'w') as f:
            f.write(f"Final Model Metrics for Block {block_idx + 1} (After Last Epoch):\n")
            f.write(f"Accuracy: {metrics.get('accuracy', 0):.4f}\n")
            f.write(f"Precision: {', '.join([f'{p:.4f}' for p in metrics.get('precision', [])])}\n")
            f.write(f"Recall: {', '.join([f'{r:.4f}' for r in metrics.get('recall', [])])}\n")
            f.write(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in metrics.get('f1', [])])}\n")
            f.write(f"IoU: {', '.join([f'{iou:.4f}' for iou in metrics.get('iou', [])])}\n")
            f.write(f"MIoU: {metrics.get('miou', 0):.4f}\n")
            f.write(f"Unique classes: {', '.join(map(str, metrics.get('unique_classes', [])))}\n")
            f.write(f"Counts per class (%): {', '.join([f'{p:.2f}%' for p in metrics.get('counts_per_class_percentage', [])])}\n")
        print(f"Final model metrics for Block {block_idx + 1} saved at: {final_metrics_file_path}")

    def save_best_model_metrics(metrics, block_idx, output_dir):
        best_metrics_file_path = os.path.join(output_dir, f'best_model_metrics_block_{block_idx + 1}.txt')

        with open(best_metrics_file_path, 'w') as f:
            f.write(f"Best Model Metrics for Block {block_idx + 1}:\n")
            f.write(f"Accuracy: {metrics.get('accuracy', 0):.4f}\n")
            f.write(f"Precision: {', '.join([f'{p:.4f}' for p in metrics.get('precision', [])])}\n")
            f.write(f"Recall: {', '.join([f'{r:.4f}' for r in metrics.get('recall', [])])}\n")
            f.write(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in metrics.get('f1', [])])}\n")
            f.write(f"IoU: {', '.join([f'{iou:.4f}' for iou in metrics.get('iou', [])])}\n")
            f.write(f"MIoU: {metrics.get('miou', 0):.4f}\n")
            f.write(f"Unique Classes: {', '.join(map(str, metrics.get('unique_classes', [])))}\n")
            f.write(f"Counts per Class (%): {', '.join([f'{count:.2f}%' for count in metrics.get('counts_per_class_percentage', [])])}\n")

        print(f"Best model metrics for Block {block_idx + 1} saved at: {best_metrics_file_path}")

    def convert_ndarray_to_list(obj):
        """Recursively convert NumPy arrays, PyTorch tensors, and scalars to native Python types."""
        import torch

        if isinstance(obj, torch.Tensor):
            # Convert tensor to numpy first, then to list
            return obj.detach().cpu().numpy().tolist() if obj.numel() > 1 else obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_ndarray_to_list(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_ndarray_to_list(i) for i in obj]
        else:
            return obj

    def save_validation_metrics(metrics, block_idx, output_dir):
        # Convert any NumPy arrays to lists
        metrics = convert_ndarray_to_list(metrics)

        val_metrics_path = os.path.join(output_dir, f'block_{block_idx + 1}_val_metrics.json')
        with open(val_metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Validation metrics for Block {block_idx + 1} saved to {val_metrics_path}")

    def save_best_validation_metrics(metrics, block_idx, output_dir):
        # Convert any NumPy arrays and scalars to native Python types
        metrics = convert_ndarray_to_list(metrics)

        best_val_metrics_path = os.path.join(output_dir, f'block_{block_idx + 1}_best_val_metrics.json')
        with open(best_val_metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Best validation metrics for Block {block_idx + 1} saved to {best_val_metrics_path}")

    def check_water_presence():
        class_counts = Counter()
        total_pixels = 0
        files_with_water = 0
        total_files = 0

        print("Analyzing mask files for water presence...")

        for folder in config_param.SUBSAMPLE_MASK_DIR:
            for f in os.listdir(folder):
                if f.endswith('.tif'):
                    total_files += 1
                    mask_path = os.path.join(folder, f)

                    try:
                        # Load the mask
                        mask_tuple = CalperumDataset.load_mask(mask_path)
                        mask = mask_tuple[0] if isinstance(mask_tuple, tuple) else mask_tuple

                        # Count classes
                        valid_mask = mask[mask != -1]
                        if valid_mask.size == 0:
                            continue

                        unique, counts = np.unique(valid_mask, return_counts=True)
                        class_dict = dict(zip(unique, counts))

                        # Update the counter
                        class_counts.update(class_dict)
                        total_pixels += valid_mask.size

                        # Check if water (class 4) is present
                        if 4 in class_dict:
                            files_with_water += 1

                    except Exception as e:
                        print(f"Error processing {f}: {e}")

        # Calculate percentages
        class_percentages = {cls: (count / total_pixels) * 100 for cls, count in class_counts.items()}

        class_labels = {0: 'BE', 1: 'NPV', 2: 'PV', 3: 'SI', 4: 'WI'}

        print("\n=== Class Distribution ===")
        print(f"Total valid pixels: {total_pixels}")
        print(f"Files containing water (class 4): {files_with_water}/{total_files} ({files_with_water/total_files*100:.2f}%)")

        for cls in sorted(class_counts.keys()):
            label = class_labels.get(cls, f"Unknown-{cls}")
            count = class_counts[cls]
            percentage = class_percentages[cls]
            print(f"Class {cls} ({label}): {count:,} pixels ({percentage:.2f}%)")

        if 4 not in class_counts:
            print("\n⚠️ WATER CLASS (WI, class 4) IS NOT PRESENT IN THIS DATASET")
            print("Water exclusion is mandatory since this class doesn't exist in your data.")
        else:
            water_percentage = class_percentages[4]
            if water_percentage < 1.0:
                print(f"\n⚠️ WATER CLASS (WI) IS RARE: only {water_percentage:.2f}% of pixels")
                print("Water exclusion is recommended to avoid skewed metrics.")


    def main():
        # Environment variables already set at module import (see top of file)
        # Verify GPU availability
        print(f"\n{'='*70}")
        print(f"GPU Configuration:")
        print(f"  Available GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"{'='*70}\n")

        # --- ADD FLAG FOR AUGMENTATION CHOICE HERE ---
        USE_AUGMENTED_DATA = config_param.USE_AUGMENTED_DATA
        print(f"\n==== Data Augmentation ENABLED? {USE_AUGMENTED_DATA} ====\n")
        # ---------------------------------------------

        # --- ADD FLAG FOR WATER EXCLUSION HERE ---
        EXCLUDE_WATER = config_param.EXCLUDE_WATER
        print(f"\n==== Water Exclusion ENABLED? {EXCLUDE_WATER} ====\n")
        # check_water_presence()
        # -----------------------------------------

        logger, checkpoint_callback = setup_logging_and_checkpoints()

        ## outputs site-specific-models:
        # output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low' #low
        # output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium' #medium
        # output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense' #dense
        # output_dir = '/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense' #dense
        # output_dir = '/home/laura/dense_aug'
        output_dir = config_param.CHECKPOINT_DIR  # Use config directory
        os.makedirs(output_dir, exist_ok=True)

        image_dirs = config_param.IMAGE_FOLDER
        mask_dirs = config_param.MASK_FOLDER

        combined_data = combine_and_process_paths(image_dirs, mask_dirs)

        import shutil

        indices_save_path = os.path.join(output_dir, 'subsampled_indices.json')
        combined_indices_save_path = os.path.join(output_dir, 'combined_indices.json')  # Define the combined indices save path

        def _first_existing(paths):
            for p in paths:
                if p and os.path.exists(p):
                    return p
            return None

        # If we're reusing an existing subsample cache (e.g., mica_aug reusing mica),
        # allow loading indices from an existing JSON outside output_dir.
        candidate_indices = [indices_save_path]
        candidate_combined = [combined_indices_save_path]

        # Candidate from config (if provided)
        candidate_indices += list(getattr(config_param, 'INDICES_SAVE_PATHS', []) or [])
        candidate_combined += list(getattr(config_param, 'COMBINED_INDICES_SAVE_PATHS', []) or [])

        # Special-case: augmented profiles commonly want to reuse base-profile indices
        if getattr(config_param, 'SENSOR_PROFILE', '') == 'mica_aug':
            try:
                base_dir = output_dir.replace('MICA_aug', 'MICA')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') == 'mica01_stack_aug':
            try:
                base_dir = output_dir.replace('MICA01_STACK_aug', 'MICA01_STACK')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') == 'mica_spectral':
            try:
                base_dir = output_dir.replace('MICA_spectral', 'MICA')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') == 'mica_spectral_weights':
            try:
                base_dir = output_dir.replace('MICA_spectral_weights', 'MICA')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') == 'mica_spec_transformer':
            try:
                base_dir = output_dir.replace('MICA_spec_transformer', 'MICA')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') == 'mica_spec_transformer_weights':
            try:
                base_dir = output_dir.replace('MICA_spec_transformer_weights', 'MICA')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') in {'fx10_fx17', 'fx10_fx17_spectral', 'fx10_fx17_aug', 'fx10_fx17_aug_spectral', 'fx10_fx17_aug_spectral_weights', 'fx10_fx17_spectral_weights', 'fx10_fx17_spec_transformer', 'fx10_fx17_aug_spec_transformer', 'fx10_fx17_spec_transformer_weights', 'fx10_fx17_aug_spec_transformer_weights', 'fx10_spectral', 'fx10_spectral_weights', 'fx10_spec_transformer', 'fx10_spec_transformer_weights', 'fx10_aug', 'fx10_aug_spectral', 'fx10_aug_spectral_weights', 'fx10_aug_spec_transformer', 'fx10_aug_spec_transformer_weights'}:
            try:
                base_dir = output_dir
                if 'FX10_FX17_aug_spec_transformer_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_aug_spec_transformer_weights', 'FX10')
                if 'FX10_FX17_spec_transformer_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_spec_transformer_weights', 'FX10')
                elif 'FX10_FX17_aug_spectral_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_aug_spectral_weights', 'FX10')
                elif 'FX10_FX17_spectral_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_spectral_weights', 'FX10')
                elif 'FX10_FX17_aug_spec_transformer' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_aug_spec_transformer', 'FX10')
                elif 'FX10_FX17_spec_transformer' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_spec_transformer', 'FX10')
                elif 'FX10_FX17_aug_spectral' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_aug_spectral', 'FX10')
                elif 'FX10_FX17_aug' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_aug', 'FX10')
                elif 'FX10_FX17_spectral' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17_spectral', 'FX10')
                elif 'FX10_FX17' in base_dir:
                    base_dir = base_dir.replace('FX10_FX17', 'FX10')
                elif 'FX10_spectral_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_spectral_weights', 'FX10')
                elif 'FX10_spec_transformer_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_spec_transformer_weights', 'FX10')
                elif 'FX10_spec_transformer' in base_dir:
                    base_dir = base_dir.replace('FX10_spec_transformer', 'FX10')
                elif 'FX10_spectral' in base_dir:
                    base_dir = base_dir.replace('FX10_spectral', 'FX10')
                elif 'FX10_aug_spectral_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_aug_spectral_weights', 'FX10')
                elif 'FX10_aug_spec_transformer_weights' in base_dir:
                    base_dir = base_dir.replace('FX10_aug_spec_transformer_weights', 'FX10')
                elif 'FX10_aug_spec_transformer' in base_dir:
                    base_dir = base_dir.replace('FX10_aug_spec_transformer', 'FX10')
                elif 'FX10_aug_spectral' in base_dir:
                    base_dir = base_dir.replace('FX10_aug_spectral', 'FX10')
                else:
                    base_dir = base_dir.replace('FX10_aug', 'FX10')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass
        elif getattr(config_param, 'SENSOR_PROFILE', '') in {'fx17_spectral', 'fx17_spectral_weights', 'fx17_spec_transformer', 'fx17_spec_transformer_weights'}:
            try:
                base_dir = output_dir
                if 'FX17_spec_transformer_weights' in base_dir:
                    base_dir = base_dir.replace('FX17_spec_transformer_weights', 'FX17')
                elif 'FX17_spectral_weights' in base_dir:
                    base_dir = base_dir.replace('FX17_spectral_weights', 'FX17')
                elif 'FX17_spec_transformer' in base_dir:
                    base_dir = base_dir.replace('FX17_spec_transformer', 'FX17')
                else:
                    base_dir = base_dir.replace('FX17_spectral', 'FX17')
                candidate_indices.append(os.path.join(base_dir, 'subsampled_indices.json'))
                candidate_combined.append(os.path.join(base_dir, 'combined_indices.json'))
            except Exception:
                pass

        existing_indices_path = _first_existing(candidate_indices)
        existing_combined_path = _first_existing(candidate_combined)

        # If indices exist elsewhere but not in output_dir, copy for reproducibility.
        if existing_indices_path and existing_indices_path != indices_save_path and not os.path.exists(indices_save_path):
            try:
                shutil.copy2(existing_indices_path, indices_save_path)
                existing_indices_path = indices_save_path
                print(f"Reused existing subsample indices JSON -> {indices_save_path}")
            except Exception as e:
                print(f"Warning: failed to copy indices JSON from {existing_indices_path} to {indices_save_path}: {e}")

        if existing_combined_path and existing_combined_path != combined_indices_save_path and not os.path.exists(combined_indices_save_path):
            try:
                shutil.copy2(existing_combined_path, combined_indices_save_path)
                existing_combined_path = combined_indices_save_path
                print(f"Reused existing combined indices JSON -> {combined_indices_save_path}")
            except Exception as e:
                print(f"Warning: failed to copy combined indices JSON from {existing_combined_path} to {combined_indices_save_path}: {e}")

        subsampled_image_exists = all(
            os.path.exists(dir) and os.listdir(dir) 
            for dir in config_param.SUBSAMPLE_IMAGE_DIR
        )
        subsampled_mask_exists = all(
            os.path.exists(dir) and os.listdir(dir)
            for dir in config_param.SUBSAMPLE_MASK_DIR
        )

        _disable_subsampling = os.getenv("DISABLE_SUBSAMPLING", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }

        if _disable_subsampling:
            print("DISABLE_SUBSAMPLING=1: skipping subsample cache + filtering; using full on-disk dataset.")
            dataset = CalperumDataset(
                image_folders=image_dirs,
                mask_folders=mask_dirs,
                transform=config_param.DATA_TRANSFORM,
            )
            subsampled_indices = list(range(len(combined_data)))

        elif subsampled_image_exists and subsampled_mask_exists and existing_indices_path and os.path.exists(existing_indices_path):
            print(f"Subsampled image and mask files found in {config_param.SUBSAMPLE_IMAGE_DIR} and {config_param.SUBSAMPLE_MASK_DIR}, loading data...")

            _loaded = CalperumDataset.load_subsampled_data(config_param.SUBSAMPLE_IMAGE_DIR, config_param.SUBSAMPLE_MASK_DIR)
            if len(_loaded) == 3:
                images, masks, structure_masks = _loaded
            else:
                images, masks = _loaded
                structure_masks = None
            _imem = (images, masks, structure_masks) if structure_masks is not None else (images, masks)

            with open(existing_indices_path, 'r') as f:
                subsampled_indices = json.load(f)

            dataset = CalperumDataset(transform=config_param.DATA_TRANSFORM, in_memory_data=_imem)

        else:
            print("No subsampled image and mask files found. Performing subsampling and saving data...")

            # Subsampling parameters (primarily affects BE/soil-heavy tiles).
            # - SOIL_CLASS: class index treated as soil/BE (default 0)
            # - SOIL_THRESHOLD: % soil pixels above which a tile may be dropped (default 50)
            # - REMOVAL_RATIO: probability of removing a tile when above threshold (default 0.5)
            soil_class = int(os.getenv("SOIL_CLASS", "0"))
            soil_threshold = float(os.getenv("SOIL_THRESHOLD", "50"))
            removal_ratio = float(os.getenv("REMOVAL_RATIO", "0.5"))
            print(
                "Subsampling params: "
                f"SOIL_CLASS={soil_class}, SOIL_THRESHOLD={soil_threshold}, REMOVAL_RATIO={removal_ratio}"
            )

            dataset, subsampled_indices, subsampled_images, subsampled_masks = get_dataset_splits(
                image_folder=image_dirs, 
                mask_folder=mask_dirs, 
                combined_data=combined_data, 
                transform=config_param.DATA_TRANSFORM, 
                soil_threshold=soil_threshold, 
                soil_class=soil_class, 
                removal_ratio=removal_ratio, 
                num_classes=config_param.OUT_CHANNELS,
                indices_save_path=indices_save_path,
                combined_indices_save_path=combined_indices_save_path,
            )
            # Print or log subsampled indices
            print("Subsampled Indices:", subsampled_indices)

        # Perform KMeans on original data and save centroids
        coordinates = extract_coordinates(combined_data)  # Assume extract_coordinates is a function to get coordinates
        kmeans = KMeans(n_clusters=config_param.NUM_BLOCKS, init='k-means++', random_state=42).fit(coordinates)
        centroids = kmeans.cluster_centers_

        original_data_log_file = os.path.join(output_dir, 'original_data_logfile.txt')
        plot_with_coordinates(dataset, combined_data, log_file_path=original_data_log_file, num_blocks=config_param.NUM_BLOCKS)

        subsampled_data_log_file = os.path.join(output_dir, 'subsampled_data_logfile.txt')
        plot_with_coordinates(dataset, combined_data, indices=subsampled_indices, log_file_path=subsampled_data_log_file, num_blocks=config_param.NUM_BLOCKS)

        print(f"Subsampled Indices Length: {len(subsampled_indices)}")
        print(f"Number of Blocks: {config_param.NUM_BLOCKS}")

        # --- PASS THE AUGMENTATION FLAG TO block_cross_validation ---
        # Perform block cross-validation using the same centroids
        block_cv_splits = block_cross_validation(
            dataset=dataset,
            combined_data=[combined_data[i] for i in subsampled_indices],
            num_blocks=config_param.NUM_BLOCKS,
            kmeans_centroids=centroids,  # Pass the centroids to the function
            use_augmented_data=USE_AUGMENTED_DATA  # <--- IF AUGMENTED OR NOT!
        )

        # Keep separate trackers so per-phase average confusion matrices are not mixed.
        final_test_metrics_state = initialize_all_metrics(num_blocks=config_param.NUM_BLOCKS)
        final_val_metrics_state = initialize_all_metrics(num_blocks=config_param.NUM_BLOCKS)
        best_test_metrics_state = initialize_all_metrics(num_blocks=config_param.NUM_BLOCKS)
        best_val_metrics_state = initialize_all_metrics(num_blocks=config_param.NUM_BLOCKS)

        final_test_conf_matrices = []
        final_val_conf_matrices = []
        best_test_conf_matrices = []
        best_val_conf_matrices = []
        all_train_losses = []  # List to store training losses for each block
        all_val_losses = []  # List to store validation losses for each block

        best_model_paths = []  # List to store best model paths for each block
        best_val_losses = []   # List to store best validation losses for each block

        final_test_preds_across_blocks = []
        final_test_trues_across_blocks = []
        final_val_preds_across_blocks = []
        final_val_trues_across_blocks = []
        best_test_preds_across_blocks = []
        best_test_trues_across_blocks = []
        best_val_preds_across_blocks = []
        best_val_trues_across_blocks = []

        # Initialize lists to collect best model metrics and final model metrics across all blocks
        all_best_model_metrics = []
        all_final_model_metrics = []

        class_labels_for_plots = class_names_for_plots()

        # **Initialize structures for validation metrics**
        all_val_metrics = []
        all_best_val_metrics = []

        # Train, validate, and test using cross-validation splits
        for block_idx, (train_loader, val_loader, test_loader) in enumerate(block_cv_splits):
            if train_loader is None or val_loader is None or test_loader is None:
                print(f"Skipping block {block_idx + 1} due to missing data")
                continue

            model, optimizer, criterion = setup_model_and_optimizer(block_idx=block_idx)

            # Run training loop
            train_losses, val_losses, best_epoch_model_path, best_epoch_val_loss = run_training_loop(
                model, 
                train_loader, 
                val_loader, 
                optimizer, 
                criterion, 
                config_param.NUM_EPOCHS, 
                block_idx, 
                output_dir, 
                config_param.DEVICE, 
                logger
            )
            all_train_losses.append(train_losses)
            all_val_losses.append(val_losses)

            # Store the best model path and validation loss for the current block
            best_model_paths.append(best_epoch_model_path)
            best_val_losses.append(best_epoch_val_loss)

            # Evaluate the final model after the training loop (last epoch model) on the test set
            evaluator = ModelEvaluator(model, test_loader, device=config_param.DEVICE)
            final_metrics = evaluator.run_evaluation(
                block_idx,
                final_test_metrics_state,
                final_test_conf_matrices,
                save_average_artifacts=False,
            )
            all_final_model_metrics.append(final_metrics)
            final_test_preds_across_blocks.extend(final_metrics['all_preds'])
            final_test_trues_across_blocks.extend(final_metrics['all_trues'])
            # Save metrics for the final model on the test set
            save_final_model_metrics(final_metrics, block_idx, output_dir)

            # **Confusion Matrix Plotting for Final Model (Test Set)**
            evaluator.plot_confusion_matrix(
                final_metrics['all_preds'], final_metrics['all_trues'],
                class_labels=class_labels_for_plots, 
                output_dir=output_dir, block_idx=f"{block_idx}_final_test"
            )

            # **Evaluate the final model (last epoch model) on the validation set**
            print(f"Evaluating the final model (last epoch) for Block {block_idx + 1} on the validation set")
            val_evaluator = ModelEvaluator(model, val_loader, device=config_param.DEVICE)    
            # Evaluate the final model on the validation set
            val_final_metrics = val_evaluator.run_evaluation(
                block_idx,
                final_val_metrics_state,
                final_val_conf_matrices,
                save_average_artifacts=False,
            )
            all_val_metrics.append(val_final_metrics)
            final_val_preds_across_blocks.extend(val_final_metrics['all_preds'])
            final_val_trues_across_blocks.extend(val_final_metrics['all_trues'])
            # Save metrics for the final model's validation evaluation
            save_validation_metrics(val_final_metrics, block_idx, output_dir)

            # **Confusion Matrix Plotting for Final Model (Validation Set)**
            evaluator.plot_confusion_matrix(
                val_final_metrics['all_preds'], val_final_metrics['all_trues'],
                class_labels=class_labels_for_plots, 
                output_dir=output_dir, block_idx=f"{block_idx}_final_val"
            )

            # **Reload the best model for evaluation on both the test and validation sets**
            print(f"Loading the best model for Block {block_idx + 1} from {best_epoch_model_path}")
            model.load_state_dict(torch.load(best_epoch_model_path))

            # Run evaluation for the best model (test set)
            best_metrics = evaluator.run_evaluation(
                block_idx,
                best_test_metrics_state,
                best_test_conf_matrices,
                save_average_artifacts=False,
            )
            all_best_model_metrics.append(best_metrics)
            best_test_preds_across_blocks.extend(best_metrics['all_preds'])
            best_test_trues_across_blocks.extend(best_metrics['all_trues'])
            # Save metrics for the best model on the test set
            save_best_model_metrics(best_metrics, block_idx, output_dir)

            # **Confusion Matrix Plotting for Best Model (Test Set)**
            evaluator.plot_confusion_matrix(
                best_metrics['all_preds'], best_metrics['all_trues'],
                class_labels=class_labels_for_plots, 
                output_dir=output_dir, block_idx=f"{block_idx}_best_test"
            )

            # ** Run evaluation for the best model (validation set)**
            print(f"Evaluating the best model for Block {block_idx + 1} on the validation set")
            best_val_metrics = val_evaluator.run_evaluation(
                block_idx,
                best_val_metrics_state,
                best_val_conf_matrices,
                save_average_artifacts=False,
            )
            all_best_val_metrics.append(best_val_metrics)      
            best_val_preds_across_blocks.extend(best_val_metrics['all_preds'])
            best_val_trues_across_blocks.extend(best_val_metrics['all_trues'])
            # Save metrics for the best model's validation evaluation
            save_best_validation_metrics(best_val_metrics, block_idx, output_dir)

            # **Confusion Matrix Plotting for Best Model (Validation Set)**
            evaluator.plot_confusion_matrix(
                best_val_metrics['all_preds'], best_val_metrics['all_trues'],
                class_labels=class_labels_for_plots, 
                output_dir=output_dir, block_idx=f"{block_idx}_best_val"
            )
                # **End: Evaluation on Validation Set**

        # Save average loss plot across all blocks
        save_average_loss_plot(all_train_losses, all_val_losses, config_param.NUM_EPOCHS, output_dir)

        # Save metrics for each epoch
        save_loss_metrics(all_train_losses, all_val_losses, output_dir)

        # --- Plot evaluation metrics across blocks (Validation vs Test) ---
        try:
            default_class_names = ['BE', 'NPV', 'PV', 'SI', 'WI']
            class_index_to_name = {i: default_class_names[i] for i in range(min(config_param.OUT_CHANNELS, len(default_class_names)))}
            # Override with any explicit mapping from config (name -> idx)
            if hasattr(config_param, 'class_labels') and isinstance(config_param.class_labels, dict):
                for name, idx in config_param.class_labels.items():
                    if isinstance(idx, int):
                        class_index_to_name[idx] = str(name)

            # 1) Best model per block
            best_f1_plot_path = save_f1_violin_boxplot(
                val_metrics_by_block=all_best_val_metrics,
                test_metrics_by_block=all_best_model_metrics,
                class_index_to_name=class_index_to_name,
                output_dir=output_dir,
                filename='violin_boxplot_f1score_across_blocks_best.png',
                title='F1-Score Across Blocks (Best Model: Validation vs Test)'
            )
            best_iou_plot_path = save_iou_boxplot(
                val_metrics_by_block=all_best_val_metrics,
                test_metrics_by_block=all_best_model_metrics,
                class_index_to_name=class_index_to_name,
                output_dir=output_dir,
                filename='boxplot_iou_across_blocks_best.png',
                title='IoU Across Blocks (Best Model: Validation vs Test)'
            )

            # 2) Final (last-epoch) model per block
            final_f1_plot_path = save_f1_violin_boxplot(
                val_metrics_by_block=all_val_metrics,
                test_metrics_by_block=all_final_model_metrics,
                class_index_to_name=class_index_to_name,
                output_dir=output_dir,
                filename='violin_boxplot_f1score_across_blocks_final.png',
                title='F1-Score Across Blocks (Final Model: Validation vs Test)'
            )
            final_iou_plot_path = save_iou_boxplot(
                val_metrics_by_block=all_val_metrics,
                test_metrics_by_block=all_final_model_metrics,
                class_index_to_name=class_index_to_name,
                output_dir=output_dir,
                filename='boxplot_iou_across_blocks_final.png',
                title='IoU Across Blocks (Final Model: Validation vs Test)'
            )

            print(
                "Saved evaluation metric plots:\n"
                f"  BEST : {best_f1_plot_path} | {best_iou_plot_path}\n"
                f"  FINAL: {final_f1_plot_path} | {final_iou_plot_path}"
            )
        except Exception as e:
            print(f"Warning: could not generate evaluation metric plots: {e}")

        # **Calculate and Plot Average Metrics and Confusion Matrices**
        # **For Final Models on Test Set**
        avg_metrics_across_final_models_test = evaluator.calculate_average_metrics(all_final_model_metrics)
        if avg_metrics_across_final_models_test:
            print("\nAverage Metrics Across All Final Models (Test Set):")
            print(f"Accuracy: {avg_metrics_across_final_models_test['accuracy']:.4f}")
            print(f"Precision: {', '.join([f'{p:.4f}' for p in avg_metrics_across_final_models_test['precision']])}")
            print(f"Recall: {', '.join([f'{r:.4f}' for r in avg_metrics_across_final_models_test['recall']])}")
            print(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in avg_metrics_across_final_models_test['f1']])}")
            print(f"IoU: {', '.join([f'{iou:.4f}' for iou in avg_metrics_across_final_models_test['iou']])}")
            print(f"MIoU: {avg_metrics_across_final_models_test['miou']:.4f}")

            evaluator.save_average_metrics(
                avg_metrics_across_final_models_test,
                block_idx,
                output_dir,
                "Average Metrics Across All Final Models (Test Set)"
            )

            # **Plot Average Confusion Matrix for Final Models on Test Set**
            evaluator.calculate_and_save_average_confusion_matrix(
                final_test_conf_matrices,
                final_test_preds_across_blocks,
                final_test_trues_across_blocks,
                class_labels=class_labels_for_plots,
                output_dir=os.path.join(output_dir, 'final_test_avg')
            )

        # **For Final Models on Validation Set**
        avg_metrics_across_final_models_val = evaluator.calculate_average_metrics(all_val_metrics)
        if avg_metrics_across_final_models_val:
            print("\nAverage Metrics Across All Final Models (Validation Set):")
            print(f"Accuracy: {avg_metrics_across_final_models_val['accuracy']:.4f}")
            print(f"Precision: {', '.join([f'{p:.4f}' for p in avg_metrics_across_final_models_val['precision']])}")
            print(f"Recall: {', '.join([f'{r:.4f}' for r in avg_metrics_across_final_models_val['recall']])}")
            print(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in avg_metrics_across_final_models_val['f1']])}")
            print(f"IoU: {', '.join([f'{iou:.4f}' for iou in avg_metrics_across_final_models_val['iou']])}")
            print(f"MIoU: {avg_metrics_across_final_models_val['miou']:.4f}")

            evaluator.save_average_metrics(
                avg_metrics_across_final_models_val,
                block_idx,
                output_dir,
                "Average Metrics Across All Final Models (Validation Set)"
            )

            # **Plot Average Confusion Matrix for Final Models on Validation Set**
            evaluator.calculate_and_save_average_confusion_matrix(
                final_val_conf_matrices,
                final_val_preds_across_blocks,
                final_val_trues_across_blocks,
                class_labels=class_labels_for_plots,
                output_dir=os.path.join(output_dir, 'final_val_avg')
            )

        # **For Best Models on Test Set**
        avg_metrics_across_best_models_test = evaluator.calculate_average_metrics(all_best_model_metrics)
        if avg_metrics_across_best_models_test:
            print("\nAverage Metrics Across All Best Models (Test Set):")
            print(f"Accuracy: {avg_metrics_across_best_models_test['accuracy']:.4f}")
            print(f"Precision: {', '.join([f'{p:.4f}' for p in avg_metrics_across_best_models_test['precision']])}")
            print(f"Recall: {', '.join([f'{r:.4f}' for r in avg_metrics_across_best_models_test['recall']])}")
            print(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in avg_metrics_across_best_models_test['f1']])}")
            print(f"IoU: {', '.join([f'{iou:.4f}' for iou in avg_metrics_across_best_models_test['iou']])}")
            print(f"MIoU: {avg_metrics_across_best_models_test['miou']:.4f}")

            evaluator.save_average_metrics(
                avg_metrics_across_best_models_test,
                block_idx,
                output_dir,
                "Average Metrics Across All Best Models (Test Set)"
            )

            # **Plot Average Confusion Matrix for Best Models on Test Set**
            evaluator.calculate_and_save_average_confusion_matrix(
                best_test_conf_matrices,
                best_test_preds_across_blocks,
                best_test_trues_across_blocks,
                class_labels=class_labels_for_plots,
                output_dir=os.path.join(output_dir, 'best_test_avg')
            )

        # **For Best Models on Validation Set**
        avg_metrics_across_best_models_val = evaluator.calculate_average_metrics(all_best_val_metrics)
        if avg_metrics_across_best_models_val:
            print("\nAverage Metrics Across All Best Models (Validation Set):")
            print(f"Accuracy: {avg_metrics_across_best_models_val['accuracy']:.4f}")
            print(f"Precision: {', '.join([f'{p:.4f}' for p in avg_metrics_across_best_models_val['precision']])}")
            print(f"Recall: {', '.join([f'{r:.4f}' for r in avg_metrics_across_best_models_val['recall']])}")
            print(f"F1 Score: {', '.join([f'{f1:.4f}' for f1 in avg_metrics_across_best_models_val['f1']])}")
            print(f"IoU: {', '.join([f'{iou:.4f}' for iou in avg_metrics_across_best_models_val['iou']])}")
            print(f"MIoU: {avg_metrics_across_best_models_val['miou']:.4f}")

            evaluator.save_average_metrics(
                avg_metrics_across_best_models_val,
                block_idx,
                output_dir,
                "Average Metrics Across All Best Models (Validation Set)"
            )

            # **Plot Average Confusion Matrix for Best Models on Validation Set**
            evaluator.calculate_and_save_average_confusion_matrix(
                best_val_conf_matrices,
                best_val_preds_across_blocks,
                best_val_trues_across_blocks,
                class_labels=class_labels_for_plots,
                output_dir=os.path.join(output_dir, 'best_val_avg')
            )

        output_log_file = os.path.join(output_dir, "best_model_paths_and_validation_losses.txt")

        # Open the file in append mode
        with open(output_log_file, 'a') as log_file:
            # Print the best model paths and validation losses for all blocks to both console and file
            for block_idx, (best_model_path, best_val_loss) in enumerate(zip(best_model_paths, best_val_losses)):
                output_line = f"Best model for Block {block_idx + 1} saved at: {best_model_path} with validation loss: {best_val_loss:.4f}\n"
                print(output_line)  # Print to console
                log_file.write(output_line)  # Write to file

        # **OPTIONAL: Analyze Senescence After Training**
        print("\n" + "="*70)
        print("Training complete! To analyze senescence spectral signatures, run:")
        print("="*70)
        print("from example_senescence_analysis import analyze_senescence_from_model")
        print(f"analyze_senescence_from_model(model, val_loader, save_dir='{output_dir}/senescence')")
        print("="*70 + "\n")



    main()
