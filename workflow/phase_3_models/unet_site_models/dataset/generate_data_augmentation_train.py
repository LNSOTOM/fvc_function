import os
import sys
import ctypes
import numpy as np
from pathlib import Path
from tqdm import tqdm

import time
from dask.distributed import Client, as_completed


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


if __name__ == "__main__":
    _bootstrap_env_libs()
_preload_env_shared_libs()

from dataset.calperum_dataset import CalperumDataset
from dataset.data_augmentation_wrapper import AlbumentationsTorchWrapper
from dataset.data_augmentation import get_train_augmentation, save_augmented_pair
from dataset.image_preprocessing import load_raw_multispectral_image
from dataset.mask_preprocessing import prep_mask_preserve_nan
from dataset.tile_filters import extract_tile_id_from_path, load_augmentation_excluded_tile_ids
import config_param
import shutil


def _align_native_image_mask_shapes(image_np, mask_np):
    """Align image/mask to a shared native spatial size without forcing PATCH_SIZE.

    Source predictor/mask pairs can differ by one pixel on disk (for example 614x614
    image vs 615x615 mask). For offline augmentation we want to keep the native tile
    size, so reconcile to the common minimum size rather than using the training patch
    size (256).
    """
    if image_np.ndim != 3:
        raise ValueError(f"Expected image as [C,H,W], got shape={image_np.shape}")
    if mask_np.ndim != 2:
        raise ValueError(f"Expected mask as [H,W], got shape={mask_np.shape}")

    image_h, image_w = image_np.shape[1:]
    mask_h, mask_w = mask_np.shape
    if (image_h, image_w) == (mask_h, mask_w):
        return image_np, mask_np

    target_h = min(image_h, mask_h)
    target_w = min(image_w, mask_w)
    if target_h <= 0 or target_w <= 0:
        raise ValueError(
            "Invalid target size while aligning image/mask: "
            f"image={image_np.shape}, mask={mask_np.shape}"
        )

    def _center_crop_pad_hw_rect(arr_hw, out_h, out_w, pad_value):
        current_h, current_w = arr_hw.shape

        pad_h = max(0, out_h - current_h)
        pad_w = max(0, out_w - current_w)
        if pad_h > 0 or pad_w > 0:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            arr_hw = np.pad(
                arr_hw,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=pad_value,
            )
            current_h, current_w = arr_hw.shape

        if current_h > out_h:
            top = (current_h - out_h) // 2
            arr_hw = arr_hw[top : top + out_h, :]
        if current_w > out_w:
            left = (current_w - out_w) // 2
            arr_hw = arr_hw[:, left : left + out_w]
        return arr_hw

    aligned_image = np.stack(
        [_center_crop_pad_hw_rect(band, target_h, target_w, 0) for band in image_np],
        axis=0,
    )
    aligned_mask = _center_crop_pad_hw_rect(mask_np, target_h, target_w, np.nan)

    return aligned_image, aligned_mask


##option a): slower
# def generate_filtered_augmentations_from_train_only(train_indices, block_idx):
#     """
#     Generate augmentations only for training indices and save them to disk.
#     This avoids data leakage from validation/test data.
#     """

#     # Setup output directories for this block
#     output_dir_img = f'/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense/aug/block{block_idx}/predictor_5b'
#     output_dir_mask = f'/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense/aug/block{block_idx}/mask_fvc'
    
#     # Clear old augmentations if they exist
#     if os.path.exists(output_dir_img):
#         shutil.rmtree(output_dir_img)
#     if os.path.exists(output_dir_mask):
#         shutil.rmtree(output_dir_mask)
        
#     os.makedirs(output_dir_img, exist_ok=True)
#     os.makedirs(output_dir_mask, exist_ok=True)

#     # Load dataset with no transform
#     dataset = CalperumDataset(
#         image_folders=config_param.SUBSAMPLE_IMAGE_DIR,
#         mask_folders=config_param.SUBSAMPLE_MASK_DIR,
#         transform=None
#     )

#     # Set up augmentation transform
#     albumentations_transform = get_train_augmentation()
#     alb_wrapper = AlbumentationsTorchWrapper(albumentations_transform, debug=False)
#     NUM_AUG_PER_IMAGE = 2

#     print(f"🔁 Generating {NUM_AUG_PER_IMAGE} augmentations for each of the {len(train_indices)} training samples (Block {block_idx})")

#     # Get all file paths directly from the directories
#     orig_img_dir = config_param.SUBSAMPLE_IMAGE_DIR[0]
#     orig_mask_dir = config_param.SUBSAMPLE_MASK_DIR[0]
#     orig_img_files = sorted([f for f in os.listdir(orig_img_dir) if f.endswith('.tif')])
#     orig_mask_files = sorted([f for f in os.listdir(orig_mask_dir) if f.endswith('.tif')])

#     for count, idx in enumerate(tqdm(train_indices, desc="Augmenting training data")):
#         # Get file paths directly using the index
#         img_path = os.path.join(orig_img_dir, orig_img_files[idx])
#         mask_path = os.path.join(orig_mask_dir, orig_mask_files[idx])

#         # Load image/mask as NumPy arrays (NaN-aware)
#         image_np, _ = load_raw_multispectral_image(img_path)
#         mask_np, _ = prep_mask_preserve_nan(mask_path)

#         # Debug info
#         if count % 10 == 0:  # Print every 10th image to reduce output
#             print(f"[{count}] {os.path.basename(img_path)}")
#             print(f" - Image shape: {image_np.shape}, range: ({np.nanmin(image_np):.3f}, {np.nanmax(image_np):.3f})")
#             print(f" - Mask shape: {mask_np.shape}, unique: {np.unique(mask_np[~np.isnan(mask_np)])}")

#         for aug_idx in range(1, NUM_AUG_PER_IMAGE + 1):
#             aug_image_np, aug_mask_np = alb_wrapper(image_np, mask_np)

#             # Save augmented pair
#             save_augmented_pair(
#                 img_path, mask_path,
#                 aug_image_np, aug_mask_np,
#                 aug_idx,
#                 output_dir_img, output_dir_mask
#             )

#     print(f"\n✅ Done augmenting training set for Block {block_idx}")
#     print(f"   - Augmentations saved to: {output_dir_img} and {output_dir_mask}")
#     print(f"   - Total augmented images created: {len(train_indices) * NUM_AUG_PER_IMAGE}")

################
## option b): faster with Dask parallel processing
def process_augmentation_task(task_data):
    """Process a single augmentation task"""
    img_path, mask_path, aug_idx, output_dir_img, output_dir_mask = task_data
    
    try:
        # Load source tiles at native on-disk size for offline augmentation output.
        image_np, _ = load_raw_multispectral_image(img_path, patch_size_override=None)
        mask_np, _ = prep_mask_preserve_nan(mask_path, patch_size_override=None)
        image_np, mask_np = _align_native_image_mask_shapes(image_np, mask_np)
        
        # Set up augmentation transform - needed for each worker
        albumentations_transform = get_train_augmentation()
        alb_wrapper = AlbumentationsTorchWrapper(albumentations_transform, debug=False)
        
        # Apply augmentation
        aug_image_np, aug_mask_np = alb_wrapper(image_np, mask_np)
        
        # Save augmented pair
        save_augmented_pair(
            img_path, mask_path,
            aug_image_np, aug_mask_np,
            aug_idx,
            output_dir_img, output_dir_mask
        )      
        # Free memory explicitly
        del image_np, mask_np, aug_image_np, aug_mask_np
        import gc
        gc.collect()  # Force garbage collection
        
        return {
            "status": "success", 
            "file": os.path.basename(img_path), 
            "aug_idx": aug_idx
        }
    except Exception as e:
        return {
            "status": "error", 
            "file": os.path.basename(img_path) if 'img_path' in locals() else "unknown", 
            "aug_idx": aug_idx if 'aug_idx' in locals() else "unknown",
            "error": str(e)
        }

def generate_filtered_augmentations_from_train_only(train_indices, block_idx, augmentation_excluded_tile_ids=None):
    """
    Generate augmentations only for training indices and save them to disk.
    This avoids data leakage from validation/test data.
    Uses Dask for parallel processing.
    """
    start_time = time.time()
    
    # Write augmentations to the configured augmentation pool, which may be
    # shared by several spectral/checkpoint experiments.
    output_dir_img = os.path.join(config_param.AUG_IMAGE_DIR, f'block{block_idx}/predictor_10b')
    output_dir_mask = os.path.join(config_param.AUG_MASK_DIR, f'block{block_idx}/mask_fvc')
    signature_file = os.path.join(config_param.AUG_IMAGE_DIR, f'block{block_idx}/signature.txt')
    
    # Clear old augmentations if they exist
    if os.path.exists(output_dir_img):
        shutil.rmtree(output_dir_img)
    if os.path.exists(output_dir_mask):
        shutil.rmtree(output_dir_mask)
        
    os.makedirs(output_dir_img, exist_ok=True)
    os.makedirs(output_dir_mask, exist_ok=True)

    # How many augmentations to generate per original training sample.
    default_num_aug = 1
    try:
        NUM_AUG_PER_IMAGE = int(os.getenv("NUM_AUG_PER_IMAGE", str(default_num_aug)).strip())
    except Exception:
        NUM_AUG_PER_IMAGE = default_num_aug
    NUM_AUG_PER_IMAGE = max(1, NUM_AUG_PER_IMAGE)
    
    _disable_subsampling = os.getenv("DISABLE_SUBSAMPLING", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }

    # Augmentations must be generated from the same on-disk ordering as the dataset
    # indices passed in from block_cross_validation.
    # - When subsampling is enabled, indices refer to the SUBSAMPLE_* cached tiles.
    # - When DISABLE_SUBSAMPLING=1, indices refer to the original IMAGE_FOLDER/MASK_FOLDER.
    if _disable_subsampling:
        source_image_dirs = list(config_param.IMAGE_FOLDER)
        source_mask_dirs = list(config_param.MASK_FOLDER)
    else:
        source_image_dirs = list(config_param.SUBSAMPLE_IMAGE_DIR)
        source_mask_dirs = list(config_param.SUBSAMPLE_MASK_DIR)

    source_dataset = CalperumDataset(
        image_folders=source_image_dirs,
        mask_folders=source_mask_dirs,
        transform=None,
    )
    source_pairs = list(getattr(source_dataset, "image_filenames", []))
    if not source_pairs:
        raise ValueError(
            "No source predictor/mask pairs found for augmentation. "
            f"image_dirs={source_image_dirs}, mask_dirs={source_mask_dirs}"
        )

    if augmentation_excluded_tile_ids is None:
        augmentation_excluded_tile_ids = load_augmentation_excluded_tile_ids(
            getattr(config_param, "DEFAULT_TRAIN_ONLY_TILE_IDS_FILE", "")
        )
    augmentation_excluded_tile_ids = set(augmentation_excluded_tile_ids)
    
    # Create tasks list - each task is (image_path, mask_path, aug_idx, output_dirs)
    tasks = []
    skipped_tile_ids = set()
    for idx in train_indices:
        if idx < 0 or idx >= len(source_pairs):
            raise IndexError(
                "Train index out of range for subsample folders. "
                f"idx={idx}, n_pairs={len(source_pairs)}. "
                "This usually means the subsampled predictor/mask dataset and the train indices "
                "were built from different source orders."
            )

        img_path, mask_path = source_pairs[idx]
        tile_id = extract_tile_id_from_path(img_path)
        if tile_id in augmentation_excluded_tile_ids:
            skipped_tile_ids.add(tile_id)
            continue
        
        for aug_idx in range(1, NUM_AUG_PER_IMAGE + 1):
            tasks.append((img_path, mask_path, aug_idx, output_dir_img, output_dir_mask))
    
    print(
        f"🔁 Generating {NUM_AUG_PER_IMAGE} augmentation(s) per original "
        f"for {len(train_indices)} training samples (Block {block_idx})"
    )
    if skipped_tile_ids:
        print(
            f"⏭️ Skipping augmentation for tile IDs: {sorted(skipped_tile_ids)} "
            f"(from exclusion list {sorted(augmentation_excluded_tile_ids)})"
        )
    print(f"📥 Augmentation source predictor dirs: {source_image_dirs}")
    print(f"📥 Augmentation source mask dirs: {source_mask_dirs}")
    print(f"🚀 Using Dask for parallel processing ({len(tasks)} total tasks)")

    if not tasks:
        with open(signature_file, 'w') as f:
            f.write(f"Block: {block_idx}\n")
            f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Source predictor dirs: {source_image_dirs}\n")
            f.write(f"Source mask dirs: {source_mask_dirs}\n")
            f.write(f"Source pair count: {len(source_pairs)}\n")
            f.write(f"Train indices count: {len(train_indices)}\n")
            f.write(f"Augmentations per image: {NUM_AUG_PER_IMAGE}\n")
            f.write(f"Excluded tile IDs: {sorted(augmentation_excluded_tile_ids)}\n")
            f.write("Success rate: 0/0\n")
        print(f"\n✅ No augmentable training tiles remained for Block {block_idx} after exclusions")
        print(f"   - Augmentations saved to: {output_dir_img} and {output_dir_mask}")
        return 0
    
    # Calculate optimal workers - use up to N-1 cores, cap at 8 for stability
    default_workers = max(1, min(os.cpu_count() - 1, 8))
    try:
        n_workers = int(os.getenv("AUG_DASK_WORKERS", str(default_workers)).strip())
    except Exception:
        n_workers = default_workers
    n_workers = max(1, min(n_workers, 32))
    
    # Start Dask client for parallel processing
    with Client(n_workers=n_workers, threads_per_worker=1, processes=True) as client:
        print(f"Dask dashboard available at: {client.dashboard_link}")
        
        # Submit all tasks to Dask
        futures = []
        for task in tasks:
            futures.append(client.submit(process_augmentation_task, task))
        
        # Process results with progress tracking
        successful = 0
        failed = 0
        
        with tqdm(total=len(futures), desc="Generating augmentations") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result["status"] == "success":
                        successful += 1
                    else:
                        failed += 1
                        print(f"❌ Error processing {result['file']} (aug {result['aug_idx']}): {result.get('error', 'Unknown error')}")
                except Exception as e:
                    failed += 1
                    print(f"❌ Task failed: {str(e)}")
                pbar.update(1)
    
    # Create signature file with information about this augmentation run
    with open(signature_file, 'w') as f:
        f.write(f"Block: {block_idx}\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Source predictor dirs: {source_image_dirs}\n")
        f.write(f"Source mask dirs: {source_mask_dirs}\n")
        f.write(f"Source pair count: {len(source_pairs)}\n")
        f.write(f"Train indices count: {len(train_indices)}\n")
        f.write(f"Augmentations per image: {NUM_AUG_PER_IMAGE}\n")
        f.write(f"Excluded tile IDs: {sorted(augmentation_excluded_tile_ids)}\n")
        f.write(f"Success rate: {successful}/{len(tasks)}\n")
    
    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    
    print(f"\n✅ Done augmenting training set for Block {block_idx} in {elapsed_time:.2f} seconds")
    print(f"   - Success rate: {successful}/{len(tasks)} tasks ({successful/len(tasks)*100:.1f}%)")
    if failed > 0:
        print(f"   - Failed: {failed} tasks")
    print(f"   - Augmentations saved to: {output_dir_img} and {output_dir_mask}")
    
    return successful