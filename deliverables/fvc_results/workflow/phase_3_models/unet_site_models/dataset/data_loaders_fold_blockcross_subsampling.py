import os
import re
import numpy as np
import torch
import shutil
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import rasterio
from rasterio.transform import Affine

import config_param
from dataset.calperum_dataset import CalperumDataset
from dataset.tile_filters import (
    extract_tile_id_from_path,
    load_augmentation_excluded_tile_ids,
    load_train_only_tile_ids,
)

from dask import delayed, compute
from dask.diagnostics import ProgressBar
import time

from dataset.threshold_be_subsampling import subsample_tiles, estimate_class_frequencies                                                                                          
from dataset.image_preprocessing import prep_normalise_image, load_raw_multispectral_image
from map.plot_blocks_folds import plot_blocks_folds
import json

from dataset.data_augmentation_wrapper import AlbumentationsTorchWrapper
from dataset.data_augmentation import get_train_augmentation, get_val_augmentation
from dataset.generate_data_augmentation_train import generate_filtered_augmentations_from_train_only


def _tile_sort_key(filename):
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    match = re.search(r'(?:mask_)?tiles_(?:multi|hyper)spectral_(\d+)', stem)
    if match:
        return (0, int(match.group(1)), stem)
    return (1, stem)


def _extract_tile_id_from_path(path):
    return extract_tile_id_from_path(path)


def _load_train_only_tile_ids():
    return load_train_only_tile_ids(
        getattr(config_param, "DEFAULT_TRAIN_ONLY_TILE_IDS_FILE", "")
    )


def _load_augmentation_excluded_tile_ids():
    return load_augmentation_excluded_tile_ids(
        getattr(config_param, "DEFAULT_TRAIN_ONLY_TILE_IDS_FILE", "")
    )


def _env_optional_int(name):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    return int(raw.strip())


def _env_flag(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(
        f"Invalid {name}='{raw}'. Allowed: 1/0, true/false, yes/no, on/off."
    )


def _env_manual_block_overrides(name="MANUAL_BLOCK_LABEL_OVERRIDES"):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return {}

    overrides = {}
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid {name} entry '{item}'. Expected tile_id:block_label pairs like 113:1"
            )
        tile_text, block_text = item.split(":", 1)
        overrides[int(tile_text.strip())] = int(block_text.strip())
    return overrides


def _get_manual_block_overrides():
    return _env_manual_block_overrides()


def _block_total_sse(coordinates, block_labels):
    total = 0.0
    for block in np.unique(block_labels):
        block_points = coordinates[block_labels == block]
        if len(block_points) == 0:
            continue
        centroid = block_points.mean(axis=0)
        total += float(np.sum((block_points - centroid) ** 2))
    return total


def _rebalance_block_labels(block_labels, coordinates, combined_data, log_file):
    if not _env_flag("AUTO_BALANCE_BLOCKS", False):
        return block_labels

    max_diff = _env_optional_int("BLOCK_BALANCE_MAX_DIFF")
    if max_diff is None:
        max_diff = 1
    if max_diff < 0:
        raise ValueError(f"BLOCK_BALANCE_MAX_DIFF must be >= 0, got {max_diff}")

    labels = np.array(block_labels, copy=True)

    while True:
        unique_blocks, counts = np.unique(labels, return_counts=True)
        count_map = {int(block): int(count) for block, count in zip(unique_blocks, counts)}
        largest_block = max(count_map, key=lambda block: (count_map[block], -block))
        smallest_block = min(count_map, key=lambda block: (count_map[block], block))

        if count_map[largest_block] - count_map[smallest_block] <= max_diff:
            break

        current_sse = _block_total_sse(coordinates, labels)
        best_choice = None

        for dataset_idx in np.where(labels == largest_block)[0]:
            candidate = labels.copy()
            candidate[dataset_idx] = smallest_block
            candidate_sse = _block_total_sse(coordinates, candidate)
            delta_sse = candidate_sse - current_sse

            if best_choice is None or delta_sse < best_choice[0]:
                best_choice = (delta_sse, dataset_idx, candidate)

        if best_choice is None:
            break

        _, dataset_idx, labels = best_choice
        tile_id = _extract_tile_id_from_path(combined_data[dataset_idx][2])
        log_message(
            "Auto-balanced block assignment: "
            f"tile {tile_id if tile_id is not None else dataset_idx} reassigned "
            f"from block {largest_block} to block {smallest_block}",
            log_file,
        )

    return labels


def _sample_indices(indices, sample_size, rng, label):
    if sample_size is None:
        return sorted(indices)
    if sample_size < 0:
        raise ValueError(f"{label} must be >= 0, got {sample_size}")
    if len(indices) < sample_size:
        raise ValueError(
            f"Not enough tiles available for {label}: requested {sample_size}, available {len(indices)}"
        )
    if len(indices) == sample_size:
        return sorted(indices)
    chosen = rng.choice(np.array(sorted(indices), dtype=np.int64), size=sample_size, replace=False)
    return sorted(int(x) for x in chosen.tolist())


def _tile_ids_for_indices(indices, combined_data):
    tile_ids = set()
    for idx in indices:
        tile_id = _extract_tile_id_from_path(combined_data[idx][2])
        tile_ids.add(idx if tile_id is None else tile_id)
    return tile_ids


def _indices_for_tile_ids(tile_ids, combined_data):
    tile_id_set = set(tile_ids)
    selected_indices = []
    for idx, (_, _, img_path, _) in enumerate(combined_data):
        tile_id = _extract_tile_id_from_path(img_path)
        lookup_id = idx if tile_id is None else tile_id
        if lookup_id in tile_id_set:
            selected_indices.append(idx)
    return sorted(selected_indices)


def _write_split_tile_list(output_path, indices, combined_data):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    lines = []
    for idx in sorted(indices):
        _, region_name, img_path, mask_path = combined_data[idx]
        tile_id = _extract_tile_id_from_path(img_path)
        tile_id_text = "unknown" if tile_id is None else str(tile_id)
        lines.append(
            "\t".join(
                [
                    tile_id_text,
                    str(idx),
                    region_name,
                    os.path.basename(img_path),
                    os.path.basename(mask_path),
                ]
            )
        )

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("tile_id\tdataset_index\tregion\timage_file\tmask_file\n")
        if lines:
            handle.write("\n".join(lines) + "\n")


def _dataset_backed_by_memory(dataset) -> bool:
    if isinstance(dataset, CalperumDataset):
        return hasattr(dataset, 'images') and hasattr(dataset, 'masks')
    if isinstance(dataset, Subset):
        return _dataset_backed_by_memory(dataset.dataset)
    if isinstance(dataset, ConcatDataset):
        return all(_dataset_backed_by_memory(child) for child in dataset.datasets)
    return False


def log_message(message, log_file):
    # Ensure the directory for the log file exists
    log_directory = os.path.dirname(log_file)
    if not os.path.exists(log_directory):
        os.makedirs(log_directory, exist_ok=True)
    
    # Write the log message
    print(message)
    with open(log_file, 'a') as f:
        f.write(message + '\n')

def combine_and_process_paths(image_dirs, mask_dirs):
    combined_data = []
    for img_dir, mask_dir in zip(image_dirs, mask_dirs):
        region_name = extract_region_name(img_dir)
        image_exts = {".tif", ".tiff", ".dat", ".img"}
        mask_exts = {".tif", ".tiff"}

        img_files = sorted(
            [
                f
                for f in os.listdir(img_dir)
                if os.path.splitext(f.lower())[1] in image_exts
            ],
            key=_tile_sort_key,
        )
        mask_files = sorted(
            [
                f
                for f in os.listdir(mask_dir)
                if os.path.splitext(f.lower())[1] in mask_exts
            ],
            key=_tile_sort_key,
        )
        mask_set = set(mask_files)
        
        for index, img_file in enumerate(img_files):
            img_stem = os.path.splitext(img_file)[0]

            # Extract the tile ID from image filename (ignore image extension)
            if "tiles_hyperspectral_" in img_stem:
                tile_id = img_stem.split("tiles_hyperspectral_", 1)[-1]
                mask_stem = f"mask_tiles_hyperspectral_{tile_id}"
            elif "tiles_multispectral_" in img_stem:
                tile_id = img_stem.split("tiles_multispectral_", 1)[-1]
                mask_stem = f"mask_tiles_multispectral_{tile_id}"
            else:
                print(f"Warning: Unrecognized image filename pattern: {img_file}")
                continue

            # Find matching mask (always GeoTIFF)
            mask_file = None
            for ext in (".tif", ".tiff"):
                candidate = mask_stem + ext
                if candidate in mask_set:
                    mask_file = candidate
                    break

            # Fallback: match any mask that contains the tile_id as a dot-separated
            # component, e.g. mask_fvc_3072.109.tif for tile_id 109.
            if mask_file is None:
                fallback_pattern = re.compile(
                    r'(?:^|\.)' + re.escape(tile_id) + r'\.(?:tif|tiff)$',
                    re.IGNORECASE,
                )
                for candidate_mask in mask_files:
                    if fallback_pattern.search(candidate_mask):
                        mask_file = candidate_mask
                        break

            if mask_file is None:
                print(f"Warning: No matching mask found for image {img_file}")
                print(f"  Expected mask: {mask_stem}.tif")
                print(f"  In directory: {mask_dir}")
                continue

            full_img_path = os.path.join(img_dir, img_file)
            full_mask_path = os.path.join(mask_dir, mask_file)
            combined_data.append((index, region_name, full_img_path, full_mask_path))
    
    return combined_data


def _count_aug_matchable_pairs(image_dir, mask_dir, excluded_tile_ids=None):
    image_exts = {".tif", ".tiff", ".dat", ".img"}
    mask_exts = {".tif", ".tiff"}
    excluded_tile_ids = excluded_tile_ids or set()

    try:
        image_files = sorted(
            [
                f
                for f in os.listdir(image_dir)
                if os.path.splitext(f.lower())[1] in image_exts
            ],
            key=_tile_sort_key,
        )
        mask_files = sorted(
            [
                f
                for f in os.listdir(mask_dir)
                if os.path.splitext(f.lower())[1] in mask_exts
            ],
            key=_tile_sort_key,
        )
    except Exception:
        return 0, 0, 0

    mask_set = set(mask_files)
    matched = 0
    unmatched = 0

    for image_file in image_files:
        tile_id = _extract_tile_id_from_path(image_file)
        if tile_id in excluded_tile_ids:
            continue

        image_stem = os.path.splitext(image_file)[0]

        if "tiles_hyperspectral_" in image_stem:
            base = image_stem.split("tiles_hyperspectral_", 1)[-1]
            prefix = image_stem.split("tiles_hyperspectral_", 1)[0]
            mask_stem = prefix + "mask_tiles_hyperspectral_" + base if prefix.startswith("aug") else "mask_tiles_hyperspectral_" + base
        elif "tiles_multispectral_" in image_stem:
            base = image_stem.split("tiles_multispectral_", 1)[-1]
            prefix = image_stem.split("tiles_multispectral_", 1)[0]
            mask_stem = prefix + "mask_tiles_multispectral_" + base if prefix.startswith("aug") else "mask_tiles_multispectral_" + base
        else:
            unmatched += 1
            continue

        has_mask = any((mask_stem + ext) in mask_set for ext in (".tif", ".tiff"))
        if has_mask:
            matched += 1
        else:
            unmatched += 1

    return len(image_files), len(mask_files), matched

def extract_region_name(path):
    match = re.search(r'/(low|medium|dense)/', path)
    return match.group(1) if match else "unknown"


def _filter_augmented_indices(image_filenames, excluded_tile_ids):
    if not excluded_tile_ids:
        return list(range(len(image_filenames)))

    kept_indices = []
    for idx, (img_path, _) in enumerate(image_filenames):
        tile_id = _extract_tile_id_from_path(img_path)
        if tile_id in excluded_tile_ids:
            continue
        kept_indices.append(idx)
    return kept_indices

def get_site_indices(combined_data):
    site_indices = {}
    for index, region_name, _, _ in combined_data:
        if region_name not in site_indices:
            site_indices[region_name] = []
        site_indices[region_name].append(index)
    return site_indices

def save_subsampled_data(
    subsampled_images, subsampled_masks, combined_data, subsampled_indices, 
    image_subsample_dir, mask_subsample_dir, indices_save_path, combined_indices_save_path
):
    if isinstance(image_subsample_dir, str):
        image_subsample_dir = [image_subsample_dir]
    if isinstance(mask_subsample_dir, str):
        mask_subsample_dir = [mask_subsample_dir]
    
    for img_dir in image_subsample_dir:
        os.makedirs(img_dir, exist_ok=True)
    for mask_dir in mask_subsample_dir:
        os.makedirs(mask_dir, exist_ok=True)
    
    for original_idx in subsampled_indices:
        _, _, img_path, mask_path = combined_data[original_idx]
        
        img_filename = os.path.basename(img_path)
        mask_filename = os.path.basename(mask_path)
        
        img_save_path = os.path.join(image_subsample_dir[0], img_filename)
        mask_save_path = os.path.join(mask_subsample_dir[0], mask_filename)

        # Preserve predictor metadata by copying the original raster (and sidecars)
        # instead of rewriting with rasterio.
        try:
            if not os.path.exists(img_save_path):
                shutil.copy2(img_path, img_save_path)
            # Copy ENVI header if present
            hdr_src = os.path.splitext(img_path)[0] + ".hdr"
            hdr_dst = os.path.splitext(img_save_path)[0] + ".hdr"
            if os.path.exists(hdr_src) and not os.path.exists(hdr_dst):
                shutil.copy2(hdr_src, hdr_dst)
            # Copy common GDAL sidecar
            aux_src = img_path + ".aux.xml"
            aux_dst = img_save_path + ".aux.xml"
            if os.path.exists(aux_src) and not os.path.exists(aux_dst):
                shutil.copy2(aux_src, aux_dst)
        except Exception as e:
            # Fall back to rewriting if copy fails.
            print(f"Warning: failed to copy predictor tile {img_path} -> {img_save_path}: {e}")

        # Read predictor profile (for mask alignment) without forcing a rewrite.
        with rasterio.open(img_path) as src_img:
            image_profile = src_img.profile
        
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
            mask_profile = src.profile

        mask_profile.update(
            height=image_profile["height"],
            width=image_profile["width"],
            transform=image_profile.get("transform"),
            crs=image_profile.get("crs"),
        )

        with rasterio.open(mask_save_path, 'w', **mask_profile) as dst:
            dst.write(mask, 1)

    with open(indices_save_path, 'w') as f:
        json.dump(subsampled_indices, f)
    
    combined_indices = {}
    for region, indices in get_site_indices(combined_data).items():
        combined_indices[region] = indices
    with open(combined_indices_save_path, 'w') as f:
        json.dump(combined_indices, f)

    print("Subsampled images saved in the following directories:")
    for img_dir in image_subsample_dir:
        print(img_dir)
    
    print("Subsampled masks saved in the following directories:")
    for mask_dir in mask_subsample_dir:
        print(mask_dir)
    print(f"Subsampled indices saved to {indices_save_path}")
    print(f"Combined data indices saved to {combined_indices_save_path}")
    
def extract_coordinates(combined_data):
    coordinates = []
    for _, _, img_path, _ in combined_data:
        try:
            image, profile = load_raw_multispectral_image(img_path)
            transform = profile.get('transform', None)

            if transform is None:
                raise ValueError(f"Transform is missing in the profile for {img_path}.")
            
            if not isinstance(transform, Affine):
                raise TypeError(f"Transform for {img_path} is not an Affine object.")
            
            # Extract coordinates using the transform
            coords = transform * (0, 0)
            coordinates.append(coords)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    if len(coordinates) == 0:
        raise ValueError("No coordinates extracted.")

    return np.array(coordinates)

def plot_with_coordinates(dataset, combined_data, indices=None, log_file_path="", crs="EPSG:7854", num_blocks=config_param.NUM_BLOCKS):
    coordinates = []

    # Extract coordinates from combined_data
    for idx, (_, _, img_path, _) in enumerate(combined_data):
        if indices is None or idx in indices:
            try:
                image, profile = load_raw_multispectral_image(img_path)
                transform = profile.get('transform', None)
                
                if transform is None:
                    raise ValueError(f"Transform is missing in the profile for {img_path}.")
                
                if not isinstance(transform, Affine):
                    raise TypeError(f"Transform for {img_path} is not an Affine object.")
                
                coords = transform * (0, 0)
                coordinates.append(coords)
            except Exception as e:
                log_message(f"Error processing {img_path}: {e}", log_file_path)

    if len(coordinates) == 0:
        log_message("No coordinates were extracted for plotting. Please check the input data.", log_file_path)
        raise ValueError("No coordinates extracted for plotting.")

    coordinates = np.array(coordinates)
    if coordinates.ndim == 1:
        coordinates = coordinates.reshape(-1, 1)

    log_message(f"Coordinates shape after reshaping: {coordinates.shape}", log_file_path)

    if coordinates.ndim != 2:
        raise ValueError(f"Expected coordinates to be 2D after reshaping, but got shape: {coordinates.shape}")

    kmeans = KMeans(n_clusters=num_blocks, init='k-means++', random_state=42).fit(coordinates)
    block_labels = kmeans.labels_

    # Initialize fold_assignments correctly as a dictionary of lists
    fold_assignments = {block: [] for block in np.unique(block_labels)}

    for block in np.unique(block_labels):
        fold_assignments[block] = {
            'train_indices': [],  # Initialize as empty lists
            'val_indices': [],
            'test_indices': []
        }

    # Plot using the block labels obtained from KMeans
    plot_blocks_folds(coordinates, block_labels, fold_assignments, crs=crs)


def get_dataset_splits(image_folder, mask_folder, combined_data, transform, soil_threshold, soil_class=0, removal_ratio=0.5, num_classes=config_param.OUT_CHANNELS, save_augmented=False, augmented_save_dir=None, indices_save_path='subsampled_indices.json', combined_indices_save_path='combined_indices.json'):
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low/logfile.txt' #low
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium/logfile.txt' #medium
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense/logfile.txt' #dense
    # log_file = '/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense/logfile.txt' #dense
    # log_file = '/home/laura/dense_aug/logfile.txt' #dense_aug
    log_file = os.path.join(config_param.CHECKPOINT_DIR, 'logfile.txt')  # Use config directory
    start_time = time.time()

    dataset = CalperumDataset(image_folder, mask_folder, transform=None, save_augmented=False, augmented_save_dir=None)
    
    def get_data(i):
        return dataset[i][0], dataset[i][1]
    
    with ProgressBar():
        lazy_results = [delayed(get_data)(i) for i in range(len(dataset))]
        images, masks = zip(*compute(*lazy_results))
    
    log_message(f"Data extraction time: {time.time() - start_time:.2f} seconds", log_file)
    
    total_size_before_subsampling = len(images)
    log_message(f"Total dataset size before subsampling: {total_size_before_subsampling}", log_file)
    
    original_class_frequencies = estimate_class_frequencies(masks, num_classes)
    log_message(f"Original Class Frequencies: {original_class_frequencies}", log_file)
    
    log_message("Subsampling the dataset...", log_file)
    subsample_start_time = time.time()
    subsampled_images, subsampled_masks, subsampled_indices = subsample_tiles(images, masks, soil_threshold, soil_class, removal_ratio)
    log_message(f"Subsampling time: {time.time() - subsample_start_time:.2f} seconds", log_file)

    subsampled_class_frequencies = estimate_class_frequencies(subsampled_masks, num_classes)
    log_message(f"Subsampled Class Frequencies: {subsampled_class_frequencies}", log_file)

    # Write subsampled tiles to the configured WRITE cache when available.
    # This prevents experiments like mica_aug (which may *read* from another cache)
    # from ever writing into the read-only/base cache.
    image_subsample_dir = getattr(config_param, 'SUBSAMPLE_IMAGE_DIR_WRITE', config_param.SUBSAMPLE_IMAGE_DIR)
    mask_subsample_dir = getattr(config_param, 'SUBSAMPLE_MASK_DIR_WRITE', config_param.SUBSAMPLE_MASK_DIR)
    save_subsampled_data(
        subsampled_images,
        subsampled_masks,
        combined_data,
        subsampled_indices,
        image_subsample_dir=image_subsample_dir,
        mask_subsample_dir=mask_subsample_dir,
        indices_save_path=indices_save_path,
        combined_indices_save_path=combined_indices_save_path,
    )

    log_message("Reloading the subsampled dataset for training...", log_file)
    _loaded = CalperumDataset.load_subsampled_data(image_subsample_dir, mask_subsample_dir)
    subsampled_images, subsampled_masks = _loaded[0], _loaded[1]

    dataset = CalperumDataset(image_folder, mask_folder, transform=transform, in_memory_data=_loaded)

    total_size_after_subsampling = len(subsampled_images)
    log_message(f"Total dataset size after subsampling: {total_size_after_subsampling}", log_file)

    return dataset, subsampled_indices, subsampled_images, subsampled_masks


def block_cross_validation(dataset, combined_data, num_blocks, kmeans_centroids=None, use_augmented_data=None, block_augmented_dataset=None):
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low/logfile.txt' #low
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium/logfile.txt' #medium
    # log_file = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense/logfile.txt' #dense
    # log_file = '/home/laura/dense_aug/logfile.txt' #dense_aug
    # log_file = '/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense/logfile.txt' #dense
    log_file = os.path.join(config_param.CHECKPOINT_DIR, 'logfile.txt')  # Use config directory
    # Determine whether to use augmentation
    use_aug = config_param.USE_AUGMENTED_DATA if use_augmented_data is None else use_augmented_data

    preload_augmented_in_memory = os.getenv("PRELOAD_AUGMENTED_IN_MEMORY", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    
    # Load datasets only once
    alb_train_transform = AlbumentationsTorchWrapper(get_train_augmentation())
    alb_val_transform = AlbumentationsTorchWrapper(get_val_augmentation())
    
    # Original dataset (subsampled data)
    # original_dataset = CalperumDataset(
    #     image_folders=config_param.SUBSAMPLE_IMAGE_DIR,
    #     mask_folders=config_param.SUBSAMPLE_MASK_DIR,
    #     transform=alb_val_transform  # Use validation transform for original data
    # )
    # Use the pre-loaded dataset instead of creating a new one
    original_dataset = dataset
    
    # Apply validation transform to the original dataset
    original_dataset.transform = alb_val_transform
    
    print(f"Using pre-loaded dataset with {len(original_dataset)} samples")
    print(f"Data augmentation: {'ENABLED' if use_aug else 'DISABLED'}")
    
    # Augmented dataset (if needed)
    # augmented_dataset = None
    # if use_aug:
        
    #     augmented_dataset = CalperumDataset(
    #         image_folders=[config_param.AUG_IMAGE_DIR],
    #         mask_folders=[config_param.AUG_MASK_DIR],
    #         transform=alb_train_transform
    #     )
    #     print(f"Loaded augmented dataset with {len(augmented_dataset)} samples")
        
    coordinates = []
    
    for idx, (_, _, img_path, _) in enumerate(combined_data):
        try:
            image, profile = load_raw_multispectral_image(img_path)
            transform = profile.get('transform', None)
            
            if transform is None:
                raise ValueError(f"Transform is missing in the profile for {img_path}.")
            
            if not isinstance(transform, Affine):
                raise TypeError(f"Transform for {img_path} is not an Affine object.")
            
            coords = transform * (0, 0)
            coordinates.append(coords)
        except Exception as e:
            log_message(f"Error processing {img_path}: {e}", log_file)

    if len(coordinates) == 0:
        log_message("No coordinates were extracted. Please check the input data.", log_file)
        raise ValueError("No coordinates extracted after subsampling.")

    coordinates = np.array(coordinates)
    if coordinates.ndim == 1:
        coordinates = coordinates.reshape(-1, 1)

    log_message(f"Coordinates shape after reshaping: {coordinates.shape}", log_file)

    if coordinates.ndim != 2:
        raise ValueError(f"Expected coordinates to be 2D after reshaping, but got shape: {coordinates.shape}")

    # Use provided centroids for clustering, if available
    if kmeans_centroids is not None:
        kmeans = KMeans(n_clusters=num_blocks, init=kmeans_centroids, n_init=1)
    else:
        kmeans = KMeans(n_clusters=num_blocks, init='k-means++', random_state=42)

    kmeans.fit(coordinates)
    block_labels = kmeans.labels_
    block_labels = _rebalance_block_labels(block_labels, coordinates, combined_data, log_file)

    manual_block_overrides = _get_manual_block_overrides()
    if manual_block_overrides:
        for dataset_idx, (_, _, img_path, _) in enumerate(combined_data):
            tile_id = _extract_tile_id_from_path(img_path)
            if tile_id is None or tile_id not in manual_block_overrides:
                continue

            old_block = int(block_labels[dataset_idx])
            new_block = int(manual_block_overrides[tile_id])
            if old_block == new_block:
                continue

            block_labels[dataset_idx] = new_block
            log_message(
                f"Manual block override applied: tile {tile_id} reassigned from block {old_block} to block {new_block}",
                log_file,
            )

    data_splits = []
    fold_assignments = {}
    train_only_tile_ids = _load_train_only_tile_ids()
    augmentation_excluded_tile_ids = _load_augmentation_excluded_tile_ids()
    split_lists_dir = os.path.join(config_param.CHECKPOINT_DIR, "split_tile_lists")
    explicit_split_dir = os.getenv("EXPLICIT_SPLIT_DIR", "").strip()
    fixed_train_count = _env_optional_int("FIXED_TRAIN_TILE_COUNT")
    fixed_val_count = _env_optional_int("FIXED_VAL_TILE_COUNT")
    fixed_test_count = _env_optional_int("FIXED_TEST_TILE_COUNT")
    split_seed = _env_optional_int("SPLIT_RANDOM_SEED")
    if split_seed is None:
        split_seed = 42

    use_fixed_counts = any(x is not None for x in (fixed_train_count, fixed_val_count, fixed_test_count))
    if use_fixed_counts and None in {fixed_train_count, fixed_val_count, fixed_test_count}:
        raise ValueError(
            "When using fixed split counts, set all of FIXED_TRAIN_TILE_COUNT, "
            "FIXED_VAL_TILE_COUNT, and FIXED_TEST_TILE_COUNT."
        )
    group_split_by_tile_id = _env_flag("GROUP_SPLIT_BY_TILE_ID", False)

    protected_dataset_indices = set()
    if train_only_tile_ids:
        for dataset_idx, (_, _, img_path, _) in enumerate(combined_data):
            tile_id = _extract_tile_id_from_path(img_path)
            if tile_id in train_only_tile_ids:
                protected_dataset_indices.add(dataset_idx)
        print(
            "Train-only tile protection enabled for tile IDs "
            f"{sorted(train_only_tile_ids)}; matched dataset indices: {sorted(protected_dataset_indices)}"
        )
    if augmentation_excluded_tile_ids:
        print(
            "Augmentation exclusion enabled for tile IDs "
            f"{sorted(augmentation_excluded_tile_ids)}"
        )

    def _subset_class_distribution(subset):
        class_counts = np.zeros(config_param.OUT_CHANNELS, dtype=np.int64)
        valid_pixels = 0
        for idx in subset.indices:
            batch = original_dataset[idx]
            mask = batch[1]
            mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else np.asarray(mask)
            valid_mask = mask_np[(mask_np >= 0) & (mask_np < config_param.OUT_CHANNELS)]
            if valid_mask.size == 0:
                continue
            valid_pixels += int(valid_mask.size)
            bincount = np.bincount(valid_mask.astype(np.int64), minlength=config_param.OUT_CHANNELS)
            class_counts += bincount[:config_param.OUT_CHANNELS]
        percentages = (class_counts / max(valid_pixels, 1)) * 100.0
        return class_counts.tolist(), [round(x, 2) for x in percentages.tolist()]
    
    # def get_dominant_class(dataset, idx):
    #     _, mask = dataset[idx]
    #     mask_np = mask.cpu().numpy() if hasattr(mask, 'cpu') else np.array(mask)
    #     mask_flat = mask_np[mask_np >= 0].flatten()  # Exclude -1
    #     if mask_flat.size == 0:
    #         return -1  # All void
    #     return np.bincount(mask_flat).argmax()

    explicit_split_indices = None
    if explicit_split_dir:
        if num_blocks != 1:
            raise ValueError("EXPLICIT_SPLIT_DIR is supported only with NUM_BLOCKS=1.")
        explicit_split_indices = {}
        path_to_index = {os.path.basename(item[2]): idx for idx, item in enumerate(combined_data)}
        for split_name in ("train", "val", "test"):
            split_path = os.path.join(explicit_split_dir, f"block_0_{split_name}_tiles.txt")
            if not os.path.isfile(split_path):
                raise FileNotFoundError(f"Missing explicit split list: {split_path}")
            indices = []
            with open(split_path, encoding="utf-8") as split_file:
                for line in split_file:
                    fields = line.rstrip("\n").split("\t")
                    if not fields or fields[0] == "tile_id":
                        continue
                    image_name = fields[3] if len(fields) > 3 else ""
                    if image_name not in path_to_index:
                        raise ValueError(
                            f"Explicit split image {image_name!r} was not found in the loaded dataset."
                        )
                    indices.append(path_to_index[image_name])
            explicit_split_indices[split_name] = indices
        if set(explicit_split_indices["train"]) & (
            set(explicit_split_indices["val"]) | set(explicit_split_indices["test"])
        ):
            raise ValueError("Explicit train split overlaps validation or test split.")
        if set(explicit_split_indices["val"]) & set(explicit_split_indices["test"]):
            raise ValueError("Explicit validation split overlaps test split.")
        print(
            "Using explicit one-fold split: "
            f"{len(explicit_split_indices['train'])} train, "
            f"{len(explicit_split_indices['val'])} val, "
            f"{len(explicit_split_indices['test'])} test samples"
        )

    for block in np.unique(block_labels):
        if explicit_split_indices is not None:
            train_indices = explicit_split_indices["train"]
            val_indices = explicit_split_indices["val"]
            test_indices = explicit_split_indices["test"]
        else:
            test_indices = [i for i in range(len(block_labels)) if block_labels[i] == block]
            train_val_indices = [i for i in range(len(block_labels)) if block_labels[i] != block]

            if protected_dataset_indices:
                protected_in_test = sorted(idx for idx in test_indices if idx in protected_dataset_indices)
                if protected_in_test:
                    test_indices = [idx for idx in test_indices if idx not in protected_dataset_indices]
                    train_val_indices = sorted(set(train_val_indices).union(protected_in_test))
                    print(
                        f"Block {block}: moved protected tiles from test to train/val pool: {protected_in_test}"
                    )

            if len(train_val_indices) == 0 or len(test_indices) == 0:
                log_message(f"Skipping block {block} due to insufficient data.", log_file)
                continue

            if use_fixed_counts:
                rng = np.random.RandomState(split_seed + int(block))
                if group_split_by_tile_id:
                    candidate_test_tile_ids = sorted(_tile_ids_for_indices(test_indices, combined_data))
                    test_tile_ids = _sample_indices(candidate_test_tile_ids, fixed_test_count, rng, "FIXED_TEST_TILE_COUNT")
                    unsampled_test_tile_ids = sorted(set(candidate_test_tile_ids) - set(test_tile_ids))

                    train_val_tile_ids = _tile_ids_for_indices(train_val_indices, combined_data)
                    train_val_tile_ids.update(unsampled_test_tile_ids)
                    train_val_tile_ids.difference_update(test_tile_ids)

                    protected_available_for_train = sorted(tile_id for tile_id in train_val_tile_ids if tile_id in train_only_tile_ids)
                    if len(protected_available_for_train) > fixed_train_count:
                        raise ValueError(
                            "Number of mandatory training tiles exceeds FIXED_TRAIN_TILE_COUNT: "
                            f"mandatory={len(protected_available_for_train)}, requested_train={fixed_train_count}"
                        )

                    val_pool = sorted(tile_id for tile_id in train_val_tile_ids if tile_id not in train_only_tile_ids)
                    val_tile_ids = _sample_indices(val_pool, fixed_val_count, rng, "FIXED_VAL_TILE_COUNT")

                    train_pool = sorted(tile_id for tile_id in train_val_tile_ids if tile_id not in set(val_tile_ids) and tile_id not in train_only_tile_ids)
                    extra_train_needed = fixed_train_count - len(protected_available_for_train)
                    sampled_train_tile_ids = _sample_indices(train_pool, extra_train_needed, rng, "FIXED_TRAIN_TILE_COUNT")
                    train_tile_ids = sorted(protected_available_for_train + sampled_train_tile_ids)

                    train_indices = _indices_for_tile_ids(train_tile_ids, combined_data)
                    val_indices = _indices_for_tile_ids(val_tile_ids, combined_data)
                    test_indices = _indices_for_tile_ids(test_tile_ids, combined_data)
                else:
                    candidate_test_indices = sorted(test_indices)
                    test_indices = _sample_indices(candidate_test_indices, fixed_test_count, rng, "FIXED_TEST_TILE_COUNT")
                    unsampled_test_indices = sorted(set(candidate_test_indices) - set(test_indices))
                    if unsampled_test_indices:
                        train_val_indices = sorted(set(train_val_indices).union(unsampled_test_indices))

                    protected_available_for_train = sorted(idx for idx in train_val_indices if idx in protected_dataset_indices)
                    if len(protected_available_for_train) > fixed_train_count:
                        raise ValueError(
                            "Number of mandatory training tiles exceeds FIXED_TRAIN_TILE_COUNT: "
                            f"mandatory={len(protected_available_for_train)}, requested_train={fixed_train_count}"
                        )

                    val_pool = sorted(idx for idx in train_val_indices if idx not in protected_dataset_indices)
                    val_indices = _sample_indices(val_pool, fixed_val_count, rng, "FIXED_VAL_TILE_COUNT")

                    train_pool = sorted(idx for idx in train_val_indices if idx not in set(val_indices) and idx not in protected_dataset_indices)
                    extra_train_needed = fixed_train_count - len(protected_available_for_train)
                    sampled_train = _sample_indices(train_pool, extra_train_needed, rng, "FIXED_TRAIN_TILE_COUNT")
                    train_indices = sorted(protected_available_for_train + sampled_train)

                print(
                    f"Block {block}: using fixed split counts "
                    f"train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}"
                )
            else:
                train_indices, val_indices = train_test_split(train_val_indices, test_size=0.25, random_state=42)
                if protected_dataset_indices:
                    protected_in_val = sorted(idx for idx in val_indices if idx in protected_dataset_indices)
                    if protected_in_val:
                        val_indices = [idx for idx in val_indices if idx not in protected_dataset_indices]
                        train_indices = sorted(set(train_indices).union(protected_in_val))
                        print(
                            f"Block {block}: moved protected tiles from validation to training: {protected_in_val}"
                        )

                    protected_missing_from_train = sorted(idx for idx in protected_dataset_indices if idx not in test_indices and idx not in train_indices)
                    if protected_missing_from_train:
                        train_indices = sorted(set(train_indices).union(protected_missing_from_train))

        # train_indices, val_indices = train_test_split(train_val_indices, test_size=0.333, random_state=42) #for augmentation
        
        # Create datasets for this block
        train_original = Subset(original_dataset, train_indices)
        val_dataset = Subset(original_dataset, val_indices)
        test_dataset = Subset(original_dataset, test_indices)

        train_counts, train_pct = _subset_class_distribution(train_original)
        val_counts, val_pct = _subset_class_distribution(val_dataset)
        test_counts, test_pct = _subset_class_distribution(test_dataset)
        
        # Print validation and test set sizes
        print(f"Block {block}:")
        print(f"  Train class counts: {train_counts} | %: {train_pct}")
        print(f"  Validation dataset: {len(val_dataset)} samples")
        print(f"  Validation class counts: {val_counts} | %: {val_pct}")
        print(f"  Test dataset: {len(test_dataset)} samples")
        print(f"  Test class counts: {test_counts} | %: {test_pct}")

        _write_split_tile_list(
            os.path.join(split_lists_dir, f"block_{block}_train_tiles.txt"),
            train_indices,
            combined_data,
        )
        _write_split_tile_list(
            os.path.join(split_lists_dir, f"block_{block}_val_tiles.txt"),
            val_indices,
            combined_data,
        )
        _write_split_tile_list(
            os.path.join(split_lists_dir, f"block_{block}_test_tiles.txt"),
            test_indices,
            combined_data,
        )
    
        train_dataset = train_original  # Default: no augmentation
        # Apply augmentation only to training subset for this block
        block_augmented_dataset = None
        if use_aug:
            # Directory paths for this block's augmentations - use config directory
            # Augmentations are stored under config_param.AUG_IMAGE_DIR / AUG_MASK_DIR.
            # This allows spectral experiment runs to reuse a shared augmentation pool
            # (e.g., generated once under FX10/aug/...) while writing checkpoints elsewhere.
            _block_aug_base = os.path.join(config_param.AUG_IMAGE_DIR, f'block{block}')

            def _pick_predictor_subdir(block_base: str) -> str:
                """Pick the predictor subfolder for a block.

                Historically, predictors were stored in subfolders like:
                - predictor_10b (FX10)
                - predictor_FX17 (FX17)
                - predictor_MICA (MICA)
                If none are found, fall back to predictor_10b for backwards compatibility.
                """
                try:
                    if os.path.exists(block_base):
                        candidates = []
                        for name in os.listdir(block_base):
                            full = os.path.join(block_base, name)
                            if not os.path.isdir(full):
                                continue
                            if name.lower().startswith("predictor"):
                                candidates.append(name)
                        if candidates:
                            # Prefer explicit sensor-specific folders first
                            preferred = [
                                "predictor_10b",
                                "predictor_fx10",
                                "predictor_fx17",
                                "predictor_mica",
                            ]
                            cand_lower = {c.lower(): c for c in candidates}
                            for p in preferred:
                                if p in cand_lower:
                                    return cand_lower[p]
                            # Otherwise take the first stable-sorted candidate
                            return sorted(candidates)[0]
                except Exception:
                    pass
                return "predictor_10b"

            _predictor_subdir = _pick_predictor_subdir(_block_aug_base)
            aug_img_dir = os.path.join(_block_aug_base, _predictor_subdir)

            def _pick_mask_subdir(block_base: str) -> str:
                """Pick the mask subfolder for a block.

                Historically masks were stored in subfolders like:
                - mask_fvc / MASK_FVC
                - mask_fvcnoshadow
                Prefer mask_fvc variants, otherwise first 'mask*' dir.
                """
                try:
                    if os.path.exists(block_base):
                        candidates = []
                        for name in os.listdir(block_base):
                            full = os.path.join(block_base, name)
                            if not os.path.isdir(full):
                                continue
                            if name.lower().startswith("mask"):
                                candidates.append(name)
                        if candidates:
                            preferred = [
                                "mask_fvc",
                                "mask_fvcnoshadow",
                                "mask_fvc_noshadow",
                                "mask_fvcnoshadow",
                                "mask_fvcnoshadow",
                                "mask_fvcnoshadow",
                                "mask_fvcnoshadow",
                                "mask_fvcnoshadow",
                            ]
                            cand_lower = {c.lower(): c for c in candidates}
                            for p in preferred:
                                if p in cand_lower:
                                    return cand_lower[p]
                            # Otherwise take the first stable-sorted candidate
                            return sorted(candidates)[0]
                except Exception:
                    pass
                # Back-compat fallback
                return "mask_fvc"

            _block_mask_aug_base = os.path.join(config_param.AUG_MASK_DIR, f'block{block}')
            _mask_subdir = _pick_mask_subdir(_block_mask_aug_base)
            aug_mask_dir = os.path.join(_block_mask_aug_base, _mask_subdir)

            def _aug_env_flag(name: str, default: bool) -> bool:
                raw = os.getenv(name)
                if raw is None:
                    return default
                value = raw.strip().lower()
                if value in {"1", "true", "yes", "y", "on"}:
                    return True
                if value in {"0", "false", "no", "n", "off"}:
                    return False
                raise ValueError(
                    f"Invalid {name}='{raw}'. Allowed: 1/0, true/false, yes/no, on/off."
                )

            # Default behavior: reuse existing augmentations if present.
            # - Set REGENERATE_AUG=1 to force regeneration.
            # - Set REUSE_EXISTING_AUG=0 to always regenerate when USE_AUGMENTED_DATA=1.
            reuse_existing_aug = _aug_env_flag("REUSE_EXISTING_AUG", True)
            force_regen_aug = _aug_env_flag("REGENERATE_AUG", False)

            def _dir_file_count(folder: str, allowed_exts=None) -> int:
                try:
                    if not os.path.exists(folder):
                        return 0
                    if allowed_exts is None:
                        return sum(1 for name in os.listdir(folder) if os.path.isfile(os.path.join(folder, name)))
                    return sum(
                        1
                        for name in os.listdir(folder)
                        if os.path.isfile(os.path.join(folder, name))
                        and os.path.splitext(name.lower())[1] in allowed_exts
                    )
                except Exception:
                    return 0

            img_count = _dir_file_count(aug_img_dir, {".tif", ".tiff", ".dat", ".img"})
            mask_count = _dir_file_count(aug_mask_dir, {".tif", ".tiff"})
            _, _, matched_pair_count = _count_aug_matchable_pairs(
                aug_img_dir,
                aug_mask_dir,
                excluded_tile_ids=augmentation_excluded_tile_ids,
            )

            print(f"  Aug check Block {block}: predictors_dir={aug_img_dir} ({img_count} files)")
            print(f"  Aug check Block {block}: masks_dir={aug_mask_dir} ({mask_count} files)")
            print(f"  Aug check Block {block}: matchable predictor/mask pairs={matched_pair_count}")

            has_existing_aug = matched_pair_count > 0

            if reuse_existing_aug and has_existing_aug and not force_regen_aug:
                print(
                    f"  ✓ Using existing augmentations for Block {block} "
                    f"(predictors={img_count}, masks={mask_count}, matched_pairs={matched_pair_count})"
                )
            else:
                reason = []
                if force_regen_aug:
                    reason.append("REGENERATE_AUG=1")
                if not reuse_existing_aug:
                    reason.append("REUSE_EXISTING_AUG=0")
                if not has_existing_aug:
                    reason.append(
                        f"missing/invalid aug dirs (predictors={img_count}, masks={mask_count}, matched_pairs={matched_pair_count})"
                    )
                reason_str = ", ".join(reason) if reason else "unknown"
                print(f"  ⚙ Generating augmentations for Block {block} ({reason_str})...")
                generate_filtered_augmentations_from_train_only(
                    train_indices,
                    block,
                    augmentation_excluded_tile_ids=augmentation_excluded_tile_ids,
                )

            aug_source_dataset = CalperumDataset(
                image_folders=[aug_img_dir],
                mask_folders=[aug_mask_dir],
                transform=alb_train_transform,
            )
            kept_aug_indices = _filter_augmented_indices(
                getattr(aug_source_dataset, "image_filenames", []),
                augmentation_excluded_tile_ids,
            )
            filtered_aug_count = len(getattr(aug_source_dataset, "image_filenames", [])) - len(kept_aug_indices)
            if filtered_aug_count > 0:
                print(
                    f"  Filtered {filtered_aug_count} augmented samples for excluded tile IDs "
                    f"{sorted(augmentation_excluded_tile_ids)} in Block {block}"
                )
                
            if preload_augmented_in_memory:
                print(f"  Preloading augmented tiles into memory for Block {block}...")
                _aug_loaded = CalperumDataset.load_subsampled_data(
                    [aug_img_dir],
                    [aug_mask_dir],
                    transform=None,
                )
                aug_images = _aug_loaded[0]
                aug_masks = _aug_loaded[1]
                aug_structure_masks = _aug_loaded[2] if len(_aug_loaded) == 3 else None
                _aug_imem = (aug_images, aug_masks, aug_structure_masks) if aug_structure_masks is not None else (aug_images, aug_masks)
                block_augmented_dataset = CalperumDataset(
                    transform=alb_train_transform,
                    in_memory_data=_aug_imem,
                )
                if len(kept_aug_indices) != len(block_augmented_dataset):
                    block_augmented_dataset = Subset(block_augmented_dataset, kept_aug_indices)
                print(
                    f"  Loaded {len(block_augmented_dataset)} augmented samples into memory "
                    f"for Block {block}"
                )
            else:
                if len(kept_aug_indices) != len(aug_source_dataset):
                    block_augmented_dataset = Subset(aug_source_dataset, kept_aug_indices)
                else:
                    block_augmented_dataset = aug_source_dataset
            
            # Combine original + augmented training set 
            train_dataset = ConcatDataset([train_original, block_augmented_dataset])
            print(f"Combined training dataset: {len(train_original)} original + {len(block_augmented_dataset)} augmented = {len(train_dataset)} total")
        else:
            train_dataset = train_original
            print(f"Training dataset: {len(train_dataset)} samples")

        effective_drop_last = len(train_dataset) >= config_param.BATCH_SIZE
        if not effective_drop_last:
            print(
                "  Warning: train dataset is smaller than BATCH_SIZE; "
                "using drop_last=False so at least one training batch is available. "
                f"(train_samples={len(train_dataset)}, batch_size={config_param.BATCH_SIZE})"
            )
        
        # Create loaders with the combined dataset
        _mp_context = os.getenv("MP_START_METHOD", "").strip().lower() or None
        _force_single_process_in_memory = os.getenv("AUTO_IN_MEMORY_SINGLE_PROCESS", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }
        _force_single_process_eval = _env_flag("AUTO_EVAL_SINGLE_PROCESS", True)
        _single_process_threshold = int(os.getenv("IN_MEMORY_SINGLE_PROCESS_MAX_SAMPLES", "128").strip())
        _train_dataset_is_in_memory = _dataset_backed_by_memory(train_dataset)
        _eval_dataset_is_in_memory = _dataset_backed_by_memory(val_dataset) and _dataset_backed_by_memory(test_dataset)

        train_num_workers = config_param.NUM_WORKERS
        eval_num_workers = config_param.NUM_WORKERS
        if (
            _force_single_process_in_memory
            and _mp_context in {"forkserver", "spawn"}
            and _train_dataset_is_in_memory
            and len(train_dataset) <= _single_process_threshold
        ):
            train_num_workers = 0
            if _eval_dataset_is_in_memory:
                eval_num_workers = 0
            print(
                "  Using num_workers=0 for in-memory datasets to avoid unstable worker respawns "
                f"(mp_context={_mp_context}, train_samples={len(train_dataset)}, threshold={_single_process_threshold})."
            )

        if _force_single_process_eval and _mp_context in {"forkserver", "spawn"}:
            eval_num_workers = 0
            print(
                "  Using num_workers=0 for validation/test loaders under multiprocessing "
                f"start method '{_mp_context}' to avoid worker exit instability."
            )

        train_loader = DataLoader(
            train_dataset, 
            batch_size=config_param.BATCH_SIZE, 
            shuffle=True, 
            num_workers=train_num_workers,
            pin_memory=getattr(config_param, "PIN_MEMORY", False),
            persistent_workers=(
                train_num_workers > 0
                and getattr(
                    config_param,
                    "PERSISTENT_WORKERS",
                    train_num_workers > 0,
                )
            ),
            # IMPORTANT: with multi-GPU DataParallel + BatchNorm, an incomplete last
            # batch can get split into per-GPU batches of 1, which can crash BatchNorm
            # at the 1x1 bottleneck. Dropping the last incomplete batch avoids this.
            drop_last=effective_drop_last,
            multiprocessing_context=_mp_context if train_num_workers > 0 else None,
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config_param.BATCH_SIZE, 
            shuffle=False, 
            num_workers=eval_num_workers,
            pin_memory=getattr(config_param, "PIN_MEMORY", False),
            persistent_workers=False,
            multiprocessing_context=_mp_context if eval_num_workers > 0 else None,
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=config_param.BATCH_SIZE, 
            shuffle=False, 
            num_workers=eval_num_workers,
            pin_memory=getattr(config_param, "PIN_MEMORY", False),
            persistent_workers=False,
            multiprocessing_context=_mp_context if eval_num_workers > 0 else None,
        )

        fold_assignments[block] = {
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices
        }

        data_splits.append((train_loader, val_loader, test_loader))
    
    plot_blocks_folds(coordinates, block_labels, fold_assignments, crs="EPSG:7854")

    return data_splits
