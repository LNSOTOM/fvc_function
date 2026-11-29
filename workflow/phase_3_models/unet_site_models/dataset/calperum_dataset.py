import os
import torch
from torch.utils.data import Dataset
import numpy as np
import re

from dataset.image_preprocessing import load_raw_multispectral_image
from dataset.mask_preprocessing import prep_mask, prep_mask_preserve_nan
from dataset.tile_filters import extract_tile_id_from_path, extract_subtile_key_from_path


def _use_int16_input_storage():
    raw = os.getenv('USE_INT16_INPUT_STORAGE', '0').strip().lower()
    return raw in {'1', 'true', 'yes', 'y', 'on'}


def _image_to_tensor(image):
    if isinstance(image, torch.Tensor):
        return image
    if _use_int16_input_storage() and isinstance(image, np.ndarray) and image.dtype == np.int16:
        return torch.from_numpy(image)
    return torch.from_numpy(image).float()


def _sanitize_mask_labels(mask_tensor):
    import config_param

    ignore_index = -1
    valid_min = 0
    valid_max = int(config_param.OUT_CHANNELS) - 1
    invalid_mask = (mask_tensor < valid_min) | (mask_tensor > valid_max)
    if invalid_mask.any():
        mask_tensor = mask_tensor.clone()
        mask_tensor[invalid_mask] = ignore_index
    return mask_tensor


def _ignore_mask_where_image_missing(image_tensor, mask_tensor, predictor_nodata):
    ignore_index = -1

    if image_tensor.ndim != 3:
        return mask_tensor

    invalid_from_nan = None
    if image_tensor.dtype.is_floating_point:
        invalid_from_nan = ~torch.isfinite(image_tensor).all(dim=0)

    invalid_from_nodata = None
    if predictor_nodata is not None:
        if isinstance(predictor_nodata, float) and np.isnan(predictor_nodata):
            invalid_from_nodata = invalid_from_nan
        else:
            nodata_value = image_tensor.new_tensor(predictor_nodata)
            invalid_from_nodata = torch.all(image_tensor == nodata_value, dim=0)

    invalid_mask = None
    for candidate in (invalid_from_nan, invalid_from_nodata):
        if candidate is None:
            continue
        invalid_mask = candidate if invalid_mask is None else (invalid_mask | candidate)

    if invalid_mask is not None and invalid_mask.any():
        mask_tensor = mask_tensor.clone()
        mask_tensor[invalid_mask] = ignore_index

    return mask_tensor


def _build_structure_mask_lookup(folders):
    """Build tile_id → mask_path lookup.

    Keys are either ``int`` (e.g. 109 for full-size tiles) or ``str``
    (e.g. ``"109_r01_c02"`` for 304×304 sub-tiles).  __getitem__ tries the
    string sub-tile key first, then falls back to the integer key.
    """
    lookup = {}
    _subtile_re = re.compile(r'\.(\d+(_r\d+_c\d+))\.tif', re.IGNORECASE)
    _tile_re    = re.compile(r'\.(\d+)\.tif',               re.IGNORECASE)
    for folder in ([folders] if isinstance(folders, str) else (folders or [])):
        if not folder or not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(('.tif', '.tiff')):
                continue
            m = _subtile_re.search(fname)
            if m:
                lookup[m.group(1)] = os.path.join(folder, fname)
                continue
            m = _tile_re.search(fname)
            if m:
                lookup[int(m.group(1))] = os.path.join(folder, fname)
    return lookup


def _tile_sort_key(filename):
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    match = re.search(r'(?:mask_)?tiles_(?:multi|hyper)spectral_(\d+)', stem)
    if match:
        return (0, int(match.group(1)), stem)
    return (1, stem)


def _collect_image_mask_pairs(image_folders, mask_folders):
    if isinstance(image_folders, str):
        image_folders = [image_folders]
    if isinstance(mask_folders, str):
        mask_folders = [mask_folders]

    if not isinstance(image_folders, list) or not isinstance(mask_folders, list):
        raise TypeError("image_folders and mask_folders should be lists of strings or single string paths.")

    image_mask_pairs = []
    image_exts = {".tif", ".tiff", ".dat", ".img"}
    mask_exts = {".tif", ".tiff"}

    for image_folder, mask_folder in zip(image_folders, mask_folders):
        image_files = sorted(
            [
                f
                for f in os.listdir(image_folder)
                if os.path.splitext(f.lower())[1] in image_exts
            ],
            key=_tile_sort_key,
        )
        mask_files = sorted(
            [
                f
                for f in os.listdir(mask_folder)
                if os.path.splitext(f.lower())[1] in mask_exts
            ],
            key=_tile_sort_key,
        )
        mask_set = set(mask_files)

        for image_file in image_files:
            image_stem = os.path.splitext(image_file)[0]

            if "tiles_hyperspectral_" in image_stem:
                base = image_stem.split("tiles_hyperspectral_", 1)[-1]
                prefix = image_stem.split("tiles_hyperspectral_", 1)[0]
                if prefix.startswith("aug"):
                    mask_stem = prefix + "mask_tiles_hyperspectral_" + base
                else:
                    mask_stem = "mask_tiles_hyperspectral_" + base
            elif "tiles_multispectral_" in image_stem:
                base = image_stem.split("tiles_multispectral_", 1)[-1]
                prefix = image_stem.split("tiles_multispectral_", 1)[0]
                if prefix.startswith("aug"):
                    mask_stem = prefix + "mask_tiles_multispectral_" + base
                else:
                    mask_stem = "mask_tiles_multispectral_" + base
            else:
                print(f"Warning: Unrecognized image filename pattern: {image_file}")
                continue

            mask_file = None
            for ext in (".tif", ".tiff"):
                candidate = mask_stem + ext
                if candidate in mask_set:
                    mask_file = candidate
                    break

            # Fallback: dot-separated naming (mask_fvc_3072.109.tif or mask_fvc_304.109_r01_c02.tif)
            if mask_file is None:
                subtile_key = extract_subtile_key_from_path(image_file)
                tile_id = extract_tile_id_from_path(image_file)
                if subtile_key:
                    pat = re.compile(
                        r'(?:^|\.)' + re.escape(subtile_key) + r'\.(?:tif|tiff)$',
                        re.IGNORECASE,
                    )
                    for candidate in mask_files:
                        if pat.search(candidate):
                            mask_file = candidate
                            break
                if mask_file is None and tile_id is not None:
                    for candidate in mask_files:
                        m = re.search(r'\.(\d+)\.tif', candidate, re.IGNORECASE)
                        if m and int(m.group(1)) == tile_id:
                            mask_file = candidate
                            break

            if mask_file is not None:
                image_mask_pairs.append(
                    (os.path.join(image_folder, image_file), os.path.join(mask_folder, mask_file))
                )
            else:
                print(
                    f"Warning: No matching mask found for image {image_file} in {mask_folder} "
                    f"(expected {mask_stem}.tif)"
                )

    return image_mask_pairs

class CalperumDataset(Dataset):
    def __init__(self, image_folders=None, mask_folders=None, transform=None, in_memory_data=None,
                 save_augmented=False, augmented_save_dir=None, structure_mask_folders=None):
        self.save_augmented = save_augmented
        self.augmented_save_dir = augmented_save_dir
        self.transform = transform

        # Auto-load structure mask folders from config when USE_STRUCTURE_HEAD=True
        if structure_mask_folders is None:
            import config_param as _cp
            if getattr(_cp, 'USE_STRUCTURE_HEAD', False):
                structure_mask_folders = getattr(_cp, 'STRUCTURE_MASK_FOLDER', None)
        self.structure_mask_lookup = _build_structure_mask_lookup(structure_mask_folders) if structure_mask_folders else {}

        # Auto-load instance head folders from config when USE_INSTANCE_HEAD=True
        import config_param as _cpi
        _use_inst = getattr(_cpi, 'USE_INSTANCE_HEAD', False)
        self.center_heatmap_lookup = _build_structure_mask_lookup(
            getattr(_cpi, 'CENTER_HEATMAP_FOLDER', [])) if _use_inst else {}
        self.offset_map_lookup = _build_structure_mask_lookup(
            getattr(_cpi, 'OFFSET_MAP_FOLDER', [])) if _use_inst else {}

        if in_memory_data is not None:
            n = len(in_memory_data)
            if n == 5:
                self.images, self.masks, self.structure_masks, self.centers, self.offsets = in_memory_data
            elif n == 4:
                self.images, self.masks, self.centers, self.offsets = in_memory_data
                self.structure_masks = None
            elif n == 3:
                self.images, self.masks, self.structure_masks = in_memory_data
                self.centers = None
                self.offsets = None
            else:
                self.images, self.masks = in_memory_data
                self.structure_masks = None
                self.centers = None
                self.offsets = None
            if len(self.images) != len(self.masks):
                raise ValueError("The number of images and masks must be the same.")
            return

        self.structure_masks = None
        self.centers = None
        self.offsets = None
        self.image_filenames = _collect_image_mask_pairs(image_folders, mask_folders)

        print(f"Loaded {len(self.image_filenames)} image/mask pairs from {image_folders}, {mask_folders}")

    @staticmethod
    def _load_image_with_current_config(img_path):
        import config_param
        return load_raw_multispectral_image(
            img_path,
            target_channels=config_param.IN_CHANNELS,
            selected_band_indices=config_param.SELECTED_BAND_INDICES,
        )

    def __getitem__(self, idx):
        if hasattr(self, 'images'):
            image = self.images[idx]
            mask = self.masks[idx]
        else:
            if idx >= len(self.image_filenames):
                raise IndexError(f"Index {idx} out of range for dataset of length {len(self.image_filenames)}")

            img_filename, mask_filename = self.image_filenames[idx]
            image, image_profile = self._load_image_with_current_config(img_filename)

            is_augmented = 'aug' in os.path.basename(img_filename).lower()
            if is_augmented:
                mask, _ = prep_mask_preserve_nan(mask_filename)
                if isinstance(mask, np.ndarray) and np.issubdtype(mask.dtype, np.floating):
                    mask = np.where(np.isnan(mask), -1, mask)
            else:
                mask, _ = prep_mask(mask_filename)

        if len(image.shape) != 3:
            raise ValueError(f"Expected image shape [C, H, W], got {image.shape}")
        if len(mask.shape) != 2:
            if len(mask.shape) == 3:
                mask = mask[0]
            else:
                raise ValueError(f"Expected mask shape [H, W], got {mask.shape}")

        image_tensor = _image_to_tensor(image)
        if isinstance(mask, np.ndarray) and np.issubdtype(mask.dtype, np.floating):
            mask = np.where(np.isnan(mask), -1, mask)
        mask_tensor = mask if isinstance(mask, torch.Tensor) else torch.tensor(np.array(mask, dtype=np.float32))

        # Align mask spatial size to image if they differ (e.g. 614×614 mask vs 608×608 image)
        import torchvision.transforms.functional as _TF
        img_h, img_w = image_tensor.shape[-2], image_tensor.shape[-1]
        msk_h, msk_w = mask_tensor.shape[-2], mask_tensor.shape[-1]
        if msk_h != img_h or msk_w != img_w:
            mask_tensor = _TF.center_crop(mask_tensor.unsqueeze(0), [img_h, img_w]).squeeze(0).contiguous()

        if self.transform is not None:
            image_tensor, mask_tensor = self.transform(image_tensor, mask_tensor)

        predictor_nodata = None
        if not hasattr(self, 'images'):
            predictor_nodata = image_profile.get("nodata")
        mask_tensor = _ignore_mask_where_image_missing(image_tensor, mask_tensor, predictor_nodata)

        if image_tensor.dtype.is_floating_point:
            image_tensor = torch.nan_to_num(image_tensor, nan=0.0, posinf=0.0, neginf=0.0)
        mask_tensor = torch.nan_to_num(mask_tensor, nan=-1, posinf=-1, neginf=-1)

        mask_tensor = mask_tensor.long()
        mask_tensor = _sanitize_mask_labels(mask_tensor)

        # Load structure mask if structure head is enabled
        structure_mask_tensor = None
        if self.structure_mask_lookup or (hasattr(self, 'structure_masks') and self.structure_masks is not None):
            if hasattr(self, 'structure_masks') and self.structure_masks is not None:
                sm = self.structure_masks[idx]
                structure_mask_tensor = sm if isinstance(sm, torch.Tensor) else torch.tensor(np.array(sm, dtype=np.int64))
            elif not hasattr(self, 'images'):
                img_path = self.image_filenames[idx][0]
                tile_id = extract_tile_id_from_path(img_path)
                subtile_key = extract_subtile_key_from_path(img_path)
                struct_path = (
                    self.structure_mask_lookup.get(subtile_key)
                    or (self.structure_mask_lookup.get(tile_id) if tile_id is not None else None)
                )
                if struct_path:
                    struct_arr, _ = prep_mask(struct_path)
                    structure_mask_tensor = torch.tensor(np.array(struct_arr, dtype=np.int64))
                    # Crop to image size if needed
                    if structure_mask_tensor.shape[-2] != img_h or structure_mask_tensor.shape[-1] != img_w:
                        structure_mask_tensor = _TF.center_crop(structure_mask_tensor.unsqueeze(0), [img_h, img_w]).squeeze(0).contiguous()
                    import config_param as _cp
                    # Remap raw structure class codes (e.g. 64-68) → 0-based class indices
                    class_map = getattr(_cp, 'STRUCTURE_CLASS_MAP', None)
                    if class_map:
                        remapped = torch.full_like(structure_mask_tensor, -1)
                        for src_val, dst_val in class_map.items():
                            remapped[structure_mask_tensor == src_val] = dst_val
                        structure_mask_tensor = remapped
                    else:
                        n_struct = getattr(_cp, 'STRUCTURE_CLASSES', 5)
                        invalid = (structure_mask_tensor < 0) | (structure_mask_tensor >= n_struct)
                        if invalid.any():
                            structure_mask_tensor = structure_mask_tensor.clone()
                            structure_mask_tensor[invalid] = -1
            if structure_mask_tensor is None:
                structure_mask_tensor = torch.full_like(mask_tensor, -1)

        # Load instance center heatmap and offset map
        center_tensor = None
        offset_tensor = None
        if self.center_heatmap_lookup or (hasattr(self, 'centers') and self.centers is not None):
            if hasattr(self, 'centers') and self.centers is not None:
                c = self.centers[idx]
                center_tensor = c if isinstance(c, torch.Tensor) else torch.tensor(np.array(c, dtype=np.float32))
                o = self.offsets[idx]
                offset_tensor = o if isinstance(o, torch.Tensor) else torch.tensor(np.array(o, dtype=np.float32))
            elif not hasattr(self, 'images'):
                img_path = self.image_filenames[idx][0]
                tile_id = extract_tile_id_from_path(img_path)
                subtile_key = extract_subtile_key_from_path(img_path)
                is_augmented = 'aug' in os.path.basename(img_path).lower()
                c_path = (
                    self.center_heatmap_lookup.get(subtile_key)
                    or (self.center_heatmap_lookup.get(tile_id) if (tile_id is not None and not is_augmented) else None)
                ) if not is_augmented else None
                o_path = (
                    self.offset_map_lookup.get(subtile_key)
                    or (self.offset_map_lookup.get(tile_id) if (tile_id is not None and not is_augmented) else None)
                ) if not is_augmented else None
                if c_path:
                    import rasterio
                    with rasterio.open(c_path) as rf:
                        center_tensor = torch.tensor(rf.read(1).astype(np.float32).copy())
                    # Crop to image size if needed
                    if center_tensor.shape[-2] != img_h or center_tensor.shape[-1] != img_w:
                        center_tensor = _TF.center_crop(center_tensor.unsqueeze(0), [img_h, img_w]).squeeze(0).contiguous()
                else:
                    center_tensor = torch.zeros(img_h, img_w, dtype=torch.float32)
                if o_path:
                    import rasterio
                    with rasterio.open(o_path) as rf:
                        offset_tensor = torch.tensor(rf.read().astype(np.float32).copy())  # (2, H, W)
                    # Crop to image size if needed
                    if offset_tensor.shape[-2] != img_h or offset_tensor.shape[-1] != img_w:
                        offset_tensor = _TF.center_crop(offset_tensor, [img_h, img_w]).contiguous()
                else:
                    offset_tensor = torch.zeros(2, img_h, img_w, dtype=torch.float32)

        # Clean up
        del image, mask
        if structure_mask_tensor is not None and center_tensor is not None:
            return image_tensor, mask_tensor, structure_mask_tensor, center_tensor, offset_tensor
        if structure_mask_tensor is not None:
            return image_tensor, mask_tensor, structure_mask_tensor
        if center_tensor is not None:
            return image_tensor, mask_tensor, center_tensor, offset_tensor
        return image_tensor, mask_tensor

    def __len__(self):
        return len(self.images) if hasattr(self, 'images') else len(self.image_filenames)

    @staticmethod
    def load_mask(mask_path):
        return prep_mask(mask_path)

    @staticmethod
    def load_subsampled_data(image_subsample_dir, mask_subsample_dir, transform=None):
        images = []
        masks = []

        import config_param as _cp
        load_structure = getattr(_cp, 'USE_STRUCTURE_HEAD', False)
        load_instance = getattr(_cp, 'USE_INSTANCE_HEAD', False)
        structure_masks = [] if load_structure else None
        center_maps = [] if load_instance else None
        offset_maps = [] if load_instance else None
        if load_structure:
            structure_lookup = _build_structure_mask_lookup(getattr(_cp, 'STRUCTURE_MASK_FOLDER', []))
            n_struct = getattr(_cp, 'STRUCTURE_CLASSES', 5)
        if load_instance:
            center_lookup = _build_structure_mask_lookup(getattr(_cp, 'CENTER_HEATMAP_FOLDER', []))
            offset_lookup = _build_structure_mask_lookup(getattr(_cp, 'OFFSET_MAP_FOLDER', []))

        paired_files = _collect_image_mask_pairs(image_subsample_dir, mask_subsample_dir)

        for img_path, mask_path in paired_files:
            is_augmented = 'aug' in os.path.basename(img_path).lower()

            image, image_profile = CalperumDataset._load_image_with_current_config(img_path)
            if is_augmented:
                mask, _ = prep_mask_preserve_nan(mask_path)
                if isinstance(mask, np.ndarray) and np.issubdtype(mask.dtype, np.floating):
                    mask = np.where(np.isnan(mask), -1, mask)
            else:
                mask, _ = prep_mask(mask_path)

            image_tensor = _image_to_tensor(image)
            mask_tensor = mask if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).float()

            if transform is not None:
                image_tensor, mask_tensor = transform((image_tensor, mask_tensor))

            mask_tensor = _ignore_mask_where_image_missing(
                image_tensor,
                mask_tensor,
                image_profile.get("nodata"),
            )

            if image_tensor.dtype.is_floating_point:
                image_tensor = torch.nan_to_num(image_tensor, nan=0.0)
            mask_tensor = torch.nan_to_num(mask_tensor, nan=-1).long()
            mask_tensor = _sanitize_mask_labels(mask_tensor)

            images.append(image_tensor)
            masks.append(mask_tensor)

            if load_structure:
                if is_augmented:
                    structure_masks.append(torch.full_like(mask_tensor, -1))
                else:
                    tile_id = extract_tile_id_from_path(img_path)
                    subtile_key = extract_subtile_key_from_path(img_path)
                    struct_path = (
                        structure_lookup.get(subtile_key)
                        or (structure_lookup.get(tile_id) if tile_id is not None else None)
                    )
                    if struct_path:
                        struct_arr, _ = prep_mask(struct_path)
                        struct_tensor = torch.from_numpy(np.array(struct_arr)).long()
                        invalid = (struct_tensor < 0) | (struct_tensor >= n_struct)
                        if invalid.any():
                            struct_tensor = struct_tensor.clone()
                            struct_tensor[invalid] = -1
                    else:
                        struct_tensor = torch.full_like(mask_tensor, -1)
                    structure_masks.append(struct_tensor)

            if load_instance:
                tile_id = extract_tile_id_from_path(img_path)
                subtile_key = extract_subtile_key_from_path(img_path)
                c_path = (
                    center_lookup.get(subtile_key)
                    or (center_lookup.get(tile_id) if (tile_id is not None and not is_augmented) else None)
                ) if not is_augmented else None
                o_path = (
                    offset_lookup.get(subtile_key)
                    or (offset_lookup.get(tile_id) if (tile_id is not None and not is_augmented) else None)
                ) if not is_augmented else None
                import rasterio
                if c_path:
                    with rasterio.open(c_path) as rf:
                        center_maps.append(torch.from_numpy(rf.read(1).astype(np.float32)))
                else:
                    center_maps.append(torch.zeros(*mask_tensor.shape, dtype=torch.float32))
                if o_path:
                    with rasterio.open(o_path) as rf:
                        offset_maps.append(torch.from_numpy(rf.read().astype(np.float32)))
                else:
                    offset_maps.append(torch.zeros(2, *mask_tensor.shape, dtype=torch.float32))

        if load_structure and load_instance:
            return images, masks, structure_masks, center_maps, offset_maps
        if load_structure:
            return images, masks, structure_masks
        if load_instance:
            return images, masks, center_maps, offset_maps
        return images, masks