import numpy as np
import torch
import torchvision.transforms as transforms
from collections import Counter
import random
from copy import deepcopy

import numpy as np

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode
import random
import config_param

import albumentations as A

import os
import cv2
from affine import Affine
import re
from dataset.image_preprocessing import load_raw_multispectral_image, prep_normalise_image, prep_contrast_stretch_image, convertImg_to_tensor, load_raw_rgb_image
from dataset.mask_preprocessing import prep_mask, prep_mask_preserve_nan, convertMask_to_tensor
from dataset.patch_ops import center_crop_pad_chw, center_crop_pad_hw, get_patch_size_from_env
from dataset.rasterio_loader import import_rasterio_with_env_libs


_ENVI_SPECTRAL_KEYS_TO_COPY = [
    "wavelength",
    "fwhm",
    "band names",
    "wavelength units",
    "bbl",
    "source bands",
    "default bands",
    "default source bands",
]


def _import_rasterio():
    return import_rasterio_with_env_libs()


def _envi_hdr_path(raster_path: str) -> str:
    root, ext = os.path.splitext(raster_path)
    if ext.lower() == ".hdr":
        return raster_path
    return root + ".hdr"


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _extract_envi_block(text: str, key_lower: str) -> str | None:
    """Extract full `key = value` block (value may span `{...}` across lines)."""
    pattern = re.compile(rf"(?im)^\s*{re.escape(key_lower)}\s*=\s*(.*)$")
    m = pattern.search(text)
    if not m:
        return None

    start = m.start()
    first_line_value = m.group(1)

    if "{" in first_line_value and "}" not in first_line_value:
        brace_open = text.find("{", m.start(1), m.end(0))
        if brace_open == -1:
            brace_open = text.find("{", m.end(0))
        if brace_open == -1:
            end_line = text.find("\n", m.end(0))
            return text[start:] if end_line == -1 else text[start : end_line + 1]
        brace_close = text.find("}", brace_open)
        if brace_close == -1:
            return text[start:]
        end_line = text.find("\n", brace_close)
        return text[start:] if end_line == -1 else text[start : end_line + 1]

    end_line = text.find("\n", m.end(0))
    return text[start:] if end_line == -1 else text[start : end_line + 1]


def _replace_or_append_envi_block(hdr_text: str, key_lower: str, new_block: str) -> str:
    old_block = _extract_envi_block(hdr_text, key_lower)
    if old_block is not None:
        return hdr_text.replace(old_block, new_block)
    return hdr_text.rstrip() + "\n" + new_block.rstrip() + "\n"


def _copy_envi_spectral_blocks_into_aug_hdr(*, orig_hdr_text: str, aug_hdr_text: str) -> str:
    out = aug_hdr_text
    for key in _ENVI_SPECTRAL_KEYS_TO_COPY:
        blk = _extract_envi_block(orig_hdr_text, key)
        if blk:
            out = _replace_or_append_envi_block(out, key, blk.rstrip() + "\n")
    return out


def _get_center_crop_pad_offsets(height, width, target_size):
    pad_h = max(0, target_size - height)
    pad_w = max(0, target_size - width)

    pad_top = pad_h // 2
    pad_left = pad_w // 2

    padded_height = height + pad_h
    padded_width = width + pad_w

    crop_top = max(0, (padded_height - target_size) // 2)
    crop_left = max(0, (padded_width - target_size) // 2)

    row_offset = crop_top - pad_top
    col_offset = crop_left - pad_left
    return row_offset, col_offset


def _get_center_crop_pad_offsets_hw(height, width, target_height, target_width):
    pad_h = max(0, target_height - height)
    pad_w = max(0, target_width - width)

    pad_top = pad_h // 2
    pad_left = pad_w // 2

    padded_height = height + pad_h
    padded_width = width + pad_w

    crop_top = max(0, (padded_height - target_height) // 2)
    crop_left = max(0, (padded_width - target_width) // 2)

    row_offset = crop_top - pad_top
    col_offset = crop_left - pad_left
    return row_offset, col_offset


def _prepare_augmented_pair_for_save(aug_image_np, aug_mask_np):
    if aug_image_np.ndim != 3:
        raise ValueError(f"Expected augmented image as [C,H,W], got shape={aug_image_np.shape}")
    if aug_mask_np.ndim != 2:
        raise ValueError(f"Expected augmented mask as [H,W], got shape={aug_mask_np.shape}")

    image_height, image_width = aug_image_np.shape[1:]
    mask_height, mask_width = aug_mask_np.shape
    if (image_height, image_width) != (mask_height, mask_width):
        raise ValueError(
            "Augmented image/mask shape mismatch before save: "
            f"image={aug_image_np.shape}, mask={aug_mask_np.shape}"
        )
    return aug_image_np, aug_mask_np


def _apply_pixel_offset_to_transform(meta, pixel_offsets):
    if pixel_offsets is None or meta.get("transform") is None:
        return
    row_offset, col_offset = pixel_offsets
    meta["transform"] = meta["transform"] * Affine.translation(col_offset, row_offset)


def _get_augmented_pair_metadata(orig_img_path, orig_mask_path, target_height, target_width):
    rasterio = _import_rasterio()
    with rasterio.open(orig_img_path) as src:
        image_meta = src.profile.copy()
        image_row_offset, image_col_offset = _get_center_crop_pad_offsets_hw(
            src.height,
            src.width,
            target_height,
            target_width,
        )

    with rasterio.open(orig_mask_path) as src:
        mask_meta = src.profile.copy()
        mask_row_offset, mask_col_offset = _get_center_crop_pad_offsets_hw(
            src.height,
            src.width,
            target_height,
            target_width,
        )

    _apply_pixel_offset_to_transform(image_meta, (image_row_offset, image_col_offset))
    _apply_pixel_offset_to_transform(mask_meta, (mask_row_offset, mask_col_offset))

    # Keep augmented image/mask on exactly the same grid. This avoids subtle
    # ENVI-vs-GeoTIFF metadata drift and prevents CRS mismatches in saved pairs.
    if image_meta.get("transform") is not None:
        mask_meta["transform"] = image_meta["transform"]

    image_crs = image_meta.get("crs")
    mask_crs = mask_meta.get("crs")
    if image_crs is not None:
        mask_meta["crs"] = image_crs
    elif mask_crs is not None:
        image_meta["crs"] = mask_crs

    return image_meta, mask_meta


def save_augmented_pair(orig_img_path, orig_mask_path, aug_image_np, aug_mask_np, aug_idx, aug_img_dir, aug_mask_dir):
    """Save augmented image and mask pairs to disk without changing source raster size."""
    rasterio = _import_rasterio()

    # Strict ignore enforcement before dtype casting:
    # 1) Wherever the augmented mask is NaN, mark as -1 (ignore).
    # 2) Wherever the augmented image is all-zero pad or sensor nodata, force mask
    #    to -1 too. This prevents -1 pixels from leaking into NPV/PV/BE classes
    #    after any geometric or radiometric transform.
    if np.issubdtype(aug_mask_np.dtype, np.floating):
        aug_mask_np = np.where(np.isnan(aug_mask_np), -1, aug_mask_np)

    if aug_image_np.ndim == 3:
        # aug_image_np is CHW here; _valid_pixel_mask expects HWC.
        image_hwc = np.transpose(aug_image_np, (1, 2, 0))
        valid_hw = _valid_pixel_mask(image_hwc)
        aug_mask_np = np.where(valid_hw, aug_mask_np, -1)

    aug_mask_np = aug_mask_np.astype(np.int8, copy=False)

    aug_image_np, aug_mask_np = _prepare_augmented_pair_for_save(
        aug_image_np,
        aug_mask_np,
    )
    
    # print(f"Saving augmented image {aug_idx}: shape={aug_image_np.shape}, min={aug_image_np.min()}, max={aug_image_np.max()}, mean={aug_image_np.mean():.4f}")
    # print(f"Saving augmented mask {aug_idx}: shape={aug_mask_np.shape}, min={min_val}, unique values={np.unique(aug_mask_np[~np.isnan(aug_mask_np)])}")
    
    # Create filenames
    img_basename = os.path.basename(orig_img_path)
    mask_basename = os.path.basename(orig_mask_path)
    aug_img_path = os.path.join(aug_img_dir, f"aug{aug_idx}_{img_basename}")
    aug_mask_path = os.path.join(aug_mask_dir, f"aug{aug_idx}_{mask_basename}")

    meta, mask_meta = _get_augmented_pair_metadata(
        orig_img_path,
        orig_mask_path,
        aug_image_np.shape[1],
        aug_image_np.shape[2],
    )
    
    meta.update({
        "count": aug_image_np.shape[0],
        "dtype": aug_image_np.dtype.name,
        "height": aug_image_np.shape[1],
        "width": aug_image_np.shape[2],
    })
    with rasterio.open(aug_img_path, 'w', **meta) as dst:
        for i in range(aug_image_np.shape[0]):
            dst.write(aug_image_np[i], i + 1)
    
    # Save mask with harmonized image grid metadata and float32 type for NaN support
    mask_meta.update({
        "count": 1, 
        "dtype": aug_mask_np.dtype.name,
        "height": aug_mask_np.shape[0],
        "width": aug_mask_np.shape[1],
        "nodata": -1,
    })
    
    with rasterio.open(aug_mask_path, 'w', **mask_meta) as dst:
        dst.write(aug_mask_np, 1)

    # If source imagery is ENVI and includes spectral metadata in .hdr,
    # copy those blocks into the augmented .hdr so wavelength/band identity is preserved.
    try:
        ext = os.path.splitext(orig_img_path)[1].lower()
        if ext in {".dat", ".img", ".bsq", ".bil", ".bip"}:
            orig_hdr = _envi_hdr_path(orig_img_path)
            aug_hdr = _envi_hdr_path(aug_img_path)
            if os.path.exists(orig_hdr) and os.path.exists(aug_hdr):
                merged = _copy_envi_spectral_blocks_into_aug_hdr(
                    orig_hdr_text=_read_text(orig_hdr),
                    aug_hdr_text=_read_text(aug_hdr),
                )
                _write_text(aug_hdr, merged)
    except Exception:
        # Best-effort: augmentation must not fail due to metadata copy.
        pass

    return aug_img_path, aug_mask_path

#simple augmentation function
# def get_train_augmentation():
#     """
#     Return Albumentations transform pipeline for training data with:
#     - Random horizontal flips (50% probability)
#     - Random vertical flips (50% probability)
#     - Random brightness adjustment (90-110%)
#     - Random contrast adjustment (80-120%)
#     - Random 90-degree rotations (50% probability)
#     """
#     return A.Compose([
#         A.HorizontalFlip(p=0.5),
#         A.VerticalFlip(p=0.5),
#         A.RandomRotate90(p=0.5),  
#         A.RandomBrightnessContrast(
#             brightness_limit=0.1,  # ±10% brightness
#             contrast_limit=0.1,    # ±10% contrast
#             p=0.5,
#             always_apply=False
#         ),
#     ], p=1.0)  # Ensure at least one transform is always applied

def get_train_augmentation():
    """
    Albumentations transform pipeline for multispectral/hyperspectral training.

    Goal: keep geometry conservative while adding mild radiometric variation.

    Included:
    - Horizontal flip
    - Vertical flip
    - Optional 90-degree rotation
    - Mild no-data-safe brightness/contrast jitter

    Note: we intentionally avoid affine/shift/warp transforms here because they
    create edge artifacts and complicate no-data handling.
    """
    # NOTE: keep augmentation callables pickleable.
    # DataLoader with MP_START_METHOD=spawn/forkserver needs transforms to be pickleable.

    transforms = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Lambda(image=spectral_brightness_contrast_jitter, p=0.5),
    ]

    if _use_shadow_robust_augmentation():
        transforms.extend(
            [
                A.Lambda(image=global_gain_jitter, p=0.5),
                A.Lambda(image=per_band_gain_jitter, p=0.5),
                A.Lambda(image=random_gamma_jitter, p=0.35),
                A.Lambda(image=mild_gaussian_noise, p=0.2),
                A.Lambda(image=random_shadow_patch, p=0.35),
            ]
        )

    # Register an extra mask-type target named 'ignore_mask' so callers can pass
    # a binary ignore map through the geometric stage. This lets us restore
    # -1/NaN positions exactly after augmentation, preventing ignore pixels from
    # being reassigned to NPV/PV/BE classes.
    return A.Compose(transforms, p=1.0, additional_targets={"ignore_mask": "mask"})


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _env_int_set(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return tuple(values) if values else default


def _env_optional_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    return int(raw.strip())


def _use_shadow_robust_augmentation() -> bool:
    if not _env_flag("ENABLE_SHADOW_ROBUST_AUGMENTATION", default=False):
        return False
    if _env_flag("FORCE_SHADOW_ROBUST_AUGMENTATION", default=False):
        return True

    sensor_profile = getattr(config_param, "SENSOR_PROFILE", "").lower()
    in_channels = int(getattr(config_param, "IN_CHANNELS", 0) or 0)
    is_multispectral = sensor_profile.startswith("mica") or sensor_profile == "multispec" or in_channels <= 10
    if not is_multispectral:
        print(
            "ENABLE_SHADOW_ROBUST_AUGMENTATION is set, but strong shadow/noise "
            "augmentation is skipped for hyperspectral inputs. Set "
            "FORCE_SHADOW_ROBUST_AUGMENTATION=1 to override."
        )
    return is_multispectral


def _use_class_aware_shadow_hard_negative() -> bool:
    return _use_shadow_robust_augmentation() and _env_flag(
        "ENABLE_CLASS_AWARE_SHADOW_AUGMENTATION",
        default=True,
    )


def _valid_pixel_mask(image, nodata_threshold: int = -32000):
    padded = np.all(image == 0, axis=2)
    old_sensor_nodata = np.all(image <= nodata_threshold, axis=2)
    int16_minus_one_nodata = np.all(image == -1, axis=2)
    finite = np.all(np.isfinite(image), axis=2) if np.issubdtype(image.dtype, np.floating) else np.ones(image.shape[:2], dtype=bool)
    return finite & ~(padded | old_sensor_nodata | int16_minus_one_nodata)


def _clip_like_input(out, dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.rint(np.clip(out, info.min, info.max))
        return out.astype(dtype)
    return out.astype(dtype, copy=False)


def spectral_brightness_contrast_jitter(
    image,
    alpha_min: float = 0.95,
    alpha_max: float = 1.05,
    beta_limit: float = 0.01,
    nodata_threshold: int = -32000,
    **kwargs,
):
    """Apply coherent spectral-vector jitter while preserving no-data pixels."""
    if image is None or image.ndim != 3:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if not np.any(valid):
        return image

    alpha = np.random.uniform(alpha_min, alpha_max)

    work_dtype = np.float64 if image.dtype == np.float64 else np.float32
    out = image.astype(work_dtype, copy=True)
    valid_values = out[valid]
    robust_abs = np.nanpercentile(np.abs(valid_values), 99)
    beta_scale = 1.0 if robust_abs <= 2.0 else robust_abs
    beta = np.random.uniform(-beta_limit, beta_limit) * beta_scale
    out[valid] = alpha * valid_values + beta

    return _clip_like_input(out, image.dtype)


def per_band_gain_jitter(
    image,
    gain_min: float = 0.92,
    gain_max: float = 1.08,
    nodata_threshold: int = -32000,
    **kwargs,
):
    """Apply independent mild gain per band to mimic sensor/illumination variation."""
    if image is None or image.ndim != 3:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if not np.any(valid):
        return image

    out = image.astype(np.float32, copy=True)
    gains = np.random.uniform(gain_min, gain_max, size=(1, 1, image.shape[2])).astype(np.float32)
    out[valid] = out[valid] * gains.reshape(-1, image.shape[2])
    return _clip_like_input(out, image.dtype)


def random_gamma_jitter(
    image,
    gamma_min: float = 0.85,
    gamma_max: float = 1.25,
    nodata_threshold: int = -32000,
    **kwargs,
):
    """Apply gamma to valid positive reflectance values while preserving nodata."""
    if image is None or image.ndim != 3:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if not np.any(valid):
        return image

    out = image.astype(np.float32, copy=True)
    valid_values = out[valid]
    positive = valid_values > 0
    if not np.any(positive):
        return image

    max_value = np.nanpercentile(valid_values[positive], 99)
    if not np.isfinite(max_value) or max_value <= 0:
        return image

    gamma = np.random.uniform(gamma_min, gamma_max)
    normalized = np.clip(valid_values[positive] / max_value, 0, 1)
    valid_values[positive] = np.power(normalized, gamma) * max_value
    out[valid] = valid_values
    return _clip_like_input(out, image.dtype)


def mild_gaussian_noise(
    image,
    sigma_fraction: float = 0.003,
    nodata_threshold: int = -32000,
    **kwargs,
):
    """Add small Gaussian noise to valid pixels."""
    if image is None or image.ndim != 3:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if not np.any(valid):
        return image

    out = image.astype(np.float32, copy=True)
    valid_values = out[valid]
    robust_abs = np.nanpercentile(np.abs(valid_values), 99)
    sigma = max(float(robust_abs) * float(sigma_fraction), 1e-6)
    out[valid] = valid_values + np.random.normal(0.0, sigma, size=valid_values.shape).astype(np.float32)
    return _clip_like_input(out, image.dtype)


def random_shadow_patch(
    image,
    min_darkening: float = 0.35,
    max_darkening: float = 0.75,
    min_size_fraction: float = 0.15,
    max_size_fraction: float = 0.55,
    nodata_threshold: int = -32000,
    min_patches: int = 1,
    max_patches: int = 3,
    feather_sigma_min: float = 4.0,
    feather_sigma_max: float = 14.0,
    nir_relative_attenuation: float = 0.7,
    nir_band_fraction: float = 0.34,
    **kwargs,
):
    """Apply 1–N soft-edged elliptical shadow blobs with mild band-dependent darkening.

    Improvements over a single hard rectangle:
    - Soft Gaussian-feathered edges (penumbra).
    - Oblique elliptical footprints with random orientation.
    - 1..max_patches blobs composed multiplicatively (more realistic shadow clutter).
    - Mildly band-dependent darkening: later bands (assumed NIR/RedEdge for typical
      multispectral stacks) are darkened less than visible bands to mimic diffuse
      sky radiance retained under shadow.

    The transform always restricts writes to ``_valid_pixel_mask`` pixels, so
    no-data/ignore regions are left untouched.
    """
    if image is None or image.ndim != 3:
        return image

    height, width, bands = image.shape
    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if height < 4 or width < 4 or not np.any(valid):
        return image

    n_patches = int(np.random.randint(max(1, min_patches), max(min_patches, max_patches) + 1))

    attenuation = np.ones((height, width), dtype=np.float32)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    for _ in range(n_patches):
        size_frac_y = np.random.uniform(min_size_fraction, max_size_fraction)
        size_frac_x = np.random.uniform(min_size_fraction, max_size_fraction)
        ry = max(2.0, 0.5 * size_frac_y * height)
        rx = max(2.0, 0.5 * size_frac_x * width)
        cy = float(np.random.randint(0, height))
        cx = float(np.random.randint(0, width))
        theta = float(np.random.uniform(0.0, np.pi))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x_rot = (xx - cx) * cos_t + (yy - cy) * sin_t
        y_rot = -(xx - cx) * sin_t + (yy - cy) * cos_t
        inside = (x_rot / rx) ** 2 + (y_rot / ry) ** 2 <= 1.0
        if not np.any(inside):
            continue

        darkening = float(np.random.uniform(min_darkening, max_darkening))
        patch_map = np.ones((height, width), dtype=np.float32)
        patch_map[inside] = darkening

        sigma = float(np.random.uniform(feather_sigma_min, feather_sigma_max))
        # cv2 ksize from sigma: ksize = 2*round(3*sigma)+1
        ksize = int(2 * round(3.0 * sigma) + 1)
        ksize = max(3, ksize | 1)  # ensure odd, >=3
        patch_map = cv2.GaussianBlur(patch_map, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

        attenuation *= patch_map

    attenuation = np.clip(attenuation, 0.0, 1.0)

    # If nothing actually darkened (unlikely), return image untouched.
    if not np.any(attenuation < 0.999):
        return image

    # Band-dependent scaling: visible bands fully attenuated, NIR bands less so.
    nir_relative_attenuation = float(np.clip(nir_relative_attenuation, 0.0, 1.0))
    nir_band_fraction = float(np.clip(nir_band_fraction, 0.0, 1.0))
    band_weights = np.ones((bands,), dtype=np.float32)
    if nir_relative_attenuation < 1.0 and bands >= 2:
        n_nir = max(1, int(round(bands * nir_band_fraction)))
        band_weights[bands - n_nir :] = nir_relative_attenuation

    out = image.astype(np.float32, copy=True)
    # att_b[h,w,b] = 1 - band_weights[b] * (1 - attenuation[h,w])
    one_minus = (1.0 - attenuation)[..., None]  # (H, W, 1)
    att_3d = 1.0 - one_minus * band_weights.reshape(1, 1, bands)  # (H, W, B)
    out[valid] = out[valid] * att_3d[valid]

    return _clip_like_input(out, image.dtype)


def class_aware_shadow_hard_negative(
    image,
    mask,
    target_classes: tuple[int, ...] = (0, 2),
    remap_target_class: int | None = None,
    min_darkening: float = 0.30,
    max_darkening: float = 0.70,
    min_size_fraction: float = 0.12,
    max_size_fraction: float = 0.45,
    min_target_fraction: float = 0.30,
    max_attempts: int = 24,
    nodata_threshold: int = -32000,
):
    """Darken PV/BE-labelled pixels so shadow is learned as a hard negative for NPV.

    Ignore semantics are strictly preserved: pixels where the mask is NaN or -1
    are never darkened in the image and never remapped, regardless of options.
    """
    if image is None or mask is None or image.ndim != 3 or mask.ndim != 2:
        return image

    height, width, _ = image.shape
    if mask.shape != (height, width) or height < 4 or width < 4:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    # An "ignore" pixel is NaN (float masks) OR equal to -1 (int / cast masks).
    if np.issubdtype(mask.dtype, np.floating):
        ignore = ~np.isfinite(mask) | (mask == -1)
        finite_mask = np.isfinite(mask)
    else:
        ignore = mask == -1
        finite_mask = ~ignore
    label_values = np.full(mask.shape, -1, dtype=np.int16)
    label_values[finite_mask] = mask[finite_mask].astype(np.int16, copy=False)
    label_mask = finite_mask & ~ignore & np.isin(label_values, list(target_classes))
    eligible = valid & label_mask & ~ignore
    if not np.any(eligible):
        return image

    best_patch = None
    best_fraction = 0.0
    for _ in range(max_attempts):
        patch_h = max(2, int(height * np.random.uniform(min_size_fraction, max_size_fraction)))
        patch_w = max(2, int(width * np.random.uniform(min_size_fraction, max_size_fraction)))
        top = np.random.randint(0, max(1, height - patch_h + 1))
        left = np.random.randint(0, max(1, width - patch_w + 1))

        patch = np.zeros((height, width), dtype=bool)
        patch[top : top + patch_h, left : left + patch_w] = True
        patch_valid = patch & valid
        if not np.any(patch_valid):
            continue

        target_fraction = float(np.count_nonzero(patch & eligible)) / float(np.count_nonzero(patch_valid))
        if target_fraction > best_fraction:
            best_fraction = target_fraction
            best_patch = patch
        if target_fraction >= min_target_fraction:
            break

    if best_patch is None:
        return image

    patch_target = best_patch & eligible & ~ignore
    if not np.any(patch_target):
        return image

    darkening = np.random.uniform(min_darkening, max_darkening)
    out = image.astype(np.float32, copy=True)
    out[patch_target] *= darkening
    if remap_target_class is not None:
        # Never overwrite ignore positions, even by accident.
        mask[patch_target & ~ignore] = remap_target_class
    return _clip_like_input(out, image.dtype)


def maybe_apply_class_aware_shadow_hard_negative(image, mask):
    if not _use_class_aware_shadow_hard_negative():
        return image

    probability = _env_float("CLASS_AWARE_SHADOW_AUG_PROB", 0.50)
    if np.random.random() >= probability:
        return image

    target_classes = _env_int_set("CLASS_AWARE_SHADOW_TARGET_CLASSES", (0, 2))
    return class_aware_shadow_hard_negative(
        image,
        mask,
        target_classes=target_classes,
        remap_target_class=_env_optional_int("CLASS_AWARE_SHADOW_REMAP_TO_CLASS"),
        min_darkening=_env_float("CLASS_AWARE_SHADOW_MIN_DARKENING", 0.30),
        max_darkening=_env_float("CLASS_AWARE_SHADOW_MAX_DARKENING", 0.70),
        min_target_fraction=_env_float("CLASS_AWARE_SHADOW_MIN_TARGET_FRACTION", 0.30),
    )


def global_gain_jitter(
    image,
    gain_min: float = 0.95,
    gain_max: float = 1.05,
    nodata_threshold: int = -32000,
    **kwargs,
):
    """Apply a small multiplicative gain to valid pixels across all bands.

    Preserves:
    - padded pixels created by crop/pad (all-bands==0)
    - sensor no-data pixels (commonly around -32767 for some multispec exports)

    This avoids corrupting true no-data values, which should remain stable.

    Important: defined at module scope to be pickleable for DataLoader
    multiprocessing start methods like spawn/forkserver.
    """
    if image is None:
        return image
    if image.ndim != 3:
        return image

    valid = _valid_pixel_mask(image, nodata_threshold=nodata_threshold)
    if not np.any(valid):
        return image

    gain = np.random.uniform(gain_min, gain_max)

    if np.issubdtype(image.dtype, np.floating):
        out = image.copy()
        out[valid] = out[valid] * gain
        return out

    # Integer types: do math in float, clip, cast back.
    out = image.astype(np.float32, copy=True)
    out[valid] = out[valid] * gain
    return _clip_like_input(out, image.dtype)


def get_val_augmentation():
    return A.Compose([
        # Only normalization or resizing if needed
    ])

# class RandomAffineTransform:
#     def __init__(self, degrees=20, translate=(0.15, 0.15), shear=11.5, p=0.8):
#         self.degrees = degrees
#         self.translate = translate
#         self.shear = shear
#         self.p = p

#     def __call__(self, sample):
#         image, mask = sample
#         if random.random() < self.p:
#             print("Applied Affine Transform")  # Debugging message
#             angle = random.choice(range(-self.degrees, self.degrees + 1, 20))
#             translate_pix = [int(t * s) for t, s in zip(self.translate, image.shape[1:])]
#             shear_val = random.uniform(-self.shear, self.shear)
            
#             # Apply affine transform to image
#             image = F.affine(image, angle=angle, translate=translate_pix, scale=1.0, shear=[shear_val], interpolation=InterpolationMode.BILINEAR)
            
#             # Add channel dimension to mask, apply transform, then remove channel dimension
#             mask = mask.unsqueeze(0)  # Add channel dimension [H,W] -> [1,H,W]
#             mask = F.affine(mask, angle=angle, translate=translate_pix, scale=1.0, shear=[shear_val], interpolation=InterpolationMode.NEAREST)
#             mask = mask.squeeze(0)  # Remove channel dimension [1,H,W] -> [H,W]
            
#         return image, mask

# class RandomBrightnessContrast:
#     def __init__(self, brightness_range=(0.9, 1.1), contrast_range=(0.8, 1.2), p=0.7):
#         self.brightness_range = brightness_range
#         self.contrast_range = contrast_range
#         self.p = p

#     def __call__(self, sample):
#         image, mask = sample
#         if random.random() < self.p:
#             brightness_factor = random.uniform(*self.brightness_range)
#             contrast_factor = random.uniform(*self.contrast_range)
#             for c in range(image.shape[0]):
#                 channel = image[c]
#                 channel = channel * brightness_factor
#                 mean = channel.mean()
#                 channel = (channel - mean) * contrast_factor + mean
#                 image[c] = torch.clamp(channel, 0, 1)
#         return image, mask

# class RandomVerticalFlip:
#     def __init__(self, p=0.5):
#         self.p = p

#     def __call__(self, sample):
#         image, mask = sample
#         if random.random() < self.p:
#             print("Applied Vertical Flip")  # Debugging message
#             image = F.vflip(image)
#             mask = F.vflip(mask)
#         return image, mask

# class RandomHorizontalFlip:
#     def __init__(self, p=0.5):
#         self.p = p

#     def __call__(self, sample):
#         image, mask = sample
#         if random.random() < self.p:
#             print("Applied Horizontal Flip")  # Debugging message
#             image = F.hflip(image)
#             mask = F.hflip(mask)
#         return image, mask

# def get_transform(train: bool = False, enable_augmentation: bool = False):
#     """
#     Returns the appropriate transformation pipeline for training or evaluation.
    
#     Args:
#         train: Whether this is for training (True) or validation/test (False)
#         enable_augmentation: Whether to apply data augmentation
    
#     Returns:
#         A function that applies transformations to (image, mask) pairs
#     """
#     if train and enable_augmentation:
#         def transform_fn(image, mask):
#             print("🔄 Applying data augmentation...")  # Debug print
            
#             # Apply augmentations (modify probabilities as needed)
#             image, mask = apply_color_jitter(image, mask)
#             image, mask = apply_vertical_flip(image, mask)
#             image, mask = apply_horizontal_flip(image, mask)
            
#             return image, mask
#         return transform_fn
#     else:
#         def no_transform(image, mask):
#             """Identity transform - returns data unchanged"""
#             return image, mask
#         return no_transform



###################

# def apply_color_jitter(image, mask):
#     transform = transforms.ColorJitter(
#         brightness=(0.9, 1.1),  # Brightness 90%-110%
#         contrast=(0.8, 1.2)     # Contrast 80%-120%
#     )
#     channels = []
#     for i in range(image.shape[0]):
#         channel = transforms.ToPILImage()(image[i].unsqueeze(0))
#         channel = transform(channel)
#         channels.append(transforms.ToTensor()(channel).squeeze(0))
#     return torch.stack(channels), mask  # Return the mask unchanged

# # Function to apply vertical flip
# def apply_vertical_flip(image, mask):
#     transform = transforms.RandomVerticalFlip(p=1)
#     image = transform(image)
#     mask = transform(mask)
#     return image, mask

# # Function to apply horizontal flip
# def apply_horizontal_flip(image, mask):
#     transform = transforms.RandomHorizontalFlip(p=1)
#     image = transform(image)
#     mask = transform(mask)
#     return image, mask

# # Function to apply random affine transformation
# def apply_random_affine(image, mask):
#     transform = transforms.RandomAffine(degrees=20, translate=(0.15, 0.15))
#     channels = []
#     for i in range(image.shape[0]):
#         channel = transforms.ToPILImage()(image[i].unsqueeze(0))
#         channel = transform(channel)
#         channels.append(transforms.ToTensor()(channel).squeeze(0))

#     # Apply the same transformation to the mask
#     mask = transforms.ToPILImage()(mask)
#     mask = transform(mask)
#     mask = transforms.ToTensor()(mask)

#     return torch.stack(channels), mask


# def generate_random_affine_params():
#     """Generate random affine transformation parameters."""
#     return {
#         "angle": random.uniform(-20, 20),
#         "translate": [random.uniform(-0.15, 0.15), random.uniform(-0.15, 0.15)],
#         "scale": random.uniform(0.95, 1.05),
#         "shear": random.uniform(0, 0.2)
#     }

# def apply_affine_to_image(image, params):
#     """Apply the same affine transformation to all image channels using NEAREST."""
#     transformed_channels = []
#     for i in range(image.shape[0]):
#         pil_channel = transforms.ToPILImage()(image[i].unsqueeze(0))
#         transformed = transforms.functional.affine(
#             pil_channel,
#             angle=params["angle"],
#             translate=params["translate"],
#             scale=params["scale"],
#             shear=params["shear"],
#             interpolation=transforms.InterpolationMode.NEAREST
#         )
#         transformed_channels.append(transforms.ToTensor()(transformed).squeeze(0))
#     return torch.stack(transformed_channels)

# def apply_affine_to_mask(mask, params):
#     """Apply affine transformation with guaranteed class preservation."""
#     original_dtype = mask.dtype
#     original_unique = torch.unique(mask).tolist()
#     h, w = mask.shape
#     transformed_mask = torch.ones((h, w), dtype=original_dtype) * -1
    
#     # Create a class size dictionary to apply special handling for small classes
#     class_sizes = {}
#     for class_val in original_unique:
#         if class_val >= 0:  # Skip background (-1)
#             class_size = (mask == class_val).sum().item()
#             class_sizes[class_val] = class_size
            
#     # Process classes from smallest to largest for better small class preservation
#     sorted_classes = sorted([(cls, size) for cls, size in class_sizes.items()], 
#                            key=lambda x: x[1])
    
#     # Process each class separately, with special handling for small classes
#     for class_val, size in sorted_classes:
#         # For very small classes, use a lower threshold to capture more pixels
#         threshold = 0.2 if size < 50 else 0.5
        
#         # Create a binary mask for this class
#         binary_mask = (mask == class_val).to(torch.uint8) * 255
#         pil_mask = transforms.ToPILImage()(binary_mask)
        
#         # Apply the affine transformation
#         transformed = transforms.functional.affine(
#             pil_mask,
#             angle=params["angle"],
#             translate=params["translate"],
#             scale=params["scale"],
#             shear=params["shear"],
#             interpolation=transforms.InterpolationMode.NEAREST
#         )
        
#         # Convert back to tensor and apply appropriate threshold
#         transformed_tensor = transforms.ToTensor()(transformed).squeeze(0)
#         binary_result = transformed_tensor > threshold
        
#         # If class was completely lost, recover it
#         if not binary_result.any() and size > 0:
#             # Find center of mass of original class
#             indices = torch.nonzero(mask == class_val)
#             if len(indices) > 0:
#                 cy = indices[:, 0].float().mean().round().long()
#                 cx = indices[:, 1].float().mean().round().long()
                
#                 # Place a small region in the transformed mask
#                 for y in range(max(0, cy-1), min(h, cy+2)):
#                     for x in range(max(0, cx-1), min(w, cx+2)):
#                         transformed_mask[y, x] = class_val
                
#                 print(f"Recovered lost class {class_val} with {size} pixels")
#                 continue
                
#         # Apply the class value where binary mask is True
#         scalar_val = class_val if not isinstance(class_val, torch.Tensor) else class_val.item()
#         transformed_mask = torch.where(binary_result, 
#                                      torch.tensor(scalar_val, dtype=original_dtype), 
#                                      transformed_mask)
    
#     # Final verification and recovery of any still-missing classes
#     new_unique = torch.unique(transformed_mask).tolist()
#     missing = [val for val in original_unique if val >= 0 and val not in new_unique]
    
#     if missing:
#         for class_val in missing:
#             # Force preserve class in corners if all else failed
#             corners = [(0, 0), (0, w-1), (h-1, 0), (h-1, w-1)]
#             for i, (y, x) in enumerate(corners[:2]):  # Just use 2 corners
#                 transformed_mask[y, x] = class_val
#             print(f"Last-resort recovery of class {class_val} in corners")
    
#     return transformed_mask

# def apply_combined_augmentations(image, mask):
#     """Apply safe augmentations with improved class preservation."""
#     original_unique = torch.unique(mask).tolist()
#     original_dtype = mask.dtype
#     applied = []

#     # 1. Random horizontal flip (50% chance)
#     if random.random() > 0.5:
#         image, mask = apply_horizontal_flip(image, mask)
#         applied.append("h_flip")

#     # 2. Random vertical flip (50% chance)
#     if random.random() > 0.5:
#         image, mask = apply_vertical_flip(image, mask)
#         applied.append("v_flip")

#     # 3. Apply color jitter (50% chance)
#     if random.random() > 0.5:
#         image, mask = apply_color_jitter(image, mask)
#         applied.append("color_jitter")
    
#     # 4. Apply affine transformation with reduced probability (40% chance)
#     if random.random() > 0.6:
#         # Use gentler transformation parameters
#         params = {
#             "angle": random.uniform(-10, 10),  # Reduced from -20,20
#             "translate": [random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)],  # Reduced
#             "scale": random.uniform(0.95, 1.05),  # More conservative
#             "shear": random.uniform(0, 0.1)  # Reduced from 0,0.2
#         }
        
#         image = apply_affine_to_image(image, params)
#         mask = apply_affine_to_mask(mask, params)
#         applied.append("affine_nearest")

#     # Ensure mask has the right dtype
#     mask = mask.to(original_dtype)
    
#     # Final verification
#     new_unique = torch.unique(mask).tolist()
#     missing = {val for val in original_unique if val >= 0 and val not in new_unique}
#     if missing:
#         print(f"WARNING: Lost classes {missing} after {applied}")
        
#     return image, mask



##################
def augment_minority_classes(
    dataset, class_distributions, class_labels, target_ratios,
    fold_assignments=None, augmentation_functions=None, indices_to_augment=None
):
    """
    Augment minority classes in a CalperumDataset to meet target ratios.

    Args:
        dataset: CalperumDataset object with in-memory .images and .masks.
        class_distributions: Dict of current class percentages.
        class_labels: Dict mapping class index to class name.
        target_ratios: Dict mapping class name to target ratio (0-1).
        fold_assignments: Optional dict mapping original sample index to fold.
        augmentation_functions: Optional list of augmentation functions.

    Returns:
        dict: Augmented sample count per class.
    """
    if not hasattr(dataset, "images") or not hasattr(dataset, "masks"):
        raise ValueError("Dataset must be loaded into memory with .images and .masks attributes.")
    if not hasattr(dataset, "augmented_from_idx"):
        dataset.augmented_from_idx = list(range(len(dataset.images)))
    if augmentation_functions is None:
        augmentation_functions = []

    augmented_counts = {}
    new_images = list(dataset.images)
    new_masks = list(dataset.masks)
    new_fold_assignments = dict(fold_assignments) if fold_assignments else {}

    original_size = len(dataset.images)
    for class_idx, class_name in class_labels.items():
        current_ratio = class_distributions.get(class_name, 0)
        target_ratio = target_ratios.get(class_name, 0.1) * 100  # Target in percent

        if current_ratio < target_ratio:
            print(f"Augmenting class '{class_name}' (current ratio: {current_ratio:.2f}%, target ratio: {target_ratio:.2f}%)")

            # Only use training samples for augmentation
            class_samples = [
                (img, mask, idx)
                for idx, (img, mask) in enumerate(zip(dataset.images, dataset.masks))
                if (np.array(mask) == class_idx).sum() > 0
                   and (indices_to_augment is None or idx in indices_to_augment)
            ]

            if not class_samples:
                print(f"⚠️ No training samples found for class '{class_name}' in dataset.")
                continue

            required_count = int(((target_ratio / 100) * original_size) - (current_ratio / 100 * original_size))
            augmented = []

            for i in range(required_count):
                img, mask, original_idx = class_samples[i % len(class_samples)]
                aug_img, aug_mask = img.clone(), mask.clone()

                for aug_func in augmentation_functions:
                    aug_img, aug_mask = aug_func(aug_img, aug_mask)

                new_images.append(aug_img)
                new_masks.append(aug_mask)
                dataset.augmented_from_idx.append(original_idx)  # <-- Track original index

                if fold_assignments:
                    new_idx = len(new_images) - 1
                    if original_idx in fold_assignments:
                        new_fold_assignments[new_idx] = fold_assignments[original_idx]
                    else:
                        print(f"Warning: original_idx {original_idx} not in fold_assignments. Assigning to fold -1.")
                        new_fold_assignments[new_idx] = -1

                augmented.append((aug_img, aug_mask))

            augmented_counts[class_name] = len(augmented)

    dataset.images = new_images
    dataset.masks = new_masks

    if fold_assignments:
        fold_assignments.update(new_fold_assignments)

    print(f"✅ Augmented counts: {augmented_counts}")
    return augmented_counts


# === Pixel-level class augmentation ===
def augment_minority_classes_pixel_level(dataset, class_labels, target_pixel_ratios, fold_assignments=None, augmentation_functions=None, max_aug_per_class=200):
    if not hasattr(dataset, "images") or not hasattr(dataset, "masks"):
        raise ValueError("Dataset must be loaded into memory with .images and .masks attributes.")

    if augmentation_functions is None:
        augmentation_functions = [apply_combined_augmentations]

    augmented_counts = {}
    new_images = list(dataset.images)
    new_masks = list(dataset.masks)
    new_fold_assignments = dict(fold_assignments) if fold_assignments else {}

    total_pixels = sum(mask.numel() for mask in dataset.masks)
    pixel_counts = {cls: 0 for cls in class_labels.values()}
    for mask in dataset.masks:
        for idx, name in class_labels.items():
            pixel_counts[name] += (mask == idx).sum().item()

    for idx, name in class_labels.items():
        current = pixel_counts[name]
        target = int(target_pixel_ratios[name] * total_pixels)
        if current >= target:
            continue

        print(f"⬆️ Pixel-level augmenting class '{name}' (current: {current}, target: {target})")
        samples = [(img, msk, i) for i, (img, msk) in enumerate(zip(dataset.images, dataset.masks)) if (msk == idx).sum().item() > 0]
        samples.sort(key=lambda x: (x[1] == idx).sum().item(), reverse=True)

        if not samples:
            print(f"⚠️ No samples found for class '{name}'.")
            continue

        i, added_pixels, augmented = 0, 0, []
        while current + added_pixels < target and len(augmented) < max_aug_per_class:
            img, msk, orig = samples[i % len(samples)]
            aug_img, aug_msk = img.clone(), msk.clone()
            for aug_func in augmentation_functions:
                aug_img, aug_msk = aug_func(aug_img, aug_msk)
            new_images.append(aug_img)
            new_masks.append(aug_msk)
            new_idx = len(new_images) - 1
            if fold_assignments:
                new_fold_assignments[new_idx] = fold_assignments.get(orig, -1)
            added_pixels += (aug_msk == idx).sum().item()
            augmented.append((aug_img, aug_msk))
            i += 1

        augmented_counts[name] = len(augmented)

    dataset.images = new_images
    dataset.masks = new_masks
    if fold_assignments:
        fold_assignments.update(new_fold_assignments)

    print(f"\n✅ Pixel-level augmented counts: {augmented_counts}")

    # Final class pixel ratios
    total_aug_pixels = sum((m == cls_idx).sum().item() for m in new_masks for cls_idx in class_labels)
    print("\n📊 Final pixel distribution:")
    for cls_idx, name in class_labels.items():
        p_count = sum((m == cls_idx).sum().item() for m in new_masks)
        print(f"  {name}: {p_count / total_aug_pixels:.2%}")

    return augmented_counts


