import os
from typing import Optional, Tuple

import numpy as np


def get_patch_size_from_env(default: int = 256) -> Optional[int]:
    """Return patch size from env var PATCH_SIZE.

    - If PATCH_SIZE is unset, returns `default`.
    - If PATCH_SIZE is set to 0 or a negative value, returns None (disabled).

        Practical note:
        - If your training/validation reads already-exported 256×256 image+mask pairs,
            you can disable the runtime center-crop/pad by setting `PATCH_SIZE=0` (or < 0).
            The dataset preprocessing functions will then leave rasters at their on-disk size.
    """
    raw = os.getenv("PATCH_SIZE")
    if raw is None or str(raw).strip() == "":
        size = default
    else:
        try:
            size = int(str(raw).strip())
        except ValueError:
            raise ValueError(f"Invalid PATCH_SIZE={raw!r}; expected int")

    return None if size <= 0 else size


def _center_crop_pad_hw(
    arr_hw: np.ndarray,
    target_hw: Tuple[int, int],
    *,
    pad_value,
) -> np.ndarray:
    if arr_hw.ndim != 2:
        raise ValueError(f"Expected [H,W], got shape={arr_hw.shape}")

    target_h, target_w = target_hw
    height, width = arr_hw.shape

    # Pad if needed (symmetric)
    pad_h = max(0, target_h - height)
    pad_w = max(0, target_w - width)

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
        height, width = arr_hw.shape

    # Center crop if needed
    if height > target_h:
        top = (height - target_h) // 2
        arr_hw = arr_hw[top : top + target_h, :]
        height = target_h
    if width > target_w:
        left = (width - target_w) // 2
        arr_hw = arr_hw[:, left : left + target_w]

    return arr_hw


def center_crop_pad_chw(
    arr_chw: np.ndarray,
    size: int,
    *,
    pad_value=0,
) -> np.ndarray:
    """Center crop/pad CHW array to [C, size, size]."""
    if arr_chw.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got shape={arr_chw.shape}")

    channels, height, width = arr_chw.shape
    out = np.empty((channels, 0, 0), dtype=arr_chw.dtype)  # overwritten below

    # Process per-channel to keep dtype and allow per-channel NaN pad if needed.
    cropped_bands = []
    for c in range(channels):
        band = _center_crop_pad_hw(arr_chw[c], (size, size), pad_value=pad_value)
        cropped_bands.append(band)

    out = np.stack(cropped_bands, axis=0)
    return out


def center_crop_pad_hw(
    arr_hw: np.ndarray,
    size: int,
    *,
    pad_value=-1,
) -> np.ndarray:
    """Center crop/pad HW array to [size, size]."""
    return _center_crop_pad_hw(arr_hw, (size, size), pad_value=pad_value)
