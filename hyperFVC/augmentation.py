"""Sensor-specific training augmentation for paired reflectance and FVC masks."""

import albumentations as A
import cv2
import numpy as np


def build_augmentation(sensor: str) -> A.Compose:
    """Build the MICA or Hyspec training protocol for an HWC reflectance patch.

    Pass a spatially aligned class mask with `mask=`. An optional binary
    `ignore_mask=` follows the same flips and rotations as the class mask.
    FX10, FX17 and combined FX10–FX17 use the Hyspec core protocol.
    """
    profile = sensor.strip().lower().replace("_", "-").replace("–", "-")
    if profile not in {"mica", "hyspec", "fx10", "fx17", "fx10-fx17"}:
        raise ValueError(f"Unknown sensor {sensor!r}. Choose MICA, Hyspec, FX10, FX17, or FX10–FX17.")

    transforms = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Lambda(image=spectral_brightness_contrast_jitter, p=0.5),
    ]
    if profile == "mica":
        transforms.extend([
            A.Lambda(image=global_gain_jitter, p=0.5),
            A.Lambda(image=per_band_gain_jitter, p=0.5),
            A.Lambda(image=random_gamma_jitter, p=0.35),
            A.Lambda(image=mild_gaussian_noise, p=0.2),
            A.Lambda(image=random_shadow_patch, p=0.35),
        ])

    return A.Compose(transforms, p=1.0, additional_targets={"ignore_mask": "mask"})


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
