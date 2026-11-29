import numpy as np
import torch
import os
import tempfile
import uuid

from dataset.patch_ops import center_crop_pad_chw, get_patch_size_from_env
from dataset.rasterio_loader import import_rasterio_with_env_libs


_PATCH_SIZE_ENV = object()
_SCALE_LOG_RUN_ID_ENV = "FVC_SCALE_LOG_RUN_ID"
_BAND_PERMUTATION_LOG_RUN_ID_ENV = "FVC_BAND_PERMUTATION_LOG_RUN_ID"

if _SCALE_LOG_RUN_ID_ENV not in os.environ:
    os.environ[_SCALE_LOG_RUN_ID_ENV] = uuid.uuid4().hex
if _BAND_PERMUTATION_LOG_RUN_ID_ENV not in os.environ:
    os.environ[_BAND_PERMUTATION_LOG_RUN_ID_ENV] = uuid.uuid4().hex


def _should_log_float_reflectance_scale() -> bool:
    sentinel_path = os.path.join(
        tempfile.gettempdir(),
        f"fvc_scale_reflectance_{os.environ[_SCALE_LOG_RUN_ID_ENV]}.flag",
    )
    try:
        fd = os.open(sentinel_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(fd)
    return True


def _should_log_band_permutation() -> bool:
    sentinel_path = os.path.join(
        tempfile.gettempdir(),
        f"fvc_band_permutation_{os.environ[_BAND_PERMUTATION_LOG_RUN_ID_ENV]}.flag",
    )
    try:
        fd = os.open(sentinel_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.close(fd)
    return True


def _import_rasterio():
    return import_rasterio_with_env_libs()


def _resolve_envi_header_to_data_path(path: str) -> str:
    """If a user passes an ENVI header (.hdr), resolve to the adjacent data file."""
    lower = str(path).lower()
    if not lower.endswith(".hdr"):
        return path

    base = path[:-4]
    for ext in (".dat", ".img"):
        candidate = base + ext
        if os.path.exists(candidate):
            return candidate
    return path


def maybe_scale_float_reflectance_image(image):
    """Scale 0..1-style float reflectance inputs to the int-style training range."""
    if not isinstance(image, np.ndarray):
        return image
    if not np.issubdtype(image.dtype, np.floating):
        return image

    enabled = os.getenv("AUTO_SCALE_FLOAT_REFLECTANCE", "1").strip().lower()
    if enabled not in {"1", "true", "yes", "y", "on"}:
        return image

    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return image.astype(np.float32, copy=False)

    min_val = float(finite.min())
    max_val = float(finite.max())
    # Site 1 training tiles are stored as int-like reflectance counts (~0..10000).
    # Site 2 mosaics/tiles can arrive as 0..1 float reflectance. Match the model's training scale.
    if min_val >= -0.2 and max_val <= 1.5:
        scale_factor = float(os.getenv("FLOAT_REFLECTANCE_SCALE_FACTOR", "10000"))
        scaled = image.astype(np.float32, copy=False) * scale_factor
        if _should_log_float_reflectance_scale():
            print(
                f"Scaled floating reflectance input by {scale_factor:g} to match training range "
                f"(example min={min_val:.6f}, max={max_val:.6f}; logging once per run)"
            )
        return scaled

    return image.astype(np.float32, copy=False)


def _parse_band_permutation_indices(indices_text: str, num_bands: int) -> np.ndarray:
    indices = np.array([int(value.strip()) for value in indices_text.split(",") if value.strip() != ""], dtype=int)
    if indices.size != num_bands:
        raise ValueError(
            f"BAND_PERMUTATION_INDICES has {indices.size} entries, but the loaded image has {num_bands} bands."
        )
    if sorted(indices.tolist()) != list(range(num_bands)):
        raise ValueError(
            "BAND_PERMUTATION_INDICES must be a zero-based permutation containing each band index exactly once."
        )
    return indices


def _band_permutation_for_image(num_bands: int) -> np.ndarray | None:
    mode = os.getenv("BAND_PERMUTATION_MODE", "disabled").strip().lower()
    if mode in {"", "0", "false", "off", "none", "disabled"}:
        return None

    explicit_indices = os.getenv("BAND_PERMUTATION_INDICES", "").strip()
    if explicit_indices:
        permutation = _parse_band_permutation_indices(explicit_indices, num_bands)
    elif mode in {"fixed", "random", "shuffle"}:
        seed = int(os.getenv("BAND_PERMUTATION_SEED", "2026").strip())
        permutation = np.random.default_rng(seed).permutation(num_bands)
    elif mode == "reverse":
        permutation = np.arange(num_bands - 1, -1, -1)
    else:
        raise ValueError(
            "BAND_PERMUTATION_MODE must be one of disabled, fixed, random, shuffle, or reverse; "
            f"got {mode!r}."
        )

    if _should_log_band_permutation():
        preview = permutation[: min(20, num_bands)].tolist()
        print(
            f"Applying band-order permutation mode={mode!r} to {num_bands} bands. "
            f"First permuted source indices: {preview}"
        )
    return permutation


def apply_optional_band_order_permutation(image):
    """Apply a deterministic channel-order permutation for spectral-order ablations."""
    if not isinstance(image, np.ndarray) or image.ndim < 3:
        return image
    permutation = _band_permutation_for_image(image.shape[0])
    if permutation is None:
        return image
    return image[permutation]


def load_raw_multispectral_image(
    img_name,
    target_channels=None,
    preserve_dtype=True,
    selected_band_indices=None,
    patch_size_override=_PATCH_SIZE_ENV,
):
    """ 
    Load multispectral/hyperspectral data with flexible band handling.
    
    Args:
        img_name: Path to the raster file
        target_channels: Number of channels to use. If None, uses all bands.
                        If fewer bands exist than target, uses all available.
                        If more bands exist, selects evenly distributed bands.
        selected_band_indices: Optional explicit list of band indices to use.
                      If provided, takes precedence over target_channels.
        preserve_dtype: If True, keeps original dtype (e.g., int16). If False, converts to float32.
    
    Returns:
        image: numpy array of shape (channels, height, width) in original or float32 dtype
        profile: rasterio profile metadata
    """
    img_name = _resolve_envi_header_to_data_path(img_name)
    rasterio = _import_rasterio()
    with rasterio.open(img_name) as src:
        # Read all bands - rasterio preserves original dtype (int16 for hyperspectral)
        image = src.read()
        image = maybe_scale_float_reflectance_image(image)
        profile = src.profile
        
        num_bands = image.shape[0]
        original_dtype = image.dtype
        
        # Only convert if explicitly requested (preserve_dtype=False)
        if not preserve_dtype:
            if image.dtype == np.int16:
                image = image.astype(np.float32)
                print(f"Converted int16 to float32: {num_bands} bands")
            elif image.dtype != np.float32:
                image = image.astype(np.float32)
                print(f"Converted {image.dtype} to float32: {num_bands} bands")
    
        
        # Explicit index-based band selection takes precedence
        if selected_band_indices is not None and len(selected_band_indices) > 0:
            valid_indices = [idx for idx in selected_band_indices if 0 <= idx < num_bands]
            if len(valid_indices) == 0:
                raise ValueError(
                    f"No valid selected_band_indices for image with {num_bands} bands: {selected_band_indices}"
                )
            if len(valid_indices) < len(selected_band_indices):
                print(
                    f"Warning: Some selected_band_indices are out of range for {num_bands} bands. "
                    f"Using valid indices only: {valid_indices}"
                )
            image = image[valid_indices]
            print(f"Selected {len(valid_indices)} explicit bands from {num_bands} total bands")
            print(f"Selected band indices: {valid_indices}")

        # Otherwise, channel-count selection
        elif target_channels is not None and num_bands > target_channels:
            selected_indices = np.linspace(0, num_bands - 1, target_channels, dtype=int)
            image = image[selected_indices]
            print(f"Selected {target_channels} bands from {num_bands} total bands")
            print(f"Selected band indices: {selected_indices.tolist()}")
        elif target_channels is not None and num_bands < target_channels:
            print(f"Warning: Requested {target_channels} bands but only {num_bands} available. Using all {num_bands} bands.")

        image = apply_optional_band_order_permutation(image)

        # Crop/pad to fixed patch size for model input unless explicitly overridden.
        if patch_size_override is _PATCH_SIZE_ENV:
            patch_size = get_patch_size_from_env(default=256)
        else:
            patch_size = patch_size_override
        if patch_size is not None:
            image = center_crop_pad_chw(image, patch_size, pad_value=0)

    return image, profile  # Return the processed image and the profile


''' Normalisation based on local statistics (drawn from the pixels in each individual tile)
    CNN function (or how they transform image data into information); they primarily work on patterns 
    and relative pixel values rather than absolute values. 
    This makes them also quite robust against differences in illumination conditions.
'''
# a) Normalise image to [0, 1]
def prep_normalise_image(img_name, target_channels=None):
    """ Normalise each channel of the image to [0, 1] by dividing by the maximum value in each channel. """
    rasterio = _import_rasterio()
    with rasterio.open(img_name) as src:
        image = src.read()
        profile = src.profile
        
        num_bands = image.shape[0]
        
        # Convert to float32 if needed
        if image.dtype == np.int16 or image.dtype != np.float32:
            image = image.astype(np.float32)
        
        # Band selection
        if target_channels is not None and num_bands > target_channels:
            selected_indices = np.linspace(0, num_bands - 1, target_channels, dtype=int)
            image = image[selected_indices]

        image = apply_optional_band_order_permutation(image)
        
        normalise_image = np.zeros_like(image)  # Initialize a zero array with the same shape as the input image
        for i in range(image.shape[0]):  # Iterate over each channel
            max_val = image[i].max()
            if max_val > 0:  # Avoid division by zero
                normalise_image[i] = image[i] / max_val
                
        # normalise_image = np.round(normalise_image, 4)  # Round the normalized image to 4 decimal places
        return normalise_image, profile  # Return the normalized image and the profile


# b) Calculate 99th percentile and normalize image to [0, 1]
'''implement the percentile-based normalization (or contrast stretching)'''
''' represent 99% of the maximum value instead of the absolute maximum value, 
    you need to calculate the 99th percentile of the image data and normalize based on that value.'''
'''using the 1st and 99th percentiles for normalization, you're essentially stretching the pixel values 
    between these two percentiles to cover the full range of [0, 1].referred to as contrast stretching, 
    which can enhance the contrast in an image.
'''
def prep_contrast_stretch_image(img_name, target_channels=None):
    """ Apply contrast stretching to each channel of the image using the 1st and 99th percentiles. """
    rasterio = _import_rasterio()
    with rasterio.open(img_name) as src:
        image = src.read()
        profile = src.profile
        
        num_bands = image.shape[0]
        
        # Convert to float32 if needed
        if image.dtype == np.int16 or image.dtype != np.float32:
            image = image.astype(np.float32)
        
        # Band selection
        if target_channels is not None and num_bands > target_channels:
            selected_indices = np.linspace(0, num_bands - 1, target_channels, dtype=int)
            image = image[selected_indices]
        
        contrast_stretched_image = np.zeros_like(image, dtype=np.float32)  # Initialize a zero array

        for i in range(image.shape[0]):  # Iterate over each channel
            channel = image[i]
            p1, p99 = np.percentile(channel, [1, 99])
            if p99 > p1:  # Avoid division by zero or negative values
                contrast_stretched_image[i] = (channel - p1) / (p99 - p1)
                contrast_stretched_image[i] = np.clip(contrast_stretched_image[i], 0, 1)  # Clip values to [0, 1]
            else:
                contrast_stretched_image[i] = np.zeros_like(channel)  # Handle cases where no adjustment is needed
        
        
        # contrast_stretched_image = np.round(contrast_stretched_image, 4)  # Round the contrast-stretched image to 4 decimal places
        return contrast_stretched_image, profile  # Return the contrast-stretched image and the profile


def convertImg_to_tensor(data, dtype=torch.float32):
    """ 
    Convert numpy array to a PyTorch tensor of specified type.
    Handles float32, int16, and uint8 data types.
    
    Args:
        data: numpy array or torch tensor
        dtype: target torch dtype (default: torch.float32)
    
    Returns:
        torch.Tensor of specified dtype
    """
    if isinstance(data, np.ndarray):
        # Handle different input dtypes
        if data.dtype == np.int16:
            # Convert int16 to the target dtype (typically float32 for neural networks)
            if dtype == torch.float32:
                return torch.from_numpy(data.astype(np.float32))
            else:
                return torch.from_numpy(data).type(dtype)
        elif data.dtype == np.uint8:
            # Handle uint8 (RGB images)
            if dtype == torch.float32:
                return torch.from_numpy(data.astype(np.float32))
            else:
                return torch.from_numpy(data).type(dtype)
        else:
            # For float32 and other types
            return torch.from_numpy(data).type(dtype)
    elif isinstance(data, torch.Tensor):
        return data.type(dtype)
    else:
        raise TypeError(f"Expected np.ndarray or torch.Tensor, but got {type(data)}")


############# RGB imagery
'''function for RGB 8-bit images'''
def load_raw_rgb_image(img_name):
    """ Load raw RGB 8-bit data using rasterio without normalization or contrast stretching. """
    rasterio = _import_rasterio()
    with rasterio.open(img_name) as src:
        image = src.read().astype(np.uint8)  # Read the raster data as 8-bit unsigned integers (0-255)
        profile = src.profile  # Extract the profile containing metadata
    return image, profile  # Return the raw RGB image and the profile
