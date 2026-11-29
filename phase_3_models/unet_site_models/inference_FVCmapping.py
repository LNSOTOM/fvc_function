#%%
# Release Cache
import gc
import ctypes
import os
import re
import sys
from glob import glob
from pathlib import Path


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


_preload_env_shared_libs()


def report_gpu():
   print(torch.cuda.list_gpu_processes())
   gc.collect()
   torch.cuda.empty_cache()


#%%
########## 12.b enhancement' for list subdirectories
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model.unet_module import UNetModule
from metrics.evaluation_bestmodel import ModelEvaluator
import config_param
from dataset.calperum_dataset import CalperumDataset
from dataset.data_loaders_fold_blockcross_subsampling import get_dataset_splits, block_cross_validation
from matplotlib.colors import ListedColormap
from rasterio.features import shapes
from shapely.geometry import shape
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
import logging
from dataset.image_preprocessing import _resolve_envi_header_to_data_path, maybe_scale_float_reflectance_image
from dataset.patch_ops import get_patch_size_from_env

# Set up logging
logging.basicConfig(level=logging.INFO)

_PREDICTION_COLORMAP = {
    0: (218, 226, 47, 255),
    1: (99, 50, 234, 255),
    2: (227, 70, 238, 255),
    255: (183, 183, 183, 0),
}


def _resolve_inference_input_path(img_path: str) -> str:
    """Resolve directories, ENVI stems, and headers to an actual raster file path."""
    raster_suffixes = (".tif", ".tiff", ".dat", ".img", ".bsq", ".bil", ".bip", ".hdr")
    path = Path(img_path)

    if path.is_dir():
        preferred_name = os.getenv("INFERENCE_TILE_NAME", "tiles_hyperspectral_30.tif").strip()
        if preferred_name:
            preferred_path = path / preferred_name
            if preferred_path.exists():
                return _resolve_envi_header_to_data_path(str(preferred_path))

        for candidate in sorted(path.iterdir()):
            if candidate.suffix.lower() in raster_suffixes:
                return _resolve_envi_header_to_data_path(str(candidate))

        raise FileNotFoundError(f"No raster files found in inference directory {img_path}.")

    if path.exists():
        return _resolve_envi_header_to_data_path(str(path))

    if path.suffix:
        return str(path)

    candidate_strings = [str(path) + suffix for suffix in raster_suffixes]
    candidate_strings.append(str(path) + "_cog.tif")
    for candidate in candidate_strings:
        if Path(candidate).exists():
            return _resolve_envi_header_to_data_path(candidate)

    return str(path)


def _resolve_checkpoint_dir_path(checkpoint_dir: str) -> str:
    path = Path(checkpoint_dir)
    if path.exists():
        return str(path)

    parent = path.parent
    if parent.is_dir():
        for child in parent.iterdir():
            if child.is_dir() and child.name.lower() == path.name.lower():
                return str(child)

    return checkpoint_dir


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


def _resolve_model_checkpoint_path() -> str:
    explicit_path = os.getenv("INFERENCE_CHECKPOINT_PATH", "").strip()
    if explicit_path:
        return explicit_path

    checkpoint_dir = _resolve_checkpoint_dir_path(
        os.getenv("INFERENCE_CHECKPOINT_DIR", getattr(config_param, "CHECKPOINT_DIR", ""))
    )
    block_num = int(os.getenv("INFERENCE_BLOCK_NUM", "3"))
    checkpoint_path = _find_best_checkpoint(checkpoint_dir, block_num)
    if checkpoint_path:
        return checkpoint_path

    raise FileNotFoundError(
        f"Could not resolve an inference checkpoint in {checkpoint_dir} for block {block_num}."
    )


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


def _resolve_inference_backend() -> str:
    raw_backend = os.getenv("INFERENCE_BACKEND", "pytorch").strip().lower()
    aliases = {
        "torch": "pytorch",
        "pytorch": "pytorch",
        "onnx": "onnx",
        "onnxruntime": "onnx",
    }
    backend = aliases.get(raw_backend)
    if backend is None:
        raise ValueError(
            f"Unsupported INFERENCE_BACKEND={raw_backend!r}. Supported values: pytorch, onnx"
        )
    return backend


def _resolve_onnx_path(checkpoint_path: str, tile_size: int) -> str:
    explicit_path = os.getenv("INFERENCE_ONNX_PATH", "").strip()
    if explicit_path:
        return explicit_path

    checkpoint = Path(checkpoint_path)
    sensor_profile = re.sub(r"[^A-Za-z0-9._-]+", "_", getattr(config_param, "SENSOR_PROFILE", "model"))
    onnx_dir = checkpoint.parent / "onnx_exports"
    onnx_name = f"{checkpoint.stem}_{sensor_profile}_tile{int(tile_size)}.onnx"
    return str(onnx_dir / onnx_name)


def _export_checkpoint_to_onnx(checkpoint_path: str, onnx_path: str, tile_size: int) -> str:
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "ONNX export requested, but the 'onnx' package is not installed in the active environment."
        ) from exc

    export_device = torch.device("cpu")
    model = UNetModule().to(export_device)
    _load_checkpoint_flexible(model, checkpoint_path, export_device)
    model.eval()

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    dummy_input = torch.zeros(
        1,
        config_param.IN_CHANNELS,
        int(tile_size),
        int(tile_size),
        dtype=torch.float32,
        device=export_device,
    )

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "logits": {0: "batch", 2: "height", 3: "width"},
            },
        )

    exported_model = onnx.load(onnx_path)
    onnx.checker.check_model(exported_model)
    logging.info("Exported ONNX model to %s", onnx_path)
    return onnx_path


def _resolve_onnx_providers(ort_module) -> list[str]:
    available_providers = ort_module.get_available_providers()
    requested_raw = os.getenv("INFERENCE_ONNX_PROVIDERS", "").strip()
    if requested_raw:
        requested = [provider.strip() for provider in requested_raw.split(",") if provider.strip()]
    else:
        requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    providers = [provider for provider in requested if provider in available_providers]
    if not providers:
        raise RuntimeError(
            "ONNX Runtime is available, but none of the requested providers are installed. "
            f"Requested={requested}, available={available_providers}"
        )
    return providers


def _create_onnx_session(onnx_path: str):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "ONNX inference requested, but the 'onnxruntime' package is not installed in the active environment."
        ) from exc

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = _resolve_onnx_providers(ort)
    session = ort.InferenceSession(onnx_path, sess_options=session_options, providers=providers)
    logging.info(
        "Created ONNX Runtime session with providers=%s (available=%s)",
        session.get_providers(),
        ort.get_available_providers(),
    )
    return session


def _prepare_inference_backend(checkpoint_path: str, tile_size: int, device):
    backend = _resolve_inference_backend()
    if backend == "pytorch":
        model = UNetModule().to(device)
        _load_checkpoint_flexible(model, checkpoint_path, device)
        model.eval()
        return backend, model, checkpoint_path

    onnx_path = _resolve_onnx_path(checkpoint_path, tile_size)
    should_export = _env_flag("INFERENCE_ONNX_FORCE_EXPORT") or not Path(onnx_path).exists()
    if should_export:
        _export_checkpoint_to_onnx(checkpoint_path, onnx_path, tile_size)
    else:
        logging.info("Reusing existing ONNX model at %s", onnx_path)

    session = _create_onnx_session(onnx_path)
    return backend, session, onnx_path


def _coerce_inference_storage_dtype(tile: np.ndarray) -> np.ndarray:
    """Keep inference raster storage aligned with int16-trained inputs."""
    if not isinstance(tile, np.ndarray):
        return tile

    if tile.dtype == np.int16:
        return tile

    int16_info = np.iinfo(np.int16)
    if np.issubdtype(tile.dtype, np.floating):
        tile = np.nan_to_num(
            tile,
            nan=0.0,
            posinf=float(int16_info.max),
            neginf=float(int16_info.min),
        )
        tile = np.clip(np.rint(tile), int16_info.min, int16_info.max)
        return tile.astype(np.int16, copy=False)

    if np.issubdtype(tile.dtype, np.integer):
        tile = np.clip(tile, int16_info.min, int16_info.max)
        return tile.astype(np.int16, copy=False)

    return tile.astype(np.int16, copy=False)


def _get_model_band_indexes(src):
    selected_band_indices = getattr(config_param, "SELECTED_BAND_INDICES", None)
    target_channels = getattr(config_param, "IN_CHANNELS", None)
    num_bands = src.count

    if selected_band_indices:
        valid_indices = [idx for idx in selected_band_indices if 0 <= idx < num_bands]
        if not valid_indices:
            raise ValueError(
                f"No valid selected_band_indices for raster with {num_bands} bands: {selected_band_indices}"
            )
        return [idx + 1 for idx in valid_indices]

    if target_channels is not None and num_bands > target_channels:
        selected = np.linspace(0, num_bands - 1, target_channels, dtype=int)
        return [int(idx) + 1 for idx in selected]

    return list(range(1, num_bands + 1))


def _parse_target_resolution_from_env():
    raw = os.getenv("INFERENCE_TARGET_RESOLUTION", "").strip()
    if not raw:
        return None
    if "," in raw:
        x_str, y_str = [part.strip() for part in raw.split(",", 1)]
        return (abs(float(x_str)), abs(float(y_str)))
    value = abs(float(raw))
    return (value, value)


def _resolve_inference_tile_size() -> int:
    raw = os.getenv("INFERENCE_TILE_SIZE", "").strip()
    if raw:
        value = int(raw)
        if value <= 0:
            raise ValueError(f"INFERENCE_TILE_SIZE must be > 0, got {value}")
        return value

    patch_size = get_patch_size_from_env(default=256)
    return patch_size if patch_size is not None else 256


def _resolve_inference_tile_overlap(tile_size: int) -> int:
    """Pixel overlap between adjacent inference tiles.

    Overlap reduces visible seams caused by CNN border effects by discarding a halo
    around each tile when stitching.
    """

    raw = os.getenv("INFERENCE_TILE_OVERLAP", "").strip()
    if raw:
        value = int(raw)
    else:
        # Sensible default: 1/8th of tile size (e.g., 32px for 256px tiles).
        value = max(0, int(tile_size) // 8)

    if value < 0:
        raise ValueError(f"INFERENCE_TILE_OVERLAP must be >= 0, got {value}")
    if value * 2 >= int(tile_size):
        raise ValueError(
            f"INFERENCE_TILE_OVERLAP must be < tile_size/2. Got overlap={value} tile_size={tile_size}"
        )
    return int(value)


def _iter_training_reference_folders():
    candidates = []
    for attr_name in ("SUBSAMPLE_IMAGE_DIR", "SUBSAMPLE_IMAGE_DIR_WRITE", "IMAGE_FOLDER"):
        value = getattr(config_param, attr_name, None)
        if not value:
            continue
        if isinstance(value, str):
            candidates.append(value)
        else:
            candidates.extend(list(value))

    seen = set()
    ordered = []
    for folder in candidates:
        folder_str = str(folder)
        if folder_str in seen:
            continue
        seen.add(folder_str)
        ordered.append(folder_str)
    return ordered


def _detect_training_reference_sample():
    for folder in _iter_training_reference_folders():
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith((".tif", ".tiff", ".dat", ".img")):
                continue
            path = os.path.join(folder, name)
            try:
                with rasterio.open(path) as sample_src:
                    return {
                        "path": path,
                        "resolution": (abs(float(sample_src.res[0])), abs(float(sample_src.res[1]))),
                        "shape": (int(sample_src.height), int(sample_src.width)),
                        "bands": int(sample_src.count),
                    }
            except Exception:
                continue
    return None


def _detect_training_resolution_from_config():
    sample = _detect_training_reference_sample()
    if sample is None:
        return None
    return sample["resolution"]

def _resolve_target_inference_resolution():
    explicit = _parse_target_resolution_from_env()
    if explicit is not None:
        return explicit

    auto_align = os.getenv("AUTO_ALIGN_INFERENCE_RESOLUTION", "1").strip().lower()
    if auto_align not in {"1", "true", "yes", "y", "on"}:
        return None
    return _detect_training_resolution_from_config()

def _needs_resolution_alignment(src_res, target_res, tolerance=0.05):
    if target_res is None:
        return False
    src_x, src_y = abs(float(src_res[0])), abs(float(src_res[1]))
    tgt_x, tgt_y = abs(float(target_res[0])), abs(float(target_res[1]))
    if tgt_x <= 0 or tgt_y <= 0:
        return False
    x_diff = abs(src_x - tgt_x) / tgt_x
    y_diff = abs(src_y - tgt_y) / tgt_y
    return max(x_diff, y_diff) > tolerance

def _open_aligned_inference_source(base_src):
    training_sample = _detect_training_reference_sample()
    target_res = _resolve_target_inference_resolution()
    if not _needs_resolution_alignment(base_src.res, target_res):
        logging.info("Inference source resolution %.4fm x %.4fm", abs(base_src.res[0]), abs(base_src.res[1]))
        if training_sample is not None:
            logging.info(
                "Training reference tile: %s shape=%s res=(%.4f, %.4f) bands=%d",
                os.path.basename(training_sample["path"]),
                training_sample["shape"],
                training_sample["resolution"][0],
                training_sample["resolution"][1],
                training_sample["bands"],
            )
        return base_src, None

    left, bottom, right, top = base_src.bounds
    target_x, target_y = target_res
    width = max(1, int(np.ceil((right - left) / target_x)))
    height = max(1, int(np.ceil((top - bottom) / target_y)))
    transform = from_origin(left, top, target_x, target_y)

    vrt = WarpedVRT(
        base_src,
        crs=base_src.crs,
        transform=transform,
        width=width,
        height=height,
        resampling=Resampling.bilinear,
    )
    logging.info(
        "Aligned inference resolution from %.4fm x %.4fm to %.4fm x %.4fm using bilinear resampling",
        abs(base_src.res[0]),
        abs(base_src.res[1]),
        target_x,
        target_y,
    )
    if training_sample is not None:
        logging.info(
            "Training reference tile: %s shape=%s res=(%.4f, %.4f) bands=%d",
            os.path.basename(training_sample["path"]),
            training_sample["shape"],
            training_sample["resolution"][0],
            training_sample["resolution"][1],
            training_sample["bands"],
        )
    return vrt, vrt


def _has_envi_header(img_path: str) -> bool:
    p = Path(img_path)
    if p.suffix.lower() not in {".dat", ".img", ".bsq", ".bil", ".bip"}:
        return True
    hdr = p.with_suffix(".hdr")
    return hdr.exists()


def _validate_input_raster(img_path: str) -> None:
    p = Path(img_path)
    if not p.exists():
        raise FileNotFoundError(f"Image path {img_path} does not exist.")

    suffix = p.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return

    if suffix in {".dat", ".img", ".bsq", ".bil", ".bip"}:
        if not _has_envi_header(img_path):
            raise FileNotFoundError(
                f"ENVI input {img_path} is missing its header {p.with_suffix('.hdr')}. "
                "Place the .hdr next to the .dat/.img."
            )
        return

    raise ValueError(
        f"Unsupported input raster extension: {suffix}. Supported: .tif/.tiff and ENVI .dat/.img (+ .hdr)."
    )


def _load_checkpoint_flexible(model: torch.nn.Module, checkpoint_path: str, device) -> None:
    state = torch.load(checkpoint_path, map_location=device)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} did not contain a state_dict-like dict.")

    # Auto-enable transformer for inference if weights are present but config didn't enable it.
    has_transformer_keys = any("spectral_transformer" in k for k in state.keys())
    if has_transformer_keys and not getattr(config_param, "USE_SPECTRAL_TRANSFORMER", False):
        logging.warning(
            "Checkpoint contains spectral_transformer weights; enabling USE_SPECTRAL_TRANSFORMER=1 for inference."
        )
        os.environ["USE_SPECTRAL_TRANSFORMER"] = "1"
        # config_param is already imported; flip attribute so already-imported modules see it.
        try:
            config_param.USE_SPECTRAL_TRANSFORMER = True
        except Exception:
            pass

    incompatible = model.load_state_dict(state, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []) or [])
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if missing or unexpected:
        logging.warning(
            "Loaded checkpoint with strict=False. Missing keys: %d; unexpected keys: %d",
            len(missing),
            len(unexpected),
        )
        if unexpected:
            logging.warning("Unexpected keys (first 20): %s", unexpected[:20])
        if missing:
            logging.warning("Missing keys (first 20): %s", missing[:20])

def extract_large_area_tiles(img_path, tile_size=256, tile_overlap=None):
    """Extract fixed-size tiles and keep the valid crop size for stitching."""
    img_path = _resolve_inference_input_path(img_path)
    _validate_input_raster(img_path)
    
    tiles = []
    profiles = []
    offsets = []
    valid_shapes = []
    full_profile = None
    full_image_shape = None

    img_path = _resolve_envi_header_to_data_path(img_path)
    with rasterio.open(img_path) as base_src:
        src, aligned_src = _open_aligned_inference_source(base_src)
        try:
            width = src.width
            height = src.height
            full_image_shape = (height, width)
            full_profile = src.profile.copy()
            full_profile.update({
                'height': height,
                'width': width,
                'transform': src.transform,
            })
            band_indexes = _get_model_band_indexes(src)
            if width is None or height is None:
                raise ValueError("Failed to read image dimensions. Please check the input image file.")
            logging.info(
                "Inference band selection - using %d of %d source bands",
                len(band_indexes),
                src.count,
            )

            if tile_overlap is None:
                tile_overlap = _resolve_inference_tile_overlap(tile_size)
            tile_overlap = int(tile_overlap)
            tile_stride = tile_size if tile_overlap <= 0 else (tile_size - 2 * tile_overlap)
            if tile_stride <= 0:
                raise ValueError(
                    f"Invalid tile stride computed from tile_size={tile_size} and tile_overlap={tile_overlap}"
                )
            logging.info(
                "Inference tiling - tile_size=%d overlap=%d stride=%d",
                tile_size,
                tile_overlap,
                tile_stride,
            )

            for j in range(0, height, tile_stride):
                for i in range(0, width, tile_stride):
                    valid_width = min(tile_size, src.width - i)
                    valid_height = min(tile_size, src.height - j)
                    window = Window(i, j, valid_width, valid_height)
                    transform = src.window_transform(window)
                    profile = src.profile.copy()
                    profile.update({
                        'width': tile_size,
                        'height': tile_size,
                        'transform': transform
                    })

                    tile = src.read(indexes=band_indexes, window=window)
                    if tile is None:
                        logging.warning(f"Failed to read tile at position ({i}, {j}). Skipping this tile.")
                        continue

                    tile = maybe_scale_float_reflectance_image(tile)
                    tile = _coerce_inference_storage_dtype(tile)

                    if tile.shape[1] != tile_size or tile.shape[2] != tile_size:
                        padded = np.zeros((tile.shape[0], tile_size, tile_size), dtype=tile.dtype)
                        padded[:, :tile.shape[1], :tile.shape[2]] = tile
                        tile = padded

                    if not tiles:
                        logging.info(
                            "Inference tile storage dtype after preprocessing: %s",
                            tile.dtype,
                        )

                    tiles.append(tile)
                    profiles.append(profile)
                    offsets.append((i, j))
                    valid_shapes.append((valid_height, valid_width))
        finally:
            if aligned_src is not None:
                aligned_src.close()
    
    if not tiles:
        raise ValueError("No tiles were extracted. Please check the input image and parameters.")
    
    return tiles, profiles, offsets, valid_shapes, full_image_shape, full_profile

def run_inference_on_tiles(model, tiles, profiles, offsets, valid_shapes, save_dir, device='cpu', backend='pytorch'):
    if not tiles or not profiles or not offsets or not valid_shapes:
        raise ValueError("Invalid input for tiles, profiles, or offsets. Ensure these are correctly initialized.")

    backend = str(backend).strip().lower()
    if backend not in {"pytorch", "onnx"}:
        raise ValueError(f"Unsupported inference backend: {backend}")
    
    os.makedirs(save_dir, exist_ok=True)
    predictions = []

    onnx_input_name = None
    onnx_output_names = None
    if backend == 'onnx':
        onnx_input_name = model.get_inputs()[0].name
        onnx_output_names = [model.get_outputs()[0].name]
        logging.info("Running tiled inference with ONNX Runtime providers=%s", model.get_providers())
    
    for i, (tile, profile, (x_offset, y_offset), (valid_height, valid_width)) in enumerate(
        zip(tiles, profiles, offsets, valid_shapes)
    ):
        if tile is None or profile is None:
            logging.warning(f"Skipping tile {i} due to missing data.")
            continue
        
        tile_batch = np.expand_dims(tile.astype(np.float32, copy=False), axis=0)
        if backend == 'onnx':
            output = model.run(onnx_output_names, {onnx_input_name: tile_batch})[0]
        else:
            tile_tensor = torch.from_numpy(tile_batch).contiguous().to(device)
            with torch.no_grad():
                output = model(tile_tensor).detach().cpu().numpy()

        preds = np.argmax(output, axis=1)[0].astype(np.int8, copy=False)
        preds = np.clip(preds, 0, 2).astype(np.int8, copy=False)
        logging.info(
            "Tile %d shapes - input=%s output=%s preds=%s",
            i,
            tuple(tile_batch.shape),
            tuple(output.shape),
            tuple(preds.shape),
        )
        logging.info(
            "Tile %d valid region - height=%d width=%d unique=%s",
            i,
            valid_height,
            valid_width,
            np.unique(preds[:valid_height, :valid_width]).tolist(),
        )
        
        # Save the tile prediction as a GeoTIFF
        output_path = os.path.join(save_dir, f"tile_{i}_prediction.tif")
        save_geotiff(preds, profile, output_path)
        logging.info(f"Saved inference output for tile {i} to {output_path}")

        predictions.append((preds, profile, x_offset, y_offset, valid_height, valid_width))

    return predictions

def save_geotiff(image_array, profile, output_path):
    """ Save a single-band image array as a GeoTIFF with class labels. """
    if image_array is None or profile is None:
        raise ValueError("Invalid input for image_array or profile. Ensure these are correctly initialized.")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Build a write profile safe for GeoTIFF output.
    # Input profiles coming from ENVI may include creation options that GeoTIFF doesn't accept.
    write_profile = dict(profile)
    write_profile.update(dtype=rasterio.uint8, count=1, driver="GTiff")  # class labels 0/1/2

    # Ensure we create a paletted GeoTIFF up-front so GDAL doesn't need to mutate
    # PhotometricInterpretation after writing.
    write_profile.pop("photometric", None)
    write_profile["photometric"] = "palette"

    # Drop ENVI-only / invalid GTiff creation options if present.
    for k in [
        "INTERLEAVE",
        "interleave",
        "BLOCKYSIZE",
        "BLOCKXSIZE",
        "blockysize",
        "blockxsize",
    ]:
        write_profile.pop(k, None)

    # Drop nodata for categorical class rasters.
    nodata = write_profile.get("nodata", None)
    if nodata is not None:
        write_profile.pop("nodata", None)

    with rasterio.open(output_path, 'w', **write_profile) as dst:
        # Set palette before writing pixel data to avoid GDAL refusing to
        # modify PhotometricInterpretation mid-write.
        dst.write_colormap(1, _PREDICTION_COLORMAP)
        dst.write(image_array.astype(np.uint8, copy=False), 1)  # band 1
        dst.set_band_description(1, "FVC class prediction")
        class_name_by_index = {
            int(index): str(name)
            for name, index in getattr(config_param, 'class_labels', {}).items()
        }
        if class_name_by_index:
            dst.update_tags(**{f"CLASS_{index}": name for index, name in sorted(class_name_by_index.items())})
            dst.update_tags(1, **{f"CLASS_{index}": name for index, name in sorted(class_name_by_index.items())})

    logging.info(f"Single-band GeoTIFF saved to {output_path}")
    logging.info(
        "Saved GeoTIFF metadata - width=%s height=%s transform=%s",
        write_profile.get('width'),
        write_profile.get('height'),
        write_profile.get('transform'),
    )

def stitch_tiles(predictions, full_image_shape, tile_size, tile_overlap):
    """Stitch tiles into a full image based on their offsets.

    If tile_overlap > 0, we discard a halo around each tile when stitching.
    This reduces visible seams from model border effects.
    """
    if predictions is None or full_image_shape is None:
        raise ValueError("Invalid input for predictions or full_image_shape. Ensure these are correctly initialized.")
    
    full_image = np.zeros(full_image_shape, dtype=np.int8)
    
    tile_size = int(tile_size)
    tile_overlap = int(tile_overlap) if tile_overlap is not None else 0

    for pred, profile, x_offset, y_offset, valid_height, valid_width in predictions:
        if pred is None:
            logging.warning(f"Skipping prediction at offset ({x_offset}, {y_offset}) due to missing data.")
            continue

        # Use only the non-padded region when reconstructing the original raster.
        h, w = int(valid_height), int(valid_width)

        # Optional halo-crop to reduce tile boundary artifacts.
        if tile_overlap > 0:
            is_left_edge = int(x_offset) == 0
            is_top_edge = int(y_offset) == 0
            is_right_edge = int(x_offset) + tile_size >= int(full_image_shape[1])
            is_bottom_edge = int(y_offset) + tile_size >= int(full_image_shape[0])

            left = 0 if is_left_edge else min(tile_overlap, w)
            top = 0 if is_top_edge else min(tile_overlap, h)
            right = 0 if is_right_edge else min(tile_overlap, max(0, w - left))
            bottom = 0 if is_bottom_edge else min(tile_overlap, max(0, h - top))

            row0 = top
            row1 = h - bottom
            col0 = left
            col1 = w - right
        else:
            row0, row1, col0, col1 = 0, h, 0, w

        if row1 <= row0 or col1 <= col0:
            logging.warning(
                "Skipping tile due to empty crop after halo removal: offset=(%s,%s) valid=(%s,%s)",
                x_offset,
                y_offset,
                h,
                w,
            )
            continue

        pred_cropped = pred[row0:row1, col0:col1]
        
        # Calculate the exact start and end positions in the full image
        start_row = int(y_offset) + int(row0)
        start_col = int(x_offset) + int(col0)
        end_row = start_row + int(pred_cropped.shape[0])
        end_col = start_col + int(pred_cropped.shape[1])

        # Ensure that the indices are within bounds
        if end_row <= full_image_shape[0] and end_col <= full_image_shape[1]:
            full_image[start_row:end_row, start_col:end_col] = pred_cropped
        else:
            logging.warning(f"Skipping tile due to out-of-bounds placement: {x_offset},{y_offset}")
    
    return full_image

def run_large_area_inference(model, img_path, save_dir, tile_size=256, device='cpu', backend='pytorch'):
    tile_overlap = _resolve_inference_tile_overlap(tile_size)
    tiles, profiles, offsets, valid_shapes, full_image_shape, full_profile = extract_large_area_tiles(
        img_path,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )
    predictions = run_inference_on_tiles(
        model,
        tiles,
        profiles,
        offsets,
        valid_shapes,
        save_dir,
        device=device,
        backend=backend,
    )

    source_transform = full_profile['transform']
    logging.info(
        "Source raster metadata - width=%s height=%s transform=%s",
        full_image_shape[1],
        full_image_shape[0],
        source_transform,
    )

    if not predictions:
        raise ValueError("No predictions were generated. Please check the inference process.")

    full_image = stitch_tiles(predictions, full_image_shape, tile_size=tile_size, tile_overlap=tile_overlap)

    if full_image is None:
        raise ValueError("Failed to stitch tiles into a full image. Please check the tile stitching process.")

    # Use the aligned source profile for the stitched image.
    full_profile = full_profile.copy()
    logging.info(
        "Stitched raster metadata - width=%s height=%s transform=%s",
        full_profile['width'],
        full_profile['height'],
        full_profile['transform'],
    )
    
    # stitched_output_path = os.path.join(save_dir, 'stitched_low_1024_120ep_raw_33.tif') #low
    # stitched_output_path = os.path.join(save_dir, 'stitched_medium_1024_120ep_raw_22.tif') #medium
    stitched_output_path = os.path.join(save_dir, 'stitched_prediction.tif')
    
    save_geotiff(full_image, full_profile, stitched_output_path)
    logging.info(f"Stitched image saved to {stitched_output_path}")
    
def main():
    try:
        # Define parameters
        # img_path = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/stacked/tiles_multispectral.22.tif' # medium ('22', 26)
        img_path = os.getenv(
            'INFERENCE_IMAGE_PATH',
            '/media/laura/8402326D023263F8/calperumResearch/site2_2_DD0013/predictors/tiles_3072/hyspec/FX10'
        )
        # img_path = '/data/calperumResearch/site2_2_DD0013/imagery/inputs/predictors/tiles_3072/hyspec/FX17_951_1600_envi/tiles_hyperspectral_30.dat'

        tile_size = _resolve_inference_tile_size()
        
        # save_dir = 'wombat_predictions_stitch_low_1024_120ep_raw_bestmodel_96'  # Directory to save the predictions low
        # save_dir = 'wombat_predictions_stitch_low_1024_120ep_raw_bestmodel_108'  # Directory to save the predictions low - better
        # save_dir = 'wombat_predictions_stitch_medium_1024_120ep_raw_bestmodel_55'  # Directory to save the predictions medium
        # save_dir = 'wombat_predictions_stitch_medium_1024_120ep_raw_bestmodel_117'  # Directory to save the predictions medium - better
        # save_dir = 'wombat_predictions_stitch_dense_1024_120ep_raw_bestmodel_105'  # Directory to save the predictions dense
        resolved_img_path = _resolve_inference_input_path(img_path)
        tile_name = Path(resolved_img_path).stem
        save_dir = os.getenv(
            'INFERENCE_SAVE_DIR',
            os.path.join(getattr(config_param, 'CHECKPOINT_DIR', '.'), 'inference_outputs', tile_name)
        )
        
        # Resolve the saved model state
        # model_checkpoint_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low/block_2_epoch_96.pth' #low  
        # model_checkpoint_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low/block_3_epoch_108.pth' #low  (96, '108')
        # model_checkpoint_path= '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium/block_2_epoch_55.pth' #medium 
        # model_checkpoint_path= '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium/block_3_epoch_117.pth' #medium ('55', 117)
        # model_checkpoint_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense/block_3_epoch_105.pth' #dense
        
        model_checkpoint_path = _resolve_model_checkpoint_path()
        backend, inference_model, backend_artifact_path = _prepare_inference_backend(
            model_checkpoint_path,
            tile_size,
            config_param.DEVICE,
        )
        logging.info("Inference backend resolved to %s", backend)
        if backend == 'onnx':
            logging.info("ONNX model loaded from %s", backend_artifact_path)
        else:
            logging.info("PyTorch checkpoint loaded from %s", backend_artifact_path)
        logging.info(f"Inference input resolved to {resolved_img_path}")
        logging.info(f"Inference tile size resolved to {tile_size}")
        logging.info(f"Inference outputs will be saved to {save_dir}")

        # Run inference on the large area
        run_large_area_inference(
            inference_model,
            resolved_img_path,
            save_dir,
            tile_size=tile_size,
            device=config_param.DEVICE,
            backend=backend,
        )

    except Exception as e:
        logging.error(f"An error occurred: {e}")
        raise

if __name__ == '__main__':
    main()




# %%
############ 12.c --> improve with subsample indices
import os
import json
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from dataset.data_loaders_fold_blockcross_subsampling import (
    combine_and_process_paths, get_dataset_splits, save_subsampled_data, plot_with_coordinates, extract_coordinates,
    block_cross_validation
)

def legacy_main():
    try:
        # Environment setup for debugging
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

        # Define parameters
        # output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low' #low
        output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium' #medium
        # output_dir = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense' #dense
        os.makedirs(output_dir, exist_ok=True)
        
        # img_path = '/media/laura/Extreme SSD/qgis/calperumResearch/site2_1_DD0011/inputs/predictors/tiles_3072/stacked/tiles_multispectral.33.tif' #low  (30, '33')
        img_path = '/media/laura/Extreme SSD/qgis/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/stacked/tiles_multispectral.22.tif' # medium ('22', 26)
        # img_path = '/media/laura/Extreme SSD/qgis/calperumResearch/site3_1_DD0012/inputs/predictors/tiles_3072/stacked/tiles_multispectral.118.tif'  # dense (30, '118')
     
        tile_size = 26  # Size of the tiles
        
        # save_dir = 'wombat_predictions_stitch_low_1024_120ep_raw_bestmodel_96'  # Directory to save the predictions low
        save_dir = 'wombat_predictions_stitch_low_1024_120ep_raw_bestmodel_55'  # Directory to save the predictions medium
        # save_dir = 'wombat_predictions_stitch_low_1024_120ep_raw_bestmodel_105'  # Directory to save the predictions dense
        
        indices_save_path = os.path.join(output_dir, 'subsampled_indices.json')

        # Check if subsampled indices and data exist
        if os.path.exists(indices_save_path):
            print(f"Loading subsampled indices from {indices_save_path}...")

            with open(indices_save_path, 'r') as f:
                subsampled_indices = json.load(f)

            # Load subsampled images and masks
            images, masks = CalperumDataset.load_subsampled_data(config_param.SUBSAMPLE_IMAGE_DIR, config_param.SUBSAMPLE_MASK_DIR)
            dataset = CalperumDataset(transform=config_param.DATA_TRANSFORM, in_memory_data=(images, masks))
        else:
            raise FileNotFoundError("Subsampled indices file not found. Please ensure subsampling has been completed and the indices are saved.")

        # Create DataLoader for the dataset
        test_loader = DataLoader(dataset, batch_size=config_param.BATCH_SIZE, shuffle=False, num_workers=config_param.NUM_WORKERS)

        # Initialize the model
        model = UNetModule().to(config_param.DEVICE)
        
        # Load the saved model state
        # model_checkpoint_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/low/block_2_epoch_96.pth' #low ('105')
        model_checkpoint_path= '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/medium/block_2_epoch_55.pth' #medium
        # model_checkpoint_path = '/media/laura/Extreme SSD/code/fvc_composition/phase_3_models/unet_model/outputs_ecosystems/dense/block_3_epoch_105.pth' #dense
        
        model.eval()
        print(f"Model loaded from {model_checkpoint_path}")
        
        # Run inference on the large area
        run_large_area_inference(model, img_path, save_dir, tile_size=tile_size, device=config_param.DEVICE)

    except Exception as e:
        print(f"An error occurred: {e}")
        raise

if __name__ == '__main__' and os.getenv('RUN_LEGACY_INFERENCE_EXPERIMENT', '0').strip().lower() in {'1', 'true', 'yes', 'y', 'on'}:
    legacy_main()
