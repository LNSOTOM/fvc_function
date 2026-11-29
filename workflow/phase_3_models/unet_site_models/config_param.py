############## Configuration ##########################
import torch
from torch.optim import Adam, RMSprop
import torchvision.transforms as transforms
import re
import os
import multiprocessing as mp
import random
import numpy as np
from torchvision.transforms import functional as F

# =========================
# Project paths
# =========================
# Data roots are declared in configs/paths.yaml and resolved at import time, so
# this file holds no machine-specific absolute paths. Override without editing:
#
#   FVC_DATA_ROOT=/mnt/other/calperumResearch python main_site_specific_models.py
#
# Check what resolves on this machine with: python utils/fvc_paths.py --check
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from utils.fvc_paths import root as _root, site as _site

# required=False so importing this module for class labels or hyperparameters
# still works when the data drive is not mounted; unresolved roots fall back to
# the first declared candidate and are reported once below.
_SITE1 = str(_site("site1", required=False))
_SITE1_SAMPLING = str(_site("site1_sampling", required=False))
_QGIS_ROOT = str(_root("qgis", required=False))

if mp.current_process().name == "MainProcess":  # not in DataLoader workers
    for _name in ("data", "uas", "qgis"):
        try:
            if not _root(_name, required=False).exists():
                print(
                    f"[config_param] warning: root '{_name}' not found on this machine; "
                    f"paths derived from it will not resolve. "
                    f"Run 'python {_REPO_ROOT}/utils/fvc_paths.py --check' for details."
                )
        except Exception:  # malformed config; surfaced properly by --check
            pass
    del _name

# =========================
# Patch-size / crop-pad control
# =========================
# Dataset preprocessing uses PATCH_SIZE (see dataset/patch_ops.py) to decide whether to
# center-crop/pad images+masks at load time. If you train from already-exported 256×256
# pairs on disk, you can disable runtime crop/pad by default.
#
# Override at runtime if needed, e.g.:
#   PATCH_SIZE=256 python ...
# NOTE:
# Do not force PATCH_SIZE=0 here.
# If your tiles are not all exactly the same pixel size, disabling crop/pad will
# make the DataLoader fail when it tries to stack tensors.
#
# - Default behavior (recommended): leave PATCH_SIZE unset -> dataset defaults to 256.
# - To disable runtime crop/pad (only if all tiles are already uniform):
#     PATCH_SIZE=0 python ...



from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss
from metrics.loss_functions import FocalLoss, WeightedCrossEntropyLoss, calculate_class_weights, save_class_weights_to_file, DiceLoss, CombinedDiceFocalLoss


_IS_MAIN_PROCESS = mp.current_process().name == "MainProcess"


def _config_print(*args, **kwargs):
    if _IS_MAIN_PROCESS:
        print(*args, **kwargs)


def _env_int(name: str):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    return int(raw.strip())


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(
        f"Invalid {name}='{raw}'. Allowed: 1/0, true/false, yes/no, on/off."
    )


MODEL_VARIANT = os.getenv("MODEL_VARIANT", "").strip().upper()
if MODEL_VARIANT not in {"", "M1"}:
    raise ValueError("MODEL_VARIANT must be unset or M1; other presets are not implemented yet.")
if MODEL_VARIANT == "M1":
    for _flag in (
        "USE_SPECTRAL_TRANSFORMER", "USE_SENESCENCE_AWARE_LOSS",
        "USE_STRUCTURE_HEAD", "USE_INSTANCE_HEAD",
    ):
        if _env_bool(_flag):
            raise ValueError(f"MODEL_VARIANT=M1 requires {_flag}=0.")
    if os.getenv("CLASS_WEIGHTS", "").strip() or float(os.getenv("BE_WEIGHT_MULT", "1")) != 1:
        raise ValueError("MODEL_VARIANT=M1 requires unweighted focal loss; unset CLASS_WEIGHTS and BE_WEIGHT_MULT.")
    if os.getenv("PRETRAINED_WEIGHTS_PATH", "").strip():
        raise ValueError("MODEL_VARIANT=M1 trains from scratch; unset PRETRAINED_WEIGHTS_PATH.")


def _parse_class_labels(default_labels):
    """Return class-name -> integer-label mapping from env or defaults.

    Supported env formats:
    FVC_EXTRA_CLASS_LABELS="SI,WI"  # keeps BE=0, NPV=1, PV=2, appends SI/shadow=3, WI/water=4
      FVC_CLASS_LABELS="BE=0,NPV=1,PV=2,SI=3,WI=4"  # full explicit schema

    The training loader does not remap masks; mask pixel values must already match
    these integer labels. Keep labels contiguous from 0 so CrossEntropy targets and
    metric class indices stay aligned.
    """
    raw = os.getenv("FVC_CLASS_LABELS", os.getenv("CLASS_LABELS", "")).strip()
    extra_raw = os.getenv("FVC_EXTRA_CLASS_LABELS", os.getenv("EXTRA_CLASS_LABELS", "")).strip()

    if raw:
        parsed = {}
        _add_class_label_tokens(parsed, raw, "FVC_CLASS_LABELS", 0)
    else:
        parsed = dict(default_labels)

    if extra_raw:
        next_index = max(parsed.values()) + 1 if parsed else 0
        _add_class_label_tokens(parsed, extra_raw, "FVC_EXTRA_CLASS_LABELS", next_index)

    if not parsed:
        raise ValueError("No class labels were configured")

    sorted_values = sorted(parsed.values())
    expected_values = list(range(sorted_values[-1] + 1))
    if sorted_values != expected_values:
        raise ValueError(
            "Class label indices must be contiguous and start at 0 because masks are not remapped. "
            f"Got {sorted_values}; expected {expected_values}."
        )

    return parsed


def _add_class_label_tokens(parsed, raw, env_name, start_index):
    next_index = start_index
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue

        if "=" in token:
            name, value = token.split("=", 1)
        elif ":" in token:
            name, value = token.split(":", 1)
        else:
            name, value = token, str(next_index)

        name = name.strip()
        if not name:
            raise ValueError(f"Invalid {env_name} entry '{item}': empty class name")
        try:
            index = int(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid {env_name} entry '{item}': class index must be an integer"
            ) from exc
        if index < 0:
            raise ValueError(f"Invalid {env_name} entry '{item}': class index must be >= 0")
        if name in parsed:
            raise ValueError(f"Duplicate class name in {env_name}: '{name}'")
        if index in parsed.values():
            raise ValueError(f"Duplicate class index in {env_name}: {index}")

        parsed[name] = index
        next_index = max(next_index, index + 1)


def _class_names_from_labels(labels):
    names_by_index = {idx: name for name, idx in labels.items()}
    return [names_by_index[i] for i in range(max(names_by_index) + 1)]


def _num_channels_for_class_labels(labels):
    return max(labels.values()) + 1 if labels else 0


def _default_detected_channels_for_profile(sensor_profile: str) -> int:
    profile = (sensor_profile or "").strip().lower()
    if profile in {"mica05", "mica01_stack", "mica01_stack_aug"}:
        return 5
    if profile.startswith("mica") or profile == "multispec":
        return 10
    if profile.startswith("fx17_trim"):
        return 90
    if profile.startswith("fx17"):
        return 94
    if profile.startswith("fx10_215"):
        return 206
    if profile.startswith("fx10_fx17_215_trim"):
        return 296
    if profile.startswith("fx10_fx17_trim"):
        return 286
    if profile.startswith("fx10_fx17"):
        return 290
    if profile.startswith("fx10"):
        return 224
    return 10

# =========================
# Utility functions (no dataset imports at top-level)
# =========================

def get_num_classes_from_mask(mask_path):
    """Get the unique classes in the mask, excluding NaN values (represented as -1)."""
    # Import inside the function to avoid circular import
    from dataset.calperum_dataset import CalperumDataset
    
    # Load the mask and profile, but ignore the profile
    mask, _ = CalperumDataset.load_mask(mask_path)
    if mask is None:
        return torch.empty(0, dtype=torch.long)
    
    # Convert the mask to a tensor
    mask_tensor = torch.tensor(mask)

    # Exclude NaN values (-1) and get unique values
    unique_classes = torch.unique(mask_tensor[mask_tensor != -1])

    # Return the unique classes
    return unique_classes

# def compute_all_unique_classes(mask_folders, class_labels):
#     """Collect all unique (valid) class indices from a list of mask folders."""
#     all_unique_classes = set()
#     for folder in mask_folders:
#         for f in os.listdir(folder):
#             if f.endswith('.tif'):
#                 mask_path = os.path.join(folder, f)
#                 unique_classes = get_num_classes_from_mask(mask_path)
#                 all_unique_classes.update(unique_classes.tolist())
#     # Only keep valid class labels
#     return {int(cls) for cls in all_unique_classes if int(cls) in class_labels.values()}


# ======================
# Define the class labels
# ======================
_DEFAULT_CLASS_LABELS = {'BE': 0, 'NPV': 1, 'PV': 2}  # low/default: fx10/fx17/mica/multispec
# Examples for other datasets:
#   FVC_EXTRA_CLASS_LABELS="SI"                         # medium -> BE=0, NPV=1, PV=2, SI/shadow=3
#   FVC_EXTRA_CLASS_LABELS="SI,WI"                      # dense  -> BE=0, NPV=1, PV=2, SI/shadow=3, WI/water=4
#   FVC_EXTRA_CLASS_LABELS="SI,WI,RK,SW"                # 7 classes -> RK/rock=5, SW/snow=6
#   FVC_CLASS_LABELS="BE=0,NPV=1,PV=2,SI=3,WI=4"        # full explicit schema
class_labels = _parse_class_labels(_DEFAULT_CLASS_LABELS)
CLASS_NAMES = _class_names_from_labels(class_labels)
CLASS_INDEX_TO_NAME = {idx: name for name, idx in class_labels.items()}



# ======================
# Data directories
# ======================
# Runtime sensor profile:
# - fx10: use FX10 folders
# - fx17: use FX17 folders
_SENSOR_PROFILE_ALIASES = {
    # Convenience alias: treat 'multispec' as the multispectral experiment profile.
    "multispec": "mica",
    # Separate profile: base MICA inputs/checkpoints for spectral experiments without augmentation by default
    "mica_spectral": "mica_spectral",
    # Separate profile: base MICA spectral experiment with class weights, no augmentation by default
    "mica_spectral_weights": "mica_spectral_weights",
    # Separate profile: base MICA inputs/checkpoints for transformer experiments without augmentation by default
    "mica_spec_transformer": "mica_spec_transformer",
    # Separate profile: base MICA transformer experiment with class weights, no augmentation by default
    "mica_spec_transformer_weights": "mica_spec_transformer_weights",
    # Convenience alias: run MICA_aug with a separate output folder (e.g. spectral experiments)
    "mica_aug_spectral": "mica_aug_spectral",
    # Convenience alias: run MICA_aug with a separate output folder for spectral experiments with class weights
    "mica_aug_spectral_weights": "mica_aug_spectral_weights",
    # Convenience alias: run FX10 with a separate output folder (e.g. spectral experiments)
    "fx10_spectral": "fx10_spectral",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate output folder for spectral experiments
    "fx10_fx17_spectral": "fx10_fx17_spectral",
    # Separate profile: reuse FX10_FX17 aug but write checkpoints to a dedicated folder
    "fx10_fx17_aug": "fx10_fx17_aug",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate output folder while reusing FX10_FX17 augmentation assets
    "fx10_fx17_aug_spectral": "fx10_fx17_aug_spectral",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate weighted spectral output folder while reusing FX10_FX17 augmentation assets
    "fx10_fx17_aug_spectral_weights": "fx10_fx17_aug_spectral_weights",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate output folder for spectral experiments with class weights
    "fx10_fx17_spectral_weights": "fx10_fx17_spectral_weights",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate output folder for transformer experiments
    "fx10_fx17_spec_transformer": "fx10_fx17_spec_transformer",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate transformer output folder while reusing FX10_FX17 augmentation assets
    "fx10_fx17_aug_spec_transformer": "fx10_fx17_aug_spec_transformer",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate output folder for transformer experiments with class weights
    "fx10_fx17_spec_transformer_weights": "fx10_fx17_spec_transformer_weights",
    # Convenience alias: run stacked FX10+FX17 inputs with a separate weighted transformer output folder while reusing FX10_FX17 augmentation assets
    "fx10_fx17_aug_spec_transformer_weights": "fx10_fx17_aug_spec_transformer_weights",
    # Separate profile: base FX10 spectral experiment with class weights, no augmentation by default
    "fx10_spectral_weights": "fx10_spectral_weights",
    # Separate profile: base FX10 inputs/checkpoints for transformer experiments without augmentation by default
    "fx10_spec_transformer": "fx10_spec_transformer",
    # Separate profile: base FX10 transformer experiment with class weights, no augmentation by default
    "fx10_spec_transformer_weights": "fx10_spec_transformer_weights",
    # Separate profile: reuse FX10 aug but write checkpoints to a dedicated folder
    "fx10_aug_spectral": "fx10_aug_spectral",
    # Separate profile: reuse FX10 aug but write checkpoints to a dedicated folder for class-weight experiments
    "fx10_aug_spectral_weights": "fx10_aug_spectral_weights",
    # Separate profile: reuse FX17 aug but write checkpoints to a dedicated folder
    "fx17_spectral": "fx17_spectral",
    "fx17_spectral_weights": "fx17_spectral_weights",
    "fx17_spec_transformer": "fx17_spec_transformer",
    "fx17_spec_transformer_weights": "fx17_spec_transformer_weights",
    "fx17_aug_spectral": "fx17_aug_spectral",
    "fx17_aug_spectral_weights": "fx17_aug_spectral_weights",

    # Transformer experiments (separate output folders)
    "mica_aug_spec_transformer": "mica_aug_spec_transformer",
    "mica_aug_spec_transformer_weights": "mica_aug_spec_transformer_weights",
    "fx10_aug_spec_transformer": "fx10_aug_spec_transformer",
    "fx10_aug_spec_transformer_weights": "fx10_aug_spec_transformer_weights",
    "fx17_aug_spec_transformer": "fx17_aug_spec_transformer",
    "fx17_aug_spec_transformer_weights": "fx17_aug_spec_transformer_weights",

    # Backwards compatibility: older profile name for FX10 (420–950nm) should
    # use the current FX10 stacked folder.
    "fx10_420_950": "fx10",
}

_HYSPEC_SCALE_SUFFIXES = ("s152", "s224", "s304")
_HYSPEC_PROFILE_BASES = ("fx10", "fx10_215", "fx17", "fx17_trim", "fx10_fx17", "fx10_fx17_trim", "fx10_fx17_215_trim")
_HYSPEC_PROFILE_VARIANTS = (
    "",
    "_spectral",
    "_spectral_weights",
    "_spec_transformer",
    "_spec_transformer_weights",
    "_aug",
    "_aug_spectral",
    "_aug_spectral_weights",
    "_aug_spec_transformer",
    "_aug_spec_transformer_weights",
)
_HYSPEC_DEFAULT_152_PROFILES = {
    f"{base}{variant}"
    for base in _HYSPEC_PROFILE_BASES
    for variant in _HYSPEC_PROFILE_VARIANTS
}
_MICA_S304_CROP608_PROFILES = {
    "mica",
    "mica_spectral",
    "mica_spectral_weights",
    "mica_spec_transformer",
    "mica_spec_transformer_weights",
    "mica_aug",
    "mica_aug_spectral",
    "mica_aug_spectral_weights",
    "mica_aug_spec_transformer",
    "mica_aug_spec_transformer_weights",
}
_HYSPEC_SCALE_SENSOR_PROFILES = {
    f"{base}{variant}_{scale}"
    for base in _HYSPEC_PROFILE_BASES
    for variant in _HYSPEC_PROFILE_VARIANTS
    for scale in _HYSPEC_SCALE_SUFFIXES
}
_ALLOWED_SENSOR_PROFILES = {
    "fx10",
    "fx10_fx17",
    "fx10_fx17_spectral",
    "fx10_fx17_aug",
    "fx10_fx17_aug_spectral",
    "fx10_fx17_aug_spectral_weights",
    "fx10_fx17_spectral_weights",
    "fx10_fx17_spec_transformer",
    "fx10_fx17_aug_spec_transformer",
    "fx10_fx17_spec_transformer_weights",
    "fx10_fx17_aug_spec_transformer_weights",
    # "fx10_420_950",
    "fx10_aug",
    "mica_spectral",
    "mica_spectral_weights",
    "mica_spec_transformer",
    "mica_spec_transformer_weights",
    "fx10_spectral",
    "fx10_spectral_weights",
    "fx10_spec_transformer",
    "fx10_spec_transformer_weights",
    "fx10_aug_spectral",
    "fx10_aug_spectral_weights",
    "fx10_aug_spec_transformer_weights",
    "fx17",
    "fx17_spectral",
    "fx17_spectral_weights",
    "fx17_spec_transformer",
    "fx17_spec_transformer_weights",
    "fx17_aug",
    "fx17_aug_spectral",
    "mica",
    "mica01",
    "mica01_stack",
    "mica01_stack_aug",
    "mica05",
    "mica_aug",
    "mica_aug_spectral",
    "mica_aug_spectral_weights",
    "mica_aug_spec_transformer_weights",
    *_HYSPEC_SCALE_SENSOR_PROFILES,
    *set(_SENSOR_PROFILE_ALIASES.keys()),
}
_RAW_SENSOR_PROFILE = os.getenv("SENSOR_PROFILE", "fx10").strip().lower()
if _RAW_SENSOR_PROFILE not in _ALLOWED_SENSOR_PROFILES:
    raise ValueError(
        f"Invalid SENSOR_PROFILE='{_RAW_SENSOR_PROFILE}'. "
        f"Allowed values: {sorted(_ALLOWED_SENSOR_PROFILES)}"
    )
SENSOR_PROFILE = _SENSOR_PROFILE_ALIASES.get(_RAW_SENSOR_PROFILE, _RAW_SENSOR_PROFILE)

_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR = f'{_SITE1}/outputs_ecosystems/medium'
_INPUTS_DATA_MEDIUM_DIR = f'{_SITE1}/inputs/data/medium'

_MICA_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152'
_MICA_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152'
_FX10_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_10_205_envi_152_crop304_ov76'
_FX10_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_152_crop304_ov76'
_FX10_215_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_10_215_envi_152_crop304_ov76'
_FX10_215_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_152_crop304_ov76'
_FX17_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX17_3_96_envi_152_crop304_ov76'
_FX17_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_152_crop304_ov76'
_FX17_TRIM_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX17_7_96_envi_152_crop304_ov76'
_FX17_TRIM_GRID4X4_MASK = _FX17_GRID4X4_MASK
_FX10_FX17_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_subset_envi_152_crop304_ov76'
_FX10_FX17_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_152_crop304_ov76'
_FX10_FX17_TRIM_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_trim_envi_152_crop304_ov76'
_FX10_FX17_TRIM_GRID4X4_MASK = _FX10_FX17_GRID4X4_MASK
_FX10_FX17_215_TRIM_GRID4X4_IMAGE = f'{_SITE1}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76'
_FX10_FX17_215_TRIM_GRID4X4_MASK = f'{_SITE1}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76'
_FX10_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_205_envi_224_crop304'
_FX10_S224_MASK = f'{_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_224_crop304'
_FX10_215_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_10_215_envi_224_crop304'
_FX10_215_S224_MASK = f'{_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_224_crop304'
_FX17_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_3_96_envi_224_crop304'
_FX17_S224_MASK = f'{_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_224_crop304'
_FX17_TRIM_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX17_7_96_envi_224_crop304'
_FX17_TRIM_S224_MASK = _FX17_S224_MASK
_FX10_FX17_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304'
_FX10_FX17_S224_MASK = f'{_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304'
_FX10_FX17_TRIM_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_trim_envi_224_crop304'
_FX10_FX17_TRIM_S224_MASK = _FX10_FX17_S224_MASK
_FX10_FX17_215_TRIM_S224_IMAGE = f'{_SITE1}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_215_trim_envi_224_crop304'
_FX10_FX17_215_TRIM_S224_MASK = f'{_SITE1}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_224_crop304'
_FX10_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px'
_FX10_S304_MASK = f'{_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px'
_FX10_215_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_304px'
_FX10_215_S304_MASK = f'{_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_304px'
_FX17_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_304px'
_FX17_S304_MASK = f'{_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px'
_FX17_TRIM_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px'
_FX17_TRIM_S304_MASK = _FX17_S304_MASK
_FX10_FX17_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px'
_FX10_FX17_S304_MASK = f'{_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px'
_FX10_FX17_TRIM_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px'
_FX10_FX17_TRIM_S304_MASK = _FX10_FX17_S304_MASK
_FX10_FX17_215_TRIM_S304_IMAGE = f'{_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px'
_FX10_FX17_215_TRIM_S304_MASK = f'{_SITE1}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px'

_SENSOR_CONFIG = {
    # MICA (10-band raw) ENVI experiment profile - 1 cm resolution
    "mica01": {
        "image_folder": f'{_SITE1}/inputs/predictors/tiles_3072/multispec/res_01/raw/tiles_multispectral_int16_envi',
        "mask_folder": f'{_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/annotation_raster_1cm_multispec_clean',
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA01_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA01_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01/combined_indices.json',
        },
    # MICA (5-band stacked) ENVI experiment profile - 1 cm resolution
    "mica01_stack": {
        "image_folder": f'{_SITE1}/inputs/predictors/tiles_3072/multispec/res_01/stacked/tiles_multispectral_int16_envi',
        "mask_folder": f'{_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/annotation_raster_1cm_multispec_clean',
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA01_STACK_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA01_STACK_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK/combined_indices.json',
        },
    # MICA (5-band stacked) ENVI experiment profile - 1 cm resolution with augmentation enabled by default
    # Uses the same source tiles as mica01_stack but writes outputs and augmentations to a separate folder.
    "mica01_stack_aug": {
        "image_folder": f'{_SITE1}/inputs/predictors/tiles_3072/multispec/res_01/stacked/tiles_multispectral_int16_envi',
        "mask_folder": f'{_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/annotation_raster_1cm_multispec_clean',
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA01_STACK_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA01_STACK_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK_aug',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK_aug/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK_aug/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK_aug/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA01_STACK_aug/combined_indices.json',
        },
    # MICA (5-band) stacked experiment profile - 5cm res
    "mica05": {
        "image_folder": f'{_SITE1}/inputs/predictors/tiles_3072/multispec/res_05/stacked/tiles_multispectral_int16_envi',
        "mask_folder": f'{_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/downsample_5cm_mode_multispec',
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA05_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA05_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA05',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA05/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA05/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA05/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA05/combined_indices.json',
    },
    # Multispectral (10-band) experiment profile - 5cm res
    "mica": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_s304_crop608/combined_indices.json',
    },
    # Multispectral (10-band) experiment profile
    # Same MICA inputs, but separate outputs/checkpoints for spectral experiments without augmentation by default.
    "mica_spectral": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_s304_crop608/combined_indices.json',
    },
    # Same MICA inputs, but separate outputs/checkpoints for spectral experiments with class weights and no augmentation by default.
    "mica_spectral_weights": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_weights_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_weights_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_weights_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_weights_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spectral_weights_s304_crop608/combined_indices.json',
    },
    # Same MICA inputs, but separate outputs/checkpoints for transformer experiments without augmentation by default.
    "mica_spec_transformer": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_s304_crop608/combined_indices.json',
    },
    # Same MICA inputs, but separate outputs/checkpoints for transformer experiments with class weights and no augmentation by default.
    "mica_spec_transformer_weights": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_weights_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_weights_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_weights_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_weights_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_spec_transformer_weights_s304_crop608/combined_indices.json',
    },
    # Multispectral (10-band) MICA with augmentation enabled by default
    # (keeps the same input tiles, but writes outputs/augmentations to a separate folder)
    "mica_aug": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        # Keep a separate subsample cache to avoid sharing/overwriting mica runs.
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/combined_indices.json',
    },
    # Same inputs as mica_aug, but separate outputs folder (useful for spectral experiments)
    "mica_aug_spectral": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_spectral_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/combined_indices.json',
    },

    # Same inputs/aug as mica_aug, but separate outputs folder for spectral experiments with class weights
    "mica_aug_spectral_weights": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_spectral_weights_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/combined_indices.json',
    },

    # Same inputs/aug as mica_aug, but separate outputs folder for transformer experiment
    "mica_aug_spec_transformer": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_spec_transformer_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/combined_indices.json',
    },

    # Same inputs/aug as mica_aug_spec_transformer, but separate outputs folder for transformer experiments with class weights
    "mica_aug_spec_transformer_weights": {
        "image_folder": _MICA_GRID4X4_IMAGE,
        "mask_folder": _MICA_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_MICA_s304_crop608_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_MICA_s304_crop608_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_spec_transformer_weights_s304_crop608',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/MICA_aug_s304_crop608/combined_indices.json',
    },
    "fx10": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_s152/combined_indices.json',
    },
    # Same FX10 inputs, but separate outputs/checkpoints for augmentation-enabled runs.
    "fx10_aug": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/combined_indices.json',
    },
    # Same FX10 inputs, but separate outputs/checkpoints for spectral experiments without augmentation by default.
    "fx10_spectral": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_s152/combined_indices.json',
    },
    # Same FX10 inputs, but separate outputs/checkpoints for spectral experiments with class weights and no augmentation by default.
    "fx10_spectral_weights": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spectral_weights_s152/combined_indices.json',
    },
    # Same FX10 inputs, but separate outputs/checkpoints for transformer experiments without augmentation by default.
    "fx10_spec_transformer": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_s152/combined_indices.json',
    },
    # Same FX10 inputs, but separate outputs/checkpoints for transformer experiments with class weights and no augmentation by default.
    "fx10_spec_transformer_weights": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_spec_transformer_weights_s152/combined_indices.json',
    },
    # Backwards/typo compatibility: keep old key name pointing to the same config
    "fx10_aug_spectral": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/combined_indices.json',
    },

    # Same inputs/aug as fx10_aug_spectral, but separate outputs folder for class-weight experiments.
    "fx10_aug_spectral_weights": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/combined_indices.json',
    },

    # Same inputs as fx10_aug_spectral (reuse existing FX10_aug augmentations), but separate outputs folder for transformer experiment
    "fx10_aug_spec_transformer": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/combined_indices.json',
    },

    # Same inputs/aug as fx10_aug_spec_transformer, but separate outputs folder for class-weight experiments.
    "fx10_aug_spec_transformer_weights": {
        "image_folder": _FX10_GRID4X4_IMAGE,
        "mask_folder": _FX10_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_aug_s152/combined_indices.json',
    },
    "fx17": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_s152',
        # Augmentations are stored under FX17_s152/aug/block*/predictor_10b and FX17_s152/aug/block*/mask_fvc
        # (shared pool; reused by spectral/transformer experiment output folders)
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_s152/combined_indices.json',
    },

    # Same FX17 inputs, but separate outputs/checkpoints for spectral experiments without augmentation by default.
    "fx17_spectral": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_s152/combined_indices.json',
    },

    # Same FX17 inputs, but separate outputs/checkpoints for spectral experiments with class weights and no augmentation by default.
    "fx17_spectral_weights": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spectral_weights_s152/combined_indices.json',
    },

    # Same FX17 inputs, but separate outputs/checkpoints for transformer experiments without augmentation by default.
    "fx17_spec_transformer": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_s152/combined_indices.json',
    },

    # Same FX17 inputs, but separate outputs/checkpoints for transformer experiments with class weights and no augmentation by default.
    "fx17_spec_transformer_weights": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_spec_transformer_weights_s152/combined_indices.json',
    },

    # Same FX17 inputs, but separate outputs/checkpoints for augmentation-enabled runs.
    # (Keeps fx17 runs reproducible and avoids overwriting base FX17 outputs.)
    "fx17_aug": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/combined_indices.json',
    },

    # Same inputs as fx17, reuse existing FX17 augmentations, but write checkpoints to a dedicated folder
    "fx17_aug_spectral": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/combined_indices.json',
    },

    # Same inputs/aug as fx17_aug_spectral, but separate outputs folder for class-weight experiments.
    "fx17_aug_spectral_weights": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/combined_indices.json',
    },

    # Same inputs/aug as fx17, but separate outputs folder for transformer experiment
    "fx17_aug_spec_transformer": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/combined_indices.json',
    },

    # Same inputs/aug as fx17_aug_spec_transformer, but separate outputs folder for
    # class-weight experiments (keeps runs comparable while isolating checkpoints).
    "fx17_aug_spec_transformer_weights": {
        "image_folder": _FX17_GRID4X4_IMAGE,
        "mask_folder": _FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX17_aug_s152/combined_indices.json',
    },
    "fx10_fx17": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_aug": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_spectral": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_s152/combined_indices.json',
    },
    "fx10_fx17_aug_spectral": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_spectral_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_aug_spectral_weights": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_spectral_weights": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spectral_weights_s152/combined_indices.json',
    },
    "fx10_fx17_spec_transformer": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_s152/combined_indices.json',
    },
    "fx10_fx17_aug_spec_transformer": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_spec_transformer_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_aug_spec_transformer_weights": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_aug_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_s152/combined_indices.json',
    },
    "fx10_fx17_spec_transformer_weights": {
        "image_folder": _FX10_FX17_GRID4X4_IMAGE,
        "mask_folder": _FX10_FX17_GRID4X4_MASK,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_FX10_FX17_s152_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_FX10_FX17_s152_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_weights_s152',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_weights_s152/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_weights_s152/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_weights_s152/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/FX10_FX17_spec_transformer_weights_s152/combined_indices.json',
    },
   
}


def _make_hyspec_config(
    image_folder: str,
    mask_folder: str,
    subsample_prefix: str,
    output_name: str,
    aug_source_name: str | None = None,
) -> dict:
    aug_name = aug_source_name or output_name
    return {
        "image_folder": image_folder,
        "mask_folder": mask_folder,
        "subsample_image_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/predictors_{subsample_prefix}_subsample',
        "subsample_mask_dir": f'{_INPUTS_DATA_MEDIUM_DIR}/mask_fvcnoshadow_{subsample_prefix}_subsample',
        "checkpoint_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/{output_name}',
        "aug_image_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/{aug_name}/aug',
        "aug_mask_dir": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/{aug_name}/aug',
        "indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/{aug_name if aug_source_name else output_name}/subsampled_indices.json',
        "combined_indices_json": f'{_OUTPUTS_ECOSYSTEMS_MEDIUM_DIR}/{aug_name if aug_source_name else output_name}/combined_indices.json',
    }


def _register_hyspec_scale_profiles(
    base_profile: str,
    output_prefix: str,
    image_folder: str,
    mask_folder: str,
    scale: str,
) -> None:
    base_output = f"{output_prefix}_{scale}"
    aug_output = f"{output_prefix}_aug_{scale}"
    subsample_prefix = f"{output_prefix}_{scale}"
    profile_outputs = {
        "": (base_output, None),
        "_spectral": (f"{output_prefix}_spectral_{scale}", None),
        "_spectral_weights": (f"{output_prefix}_spectral_weights_{scale}", None),
        "_spec_transformer": (f"{output_prefix}_spec_transformer_{scale}", None),
        "_spec_transformer_weights": (f"{output_prefix}_spec_transformer_weights_{scale}", None),
        "_aug": (aug_output, None),
        "_aug_spectral": (f"{output_prefix}_aug_spectral_{scale}", aug_output),
        "_aug_spectral_weights": (f"{output_prefix}_aug_spectral_weights_{scale}", aug_output),
        "_aug_spec_transformer": (f"{output_prefix}_aug_spec_transformer_{scale}", aug_output),
        "_aug_spec_transformer_weights": (f"{output_prefix}_aug_spec_transformer_weights_{scale}", aug_output),
    }
    for variant, (output_name, aug_source_name) in profile_outputs.items():
        profile_name = f"{base_profile}{variant}_{scale}"
        _SENSOR_CONFIG[profile_name] = _make_hyspec_config(
            image_folder=image_folder,
            mask_folder=mask_folder,
            subsample_prefix=subsample_prefix,
            output_name=output_name,
            aug_source_name=aug_source_name,
        )


_register_hyspec_scale_profiles("fx10", "FX10", _FX10_GRID4X4_IMAGE, _FX10_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx10", "FX10", _FX10_S224_IMAGE, _FX10_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx10", "FX10", _FX10_S304_IMAGE, _FX10_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx10_215", "FX10_215", _FX10_215_GRID4X4_IMAGE, _FX10_215_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx10_215", "FX10_215", _FX10_215_S224_IMAGE, _FX10_215_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx10_215", "FX10_215", _FX10_215_S304_IMAGE, _FX10_215_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx17", "FX17", _FX17_GRID4X4_IMAGE, _FX17_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx17", "FX17", _FX17_S224_IMAGE, _FX17_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx17", "FX17", _FX17_S304_IMAGE, _FX17_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx17_trim", "FX17_trim", _FX17_TRIM_GRID4X4_IMAGE, _FX17_TRIM_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx17_trim", "FX17_trim", _FX17_TRIM_S224_IMAGE, _FX17_TRIM_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx17_trim", "FX17_trim", _FX17_TRIM_S304_IMAGE, _FX17_TRIM_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx10_fx17", "FX10_FX17", _FX10_FX17_GRID4X4_IMAGE, _FX10_FX17_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx10_fx17", "FX10_FX17", _FX10_FX17_S224_IMAGE, _FX10_FX17_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx10_fx17", "FX10_FX17", _FX10_FX17_S304_IMAGE, _FX10_FX17_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx10_fx17_trim", "FX10_FX17_trim", _FX10_FX17_TRIM_GRID4X4_IMAGE, _FX10_FX17_TRIM_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx10_fx17_trim", "FX10_FX17_trim", _FX10_FX17_TRIM_S224_IMAGE, _FX10_FX17_TRIM_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx10_fx17_trim", "FX10_FX17_trim", _FX10_FX17_TRIM_S304_IMAGE, _FX10_FX17_TRIM_S304_MASK, "s304")
_register_hyspec_scale_profiles("fx10_fx17_215_trim", "FX10_FX17_215_trim", _FX10_FX17_215_TRIM_GRID4X4_IMAGE, _FX10_FX17_215_TRIM_GRID4X4_MASK, "s152")
_register_hyspec_scale_profiles("fx10_fx17_215_trim", "FX10_FX17_215_trim", _FX10_FX17_215_TRIM_S224_IMAGE, _FX10_FX17_215_TRIM_S224_MASK, "s224")
_register_hyspec_scale_profiles("fx10_fx17_215_trim", "FX10_FX17_215_trim", _FX10_FX17_215_TRIM_S304_IMAGE, _FX10_FX17_215_TRIM_S304_MASK, "s304")

_selected_sensor = _SENSOR_CONFIG[SENSOR_PROFILE]

_image_folder_override = os.getenv("IMAGE_FOLDER_OVERRIDE", "").strip()
_mask_folder_override = os.getenv("MASK_FOLDER_OVERRIDE", "").strip()

IMAGE_FOLDER = [_image_folder_override or _selected_sensor["image_folder"]]

# Raw (non-subsampled) masks folder used by some scripts for verification/inference.
# Priority: MASK_FOLDER_OVERRIDE env var > FVC_MASK_FOLDER_5CM (local 5cm) > sensor profile default.
_fvc_5cm = f"{_SITE1_SAMPLING}/inputs/masks/tiles_3072/raw/fvc_class/annotation_raster_5cm"
MASK_FOLDER = [_mask_folder_override or (_fvc_5cm if os.path.isdir(_fvc_5cm) else _selected_sensor["mask_folder"])]

if _image_folder_override:
    _config_print(f"Using IMAGE_FOLDER_OVERRIDE for {SENSOR_PROFILE}: {IMAGE_FOLDER[0]}")
if _mask_folder_override:
    _config_print(f"Using MASK_FOLDER_OVERRIDE for {SENSOR_PROFILE}: {MASK_FOLDER[0]}")
elif os.path.isdir(_fvc_5cm):
    _config_print(f"Using local 5cm FVC masks: {_fvc_5cm}")

# =========================
# Patch-size default / optional auto-detect
# =========================
# Default training/inference behavior should stay at 256 unless the user
# explicitly asks for automatic detection from on-disk tile sizes.
#
# Opt in to auto-detection with AUTO_PATCH_SIZE=1.
# Disable runtime crop/pad completely with PATCH_SIZE=0.
if os.getenv("PATCH_SIZE") is None:
    _auto_patch_enabled = os.getenv("AUTO_PATCH_SIZE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if SENSOR_PROFILE in _MICA_S304_CROP608_PROFILES:
        os.environ["PATCH_SIZE"] = "0"
        _config_print("Default PATCH_SIZE=0 for pre-exported MICA s304 crop608 profile")
    elif SENSOR_PROFILE.endswith("_s304"):
        os.environ["PATCH_SIZE"] = "304"
        _config_print("Default PATCH_SIZE=304 for hyspec s304 profile")
    elif SENSOR_PROFILE.endswith(("_s152", "_s224")) or SENSOR_PROFILE in _HYSPEC_DEFAULT_152_PROFILES:
        os.environ["PATCH_SIZE"] = "0"
        _config_print("Default PATCH_SIZE=0 for pre-exported hyspec scale profile")
    elif _auto_patch_enabled:
        try:
            import rasterio

            def _detect_max_hw(image_folders, max_files: int = 300) -> int:
                for folder in image_folders:
                    if not os.path.exists(folder):
                        continue
                    count = 0
                    max_hw = 0
                    for name in sorted(os.listdir(folder)):
                        if not name.lower().endswith((".tif", ".tiff", ".dat", ".img")):
                            continue
                        path = os.path.join(folder, name)
                        with rasterio.open(path) as src:
                            max_hw = max(max_hw, int(src.height), int(src.width))
                        count += 1
                        if count >= max_files:
                            break
                    if max_hw > 0:
                        return max_hw
                return 256

            _auto_patch = _detect_max_hw(IMAGE_FOLDER)
            os.environ["PATCH_SIZE"] = str(_auto_patch)
            _config_print(
                f"Auto PATCH_SIZE={_auto_patch} "
                "(set PATCH_SIZE=0 to disable, PATCH_SIZE=256 to force 256, or AUTO_PATCH_SIZE=0 to keep default 256)"
            )
        except Exception as e:
            os.environ["PATCH_SIZE"] = "256"
            _config_print(f"Warning: could not auto-detect PATCH_SIZE (defaulting to 256). Reason: {e}")
    else:
        os.environ["PATCH_SIZE"] = "256"
        _config_print("Default PATCH_SIZE=256 (set AUTO_PATCH_SIZE=1 to detect from data, or PATCH_SIZE=0 to disable)")

# ======================
# Directory for loading or saving raster images + masks files
# ======================
# Using /data partition for more storage space
#
# Read vs write semantics:
# - SUBSAMPLE_IMAGE_DIR / SUBSAMPLE_MASK_DIR: where we READ cached subsampled tiles from.
# - SUBSAMPLE_IMAGE_DIR_WRITE / SUBSAMPLE_MASK_DIR_WRITE: where we WRITE newly-created subsampled tiles.
#
# This is important for mica_aug: it may reuse the existing MICA subsample cache for reading,
# but it must never overwrite MICA's cached subsampled tiles.
_selected_subsample_image_dir = _selected_sensor["subsample_image_dir"]
_selected_subsample_mask_dir = _selected_sensor["subsample_mask_dir"]

SUBSAMPLE_IMAGE_DIR_WRITE = [_selected_subsample_image_dir]
SUBSAMPLE_MASK_DIR_WRITE = [_selected_subsample_mask_dir]

SUBSAMPLE_IMAGE_DIR = list(SUBSAMPLE_IMAGE_DIR_WRITE)
SUBSAMPLE_MASK_DIR = list(SUBSAMPLE_MASK_DIR_WRITE)

SUBSAMPLE_CACHE_READONLY = False

# When an augmented profile wants to *reuse* an existing subsample cache from a
# base profile (to avoid regenerating tiles), we record which base profile is
# being reused so we can also reuse its indices JSON paths.
_REUSE_BASE_SUBSAMPLE_PROFILE: str | None = None


def _dir_has_any_tifs(folder: str) -> bool:
    try:
        return os.path.exists(folder) and any(name.lower().endswith(".tif") for name in os.listdir(folder))
    except Exception:
        return False


# Special case: MICA augmented profiles should not re-subsample if MICA already has a subsample cache.
# If the profile-specific subsample folders are empty but MICA subsample folders contain data, reuse MICA.
if SENSOR_PROFILE in {"mica_aug", "mica_aug_spectral", "mica_aug_spectral_weights", "mica_aug_spec_transformer", "mica_aug_spec_transformer_weights"}:
    _reuse_base_subsample = os.getenv("MICA_AUG_REUSE_MICA_SUBSAMPLE", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    try:
        mica_cfg = _SENSOR_CONFIG.get("mica")
        if mica_cfg:
            mica_img = mica_cfg["subsample_image_dir"]
            mica_mask = mica_cfg["subsample_mask_dir"]

            own_img = SUBSAMPLE_IMAGE_DIR[0]
            own_mask = SUBSAMPLE_MASK_DIR[0]

            own_ok = _dir_has_any_tifs(own_img) and _dir_has_any_tifs(own_mask)
            mica_ok = _dir_has_any_tifs(mica_img) and _dir_has_any_tifs(mica_mask)

            if _reuse_base_subsample and (not own_ok) and mica_ok:
                SUBSAMPLE_IMAGE_DIR = [mica_img]
                SUBSAMPLE_MASK_DIR = [mica_mask]
                SUBSAMPLE_CACHE_READONLY = True
                _config_print(
                    f"Reusing existing MICA subsample cache for {SENSOR_PROFILE} "
                    f"(SUBSAMPLE_IMAGE_DIR={mica_img}, SUBSAMPLE_MASK_DIR={mica_mask})."
                )
            elif not _reuse_base_subsample:
                _config_print(
                    "MICA augmented-profile base-subsample reuse disabled via "
                    "MICA_AUG_REUSE_MICA_SUBSAMPLE=0; "
                    f"will use profile subsample cache for {SENSOR_PROFILE} "
                    f"(READ={SUBSAMPLE_IMAGE_DIR}, WRITE={SUBSAMPLE_IMAGE_DIR_WRITE})."
                )
    except Exception as e:
        _config_print(f"Warning: could not evaluate subsample cache reuse for {SENSOR_PROFILE}. Reason: {e}")

# Special case: FX17 augmented profiles should not re-subsample if FX17 already
# has a subsample cache + indices. Reuse FX17's cache for reading, while keeping
# fx17_aug outputs/checkpoints separate.
if SENSOR_PROFILE in {
    "fx17_aug",
    "fx17_aug_spectral",
    "fx17_aug_spectral_weights",
    "fx17_aug_spec_transformer",
    "fx17_aug_spec_transformer_weights",
}:
    _reuse_fx17_subsample = os.getenv("FX17_AUG_REUSE_FX17_SUBSAMPLE", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    try:
        fx17_cfg = _SENSOR_CONFIG.get("fx17")
        if fx17_cfg:
            fx17_img = fx17_cfg["subsample_image_dir"]
            fx17_mask = fx17_cfg["subsample_mask_dir"]

            own_img = SUBSAMPLE_IMAGE_DIR[0]
            own_mask = SUBSAMPLE_MASK_DIR[0]

            own_ok = _dir_has_any_tifs(own_img) and _dir_has_any_tifs(own_mask)
            fx17_ok = _dir_has_any_tifs(fx17_img) and _dir_has_any_tifs(fx17_mask)

            fx17_indices_ok = os.path.exists(fx17_cfg.get("indices_json", ""))
            fx17_combined_ok = os.path.exists(fx17_cfg.get("combined_indices_json", ""))

            if _reuse_fx17_subsample and (not own_ok) and fx17_ok and fx17_indices_ok:
                SUBSAMPLE_IMAGE_DIR = [fx17_img]
                SUBSAMPLE_MASK_DIR = [fx17_mask]
                SUBSAMPLE_CACHE_READONLY = True
                _REUSE_BASE_SUBSAMPLE_PROFILE = "fx17"
                _config_print(
                    f"Reusing existing FX17 subsample cache for {SENSOR_PROFILE} "
                    f"(SUBSAMPLE_IMAGE_DIR={fx17_img}, SUBSAMPLE_MASK_DIR={fx17_mask})."
                )
                if not fx17_combined_ok:
                    _config_print(
                        "Warning: FX17 combined_indices_json not found; "
                        "will reuse subsampled_indices.json only."
                    )
            elif not _reuse_fx17_subsample:
                _config_print(
                    "FX17 augmented-profile base-subsample reuse disabled via "
                    "FX17_AUG_REUSE_FX17_SUBSAMPLE=0; "
                    f"will use profile subsample cache for {SENSOR_PROFILE} "
                    f"(READ={SUBSAMPLE_IMAGE_DIR}, WRITE={SUBSAMPLE_IMAGE_DIR_WRITE})."
                )
    except Exception as e:
        _config_print(f"Warning: could not evaluate FX17 subsample cache reuse for {SENSOR_PROFILE}. Reason: {e}")

# Original paths (for reference - requires /media/laura/ access):
# SUBSAMPLE_IMAGE_DIR = [f'{_QGIS_ROOT}/unet_model_5b/medium/predictors_5b_subsample']
# SUBSAMPLE_MASK_DIR = [f'{_QGIS_ROOT}/unet_model_5b/medium/mask_fvc_subsample']
for directory in SUBSAMPLE_IMAGE_DIR:
    try:
        os.makedirs(directory, exist_ok=True)
    except (PermissionError, OSError):
        pass
for directory in SUBSAMPLE_MASK_DIR:
    try:
        os.makedirs(directory, exist_ok=True)
    except (PermissionError, OSError):
        pass

_checkpoint_dir_override = os.getenv("CHECKPOINT_DIR_OVERRIDE", "").strip()
_aug_dir_override = os.getenv("AUG_DIR_OVERRIDE", "").strip()
_aug_image_dir_override = os.getenv("AUG_IMAGE_DIR_OVERRIDE", "").strip()
_aug_mask_dir_override = os.getenv("AUG_MASK_DIR_OVERRIDE", "").strip()
_indices_path_override = os.getenv("INDICES_SAVE_PATH_OVERRIDE", "").strip()
_combined_indices_path_override = os.getenv("COMBINED_INDICES_SAVE_PATH_OVERRIDE", "").strip()

# ======================
# Other paths/configsOur objective is not to redefine FVC classes, but to improve the discrimination of ecologically meaningful vegetation states within existing FVC components by leveraging additional spectral information.
# ======================
CHECKPOINT_DIR = _checkpoint_dir_override or _selected_sensor["checkpoint_dir"]
if MODEL_VARIANT == "M1" and not CHECKPOINT_DIR.rstrip("/").endswith("_M1"):
    CHECKPOINT_DIR = f"{CHECKPOINT_DIR.rstrip('/')}_M1"
if _checkpoint_dir_override:
    _config_print(f"Using CHECKPOINT_DIR_OVERRIDE for {SENSOR_PROFILE}: {CHECKPOINT_DIR}")

_default_aug_dir_from_checkpoint = os.path.join(CHECKPOINT_DIR, "aug") if _checkpoint_dir_override else ""
if _aug_dir_override:
    AUG_IMAGE_DIR = _aug_dir_override
    AUG_MASK_DIR = _aug_dir_override
elif _aug_image_dir_override or _aug_mask_dir_override:
    AUG_IMAGE_DIR = _aug_image_dir_override or _default_aug_dir_from_checkpoint or _selected_sensor["aug_image_dir"]
    AUG_MASK_DIR = _aug_mask_dir_override or _default_aug_dir_from_checkpoint or _selected_sensor["aug_mask_dir"]
elif _default_aug_dir_from_checkpoint:
    AUG_IMAGE_DIR = _default_aug_dir_from_checkpoint
    AUG_MASK_DIR = _default_aug_dir_from_checkpoint
else:
    AUG_IMAGE_DIR = _selected_sensor["aug_image_dir"]
    AUG_MASK_DIR = _selected_sensor["aug_mask_dir"]

if _aug_dir_override:
    _config_print(f"Using AUG_DIR_OVERRIDE for {SENSOR_PROFILE}: {AUG_IMAGE_DIR}")
else:
    if _aug_image_dir_override:
        _config_print(f"Using AUG_IMAGE_DIR_OVERRIDE for {SENSOR_PROFILE}: {AUG_IMAGE_DIR}")
    if _aug_mask_dir_override:
        _config_print(f"Using AUG_MASK_DIR_OVERRIDE for {SENSOR_PROFILE}: {AUG_MASK_DIR}")

# AUG_MASK_DIR = '/media/laura/Laura 102/fvc_composition/phase_3_models/unet_single_model/outputs_ecosystems/dense/aug/mask_fvc'
try:
    os.makedirs(AUG_IMAGE_DIR, exist_ok=True)
    os.makedirs(AUG_MASK_DIR, exist_ok=True)
except (PermissionError, OSError):
    pass

if _REUSE_BASE_SUBSAMPLE_PROFILE:
    _base_cfg = _SENSOR_CONFIG.get(_REUSE_BASE_SUBSAMPLE_PROFILE)
    if _base_cfg:
        INDICES_SAVE_PATHS = [_base_cfg["indices_json"]]
        COMBINED_INDICES_SAVE_PATHS = [_base_cfg["combined_indices_json"]]
    else:
        INDICES_SAVE_PATHS = [_selected_sensor["indices_json"]]
        COMBINED_INDICES_SAVE_PATHS = [_selected_sensor["combined_indices_json"]]
else:
    INDICES_SAVE_PATHS = [_selected_sensor["indices_json"]]
    COMBINED_INDICES_SAVE_PATHS = [_selected_sensor["combined_indices_json"]]

if _indices_path_override:
    INDICES_SAVE_PATHS = [_indices_path_override]
elif _checkpoint_dir_override:
    INDICES_SAVE_PATHS = [os.path.join(CHECKPOINT_DIR, "subsampled_indices.json")]

if _combined_indices_path_override:
    COMBINED_INDICES_SAVE_PATHS = [_combined_indices_path_override]
elif _checkpoint_dir_override:
    COMBINED_INDICES_SAVE_PATHS = [os.path.join(CHECKPOINT_DIR, "combined_indices.json")]

if _indices_path_override:
    _config_print(f"Using INDICES_SAVE_PATH_OVERRIDE for {SENSOR_PROFILE}: {INDICES_SAVE_PATHS[0]}")
if _combined_indices_path_override:
    _config_print(
        f"Using COMBINED_INDICES_SAVE_PATH_OVERRIDE for {SENSOR_PROFILE}: {COMBINED_INDICES_SAVE_PATHS[0]}"
    )

# Initialize a set to track all unique classes found across masks
all_unique_classes = set()

_cached_out_channels = _env_int("FVC_OUT_CHANNELS")
if _cached_out_channels is None and not _IS_MAIN_PROCESS:
    _cached_out_channels = _num_channels_for_class_labels(class_labels)

# Iterate through each mask file to collect unique classes.
# If subsampled masks don't exist yet (first run), fall back to the raw MASK_FOLDER.
if _cached_out_channels is None:
    _mask_folders_for_class_scan = SUBSAMPLE_MASK_DIR
    _has_any_subsample_masks = any(
        os.path.exists(folder) and any(f.endswith('.tif') for f in os.listdir(folder))
        for folder in SUBSAMPLE_MASK_DIR
    )
    if not _has_any_subsample_masks:
        _mask_folders_for_class_scan = MASK_FOLDER

    for folder in _mask_folders_for_class_scan:
        for f in os.listdir(folder):
            if f.endswith('.tif'):
                mask_path = os.path.join(folder, f)
                unique_classes = get_num_classes_from_mask(mask_path)
                all_unique_classes.update(unique_classes.tolist())

    all_unique_classes = {int(cls) for cls in all_unique_classes if not np.isnan(cls)}
    _valid_class_values = set(class_labels.values())
    _unexpected_mask_classes = sorted(cls for cls in all_unique_classes if cls not in _valid_class_values)
    if _unexpected_mask_classes:
        _message = (
            f"Mask classes {_unexpected_mask_classes} are not configured in FVC_CLASS_LABELS/class_labels "
            f"and will be ignored as -1 during training. Configured labels: {class_labels}"
        )
        if _env_bool("STRICT_MASK_CLASSES", False):
            raise ValueError(_message)
        _config_print(f"⚠️ Warning: {_message}")

    # Keep only configured valid labels; ignore/nodata remains -1.
    all_unique_classes = {cls for cls in all_unique_classes if cls in _valid_class_values}


# ======================
# Network parameters
# ======================
# Spectral channels: Auto-detect from data or use specified value
# 5 for multispectral, 10 for enhanced multispectral, 100+ for hyperspectral

# Auto-detect number of channels from first image file
def detect_image_channels(image_folders):
    """Detect the number of spectral bands from the first available image."""
    import rasterio
    for folder in image_folders:
        if os.path.exists(folder):
            for f in os.listdir(folder):
                if f.endswith(('.tif', '.tiff', '.dat', '.img')):
                    img_path = os.path.join(folder, f)
                    with rasterio.open(img_path) as src:
                        num_bands = src.count
                        _config_print(f"Detected {num_bands} spectral bands from {f}")
                        return num_bands
    return _default_detected_channels_for_profile(SENSOR_PROFILE)

# Detect actual number of bands in your imagery
_cached_detected_channels = _env_int("FVC_DETECTED_CHANNELS")
if _cached_detected_channels is None and not _IS_MAIN_PROCESS:
    _cached_detected_channels = _default_detected_channels_for_profile(SENSOR_PROFILE)
if _cached_detected_channels is not None:
    DETECTED_CHANNELS = _cached_detected_channels
else:
    DETECTED_CHANNELS = detect_image_channels(IMAGE_FOLDER)
    os.environ["FVC_DETECTED_CHANNELS"] = str(DETECTED_CHANNELS)

# Band option (as requested):
# - "1": use 5 bands
# - "2": use 10 bands
# - "all": use all detected bands (for FX10/FX17 hyperspectral, 100+ possible)
_ALLOWED_BAND_OPTIONS = {"1", "2", "all"}
BAND_OPTION = os.getenv("BAND_OPTION", "all").strip().lower()
if BAND_OPTION not in _ALLOWED_BAND_OPTIONS:
    raise ValueError(
        f"Invalid BAND_OPTION='{BAND_OPTION}'. "
        f"Allowed values: {sorted(_ALLOWED_BAND_OPTIONS)}"
    )

# Optional explicit indices override (comma-separated): e.g., "0,10,25,60,95"
_band_indices_env = os.getenv("BAND_INDICES", "").strip()
if _band_indices_env:
    SELECTED_BAND_INDICES = [int(x.strip()) for x in _band_indices_env.split(",") if x.strip()]
else:
    SELECTED_BAND_INDICES = None

# =========================
# Water-absorption band exclusion (hyperspectral ablation)
# =========================
# EXCLUDE_WATER_BANDS=1 removes all bands whose ENVI-header centre wavelength
# falls inside WATER_BAND_RANGE_NM (default: interpolated atmospheric water
# absorption interval 1320.9–1419.62 nm). Indices are derived from the .hdr
# metadata at runtime — never hard-coded. Remaining bands keep their original
# order; nothing is interpolated or resampled, and spatial dimensions, masks
# and pixel locations are untouched. IN_CHANNELS updates automatically via
# SELECTED_BAND_INDICES below.
EXCLUDE_WATER_BANDS = _env_bool("EXCLUDE_WATER_BANDS", False)
_water_band_range_raw = os.getenv("WATER_BAND_RANGE_NM", "1320.9,1419.62").strip()
try:
    WATER_BAND_RANGE_NM = tuple(
        float(v.strip()) for v in _water_band_range_raw.split(",") if v.strip()
    )
    if len(WATER_BAND_RANGE_NM) != 2:
        raise ValueError
except ValueError as exc:
    raise ValueError(
        f"Invalid WATER_BAND_RANGE_NM='{_water_band_range_raw}'. "
        "Expected two comma-separated wavelengths in nm, e.g. '1320.9,1419.62'."
    ) from exc
# Optional explicit header source (file or folder); defaults to IMAGE_FOLDER.
WATER_BAND_HDR_PATH = os.getenv("WATER_BAND_HDR_PATH", "").strip() or None

WATER_BAND_EXCLUSION_METADATA = None
if EXCLUDE_WATER_BANDS:
    if SELECTED_BAND_INDICES is not None:
        raise ValueError(
            "EXCLUDE_WATER_BANDS=1 cannot be combined with an explicit BAND_INDICES "
            "override. Unset one of them."
        )

    # Worker processes reuse the selection computed by the main process
    # (propagated via env) instead of re-reading the ENVI header.
    _propagated_water_indices = os.getenv("FVC_WATER_BAND_INDICES", "").strip()
    if _propagated_water_indices:
        SELECTED_BAND_INDICES = [
            int(x.strip()) for x in _propagated_water_indices.split(",") if x.strip()
        ]
    else:
        from wavelength_band_selection import (
            resolve_water_band_selection,
            save_band_selection_metadata,
        )

        _water_hdr_source = WATER_BAND_HDR_PATH
        if _water_hdr_source is None:
            for _folder in IMAGE_FOLDER:
                if _folder and os.path.isdir(_folder):
                    _water_hdr_source = _folder
                    break
        if _water_hdr_source is None:
            raise FileNotFoundError(
                "EXCLUDE_WATER_BANDS=1 but no ENVI header source found. "
                f"Checked IMAGE_FOLDER={IMAGE_FOLDER}. Set WATER_BAND_HDR_PATH explicitly."
            )

        _water_selection = resolve_water_band_selection(
            _water_hdr_source, WATER_BAND_RANGE_NM, verbose=_IS_MAIN_PROCESS
        )
        WATER_BAND_EXCLUSION_METADATA = _water_selection
        SELECTED_BAND_INDICES = _water_selection["exclusion"]["retained_indices"]
        if not SELECTED_BAND_INDICES:
            raise ValueError(
                f"Water-band exclusion {WATER_BAND_RANGE_NM} removed every band; "
                "check the wavelength metadata/units."
            )
        os.environ["FVC_WATER_BAND_INDICES"] = ",".join(
            str(i) for i in SELECTED_BAND_INDICES
        )

    # Never overwrite baseline (all-band) checkpoints with reduced-input runs.
    if not _checkpoint_dir_override:
        CHECKPOINT_DIR = f"{CHECKPOINT_DIR.rstrip('/')}_exclwater"
        _config_print(
            f"EXCLUDE_WATER_BANDS=1 without CHECKPOINT_DIR_OVERRIDE: using "
            f"separate checkpoint dir {CHECKPOINT_DIR}"
        )

    if _IS_MAIN_PROCESS and WATER_BAND_EXCLUSION_METADATA is not None:
        try:
            _water_meta_path = save_band_selection_metadata(
                CHECKPOINT_DIR,
                WATER_BAND_EXCLUSION_METADATA["exclusion"],
                WATER_BAND_EXCLUSION_METADATA["wavelengths_nm"],
                info=WATER_BAND_EXCLUSION_METADATA["info"],
                qa=WATER_BAND_EXCLUSION_METADATA["qa"],
            )
            _config_print(f"Saved water-band exclusion metadata to {_water_meta_path}")
        except (PermissionError, OSError) as e:
            _config_print(
                f"Warning: could not save water-band exclusion metadata. Reason: {e}"
            )

if SELECTED_BAND_INDICES is not None:
    TARGET_IN_CHANNELS = len(SELECTED_BAND_INDICES)
elif BAND_OPTION == "1":
    TARGET_IN_CHANNELS = 5
elif BAND_OPTION == "2":
    TARGET_IN_CHANNELS = 10
else:
    TARGET_IN_CHANNELS = DETECTED_CHANNELS

# Effective model input channels after selection
IN_CHANNELS = TARGET_IN_CHANNELS

# Print channel configuration
if EXCLUDE_WATER_BANDS and DETECTED_CHANNELS > IN_CHANNELS:
    _config_print(
        f"📊 Data has {DETECTED_CHANNELS} bands; excluding "
        f"{DETECTED_CHANNELS - IN_CHANNELS} water-absorption bands "
        f"({WATER_BAND_RANGE_NM[0]}–{WATER_BAND_RANGE_NM[1]} nm) → IN_CHANNELS={IN_CHANNELS}"
    )
elif DETECTED_CHANNELS > IN_CHANNELS:
    _config_print(f"📊 Data has {DETECTED_CHANNELS} bands, selecting {IN_CHANNELS} evenly distributed bands")
elif DETECTED_CHANNELS == IN_CHANNELS:
    _config_print(f"📊 Using all {IN_CHANNELS} available bands")
else:
    _config_print(f"⚠️ Warning: Requested {IN_CHANNELS} bands but only {DETECTED_CHANNELS} available")
    IN_CHANNELS = DETECTED_CHANNELS

os.environ["FVC_IN_CHANNELS"] = str(IN_CHANNELS)

# Spectral experiment mode
# Options:
# - "enhanced": current spectral-aware U-Net (adapter + hierarchical attention + fusion)
# - "previous_compat": previous-style pattern (input adapter only)
# - "no_spectral": baseline/original-style U-Net without spectral modules
_ALLOWED_SPECTRAL_MODES = {"enhanced", "previous_compat", "no_spectral"}
_spectral_mode_from_env = os.getenv(
    "SPECTRAL_EXPERIMENT_MODE", "no_spectral" if MODEL_VARIANT == "M1" else "enhanced"
).strip().lower()
if MODEL_VARIANT == "M1" and _spectral_mode_from_env != "no_spectral":
    raise ValueError("MODEL_VARIANT=M1 requires SPECTRAL_EXPERIMENT_MODE=no_spectral.")
if _spectral_mode_from_env not in _ALLOWED_SPECTRAL_MODES:
    raise ValueError(
        f"Invalid SPECTRAL_EXPERIMENT_MODE='{_spectral_mode_from_env}'. "
        f"Allowed values: {sorted(_ALLOWED_SPECTRAL_MODES)}"
    )
SPECTRAL_EXPERIMENT_MODE = _spectral_mode_from_env

# Optional: enable a transformer block in the spectral pathway
# This is an EXTRA experiment toggle (kept off by default so existing runs are unchanged).
# Note: this section appears before _env_flag is defined later in the file.
# Use a local parser here to avoid import-order issues.
_use_spectral_transformer_raw = os.getenv("USE_SPECTRAL_TRANSFORMER", "0").strip().lower()
USE_SPECTRAL_TRANSFORMER = _use_spectral_transformer_raw in {"1", "true", "yes", "y", "on"}
# Transformer hyperparams (safe defaults; can override via env)
SPECTRAL_TRANSFORMER_HEADS = int(os.getenv("SPECTRAL_TRANSFORMER_HEADS", "4").strip())
SPECTRAL_TRANSFORMER_LAYERS = int(os.getenv("SPECTRAL_TRANSFORMER_LAYERS", "1").strip())
SPECTRAL_TRANSFORMER_DROPOUT = float(os.getenv("SPECTRAL_TRANSFORMER_DROPOUT", "0.1").strip())

if USE_SPECTRAL_TRANSFORMER:
    _config_print(
        "🔀 Spectral Transformer enabled "
        f"(layers={SPECTRAL_TRANSFORMER_LAYERS}, heads={SPECTRAL_TRANSFORMER_HEADS}, dropout={SPECTRAL_TRANSFORMER_DROPOUT})."
    )

# Preset flags derived from selected experiment mode
USE_SPECTRAL_ADAPTER = SPECTRAL_EXPERIMENT_MODE in ["enhanced", "previous_compat"]
# For 10 channels: moderate reduction for good expressivity
# For hyperspectral (>20), prefer higher reduction (8–16) to keep the SE bottleneck small
SE_REDUCTION_RATIO = 8 if IN_CHANNELS > 20 else (2 if IN_CHANNELS == 10 else 4)

# Learned spectral encoder output channels (K): this is your "replacement for PCA"
# For 10 channels: use 64 to preserve spectral richness
# For hyperspectral: use smaller embedding to reduce dimensionality
SPECTRAL_EMBED_DIM = 32 if IN_CHANNELS > 20 else (64 if IN_CHANNELS == 10 else 64)
_spectral_embed_dim_override = _env_int("SPECTRAL_EMBED_DIM")
if _spectral_embed_dim_override is not None:
    SPECTRAL_EMBED_DIM = _spectral_embed_dim_override

# Optional: choose encoder expressivity
# previous_compat uses the previous model style adapter by default
if SPECTRAL_EXPERIMENT_MODE == "previous_compat":
    SPECTRAL_ENCODER_TYPE = "mlp"  # "1x1" also valid for compatibility runs
else:
    SPECTRAL_ENCODER_TYPE = "multiscale"  # "1x1", "mlp", or "multiscale"

# Hierarchical spectral attention: Apply spectral attention at multiple encoder levels
USE_HIERARCHICAL_SPECTRAL_ATTENTION = SPECTRAL_EXPERIMENT_MODE == "enhanced"  # Improve discrimination across scales

# Spectral feature fusion: Enhanced feature integration
USE_SPECTRAL_FUSION = SPECTRAL_EXPERIMENT_MODE == "enhanced"  # Better preserve spectral information through encoder

# Mixed-precision stability: hyperspectral raw-count inputs can overflow in the
# earliest spectral/stem convolutions under float16 autocast.
_amp_safe_stem_raw = os.getenv("AMP_SAFE_STEM", "").strip().lower()
if _amp_safe_stem_raw == "":
    AMP_SAFE_STEM = IN_CHANNELS > 20
else:
    AMP_SAFE_STEM = _amp_safe_stem_raw in {"1", "true", "yes", "y", "on"}

# Enable senescence-aware training (emphasizes PV vs NPV discrimination)
# This must be env-driven so you can toggle per run:
#   USE_SENESCENCE_AWARE_LOSS=1
# Optional tuning:
#   SENESCENCE_ALPHA_PV_NPV=2.0
#   SENESCENCE_ALPHA_NPV_BE=3.0
#   SENESCENCE_ALPHA_BE_NPV=0.5
_use_senescence_aware_loss_raw = os.getenv("USE_SENESCENCE_AWARE_LOSS", "0").strip().lower()
USE_SENESCENCE_AWARE_LOSS = _use_senescence_aware_loss_raw in {"1", "true", "yes", "y", "on"}
SENESCENCE_ALPHA_PV_NPV = float(os.getenv("SENESCENCE_ALPHA_PV_NPV", "2.0").strip())
SENESCENCE_ALPHA_NPV_BE = float(os.getenv("SENESCENCE_ALPHA_NPV_BE", "3.0").strip())
SENESCENCE_ALPHA_BE_NPV = float(os.getenv("SENESCENCE_ALPHA_BE_NPV", "0.0").strip())

# Optional input storage optimization:
# - Keeps CPU-side image tensors as int16 when the source tiles are int16.
# - Training still casts to float32 right before the model.
# - This reduces host memory / batch transfer size, but does not run the network in int16.
#   USE_INT16_INPUT_STORAGE=1
USE_INT16_INPUT_STORAGE = os.getenv("USE_INT16_INPUT_STORAGE", "0").strip().lower() in {"1", "true", "yes", "y", "on"}

# Call this in your main script if you want dynamic OUT_CHANNELS:
# For consistency, set OUT_CHANNELS to match the number of classes
_configured_out_channels = _num_channels_for_class_labels(class_labels)
_detected_out_channels = max(all_unique_classes) + 1 if all_unique_classes else 0
if _cached_out_channels is not None:
    if _cached_out_channels < _configured_out_channels:
        raise ValueError(
            f"FVC_OUT_CHANNELS={_cached_out_channels} is smaller than the configured class labels require "
            f"({_configured_out_channels}). Remove FVC_OUT_CHANNELS or set it to at least {_configured_out_channels}."
        )
    OUT_CHANNELS = _cached_out_channels
else:
    OUT_CHANNELS = max(_configured_out_channels, _detected_out_channels)
os.environ["FVC_OUT_CHANNELS"] = str(OUT_CHANNELS)
_config_print(f"OUT_CHANNELS determined based on unique classes in masks: {OUT_CHANNELS}")
_config_print(f"Configured class labels: {class_labels}")
_config_print(f"IN_CHANNELS (Spectral): {IN_CHANNELS} ({'Multispectral' if IN_CHANNELS <= 10 else 'Hyperspectral'})")
_config_print(f"Sensor profile: {SENSOR_PROFILE} | Band option: {BAND_OPTION}")
if SELECTED_BAND_INDICES is not None:
    _config_print(f"Using explicit BAND_INDICES: {SELECTED_BAND_INDICES}")
_config_print(f"Spectral Adapter: {'Enabled' if USE_SPECTRAL_ADAPTER else 'Disabled'} (SE Reduction: {SE_REDUCTION_RATIO})")
if AMP_SAFE_STEM:
    _config_print("AMP-safe spectral stem: enabled")
if SPECTRAL_EXPERIMENT_MODE == "no_spectral":
    _config_print("Model mode: baseline/original without spectral adapter, hierarchical attention, or spectral fusion")
elif SPECTRAL_EXPERIMENT_MODE == "previous_compat":
    _config_print(f"Model mode: previous compatibility (input spectral adapter only, adapter_type={SPECTRAL_ENCODER_TYPE})")
else:
    _config_print("Model mode: enhanced spectral U-Net")

# Optional transfer learning from an existing checkpoint, e.g. a trained MICA model.
# Shape-compatible tensors are loaded into the target model. If freezing is enabled,
# only the tensors that were actually loaded are frozen. New hyperspectral front-end
# modules are left trainable by default.
PRETRAINED_WEIGHTS_PATH = os.getenv("PRETRAINED_WEIGHTS_PATH", "").strip()
FREEZE_PRETRAINED_WEIGHTS = _env_bool("FREEZE_PRETRAINED_WEIGHTS", False)
PRETRAINED_WEIGHTS_REQUIRED = _env_bool("PRETRAINED_WEIGHTS_REQUIRED", False)
_pretrained_load_exclude = os.getenv(
    "PRETRAINED_LOAD_EXCLUDE_PREFIXES",
    "model.spectral_adapter,model.spectral_transformer",
).strip()
PRETRAINED_LOAD_EXCLUDE_PREFIXES = tuple(
    item.strip() for item in _pretrained_load_exclude.split(",") if item.strip()
)
_pretrained_freeze_exclude = os.getenv(
    "PRETRAINED_FREEZE_EXCLUDE_PREFIXES",
    "model.spectral_adapter,model.spectral_transformer",
).strip()
PRETRAINED_FREEZE_EXCLUDE_PREFIXES = tuple(
    item.strip() for item in _pretrained_freeze_exclude.split(",") if item.strip()
)
if PRETRAINED_WEIGHTS_PATH:
    _config_print(f"Pretrained weights path: {PRETRAINED_WEIGHTS_PATH}")
    if PRETRAINED_LOAD_EXCLUDE_PREFIXES:
        _config_print(f"Pretrained load exclusions: {PRETRAINED_LOAD_EXCLUDE_PREFIXES}")
    _config_print(f"Freeze loaded pretrained weights: {FREEZE_PRETRAINED_WEIGHTS}")
    if FREEZE_PRETRAINED_WEIGHTS and PRETRAINED_FREEZE_EXCLUDE_PREFIXES:
        _config_print(f"Pretrained freeze exclusions: {PRETRAINED_FREEZE_EXCLUDE_PREFIXES}")

# If you want a fixed OUT_CHANNELS, set manually:
# OUT_CHANNELS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# Network Architecture
# ======================
# For 256×256 images, use 4 encoder levels instead of 5 to avoid spatial collapse
# 256→128→64→32→16 (4 pooling operations, minimum 16×16 bottleneck)
UNET_FEATURES = [64, 128, 256, 512]  # Remove the 1024 level

# ======================
# Training Hyperparameters
# ======================
NUM_EPOCHS    = int(os.getenv("NUM_EPOCHS", "120").strip())
BATCH_SIZE    = int(os.getenv("BATCH_SIZE", "4").strip())  # Safe single-GPU default; override as needed.
NUM_WORKERS   = int(os.getenv("NUM_WORKERS", "2").strip())  # Safe default; override as needed.

# DataLoader stability knobs (helpful for GDAL/rasterio + multiprocessing segfaults)
_pin_memory_raw = os.getenv("PIN_MEMORY", "0").strip().lower()
PIN_MEMORY = _pin_memory_raw in {"1", "true", "yes", "y", "on"}

_persistent_workers_raw = os.getenv("PERSISTENT_WORKERS")
if _persistent_workers_raw is None or _persistent_workers_raw.strip() == "":
    PERSISTENT_WORKERS = NUM_WORKERS > 0
else:
    PERSISTENT_WORKERS = _persistent_workers_raw.strip().lower() in {"1", "true", "yes", "y", "on"}
OPTIMIZER     = Adam
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-4").strip())
WEIGHT_DECAY  = float(os.getenv("WEIGHT_DECAY", "1e-4").strip())
BETAS         = (0.9, 0.999)

# Loss function configuration
# Base criterion
def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


# Optional class weighting for imbalance.
# - Set full weights explicitly: CLASS_WEIGHTS="w_BE,w_NPV,w_PV" (must match OUT_CHANNELS)
# - Or only upweight BE: BE_WEIGHT_MULT=3
_class_weights_env = os.getenv("CLASS_WEIGHTS", "").strip()
BE_WEIGHT_MULT = _env_float("BE_WEIGHT_MULT", 1.0)

_class_weights = None
if _class_weights_env:
    _class_weights = [float(x.strip()) for x in _class_weights_env.split(",") if x.strip()]
    if len(_class_weights) != OUT_CHANNELS:
        raise ValueError(
            f"CLASS_WEIGHTS has {len(_class_weights)} values but OUT_CHANNELS={OUT_CHANNELS}. "
            f"Expected {OUT_CHANNELS} comma-separated floats."
        )
else:
    if BE_WEIGHT_MULT != 1.0:
        _class_weights = [1.0] * OUT_CHANNELS
        _be_idx = int(class_labels.get('BE', 0))
        if not (0 <= _be_idx < OUT_CHANNELS):
            raise ValueError(f"BE class index {_be_idx} out of range for OUT_CHANNELS={OUT_CHANNELS}")
        _class_weights[_be_idx] *= float(BE_WEIGHT_MULT)

_BASE_CRITERION = FocalLoss(
    alpha=(torch.tensor(_class_weights, dtype=torch.float) if _class_weights is not None else 1),
    gamma=2,
    ignore_index=-1,
)
if MODEL_VARIANT == "M1":
    _config_print("M1 training preset: unweighted focal alpha=1, gamma=2, ignore_index=-1.")

if _class_weights is not None:
    _config_print(f"⚖️ Using class weights (BE,NPV,PV...): {_class_weights}")

# Optional: Use senescence-aware loss for better PV/NPV discrimination
if USE_SENESCENCE_AWARE_LOSS:
    from metrics.loss_functions import SenescenceAwareLoss
    CRITERION = SenescenceAwareLoss(
        base_criterion=_BASE_CRITERION,
        alpha_pv_npv=SENESCENCE_ALPHA_PV_NPV,
        alpha_npv_be=SENESCENCE_ALPHA_NPV_BE,
        alpha_be_npv=SENESCENCE_ALPHA_BE_NPV,
        be_class_idx=class_labels.get('BE', 0),
        pv_class_idx=class_labels.get('PV', 2),
        npv_class_idx=class_labels.get('NPV', 1),
        ignore_index=-1
    )
    _config_print(
        "🌱 Using SenescenceAwareLoss for PV/NPV and NPV/BE confusion control "
        f"(alpha_pv_npv={SENESCENCE_ALPHA_PV_NPV}, "
        f"alpha_npv_be={SENESCENCE_ALPHA_NPV_BE}, "
        f"alpha_be_npv={SENESCENCE_ALPHA_BE_NPV})"
    )
else:
    CRITERION = _BASE_CRITERION

# Water handling settings
EXCLUDE_WATER = True                # Exclude water during evaluation (set to True to include)
EXCLUDE_WATER_IN_TRAINING = False   # Leave water in during training (set to True to exclude)
WATER_CLASS_INDEX = 4               # The index of the water class (WI)

# ======================
# Data augmentation/transforms
# ======================
APPLY_TRANSFORMS = False

DATA_TRANSFORM = transforms.Compose([
    transforms.Lambda(lambda img_mask: apply_color_jitter(img_mask[0], img_mask[1])),
    transforms.Lambda(lambda img_mask: apply_vertical_flip(img_mask[0], img_mask[1])),
    transforms.Lambda(lambda img_mask: apply_horizontal_flip(img_mask[0], img_mask[1])),
    transforms.Lambda(lambda img_mask: apply_random_affine(img_mask[0], img_mask[1]))
]) if APPLY_TRANSFORMS else None

# ======================
# Miscellaneous
# ======================
NUM_BLOCKS = int(os.getenv("NUM_BLOCKS", "3"))
if NUM_BLOCKS < 1:
    raise ValueError(f"NUM_BLOCKS must be >= 1, got {NUM_BLOCKS}")
# ENABLE_WATER_REDISTRIBUTION = False

def _env_flag(name: str, default: bool) -> bool:
    """Parse a boolean env var.

    Accepts: 1/0, true/false, yes/no, on/off (case-insensitive).
    """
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


# Enable data augmentation.
# - Default: OFF for most profiles, ON for SENSOR_PROFILE=mica_aug or fx10_aug.
# - Override at runtime: USE_AUGMENTED_DATA=1 (or 0)
USE_AUGMENTED_DATA = _env_flag(
    "USE_AUGMENTED_DATA",
    default=(
        SENSOR_PROFILE in {"mica_aug", "mica01_stack_aug", "fx10_aug", "fx10_fx17_aug"}
        or (SENSOR_PROFILE in _HYSPEC_DEFAULT_152_PROFILES and "_aug" in SENSOR_PROFILE)
        or (SENSOR_PROFILE in _HYSPEC_SCALE_SENSOR_PROFILES and "_aug" in SENSOR_PROFILE)
    ),
)

# Optional split controls.
# - DISABLE_SUBSAMPLING=1: use full IMAGE_FOLDER/MASK_FOLDER directly, skipping subsample cache.
# - TRAIN_ONLY_TILE_IDS="25,34,54,157": force listed tile IDs into training only.
# - TRAIN_ONLY_TILE_IDS_FILE="/abs/path/to/file.txt": load train-only tile IDs from a text file.
#   The parser accepts comma-separated or whitespace-separated integers and ignores '#' comments.
# - If TRAIN_ONLY_TILE_IDS_FILE is not set, the repo-default file below is used when present.
# - AUGMENT_EXCLUDE_TILE_IDS / AUGMENT_EXCLUDE_TILE_IDS_FILE: tile IDs to exclude from offline augmentation.
# - AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=1: use the repo train-only tile file below as the augmentation exclusion list.
# - FIXED_TRAIN_TILE_COUNT / FIXED_VAL_TILE_COUNT / FIXED_TEST_TILE_COUNT:
#   optionally force exact per-block split sizes after train-only protection is applied.
# - GROUP_SPLIT_BY_TILE_ID=1: fixed split counts are parent tile-ID counts, so all patches
#   from the same parent tile stay in the same train/validation/test split.
# - SPLIT_RANDOM_SEED=42: deterministic seed for fixed-count sampling.
# - Per-block train/val/test tile lists are saved under CHECKPOINT_DIR/split_tile_lists/.
DEFAULT_TRAIN_ONLY_TILE_IDS_FILE = os.path.join(os.path.dirname(__file__), "train_only_tiles.txt")

# def combine_and_process_paths(image_dirs, mask_dirs):
#     combined_data = []
#     for img_dir, mask_dir in zip(image_dirs, mask_dirs):
#         region_name = extract_region_name(img_dir)
#         img_files = [f for f in os.listdir(img_dir) if f.endswith('.tif')]
#         mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.tif')]
#         for index, (img_file, mask_file) in enumerate(zip(img_files, mask_files)):
#             full_img_path = os.path.join(img_dir, img_file)
#             full_mask_path = os.path.join(mask_dir, mask_file)
#             combined_data.append((index, region_name, full_img_path, full_mask_path))
#     return combined_data

# def extract_region_name(path):
#     match = re.search(r'/(low|medium|dense)/', path)
#     return match.group(1) if match else "unknown"

# ========= STRUCTURE HEAD (multi-task auxiliary head) =========
USE_STRUCTURE_HEAD = _env_bool("USE_STRUCTURE_HEAD", False)
STRUCTURE_CLASSES = int(os.getenv("STRUCTURE_CLASSES", "5"))
STRUCTURE_LOSS_WEIGHT = float(os.getenv("STRUCTURE_LOSS_WEIGHT", "0.5"))
# Raw pixel values in structure raster → 0-based class index used by the head
STRUCTURE_CLASS_MAP = {64: 0, 65: 1, 66: 2, 67: 3, 68: 4}
# Inverse-frequency weights (mean-normalised) for structure CrossEntropyLoss.
# Computed from all 15 annotated tiles: Mallee=74.7%, GrassHummock=13.9%,
# WoodyDebris=7.6%, Shrub=3.9%, Forb=0% (unseen → max weight assigned).
# Order matches class indices: Forb=0, WoodyDebris=1, GrassHummock=2, Shrub=3, Mallee=4
STRUCTURE_CLASS_WEIGHTS = [1.7608, 0.8964, 0.4909, 1.7608, 0.0911]

# Inverse-frequency weights (mean-normalised) for FVC CrossEntropyLoss.
# Computed from 3-block CV validation set: BE≈55%, NPV≈7%, PV≈38%.
# inv_freq: BE=1.818, NPV=14.286, PV=2.632  → mean=6.245
# Order matches class indices: BE=0, NPV=1, PV=2
FVC_CLASS_WEIGHTS = [0.291, 2.288, 0.421]
STRUCTURE_MASK_FOLDER = [
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_3072/raw/structure_class/annotation_raster_5cm",
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_304_crop608_ov152/raw/structure_class/annotation_raster_5cm",
]

# ========= 5CM FVC MASK (local drive, annotation_raster_5cm) =========
FVC_MASK_FOLDER_5CM = f"{_SITE1_SAMPLING}/inputs/masks/tiles_3072/raw/fvc_class/annotation_raster_5cm"

# ========= INSTANCE HEAD (center heatmap + offset map) =========
USE_INSTANCE_HEAD = _env_bool("USE_INSTANCE_HEAD", False)
INSTANCE_SIGMA = int(os.getenv("INSTANCE_SIGMA", "8"))
INSTANCE_CENTER_LOSS_WEIGHT = float(os.getenv("INSTANCE_CENTER_LOSS_WEIGHT", "200.0"))
INSTANCE_OFFSET_LOSS_WEIGHT = float(os.getenv("INSTANCE_OFFSET_LOSS_WEIGHT", "0.01"))
CENTER_HEATMAP_FOLDER = [
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_3072/raw/structure_class/instance_center_heatmap",
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_304_crop608_ov152/raw/structure_class/instance_center_heatmap",
]
OFFSET_MAP_FOLDER = [
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_3072/raw/structure_class/instance_offset_map",
    f"{_SITE1_SAMPLING}/inputs/masks/tiles_304_crop608_ov152/raw/structure_class/instance_offset_map",
]

# ======================
# Senescence Detection Configuration
# ======================
# Define your spectral band mapping for senescence analysis
# Adjust indices based on your actual data!
BAND_MAPPING = {
    'blue': 0,         # ~490nm - Blue
    'green': 1,        # ~560nm - Green  
    'red': 2,          # ~665nm - Red
    'red_edge': 3,     # ~705nm - Red-Edge (CRITICAL for senescence!)
    'nir': 4,          # ~842nm - Near-Infrared
    'nir2': 5,         # ~865nm - NIR narrow
    'swir1': 6,        # ~1610nm - SWIR1 (water content)
    'swir2': 7,        # ~2190nm - SWIR2 (dry matter)
    'pan': 8,          # Panchromatic
    'cirrus': 9,       # Cirrus detection
}

BAND_NAMES = ['Blue', 'Green', 'Red', 'RedEdge', 'NIR', 'NIR2', 'SWIR1', 'SWIR2', 'Pan', 'Cirrus']
