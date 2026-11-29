#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

# Site-13 few-shot fine-tuning of the site-1 MICA models (no source-site retraining):
#   MICA_RESOLUTION=05 PRECHECK_ONLY=1 bash scripts/run_site13_mica_finetune.sh
#   MICA_RESOLUTION=05 bash scripts/run_site13_mica_finetune.sh
#   MICA_RESOLUTION=10 bash scripts/run_site13_mica_finetune.sh
# Two training tiles + one validation tile form the three-tile adaptation budget;
# two other tiles are held out. All five were evaluated previously, so this is
# exploratory adaptation, not a new blind external test.
# Hyperspectral fine-tuning: E4_MODE=site13_finetune bash scripts/run_e4_hsi_transfer.sh
data_model_root="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
site13_labels="${data_model_root}/annotation_site2_SASMDD0013/composites_mica_5cm/mica05_labels/msavi_offset_005"
# Source checkpoints, tiles, masks and patch grids match the zero-shot site-13 runs.
case "${MICA_RESOLUTION:-}" in
  05)
    site13_defaults=(
      "${data_model_root}/predictors/site2_SASMDD0013/mica_05/tiles_multispectral_int16_envi_608px"
      "${site13_labels}" "SASMDD0013_20240310_mica05_tiles{tile}_fvc_msavi.tif" tiles_multispectral 10 608 304 152 64
      mica_aug_spec_transformer_weights site13_mica05_s304_finetune
      "${data_model_root}/outputs_ecosystems/medium/before/MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth"
    ) ;;
  10)
    site13_defaults=(
      "${data_model_root}/predictors/site2_SASMDD0013/mica_10/tiles_multispectral_int16_envi_304px"
      "${site13_labels}/downsample_10cm_mode_mica_304px" "mask_tiles_multispectral_{tile}.tif" tiles_multispectral 10 304 152 76 64
      mica_aug_spec_transformer_weights site13_mica10_s152_finetune
      "${data_model_root}/outputs_ecosystems/medium/MICA_10cm_aug_spec_transformer_weights_s152_crop304_robust/block_2_epoch_116.pth"
    ) ;;
  *) echo "Set MICA_RESOLUTION=05 or MICA_RESOLUTION=10." >&2; exit 1 ;;
esac
export SITE13_SENSOR="mica${MICA_RESOLUTION}"
export SITE13_IMAGE_DIR="${SITE13_IMAGE_DIR:-${site13_defaults[0]}}"
export SITE13_MASK_DIR="${SITE13_MASK_DIR:-${site13_defaults[1]}}"
export SITE13_MASK_PATTERN="${site13_defaults[2]}" SITE13_IMAGE_PREFIX="${site13_defaults[3]}"
export FVC_DETECTED_CHANNELS="${site13_defaults[4]}" SITE13_TILE_SIZE="${site13_defaults[5]}"
export PATCH_SIZE="${site13_defaults[6]}" SITE13_PATCH_OVERLAP="${site13_defaults[7]}"
export SPECTRAL_EMBED_DIM="${site13_defaults[8]}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${data_model_root}/outputs_ecosystems/medium/${site13_defaults[10]}}"
export PRETRAINED_WEIGHTS_PATH="${PRETRAINED_WEIGHTS_PATH:-${site13_defaults[11]}}"
# Geographic north-to-south order, without using model scores.
export SITE13_TRAIN_IDS="${SITE13_TRAIN_IDS:-2,4}"
export SITE13_VAL_IDS="${SITE13_VAL_IDS:-7}"
export SITE13_TEST_IDS="${SITE13_TEST_IDS:-8,15}"
export PRECHECK_ONLY="${PRECHECK_ONLY:-0}" RUN_TRAIN="${RUN_TRAIN:-1}"
export SENSOR_PROFILE="${SENSOR_PROFILE:-${site13_defaults[9]}}"
export MODEL_ARCHITECTURE=unet MODEL_VARIANT=""
export SPECTRAL_EXPERIMENT_MODE=enhanced USE_SPECTRAL_TRANSFORMER=1
export FVC_OUT_CHANNELS=3 BAND_OPTION=all
# Matches the shadow-robust augmentation used to train the MICA source models.
export ENABLE_SHADOW_ROBUST_AUGMENTATION=1
export NUM_BLOCKS=1
export NUM_EPOCHS="${NUM_EPOCHS:-30}"
export CLASS_WEIGHTS="${CLASS_WEIGHTS:-1,2,1}" USE_PROFILE_CRITERION=1
# Same-sensor transfer must retain the trained spectral front end as well.
export PRETRAINED_WEIGHTS_REQUIRED=1 FREEZE_PRETRAINED_WEIGHTS=0
export PRETRAINED_LOAD_EXCLUDE_PREFIXES="" PRETRAINED_FREEZE_EXCLUDE_PREFIXES=""
export USE_DISCRIMINATIVE_LR=1 USE_ONE_CYCLE="${USE_ONE_CYCLE:-0}"
export STAGE2_ADAPTER_LR="${STAGE2_ADAPTER_LR:-1e-5}"
export STAGE2_TRANSFORMER_LR="${STAGE2_TRANSFORMER_LR:-1e-5}"
export STAGE2_ENCODER_LR="${STAGE2_ENCODER_LR:-1e-5}"
export STAGE2_DECODER_LR="${STAGE2_DECODER_LR:-5e-5}"
export STAGE2_SEGMENTATION_HEAD_LR="${STAGE2_SEGMENTATION_HEAD_LR:-5e-5}"
export STAGE2_OTHER_LR="${STAGE2_OTHER_LR:-1e-5}"
export IMAGE_FOLDER_OVERRIDE="${OUTPUT_ROOT}/patches/images"
export MASK_FOLDER_OVERRIDE="${OUTPUT_ROOT}/patches/masks"
export CHECKPOINT_DIR_OVERRIDE="${OUTPUT_ROOT}/model"
export AUG_DIR_OVERRIDE="${OUTPUT_ROOT}/aug"
export EXPLICIT_SPLIT_DIR="${OUTPUT_ROOT}/splits"
export TRAIN_ONLY_TILE_IDS="" TRAIN_ONLY_TILE_IDS_FILE=/dev/null
export AUGMENT_EXCLUDE_TILE_IDS="" AUGMENT_EXCLUDE_TILE_IDS_FILE=/dev/null
export AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0
export FIXED_TRAIN_TILE_COUNT="" FIXED_VAL_TILE_COUNT="" FIXED_TEST_TILE_COUNT=""
export DISABLE_SUBSAMPLING=1 GROUP_SPLIT_BY_TILE_ID=1
export USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA:-1}"
export NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE:-1}"
export REGENERATE_AUG=1 REUSE_EXISTING_AUG=0 PRELOAD_AUGMENTED_IN_MEMORY=0
export USE_INT16_INPUT_STORAGE=1 USE_AMP="${USE_AMP:-1}"
export MP_START_METHOD="${MP_START_METHOD:-forkserver}"
export AUTO_EVAL_SINGLE_PROCESS=1
export PYTHONPATH="${repo_root}/phase_3_models/unet_site_models:${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
env_lib_dir="$(dirname "$(dirname "${ENV_PYTHON}")")/lib"
export LD_PRELOAD="${env_lib_dir}/libstdc++.so.6 ${env_lib_dir}/libjpeg.so.8${LD_PRELOAD:+ ${LD_PRELOAD}}"

"${ENV_PYTHON}" - <<'PY'
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import torch

root = Path(os.environ["OUTPUT_ROOT"])
SITE13_SENSOR_LABEL = os.environ["SITE13_SENSOR"]
tile_size = int(os.environ["SITE13_TILE_SIZE"])
patch_size = int(os.environ["PATCH_SIZE"])
bands = int(os.environ["FVC_DETECTED_CHANNELS"])
checkpoint = Path(os.environ["PRETRAINED_WEIGHTS_PATH"])
if not checkpoint.is_file():
    raise FileNotFoundError(f"Missing site-1 checkpoint: {checkpoint}")
if root.exists() and any(root.iterdir()):
    raise FileExistsError(f"Use a fresh OUTPUT_ROOT; refusing to overwrite {root}")
for name in ("PRECHECK_ONLY", "RUN_TRAIN", "USE_AUGMENTED_DATA", "USE_ONE_CYCLE", "USE_AMP"):
    if os.environ[name] not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
if int(os.environ["NUM_EPOCHS"]) < 1:
    raise ValueError("NUM_EPOCHS must be positive")

splits = {
    split: [int(value) for value in os.environ[f"SITE13_{split.upper()}_IDS"].split(",")]
    for split in ("train", "val", "test")
}
ids = [tile for tiles in splits.values() for tile in tiles]
if [len(tiles) for tiles in splits.values()] != [2, 1, 2] or sorted(ids) != [2, 4, 7, 8, 15]:
    raise ValueError("Assign the five IDs 2,4,7,8,15 exactly once: 2 train, 1 val, 2 test.")

sources = {}
bounds = {}
crs = None
for tile in ids:
    image = Path(os.environ["SITE13_IMAGE_DIR"]) / f"{os.environ['SITE13_IMAGE_PREFIX']}_{tile}.dat"
    mask = Path(os.environ["SITE13_MASK_DIR"]) / os.environ["SITE13_MASK_PATTERN"].format(tile=tile)
    with rasterio.open(image) as img, rasterio.open(mask) as ref:
        if img.shape != (tile_size, tile_size) or img.count != bands or ref.count != 1:
            raise ValueError(f"Tile {tile}: expected {tile_size}x{tile_size} predictor with {bands} bands and a single-band mask.")
        if (img.shape != ref.shape or img.crs is None or img.crs != ref.crs
                or not img.transform.almost_equals(ref.transform)):
            raise ValueError(f"Tile {tile}: predictor/reference geometry differs.")
        if crs is not None and crs != img.crs:
            raise ValueError("All site-13 tiles must use the same CRS.")
        crs = img.crs
        bounds[tile] = img.bounds
        labels = np.unique(ref.read(1))
        if not set(labels).issubset({-1, 0, 1, 2}) or not np.any(labels >= 0):
            raise ValueError(f"Tile {tile}: invalid or empty labels {labels}; expected -1/0/1/2.")
    sources[tile] = (image, mask)
for left, left_ids in splits.items():
    for right, right_ids in splits.items():
        if left >= right:
            continue
        for a in left_ids:
            for b in right_ids:
                x, y = bounds[a], bounds[b]
                if min(x.right, y.right) - max(x.left, y.left) > 1e-6 and min(x.top, y.top) - max(x.bottom, y.bottom) > 1e-6:
                    raise ValueError(f"Spatial overlap across {left}/{right}: tiles {a} and {b}.")

# Validate every model tensor before the trainer's shape-compatible transfer load.
# Isolate config-created augmentation directories even in precheck mode.
with tempfile.TemporaryDirectory(prefix="site13_precheck_") as scratch:
    original_aug = os.environ["AUG_DIR_OVERRIDE"]
    os.environ["AUG_DIR_OVERRIDE"] = scratch
    from model.unet_module import UNetModule
    model = UNetModule()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.model.load_state_dict(
        {key.removeprefix("model."): value for key, value in state.items() if key.startswith("model.")},
        strict=True,
    )
    os.environ["AUG_DIR_OVERRIDE"] = original_aug
del model, state
print(f"Site-1 checkpoint strictly verified: {checkpoint}")
print(f"Site-13 parent-tile split: {splits}")
print("Exploratory fine-tuning: these five tiles were previously used for external evaluation.")
if os.environ["PRECHECK_ONLY"] == "1":
    print("Precheck passed; no patch export or training.")
    raise SystemExit(0)

from dataset.export_nonoverlap_pairs import export_nonoverlap_pair_grid

split_dir = Path(os.environ["EXPLICIT_SPLIT_DIR"])
split_dir.mkdir(parents=True)
for split, tiles in splits.items():
    lines = ["tile_id\tx\ty\timage_name\n"]
    for tile in tiles:
        image, mask = sources[tile]
        patches = export_nonoverlap_pair_grid(
            str(image), str(mask),
            os.environ["IMAGE_FOLDER_OVERRIDE"], os.environ["MASK_FOLDER_OVERRIDE"],
            size=patch_size, overlap=int(os.environ["SITE13_PATCH_OVERLAP"]),
            image_driver="ENVI", fail_on_padding=True,
        )
        if len(patches) != 9:
            raise ValueError(f"Tile {tile}: expected nine {patch_size}px patches, got {len(patches)}")
        for patch in patches:
            with rasterio.open(patch[5]) as img, rasterio.open(patch[6], "r+") as ref:
                invalid = (img.read_masks() == 0).any(axis=0)
                labels = ref.read(1)
                excluded = int((invalid & (labels >= 0)).sum())
                labels[invalid] = -1
                ref.write(labels, 1)
            if excluded:
                print(f"{Path(patch[6]).name}: ignoring {excluded} labelled predictor-NoData pixels.")
            lines.append(f"{tile}\t0\t0\t{Path(patch[5]).name}\n")
    (split_dir / f"block_0_{split}_tiles.txt").write_text("".join(lines))
provenance = {
    "protocol": "exploratory_site13_finetuning", "parent_tile_splits": splits,
    "checkpoint": str(checkpoint.resolve()),
    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    "mask_sha256": {str(mask): hashlib.sha256(mask.read_bytes()).hexdigest() for _, mask in sources.values()},
    "settings": {key: value for key, value in os.environ.items() if key in {
        "SITE13_SENSOR", "SENSOR_PROFILE", "SPECTRAL_EMBED_DIM", "PATCH_SIZE",
        "SITE13_PATCH_OVERLAP", "NUM_EPOCHS", "CLASS_WEIGHTS",
        "USE_AUGMENTED_DATA", "USE_ONE_CYCLE", "USE_AMP",
    } or key.startswith("STAGE2_")},
}
(root / "protocol.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(f"Prepared {SITE13_SENSOR_LABEL}: 18 training, 9 validation and 18 test {patch_size}px patches, disjoint by parent tile.")
PY
if [[ "${PRECHECK_ONLY}" == "1" || "${RUN_TRAIN}" == "0" ]]; then
  exit 0
fi
"${ENV_PYTHON}" phase_3_models/unet_site_models/main_site_specific_models.py \
  2>&1 | tee "${OUTPUT_ROOT}/training.log"
exit 0
