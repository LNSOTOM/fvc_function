#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

# Site-13 few-shot mode (no source-site retraining):
#   E4_MODE=site13_finetune PRECHECK_ONLY=1 bash scripts/run_e4_hsi_transfer.sh
#   E4_MODE=site13_finetune bash scripts/run_e4_hsi_transfer.sh
#   MICA: scripts/run_site13_mica_finetune.sh
# Two training tiles + one validation tile form the three-tile adaptation budget;
# two other tiles are held out. All five were evaluated previously, so this is
# exploratory adaptation, not a new blind external test. E4_MODE=e4 is unchanged.
case "${E4_MODE:-e4}" in
  e4) ;;
  site13_finetune)
    data_model_root="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
    export SITE13_IMAGE_DIR="${SITE13_IMAGE_DIR:-${data_model_root}/predictors/site2_SASMDD0013/hyspec/FX10_FX17_215_trim_envi_304px}"
    export SITE13_MASK_DIR="${SITE13_MASK_DIR:-${data_model_root}/annotation_site2_SASMDD0013/composites_hyspec_10cm/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304}"
    export OUTPUT_ROOT="${OUTPUT_ROOT:-${data_model_root}/outputs_ecosystems/medium/site13_m5_s152_finetune}"
    export PRETRAINED_WEIGHTS_PATH="${PRETRAINED_WEIGHTS_PATH:-${data_model_root}/outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/block_1_epoch_67.pth}"
    # Geographic north-to-south order, without using model scores.
    export SITE13_TRAIN_IDS="${SITE13_TRAIN_IDS:-2,4}"
    export SITE13_VAL_IDS="${SITE13_VAL_IDS:-7}"
    export SITE13_TEST_IDS="${SITE13_TEST_IDS:-8,15}"
    export PRECHECK_ONLY="${PRECHECK_ONLY:-0}" RUN_TRAIN="${RUN_TRAIN:-1}"
    export SENSOR_PROFILE="${SENSOR_PROFILE:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
    export MODEL_ARCHITECTURE=unet MODEL_VARIANT=""
    export SPECTRAL_EXPERIMENT_MODE=enhanced USE_SPECTRAL_TRANSFORMER=1
    export FVC_DETECTED_CHANNELS=296 FVC_OUT_CHANNELS=3 BAND_OPTION=all
    export PATCH_SIZE=152 NUM_BLOCKS=1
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
    image = Path(os.environ["SITE13_IMAGE_DIR"]) / f"tiles_hyperspectral_{tile}.dat"
    mask = Path(os.environ["SITE13_MASK_DIR"]) / f"mask_tiles_hyperspectral_{tile}.tif"
    with rasterio.open(image) as img, rasterio.open(mask) as ref:
        if img.shape != (304, 304) or img.count != 296 or ref.count != 1:
            raise ValueError(f"Tile {tile}: expected 304x304 predictor with 296 bands and a single-band mask.")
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
            size=152, overlap=76, image_driver="ENVI", fail_on_padding=True,
        )
        if len(patches) != 9:
            raise ValueError(f"Tile {tile}: expected nine 152px patches, got {len(patches)}")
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
        "SENSOR_PROFILE", "SPECTRAL_EMBED_DIM", "NUM_EPOCHS", "CLASS_WEIGHTS",
        "USE_AUGMENTED_DATA", "USE_ONE_CYCLE", "USE_AMP",
    } or key.startswith("STAGE2_")},
}
(root / "protocol.json").write_text(json.dumps(provenance, indent=2) + "\n")
print("Prepared 18 training, 9 validation and 18 test patches, disjoint by parent tile.")
PY
    if [[ "${PRECHECK_ONLY}" == "1" || "${RUN_TRAIN}" == "0" ]]; then
      exit 0
    fi
    "${ENV_PYTHON}" phase_3_models/unet_site_models/main_site_specific_models.py \
      2>&1 | tee "${OUTPUT_ROOT}/training.log"
    exit 0
    ;;
  *)
    echo "E4_MODE must be e4 or site13_finetune." >&2
    exit 1
    ;;
esac

data_root="${DATA_ROOT:-$(dirname "${FVC_ROOT_DATA}")}"
site_root="${SITE_ROOT:-${FVC_SITE_SITE1}}"
output_root="${OUTPUT_ROOT:-${site_root}/outputs_ecosystems/checkpoints}"
medium_output_root="${MEDIUM_OUTPUT_ROOT:-${site_root}/outputs_ecosystems/medium}"

experiment_prefix="${E4_EXPERIMENT_PREFIX:-FX10_FX17_215_trim_aug_spec_transformer_weights_s152_E4}"
mica_body_path="${MICA_BODY_PATH:-${medium_output_root}/MICA_aug_spec_transformer_weights_s304_crop608}"

source_image_dir="${SOURCE_IMAGE_DIR:-${site_root}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_subset_envi_152_crop304_ov76}"
source_mask_dir="${SOURCE_MASK_DIR:-${site_root}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_152_crop304_ov76}"
source_sensor_profile="${SOURCE_SENSOR_PROFILE:-fx10_fx17_aug_spec_transformer_weights}"
source_aug_dir="${SOURCE_AUG_DIR:-${medium_output_root}/FX10_FX17_aug_s152/aug}"
source_patch_size="${SOURCE_PATCH_SIZE:-0}"

target_image_dir="${TARGET_IMAGE_DIR:-${site_root}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
target_mask_dir="${TARGET_MASK_DIR:-${site_root}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"
target_sensor_profile="${TARGET_SENSOR_PROFILE:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
target_aug_dir="${TARGET_AUG_DIR:-${medium_output_root}/FX10_FX17_215_trim_aug_s152/aug}"
target_patch_size="${TARGET_PATCH_SIZE:-0}"

warmup_epochs="${E4_WARMUP_EPOCHS:-20}"
source_epochs="${E4_SOURCE_EPOCHS:-120}"
target_epochs="${E4_TARGET_EPOCHS:-120}"
spectral_embed_dim="${SPECTRAL_EMBED_DIM:-64}"
use_spectral_transformer="${USE_SPECTRAL_TRANSFORMER:-1}"
class_weights="${CLASS_WEIGHTS:-1,2,1}"
precheck_only="${PRECHECK_ONLY:-0}"

warmup_checkpoint_dir="${E4_WARMUP_CHECKPOINT_DIR:-${output_root}/${experiment_prefix}_stage1_warmup_source_hsi_from_mica_body}"
source_checkpoint_dir="${E4_SOURCE_CHECKPOINT_DIR:-${output_root}/${experiment_prefix}_stage2_source_hsi_full}"
target_checkpoint_dir="${E4_TARGET_CHECKPOINT_DIR:-${output_root}/${experiment_prefix}_stage3_target_hsi_discriminative}"

env_python="${ENV_PYTHON:-${PYTHON_BIN}}"
env_lib_dir="${ENV_LIB_DIR:-$(dirname "$(dirname "${PYTHON_BIN}")")/lib}"
export LD_LIBRARY_PATH="${env_lib_dir}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${repo_root}:${PYTHONPATH:-}"

run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
log_dir="${LOG_DIR:-${repo_root}/logs/sensor_profile_runs/${experiment_prefix}_${run_stamp}}"
mkdir -p "${log_dir}" "${output_root}"

require_nonempty_dir() {
  local path="$1"
  local label="$2"
  local pattern="$3"
  local matches=()
  shopt -s nullglob
  matches=("${path}"/${pattern})
  shopt -u nullglob

  if [[ ! -d "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "${label} exists but has no ${pattern} entries: ${path}" >&2
    exit 1
  fi
}

require_checkpoint_source() {
  local path="$1"
  local label="$2"
  local matches=()

  if [[ -f "${path}" ]]; then
    return 0
  fi
  if [[ -d "${path}" ]]; then
    shopt -s nullglob
    matches=("${path}"/block_*_epoch_*.pth)
    shopt -u nullglob
    if [[ ${#matches[@]} -gt 0 ]]; then
      return 0
    fi
  fi
  echo "Missing ${label} checkpoint source or no block_*_epoch_*.pth files: ${path}" >&2
  exit 1
}

latest_checkpoint_in_dir() {
  local checkpoint_path="$1"
  local latest=""
  if [[ ! -d "${checkpoint_path}" ]]; then
    return 1
  fi
  latest="$({ find "${checkpoint_path}" -maxdepth 1 -type f -name 'block_*_epoch_*.pth' -printf '%f\t%p\n' 2>/dev/null || true; } \
    | sort -t$'\t' -k1,1V \
    | tail -n 1 \
    | cut -f2-)"
  if [[ -n "${latest}" ]]; then
    printf '%s\n' "${latest}"
    return 0
  fi
  return 1
}

resolve_checkpoint_source() {
  local path="$1"
  if [[ -f "${path}" ]]; then
    printf '%s\n' "${path}"
    return 0
  fi
  latest_checkpoint_in_dir "${path}"
}

preflight_checks() {
  if [[ ! -x "${env_python}" ]]; then
    echo "Python interpreter not found: ${env_python}" >&2
    exit 1
  fi

  require_nonempty_dir "${source_image_dir}" "source image folder" "*.dat"
  require_nonempty_dir "${source_mask_dir}" "source mask folder" "*.tif"
  require_nonempty_dir "${target_image_dir}" "target image folder" "*.dat"
  require_nonempty_dir "${target_mask_dir}" "target mask folder" "*.tif"
  require_checkpoint_source "${mica_body_path}" "MICA semantic body"
  mkdir -p "${log_dir}" "${output_root}" "${source_aug_dir}" "${target_aug_dir}"
}

mica_body_path="$(resolve_checkpoint_source "${mica_body_path}")"

run_stage() {
  local stage_name="$1"
  local checkpoint_dir="$2"
  local pretrained_path="$3"
  local freeze_pretrained="$4"
  local image_dir="$5"
  local mask_dir="$6"
  local aug_dir="$7"
  local sensor_profile="$8"
  local patch_size="$9"
  local num_epochs="${10}"
  local load_exclude_prefixes="${11}"
  local freeze_exclude_prefixes="${12}"
  local use_discriminative_lr="${13}"

  mkdir -p "${checkpoint_dir}" "${aug_dir}"
  echo "=== E4 ${stage_name} ==="
  echo "Checkpoint dir: ${checkpoint_dir}"
  echo "Pretrained path: ${pretrained_path}"
  echo "Freeze pretrained: ${freeze_pretrained}"
  echo "Image dir: ${image_dir}"
  echo "Mask dir: ${mask_dir}"
  echo "Augmentation dir: ${aug_dir}"
  echo "Sensor profile: ${sensor_profile}"
  echo "Epochs: ${num_epochs}"
  echo "Discriminative LR: ${use_discriminative_lr}"

  env \
    PYTHONUNBUFFERED=1 \
    ENABLE_FAULTHANDLER=1 \
    FAULT_LOG="${log_dir}/${stage_name}.fault.log" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    MP_START_METHOD="${MP_START_METHOD:-forkserver}" \
    TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}" \
    AUTO_EVAL_SINGLE_PROCESS="${AUTO_EVAL_SINGLE_PROCESS:-1}" \
    USE_ONE_CYCLE="${USE_ONE_CYCLE:-1}" \
    ONE_CYCLE_MAX_LR="${ONE_CYCLE_MAX_LR:-optimizer}" \
    AUTO_BALANCE_BLOCKS="${AUTO_BALANCE_BLOCKS:-1}" \
    BLOCK_BALANCE_MAX_DIFF="${BLOCK_BALANCE_MAX_DIFF:-1}" \
    PATCH_SIZE="${patch_size}" \
    NUM_EPOCHS="${num_epochs}" \
    USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE:-1}" \
    DISABLE_SUBSAMPLING="${DISABLE_SUBSAMPLING:-1}" \
    GROUP_SPLIT_BY_TILE_ID="${GROUP_SPLIT_BY_TILE_ID:-1}" \
    FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-8}" \
    FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-3}" \
    FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-3}" \
    SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
    USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA:-1}" \
    AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY="${AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY:-0}" \
    AUG_DIR_OVERRIDE="${aug_dir}" \
    REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-1}" \
    IMAGE_FOLDER_OVERRIDE="${image_dir}" \
    MASK_FOLDER_OVERRIDE="${mask_dir}" \
    SENSOR_PROFILE="${sensor_profile}" \
    CHECKPOINT_DIR_OVERRIDE="${checkpoint_dir}" \
    REGENERATE_AUG="${REGENERATE_AUG:-0}" \
    SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-enhanced}" \
    USE_SPECTRAL_TRANSFORMER="${use_spectral_transformer}" \
    SPECTRAL_EMBED_DIM="${spectral_embed_dim}" \
    CLASS_WEIGHTS="${class_weights}" \
    PRETRAINED_WEIGHTS_PATH="${pretrained_path}" \
    PRETRAINED_WEIGHTS_REQUIRED="${PRETRAINED_WEIGHTS_REQUIRED:-1}" \
    PRETRAINED_LOAD_EXCLUDE_PREFIXES="${load_exclude_prefixes}" \
    PRETRAINED_FREEZE_EXCLUDE_PREFIXES="${freeze_exclude_prefixes}" \
    FREEZE_PRETRAINED_WEIGHTS="${freeze_pretrained}" \
    USE_STAGE2_DISCRIMINATIVE_LR="${use_discriminative_lr}" \
    STAGE2_ADAPTER_LR="${STAGE2_ADAPTER_LR:-1e-4}" \
    STAGE2_TRANSFORMER_LR="${STAGE2_TRANSFORMER_LR:-5e-5}" \
    STAGE2_ENCODER_LR="${STAGE2_ENCODER_LR:-1e-5}" \
    STAGE2_DECODER_LR="${STAGE2_DECODER_LR:-5e-5}" \
    STAGE2_SEGMENTATION_HEAD_LR="${STAGE2_SEGMENTATION_HEAD_LR:-5e-5}" \
    STAGE2_OTHER_LR="${STAGE2_OTHER_LR:-1e-4}" \
    "${env_python}" phase_3_models/unet_site_models/main_site_specific_models.py \
    2>&1 | tee "${log_dir}/${stage_name}.log"
}

preflight_checks

echo "E4 experiment prefix: ${experiment_prefix}"
echo "Source sensor profile: ${source_sensor_profile}"
echo "Source image dir: ${source_image_dir}"
echo "Source mask dir: ${source_mask_dir}"
echo "Source augmentation dir: ${source_aug_dir}"
echo "Target sensor profile: ${target_sensor_profile}"
echo "Target image dir: ${target_image_dir}"
echo "Target mask dir: ${target_mask_dir}"
echo "Target augmentation dir: ${target_aug_dir}"
echo "MICA semantic body: ${mica_body_path}"
echo "Warm-up checkpoint dir: ${warmup_checkpoint_dir}"
echo "Source checkpoint dir: ${source_checkpoint_dir}"
echo "Target checkpoint dir: ${target_checkpoint_dir}"
echo "Logs: ${log_dir}"

if [[ "${precheck_only}" == "1" ]]; then
  echo "PRECHECK_ONLY=1; exiting before training."
  exit 0
fi

run_stage \
  "stage1_warmup_source_hsi_from_mica_body" \
  "${warmup_checkpoint_dir}" \
  "${mica_body_path}" \
  "1" \
  "${source_image_dir}" \
  "${source_mask_dir}" \
  "${source_aug_dir}" \
  "${source_sensor_profile}" \
  "${source_patch_size}" \
  "${warmup_epochs}" \
  "model.spectral_adapter,model.spectral_transformer" \
  "model.spectral_adapter,model.spectral_transformer" \
  "0"

run_stage \
  "stage2_source_hsi_full" \
  "${source_checkpoint_dir}" \
  "${warmup_checkpoint_dir}" \
  "0" \
  "${source_image_dir}" \
  "${source_mask_dir}" \
  "${source_aug_dir}" \
  "${source_sensor_profile}" \
  "${source_patch_size}" \
  "${source_epochs}" \
  "${E4_SOURCE_LOAD_EXCLUDE_PREFIXES:-}" \
  "${E4_SOURCE_FREEZE_EXCLUDE_PREFIXES:-}" \
  "${E4_SOURCE_USE_DISCRIMINATIVE_LR:-1}"

run_stage \
  "stage3_target_hsi_discriminative" \
  "${target_checkpoint_dir}" \
  "${source_checkpoint_dir}" \
  "0" \
  "${target_image_dir}" \
  "${target_mask_dir}" \
  "${target_aug_dir}" \
  "${target_sensor_profile}" \
  "${target_patch_size}" \
  "${target_epochs}" \
  "${E4_TARGET_LOAD_EXCLUDE_PREFIXES:-}" \
  "${E4_TARGET_FREEZE_EXCLUDE_PREFIXES:-}" \
  "1"

echo "E4 complete. Outputs:"
echo "  Warm-up: ${warmup_checkpoint_dir}"
echo "  Source HSI full: ${source_checkpoint_dir}"
echo "  Target HSI fine-tune: ${target_checkpoint_dir}"
echo "  Logs: ${log_dir}"