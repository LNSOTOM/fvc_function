#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

data_root="${DATA_ROOT:-$(dirname "${FVC_ROOT_DATA}")}"
site_root="${SITE_ROOT:-${FVC_SITE_SITE1}}"
output_root="${site_root}/outputs_ecosystems/medium"
preweights_experiment="${PREWEIGHTS_EXPERIMENT:-matched_source}"
preweights_target="${PREWEIGHTS_TARGET:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"

case "${preweights_target}" in
  fx10_fx17_aug_spectral_weights_s224|spectral_weights_s224|s224_spectral_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_aug_spectral_weights_s224"
    target_aug_dir="${output_root}/FX10_FX17_aug_s224/aug"
    target_image_dir="${site_root}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304"
    target_mask_dir="${site_root}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304"
    target_sensor_profile="fx10_fx17_aug_spectral_weights"
    target_patch_size="224"
    target_use_spectral_transformer="0"
    ;;
  fx10_fx17_aug_spec_transformer_weights_s152|spec_transformer_weights_s152|s152_spec_transformer_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_aug_spec_transformer_weights_s152"
    target_aug_dir="${output_root}/FX10_FX17_aug_s152/aug"
    target_image_dir="${site_root}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_subset_envi_152_crop304_ov76"
    target_mask_dir="${site_root}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_152_crop304_ov76"
    target_sensor_profile="fx10_fx17_aug_spec_transformer_weights"
    target_patch_size="0"
    target_use_spectral_transformer="1"
    ;;
  fx10_fx17_215_trim_aug_spec_transformer_weights_s152|215_trim_spec_transformer_weights_s152|s152_215_trim_spec_transformer_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_215_trim_aug_spec_transformer_weights_s152"
    target_aug_dir="${output_root}/FX10_FX17_215_trim_aug_s152/aug"
    target_image_dir="${site_root}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76"
    target_mask_dir="${site_root}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76"
    target_sensor_profile="fx10_fx17_215_trim_aug_spec_transformer_weights_s152"
    target_patch_size="0"
    target_use_spectral_transformer="1"
    ;;
  *)
    echo "Unsupported PREWEIGHTS_TARGET=${preweights_target}" >&2
    echo "Use fx10_fx17_215_trim_aug_spec_transformer_weights_s152, fx10_fx17_aug_spec_transformer_weights_s152, or fx10_fx17_aug_spectral_weights_s224." >&2
    exit 1
    ;;
esac

case "${preweights_experiment}" in
  matched_source|matched|mica_spectral_weights)
    default_checkpoint_dir="${target_checkpoint_base}_preweights_mica_aug_spectral_weights"
    default_pretrained_weights_path="${output_root}/MICA_aug_spectral_weights_s304_crop608"
    ;;
  transformer_source|transformer|mica_spec_transformer|e5)
    default_checkpoint_dir="${target_checkpoint_base}_preweights"
    default_pretrained_weights_path="${output_root}/MICA_aug_spec_transformer_s304_crop608"
    ;;
  transformer_weights_source|transformer_weights|mica_spec_transformer_weights)
    default_checkpoint_dir="${target_checkpoint_base}_preweights_mica_aug_spec_transformer_weights"
    default_pretrained_weights_path="${output_root}/MICA_aug_spec_transformer_weights_s304_crop608"
    ;;
  transformer_shadow_aug_source|shadow_aug_transformer|mica_spec_transformer_shadow_aug)
    default_checkpoint_dir="${target_checkpoint_base}_preweights_mica_shadow_aug"
    default_pretrained_weights_path="${output_root}/MICA_aug_spec_transformer_s304_crop608_shadow_aug"
    ;;
  transformer_source_frozen|transformer_frozen|mica_spec_transformer_frozen|first_approach)
    default_checkpoint_dir="${target_checkpoint_base}_preweights_frozen"
    default_pretrained_weights_path="${output_root}/MICA_aug_spec_transformer_s304_crop608"
    default_freeze_pretrained_weights=1
    ;;
  transformer_weights_source_frozen|transformer_weights_frozen|mica_spec_transformer_weights_frozen)
    default_checkpoint_dir="${target_checkpoint_base}_preweights_mica_aug_spec_transformer_weights_frozen"
    default_pretrained_weights_path="${output_root}/MICA_aug_spec_transformer_weights_s304_crop608"
    default_freeze_pretrained_weights=1
    ;;
  *)
    echo "Unsupported PREWEIGHTS_EXPERIMENT=${preweights_experiment}" >&2
    echo "Use matched_source, transformer_source, transformer_weights_source, transformer_shadow_aug_source, transformer_source_frozen, or transformer_weights_source_frozen." >&2
    exit 1
    ;;
esac

checkpoint_dir="${PREWEIGHTS_CHECKPOINT_DIR:-${default_checkpoint_dir}}"
aug_dir="${AUG_DIR:-${target_aug_dir}}"
pretrained_weights_path="${PRETRAINED_WEIGHTS_PATH:-${default_pretrained_weights_path}}"
freeze_pretrained_weights="${FREEZE_PRETRAINED_WEIGHTS:-${default_freeze_pretrained_weights:-0}}"
patch_size="${PREWEIGHTS_PATCH_SIZE:-${target_patch_size}}"
use_spectral_transformer="${USE_SPECTRAL_TRANSFORMER:-${target_use_spectral_transformer}}"

run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
log_dir="${LOG_DIR:-${repo_root}/logs/sensor_profile_runs/${preweights_target}_preweights_${preweights_experiment}_${run_stamp}}"
mkdir -p "${log_dir}"

env_python="${ENV_PYTHON:-/opt/conda/bin/python}"
env_lib_dir="${ENV_LIB_DIR:-/opt/conda/lib}"
export LD_LIBRARY_PATH="${env_lib_dir}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${repo_root}:${PYTHONPATH:-}"

if [[ ! -x "${env_python}" ]]; then
  echo "Python interpreter not found: ${env_python}" >&2
  exit 1
fi

echo "Preweights experiment: ${preweights_experiment}"
echo "Preweights target: ${preweights_target}"
echo "Target sensor profile: ${target_sensor_profile}"
echo "Target runtime PATCH_SIZE: ${patch_size}"
echo "Use spectral transformer: ${use_spectral_transformer}"
echo "Pretrained weights path: ${pretrained_weights_path}"
echo "Checkpoint output dir: ${checkpoint_dir}"
echo "Augmentation dir: ${aug_dir}"
echo "Freeze pretrained weights: ${freeze_pretrained_weights}"

env \
  PYTHONUNBUFFERED=1 \
  ENABLE_FAULTHANDLER=1 \
  FAULT_LOG="${log_dir}/${preweights_target}_preweights.fault.log" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  MP_START_METHOD="${MP_START_METHOD:-forkserver}" \
  TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}" \
  AUTO_EVAL_SINGLE_PROCESS="${AUTO_EVAL_SINGLE_PROCESS:-1}" \
  USE_ONE_CYCLE=1 \
  AUTO_BALANCE_BLOCKS="${AUTO_BALANCE_BLOCKS:-1}" \
  BLOCK_BALANCE_MAX_DIFF="${BLOCK_BALANCE_MAX_DIFF:-1}" \
  PATCH_SIZE="${patch_size}" \
  NUM_EPOCHS="${NUM_EPOCHS:-120}" \
  USE_INT16_INPUT_STORAGE=1 \
  DISABLE_SUBSAMPLING=1 \
  GROUP_SPLIT_BY_TILE_ID=1 \
  FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-8}" \
  FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-3}" \
  FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-3}" \
  SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
  TRAIN_ONLY_TILE_IDS_FILE="${repo_root}/phase_3_models/unet_site_models/train_only_tiles.txt" \
  AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0 \
  USE_AUGMENTED_DATA=1 \
  AUG_DIR_OVERRIDE="${aug_dir}" \
  REUSE_EXISTING_AUG=1 \
  IMAGE_FOLDER_OVERRIDE="${target_image_dir}" \
  MASK_FOLDER_OVERRIDE="${target_mask_dir}" \
  SENSOR_PROFILE="${target_sensor_profile}" \
  CHECKPOINT_DIR_OVERRIDE="${checkpoint_dir}" \
  REGENERATE_AUG=0 \
  SPECTRAL_EXPERIMENT_MODE=enhanced \
  USE_SPECTRAL_TRANSFORMER="${use_spectral_transformer}" \
  CLASS_WEIGHTS="${CLASS_WEIGHTS:-1,2,1}" \
  PRETRAINED_WEIGHTS_PATH="${pretrained_weights_path}" \
  PRETRAINED_WEIGHTS_REQUIRED="${PRETRAINED_WEIGHTS_REQUIRED:-1}" \
  FREEZE_PRETRAINED_WEIGHTS="${freeze_pretrained_weights}" \
  "${env_python}" phase_3_models/unet_site_models/main_site_specific_models.py \
  2>&1 | tee "${log_dir}/${preweights_target}_preweights.log"