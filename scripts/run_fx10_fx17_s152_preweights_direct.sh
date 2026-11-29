#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

data_root="${DATA_ROOT:-$(dirname "${FVC_ROOT_DATA}")}"
if [[ -n "${SITE_ROOT:-}" ]]; then
  site_root="${SITE_ROOT}"
  output_root="${OUTPUT_ROOT:-${site_root}/outputs_ecosystems/medium}"
  flat_data_layout=0
elif [[ -d "${data_root}/predictors" && -d "${data_root}/masks" && -d "${data_root}/checkpoints" ]]; then
  site_root="${data_root}"
  output_root="${OUTPUT_ROOT:-${data_root}/checkpoints}"
  flat_data_layout=1
else
  site_root="${FVC_SITE_SITE1}"
  output_root="${OUTPUT_ROOT:-${site_root}/outputs_ecosystems/medium}"
  flat_data_layout=0
fi
preweights_experiment="${PREWEIGHTS_EXPERIMENT:-matched_source}"
preweights_target="${PREWEIGHTS_TARGET:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
default_pretrained_load_exclude_prefixes="spectral_adapter,spectral_transformer,model.spectral_adapter,model.spectral_transformer"
default_pretrained_freeze_exclude_prefixes="spectral_adapter,spectral_transformer,model.spectral_adapter,model.spectral_transformer"

choose_existing_path() {
  local default_path="$1"
  shift
  local candidate
  if [[ -e "${default_path}" ]]; then
    printf '%s\n' "${default_path}"
    return 0
  fi
  for candidate in "$@"; do
    if [[ -e "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  printf '%s\n' "${default_path}"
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

hyspec_image_dir() {
  local folder="$1"
  if [[ "${flat_data_layout}" -eq 1 ]]; then
    printf '%s\n' "${data_root}/predictors/hyspec/${folder}"
  else
    printf '%s\n' "${site_root}/inputs/predictors/${folder}"
  fi
}

hyspec_mask_dir() {
  local folder="$1"
  if [[ "${flat_data_layout}" -eq 1 ]]; then
    printf '%s\n' "${data_root}/masks/hyspec/raw/fvc_class/${folder}"
  else
    printf '%s\n' "${site_root}/inputs/masks/${folder}"
  fi
}

case "${preweights_target}" in
  fx10_fx17_aug_spectral_weights_s224|spectral_weights_s224|s224_spectral_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_aug_spectral_weights_s224"
    target_aug_dir="${output_root}/FX10_FX17_aug_s224/aug"
    target_image_dir="$(hyspec_image_dir "FX10_FX17_subset_envi_224_crop304")"
    target_mask_dir="$(hyspec_mask_dir "downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304")"
    target_sensor_profile="fx10_fx17_aug_spectral_weights"
    target_patch_size="224"
    target_use_spectral_transformer="0"
    ;;
  fx10_fx17_aug_spec_transformer_weights_s152|spec_transformer_weights_s152|s152_spec_transformer_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_aug_spec_transformer_weights_s152"
    target_aug_dir="${output_root}/FX10_FX17_aug_s152/aug"
    target_image_dir="$(hyspec_image_dir "FX10_FX17_subset_envi_152_crop304_ov76")"
    target_mask_dir="$(hyspec_mask_dir "downsample_10cm_mode_fx10_fx17_from_5cm_152_crop304_ov76")"
    target_sensor_profile="fx10_fx17_aug_spec_transformer_weights"
    target_patch_size="0"
    target_use_spectral_transformer="1"
    ;;
  fx10_fx17_215_trim_aug_spec_transformer_weights_s152|215_trim_spec_transformer_weights_s152|s152_215_trim_spec_transformer_weights)
    target_checkpoint_base="${output_root}/FX10_FX17_215_trim_aug_spec_transformer_weights_s152"
    target_aug_dir="${output_root}/FX10_FX17_215_trim_aug_s152/aug"
    target_image_dir="$(hyspec_image_dir "FX10_FX17_215_trim_envi_152_crop304_ov76")"
    target_mask_dir="$(hyspec_mask_dir "downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76")"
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
    default_pretrained_weights_path="$(choose_existing_path "${output_root}/MICA_aug_spec_transformer_weights_s304_crop608" "${output_root}/MICA_aug_spec_transformer_weights_s304_crop608_robust")"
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
    default_pretrained_weights_path="$(choose_existing_path "${output_root}/MICA_aug_spec_transformer_weights_s304_crop608" "${output_root}/MICA_aug_spec_transformer_weights_s304_crop608_robust")"
    default_freeze_pretrained_weights=1
    ;;
  stage2_unfrozen_from_frozen|second_stage|unfrozen_from_stage1|fine_tune_from_stage1)
    default_checkpoint_dir="${target_checkpoint_base}_stage2_unfrozen_from_frozen"
    default_pretrained_weights_path="${target_checkpoint_base}_preweights_mica_aug_spec_transformer_weights_frozen"
    default_freeze_pretrained_weights=0
    default_pretrained_load_exclude_prefixes=""
    default_pretrained_freeze_exclude_prefixes=""
    default_use_stage2_discriminative_lr=1
    ;;
  *)
    echo "Unsupported PREWEIGHTS_EXPERIMENT=${preweights_experiment}" >&2
    echo "Use matched_source, transformer_source, transformer_weights_source, transformer_shadow_aug_source, transformer_source_frozen, transformer_weights_source_frozen, or stage2_unfrozen_from_frozen." >&2
    exit 1
    ;;
esac

checkpoint_dir="${PREWEIGHTS_CHECKPOINT_DIR:-${default_checkpoint_dir}}"
aug_dir="${AUG_DIR:-${target_aug_dir}}"
pretrained_weights_path="${PRETRAINED_WEIGHTS_PATH:-${default_pretrained_weights_path}}"
freeze_pretrained_weights="${FREEZE_PRETRAINED_WEIGHTS:-${default_freeze_pretrained_weights:-0}}"
patch_size="${PREWEIGHTS_PATCH_SIZE:-${target_patch_size}}"
use_spectral_transformer="${USE_SPECTRAL_TRANSFORMER:-${target_use_spectral_transformer}}"
spectral_embed_dim="${SPECTRAL_EMBED_DIM:-64}"
pretrained_load_exclude_prefixes="${PRETRAINED_LOAD_EXCLUDE_PREFIXES-${default_pretrained_load_exclude_prefixes}}"
pretrained_freeze_exclude_prefixes="${PRETRAINED_FREEZE_EXCLUDE_PREFIXES-${default_pretrained_freeze_exclude_prefixes}}"
mp_start_method="${PREWEIGHTS_MP_START_METHOD:-spawn}"
target_image_dir="${IMAGE_FOLDER_OVERRIDE:-${target_image_dir}}"
target_mask_dir="${MASK_FOLDER_OVERRIDE:-${target_mask_dir}}"
train_only_tile_ids="${TRAIN_ONLY_TILE_IDS:-}"
train_only_tile_ids_file="${TRAIN_ONLY_TILE_IDS_FILE:-}"
precheck_only="${PRECHECK_ONLY:-0}"
use_stage2_discriminative_lr="${USE_STAGE2_DISCRIMINATIVE_LR:-${default_use_stage2_discriminative_lr:-0}}"
stage2_adapter_lr="${STAGE2_ADAPTER_LR:-1e-4}"
stage2_transformer_lr="${STAGE2_TRANSFORMER_LR:-5e-5}"
stage2_encoder_lr="${STAGE2_ENCODER_LR:-1e-5}"
stage2_decoder_lr="${STAGE2_DECODER_LR:-5e-5}"
stage2_segmentation_head_lr="${STAGE2_SEGMENTATION_HEAD_LR:-5e-5}"
stage2_other_lr="${STAGE2_OTHER_LR:-${LEARNING_RATE:-1e-4}}"
weight_decay="${WEIGHT_DECAY:-1e-4}"

if [[ -z "${PREWEIGHTS_CHECKPOINT_DIR:-}" && "${preweights_experiment}" == "stage2_unfrozen_from_frozen" && "${use_stage2_discriminative_lr}" == "1" ]]; then
  checkpoint_dir="${target_checkpoint_base}_stage2_discriminative_lr_from_frozen"
fi

if [[ -z "${PRETRAINED_WEIGHTS_PATH:-}" && "${preweights_experiment}" != stage2_* && -d "${pretrained_weights_path}" ]]; then
  pretrained_weights_path="$(latest_checkpoint_in_dir "${pretrained_weights_path}" || printf '%s\n' "${pretrained_weights_path}")"
fi

run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
log_dir="${LOG_DIR:-${repo_root}/logs/sensor_profile_runs/${preweights_target}_preweights_${preweights_experiment}_${run_stamp}}"
mkdir -p "${log_dir}"

env_python="${ENV_PYTHON:-/opt/conda/bin/python}"
env_lib_dir="${ENV_LIB_DIR:-/opt/conda/lib}"
export LD_LIBRARY_PATH="${env_lib_dir}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${repo_root}:${PYTHONPATH:-}"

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

require_pretrained_weights_path() {
  local path="$1"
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
    echo "Pretrained weights directory exists but has no block_*_epoch_*.pth checkpoints: ${path}" >&2
    exit 1
  fi

  echo "Missing pretrained weights path: ${path}" >&2
  exit 1
}

preflight_checks() {
  require_nonempty_dir "${target_image_dir}" "image folder" "*.dat"
  require_nonempty_dir "${target_mask_dir}" "mask folder" "*.tif"
  require_pretrained_weights_path "${pretrained_weights_path}"
  if [[ -n "${train_only_tile_ids_file}" && ! -f "${train_only_tile_ids_file}" ]]; then
    echo "Missing train-only tile IDs file: ${train_only_tile_ids_file}" >&2
    exit 1
  fi
  mkdir -p "${checkpoint_dir}" "${aug_dir}" "${log_dir}"
}

if [[ ! -x "${env_python}" ]]; then
  echo "Python interpreter not found: ${env_python}" >&2
  exit 1
fi

preflight_checks

echo "Preweights experiment: ${preweights_experiment}"
echo "Preweights target: ${preweights_target}"
echo "Target sensor profile: ${target_sensor_profile}"
echo "Target runtime PATCH_SIZE: ${patch_size}"
echo "Use spectral transformer: ${use_spectral_transformer}"
echo "Spectral embed dim: ${spectral_embed_dim}"
echo "Pretrained weights path: ${pretrained_weights_path}"
echo "Checkpoint output dir: ${checkpoint_dir}"
echo "Augmentation dir: ${aug_dir}"
echo "Freeze pretrained weights: ${freeze_pretrained_weights}"
echo "Pretrained load exclusions: ${pretrained_load_exclude_prefixes}"
echo "Use stage-2 discriminative LR: ${use_stage2_discriminative_lr}"
if [[ "${use_stage2_discriminative_lr}" == "1" ]]; then
  echo "Stage-2 LRs: adapter=${stage2_adapter_lr}, transformer=${stage2_transformer_lr}, encoder=${stage2_encoder_lr}, decoder=${stage2_decoder_lr}, segmentation_head=${stage2_segmentation_head_lr}, other=${stage2_other_lr}"
fi
echo "Weight decay: ${weight_decay}"
echo "Multiprocessing start method: ${mp_start_method}"
echo "Train-only tile IDs: ${train_only_tile_ids:-none}"
echo "Train-only tile IDs file: ${train_only_tile_ids_file:-none}"

if [[ "${precheck_only}" == "1" ]]; then
  echo "PRECHECK_ONLY=1; exiting before training."
  exit 0
fi

env \
  PYTHONUNBUFFERED=1 \
  ENABLE_FAULTHANDLER=1 \
  FAULT_LOG="${log_dir}/${preweights_target}_preweights.fault.log" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  MP_START_METHOD="${mp_start_method}" \
  TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}" \
  AUTO_EVAL_SINGLE_PROCESS="${AUTO_EVAL_SINGLE_PROCESS:-1}" \
  USE_ONE_CYCLE=1 \
  USE_STAGE2_DISCRIMINATIVE_LR="${use_stage2_discriminative_lr}" \
  STAGE2_ADAPTER_LR="${stage2_adapter_lr}" \
  STAGE2_TRANSFORMER_LR="${stage2_transformer_lr}" \
  STAGE2_ENCODER_LR="${stage2_encoder_lr}" \
  STAGE2_DECODER_LR="${stage2_decoder_lr}" \
  STAGE2_SEGMENTATION_HEAD_LR="${stage2_segmentation_head_lr}" \
  STAGE2_OTHER_LR="${stage2_other_lr}" \
  WEIGHT_DECAY="${weight_decay}" \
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
  TRAIN_ONLY_TILE_IDS="${train_only_tile_ids}" \
  TRAIN_ONLY_TILE_IDS_FILE="${train_only_tile_ids_file}" \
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
  SPECTRAL_EMBED_DIM="${spectral_embed_dim}" \
  CLASS_WEIGHTS="${CLASS_WEIGHTS:-1,2,1}" \
  PRETRAINED_WEIGHTS_PATH="${pretrained_weights_path}" \
  PRETRAINED_WEIGHTS_REQUIRED="${PRETRAINED_WEIGHTS_REQUIRED:-1}" \
  PRETRAINED_LOAD_EXCLUDE_PREFIXES="${pretrained_load_exclude_prefixes}" \
  PRETRAINED_FREEZE_EXCLUDE_PREFIXES="${pretrained_freeze_exclude_prefixes}" \
  FREEZE_PRETRAINED_WEIGHTS="${freeze_pretrained_weights}" \
  "${env_python}" phase_3_models/unet_site_models/main_site_specific_models.py \
  2>&1 | tee "${log_dir}/${preweights_target}_preweights.log"