#!/usr/bin/env bash
# =============================================================================
# run_water_band_ablation.sh — water-absorption band-exclusion ablation
# =============================================================================
# Trains the combined FX10+FX17 (296-band) U-Net twice under identical
# experimental conditions:
#
#   Experiment A (baseline):  all 296 bands, including the interpolated
#                             atmospheric water-absorption wavelengths.
#   Experiment B (excluded):  bands with centre wavelengths inside
#                             WATER_BAND_RANGE_NM (default 1320.9–1419.62 nm)
#                             removed; remaining bands keep original order.
#
# Both experiments share: data split (SPLIT_RANDOM_SEED), labels, patch size,
# architecture/adapter settings, optimiser/scheduler, loss/class weights,
# batch size, epochs, early stopping, and augmentation settings. Only the
# spectral input differs; Experiment B trains a fresh input layer (no reuse
# of 296-band input weights).
#
# Usage:
#   PRECHECK_ONLY=1 bash scripts/run_water_band_ablation.sh   # validate paths
#   bash scripts/run_water_band_ablation.sh                   # run A then B
#   RUN_CASES=baseline bash scripts/run_water_band_ablation.sh
#   RUN_CASES=excluded bash scripts/run_water_band_ablation.sh
#   SEEDS="42,43,44" bash scripts/run_water_band_ablation.sh  # repeated runs
#
# Outputs (per case/seed): ${OUTPUT_ROOT}/<case>[_seed<seed>]/
#   checkpoints, best/final metrics, confusion matrices, and (Experiment B)
#   water_band_exclusion.json/.npz with the retained wavelength list.
# =============================================================================
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="${FVC_REPO_ROOT}"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
ENV_PYTHON="${ENV_PYTHON:-${PYTHON_BIN}}"
ENV_LIB_DIR="${ENV_LIB_DIR:-$(dirname "$(dirname "${ENV_PYTHON}")")/lib}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/water_band_ablation/${RUN_STAMP}}"

SITE1_ROOT="${SITE1_ROOT:-${FVC_SITE_SITE1}}"
if [[ ! -d "${SITE1_ROOT}/inputs" && -d "/mnt/i/calperumResearch/site1_1_DD0001" ]]; then
  SITE1_ROOT="/mnt/i/calperumResearch/site1_1_DD0001"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-${SITE1_ROOT}/outputs_ecosystems/medium}"

# 296-band combined FX10(10–215)+FX17(7–96) stack
IMAGE_DIR="${IMAGE_DIR:-${SITE1_ROOT}/inputs/predictors/tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
MASK_DIR="${MASK_DIR:-${SITE1_ROOT}/inputs/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"
SENSOR_PROFILE_NAME="${SENSOR_PROFILE_NAME:-fx10_fx17_215_trim_spectral_s152}"
NUM_EPOCHS_VALUE="${WATER_ABLATION_EPOCHS:-${NUM_EPOCHS:-120}}"
WATER_BAND_RANGE_NM_VALUE="${WATER_BAND_RANGE_NM:-1320.9,1419.62}"
SEEDS_VALUE="${SEEDS:-42}"
USE_SPECTRAL_TRANSFORMER_VALUE="${USE_SPECTRAL_TRANSFORMER:-0}"
CLASS_WEIGHTS_VALUE="${CLASS_WEIGHTS:-1,2,1}"

# Offline augmentation: generated once (full-band) into a shared pool during the
# first run, then reused by the second so A and B train on identical samples.
# Experiment B still drops the water bands at load time.
USE_AUGMENTED_DATA_VALUE="${USE_AUGMENTED_DATA:-0}"
AUG_POOL_DIR="${AUG_POOL_DIR:-${OUTPUT_ROOT}/FX10_FX17_water_ablation_aug_s152/aug}"
AUG_DIR_OVERRIDE_VALUE=""
if [[ "${USE_AUGMENTED_DATA_VALUE}" == "1" ]]; then
  AUG_DIR_OVERRIDE_VALUE="${AUG_POOL_DIR}"
  mkdir -p "${AUG_POOL_DIR}"
fi

mkdir -p "${LOG_DIR}"

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}:${LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}"
fi

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "Missing training script: ${TRAIN_SCRIPT}" >&2
  exit 1
fi
fvc_require_dir "${IMAGE_DIR}" "FX10+FX17 296-band predictor tile directory"
fvc_require_dir "${MASK_DIR}" "FX10+FX17 296-band mask tile directory"

# Report the exclusion (indices, wavelengths, QA) before any training.
echo "---- Water-band exclusion precheck ----"
(
  cd "${ROOT}/phase_3_models/unet_site_models"
  "${ENV_PYTHON}" wavelength_band_selection.py "${IMAGE_DIR}" \
    --range-nm ${WATER_BAND_RANGE_NM_VALUE/,/ } \
    --save-dir "${LOG_DIR}"
) 2>&1 | tee "${LOG_DIR}/exclusion_precheck.log"

echo "Water-band ablation precheck passed."
echo "  image dir:  ${IMAGE_DIR}"
echo "  mask dir:   ${MASK_DIR}"
echo "  epochs:     ${NUM_EPOCHS_VALUE}"
echo "  range (nm): ${WATER_BAND_RANGE_NM_VALUE}"
echo "  seeds:      ${SEEDS_VALUE}"
if [[ "${PRECHECK_ONLY:-0}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching training runs."
  exit 0
fi

run_ablation_case() {
  local case_name="$1"
  local exclude_water="$2"
  local seed="$3"

  local suffix=""
  if [[ "${SEEDS_VALUE}" == *","* ]]; then
    suffix="_seed${seed}"
  fi
  local output_dir="${OUTPUT_ROOT}/${case_name}${suffix}"
  local log_file="${LOG_DIR}/${case_name}${suffix}.log"

  if [[ -d "${output_dir}" ]] && compgen -G "${output_dir}/*.ckpt" >/dev/null; then
    echo "Refusing to overwrite existing checkpoints in ${output_dir}." >&2
    echo "Remove the directory or set OUTPUT_ROOT elsewhere." >&2
    exit 1
  fi

  echo "==== [${case_name}${suffix}] $(date --iso-8601=seconds) ====" | tee -a "${log_file}"
  echo "EXCLUDE_WATER_BANDS=${exclude_water} seed=${seed}" | tee -a "${log_file}"
  echo "Output: ${output_dir}" | tee -a "${log_file}"

  (
    cd "${ROOT}"
    env \
      PYTHONUNBUFFERED=1 \
      ENABLE_FAULTHANDLER=1 \
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
      MP_START_METHOD="${MP_START_METHOD:-forkserver}" \
      TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}" \
      AUTO_EVAL_SINGLE_PROCESS="${AUTO_EVAL_SINGLE_PROCESS:-1}" \
      USE_ONE_CYCLE=1 \
      AUTO_BALANCE_BLOCKS="${AUTO_BALANCE_BLOCKS:-1}" \
      BLOCK_BALANCE_MAX_DIFF="${BLOCK_BALANCE_MAX_DIFF:-1}" \
      PATCH_SIZE="${PATCH_SIZE:-0}" \
      NUM_EPOCHS="${NUM_EPOCHS_VALUE}" \
      USE_INT16_INPUT_STORAGE=1 \
      DISABLE_SUBSAMPLING=1 \
      GROUP_SPLIT_BY_TILE_ID="${GROUP_SPLIT_BY_TILE_ID:-1}" \
      FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-8}" \
      FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-3}" \
      FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-3}" \
      SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
      TRAIN_ONLY_TILE_IDS_FILE="${TRAIN_ONLY_TILE_IDS_FILE:-${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt}" \
      AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0 \
      GLOBAL_SEED="${seed}" \
      USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA_VALUE}" \
      AUG_DIR_OVERRIDE="${AUG_DIR_OVERRIDE_VALUE}" \
      REUSE_EXISTING_AUG="${REUSE_EXISTING_AUG:-1}" \
      REGENERATE_AUG="${REGENERATE_AUG:-0}" \
      SENSOR_PROFILE="${SENSOR_PROFILE_NAME}" \
      SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-enhanced}" \
      USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER_VALUE}" \
      CLASS_WEIGHTS="${CLASS_WEIGHTS_VALUE}" \
      IMAGE_FOLDER_OVERRIDE="${IMAGE_DIR}" \
      MASK_FOLDER_OVERRIDE="${MASK_DIR}" \
      CHECKPOINT_DIR_OVERRIDE="${output_dir}" \
      EXCLUDE_WATER_BANDS="${exclude_water}" \
      WATER_BAND_RANGE_NM="${WATER_BAND_RANGE_NM_VALUE}" \
      "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  ) 2>&1 | tee -a "${log_file}"
}

IFS=',' read -r -a seed_list <<< "${SEEDS_VALUE}"
for seed in "${seed_list[@]}"; do
  seed="$(echo "${seed}" | tr -d '[:space:]')"
  case "${RUN_CASES:-both}" in
    baseline)
      run_ablation_case "FX10_FX17_215_water_bands_baseline" "0" "${seed}"
      ;;
    excluded)
      run_ablation_case "FX10_FX17_215_water_bands_excluded" "1" "${seed}"
      ;;
    both)
      run_ablation_case "FX10_FX17_215_water_bands_baseline" "0" "${seed}"
      run_ablation_case "FX10_FX17_215_water_bands_excluded" "1" "${seed}"
      ;;
    *)
      echo "RUN_CASES must be baseline, excluded, or both; got ${RUN_CASES}" >&2
      exit 1
      ;;
  esac
done

echo "Water-band ablation completed. Logs: ${LOG_DIR}"
echo "Compare results with:"
echo "  ${ENV_PYTHON} ${ROOT}/phase_3_models/unet_site_models/water_band_ablation_analysis.py \\"
echo "    --baseline-dir ${OUTPUT_ROOT}/FX10_FX17_215_water_bands_baseline \\"
echo "    --excluded-dir ${OUTPUT_ROOT}/FX10_FX17_215_water_bands_excluded \\"
echo "    --image-dir ${IMAGE_DIR} --mask-dir ${MASK_DIR}"
