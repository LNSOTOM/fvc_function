#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="${FVC_REPO_ROOT}"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
ENV_PYTHON="${ENV_PYTHON:-${PYTHON_BIN}}"
ENV_LIB_DIR="${ENV_LIB_DIR:-$(dirname "$(dirname "${ENV_PYTHON}")")/lib}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/band_order_permutation/${RUN_STAMP}}"

SITE1_ROOT="${SITE1_ROOT:-${FVC_SITE_SITE1}}"
if [[ ! -d "${SITE1_ROOT}/inputs" && -d "/mnt/i/calperumResearch/site1_1_DD0001/inputs" ]]; then
  SITE1_ROOT="/mnt/i/calperumResearch/site1_1_DD0001"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-${SITE1_ROOT}/outputs_ecosystems/medium}"

IMAGE_DIR="${IMAGE_DIR:-${SITE1_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px}"
MASK_DIR="${MASK_DIR:-${SITE1_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px}"
SENSOR_PROFILE_NAME="${SENSOR_PROFILE_NAME:-fx10_fx17_215_trim_aug_spectral_s304}"
NUM_EPOCHS_VALUE="${PERMUTATION_ABLATION_EPOCHS:-30}"
BAND_PERMUTATION_SEED_VALUE="${BAND_PERMUTATION_SEED:-2026}"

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
fvc_require_dir "${IMAGE_DIR}" "FX10+FX17 predictor tile directory"
fvc_require_dir "${MASK_DIR}" "FX10+FX17 mask tile directory"

echo "Band-order permutation ablation precheck passed."
echo "  image dir: ${IMAGE_DIR}"
echo "  mask dir:  ${MASK_DIR}"
echo "  epochs:    ${NUM_EPOCHS_VALUE}"
echo "  seed:      ${BAND_PERMUTATION_SEED_VALUE}"
if [[ "${PRECHECK_ONLY:-0}" == "1" ]]; then
  echo "PRECHECK_ONLY=1 set; not launching training runs."
  exit 0
fi

run_ablation_case() {
  local case_name="$1"
  local permutation_mode="$2"
  local output_dir="${OUTPUT_ROOT}/${case_name}"
  local log_file="${LOG_DIR}/${case_name}.log"

  echo "==== [${case_name}] $(date --iso-8601=seconds) ====" | tee -a "${log_file}"
  echo "Band permutation mode: ${permutation_mode}" | tee -a "${log_file}"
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
      PATCH_SIZE=304 \
      NUM_EPOCHS="${NUM_EPOCHS_VALUE}" \
      USE_INT16_INPUT_STORAGE=1 \
      DISABLE_SUBSAMPLING=1 \
      GROUP_SPLIT_BY_TILE_ID="${GROUP_SPLIT_BY_TILE_ID:-1}" \
      FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-8}" \
      FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-3}" \
      FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-4}" \
      SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
      USE_AUGMENTED_DATA=0 \
      REGENERATE_AUG=0 \
      SENSOR_PROFILE="${SENSOR_PROFILE_NAME}" \
      SPECTRAL_EXPERIMENT_MODE=enhanced \
      IMAGE_FOLDER_OVERRIDE="${IMAGE_DIR}" \
      MASK_FOLDER_OVERRIDE="${MASK_DIR}" \
      CHECKPOINT_DIR_OVERRIDE="${output_dir}" \
      BAND_PERMUTATION_MODE="${permutation_mode}" \
      BAND_PERMUTATION_SEED="${BAND_PERMUTATION_SEED_VALUE}" \
      "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  ) 2>&1 | tee -a "${log_file}"
}

case "${RUN_CASES:-both}" in
  normal)
    run_ablation_case "FX10_FX17_215_band_order_normal_supplement" "disabled"
    ;;
  permuted)
    run_ablation_case "FX10_FX17_215_band_order_permuted_supplement" "fixed"
    ;;
  both)
    run_ablation_case "FX10_FX17_215_band_order_normal_supplement" "disabled"
    run_ablation_case "FX10_FX17_215_band_order_permuted_supplement" "fixed"
    ;;
  *)
    echo "RUN_CASES must be normal, permuted, or both; got ${RUN_CASES}" >&2
    exit 1
    ;;
esac

echo "Band-order permutation ablation completed. Logs: ${LOG_DIR}"
