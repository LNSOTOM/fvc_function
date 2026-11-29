#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PYTHON="${PYTHON_BIN}"
ENV_LIB_DIR="$(dirname "$(dirname "${PYTHON_BIN}")")/lib"
EXPORT_SCRIPT="${ROOT}/phase_3_models/unet_site_models/dataset/export_nonoverlap_pairs.py"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt"

SRC_IMAGE_DIR="${SRC_IMAGE_DIR:-${FVC_SITE_SITE1}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px}"
SRC_MASK_DIR="${SRC_MASK_DIR:-${FVC_SITE_SITE1}/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/downsample_10cm_mode_fx10_clean_304px}"

OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${FVC_SITE_SITE1}/inputs/predictors/tiles_76/hyspec/FX10_FX17_subset_envi_76px}"
OUT_MASK_DIR="${OUT_MASK_DIR:-${FVC_SITE_SITE1}/inputs/masks/tiles_76/mask_fvc_noshadow/manual_gt_infer/downsample_10cm_mode_fx10_clean_76px}"
METADATA_CSV="${METADATA_CSV:-${FVC_SITE_SITE1}/inputs/data/medium/fx10_fx17_76_patch_metadata.csv}"

PATCH_SIZE_PX="${PATCH_SIZE_PX:-76}"
IMAGE_FORMAT="${IMAGE_FORMAT:-ENVI}"
RUN_EXPORT="${RUN_EXPORT:-1}"
RUN_TRAIN="${RUN_TRAIN:-0}"
OVERWRITE_EXPORT="${OVERWRITE_EXPORT:-0}"

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}:${LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}"
fi

if [[ ! -f "${EXPORT_SCRIPT}" ]]; then
  echo "Missing export script: ${EXPORT_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
  echo "Missing training script: ${TRAIN_SCRIPT}" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_ONLY_FILE}" ]]; then
  echo "Missing train-only tile list: ${TRAIN_ONLY_FILE}" >&2
  exit 1
fi

if [[ ! -d "${SRC_IMAGE_DIR}" ]]; then
  echo "Missing source image dir: ${SRC_IMAGE_DIR}" >&2
  exit 1
fi

if [[ ! -d "${SRC_MASK_DIR}" ]]; then
  echo "Missing source mask dir: ${SRC_MASK_DIR}" >&2
  exit 1
fi

if [[ "${RUN_EXPORT}" == "1" ]]; then
  export_args=(
    "${EXPORT_SCRIPT}"
    --image-dir "${SRC_IMAGE_DIR}"
    --mask-dir "${SRC_MASK_DIR}"
    --out-image-dir "${OUT_IMAGE_DIR}"
    --out-mask-dir "${OUT_MASK_DIR}"
    --size "${PATCH_SIZE_PX}"
    --image-format "${IMAGE_FORMAT}"
    --metadata-csv "${METADATA_CSV}"
  )

  if [[ "${OVERWRITE_EXPORT}" == "1" ]]; then
    export_args+=(--overwrite)
  fi

  echo "Exporting non-overlapping ${PATCH_SIZE_PX}x${PATCH_SIZE_PX} training patches..."
  (
    cd "${ROOT}"
    "${ENV_PYTHON}" "${export_args[@]}"
  )
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "Launching training on exported ${PATCH_SIZE_PX}x${PATCH_SIZE_PX} patches..."
  (
    cd "${ROOT}"
    env \
      CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
      SENSOR_PROFILE="${SENSOR_PROFILE:-fx10_fx17_aug}" \
      IMAGE_FOLDER_OVERRIDE="${OUT_IMAGE_DIR}" \
      MASK_FOLDER_OVERRIDE="${OUT_MASK_DIR}" \
      TRAIN_ONLY_TILE_IDS_FILE="${TRAIN_ONLY_FILE}" \
      AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0 \
      USE_AUGMENTED_DATA=1 \
      REGENERATE_AUG="${REGENERATE_AUG:-1}" \
      NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE:-1}" \
      PATCH_SIZE=0 \
      DISABLE_SUBSAMPLING=1 \
      USE_ONE_CYCLE="${USE_ONE_CYCLE:-1}" \
      NUM_EPOCHS="${NUM_EPOCHS:-120}" \
      USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE:-1}" \
      FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-11}" \
      FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-2}" \
      FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-2}" \
      SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}" \
      SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-no_spectral}" \
      "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  )
fi

if [[ "${RUN_TRAIN}" != "1" ]]; then
  cat <<EOF
Export completed.

To start 76x76 training with augmentation excluded for parent tile IDs listed in:
  ${TRAIN_ONLY_FILE}

run:
  RUN_TRAIN=1 OVERWRITE_EXPORT=0 bash scripts/prepare_fx10_fx17_76_training.sh
EOF
fi