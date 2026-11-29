#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ENV_PYTHON:-/home/laura/.local/share/mamba/envs/fvc_function/bin/python}"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
SOURCE_DIR="${SOURCE_DIR:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
SPLIT_DIR="${SPLIT_DIR:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/split_tile_lists}"
PCA_ROOT="${PCA_ROOT:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca10_train_only_envi_152_crop304_ov76}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/pca_32ch_train_only}"
PCA_COMPONENTS="${PCA_COMPONENTS:-10}"
SKIP_PCA_GENERATION="${SKIP_PCA_GENERATION:-0}"
FOLDS="${FOLDS:-0 1 2}"
RUN_VARIANT_PREFIX="${RUN_VARIANT_PREFIX:-FX10_FX17_215_trim_pca${PCA_COMPONENTS}_train_only_fold}"
RUN_VARIANT_SUFFIX="${RUN_VARIANT_SUFFIX:-_embed32}"
SPECTRAL_EMBED_DIM="${SPECTRAL_EMBED_DIM:-32}"
MODEL_VARIANT="${MODEL_VARIANT:-}"
SENSOR_PROFILE="${SENSOR_PROFILE:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-enhanced}"
USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER:-1}"
CLASS_WEIGHTS="${CLASS_WEIGHTS-1,2,1}"

if [[ "${SKIP_PCA_GENERATION}" != "1" ]]; then
  "${PYTHON}" "${ROOT}/scripts/generate_fold_specific_pca10.py" \
    --source-dir "${SOURCE_DIR}" --split-dir "${SPLIT_DIR}" --output-dir "${PCA_ROOT}" \
    --components "${PCA_COMPONENTS}"
fi

for fold in ${FOLDS}; do
  case "${fold}" in
    0|1|2) ;;
    *) echo "FOLDS may contain only 0, 1, and 2; got ${fold}" >&2; exit 1 ;;
  esac
  FOLD_SPLIT_DIR="${PCA_ROOT}/fold_${fold}/split_tile_lists"
  mkdir -p "${FOLD_SPLIT_DIR}"
  for split in train val test; do
    cp "${SPLIT_DIR}/block_${fold}_${split}_tiles.txt" \
      "${FOLD_SPLIT_DIR}/block_0_${split}_tiles.txt"
  done
  CHECKPOINT_DIR="${OUTPUT_ROOT}/fold_${fold}" \
  VARIANT="${RUN_VARIANT_PREFIX}${fold}${RUN_VARIANT_SUFFIX}" \
  IMAGE_FOLDER_OVERRIDE="${PCA_ROOT}/fold_${fold}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}/fold_${fold}" \
  PCA_COMPONENTS="${PCA_COMPONENTS}" SPECTRAL_EMBED_DIM="${SPECTRAL_EMBED_DIM}" NUM_BLOCKS=1 \
  MODEL_VARIANT="${MODEL_VARIANT}" \
  SENSOR_PROFILE="${SENSOR_PROFILE}" \
  SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE}" \
  USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER}" \
  CLASS_WEIGHTS="${CLASS_WEIGHTS}" \
  EXPLICIT_SPLIT_DIR="${FOLD_SPLIT_DIR}" \
  EXCLUDE_WATER_BANDS=0 \
  PRELOAD_AUGMENTED_IN_MEMORY=0 \
  bash "${ROOT}/scripts/run_fx10_fx17_pca_s152.sh"
done
