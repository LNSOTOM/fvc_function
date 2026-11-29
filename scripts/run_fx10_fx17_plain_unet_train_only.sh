#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
SOURCE_DIR="${SOURCE_DIR:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
SPLIT_ROOT="${SPLIT_ROOT:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca10_train_only_envi_152_crop304_ov76}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/fx10_fx17_plain_unet_train_only}"
MASK_DIR="${MASK_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"
FOLDS="${FOLDS:-0 1 2}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"

for fold in ${FOLDS}; do
  case "${fold}" in
    0|1|2) ;;
    *) echo "FOLDS may contain only 0, 1, and 2; got ${fold}" >&2; exit 1 ;;
  esac

  FOLD_SPLIT_DIR="${SPLIT_ROOT}/fold_${fold}/split_tile_lists"
  for split in train val test; do
    if [[ ! -s "${FOLD_SPLIT_DIR}/block_0_${split}_tiles.txt" ]]; then
      echo "Missing ${split} split for fold ${fold}: ${FOLD_SPLIT_DIR}/block_0_${split}_tiles.txt" >&2
      exit 1
    fi
  done

  CHECKPOINT_DIR="${OUTPUT_ROOT}/fold_${fold}" \
  VARIANT="FX10_FX17_215_trim_plain_unet_train_only_fold${fold}_M1" \
  IMAGE_FOLDER_OVERRIDE="${SOURCE_DIR}" \
  MASK_FOLDER_OVERRIDE="${MASK_DIR}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}/fold_${fold}" \
  PCA_COMPONENTS=10 FVC_DETECTED_CHANNELS=296 NUM_BLOCKS=1 \
  SPECTRAL_EMBED_DIM=32 \
  MODEL_VARIANT=M1 \
  SENSOR_PROFILE=fx10_fx17_215_trim_aug_s152 \
  SPECTRAL_EXPERIMENT_MODE=no_spectral \
  USE_SPECTRAL_TRANSFORMER=0 \
  CLASS_WEIGHTS= \
  EXPLICIT_SPLIT_DIR="${FOLD_SPLIT_DIR}" \
  EXCLUDE_WATER_BANDS=0 \
  PRELOAD_AUGMENTED_IN_MEMORY=0 \
  PRECHECK_ONLY="${PRECHECK_ONLY}" \
  bash "${ROOT}/scripts/run_fx10_fx17_pca_s152.sh"
done
