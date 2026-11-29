#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"
SOURCE_DIR="${SOURCE_DIR:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76}"
SPLIT_ROOT="${SPLIT_ROOT:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca10_train_only_envi_152_crop304_ov76}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
MASK_DIR="${MASK_FOLDER_OVERRIDE:-${DATA_MODEL_ROOT}/masks/tiles_152_crop304_ov76/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_152_crop304_ov76}"
FOLDS="${FOLDS:-0 1 2}"
PRECHECK_ONLY="${PRECHECK_ONLY:-0}"
TRAINING_PRESET="${TRAINING_PRESET:-m1_unweighted}"

case "${TRAINING_PRESET}" in
  m1_unweighted)
    MODEL_VARIANT="M1"
    MODEL_PROFILE="${SENSOR_PROFILE:-fx10_fx17_215_trim_aug_s152}"
    CLASS_WEIGHTS=""
    PROFILE_CRITERION="0"
    OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/fx10_fx17_spectral_spatial_transformer_train_only}"
    VARIANT_SUFFIX="M1"
    ;;
  m5_weighted)
    MODEL_VARIANT=""
    MODEL_PROFILE="${SENSOR_PROFILE:-fx10_fx17_215_trim_aug_spec_transformer_weights_s152}"
    CLASS_WEIGHTS="${CLASS_WEIGHTS:-1,2,1}"
    PROFILE_CRITERION="1"
    OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/fx10_fx17_spectral_spatial_transformer_m5matched_train_only}"
    VARIANT_SUFFIX="M5Loss"
    ;;
  *)
    echo "TRAINING_PRESET must be m1_unweighted or m5_weighted; got ${TRAINING_PRESET}" >&2
    exit 1
    ;;
esac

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
  VARIANT="FX10_FX17_215_trim_spectral_spatial_transformer_train_only_fold${fold}_${VARIANT_SUFFIX}" \
  IMAGE_FOLDER_OVERRIDE="${SOURCE_DIR}" \
  MASK_FOLDER_OVERRIDE="${MASK_DIR}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}/fold_${fold}" \
  PCA_COMPONENTS=10 FVC_DETECTED_CHANNELS=296 NUM_BLOCKS=1 \
  MODEL_VARIANT="${MODEL_VARIANT}" \
  MODEL_ARCHITECTURE=spectral_spatial_transformer \
  USE_DISCRIMINATIVE_LR=0 \
  USE_PROFILE_CRITERION="${PROFILE_CRITERION}" \
  SENSOR_PROFILE="${MODEL_PROFILE}" \
  SPECTRAL_EXPERIMENT_MODE=no_spectral \
  USE_SPECTRAL_TRANSFORMER=0 \
  CLASS_WEIGHTS="${CLASS_WEIGHTS}" \
  EXPLICIT_SPLIT_DIR="${FOLD_SPLIT_DIR}" \
  EXCLUDE_WATER_BANDS=0 \
  PRELOAD_AUGMENTED_IN_MEMORY=0 \
  PRECHECK_ONLY="${PRECHECK_ONLY}" \
  bash "${ROOT}/scripts/run_fx10_fx17_pca_s152.sh"
done
