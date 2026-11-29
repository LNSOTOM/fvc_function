#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_MODEL_ROOT="${DATA_MODEL_ROOT:-/home/laura/Documents/data_model}"

PCA_COMPONENTS="${PCA_COMPONENTS:-10}"
SKIP_PCA_GENERATION="${SKIP_PCA_GENERATION:-1}" \
PCA_COMPONENTS="${PCA_COMPONENTS}" \
PCA_ROOT="${PCA_ROOT:-${DATA_MODEL_ROOT}/predictors/hyspec/FX10_FX17_215_trim_pca${PCA_COMPONENTS}_train_only_envi_152_crop304_ov76}" \
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_MODEL_ROOT}/outputs_ecosystems/medium/pca${PCA_COMPONENTS}_plain_unet_train_only}" \
RUN_VARIANT_PREFIX="${RUN_VARIANT_PREFIX:-FX10_FX17_215_trim_pca${PCA_COMPONENTS}_plain_unet_train_only_fold}" \
RUN_VARIANT_SUFFIX="${RUN_VARIANT_SUFFIX:-_M1}" \
SPECTRAL_EMBED_DIM="${SPECTRAL_EMBED_DIM:-32}" \
MODEL_VARIANT=M1 \
SENSOR_PROFILE=fx10_fx17_215_trim_aug_s152 \
SPECTRAL_EXPERIMENT_MODE=no_spectral \
USE_SPECTRAL_TRANSFORMER=0 \
CLASS_WEIGHTS= \
bash "${ROOT}/scripts/run_fx10_fx17_pca10_train_only.sh"
