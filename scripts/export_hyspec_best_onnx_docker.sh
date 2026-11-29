#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

HOST_DATA_ROOT="${HOST_DATA_ROOT:-/data/fvc_function}"
CONTAINER_NAME="${CONTAINER_NAME:-fvc-function-container}"
ENV_PYTHON="${ENV_PYTHON:-/opt/conda/bin/python}"
CONTAINER_DATA_ROOT="${CONTAINER_DATA_ROOT:-$(dirname "${FVC_ROOT_DATA}")}"

SITE_ROOT="${CONTAINER_DATA_ROOT}/calperumResearch/site1_1_DD0001"
CHECKPOINT_DIR="${HYSPEC_CHECKPOINT_DIR:-${SITE_ROOT}/outputs_ecosystems/medium/FX10_FX17_aug_spectral_weights_s224_preweights}"
IMAGE_DIR="${HYSPEC_IMAGE_DIR:-${SITE_ROOT}/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304}"
MASK_DIR="${HYSPEC_MASK_DIR:-${SITE_ROOT}/inputs/masks/tiles_224_crop304/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_224_crop304}"
ONNX_BLOCK="${ONNX_BLOCK:-1}"
ONNX_TILE_SIZE="${ONNX_TILE_SIZE:-224}"
HYSPEC_SENSOR_PROFILE="${HYSPEC_SENSOR_PROFILE:-fx10_fx17_aug_spectral_weights}"
HYSPEC_SPECTRAL_MODE="${HYSPEC_SPECTRAL_MODE:-enhanced}"
HYSPEC_USE_TRANSFORMER="${HYSPEC_USE_TRANSFORMER:-0}"
HYSPEC_DETECTED_CHANNELS="${HYSPEC_DETECTED_CHANNELS:-0}"
HYSPEC_OUT_CHANNELS="${HYSPEC_OUT_CHANNELS:-3}"

export_args=(
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --block "${ONNX_BLOCK}"
  --tile-size "${ONNX_TILE_SIZE}"
  --sensor-profile "${HYSPEC_SENSOR_PROFILE}"
  --spectral-experiment-mode "${HYSPEC_SPECTRAL_MODE}"
  --use-int16-input-storage
  --detected-channels "${HYSPEC_DETECTED_CHANNELS}"
  --out-channels "${HYSPEC_OUT_CHANNELS}"
  --image-folder "${IMAGE_DIR}"
  --mask-folder "${MASK_DIR}"
)

if [[ "${HYSPEC_USE_TRANSFORMER}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  export_args+=(--use-spectral-transformer)
fi

if [[ -f /.dockerenv || ! -x "$(command -v docker || true)" ]]; then
  test -d "${CHECKPOINT_DIR}"
  test -d "${IMAGE_DIR}"
  test -d "${MASK_DIR}"
  test -x "${ENV_PYTHON}"
  export PYTHONPATH="${ROOT}:${ROOT}/phase_3_models/unet_site_models:${PYTHONPATH:-}"
  exec "${ENV_PYTHON}" "${ROOT}/phase_3_models/unet_site_models/export_checkpoint_to_onnx.py" \
    "${export_args[@]}"
fi

HOST_DATA_ROOT="${HOST_DATA_ROOT}" docker compose -f docker-compose.gpu.yml up -d fvc-dev

docker exec "${CONTAINER_NAME}" bash -lc "
  set -euo pipefail
  test -d '${CHECKPOINT_DIR}'
  test -d '${IMAGE_DIR}'
  test -d '${MASK_DIR}'
  test -x '${ENV_PYTHON}'
"

docker exec \
  -e PYTHONPATH=/workspace:/workspace/phase_3_models/unet_site_models \
  "${CONTAINER_NAME}" \
  "${ENV_PYTHON}" /workspace/phase_3_models/unet_site_models/export_checkpoint_to_onnx.py \
  "${export_args[@]}"