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
CHECKPOINT_DIR="${MICA_CHECKPOINT_DIR:-${SITE_ROOT}/outputs_ecosystems/medium/MICA_aug_spec_transformer_s304_crop608}"
IMAGE_DIR="${MICA_IMAGE_DIR:-${SITE_ROOT}/inputs/predictors/tiles_304_crop608_ov152/multispec/res_05/raw/tiles_multispectral_int16_envi_304_crop608_ov152}"
MASK_DIR="${MICA_MASK_DIR:-${SITE_ROOT}/inputs/masks/tiles_304_crop608_ov152/raw/fvc_class/downsample_5cm_mode_multispec_304_crop608_ov152}"
ONNX_BLOCK="${ONNX_BLOCK:-1}"
ONNX_TILE_SIZE="${ONNX_TILE_SIZE:-304}"
MICA_SENSOR_PROFILE="${MICA_SENSOR_PROFILE:-mica_aug_spec_transformer}"
MICA_SPECTRAL_MODE="${MICA_SPECTRAL_MODE:-enhanced}"
MICA_USE_TRANSFORMER="${MICA_USE_TRANSFORMER:-1}"
MICA_DETECTED_CHANNELS="${MICA_DETECTED_CHANNELS:-10}"
MICA_OUT_CHANNELS="${MICA_OUT_CHANNELS:-3}"

export_args=(
  --checkpoint-dir "${CHECKPOINT_DIR}"
  --block "${ONNX_BLOCK}"
  --tile-size "${ONNX_TILE_SIZE}"
  --sensor-profile "${MICA_SENSOR_PROFILE}"
  --spectral-experiment-mode "${MICA_SPECTRAL_MODE}"
  --use-int16-input-storage
  --detected-channels "${MICA_DETECTED_CHANNELS}"
  --out-channels "${MICA_OUT_CHANNELS}"
  --image-folder "${IMAGE_DIR}"
  --mask-folder "${MASK_DIR}"
)

if [[ "${MICA_USE_TRANSFORMER}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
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