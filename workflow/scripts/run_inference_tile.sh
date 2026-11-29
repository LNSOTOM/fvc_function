#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

# Simple wrapper around phase_3_models/unet_site_models/inference_FVCmapping.py
# Usage example:
#   ./scripts/run_inference_tile.sh \
#     --image-path /media/.../FX10_420_950_envi \
#     --tile-name tiles_hyperspectral_65.dat

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

IMAGE_PATH=""
TILE_NAME=""
CUDA_VISIBLE_DEVICES_VALUE="0"

SENSOR_PROFILE_VALUE="fx10_aug_spec_transformer"
SPECTRAL_EXPERIMENT_MODE_VALUE="enhanced"
USE_SPECTRAL_TRANSFORMER_VALUE="1"
USE_INT16_INPUT_STORAGE_VALUE="1"
PATCH_SIZE_VALUE="256"
INFERENCE_TILE_SIZE_VALUE="256"
INFERENCE_TILE_OVERLAP_VALUE=""
INFERENCE_BACKEND_VALUE="pytorch"
INFERENCE_ONNX_PATH_VALUE=""
INFERENCE_ONNX_FORCE_EXPORT_VALUE="0"

# Prefer the env's Python directly to avoid long conda-run commands.
ENV_PYTHON="${PYTHON_BIN}"

usage() {
  cat <<EOF
Usage:
  $0 --image-path <DIR> --tile-name <FILE> [options]

Required:
  --image-path DIR           Folder containing ENVI tiles (.dat/.hdr)
  --tile-name FILE           ENVI tile filename, e.g. tiles_hyperspectral_65.dat

Options:
  --cuda N                   CUDA_VISIBLE_DEVICES (default: ${CUDA_VISIBLE_DEVICES_VALUE})
  --python PATH              Python executable to use (default: ${ENV_PYTHON})

  --profile NAME             SENSOR_PROFILE (default: ${SENSOR_PROFILE_VALUE})
  --mode NAME                SPECTRAL_EXPERIMENT_MODE (default: ${SPECTRAL_EXPERIMENT_MODE_VALUE})
  --spectral-transformer 0|1 USE_SPECTRAL_TRANSFORMER (default: ${USE_SPECTRAL_TRANSFORMER_VALUE})
  --int16 0|1                USE_INT16_INPUT_STORAGE (default: ${USE_INT16_INPUT_STORAGE_VALUE})
  --patch-size N             PATCH_SIZE (default: ${PATCH_SIZE_VALUE})
  --tile-size N              INFERENCE_TILE_SIZE (default: ${INFERENCE_TILE_SIZE_VALUE})
  --overlap N                INFERENCE_TILE_OVERLAP (default: unset; auto)
  --backend NAME             INFERENCE_BACKEND, pytorch or onnx (default: ${INFERENCE_BACKEND_VALUE})
  --onnx-path PATH           Optional ONNX model output/reuse path
  --onnx-force-export 0|1    Re-export ONNX even if the file already exists (default: ${INFERENCE_ONNX_FORCE_EXPORT_VALUE})
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-path) IMAGE_PATH="$2"; shift 2 ;;
    --tile-name) TILE_NAME="$2"; shift 2 ;;
    --cuda) CUDA_VISIBLE_DEVICES_VALUE="$2"; shift 2 ;;
    --python) ENV_PYTHON="$2"; shift 2 ;;

    --profile) SENSOR_PROFILE_VALUE="$2"; shift 2 ;;
    --mode) SPECTRAL_EXPERIMENT_MODE_VALUE="$2"; shift 2 ;;
    --spectral-transformer) USE_SPECTRAL_TRANSFORMER_VALUE="$2"; shift 2 ;;
    --int16) USE_INT16_INPUT_STORAGE_VALUE="$2"; shift 2 ;;
    --patch-size) PATCH_SIZE_VALUE="$2"; shift 2 ;;
    --tile-size) INFERENCE_TILE_SIZE_VALUE="$2"; shift 2 ;;
    --overlap) INFERENCE_TILE_OVERLAP_VALUE="$2"; shift 2 ;;
    --backend) INFERENCE_BACKEND_VALUE="$2"; shift 2 ;;
    --onnx-path) INFERENCE_ONNX_PATH_VALUE="$2"; shift 2 ;;
    --onnx-force-export) INFERENCE_ONNX_FORCE_EXPORT_VALUE="$2"; shift 2 ;;

    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${IMAGE_PATH}" || -z "${TILE_NAME}" ]]; then
  echo "ERROR: --image-path and --tile-name are required" >&2
  usage >&2
  exit 2
fi

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "WARN: ${ENV_PYTHON} not found/executable; falling back to 'python'" >&2
  ENV_PYTHON="python"
fi

export PYTHONPATH="${ROOT}/phase_3_models/unet_site_models:${ROOT}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
export SENSOR_PROFILE="${SENSOR_PROFILE_VALUE}"
export SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE_VALUE}"
export USE_SPECTRAL_TRANSFORMER="${USE_SPECTRAL_TRANSFORMER_VALUE}"
export USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE_VALUE}"
export PATCH_SIZE="${PATCH_SIZE_VALUE}"
export INFERENCE_TILE_SIZE="${INFERENCE_TILE_SIZE_VALUE}"
export INFERENCE_BACKEND="${INFERENCE_BACKEND_VALUE}"
export INFERENCE_ONNX_FORCE_EXPORT="${INFERENCE_ONNX_FORCE_EXPORT_VALUE}"
if [[ -n "${INFERENCE_TILE_OVERLAP_VALUE}" ]]; then
  export INFERENCE_TILE_OVERLAP="${INFERENCE_TILE_OVERLAP_VALUE}"
fi
if [[ -n "${INFERENCE_ONNX_PATH_VALUE}" ]]; then
  export INFERENCE_ONNX_PATH="${INFERENCE_ONNX_PATH_VALUE}"
fi
export INFERENCE_IMAGE_PATH="${IMAGE_PATH}"
export INFERENCE_TILE_NAME="${TILE_NAME}"

exec "${ENV_PYTHON}" "${ROOT}/phase_3_models/unet_site_models/inference_FVCmapping.py"
