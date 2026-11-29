#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/fvc_env.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PYTHON="${ENV_PYTHON:-${PYTHON_BIN}}"
ENV_LIB_DIR="${ENV_LIB_DIR:-$(dirname "$(dirname "${PYTHON_BIN}")")/lib}"
EXPORT_SCRIPT="${ROOT}/phase_3_models/unet_site_models/dataset/export_nonoverlap_pairs.py"
TRAIN_SCRIPT="${ROOT}/phase_3_models/unet_site_models/main_site_specific_models.py"
TRAIN_ONLY_FILE="${TRAIN_ONLY_FILE:-${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt}"

SITE_ROOT="${SITE_ROOT:-${FVC_SITE_SITE1}}"
INPUTS_DATA_DIR="${INPUTS_DATA_DIR:-${SITE_ROOT}/inputs/data/medium}"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-${SITE_ROOT}/outputs_ecosystems/medium}"

SENSOR="${SENSOR:-fx10}"
RESOLUTION="${RESOLUTION:-}"
PATCH_SIZE_PX="${PATCH_SIZE_PX:-}"
PATCH_SIZE_PX_WAS_SET=0
if [[ -n "${PATCH_SIZE_PX}" ]]; then
  PATCH_SIZE_PX_WAS_SET=1
fi
CHECKPOINT_DIR_WAS_SET=0
if [[ -n "${CHECKPOINT_DIR+x}" ]]; then
  CHECKPOINT_DIR_WAS_SET=1
fi
GRID_ROWS="${GRID_ROWS:-0}"
GRID_COLS="${GRID_COLS:-0}"
CROP_SIZE_PX="${CROP_SIZE_PX:-0}"
PATCH_OVERLAP_PX="${PATCH_OVERLAP_PX:-0}"
FAIL_ON_PADDING="${FAIL_ON_PADDING:-0}"
RUN_EXPORT="${RUN_EXPORT:-1}"
RUN_TRAIN="${RUN_TRAIN:-0}"
OVERWRITE_EXPORT="${OVERWRITE_EXPORT:-0}"
IMAGE_FORMAT="${IMAGE_FORMAT:-ENVI}"
PATCH_ONLY="${PATCH_ONLY:-0}"
USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA:-1}"
REGENERATE_AUG="${REGENERATE_AUG:-1}"
NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE:-1}"
USE_ONE_CYCLE="${USE_ONE_CYCLE:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-120}"
USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE:-1}"
FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT:-}"
FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT:-}"
FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT:-}"
SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED:-42}"
SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE:-no_spectral}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TRAIN_PATCH_SIZE="${TRAIN_PATCH_SIZE:-256}"

if [[ "${PATCH_ONLY,,}" =~ ^(1|true|yes|y|on)$ ]]; then
  RUN_TRAIN=0
fi

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}:${LD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${ENV_LIB_DIR}"
fi

for path in "${EXPORT_SCRIPT}" "${TRAIN_SCRIPT}" "${TRAIN_ONLY_FILE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required file: ${path}" >&2
    exit 1
  fi
done

sensor_key="$(printf '%s' "${SENSOR}" | tr '[:upper:]' '[:lower:]')"
case "${sensor_key}" in
  multispec|mica)
    sensor_label="multispec"
    sensor_profile_default="mica_aug"
    resolution_default="5cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="multispec"
    checkpoint_prefix="MICA_aug"
    ;;
  fx10)
    sensor_label="fx10"
    sensor_profile_default="fx10_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx10"
    checkpoint_prefix="FX10_aug"
    ;;
  fx10_215)
    sensor_label="fx10_215"
    sensor_profile_default="fx10_215_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_215_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx10_215"
    checkpoint_prefix="FX10_215_aug"
    ;;
  fx17)
    sensor_label="fx17"
    sensor_profile_default="fx17_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx17"
    checkpoint_prefix="FX17_aug"
    ;;
  fx17_trim|fx17trim)
    sensor_label="fx17_trim"
    sensor_profile_default="fx17_trim_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX17_7_96_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx17_trim"
    checkpoint_prefix="FX17_trim_aug"
    ;;
  fx10_fx17|fx10+fx17)
    sensor_label="fx10_fx17"
    sensor_profile_default="fx10_fx17_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx10_fx17"
    checkpoint_prefix="FX10_FX17_aug"
    ;;
  fx10_fx17_trim|fx10+fx17_trim|fx10_fx17trim)
    sensor_label="fx10_fx17_trim"
    sensor_profile_default="fx10_fx17_trim_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx10_fx17_trim"
    checkpoint_prefix="FX10_FX17_trim_aug"
    ;;
  fx10_fx17_215_trim|fx10+fx17_215_trim|fx10_fx17_215trim)
    sensor_label="fx10_fx17_215_trim"
    sensor_profile_default="fx10_fx17_215_trim_aug"
    resolution_default="10cm"
    src_image_default="${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_215_trim_envi_304px"
    src_mask_default="${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px"
    out_image_default_base="${SITE_ROOT}/inputs/predictors"
    out_mask_default_base="${SITE_ROOT}/inputs/masks"
    metadata_prefix="fx10_fx17_215_trim"
    checkpoint_prefix="FX10_FX17_215_trim_aug"
    ;;
  *)
    echo "Unsupported SENSOR=${SENSOR}. Use one of: multispec, fx10, fx10_215, fx17, fx17_trim, fx10_fx17, fx10_fx17_trim, fx10_fx17_215_trim" >&2
    exit 1
    ;;
esac

if [[ -z "${RESOLUTION}" ]]; then
  RESOLUTION="${resolution_default}"
fi

case "${RESOLUTION}" in
  5cm)
    patch_size_default="128"
    ;;
  10cm)
    patch_size_default="64"
    ;;
  *)
    echo "Unsupported RESOLUTION=${RESOLUTION}. Use 5cm or 10cm." >&2
    exit 1
    ;;
esac

use_grid_split=0
if [[ "${GRID_ROWS}" != "0" || "${GRID_COLS}" != "0" ]]; then
  if [[ "${GRID_ROWS}" == "0" || "${GRID_COLS}" == "0" ]]; then
    echo "Set both GRID_ROWS and GRID_COLS together" >&2
    exit 1
  fi
  use_grid_split=1
  if [[ "${PATCH_SIZE_PX_WAS_SET}" != "1" ]]; then
    PATCH_SIZE_PX="0"
  fi
fi

reuse_source_inputs=0
if [[ "${use_grid_split}" == "0" && "${PATCH_SIZE_PX_WAS_SET}" != "1" && "${CROP_SIZE_PX}" == "0" && "${PATCH_OVERLAP_PX}" == "0" ]]; then
  reuse_source_inputs=1
  RUN_EXPORT=0
fi

if [[ "${reuse_source_inputs}" != "1" && -z "${PATCH_SIZE_PX}" ]]; then
  PATCH_SIZE_PX="${patch_size_default}"
fi

SENSOR_PROFILE="${SENSOR_PROFILE:-${sensor_profile_default}}"
SRC_IMAGE_DIR="${SRC_IMAGE_DIR:-${src_image_default}}"
SRC_MASK_DIR="${SRC_MASK_DIR:-${src_mask_default}}"

if [[ "${reuse_source_inputs}" == "1" ]]; then
  output_suffix="source"
elif [[ "${use_grid_split}" == "1" ]]; then
  output_suffix="grid${GRID_ROWS}x${GRID_COLS}"
else
  output_suffix="${PATCH_SIZE_PX}"
  if [[ "${CROP_SIZE_PX}" != "0" ]]; then
    output_suffix+="_crop${CROP_SIZE_PX}"
  fi
  if [[ "${PATCH_OVERLAP_PX}" != "0" ]]; then
    output_suffix+="_ov${PATCH_OVERLAP_PX}"
  fi
fi

if [[ "${reuse_source_inputs}" == "1" ]]; then
  OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${SRC_IMAGE_DIR}}"
  OUT_MASK_DIR="${OUT_MASK_DIR:-${SRC_MASK_DIR}}"
  METADATA_CSV="${METADATA_CSV:-}"
  if [[ "${CHECKPOINT_DIR_WAS_SET}" == "1" ]]; then
    CHECKPOINT_DIR="${CHECKPOINT_DIR}"
  else
    CHECKPOINT_DIR=""
  fi
else
  case "${sensor_label}" in
    multispec)
      multispec_grid_name="${output_suffix}"
      if [[ "${output_suffix}" =~ ^[0-9]+$ ]]; then
        multispec_grid_name="${output_suffix}grid"
      fi
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/multispec/res_05/raw/tiles_multispectral_int16_envi_${multispec_grid_name}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_5cm_mode_multispec_${multispec_grid_name}}"
      ;;
    fx10)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX10_10_205_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_${output_suffix}}"
      ;;
    fx10_215)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX10_10_215_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx10_215_from_5cm_${output_suffix}}"
      ;;
    fx17)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX17_3_96_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_${output_suffix}}"
      ;;
    fx17_trim)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX17_7_96_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx17_from_5cm_${output_suffix}}"
      ;;
    fx10_fx17)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX10_FX17_subset_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_${output_suffix}}"
      ;;
    fx10_fx17_trim)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX10_FX17_trim_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_${output_suffix}}"
      ;;
    fx10_fx17_215_trim)
      OUT_IMAGE_DIR="${OUT_IMAGE_DIR:-${out_image_default_base}/tiles_${output_suffix}/hyspec/FX10_FX17_215_trim_envi_${output_suffix}}"
      OUT_MASK_DIR="${OUT_MASK_DIR:-${out_mask_default_base}/tiles_${output_suffix}/raw/fvc_class/downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_${output_suffix}}"
      ;;
  esac

  METADATA_CSV="${METADATA_CSV:-${INPUTS_DATA_DIR}/${metadata_prefix}_${output_suffix}_patch_metadata.csv}"
  CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUTS_ROOT}/${checkpoint_prefix}_${output_suffix}}"
fi

if [[ ! -d "${SRC_IMAGE_DIR}" ]]; then
  echo "Missing source image dir: ${SRC_IMAGE_DIR}" >&2
  exit 1
fi

if [[ ! -d "${SRC_MASK_DIR}" ]]; then
  echo "Missing source mask dir: ${SRC_MASK_DIR}" >&2
  exit 1
fi

echo "Preparing site1 patch training"
echo "  sensor:          ${sensor_label}"
echo "  resolution:      ${RESOLUTION}"
echo "  patch_size_px:   ${PATCH_SIZE_PX}"
echo "  sensor_profile:  ${SENSOR_PROFILE}"
echo "  source_images:   ${SRC_IMAGE_DIR}"
echo "  source_masks:    ${SRC_MASK_DIR}"
if [[ "${CROP_SIZE_PX}" != "0" ]]; then
  echo "  crop_size_px:    ${CROP_SIZE_PX}"
fi
if [[ "${PATCH_OVERLAP_PX}" != "0" ]]; then
  echo "  patch_overlap:   ${PATCH_OVERLAP_PX}"
fi
if [[ "${FAIL_ON_PADDING}" == "1" ]]; then
  echo "  fail_on_padding: enabled"
fi
if [[ "${reuse_source_inputs}" == "1" ]]; then
  echo "  training_mode:   reuse source inputs"
else
  echo "  out_images:      ${OUT_IMAGE_DIR}"
  echo "  out_masks:       ${OUT_MASK_DIR}"
  echo "  metadata_csv:    ${METADATA_CSV}"
  echo "  checkpoint_dir:  ${CHECKPOINT_DIR}"
fi
echo "  run_export:      ${RUN_EXPORT}"
echo "  run_train:       ${RUN_TRAIN}"
if [[ "${use_grid_split}" == "1" ]]; then
  echo "  grid_split:      ${GRID_ROWS}x${GRID_COLS}"
  if [[ "${PATCH_SIZE_PX}" == "0" ]]; then
    echo "  patch_size_px:   auto-from-grid"
  fi
fi

if [[ "${PATCH_ONLY,,}" =~ ^(1|true|yes|y|on)$ ]]; then
  echo "  patch_only:      enabled"
fi

if [[ "${RUN_EXPORT}" == "1" ]]; then
  export_args=(
    "${EXPORT_SCRIPT}"
    --image-dir "${SRC_IMAGE_DIR}"
    --mask-dir "${SRC_MASK_DIR}"
    --out-image-dir "${OUT_IMAGE_DIR}"
    --out-mask-dir "${OUT_MASK_DIR}"
    --image-format "${IMAGE_FORMAT}"
    --metadata-csv "${METADATA_CSV}"
  )

  if [[ "${use_grid_split}" == "1" ]]; then
    export_args+=(--grid-rows "${GRID_ROWS}" --grid-cols "${GRID_COLS}")
    if [[ -n "${PATCH_SIZE_PX}" ]]; then
      export_args+=(--size "${PATCH_SIZE_PX}")
    else
      export_args+=(--size 0)
    fi
  else
    export_args+=(--size "${PATCH_SIZE_PX}")
  fi

  if [[ "${CROP_SIZE_PX}" != "0" ]]; then
    export_args+=(--crop-size "${CROP_SIZE_PX}")
  fi

  if [[ "${PATCH_OVERLAP_PX}" != "0" ]]; then
    export_args+=(--overlap "${PATCH_OVERLAP_PX}")
  fi

  if [[ "${FAIL_ON_PADDING}" == "1" ]]; then
    export_args+=(--fail-on-padding)
  fi

  if [[ "${OVERWRITE_EXPORT}" == "1" ]]; then
    export_args+=(--overwrite)
  fi

  if [[ "${PATCH_OVERLAP_PX}" != "0" ]]; then
    echo "Exporting overlapping ${PATCH_SIZE_PX}x${PATCH_SIZE_PX} patches for ${sensor_label}..."
  else
    echo "Exporting non-overlapping ${PATCH_SIZE_PX}x${PATCH_SIZE_PX} patches for ${sensor_label}..."
  fi
  (
    cd "${ROOT}"
    "${ENV_PYTHON}" "${export_args[@]}"
  )
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  if [[ "${reuse_source_inputs}" == "1" ]]; then
    echo "Launching ${sensor_label} training on source inputs..."
  else
    echo "Launching ${sensor_label} training on exported ${PATCH_SIZE_PX}x${PATCH_SIZE_PX} patches..."
  fi
  train_env=(
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
    SENSOR_PROFILE="${SENSOR_PROFILE}"
    IMAGE_FOLDER_OVERRIDE="${OUT_IMAGE_DIR}"
    MASK_FOLDER_OVERRIDE="${OUT_MASK_DIR}"
    TRAIN_ONLY_TILE_IDS_FILE="${TRAIN_ONLY_FILE}"
    AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY=0
    USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA}"
    REGENERATE_AUG="${REGENERATE_AUG}"
    NUM_AUG_PER_IMAGE="${NUM_AUG_PER_IMAGE}"
    DISABLE_SUBSAMPLING=1
    USE_ONE_CYCLE="${USE_ONE_CYCLE}"
    NUM_EPOCHS="${NUM_EPOCHS}"
    USE_INT16_INPUT_STORAGE="${USE_INT16_INPUT_STORAGE}"
    SPLIT_RANDOM_SEED="${SPLIT_RANDOM_SEED}"
    SPECTRAL_EXPERIMENT_MODE="${SPECTRAL_EXPERIMENT_MODE}"
  )
  if [[ -n "${FIXED_TRAIN_TILE_COUNT}" && -n "${FIXED_VAL_TILE_COUNT}" && -n "${FIXED_TEST_TILE_COUNT}" ]]; then
    train_env+=(FIXED_TRAIN_TILE_COUNT="${FIXED_TRAIN_TILE_COUNT}")
    train_env+=(FIXED_VAL_TILE_COUNT="${FIXED_VAL_TILE_COUNT}")
    train_env+=(FIXED_TEST_TILE_COUNT="${FIXED_TEST_TILE_COUNT}")
  fi
  if [[ "${reuse_source_inputs}" == "1" ]]; then
    train_env+=(PATCH_SIZE="${TRAIN_PATCH_SIZE}")
  else
    train_env+=(CHECKPOINT_DIR_OVERRIDE="${CHECKPOINT_DIR}")
    train_env+=(PATCH_SIZE=0)
  fi
  if [[ -n "${CHECKPOINT_DIR}" && "${reuse_source_inputs}" == "1" ]]; then
    train_env+=(CHECKPOINT_DIR_OVERRIDE="${CHECKPOINT_DIR}")
  fi
  (
    cd "${ROOT}"
    env "${train_env[@]}" "${ENV_PYTHON}" "${TRAIN_SCRIPT}"
  )
fi

if [[ "${RUN_TRAIN}" != "1" ]]; then
  cat <<EOF
Patch export configuration is ready.

To export patches only for ${sensor_label}, run:
  PATCH_SIZE_PX=${patch_size_default} SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

To export center-cropped overlapping patches, run:
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
  SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
  CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=152 SENSOR=multispec bash prepare_site1_patch_training.sh

To export from the 614 multispec grid without black padding, center-crop to 608 and fail if padding would be needed:
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid \
  SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid \
  CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=0 FAIL_ON_PADDING=1 SENSOR=multispec bash prepare_site1_patch_training.sh

To export the whole tile as an equal grid, for example 4x4, run:
  GRID_ROWS=4 GRID_COLS=4 PATCH_SIZE_PX=0 SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

To force patch regeneration only, run:
  OVERWRITE_EXPORT=1 SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

To export patches without training even if you set extra flags, run:
  PATCH_ONLY=1 SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

To start training for ${sensor_label} directly on the source inputs from config, run:
  RUN_TRAIN=1 SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

To start training for ${sensor_label} on exported ${patch_size_default}x${patch_size_default} patches, run:
  RUN_TRAIN=1 PATCH_SIZE_PX=${patch_size_default} OVERWRITE_EXPORT=0 SENSOR=${sensor_label} bash prepare_site1_patch_training.sh

Examples:
  SENSOR=multispec bash prepare_site1_patch_training.sh
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=152 SENSOR=multispec bash prepare_site1_patch_training.sh
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3070/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_5cm_mode_multispec_614grid CROP_SIZE_PX=608 PATCH_SIZE_PX=304 PATCH_OVERLAP_PX=0 FAIL_ON_PADDING=1 SENSOR=multispec bash prepare_site1_patch_training.sh
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10 bash prepare_site1_patch_training.sh
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_304px SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_from_5cm_304px CROP_SIZE_PX=304 PATCH_SIZE_PX=224 PATCH_OVERLAP_PX=0 SENSOR=fx10 bash prepare_site1_patch_training.sh
  SENSOR=fx10 bash prepare_site1_patch_training.sh
  SENSOR=fx17 bash prepare_site1_patch_training.sh
  SENSOR=fx17_trim bash prepare_site1_patch_training.sh
  SRC_IMAGE_DIR=${SITE_ROOT}/inputs/predictors/tiles_3072/hyspec/FX10_FX17_trim_envi_304px SRC_MASK_DIR=${SITE_ROOT}/inputs/masks/tiles_3070/raw/fvc_class/downsample_10cm_mode_fx10_fx17_from_5cm_304px CROP_SIZE_PX=304 PATCH_SIZE_PX=152 PATCH_OVERLAP_PX=76 SENSOR=fx10_fx17_trim bash prepare_site1_patch_training.sh
EOF
fi