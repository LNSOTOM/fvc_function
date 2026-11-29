#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_ONLY_FILE="${TRAIN_ONLY_FILE:-${ROOT}/phase_3_models/unet_site_models/train_only_tiles.txt}"

SRC_DIR="${SRC_DIR:-}"
DST_DIR="${DST_DIR:-}"
ALLOW_IDS="${ALLOW_IDS:-}"

if [[ -z "${SRC_DIR}" || -z "${DST_DIR}" ]]; then
  cat >&2 <<EOF
Usage:
  SRC_DIR=/path/to/src DST_DIR=/path/to/dst bash scripts/filter_predictor_tiles_by_id.sh

Optional:
  ALLOW_IDS=22,26,55,65,71,93,96,109,113,182,205
  TRAIN_ONLY_FILE=/path/to/train_only_tiles.txt

Behavior:
  - If ALLOW_IDS is set, only those tile IDs are kept.
  - Otherwise, IDs listed in TRAIN_ONLY_FILE are excluded.
EOF
  exit 1
fi

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "Missing source dir: ${SRC_DIR}" >&2
  exit 1
fi

mkdir -p "${DST_DIR}"

declare -A keep_ids=()

if [[ -n "${ALLOW_IDS}" ]]; then
  IFS=',' read -r -a raw_ids <<< "${ALLOW_IDS}"
  for raw_id in "${raw_ids[@]}"; do
    tile_id="$(printf '%s' "${raw_id}" | xargs)"
    if [[ -n "${tile_id}" ]]; then
      keep_ids["${tile_id}"]=1
    fi
  done
else
  if [[ ! -f "${TRAIN_ONLY_FILE}" ]]; then
    echo "Missing train-only file: ${TRAIN_ONLY_FILE}" >&2
    exit 1
  fi

  while IFS= read -r line; do
    tile_id="$(printf '%s' "${line}" | sed 's/#.*$//' | xargs)"
    if [[ -n "${tile_id}" ]]; then
      keep_ids["${tile_id}"]=0
    fi
  done < "${TRAIN_ONLY_FILE}"
fi

shopt -s nullglob

copied=0
skipped=0
for src_path in "${SRC_DIR}"/*; do
  base_name="$(basename "${src_path}")"

  if [[ ! -f "${src_path}" || "${base_name}" == .* ]]; then
    continue
  fi

  if [[ ! "${base_name}" =~ ^tiles_[A-Za-z0-9]+_([0-9]+)(\.|$) ]]; then
    continue
  fi
  tile_id="${BASH_REMATCH[1]}"

  if [[ -n "${ALLOW_IDS}" ]]; then
    if [[ -z "${keep_ids[${tile_id}]+x}" ]]; then
      ((skipped+=1))
      continue
    fi
  else
    if [[ "${keep_ids[${tile_id}]:-1}" == "0" ]]; then
      ((skipped+=1))
      continue
    fi
  fi

  cp -f "${src_path}" "${DST_DIR}/${base_name}"
  ((copied+=1))
done

echo "Filtered predictor folder"
echo "  src_dir:    ${SRC_DIR}"
echo "  dst_dir:    ${DST_DIR}"
echo "  copied:     ${copied}"
echo "  skipped:    ${skipped}"

echo "  kept IDs:"
find "${DST_DIR}" -maxdepth 1 -type f \
  | sed 's#^.*/##' \
  | grep -E '^tiles_[A-Za-z0-9]+_[0-9]+' \
  | sed -E 's/^tiles_[A-Za-z0-9]+_([0-9]+).*$/\1/' \
  | sort -n -u \
  | sed 's/^/    /'