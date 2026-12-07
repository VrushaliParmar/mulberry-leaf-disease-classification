#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the directory containing the configured class folders.}"

PYTHON="${PYTHON:-python}"
if [[ "${INSTALL_DEPS:-0}" == "1" ]]; then
  "${PYTHON}" -m pip install -r requirements.txt
fi

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
CACHE_DIR="${CACHE_DIR:-${OUTPUT_DIR}/cache}"
args=(
  --data-root "${DATA_ROOT}"
  --out "${OUTPUT_DIR}"
  --cache "${CACHE_DIR}"
)

if [[ -n "${SPLITS:-}" ]]; then
  args+=(--splits "${SPLITS}")
fi
if [[ -n "${MODELS:-}" ]]; then
  args+=(--models "${MODELS}")
fi
if [[ -n "${SEEDS:-}" ]]; then
  args+=(--seeds "${SEEDS}")
fi
if [[ -n "${FOLDS:-}" ]]; then
  args+=(--folds "${FOLDS}")
fi
if [[ -n "${EPOCHS:-}" ]]; then
  args+=(--epochs "${EPOCHS}")
fi
if [[ "${SMOKE:-0}" == "1" ]]; then
  args+=(--smoke)
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  args+=(--dry-run)
fi

"${PYTHON}" src/training/run_experiments.py "${args[@]}"
