#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

GEM5_DIR="${GEM5_DIR:-${PARENT_DIR}/gem5}"
ENV_DIR="${ENV_DIR:-${PARENT_DIR}/.gem5-env}"
GEM5_BIN="${GEM5_BIN:-${GEM5_DIR}/build/NULL/gem5.opt}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/m5out/default}"
DEBUG_FLAGS="${DEBUG_FLAGS-}"

if [[ -d "${ENV_DIR}/lib" ]]; then
  export LD_LIBRARY_PATH="${ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi

mkdir -p "${OUT_DIR}"

EXTRA_ARGS=()
if [[ -n "${DEBUG_FLAGS}" ]]; then
  EXTRA_ARGS+=("--debug-flags=${DEBUG_FLAGS}")
fi

exec "${GEM5_BIN}" \
  --outdir="${OUT_DIR}" \
  "${EXTRA_ARGS[@]}" \
  "${REPO_DIR}/configs/run_accel.py" "$@"
