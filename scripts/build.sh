#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

# Configurable paths (override via environment variables for your machine)
GEM5_DIR="${GEM5_DIR:-${PARENT_DIR}/gem5}"
ENV_DIR="${ENV_DIR:-${PARENT_DIR}/.gem5-env}"
EXTRAS_DIR="${REPO_DIR}/src/accel"
JOBS="${1:-$(nproc)}"

if [[ -d "${ENV_DIR}" ]]; then
  export PATH="${ENV_DIR}/bin:${PATH}"
  export CPATH="${ENV_DIR}/include:${CPATH:-}"
  export LIBRARY_PATH="${ENV_DIR}/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="${ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
  export PKG_CONFIG_PATH="${ENV_DIR}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
fi

cd "${GEM5_DIR}"
exec scons --ignore-style build/NULL/gem5.opt "EXTRAS=${EXTRAS_DIR}" -j "${JOBS}"
