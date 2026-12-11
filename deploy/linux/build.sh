#!/usr/bin/env bash
# Build the workspace on Linux. Uses the host toolchain if there is a C linker, otherwise a
# toolbox container (Fedora Atomic / Gravity-style hosts ship no gcc). Binaries are run on
# the host either way — they only need glibc, libvulkan.so.1 and the Mesa ICDs.
#
#   deploy/linux/build.sh [--release] [extra cargo args]
#   FROST_TOOLBOX=frost-build deploy/linux/build.sh --release
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
box="${FROST_TOOLBOX:-frost-build}"
cargo="${CARGO:-$HOME/.cargo/bin/cargo}"
if command -v cc >/dev/null 2>&1; then
  cd "$repo" && exec "$cargo" build --workspace "$@"
fi
if ! command -v toolbox >/dev/null 2>&1; then
  echo "no C linker and no toolbox: install gcc (or toolbox) first" >&2; exit 1
fi
if ! toolbox list -c 2>/dev/null | grep -q " $box "; then
  echo "creating toolbox '$box' (gcc + Vulkan headers)…"
  toolbox create -y "$box"
  toolbox run -c "$box" sudo dnf install -y gcc vulkan-loader-devel
fi
exec toolbox run -c "$box" bash -lc "cd '$repo' && '$cargo' build --workspace $*"
