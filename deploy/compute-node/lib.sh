#!/usr/bin/env bash
# Shared helpers for the Frost Bridge compute-node provisioning scripts.
# Source this from the other scripts:  . "$(dirname "$0")/lib.sh"
#
# Intentionally POSIX-bash, no external deps beyond coreutils + the tools each
# script checks for. Safe to source more than once.

set -euo pipefail

# ----------------------------------------------------------------------------- logging
_c()      { [ -t 1 ] && printf '\033[%sm' "$1" || true; }
info()    { printf '%s[ info]%s %s\n'  "$(_c '1;34')" "$(_c 0)" "$*"; }
ok()      { printf '%s[  ok ]%s %s\n'  "$(_c '1;32')" "$(_c 0)" "$*"; }
warn()    { printf '%s[warn ]%s %s\n'  "$(_c '1;33')" "$(_c 0)" "$*" >&2; }
err()     { printf '%s[error]%s %s\n'  "$(_c '1;31')" "$(_c 0)" "$*" >&2; }
die()     { err "$*"; exit 1; }
step()    { printf '\n%s==>%s %s\n' "$(_c '1;36')" "$(_c 0)" "$*"; }

# ----------------------------------------------------------------------------- guards
need_cmd()  { command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"; }
have_cmd()  { command -v "$1" >/dev/null 2>&1; }
need_linux(){ [ "$(uname -s)" = "Linux" ] || die "this script must run on the Linux Mac mini, not on macOS ($(uname -s) detected)"; }
need_root() { [ "$(id -u)" -eq 0 ] || die "run as root (sudo $0 ...)"; }

# A destructive-action gate. Requires the operator to type the exact phrase.
confirm_phrase() {
  local phrase="$1" ans
  warn "This step is DESTRUCTIVE: $2"
  printf 'Type exactly  %s  to proceed: ' "$phrase"
  read -r ans
  [ "$ans" = "$phrase" ] || die "confirmation did not match; aborting."
}

# ----------------------------------------------------------------------------- detection
# Normalised CPU architecture: "arm64" (Apple Silicon) or "x86_64" (Intel) or raw.
detect_arch() {
  case "$(uname -m)" in
    aarch64|arm64) echo arm64 ;;
    x86_64|amd64)  echo x86_64 ;;
    *)             uname -m ;;
  esac
}

# "apple" if this looks like an Apple Silicon Mac under Asahi, else "generic".
detect_platform() {
  if [ "$(detect_arch)" = "arm64" ] && { [ -d /proc/device-tree ] && grep -qi apple /proc/device-tree/compatible 2>/dev/null; }; then
    echo apple-silicon
  elif [ "$(detect_arch)" = "arm64" ]; then
    echo arm64-generic
  else
    echo x86_64
  fi
}

# Echoes one GPU token per line: nvidia / apple / intel / amd
detect_gpus() {
  local found=0
  if have_cmd lspci; then
    lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' | while read -r line; do
      case "$line" in
        *NVIDIA*|*[Nn]vidia*) echo nvidia ;;
        *Apple*)              echo apple ;;
        *Intel*)              echo intel ;;
        *AMD*|*ATI*)          echo amd ;;
      esac
    done
    found=1
  fi
  # Apple Silicon GPU is on the SoC and may not show in lspci; infer from platform.
  if [ "$(detect_platform)" = "apple-silicon" ]; then echo apple; fi
  [ "$found" = 1 ] || true
}

has_nvidia() { detect_gpus | grep -q '^nvidia$'; }
has_apple()  { detect_gpus | grep -q '^apple$'; }

# ----------------------------------------------------------------------------- misc
REPO_ROOT() { cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd; }   # frost-bridge/
CN_DIR()    { cd "$(dirname "${BASH_SOURCE[0]}")" && pwd; }         # deploy/compute-node/

# apt helper that is quiet and non-interactive.
apt_install() {
  need_root
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
}
