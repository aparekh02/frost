#!/usr/bin/env bash
# Provision a Mac mini (macOS, Apple Silicon) as a Frost Bridge compute node:
# build the release binaries, install frostd + the cuda-quantum capsule, and register
# frostd as a low-level launchd service. macOS stays the bottom-level OS that owns the GPU
# (Metal); capsules are Seatbelt containers that run CUDA + quantum + Rust via fb-cuda.
#
# Run on the Mac mini:  sudo deploy/macos/install.sh
set -euo pipefail

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "this is the macOS installer; run it on the Mac mini (macOS), not Linux"
[ "$(uname -m)" = "arm64" ] || warn "not arm64 ($(uname -m)); fb-cuda targets Apple Silicon + Metal"
[ "$(id -u)" -eq 0 ] || die "run as root: sudo $0"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_DIR=/usr/local/bin
STATE_DIR=/usr/local/var/frostbridge
PLIST=/Library/LaunchDaemons/com.frostbridge.frostd.plist
CALLER="${SUDO_USER:-$(id -un)}"

say "Checking toolchain"
command -v cargo >/dev/null 2>&1 || die "Rust not found. Install it first: https://rustup.rs (as $CALLER, not root)"

say "Building release binaries (frostd, cuda-quantum, fb-cuda)"
# Build as the invoking user so cargo uses their toolchain/cache, not root's.
sudo -u "$CALLER" bash -lc "cd '$REPO_ROOT' && cargo build --release -p frostd -p workloads -p fb-cuda"

say "Installing binaries to $BIN_DIR"
install -d "$BIN_DIR" "$STATE_DIR"
install -m 0755 "$REPO_ROOT/target/release/frostd" "$BIN_DIR/frostd"
install -m 0755 "$REPO_ROOT/target/release/cuda-quantum" "$BIN_DIR/cuda-quantum"
# The libcuda-style shim, for programs that dlopen a CUDA driver.
[ -f "$REPO_ROOT/target/release/libfb_cuda.dylib" ] && install -m 0755 "$REPO_ROOT/target/release/libfb_cuda.dylib" "$BIN_DIR/libfb_cuda.dylib" || true

say "Installing launchd service"
install -m 0644 "$(dirname "$0")/com.frostbridge.frostd.plist" "$PLIST"
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load -w "$PLIST"
sleep 1
if launchctl list | grep -q com.frostbridge.frostd; then
  say "frostd service loaded (socket: /var/run/frostd.sock)"
else
  warn "service not listed; check /var/log/frostd.err.log"
fi

cat <<EOF

$(say "Done.")
Verify the GPU compute path (runs the CUDA + quantum capsule in a Seatbelt sandbox):
    frostd run --json capsules/cuda-quantum.toml      # from $REPO_ROOT

Broker control:
    frostd ctl --socket /var/run/frostd.sock ps
    tail -f /var/log/frostd.err.log

NOTE: Metal from a root LaunchDaemon can be restricted on some macOS versions (no GUI
session). If 'frostd ctl ps' works but GPU capsules fail to get a device, use the LaunchAgent
+ auto-login fallback described in deploy/macos/README.md.
EOF
