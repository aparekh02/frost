#!/usr/bin/env bash
# Frost Bridge compute-node — preflight.
# Detects the hardware/OS of THIS machine (the Mac mini), reports exactly what the
# provisioning will and will not be able to do, and writes deploy/compute-node/.detected
# so the other scripts agree on the same picture. Read-only; changes nothing.

. "$(dirname "$0")/lib.sh"
need_linux

step "Frost Bridge compute-node preflight"

ARCH="$(detect_arch)"
PLATFORM="$(detect_platform)"
GPUS="$(detect_gpus | sort -u | paste -sd, -)"
[ -n "$GPUS" ] || GPUS="(none detected)"

DISTRO="unknown"; VERSION=""
if [ -r /etc/os-release ]; then . /etc/os-release; DISTRO="${ID:-unknown}"; VERSION="${VERSION_ID:-}"; fi

info "Architecture : $ARCH"
info "Platform     : $PLATFORM"
info "Distro       : $DISTRO $VERSION"
info "GPUs         : $GPUS"
info "Kernel       : $(uname -r)"
info "Memory       : $(awk '/MemTotal/{printf "%.1f GiB", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo '?')"

echo
step "Backend availability on this machine"

NVIDIA=no; OPENCL=likely; MACGPU=no
if has_nvidia; then
  NVIDIA=yes
  ok  "NVIDIA GPU present  -> real CUDA backend available (install CUDA toolkit)."
else
  warn "No NVIDIA GPU       -> the 'cuda' backend will be unavailable on this box."
  warn "                       (Mac minis have no NVIDIA GPU; Apple Silicon can't use eGPUs."
  warn "                        A real CUDA backend needs an Intel Mac mini + NVIDIA eGPU.)"
fi

case "$PLATFORM" in
  apple-silicon)
    MACGPU=yes
    ok   "Apple GPU on SoC   -> reachable on Linux via Mesa (Asahi) OpenCL/rusticl -> 'opencl' backend."
    warn "Apple GPU OpenCL (rusticl) is community/experimental; coverage varies by kernel."
    warn "This repo's fb-cuda (Metal) still does NOT run on Linux — Metal is macOS-only." ;;
  x86_64)
    ok   "Intel/AMD iGPU or NVIDIA -> 'opencl' backend via Mesa rusticl / vendor ICD." ;;
  *)
    warn "Non-Apple arm64 -> OpenCL depends on the vendor's ICD." ;;
esac

ok "CPU backend         -> always available (portable Rust)."

echo
step "What install modes make sense here"
if [ "$PLATFORM" = "apple-silicon" ]; then
  warn "Clean reinstall on Apple Silicon canNOT use a generic Ubuntu ISO and canNOT remove"
  warn "the macOS stub (the boot chain needs it). Use the in-place strip-down, or re-run the"
  warn "Asahi/Ubuntu-Asahi installer from macOS. See clean-reinstall/README-apple-silicon.md."
else
  ok "Intel: both in-place strip-down and full clean reinstall (Ubuntu Server autoinstall) work."
fi

# Persist the detection for the other scripts.
OUT="$(CN_DIR)/.detected"
cat > "$OUT" <<EOF
# written by preflight.sh on $(date -u +%FT%TZ)
FB_ARCH=$ARCH
FB_PLATFORM=$PLATFORM
FB_DISTRO=$DISTRO
FB_GPUS="$GPUS"
FB_NVIDIA=$NVIDIA
FB_MACGPU=$MACGPU
EOF
echo
ok "Detection written to $OUT"
info "Next: review deploy/compute-node/README.md, then run the install mode you chose."
