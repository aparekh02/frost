#!/usr/bin/env bash
# NVIDIA driver + CUDA toolkit for the real-CUDA backend. x86_64 only; a Mac mini only
# has an NVIDIA GPU if it is an Intel model with an NVIDIA Thunderbolt eGPU attached.
. "$(dirname "$0")/../lib.sh"
need_linux; need_root

step "NVIDIA CUDA toolkit"
if [ "$(detect_arch)" != "x86_64" ]; then
  warn "arch is $(detect_arch); NVIDIA CUDA is x86_64-only. Skipping."
  exit 0
fi
if ! has_nvidia; then
  warn "No NVIDIA GPU detected by lspci. If your eGPU is not plugged in/powered, connect it"
  warn "and re-run. Skipping CUDA install for now."
  exit 0
fi

# Ubuntu ships a CUDA toolkit; the vendor repo gives newer ones. Use the distro packages
# for robustness (driver via ubuntu-drivers, toolkit via apt). Operator can swap to the
# NVIDIA network repo later if they need a specific CUDA version.
step "NVIDIA driver"
apt_install ubuntu-drivers-common
ubuntu-drivers autoinstall || warn "ubuntu-drivers autoinstall reported an issue; review manually"

step "CUDA toolkit (nvcc, headers, libcuda)"
apt_install nvidia-cuda-toolkit

if have_cmd nvcc; then ok "nvcc: $(nvcc --version | tail -1)"; else warn "nvcc not on PATH yet (may need reboot for the driver)"; fi
warn "A reboot is usually required after the first driver install. After reboot, verify with: nvidia-smi"
