#!/usr/bin/env bash
# OpenCL runtime for the "Mac hardware" GPU backend on Linux. OpenCL is the portable,
# CUDA-like path that reaches the Apple GPU (Asahi Mesa rusticl), Intel iGPU, and AMD.
# Its kernels are OpenCL C — nearly identical to CUDA C — which is why the launcher uses
# it as the customize-CUDA path on non-NVIDIA hardware.
. "$(dirname "$0")/../lib.sh"
need_linux; need_root

step "OpenCL runtime + loader"
# ICD loader + headers (to build the launcher's opencl feature), clinfo to verify.
apt_install ocl-icd-opencl-dev ocl-icd-libopencl1 opencl-headers clinfo

PLATFORM="$(detect_platform)"
case "$PLATFORM" in
  apple-silicon)
    step "Apple GPU OpenCL via Mesa rusticl (Asahi)"
    # rusticl is Mesa's Rust OpenCL implementation; on Asahi it drives the Apple GPU.
    apt_install mesa-opencl-icd || warn "mesa-opencl-icd not available in this repo; see README (Asahi Mesa)"
    # rusticl must be explicitly enabled and told which drivers to expose.
    cat > /etc/profile.d/rusticl.sh <<'EOF'
# Enable Mesa rusticl and expose the Apple GPU (asahi) to OpenCL.
export RUSTICL_ENABLE=asahi
EOF
    chmod 0644 /etc/profile.d/rusticl.sh
    warn "Apple-GPU OpenCL (rusticl/asahi) is experimental. If clinfo shows no Apple device,"
    warn "you likely need a newer Mesa than the distro ships — see clean-reinstall notes / README." ;;
  x86_64)
    step "Intel/AMD GPU OpenCL"
    apt_install intel-opencl-icd mesa-opencl-icd 2>/dev/null || \
      apt_install mesa-opencl-icd || warn "install a vendor OpenCL ICD for your iGPU/dGPU" ;;
  *)
    warn "Install the vendor OpenCL ICD for your GPU; see 'clinfo' output." ;;
esac

if have_cmd clinfo; then
  info "OpenCL platforms/devices visible now:"
  clinfo -l 2>/dev/null || clinfo 2>/dev/null | grep -Ei 'platform name|device name' || true
fi
ok "OpenCL runtime installed (verify devices with: clinfo -l)"
