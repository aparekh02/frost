#!/usr/bin/env bash
# Frost Bridge compute-node — provision the compute stack on top of a headless Linux.
# Installs Rust, the GPU runtimes that THIS box can actually use (NVIDIA CUDA and/or
# OpenCL for the Mac/Intel GPU), builds the multi-backend launcher, and installs the
# job-runner service. Idempotent; safe to re-run.
#
# Run on the Mac mini:  sudo deploy/compute-node/provision.sh [--with-cuda] [--with-opencl] [--no-service]

. "$(dirname "$0")/lib.sh"
need_linux
need_root

CN="$(CN_DIR)"
[ -r "$CN/.detected" ] || { warn "no .detected found; running preflight first"; bash "$CN/preflight.sh"; }
. "$CN/.detected"

WITH_CUDA=auto; WITH_OPENCL=auto; INSTALL_SERVICE=yes
for a in "$@"; do case "$a" in
  --with-cuda)    WITH_CUDA=yes ;;
  --no-cuda)      WITH_CUDA=no ;;
  --with-opencl)  WITH_OPENCL=yes ;;
  --no-opencl)    WITH_OPENCL=no ;;
  --no-service)   INSTALL_SERVICE=no ;;
  *) die "unknown flag: $a" ;;
esac; done

[ "$WITH_CUDA"   = auto ] && WITH_CUDA=$FB_NVIDIA
[ "$WITH_OPENCL" = auto ] && WITH_OPENCL=$FB_MACGPU
# OpenCL is also worth having on any x86_64 box for the iGPU; default it on there.
[ "$WITH_OPENCL" = no ] && [ "$FB_ARCH" = x86_64 ] && WITH_OPENCL=yes

step "Provisioning plan"
info "arch=$FB_ARCH platform=$FB_PLATFORM gpus=$FB_GPUS"
info "cuda backend : $WITH_CUDA"
info "opencl backend: $WITH_OPENCL"
info "cpu backend  : yes (always)"
info "job service  : $INSTALL_SERVICE"

bash "$CN/stack/10-base.sh"
bash "$CN/stack/20-rust.sh"
[ "$WITH_CUDA"   = yes ] && bash "$CN/stack/30-nvidia-cuda.sh" || info "skipping NVIDIA CUDA"
[ "$WITH_OPENCL" = yes ] && bash "$CN/stack/40-opencl.sh"      || info "skipping OpenCL"

FEATURES=""
[ "$WITH_CUDA"   = yes ] && FEATURES="$FEATURES cuda"
[ "$WITH_OPENCL" = yes ] && FEATURES="$FEATURES opencl"
FB_FEATURES="$(echo "$FEATURES" | xargs | tr ' ' ',')" bash "$CN/stack/50-build-launcher.sh"

if [ "$INSTALL_SERVICE" = yes ]; then
  bash "$CN/stack/60-install-service.sh"
fi

echo
ok "Compute node provisioned."
info "Try it:   fb-compute info"
info "          fb-compute run saxpy --backend cpu    --n 1000000"
[ "$WITH_OPENCL" = yes ] && info "          fb-compute run saxpy --backend opencl --n 1000000"
[ "$WITH_CUDA"   = yes ] && info "          fb-compute run saxpy --backend cuda   --n 1000000"
info "Jobs:     drop *.toml job files into /var/lib/fb-compute/jobs (see README)."
