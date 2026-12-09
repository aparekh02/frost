# Frost Bridge compute node — provisioning a Mac mini as a Linux CUDA/Rust worker

> **If your goal is to run this repo's `fb-cuda` (CUDA + quantum on Metal), use
> [`../macos/`](../macos/README.md) instead.** `fb-cuda` is Metal-only and does not run on
> Linux. This Linux toolkit is for the *other* case: a headless Rust node whose "GPU" is real
> NVIDIA (Intel Mac mini + eGPU) or the Mac GPU via OpenCL — never `fb-cuda`.


This directory turns a Mac mini into a lean, headless Linux machine focused on one job:
running compute kernels (NVIDIA CUDA **and** the Mac's own GPU) and Rust programs, with a
small job runner. Everything here runs **on the Mac mini after you pull this branch** —
nothing runs on your MacBook.

> Scripts are written to be run on the target. They were authored on an Apple Silicon
> MacBook (a different machine and OS), so the Linux-only and GPU paths are built and
> verified by the provisioning step **on the Mac mini itself**. The CPU path and the
> launcher core are verified.

## Read this first — the hard constraints

- **This repo's `fb-cuda` (the CUDA-compat + quantum layer) is macOS/Metal-only.** It links
  Apple's Metal; it does **not** build or run on Linux. So a Linux Mac mini **cannot** run
  `fb-cuda`, `frostd`, or the quantum kernels from this repo. To run *those*, the box would
  need macOS.
- **Real NVIDIA CUDA needs an NVIDIA GPU.** A Mac mini has none. Only an **Intel** Mac mini
  with an **NVIDIA Thunderbolt eGPU** can do real CUDA on Linux. Apple Silicon cannot use
  eGPUs at all.
- **The Mac's own GPU** is still usable on Linux — through **OpenCL** (Mesa `rusticl` on
  Apple Silicon/Asahi, or the Intel/AMD ICD on Intel), *not* CUDA or Metal.

So on Linux this box gives you a **unified launcher** (`fb-compute`) where you choose the
backend per kernel:

| Backend  | Hardware it uses                              | Kernel language | Needs            |
|----------|-----------------------------------------------|-----------------|------------------|
| `cuda`   | real NVIDIA GPU / eGPU (Intel Mac mini only)  | CUDA C (→PTX)   | NVIDIA + driver  |
| `opencl` | the Mac/Intel/AMD GPU on Linux                | OpenCL C        | an OpenCL ICD    |
| `cpu`    | the CPU (always)                              | built-in Rust   | nothing          |

The same SAXPY/vadd kernel ships as **both** CUDA C (`kernels/*.cu`) and OpenCL C
(`kernels/*.cl`) — that is the "customize CUDA for this box": one workflow, you pick the
silicon.

## Quick start (on the Mac mini)

```sh
git clone --branch gravity https://github.com/aparekh02/frost.git
cd frost/deploy/compute-node

# 1. See what this machine can actually do (read-only).
sudo ./preflight.sh

# 2a. Recommended: convert the existing Kubuntu into a headless compute node (no wipe).
sudo ./in-place/strip-to-headless.sh
# ...or 2b. Full clean reinstall — see "Install modes" below.

# 3. Install Rust + the GPU runtimes this box supports, build the launcher, start the service.
sudo ./provision.sh

# 4. Use it.
fb-compute info
fb-compute run saxpy --backend cpu    --n 1000000
fb-compute run saxpy --backend opencl --n 1000000     # if OpenCL present
fb-compute run saxpy --backend cuda   --n 1000000     # if NVIDIA present
```

`provision.sh` auto-selects backends from `preflight`'s detection. Force them with
`--with-cuda / --no-cuda / --with-opencl / --no-opencl`, or skip the service with
`--no-service`.

## Install modes

You asked for both; both are here.

### In-place strip-down (recommended) — `in-place/strip-to-headless.sh`
Removes KDE/desktop packages and disables the graphical target, turning the current install
into a headless server. **No repartitioning, no disk wipe, no data loss.** Reversible
(`systemctl set-default graphical.target` + reinstall the desktop). Works on any
architecture.

### Full clean reinstall — `clean-reinstall/`
- **Intel Mac mini:** `make-bootable-usb.sh <ubuntu-server.iso> /dev/sdX` writes the Ubuntu
  Server installer plus an unattended autoinstall (`user-data`) that **wipes the whole disk**
  and installs fresh. Edit `user-data` first (username, password hash, SSH key). Run it from
  a *working* machine, then boot the Mac mini from the USB.
- **Apple Silicon Mac mini:** a generic ISO will **not** work and macOS **cannot** be fully
  removed. See `clean-reinstall/README-apple-silicon.md` (use Asahi/Ubuntu-Asahi; prefer the
  in-place path).

## The launcher — `fb-compute`

```
fb-compute info
fb-compute run <saxpy|vadd> --backend <cpu|opencl|cuda> [--n N] [--a A]
                            [--source FILE] [--name ENTRY] [--no-verify] [--json]
fb-compute daemon --jobs-dir DIR --results-dir DIR [--interval-s S] [--once]
```

Every run verifies the GPU result against the CPU reference (disable with `--no-verify`).

### Custom kernels ("customize CUDA")
Launch your own kernel source on the GPU backends. It must match the 1D ABI of the built-in
it stands in for:

- **saxpy**: `(float a, const float* x, float* y, uint n)` → writes `y`
- **vadd**:  `(const float* a, const float* b, float* c, uint n)` → writes `c`

```sh
# your own OpenCL C kernel named "saxpy", run on the Mac GPU:
fb-compute run saxpy --backend opencl --source my_saxpy.cl --name saxpy --n 1000000
# your own CUDA C kernel, run on NVIDIA (compiled to PTX by nvrtc):
fb-compute run saxpy --backend cuda   --source my_saxpy.cu --name saxpy --n 1000000
```

Device selection for OpenCL: `FB_OCL_PLATFORM` / `FB_OCL_DEVICE` (indices from `clinfo -l`);
otherwise the first GPU device is chosen.

## Managing jobs

`provision.sh` installs a systemd service (`fb-compute.service`, user `fbcompute`) that
watches `/var/lib/fb-compute/jobs` for `*.toml` job files, runs each on its chosen backend,
writes `<name>.json` into `/var/lib/fb-compute/results`, and renames the job to `.done`.

A job file (see `examples/`):

```toml
kernel  = "saxpy"      # saxpy | vadd
backend = "cuda"       # cpu | opencl | cuda
n       = 1000000
a       = 2.0          # saxpy scalar (optional)
verify  = true         # optional, default true
# source_file = "my_saxpy.cu"   # optional custom kernel (path relative to the jobs dir)
# name        = "saxpy"         # optional entry-point name
```

Submit and watch:
```sh
sudo cp examples/saxpy-cpu.toml /var/lib/fb-compute/jobs/
journalctl -u fb-compute -f
cat /var/lib/fb-compute/results/saxpy-cpu.json
```

## Troubleshooting

- `fb-compute info` shows `opencl … no usable device` → install/enable an ICD
  (`stack/40-opencl.sh`), then `clinfo -l`. On Asahi the Apple GPU needs a recent Mesa with
  `RUSTICL_ENABLE=asahi`.
- `cuda … no usable device` → `nvidia-smi`; a reboot is usually needed after the first driver
  install; confirm the eGPU is connected/powered.
- Rebuild the launcher with different backends:
  `cd launcher && cargo build --release --features opencl,cuda`.

## Layout

```
preflight.sh              detect arch/GPU/distro; write .detected
in-place/                 strip-to-headless.sh  (safe, no wipe)
clean-reinstall/          Ubuntu autoinstall + make-bootable-usb.sh + Apple-Silicon notes
provision.sh              orchestrates the stack
stack/                    10-base 20-rust 30-nvidia-cuda 40-opencl 50-build-launcher 60-service
launcher/                 the fb-compute multi-backend launcher (standalone cargo project)
  src/backend/{cpu,opencl,cuda}.rs
  kernels/{saxpy,vadd}.{cl,cu}
examples/                 sample job files
```
