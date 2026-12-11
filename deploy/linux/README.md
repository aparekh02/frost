# Frost Bridge on Linux (Asahi / Fedora on Apple Silicon, or any Linux)

The same stack as on macOS — **`frostd` broker → sandboxed capsule → `fb-cuda` (CUDA-C +
quantum) and the GPU plane** — built on Linux-native mechanisms instead of Seatbelt and Metal:

| macOS                                   | Linux                                                                      |
|-----------------------------------------|----------------------------------------------------------------------------|
| Seatbelt (`sandbox-exec`) profile        | unprivileged **user + net + IPC namespaces**, **Landlock** (fs, TCP, abstract-socket & signal scoping, pathname-UNIX-socket connect on ABI ≥ 9), **seccomp** (no fork/exec of new processes, no ptrace/mount/bpf/io_uring/…) |
| QoS classes / P- vs E-cores              | CPU affinity to P- or E-cores (from `cpu_capacity`) + nice                   |
| Mach real-time thread policy             | `SCHED_DEADLINE` → `SCHED_FIFO` → **rtkit**, brokered by frostd per capsule, bounded by `RLIMIT_RTTIME` |
| `os_sync_wait_on_address`                | shared `futex`                                                              |
| Metal (`MTLDevice`, MSL)                 | **Vulkan** (Asahi *Honeykrisp* on Apple GPUs; any Mesa/vendor driver; llvmpipe fallback), GLSL → SPIR-V in-process (naga) |
| arena = file mapping wrapped zero-copy   | arena = memfd control pages + **dma-buf** GPU data region (or imported host memory), mapped contiguously — still zero-copy |
| `fb-cuda`: CUDA-C → MSL                  | `fb-cuda`: CUDA-C → GLSL, `libfb_cuda.so`                                    |

The wire protocols are unchanged: capsules speak the same arena/ring ABI and newline-JSON
control channel, `frostd serve`/`frostd ctl` use the same unix-socket RPC, and trust
domains / `--isolate` still run one broker process per domain driven over that RPC. The
only additions are two inherited fds on Linux: `FROST_ARENA_DATA_FD` (the dma-buf) and
`FROST_SCHED_FD` (the real-time request channel).

## Build and install

```sh
deploy/linux/build.sh --release      # host toolchain, or a toolbox if the host has no gcc
deploy/linux/install.sh              # ~/.local/bin + systemd *user* service
frostd info
frostd gpu-selftest                  # probe the GPU stage by stage (each in a child, with a timeout)
```

`build.sh` exists because immutable desktops (Fedora Atomic, Gravity) ship no C linker:
it builds in a `toolbox` and the binaries run on the host (they only need glibc,
`libvulkan.so.1` and the Mesa ICDs).

## Run

```sh
frostd run --json capsules/probe.toml           # what a capsule can and cannot do
frostd run --json capsules/cuda-quantum.toml    # CUDA + quantum in one sandboxed capsule
frostd profile capsules/cuda-quantum.toml       # print the Landlock/seccomp/namespace policy
frostd serve &                                   # long-lived broker
frostd ctl launch capsules/infer-mlp.toml; frostd ctl ps; frostd ctl shutdown
```

## GPU selection and safety valves

| Variable              | Effect                                                                    |
|-----------------------|---------------------------------------------------------------------------|
| `FROST_VK_DEVICE`     | device name substring or index; `cpu` = llvmpipe. Default: hardware first, software last, falling back automatically if a device fails to initialize. |
| `FROST_VK_TIMESTAMPS` | `1`/`0`: GPU timestamp queries for `gpu_ns` accounting. Default **off on hardware drivers** (host-timed instead), on for llvmpipe. |
| `FROST_VK_TIMEOUT_MS` | bound on every GPU wait (default 60000); a hung submission is reported, not waited on forever. |
| `FROST_VK_ARENA`      | `dmabuf` / `host`: how arenas are shared (default dma-buf, falling back to host-pointer import). |

`VK_*`, `MESA_*`, `LP_*` and `FROST_VK_*` are passed through to capsules.

### Note on the Apple M4 under Asahi (experimental `asahi_m4` + Honeykrisp)

During bring-up on an M4 Mac mini (kernel `7.1.13-…gravity…+16k`, Mesa 26.3-devel) the
first compute submission that combined shared memory, barriers, push descriptors and
TOP/BOTTOM-of-pipe timestamp queries hung the GPU (`asahi_m4: submission pipeline failed:
ETIMEDOUT`); afterwards every new GPU context failed (`DRM_IOCTL_ASAHI_VM_BIND: EIO`) and
only llvmpipe enumerated. That needs a **reboot** to recover. Hence the defaults above
(timestamps off on hardware, bounded waits, automatic llvmpipe fallback) and
`frostd gpu-selftest`, which exercises noop → vadd → shared-memory GEMV → SHA-256 → custom
kernel → rasterizer → timestamps one stage at a time in a disposable child process and
stops at the first failure or hang. Run it after a reboot before putting real work on the
GPU.
