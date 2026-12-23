# Frost Bridge — Architecture

A native runtime that runs latency-critical Rust workloads (AI inference, low-latency
network and crypto services, GPU graphics) in isolated **capsules** and gives them brokered,
zero-copy access to the GPU and unified memory. It runs on **macOS** (Seatbelt + Metal) and
on **Linux** (namespaces + Landlock + seccomp + Vulkan; primary target: Apple Silicon under
Asahi-derived kernels such as Gravity). The first half of this document describes the design
in its original macOS form; everything platform-neutral (ABI, scheduler, trust domains,
graphics plane) applies to both. [§ Linux](#linux-port-asahi-on-apple-silicon-or-any-linux-with-vulkan)
then describes how every layer works on Linux, including the GPU plane internals, `fb-cuda`,
the AI and network/crypto paths, resource management, and a reference of every manifest field
and environment variable.

Contents: Why not Docker · Components · Data plane · Trust boundary · Scheduling · Trust
domains · Gravity graphics plane · Measured (macOS) · Negative results · Limits · **Linux
port**: capsule lifecycle · sandbox · network & raw sockets · real-time & RTTIME watchdog ·
Vulkan GPU plane · `fb-cuda` · GEMM engines · AI inference · network & crypto · resource
management · reference (manifest, env, CLI) · measured (Linux) · root causes found.

## Why not Docker?

On macOS, Docker (and Apple's `container`) run Linux inside a VM. The VM has **no Metal
access**, its memory is a separate guest pool rather than the GPU-visible unified memory,
and every syscall/IPC crosses a hypervisor. For local inference and GPU crypto kernels
that's disqualifying. Frost Bridge isolates with the primitives the XNU kernel *does*
provide natively, and puts one trusted process, `frostd`, in charge of the GPU.

| Concern            | Docker on macOS               | Frost Bridge capsule                                       |
|--------------------|-------------------------------|------------------------------------------------------------|
| GPU                | none (VM)                     | Metal, brokered by `frostd`, zero-copy unified memory       |
| GPU isolation      | n/a                           | per trust domain: a separate broker process = a separate GPU address space |
| Filesystem/network | Linux namespaces in a VM      | Seatbelt (SBPL) deny-by-default profile                     |
| CPU placement      | VM vCPUs                      | QoS class → P-cores vs E-cores (verified: E-only = CPUs 0–5)|
| CPU real-time      | n/a                           | Mach `THREAD_TIME_CONSTRAINT_POLICY` (p99 wake 4.8 µs)      |
| Memory limit       | cgroup in VM                  | phys_footprint watchdog (2 ms) + jetsam attr (root only)    |
| GPU time/memory    | n/a                           | per-capsule share: `max_percent` time cap, `max_inflight` occupancy cap, arena = hard memory cap |
| Startup            | container + VM                | ~14 ms sandboxed, ~2.4 ms unsandboxed                       |

## Components

```
                         ┌──────────────────────── frostd (trusted) ───────────────────────┐
 frostd ctl ──unix sock──▶ serve loop ── launch ──▶ fb-capsule::spawn                         │
                         │                          (posix_spawn SETEXEC: QoS, pgroup,       │
                         │                           CLOEXEC_DEFAULT, rlimits, sandbox-exec)  │
                         │                                                                   │
                         │  ┌ dispatcher thread (QoS UI / optional RT) ────────────────────┐ │
                         │  │ for lane in lanes by priority:                               │ │
                         │  │   pop Jobs ─▶ validate ─▶ [split if yielding] ─▶ encode      │ │
                         │  │   per-capsule MTLCommandQueue ─▶ commit ─▶ poll ─▶ Completion│ │
                         │  │ token bucket · in-flight cap · backpressure · keep-warm      │ │
                         │  └──────────────────────────────────────────────────────────────┘ │
                         │  watchdog (footprint)  control thread/capsule  reaper (wait4)     │
                         └───────────▲──────────────────────────▲────────────────────────────┘
                                     │ MTLBuffer(bytesNoCopy)    │ JSON lines (socketpair fd)
                     ┌───────────────┴──────────────┐            │
  unified memory ──▶ │ arena (file-backed, unlinked) │◀── mmap ── capsule (sandboxed, no GPU
                     │ header · submit ring · compl. │            entitlement, no FS, no net)
                     │ ring · data region            │            links fb-client
                     └───────────────────────────────┘
```

| Crate        | Role |
|--------------|------|
| `fb-core`    | ABI (arena header, `Job`, `Completion`), SPSC rings in shared memory, arenas, manifest, wire protocol (`proto.rs`: control/sched messages, raw-socket kinds), scheduling (RT, QoS/affinity, rusage, the Linux RTTIME watchdog), `os_sync_wait_on_address` / futex doorbells |
| `fb-gpu`     | GPU plane. `metal.rs` (macOS) and `vulkan.rs` (Linux): device, per-capsule queues, kernel registry (built-in MSL/GLSL + custom), zero-copy arena wrap, validated batch encoding, job splitting, completion detection, and the **hardware render pipeline** (vertex+fragment) for the graphics plane |
| `fb-cuda`    | CUDA-compatible runtime: CUDA Driver/Runtime C ABI (`libfb_cuda.dylib`/`.so`), CUDA-C→MSL (macOS) or CUDA-C→GLSL (Linux) translation, stream-recorded launches, SGEMM engines (GPU kernel + Accelerate/AMX on macOS, NEON on Linux), CUDA-Q-style quantum simulators (a dense statevector up to 30 qubits, and a matrix-product-state engine for 100k+ lowly entangled qubits). Not NVIDIA CUDA — a compatibility layer. See `crates/fb-cuda/README.md` |
| `fb-capsule` | Sandbox generation and process spawning: Seatbelt (`macos.rs`) or namespaces + Landlock + seccomp (`linux.rs`) |
| `fb-client`  | What a workload links: connect from inherited fds, bump-allocate GPU memory, submit/wait |
| `frostd`     | Supervisor + broker: `run`, `serve`, `ctl`, `info`, `profile`, `bench-direct` |
| `workloads`  | Example capsules + end-to-end tests |

## Data plane: shared arena

Each capsule gets one file in the run dir. It's created, `ftruncate`d, mapped by the daemon,
**unlinked** and then handed to the child only as an fd (`FROST_ARENA_FD`). The
sandboxed child needs no filesystem rights to it. The daemon wraps the whole mapping as a
single `MTLBuffer` (`newBufferWithBytesNoCopy`, `StorageModeShared`), so the CPU in both
processes and the GPU all touch the same physical pages.

```
@0        ArenaHeader     magic, ABI version, offsets, doorbells, closed flag
@128      submit ring     Job[256]        capsule → daemon   (168-byte slots)
@…        complete ring   Completion[256] daemon → capsule   (40-byte slots)
@16 KiB   data region     capsule-owned tensors / messages (bump allocated)
```

Rings are lock-free SPSC with head and tail on **separate 128-byte lines** (Apple Silicon's
cache-line size). The hot path is a single slot write plus a release store, with no syscalls.
Idle sides can park with `os_sync_wait_on_address(SHARED)`. Wakes are only issued when a
waiter flag is set, so spinning clients never pay for a syscall.

A job is `{kernel id, grid, threadgroup, ≤6 BufRef(offset,len), 8×u32 params}`. Buffers are
bound with `setBuffer:offset:` into the capsule's own arena buffer, and the params are bound with `setBytes`.

## Trust boundary

The capsule is untrusted and can write *anything* into its arena, including ring indices.
The daemon therefore:

* validates every `BufRef` against the **data window** of that capsule's arena: no overflow,
  16-byte alignment, and no access to the header or rings
* rejects unknown kernel ids, oversize grids and illegal threadgroups, and returns `Status` codes
* treats peer-written ring indices defensively (`wrapping_sub`, capacity bounds). An impossible
  `tail` gets the capsule **killed** ("protocol: corrupted submit ring")
* bounds per-tick work per lane, *counting rejected jobs and chain waits*, so garbage
  floods can't monopolise the dispatcher
* applies **backpressure** instead of growing memory when a capsule doesn't drain completions
* ends encoders on dropped batches (an all-rejected batch used to abort the daemon; found by
  the e2e suite)
* custom MSL kernels are **opt-in per manifest** (`gpu.custom_kernels`). They are a real trust
  boundary *within a broker*: capsules sharing a trust domain share one GPU address space, so a
  hostile kernel could address another's arena. Put untrusted custom-kernel capsules in their
  own `gpu.trust_domain` (or run `--isolate`) and they get a separate broker process with its
  own GPU address space — see "Trust domains" below. Built-ins bounds-check by their count params.

## Scheduling

**CPU.** Core cluster is chosen by QoS at spawn (`posix_spawnattr_set_qos_class_np`,
which, unlike setting it before `exec`, survives the exec). `efficiency` → QoS BACKGROUND,
measured confined to the 6 E-cores. `performance` → USER_INTERACTIVE. Hot threads call
`Frost::enter_realtime()`, which applies the manifest's declared
`{period, computation, constraint}` as a Mach time-constraint policy.

**GPU.** Each capsule has its own `MTLCommandQueue`. The dispatcher admits work in priority
order, subject to:

* **Token bucket (time share)**: `gpu_ms_per_sec` with a 100 ms burst window, debited by
  measured `GPUEndTime − GPUStartTime`. `gpu.max_percent` is the friendly form — `max_percent
  = 25` caps the capsule at a quarter of the device (verified: a capsule that floods flat-out
  is held to ≈19.5% against a 20% cap). Live utilization per capsule shows in `frostd ctl ps`.
* **In-flight cap (occupancy share)**: at most `gpu.max_inflight` command buffers on the GPU
  at once (default 8, or 1 while yielding) — bounds how much of the device a capsule can seize
  *instantaneously*, even within its time budget.
* **Memory share**: a capsule's GPU-visible memory is exactly its arena (`gpu.arena_mb`), a
  hard per-capsule cap; the sum across capsules is held under `working_set_fraction` of the
  device's recommended working set at launch.
* **Preemption by slicing**: Metal can't preempt a running kernel, so while a higher-priority
  capsule is active (submitted within 20 ms), splittable jobs from lower-priority capsules
  (`vadd`, `saxpy`, `sha256_batch`, `gemv`) are cut into chunks sized from an EWMA of
  ns/item to about `slice_us` (default 100 µs). Completion is emitted only after the final chunk.
  Results are byte-identical to unsplit dispatch (tested).
* **Batching**: up to 64 ready jobs per command buffer, and `CHAIN` jobs share one buffer
  (e.g. all 16 layers of an MLP token)
* **Keep-warm** (optional, `--keepwarm-us`): tiny periodic dispatch to hold GPU clocks

## Trust domains: strong bounds between containers

The resource caps above bound *how much* GPU a capsule uses. They do **not**, on their own,
stop a capsule that runs its own GPU code (`custom_kernels`) from *reading another capsule's
GPU memory*: inside one broker process every arena is wrapped in the same Metal device, so the
arenas share one GPU virtual address space and a hostile kernel could forge a pointer
(`gpuAddress`) into a neighbour's arena. A single process is the wrong isolation unit.

The fix is the OS's own boundary. Each process gets its **own GPU virtual address space**, so
`frostd` runs **one broker process per trust domain**:

```
 frostd (supervisor)
 ├─ spawn ─▶ broker "default"  (frostd serve) ── Gpu/MTLDevice ── arenas of its capsules
 ├─ spawn ─▶ broker "alpha"    (frostd serve) ── Gpu/MTLDevice ── isolated address space
 └─ spawn ─▶ broker "beta"     (frostd serve) ── Gpu/MTLDevice ── isolated address space
      routes launch/ps/kill to the right broker over a unix socket; aggregates reports
```

* A capsule's domain is `gpu.trust_domain` (default `"default"`). Capsules in the **same**
  domain share one broker — one GPU address space, so they keep fine-grained cross-capsule
  scheduling (priority, slicing, token buckets) and could share memory zero-copy. Capsules in
  **different** domains are in **different processes**: a custom kernel in one physically
  cannot address another's arena, because that memory isn't mapped in its GPU address space.
* `frostd run --isolate` puts every capsule in its own domain — strong bounds between *each*
  container. `frostd run a.toml b.toml` with distinct `trust_domain`s does the same per group.
* The trade-off is explicit: isolation costs the cross-domain fine-grained scheduler (the OS
  and GPU driver arbitrate between broker processes instead), and a second `MTLDevice`'s
  startup. The per-capsule resource caps still apply inside each broker. Each capsule's report
  carries the `broker_pid` that served it, so isolation is verifiable (the e2e test asserts
  different domains get different `broker_pid`s).
* Default `frostd run` with one domain stays a single in-process broker — no regression.

## Gravity: the GPU graphics plane

> **Can it run a containerized Linux game?** No — and that limitation is the premise of
> this whole project. A Linux game container on macOS runs in a VM that has **no Metal
> access** (see "Why not Docker?"), so it cannot touch this GPU bridge at all. What *can*
> use the bridge is Frost Bridge's own container primitive: a Seatbelt-sandboxed **native
> capsule**. The `gravity` capsule is exactly that — a game that runs with no filesystem,
> no network and no GPU entitlement of its own, reaching the GPU only through `frostd`.

The compute kernels (vadd, gemv, sha256, mlp) produce *numbers*. A game produces *frames*,
so the `gravity` plane accelerates graphics the way a real engine does: it hands the GPU
**geometry**, and the **hardware rasterizer** turns it into pixels. There are two paths.

```
 gravity capsule (sandboxed)                 frostd dispatcher              GPU
 ┌──────────────────────────┐               ┌───────────────────┐
 │ step physics (CPU)        │               │ same lane as       │   RENDER (default):
 │ build triangles:          │               │ compute: priority, │   MTLRenderCommandEncoder
 │  bg · floor · 1 sprite/   ├─ submit ring ─▶ token bucket,      ├─▶ vertex → fragment →
 │  ball (6 verts) ─▶ vbuf   │  (DRAW_        │ slicing, per-      │   fixed-function raster
 │                           │   TRIANGLES)   │ capsule queue      │   into a texture that
 │ read framebuffer ◀────────┼◀ (zero copy) ──┤                    │   ALIASES the arena
 │  (already mapped here)     │  complete ring └───────────────────┘   framebuffer
 └──────────────────────────┘                                       COMPUTE: fb_gravity_render
```

* **Hardware render pipeline (`draw_triangles`, kernel id 7) — the accelerated path.** The
  capsule writes triangle geometry into its arena: a gradient background quad, a floor quad,
  and one quad per ball tagged with a center+radius. The daemon routes the job to an
  `MTLRenderCommandEncoder` (not the compute batch): a vertex shader maps pixel coordinates
  to clip space, and a fragment shader draws each ball as an **analytically anti-aliased,
  shaded disc** with straight-alpha blending. Geometry is *vertex-pulled* from the arena by
  `vertex_id`, so there is no vertex-descriptor negotiation; one `GVertex` is 48 bytes.
* **The texture aliases the arena.** The render target is an `MTLTexture` created with
  `newTextureWithDescriptor:offset:bytesPerRow:` **over the capsule's framebuffer buffer**.
  On Apple Silicon's unified memory the fixed-function rasterizer therefore writes straight
  into the same physical pages the capsule reads — no render-to-texture-then-blit, no
  `glReadPixels`, no copy. Rows are padded to the device's linear-texture alignment
  (`Gpu::fb_stride_bytes`), which both daemon and capsule compute identically so no stride
  crosses the ABI. The daemon bounds-checks the framebuffer and vertex `BufRef`s against the
  capsule's data window before the GPU ever sees them, exactly like a compute job.
* **Compute rasterizer (`gravity_render`, kernel id 6) — kept for contrast.** A compute
  shader, one thread per pixel, that loops over the scene. Correct, but O(pixels × balls):
  at 4,000 sprites it is ~30–45× slower than the hardware path (measured below), which only
  shades covered fragments. This is the honest reason games use the rasterizer.
* **It's just another lane.** Either path gets a `priority`, a `gpu_ms_per_sec` budget, a
  per-capsule queue and preemption-by-slicing for free. A high-priority game therefore holds
  its frame rate next to a GPU compute flood (measured below) — the bridge *is* the GPU
  optimization: one trusted scheduler arbitrating the device instead of every workload
  racing for it. Neither render job is splittable (a frame draws atomically).

* **Pipelining (`--depth N`).** Submitting one frame and waiting for it is round-trip bound
  (~2,500 fps here). With `--depth N` the capsule keeps N frames in flight — N framebuffers and
  N vertex buffers in its arena, submitting frame k+N only after frame k retires — so work
  overlaps and throughput becomes GPU-bound (**~14,100 fps at depth 8, 5.7×**). The daemon
  caches a render-target texture per framebuffer offset so multi-buffering doesn't rebuild
  textures. Frames stay byte-identical to depth 1 (tested). At matched submission strategy the
  brokered path (depth 1 ≈ 2,490 fps) equals direct Metal (≈ 2,440 fps) — the container is
  essentially free; pipelining is the lever for throughput, and it works just as well through
  the bridge. *On Linux/Gravity the picture differs:* depth 1 is already GPU-bound (~5,000
  fps) thanks to the completion word, and queued frames pay a kernel retire delay, so the
  dispatcher submits frames one at a time (`serialize_render`); depth N then still lets the
  capsule build the next frame while the GPU draws, at the same ~4,800–5,000 fps.

Headless the capsule reports frames/s and per-frame GPU time; `--dump DIR` writes the frames
as PPM images, `--mode compute` selects the software path, `--balls N` scales the scene,
`--depth N` pipelines, `--spin` busy-waits (lowest latency). Rendering is deterministic for a
given seed (the e2e tests render twice and compare a checksum, across paths and depths).

## Measured (Apple M4, 4P+6E, 16 GB, macOS 27)

| Metric | Result |
|---|---|
| Capsule → daemon pickup | **2.3 µs p50, 3.6 µs p99** |
| GPU noop round trip, brokered | 145 µs p50, the same as direct Metal (144 µs). Metal's submit→complete path is the floor; the kernel itself runs in 6 µs |
| Pipelined dispatch throughput | **455 K jobs/s** (2.2 µs/job) |
| SHA-256, 262 K × 64 B | **173–178 MH/s** GPU vs 4.5 MH/s one CPU thread (all digests verified) |
| MLP 8×1024², per token | **587 µs p50, about 1,625 tok/s**, rel err 1.4e-6 (CPU 1-thread: 3.9 ms) |
| Wake lateness, 500 µs period, 14 hogs | timeshare p99 4.9–50 ms (178–1,862 misses) → **RT p99 4.8 µs, 0 misses** |
| High-prio GPU latency next to a 97%-busy flood | p90 **5,744 → 141 µs**, p99 **6,886 → 228 µs** with slicing; flood keeps ~83% of throughput |
| `gravity` game (hardware render), 854×480, 16 balls | **~1,625 fps**, frame p50 **448 µs**, GPU render p50 **80 µs** |
| same game, **with vs without the bridge** (854×480, 16 balls, spin) | **CPU only ~86 fps** (frame p50 11.6 ms) → direct Metal, no container **~2,440 fps** → containerized bridge depth 1 **~2,490 fps** (containment is ≈free) → **pipelined depth 8 ~14,100 fps** (5.7×). GPU vs CPU ≈ **29× fps**, render itself ≈ **145×**. `scripts/gravity-vs.sh` |
| `gravity` hardware render vs compute raster, 1280×720, 4,000 sprites | **536 fps** (GPU 1.2 ms) vs **18 fps** (GPU 52.6 ms) — hardware raster ~30× |
| `gravity` next to a 97%-busy GPU flood | no slicing **562 fps** (p99 12.5 ms) → with slicing **1,476 fps** (p99 3.4 ms) |
| GPU budget 100 ms/s | 9.8% GPU busy observed |
| GPU `max_percent = 20`, capsule flooding flat-out | held to **19.5%** of the device (throttled 5.5 s) |
| Memory limit 128 MiB | killed at 128.8 MiB peak |
| Startup | ~14 ms sandboxed (warm), 2.4 ms unsandboxed |

## Things that didn't work (documented negative results)

* **GPU-resident persistent kernel / mailbox.** A long-running kernel polling a CPU-written
  word in shared memory *never* observed the CPU's stores, with relaxed atomics, fences,
  RMW atomics, `coherent(device)` or `volatile`. GPU stores took 360–950 ms to surface.
  Apple GPUs expose no fine-grained CPU↔GPU coherence through public Metal, so the
  command-buffer path (about 100 µs floor) is the real minimum. See `fb-gpu/tests/persistent.rs`.
* **Kernel jetsam limit** (`posix_spawnattr_setjetsam_ext`) is ignored for an unprivileged
  spawner, so the footprint watchdog is the enforcing mechanism. It may apply when frostd runs
  as a root launchd daemon (untested).
* **Keep-warm** gave a modest p50/p99 gain but doesn't remove the roughly 2.5 ms p99.9 tail,
  which looks like display/WindowServer contention on the shared GPU.

## Limits and next steps

* `sandbox-exec` is deprecated (but still shipped and used by Apple tooling). The
  replacement path is an App Sandbox / XPC-service design with a signed helper.
* GPU *time*, *occupancy* and *memory* are capped per capsule (`max_percent`, `max_inflight`,
  `arena_mb`), and **cross-capsule GPU-memory isolation** is now available via trust domains
  (see below): capsules in different domains run in different broker processes, so a hostile
  custom kernel cannot address another domain's GPU memory. Within one domain, `custom_kernels`
  is still a trust boundary (shared GPU address space) — put untrusted custom-kernel capsules
  in their own domain, or run with `--isolate`.
* Splitting covers built-ins. Custom kernels could declare a split spec (per-arg item
  stride + count param) at registration.
* No sharing of compiled SBPL profiles yet. Caching would cut most of the 14 ms startup.

## Linux port (Asahi on Apple Silicon, or any Linux with Vulkan)

The same daemon, ABI and RPC run on Linux; only the OS mechanisms underneath change. Every
platform-specific piece sits behind `cfg(target_os)`, and the macOS build is unchanged
(`cargo check --target aarch64-apple-darwin --workspace --tests` is part of the release
check).

| Piece                 | macOS                                   | Linux                                                                          |
|-----------------------|-----------------------------------------|--------------------------------------------------------------------------------|
| Capsule sandbox       | Seatbelt profile via `sandbox-exec`, exec in place | `fb-capsule/src/linux.rs`, run in the forked child before an in-place `execve` (the pid is kept, so the `Hello` pid check holds): own pgroup → close-on-exec everything except the granted fds → rlimits/affinity/nice → `unshare(USER\|IPC[\|NET])` with identity uid/gid maps → `NO_NEW_PRIVS` → **Landlock** → **seccomp** |
| Filesystem            | SBPL allow-list                          | Landlock handles every fs right the kernel knows (ABI 9 includes `connect()` to pathname UNIX sockets, so D-Bus and the frostd socket are unreachable). Grants: the binary and its ELF interpreter (exec), the shared libraries, `/dev/null` and friends, its own `/proc/self`, its root (rw), and the manifest's `sandbox.read`/`write`. `gpu_direct` adds `/dev/dri` with device ioctls plus the Vulkan/Mesa discovery files |
| Network               | SBPL `network*` deny / per-port rules    | default: private, empty network namespace + Landlock TCP bind/connect deny. `sandbox.network = true` keeps the host netns; `tcp_connect`/`tcp_bind` then restrict TCP to listed ports (Landlock ABI ≥ 4). Raw/packet sockets are **brokered** by frostd (`raw_sockets`) |
| Processes             | `process-fork` deny                      | seccomp: `clone` without `CLONE_THREAD` → EPERM, `clone3` → ENOSYS (libc falls back to `clone`), plus ptrace/mount/namespaces/bpf/io_uring/keyring/module syscalls denied; exec of anything but its own binary is denied by Landlock |
| IPC / signals         | SBPL                                     | IPC namespace; Landlock scopes abstract UNIX sockets and signals to the capsule |
| Core classes          | QoS → P/E cores                          | affinity mask from `cpu_capacity` (P = cpu0,7-9 and E = cpu1-6 on the M4) + nice 10 for the background class |
| Real-time             | Mach time-constraint policy (any thread) | the capsule asks frostd over `FROST_SCHED_FD`; frostd checks the thread belongs to the capsule and the manifest budget, then grants `SCHED_DEADLINE` → `SCHED_FIFO` → rtkit `SCHED_RR`; `RLIMIT_RTTIME` bounds it and a SIGXCPU watchdog demotes (not kills) runaways |
| Wait/wake             | `os_sync_wait_on_address`                | shared futex on the arena's control page                                        |
| GPU                   | Metal                                    | Vulkan 1.3 (`fb-gpu/src/vulkan.rs`): one device, push-descriptor storage buffers and push constants per dispatch, `robustBufferAccess` + naga `ReadZeroSkipWrite` bounds checks, completion detected through a host-visible **completion word** instead of the (late) fence |
| Arena                 | one file mapping, `newBufferWithBytesNoCopy` | control pages are a memfd; the data region is GPU memory exported as a **dma-buf** (falling back to host-pointer import); both are mapped contiguously, so `ArenaHeader`/rings/offsets are identical. The capsule receives `FROST_ARENA_DATA_FD` and maps the same two fds |
| Kernels               | MSL                                      | GLSL 450 compiled in-process to SPIR-V by naga (built-ins in `fb-gpu/src/glsl/`; custom kernels are validated to use only the shared layout) |
| Graphics plane        | render into a texture aliasing the arena | dynamic rendering into an optimal-tiling image, then a copy into the arena framebuffer in the same submission (`stride = round_up(w*4, 256)` as on Metal); Y orientation calibrated at startup |
| `fb-cuda`             | CUDA-C → MSL, Accelerate/AMX GEMM        | CUDA-C → GLSL (one module per kernel and block shape, cached), stream-recorded launches, register-blocked GPU SGEMM + NEON SGEMM; `DevicePtr` is still a host address, so the C ABI is unchanged (`libfb_cuda.so`) |
| Hashing / crypto      | CPU SHA extensions via `sha2`            | `sha2` with the `asm` feature → ARMv8 SHA-256 instructions (8× the portable code) |

Within one trust domain the Linux backend is stricter than Metal. A custom kernel can only
touch the descriptor ranges frostd bound after validating them against the capsule's
window, because SPIR-V access is bounds-checked. Separate domains still get separate broker
processes, and therefore separate GPU address spaces.

### Capsule lifecycle on Linux

```
 frostd run cap.toml
  │ parse + validate manifest (fb-core/manifest.rs)
  │ create arena: memfd control pages + dma-buf GPU data region (Gpu::alloc_arena)
  │ open brokered raw sockets (sandbox.raw_sockets; needs CAP_NET_RAW on frostd)
  │ socketpairs: control (FROST_CTL_FD), real-time requests (FROST_SCHED_FD)
  │ fork ──────────────────────────────────────────────▶ child (fb-capsule/linux.rs)
  │                                                       setpgid · close-on-exec all but granted fds
  │                                                       rlimits (CPU, MEMLOCK, RTTIME soft=¾ hard)
  │                                                       sched_setaffinity (P or E cores) · nice
  │                                                       unshare(USER|IPC[|NET]) + uid/gid map
  │                                                       PR_SET_NO_NEW_PRIVS
  │                                                       Landlock: fs paths, TCP ports, scopes
  │                                                       seccomp filter
  │                                                       execve(binary)  (same pid)
  │◀── Hello{pid} over FROST_CTL_FD ─────────────────────  fb-client::Frost::connect()
  │ lane registered with the dispatcher (priority, budget, max_inflight, keep_warm)
  │ watchdog (RSS/footprint), reaper (wait4), control thread, sched broker thread
  └─ report: exit, jobs, gpu ms, cpu ms, peak MiB, rt demotions, killed_for
```

Inherited fds and environment a capsule sees: `FROST_ARENA_FD`, `FROST_ARENA_DATA_FD`,
`FROST_CTL_FD`, `FROST_SCHED_FD`, `FROST_RAW_FDS` (if granted), plus pass-through of
`VK_*`, `MESA_*`, `LP_*`, `FROST_*` tuning variables. `frostd profile cap.toml` prints the
exact policy a manifest produces (Landlock paths and ports, seccomp rules, namespaces).

### Network sandbox and raw sockets

Network-facing security and crypto services need three things the original all-or-nothing
switch didn't give: outbound access to specific services, a listening port, and (for
scanners / packet tools) raw sockets. All three are now declared in the manifest and
enforced by the kernel:

```toml
[sandbox]
network     = true            # keep the host network namespace (default false = no network)
tcp_connect = [443, 47100]    # Landlock: connect() only to these TCP ports
tcp_bind    = [47100]         # Landlock: bind() only these TCP ports
raw_sockets = ["ip4-icmp"]    # brokered raw sockets (requires network = true; see below)
```

* **TCP port allowlists** use Landlock's network rules (`LANDLOCK_RULE_NET_PORT`, ABI ≥ 4).
  Omitting `tcp_connect` / `tcp_bind` leaves that direction unrestricted (when
  `network = true`); an empty list denies it. If the kernel's Landlock ABI is older than 4
  and a list is set, the launch **fails closed** rather than run unrestricted. UDP is not
  covered by Landlock (it has no UDP rules); the namespace switch is the UDP control.
  Note that a server bound to an ephemeral port can't be reached under a connect allowlist,
  so give such services a fixed port (`net-crypto --tcp-port 47100`).
  On macOS the same fields become Seatbelt `network-outbound (remote tcp "*:P")` and
  `network-bind`/`network-inbound (local tcp "*:P")` rules.
* **Raw sockets** (`ip4-tcp`, `ip4-udp`, `ip4-icmp`, `ip4-raw`, `ip6-tcp`, `ip6-udp`,
  `ip6-icmp`, `packet`) require `CAP_NET_RAW`, which a capsule never has: it runs in its own
  user namespace with `NO_NEW_PRIVS`, and seccomp blocks capability games. Instead **frostd
  opens them** before the fork and passes them as inherited fds; the capsule finds them in
  `FROST_RAW_FDS` (`name=fd,…`, helper `fb_core::proto::raw_socket_fd(name)`). The capsule
  can use exactly the sockets it declared and can't open any others. frostd needs the
  capability once: `sudo setcap cap_net_raw=ep "$(command -v frostd)"`; without it the
  launch fails with that instruction instead of silently degrading. Unprivileged ICMP
  "ping" sockets (`SOCK_DGRAM`/`IPPROTO_ICMP`) work without any of this when
  `net.ipv4.ping_group_range` allows the user.
* `capsules/net-crypto-sealed.toml` runs the same binary with `network = false` and
  `--expect-sealed`, asserting that TCP, UDP and external connects all fail.

### Real-time scheduling and the RLIMIT_RTTIME watchdog

A capsule thread asks for real time with `Frost::enter_realtime()`; frostd validates the
request (thread belongs to the capsule, parameters consistent, within `cpu.realtime`) and
applies the best policy available: `SCHED_DEADLINE`, else `SCHED_FIFO`, else rtkit
(`SCHED_RR | SCHED_RESET_ON_FORK`, which unprivileged desktops grant).

The kernel bounds every RT thread with `RLIMIT_RTTIME`: CPU time consumed without blocking.
Busy-polling network loops (the lowest-latency way to serve a socket) never block, so with
the original setup they were **SIGKILLed** when they hit the limit. The kernel's behaviour:
at the soft limit it sends `SIGXCPU` *and raises the process-wide soft limit by one second*;
at the hard limit it sends `SIGKILL`. fb-core (`sched/linux.rs`) turns that into graceful
degradation:

1. The soft limit is set to ¾ of the hard limit (`rttime_soft_us`), leaving headroom.
2. `set_realtime` installs a `SIGXCPU` handler (only if the signal is still `SIG_DFL`, so it
   never overrides an application's own) and registers the thread id in a fixed table
   (`RT_TIDS`, 64 slots; async-signal-safe).
3. On `SIGXCPU` the handler (async-signal-safe only: raw syscalls, `/proc/self/task/<tid>/stat`
   reads) **demotes** the signalled thread to `SCHED_OTHER` (keeping `RESET_ON_FORK`, which an
   unprivileged thread can't clear), demotes every registered RT thread that is currently
   runnable (state `R`), **restores the soft limit** the kernel just raised, counts the
   demotion (`rt_demotions()`) and writes one line to stderr.
4. The thread keeps running at normal priority; the latency-critical loop still works, it
   just stops starving the rest of the system. Re-enter real time later if wanted.

Measured: an 80,000-iteration busy-poll that used to die with SIGKILL now finishes (exit 0)
after 2 demotions; the net-crypto capsule reports 1 demotion during its spin benchmarks.

### The Vulkan GPU plane (`fb-gpu/src/vulkan.rs`)

**Device and memory.** One `VkDevice` per broker process; a single queue (guarded by a
mutex) shared by all lanes, with per-lane `GpuQueue`s that own their own command pools.
Memory type 0 on Apple GPUs is `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`,
so arenas, `fb-cuda` buffers and the completion words are all read by the CPU zero-copy at
full cache speed. Buffers are created with storage, transfer and vertex-buffer usage.

**Kernel compilation.** GLSL → naga front end → **IR fix-ups** → validation → bounds-check
policy (`ReadZeroSkipWrite`) → SPIR-V. One fix-up matters for correctness:
`fix_workgroup_barriers` rewrites every control/memory barrier that has workgroup scope so
it no longer also carries the subgroup flag. naga 31 lowers GLSL `barrier()` to
`Barrier::all()`, which includes `SUB_GROUP`, and its SPIR-V back end then emits the barrier
with *subgroup* execution scope — so `__syncthreads()` only synchronized 32 threads, and every
shared-memory kernel with a block larger than a subgroup raced (softmax and GEMM gave wrong
answers at block ≥ 64). This had looked like a Gravity driver bug; it was in the toolchain.

**Submission slots.** Each `GpuQueue` keeps a free list of slots `{command pool, command
buffer, fence, timestamp query pool, 16-byte completion word, epoch}`. `begin()` resets the
pool and records a barrier ordering this submission after all earlier ones (CUDA-stream
semantics). Slots are created on demand, so the pool grows to the real in-flight depth.

**Completion word (the latency fix).** On Gravity the kernel signals fences ~150–250 µs after
the GPU has actually finished, which put a ~280 µs floor under every launch. Every
submission now ends with:

```
barrier(ALL_COMMANDS → TRANSFER | HOST, HOST_READ)
vkCmdFillBuffer(sig, 0, 4, ++epoch)        // completion word, ordered after all work
barrier(TRANSFER → HOST)
```

`InFlight` then completes when the word equals its epoch:

| call        | behaviour |
|-------------|-----------|
| `spin()`    | poll the word with a gentle back-off (32× `spin_loop`, ~100–200 ns; hammering the line the GPU is about to write measurably delays it on unified memory), check the fence every 64 polls for errors, bounded by `FROST_VK_TIMEOUT_MS` |
| `wait()`    | spin like that for up to `FROST_VK_SPIN_US` (default 2000 µs), then block in `vkWaitForFences`. Short jobs (inference steps, crypto batches) finish inside the window; long jobs stop burning a core |
| `is_done()` | non-blocking, for the dispatcher's poll loop: reads the word every call, asks the kernel for the fence (an ioctl) only every 64th call |

Because the work is finished when the word lands but the kernel may not have signalled the
fence yet, `done()` moves such slots (with the buffers and render target they reference) to a
**retiring list**; `take_slot()` reaps signalled ones back to the free list, and dropping a
`GpuQueue` waits for them. Nothing is reused while the kernel still considers it busy.

**Keep-warm.** An idle Apple GPU drops its clocks, so the first job after a pause runs slowly
(batch-1 GPU latency through the broker ~600–700 µs cold vs ~330 µs warm). The dispatcher can
submit a tiny job every `keepwarm_us` (default 1000 µs) on its own queue. It is enabled per
lane with `gpu.keep_warm = true` (or for everything with `frostd run --keepwarm-us N`), runs
only while such a lane exists, and no longer pins the dispatcher in a spin loop: between
pulses it parks on the doorbell futex until the next pulse is due.

**Render plane.** The graphics pipeline uses fixed-function vertex input (one binding,
48-byte `GVertex`: color, position, center, radius) bound at the arena offset the capsule
named, after the daemon bounds-checked it. Two driver quirks are handled explicitly:

* **Y orientation.** Gravity rasterizes clip space upside down. At startup
  `calibrate_render()` draws a triangle into the top rows of a 16×16 target and reads it
  back; the result (`ysign` = ±1) is passed to the vertex shader in its push constants
  (`[w, h, ysign, 0]`). Every frame is then correct on any driver (`render_y_flipped()`
  reports what was found). This was the cause of the self-test's "render" failure.
* **Frame serialization.** On Gravity a frame queued behind another starts only when the
  kernel retires the previous job — the same ~150–300 µs delay as the late fence. Measured:
  four frames in flight ran at 2,000 fps, one at a time at 4,600 fps. `serialize_render()`
  (default on for Gravity/Honeykrisp/Asahi drivers, `FROST_VK_RENDER_SERIAL=0|1` overrides)
  makes the dispatcher hold a frame until its lane's earlier GPU work is done, then submit it
  the moment the completion word lands. Compute batches don't pay this penalty (double
  buffering gives 705 k jobs/s vs 402 k with one in flight), so they stay pipelined.

**Safety valves** (motivated by the M4 bring-up hang, see `deploy/linux/README.md`):
timestamps off by default on hardware (`FROST_VK_TIMESTAMPS`), every wait bounded
(`FROST_VK_TIMEOUT_MS`), a hung submission's slot is leaked rather than reused, automatic
fallback to llvmpipe if the hardware device fails to initialize, and `frostd gpu-selftest`
(noop → vadd → shared-memory GEMV → SHA-256 → custom kernel → render → timestamps, each in a
disposable child with a timeout).

Oversized jobs: on a device whose `maxStorageBufferRange` is smaller than an argument
(llvmpipe: 128 MiB), splittable built-ins are split into in-range dispatches automatically.
Other kernels get `BadArgs`.

### `fb-cuda` on Linux

```
 CUDA-C source ──translate.rs──▶ GLSL compute (one per kernel × block shape, cached)
                                   │ __shared__ hoisted to workgroup scope
                                   │   (multi-dim arrays: dimensions reversed, see below)
                                   │ __syncthreads() → barrier() (+ workgroup-scope fix-up)
                                   ▼
                     fb-gpu compile_glsl → SPIR-V pipeline
 cuLaunchKernel / <<<>>>  ──▶ record {kernel, bindings, push constants, grid}
                                   │  (stream recording, up to 256 launches)
 cuMemcpy* / cuStreamSynchronize / sgemm / 256 records ──▶ flush: encode all into ONE
                                   command buffer, ordered by barriers, one submit
```

* **Memory.** `cuMemAlloc` returns host-visible device memory; a `DevicePtr` is the host
  address of the mapping, so host↔device copies are `memcpy`s and the CPU can operate on
  device buffers in place (the NEON GEMM does). Freed buffers go to a bounded reuse pool.
* **Stream recording (launch latency).** A synchronous submit per launch cost ~280 µs (late
  fence) and later ~60 µs (completion word: one GPU round trip). Launches are now *recorded*
  and flushed as one batch at the next synchronization point: a memcpy that touches device
  memory, `cuCtxSynchronize`/`cuStreamSynchronize`, a CPU GEMM, or 256 pending launches.
  Order is preserved (each recorded dispatch is separated by a barrier), so CUDA stream
  semantics hold — `tests/gemm.rs::stream_orders_launches_and_host_copies` checks 1,000
  dependent launches followed by a host read. Async launch cost: **2.4 µs**. Disable with
  `FROST_CUDA_STREAM=0` (or `set_streaming(false)`) to get one submit per launch.
* **Translation fix for 2-D shared arrays.** naga builds `float t[a][b]` with its dimensions
  reversed, so a CUDA tile like `__shared__ float tile[32][33]` indexed out of range and read
  zeros. The translator emits the dimensions in the order naga expects
  (`naga_array_dims`); covered by `tests/classical.rs::shared_2d_tile_transpose` and a
  translator unit test.

### GEMM engines

`sgemm` (and `cublasSgemm`, which rides the same path) has two engines on Linux and an
`Auto` policy measured on the M4:

* **GPU: register-blocked kernel** (`gemm_rb_glsl`, generated per micro-tile size). 256
  threads (16×16) own a `16·TM`-square C tile; each thread computes a TM×TM block with
  strided rows/columns so shared-memory reads are conflict-free and global stores coalesce;
  K advances in BK-deep slabs through 1-D shared arrays (`As`, `Bs`); accumulators are named
  scalars (`c{i}_{j}`), never a dynamically indexed local array (scratch memory read back
  zeros on Gravity). TM = 8 (128×128 tiles, BK 8) when m, n ≥ 256, else TM = 4 (64×64,
  BK 16); `FROST_GEMM_TM` forces one. 4096³ in ~270 ms (**~510 GFLOP/s**, was 70).
* **CPU: NEON** (`fb-cuda/src/neon.rs`). A persistent thread pool (`FROST_CPU_THREADS`,
  default all cores; workers spin 200 µs then park on a condvar, tasks handed out by an
  atomic counter) runs either
  * `small_m` for decode-shaped products (m ≤ 8): 64-column tasks, a 16-accumulator GEMV for
    m = 1, 4-row tiles otherwise — bandwidth-bound, ~67 GB/s for 1×4096×4096; or
  * `blocked` for everything else: K blocked by 384, B packed into 12-wide panels, A into
    8-row strips, an 8×12 micro-kernel on `vfmaq_laneq_f32`. **577 GFLOP/s** on 10 cores,
    4096³ in 379 ms on the 4 P-cores.
* **`Auto`** (`gemm_on_cpu`): CPU when m ≤ 8 (decode / GEMV: the GPU round trip costs more
  than the whole product) or when 2·m·n·k ≤ `FROST_GEMM_CPU_MAX_FLOP` (default 3·10⁸ ≈
  512³: NEON finishes before a GPU submission returns). Larger products go to the GPU, which
  beats the P-cores from ~1024³ up and leaves the CPU to latency-critical threads. Pending
  GPU launches are flushed before a CPU GEMM so ordering is preserved.
  `set_gemm_backend(Gpu | Cpu | Auto)` overrides.

### Quantum simulation: statevector, MPS, decision diagrams and bitslicing

There are four quantum engines. The first two are in `fb-cuda` and are the two ends of the
usual CUDA-Q backend list; the other two are in the separate `vulcan-q` crate and cover the
gap between them from opposite directions — one fully general and exact, one restricted to
the permutation fragment and vastly faster on it.

| | `quantum::QuantumState` (≈ CUDA-Q `nvidia`) | `mps::MpsState` (≈ CUDA-Q `tensornet-mps`) | `vulcan_q::DdState` |
|---|---|---|---|
| Stores | all 2ⁿ amplitudes (f32) | one tensor `χl×2×χr` per qubit (complex f64) plus Schmidt values per bond | a weighted DAG over qubit levels, 20 B per node |
| Qubits | ≤ 30 (8 GiB) | memory ≈ n·χ²·32 B: 1M qubits at χ 4 = 0.5 GiB; 100k at χ 16 = 0.8 GiB; 50k at χ 32 = 1.6 GiB | wide: cost is the number of distinct sub-functions, `Θ(2^m)` after mixing `m` free bits |
| Entanglement | any | bounded by χ (`max_bond`, default 64); exact while the circuit stays under it | unbounded, but structure-dependent |
| Gate locality | irrelevant | **critical** — a 1-D chain, so distant gates are SWAP-routed | irrelevant: no adjacency requirement |
| Arithmetic | f32 | f64, truncated at `cutoff` | **exact** (`Z[ζ₈][1/√2]`) |
| Runs on | GPU (Vulkan / Metal) or CPU | CPU, all cores | CPU; node store spills to SSD |

A fifth column does not fit the table, so: `vulcan_q::perm` stores the state as a
transposed bit-matrix — one bit-row per qubit, one bit-column per branch — which is valid
**only** while the circuit is a pure permutation of basis states under a Hadamard layer
(no phases, no interference, no diffusion). On that fragment `X`, `CX` and `CCX` are single
word operations advancing 64 branches at a time, the whole circuit runs on a cache-resident
tile of branches, and output can be reduced per tile so nothing grows with `m`.

**When to use `vulcan-q`.** Wide *structured* circuits with long-range gates, where the MPS
chain geometry is the bottleneck rather than the entanglement: reversible arithmetic,
hash-function oracles, Clifford-heavy circuits, anything with a few free bits driving a
large determined register. On the reversible double-SHA-256 Bitcoin header oracle (2,593
qubits, 601,076 gates, mean operand span 941) the MPS engine paid a measured **184.6
routing SWAPs per gate** — 109,780,879 in total, a **337× penalty**. A decision diagram
pays none.

**But measure before choosing it.** On that same oracle the decision diagram took 125.77 s
at `m = 0` and 1,670.15 s at `m = 4`, against the MPS engine's 833 s — so at `m = 4` it is
almost exactly **2× slower than the engine it avoids the routing penalty of**. It trades
MPS's SWAPs for an `O(depth)` root-to-level rebuild per gate, and on a 2,593-level diagram
that is the larger cost. Use the DD when you need exact amplitudes, phases or interference
on a wide circuit; that is what it is genuinely good for.

**When to use `vulcan_q::perm`.** Whenever the circuit is a reversible classical function
under a Hadamard layer — which covers every oracle, including this one. Measured on the
same gate file: 0.0023 s at `m = 0`, 4.27 s at `m = 24` (16.8 M branches), saturating at
**5.5 × 10¹¹ Toffoli applications per second** and 3.93 × 10⁶ full oracle evaluations per
second, within 4× of the machine's native hardware-SHA rate of 15.22 MH/s. See
`crates/vulcan-q/README.md`.

None of these is a way around the exponential: simulating `2^m` superposed branches costs
at least `2^m` work, which is the same statement as `χ ≤ 2^m` for an MPS. The bitslice
engine buys a large constant, never the square-root speedup Grover describes — it makes
classical oracle calls.

**When to use the MPS engine.** Use it for wide circuits with mostly nearest-neighbour
gates, shallow depth or low entanglement: GHZ/cluster-state prep, Trotterized 1-D spin
chains, shallow QAOA on a line, error-correction toy circuits. A brickwork of depth `d`
built from CX-type gates needs χ ≤ 2^⌈d/2⌉ exactly. Volume-law circuits (deep random 2-D
circuits) are not representable at any feasible χ. `stats().fidelity_estimate` says when a
run has been truncated past usefulness.

**How it works** (`crates/fb-cuda/src/mps.rs`):

* **Gauge.** Right-canonical Vidal/Hastings form: `B[i] = Γ[i]Λ[i]`, with `Λ[k]` on each
  bond.
* **Gates.**
  * One-qubit gates are multiplied into a per-qubit pending matrix as they are queued.
  * Two-qubit gates on neighbours absorb those pending matrices, so a dressed CX costs one
    update. The update is Hastings': `C = U·B[i]B[i+1]`, then SVD of `Λ[i-1]C = XSY`, then
    `B[i+1] = Y`, `B[i] = CY†/‖S‖`, `Λ[i] = S/‖S‖`. It never divides by a singular value.
  * Gates on non-neighbours are routed with SWAP chains and moved back.
* **Truncation.** Each update keeps singular values until the discarded weight is at most
  `cutoff` (1e-12, relative), and at most `max_bond` of them. Values below 1e-11·σmax are
  numerical zeros and are always dropped: their singular vectors are not accurately
  orthogonal, and keeping them breaks the gauge (found by the dense cross-check test).
* **Parallel moments.** Queued updates are layered ASAP into moments of qubit-disjoint
  gates. Each moment runs across `FROST_CPU_THREADS` workers with no locking: update
  `(q, q+1)` writes `B[q]`, `B[q+1]`, `Λ[q]` and reads only `Λ[q-1]`, which nothing else in
  the moment writes. Small moments run inline, so long dependent chains such as a GHZ
  ladder pay no thread overhead.
* **SVD.** One-sided complex Jacobi in f64, with no dependencies. It runs on the narrower
  side and returns only `S` and `Vh`. Fine for χ ≤ 32; it is the bottleneck at χ = 64.
* **Memory safety valve.** The queue runs itself every 2¹⁸ updates (~70 MB of queued
  matrices). This took a 1M-qubit, 17M-gate build from 5.2 GB RSS down to 1.1 GB. Moments
  run in slices whose worst-case growth is ≤ 5% of `memory_budget` (default 80% of
  `MemAvailable`). When the real size passes the budget, the engine stops with an error
  naming χ and the budget, instead of being OOM-killed.
* **Readouts.**
  * After any truncation, `canonicalize()` runs once (a left isometry sweep, then a right
    SVD sweep, `O(nχ³)`, sequential) to restore the exact gauge.
  * Then `expect_z`/`prob_one` cost `O(χ²)`, `expect_pauli` costs `O(span·χ³)` for any
    Pauli string, `amplitude` costs `O(nχ²)`, `entropy(k)` reads the Schmidt values
    directly, and `sample` costs `O(nχ²)` per shot, with shots in parallel and bits packed.

**Why the MPS engine is CPU-only.** At χ ≤ 32 each update is a ≤ 64×64 SVD lasting a few to
a few hundred microseconds. One trip through the Vulkan plane costs 58 µs on the M4, and
more on a discrete card over PCIe, and Jacobi/QR SVDs map poorly onto compute shaders.
GPU tensor-network libraries (cuTensorNet) pay off at χ in the hundreds to thousands. That
is the highly entangled regime, which a 16 GB machine cannot hold for 100k qubits anyway
(χ = 256 would take 100k × 256² × 32 B ≈ 210 GB).

**On NVIDIA.**
* The GPU plane is plain Vulkan through `ash`. It uses no vendor extensions in its
  required path, so it should run on NVIDIA's Vulkan driver.
* It has only been run on the M4 (Gravity Mesa). The Gravity workarounds (late fences, Y
  flip, render serialisation) are probes or toggles, not assumptions.
* The MPS engine uses no GPU at all, so it behaves the same on any Linux or macOS box with
  or without an NVIDIA card.

**Measured** (M4, 10 cores, `cargo run -p fb-cuda --release --example mps_bench`):

| Circuit | Qubits | χ | Evolve | Tensors | Notes |
|---|---|---|---|---|---|
| GHZ (H + CX ladder) | 500,000 | 2 | 0.15 s | 69 MiB | ⟨Z₀Z₄₉₉₉₉₉⟩ = 1; 100 full shots 0.15 s |
| random dressed-CX brickwork, depth 4 | 1,000,000 | 4 | 0.23 s (+1.4 s queueing 17M gates) | 519 MiB | exact; 100 shots 1.05 s; 1.07 GB RSS |
| same, depth 4 | 100,000 | 4 | 0.17 s | 52 MiB | exact |
| same, depth 8 | 100,000 | 16 | 3.8 s | 793 MiB | exact (discarded 1e-11) |
| transverse-field Ising quench, 20 Trotter steps | 100,000 | 7 | 2.8 s | 114 MiB | 4M gates; discarded 3.5e-7 total |
| brickwork depth 12, max_bond 32 | 50,000 | 32 | 22 s (+30 s canonicalize) | 1.6 GiB | needs χ 64; fidelity estimate ≈ 0, correctly reported |
| brickwork depth 12, max_bond 64 | 50,000 | 64 | — | > 4.9 GiB budget | stopped by the memory valve (~6.4 GiB needed) |

Correctness:
* Unit tests compare amplitudes and ⟨Zᵢ⟩ against a dense f64 reference on 5–10 qubits,
  with random non-neighbour gates, to 1e-10. They check Pauli strings, GHZ on 200k qubits,
  truncation bookkeeping, and gauge restoration.
* `mps_bench check 22 6` and `check 20 10` match the GPU statevector engine to 1.7e-7 (the
  statevector runs in f32).

### Running AI models

What the measurements say about placing an inference workload (`workloads/src/bin/cuda-ai.rs`
runs all of these inside a sandboxed `gpu_direct` capsule):

| Phase | Best engine | Why |
|---|---|---|
| Decode (batch 1, one token) | **NEON on P-cores** — 170 µs per transformer block (d512, 8 heads, ctx 256, FFN 2048) on 4 threads | it's a chain of GEMVs: bandwidth-bound, and a CPU pass beats a GPU round trip |
| Decode on the GPU | 362 µs per block at block size 128 (was 1,391 µs before the fixes) | use when the CPU is needed for other work; coalesced GEMV (32 lanes per row) and stream recording keep it to ~one round trip |
| Prefill / batched GEMM | **GPU** above ~512³ | compute-bound; 440–510 GFLOP/s, CPU stays free |
| Softmax / normalization | GPU at block 64 (~153 µs for 512×1000) | barrier fix makes any block size correct |

Put the decode loop on `cpu.class = "performance"` (P-cores) and size `FROST_CPU_THREADS` to
the P-core count when a latency-critical thread shares the machine; give the capsule
`gpu.keep_warm = true` if it submits sporadically.

### Low-latency networking and crypto

`workloads/src/bin/net-crypto.rs` (capsules `net-crypto.toml`, `net-crypto-sealed.toml`)
models a security/crypto service: authenticated request/response over TCP and UDP,
HMAC-SHA256 and ChaCha20 (RFC 4231 / RFC 8439 vectors checked at startup, NEON 4-way ChaCha20
checked against scalar), external connects, socket capability probing, bulk crypto, and GPU
hashing offload.

* **Hardware SHA-256.** The workspace builds `sha2` with the `asm` feature, which on aarch64
  selects the ARMv8 SHA-256 instructions: **2.6 GB/s per thread** (was 317 MB/s portable),
  ~8 GB/s on 4 threads, 17 GB/s on 10; HMAC-SHA256 of a 64-byte message **117 ns** (was
  530 ns). This was the "ARM latency problem": the portable code path.
* **ChaCha20** with NEON (4 blocks in parallel, `vtrn` transposes): 1.58 GB/s per thread.
* **CPU beats GPU for hashing** at every batch size once the CPU uses its SHA instructions
  (65,536 messages: 2.7 ms on one CPU thread vs 3.1 ms GPU; 1 message: 0.9 µs vs 330 µs).
  The GPU `sha256_batch` kernel stays for offloading when every CPU core is busy.
* **Loopback RTT inside a capsule** (20,000 round trips, RT thread): TCP authenticated
  6.6 µs p50 / 7.3 µs p99; busy-polled TCP 4.5 / 5.3 µs; busy-polled UDP **3.25 / 3.5 µs**.
  Busy-poll loops survive the RTTIME limit thanks to the watchdog above.

### Resource management

Every resource a capsule can consume has a declared cap and an enforcing mechanism:

| Resource | Cap (manifest) | Enforcement |
|---|---|---|
| CPU cores | `cpu.class` | affinity to P- or E-cores, nice for background |
| CPU real time | `cpu.realtime {period, computation, constraint}` | frostd-brokered grant; `RLIMIT_RTTIME` soft (demote) / hard (kill) |
| Memory | `memory.limit_mb` | footprint watchdog (2 ms) SIGKILLs at the limit |
| CPU time | `cpu.max_cpu_seconds` | `RLIMIT_CPU` |
| GPU memory | `gpu.arena_mb` | the arena *is* the capsule's GPU memory; total held under `working_set_fraction` |
| GPU time | `gpu.max_percent` / `gpu_ms_per_sec` | token bucket debited by measured GPU time |
| GPU occupancy | `gpu.max_inflight` | at most N command buffers in flight (render frames: 1 on Gravity) |
| GPU priority | `gpu.priority` | higher lanes first; lower lanes' splittable jobs sliced to `slice_us` |
| GPU clocks | `gpu.keep_warm` | pulses only while a lane asks; dispatcher parks between pulses |
| CPU threads for GEMM | `FROST_CPU_THREADS` | NEON pool size; workers park after 200 µs idle |
| Waiting cores | `FROST_VK_SPIN_US` | spin budget before sleeping in the driver |
| Network | `sandbox.network`, `tcp_connect`, `tcp_bind`, `raw_sockets` | netns, Landlock ports, brokered fds |
| Filesystem | `sandbox.read`, `sandbox.write` | Landlock |

### Reference

**Manifest fields added for Linux / these workloads** (all optional):

| Field | Default | Meaning |
|---|---|---|
| `sandbox.network` | `false` | keep the host network namespace |
| `sandbox.tcp_connect` | unrestricted | TCP ports the capsule may connect to (Landlock ABI ≥ 4; `[]` = none) |
| `sandbox.tcp_bind` | unrestricted | TCP ports the capsule may bind (`[]` = none) |
| `sandbox.raw_sockets` | `[]` | (requires `network = true`) raw socket kinds frostd opens and passes in (`ip4-tcp`, `ip4-udp`, `ip4-icmp`, `ip4-raw`, `ip6-tcp`, `ip6-udp`, `ip6-icmp`, `packet`) |
| `sandbox.gpu_direct` | `false` | let the capsule open `/dev/dri` itself (for `fb-cuda` in-process) |
| `gpu.keep_warm` | `false` | keep GPU clocks up while this capsule runs |
| `gpu.max_inflight` | 8 | command buffers in flight |

**Environment variables:**

| Variable | Default | Effect |
|---|---|---|
| `FROST_VK_DEVICE` | hardware first | device name substring or index; `cpu` = llvmpipe |
| `FROST_VK_TIMESTAMPS` | off on hardware | GPU timestamp queries for `gpu_ns` |
| `FROST_VK_TIMEOUT_MS` | 60000 | bound on every GPU wait |
| `FROST_VK_ARENA` | `dmabuf` | `dmabuf` / `host` arena sharing |
| `FROST_VK_SPIN_US` | 2000 | spin on the completion word before blocking on the fence |
| `FROST_VK_RENDER_SERIAL` | auto (on for Gravity/Honeykrisp/Asahi) | submit render frames one at a time |
| `FROST_CUDA_STREAM` | 1 | `0` = one submit per launch (no recording) |
| `FROST_GEMM_CPU_MAX_FLOP` | 3e8 | `Auto` GEMM CPU/GPU crossover |
| `FROST_GEMM_TM` | auto | force GPU GEMM micro-tile 4 or 8 |
| `FROST_CPU_THREADS` | all cores | NEON GEMM pool size; MPS and CPU statevector workers |
| `FROST_MPS_MAX_BOND` | 64 | MPS bond-dimension cap |
| `FROST_MPS_CUTOFF` | 1e-12 | MPS discarded-weight tolerance per truncation (relative) |
| `FROST_RAW_FDS` | set by frostd | `name=fd,…` of brokered raw sockets (read-only for capsules) |

**frostd commands:** `run [--json] [--quiet] [--isolate] [--keepwarm-us N] caps…`, `serve`,
`ctl {launch,ps,kill,shutdown}`, `info`, `profile cap.toml`, `gpu-selftest`,
`bench-direct [--sha256 N]` (the same GPU jobs without a broker, for comparison).

### Measured on Linux (Mac mini M4, Gravity kernel 7.3, Mesa 26.3 Gravity Vulkan)

| Metric | Before these fixes | Now |
|---|---|---|
| GPU noop round trip through the broker (p50) | 286 µs | **58 µs** |
| Pipelined dispatch throughput | 396 k jobs/s | **681–742 k jobs/s** |
| `fb-cuda` async launch | 277 µs | **2.4 µs** |
| `fb-cuda` launch + sync (p50) | 278 µs | **63 µs** |
| Shared-memory kernels at block ≥ 64 | wrong results | correct at every block size |
| GPU SGEMM 4096³ | 70 GFLOP/s, wrong beyond the first tile | **~510 GFLOP/s**, verified |
| CPU SGEMM | naive | **577 GFLOP/s** NEON (10 cores) |
| Transformer block decode (d512) | 1,391 µs GPU | **362 µs GPU / 170 µs NEON** |
| SHA-256 per thread | 317 MB/s | **2.6 GB/s** |
| HMAC-SHA256, 64 B | 530 ns | **117 ns** |
| Busy-poll RT thread past RTTIME | SIGKILL | demoted, keeps running |
| Network policy | all or nothing | TCP port allowlists + brokered raw sockets |
| `gpu-selftest` render stage | fail (blank/flipped) | **ok** (Y calibrated) |
| `gravity` 854×480, 16 balls, depth 1 / 4 | ~1,600 / 2,000 fps | **~5,000 / ~4,800 fps** |
| Loopback UDP busy-poll RTT | — | 3.25 µs p50, 3.5 µs p99 |
| Widest quantum circuit | 30 qubits (statevector) | **1,000,000 qubits** (MPS, depth-4 brickwork, exact); 100k at depth 8 exact in 3.8 s |

All suites pass on the host (`--test-threads=1`): fb-core 8, fb-capsule 3, fb-gpu 8,
fb-cuda 35 (lib 9 incl. 5 MPS, classical 6, gemm 8, quantum 9, abi 2, sample 1), workloads e2e 17.

### Root causes found while making this work

| Symptom | Root cause | Fix |
|---|---|---|
| softmax/GEMM wrong at block ≥ 64 | naga emits GLSL `barrier()` with subgroup execution scope | `fix_workgroup_barriers` IR pass |
| GEMM returned 0 past the first sub-tile | naga reverses multi-dimensional array dimensions | 1-D shared arrays in generated kernels; translator reverses CUDA `__shared__` dims |
| ~280 µs per GPU job | Gravity signals fences ~150–250 µs late | completion word + retiring list |
| Pipelined frames slower than serial | queued jobs start only after the kernel retires the previous one | `serialize_render` for frames; compute stays double-buffered |
| Render self-test blank | Gravity rasterizes Y upside down | startup calibration probe, `ysign` push constant |
| First job after idle slow | GPU clock ramp-down | opt-in keep-warm that parks between pulses |
| Busy-poll threads SIGKILLed | `RLIMIT_RTTIME` hard limit | ¾ soft limit + SIGXCPU demotion watchdog |
| Slow SHA-256 on ARM | portable `sha2` code path | `sha2` `asm` feature (ARMv8 SHA instructions) |
| Capsule couldn't reach one service without full network | binary network switch | Landlock TCP port rules, brokered raw sockets |

Experimental drivers: see `deploy/linux/README.md` for the M4 bring-up hang and the safety
valves it motivated.
