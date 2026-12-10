# Frost Bridge — Architecture

A native macOS runtime that runs latency-critical Rust workloads in isolated **capsules**
and gives them brokered, zero-copy access to the Apple Silicon GPU and unified memory.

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
| `fb-core`    | ABI (arena header, `Job`, `Completion`), SPSC rings in shared memory, arenas, manifest, scheduling (RT, QoS, rusage), `os_sync_wait_on_address` doorbells |
| `fb-gpu`     | Metal: device, per-capsule queues, kernel registry (built-in MSL + custom), zero-copy wrap, validated batch encoding, job splitting, and the **hardware render pipeline** (vertex+fragment, texture aliasing an arena framebuffer) for the graphics plane |
| `fb-cuda`    | CUDA-compatible runtime over Metal (`cuda` branch): CUDA Driver/Runtime C ABI, CUDA-C→MSL translation, and a CUDA-Q-style GPU statevector simulator. Not NVIDIA CUDA — a compatibility layer for Apple Silicon. See `crates/fb-cuda/README.md` |
| `fb-capsule` | Seatbelt profile generation and process spawning |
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
  the bridge.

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
platform-specific piece sits behind `cfg(target_os)`, and the macOS build is unchanged.

| Piece                 | macOS                                   | Linux                                                                          |
|-----------------------|-----------------------------------------|--------------------------------------------------------------------------------|
| Capsule sandbox       | Seatbelt profile via `sandbox-exec`, exec in place | `fb-capsule/src/linux.rs`, run in the forked child before an in-place `execve` (the pid is kept, so the `Hello` pid check holds): own pgroup → close-on-exec everything except the granted fds → rlimits/affinity/nice → `unshare(USER\|IPC[\|NET])` with identity uid/gid maps → `NO_NEW_PRIVS` → **Landlock** → **seccomp** |
| Filesystem            | SBPL allow-list                          | Landlock handles every fs right the kernel knows (ABI 9 includes `connect()` to pathname UNIX sockets, so D-Bus and the frostd socket are unreachable). Grants: the binary and its ELF interpreter (exec), the shared libraries, `/dev/null` and friends, its own `/proc/self`, its root (rw), and the manifest's `sandbox.read`/`write`. `gpu_direct` adds `/dev/dri` with device ioctls plus the Vulkan/Mesa discovery files |
| Network               | SBPL `network*` deny                     | private, empty network namespace and Landlock TCP bind/connect deny (`sandbox.network = true` keeps the host netns) |
| Processes             | `process-fork` deny                      | seccomp: `clone` without `CLONE_THREAD` → EPERM, `clone3` → ENOSYS (libc falls back to `clone`), plus ptrace/mount/namespaces/bpf/io_uring/keyring/module syscalls denied; exec of anything but its own binary is denied by Landlock |
| IPC / signals         | SBPL                                     | IPC namespace; Landlock scopes abstract UNIX sockets and signals to the capsule |
| Core classes          | QoS → P/E cores                          | affinity mask from `cpu_capacity` (P = cpu0,7-9 and E = cpu1-6 on the M4) + nice 10 for the background class |
| Real-time             | Mach time-constraint policy (any thread) | the capsule asks frostd over `FROST_SCHED_FD`; frostd checks that the thread belongs to the capsule and against the manifest budget, then grants `SCHED_DEADLINE` → `SCHED_FIFO` → rtkit `SCHED_RR`; `RLIMIT_RTTIME` bounds it |
| Wait/wake             | `os_sync_wait_on_address`                | shared futex on the arena's control page                                        |
| GPU                   | Metal                                    | Vulkan (`fb-gpu/src/vulkan.rs`): one device, push-descriptor storage buffers and 32 B push constants per dispatch, `robustBufferAccess`, plus naga `ReadZeroSkipWrite` bounds checks on every shader |
| Arena                 | one file mapping, `newBufferWithBytesNoCopy` | control pages are a memfd; the data region is GPU memory exported as a **dma-buf** (falling back to host-pointer import); both are mapped contiguously, so `ArenaHeader`/rings/offsets are identical. The capsule receives `FROST_ARENA_DATA_FD` and maps the same two fds |
| Kernels               | MSL                                      | GLSL 450 compiled in-process to SPIR-V (built-ins in `fb-gpu/src/glsl/`; custom kernels are validated to use only the shared layout) |
| Graphics plane        | render into a texture aliasing the arena | dynamic rendering into an optimal-tiling image, then a copy into the arena framebuffer in the same submission (`stride = round_up(w*4, 256)` as on Metal) |
| `fb-cuda`             | CUDA-C → MSL                             | CUDA-C → GLSL (one module per kernel and block shape, cached); pointers are host-visible GPU memory, so `DevicePtr` is still a host address and the C ABI is unchanged (`libfb_cuda.so`) |

Within one trust domain the Linux backend is stricter than Metal. A custom kernel can only
touch the descriptor ranges frostd bound after validating them against the capsule's
window, because SPIR-V access is bounds-checked. Separate domains still get separate broker
processes, and therefore separate GPU address spaces.

Oversized jobs: on a device whose `maxStorageBufferRange` is smaller than an argument
(llvmpipe: 128 MiB), splittable built-ins are split into in-range dispatches automatically.
Other kernels get `BadArgs`.

Experimental drivers: see `deploy/linux/README.md` for the M4 bring-up hang and the
safety valves it motivated (`FROST_VK_TIMESTAMPS`, `FROST_VK_TIMEOUT_MS`,
`FROST_VK_DEVICE`, `frostd gpu-selftest`).
