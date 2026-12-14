# fb-cuda — a CUDA-compatible runtime for Apple Silicon

Run CUDA-style classical kernels **and** CUDA-Q-style quantum kernels directly on an Apple
Silicon GPU (tested on **Apple M4**), through Metal.

## Read this first: what this is, and what it cannot be

**There is no NVIDIA GPU in an Apple Silicon Mac.** CUDA is NVIDIA's proprietary stack
whose kernel driver binds to NVIDIA hardware over a closed interface. A *real* NVIDIA CUDA
driver therefore **cannot run on an M-series chip** — there is no device for it to talk to.
That is a hardware fact, not a limitation of this code, and no software anywhere changes it.

`fb-cuda` is a **compatibility layer**, in the spirit of
[ZLUDA](https://github.com/vosen/ZLUDA) / [SCALE](https://docs.scale-lang.com/) on other
non-NVIDIA hardware, but targeting Apple Silicon + Metal:

* it implements a useful **subset of the CUDA Driver API** (`cuInit`, `cuMemAlloc`,
  `cuLaunchKernel`, …) and **Runtime API** (`cudaMalloc`, `cudaMemcpy`, …),
* it dispatches the actual compute to the Mac's GPU via **Metal** (the same path the rest of
  Frost Bridge uses), and
* it adds a **CUDA-Q-style quantum backend**: a GPU statevector simulator.

It will *not* run an unmodified NVIDIA binary or arbitrary `.cubin`/PTX. Kernels are authored
in a **CUDA-C subset** that is source-translated to Metal Shading Language (see below).

## Why Metal maps onto CUDA so cleanly here

| CUDA concept | This runtime |
|---|---|
| `CUdeviceptr` | address of a `StorageModeShared` Metal buffer — unified memory, so H↔D copies are a real `memcpy` (zero-copy), matching Frost Bridge's arena model |
| `<<<grid, block>>>` | `dispatchThreadgroups:threadsPerThreadgroup:` (exact 1:1) |
| `threadIdx/blockIdx/blockDim/gridDim` | `thread_position_in_threadgroup` / `threadgroup_position_in_grid` / `threads_per_threadgroup` / `threadgroups_per_grid` |
| `__shared__` / `__syncthreads()` | `threadgroup` / `threadgroup_barrier` |
| PTX/cubin JIT | CUDA-C-subset → MSL translation + `newLibraryWithSource` |

## Classical example (Rust API)

```rust
use fb_cuda::{Arg, CudaRuntime};

let rt = CudaRuntime::new()?;
let module = rt.load_cuda_source(r#"
    extern "C" __global__ void saxpy(float a, const float* x, float* y, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = a * x[i] + y[i];
    }
"#)?;
let saxpy = module.function("saxpy")?;

let n = 1 << 20;
let (dx, dy) = (rt.malloc(n * 4)?, rt.malloc(n * 4)?);
rt.copy_to_device(dx, &vec![1.0f32; n])?;
rt.copy_to_device(dy, &vec![2.0f32; n])?;

let block = 256;
saxpy.launch_sync([(n as u32).div_ceil(block), 1, 1], [block, 1, 1],
    &[Arg::scalar(2.0f32), Arg::Ptr(dx), Arg::Ptr(dy), Arg::scalar(n as i32)])?;

let mut out = vec![0f32; n];
rt.copy_from_device(&mut out, dy)?;   // all 4.0
```

## Quantum example (CUDA-Q style)

```rust
use fb_cuda::{CudaRuntime, quantum::QuantumState};

let rt = CudaRuntime::new()?;
let mut q = QuantumState::new(&rt, 3)?;   // |000>
q.h(0)?; q.cx(0, 1)?; q.cx(1, 2)?;        // GHZ state on the GPU
let counts = q.sample(10_000, 42)?;       // ~5000 on |000>, ~5000 on |111>
```

Gates: `x y z h s sdg t tdg rx ry rz phase` and controlled `cx cy cz cphase`, plus
`apply_1q` / `apply_controlled_1q` for an arbitrary 2×2. Readout: `amplitudes`,
`probabilities`, `expect_z`, `sample`. Each gate is one GPU compute dispatch over
`2^(n-1)` amplitude pairs; a circuit is flushed as a single serial command buffer.

## C ABI / drop-in library

```
cargo build -p fb-cuda --release      # -> target/release/libfb_cuda.dylib
```

exports `cuInit`, `cuDeviceGet(Count|Name)`, `cuCtxCreate_v2`, `cuCtxSynchronize`,
`cuModuleLoadData`/`GetFunction`/`Unload`, `cuMemAlloc_v2`/`MemFree_v2`,
`cuMemcpyHtoD_v2`/`DtoH_v2`, `cuLaunchKernel`, `cuGetErrorString`, and Runtime-API
`cudaMalloc`/`cudaFree`/`cudaMemcpy`/`cudaDeviceSynchronize`/`cudaGetDeviceCount`.

`cuModuleLoadData`'s image is a **null-terminated CUDA-C-subset source string** (translated
to MSL and compiled), not a cubin. Launch via the Driver API's `cuLaunchKernel`; the Runtime
`kernel<<<...>>>(...)` syntax needs `nvcc` host stubs that are not emulated.

## CUDA-C subset supported by the translator

Supported: `__global__` entry points; `threadIdx/blockIdx/blockDim/gridDim`; pointer and
scalar kernel params; `__device__` helpers with value/scalar args; `__shared__`;
`__syncthreads()`; and the `f`-suffixed math builtins (`expf`, `sqrtf`, `fmaxf`, …).

Out of scope (hand-write MSL and use `CudaRuntime::load_msl` instead): textures/surfaces,
warp-shuffle intrinsics, device `atomicAdd` (Metal atomics differ), `__device__` helpers
taking pointers (MSL needs an explicit address space), and dynamic parallelism.

## Measured (Apple M4, 10-core GPU, macOS 27)

| Workload | Result |
|---|---|
| SAXPY, 16M f32, GPU | ~2.4 ms, result verified vs CPU |
| **SGEMM 1024³** (simdgroup-matrix) | ~3.8 ms, **~564 GFLOP/s** |
| **SGEMM 2048³** (simdgroup-matrix) | ~28.8 ms, **~597 GFLOP/s** |
| GHZ(3) sampling, 10k shots | ~50/50 on \|000⟩ / \|111⟩ |
| QFT, **22 qubits** (4.19M amplitudes, 253 gates) | evolved on GPU in ~108 ms |
| Test suite | 26 tests (classical + quantum + C ABI + SDK sample + GEMM/cuBLAS) pass on-device |

SAXPY is bandwidth-bound, so its CPU/GPU ratio is modest; compute-dense kernels (GEMM,
quantum evolution) are where the GPU pulls ahead.

## Matrix multiply and cuBLAS

Matmul is the AI hot path, so it gets a dedicated optimized kernel (`src/gemm.rs`) **plus an
ARM acceleration path**, and `sgemm` auto-dispatches to the fastest:

* **ARM / AMX** (`src/accel.rs`) — Apple's Accelerate BLAS on the Apple Silicon **AMX matrix
  coprocessor**. On unified memory it runs on the *same* device buffers with **zero copy**.
  Measured on an M4 it is the fastest SGEMM at every size (≈**1 TFLOP/s** f32), so `Auto`
  uses it whenever Accelerate is present.
* Metal GPU, two kernels: a **16×16 tiled** SGEMM (any shape, full `alpha`/`beta`) and a
  **simdgroup-matrix** fast path (`simdgroup_float8x8`) for `C = A·B` with M, N, K multiples
  of 8. Selectable for offloading the CPU or running GEMMs concurrently with it.

Rust API: `rt.sgemm(m, n, k, alpha, a, b, beta, c)` (row-major), `rt.sgemm_sync(...)`,
`rt.set_gemm_backend(GemmBackend::Auto | Gpu | Cpu)`. `cublasSgemm` rides the same dispatch,
so the cuBLAS path is ARM-accelerated for free.

Measured on M4 (Metal GPU vs ARM/AMX, ms):

| size | Metal GPU | ARM/AMX | AMX speedup |
|---|---|---|---|
| 256³ | 0.22 | 0.04 | ~6× |
| 1024³ | 2.6 | 2.1 | ~1.3× |
| 2048³ | 28.1 | 16.8 | ~1.7× |
| 4096³ | 229.6 | 134.8 | ~1.7× |

(vs a naive multi-threaded CPU GEMM, AMX is ~100–300× faster.)

**cuBLAS compatibility:** the C ABI exports `cublasCreate`/`cublasDestroy`/`cublasSgemm`
(and the `_v2` forms). cuBLAS is column-major; the shim maps that onto the row-major kernel
by the identity `colmajor(C=A·B) == rowmajor_gemm(n, m, k, B, A)`, so **nothing is
transposed in memory**. Supported subset: `CUBLAS_OP_N`/`OP_N` with packed leading dims
(`lda=m, ldb=k, ldc=m`); other cases return `CUBLAS_STATUS_NOT_SUPPORTED`.

**Memory:** `malloc`/`free` keep freed buffers in a bounded reuse **pool** (`trim_pool()`
to release), so buffer-churning workloads skip repeated Metal allocations — and because the
memory is unified, host↔device transfers stay zero-copy `memcpy`s.

## Linux (Vulkan) backend

On Linux the same API is served by `src/vulkan.rs`: CUDA-C is translated to GLSL compute
and compiled to SPIR-V in-process; buffers are host-visible device memory, so `CUdeviceptr`
stays a host address. Differences from the Metal backend:

* **Stream recording**: launches are recorded and flushed as one command buffer at the next
  synchronization point (device memcpy, synchronize, CPU GEMM, or 256 launches); async
  launch ~2.4 µs, launch+sync ~60 µs on an M4 under Gravity. `FROST_CUDA_STREAM=0` disables.
* **SGEMM**: a generated register-blocked GPU kernel (~510 GFLOP/s at 4096³) and a NEON CPU
  engine (`src/neon.rs`, 577 GFLOP/s on 10 cores, persistent thread pool). `Auto` uses NEON
  for m ≤ 8 (decode/GEMV) and for products up to `FROST_GEMM_CPU_MAX_FLOP` (3·10⁸), the GPU
  above. There is no Accelerate on Linux.
* **`__shared__` multi-dimensional arrays** are emitted with reversed dimensions to match
  naga's layout, and every `__syncthreads()` is a true workgroup barrier (fb-gpu rewrites
  naga's subgroup-scoped barriers).

See ARCHITECTURE.md § "`fb-cuda` on Linux" and § "GEMM engines".

## Relation to issue #9 (NVIDIA CUDA support)

Issue #9 scopes two backends. This crate delivers **Option A — local CUDA→Metal**:

| #9 item | Status |
|---|---|
| Milestone 1 — spike one kernel (SAXPY) through CUDA → MSL, verified vs built-ins | ✅ `examples/saxpy.rs`, `tests/classical.rs` |
| Milestone 2 — minimal runtime shim and run an **unmodified CUDA sample** | ✅ `tests/sample.rs` runs the NVIDIA `vectorAdd` sample kernel verbatim through `cuInit`→`cuLaunchKernel` |
| Runtime shim — `libcudart`/`libcuda`-compatible layer | ✅ 22 exported symbols in `libfb_cuda.dylib` (`tests/abi.rs`) |
| Mapping — warp↔simdgroup, `__shared__`↔`threadgroup`, `__syncthreads`↔`threadgroup_barrier` | ✅ `src/translate.rs` |
| Milestone 3 — perf comparison translated vs native MSL | ◻️ partial (see Measured table) |
| **Option B — remote NVIDIA lane** (`frostd-remote`, real cuBLAS/cuDNN/PTX) | ◻️ **not built** — tracked separately |

The compile path here is **source-to-source** (CUDA-C subset → MSL via `newLibraryWithSource`),
not #9's suggested clang→SPIR-V→SPIRV-Cross pipeline. That trades broad `.cu` ingestion for a
dependency-free runtime; full PTX/SASS and cuBLAS/cuDNN parity remain non-goals (Option B).

## Tests

```
cargo test -p fb-cuda          # classical, quantum, abi, sample, gemm (+cuBLAS) — all on the GPU
cargo run -p fb-cuda --release --example gemm_bench
cargo run -p fb-cuda --release --example saxpy
cargo run -p fb-cuda --release --example quantum_ghz
```
