//! Optimized single-precision matrix multiply (Metal on macOS; a tiled GLSL kernel on
//! Linux, see `vulkan.rs`) — the hot path for AI and the
//! backing for the cuBLAS-compatible `cublasSgemm` in [`crate::driver`].
//!
//! Two kernels:
//! * **tiled** — a 16×16 threadgroup-shared-memory GEMM that handles any M/N/K and full
//!   `alpha`/`beta`. Correct for every shape; the default.
//! * **simdgroup** — uses Apple-GPU `simdgroup_float8x8` matrix units for a large speedup,
//!   used automatically when M, N, K are multiples of 8 and it's a plain `C = A·B`
//!   (`alpha == 1`, `beta == 0`). Falls back to tiled otherwise.
//!
//! All matrices are row-major and packed (the Rust-facing convention). cuBLAS's
//! column-major convention is handled by the shim in [`crate::driver`] via argument
//! swapping, so no data is transposed.

/// Which hardware runs a GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GemmBackend {
    /// Pick the fastest available: on Apple Silicon that's the ARM **AMX** units via
    /// Accelerate, which measured faster than the Metal kernel at every size on an M4
    /// (~1 TFLOP/s f32 vs ~0.6). Falls back to Metal where Accelerate isn't present. Default.
    Auto = 0,
    /// Always the Metal GPU (useful to offload the CPU, or for concurrent GEMMs).
    Gpu = 1,
    /// Always the ARM CPU / AMX (Accelerate); falls back to GPU if Accelerate is absent.
    Cpu = 2,
}

#[cfg(target_os = "macos")]
pub use metal_impl::GemmKernels;

#[cfg(target_os = "macos")]
mod metal_impl {
use crate::metal::{Dev, Pipe};
use crate::{CudaRuntime, DevicePtr};
use anyhow::{anyhow, Result};
use objc2::rc::Retained;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use super::GemmBackend;

/// Must match `struct GemmParams` in the MSL below (all 4-byte fields, 20 bytes total).
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
}

/// Cached, compiled GEMM pipelines. `simd` is `None` if the device/driver couldn't compile
/// the simdgroup-matrix kernel (then the tiled kernel is always used).
#[derive(Clone)]
pub struct GemmKernels {
    tiled: Retained<Pipe>,
    simd: Option<Retained<Pipe>>,
}

const GEMM_TILED_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct GemmParams { uint M; uint N; uint K; float alpha; float beta; };

kernel void sgemm_tiled(device const float* A  [[buffer(0)]],
                        device const float* B  [[buffer(1)]],
                        device float* C        [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tid  [[thread_position_in_threadgroup]],
                        uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint T = 16;
    threadgroup float As[16][16];
    threadgroup float Bs[16][16];
    uint row = tgid.y * T + tid.y;
    uint col = tgid.x * T + tid.x;
    float acc = 0.0f;
    uint ntiles = (p.K + T - 1) / T;
    for (uint t = 0; t < ntiles; ++t) {
        uint aCol = t * T + tid.x;
        uint bRow = t * T + tid.y;
        As[tid.y][tid.x] = (row < p.M && aCol < p.K) ? A[row * p.K + aCol] : 0.0f;
        Bs[tid.y][tid.x] = (bRow < p.K && col < p.N) ? B[bRow * p.N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < T; ++kk) acc += As[tid.y][kk] * Bs[kk][tid.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.M && col < p.N) {
        uint idx = row * p.N + col;
        C[idx] = p.alpha * acc + p.beta * C[idx];
    }
}
"#;

const GEMM_SIMD_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct GemmParams { uint M; uint N; uint K; float alpha; float beta; };

// One simdgroup computes one 8x8 output tile. Only used when M,N,K % 8 == 0 and the op is a
// plain C = A*B (alpha==1, beta==0), so every 8x8 load/store is fully in bounds.
kernel void sgemm_simd(device const float* A  [[buffer(0)]],
                       device const float* B  [[buffer(1)]],
                       device float* C        [[buffer(2)]],
                       constant GemmParams& p [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    uint row0 = tgid.y * 8;
    uint col0 = tgid.x * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0; kk < p.K; kk += 8) {
        simdgroup_float8x8 a, b;
        simdgroup_load(a, A + row0 * p.K + kk, p.K);   // row-major, leading dim K
        simdgroup_load(b, B + kk * p.N + col0, p.N);   // row-major, leading dim N
        simdgroup_multiply_accumulate(acc, a, b, acc); // acc = a*b + acc
    }
    simdgroup_store(acc, C + row0 * p.N + col0, p.N);
}
"#;

fn compile_pipe(dev: &Dev, src: &str, name: &str) -> Result<Retained<Pipe>> {
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(src), None)
        .map_err(|e| anyhow!("gemm MSL compile ({name}): {}", e.localizedDescription()))?;
    let f = lib
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| anyhow!("gemm entry `{name}` missing"))?;
    dev.newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| anyhow!("gemm pipeline `{name}`: {}", e.localizedDescription()))
}

impl CudaRuntime {
    fn gemm_kernels(&self) -> Result<GemmKernels> {
        let mut g = self.gemm.lock().unwrap();
        if let Some(k) = g.as_ref() {
            return Ok(k.clone());
        }
        let tiled = compile_pipe(&self.dev, GEMM_TILED_MSL, "sgemm_tiled")?;
        let simd = match compile_pipe(&self.dev, GEMM_SIMD_MSL, "sgemm_simd") {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("fb-cuda: simdgroup GEMM unavailable, using tiled: {e}");
                None
            }
        };
        let k = GemmKernels { tiled, simd };
        *g = Some(k.clone());
        Ok(k)
    }

    /// Select the GEMM backend (see [`GemmBackend`]). Default is `Auto`.
    pub fn set_gemm_backend(&self, b: GemmBackend) {
        self.gemm_backend.store(b as u8, Ordering::Relaxed);
    }

    /// `C = alpha * A · B + beta * C`, row-major and packed (A `m×k`, B `k×n`, C `m×n`).
    ///
    /// Dispatches to the fastest backend for the problem size: the ARM **AMX** units
    /// (Accelerate) for small matmuls, the **Metal GPU** for large ones — both operating on
    /// the same unified-memory buffers with zero copy. The GPU path is enqueued (call
    /// [`CudaRuntime::synchronize`] before reading `C`); the ARM/AMX path is synchronous.
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let f = std::mem::size_of::<f32>();
        self.check_range(a, m.saturating_mul(k).saturating_mul(f))?;
        self.check_range(b, k.saturating_mul(n).saturating_mul(f))?;
        self.check_range(c, m.saturating_mul(n).saturating_mul(f))?;

        let use_cpu = match self.gemm_backend.load(Ordering::Relaxed) {
            1 => false,                   // force GPU
            2 => crate::accel::AVAILABLE, // force ARM-CPU
            _ => crate::accel::AVAILABLE, // auto: ARM/AMX is the faster SGEMM on Apple Silicon
        };
        if use_cpu {
            // Drain pending GPU work so AMX sees the latest writes and ordering holds.
            self.synchronize()?;
            unsafe {
                crate::accel::sgemm_rowmajor(
                    m, n, k, alpha, a as *const f32, b as *const f32, beta, c as *mut f32,
                );
            }
            return Ok(());
        }

        let kernels = self.gemm_kernels()?;
        let use_simd = kernels.simd.is_some()
            && m % 8 == 0
            && n % 8 == 0
            && k % 8 == 0
            && alpha == 1.0
            && beta == 0.0;
        let pipe = if use_simd {
            kernels.simd.as_ref().unwrap()
        } else {
            &kernels.tiled
        };

        let params = GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            alpha,
            beta,
        };

        let (abuf, aoff) = self.resolve(a)?;
        let (bbuf, boff) = self.resolve(b)?;
        let (cbuf, coff) = self.resolve(c)?;

        let cb = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("commandBuffer failed"))?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("computeCommandEncoder failed"))?;
        enc.setComputePipelineState(pipe);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&abuf), aoff, 0);
            enc.setBuffer_offset_atIndex(Some(&bbuf), boff, 1);
            enc.setBuffer_offset_atIndex(Some(&cbuf), coff, 2);
            let bytes = std::slice::from_raw_parts(
                &params as *const GemmParams as *const u8,
                std::mem::size_of::<GemmParams>(),
            );
            enc.setBytes_length_atIndex(
                NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(),
                bytes.len(),
                3,
            );
        }

        if use_simd {
            // one simdgroup (32 threads) per 8x8 output tile
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: n / 8, height: m / 8, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        } else {
            const T: usize = 16;
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: (n + T - 1) / T, height: (m + T - 1) / T, depth: 1 },
                MTLSize { width: T, height: T, depth: 1 },
            );
        }
        enc.endEncoding();
        cb.commit();
        self.pending.lock().unwrap().push(cb);
        Ok(())
    }

    /// Convenience: [`CudaRuntime::sgemm`] followed by [`CudaRuntime::synchronize`].
    pub fn sgemm_sync(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
    ) -> Result<()> {
        self.sgemm(m, n, k, alpha, a, b, beta, c)?;
        self.synchronize()
    }

    /// Whether the simdgroup-matrix fast path compiled on this device.
    pub fn has_simd_gemm(&self) -> bool {
        self.gemm_kernels().map(|k| k.simd.is_some()).unwrap_or(false)
    }
}
}
