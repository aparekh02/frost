//! fb-gpu: thin, latency-oriented GPU layer used by `frostd`.
//!
//! Two backends behind one API:
//!
//! * **macOS — Metal** (`metal.rs`): one `MTLDevice`, a high-priority command queue per
//!   capsule, built-in kernels compiled from MSL, zero-copy wrapping of file-backed shared
//!   arenas (`newBufferWithBytesNoCopy`, StorageModeShared), hardware rasterization into a
//!   texture that aliases the arena framebuffer.
//! * **Linux — Vulkan** (`vulkan.rs`): one `VkDevice` (Asahi/Honeykrisp on Apple Silicon,
//!   any Mesa or vendor driver elsewhere; llvmpipe as a software fallback), built-in
//!   kernels written in GLSL and compiled to SPIR-V in-process (naga), push descriptors +
//!   push constants so a dispatch needs no descriptor-set allocation. The arena's data
//!   region is GPU memory exported as a **dma-buf** (or imported host memory) that the
//!   capsule maps directly — still zero-copy, unified memory.
//!
//! In both, a [`Batch`] encodes many [`Job`](fb_core::abi::Job)s into one command buffer,
//! validating every buffer reference against the owning arena's data region first.

use fb_core::abi::{kernel, Job, MAX_ARGS};

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::*;

#[cfg(target_os = "linux")]
mod vulkan;
#[cfg(target_os = "linux")]
pub use vulkan::*;

/// One GVertex is 48 bytes; the capsule writes an array of these into its arena and the
/// hardware pipeline pulls them by vertex_id. Must match `struct GVertex` in render.metal.
pub const VERTEX_BYTES: usize = 48;

/// Allowed window inside a buffer that jobs may reference (the arena data region).
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub off: u64,
    pub len: u64,
}

pub struct Done {
    pub ok: bool,
    pub gpu_ns: u64,
    pub error: Option<String>,
}

/// Split a dispatch of a *splittable* built-in kernel into chunks of at most
/// `max_items` work items, rewriting buffer offsets and counts so each chunk is an
/// independent, valid dispatch. This lets the scheduler bound how long a low-priority
/// capsule can occupy the GPU (Metal cannot preempt a running kernel).
/// Returns `None` if the kernel isn't splittable or splitting would misalign a buffer.
pub fn split_job(job: &Job, max_items: u32) -> Option<Vec<Job>> {
    // (items, threads per item, per-arg byte stride per item, index of count param)
    let (items, tpi, strides): (u32, u32, [u64; MAX_ARGS]) = match job.kernel {
        kernel::VADD_F32 => (job.params[0], 1, [4, 4, 4, 0, 0, 0]),
        kernel::SAXPY_F32 => (job.params[0], 1, [4, 4, 0, 0, 0, 0]),
        kernel::SHA256_BATCH => (job.params[0], 1, [job.params[2] as u64, 32, 0, 0, 0, 0]),
        kernel::GEMV_F32 => (job.params[0], 32, [job.params[1] as u64 * 4, 0, 4, 0, 0, 0]),
        _ => return None,
    };
    let max_items = max_items.max(16) / 16 * 16;
    if items <= max_items || job.grid[1] > 1 || job.grid[2] > 1 || job.grid[0] != items * tpi {
        return None;
    }
    let mut out = Vec::new();
    let mut base = 0u32;
    while base < items {
        let n = (items - base).min(max_items);
        let mut c = *job;
        c.params[0] = n;
        c.grid = [n * tpi, 1, 1];
        for i in 0..job.n_args as usize {
            let s = strides[i];
            if s == 0 {
                continue; // broadcast argument (e.g. GEMV x)
            }
            let off = job.args[i].off + base as u64 * s;
            if !off.is_multiple_of(16) {
                return None;
            }
            c.args[i] = fb_core::abi::BufRef { off, len: n as u64 * s };
        }
        out.push(c);
        base += n;
    }
    Some(out)
}
