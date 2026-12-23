//! # fb-cuda — a CUDA-compatible runtime for Apple Silicon
//!
//! **There is no NVIDIA GPU in an Apple Silicon Mac.** CUDA is NVIDIA's proprietary
//! stack whose kernel driver binds to NVIDIA hardware; it physically cannot run on an
//! M-series chip. This crate is therefore *not* the NVIDIA CUDA driver. It is a
//! **compatibility layer**: it implements a useful subset of the CUDA Driver API, the
//! CUDA Runtime API and a CUDA-Q-style quantum kernel API, and dispatches the actual
//! compute to the Mac's GPU through **Metal** (the same path `fb-gpu`/`frostd` use).
//!
//! The approach mirrors ZLUDA / SCALE on other non-NVIDIA hardware:
//!
//! * `CUdeviceptr` is the address of a `StorageModeShared` Metal buffer. Because Apple
//!   Silicon has unified memory, host↔device copies are real `memcpy`s over the same
//!   physical pages — zero-copy, matching Frost Bridge's arena model.
//! * CUDA kernels are authored in a **CUDA-C subset** (see [`translate`]) that is
//!   source-translated to Metal Shading Language and compiled at load time with
//!   `newLibraryWithSource`.
//! * CUDA's `<<<grid, block>>>` maps exactly onto Metal's
//!   `dispatchThreadgroups:threadsPerThreadgroup:`; `threadIdx/blockIdx/blockDim/gridDim`
//!   map onto Metal's thread-position attributes.
//!
//! Two front ends sit on top of [`CudaRuntime`]:
//! * the ergonomic Rust API in this module (used by the tests and examples), and
//! * the C ABI in [`driver`] (`cuInit`, `cuLaunchKernel`, `cudaMalloc`, …), which lets a
//!   `libfb_cuda.dylib` stand in for `libcuda`/`libcudart` for programs using that subset.
//!
//! The quantum (CUDA-Q) front end is in [`quantum`].
//!
//! ## Linux
//!
//! On Linux (including Asahi Linux on the same Apple Silicon) the runtime runs on
//! **Vulkan** through `fb-gpu`'s device: CUDA-C is translated to GLSL
//! ([`translate::cuda_to_glsl`], one module per kernel and block shape) and compiled to
//! SPIR-V in-process, device pointers are host-visible GPU memory (still unified, still a
//! plain `memcpy`), the quantum statevector gates and the tiled SGEMM are GLSL compute
//! shaders, and the same C ABI in [`driver`] builds as `libfb_cuda.so`.
//!
//! ## Scale
//!
//! * [`quantum`] simulates up to **30 qubits** (an 8 GiB statevector) on a 16 GB machine:
//!   chunked unified-memory storage, f64 gate fusion, tiled multi-gate passes on the GPU
//!   (or all CPU cores), and streaming f64 readouts. Design in [`qsim`].
//! * [`mps`] simulates **100,000+ qubits** of lowly entangled circuits as a matrix
//!   product state (the `tensornet-mps` approach) on all CPU cores.
//! * [`nn`] provides the neural-network building blocks (fused GEMM + bias + activation,
//!   softmax, layer/RMS norm, attention) on the GPU stream with CPU fallbacks.

pub mod accel;
pub mod driver;
pub mod gemm;
pub mod neon;
pub mod mps;
pub mod nn;
pub mod qsim;
pub mod quantum;
pub mod translate;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::{CudaRuntime, Function, Module};

#[cfg(target_os = "linux")]
mod vulkan;
#[cfg(target_os = "linux")]
pub use vulkan::{CudaRuntime, Function, Module};

/// Most pointer parameters a kernel may take on the Vulkan backend (storage bindings).
pub const MAX_PTR_PARAMS: usize = 6;
/// Most scalar-parameter bytes on the Vulkan backend (push constants).
pub const MAX_PUSH_BYTES: usize = 32;

/// A CUDA device pointer. It is literally the host-visible address of a shared Metal
/// buffer (unified memory), so the host can also read/write it directly.
pub type DevicePtr = u64;

/// An argument to a kernel launch.
#[derive(Clone, Debug)]
pub enum Arg {
    /// A device pointer (bound with `setBuffer:offset:atIndex:`).
    Ptr(DevicePtr),
    /// Raw scalar bytes (bound with `setBytes:length:atIndex:`).
    Scalar(Vec<u8>),
}

impl Arg {
    /// Convenience: a scalar argument from any `Copy` plain-old-data value.
    pub fn scalar<T: Copy>(v: T) -> Arg {
        let bytes = unsafe {
            std::slice::from_raw_parts(&v as *const T as *const u8, std::mem::size_of::<T>())
        };
        Arg::Scalar(bytes.to_vec())
    }
}

/// The signature of one kernel: its name and ordered parameters.
#[derive(Clone, Debug)]
pub struct KernelSig {
    pub name: String,
    pub params: Vec<Param>,
}

/// One kernel parameter.
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    /// Pointer parameters are bound as buffers; scalars are bound inline with `setBytes`.
    pub is_pointer: bool,
    /// Size in bytes of a scalar argument's value (8 for pointers). Used by the C ABI's
    /// `cuLaunchKernel` to copy the right number of bytes out of `kernelParams`.
    pub byte_size: usize,
}

