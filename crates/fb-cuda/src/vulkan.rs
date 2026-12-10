//! Vulkan backend for the CUDA runtime (Linux), on top of `fb-gpu`'s device.
//!
//! * `cudaMalloc` → a host-visible, host-coherent GPU buffer (device-local on unified-memory
//!   GPUs such as Apple Silicon under Asahi). The returned `DevicePtr` is its persistent CPU
//!   mapping, so — exactly as on macOS — host↔device copies are plain `memcpy`s over the
//!   same pages and the C ABI in [`crate::driver`] is unchanged.
//! * `cuModuleLoadData` → [`translate::cuda_to_glsl`]; each kernel is compiled to SPIR-V
//!   per launch block shape (baked `local_size`, cached).
//! * `<<<grid, block>>>` → `vkCmdDispatch(grid)` with the block as the workgroup size;
//!   pointer args are bound as storage buffers at their offset, scalars as push constants.
//! * Launches are submitted immediately and tracked until [`CudaRuntime::synchronize`]
//!   (CUDA's default stream); every submission starts with a full compute/transfer barrier,
//!   so launches observe each other's writes in order.

use crate::gemm::GemmBackend;
use crate::{translate, Arg, DevicePtr, KernelSig};
use anyhow::{anyhow, bail, Context, Result};
use fb_gpu::{Gpu, GpuBuffer, GpuQueue, InFlight, Kernel};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const MAX_POOL: usize = 64;

/// One device shared by every runtime in the process (`cuInit` is idempotent).
fn device() -> Result<Arc<Gpu>> {
    static DEV: OnceLock<std::result::Result<Arc<Gpu>, String>> = OnceLock::new();
    DEV.get_or_init(|| Gpu::new().map(Arc::new).map_err(|e| format!("{e:#}")))
        .clone()
        .map_err(|e| anyhow!("no GPU for fb-cuda: {e}"))
}

struct Allocation {
    base: u64,
    len: usize,
    buf: Arc<GpuBuffer>,
}

pub struct CudaRuntime {
    gpu: Arc<Gpu>,
    queue: GpuQueue,
    allocs: Mutex<Vec<Allocation>>,
    pool: Mutex<Vec<(usize, Arc<GpuBuffer>)>>,
    pending: Mutex<Vec<InFlight>>,
    gemm: Mutex<Option<Arc<Kernel>>>,
    gemm_backend: AtomicU8,
}

impl CudaRuntime {
    /// Initialize the runtime on the Vulkan device (CUDA's `cuInit`).
    pub fn new() -> Result<Arc<CudaRuntime>> {
        let gpu = device()?;
        let queue = gpu.new_queue()?;
        Ok(Arc::new(CudaRuntime {
            gpu,
            queue,
            allocs: Mutex::new(Vec::new()),
            pool: Mutex::new(Vec::new()),
            pending: Mutex::new(Vec::new()),
            gemm: Mutex::new(None),
            gemm_backend: AtomicU8::new(0),
        }))
    }

    /// The device name, e.g. "Apple M4 (G16G B0)" or "llvmpipe (...)".
    pub fn device_name(&self) -> String {
        self.gpu.name()
    }

    /// Whether host and device share memory (integrated GPU / software device).
    pub fn unified_memory(&self) -> bool {
        self.gpu.unified_memory()
    }

    /// The underlying `fb-gpu` device.
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// `cudaMalloc`.
    pub fn malloc(&self, len: usize) -> Result<DevicePtr> {
        let len = len.max(1);
        {
            let mut pool = self.pool.lock().unwrap();
            if let Some(idx) = pool.iter().position(|(cap, _)| *cap >= len && *cap <= len.saturating_mul(2).max(len + 4096)) {
                let (cap, buf) = pool.swap_remove(idx);
                let base = buf.as_ptr() as u64;
                self.allocs.lock().unwrap().push(Allocation { base, len: cap, buf });
                return Ok(base);
            }
        }
        let buf = Arc::new(self.gpu.alloc(len).with_context(|| format!("cudaMalloc({len})"))?);
        let base = buf.as_ptr() as u64;
        self.allocs.lock().unwrap().push(Allocation { base, len, buf });
        Ok(base)
    }

    /// `cudaFree`: back to the reuse pool.
    pub fn free(&self, ptr: DevicePtr) -> Result<()> {
        let mut a = self.allocs.lock().unwrap();
        let pos = a.iter().position(|al| al.base == ptr).ok_or_else(|| anyhow!("free: unknown device pointer {ptr:#x}"))?;
        let al = a.swap_remove(pos);
        drop(a);
        let mut pool = self.pool.lock().unwrap();
        pool.push((al.len, al.buf));
        if pool.len() > MAX_POOL {
            pool.remove(0);
        }
        Ok(())
    }

    /// Release every pooled buffer.
    pub fn trim_pool(&self) {
        self.pool.lock().unwrap().clear();
    }

    /// Resolve a device pointer to (buffer, byte offset, bytes to the end of the allocation).
    fn resolve(&self, ptr: DevicePtr) -> Result<(Arc<GpuBuffer>, u64, u64)> {
        let a = self.allocs.lock().unwrap();
        for al in a.iter() {
            if ptr >= al.base && ptr < al.base + al.len as u64 {
                let off = ptr - al.base;
                return Ok((al.buf.clone(), off, al.len as u64 - off));
            }
        }
        bail!("device pointer {ptr:#x} is not inside any allocation")
    }

    fn check_range(&self, ptr: DevicePtr, len: usize) -> Result<()> {
        let a = self.allocs.lock().unwrap();
        for al in a.iter() {
            if ptr >= al.base && ptr.checked_add(len as u64).is_some_and(|e| e <= al.base + al.len as u64) {
                return Ok(());
            }
        }
        bail!("range [{ptr:#x}, +{len}) escapes every allocation")
    }

    /// `cudaMemcpy(HostToDevice)` — a plain `memcpy` into the mapped GPU memory.
    ///
    /// # Safety
    /// `dst .. dst+len` must lie inside one live allocation.
    pub unsafe fn memcpy_htod(&self, dst: DevicePtr, src: &[u8]) -> Result<()> {
        self.check_range(dst, src.len())?;
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, src.len());
        Ok(())
    }

    /// `cudaMemcpy(DeviceToHost)`.
    ///
    /// # Safety
    /// `src .. src+dst.len()` must lie inside one live allocation.
    pub unsafe fn memcpy_dtoh(&self, dst: &mut [u8], src: DevicePtr) -> Result<()> {
        self.check_range(src, dst.len())?;
        std::ptr::copy_nonoverlapping(src as *const u8, dst.as_mut_ptr(), dst.len());
        Ok(())
    }

    /// `cudaMemcpy(DeviceToDevice)`: ordered after prior launches (drains them first).
    pub fn memcpy_dtod(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
        self.check_range(dst, len)?;
        self.check_range(src, len)?;
        self.synchronize()?;
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
        Ok(())
    }

    pub fn copy_to_device<T: Copy>(&self, dst: DevicePtr, src: &[T]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src)) };
        unsafe { self.memcpy_htod(dst, bytes) }
    }

    pub fn copy_from_device<T: Copy>(&self, dst: &mut [T], src: DevicePtr) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, std::mem::size_of_val(dst)) };
        unsafe { self.memcpy_dtoh(bytes, src) }
    }

    /// Compile a module from **CUDA-C subset** source (translated to GLSL per kernel).
    pub fn load_cuda_source(self: &Arc<Self>, cuda_src: &str) -> Result<Arc<Module>> {
        let kernels = translate::cuda_to_glsl(cuda_src).context("CUDA→GLSL translation")?;
        let mut entries = HashMap::new();
        for k in kernels {
            // Compile once eagerly at a common block shape so syntax errors surface at
            // module load (cuModuleLoadData), not at first launch.
            let probe = self.gpu.compile_kernel(&k.sig.name, &k.source([64, 1, 1]), true).with_context(|| {
                format!("kernel `{}` — generated GLSL:\n{}", k.sig.name, k.source([64, 1, 1]))
            })?;
            let mut cache = HashMap::new();
            cache.insert([64, 1, 1], Arc::new(probe));
            entries.insert(k.sig.name.clone(), Arc::new(Entry { sig: k.sig.clone(), kind: Kind::Cuda { k, cache: Mutex::new(cache) } }));
        }
        Ok(Arc::new(Module { rt: self.clone(), entries }))
    }

    /// Compile a module from GLSL with a fixed workgroup size and caller-supplied
    /// signatures (one kernel per module; entry `main`). Used by the quantum backend.
    pub fn load_glsl(self: &Arc<Self>, glsl: &str, functions: Vec<KernelSig>) -> Result<Arc<Module>> {
        let mut entries = HashMap::new();
        for sig in functions {
            let k = self.gpu.compile_kernel(&sig.name, glsl, true)?;
            entries.insert(sig.name.clone(), Arc::new(Entry { sig, kind: Kind::Fixed(Arc::new(k)) }));
        }
        Ok(Arc::new(Module { rt: self.clone(), entries }))
    }

    /// Launch `func` with CUDA `<<<grid, block>>>` semantics. Enqueued; call
    /// [`CudaRuntime::synchronize`] before reading results back.
    pub fn launch(&self, func: &Function, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<()> {
        let sig = &func.entry.sig;
        if args.len() != sig.params.len() {
            bail!("`{}` expects {} args, got {}", sig.name, sig.params.len(), args.len());
        }
        let block = block.map(|v| v.max(1));
        let lim = self.gpu.limits();
        let total: u64 = block.iter().map(|&v| v as u64).product();
        if total > lim.max_compute_work_group_invocations as u64 || (0..3).any(|i| block[i] > lim.max_compute_work_group_size[i]) {
            bail!("block {block:?} exceeds the device's workgroup limits for `{}`", sig.name);
        }
        let k = func.pipeline(&self.gpu, block)?;
        let mut binds: Vec<(Arc<GpuBuffer>, u64, u64)> = Vec::new();
        let mut push = Vec::new();
        for (i, (a, p)) in args.iter().zip(&sig.params).enumerate() {
            match (a, p.is_pointer) {
                (Arg::Ptr(ptr), true) => {
                    let (buf, off, rem) = self.resolve(*ptr)?;
                    let align = lim.min_storage_buffer_offset_alignment.max(1);
                    if off % align != 0 {
                        bail!("arg {i} ({}): device pointer offset {off} is not a multiple of the device's storage-buffer alignment {align}", p.name);
                    }
                    binds.push((buf, off, rem.min(lim.max_storage_buffer_range as u64)));
                }
                (Arg::Scalar(bytes), false) => {
                    if bytes.len() != p.byte_size {
                        bail!("arg {i} ({}): {} bytes given, kernel expects {}", p.name, bytes.len(), p.byte_size);
                    }
                    push.extend_from_slice(bytes);
                }
                _ => bail!("arg {i} ({}) has the wrong kind for `{}`", p.name, sig.name),
            }
        }
        let refs: Vec<(&GpuBuffer, u64, u64)> = binds.iter().map(|(b, o, l)| (&**b, *o, *l)).collect();
        let mut b = self.gpu.batch_on(&self.queue)?;
        b.dispatch(&k, &refs, &push, grid.map(|v| v.max(1)))?;
        self.pending.lock().unwrap().push(b.commit());
        Ok(())
    }

    /// Encode a sequence of dispatches of `func` over one state buffer, each with its own
    /// parameter block, into one submission (barriers between them), then wait. The
    /// parameter blocks are packed into a storage buffer and selected by index (binding 1).
    pub(crate) fn dispatch_serial(&self, func: &Function, state: DevicePtr, ops: &[(Vec<u8>, usize)]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let Kind::Fixed(k) = &func.entry.kind else { bail!("dispatch_serial needs a fixed-size kernel") };
        let stride = ops[0].0.len();
        let pbuf = self.gpu.alloc(stride * ops.len())?;
        for (i, (p, _)) in ops.iter().enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), pbuf.as_ptr().add(i * stride), stride) };
        }
        let (sbuf, soff, slen) = self.resolve(state)?;
        let maxg = self.gpu.limits().max_compute_work_group_count[0];
        let mut b = self.gpu.batch_on(&self.queue)?;
        for (i, (_, total)) in ops.iter().enumerate() {
            let g = (*total as u32).div_ceil(k.local[0]).max(1);
            let gy = g.div_ceil(maxg);
            b.dispatch(k, &[(&sbuf, soff, slen), (&pbuf, 0, (stride * ops.len()) as u64)], &(i as u32).to_le_bytes(), [g.div_ceil(gy), gy, 1])?;
        }
        let d = b.commit().wait();
        if !d.ok {
            bail!("quantum gate batch failed: {}", d.error.unwrap_or_default());
        }
        Ok(())
    }

    /// `cudaDeviceSynchronize`: wait for every enqueued launch; surface the first error.
    pub fn synchronize(&self) -> Result<()> {
        let pending: Vec<InFlight> = std::mem::take(&mut *self.pending.lock().unwrap());
        let mut err = None;
        for f in pending {
            let d = f.wait();
            if !d.ok && err.is_none() {
                err = d.error.or(Some("unknown GPU error".into()));
            }
        }
        match err {
            Some(e) => bail!("kernel execution failed: {e}"),
            None => Ok(()),
        }
    }

    // ---- GEMM (cuBLAS backing) -------------------------------------------------------------

    /// Select the GEMM backend. On Linux there is no Accelerate/AMX path, so every choice
    /// runs on the GPU.
    pub fn set_gemm_backend(&self, b: GemmBackend) {
        self.gemm_backend.store(b as u8, Ordering::Relaxed);
    }

    /// `C = alpha * A · B + beta * C`, row-major and packed, on the GPU (tiled shared-
    /// memory kernel). Enqueued; synchronize before reading `C`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(&self, m: usize, n: usize, k: usize, alpha: f32, a: DevicePtr, b: DevicePtr, beta: f32, c: DevicePtr) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let f = 4usize;
        self.check_range(a, m.saturating_mul(k).saturating_mul(f))?;
        self.check_range(b, k.saturating_mul(n).saturating_mul(f))?;
        self.check_range(c, m.saturating_mul(n).saturating_mul(f))?;
        let kern = {
            let mut g = self.gemm.lock().unwrap();
            if g.is_none() {
                *g = Some(Arc::new(self.gpu.compile_kernel("sgemm_tiled", GEMM_TILED_GLSL, true)?));
            }
            g.clone().unwrap()
        };
        let (ab, ao, al) = self.resolve(a)?;
        let (bb, bo, bl) = self.resolve(b)?;
        let (cb, co, cl) = self.resolve(c)?;
        let mut push = Vec::with_capacity(20);
        for v in [m as u32, n as u32, k as u32] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        push.extend_from_slice(&alpha.to_le_bytes());
        push.extend_from_slice(&beta.to_le_bytes());
        let mut batch = self.gpu.batch_on(&self.queue)?;
        batch.dispatch(&kern, &[(&ab, ao, al), (&bb, bo, bl), (&cb, co, cl)], &push, [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1])?;
        self.pending.lock().unwrap().push(batch.commit());
        Ok(())
    }

    /// [`CudaRuntime::sgemm`] followed by [`CudaRuntime::synchronize`].
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_sync(&self, m: usize, n: usize, k: usize, alpha: f32, a: DevicePtr, b: DevicePtr, beta: f32, c: DevicePtr) -> Result<()> {
        self.sgemm(m, n, k, alpha, a, b, beta, c)?;
        self.synchronize()
    }

    /// No simdgroup-matrix kernel on the Vulkan backend (that is an Apple-Metal feature).
    pub fn has_simd_gemm(&self) -> bool {
        false
    }
}

const GEMM_TILED_GLSL: &str = r#"
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, set = 0, binding = 0) readonly buffer A_ { float A[]; };
layout(std430, set = 0, binding = 1) readonly buffer B_ { float B[]; };
layout(std430, set = 0, binding = 2) buffer C_ { float C[]; };
layout(push_constant) uniform P { uint M; uint N; uint K; float alpha; float beta; } p;
shared float As[16][16];
shared float Bs[16][16];
void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint row = gl_WorkGroupID.y * 16u + ty;
    uint col = gl_WorkGroupID.x * 16u + tx;
    float acc = 0.0;
    uint ntiles = (p.K + 15u) / 16u;
    for (uint t = 0u; t < ntiles; t++) {
        uint aCol = t * 16u + tx;
        uint bRow = t * 16u + ty;
        As[ty][tx] = (row < p.M && aCol < p.K) ? A[row * p.K + aCol] : 0.0;
        Bs[ty][tx] = (bRow < p.K && col < p.N) ? B[bRow * p.N + col] : 0.0;
        barrier();
        for (uint i = 0u; i < 16u; i++) { acc += As[ty][i] * Bs[i][tx]; }
        barrier();
    }
    if (row < p.M && col < p.N) {
        uint idx = row * p.N + col;
        float prev = p.beta == 0.0 ? 0.0 : p.beta * C[idx];
        C[idx] = p.alpha * acc + prev;
    }
}
"#;

enum Kind {
    /// Translated CUDA kernel: one pipeline per block shape.
    Cuda { k: translate::GlslKernel, cache: Mutex<HashMap<[u32; 3], Arc<Kernel>>> },
    /// A kernel with a fixed workgroup size.
    Fixed(Arc<Kernel>),
}

struct Entry {
    sig: KernelSig,
    kind: Kind,
}

/// A compiled module, analogous to `CUmodule`.
pub struct Module {
    rt: Arc<CudaRuntime>,
    entries: HashMap<String, Arc<Entry>>,
}

impl Module {
    /// `cuModuleGetFunction`.
    pub fn function(&self, name: &str) -> Result<Function> {
        let entry = self.entries.get(name).ok_or_else(|| anyhow!("no kernel named `{name}` in module"))?.clone();
        let max_threads = match &entry.kind {
            Kind::Fixed(k) => k.max_threads,
            Kind::Cuda { .. } => self.rt.gpu.limits().max_compute_work_group_invocations as usize,
        };
        Ok(Function { rt: self.rt.clone(), entry, max_threads })
    }

    pub fn kernel_names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

/// A launchable kernel, analogous to `CUfunction`.
pub struct Function {
    rt: Arc<CudaRuntime>,
    entry: Arc<Entry>,
    pub max_threads: usize,
}

impl Function {
    fn pipeline(&self, gpu: &Gpu, block: [u32; 3]) -> Result<Arc<Kernel>> {
        match &self.entry.kind {
            Kind::Fixed(k) => Ok(k.clone()),
            Kind::Cuda { k, cache } => {
                if let Some(p) = cache.lock().unwrap().get(&block) {
                    return Ok(p.clone());
                }
                let p = Arc::new(gpu.compile_kernel(&k.sig.name, &k.source(block), true)?);
                cache.lock().unwrap().insert(block, p.clone());
                Ok(p)
            }
        }
    }

    /// Launch, then synchronize.
    pub fn launch_sync(&self, grid: [u32; 3], block: [u32; 3], args: &[Arg]) -> Result<()> {
        self.rt.launch(self, grid, block, args)?;
        self.rt.synchronize()
    }

    pub fn signature(&self) -> &KernelSig {
        &self.entry.sig
    }
}
