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
//! * Launches are **recorded** into a stream and submitted together, as one command buffer
//!   with a barrier between dispatches, on [`CudaRuntime::synchronize`] /
//!   [`CudaRuntime::flush`], when [`STREAM_MAX`] launches are queued, or before any host
//!   access to device memory (`cudaMemcpy` is stream-ordered in CUDA too). On the Apple
//!   GPU each submission costs tens of microseconds, so a ten-kernel inference step
//!   becomes one submission instead of ten. `FROST_CUDA_STREAM=0` submits every launch
//!   immediately, for overlapping CPU work with a long kernel.
//! * `sgemm` picks an engine per shape ([`GemmBackend::Auto`]): the NEON CPU kernel in
//!   [`crate::neon`] for decode-shaped and small products, the register-blocked GPU kernel
//!   for large ones.

use crate::gemm::GemmBackend;
use crate::nn::Activation;
use crate::{translate, Arg, DevicePtr, KernelSig};
use anyhow::{anyhow, bail, Context, Result};
use fb_gpu::{Gpu, GpuBuffer, GpuQueue, InFlight, Kernel};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const MAX_POOL: usize = 64;

/// Most launches recorded before the stream is submitted without waiting.
pub const STREAM_MAX: usize = 256;

/// Most raw submissions in flight at once in [`CudaRuntime::run_raw`].
pub(crate) const RAW_WINDOW: usize = 4;

/// One dispatch of a fixed-size kernel over explicit device pointers (binding `i` =
/// `binds[i]`, from that address to the end of its allocation). `groups` workgroups are
/// folded into a 2-D grid when they exceed the device's X limit; kernels must derive their
/// linear id as `x + y * gl_NumWorkGroups.x` and ignore the overshoot.
pub(crate) struct RawDispatch {
    pub kernel: Arc<Kernel>,
    pub binds: Vec<DevicePtr>,
    pub push: Vec<u8>,
    pub groups: u64,
}

/// One recorded launch.
struct Rec {
    k: Arc<Kernel>,
    binds: Vec<(Arc<GpuBuffer>, u64, u64)>,
    push: Vec<u8>,
    groups: [u32; 3],
}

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
    recorded: Mutex<Vec<Rec>>,
    stream: AtomicBool,
    /// Compiled register-blocked GEMMs, keyed by micro-tile (4 or 8).
    gemm: Mutex<HashMap<usize, Arc<Kernel>>>,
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
            recorded: Mutex::new(Vec::new()),
            stream: AtomicBool::new(std::env::var("FROST_CUDA_STREAM").map(|v| v != "0").unwrap_or(true)),
            gemm: Mutex::new(HashMap::new()),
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
        self.drain_if_busy()?;
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, src.len());
        Ok(())
    }

    /// `cudaMemcpy(DeviceToHost)`.
    ///
    /// # Safety
    /// `src .. src+dst.len()` must lie inside one live allocation.
    pub unsafe fn memcpy_dtoh(&self, dst: &mut [u8], src: DevicePtr) -> Result<()> {
        self.check_range(src, dst.len())?;
        self.drain_if_busy()?;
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
        self.record(Rec { k, binds, push, groups: grid.map(|v| v.max(1)) })
    }

    /// Queue one launch on the stream; submit the stream if it is full or streaming is off.
    fn record(&self, r: Rec) -> Result<()> {
        let full = {
            let mut q = self.recorded.lock().unwrap();
            q.push(r);
            q.len() >= STREAM_MAX || !self.stream.load(Ordering::Relaxed)
        };
        if full {
            self.flush()?;
        }
        Ok(())
    }

    /// Submit every recorded launch as one command buffer (without waiting).
    pub fn flush(&self) -> Result<()> {
        let recs: Vec<Rec> = std::mem::take(&mut *self.recorded.lock().unwrap());
        if recs.is_empty() {
            return Ok(());
        }
        let mut b = self.gpu.batch_on(&self.queue)?;
        for r in &recs {
            let refs: Vec<(&GpuBuffer, u64, u64)> = r.binds.iter().map(|(b, o, l)| (&**b, *o, *l)).collect();
            b.dispatch(&r.k, &refs, &r.push, r.groups)?;
        }
        self.pending.lock().unwrap().push(b.commit());
        Ok(())
    }

    /// Recorded or in-flight GPU work exists.
    fn busy(&self) -> bool {
        !self.recorded.lock().unwrap().is_empty() || !self.pending.lock().unwrap().is_empty()
    }

    /// Host access to device memory is ordered after every prior launch.
    fn drain_if_busy(&self) -> Result<()> {
        if self.busy() {
            self.synchronize()?;
        }
        Ok(())
    }

    /// Submit-immediately mode on (`false`) or recorded streams (`true`, default).
    pub fn set_streaming(&self, on: bool) -> Result<()> {
        self.stream.store(on, Ordering::Relaxed);
        if !on {
            self.flush()?;
        }
        Ok(())
    }

    /// Encode a sequence of dispatches of `func` over one state buffer, each with its own
    /// parameter block, into one submission (barriers between them), then wait. The
    /// parameter blocks are packed into a storage buffer and selected by index (binding 1).
    #[allow(dead_code)] // superseded by `run_raw` (quantum tile engine); kept for custom kernels
    pub(crate) fn dispatch_serial(&self, func: &Function, state: DevicePtr, ops: &[(Vec<u8>, usize)]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let Kind::Fixed(k) = &func.entry.kind else { bail!("dispatch_serial needs a fixed-size kernel") };
        self.flush()?; // keep stream order: earlier launches go first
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

    /// Submit `batches` in order, one command buffer per batch (barriers between its
    /// dispatches), keeping at most [`RAW_WINDOW`] submissions in flight, then wait for all
    /// of them and surface the first error. Engines that schedule their own kernels (the
    /// quantum tile engine) use this to keep every command buffer short: the Apple GPU under
    /// Asahi has no preemption for compute, so one multi-second submission can trip the
    /// firmware/kernel watchdog, while many short ones cannot.
    pub(crate) fn run_raw(&self, batches: &[Vec<RawDispatch>]) -> Result<()> {
        self.flush()?; // stream order: earlier launches first
        let lim = self.gpu.limits();
        let maxx = lim.max_compute_work_group_count[0].max(1) as u64;
        let maxy = lim.max_compute_work_group_count[1].max(1) as u64;
        let range = lim.max_storage_buffer_range as u64;
        let mut inflight: std::collections::VecDeque<InFlight> = std::collections::VecDeque::new();
        let mut err: Option<String> = None;
        let settle = |f: InFlight, err: &mut Option<String>| {
            let d = f.wait();
            if !d.ok && err.is_none() {
                *err = Some(d.error.unwrap_or_else(|| "unknown GPU error".into()));
            }
        };
        for batch in batches {
            if batch.is_empty() {
                continue;
            }
            let mut b = self.gpu.batch_on(&self.queue)?;
            for d in batch {
                let mut binds = Vec::with_capacity(d.binds.len());
                for &p in &d.binds {
                    let (buf, off, rem) = self.resolve(p)?;
                    binds.push((buf, off, rem.min(range)));
                }
                let gx = d.groups.clamp(1, maxx);
                let gy = d.groups.div_ceil(gx).max(1);
                if gy > maxy {
                    bail!("dispatch of {} workgroups exceeds the device grid limit", d.groups);
                }
                let refs: Vec<(&GpuBuffer, u64, u64)> = binds.iter().map(|(b, o, l)| (&**b, *o, *l)).collect();
                b.dispatch(&d.kernel, &refs, &d.push, [gx as u32, gy as u32, 1])?;
            }
            inflight.push_back(b.commit());
            while inflight.len() > RAW_WINDOW {
                settle(inflight.pop_front().unwrap(), &mut err);
            }
        }
        while let Some(f) = inflight.pop_front() {
            settle(f, &mut err);
        }
        match err {
            Some(e) => bail!("GPU batch failed: {e}"),
            None => Ok(()),
        }
    }

    /// `cudaDeviceSynchronize`: wait for every enqueued launch; surface the first error.
    pub fn synchronize(&self) -> Result<()> {
        self.flush()?;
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

    /// Select the GEMM backend: `Gpu` (register-blocked Vulkan kernel), `Cpu` (NEON across
    /// the cores this process may use), or `Auto` (per shape, see [`gemm_on_cpu`]).
    pub fn set_gemm_backend(&self, b: GemmBackend) {
        self.gemm_backend.store(b as u8, Ordering::Relaxed);
    }

    /// `C = alpha * A · B + beta * C`, row-major and packed. GPU launches are recorded on
    /// the stream (synchronize before reading `C`); the CPU path runs in stream order
    /// (drains the stream first) and is complete on return.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(&self, m: usize, n: usize, k: usize, alpha: f32, a: DevicePtr, b: DevicePtr, beta: f32, c: DevicePtr) -> Result<()> {
        self.sgemm_ex(m, n, k, alpha, a, b, beta, c, None, Activation::None)
    }

    /// [`CudaRuntime::sgemm`] with a fused epilogue:
    /// `C = act(alpha * A · B + beta * C + bias)`, `bias` a length-`n` row vector added to
    /// every row. On the GPU the epilogue runs in the GEMM's store (no extra pass over C).
    /// The building block of [`crate::nn::Nn::linear`].
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_ex(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: DevicePtr,
        b: DevicePtr,
        beta: f32,
        c: DevicePtr,
        bias: Option<DevicePtr>,
        act: Activation,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let f = 4usize;
        self.check_range(a, m.saturating_mul(k).saturating_mul(f))?;
        self.check_range(b, k.saturating_mul(n).saturating_mul(f))?;
        self.check_range(c, m.saturating_mul(n).saturating_mul(f))?;
        if let Some(bp) = bias {
            self.check_range(bp, n * f)?;
        }
        let epi = bias.is_some() || act != Activation::None;
        let backend = match self.gemm_backend.load(Ordering::Relaxed) {
            1 => GemmBackend::Gpu,
            2 => GemmBackend::Cpu,
            _ => GemmBackend::Auto,
        };
        let cpu = crate::neon::AVAILABLE
            && match backend {
                GemmBackend::Cpu => true,
                GemmBackend::Gpu => false,
                GemmBackend::Auto => gemm_on_cpu(m, n, k),
            };
        if cpu {
            self.drain_if_busy()?;
            // Device pointers are the host mapping of CPU-cached unified memory.
            unsafe { crate::neon::sgemm(m, n, k, alpha, a as *const f32, b as *const f32, beta, c as *mut f32) };
            if epi {
                let cs = unsafe { std::slice::from_raw_parts_mut(c as *mut f32, m * n) };
                let bs = bias.map(|bp| unsafe { std::slice::from_raw_parts(bp as *const f32, n) });
                crate::nn::cpu::bias_act(cs, n, bs, act);
            }
            return Ok(());
        }
        // 128x128 tiles (TM 8) need enough rows and columns to fill the GPU; skinny or
        // small products use 64x64 tiles (TM 4). FROST_GEMM_TM forces one.
        let tm = std::env::var("FROST_GEMM_TM")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|t| [4usize, 8].contains(t))
            .unwrap_or(if m >= 256 && n >= 256 { 8 } else { 4 });
        let tile = 16 * tm;
        let kern = {
            let mut g = self.gemm.lock().unwrap();
            let key = tm | (epi as usize) << 8;
            match g.get(&key) {
                Some(k) => k.clone(),
                None => {
                    let name = if epi { "sgemm_rb_epi" } else { "sgemm_rb" };
                    let k = Arc::new(self.gpu.compile_kernel(name, &gemm_rb_glsl(tm, epi), true)?);
                    g.insert(key, k.clone());
                    k
                }
            }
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
        let mut binds = vec![(ab, ao, al), (bb, bo, bl), (cb.clone(), co, cl)];
        if epi {
            push.extend_from_slice(&(act as u32).to_le_bytes());
            push.extend_from_slice(&(bias.is_some() as u32).to_le_bytes());
            // Without a bias the binding is never read; C stands in for it.
            binds.push(match bias {
                Some(bp) => self.resolve(bp)?,
                None => (cb, co, cl),
            });
        }
        self.record(Rec { k: kern, binds, push, groups: [n.div_ceil(tile) as u32, m.div_ceil(tile) as u32, 1] })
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

/// `Auto` policy, measured on an M4 under Gravity (see ARCHITECTURE.md, "GEMM engines").
/// Decode-shaped products (M ≤ 8) are bandwidth-bound and avoid the GPU round trip on
/// the CPU. Up to ~3·10⁸ FLOP (≈512³) NEON on the four P-cores finishes first. Above
/// that the GPU kernel is faster than the P-cores (270 ms vs 379 ms at 4096³) and leaves
/// the CPU to the latency-critical threads.
/// `FROST_GEMM_CPU_MAX_FLOP` moves the crossover.
pub fn gemm_on_cpu(m: usize, n: usize, k: usize) -> bool {
    static MAX: OnceLock<f64> = OnceLock::new();
    let max = *MAX.get_or_init(|| std::env::var("FROST_GEMM_CPU_MAX_FLOP").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0e8));
    m <= 8 || 2.0 * (m as f64) * (n as f64) * (k as f64) <= max
}

/// Register-blocked SGEMM, generated for a `TM×TM` per-thread micro-tile: a 256-thread
/// (16×16) workgroup owns a `16·TM`-square C tile; thread (tx, ty) computes rows
/// `ty + 16·i` and columns `tx + 16·j` (strided, so shared-memory reads are
/// conflict-free and global stores coalesce). K steps by `BK` through 1-D shared arrays.
/// Accumulators are named scalars, never a dynamically indexed local array (that goes
/// through scratch memory, which read back zeros on Gravity). TM = 8 (128×128 tiles,
/// 64 accumulators) is the default; TM = 4 suits small or skinny shapes.
fn gemm_rb_glsl(tm: usize, epi: bool) -> String {
    let tile = 16 * tm;
    let bk = if tm >= 8 { 8 } else { 16 };
    let loads = tile * bk / 256;
    let mut s = String::new();
    s += "#version 450\nlayout(local_size_x = 256) in;\n";
    s += "layout(std430, set = 0, binding = 0) readonly buffer A_ { float A[]; };\n";
    s += "layout(std430, set = 0, binding = 1) readonly buffer B_ { float B[]; };\n";
    s += "layout(std430, set = 0, binding = 2) buffer C_ { float C[]; };\n";
    if epi {
        s += "layout(std430, set = 0, binding = 3) readonly buffer Bias_ { float bias[]; };\n";
        s += "layout(push_constant) uniform P { uint M; uint N; uint K; float alpha; float beta; uint act; uint has_bias; } p;\n";
        s += crate::nn::ACT_GLSL;
    } else {
        s += "layout(push_constant) uniform P { uint M; uint N; uint K; float alpha; float beta; } p;\n";
    }
    // 1-D shared arrays: naga reads `float X[a][b]` with swapped extents (see translate.rs).
    s += &format!("shared float As[{bk} * {tile}];\nshared float Bs[{bk} * {tile}];\n");
    if epi {
        s += "void st(uint r, uint c, float v) {\n    if (r < p.M && c < p.N) {\n        uint idx = r * p.N + c;\n        float prev = p.beta == 0.0 ? 0.0 : p.beta * C[idx];\n        float o = p.alpha * v + prev;\n        if (p.has_bias != 0u) { o += bias[c]; }\n        C[idx] = act_fn(o, p.act);\n    }\n}\n";
    } else {
        s += "void st(uint r, uint c, float v) {\n    if (r < p.M && c < p.N) {\n        uint idx = r * p.N + c;\n        float prev = p.beta == 0.0 ? 0.0 : p.beta * C[idx];\n        C[idx] = p.alpha * v + prev;\n    }\n}\n";
    }
    s += "void main() {\n    uint tid = gl_LocalInvocationID.x;\n    uint tx = tid & 15u;\n    uint ty = tid >> 4u;\n";
    s += &format!("    uint row0 = gl_WorkGroupID.y * {tile}u;\n    uint col0 = gl_WorkGroupID.x * {tile}u;\n");
    for i in 0..tm {
        let v: Vec<String> = (0..tm).map(|j| format!("c{i}_{j} = 0.0")).collect();
        s += &format!("    float {};\n", v.join(", "));
    }
    s += &format!("    for (uint k0 = 0u; k0 < p.K; k0 += {bk}u) {{\n");
    s += &format!("        for (uint l = 0u; l < {loads}u; l++) {{\n            uint idx = tid + l * 256u;\n");
    // A tile: tile rows x bk, stored k-major (As[kk * tile + r]); reads along K are contiguous.
    s += &format!("            uint ar = idx / {bk}u;\n            uint ak = idx % {bk}u;\n");
    s += &format!("            As[ak * {tile}u + ar] = (row0 + ar < p.M && k0 + ak < p.K) ? A[(row0 + ar) * p.K + k0 + ak] : 0.0;\n");
    s += &format!("            uint bkr = idx / {tile}u;\n            uint bc = idx % {tile}u;\n");
    s += &format!("            Bs[bkr * {tile}u + bc] = (k0 + bkr < p.K && col0 + bc < p.N) ? B[(k0 + bkr) * p.N + col0 + bc] : 0.0;\n");
    s += "        }\n        barrier();\n";
    s += &format!("        for (uint kk = 0u; kk < {bk}u; kk++) {{\n");
    for i in 0..tm {
        s += &format!("            float a{i} = As[kk * {tile}u + ty + {}u];\n", 16 * i);
    }
    for j in 0..tm {
        s += &format!("            float b{j} = Bs[kk * {tile}u + tx + {}u];\n", 16 * j);
    }
    for i in 0..tm {
        let v: Vec<String> = (0..tm).map(|j| format!("c{i}_{j} += a{i} * b{j};")).collect();
        s += &format!("            {}\n", v.join(" "));
    }
    s += "        }\n        barrier();\n    }\n";
    for i in 0..tm {
        for j in 0..tm {
            s += &format!("    st(row0 + ty + {}u, col0 + tx + {}u, c{i}_{j});\n", 16 * i, 16 * j);
        }
    }
    s += "}\n";
    s
}


/// The previous 16×16 tiled kernel, kept as a reference for the GEMM tests.
#[allow(dead_code)]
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

    /// The compiled pipeline of a fixed-workgroup kernel (from [`CudaRuntime::load_glsl`]).
    pub(crate) fn fixed_kernel(&self) -> Result<Arc<Kernel>> {
        match &self.entry.kind {
            Kind::Fixed(k) => Ok(k.clone()),
            Kind::Cuda { .. } => bail!("`{}` is not a fixed-size kernel", self.entry.sig.name),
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
