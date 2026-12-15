//! Metal backend (macOS): see the crate docs.

use anyhow::{anyhow, bail, Result};
use fb_core::abi::{kernel, Job, Status, MAX_ARGS, MAX_PARAMS};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::RwLock;
use crate::{Done, Window};
use fb_core::shm::Arena;
use std::path::Path;

pub const BUILTIN_SRC: &str = include_str!("kernels.metal");
/// Source language for [`Gpu::register`] on this platform.
pub const KERNEL_LANG: &str = "msl";
pub const RENDER_SRC: &str = include_str!("render.metal");

type Dev = ProtocolObject<dyn MTLDevice>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type Pipe = ProtocolObject<dyn MTLComputePipelineState>;
type CmdBuf = ProtocolObject<dyn MTLCommandBuffer>;
type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;
type RenderPipe = ProtocolObject<dyn MTLRenderPipelineState>;
type Tex = ProtocolObject<dyn MTLTexture>;

pub struct Kernel {
    pub name: String,
    pipe: Retained<Pipe>,
    pub max_threads: usize,
    pub simd_width: usize,
}

pub struct Gpu {
    dev: Retained<Dev>,
    queue: Retained<Queue>,
    kernels: RwLock<HashMap<u32, Kernel>>,
    names: RwLock<BTreeMap<String, u32>>,
    next_id: std::sync::atomic::AtomicU32,
    /// Hardware render pipeline for the graphics plane (built once at startup).
    render: Option<Retained<RenderPipe>>,
    tex_align: usize,
}

// Metal device, queue and pipeline objects are documented thread-safe.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn new() -> Result<Gpu> {
        let dev = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = dev
            .newCommandQueueWithMaxCommandBufferCount(64)
            .ok_or_else(|| anyhow!("newCommandQueue failed"))?;
        let tex_align = dev
            .minimumLinearTextureAlignmentForPixelFormat(MTLPixelFormat::RGBA8Unorm)
            .max(256);
        let mut g = Gpu {
            dev,
            queue,
            kernels: RwLock::new(HashMap::new()),
            names: RwLock::new(BTreeMap::new()),
            next_id: std::sync::atomic::AtomicU32::new(kernel::FIRST_CUSTOM),
            render: None,
            tex_align,
        };
        for (id, entry) in [
            (kernel::VADD_F32, "fb_vadd_f32"),
            (kernel::GEMV_F32, "fb_gemv_f32"),
            (kernel::SHA256_BATCH, "fb_sha256_batch"),
            (kernel::NOOP, "fb_noop"),
            (kernel::SAXPY_F32, "fb_saxpy_f32"),
            (kernel::GRAVITY_RENDER, "fb_gravity_render"),
        ] {
            g.install(id, entry.trim_start_matches("fb_"), BUILTIN_SRC, entry)?;
        }
        // Hardware graphics pipeline. A pseudo-name so clients can look up its id like a
        // kernel; it is routed by the dispatcher, never encoded into a compute batch.
        g.render = Some(g.build_render_pipeline()?);
        g.names.write().unwrap().insert("draw_triangles".to_string(), kernel::DRAW_TRIANGLES);
        Ok(g)
    }

    /// Row stride (bytes) a framebuffer of `width` RGBA8 texels needs so it can back a
    /// texture. Both the daemon and the capsule compute it this way so no stride is
    /// communicated across the ABI.
    pub fn fb_stride_bytes(&self, width: usize) -> usize {
        fb_core::round_up(width * 4, self.tex_align)
    }

    fn build_render_pipeline(&self) -> Result<Retained<RenderPipe>> {
        let lib = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(RENDER_SRC), None)
            .map_err(|e| anyhow!("render MSL compile failed: {}", e.localizedDescription()))?;
        let vf = lib
            .newFunctionWithName(&NSString::from_str("g_vert"))
            .ok_or_else(|| anyhow!("vertex function g_vert not found"))?;
        let ff = lib
            .newFunctionWithName(&NSString::from_str("g_frag"))
            .ok_or_else(|| anyhow!("fragment function g_frag not found"))?;
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vf));
        desc.setFragmentFunction(Some(&ff));
        let att = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
        att.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // Straight-alpha blending so transparent sprites composite correctly.
        att.setBlendingEnabled(true);
        att.setRgbBlendOperation(MTLBlendOperation::Add);
        att.setAlphaBlendOperation(MTLBlendOperation::Add);
        att.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        let state = self
            .dev
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| anyhow!("render pipeline: {}", e.localizedDescription()))?;
        Ok(state)
    }

    /// Metal pipelines queued frames without a submission penalty (see the Vulkan backend).
    pub fn serialize_render(&self) -> bool {
        false
    }

    pub fn name(&self) -> String {
        self.dev.name().to_string()
    }
    pub fn unified_memory(&self) -> bool {
        self.dev.hasUnifiedMemory()
    }
    pub fn recommended_working_set(&self) -> u64 {
        self.dev.recommendedMaxWorkingSetSize()
    }
    pub fn allocated(&self) -> usize {
        self.dev.currentAllocatedSize()
    }
    pub fn kernel_names(&self) -> BTreeMap<String, u32> {
        self.names.read().unwrap().clone()
    }

    fn install(&self, id: u32, name: &str, src: &str, entry: &str) -> Result<()> {
        let lib = self
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), None)
            .map_err(|e| anyhow!("MSL compile failed: {}", e.localizedDescription()))?;
        let f = lib
            .newFunctionWithName(&NSString::from_str(entry))
            .ok_or_else(|| anyhow!("entry point {entry} not found"))?;
        let pipe = self
            .dev
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| anyhow!("pipeline: {}", e.localizedDescription()))?;
        let k = Kernel {
            name: name.to_string(),
            max_threads: pipe.maxTotalThreadsPerThreadgroup(),
            simd_width: pipe.threadExecutionWidth(),
            pipe,
        };
        self.kernels.write().unwrap().insert(id, k);
        self.names.write().unwrap().insert(name.to_string(), id);
        Ok(())
    }

    /// Compile and register a custom kernel; returns its id.
    pub fn register(&self, name: &str, src: &str, entry: &str) -> Result<u32> {
        if let Some(&id) = self.names.read().unwrap().get(name) {
            if id >= kernel::FIRST_CUSTOM {
                bail!("kernel name {name} already registered as {id}");
            }
            bail!("kernel name {name} shadows a built-in");
        }
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.install(id, name, src, entry)?;
        Ok(id)
    }

    /// Wrap page-aligned shared memory as a zero-copy MTLBuffer. The caller keeps the
    /// memory mapped for at least as long as the returned buffer lives.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be a live, page-aligned mapping.
    pub unsafe fn wrap(&self, ptr: *mut u8, len: usize) -> Result<GpuBuffer> {
        let page = fb_core::page_size();
        if !(ptr as usize).is_multiple_of(page) || !len.is_multiple_of(page) {
            bail!("wrap: pointer/length must be page aligned ({page})");
        }
        let buf = self
            .dev
            .newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr as *mut c_void).unwrap(),
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .ok_or_else(|| anyhow!("newBufferWithBytesNoCopy failed"))?;
        Ok(GpuBuffer { buf, len, base: ptr as usize })
    }

    /// Ordinary daemon-owned shared buffer (used by in-process benchmarks).
    pub fn alloc(&self, len: usize) -> Result<GpuBuffer> {
        let buf = self
            .dev
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("newBuffer failed"))?;
        let base = buf.contents().as_ptr() as usize;
        Ok(GpuBuffer { buf, len, base })
    }

    /// Create a capsule arena and the GPU buffer that maps it. On macOS the whole arena is
    /// one file-backed shared mapping wrapped zero-copy (`ctl_len` is irrelevant: the
    /// control pages are GPU-visible too, though jobs can never reference them).
    pub fn create_arena(&self, path: &Path, _ctl_len: usize, len: usize) -> Result<(Arena, GpuBuffer)> {
        let a = Arena::create(path, len)?;
        let b = unsafe { self.wrap(a.as_ptr(), a.len())? };
        Ok((a, b))
    }

    /// Which GPU API backs this device.
    pub fn backend(&self) -> String {
        "metal".to_string()
    }

    /// Whether `Done::gpu_ns` comes from GPU timestamps (always, on Metal).
    pub fn timestamps(&self) -> bool {
        true
    }

    /// A dedicated command queue. Each capsule gets its own so a long-running job in
    /// one capsule never sits in front of another capsule's work in a FIFO.
    pub fn new_queue(&self) -> Result<GpuQueue> {
        let q = self
            .dev
            .newCommandQueueWithMaxCommandBufferCount(64)
            .ok_or_else(|| anyhow!("newCommandQueue failed"))?;
        Ok(GpuQueue(q))
    }

    /// Make a texture that aliases `buf[off .. off + h*stride]` as an RGBA8 render target,
    /// where `stride == fb_stride_bytes(w)`. On Apple Silicon this is zero-copy: the
    /// hardware rasterizer writes straight into the shared arena pages.
    pub fn make_target(&self, buf: &GpuBuffer, off: usize, w: usize, h: usize) -> Result<RenderTarget> {
        let stride = self.fb_stride_bytes(w);
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                w,
                h,
                false,
            )
        };
        desc.setStorageMode(MTLStorageMode::Shared);
        desc.setUsage(MTLTextureUsage::RenderTarget);
        let tex = unsafe { buf.buf.newTextureWithDescriptor_offset_bytesPerRow(&desc, off, stride) }
            .ok_or_else(|| anyhow!("newTextureWithDescriptor failed"))?;
        Ok(RenderTarget { tex, off: off as u64, w: w as u32, h: h as u32 })
    }

    /// Hardware-rasterize `vcount` triangle vertices (pulled from `buf` at byte offset
    /// `vbuf_off`) into `target` with a clear + one draw call. This is the graphics plane:
    /// vertex + fragment shaders and the GPU's fixed-function rasterizer, not a compute job.
    pub fn render(
        &self,
        q: &GpuQueue,
        target: &RenderTarget,
        buf: &GpuBuffer,
        vbuf_off: usize,
        vcount: usize,
    ) -> Result<InFlight> {
        let state = self.render.as_ref().ok_or_else(|| anyhow!("no render pipeline"))?;
        let cb = q.0.commandBufferWithUnretainedReferences().ok_or_else(|| anyhow!("commandBuffer failed"))?;
        let rpd = MTLRenderPassDescriptor::new();
        let ca = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
        ca.setTexture(Some(&target.tex));
        ca.setLoadAction(MTLLoadAction::Clear);
        ca.setStoreAction(MTLStoreAction::Store);
        ca.setClearColor(MTLClearColor { red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0 });
        let enc = cb
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| anyhow!("renderCommandEncoder failed"))?;
        enc.setRenderPipelineState(state);
        let uni = [target.w as f32, target.h as f32];
        unsafe {
            enc.setVertexBuffer_offset_atIndex(Some(&buf.buf), vbuf_off, 0);
            enc.setVertexBytes_length_atIndex(
                NonNull::new(uni.as_ptr() as *mut c_void).unwrap(),
                std::mem::size_of_val(&uni),
                1,
            );
        }
        if vcount > 0 {
            unsafe { enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, vcount) };
        }
        enc.endEncoding();
        cb.commit();
        Ok(InFlight { cb: cb.clone() })
    }

    /// Batch on the device's default queue.
    pub fn batch(&self) -> Result<Batch<'_>> {
        self.batch_raw(&self.queue)
    }

    pub fn batch_on<'g>(&'g self, q: &GpuQueue) -> Result<Batch<'g>> {
        self.batch_raw(&q.0)
    }

    fn batch_raw<'g>(&'g self, queue: &Queue) -> Result<Batch<'g>> {
        // Unretained references: the daemon guarantees arenas outlive in-flight work,
        // and it saves retain/release traffic per dispatch.
        let cb = queue
            .commandBufferWithUnretainedReferences()
            .ok_or_else(|| anyhow!("commandBuffer failed"))?;
        let enc = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
            .ok_or_else(|| anyhow!("computeCommandEncoder failed"))?;
        Ok(Batch { gpu: self, cb, enc: Some(enc), jobs: 0 })
    }
}

pub struct GpuQueue(Retained<Queue>);
unsafe impl Send for GpuQueue {}
unsafe impl Sync for GpuQueue {}

/// A texture aliasing a framebuffer region of a capsule's arena (see [`Gpu::make_target`]).
pub struct RenderTarget {
    tex: Retained<Tex>,
    pub off: u64,
    pub w: u32,
    pub h: u32,
}
unsafe impl Send for RenderTarget {}
unsafe impl Sync for RenderTarget {}

pub struct GpuBuffer {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: usize,
    base: usize,
}
unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl GpuBuffer {
    pub fn as_ptr(&self) -> *mut u8 {
        self.base as *mut u8
    }
    pub fn gpu_address(&self) -> u64 {
        self.buf.gpuAddress()
    }
}

pub struct Batch<'g> {
    gpu: &'g Gpu,
    cb: Retained<CmdBuf>,
    enc: Option<Retained<Enc>>,
    jobs: usize,
}

impl<'g> Batch<'g> {
    pub fn len(&self) -> usize {
        self.jobs
    }
    pub fn is_empty(&self) -> bool {
        self.jobs == 0
    }

    /// Validate and encode one job. Validation failures do not poison the batch.
    pub fn encode(&mut self, buf: &GpuBuffer, win: Window, job: &Job) -> Result<(), Status> {
        let kernels = self.gpu.kernels.read().unwrap();
        let k = kernels.get(&job.kernel).ok_or(Status::BadKernel)?;
        let n = job.n_args as usize;
        if n > MAX_ARGS {
            return Err(Status::BadArgs);
        }
        for a in &job.args[..n] {
            let end = a.off.checked_add(a.len).ok_or(Status::OutOfBounds)?;
            if a.off < win.off || end > win.off + win.len || a.off % 16 != 0 {
                return Err(Status::OutOfBounds);
            }
        }
        let grid = job.grid.map(|v| v.max(1) as usize);
        let total: usize = grid.iter().product();
        if total == 0 || total > (1 << 30) {
            return Err(Status::BadArgs);
        }
        let tg = if job.tg[0] == 0 {
            [k.max_threads.min(256).min(grid[0].next_power_of_two().max(k.simd_width)), 1, 1]
        } else {
            let t = job.tg.map(|v| v.max(1) as usize);
            if t.iter().product::<usize>() > k.max_threads {
                return Err(Status::BadArgs);
            }
            t
        };
        let enc = self.enc.as_ref().unwrap();
        enc.setComputePipelineState(&k.pipe);
        unsafe {
            for (i, a) in job.args[..n].iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(&buf.buf), a.off as usize, i);
            }
            enc.setBytes_length_atIndex(
                NonNull::new(job.params.as_ptr() as *mut c_void).unwrap(),
                4 * MAX_PARAMS,
                n,
            );
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: grid[0], height: grid[1], depth: grid[2] },
            MTLSize { width: tg[0], height: tg[1], depth: tg[2] },
        );
        self.jobs += 1;
        Ok(())
    }

    /// End encoding and submit to the GPU.
    pub fn commit(mut self) -> InFlight {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        self.cb.commit();
        InFlight { cb: self.cb.clone() }
    }
}

impl Drop for Batch<'_> {
    /// A batch dropped without commit (e.g. every job was rejected) must still end its
    /// encoder, or Metal asserts and aborts the whole daemon.
    fn drop(&mut self) {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
    }
}

pub struct InFlight {
    cb: Retained<CmdBuf>,
}
unsafe impl Send for InFlight {}

impl InFlight {
    /// Busy-poll for completion (lowest latency; burns a core).
    pub fn spin(self) -> Done {
        loop {
            let s = self.cb.status();
            if s == MTLCommandBufferStatus::Completed || s == MTLCommandBufferStatus::Error {
                return self.done();
            }
            std::hint::spin_loop();
        }
    }
    /// Block in the driver until completion.
    pub fn wait(self) -> Done {
        self.cb.waitUntilCompleted();
        self.done()
    }
    pub fn is_done(&self) -> bool {
        matches!(self.cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }
    fn done(self) -> Done {
        let ok = self.cb.status() == MTLCommandBufferStatus::Completed;
        let gpu_ns = ((self.cb.GPUEndTime() - self.cb.GPUStartTime()).max(0.0) * 1e9) as u64;
        let error = self.cb.error().map(|e| e.localizedDescription().to_string());
        Done { ok, gpu_ns, error }
    }
}

