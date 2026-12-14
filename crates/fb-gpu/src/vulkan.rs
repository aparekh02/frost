//! Vulkan backend (Linux): see the crate docs.
//!
//! Design notes:
//!
//! * One `VkDevice` and one hardware queue (Asahi exposes a single queue). Submissions
//!   from all lanes are serialized with a mutex; recording is lock-free because every
//!   in-flight slot owns its own transient command pool.
//! * One pipeline layout for every compute kernel: a push-descriptor set of six storage
//!   buffers (`set = 0, binding = 0..5`, one per `Job.args`) and 32 bytes of push constants
//!   (`Job.params`). A dispatch is therefore: bind pipeline, push 6 descriptors, push 32 B,
//!   dispatch — no descriptor pools, nothing to free.
//! * Robustness: `robustBufferAccess` is enabled and naga compiles every kernel with
//!   `ReadZeroSkipWrite` bounds checks, so a kernel can never reach outside the bound
//!   range — which the daemon has already validated against the capsule's data window.
//! * Arenas: the control pages (header + rings, futexes) are a memfd; the data region is
//!   GPU memory exported as a dma-buf (or, on drivers with `VK_EXT_external_memory_host`,
//!   a memfd imported into Vulkan). Both are mapped contiguously so the arena ABI is the
//!   same as on macOS, and the capsule maps the same two fds.
//! * Safety valves for experimental drivers: `FROST_VK_DEVICE` selects a device (name
//!   substring or index; `cpu`/`llvmpipe` for the software rasterizer),
//!   `FROST_VK_TIMESTAMPS=0|1` turns GPU timestamp queries off/on (off by default on
//!   non-CPU drivers), and every wait is bounded by `FROST_VK_TIMEOUT_MS` (default 60 s).

use crate::{Done, Window};
use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use fb_core::abi::{kernel, Job, Status, MAX_ARGS, MAX_PARAMS};
use fb_core::shm::Arena;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Source language for [`Gpu::register`] on this platform (GLSL 450 compute shader).
pub const KERNEL_LANG: &str = "glsl";

pub const NOOP_SRC: &str = include_str!("glsl/noop.comp");
pub const VADD_SRC: &str = include_str!("glsl/vadd.comp");
pub const SAXPY_SRC: &str = include_str!("glsl/saxpy.comp");
pub const GEMV_SRC: &str = include_str!("glsl/gemv.comp");
pub const SHA256_SRC: &str = include_str!("glsl/sha256.comp");
pub const GRAVITY_SRC: &str = include_str!("glsl/gravity.comp");
pub const RENDER_VERT_SRC: &str = include_str!("glsl/render.vert");
pub const RENDER_FRAG_SRC: &str = include_str!("glsl/render.frag");

/// Storage-buffer bindings in the shared compute layout (one per `Job.args`).
pub const BINDINGS: u32 = MAX_ARGS as u32;
/// Push-constant bytes in the shared compute layout (`Job.params`).
pub const PUSH_BYTES: u32 = (4 * MAX_PARAMS) as u32;

fn env_flag(k: &str) -> Option<bool> {
    std::env::var(k).ok().map(|v| !matches!(v.as_str(), "0" | "false" | "no" | "off" | ""))
}

fn timeout() -> Duration {
    let ms = std::env::var("FROST_VK_TIMEOUT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000u64);
    Duration::from_millis(ms)
}

// ---- GLSL → SPIR-V ----------------------------------------------------------------------------

/// Compile GLSL 450 to SPIR-V with naga, with bounds-checked buffer/array access.
pub fn compile_glsl(src: &str, stage: naga::ShaderStage) -> Result<(naga::Module, Vec<u32>)> {
    let mut fe = naga::front::glsl::Frontend::default();
    let module = fe
        .parse(&naga::front::glsl::Options::from(stage), src)
        .map_err(|e| anyhow!("GLSL compile failed:\n{}", e.emit_to_string(src)))?;
    let mut module = module;
    fix_workgroup_barriers(&mut module);
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| anyhow!("shader validation failed:\n{}", e.emit_to_string(src)))?;
    let policy = naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite;
    let opts = naga::back::spv::Options {
        lang_version: (1, 3),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: policy,
            buffer: policy,
            image_load: policy,
            binding_array: policy,
        },
        ..Default::default()
    };
    let pipe = naga::back::spv::PipelineOptions { shader_stage: stage, entry_point: "main".into() };
    let spv = naga::back::spv::write_vec(&module, &info, &opts, Some(&pipe)).map_err(|e| anyhow!("SPIR-V emit failed: {e}"))?;
    Ok((module, spv))
}

/// naga's GLSL frontend lowers `barrier()` to `ControlBarrier(Barrier::all())`. `all()`
/// includes `SUB_GROUP`, and the SPIR-V backend then picks **Subgroup** as the barrier's
/// execution scope. The result synchronizes only one 32-wide SIMD group, so any workgroup
/// larger than a subgroup races on shared memory. (That looked like a Gravity driver bug:
/// block 32 always passed and every block ≥64 failed.) GLSL's `barrier()` is a
/// workgroup execution barrier, so drop `SUB_GROUP` from every barrier before emitting
/// SPIR-V. With it gone the writer emits
/// `OpControlBarrier(Workgroup, Device|Workgroup, AcquireRelease|WorkgroupMemory|UniformMemory)`.
pub fn fix_workgroup_barriers(m: &mut naga::Module) {
    fn walk(b: &mut naga::Block) {
        for s in b.iter_mut() {
            match s {
                naga::Statement::ControlBarrier(f) | naga::Statement::MemoryBarrier(f) => {
                    if f.contains(naga::Barrier::WORK_GROUP) {
                        f.remove(naga::Barrier::SUB_GROUP);
                    }
                }
                naga::Statement::Block(inner) => walk(inner),
                naga::Statement::If { accept, reject, .. } => {
                    walk(accept);
                    walk(reject);
                }
                naga::Statement::Switch { cases, .. } => cases.iter_mut().for_each(|c| walk(&mut c.body)),
                naga::Statement::Loop { body, continuing, .. } => {
                    walk(body);
                    walk(continuing);
                }
                _ => {}
            }
        }
    }
    for (_, f) in m.functions.iter_mut() {
        walk(&mut f.body);
    }
    for ep in m.entry_points.iter_mut() {
        walk(&mut ep.function.body);
    }
}

/// Resource checks for a custom (capsule-supplied) compute kernel: only storage buffers in
/// the shared layout, at most [`PUSH_BYTES`] of push constants, device workgroup limits.
fn validate_custom(m: &naga::Module, limits: &vk::PhysicalDeviceLimits) -> Result<[u32; 3]> {
    if m.entry_points.len() != 1 || m.entry_points[0].stage != naga::ShaderStage::Compute {
        bail!("custom kernel must define exactly one compute entry point (main)");
    }
    let ws = m.entry_points[0].workgroup_size;
    let inv: u64 = ws.iter().map(|&v| v.max(1) as u64).product();
    if inv > limits.max_compute_work_group_invocations as u64
        || (0..3).any(|i| ws[i] > limits.max_compute_work_group_size[i])
    {
        bail!("workgroup size {ws:?} exceeds device limits");
    }
    let mut shared = 0u64;
    for (_, g) in m.global_variables.iter() {
        match g.space {
            naga::AddressSpace::Storage { .. } => match &g.binding {
                Some(b) if b.group == 0 && b.binding < BINDINGS => {}
                _ => bail!("storage buffers must use set = 0, binding = 0..{}", BINDINGS - 1),
            },
            naga::AddressSpace::Immediate => {
                let sz = m.types[g.ty].inner.size(m.to_ctx());
                if sz > PUSH_BYTES {
                    bail!("push constant block is {sz} bytes; at most {PUSH_BYTES} (Job.params)");
                }
            }
            naga::AddressSpace::WorkGroup => shared += m.types[g.ty].inner.size(m.to_ctx()) as u64,
            naga::AddressSpace::Private | naga::AddressSpace::Function => {}
            other => bail!("unsupported resource in custom kernel ({other:?}): only storage buffers and push constants"),
        }
    }
    if shared > limits.max_compute_shared_memory_size as u64 {
        bail!("shared memory {shared} B exceeds device limit {}", limits.max_compute_shared_memory_size);
    }
    Ok(ws.map(|v| v.max(1)))
}

// ---- device context ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArenaMode {
    DmaBuf,
    HostPtr,
    None,
}

struct Ctx {
    _entry: ash::Entry,
    inst: ash::Instance,
    #[allow(dead_code)]
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    pushd: ash::khr::push_descriptor::Device,
    extfd: Option<ash::khr::external_memory_fd::Device>,
    hostm: Option<ash::ext::external_memory_host::Device>,
    queue: Mutex<vk::Queue>,
    qfam: u32,
    mem: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    host_align: u64,
    dsl: vk::DescriptorSetLayout,
    cpl: vk::PipelineLayout,
    rdsl: vk::DescriptorSetLayout,
    rpl: vk::PipelineLayout,
    timestamps: bool,
    ts_mask: u64,
    allocated: AtomicUsize,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_pipeline_layout(self.cpl, None);
            self.dev.destroy_pipeline_layout(self.rpl, None);
            self.dev.destroy_descriptor_set_layout(self.dsl, None);
            self.dev.destroy_descriptor_set_layout(self.rdsl, None);
            self.dev.destroy_device(None);
            self.inst.destroy_instance(None);
        }
    }
}

impl Ctx {
    fn find_mem(&self, bits: u32, want: vk::MemoryPropertyFlags, prefer: vk::MemoryPropertyFlags) -> Option<u32> {
        let ok = |i: u32| bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want);
        let n = self.mem.memory_type_count;
        (0..n)
            .find(|&i| ok(i) && self.mem.memory_types[i as usize].property_flags.contains(prefer))
            .or_else(|| (0..n).find(|&i| ok(i)))
    }
}

/// A compiled compute pipeline.
pub struct Kernel {
    ctx: Arc<Ctx>,
    pub name: String,
    pipe: vk::Pipeline,
    /// Baked workgroup size (`local_size_*`).
    pub local: [u32; 3],
    pub max_threads: usize,
    pub simd_width: usize,
    /// 1-D kernel that derives its linear id from x + y·(gridX), so oversized 1-D grids
    /// may be folded into 2-D.
    foldable: bool,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { self.ctx.dev.destroy_pipeline(self.pipe, None) };
    }
}

struct RenderPipe {
    ctx: Arc<Ctx>,
    pipe: vk::Pipeline,
    /// +1, or -1 when this driver rasterizes Vulkan clip space upside down (measured once
    /// at device creation by [`Gpu::calibrate_render`]).
    ysign: f32,
}
impl Drop for RenderPipe {
    fn drop(&mut self) {
        unsafe { self.ctx.dev.destroy_pipeline(self.pipe, None) };
    }
}

pub struct Gpu {
    kernels: RwLock<HashMap<u32, Arc<Kernel>>>,
    names: RwLock<BTreeMap<String, u32>>,
    next_id: AtomicU32,
    render: Option<RenderPipe>,
    default_q: GpuQueue,
    name: String,
    driver: String,
    dev_type: vk::PhysicalDeviceType,
    arena_mode: ArenaMode,
    ctx: Arc<Ctx>,
}

fn device_name(inst: &ash::Instance, pd: vk::PhysicalDevice) -> (String, vk::PhysicalDeviceType, u32) {
    let p = unsafe { inst.get_physical_device_properties(pd) };
    let n = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }.to_string_lossy().to_string();
    (n, p.device_type, p.api_version)
}

fn has_ext(avail: &[vk::ExtensionProperties], name: &CStr) -> bool {
    avail.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name)
}

/// Candidate physical devices in preference order (hardware first, CPU last), filtered by
/// `FROST_VK_DEVICE` when set.
fn candidates(inst: &ash::Instance) -> Result<Vec<vk::PhysicalDevice>> {
    let pds = unsafe { inst.enumerate_physical_devices() }.context("enumerate Vulkan devices")?;
    if pds.is_empty() {
        bail!("no Vulkan devices");
    }
    let mut v: Vec<(usize, vk::PhysicalDevice)> = pds.iter().copied().enumerate().collect();
    if let Ok(want) = std::env::var("FROST_VK_DEVICE") {
        let w = want.to_lowercase();
        v.retain(|&(i, pd)| {
            let (n, t, _) = device_name(inst, pd);
            w == i.to_string() || n.to_lowercase().contains(&w) || (w == "cpu" && t == vk::PhysicalDeviceType::CPU)
        });
        if v.is_empty() {
            let all: Vec<String> = pds.iter().map(|&p| device_name(inst, p).0).collect();
            bail!("FROST_VK_DEVICE={want} matches no device (have: {})", all.join(", "));
        }
    }
    let rank = |t: vk::PhysicalDeviceType| match t {
        vk::PhysicalDeviceType::INTEGRATED_GPU => 0,
        vk::PhysicalDeviceType::DISCRETE_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 3,
    };
    v.sort_by_key(|&(i, pd)| (rank(device_name(inst, pd).1), i));
    Ok(v.into_iter().map(|(_, pd)| pd).collect())
}

unsafe fn make_ctx(entry: ash::Entry, inst: ash::Instance, pd: vk::PhysicalDevice) -> Result<(Ctx, String, vk::PhysicalDeviceType, u32)> {
    let (name, dev_type, api) = device_name(&inst, pd);
    let props = inst.get_physical_device_properties(pd);
    let fams = inst.get_physical_device_queue_family_properties(pd);
    let qfam = fams
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
        .or_else(|| fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .ok_or_else(|| anyhow!("{name}: no compute queue"))? as u32;
    let avail = inst.enumerate_device_extension_properties(pd)?;
    if !has_ext(&avail, ash::khr::push_descriptor::NAME) {
        bail!("{name}: VK_KHR_push_descriptor is required");
    }
    let mut exts = vec![ash::khr::push_descriptor::NAME.as_ptr()];
    let fd_ok = has_ext(&avail, ash::khr::external_memory_fd::NAME);
    let dmabuf_ok = fd_ok && has_ext(&avail, ash::ext::external_memory_dma_buf::NAME);
    let host_ok = has_ext(&avail, ash::ext::external_memory_host::NAME);
    if fd_ok {
        exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
    }
    if dmabuf_ok {
        exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
    }
    if host_ok {
        exts.push(ash::ext::external_memory_host::NAME.as_ptr());
    }
    // Features: robust buffer access (defense in depth) and dynamic rendering (graphics plane).
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    if api >= vk::API_VERSION_1_3 {
        f2 = f2.push_next(&mut f13);
    }
    inst.get_physical_device_features2(pd, &mut f2);
    let robust = f2.features.robust_buffer_access == vk::TRUE;
    let dynrender = api >= vk::API_VERSION_1_3 && f13.dynamic_rendering == vk::TRUE;
    let feats = vk::PhysicalDeviceFeatures::default().robust_buffer_access(robust);
    let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(dynrender);
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
    let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts).enabled_features(&feats);
    if api >= vk::API_VERSION_1_3 {
        dci = dci.push_next(&mut en13);
    }
    let dev = inst.create_device(pd, &dci, None).with_context(|| format!("{name}: vkCreateDevice"))?;
    let queue = dev.get_device_queue(qfam, 0);
    let pushd = ash::khr::push_descriptor::Device::new(&inst, &dev);
    let extfd = fd_ok.then(|| ash::khr::external_memory_fd::Device::new(&inst, &dev));
    let hostm = host_ok.then(|| ash::ext::external_memory_host::Device::new(&inst, &dev));
    let mut host_align = 4096u64;
    if host_ok {
        let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
        inst.get_physical_device_properties2(pd, &mut p2);
        host_align = hp.min_imported_host_pointer_alignment;
    }
    let mem = inst.get_physical_device_memory_properties(pd);
    // Compute layout: 6 push-descriptor storage buffers + 32 B push constants.
    let binds: Vec<_> = (0..BINDINGS)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let dsl = dev.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binds),
        None,
    )?;
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(PUSH_BYTES)];
    let cpl = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&pcr), None)?;
    // Render layout: vertex SSBO + viewport push constant.
    let rb = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];
    let rdsl = dev.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&rb),
        None,
    )?;
    let rpcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::VERTEX).size(16)];
    let rpl = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[rdsl]).push_constant_ranges(&rpcr), None)?;
    let ts_bits = fams[qfam as usize].timestamp_valid_bits;
    let cpu = dev_type == vk::PhysicalDeviceType::CPU;
    // Timestamp queries are off by default on hardware drivers: an experimental driver
    // (Asahi on M4) hung on its first timestamped submission during bring-up.
    let timestamps = ts_bits > 0 && props.limits.timestamp_compute_and_graphics == vk::TRUE && env_flag("FROST_VK_TIMESTAMPS").unwrap_or(cpu);
    let ts_mask = if ts_bits >= 64 { u64::MAX } else { (1u64 << ts_bits) - 1 };
    let mode = match std::env::var("FROST_VK_ARENA").as_deref() {
        Ok("host") if host_ok => ArenaMode::HostPtr,
        Ok("dmabuf") if dmabuf_ok => ArenaMode::DmaBuf,
        _ if dmabuf_ok => ArenaMode::DmaBuf,
        _ if host_ok => ArenaMode::HostPtr,
        _ => ArenaMode::None,
    };
    let _ = dynrender;
    let ctx = Ctx {
        _entry: entry,
        inst,
        pd,
        dev,
        pushd,
        extfd,
        hostm,
        queue: Mutex::new(queue),
        qfam,
        mem,
        limits: props.limits,
        host_align,
        dsl,
        cpl,
        rdsl,
        rpl,
        timestamps,
        ts_mask,
        allocated: AtomicUsize::new(0),
    };
    let mode_bits = match mode {
        ArenaMode::DmaBuf => 1,
        ArenaMode::HostPtr => 2,
        ArenaMode::None => 0,
    } | if dynrender { 4 } else { 0 };
    Ok((ctx, name, dev_type, mode_bits))
}

static WARNED: std::sync::Once = std::sync::Once::new();

impl Gpu {
    pub fn new() -> Result<Gpu> {
        let entry = unsafe { ash::Entry::load() }.context("load the Vulkan loader (libvulkan.so.1)")?;
        let app = vk::ApplicationInfo::default().application_name(c"frost").api_version(vk::API_VERSION_1_3);
        let mk_inst = || unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) };
        let inst = mk_inst().context("vkCreateInstance")?;
        let cands = candidates(&inst);
        let names: Vec<String> = cands.as_ref().map(|c| c.iter().map(|&pd| device_name(&inst, pd).0).collect()).unwrap_or_default();
        unsafe { inst.destroy_instance(None) };
        let _ = cands?;
        let mut errs = Vec::new();
        for want in names {
            // Each attempt gets a fresh instance so a failed device leaves nothing behind.
            let inst_i = mk_inst().context("vkCreateInstance")?;
            let Some(pd) = unsafe { inst_i.enumerate_physical_devices() }.unwrap_or_default().into_iter().find(|&p| device_name(&inst_i, p).0 == want) else {
                unsafe { inst_i.destroy_instance(None) };
                continue;
            };
            match unsafe { make_ctx(entry.clone(), inst_i.clone(), pd) } {
                Ok((ctx, name, dev_type, bits)) => {
                    let driver = unsafe {
                        let mut dp = vk::PhysicalDeviceDriverProperties::default();
                        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dp);
                        ctx.inst.get_physical_device_properties2(pd, &mut p2);
                        format!(
                            "{} {}",
                            CStr::from_ptr(dp.driver_name.as_ptr()).to_string_lossy(),
                            CStr::from_ptr(dp.driver_info.as_ptr()).to_string_lossy()
                        )
                    };
                    if !errs.is_empty() {
                        eprintln!("fb-gpu: falling back to {name}: {}", errs.join("; "));
                    }
                    if dev_type == vk::PhysicalDeviceType::CPU {
                        WARNED.call_once(|| eprintln!("fb-gpu: warning: using a software Vulkan device ({name}); no GPU acceleration"));
                    }
                    return Gpu::finish(ctx, name, driver, dev_type, bits);
                }
                Err(e) => {
                    errs.push(format!("{e:#}"));
                    unsafe { inst_i.destroy_instance(None) };
                }
            }
        }
        bail!("no usable Vulkan device: {}", errs.join("; "))
    }

    fn finish(ctx: Ctx, name: String, driver: String, dev_type: vk::PhysicalDeviceType, bits: u32) -> Result<Gpu> {
        let ctx = Arc::new(ctx);
        let arena_mode = match bits & 3 {
            1 => ArenaMode::DmaBuf,
            2 => ArenaMode::HostPtr,
            _ => ArenaMode::None,
        };
        let mut g = Gpu {
            kernels: RwLock::new(HashMap::new()),
            names: RwLock::new(BTreeMap::new()),
            next_id: AtomicU32::new(kernel::FIRST_CUSTOM),
            render: None,
            default_q: GpuQueue { ctx: ctx.clone(), free: Arc::new(Mutex::new(Vec::new())), retiring: Arc::new(Mutex::new(Vec::new())) },
            name,
            driver,
            dev_type,
            arena_mode,
            ctx,
        };
        for (id, name, src) in [
            (kernel::VADD_F32, "vadd_f32", VADD_SRC),
            (kernel::GEMV_F32, "gemv_f32", GEMV_SRC),
            (kernel::SHA256_BATCH, "sha256_batch", SHA256_SRC),
            (kernel::NOOP, "noop", NOOP_SRC),
            (kernel::SAXPY_F32, "saxpy_f32", SAXPY_SRC),
            (kernel::GRAVITY_RENDER, "gravity_render", GRAVITY_SRC),
        ] {
            let mut k = g.compile_kernel(name, src, true).with_context(|| format!("built-in kernel {name}"))?;
            k.foldable = id != kernel::GRAVITY_RENDER;
            g.kernels.write().unwrap().insert(id, Arc::new(k));
            g.names.write().unwrap().insert(name.to_string(), id);
        }
        if bits & 4 != 0 {
            g.render = Some(g.build_render_pipeline().context("render pipeline")?);
            match g.calibrate_render() {
                Ok(ysign) => g.render.as_mut().unwrap().ysign = ysign,
                Err(e) => eprintln!("fb-gpu: render orientation probe failed ({e:#}); assuming Vulkan convention"),
            }
            g.names.write().unwrap().insert("draw_triangles".to_string(), kernel::DRAW_TRIANGLES);
        }
        Ok(g)
    }

    /// Draw a triangle in the top rows of a 16x16 target and read it back. Vulkan puts
    /// clip-space y = -1 at the top row; Gravity (Mesa 26.3, M4) rasterizes it at the
    /// bottom, which drew every frame upside down and failed the render self-test. Returns
    /// the y sign the vertex stage must apply. It is measured rather than hard-coded, so a
    /// fixed driver needs no change here.
    fn calibrate_render(&self) -> Result<f32> {
        let (w, h) = (16usize, 16usize);
        let stride = self.fb_stride_bytes(w);
        let v_off = fb_core::round_up(h * stride, 256);
        let buf = self.alloc(v_off + 3 * crate::VERTEX_BYTES)?;
        unsafe { std::ptr::write_bytes(buf.as_ptr(), 0, v_off) };
        let tri = [(0.0f32, 0.0f32), (32.0, 0.0), (0.0, 8.0)];
        for (i, (x, y)) in tri.iter().enumerate() {
            let v: [f32; 12] = [0.0, 1.0, 0.0, 1.0, *x, *y, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, buf.as_ptr().add(v_off + i * crate::VERTEX_BYTES), crate::VERTEX_BYTES) };
        }
        let q = self.new_queue()?;
        let t = self.make_target(&buf, 0, w, h)?;
        let d = self.render(&q, &t, &buf, v_off, 3)?.wait();
        if !d.ok {
            bail!("probe render failed: {:?}", d.error);
        }
        let px = |x: usize, y: usize| unsafe { std::ptr::read_volatile(buf.as_ptr().add(y * stride + x * 4) as *const u32) };
        let green = 0xff00ff00u32;
        match (px(1, 1) == green, px(1, h - 2) == green) {
            (true, false) => Ok(1.0),
            (false, true) => Ok(-1.0),
            (top, bottom) => bail!("ambiguous coverage (top {top}, bottom {bottom})"),
        }
    }

    /// Whether a hardware-rasterized frame should be submitted only once the GPU has
    /// finished everything earlier on the queue. On Apple/Asahi-derived drivers (Gravity,
    /// Honeykrisp) a frame queued behind another starts only when the kernel retires the
    /// previous job, which happens ~150-300 µs after the GPU finishes (the same latency that
    /// makes fences late). Measured on the M4: 4 frames in flight ran at 2000 fps, one at a
    /// time (submitted the moment the completion word lands) at 4600 fps. Compute batches
    /// don't pay this, so they stay pipelined. `FROST_VK_RENDER_SERIAL=0|1` overrides.
    pub fn serialize_render(&self) -> bool {
        match std::env::var("FROST_VK_RENDER_SERIAL").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => {
                let d = self.driver.to_ascii_lowercase();
                ["gravity", "honeykrisp", "asahi"].iter().any(|k| d.contains(k))
            }
        }
    }

    /// Whether the render plane corrects a driver that rasterizes y upside down.
    pub fn render_y_flipped(&self) -> bool {
        self.render.as_ref().is_some_and(|r| r.ysign < 0.0)
    }

    fn shader_module(&self, spv: &[u32]) -> Result<vk::ShaderModule> {
        Ok(unsafe { self.ctx.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None)? })
    }

    /// Compile a GLSL compute kernel against the shared layout. `trusted` skips the
    /// resource validation applied to capsule-supplied source.
    pub fn compile_kernel(&self, name: &str, src: &str, trusted: bool) -> Result<Kernel> {
        let (module, spv) = compile_glsl(src, naga::ShaderStage::Compute)?;
        let local = if trusted {
            module.entry_points.first().ok_or_else(|| anyhow!("no entry point"))?.workgroup_size.map(|v| v.max(1))
        } else {
            validate_custom(&module, &self.ctx.limits)?
        };
        let sm = self.shader_module(&spv)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
        let r = unsafe {
            self.ctx.dev.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.ctx.cpl)],
                None,
            )
        };
        unsafe { self.ctx.dev.destroy_shader_module(sm, None) };
        let pipe = r.map_err(|(_, e)| anyhow!("vkCreateComputePipelines: {e}"))?[0];
        Ok(Kernel {
            ctx: self.ctx.clone(),
            name: name.to_string(),
            pipe,
            local,
            max_threads: local.iter().product::<u32>() as usize,
            simd_width: 32,
            foldable: false,
        })
    }

    fn build_render_pipeline(&self) -> Result<RenderPipe> {
        let (_, vs) = compile_glsl(RENDER_VERT_SRC, naga::ShaderStage::Vertex)?;
        let (_, fs) = compile_glsl(RENDER_FRAG_SRC, naga::ShaderStage::Fragment)?;
        let vm = self.shader_module(&vs)?;
        let fm = self.shader_module(&fs)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(c"main"),
        ];
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut rinfo = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        // Vertices come from the arena through the fixed-function vertex-input path (one
        // binding, 48-byte GVertex) at the arena offset the capsule named; the offset is
        // bounds-checked by the daemon before the GPU sees it.
        let vb = [vk::VertexInputBindingDescription::default().binding(0).stride(crate::VERTEX_BYTES as u32).input_rate(vk::VertexInputRate::VERTEX)];
        let va = [
            vk::VertexInputAttributeDescription::default().location(0).binding(0).format(vk::Format::R32G32B32A32_SFLOAT).offset(0),
            vk::VertexInputAttributeDescription::default().location(1).binding(0).format(vk::Format::R32G32_SFLOAT).offset(16),
            vk::VertexInputAttributeDescription::default().location(2).binding(0).format(vk::Format::R32G32_SFLOAT).offset(24),
            vk::VertexInputAttributeDescription::default().location(3).binding(0).format(vk::Format::R32_SFLOAT).offset(32),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vb).vertex_attribute_descriptions(&va);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Straight-alpha blending, as on Metal, so transparent sprites composite correctly.
        let att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.ctx.rpl)
            .push_next(&mut rinfo);
        let r = unsafe { self.ctx.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe {
            self.ctx.dev.destroy_shader_module(vm, None);
            self.ctx.dev.destroy_shader_module(fm, None);
        }
        let pipe = r.map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines: {e}"))?[0];
        Ok(RenderPipe { ctx: self.ctx.clone(), pipe, ysign: 1.0 })
    }

    /// Row stride (bytes) of an RGBA8 framebuffer of `width` texels. Both the daemon and
    /// the capsule compute it this way so no stride is communicated across the ABI.
    pub fn fb_stride_bytes(&self, width: usize) -> usize {
        fb_core::round_up(width * 4, 256)
    }

    pub fn name(&self) -> String {
        self.name.clone()
    }
    /// Which GPU API / driver backs this device.
    pub fn backend(&self) -> String {
        format!("vulkan ({})", self.driver.trim())
    }
    /// True for the software rasterizer (llvmpipe & co).
    pub fn is_software(&self) -> bool {
        self.dev_type == vk::PhysicalDeviceType::CPU
    }
    pub fn unified_memory(&self) -> bool {
        matches!(self.dev_type, vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU)
    }
    pub fn timestamps(&self) -> bool {
        self.ctx.timestamps
    }
    pub fn arena_mode(&self) -> &'static str {
        match self.arena_mode {
            ArenaMode::DmaBuf => "dma-buf",
            ArenaMode::HostPtr => "host-pointer import",
            ArenaMode::None => "none",
        }
    }
    pub fn limits(&self) -> &vk::PhysicalDeviceLimits {
        &self.ctx.limits
    }
    pub fn recommended_working_set(&self) -> u64 {
        let m = &self.ctx.mem;
        let local: u64 = (0..m.memory_heap_count as usize)
            .filter(|&i| m.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|i| m.memory_heaps[i].size)
            .sum();
        local * 3 / 4
    }
    pub fn allocated(&self) -> usize {
        self.ctx.allocated.load(Ordering::Relaxed)
    }
    pub fn kernel_names(&self) -> BTreeMap<String, u32> {
        self.names.read().unwrap().clone()
    }
    pub fn kernel(&self, id: u32) -> Option<Arc<Kernel>> {
        self.kernels.read().unwrap().get(&id).cloned()
    }

    /// Compile and register a custom GLSL 450 compute kernel; returns its id. The shader
    /// must use only storage buffers at `set = 0, binding = 0..5` (bound in order to
    /// `Job.args`) and at most 32 bytes of push constants (`Job.params`). `entry` may name
    /// the entry function if it is not `main` (it is renamed).
    pub fn register(&self, name: &str, src: &str, entry: &str) -> Result<u32> {
        if let Some(&id) = self.names.read().unwrap().get(name) {
            if id >= kernel::FIRST_CUSTOM {
                bail!("kernel name {name} already registered as {id}");
            }
            bail!("kernel name {name} shadows a built-in");
        }
        let src = if entry != "main" && !src.contains("void main(") {
            let pat = format!("void {entry}(");
            if !src.contains(&pat) {
                bail!("entry point {entry} not found");
            }
            src.replacen(&pat, "void main(", 1)
        } else {
            src.to_string()
        };
        let k = self.compile_kernel(name, &src, false)?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.kernels.write().unwrap().insert(id, Arc::new(k));
        self.names.write().unwrap().insert(name.to_string(), id);
        Ok(id)
    }

    fn new_vk_buffer(&self, size: u64, ext: Option<vk::ExternalMemoryHandleTypeFlags>) -> Result<vk::Buffer> {
        new_vk_buffer(&self.ctx, size, ext)
    }

    /// Daemon-owned, host-visible GPU buffer (benchmarks, keep-warm, fb-cuda allocations).
    pub fn alloc(&self, len: usize) -> Result<GpuBuffer> {
        alloc_host(&self.ctx, len)
    }
}

fn new_vk_buffer(ctx: &Ctx, size: u64, ext: Option<vk::ExternalMemoryHandleTypeFlags>) -> Result<vk::Buffer> {
    {
        // VERTEX_BUFFER: the render plane binds the arena's vertex range as a vertex buffer.
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::VERTEX_BUFFER;
        let mut ei = vk::ExternalMemoryBufferCreateInfo::default();
        let mut bci = vk::BufferCreateInfo::default().size(size).usage(usage);
        if let Some(h) = ext {
            ei = ei.handle_types(h);
            bci = bci.push_next(&mut ei);
        }
        Ok(unsafe { ctx.dev.create_buffer(&bci, None)? })
    }
}

fn alloc_host(ctx: &Arc<Ctx>, len: usize) -> Result<GpuBuffer> {
    {
        let size = fb_core::round_up(len.max(16), 256) as u64;
        let d = &ctx.dev;
        unsafe {
            let buf = new_vk_buffer(ctx, size, None)?;
            let req = d.get_buffer_memory_requirements(buf);
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let prefer = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_CACHED;
            let Some(mt) = ctx.find_mem(req.memory_type_bits, want, prefer) else {
                d.destroy_buffer(buf, None);
                bail!("no host-visible memory type");
            };
            let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    bail!("vkAllocateMemory({}): {e}", req.size);
                }
            };
            let inner = BufInner { ctx: ctx.clone(), buf, mem, size: req.size };
            d.bind_buffer_memory(buf, mem, 0)?;
            let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            ctx.allocated.fetch_add(req.size as usize, Ordering::Relaxed);
            Ok(GpuBuffer { inner: Arc::new(inner), len, base: ptr as usize, base_off: 0, vk_len: size })
        }
    }
}

impl Gpu {

    /// Import page-aligned host memory as a zero-copy GPU buffer. Needs
    /// `VK_EXT_external_memory_host` (Mesa's llvmpipe, AMD/Intel; not Asahi). Prefer
    /// [`Gpu::create_arena`], which works on every driver.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be a live, page-aligned mapping that outlives the buffer.
    pub unsafe fn wrap(&self, ptr: *mut u8, len: usize) -> Result<GpuBuffer> {
        self.import_host(ptr, len, 0)
    }

    unsafe fn import_host(&self, ptr: *mut u8, len: usize, base_off: u64) -> Result<GpuBuffer> {
        let hostm = self.ctx.hostm.as_ref().ok_or_else(|| anyhow!("{}: VK_EXT_external_memory_host unavailable; use create_arena", self.name))?;
        let a = self.ctx.host_align as usize;
        if !(ptr as usize).is_multiple_of(a) || !len.is_multiple_of(a) {
            bail!("wrap: pointer/length must be aligned to {a}");
        }
        let d = &self.ctx.dev;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        (hostm.fp().get_memory_host_pointer_properties_ext)(hostm.device(), ht, ptr as *const _, &mut hp).result()?;
        let buf = self.new_vk_buffer(len as u64, Some(ht))?;
        let req = d.get_buffer_memory_requirements(buf);
        let bits = req.memory_type_bits & hp.memory_type_bits;
        let Some(mt) = self.ctx.find_mem(bits, vk::MemoryPropertyFlags::HOST_VISIBLE, vk::MemoryPropertyFlags::HOST_COHERENT) else {
            d.destroy_buffer(buf, None);
            bail!("no memory type for imported host memory");
        };
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut _);
        let mem = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(len as u64).memory_type_index(mt).push_next(&mut imp), None) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buf, None);
                bail!("import host memory: {e}");
            }
        };
        d.bind_buffer_memory(buf, mem, 0)?;
        self.ctx.allocated.fetch_add(len, Ordering::Relaxed);
        let inner = BufInner { ctx: self.ctx.clone(), buf, mem, size: len as u64 };
        Ok(GpuBuffer { inner: Arc::new(inner), len: len + base_off as usize, base: ptr as usize - base_off as usize, base_off, vk_len: len as u64 })
    }

    /// Create a capsule arena: `ctl_len` bytes of control pages (a memfd: header, rings,
    /// futex words) followed by GPU-visible data memory, mapped contiguously. Returns the
    /// arena and the GPU buffer whose offsets are arena offsets (`>= ctl_len`). The data
    /// fd ([`Arena::data_fd`]) must be passed to the capsule alongside the control fd.
    /// `ctl_len == 0` makes the whole arena GPU-visible (tests, benchmarks).
    pub fn create_arena(&self, _path: &Path, ctl_len: usize, len: usize) -> Result<(Arena, GpuBuffer)> {
        let page = fb_core::page_size();
        let ctl_len = fb_core::round_up(ctl_len, page);
        let len = fb_core::round_up(len.max(ctl_len + page), page);
        let data_len = len - ctl_len;
        let mode = match self.arena_mode {
            ArenaMode::DmaBuf => match unsafe { self.arena_dmabuf(ctl_len, data_len) } {
                Ok(r) => return Ok(r),
                // Some drivers cap exportable allocations (llvmpipe exports through udmabuf,
                // 64 MiB by default); host-pointer import has no such limit.
                Err(e) if self.ctx.hostm.is_some() => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("fb-gpu: dma-buf arena of {data_len} B failed ({e:#}); using host-pointer import"));
                    ArenaMode::HostPtr
                }
                Err(e) => return Err(e),
            },
            m => m,
        };
        match mode {
            ArenaMode::DmaBuf => unreachable!(),
            ArenaMode::HostPtr => {
                let data = memfd("frost-arena-data", data_len)?;
                let arena = if ctl_len == 0 {
                    Arena::from_owned(data, data_len)?
                } else {
                    Arena::compose(memfd("frost-arena", ctl_len)?, ctl_len, data, data_len)?
                };
                let buf = unsafe { self.import_host(arena.as_ptr().add(ctl_len), data_len, ctl_len as u64)? };
                Ok((arena, buf))
            }
            ArenaMode::None => bail!("{}: cannot share GPU memory with capsules (needs dma-buf export or host-pointer import)", self.name),
        }
    }

    unsafe fn arena_dmabuf(&self, ctl_len: usize, data_len: usize) -> Result<(Arena, GpuBuffer)> {
        let d = &self.ctx.dev;
        let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let buf = self.new_vk_buffer(data_len as u64, Some(ht))?;
        let req = d.get_buffer_memory_requirements(buf);
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let prefer = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_CACHED;
        let Some(mt) = self.ctx.find_mem(req.memory_type_bits, want, prefer) else {
            d.destroy_buffer(buf, None);
            bail!("no host-visible memory type exportable as dma-buf");
        };
        let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(ht);
        let mut ded = vk::MemoryDedicatedAllocateInfo::default().buffer(buf);
        let mem = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut exp).push_next(&mut ded),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buf, None);
                bail!("vkAllocateMemory(dma-buf, {}): {e}", req.size);
            }
        };
        let inner = BufInner { ctx: self.ctx.clone(), buf, mem, size: req.size };
        d.bind_buffer_memory(buf, mem, 0)?;
        self.ctx.allocated.fetch_add(req.size as usize, Ordering::Relaxed);
        let extfd = self.ctx.extfd.as_ref().unwrap();
        let fd = extfd.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(ht))?;
        let data = OwnedFd::from_raw_fd(fd);
        let arena = if ctl_len == 0 {
            Arena::from_owned(data, data_len)?
        } else {
            Arena::compose(memfd("frost-arena", ctl_len)?, ctl_len, data, data_len)?
        };
        let base = arena.as_ptr() as usize;
        Ok((arena, GpuBuffer { inner: Arc::new(inner), len: ctl_len + data_len, base, base_off: ctl_len as u64, vk_len: data_len as u64 }))
    }

    /// A dedicated submission context. Each capsule gets its own so its command-buffer
    /// slots and in-flight accounting are independent of other capsules.
    pub fn new_queue(&self) -> Result<GpuQueue> {
        Ok(GpuQueue { ctx: self.ctx.clone(), free: Arc::new(Mutex::new(Vec::new())), retiring: Arc::new(Mutex::new(Vec::new())) })
    }

    /// An optimal-tiling RGBA8 render target for the framebuffer at `buf[off..]` of a
    /// `w`×`h` frame with stride [`Gpu::fb_stride_bytes`]. The rasterizer renders into the
    /// image; the frame is then copied into the arena framebuffer in the same submission.
    pub fn make_target(&self, buf: &GpuBuffer, off: usize, w: usize, h: usize) -> Result<RenderTarget> {
        if (off as u64) < buf.base_off || off + h * self.fb_stride_bytes(w) > buf.len {
            bail!("framebuffer outside GPU buffer");
        }
        let d = &self.ctx.dev;
        unsafe {
            let img = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: w as u32, height: h as u32, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let req = d.get_image_memory_requirements(img);
            let mt = self
                .ctx
                .find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::empty(), vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or_else(|| anyhow!("no memory type for render target"))?;
            let mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None)?;
            d.bind_image_memory(img, mem, 0)?;
            let view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(color_range()),
                None,
            )?;
            Ok(RenderTarget { inner: Arc::new(TargetInner { ctx: self.ctx.clone(), img, mem, view }), off: off as u64, w: w as u32, h: h as u32 })
        }
    }

    /// Hardware-rasterize `vcount` triangle vertices (pulled from `buf` at byte offset
    /// `vbuf_off`) into `target` with a clear + one draw, then copy the frame into the
    /// arena framebuffer. This is the graphics plane: vertex + fragment shaders and the
    /// fixed-function rasterizer, not a compute job.
    pub fn render(&self, q: &GpuQueue, target: &RenderTarget, buf: &GpuBuffer, vbuf_off: usize, vcount: usize) -> Result<InFlight> {
        let rp = self.render.as_ref().ok_or_else(|| anyhow!("no render pipeline (device lacks Vulkan 1.3 dynamic rendering)"))?;
        let d = &self.ctx.dev;
        let slot = q.take_slot()?;
        let cb = slot.cb;
        let (w, h) = (target.w, target.h);
        unsafe {
            q.begin(&slot)?;
            let to_color = vk::ImageMemoryBarrier::default()
                .image(target.inner.img)
                .subresource_range(color_range())
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_color],
            );
            let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(target.inner.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
            d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&att));
            if vcount > 0 {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, rp.pipe);
                d.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
                d.cmd_set_scissor(cb, 0, &[area]);
                d.cmd_bind_vertex_buffers(cb, 0, &[buf.inner.buf], &[vbuf_off as u64 - buf.base_off]);
                let vp = [w as f32, h as f32, rp.ysign, 0.0];
                d.cmd_push_constants(cb, self.ctx.rpl, vk::ShaderStageFlags::VERTEX, 0, bytes_of(&vp));
                d.cmd_draw(cb, vcount as u32, 1, 0, 0);
            }
            d.cmd_end_rendering(cb);
            let to_src = vk::ImageMemoryBarrier::default()
                .image(target.inner.img)
                .subresource_range(color_range())
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
            let stride = self.fb_stride_bytes(w as usize) as u32;
            let region = vk::BufferImageCopy::default()
                .buffer_offset(target.off - buf.base_off)
                .buffer_row_length(stride / 4)
                .buffer_image_height(h)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            d.cmd_copy_image_to_buffer(cb, target.inner.img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf.inner.buf, &[region]);
        }
        let mut f = q.submit(slot, vec![buf.inner.clone()]);
        f.target = Some(target.inner.clone());
        Ok(f)
    }

    /// Batch on the device's default queue.
    pub fn batch(&self) -> Result<Batch<'_>> {
        self.batch_on(&self.default_q)
    }

    pub fn batch_on<'g>(&'g self, q: &GpuQueue) -> Result<Batch<'g>> {
        let slot = q.take_slot()?;
        unsafe { q.begin(&slot)? };
        Ok(Batch { gpu: self, q: q.clone(), slot: Some(slot), jobs: 0, keep: Vec::new(), last_pipe: vk::Pipeline::null() })
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn memfd(name: &str, len: usize) -> Result<OwnedFd> {
    let c = std::ffi::CString::new(name)?;
    let fd = unsafe { libc::memfd_create(c.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        bail!("memfd_create: {}", std::io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    if unsafe { libc::ftruncate(std::os::fd::AsRawFd::as_raw_fd(&fd), len as libc::off_t) } != 0 {
        bail!("ftruncate: {}", std::io::Error::last_os_error());
    }
    Ok(fd)
}

// ---- buffers, targets -------------------------------------------------------------------------

struct BufInner {
    ctx: Arc<Ctx>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
}
impl Drop for BufInner {
    fn drop(&mut self) {
        unsafe {
            self.ctx.dev.destroy_buffer(self.buf, None);
            self.ctx.dev.free_memory(self.mem, None);
        }
        self.ctx.allocated.fetch_sub(self.size as usize, Ordering::Relaxed);
    }
}

/// A GPU buffer. Offsets used with it (job args, framebuffer/vertex offsets) are relative
/// to [`GpuBuffer::as_ptr`] — for an arena, arena offsets; only `[base_off, len)` is
/// GPU-visible.
pub struct GpuBuffer {
    inner: Arc<BufInner>,
    pub len: usize,
    base: usize,
    base_off: u64,
    vk_len: u64,
}

impl GpuBuffer {
    pub fn as_ptr(&self) -> *mut u8 {
        self.base as *mut u8
    }
    /// First GPU-visible offset (the arena's `data_off` for arenas, else 0).
    pub fn gpu_base(&self) -> u64 {
        self.base_off
    }
}

struct TargetInner {
    ctx: Arc<Ctx>,
    img: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
}
impl Drop for TargetInner {
    fn drop(&mut self) {
        unsafe {
            self.ctx.dev.destroy_image_view(self.view, None);
            self.ctx.dev.destroy_image(self.img, None);
            self.ctx.dev.free_memory(self.mem, None);
        }
    }
}

/// A render target for a framebuffer region of a capsule's arena (see [`Gpu::make_target`]).
pub struct RenderTarget {
    inner: Arc<TargetInner>,
    pub off: u64,
    pub w: u32,
    pub h: u32,
}

// ---- submission -------------------------------------------------------------------------------

/// One reusable submission slot: its own command pool (so recording needs no lock),
/// command buffer, fence and timestamp queries.
struct Slot {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    qp: vk::QueryPool,
    /// Host-visible completion word. Every submission ends with a `vkCmdFillBuffer` of
    /// `epoch` into it, ordered after all of the submission's work. On Apple/Gravity the
    /// kernel signals the fence ~150-250 us after the GPU actually finishes; the word is
    /// visible as soon as the last dispatch retires.
    sig: GpuBuffer,
    epoch: u32,
}

impl Slot {
    fn sig_word(&self) -> u32 {
        unsafe { std::ptr::read_volatile(self.sig.as_ptr() as *const u32) }
    }
}

/// A slot whose work is complete (completion word seen) but whose fence the kernel has not
/// signalled yet. The command buffer and the buffers it referenced stay owned here until
/// the fence signals, which is when Vulkan allows reuse.
struct Retiring {
    slot: Slot,
    _keep: Vec<Arc<BufInner>>,
    _target: Option<Arc<TargetInner>>,
}

#[derive(Clone)]
pub struct GpuQueue {
    ctx: Arc<Ctx>,
    free: Arc<Mutex<Vec<Slot>>>,
    retiring: Arc<Mutex<Vec<Retiring>>>,
}

impl Drop for GpuQueue {
    fn drop(&mut self) {
        // Last handle: in-flight work holds its own clone, so every slot here is idle.
        if Arc::strong_count(&self.free) == 1 {
            let d = &self.ctx.dev;
            let retiring: Vec<Retiring> = self.retiring.lock().unwrap().drain(..).collect();
            let mut slots: Vec<Slot> = Vec::new();
            for r in retiring {
                if unsafe { d.wait_for_fences(&[r.slot.fence], true, timeout().as_nanos() as u64) }.is_ok() {
                    slots.push(r.slot);
                } else {
                    std::mem::forget(r); // still owned by the GPU: never destroy
                }
            }
            slots.extend(self.free.lock().unwrap().drain(..));
            for s in slots {
                unsafe {
                    d.destroy_fence(s.fence, None);
                    if s.qp != vk::QueryPool::null() {
                        d.destroy_query_pool(s.qp, None);
                    }
                    d.destroy_command_pool(s.pool, None);
                }
            }
        }
    }
}

impl GpuQueue {
    /// Move retiring slots whose fence has signalled back to the free list.
    fn reap(&self) {
        let mut r = self.retiring.lock().unwrap();
        if r.is_empty() {
            return;
        }
        let d = &self.ctx.dev;
        let mut i = 0;
        while i < r.len() {
            if matches!(unsafe { d.get_fence_status(r[i].slot.fence) }, Ok(true)) {
                let done = r.swap_remove(i);
                self.recycle(done.slot);
            } else {
                i += 1;
            }
        }
    }

    fn take_slot(&self) -> Result<Slot> {
        self.reap();
        if let Some(s) = self.free.lock().unwrap().pop() {
            return Ok(s);
        }
        let d = &self.ctx.dev;
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.ctx.qfam).flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )?;
            let cb = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let qp = if self.ctx.timestamps {
                d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)?
            } else {
                vk::QueryPool::null()
            };
            let sig = alloc_host(&self.ctx, 16)?;
            std::ptr::write_volatile(sig.as_ptr() as *mut u32, 0);
            Ok(Slot { pool, cb, fence, qp, sig, epoch: 0 })
        }
    }

    unsafe fn begin(&self, s: &Slot) -> Result<()> {
        let d = &self.ctx.dev;
        d.reset_command_pool(s.pool, vk::CommandPoolResetFlags::empty())?;
        d.begin_command_buffer(s.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        if s.qp != vk::QueryPool::null() {
            d.cmd_reset_query_pool(s.cb, s.qp, 0, 2);
            d.cmd_write_timestamp(s.cb, vk::PipelineStageFlags::TOP_OF_PIPE, s.qp, 0);
        }
        // Order this submission after everything submitted earlier to the queue (the first
        // synchronization scope of a barrier includes prior submissions): back-to-back
        // launches see each other's writes, as on a CUDA stream / Metal serial queue.
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let st = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        d.cmd_pipeline_barrier(s.cb, st, st | vk::PipelineStageFlags::VERTEX_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        Ok(())
    }

    fn recycle(&self, s: Slot) {
        unsafe {
            let _ = self.ctx.dev.reset_fences(&[s.fence]);
        }
        self.free.lock().unwrap().push(s);
    }

    /// Finish recording (make all writes visible to the host) and submit.
    fn submit(&self, mut slot: Slot, keep: Vec<Arc<BufInner>>) -> InFlight {
        let d = &self.ctx.dev;
        let t0 = Instant::now();
        slot.epoch = slot.epoch.wrapping_add(1).max(1);
        let r = unsafe {
            // Completion word: after every prior command of this submission (execution
            // dependency on all compute/transfer/graphics work), write `epoch`.
            let all = vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(slot.cb, all, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            d.cmd_fill_buffer(slot.cb, slot.sig.inner.buf, 0, 4, slot.epoch);
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE);
            d.cmd_pipeline_barrier(
                slot.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            if slot.qp != vk::QueryPool::null() {
                d.cmd_write_timestamp(slot.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, slot.qp, 1);
            }
            d.end_command_buffer(slot.cb).and_then(|_| {
                let cbs = [slot.cb];
                let q = self.ctx.queue.lock().unwrap();
                d.queue_submit(*q, &[vk::SubmitInfo::default().command_buffers(&cbs)], slot.fence)
            })
        };
        let err = r.err().map(|e| format!("vkQueueSubmit: {e}"));
        InFlight { q: self.clone(), slot: Some(slot), t0, keep, target: None, err, polls: std::cell::Cell::new(0) }
    }
}

pub struct Batch<'g> {
    gpu: &'g Gpu,
    q: GpuQueue,
    slot: Option<Slot>,
    jobs: usize,
    keep: Vec<Arc<BufInner>>,
    last_pipe: vk::Pipeline,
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
        let k = self.gpu.kernels.read().unwrap().get(&job.kernel).cloned().ok_or(Status::BadKernel)?;
        let n = job.n_args as usize;
        if n > MAX_ARGS {
            return Err(Status::BadArgs);
        }
        // Bounds first: every reference must lie inside the window and the GPU buffer.
        for a in &job.args[..n] {
            let end = a.off.checked_add(a.len).ok_or(Status::OutOfBounds)?;
            if a.off < win.off || end > win.off + win.len || a.off % 16 != 0 || a.off < buf.base_off || end > buf.base_off + buf.vk_len {
                return Err(Status::OutOfBounds);
            }
        }
        let lim = &self.gpu.ctx.limits;
        // An argument larger than one descriptor may address (128 MiB on llvmpipe): encode
        // a splittable built-in as several in-range dispatches instead of rejecting it.
        let max_range = lim.max_storage_buffer_range as u64;
        if job.args[..n].iter().any(|a| a.len > max_range) {
            let items = job.params[0].max(1) as u64;
            let worst = job.args[..n].iter().map(|a| a.len.div_ceil(items)).max().unwrap_or(1).max(1);
            let per = (max_range / worst).min(u32::MAX as u64) as u32;
            if let Some(parts) = crate::split_job(job, per) {
                if parts.iter().all(|p| p.args[..n].iter().all(|a| a.len <= max_range)) {
                    for p in &parts {
                        self.encode(buf, win, p)?;
                    }
                    return Ok(());
                }
            }
            return Err(Status::BadArgs);
        }
        let mut binds = [(0u64, 0u64); MAX_ARGS];
        for (i, a) in job.args[..n].iter().enumerate() {
            let end = a.off.checked_add(a.len).ok_or(Status::OutOfBounds)?;
            if a.off < win.off || end > win.off + win.len || a.off % 16 != 0 {
                return Err(Status::OutOfBounds);
            }
            if a.off < buf.base_off || end > buf.base_off + buf.vk_len {
                return Err(Status::OutOfBounds);
            }
            let off = a.off - buf.base_off;
            if !off.is_multiple_of(lim.min_storage_buffer_offset_alignment.max(1)) {
                return Err(Status::OutOfBounds);
            }
            // A zero-length argument still needs a non-empty descriptor range.
            let range = a.len.max(4).min(buf.vk_len - off);
            if range == 0 || range > lim.max_storage_buffer_range as u64 {
                return Err(Status::BadArgs);
            }
            binds[i] = (off, range);
        }
        let grid = job.grid.map(|v| v.max(1));
        let total: u64 = grid.iter().map(|&v| v as u64).product();
        if total > (1 << 30) {
            return Err(Status::BadArgs);
        }
        let mut groups = [0u32; 3];
        for i in 0..3 {
            groups[i] = grid[i].div_ceil(k.local[i]);
        }
        let maxg = lim.max_compute_work_group_count;
        if groups[0] > maxg[0] && k.foldable && groups[1] == 1 && groups[2] == 1 {
            // Fold an oversized 1-D grid into 2-D; built-ins derive their linear id as
            // x + y·(groups_x·local_x) and bounds-check it against their item count.
            let gy = groups[0].div_ceil(maxg[0]);
            groups = [groups[0].div_ceil(gy), gy, 1];
        }
        if (0..3).any(|i| groups[i] > maxg[i]) {
            return Err(Status::BadArgs);
        }
        let d = &self.gpu.ctx.dev;
        let cb = self.slot.as_ref().unwrap().cb;
        unsafe {
            if self.jobs > 0 {
                // Serial dispatch semantics (as Metal's MTLDispatchTypeSerial).
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            if self.last_pipe != k.pipe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipe);
                self.last_pipe = k.pipe;
            }
            if n > 0 {
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                    binds[..n].iter().map(|&(o, r)| [vk::DescriptorBufferInfo::default().buffer(buf.inner.buf).offset(o).range(r)]).collect();
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .enumerate()
                    .map(|(i, inf)| vk::WriteDescriptorSet::default().dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf))
                    .collect();
                self.gpu.ctx.pushd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, self.gpu.ctx.cpl, 0, &writes);
            }
            d.cmd_push_constants(cb, self.gpu.ctx.cpl, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&job.params));
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        }
        if !self.keep.last().is_some_and(|b| Arc::ptr_eq(b, &buf.inner)) {
            self.keep.push(buf.inner.clone());
        }
        self.jobs += 1;
        Ok(())
    }

    /// Encode a raw dispatch of `k` (already-validated inputs; used by fb-cuda).
    /// `binds[i] = (buffer, byte offset, byte length)` goes to binding `i`.
    pub fn dispatch(&mut self, k: &Kernel, binds: &[(&GpuBuffer, u64, u64)], push: &[u8], groups: [u32; 3]) -> Result<()> {
        if binds.len() > MAX_ARGS || push.len() > PUSH_BYTES as usize {
            bail!("too many bindings / push bytes");
        }
        let maxg = self.gpu.ctx.limits.max_compute_work_group_count;
        if (0..3).any(|i| groups[i] > maxg[i]) {
            bail!("grid {groups:?} exceeds device limit {maxg:?}");
        }
        let d = &self.gpu.ctx.dev;
        let cb = self.slot.as_ref().unwrap().cb;
        unsafe {
            self.barrier_if_needed();
            if self.last_pipe != k.pipe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipe);
                self.last_pipe = k.pipe;
            }
            if !binds.is_empty() {
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> = binds
                    .iter()
                    .map(|&(b, o, r)| [vk::DescriptorBufferInfo::default().buffer(b.inner.buf).offset(o - b.base_off).range(r.max(4))])
                    .collect();
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .enumerate()
                    .map(|(i, inf)| vk::WriteDescriptorSet::default().dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf))
                    .collect();
                self.gpu.ctx.pushd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, self.gpu.ctx.cpl, 0, &writes);
            }
            let mut pc = [0u8; PUSH_BYTES as usize];
            pc[..push.len()].copy_from_slice(push);
            d.cmd_push_constants(cb, self.gpu.ctx.cpl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            d.cmd_dispatch(cb, groups[0].max(1), groups[1].max(1), groups[2].max(1));
        }
        for &(b, _, _) in binds {
            if !self.keep.iter().any(|x| Arc::ptr_eq(x, &b.inner)) {
                self.keep.push(b.inner.clone());
            }
        }
        self.jobs += 1;
        Ok(())
    }

    /// Encode a buffer-to-buffer copy (ordered after previously encoded work).
    pub fn copy(&mut self, src: &GpuBuffer, src_off: u64, dst: &GpuBuffer, dst_off: u64, len: u64) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let d = &self.gpu.ctx.dev;
        let cb = self.slot.as_ref().unwrap().cb;
        unsafe {
            self.barrier_if_needed();
            let r = vk::BufferCopy { src_offset: src_off - src.base_off, dst_offset: dst_off - dst.base_off, size: len };
            d.cmd_copy_buffer(cb, src.inner.buf, dst.inner.buf, &[r]);
        }
        for b in [src, dst] {
            if !self.keep.iter().any(|x| Arc::ptr_eq(x, &b.inner)) {
                self.keep.push(b.inner.clone());
            }
        }
        self.jobs += 1;
        Ok(())
    }

    unsafe fn barrier_if_needed(&mut self) {
        if self.jobs == 0 {
            return;
        }
        let d = &self.gpu.ctx.dev;
        let cb = self.slot.as_ref().unwrap().cb;
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let st = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        d.cmd_pipeline_barrier(cb, st, st, vk::DependencyFlags::empty(), &[mb], &[], &[]);
    }

    /// End recording and submit to the GPU.
    pub fn commit(mut self) -> InFlight {
        let slot = self.slot.take().unwrap();
        let keep = std::mem::take(&mut self.keep);
        self.q.submit(slot, keep)
    }
}

impl Drop for Batch<'_> {
    /// A batch dropped without commit (e.g. every job was rejected) is ended and its slot
    /// recycled; nothing is submitted.
    fn drop(&mut self) {
        if let Some(s) = self.slot.take() {
            unsafe {
                let _ = self.gpu.ctx.dev.end_command_buffer(s.cb);
            }
            self.q.free.lock().unwrap().push(s);
        }
    }
}

pub struct InFlight {
    q: GpuQueue,
    slot: Option<Slot>,
    t0: Instant,
    keep: Vec<Arc<BufInner>>,
    target: Option<Arc<TargetInner>>,
    err: Option<String>,
    /// `is_done` calls since the last fence check (the fence is an ioctl; see `is_done`).
    polls: std::cell::Cell<u32>,
}

/// How long [`InFlight::wait`] busy-polls the completion word before blocking on the fence
/// (`FROST_VK_SPIN_US`, default 2000 µs). Short GPU jobs (inference steps, crypto
/// batches) complete inside the spin window and skip the kernel's slow fence signal; long
/// ones stop burning a core and sleep in the driver after the window.
fn spin_budget() -> Duration {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| std::env::var("FROST_VK_SPIN_US").ok().and_then(|v| v.parse().ok()).unwrap_or(2000)))
}

/// Back-off between polls of the completion word (~100-200 ns). Hammering the cache
/// line that the GPU is about to write costs the GPU time on unified memory: a tight
/// `spin_loop` poll measured a p90 of 584 µs for a job that completes in ~200 µs when
/// polled more gently.
#[inline(always)]
fn pause() {
    for _ in 0..32 {
        std::hint::spin_loop();
    }
}

impl InFlight {
    fn word_done(&self) -> bool {
        match &self.slot {
            Some(s) if self.err.is_none() => s.sig_word() == s.epoch,
            _ => false,
        }
    }
    fn fence_done(&self) -> bool {
        match &self.slot {
            Some(s) if self.err.is_none() => !matches!(unsafe { self.q.ctx.dev.get_fence_status(s.fence) }, Ok(false)),
            _ => true,
        }
    }
    /// Busy-poll for completion (lowest latency; burns a core). Bounded by the timeout.
    pub fn spin(self) -> Done {
        let deadline = Instant::now() + timeout();
        let mut n = 0u32;
        while !self.word_done() {
            // The fence is a syscall: check it only every 64 polls of the word.
            n = n.wrapping_add(1);
            if n % 64 == 0 {
                if self.fence_done() {
                    break;
                }
                if Instant::now() > deadline {
                    return self.timed_out();
                }
            }
            pause();
        }
        self.done()
    }
    /// Spin on the completion word for up to [`spin_budget`], then block in the driver
    /// until the fence signals (bounded by the timeout).
    pub fn wait(self) -> Done {
        let spin_until = Instant::now() + spin_budget();
        let mut n = 0u32;
        while Instant::now() < spin_until {
            if self.word_done() {
                return self.done();
            }
            n = n.wrapping_add(1);
            if n % 64 == 0 && self.fence_done() {
                return self.done();
            }
            pause();
        }
        if let (Some(s), None) = (&self.slot, &self.err) {
            let r = unsafe { self.q.ctx.dev.wait_for_fences(&[s.fence], true, timeout().as_nanos() as u64) };
            if r == Err(vk::Result::TIMEOUT) {
                return self.timed_out();
            }
        }
        self.done()
    }
    /// Non-blocking completion check, cheap enough for a dispatcher's poll loop: it reads
    /// the completion word every call but asks the kernel for the fence (an ioctl) only
    /// every 64th call. The fence is needed only for errors / device loss, which never
    /// write the word; polling it continuously slowed back-to-back GPU work on Gravity
    /// (pipelined frames ran 2.5x slower than one-at-a-time).
    pub fn is_done(&self) -> bool {
        if self.word_done() {
            return true;
        }
        let n = self.polls.get().wrapping_add(1);
        self.polls.set(n);
        n % 64 == 0 && self.fence_done()
    }
    fn timed_out(mut self) -> Done {
        // The GPU still owns the slot: leak it rather than recycle a busy command buffer.
        std::mem::forget(self.slot.take());
        Done { ok: false, gpu_ns: self.t0.elapsed().as_nanos() as u64, error: Some(format!("GPU timeout after {:?}", timeout())) }
    }
    fn done(mut self) -> Done {
        let host_ns = self.t0.elapsed().as_nanos() as u64;
        let slot = self.slot.take().unwrap();
        let d = &self.q.ctx.dev;
        let fence = unsafe { d.get_fence_status(slot.fence) };
        let word = self.err.is_none() && slot.sig_word() == slot.epoch;
        let (ok, error) = match (&self.err, fence) {
            (Some(e), _) => (false, Some(e.clone())),
            (None, Ok(true)) => (true, None),
            (None, Ok(false)) if word => (true, None),
            (None, Ok(false)) => (false, Some("not complete".into())),
            (None, Err(e)) => (false, Some(format!("device error: {e}"))),
        };
        let signalled = matches!(fence, Ok(true));
        let mut gpu_ns = host_ns;
        if ok && signalled && slot.qp != vk::QueryPool::null() {
            let mut ts = [0u64; 2];
            if unsafe { d.get_query_pool_results(slot.qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                let m = self.q.ctx.ts_mask;
                let dt = (ts[1] & m).wrapping_sub(ts[0] & m) & m;
                gpu_ns = (dt as f64 * self.q.ctx.limits.timestamp_period as f64) as u64;
            }
        }
        if ok && !signalled {
            // Work is done but the kernel has not signalled the fence yet: park the slot
            // (with what it references) until it does; `take_slot` reaps it.
            let keep = std::mem::take(&mut self.keep);
            let target = self.target.take();
            self.q.retiring.lock().unwrap().push(Retiring { slot, _keep: keep, _target: target });
            return Done { ok, gpu_ns, error };
        }
        if ok || self.err.is_some() {
            self.q.recycle(slot);
        } else {
            std::mem::forget(slot); // device lost / still busy: never reuse
        }
        self.keep.clear();
        self.target = None;
        Done { ok, gpu_ns, error }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(s) = self.slot.take() {
            let d = &self.q.ctx.dev;
            if self.err.is_some() || unsafe { d.wait_for_fences(&[s.fence], true, timeout().as_nanos() as u64) }.is_ok() {
                self.q.recycle(s);
            } else {
                std::mem::forget(s);
            }
        }
    }
}
