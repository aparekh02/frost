//! Minimal Vulkan compute submit, used to bisect the asahi_m4 hang.
//!
//! With no flags it does the plainest thing possible: a normal descriptor set, one
//! plain host-visible allocation, a shader that writes a constant, one dispatch, one
//! fence. Each flag adds back one thing frost's fb-gpu does; `--frost` turns all of them
//! on, which reproduces fb-gpu's `noop` self-test submission.
//!
//! Exit 0 = result correct, 1 = wrong result / Vulkan error, 2 = fence timeout.

use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

#[derive(Default, Debug)]
struct Opt {
    cpu: bool,         // use llvmpipe instead of the hardware GPU
    push: bool,        // VK_KHR_push_descriptor instead of a descriptor set
    dmabuf: bool,      // exportable dma-buf allocation (dedicated) + CPU access via mmap of the fd
    dedicated: bool,   // VkMemoryDedicatedAllocateInfo (implied by --dmabuf)
    cached: bool,      // prefer DEVICE_LOCAL|HOST_CACHED memory type, as fb-gpu does
    robust: bool,      // robustBufferAccess
    bounds: bool,      // naga ReadZeroSkipWrite bounds checks
    pushconst: bool,   // 32 B push-constant range, result = p.v + 1
    numwg: bool,       // shader reads gl_NumWorkGroups (fb-gpu noop gid formula)
    dynrender: bool,   // enable Vulkan 1.3 dynamicRendering
    barriers: bool,    // fb-gpu's trailing COMPUTE->HOST memory barrier
    transfer: bool,    // TRANSFER_SRC|DST buffer usage
    size: u64,         // buffer size in bytes
    timeout_ms: u64,
}

fn parse() -> Opt {
    let mut o = Opt { size: 16384, timeout_ms: 5000, ..Default::default() };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cpu" => o.cpu = true,
            "--push" => o.push = true,
            "--dmabuf" => o.dmabuf = true,
            "--dedicated" => o.dedicated = true,
            "--cached" => o.cached = true,
            "--robust" => o.robust = true,
            "--bounds" => o.bounds = true,
            "--pushconst" => o.pushconst = true,
            "--numwg" => o.numwg = true,
            "--dynrender" => o.dynrender = true,
            "--barriers" => o.barriers = true,
            "--transfer" => o.transfer = true,
            "--size" => o.size = it.next().and_then(|s| s.parse().ok()).expect("--size BYTES"),
            "--timeout-ms" => o.timeout_ms = it.next().and_then(|s| s.parse().ok()).expect("--timeout-ms N"),
            "--frost" => {
                o.push = true;
                o.dmabuf = true;
                o.cached = true;
                o.robust = true;
                o.bounds = true;
                o.pushconst = true;
                o.numwg = true;
                o.dynrender = true;
                o.barriers = true;
                o.transfer = true;
                o.size = 4 << 20;
            }
            "-h" | "--help" => {
                println!("usage: vk-probe [--cpu] [--frost] [--push] [--dmabuf] [--dedicated] [--cached] [--robust] [--bounds] [--pushconst] [--numwg] [--dynrender] [--barriers] [--transfer] [--size N] [--timeout-ms N]");
                std::process::exit(0);
            }
            x => {
                eprintln!("unknown flag {x}");
                std::process::exit(64);
            }
        }
    }
    if o.dmabuf {
        o.dedicated = true;
    }
    o
}

fn shader(o: &Opt) -> String {
    let mut s = String::from("#version 450\nlayout(local_size_x = 64) in;\nlayout(std430, set = 0, binding = 0) buffer O { uint o[]; };\n");
    if o.pushconst {
        s += "layout(push_constant) uniform P { uint v; } p;\n";
    }
    s += "void main() {\n";
    if o.numwg {
        s += "    uint gid = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 64u;\n";
    } else {
        s += "    uint gid = gl_GlobalInvocationID.x;\n";
    }
    s += if o.pushconst { "    if (gid == 0u) { o[0] = p.v + 1u; }\n" } else { "    if (gid == 0u) { o[0] = 42u; }\n" };
    s += "}\n";
    s
}

fn compile(src: &str, bounds: bool) -> Vec<u32> {
    let module = naga::front::glsl::Frontend::default()
        .parse(&naga::front::glsl::Options::from(naga::ShaderStage::Compute), src)
        .expect("GLSL parse");
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .expect("validate");
    let mut opts = naga::back::spv::Options::default();
    if bounds {
        let pol = naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite;
        opts.bounds_check_policies = naga::proc::BoundsCheckPolicies { index: pol, buffer: pol, image_load: pol, binding_array: pol };
    } else {
        opts.bounds_check_policies = naga::proc::BoundsCheckPolicies::default();
    }
    let pipe = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    naga::back::spv::write_vec(&module, &info, &opts, Some(&pipe)).expect("SPIR-V emit")
}

fn main() {
    let o = parse();
    eprintln!("vk-probe: {o:?}");
    let code = unsafe { run(&o) };
    std::process::exit(code);
}

unsafe fn run(o: &Opt) -> i32 {
    let entry = ash::Entry::load().expect("load libvulkan");
    let app = vk::ApplicationInfo::default().application_name(c"vk-probe").api_version(vk::API_VERSION_1_3);
    let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("vkCreateInstance");

    // Pick the device.
    let pds = inst.enumerate_physical_devices().expect("enumerate");
    let want_cpu = |t: vk::PhysicalDeviceType| (t == vk::PhysicalDeviceType::CPU) == o.cpu;
    let Some(&pd) = pds.iter().find(|&&p| want_cpu(inst.get_physical_device_properties(p).device_type)) else {
        eprintln!("vk-probe: no {} device", if o.cpu { "CPU" } else { "hardware" });
        return 1;
    };
    let props = inst.get_physical_device_properties(pd);
    let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
    eprintln!("vk-probe: device {name} ({:?})", props.device_type);

    let qfam = inst
        .get_physical_device_queue_family_properties(pd)
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .expect("no compute queue") as u32;

    // Device.
    let mut exts = vec![];
    if o.push {
        exts.push(ash::khr::push_descriptor::NAME.as_ptr());
    }
    if o.dmabuf {
        exts.push(ash::khr::external_memory_fd::NAME.as_ptr());
        exts.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
    }
    let feats = vk::PhysicalDeviceFeatures::default().robust_buffer_access(o.robust);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
    let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts).enabled_features(&feats);
    if o.dynrender {
        dci = dci.push_next(&mut f13);
    }
    let dev = inst.create_device(pd, &dci, None).expect("vkCreateDevice");
    let queue = dev.get_device_queue(qfam, 0);

    // Buffer + memory.
    let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    if o.transfer {
        usage |= vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    }
    let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
    let mut bci = vk::BufferCreateInfo::default().size(o.size).usage(usage);
    if o.dmabuf {
        bci = bci.push_next(&mut ebi);
    }
    let buf = dev.create_buffer(&bci, None).expect("vkCreateBuffer");
    let req = dev.get_buffer_memory_requirements(buf);
    let mp = inst.get_physical_device_memory_properties(pd);
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let prefer = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_CACHED;
    let ok = |i: u32| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want);
    let n = mp.memory_type_count;
    let mt = if o.cached { (0..n).find(|&i| ok(i) && mp.memory_types[i as usize].property_flags.contains(prefer)) } else { None }
        .or_else(|| (0..n).find(|&i| ok(i)))
        .expect("no host-visible coherent memory type");
    eprintln!("vk-probe: memory type {mt} {:?}, size {}", mp.memory_types[mt as usize].property_flags, req.size);
    let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(ht);
    let mut ded = vk::MemoryDedicatedAllocateInfo::default().buffer(buf);
    let mut mai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt);
    if o.dmabuf {
        mai = mai.push_next(&mut exp);
    }
    if o.dedicated {
        mai = mai.push_next(&mut ded);
    }
    let mem = dev.allocate_memory(&mai, None).expect("vkAllocateMemory");
    dev.bind_buffer_memory(buf, mem, 0).expect("bind");

    // CPU view: mmap of the exported dma-buf (as frost capsules see it), or vkMapMemory.
    let ptr: *mut u32 = if o.dmabuf {
        let extfd = ash::khr::external_memory_fd::Device::new(&inst, &dev);
        let fd = extfd.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(ht)).expect("vkGetMemoryFdKHR");
        let p = libc::mmap(std::ptr::null_mut(), o.size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        assert_ne!(p, libc::MAP_FAILED, "mmap dma-buf");
        p as *mut u32
    } else {
        dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("vkMapMemory") as *mut u32
    };
    ptr.write_volatile(0xdead_beef);

    // Pipeline.
    let spv = compile(&shader(o), o.bounds);
    let sm = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None).expect("shader module");
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let mut dslci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
    if o.push {
        dslci = dslci.flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
    }
    let dsl = dev.create_descriptor_set_layout(&dslci, None).expect("dsl");
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(32)];
    let dsls = [dsl];
    let mut plci = vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls);
    if o.pushconst {
        plci = plci.push_constant_ranges(&pcr);
    }
    let pl = dev.create_pipeline_layout(&plci, None).expect("pipeline layout");
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
    let pipe = dev
        .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl)], None)
        .map_err(|(_, e)| e)
        .expect("compute pipeline")[0];

    let binfo = [vk::DescriptorBufferInfo::default().buffer(buf).offset(0).range(16)];
    let write = vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&binfo);
    let set = if o.push {
        None
    } else {
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
        let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).expect("pool");
        let s = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&dsls)).expect("set")[0];
        dev.update_descriptor_sets(&[write.dst_set(s)], &[]);
        Some(s)
    };

    // Record.
    let cp = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam), None).expect("cmd pool");
    let cb = dev
        .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
        .expect("cmd buf")[0];
    dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
    match set {
        Some(s) => dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[s], &[]),
        None => ash::khr::push_descriptor::Device::new(&inst, &dev).cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[write]),
    }
    if o.pushconst {
        let mut pc = [0u8; 32];
        pc[..4].copy_from_slice(&41u32.to_ne_bytes());
        dev.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
    }
    dev.cmd_dispatch(cb, 1, 1, 1);
    if o.barriers {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE);
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
    }
    dev.end_command_buffer(cb).expect("end");

    // Submit + bounded wait.
    let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
    eprintln!("vk-probe: submitting");
    let t0 = Instant::now();
    dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).expect("vkQueueSubmit");
    let r = dev.wait_for_fences(&[fence], true, o.timeout_ms * 1_000_000);
    let dt = t0.elapsed();
    match r {
        Ok(()) => {}
        Err(vk::Result::TIMEOUT) => {
            println!("TIMEOUT after {dt:?}");
            return 2;
        }
        Err(e) => {
            println!("FAIL wait: {e} after {dt:?}");
            return 1;
        }
    }
    let v = ptr.read_volatile();
    if v == 42 {
        println!("PASS {name}: o[0]=42 in {dt:?}");
        0
    } else {
        println!("FAIL {name}: o[0]={v:#x} (want 42) in {dt:?}");
        1
    }
}
