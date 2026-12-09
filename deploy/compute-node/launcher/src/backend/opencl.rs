//! OpenCL backend — the portable, CUDA-like path that reaches the Apple GPU (via Mesa
//! rusticl on Asahi), Intel/AMD iGPUs, or NVIDIA via its ICD. Kernels are OpenCL C and are
//! either the built-ins (kernels/*.cl) or a custom `--source` you provide.
//!
//! Device choice: FB_OCL_PLATFORM / FB_OCL_DEVICE (indices) override; otherwise the first
//! GPU-type device is preferred, falling back to the first device found.

use super::*;
use anyhow::{anyhow, bail, Result};
use ocl::{Buffer, Device, Platform, ProQue};

fn pick_device() -> Result<(Platform, Device)> {
    let plats = Platform::list();
    if plats.is_empty() {
        bail!("no OpenCL platforms found (install an ICD; see stack/40-opencl.sh)");
    }
    if let (Ok(pi), Ok(di)) = (std::env::var("FB_OCL_PLATFORM"), std::env::var("FB_OCL_DEVICE")) {
        let p = plats
            .get(pi.parse::<usize>()?)
            .cloned()
            .ok_or_else(|| anyhow!("FB_OCL_PLATFORM index out of range"))?;
        let devs = Device::list_all(p.clone())?;
        let d = devs
            .get(di.parse::<usize>()?)
            .cloned()
            .ok_or_else(|| anyhow!("FB_OCL_DEVICE index out of range"))?;
        return Ok((p, d));
    }
    let mut any: Option<(Platform, Device)> = None;
    let mut gpu: Option<(Platform, Device)> = None;
    for p in &plats {
        if let Ok(devs) = Device::list_all(p.clone()) {
            for d in devs {
                if any.is_none() {
                    any = Some((p.clone(), d.clone()));
                }
                let is_gpu = d
                    .info(ocl::core::DeviceInfo::Type)
                    .map(|r| format!("{r:?}").to_uppercase().contains("GPU"))
                    .unwrap_or(false);
                if is_gpu && gpu.is_none() {
                    gpu = Some((p.clone(), d.clone()));
                }
            }
        }
    }
    gpu.or(any).ok_or_else(|| anyhow!("no OpenCL devices found"))
}

pub fn device_name() -> Result<String> {
    let (_p, d) = pick_device()?;
    let name = d.name().unwrap_or_else(|_| "unknown".into());
    Ok(format!("OpenCL: {name}"))
}

fn buf(pro: &ProQue, data: &[f32]) -> Result<Buffer<f32>> {
    Ok(Buffer::<f32>::builder()
        .queue(pro.queue().clone())
        .len(data.len())
        .copy_host_slice(data)
        .build()?)
}

pub fn run(job: &Job) -> Result<Outcome> {
    let (platform, device) = pick_device()?;
    let dev_name = device.name().unwrap_or_else(|_| "unknown".into());
    let src = job
        .source
        .clone()
        .unwrap_or_else(|| builtin_cl(job.kind).to_string());
    let entry = job.entry();
    let n = job.n;

    let pro = ProQue::builder()
        .platform(platform)
        .device(device)
        .src(src)
        .dims(n)
        .build()
        .map_err(|e| anyhow!("OpenCL program build failed: {e}"))?;

    let (first, second) = inputs(job.kind, n);

    let t = std::time::Instant::now();
    let out = match job.kind {
        KernelKind::Saxpy => {
            let x = buf(&pro, &first)?;
            let y = buf(&pro, &second)?;
            let k = pro
                .kernel_builder(entry.as_str())
                .arg(job.a)
                .arg(&x)
                .arg(&y)
                .arg(n as u32)
                .global_work_size(n)
                .build()?;
            unsafe {
                k.enq()?;
            }
            pro.queue().finish()?;
            let mut o = vec![0f32; n];
            y.read(&mut o).enq()?;
            o
        }
        KernelKind::Vadd => {
            let a = buf(&pro, &first)?;
            let b = buf(&pro, &second)?;
            let c = Buffer::<f32>::builder()
                .queue(pro.queue().clone())
                .len(n)
                .build()?;
            let k = pro
                .kernel_builder(entry.as_str())
                .arg(&a)
                .arg(&b)
                .arg(&c)
                .arg(n as u32)
                .global_work_size(n)
                .build()?;
            unsafe {
                k.enq()?;
            }
            pro.queue().finish()?;
            let mut o = vec![0f32; n];
            c.read(&mut o).enq()?;
            o
        }
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;

    Ok(Outcome {
        backend: "opencl",
        device: format!("OpenCL: {dev_name}"),
        kernel: entry,
        n,
        ms,
        checksum: checksum(&out),
        verified: job.verify.then(|| verify(&out, job.kind, n, job.a)),
    })
}
