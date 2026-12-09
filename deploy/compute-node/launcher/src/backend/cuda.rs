//! CUDA backend — real NVIDIA execution via cudarc. Kernels are CUDA C (the built-ins in
//! kernels/*.cu, or a custom `--source`), compiled to PTX at runtime with nvrtc, then
//! launched on device 0. Requires an NVIDIA GPU + driver at runtime (dynamic-loading means
//! the binary itself builds without CUDA present).

use super::*;
use anyhow::{anyhow, Result};
use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;

pub fn device_name() -> Result<String> {
    let dev = CudaDevice::new(0)?;
    Ok(format!("CUDA device {}", dev.ordinal()))
}

pub fn run(job: &Job) -> Result<Outcome> {
    let dev = CudaDevice::new(0)?;
    let dev_ordinal = dev.ordinal();
    let src = job
        .source
        .clone()
        .unwrap_or_else(|| builtin_cu(job.kind).to_string());
    let entry = job.entry();
    let n = job.n;

    let ptx = compile_ptx(src.as_str()).map_err(|e| anyhow!("nvrtc compile failed: {e}"))?;
    // cudarc stores function names as &'static str; leak the runtime name (one small, bounded
    // leak per launcher invocation — this is a short-lived CLI/one-shot job runner).
    let entry_static: &'static str = Box::leak(entry.clone().into_boxed_str());
    dev.load_ptx(ptx, "fbmod", &[entry_static])?;
    let f = dev
        .get_func("fbmod", entry_static)
        .ok_or_else(|| anyhow!("kernel '{entry}' not found in compiled module"))?;

    let (first, second) = inputs(job.kind, n);
    let cfg = LaunchConfig::for_num_elems(n as u32);

    let t = std::time::Instant::now();
    let out = match job.kind {
        KernelKind::Saxpy => {
            let x = dev.htod_sync_copy(&first)?;
            let mut y = dev.htod_sync_copy(&second)?;
            unsafe {
                f.launch(cfg, (job.a, &x, &mut y, n as u32))?;
            }
            dev.dtoh_sync_copy(&y)?
        }
        KernelKind::Vadd => {
            let a = dev.htod_sync_copy(&first)?;
            let b = dev.htod_sync_copy(&second)?;
            let mut c = dev.alloc_zeros::<f32>(n)?;
            unsafe {
                f.launch(cfg, (&a, &b, &mut c, n as u32))?;
            }
            dev.dtoh_sync_copy(&c)?
        }
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;

    Ok(Outcome {
        backend: "cuda",
        device: format!("CUDA device {dev_ordinal}"),
        kernel: entry,
        n,
        ms,
        checksum: checksum(&out),
        verified: job.verify.then(|| verify(&out, job.kind, n, job.a)),
    })
}
