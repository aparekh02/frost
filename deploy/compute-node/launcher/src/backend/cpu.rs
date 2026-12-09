//! CPU backend — always available, and the reference every GPU backend is checked against.
//! Custom GPU kernel sources don't apply here; the CPU runs the built-in math for `kind`.

use super::*;
use rayon::prelude::*;

pub fn device_name() -> String {
    format!("CPU ({} rayon threads)", rayon::current_num_threads())
}

pub fn run(job: &Job) -> Result<Outcome> {
    if job.source.is_some() {
        anyhow::bail!("the cpu backend runs built-in kernels only (custom source is for opencl/cuda)");
    }
    let (x, y) = inputs(job.kind, job.n);
    let t = std::time::Instant::now();
    let out = match job.kind {
        KernelKind::Saxpy => {
            let a = job.a;
            let mut y = y;
            y.par_iter_mut().zip(x.par_iter()).for_each(|(yi, &xi)| *yi = a * xi + *yi);
            y
        }
        KernelKind::Vadd => {
            let mut c = vec![0f32; job.n];
            c.par_iter_mut()
                .zip(x.par_iter().zip(y.par_iter()))
                .for_each(|(ci, (&ai, &bi))| *ci = ai + bi);
            c
        }
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;
    Ok(Outcome {
        backend: "cpu",
        device: device_name(),
        kernel: job.entry(),
        n: job.n,
        ms,
        checksum: checksum(&out),
        verified: job.verify.then(|| verify(&out, job.kind, job.n, job.a)),
    })
}
