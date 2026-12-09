//! Benchmark the Metal SGEMM across sizes. Reports ms/iter and GFLOP/s.
//!   cargo run -p fb-cuda --release --example gemm_bench

use fb_cuda::CudaRuntime;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let rt = CudaRuntime::new()?;
    println!(
        "device: {}   simdgroup-matrix GEMM: {}",
        rt.device_name(),
        rt.has_simd_gemm()
    );
    println!("{:>18}  {:>12}  {:>12}", "size (m=n=k)", "ms/iter", "GFLOP/s");
    for &sz in &[256usize, 512, 1024, 2048] {
        let (m, n, k) = (sz, sz, sz);
        let a = vec![0.01f32; m * k];
        let b = vec![0.02f32; k * n];
        let da = rt.malloc(m * k * 4)?;
        let db = rt.malloc(k * n * 4)?;
        let dc = rt.malloc(m * n * 4)?;
        rt.copy_to_device(da, &a)?;
        rt.copy_to_device(db, &b)?;
        rt.copy_to_device(dc, &vec![0f32; m * n])?;

        rt.sgemm_sync(m, n, k, 1.0, da, db, 0.0, dc)?; // warmup (compiles pipeline)

        let iters = 20;
        let t = Instant::now();
        for _ in 0..iters {
            rt.sgemm(m, n, k, 1.0, da, db, 0.0, dc)?;
        }
        rt.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let gflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / (ms * 1e6);
        println!("{:>18}  {:>12.3}  {:>12.1}", format!("{m}x{n}x{k}"), ms, gflops);

        rt.free(da)?;
        rt.free(db)?;
        rt.free(dc)?;
    }
    Ok(())
}
