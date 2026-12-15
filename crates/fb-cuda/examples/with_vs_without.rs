//! "With vs without" — fb-cuda on the Apple GPU vs a CPU baseline, on the three workloads
//! that matter here: matrix multiply (the AI hot path), a small MLP forward pass (an actual
//! model shape), and a CUDA-Q-style quantum circuit (QFT).
//!
//!   cargo run -p fb-cuda --release --example with_vs_without
//!
//! The CPU baselines are multi-threaded (rayon-free, std threads) and compiled at -O3, so
//! this is GPU-vs-a-real-CPU-path, not GPU-vs-strawman.

use fb_cuda::gemm::GemmBackend;
use fb_cuda::quantum::QuantumState;
use fb_cuda::CudaRuntime;
use std::time::Instant;

fn cpu_gemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    // Parallelize over rows with std threads (scoped).
    let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8);
    let chunk = m.div_ceil(nthreads);
    std::thread::scope(|s| {
        for (t, crow) in c.chunks_mut(chunk * n).enumerate() {
            let a = &a;
            let b = &b;
            let row0 = t * chunk;
            s.spawn(move || {
                let rows = crow.len() / n;
                for i in 0..rows {
                    let ar = &a[(row0 + i) * k..(row0 + i) * k + k];
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for p in 0..k {
                            acc += ar[p] * b[p * n + j];
                        }
                        crow[i * n + j] = acc;
                    }
                }
            });
        }
    });
}

fn time_sgemm(rt: &CudaRuntime, backend: GemmBackend, m: usize, n: usize, k: usize, da: u64, db: u64, dc: u64, iters: usize) -> f64 {
    rt.set_gemm_backend(backend);
    rt.sgemm_sync(m, n, k, 1.0, da, db, 0.0, dc).unwrap(); // warmup
    let t = Instant::now();
    for _ in 0..iters {
        rt.sgemm(m, n, k, 1.0, da, db, 0.0, dc).unwrap();
    }
    rt.synchronize().unwrap();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

fn bench_gemm(rt: &CudaRuntime) {
    println!("\n== Matrix multiply (f32)  —  GPU vs ARM CPU (AMX via Accelerate on macOS, NEON on Linux) vs naive CPU ==");
    println!("{:>10}  {:>10}  {:>10}  {:>11}  {:>12}", "size", "GPU ms", "ARM ms", "naive ms", "auto picks");
    for &sz in &[64usize, 128, 256, 512, 1024, 2048, 3072, 4096] {
        let (m, n, k) = (sz, sz, sz);
        let a = vec![0.01f32; m * k];
        let b = vec![0.02f32; k * n];
        let da = rt.malloc(m * k * 4).unwrap();
        let db = rt.malloc(k * n * 4).unwrap();
        let dc = rt.malloc(m * n * 4).unwrap();
        rt.copy_to_device(da, &a).unwrap();
        rt.copy_to_device(db, &b).unwrap();
        rt.copy_to_device(dc, &vec![0f32; m * n]).unwrap();

        let iters = if sz <= 512 { 50 } else { 10 };
        let gpu_ms = time_sgemm(rt, GemmBackend::Gpu, m, n, k, da, db, dc, iters);
        let amx_ms = time_sgemm(rt, GemmBackend::Cpu, m, n, k, da, db, dc, iters);

        let naive_ms = if sz <= 1024 {
            let mut cc = vec![0f32; m * n];
            let t = Instant::now();
            cpu_gemm(m, n, k, &a, &b, &mut cc);
            t.elapsed().as_secs_f64() * 1e3
        } else {
            f64::NAN // too slow to bother
        };

        let pick = if amx_ms <= gpu_ms { "ARM" } else { "GPU" };
        println!("{:>10}  {:>10.3}  {:>10.3}  {:>11.3}  {:>12}", format!("{sz}³"), gpu_ms, amx_ms, naive_ms, pick);
        rt.free(da).unwrap();
        rt.free(db).unwrap();
        rt.free(dc).unwrap();
    }
    rt.set_gemm_backend(GemmBackend::Auto);
}

fn bench_mlp(rt: &CudaRuntime) {
    // A matmul-bound MLP forward pass: X[B×D] through L layers of W[D×D].
    let (batch, dim, layers) = (128usize, 1024usize, 6usize);
    println!("\n== MLP forward (batch {batch}, dim {dim}, {layers} layers)  —  ARM/AMX vs GPU vs naive ==");

    let x = vec![0.01f32; batch * dim];
    let w: Vec<Vec<f32>> = (0..layers).map(|_| vec![0.005f32; dim * dim]).collect();

    // GPU: keep activations on device, ping-pong two buffers, one sync at the end.
    let dx = rt.malloc(batch * dim * 4).unwrap();
    let dy = rt.malloc(batch * dim * 4).unwrap();
    let dw: Vec<_> = w
        .iter()
        .map(|wl| {
            let p = rt.malloc(dim * dim * 4).unwrap();
            rt.copy_to_device(p, wl).unwrap();
            p
        })
        .collect();
    rt.copy_to_device(dx, &x).unwrap();

    let run_chain = |rt: &CudaRuntime, backend: GemmBackend| -> f64 {
        rt.set_gemm_backend(backend);
        rt.sgemm_sync(batch, dim, dim, 1.0, dx, dw[0], 0.0, dy).unwrap(); // warmup
        let iters = 20;
        let t = Instant::now();
        for _ in 0..iters {
            let (mut cur, mut nxt) = (dx, dy);
            for l in 0..layers {
                rt.sgemm(batch, dim, dim, 1.0, cur, dw[l], 0.0, nxt).unwrap();
                std::mem::swap(&mut cur, &mut nxt);
            }
        }
        rt.synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    let amx_ms = run_chain(rt, GemmBackend::Cpu);
    let gpu_ms = run_chain(rt, GemmBackend::Gpu);
    rt.set_gemm_backend(GemmBackend::Auto);

    // naive CPU baseline (no ARM acceleration): the same chain.
    let t = Instant::now();
    let mut cur = x.clone();
    let mut nxt = vec![0f32; batch * dim];
    for l in 0..layers {
        cpu_gemm(batch, dim, dim, &cur, &w[l], &mut nxt);
        std::mem::swap(&mut cur, &mut nxt);
    }
    let naive_ms = t.elapsed().as_secs_f64() * 1e3;

    println!(
        "  ARM/AMX {amx_ms:.3} ms   Metal GPU {gpu_ms:.3} ms   naive CPU {naive_ms:.3} ms",
    );
    println!(
        "  -> AMX is {:.1}x faster than naive CPU and {:.2}x vs the GPU path",
        naive_ms / amx_ms,
        gpu_ms / amx_ms
    );
    rt.free(dx).unwrap();
    rt.free(dy).unwrap();
    for p in dw {
        rt.free(p).unwrap();
    }
}

// ---- CPU statevector QFT, for the quantum comparison ---------------------------------
fn cpu_h(re: &mut [f64], im: &mut [f64], q: u32) {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let bit = 1usize << q;
    let mut i = 0;
    while i < re.len() {
        if i & bit == 0 {
            let j = i | bit;
            let (ar, ai, br, bi) = (re[i], im[i], re[j], im[j]);
            re[i] = (ar + br) * s;
            im[i] = (ai + bi) * s;
            re[j] = (ar - br) * s;
            im[j] = (ai - bi) * s;
        }
        i += 1;
    }
}
fn cpu_cphase(re: &mut [f64], im: &mut [f64], c: u32, t: u32, ang: f64) {
    let (cb, tb) = (1usize << c, 1usize << t);
    let (cs, sn) = (ang.cos(), ang.sin());
    for i in 0..re.len() {
        if i & cb != 0 && i & tb != 0 {
            let (r, m) = (re[i], im[i]);
            re[i] = r * cs - m * sn;
            im[i] = r * sn + m * cs;
        }
    }
}
fn cpu_qft_ms(n: u32) -> f64 {
    let dim = 1usize << n;
    let mut re = vec![0f64; dim];
    let mut im = vec![0f64; dim];
    re[0] = 1.0;
    let t = Instant::now();
    for j in 0..n {
        cpu_h(&mut re, &mut im, j);
        for k in (j + 1)..n {
            let ang = std::f64::consts::PI / (1u64 << (k - j)) as f64;
            cpu_cphase(&mut re, &mut im, k, j, ang);
        }
    }
    t.elapsed().as_secs_f64() * 1e3
}

fn bench_quantum(rt: &std::sync::Arc<CudaRuntime>) {
    println!("\n== CUDA-Q-style QFT (statevector)  —  fb-cuda vs a naive f64 CPU loop ==");
    println!("{:>8}  {:>12}  {:>12}  {:>9}  {:>7}  {}", "qubits", "fb-cuda ms", "naive ms", "speedup", "passes", "engine");
    // Warmup: compile the quantum gate pipeline once so timings below are steady-state.
    {
        let mut w = QuantumState::new(rt, 4).unwrap();
        w.h(0).unwrap();
        w.cphase(1, 0, 0.5).unwrap();
        w.flush().unwrap();
    }
    for &n in &[12u32, 16, 20, 22] {
        let t = Instant::now();
        let mut q = QuantumState::new(rt, n).unwrap();
        for j in 0..n {
            q.h(j).unwrap();
            for k in (j + 1)..n {
                let ang = std::f32::consts::PI / (1u64 << (k - j)) as f32;
                q.cphase(k, j, ang).unwrap();
            }
        }
        q.flush().unwrap();
        let gpu_ms = t.elapsed().as_secs_f64() * 1e3;

        let cpu_ms = cpu_qft_ms(n);
        println!(
            "{:>8}  {:>12.3}  {:>12.3}  {:>8.1}x  {:>7}  {}",
            n,
            gpu_ms,
            cpu_ms,
            cpu_ms / gpu_ms,
            q.stats().sweeps,
            q.engine_name()
        );
    }
}

fn main() -> anyhow::Result<()> {
    let rt = CudaRuntime::new()?;
    println!(
        "device: {}   unified memory: {}   simdgroup GEMM: {}",
        rt.device_name(),
        rt.unified_memory(),
        rt.has_simd_gemm()
    );
    bench_gemm(&rt);
    bench_mlp(&rt);
    bench_quantum(&rt);
    println!("\n(GPU wins grow with size; at tiny sizes CPU can win — launch/compile overhead dominates.)");
    Ok(())
}
