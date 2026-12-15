//! cuda-quantum — a capsule workload that does CUDA + quantum + Rust in one process.
//!
//! This is the unified-compute capsule: macOS owns the GPU (Metal), fb-cuda provides the
//! CUDA-compatible classical path AND the CUDA-Q-style quantum statevector simulator, and
//! this binary runs them. frostd launches it inside a Seatbelt sandbox — the "low-level
//! container, directly on the OS" — so the whole thing is: macOS at the bottom, an
//! OS-native container above, running CUDA + quantum + Rust natively on Apple Silicon.
//!
//! Standalone:  cargo run -p workloads --bin cuda-quantum -- --n 1048576 --qubits 4 --shots 2000
//! As a capsule: launched by frostd from a manifest (see capsules/cuda-quantum.toml).

use fb_cuda::quantum::QuantumState;
use fb_cuda::{Arg, CudaRuntime};

// A verbatim CUDA-C kernel; fb-cuda translates it to Metal and runs it on the Apple GPU.
const VADD_CU: &str = concat!(
    "extern \"C\" __global__ void vadd(const float* a, const float* b, float* c, int n){\n",
    "  int i = blockIdx.x*blockDim.x + threadIdx.x;\n",
    "  if (i < n) c[i] = a[i] + b[i];\n",
    "}\n"
);

fn main() -> anyhow::Result<()> {
    let n: usize = workloads::arg("--n", 1 << 20);
    let qubits: u32 = workloads::arg("--qubits", 4);
    let shots: usize = workloads::arg("--shots", 2000);
    let seed: u64 = workloads::arg("--seed", 0xC0FFEE);

    let rt = CudaRuntime::new()?;

    // -------------------------------------------------------------- CUDA classical path
    let module = rt.load_cuda_source(VADD_CU)?;
    let vadd = module.function("vadd")?;

    let bytes = n * std::mem::size_of::<f32>();
    let da = rt.malloc(bytes)?;
    let db = rt.malloc(bytes)?;
    let dc = rt.malloc(bytes)?;

    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (2 * i) as f32).collect();
    rt.copy_to_device(da, &a)?;
    rt.copy_to_device(db, &b)?;

    let block = [256u32, 1, 1];
    let grid = [((n as u32) + block[0] - 1) / block[0], 1, 1];
    let t_cuda = std::time::Instant::now();
    vadd.launch_sync(
        grid,
        block,
        &[Arg::Ptr(da), Arg::Ptr(db), Arg::Ptr(dc), Arg::scalar(n as i32)],
    )?;
    let cuda_ms = t_cuda.elapsed().as_secs_f64() * 1e3;

    let mut c = vec![0f32; n];
    rt.copy_from_device(&mut c, dc)?;
    // Spot-check against the Rust reference (c[i] == 3*i).
    let cuda_ok = c.iter().enumerate().take(4096).all(|(i, &v)| (v - 3.0 * i as f32).abs() <= 1e-3);
    rt.free(da).ok();
    rt.free(db).ok();
    rt.free(dc).ok();

    // -------------------------------------------------------------- CUDA matmul (cuBLAS-class)
    let gm: usize = workloads::arg("--gemm", 512);
    let am = rt.malloc(gm * gm * 4)?;
    let bm = rt.malloc(gm * gm * 4)?;
    let cm = rt.malloc(gm * gm * 4)?;
    rt.copy_to_device(am, &vec![0.01f32; gm * gm])?;
    rt.copy_to_device(bm, &vec![0.02f32; gm * gm])?;
    rt.copy_to_device(cm, &vec![0f32; gm * gm])?;
    rt.sgemm_sync(gm, gm, gm, 1.0, am, bm, 0.0, cm)?; // warmup (compiles the GEMM pipeline)
    let iters = 10;
    let t_gemm = std::time::Instant::now();
    for _ in 0..iters {
        rt.sgemm(gm, gm, gm, 1.0, am, bm, 0.0, cm)?;
    }
    rt.synchronize()?;
    let gemm_ms = t_gemm.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let gflops = 2.0 * (gm as f64).powi(3) / (gemm_ms * 1e6);
    let mut c0 = vec![0f32; 1];
    rt.copy_from_device(&mut c0, cm)?; // C[0] = sum_k 0.01*0.02 = gm*0.0002
    let gemm_ok = (c0[0] - gm as f32 * 0.0002).abs() <= 1e-2 * gm as f32 * 0.0002 + 1e-3;
    let gemm_simd = rt.has_simd_gemm();
    rt.free(am).ok();
    rt.free(bm).ok();
    rt.free(cm).ok();

    // -------------------------------------------------------------- quantum path (GHZ_n)
    let mut q = QuantumState::new(&rt, qubits)?;
    q.h(0)?;
    for target in 1..qubits {
        q.cx(0, target)?;
    }
    let t_q = std::time::Instant::now();
    // Sparse histogram (outcome, count): works for any register size up to 30 qubits.
    let counts = q.sample_sparse(shots, seed)?;
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    let all_ones = (1u64 << qubits) - 1;
    let count_of = |x: u64| counts.iter().filter(|c| c.0 == x).map(|c| c.1).sum::<usize>() as u32;
    let ghz_zero = count_of(0);
    let ghz_ones = count_of(all_ones);
    let ghz_other = shots as u32 - ghz_zero - ghz_ones;
    // A good GHZ state collapses only to |0..0> or |1..1>.
    let ghz_ok = ghz_other == 0;

    workloads::result(serde_json::json!({
        "cuda_quantum": true,
        "device": rt.device_name(),
        "unified_memory": rt.unified_memory(),
        "cuda": {"kernel": "vadd", "n": n, "ok": cuda_ok, "ms": cuda_ms},
        "gemm": {"size": gm, "ok": gemm_ok, "ms": gemm_ms, "gflops": gflops, "simd": gemm_simd},
        "quantum": {
            "circuit": "ghz",
            "qubits": qubits,
            "shots": shots,
            "zero": ghz_zero,
            "ones": ghz_ones,
            "other": ghz_other,
            "ok": ghz_ok,
            "ms": q_ms,
            "engine": q.engine_name(),
        },
    }));
    Ok(())
}
