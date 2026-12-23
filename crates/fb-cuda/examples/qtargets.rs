//! Which simulation backends initialize and run a 2-qubit Bell circuit.
use fb_cuda::mps::MpsState;
use fb_cuda::quantum::{Engine, QOptions, QuantumState};
use fb_cuda::CudaRuntime;
fn main() {
    println!("{:<28} {:<10} {}", "backend", "status", "result / note");
    let rt = CudaRuntime::new();
    for (name, eng) in [("statevector cpu (f32)", Engine::Cpu), ("statevector vulkan-gpu (f32)", Engine::Gpu)] {
        let out = (|| -> anyhow::Result<String> {
            let rt = rt.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut q = QuantumState::with_options(rt, 2, QOptions { engine: eng, chunk_bits: None })?;
            q.h(0)?; q.cx(0, 1)?;
            let p = q.probabilities()?;
            Ok(format!("P(00)={:.3} P(11)={:.3}  [{}]", p[0], p[3], q.engine_name()))
        })();
        match out { Ok(s) => println!("{:<28} {:<10} {}", name, "RUNS", s), Err(e) => println!("{:<28} {:<10} {}", name, "FAILED", e) }
    }
    let out = (|| -> anyhow::Result<String> {
        let mut m = MpsState::new(2)?;
        m.h(0)?; m.cx(0, 1)?;
        Ok(format!("P(11)={:.3} <Z0Z1>={:+.3}", m.amplitude(&[1,1])?.norm_sqr(), m.expect_pauli(&[(0,'Z'),(1,'Z')])?))
    })();
    match out { Ok(s) => println!("{:<28} {:<10} {}", "mps (f64)", "RUNS", s), Err(e) => println!("{:<28} {:<10} {}", "mps (f64)", "FAILED", e) }
    println!("{:<28} {:<10} {}", "tensornet (contraction)", "ABSENT", "no full tensor-network contraction backend exists in this tree");
    println!("{:<28} {:<10} {}", "statevector gpu (f64)", "IMPOSSIBLE", "Vulkan shaderFloat64=false on Apple M4 / Honeykrisp");
    println!("{:<28} {:<10} {}", "multi-GPU", "N/A", "one physical GPU (GPU1 is llvmpipe, a CPU software rasterizer)");
}
