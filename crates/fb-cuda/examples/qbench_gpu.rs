//! Scratch: Vulkan-GPU statevector Toffoli throughput (CCX decomposed to 6 CX + 7 1q),
//! and MPS gate rate vs bond dimension.
use fb_cuda::mps::{MpsOptions, MpsState};
use fb_cuda::quantum::{Engine, QOptions, QuantumState};
use fb_cuda::CudaRuntime;
use std::time::Instant;

fn ccx_sv(q: &mut QuantumState, a: u32, b: u32, c: u32) -> anyhow::Result<()> {
    q.h(c)?;
    q.cx(b, c)?; q.tdg(c)?; q.cx(a, c)?; q.t(c)?;
    q.cx(b, c)?; q.tdg(c)?; q.cx(a, c)?; q.t(b)?; q.t(c)?;
    q.h(c)?;
    q.cx(a, b)?; q.t(a)?; q.tdg(b)?; q.cx(a, b)
}

fn main() -> anyhow::Result<()> {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if which == "gpu" || which == "all" {
        let rt = CudaRuntime::new()?;
        println!("device: {}", rt.device_name());
        println!("\nVulkan GPU statevector, CCX decomposed (6 CX + 7 single-qubit), complex64");
        println!("   n |     GiB |   Toffoli/s | per-gate | engine");
        for n in [12u32, 16, 20, 24, 26, 28] {
            let r = QuantumState::with_options(&rt, n, QOptions { engine: Engine::Gpu, chunk_bits: None });
            let mut q = match r { Ok(q) => q, Err(e) => { println!("  {n:>2} | skipped: {}", e.to_string().lines().next().unwrap()); continue; } };
            let reps = if n <= 20 { 200 } else { 30 };
            ccx_sv(&mut q, 0, 1, n / 2)?; q.norm()?;
            let t = Instant::now();
            for r in 0..reps { let c = ((r as u32 * 7) % (n - 2)) + 2; ccx_sv(&mut q, 0, 1, c)?; }
            q.norm()?;   // force the stream to flush
            let el = t.elapsed().as_secs_f64();
            println!("  {n:>2} | {:>7.3} | {:>11.3e} | {:>7.3} ms | {}",
                     (8u64 << n) as f64 / (1u64<<30) as f64, reps as f64 / el, el / reps as f64 * 1e3, q.engine_name());
        }
    }
    if which == "mps" || which == "all" {
        println!("\nMPS: gate rate vs bond dimension (neighbour CX, n=64 qubits)");
        println!("  target chi | actual chi |   gates/s | per-gate | tensors");
        for s in [2u32, 4, 6, 8, 10] {
            let opt = MpsOptions { max_bond: 1 << 16, cutoff: 1e-14, memory_budget: 5 << 30, ..Default::default() };
            let mut q = MpsState::with_options(64, opt)?;
            for i in 0..s as usize { q.h(i)?; }
            for i in 0..32 { q.cx(i, 32 + ((i + 7) % 32))?; }
            let chi = *q.bond_dims()?.iter().max().unwrap();
            let reps = if chi <= 64 { 300 } else if chi <= 256 { 30 } else { 6 };
            let t = Instant::now();
            for r in 0..reps { let i = 20 + (r % 8); q.cx(i, i + 1)?; }
            q.bond_dims()?;
            let el = t.elapsed().as_secs_f64();
            let st = q.stats()?;
            println!("  {:>10} | {:>10} | {:>9.3} | {:>7.2} ms | {:.1} MiB",
                     1usize << s, chi, reps as f64 / el, el / reps as f64 * 1e3, st.bytes as f64 / 1048576.0);
        }
    }
    Ok(())
}
