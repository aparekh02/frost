//! CUDA-Q-style quantum kernels on Apple Silicon: a GHZ state and a QFT round trip on a
//! register of any size up to 30 qubits (8 GiB of statevector).
//!
//!     cargo run -p fb-cuda --release --example quantum_ghz            # 24 qubits
//!     cargo run -p fb-cuda --release --example quantum_ghz -- 30      # needs ~9 GiB free
//!     FROST_Q_ENGINE=cpu cargo run -p fb-cuda --release --example quantum_ghz -- 26
//!
//! Every readout here streams over the statevector; nothing copies 2^n amplitudes out.

use fb_cuda::quantum::QuantumState;
use fb_cuda::CudaRuntime;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let n: u32 = std::env::args().nth(1).map(|a| a.parse()).transpose()?.unwrap_or(24);
    let rt = CudaRuntime::new()?;
    println!("device: {}", rt.device_name());

    // --- GHZ state on 3 qubits: (|000> + |111>)/sqrt(2) ---
    let mut q = QuantumState::new(&rt, 3)?;
    q.h(0)?;
    q.cx(0, 1)?;
    q.cx(1, 2)?;
    println!("\nGHZ(3), 10,000 shots on {}:", q.engine_name());
    for (i, c) in q.sample(10_000, 42)?.iter().enumerate() {
        if *c > 0 {
            println!("  |{i:03b}> : {c}");
        }
    }
    drop(q);

    // --- The big register ---
    let gib = (8u64 << n) as f64 / (1u64 << 30) as f64;
    let t = Instant::now();
    let mut q = QuantumState::new(&rt, n)?;
    println!(
        "\n{n} qubits: {gib:.2} GiB statevector in {} chunk(s) of 2^{} amplitudes, engine: {}  (alloc {:.2} s)",
        1u64 << (n - q.chunk_bits()),
        q.chunk_bits(),
        q.engine_name(),
        t.elapsed().as_secs_f64()
    );

    let t = Instant::now();
    q.h(0)?;
    for i in 1..n {
        q.cx(i - 1, i)?;
    }
    let m = q.marginal(&[0, n / 2, n - 1])?;
    println!(
        "GHZ({n}): P(000)={:.6} P(111)={:.6} <Z_{}>={:+.2e}  ({:.2} s)",
        m[0],
        m[7],
        n - 1,
        q.expect_z_f64(n - 1)?,
        t.elapsed().as_secs_f64()
    );
    let shots = q.sample_sparse(1000, 7)?;
    let summary: Vec<String> = shots.iter().map(|(x, c)| format!("{}x{c}", if *x == 0 { "0…0" } else { "1…1" })).collect();
    println!("  1000 shots: {}", summary.join(", "));

    q.reset()?;
    let x: u64 = 0x2BAD_F00D & ((1u64 << n) - 1);
    for b in 0..n {
        if (x >> b) & 1 == 1 {
            q.x(b)?;
        }
    }
    q.flush()?; // count only the QFT gates below
    let before = q.stats();
    let t = Instant::now();
    q.qft(false)?;
    q.flush()?;
    let fwd = t.elapsed().as_secs_f64();
    q.qft(true)?;
    let (re, im) = q.amplitude(x)?;
    let total = t.elapsed().as_secs_f64();
    let s = q.stats();
    println!(
        "QFT then inverse QFT from |{x:#x}>: P(x) = {:.8}, |norm-1| = {:.1e}",
        (re * re + im * im) as f64,
        (q.norm()? - 1.0).abs()
    );
    println!(
        "  {} gates -> {} after fusion -> {} passes over memory; QFT {fwd:.2} s, round trip {total:.2} s",
        s.gates - before.gates,
        s.fused - before.fused,
        s.sweeps - before.sweeps
    );
    Ok(())
}
