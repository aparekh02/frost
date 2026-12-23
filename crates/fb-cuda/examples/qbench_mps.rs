//! Scratch: MPS gate rate vs bond dimension, with only near-neighbour gates
//! (so routing SWAPs do not pollute the measurement).
use fb_cuda::mps::{MpsOptions, MpsState};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("MPS gate rate vs bond dimension (n=64 qubits, near-neighbour CX only)");
    println!("     chi |   gates/s |   per-gate | tensors MiB | build s");
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for s in [2u32, 4, 6, 8, 10] {
        let opt = MpsOptions { max_bond: 1 << 16, cutoff: 1e-14, memory_budget: 7 << 30, ..Default::default() };
        let mut q = MpsState::with_options(64, opt)?;
        let tb = Instant::now();
        // Entangle s qubits with their partners s sites away -> bond chi = 2^s in the middle.
        for i in 0..s as usize { q.h(i)?; }
        for i in 0..s as usize { q.cx(i, i + s as usize)?; }
        let chi = *q.bond_dims()?.iter().max().unwrap();
        let build = tb.elapsed().as_secs_f64();
        let reps = if chi <= 64 { 2000 } else if chi <= 256 { 100 } else { 8 };
        let t = Instant::now();
        for r in 0..reps { let i = (s as usize) + (r % 3); q.cx(i, i + 1)?; }
        q.bond_dims()?;
        let el = t.elapsed().as_secs_f64();
        let st = q.stats()?;
        let rate = reps as f64 / el;
        println!("  {chi:>6} | {rate:>9.3} | {:>8.3} ms | {:>11.1} | {build:>7.2}",
                 el / reps as f64 * 1e3, st.bytes as f64 / 1048576.0);
        pts.push((chi as f64, rate));
    }
    // Log-log slope between consecutive measured points.
    println!("\n  measured scaling exponent (rate ~ chi^-p), consecutive pairs:");
    for w in pts.windows(2) {
        let p = (w[0].1 / w[1].1).ln() / (w[1].0 / w[0].0).ln();
        println!("    chi {:>5} -> {:>5} : p = {:.2}", w[0].0, w[1].0, p);
    }
    Ok(())
}
