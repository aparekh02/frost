//! Matrix-product-state simulation of very wide, shallow circuits (`fb_cuda::mps`).
//!
//!     cargo run -p fb-cuda --release --example mps_bench -- ghz   500000
//!     cargo run -p fb-cuda --release --example mps_bench -- brick 100000 4 [max_bond]
//!     cargo run -p fb-cuda --release --example mps_bench -- ising 100000 20 [dt] [max_bond]
//!     cargo run -p fb-cuda --release --example mps_bench -- check 24 6
//!
//! * `ghz N`: H then a CX chain. χ = 2.
//! * `brick N D`: random one-qubit rotations, then D brickwork layers of CX gates
//!   dressed with random rotations. Exact up to χ = 2^⌈D/2⌉, then truncated at max_bond
//!   (default 64).
//! * `ising N S`: S Trotter steps of the transverse-field Ising chain (`Rzz(2·dt)` on
//!   every bond, then `Rx(2·h·dt)`, with h = 1). A low-entanglement quench.
//! * `check N D`: the same brickwork on N ≤ 26 qubits, checked qubit by qubit against
//!   the dense statevector engine (`fb_cuda::quantum`).

use fb_cuda::mps::{MpsOptions, MpsState};
use fb_cuda::qsim::SplitMix64;
use std::time::Instant;

fn arg<T: std::str::FromStr>(i: usize, default: T) -> T {
    std::env::args().nth(i).and_then(|a| a.parse().ok()).unwrap_or(default)
}

fn brick(q: &mut MpsState, n: usize, depth: usize, seed: u64) -> anyhow::Result<()> {
    let mut rng = SplitMix64::new(seed);
    let rot = |q: &mut MpsState, i: usize, rng: &mut SplitMix64| -> anyhow::Result<()> {
        q.rz(i, rng.next_f64() * 6.283)?;
        q.ry(i, rng.next_f64() * 3.1416)?;
        q.rz(i, rng.next_f64() * 6.283)
    };
    for i in 0..n {
        rot(q, i, &mut rng)?;
    }
    for layer in 0..depth {
        for i in (layer % 2..n - 1).step_by(2) {
            q.cx(i, i + 1)?;
            rot(q, i, &mut rng)?;
            rot(q, i + 1, &mut rng)?;
        }
    }
    Ok(())
}

fn report(q: &mut MpsState, t_build: f64) -> anyhow::Result<()> {
    let n = q.num_qubits();
    let t = Instant::now();
    let st = q.stats()?;
    let t_run = t.elapsed().as_secs_f64();
    println!(
        "  evolved in {:.2} s (queue {:.2} s): {} gates, {} neighbour updates in {} moments, {} threads",
        t_run,
        t_build,
        st.gates,
        st.two_site_updates,
        st.moments,
        q.options().threads
    );
    println!(
        "  max χ {}, tensors {:.1} MiB, truncations {}, discarded {:.2e}, fidelity estimate {:.6}",
        st.max_bond,
        st.bytes as f64 / (1u64 << 20) as f64,
        st.truncations,
        st.discarded_weight,
        st.fidelity_estimate
    );
    let t = Instant::now();
    let z = q.expect_z(n / 2)?;
    let t_first = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let zz = q.expect_pauli(&[(n / 2 - 1, 'Z'), (n / 2, 'Z')])?;
    let s = q.entropy(n / 2 - 1)?;
    println!(
        "  <Z_{}> = {:+.6}, <Z Z> (middle bond) = {:+.6}, entropy {:.3} bits  ({:.3} s first readout{}, {:.4} s next)",
        n / 2,
        z,
        zz,
        s,
        t_first,
        if st.truncations > 0 { ", incl. canonicalize" } else { "" },
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let shots = 100;
    let samples = q.sample(shots, 1)?;
    let ones: f64 = samples.iter().map(|s| s.iter().map(|w| w.count_ones() as f64).sum::<f64>()).sum::<f64>() / shots as f64;
    println!(
        "  {shots} shots of all {n} qubits in {:.2} s (mean ones per shot {:.0})",
        t.elapsed().as_secs_f64(),
        ones
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "brick".into());
    let mut opt = MpsOptions::default();
    match mode.as_str() {
        "ghz" => {
            let n: usize = arg(2, 500_000);
            println!("GHZ on {n} qubits");
            let mut q = MpsState::with_options(n, opt)?;
            let t = Instant::now();
            q.h(0)?;
            for i in 0..n - 1 {
                q.cx(i, i + 1)?;
            }
            let tb = t.elapsed().as_secs_f64();
            report(&mut q, tb)?;
            println!("  <Z_0 Z_{}> = {:+.6}", n - 1, q.expect_pauli(&[(0, 'Z'), (n - 1, 'Z')])?);
        }
        "brick" => {
            let n: usize = arg(2, 100_000);
            let d: usize = arg(3, 4);
            opt.max_bond = arg(4, opt.max_bond);
            println!("random brickwork, {n} qubits, depth {d}, max_bond {}", opt.max_bond);
            let mut q = MpsState::with_options(n, opt)?;
            let t = Instant::now();
            brick(&mut q, n, d, 7)?;
            let tb = t.elapsed().as_secs_f64();
            report(&mut q, tb)?;
        }
        "ising" => {
            let n: usize = arg(2, 100_000);
            let steps: usize = arg(3, 20);
            let dt: f64 = arg(4, 0.05);
            opt.max_bond = arg(5, opt.max_bond);
            println!("transverse-field Ising quench, {n} qubits, {steps} Trotter steps, dt {dt}, max_bond {}", opt.max_bond);
            let mut q = MpsState::with_options(n, opt)?;
            let t = Instant::now();
            for _ in 0..steps {
                for i in (0..n - 1).step_by(2) {
                    q.rzz(i, i + 1, 2.0 * dt)?;
                }
                for i in (1..n - 1).step_by(2) {
                    q.rzz(i, i + 1, 2.0 * dt)?;
                }
                for i in 0..n {
                    q.rx(i, 2.0 * dt)?;
                }
            }
            let tb = t.elapsed().as_secs_f64();
            report(&mut q, tb)?;
        }
        "check" => {
            use fb_cuda::quantum::{Engine, QOptions, QuantumState};
            let n: usize = arg(2, 20);
            let d: usize = arg(3, 6);
            opt.max_bond = 1 << 13;
            opt.cutoff = 0.0;
            let mut m = MpsState::with_options(n, opt)?;
            brick(&mut m, n, d, 11)?;
            let rt = fb_cuda::CudaRuntime::new()?;
            let mut sv = QuantumState::with_options(&rt, n as u32, QOptions { engine: Engine::Auto, chunk_bits: None })?;
            // Same circuit on the statevector.
            let mut rng = SplitMix64::new(11);
            let rot = |s: &mut QuantumState, i: u32, rng: &mut SplitMix64| -> anyhow::Result<()> {
                s.rz(i, (rng.next_f64() * 6.283) as f32)?;
                s.ry(i, (rng.next_f64() * 3.1416) as f32)?;
                s.rz(i, (rng.next_f64() * 6.283) as f32)
            };
            for i in 0..n as u32 {
                rot(&mut sv, i, &mut rng)?;
            }
            for layer in 0..d {
                for i in (layer % 2..n - 1).step_by(2) {
                    sv.cx(i as u32, i as u32 + 1)?;
                    rot(&mut sv, i as u32, &mut rng)?;
                    rot(&mut sv, i as u32 + 1, &mut rng)?;
                }
            }
            let mut worst: f64 = 0.0;
            for i in 0..n {
                worst = worst.max((m.expect_z(i)? - sv.expect_z_f64(i as u32)?).abs());
            }
            let st = m.stats()?;
            println!(
                "check {n} qubits, depth {d}: statevector engine {}, MPS max χ {}; max |Δ<Z_i>| = {worst:.2e}",
                sv.engine_name(),
                st.max_bond
            );
            // The statevector runs in f32 and takes f32 angles.
            anyhow::ensure!(worst < 1e-4, "MPS and statevector disagree");
        }
        m => anyhow::bail!("unknown mode {m}: ghz | brick | ising | check"),
    }
    Ok(())
}
