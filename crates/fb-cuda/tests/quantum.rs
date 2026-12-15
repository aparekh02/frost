//! CUDA-Q-style quantum kernels: statevector evolution on the Apple GPU.

use fb_cuda::quantum::QuantumState;
use fb_cuda::CudaRuntime;

const EPS: f32 = 1e-5;

#[test]
fn x_gate_flips() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 1).unwrap();
    q.x(0).unwrap();
    let p = q.probabilities().unwrap();
    assert!((p[0] - 0.0).abs() < EPS, "P(0) should be 0, got {}", p[0]);
    assert!((p[1] - 1.0).abs() < EPS, "P(1) should be 1, got {}", p[1]);
}

#[test]
fn hadamard_superposition() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 1).unwrap();
    q.h(0).unwrap();
    let p = q.probabilities().unwrap();
    assert!((p[0] - 0.5).abs() < EPS);
    assert!((p[1] - 0.5).abs() < EPS);
    // <Z> of |+> is 0.
    assert!(q.expect_z(0).unwrap().abs() < EPS);
}

#[test]
fn bell_state() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 2).unwrap();
    q.h(0).unwrap();
    q.cx(0, 1).unwrap();
    let p = q.probabilities().unwrap();
    // (|00> + |11>)/sqrt(2): only indices 0 and 3 populated, each ~0.5.
    assert!((p[0] - 0.5).abs() < EPS, "{p:?}");
    assert!((p[1] - 0.0).abs() < EPS, "{p:?}");
    assert!((p[2] - 0.0).abs() < EPS, "{p:?}");
    assert!((p[3] - 0.5).abs() < EPS, "{p:?}");
}

#[test]
fn ghz_three_qubit() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 3).unwrap();
    q.h(0).unwrap();
    q.cx(0, 1).unwrap();
    q.cx(1, 2).unwrap();
    let p = q.probabilities().unwrap();
    // (|000> + |111>)/sqrt(2): indices 0 and 7.
    for (i, pi) in p.iter().enumerate() {
        let want = if i == 0 || i == 7 { 0.5 } else { 0.0 };
        assert!((pi - want).abs() < EPS, "P({i:03b}) = {pi}, want {want}");
    }
}

#[test]
fn rx_pi_is_x_up_to_phase() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 1).unwrap();
    q.rx(0, std::f32::consts::PI).unwrap();
    let p = q.probabilities().unwrap();
    assert!((p[1] - 1.0).abs() < 1e-4, "RX(pi)|0> should land on |1>, got {p:?}");
}

#[test]
fn expect_z_basis_states() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 1).unwrap();
    assert!((q.expect_z(0).unwrap() - 1.0).abs() < EPS); // |0> -> +1
    q.x(0).unwrap();
    assert!((q.expect_z(0).unwrap() + 1.0).abs() < EPS); // |1> -> -1
}

#[test]
fn sampling_matches_distribution() {
    let rt = CudaRuntime::new().unwrap();
    let mut q = QuantumState::new(&rt, 2).unwrap();
    q.h(0).unwrap();
    q.cx(0, 1).unwrap();
    let counts = q.sample(100_000, 0xC0FFEE).unwrap();
    // Only |00> and |11> occur; each ~50%.
    assert_eq!(counts[1], 0, "|01> should never occur in a Bell state");
    assert_eq!(counts[2], 0, "|10> should never occur in a Bell state");
    let f00 = counts[0] as f64 / 100_000.0;
    let f11 = counts[3] as f64 / 100_000.0;
    assert!((f00 - 0.5).abs() < 0.02, "P(00)~0.5, got {f00}");
    assert!((f11 - 0.5).abs() < 0.02, "P(11)~0.5, got {f11}");
}

#[test]
fn normalization_preserved_over_deep_circuit() {
    // A longer circuit that forces many GPU dispatches; the statevector must stay a unit
    // vector, which checks both correctness and that the serial-dispatch ordering holds.
    let rt = CudaRuntime::new().unwrap();
    let n = 6;
    let mut q = QuantumState::new(&rt, n).unwrap();
    for layer in 0..8 {
        for t in 0..n {
            q.h(t).unwrap();
            q.rz(t, 0.3 * (layer + 1) as f32).unwrap();
        }
        for c in 0..n - 1 {
            q.cx(c, c + 1).unwrap();
        }
    }
    let p = q.probabilities().unwrap();
    let norm: f32 = p.iter().sum();
    assert!((norm - 1.0).abs() < 1e-3, "statevector lost normalization: {norm}");
}

#[test]
fn qft_on_basis_state() {
    // QFT of |0...0> is the uniform superposition (all amplitudes 1/sqrt(2^n)).
    let rt = CudaRuntime::new().unwrap();
    let n = 4u32;
    let mut q = QuantumState::new(&rt, n).unwrap();
    qft(&mut q, n);
    let p = q.probabilities().unwrap();
    let want = 1.0f32 / (1u32 << n) as f32;
    for (i, pi) in p.iter().enumerate() {
        assert!((pi - want).abs() < 1e-4, "QFT uniform amplitude at {i}: {pi} vs {want}");
    }
}

fn qft(q: &mut QuantumState, n: u32) {
    for j in 0..n {
        q.h(j).unwrap();
        for k in (j + 1)..n {
            let angle = std::f32::consts::PI / (1u32 << (k - j)) as f32;
            q.cphase(k, j, angle).unwrap();
        }
    }
}

// ---- Engines, multi-chunk layouts and large states ---------------------------------
//
// The GPU engine and the multi-chunk code paths are checked against the CPU engine (whose
// scheduler and kernels are unit-tested against an f64 reference in `qsim`). Set
// FROST_REQUIRE_GPU=1 on a machine with a working GPU to turn "GPU engine unavailable"
// into a failure instead of a skip.

use fb_cuda::quantum::{Engine, QOptions};
use std::sync::Arc;

fn random_circuit(q: &mut QuantumState, n: u32, len: usize, mut seed: u64) {
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..len {
        let r = next();
        let t = (r % n as u64) as u32;
        let c = ((r >> 8) % n as u64) as u32;
        let a = ((r >> 16) % 6283) as f32 / 1000.0;
        match (r >> 32) % 9 {
            0 => q.h(t),
            1 => q.rx(t, a),
            2 => q.ry(t, a),
            3 => q.rz(t, a),
            4 => q.t(t),
            5 => q.s(t),
            6 if c != t => q.cx(c, t),
            7 if c != t => q.cphase(c, t, a),
            8 if c != t => q.cy(c, t),
            _ => q.y(t),
        }
        .unwrap();
    }
}

fn require_gpu() -> bool {
    std::env::var("FROST_REQUIRE_GPU").is_ok_and(|v| v == "1")
}

fn gpu_state(rt: &Arc<fb_cuda::CudaRuntime>, n: u32, chunk_bits: Option<u32>) -> Option<QuantumState> {
    match QuantumState::with_options(rt, n, QOptions { engine: Engine::Gpu, chunk_bits }) {
        Ok(q) => Some(q),
        Err(e) if !require_gpu() => {
            eprintln!("skipping: GPU engine unavailable ({e:#})");
            None
        }
        Err(e) => panic!("GPU engine required but unavailable: {e:#}"),
    }
}

fn max_diff(a: &[(f32, f32)], b: &[(f32, f32)]) -> f32 {
    // NaN counts as infinitely wrong (f32::max would drop it).
    let d = |x: f32| if x.is_nan() { f32::INFINITY } else { x };
    a.iter().zip(b).map(|(x, y)| d((x.0 - y.0).abs()).max(d((x.1 - y.1).abs()))).fold(0.0, f32::max)
}

#[test]
fn multi_chunk_cpu_matches_single_chunk() {
    let rt = CudaRuntime::new().unwrap();
    for n in [3u32, 7, 12] {
        let mut want = QuantumState::with_options(&rt, n, QOptions { engine: Engine::Cpu, chunk_bits: None }).unwrap();
        random_circuit(&mut want, n, 200, n as u64);
        let want = want.amplitudes().unwrap();
        for k in [1u32, 2, n - 1] {
            let mut q = QuantumState::with_options(&rt, n, QOptions { engine: Engine::Cpu, chunk_bits: Some(k) }).unwrap();
            assert_eq!(q.chunk_bits(), k.min(n));
            random_circuit(&mut q, n, 200, n as u64);
            let d = max_diff(&q.amplitudes().unwrap(), &want);
            assert!(d < 2e-5, "n={n} chunk_bits={k}: max diff {d}");
        }
    }
}

#[test]
fn gpu_engine_matches_cpu_engine() {
    let rt = CudaRuntime::new().unwrap();
    for (n, chunk_bits) in [(1u32, None), (5, None), (9, None), (14, None), (14, Some(10)), (14, Some(2)), (18, Some(15))] {
        let Some(mut g) = gpu_state(&rt, n, chunk_bits) else { return };
        let mut c = QuantumState::with_options(&rt, n, QOptions { engine: Engine::Cpu, chunk_bits }).unwrap();
        for q in [&mut g, &mut c] {
            random_circuit(q, n, 40 * n as usize, 77 + n as u64);
        }
        let d = max_diff(&g.amplitudes().unwrap(), &c.amplitudes().unwrap());
        assert!(d < 5e-5, "n={n} chunk_bits={chunk_bits:?} ({}): GPU vs CPU max diff {d}", g.engine_name());
        assert!((g.norm().unwrap() - 1.0).abs() < 1e-4);
    }
}

#[test]
fn gpu_qft_roundtrip_multi_chunk() {
    let rt = CudaRuntime::new().unwrap();
    let n = 20;
    let Some(mut q) = gpu_state(&rt, n, Some(17)) else { return };
    let x: u64 = 0b1011_0010_1110_0101_0011;
    for b in 0..n {
        if (x >> b) & 1 == 1 {
            q.x(b).unwrap();
        }
    }
    q.qft(false).unwrap();
    let p0 = q.prob_one(0).unwrap();
    assert!((p0 - 0.5).abs() < 1e-5, "QFT of a basis state is uniform: P(q0=1) = {p0}");
    q.qft(true).unwrap();
    let (re, im) = q.amplitude(x).unwrap();
    let p = (re * re + im * im) as f64;
    assert!(p > 0.9999, "QFT then inverse QFT must return |x>: P(x) = {p}");
    let s = q.stats();
    assert!(s.sweeps < s.fused, "tiling should take far fewer sweeps ({}) than gates ({})", s.sweeps, s.fused);
}

#[test]
fn large_state_readouts_without_dense_copies() {
    // 24 qubits: GHZ. Every readout below streams over the chunks; nothing materializes
    // the 2^24-entry vector on the host.
    let rt = CudaRuntime::new().unwrap();
    let n = 24;
    let mut q = QuantumState::new(&rt, n).unwrap();
    q.h(0).unwrap();
    for t in 1..n {
        q.cx(t - 1, t).unwrap();
    }
    assert!((q.norm().unwrap() - 1.0).abs() < 1e-5);
    for t in [0, 11, 23] {
        assert!((q.prob_one(t).unwrap() - 0.5).abs() < 1e-5);
        assert!(q.expect_z_f64(t).unwrap().abs() < 1e-5);
    }
    let m = q.marginal(&[0, 12, 23]).unwrap();
    assert!((m[0] - 0.5).abs() < 1e-5 && (m[7] - 0.5).abs() < 1e-5, "{m:?}");
    let all = (1u64 << n) - 1;
    let shots = q.sample_sparse(10_000, 7).unwrap();
    let total: usize = shots.iter().map(|s| s.1).sum();
    assert_eq!(total, 10_000);
    assert!(shots.iter().all(|&(x, _)| x == 0 || x == all), "GHZ samples only all-0 / all-1");
}

fn thirty_qubits(engine: Engine) {
    // 8 GiB of statevector: needs a 16 GiB machine with most of its memory free.
    let rt = CudaRuntime::new().unwrap();
    let n = 30;
    let mut q = QuantumState::with_options(&rt, n, QOptions { engine, chunk_bits: None }).unwrap();
    eprintln!("30 qubits on {} with {} chunk bits", q.engine_name(), q.chunk_bits());
    let t0 = std::time::Instant::now();
    // GHZ
    q.h(0).unwrap();
    for t in 1..n {
        q.cx(t - 1, t).unwrap();
    }
    let m = q.marginal(&[0, 15, 29]).unwrap();
    assert!((m[0] - 0.5).abs() < 1e-5 && (m[7] - 0.5).abs() < 1e-5, "GHZ marginal {m:?}");
    assert!(q.expect_z_f64(29).unwrap().abs() < 1e-5);
    eprintln!("  GHZ + readouts: {:.1} s", t0.elapsed().as_secs_f64());
    // QFT round trip from a basis state.
    q.reset().unwrap();
    let x: u64 = 0x2BAD_F00D & ((1 << n) - 1);
    for b in 0..n {
        if (x >> b) & 1 == 1 {
            q.x(b).unwrap();
        }
    }
    let t1 = std::time::Instant::now();
    q.qft(false).unwrap();
    for t in [0, 29] {
        assert!((q.prob_one(t).unwrap() - 0.5).abs() < 1e-5);
    }
    q.qft(true).unwrap();
    let (re, im) = q.amplitude(x).unwrap();
    let p = (re * re + im * im) as f64 / q.norm().unwrap();
    assert!(p > 0.9999, "30-qubit QFT round trip: P(x) = {p}");
    let s = q.stats();
    eprintln!(
        "  QFT + inverse: {:.1} s, {} gates -> {} fused -> {} memory sweeps; |norm-1| = {:.1e}",
        t1.elapsed().as_secs_f64(),
        s.gates,
        s.fused,
        s.sweeps,
        (q.norm().unwrap() - 1.0).abs()
    );
}

#[test]
#[ignore = "8 GiB statevector; run with --ignored on a 16 GiB machine"]
fn thirty_qubits_auto_engine() {
    thirty_qubits(Engine::Auto);
}

#[test]
#[ignore = "8 GiB statevector; run with --ignored on a 16 GiB machine"]
fn thirty_qubits_cpu_engine() {
    thirty_qubits(Engine::Cpu);
}
