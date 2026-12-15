//! Neural-network ops: every op on the GPU backend is checked against the CPU backend
//! (itself unit-tested against straightforward math in `nn::tests`), on the same unified
//! memory. FROST_REQUIRE_GPU=1 turns "GPU kernels unavailable" into a failure.

use fb_cuda::nn::{Activation, Nn, NnBackend};
use fb_cuda::{CudaRuntime, DevicePtr};
use std::sync::Arc;

struct Bufs {
    rt: Arc<CudaRuntime>,
    ptrs: Vec<DevicePtr>,
}

impl Bufs {
    fn new(rt: &Arc<CudaRuntime>) -> Bufs {
        Bufs { rt: rt.clone(), ptrs: Vec::new() }
    }
    fn put(&mut self, v: &[f32]) -> DevicePtr {
        let p = self.rt.malloc(v.len().max(1) * 4).unwrap();
        self.rt.copy_to_device(p, v).unwrap();
        self.ptrs.push(p);
        p
    }
    fn zeros(&mut self, n: usize) -> DevicePtr {
        self.put(&vec![0f32; n])
    }
    fn get(&self, p: DevicePtr, n: usize) -> Vec<f32> {
        self.rt.synchronize().unwrap();
        let mut v = vec![0f32; n];
        self.rt.copy_from_device(&mut v, p).unwrap();
        v
    }
}

impl Drop for Bufs {
    fn drop(&mut self) {
        let _ = self.rt.synchronize();
        for p in self.ptrs.drain(..) {
            let _ = self.rt.free(p);
        }
    }
}

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0f32;
    for (g, w) in got.iter().zip(want) {
        let e = (g - w).abs() / (1.0 + w.abs());
        let e = if e.is_nan() { f32::INFINITY } else { e };
        worst = worst.max(e);
    }
    assert!(worst < tol, "{what}: max relative error {worst} (tolerance {tol})");
}

fn gpu_nn(rt: &Arc<CudaRuntime>) -> Option<Nn> {
    match Nn::with_backend(rt, NnBackend::Gpu) {
        Ok(n) => Some(n),
        Err(e) if std::env::var("FROST_REQUIRE_GPU").is_ok_and(|v| v == "1") => panic!("GPU nn kernels required: {e:#}"),
        Err(e) => {
            eprintln!("skipping: GPU nn kernels unavailable ({e:#})");
            None
        }
    }
}

/// Run `f` on both backends over fresh copies of `inputs`; compare the buffers listed in
/// `outputs` (index into inputs, length).
fn both(inputs: &[Vec<f32>], outputs: &[(usize, usize)], tol: f32, what: &str, f: &dyn Fn(&Nn, &[DevicePtr]) -> anyhow::Result<()>) {
    let rt = CudaRuntime::new().unwrap();
    let Some(gpu) = gpu_nn(&rt) else { return };
    let cpu = Nn::with_backend(&rt, NnBackend::Cpu).unwrap();
    let run = |nn: &Nn| {
        let mut b = Bufs::new(&rt);
        let ptrs: Vec<DevicePtr> = inputs.iter().map(|v| b.put(v)).collect();
        f(nn, &ptrs).unwrap();
        outputs.iter().map(|&(i, n)| b.get(ptrs[i], n)).collect::<Vec<_>>()
    };
    let (g, c) = (run(&gpu), run(&cpu));
    for (k, (gv, cv)) in g.iter().zip(&c).enumerate() {
        assert_close(gv, cv, tol, &format!("{what} (output {k})"));
    }
}

#[test]
fn cpu_backend_linear_matches_naive() {
    // Runs everywhere (no GPU needed): the public API on the CPU backend.
    let rt = CudaRuntime::new().unwrap();
    let nn = Nn::with_backend(&rt, NnBackend::Cpu).unwrap();
    let (m, n, k) = (7, 9, 5);
    let (x, w, bias) = (data(m * k, 1), data(k * n, 2), data(n, 3));
    let mut b = Bufs::new(&rt);
    let (px, pw, pb, py) = (b.put(&x), b.put(&w), b.put(&bias), b.zeros(m * n));
    nn.linear(px, pw, Some(pb), py, m, n, k, Activation::Relu).unwrap();
    let got = b.get(py, m * n);
    for i in 0..m {
        for j in 0..n {
            let v: f32 = (0..k).map(|t| x[i * k + t] * w[t * n + j]).sum::<f32>() + bias[j];
            assert!((got[i * n + j] - v.max(0.0)).abs() < 1e-5);
        }
    }
    nn.linear_acc(px, pw, None, py, m, n, k).unwrap();
    let acc = b.get(py, m * n);
    let v: f32 = (0..k).map(|t| x[t] * w[t * n]).sum();
    assert!((acc[0] - (got[0] + v)).abs() < 1e-5);
}

#[test]
fn linear_with_fused_epilogue() {
    for &(m, n, k) in &[(1usize, 1usize, 1usize), (3, 70, 33), (130, 129, 64), (300, 260, 257)] {
        for act in [Activation::None, Activation::Relu, Activation::Gelu, Activation::Silu] {
            let ins = vec![data(m * k, 1), data(k * n, 2), data(n, 3), vec![0.0; m * n], data(m * n, 4)];
            both(&ins, &[(3, m * n), (4, m * n)], 1e-4, &format!("linear {m}x{n}x{k} {act:?}"), &|nn, p| {
                nn.linear(p[0], p[1], Some(p[2]), p[3], m, n, k, act)?;
                nn.linear_acc(p[0], p[1], Some(p[2]), p[4], m, n, k) // residual into p[4]
            });
        }
    }
}

#[test]
fn elementwise_ops() {
    let n = 100_003;
    let ins = vec![data(n, 5), data(n, 6), vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], data(n, 7)];
    both(&ins, &[(2, n), (3, n), (4, n), (5, n), (6, n)], 1e-5, "elementwise", &|nn, p| {
        nn.add(p[0], p[1], p[2], n)?;
        nn.mul(p[0], p[1], p[3], n)?;
        nn.swiglu(p[0], p[1], p[4], n)?;
        nn.act(p[0], p[5], n, Activation::Gelu)?;
        nn.act(p[6], p[6], n, Activation::Silu) // in place
    });
    let (rows, cols) = (37, 129);
    let ins = vec![data(rows * cols, 8), data(cols, 9), vec![0.0; rows * cols]];
    both(&ins, &[(2, rows * cols)], 1e-5, "bias_act", &|nn, p| nn.bias_act(p[0], p[1], p[2], rows, cols, Activation::Gelu));
}

#[test]
fn softmax_and_norms() {
    for &(rows, n) in &[(1usize, 1usize), (17, 255), (64, 1000), (3, 5000)] {
        let ins = vec![data(rows * n, 10), data(rows * n, 11), data(n, 12), data(n, 13), vec![0.0; rows * n], vec![0.0; rows * n]];
        both(&ins, &[(0, rows * n), (4, rows * n), (5, rows * n)], 1e-4, &format!("softmax/norms {rows}x{n}"), &|nn, p| {
            nn.softmax_rows(p[0], rows, n, 0.7)?;
            nn.layernorm(p[1], p[2], Some(p[3]), p[4], rows, n, 1e-5)?;
            nn.rmsnorm(p[1], p[2], p[5], rows, n, 1e-6)
        });
    }
}

#[test]
fn attention_matches() {
    for &(sq, sk, h, d, causal) in &[(1usize, 1usize, 1usize, 8usize, false), (16, 16, 4, 32, true), (1, 77, 8, 64, true), (40, 64, 2, 64, false), (130, 130, 3, 48, true)] {
        let hd = h * d;
        let ins = vec![data(sq * hd, 20), data(sk * hd, 21), data(sk * hd, 22), vec![0.0; sq * hd]];
        both(&ins, &[(3, sq * hd)], 2e-4, &format!("attention sq={sq} sk={sk} h={h} d={d} causal={causal}"), &|nn, p| {
            nn.attention(p[0], p[1], p[2], p[3], sq, sk, h, d, causal)
        });
    }
    let (s, h, d) = (50, 4, 16);
    let ins = vec![data(s * 3 * h * d, 23), vec![0.0; s * h * d]];
    both(&ins, &[(1, s * h * d)], 2e-4, "attention_qkv", &|nn, p| nn.attention_qkv(p[0], p[1], s, h, d, true));
}

#[test]
fn transformer_block_end_to_end() {
    // Pre-norm GPT block: x += attn(ln1(x)); x += mlp(ln2(x)). Whole block on one stream.
    let (s, dm, h, ff) = (24, 64, 4, 256);
    let d = dm / h;
    let ins = vec![
        data(s * dm, 30),                         // 0 x
        vec![1.0; dm],                            // 1 ln gamma
        vec![0.0; dm],                            // 2 ln beta
        data(dm * 3 * dm, 31).iter().map(|v| v * 0.2).collect(), // 3 Wqkv
        data(dm * dm, 32).iter().map(|v| v * 0.2).collect(),     // 4 Wo
        data(dm * ff, 33).iter().map(|v| v * 0.2).collect(),     // 5 W1
        data(ff * dm, 34).iter().map(|v| v * 0.1).collect(),     // 6 W2
        vec![0.0; s * dm],                        // 7 normed
        vec![0.0; s * 3 * dm],                    // 8 qkv
        vec![0.0; s * dm],                        // 9 attn out
        vec![0.0; s * ff],                        // 10 hidden
        data(3 * dm, 35),                         // 11 bqkv
    ];
    both(&ins, &[(0, s * dm)], 5e-4, "transformer block", &|nn, p| {
        nn.layernorm(p[0], p[1], Some(p[2]), p[7], s, dm, 1e-5)?;
        nn.linear(p[7], p[3], Some(p[11]), p[8], s, 3 * dm, dm, Activation::None)?;
        nn.attention_qkv(p[8], p[9], s, h, d, true)?;
        nn.linear_acc(p[9], p[4], None, p[0], s, dm, dm)?;
        nn.layernorm(p[0], p[1], Some(p[2]), p[7], s, dm, 1e-5)?;
        nn.linear(p[7], p[5], None, p[10], s, ff, dm, Activation::Gelu)?;
        nn.linear_acc(p[10], p[6], None, p[0], s, dm, ff)
    });
}
