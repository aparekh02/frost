//! Neural-network throughput on fb-cuda: fused linear layers, and a GPT-style transformer
//! block (pre-norm, causal multi-head attention, GELU MLP), on the GPU stream vs the CPU.
//!
//!     cargo run -p fb-cuda --release --example nn_bench
//!     cargo run -p fb-cuda --release --example nn_bench -- 1024 16 512 6   # d_model heads seq layers
//!
//! The block is enqueued op by op with no host synchronization inside; one
//! `synchronize()` per forward pass.

use fb_cuda::nn::{Activation, Nn, NnBackend};
use fb_cuda::{CudaRuntime, DevicePtr};
use std::sync::Arc;
use std::time::Instant;

fn rand_dev(rt: &CudaRuntime, n: usize, scale: f32, seed: u64) -> anyhow::Result<DevicePtr> {
    let mut s = seed | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect();
    let p = rt.malloc(n * 4)?;
    rt.copy_to_device(p, &v)?;
    Ok(p)
}

struct Layer {
    ln1: (DevicePtr, DevicePtr),
    ln2: (DevicePtr, DevicePtr),
    wqkv: DevicePtr,
    bqkv: DevicePtr,
    wo: DevicePtr,
    w1: DevicePtr,
    b1: DevicePtr,
    w2: DevicePtr,
}

struct Model {
    dm: usize,
    heads: usize,
    ff: usize,
    layers: Vec<Layer>,
    // activations
    x: DevicePtr,
    t: DevicePtr,
    qkv: DevicePtr,
    att: DevicePtr,
    hid: DevicePtr,
}

impl Model {
    fn new(rt: &CudaRuntime, dm: usize, heads: usize, seq: usize, nl: usize) -> anyhow::Result<Model> {
        let ff = 4 * dm;
        let ws = 1.0 / (dm as f32).sqrt();
        let mut layers = Vec::new();
        for l in 0..nl as u64 {
            let ones = rt.malloc(dm * 4)?;
            rt.copy_to_device(ones, &vec![1f32; dm])?;
            let zeros = rt.malloc(dm * 4)?;
            rt.copy_to_device(zeros, &vec![0f32; dm])?;
            layers.push(Layer {
                ln1: (ones, zeros),
                ln2: (ones, zeros),
                wqkv: rand_dev(rt, dm * 3 * dm, ws, 10 + l)?,
                bqkv: rand_dev(rt, 3 * dm, 0.02, 20 + l)?,
                wo: rand_dev(rt, dm * dm, ws, 30 + l)?,
                w1: rand_dev(rt, dm * ff, ws, 40 + l)?,
                b1: rand_dev(rt, ff, 0.02, 50 + l)?,
                w2: rand_dev(rt, ff * dm, 1.0 / (ff as f32).sqrt(), 60 + l)?,
            });
        }
        Ok(Model {
            dm,
            heads,
            ff,
            layers,
            x: rand_dev(rt, seq * dm, 1.0, 1)?,
            t: rt.malloc(seq * dm * 4)?,
            qkv: rt.malloc(seq * 3 * dm * 4)?,
            att: rt.malloc(seq * dm * 4)?,
            hid: rt.malloc(seq * ff * 4)?,
        })
    }

    fn forward(&self, nn: &Nn, seq: usize) -> anyhow::Result<()> {
        let (dm, ff, h) = (self.dm, self.ff, self.heads);
        for l in &self.layers {
            nn.layernorm(self.x, l.ln1.0, Some(l.ln1.1), self.t, seq, dm, 1e-5)?;
            nn.linear(self.t, l.wqkv, Some(l.bqkv), self.qkv, seq, 3 * dm, dm, Activation::None)?;
            nn.attention_qkv(self.qkv, self.att, seq, h, dm / h, true)?;
            nn.linear_acc(self.att, l.wo, None, self.x, seq, dm, dm)?;
            nn.layernorm(self.x, l.ln2.0, Some(l.ln2.1), self.t, seq, dm, 1e-5)?;
            nn.linear(self.t, l.w1, Some(l.b1), self.hid, seq, ff, dm, Activation::Gelu)?;
            nn.linear_acc(self.hid, l.w2, None, self.x, seq, dm, ff)?;
        }
        nn.runtime().synchronize()
    }

    /// FLOPs of one forward pass (GEMMs + attention matmuls).
    fn flops(&self, seq: usize) -> f64 {
        let (s, d, f) = (seq as f64, self.dm as f64, self.ff as f64);
        let per = 2.0 * s * d * (3.0 * d + d + 2.0 * f) + 2.0 * 2.0 * s * s * d;
        per * self.layers.len() as f64
    }
}

fn bench_linear(rt: &Arc<CudaRuntime>, nn: &Nn) -> anyhow::Result<()> {
    for &(m, n, k) in &[(512usize, 1024usize, 1024usize), (2048, 4096, 1024), (2048, 1024, 4096)] {
        let x = rand_dev(rt, m * k, 1.0, 2)?;
        let w = rand_dev(rt, k * n, 0.03, 3)?;
        let b = rand_dev(rt, n, 0.1, 4)?;
        let y = rt.malloc(m * n * 4)?;
        nn.linear(x, w, Some(b), y, m, n, k, Activation::Gelu)?; // warm-up / compile
        rt.synchronize()?;
        let iters = 5;
        let t = Instant::now();
        for _ in 0..iters {
            nn.linear(x, w, Some(b), y, m, n, k, Activation::Gelu)?;
        }
        rt.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("  linear+bias+GELU {m:>5}x{n:<5}x{k:<5} {ms:>9.2} ms  {:>8.1} GFLOP/s", 2.0 * (m * n * k) as f64 / (ms * 1e6));
        for p in [x, w, b, y] {
            rt.free(p)?;
        }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let dm = *a.first().unwrap_or(&1024);
    let heads = *a.get(1).unwrap_or(&16);
    let seq = *a.get(2).unwrap_or(&512);
    let nl = *a.get(3).unwrap_or(&4);
    anyhow::ensure!(dm % heads == 0, "d_model must be a multiple of heads");

    let rt = CudaRuntime::new()?;
    println!("device: {}", rt.device_name());
    let model = Model::new(&rt, dm, heads, seq, nl)?;
    let params = nl * (dm * 3 * dm + dm * dm + 2 * dm * 4 * dm);
    println!("model: d_model {dm}, {heads} heads, ff {}, {nl} layers ({:.0} M params), seq {seq}\n", 4 * dm, params as f64 / 1e6);

    for backend in [NnBackend::Gpu, NnBackend::Cpu] {
        let nn = match Nn::with_backend(&rt, backend) {
            Ok(n) => n,
            Err(e) => {
                println!("[{backend:?}] unavailable: {e:#}\n");
                continue;
            }
        };
        println!("[{}]", nn.backend_name());
        bench_linear(&rt, &nn)?;
        model.forward(&nn, seq)?; // warm-up
        let iters = 3;
        let t = Instant::now();
        for _ in 0..iters {
            model.forward(&nn, seq)?;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!(
            "  transformer forward (prefill {seq} tokens): {ms:.1} ms  = {:.0} tokens/s, {:.1} GFLOP/s\n",
            seq as f64 / (ms / 1e3),
            model.flops(seq) / (ms * 1e6)
        );
    }
    Ok(())
}
