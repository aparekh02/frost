//! cuda-ai — AI-inference kernels written in CUDA-C, run through fb-cuda on the Apple GPU.
//!
//! What it measures, each result checked against a CPU reference:
//!   1. kernel launch latency (sync round trip) and async launch throughput,
//!   2. row softmax at block sizes 32..256 (shared memory + __syncthreads reductions),
//!   3. GEMM via `rt.sgemm` (the cuBLAS-class path) at prefill shapes,
//!   4. one transformer block decode step (LayerNorm → Q proj → attention over a KV cache →
//!      out proj → residual → LayerNorm → MLP up → GELU → down → residual), as a chain of
//!      ten async launches with one synchronize per token. It runs at block 32 and at block
//!      128, to show whether the device's workgroup barriers hold for the larger size.
//!
//! Standalone:  target/release/cuda-ai
//! As a capsule: frostd run capsules/cuda-ai.toml
use fb_core::time::{now_ns, Summary};
use fb_cuda::{Arg, CudaRuntime, DevicePtr};
use std::sync::Arc;

const KERNELS: &str = r#"
extern "C" __global__ void noop_k(float* x, int n) {
    if (n < 0) x[0] = 1.0f;
}

extern "C" __global__ void softmax_rows(const float* x, float* y, int rows, int cols) {
    __shared__ float red[256];
    int r = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    int B = (int)blockDim.x;
    float m = -3.0e38f;
    for (int c = t; c < cols; c += B) m = fmaxf(m, x[r * cols + c]);
    red[t] = m;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int c = t; c < cols; c += B) { float e = expf(x[r * cols + c] - m); y[r * cols + c] = e; sum += e; }
    red[t] = sum;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = red[t] + red[t + s]; __syncthreads(); }
    float inv = 1.0f / red[0];
    for (int c = t; c < cols; c += B) y[r * cols + c] = y[r * cols + c] * inv;
}

extern "C" __global__ void layernorm_rows(const float* x, const float* g, const float* b, float* y, int rows, int cols) {
    __shared__ float red[256];
    int r = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    int B = (int)blockDim.x;
    float s1 = 0.0f;
    for (int c = t; c < cols; c += B) s1 += x[r * cols + c];
    red[t] = s1;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = red[t] + red[t + s]; __syncthreads(); }
    float mean = red[0] / (float)cols;
    __syncthreads();
    float s2 = 0.0f;
    for (int c = t; c < cols; c += B) { float d = x[r * cols + c] - mean; s2 += d * d; }
    red[t] = s2;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = red[t] + red[t + s]; __syncthreads(); }
    float inv = 1.0f / sqrtf(red[0] / (float)cols + 0.00001f);
    for (int c = t; c < cols; c += B) y[r * cols + c] = (x[r * cols + c] - mean) * inv * g[c] + b[c];
}

// 32 lanes per row (coalesced reads along K), 8 rows per 256-thread block, shared-memory
// tree reduction per row segment.
extern "C" __global__ void gemv_k(const float* w, const float* x, float* y, int rows, int cols) {
    __shared__ float red[256];
    int t = (int)threadIdx.x;
    int lane = t % 32;
    int row = (int)blockIdx.x * 8 + t / 32;
    float acc = 0.0f;
    if (row < rows) {
        for (int k = lane; k < cols; k += 32) acc += w[row * cols + k] * x[k];
    }
    red[t] = acc;
    __syncthreads();
    for (int s = 16; s > 0; s = s / 2) { if (lane < s) red[t] = red[t] + red[t + s]; __syncthreads(); }
    if (lane == 0 && row < rows) y[row] = red[t];
}

extern "C" __global__ void gelu_k(float* x, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { float v = x[i]; x[i] = v / (1.0f + expf(-1.702f * v)); }
}

extern "C" __global__ void add_k(float* x, const float* y, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) x[i] = x[i] + y[i];
}

extern "C" __global__ void attn_decode(const float* q, const float* kc, const float* vc, float* o, int L, int D, int H) {
    __shared__ float sc[1024];
    __shared__ float red[256];
    int h = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    int B = (int)blockDim.x;
    float scale = 1.0f / sqrtf((float)D);
    float m = -3.0e38f;
    for (int j = t; j < L; j += B) {
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += q[h * D + d] * kc[(j * H + h) * D + d];
        acc = acc * scale;
        sc[j] = acc;
        m = fmaxf(m, acc);
    }
    red[t] = m;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = t; j < L; j += B) { float e = expf(sc[j] - m); sc[j] = e; sum += e; }
    red[t] = sum;
    __syncthreads();
    for (int s = B / 2; s > 0; s = s / 2) { if (t < s) red[t] = red[t] + red[t + s]; __syncthreads(); }
    float inv = 1.0f / red[0];
    for (int d = t; d < D; d += B) {
        float acc = 0.0f;
        for (int j = 0; j < L; j++) acc += sc[j] * vc[(j * H + h) * D + d];
        o[h * D + d] = acc * inv;
    }
}
"#;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale
}

// ---------------------------------------------------------------- CPU references
fn cpu_softmax(x: &[f32], cols: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for (xr, yr) in x.chunks(cols).zip(y.chunks_mut(cols)) {
        let m = xr.iter().cloned().fold(f32::MIN, f32::max);
        let s: f32 = xr.iter().map(|v| (v - m).exp()).sum();
        for (o, v) in yr.iter_mut().zip(xr) { *o = (v - m).exp() / s; }
    }
    y
}
fn cpu_ln(x: &[f32], g: &[f32], b: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    x.iter().enumerate().map(|(i, v)| (v - mean) * inv * g[i] + b[i]).collect()
}
fn cpu_gemv(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}
fn cpu_attn(q: &[f32], kc: &[f32], vc: &[f32], l: usize, d: usize, h: usize) -> Vec<f32> {
    let mut o = vec![0f32; h * d];
    for hh in 0..h {
        let sc: Vec<f32> = (0..l).map(|j| (0..d).map(|k| q[hh * d + k] * kc[(j * h + hh) * d + k]).sum::<f32>() / (d as f32).sqrt()).collect();
        let m = sc.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
        let s: f32 = e.iter().sum();
        for k in 0..d { o[hh * d + k] = (0..l).map(|j| e[j] * vc[(j * h + hh) * d + k]).sum::<f32>() / s; }
    }
    o
}

struct Block {
    d: usize, h: usize, hd: usize, l: usize, f: usize,
    g1: Vec<f32>, b1: Vec<f32>, wq: Vec<f32>, kc: Vec<f32>, vc: Vec<f32>, wo: Vec<f32>,
    g2: Vec<f32>, b2: Vec<f32>, w1: Vec<f32>, w2: Vec<f32>,
}
impl Block {
    fn cpu(&self, x0: &[f32]) -> Vec<f32> {
        let mut x = x0.to_vec();
        let a = cpu_ln(&x, &self.g1, &self.b1);
        let q = cpu_gemv(&self.wq, &a);
        let at = cpu_attn(&q, &self.kc, &self.vc, self.l, self.hd, self.h);
        let o = cpu_gemv(&self.wo, &at);
        for i in 0..self.d { x[i] += o[i]; }
        let hn = cpu_ln(&x, &self.g2, &self.b2);
        let mut u = cpu_gemv(&self.w1, &hn);
        for v in &mut u { *v /= 1.0 + (-1.702 * *v).exp(); }
        let dn = cpu_gemv(&self.w2, &u);
        for i in 0..self.d { x[i] += dn[i]; }
        x
    }
}

fn up(rt: &CudaRuntime, v: &[f32]) -> anyhow::Result<DevicePtr> {
    let p = rt.malloc(v.len() * 4)?;
    rt.copy_to_device(p, v)?;
    Ok(p)
}
fn down(rt: &CudaRuntime, p: DevicePtr, n: usize) -> anyhow::Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    rt.copy_from_device(&mut v, p)?;
    Ok(v)
}
fn i(v: usize) -> Arg { Arg::scalar(v as i32) }

fn main() -> anyhow::Result<()> {
    let tokens: usize = workloads::arg("--tokens", 200);
    let rt: Arc<CudaRuntime> = CudaRuntime::new()?;
    let m = rt.load_cuda_source(KERNELS)?;
    let f = |n: &str| m.function(n);
    let (noop, softmax, ln, gemv, gelu, add, attn) =
        (f("noop_k")?, f("softmax_rows")?, f("layernorm_rows")?, f("gemv_k")?, f("gelu_k")?, f("add_k")?, f("attn_decode")?);
    let mut out = serde_json::Map::new();
    let mut failures: Vec<String> = Vec::new();
    println!("device: {}  unified memory: {}", rt.device_name(), rt.unified_memory());

    // ------------------------------------------------------------ 1. launch latency
    let dummy = rt.malloc(64)?;
    for _ in 0..50 { noop.launch_sync([1, 1, 1], [32, 1, 1], &[Arg::Ptr(dummy), i(1)])?; }
    let mut lat = Vec::new();
    for _ in 0..2000 {
        let t = now_ns();
        noop.launch_sync([1, 1, 1], [32, 1, 1], &[Arg::Ptr(dummy), i(1)])?;
        lat.push(now_ns() - t);
    }
    let s = Summary::of(&mut lat);
    let n_async = 5000;
    let t = now_ns();
    for _ in 0..n_async { rt.launch(&noop, [1, 1, 1], [32, 1, 1], &[Arg::Ptr(dummy), i(1)])?; }
    rt.synchronize()?;
    let per = (now_ns() - t) as f64 / n_async as f64 / 1e3;
    println!("launch_sync round trip: {s}");
    println!("async launches: {per:.2} us/launch ({:.0} launches/s)", 1e6 / per);
    out.insert("launch".into(), serde_json::json!({"sync": workloads::summary_json(&s), "async_us_per_launch": per}));

    // ------------------------------------------------------------ 2. softmax by block size
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let (rows, cols) = (512usize, 1000usize);
    let x = rng.vec(rows * cols, 8.0);
    let want = cpu_softmax(&x, cols);
    let dx = up(&rt, &x)?;
    let dy = rt.malloc(rows * cols * 4)?;
    let mut sm = serde_json::Map::new();
    for b in [32u32, 64, 128, 256] {
        softmax.launch_sync([rows as u32, 1, 1], [b, 1, 1], &[Arg::Ptr(dx), Arg::Ptr(dy), i(rows), i(cols)])?;
        let t = now_ns();
        softmax.launch_sync([rows as u32, 1, 1], [b, 1, 1], &[Arg::Ptr(dx), Arg::Ptr(dy), i(rows), i(cols)])?;
        let us = (now_ns() - t) as f64 / 1e3;
        let e = rel_err(&down(&rt, dy, rows * cols)?, &want);
        let ok = e < 1e-4;
        println!("softmax {rows}x{cols} block {b:>3}: {us:>8.1} us  rel err {e:.2e}  {}", if ok { "ok" } else { "WRONG" });
        sm.insert(format!("b{b}"), serde_json::json!({"us": us, "rel_err": e, "ok": ok}));
    }
    out.insert("softmax".into(), serde_json::Value::Object(sm));

    // ------------------------------------------------------------ 3. GEMM (rt.sgemm)
    let mut gm = serde_json::Map::new();
    for (mm, nn, kk) in [(1usize, 4096usize, 4096usize), (64, 1024, 1024), (128, 2048, 512), (512, 512, 512)] {
        let a = rng.vec(mm * kk, 0.1);
        let bm = rng.vec(kk * nn, 0.1);
        let (da, db, dc) = (up(&rt, &a)?, up(&rt, &bm)?, rt.malloc(mm * nn * 4)?);
        rt.sgemm_sync(mm, nn, kk, 1.0, da, db, 0.0, dc)?;
        let iters = 10;
        let t = now_ns();
        for _ in 0..iters { rt.sgemm(mm, nn, kk, 1.0, da, db, 0.0, dc)?; }
        rt.synchronize()?;
        let ms = (now_ns() - t) as f64 / iters as f64 / 1e6;
        let gflops = 2.0 * (mm * nn * kk) as f64 / (ms * 1e6);
        let c = down(&rt, dc, mm * nn)?;
        // Check 64 sampled entries against the CPU.
        let mut worst = 0f32;
        for s in 0..64 {
            let (r, cc) = ((s * 7919) % mm, (s * 104729) % nn);
            let w: f32 = (0..kk).map(|k| a[r * kk + k] * bm[k * nn + cc]).sum();
            worst = worst.max((c[r * nn + cc] - w).abs() / w.abs().max(1e-2));
        }
        let ok = worst < 1e-3;
        println!("sgemm {mm}x{nn}x{kk}: {ms:>8.3} ms  {gflops:>7.1} GFLOP/s  max rel err {worst:.2e}  {}", if ok { "ok" } else { "WRONG" });
        if !ok { failures.push(format!("sgemm {mm}x{nn}x{kk}")); }
        gm.insert(format!("{mm}x{nn}x{kk}"), serde_json::json!({"ms": ms, "gflops": gflops, "max_rel_err": worst, "ok": ok}));
        for p in [da, db, dc] { rt.free(p).ok(); }
    }
    out.insert("sgemm".into(), serde_json::Value::Object(gm));

    // ------------------------------------------------------------ 4. transformer block decode
    let (d, h, l, ff) = (512usize, 8usize, 256usize, 2048usize);
    let hd = d / h;
    let blk = Block {
        d, h, hd, l, f: ff,
        g1: (0..d).map(|_| 1.0 + rng.f() * 0.1).collect(), b1: rng.vec(d, 0.1),
        wq: rng.vec(d * d, 0.08), kc: rng.vec(l * d, 1.0), vc: rng.vec(l * d, 1.0), wo: rng.vec(d * d, 0.08),
        g2: (0..d).map(|_| 1.0 + rng.f() * 0.1).collect(), b2: rng.vec(d, 0.1),
        w1: rng.vec(ff * d, 0.08), w2: rng.vec(d * ff, 0.04),
    };
    let x0 = rng.vec(d, 2.0);
    let tc = now_ns();
    let want = blk.cpu(&x0);
    let cpu_us = (now_ns() - tc) as f64 / 1e3;
    let dp = |v: &Vec<f32>| up(&rt, v);
    let (g1, b1, wq, kc, vc, wo, g2, b2, w1, w2) =
        (dp(&blk.g1)?, dp(&blk.b1)?, dp(&blk.wq)?, dp(&blk.kc)?, dp(&blk.vc)?, dp(&blk.wo)?, dp(&blk.g2)?, dp(&blk.b2)?, dp(&blk.w1)?, dp(&blk.w2)?);
    let (xb, ab, qb, atb, ob, hb, ub, db) =
        (rt.malloc(d * 4)?, rt.malloc(d * 4)?, rt.malloc(d * 4)?, rt.malloc(d * 4)?, rt.malloc(d * 4)?, rt.malloc(d * 4)?, rt.malloc(ff * 4)?, rt.malloc(d * 4)?);
    let g = |n: usize| [(n as u32).div_ceil(64), 1, 1];
    let gv = |rows: usize| [(rows as u32).div_ceil(8), 1, 1];
    let step = |b: u32| -> anyhow::Result<()> {
        let p = Arg::Ptr;
        rt.launch(&ln, [1, 1, 1], [b, 1, 1], &[p(xb), p(g1), p(b1), p(ab), i(1), i(d)])?;
        rt.launch(&gemv, gv(d), [256, 1, 1], &[p(wq), p(ab), p(qb), i(d), i(d)])?;
        rt.launch(&attn, [h as u32, 1, 1], [b, 1, 1], &[p(qb), p(kc), p(vc), p(atb), i(l), i(hd), i(h)])?;
        rt.launch(&gemv, gv(d), [256, 1, 1], &[p(wo), p(atb), p(ob), i(d), i(d)])?;
        rt.launch(&add, g(d), [64, 1, 1], &[p(xb), p(ob), i(d)])?;
        rt.launch(&ln, [1, 1, 1], [b, 1, 1], &[p(xb), p(g2), p(b2), p(hb), i(1), i(d)])?;
        rt.launch(&gemv, gv(ff), [256, 1, 1], &[p(w1), p(hb), p(ub), i(ff), i(d)])?;
        rt.launch(&gelu, g(ff), [64, 1, 1], &[p(ub), i(ff)])?;
        rt.launch(&gemv, gv(d), [256, 1, 1], &[p(w2), p(ub), p(db), i(d), i(ff)])?;
        rt.launch(&add, g(d), [64, 1, 1], &[p(xb), p(db), i(d)])?;
        rt.synchronize()
    };
    let mut dec = serde_json::Map::new();
    for b in [32u32, 128] {
        let mut lat = Vec::with_capacity(tokens);
        let mut worst = 0f32;
        for tk in 0..tokens + 5 {
            rt.copy_to_device(xb, &x0)?;
            let t = now_ns();
            step(b)?;
            let dt = now_ns() - t;
            if tk >= 5 { lat.push(dt); }
            if tk == 0 || tk == tokens + 4 { worst = worst.max(rel_err(&down(&rt, xb, d)?, &want)); }
        }
        let s = Summary::of(&mut lat);
        let ok = worst < 1e-3;
        println!("decode block (d={d} heads={h} ctx={l} ffn={ff}) block {b:>3}: per token {s}");
        println!("   {:.0} tok/s/layer; CPU 1-thread {cpu_us:.0} us; rel err {worst:.2e} {}", 1e9 / s.mean, if ok { "ok" } else { "WRONG" });
        if b == 32 && !ok { failures.push("decode block 32".into()); }
        dec.insert(format!("b{b}"), serde_json::json!({"token": workloads::summary_json(&s), "tok_per_s": 1e9 / s.mean, "rel_err": worst, "ok": ok}));
    }
    dec.insert("cpu1_us".into(), serde_json::json!(cpu_us));

    // Same block on the CPU with the NEON GEMV (fb_cuda::neon), multi-threaded: batch-1
    // decode is memory-bound, and this path has no GPU round trip at all.
    let neon_mv = |w: &[f32], x: &[f32], rows: usize| -> Vec<f32> {
        let mut y = vec![0f32; rows];
        unsafe { fb_cuda::neon::sgemm(1, rows, x.len(), 1.0, x.as_ptr(), w.as_ptr(), 0.0, y.as_mut_ptr()) };
        y
    };
    // The NEON small-M kernel wants B = (cols x rows) row-major, i.e. W transposed; pack once.
    let tr = |w: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        let mut t = vec![0f32; rows * cols];
        for r in 0..rows { for c in 0..cols { t[c * rows + r] = w[r * cols + c]; } }
        t
    };
    let (wqt, wot, w1t, w2t) = (tr(&blk.wq, d, d), tr(&blk.wo, d, d), tr(&blk.w1, ff, d), tr(&blk.w2, d, ff));
    let neon_step = |x0: &[f32]| -> Vec<f32> {
        let mut x = x0.to_vec();
        let a = cpu_ln(&x, &blk.g1, &blk.b1);
        let q = neon_mv(&wqt, &a, d);
        let at = cpu_attn(&q, &blk.kc, &blk.vc, l, hd, h);
        let o = neon_mv(&wot, &at, d);
        for i in 0..d { x[i] += o[i]; }
        let hn = cpu_ln(&x, &blk.g2, &blk.b2);
        let mut u = neon_mv(&w1t, &hn, ff);
        for v in &mut u { *v /= 1.0 + (-1.702 * *v).exp(); }
        let dn = neon_mv(&w2t, &u, d);
        for i in 0..d { x[i] += dn[i]; }
        x
    };
    let mut lat = Vec::with_capacity(tokens);
    let mut got = Vec::new();
    for tk in 0..tokens + 5 {
        let t = now_ns();
        got = neon_step(&x0);
        if tk >= 5 { lat.push(now_ns() - t); }
    }
    let s = Summary::of(&mut lat);
    let e = rel_err(&got, &want);
    println!("decode block on CPU (NEON GEMV, {} threads): per token {s}", fb_cuda::neon::pool().threads());
    println!("   {:.0} tok/s/layer; rel err {e:.2e} {}", 1e9 / s.mean, if e < 1e-3 { "ok" } else { "WRONG" });
    if e >= 1e-3 { failures.push("decode neon".into()); }
    dec.insert("neon".into(), serde_json::json!({"token": workloads::summary_json(&s), "tok_per_s": 1e9 / s.mean, "rel_err": e}));
    out.insert("decode".into(), serde_json::Value::Object(dec));
    let _ = blk.f;

    out.insert("device".into(), serde_json::json!(rt.device_name()));
    out.insert("failures".into(), serde_json::json!(failures));
    workloads::result(serde_json::json!({ "cuda_ai": out }));
    anyhow::ensure!(failures.is_empty(), "correctness failures: {failures:?}");
    Ok(())
}
