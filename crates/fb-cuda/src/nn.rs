//! Neural-network building blocks on fb-cuda: the pieces of an MLP or a transformer
//! block, as kernels recorded on the runtime's stream next to [`CudaRuntime::sgemm`].
//!
//! * [`Nn::linear`]: `y = act(x · W + b)`, the bias and activation fused into the GEMM's
//!   store (Vulkan) — no extra pass over the output. [`Nn::linear_acc`] adds into `y`
//!   (a residual connection for free).
//! * [`Nn::softmax_rows`], [`Nn::layernorm`], [`Nn::rmsnorm`]: one workgroup per row,
//!   tree reductions in workgroup memory.
//! * [`Nn::add`], [`Nn::mul`], [`Nn::swiglu`], [`Nn::act`], [`Nn::bias_act`]: elementwise.
//! * [`Nn::attention`] / [`Nn::attention_qkv`]: multi-head scaled dot-product attention
//!   (optionally causal, with a KV-cache offset) built from the tuned GEMM: heads are
//!   split into packed per-head blocks, `S = Q·Kᵀ` and `O = softmax(S)·V` run as GEMMs,
//!   then heads are merged back.
//!
//! All tensors are packed row-major `f32` in device memory. GPU work is enqueued (call
//! [`CudaRuntime::synchronize`] before reading results on the host), so a whole
//! transformer block runs as one stream with barriers, not host round trips. Every op
//! also has a CPU implementation ([`cpu`]): the fallback when the GPU kernels are not
//! available (and the reference the GPU kernels are tested against). Because memory is
//! unified, both paths work on the same pointers.
//!
//! `FROST_NN_BACKEND=gpu|cpu` overrides [`NnBackend::Auto`].

use crate::{CudaRuntime, DevicePtr};
use anyhow::{bail, Result};
use std::sync::{Arc, Mutex};

/// Elementwise activation, applied in GEMM epilogues and by [`Nn::act`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Activation {
    None = 0,
    Relu = 1,
    /// GELU, tanh approximation (GPT-2 / BERT).
    Gelu = 2,
    /// SiLU / swish: `x · sigmoid(x)`.
    Silu = 3,
}

/// GLSL for [`Activation`] (`act_fn(x, kind)`), shared by every kernel that applies one.
/// `tanh(u)` is written as `1 - 2 / (e^{2u} + 1)` with `u` clamped, which cannot overflow
/// into NaN the way a naive `tanh` can on some drivers. [`cpu::act`] is the same formula.
pub(crate) const ACT_GLSL: &str = r#"
float act_fn(float x, uint k) {
    if (k == 1u) { return max(x, 0.0); }
    if (k == 2u) {
        float u = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0);
        return 0.5 * x * (2.0 - 2.0 / (exp(2.0 * u) + 1.0));
    }
    if (k == 3u) { return x / (1.0 + exp(-x)); }
    return x;
}
"#;

/// Which engine runs the non-GEMM ops (GEMMs always go through [`CudaRuntime::sgemm`]'s
/// own CPU/GPU policy on the GPU backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NnBackend {
    /// The GPU kernels when they compile on a hardware GPU, else the CPU.
    Auto,
    Gpu,
    Cpu,
}

/// `rows` rows of a matrix stored inside a wider packed one: element `(r, c)` lives at
/// `ptr[r * row_stride + col_off + c]` (in `f32`s). Lets attention read Q, K and V straight
/// out of one fused `[seq, 3·d_model]` projection.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub ptr: DevicePtr,
    pub row_stride: usize,
    pub col_off: usize,
}

// ---- GLSL ------------------------------------------------------------------------------
// Limits of the shared Vulkan compute layout: ≤ 6 storage buffers, ≤ 32 bytes of push
// constants. Grids are folded to 2-D (x ≤ 65535): element kernels index
// `gid.x + gid.y · numX · 256`, row kernels `wg.x + wg.y · numX`. Every barrier is in
// workgroup-uniform control flow; shared arrays are 1-D.

/// y = act(f(a, b)) elementwise. op: 0 a+b, 1 a·b, 2 silu(a)·b, 3 a + b[i % n], 4 a.
const EW_GLSL: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) buffer Y_ { float y[]; };
layout(std430, set = 0, binding = 1) readonly buffer A_ { float a[]; };
layout(std430, set = 0, binding = 2) readonly buffer B_ { float b[]; };
layout(push_constant) uniform P { uint total; uint n; uint op; uint act; } p;
ACT
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
    if (i >= p.total) { return; }
    float v;
    if (p.op == 0u) { v = a[i] + b[i]; }
    else if (p.op == 1u) { v = a[i] * b[i]; }
    else if (p.op == 2u) { v = act_fn(a[i], 3u) * b[i]; }
    else if (p.op == 3u) { v = a[i] + b[i % p.n]; }
    else { v = a[i]; }
    y[i] = act_fn(v, p.act);
}
"#;

/// In-place row softmax of `x * scale`. Row r is query `r % rph` of head `r / rph`, at
/// `head * hstride + (r % rph) * n`. With `koff != 0xFFFFFFFF` (causal), keys `j > q + koff`
/// are masked (written as 0).
const SOFTMAX_GLSL: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) buffer X_ { float x[]; };
layout(push_constant) uniform P { uint rows; uint n; uint rph; uint hstride; float scale; uint koff; } p;
shared float red[256];
void main() {
    uint r = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (r >= p.rows) { return; }
    uint tid = gl_LocalInvocationID.x;
    uint q = r % p.rph;
    uint base = (r / p.rph) * p.hstride + q * p.n;
    uint lim = p.n;
    if (p.koff != 0xFFFFFFFFu) { lim = min(p.n, q + p.koff + 1u); }
    float m = -3.0e38;
    for (uint j = tid; j < lim; j += 256u) { m = max(m, x[base + j] * p.scale); }
    red[tid] = m;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
        barrier();
    }
    float mx = red[0];
    barrier();
    float sum = 0.0;
    for (uint j = tid; j < lim; j += 256u) { sum += exp(x[base + j] * p.scale - mx); }
    red[tid] = sum;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        barrier();
    }
    float inv = 1.0 / red[0];
    for (uint j = tid; j < p.n; j += 256u) {
        x[base + j] = j < lim ? exp(x[base + j] * p.scale - mx) * inv : 0.0;
    }
}
"#;

/// y = (x - mean) / sqrt(var + eps) * g (+ beta) per row; mode 0 LayerNorm, 1 RMSNorm
/// (mean taken as 0). Two-pass (mean, then centered variance) for accuracy.
const NORM_GLSL: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer X_ { float x[]; };
layout(std430, set = 0, binding = 1) buffer Y_ { float y[]; };
layout(std430, set = 0, binding = 2) readonly buffer G_ { float g[]; };
layout(std430, set = 0, binding = 3) readonly buffer B_ { float bt[]; };
layout(push_constant) uniform P { uint rows; uint n; float eps; uint mode; uint has_beta; } p;
shared float red[256];
void main() {
    uint r = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (r >= p.rows) { return; }
    uint tid = gl_LocalInvocationID.x;
    uint base = r * p.n;
    float s = 0.0;
    for (uint j = tid; j < p.n; j += 256u) { s += x[base + j]; }
    red[tid] = s;
    barrier();
    for (uint w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) { red[tid] = red[tid] + red[tid + w]; }
        barrier();
    }
    float mean = p.mode == 0u ? red[0] / float(p.n) : 0.0;
    barrier();
    float v = 0.0;
    for (uint j = tid; j < p.n; j += 256u) { float d = x[base + j] - mean; v += d * d; }
    red[tid] = v;
    barrier();
    for (uint w = 128u; w > 0u; w >>= 1u) {
        if (tid < w) { red[tid] = red[tid] + red[tid + w]; }
        barrier();
    }
    float inv = inversesqrt(red[0] / float(p.n) + p.eps);
    for (uint j = tid; j < p.n; j += 256u) {
        float o = (x[base + j] - mean) * inv * g[j];
        if (p.has_beta != 0u) { o += bt[j]; }
        y[base + j] = o;
    }
}
"#;

/// Head (re)layout for attention. A packed side holds `[s][h·d]` rows at
/// `row * row_stride + col_off`; the per-head side holds head `hh` at `hh * hstride`.
/// mode 0: packed → `[h][s][d]`; 1: packed → `[h][d][s]` (Kᵀ); 2: `[h][s][d]` → packed.
const HEADS_GLSL: &str = r#"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) buffer D_ { float dst[]; };
layout(std430, set = 0, binding = 1) readonly buffer S_ { float src[]; };
layout(push_constant) uniform P { uint s; uint h; uint d; uint hstride; uint mode; uint row_stride; uint col_off; } p;
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 256u;
    uint hd = p.h * p.d;
    if (i >= p.s * hd) { return; }
    uint row = i / hd;
    uint rem = i - row * hd;
    uint hh = rem / p.d;
    uint dd = rem - hh * p.d;
    uint packed = row * p.row_stride + p.col_off + rem;
    if (p.mode == 0u) { dst[hh * p.hstride + row * p.d + dd] = src[packed]; }
    else if (p.mode == 1u) { dst[hh * p.hstride + dd * p.s + row] = src[packed]; }
    else { dst[packed] = src[hh * p.hstride + row * p.d + dd]; }
}
"#;

const NO_CAUSAL: u32 = u32::MAX;

// ---- attention plan --------------------------------------------------------------------

/// Which buffer an attention step touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buf {
    Q,
    K,
    V,
    Out,
    Scratch,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum AttnStep {
    /// `HEADS_GLSL` with `dst`/`src` (the packed side's stride/offset in `row_stride`/`col_off`).
    Heads { dst: (Buf, usize), src: (Buf, usize), s: usize, h: usize, d: usize, hstride: usize, mode: u32, row_stride: usize, col_off: usize },
    /// `C = A · B` (packed, offsets in `f32`s).
    Gemm { m: usize, n: usize, k: usize, a: (Buf, usize), b: (Buf, usize), c: (Buf, usize) },
    /// `SOFTMAX_GLSL` over `rows` rows of `n`.
    Softmax { x: (Buf, usize), rows: usize, n: usize, rph: usize, hstride: usize, scale: f32, koff: u32 },
}

/// The step list for multi-head attention, and the scratch it needs (in `f32`s). Per-head
/// blocks start at multiples of `align` floats so every GEMM operand is a legal
/// storage-buffer offset. `q`, `k`, `v`, `out` are `(row_stride, col_off)` of each packed side.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_plan(
    sq: usize,
    sk: usize,
    h: usize,
    d: usize,
    causal: bool,
    align: usize,
    q: (usize, usize),
    k: (usize, usize),
    v: (usize, usize),
    out: (usize, usize),
) -> (Vec<AttnStep>, usize) {
    let up = |x: usize| x.div_ceil(align.max(1)) * align.max(1);
    let (qs, ks, vs, ss, os) = (up(sq * d), up(d * sk), up(sk * d), up(sq * sk), up(sq * d));
    let qh = 0;
    let kt = qh + h * qs;
    let vh = kt + h * ks;
    let sc = vh + h * vs;
    let oh = sc + h * ss;
    let total = oh + h * os;
    let mut st = vec![
        AttnStep::Heads { dst: (Buf::Scratch, qh), src: (Buf::Q, 0), s: sq, h, d, hstride: qs, mode: 0, row_stride: q.0, col_off: q.1 },
        AttnStep::Heads { dst: (Buf::Scratch, kt), src: (Buf::K, 0), s: sk, h, d, hstride: ks, mode: 1, row_stride: k.0, col_off: k.1 },
        AttnStep::Heads { dst: (Buf::Scratch, vh), src: (Buf::V, 0), s: sk, h, d, hstride: vs, mode: 0, row_stride: v.0, col_off: v.1 },
    ];
    for hh in 0..h {
        st.push(AttnStep::Gemm { m: sq, n: sk, k: d, a: (Buf::Scratch, qh + hh * qs), b: (Buf::Scratch, kt + hh * ks), c: (Buf::Scratch, sc + hh * ss) });
    }
    let koff = if causal { (sk - sq) as u32 } else { NO_CAUSAL };
    st.push(AttnStep::Softmax { x: (Buf::Scratch, sc), rows: h * sq, n: sk, rph: sq, hstride: ss, scale: 1.0 / (d as f32).sqrt(), koff });
    for hh in 0..h {
        st.push(AttnStep::Gemm { m: sq, n: d, k: sk, a: (Buf::Scratch, sc + hh * ss), b: (Buf::Scratch, vh + hh * vs), c: (Buf::Scratch, oh + hh * os) });
    }
    st.push(AttnStep::Heads { dst: (Buf::Out, 0), src: (Buf::Scratch, oh), s: sq, h, d, hstride: os, mode: 2, row_stride: out.0, col_off: out.1 });
    (st, total)
}

// ---- Nn --------------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct GpuNn {
    ew: crate::Function,
    softmax: crate::Function,
    norm: crate::Function,
    heads: crate::Function,
    maxx: u32,
    align_floats: usize,
}

/// The neural-network op set bound to one runtime. Cheap to keep around; holds compiled
/// kernels and a growable scratch buffer for attention.
pub struct Nn {
    rt: Arc<CudaRuntime>,
    #[cfg(target_os = "linux")]
    gpu: Option<GpuNn>,
    scratch: Mutex<(DevicePtr, usize)>,
}

fn env_backend() -> Option<NnBackend> {
    match std::env::var("FROST_NN_BACKEND").ok()?.to_ascii_lowercase().as_str() {
        "gpu" => Some(NnBackend::Gpu),
        "cpu" => Some(NnBackend::Cpu),
        _ => None,
    }
}

impl Nn {
    pub fn new(rt: &Arc<CudaRuntime>) -> Result<Nn> {
        Self::with_backend(rt, NnBackend::Auto)
    }

    pub fn with_backend(rt: &Arc<CudaRuntime>, backend: NnBackend) -> Result<Nn> {
        let backend = if backend == NnBackend::Auto { env_backend().unwrap_or(NnBackend::Auto) } else { backend };
        #[cfg(target_os = "linux")]
        {
            let gpu = match backend {
                NnBackend::Cpu => None,
                NnBackend::Auto if rt.gpu().is_software() => None,
                _ => match Self::compile(rt) {
                    Ok(g) => Some(g),
                    Err(e) if backend == NnBackend::Auto => {
                        eprintln!("fb-cuda nn: GPU kernels unavailable ({e:#}); using the CPU");
                        None
                    }
                    Err(e) => return Err(e),
                },
            };
            Ok(Nn { rt: rt.clone(), gpu, scratch: Mutex::new((0, 0)) })
        }
        #[cfg(not(target_os = "linux"))]
        {
            if backend == NnBackend::Gpu {
                bail!("the nn GPU kernels are Vulkan (Linux) only; use NnBackend::Cpu or Auto");
            }
            Ok(Nn { rt: rt.clone(), scratch: Mutex::new((0, 0)) })
        }
    }

    #[cfg(target_os = "linux")]
    fn compile(rt: &Arc<CudaRuntime>) -> Result<GpuNn> {
        use crate::{KernelSig, Param};
        let ptr = |n: &str| Param { name: n.into(), is_pointer: true, byte_size: 8 };
        let word = |n: &str| Param { name: n.into(), is_pointer: false, byte_size: 4 };
        let load = |name: &str, src: &str, params: Vec<Param>| -> Result<crate::Function> {
            let src = src.replace("ACT", ACT_GLSL);
            let m = rt.load_glsl(&src, vec![KernelSig { name: name.into(), params }]).map_err(|e| e.context(format!("compiling nn kernel `{name}`")))?;
            m.function(name)
        };
        let ew = load("nn_ew", EW_GLSL, vec![ptr("y"), ptr("a"), ptr("b"), word("total"), word("n"), word("op"), word("act")])?;
        let softmax = load(
            "nn_softmax",
            SOFTMAX_GLSL,
            vec![ptr("x"), word("rows"), word("n"), word("rph"), word("hstride"), word("scale"), word("koff")],
        )?;
        let norm = load(
            "nn_norm",
            NORM_GLSL,
            vec![ptr("x"), ptr("y"), ptr("g"), ptr("bt"), word("rows"), word("n"), word("eps"), word("mode"), word("has_beta")],
        )?;
        let heads = load(
            "nn_heads",
            HEADS_GLSL,
            vec![ptr("dst"), ptr("src"), word("s"), word("h"), word("d"), word("hstride"), word("mode"), word("row_stride"), word("col_off")],
        )?;
        let lim = rt.gpu().limits();
        let align_floats = (lim.min_storage_buffer_offset_alignment.max(64) as usize).div_ceil(4);
        Ok(GpuNn { ew, softmax, norm, heads, maxx: lim.max_compute_work_group_count[0].max(1), align_floats })
    }

    /// "gpu (Vulkan)" or "cpu".
    pub fn backend_name(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        if self.gpu.is_some() {
            return "gpu (Vulkan)";
        }
        "cpu"
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    // -- helpers -------------------------------------------------------------------------

    #[cfg(target_os = "linux")]
    fn fold(g: &GpuNn, groups: usize) -> [u32; 3] {
        let groups = groups.max(1) as u64;
        let gx = groups.min(g.maxx as u64);
        [gx as u32, groups.div_ceil(gx) as u32, 1]
    }

    /// CPU path: wait for queued GPU work, then hand out host slices of device memory.
    fn host(&self) -> Result<()> {
        self.rt.synchronize()
    }

    fn check_len(n: usize) -> Result<()> {
        if n > u32::MAX as usize {
            bail!("tensor of {n} elements exceeds the 2^32 element limit of one kernel launch");
        }
        Ok(())
    }

    // -- GEMMs ---------------------------------------------------------------------------

    /// `y[m×n] = act(x[m×k] · w[k×n] + bias[n])` (weights stored input-major, `[in][out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear(&self, x: DevicePtr, w: DevicePtr, bias: Option<DevicePtr>, y: DevicePtr, m: usize, n: usize, k: usize, act: Activation) -> Result<()> {
        self.gemm(x, w, bias, y, m, n, k, 0.0, act)
    }

    /// `y[m×n] += x[m×k] · w[k×n] + bias[n]` (a residual connection fused into the GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_acc(&self, x: DevicePtr, w: DevicePtr, bias: Option<DevicePtr>, y: DevicePtr, m: usize, n: usize, k: usize) -> Result<()> {
        self.gemm(x, w, bias, y, m, n, k, 1.0, Activation::None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, x: DevicePtr, w: DevicePtr, bias: Option<DevicePtr>, y: DevicePtr, m: usize, n: usize, k: usize, beta: f32, act: Activation) -> Result<()> {
        #[cfg(target_os = "linux")]
        if self.gpu.is_some() {
            return self.rt.sgemm_ex(m, n, k, 1.0, x, w, beta, y, bias, act);
        }
        self.host()?;
        unsafe {
            let ys = std::slice::from_raw_parts_mut(y as *mut f32, m * n);
            cpu::sgemm(m, n, k, std::slice::from_raw_parts(x as *const f32, m * k), std::slice::from_raw_parts(w as *const f32, k * n), beta, ys);
            if bias.is_some() || act != Activation::None {
                cpu::bias_act(ys, n, bias.map(|b| std::slice::from_raw_parts(b as *const f32, n)), act);
            }
        }
        Ok(())
    }

    // -- elementwise ---------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn ew(&self, y: DevicePtr, a: DevicePtr, b: DevicePtr, total: usize, n: usize, op: u32, act: Activation) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        Self::check_len(total)?;
        #[cfg(target_os = "linux")]
        if let Some(g) = &self.gpu {
            use crate::Arg;
            let args = [Arg::Ptr(y), Arg::Ptr(a), Arg::Ptr(b), Arg::scalar(total as u32), Arg::scalar(n.max(1) as u32), Arg::scalar(op), Arg::scalar(act as u32)];
            return self.rt.launch(&g.ew, Self::fold(g, total.div_ceil(256)), [256, 1, 1], &args);
        }
        self.host()?;
        let blen = match op {
            3 => n,
            4 => 0,
            _ => total,
        };
        // Copy the inputs first: y may alias a or b.
        let av = unsafe { std::slice::from_raw_parts(a as *const f32, total) }.to_vec();
        let bv = unsafe { std::slice::from_raw_parts(b as *const f32, blen) }.to_vec();
        let ys = unsafe { std::slice::from_raw_parts_mut(y as *mut f32, total) };
        cpu::ew(ys, &av, &bv, n, op, act);
        Ok(())
    }

    /// `y = act(x)` (`y` may be `x`).
    pub fn act(&self, x: DevicePtr, y: DevicePtr, len: usize, act: Activation) -> Result<()> {
        self.ew(y, x, x, len, 1, 4, act)
    }

    /// `y = a + b` (`y` may alias either).
    pub fn add(&self, a: DevicePtr, b: DevicePtr, y: DevicePtr, len: usize) -> Result<()> {
        self.ew(y, a, b, len, 1, 0, Activation::None)
    }

    /// `y = a ⊙ b`.
    pub fn mul(&self, a: DevicePtr, b: DevicePtr, y: DevicePtr, len: usize) -> Result<()> {
        self.ew(y, a, b, len, 1, 1, Activation::None)
    }

    /// `y = silu(gate) ⊙ up` (the SwiGLU feed-forward gate of LLaMA-style models).
    pub fn swiglu(&self, gate: DevicePtr, up: DevicePtr, y: DevicePtr, len: usize) -> Result<()> {
        self.ew(y, gate, up, len, 1, 2, Activation::None)
    }

    /// `y[r][c] = act(x[r][c] + bias[c])` over `rows × n`.
    pub fn bias_act(&self, x: DevicePtr, bias: DevicePtr, y: DevicePtr, rows: usize, n: usize, act: Activation) -> Result<()> {
        self.ew(y, x, bias, rows * n, n, 3, act)
    }

    // -- row ops -------------------------------------------------------------------------

    /// In-place softmax of each row of `x[rows×n]` scaled by `scale`.
    pub fn softmax_rows(&self, x: DevicePtr, rows: usize, n: usize, scale: f32) -> Result<()> {
        self.softmax(x, rows, n, rows, rows * n, scale, NO_CAUSAL)
    }

    #[allow(clippy::too_many_arguments)]
    fn softmax(&self, x: DevicePtr, rows: usize, n: usize, rph: usize, hstride: usize, scale: f32, koff: u32) -> Result<()> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let heads = rows.div_ceil(rph);
        Self::check_len(heads * hstride)?;
        #[cfg(target_os = "linux")]
        if let Some(g) = &self.gpu {
            use crate::Arg;
            let args = [
                Arg::Ptr(x),
                Arg::scalar(rows as u32),
                Arg::scalar(n as u32),
                Arg::scalar(rph as u32),
                Arg::scalar(hstride as u32),
                Arg::scalar(scale),
                Arg::scalar(koff),
            ];
            return self.rt.launch(&g.softmax, Self::fold(g, rows), [256, 1, 1], &args);
        }
        self.host()?;
        let xs = unsafe { std::slice::from_raw_parts_mut(x as *mut f32, (heads - 1) * hstride + rph * n) };
        cpu::softmax(xs, rows, n, rph, hstride, scale, koff);
        Ok(())
    }

    /// LayerNorm over the last dimension: `y = (x - μ) / √(σ² + eps) · gamma + beta`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(&self, x: DevicePtr, gamma: DevicePtr, beta: Option<DevicePtr>, y: DevicePtr, rows: usize, n: usize, eps: f32) -> Result<()> {
        self.norm(x, gamma, beta, y, rows, n, eps, 0)
    }

    /// RMSNorm over the last dimension: `y = x / √(mean(x²) + eps) · gamma`.
    pub fn rmsnorm(&self, x: DevicePtr, gamma: DevicePtr, y: DevicePtr, rows: usize, n: usize, eps: f32) -> Result<()> {
        self.norm(x, gamma, None, y, rows, n, eps, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(&self, x: DevicePtr, gamma: DevicePtr, beta: Option<DevicePtr>, y: DevicePtr, rows: usize, n: usize, eps: f32, mode: u32) -> Result<()> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        Self::check_len(rows * n)?;
        #[cfg(target_os = "linux")]
        if let Some(g) = &self.gpu {
            use crate::Arg;
            let args = [
                Arg::Ptr(x),
                Arg::Ptr(y),
                Arg::Ptr(gamma),
                Arg::Ptr(beta.unwrap_or(gamma)),
                Arg::scalar(rows as u32),
                Arg::scalar(n as u32),
                Arg::scalar(eps),
                Arg::scalar(mode),
                Arg::scalar(beta.is_some() as u32),
            ];
            return self.rt.launch(&g.norm, Self::fold(g, rows), [256, 1, 1], &args);
        }
        self.host()?;
        unsafe {
            let xv = std::slice::from_raw_parts(x as *const f32, rows * n).to_vec();
            let gs = std::slice::from_raw_parts(gamma as *const f32, n);
            let bs = beta.map(|b| std::slice::from_raw_parts(b as *const f32, n));
            let ys = std::slice::from_raw_parts_mut(y as *mut f32, rows * n);
            cpu::norm(&xv, ys, rows, n, gs, bs, eps, mode);
        }
        Ok(())
    }

    // -- attention -----------------------------------------------------------------------

    /// Multi-head attention: `q[sq][h·d]`, `k`/`v[sk][h·d]` → `out[sq][h·d]`, per head
    /// `softmax(Q Kᵀ / √d) V`. With `causal`, query `i` sees keys `j ≤ i + (sk − sq)` (so a
    /// decode step with `sq = 1` over a KV cache of `sk` sees everything).
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&self, q: DevicePtr, k: DevicePtr, v: DevicePtr, out: DevicePtr, sq: usize, sk: usize, heads: usize, d: usize, causal: bool) -> Result<()> {
        let hd = heads * d;
        let r = |ptr| Rows { ptr, row_stride: hd, col_off: 0 };
        self.attention_rows(r(q), r(k), r(v), r(out), sq, sk, heads, d, causal)
    }

    /// [`Nn::attention`] reading Q, K, V from one fused projection `qkv[seq][3·h·d]`
    /// (columns `[Q | K | V]`, as a single `linear` to `3·d_model` produces).
    pub fn attention_qkv(&self, qkv: DevicePtr, out: DevicePtr, seq: usize, heads: usize, d: usize, causal: bool) -> Result<()> {
        let hd = heads * d;
        let r = |off| Rows { ptr: qkv, row_stride: 3 * hd, col_off: off };
        self.attention_rows(r(0), r(hd), r(2 * hd), Rows { ptr: out, row_stride: hd, col_off: 0 }, seq, seq, heads, d, causal)
    }

    /// The general form: each operand is a [`Rows`] view.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows(&self, q: Rows, k: Rows, v: Rows, out: Rows, sq: usize, sk: usize, heads: usize, d: usize, causal: bool) -> Result<()> {
        if sq == 0 || heads == 0 || d == 0 {
            return Ok(());
        }
        if sk == 0 {
            bail!("attention over zero keys");
        }
        if causal && sk < sq {
            bail!("causal attention needs at least as many keys ({sk}) as queries ({sq})");
        }
        #[cfg(target_os = "linux")]
        if let Some(g) = &self.gpu {
            return self.attention_gpu(g, q, k, v, out, sq, sk, heads, d, causal);
        }
        self.host()?;
        let span = |r: &Rows, rows: usize| (rows - 1) * r.row_stride + r.col_off + heads * d;
        unsafe {
            let qs = std::slice::from_raw_parts(q.ptr as *const f32, span(&q, sq));
            let ks = std::slice::from_raw_parts(k.ptr as *const f32, span(&k, sk));
            let vs = std::slice::from_raw_parts(v.ptr as *const f32, span(&v, sk));
            let mut o = vec![0f32; sq * heads * d];
            cpu::attention(qs, (q.row_stride, q.col_off), ks, (k.row_stride, k.col_off), vs, (v.row_stride, v.col_off), &mut o, sq, sk, heads, d, causal);
            let os = std::slice::from_raw_parts_mut(out.ptr as *mut f32, span(&out, sq));
            for r in 0..sq {
                let dst = r * out.row_stride + out.col_off;
                os[dst..dst + heads * d].copy_from_slice(&o[r * heads * d..(r + 1) * heads * d]);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn attention_gpu(&self, g: &GpuNn, q: Rows, k: Rows, v: Rows, out: Rows, sq: usize, sk: usize, heads: usize, d: usize, causal: bool) -> Result<()> {
        use crate::Arg;
        let (steps, floats) =
            attn_plan(sq, sk, heads, d, causal, g.align_floats, (q.row_stride, q.col_off), (k.row_stride, k.col_off), (v.row_stride, v.col_off), (out.row_stride, out.col_off));
        Self::check_len(floats)?;
        let scratch = self.scratch(floats * 4)?;
        let at = |(b, off): (Buf, usize)| -> DevicePtr {
            let base = match b {
                Buf::Q => q.ptr,
                Buf::K => k.ptr,
                Buf::V => v.ptr,
                Buf::Out => out.ptr,
                Buf::Scratch => scratch,
            };
            base + 4 * off as u64
        };
        for s in steps {
            match s {
                AttnStep::Heads { dst, src, s, h, d, hstride, mode, row_stride, col_off } => {
                    let args = [
                        Arg::Ptr(at(dst)),
                        Arg::Ptr(at(src)),
                        Arg::scalar(s as u32),
                        Arg::scalar(h as u32),
                        Arg::scalar(d as u32),
                        Arg::scalar(hstride as u32),
                        Arg::scalar(mode),
                        Arg::scalar(row_stride as u32),
                        Arg::scalar(col_off as u32),
                    ];
                    self.rt.launch(&g.heads, Self::fold(g, (s * h * d).div_ceil(256)), [256, 1, 1], &args)?;
                }
                AttnStep::Gemm { m, n, k, a, b, c } => self.rt.sgemm(m, n, k, 1.0, at(a), at(b), 0.0, at(c))?,
                AttnStep::Softmax { x, rows, n, rph, hstride, scale, koff } => self.softmax(at(x), rows, n, rph, hstride, scale, koff)?,
            }
        }
        Ok(())
    }

    /// The attention scratch buffer, grown (never shrunk) on demand. Stream order makes
    /// reuse across calls safe; growing waits for in-flight users of the old buffer.
    fn scratch(&self, bytes: usize) -> Result<DevicePtr> {
        let mut s = self.scratch.lock().unwrap();
        if s.1 < bytes {
            if s.1 > 0 {
                self.rt.synchronize()?;
                self.rt.free(s.0)?;
                *s = (0, 0);
            }
            let p = self.rt.malloc(bytes)?;
            *s = (p, bytes);
        }
        Ok(s.0)
    }
}

impl Drop for Nn {
    fn drop(&mut self) {
        let s = *self.scratch.lock().unwrap();
        if s.1 > 0 {
            let _ = self.rt.synchronize();
            let _ = self.rt.free(s.0);
        }
    }
}

// ---- CPU implementations ---------------------------------------------------------------

/// The CPU versions of every op (slices of host memory): the fallback engine and the
/// reference the GPU kernels are tested against. Large loops run on fb-cuda's NEON
/// thread pool.
pub mod cpu {
    use super::Activation;

    /// Identical formulas to `ACT_GLSL`.
    #[inline]
    pub fn act(x: f32, a: Activation) -> f32 {
        match a {
            Activation::None => x,
            Activation::Relu => x.max(0.0),
            Activation::Gelu => {
                let u = (0.797_884_6 * (x + 0.044715 * x * x * x)).clamp(-15.0, 15.0);
                0.5 * x * (2.0 - 2.0 / ((2.0 * u).exp() + 1.0))
            }
            Activation::Silu => x / (1.0 + (-x).exp()),
        }
    }

    fn act_of(k: u32) -> Activation {
        match k {
            1 => Activation::Relu,
            2 => Activation::Gelu,
            3 => Activation::Silu,
            _ => Activation::None,
        }
    }

    /// Run `f(task)` for `0..tasks` on the thread pool when the work is big enough.
    fn par(tasks: usize, work: usize, f: &(dyn Fn(usize) + Sync)) {
        if tasks > 1 && work >= 1 << 15 {
            crate::neon::pool().run(tasks, f);
        } else {
            (0..tasks).for_each(f);
        }
    }

    /// A raw pointer that may cross into pool tasks (each task writes a disjoint range).
    #[derive(Clone, Copy)]
    struct SendPtr(*mut f32);
    unsafe impl Send for SendPtr {}
    unsafe impl Sync for SendPtr {}
    impl SendPtr {
        /// Method access (not field access) so closures capture the whole `Send` wrapper.
        fn get(self) -> *mut f32 {
            self.0
        }
    }

    /// `y = act(y + bias)` over rows of `n`.
    pub fn bias_act(y: &mut [f32], n: usize, bias: Option<&[f32]>, a: Activation) {
        for row in y.chunks_mut(n) {
            for (c, v) in row.iter_mut().enumerate() {
                *v = act(*v + bias.map_or(0.0, |b| b[c]), a);
            }
        }
    }

    /// The elementwise op of `EW_GLSL` (same op codes).
    pub fn ew(y: &mut [f32], a: &[f32], b: &[f32], n: usize, op: u32, actk: Activation) {
        for (i, out) in y.iter_mut().enumerate() {
            let v = match op {
                0 => a[i] + b[i],
                1 => a[i] * b[i],
                2 => act(a[i], Activation::Silu) * b[i],
                3 => a[i] + b[i % n],
                _ => a[i],
            };
            *out = act(v, actk);
        }
    }

    /// `c = a · b + beta · c` (row-major, packed; `beta == 0` ignores `c`'s contents).
    /// NEON micro-kernels on aarch64.
    pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        if crate::neon::AVAILABLE {
            unsafe { crate::neon::sgemm(m, n, k, 1.0, a.as_ptr(), b.as_ptr(), beta, c.as_mut_ptr()) };
            return;
        }
        let cp = SendPtr(c.as_mut_ptr());
        par(m, m * n * k, &|i| {
            let row = unsafe { std::slice::from_raw_parts_mut(cp.get().add(i * n), n) };
            // BLAS semantics: beta == 0 never reads C (it may hold garbage or NaN).
            if beta == 0.0 {
                row.fill(0.0);
            } else {
                row.iter_mut().for_each(|v| *v *= beta);
            }
            for (kk, &av) in a[i * k..(i + 1) * k].iter().enumerate() {
                for (v, &bv) in row.iter_mut().zip(&b[kk * n..(kk + 1) * n]) {
                    *v += av * bv;
                }
            }
        });
    }

    /// In-place softmax with `SOFTMAX_GLSL`'s row addressing and causal mask
    /// (`koff == u32::MAX`: no mask).
    pub fn softmax(x: &mut [f32], rows: usize, n: usize, rph: usize, hstride: usize, scale: f32, koff: u32) {
        let xp = SendPtr(x.as_mut_ptr());
        par(rows, rows * n, &|r| {
            let q = r % rph;
            let base = (r / rph) * hstride + q * n;
            let row = unsafe { std::slice::from_raw_parts_mut(xp.get().add(base), n) };
            let lim = if koff == u32::MAX { n } else { n.min(q + koff as usize + 1) };
            let mx = row[..lim].iter().fold(f32::MIN, |m, &v| m.max(v * scale));
            let mut sum = 0f64;
            for v in &row[..lim] {
                sum += ((v * scale) - mx).exp() as f64;
            }
            let inv = (1.0 / sum) as f32;
            for (j, v) in row.iter_mut().enumerate() {
                *v = if j < lim { ((*v * scale) - mx).exp() * inv } else { 0.0 };
            }
        });
    }

    /// LayerNorm (mode 0) / RMSNorm (mode 1) as in `NORM_GLSL`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(x: &[f32], y: &mut [f32], rows: usize, n: usize, g: &[f32], beta: Option<&[f32]>, eps: f32, mode: u32) {
        let yp = SendPtr(y.as_mut_ptr());
        par(rows, rows * n, &|r| {
            let xr = &x[r * n..(r + 1) * n];
            let yr = unsafe { std::slice::from_raw_parts_mut(yp.get().add(r * n), n) };
            let mean = if mode == 0 { xr.iter().map(|&v| v as f64).sum::<f64>() / n as f64 } else { 0.0 };
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for j in 0..n {
                yr[j] = ((xr[j] as f64 - mean) * inv) as f32 * g[j] + beta.map_or(0.0, |b| b[j]);
            }
        });
    }

    /// Multi-head attention on strided rows (`(row_stride, col_off)` per operand) into a
    /// packed `out[sq][h·d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        q: &[f32],
        qv: (usize, usize),
        k: &[f32],
        kv: (usize, usize),
        v: &[f32],
        vv: (usize, usize),
        out: &mut [f32],
        sq: usize,
        sk: usize,
        h: usize,
        d: usize,
        causal: bool,
    ) {
        let scale = 1.0 / (d as f32).sqrt();
        let op = SendPtr(out.as_mut_ptr());
        par(sq * h, sq * sk * h * d, &|t| {
            let (i, hh) = (t / h, t % h);
            let lim = if causal { sk.min(i + (sk - sq) + 1) } else { sk };
            let qr = &q[i * qv.0 + qv.1 + hh * d..][..d];
            let mut s: Vec<f32> = (0..lim)
                .map(|j| {
                    let kr = &k[j * kv.0 + kv.1 + hh * d..][..d];
                    qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let mx = s.iter().fold(f32::MIN, |m, &x| m.max(x));
            let mut sum = 0f32;
            for x in s.iter_mut() {
                *x = (*x - mx).exp();
                sum += *x;
            }
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(i * h * d + hh * d), d) };
            o.fill(0.0);
            for (j, p) in s.iter().enumerate() {
                let vr = &v[j * vv.0 + vv.1 + hh * d..][..d];
                for (ov, &x) in o.iter_mut().zip(vr) {
                    *ov += p / sum * x;
                }
            }
        });
    }

    #[doc(hidden)]
    pub fn act_code(k: u32) -> Activation {
        act_of(k)
    }
}

// ---- tests -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    //! The GPU kernels are checked by transliterating each GLSL `main()` into Rust
    //! (256 threads per workgroup, every barrier-separated phase run for all threads before
    //! the next, the 2-D grid fold included) and comparing against the CPU reference. The
    //! attention plan (scratch layout, offsets, strides, mask offset) is executed with those
    //! emulated kernels. What only the device can check is the GLSL compiler and driver.
    use super::*;

    const MAXX: usize = 65535;

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn vecr(n: usize, seed: u64) -> Vec<f32> {
        let mut r = rng(seed);
        (0..n).map(|_| r()).collect()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> f32 {
        assert_eq!(a.len(), b.len());
        // NaN must fail (f32::max would silently skip it).
        let e = a.iter().zip(b).map(|(x, y)| (x - y).abs() / (1.0 + y.abs())).map(|e| if e.is_nan() { f32::INFINITY } else { e }).fold(0.0, f32::max);
        assert!(e < tol, "max rel err {e} (got {:?}…, want {:?}…)", &a[..a.len().min(4)], &b[..b.len().min(4)]);
        e
    }

    fn grid(groups: usize) -> (usize, usize) {
        let gx = groups.clamp(1, MAXX);
        (gx, groups.max(1).div_ceil(gx))
    }

    // -- emulators ---------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emu_ew(y: &mut [f32], a_is_y: bool, a: &[f32], b: &[f32], total: u32, n: u32, op: u32, actk: u32) {
        let (gx, gy) = grid((total as usize).div_ceil(256));
        for wy in 0..gy {
            for wx in 0..gx {
                for t in 0..256 {
                    let i = (wx * 256 + t + wy * gx * 256) as u32;
                    if i >= total {
                        continue;
                    }
                    let i = i as usize;
                    let ai = if a_is_y { y[i] } else { a[i] };
                    let v = match op {
                        0 => ai + b[i],
                        1 => ai * b[i],
                        2 => cpu::act(ai, Activation::Silu) * b[i],
                        3 => ai + b[i % n as usize],
                        _ => ai,
                    };
                    y[i] = cpu::act(v, cpu::act_code(actk));
                }
            }
        }
    }

    /// Tree reduction over `red[256]` exactly as the shaders do it.
    fn tree(red: &mut [f32; 256], f: impl Fn(f32, f32) -> f32) {
        let mut s = 128;
        while s > 0 {
            for tid in 0..s {
                red[tid] = f(red[tid], red[tid + s]);
            }
            s >>= 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emu_softmax(x: &mut [f32], rows: u32, n: u32, rph: u32, hstride: u32, scale: f32, koff: u32) {
        let (gx, gy) = grid(rows as usize);
        for wy in 0..gy {
            for wx in 0..gx {
                let r = (wx + wy * gx) as u32;
                if r >= rows {
                    continue;
                }
                let q = r % rph;
                let base = ((r / rph) * hstride + q * n) as usize;
                let lim = if koff != u32::MAX { n.min(q + koff + 1) } else { n } as usize;
                let mut red = [0f32; 256];
                for (tid, slot) in red.iter_mut().enumerate() {
                    let mut m = -3.0e38f32;
                    let mut j = tid;
                    while j < lim {
                        m = m.max(x[base + j] * scale);
                        j += 256;
                    }
                    *slot = m;
                }
                tree(&mut red, f32::max);
                let mx = red[0];
                for (tid, slot) in red.iter_mut().enumerate() {
                    let mut s = 0f32;
                    let mut j = tid;
                    while j < lim {
                        s += (x[base + j] * scale - mx).exp();
                        j += 256;
                    }
                    *slot = s;
                }
                tree(&mut red, |a, b| a + b);
                let inv = 1.0 / red[0];
                for tid in 0..256 {
                    let mut j = tid;
                    while j < n as usize {
                        x[base + j] = if j < lim { (x[base + j] * scale - mx).exp() * inv } else { 0.0 };
                        j += 256;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emu_norm(x: &[f32], y: &mut [f32], g: &[f32], bt: &[f32], rows: u32, n: u32, eps: f32, mode: u32, has_beta: u32) {
        let (gx, gy) = grid(rows as usize);
        let n_ = n as usize;
        for wy in 0..gy {
            for wx in 0..gx {
                let r = (wx + wy * gx) as u32;
                if r >= rows {
                    continue;
                }
                let base = r as usize * n_;
                let mut red = [0f32; 256];
                for (tid, slot) in red.iter_mut().enumerate() {
                    let mut s = 0f32;
                    let mut j = tid;
                    while j < n_ {
                        s += x[base + j];
                        j += 256;
                    }
                    *slot = s;
                }
                tree(&mut red, |a, b| a + b);
                let mean = if mode == 0 { red[0] / n as f32 } else { 0.0 };
                for (tid, slot) in red.iter_mut().enumerate() {
                    let mut v = 0f32;
                    let mut j = tid;
                    while j < n_ {
                        let d = x[base + j] - mean;
                        v += d * d;
                        j += 256;
                    }
                    *slot = v;
                }
                tree(&mut red, |a, b| a + b);
                let inv = 1.0 / (red[0] / n as f32 + eps).sqrt();
                for tid in 0..256 {
                    let mut j = tid;
                    while j < n_ {
                        let mut o = (x[base + j] - mean) * inv * g[j];
                        if has_beta != 0 {
                            o += bt[j];
                        }
                        y[base + j] = o;
                        j += 256;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emu_heads(dst: &mut [f32], src: &[f32], s: u32, h: u32, d: u32, hstride: u32, mode: u32, row_stride: u32, col_off: u32) {
        let total = (s * h * d) as usize;
        let (gx, gy) = grid(total.div_ceil(256));
        for wy in 0..gy {
            for wx in 0..gx {
                for t in 0..256 {
                    let i = (wx * 256 + t + wy * gx * 256) as u32;
                    let hd = h * d;
                    if i >= s * hd {
                        continue;
                    }
                    let row = i / hd;
                    let rem = i - row * hd;
                    let hh = rem / d;
                    let dd = rem - hh * d;
                    let packed = (row * row_stride + col_off + rem) as usize;
                    match mode {
                        0 => dst[(hh * hstride + row * d + dd) as usize] = src[packed],
                        1 => dst[(hh * hstride + dd * s + row) as usize] = src[packed],
                        _ => dst[packed] = src[(hh * hstride + row * d + dd) as usize],
                    }
                }
            }
        }
    }

    // -- CPU reference sanity ------------------------------------------------------------

    #[test]
    fn activations_known_values() {
        let c = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        c(cpu::act(1.0, Activation::Gelu), 0.841192);
        c(cpu::act(-1.0, Activation::Gelu), -0.158808);
        c(cpu::act(1.0, Activation::Silu), 0.731059);
        c(cpu::act(-2.0, Activation::Relu), 0.0);
        // No NaN/inf at extremes.
        for x in [-1e4f32, -90.0, 90.0, 1e4] {
            for a in [Activation::Gelu, Activation::Silu] {
                assert!(cpu::act(x, a).is_finite(), "{a:?}({x})");
            }
        }
        c(cpu::act(-1e4, Activation::Gelu), 0.0);
        c(cpu::act(50.0, Activation::Gelu), 50.0);
    }

    #[test]
    fn cpu_softmax_and_norms_are_right() {
        let mut x = vecr(3 * 37, 1);
        cpu::softmax(&mut x, 3, 37, 3, 3 * 37, 0.5, u32::MAX);
        for r in 0..3 {
            let s: f32 = x[r * 37..(r + 1) * 37].iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
        let x = vecr(4 * 300, 2);
        let mut y = vec![0f32; x.len()];
        let g = vec![1f32; 300];
        cpu::norm(&x, &mut y, 4, 300, &g, None, 1e-6, 0);
        for r in 0..4 {
            let row = &y[r * 300..(r + 1) * 300];
            let m: f32 = row.iter().sum::<f32>() / 300.0;
            let v: f32 = row.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / 300.0;
            assert!(m.abs() < 1e-5 && (v - 1.0).abs() < 1e-3, "mean {m} var {v}");
        }
        cpu::norm(&x, &mut y, 4, 300, &g, None, 1e-6, 1);
        let ms: f32 = y[..300].iter().map(|a| a * a).sum::<f32>() / 300.0;
        assert!((ms - 1.0).abs() < 1e-3);
    }

    #[test]
    fn cpu_sgemm_matches_naive() {
        let (m, n, k) = (13, 21, 17);
        let a = vecr(m * k, 3);
        let b = vecr(k * n, 4);
        let mut c = vecr(m * n, 5);
        let c0 = c.clone();
        cpu::sgemm(m, n, k, &a, &b, 0.5, &mut c);
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = 0.5 * c0[i * n + j] + (0..k).map(|t| a[i * k + t] * b[t * n + j]).sum::<f32>();
            }
        }
        close(&c, &want, 1e-5);
    }

    // -- GPU kernels (emulated) vs CPU ---------------------------------------------------

    #[test]
    fn ew_kernel_matches_cpu() {
        for &total in &[1usize, 255, 256, 1000, 70_000] {
            let n = 37usize.min(total);
            let a = vecr(total, 10);
            let b = vecr(total, 11);
            for op in 0..5u32 {
                for actk in 0..4u32 {
                    let blen = if op == 3 { n } else { total };
                    let mut want = vec![0f32; total];
                    cpu::ew(&mut want, &a, &b[..blen], n, op, cpu::act_code(actk));
                    let mut got = vec![9f32; total];
                    emu_ew(&mut got, false, &a, &b[..blen], total as u32, n as u32, op, actk);
                    close(&got, &want, 1e-6);
                    // In place (y == a).
                    let mut inplace = a.clone();
                    emu_ew(&mut inplace, true, &[], &b[..blen], total as u32, n as u32, op, actk);
                    close(&inplace, &want, 1e-6);
                }
            }
        }
    }

    #[test]
    fn softmax_kernel_matches_cpu() {
        // (heads, rph, n, causal koff)
        for &(heads, rph, n, koff) in &[(1usize, 1usize, 1usize, u32::MAX), (1, 5, 300, u32::MAX), (3, 7, 7, 0), (2, 4, 1030, 1026), (2, 3, 513, 510)] {
            let hstride = rph * n + 19; // padded head blocks
            let mut x = vecr(heads * hstride, 20 + n as u64);
            let mut want = x.clone();
            cpu::softmax(&mut want, heads * rph, n, rph, hstride, 0.125, koff);
            emu_softmax(&mut x, (heads * rph) as u32, n as u32, rph as u32, hstride as u32, 0.125, koff);
            close(&x, &want, 2e-5);
        }
    }

    #[test]
    fn norm_kernel_matches_cpu() {
        for &(rows, n) in &[(1usize, 1usize), (3, 255), (5, 768), (2, 4100)] {
            let x: Vec<f32> = vecr(rows * n, 30).iter().map(|v| v * 3.0 + 1.5).collect();
            let g = vecr(n, 31);
            let bt = vecr(n, 32);
            for mode in 0..2u32 {
                for has_beta in 0..2u32 {
                    let mut want = vec![0f32; rows * n];
                    cpu::norm(&x, &mut want, rows, n, &g, (has_beta == 1).then_some(&bt[..]), 1e-5, mode);
                    let mut got = vec![0f32; rows * n];
                    emu_norm(&x, &mut got, &g, &bt, rows as u32, n as u32, 1e-5, mode, has_beta);
                    close(&got, &want, 5e-5);
                }
            }
        }
    }

    /// Run an attention plan with the emulated kernels and a naive GEMM.
    fn run_plan(steps: &[AttnStep], bufs: &mut [Vec<f32>; 5]) {
        let idx = |b: Buf| b as usize;
        for st in steps {
            match *st {
                AttnStep::Heads { dst, src, s, h, d, hstride, mode, row_stride, col_off } => {
                    let srcv = bufs[idx(src.0)][src.1..].to_vec();
                    let dv = &mut bufs[idx(dst.0)][dst.1..];
                    emu_heads(dv, &srcv, s as u32, h as u32, d as u32, hstride as u32, mode, row_stride as u32, col_off as u32);
                }
                AttnStep::Gemm { m, n, k, a, b, c } => {
                    let av = bufs[idx(a.0)][a.1..a.1 + m * k].to_vec();
                    let bv = bufs[idx(b.0)][b.1..b.1 + k * n].to_vec();
                    let cv = &mut bufs[idx(c.0)][c.1..c.1 + m * n];
                    cpu::sgemm(m, n, k, &av, &bv, 0.0, cv);
                }
                AttnStep::Softmax { x, rows, n, rph, hstride, scale, koff } => {
                    let xv = &mut bufs[idx(x.0)][x.1..];
                    emu_softmax(xv, rows as u32, n as u32, rph as u32, hstride as u32, scale, koff);
                }
            }
        }
    }

    #[test]
    fn attention_plan_matches_cpu_attention() {
        // (sq, sk, heads, d, causal, fused qkv)
        let cases = [
            (1usize, 1usize, 1usize, 1usize, false, false),
            (5, 5, 2, 8, true, false),
            (1, 9, 3, 16, true, false), // decode step over a KV cache
            (6, 11, 4, 5, false, false),
            (4, 10, 2, 12, true, false), // prefill chunk with history
            (7, 7, 3, 8, true, true),
            (33, 33, 2, 64, true, true),
        ];
        for &(sq, sk, h, d, causal, fused) in &cases {
            let hd = h * d;
            let (q, k, v, qv, kv, vv);
            if fused {
                let qkv = vecr(sq * 3 * hd, 40 + sq as u64);
                q = qkv.clone();
                k = qkv.clone();
                v = qkv;
                qv = (3 * hd, 0);
                kv = (3 * hd, hd);
                vv = (3 * hd, 2 * hd);
            } else {
                q = vecr(sq * hd, 41);
                k = vecr(sk * hd, 42);
                v = vecr(sk * hd, 43);
                qv = (hd, 0);
                kv = (hd, 0);
                vv = (hd, 0);
            }
            let mut want = vec![0f32; sq * hd];
            cpu::attention(&q, qv, &k, kv, &v, vv, &mut want, sq, sk, h, d, causal);
            for align in [1usize, 16] {
                let (steps, floats) = attn_plan(sq, sk, h, d, causal, align, qv, kv, vv, (hd, 0));
                // Every scratch offset a GEMM binds must be aligned.
                for st in &steps {
                    if let AttnStep::Gemm { a, b, c, .. } = st {
                        assert!(a.1 % align == 0 && b.1 % align == 0 && c.1 % align == 0);
                    }
                }
                let mut bufs = [q.clone(), k.clone(), v.clone(), vec![7f32; sq * hd], vec![f32::NAN; floats]];
                run_plan(&steps, &mut bufs);
                let e = close(&bufs[3], &want, 1e-4);
                assert!(e < 1e-4, "sq={sq} sk={sk} h={h} d={d} causal={causal} fused={fused} align={align}: {e}");
            }
        }
    }

    #[test]
    fn causal_mask_hides_the_future() {
        // With causal attention, changing a future key/value must not change earlier outputs.
        let (s, h, d) = (6, 2, 4);
        let hd = h * d;
        let q = vecr(s * hd, 50);
        let k = vecr(s * hd, 51);
        let mut v = vecr(s * hd, 52);
        let mut o1 = vec![0f32; s * hd];
        cpu::attention(&q, (hd, 0), &k, (hd, 0), &v, (hd, 0), &mut o1, s, s, h, d, true);
        for x in &mut v[5 * hd..] {
            *x += 100.0;
        }
        let mut o2 = vec![0f32; s * hd];
        cpu::attention(&q, (hd, 0), &k, (hd, 0), &v, (hd, 0), &mut o2, s, s, h, d, true);
        assert_eq!(&o1[..5 * hd], &o2[..5 * hd]);
        assert_ne!(&o1[5 * hd..], &o2[5 * hd..]);
    }

    #[test]
    fn gemm_epilogue_glsl_is_generated_for_both_variants() {
        // Shape checks on the shader text (the GEMM itself is device-tested in tests/gemm.rs
        // and tests/nn.rs): the epilogue variant binds a bias and applies `act_fn`.
        assert!(ACT_GLSL.contains("float act_fn(float x, uint k)"));
        assert!(EW_GLSL.contains("ACT"));
        for src in [EW_GLSL, SOFTMAX_GLSL, NORM_GLSL, HEADS_GLSL] {
            // Push blocks fit the shared layout's 32 bytes (8 words).
            let pc = src.split("uniform P {").nth(1).unwrap().split('}').next().unwrap();
            assert!(pc.matches(';').count() <= 8, "push block too large: {pc}");
            assert!(src.matches("binding =").count() <= 6);
        }
    }
}
