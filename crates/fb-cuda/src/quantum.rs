//! A CUDA-Q-style quantum kernel backend: a statevector simulator for up to
//! [`qsim::MAX_QUBITS`] (30) qubits on Apple Silicon.
//!
//! * The state is `complex<f32>` amplitudes in GPU-visible unified memory, split into
//!   chunks so no single buffer exceeds the device's binding range (a 30-qubit state is
//!   8 GiB; Vulkan binds at most 4 GiB). See [`crate::qsim`] for the design.
//! * Gates are queued, fused in f64, and scheduled into **tiled passes**: each pass loads
//!   every amplitude once, applies many gates in fast on-chip memory, and stores it once.
//!   Diagonal gates (phases, CZ, controlled phase) ride along with any pass. A 30-qubit
//!   QFT (~900 gates) is a handful of memory sweeps instead of ~900.
//! * Engines: on Linux the passes run on the GPU through Vulkan (`quantum_tile.comp`,
//!   `quantum_pair.comp`); a multi-core CPU engine runs the same schedule (the tested
//!   reference, the fallback when no GPU is usable, and `FROST_Q_ENGINE=cpu`). On macOS
//!   the Metal per-gate kernel is used up to 28 qubits, the CPU engine above.
//! * Readouts (`norm`, `expect_z`, `prob_one`, `marginal`, `sample_sparse`) stream over
//!   the state in place with f64 accumulation and normalise by the measured norm. They
//!   never allocate a `2^n` array, so they work at 30 qubits on a 16 GB machine.
//!   `amplitudes`/`probabilities`/`sample` return dense `2^n` vectors and are limited to
//!   [`DENSE_MAX_QUBITS`].
//!
//! ```no_run
//! use fb_cuda::{CudaRuntime, quantum::QuantumState};
//! let rt = CudaRuntime::new().unwrap();
//! let mut q = QuantumState::new(&rt, 30).unwrap();  // 8 GiB, |0…0>
//! q.h(0).unwrap();
//! for t in 1..30 { q.cx(t - 1, t).unwrap(); }       // 30-qubit GHZ
//! let shots = q.sample_sparse(1000, 7).unwrap();     // only |0…0> and |1…1>
//! ```

use crate::qsim::{self, mat, Chunks, CpuEngine, Gate, Layout, Op};
use crate::{CudaRuntime, DevicePtr};
use anyhow::{bail, Context, Result};
use std::sync::Arc;

/// Largest register for the dense readouts (`amplitudes`, `probabilities`, `sample`):
/// 2^26 amplitudes = 512 MiB of `(f32, f32)` on the host.
pub const DENSE_MAX_QUBITS: u32 = 26;

/// Which engine evolves the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// GPU when one is usable, else CPU (`FROST_Q_ENGINE=gpu|cpu` overrides).
    Auto,
    Gpu,
    Cpu,
}

/// Construction options. `Default` = `Engine::Auto` and the device's natural chunk size.
#[derive(Clone, Copy, Debug)]
pub struct QOptions {
    pub engine: Engine,
    /// log2 of amplitudes per chunk (default: largest the device binds, at most 2^27 =
    /// 1 GiB; `FROST_Q_CHUNK_BITS`). Small values exercise the multi-chunk paths in tests.
    pub chunk_bits: Option<u32>,
}

impl Default for QOptions {
    fn default() -> Self {
        QOptions { engine: Engine::Auto, chunk_bits: None }
    }
}

/// Counters for the work done so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct QStats {
    /// Gates submitted by the caller.
    pub gates: usize,
    /// Gates left after fusion.
    pub fused: usize,
    /// Memory sweeps executed (tiled passes + chunk-pair sweeps).
    pub sweeps: usize,
    /// Flushes (batches of queued gates executed).
    pub flushes: usize,
}

enum Exec {
    Cpu,
    #[cfg(target_os = "linux")]
    Gpu(GpuTiles),
    #[cfg(target_os = "macos")]
    Metal(crate::Function),
}

#[cfg(target_os = "linux")]
struct GpuTiles {
    tile: Arc<fb_gpu::Kernel>,
    pair: Arc<fb_gpu::Kernel>,
    submit_bytes: u64,
}

/// A simulated quantum register backed by a chunked statevector in unified memory.
pub struct QuantumState {
    rt: Arc<CudaRuntime>,
    n: u32,
    k: u32,
    chunks: Vec<DevicePtr>,
    exec: Exec,
    cpu: CpuEngine,
    pending: Vec<Gate>,
    stats: QStats,
}

/// GPU tile = 2^11 amplitudes = 16 KiB of workgroup memory (the Vulkan guaranteed minimum).
const GPU_TILE_BITS: u32 = 11;
/// CPU tile = 2^13 amplitudes = 64 KiB (fits the M4's 128 KiB L1D per P-core).
const CPU_TILE_BITS: u32 = 13;
/// Default largest chunk: 2^27 amplitudes = 1 GiB.
const DEFAULT_CHUNK_BITS: u32 = 27;

fn env_engine() -> Option<Engine> {
    match std::env::var("FROST_Q_ENGINE").ok()?.to_ascii_lowercase().as_str() {
        "gpu" => Some(Engine::Gpu),
        "cpu" => Some(Engine::Cpu),
        "auto" => Some(Engine::Auto),
        _ => None,
    }
}

/// Bytes the OS reports as available (Linux `MemAvailable`), if known.
pub(crate) fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

impl QuantumState {
    /// Allocate an `n`-qubit register (`1..=30`) initialised to |0…0⟩.
    pub fn new(rt: &Arc<CudaRuntime>, n: u32) -> Result<QuantumState> {
        Self::with_options(rt, n, QOptions::default())
    }

    /// [`QuantumState::new`] with an explicit engine / chunk size.
    pub fn with_options(rt: &Arc<CudaRuntime>, n: u32, opt: QOptions) -> Result<QuantumState> {
        if !(1..=qsim::MAX_QUBITS).contains(&n) {
            bail!("qubit count {n} out of supported range 1..={}", qsim::MAX_QUBITS);
        }
        let bytes = 8u64 << n;
        if let Some(avail) = mem_available() {
            // Leave ~1 GiB for everything else; the state is the only large allocation.
            if bytes + (1u64 << 30) > avail {
                bail!(
                    "{n} qubits need {:.2} GiB for the statevector but only {:.2} GiB of memory is available \
                     (close other programs, or use fewer qubits: each qubit doubles the size)",
                    gib(bytes),
                    gib(avail)
                );
            }
        }
        // The environment steers `Auto` only; an explicit engine choice in code wins.
        let engine = if opt.engine == Engine::Auto { env_engine().unwrap_or(Engine::Auto) } else { opt.engine };
        let k = Self::pick_chunk_bits(rt, n, opt.chunk_bits)?;
        let exec = Self::make_exec(rt, n, k, engine)?;
        let mut chunks = Vec::with_capacity(1usize << (n - k));
        for _ in 0..(1usize << (n - k)) {
            match rt.malloc(8usize << k) {
                Ok(p) => chunks.push(p),
                Err(e) => {
                    for p in chunks {
                        let _ = rt.free(p);
                    }
                    return Err(e).with_context(|| format!("allocating the {n}-qubit statevector ({:.2} GiB)", gib(bytes)));
                }
            }
        }
        let mut q = QuantumState { rt: rt.clone(), n, k, chunks, exec, cpu: CpuEngine::default(), pending: Vec::new(), stats: QStats::default() };
        q.reset()?;
        Ok(q)
    }

    fn pick_chunk_bits(rt: &Arc<CudaRuntime>, n: u32, want: Option<u32>) -> Result<u32> {
        let env = std::env::var("FROST_Q_CHUNK_BITS").ok().and_then(|v| v.parse::<u32>().ok());
        #[allow(unused_mut)]
        let mut max = DEFAULT_CHUNK_BITS;
        #[cfg(target_os = "linux")]
        {
            // One chunk must fit one storage-buffer binding.
            let range = rt.gpu().limits().max_storage_buffer_range as u64;
            let fit = (range / 8).max(1).ilog2();
            max = max.min(fit);
        }
        #[cfg(target_os = "macos")]
        {
            let _ = rt;
            max = 28;
        }
        let k = want.or(env).unwrap_or(max).min(max).min(n).max(1);
        Ok(k)
    }

    #[cfg(target_os = "linux")]
    fn make_exec(rt: &Arc<CudaRuntime>, _n: u32, _k: u32, engine: Engine) -> Result<Exec> {
        if engine == Engine::Cpu {
            return Ok(Exec::Cpu);
        }
        if engine == Engine::Auto && rt.gpu().is_software() {
            return Ok(Exec::Cpu); // llvmpipe would only be a slower CPU engine
        }
        match Self::gpu_tiles(rt) {
            Ok(g) => Ok(Exec::Gpu(g)),
            Err(e) if engine == Engine::Auto => {
                eprintln!("fb-cuda quantum: GPU engine unavailable ({e:#}); using the CPU engine");
                Ok(Exec::Cpu)
            }
            Err(e) => Err(e),
        }
    }

    #[cfg(target_os = "macos")]
    fn make_exec(rt: &Arc<CudaRuntime>, n: u32, _k: u32, engine: Engine) -> Result<Exec> {
        if engine == Engine::Cpu {
            return Ok(Exec::Cpu);
        }
        if n > 28 {
            if engine == Engine::Gpu {
                bail!("the Metal gate kernel supports up to 28 qubits; use Engine::Cpu or Auto for {n}");
            }
            return Ok(Exec::Cpu);
        }
        let module = rt.load_msl(
            include_str!("quantum_kernels.metal"),
            vec![crate::KernelSig {
                name: "qgate".into(),
                params: vec![
                    crate::Param { name: "s".into(), is_pointer: true, byte_size: 8 },
                    crate::Param { name: "p".into(), is_pointer: false, byte_size: std::mem::size_of::<MetalGateParams>() },
                ],
            }],
        )?;
        Ok(Exec::Metal(module.function("qgate")?))
    }

    #[cfg(target_os = "linux")]
    fn gpu_tiles(rt: &Arc<CudaRuntime>) -> Result<GpuTiles> {
        let lim = rt.gpu().limits();
        if (lim.max_compute_shared_memory_size as u64) < (8u64 << GPU_TILE_BITS) {
            bail!("device has {} B of workgroup memory; the tile kernel needs {}", lim.max_compute_shared_memory_size, 8u64 << GPU_TILE_BITS);
        }
        let sig = |name: &str| crate::KernelSig { name: name.into(), params: vec![] };
        let tile = rt.load_glsl(include_str!("quantum_tile.comp"), vec![sig("qtile")]).context("compiling quantum_tile.comp")?;
        let pair = rt.load_glsl(include_str!("quantum_pair.comp"), vec![sig("qpair")]).context("compiling quantum_pair.comp")?;
        let submit_mb: u64 = std::env::var("FROST_Q_SUBMIT_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        Ok(GpuTiles {
            tile: tile.function("qtile")?.fixed_kernel()?,
            pair: pair.function("qpair")?.fixed_kernel()?,
            submit_bytes: submit_mb.max(1) << 20,
        })
    }

    /// "gpu (Vulkan tiles)", "cpu (10 threads)", or "metal".
    pub fn engine_name(&self) -> String {
        match &self.exec {
            Exec::Cpu => format!("cpu ({} threads)", self.cpu.threads),
            #[cfg(target_os = "linux")]
            Exec::Gpu(_) => format!("gpu ({}, tiled passes)", self.rt.device_name()),
            #[cfg(target_os = "macos")]
            Exec::Metal(_) => format!("metal ({})", self.rt.device_name()),
        }
    }

    pub fn stats(&self) -> QStats {
        self.stats
    }

    pub fn num_qubits(&self) -> u32 {
        self.n
    }

    /// Chunk layout: `2^(n-k)` chunks of `2^k` amplitudes.
    pub fn chunk_bits(&self) -> u32 {
        self.k
    }

    fn view(&self) -> Chunks {
        Chunks { ptrs: self.chunks.iter().map(|&p| p as *mut f32).collect(), k: self.k }
    }

    fn layout(&self) -> Layout {
        let tile = match &self.exec {
            #[cfg(target_os = "linux")]
            Exec::Gpu(_) => GPU_TILE_BITS,
            _ => CPU_TILE_BITS,
        };
        Layout::new(self.n, self.k, tile)
    }

    /// Reset to |0…0⟩ (discards queued gates).
    pub fn reset(&mut self) -> Result<()> {
        self.pending.clear();
        self.rt.synchronize()?;
        self.cpu.reset(&self.view());
        Ok(())
    }

    fn check(&self, q: u32) -> Result<()> {
        if q >= self.n {
            bail!("qubit index {q} out of range for {}-qubit register", self.n);
        }
        Ok(())
    }

    /// Queue an arbitrary gate given in f64 (`[m00r,m00i, m01r,m01i, m10r,m10i, m11r,m11i]`).
    pub fn apply_gate(&mut self, target: u32, control: Option<u32>, m: [f64; 8]) -> Result<()> {
        self.check(target)?;
        if let Some(c) = control {
            self.check(c)?;
            if c == target {
                bail!("control and target must differ (both {target})");
            }
        }
        self.pending.push(Gate::new(target, control, m));
        self.stats.gates += 1;
        Ok(())
    }

    /// Apply an arbitrary single-qubit gate given as a row-major complex 2x2 matrix
    /// `[m00r,m00i, m01r,m01i, m10r,m10i, m11r,m11i]`.
    pub fn apply_1q(&mut self, target: u32, m: [f32; 8]) -> Result<()> {
        self.apply_gate(target, None, m.map(|v| v as f64))
    }

    /// Apply a singly-controlled single-qubit gate.
    pub fn apply_controlled_1q(&mut self, control: u32, target: u32, m: [f32; 8]) -> Result<()> {
        self.apply_gate(target, Some(control), m.map(|v| v as f64))
    }

    /// Execute every queued gate (called automatically before any readout).
    pub fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let gates = std::mem::take(&mut self.pending);
        let fused = qsim::fuse(&gates, self.n);
        let l = self.layout();
        let ops = qsim::schedule(&fused, &l);
        self.stats.fused += fused.len();
        self.stats.sweeps += ops.len();
        self.stats.flushes += 1;
        match &self.exec {
            Exec::Cpu => {
                self.rt.synchronize()?;
                self.cpu.run(&self.view(), &l, &ops);
                Ok(())
            }
            #[cfg(target_os = "linux")]
            Exec::Gpu(g) => self.run_gpu(g, &l, &ops),
            #[cfg(target_os = "macos")]
            Exec::Metal(f) => {
                let ops: Vec<(Vec<u8>, usize)> = fused
                    .iter()
                    .map(|g| {
                        let p = MetalGateParams {
                            target: g.target,
                            control: g.control.unwrap_or(0),
                            has_control: g.control.is_some() as u32,
                            n: self.n,
                            m: g.m.map(|v| v as f32),
                        };
                        let bytes = unsafe { std::slice::from_raw_parts(&p as *const MetalGateParams as *const u8, std::mem::size_of::<MetalGateParams>()) };
                        (bytes.to_vec(), 1usize << (self.n - 1))
                    })
                    .collect();
                self.rt.dispatch_serial(f, self.chunks[0], &ops)
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn run_gpu(&self, g: &GpuTiles, l: &Layout, ops: &[Op]) -> Result<()> {
        use crate::vulkan::RawDispatch;
        let plan = qsim::gpu_plan(ops, l, g.submit_bytes);
        let hptr = self.rt.malloc(plan.hdr.len() * 4)?;
        let gptr = match self.rt.malloc(plan.recs.len() * 48) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.rt.free(hptr);
                return Err(e);
            }
        };
        let words = |w: &[u32]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let result = (|| -> Result<()> {
            self.rt.copy_to_device(hptr, &plan.hdr)?;
            self.rt.copy_to_device(gptr, &plan.recs)?;
            let batches: Vec<Vec<RawDispatch>> = plan
                .batches
                .iter()
                .map(|b| {
                    b.iter()
                        .map(|d| match d {
                            qsim::GpuDispatch::Tile { chunk, push, groups } => RawDispatch {
                                kernel: g.tile.clone(),
                                binds: vec![self.chunks[*chunk], hptr, gptr],
                                push: words(push),
                                groups: *groups,
                            },
                            qsim::GpuDispatch::Pair { a, b, push, groups } => RawDispatch {
                                kernel: g.pair.clone(),
                                binds: vec![self.chunks[*a], self.chunks[*b], gptr],
                                push: words(push),
                                groups: *groups,
                            },
                        })
                        .collect()
                })
                .collect();
            self.rt.run_raw(&batches).context("quantum tile batch")
        })();
        let _ = self.rt.free(hptr);
        let _ = self.rt.free(gptr);
        result
    }

    // ---- standard gates -------------------------------------------------------------
    pub fn x(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::X) }
    pub fn y(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::Y) }
    pub fn z(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::Z) }
    pub fn h(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::H) }
    pub fn s(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::S) }
    pub fn sdg(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::SDG) }
    pub fn t(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::T) }
    pub fn tdg(&mut self, q: u32) -> Result<()> { self.apply_gate(q, None, mat::TDG) }
    /// Rotation about X by `theta` radians.
    pub fn rx(&mut self, q: u32, theta: f32) -> Result<()> { self.apply_gate(q, None, mat::rx(theta as f64)) }
    /// Rotation about Y by `theta` radians.
    pub fn ry(&mut self, q: u32, theta: f32) -> Result<()> { self.apply_gate(q, None, mat::ry(theta as f64)) }
    /// Rotation about Z by `theta` radians.
    pub fn rz(&mut self, q: u32, theta: f32) -> Result<()> { self.apply_gate(q, None, mat::rz(theta as f64)) }
    /// Phase gate: |1⟩ → e^{iλ}|1⟩.
    pub fn phase(&mut self, q: u32, lambda: f32) -> Result<()> { self.apply_gate(q, None, mat::phase(lambda as f64)) }
    /// [`QuantumState::phase`] with an f64 angle (QFT angles π/2^k lose bits in f32).
    pub fn phase_f64(&mut self, q: u32, lambda: f64) -> Result<()> { self.apply_gate(q, None, mat::phase(lambda)) }

    // ---- controlled gates -----------------------------------------------------------
    /// Controlled-NOT.
    pub fn cx(&mut self, control: u32, target: u32) -> Result<()> { self.apply_gate(target, Some(control), mat::X) }
    /// Controlled-Y.
    pub fn cy(&mut self, control: u32, target: u32) -> Result<()> { self.apply_gate(target, Some(control), mat::Y) }
    /// Controlled-Z.
    pub fn cz(&mut self, control: u32, target: u32) -> Result<()> { self.apply_gate(target, Some(control), mat::Z) }
    /// Controlled phase: |11⟩ → e^{iλ}|11⟩ (the workhorse of the QFT).
    pub fn cphase(&mut self, control: u32, target: u32, lambda: f32) -> Result<()> {
        self.apply_gate(target, Some(control), mat::phase(lambda as f64))
    }
    /// [`QuantumState::cphase`] with an f64 angle.
    pub fn cphase_f64(&mut self, control: u32, target: u32, lambda: f64) -> Result<()> {
        self.apply_gate(target, Some(control), mat::phase(lambda))
    }

    /// Queue a quantum Fourier transform on qubits `0..n` (inverse if `inverse`), with
    /// f64 angles. Bit order: qubit `n-1` is the most significant (no final swaps).
    pub fn qft(&mut self, inverse: bool) -> Result<()> {
        let n = self.n;
        let mut v = Vec::new();
        let sign = if inverse { -1.0 } else { 1.0 };
        for j in (0..n).rev() {
            v.push(Gate::new(j, None, mat::H));
            for k in 0..j {
                v.push(Gate::new(j, Some(k), mat::phase(sign * std::f64::consts::PI / (1u64 << (j - k)) as f64)));
            }
        }
        if inverse {
            v.reverse();
        }
        self.stats.gates += v.len();
        self.pending.extend(v);
        Ok(())
    }

    // ---- readout (streaming, f64, normalised) ---------------------------------------
    fn ready(&mut self) -> Result<Chunks> {
        self.flush()?;
        self.rt.synchronize()?;
        Ok(self.view())
    }

    /// Σ|a|² of the stored state (1 up to f32 rounding drift; readouts divide by it).
    pub fn norm(&mut self) -> Result<f64> {
        let v = self.ready()?;
        Ok(self.cpu.norm(&v))
    }

    /// P(qubit `q` = 1).
    pub fn prob_one(&mut self, q: u32) -> Result<f64> {
        self.check(q)?;
        let v = self.ready()?;
        Ok(self.cpu.prob_one(&v, q))
    }

    /// Expectation value ⟨Z⟩ of qubit `q` (+1 for |0⟩, −1 for |1⟩), accumulated in f64.
    pub fn expect_z(&mut self, q: u32) -> Result<f32> {
        Ok(self.expect_z_f64(q)? as f32)
    }

    /// [`QuantumState::expect_z`] at full f64 precision.
    pub fn expect_z_f64(&mut self, q: u32) -> Result<f64> {
        self.check(q)?;
        let v = self.ready()?;
        Ok(self.cpu.expect_z(&v, q))
    }

    /// Marginal distribution over `qubits` (≤ 20 of them): entry `i` has bit `j` equal to
    /// the value of `qubits[j]`.
    pub fn marginal(&mut self, qubits: &[u32]) -> Result<Vec<f64>> {
        if qubits.len() > 20 {
            bail!("marginal over at most 20 qubits");
        }
        for &q in qubits {
            self.check(q)?;
        }
        let v = self.ready()?;
        Ok(self.cpu.marginal(&v, qubits))
    }

    /// Sample the full register `shots` times: `(basis index, count)` pairs sorted by index,
    /// without materialising `2^n` probabilities. Deterministic given `seed`.
    pub fn sample_sparse(&mut self, shots: usize, seed: u64) -> Result<Vec<(u64, usize)>> {
        let v = self.ready()?;
        Ok(self.cpu.sample(&v, shots, seed))
    }

    /// One amplitude `(re, im)` (unnormalised).
    pub fn amplitude(&mut self, index: u64) -> Result<(f32, f32)> {
        if index >= 1u64 << self.n {
            bail!("basis index {index} out of range");
        }
        self.ready()?;
        let c = (index >> self.k) as usize;
        let i = (index & ((1u64 << self.k) - 1)) as usize;
        let p = self.chunks[c] as *const f32;
        Ok(unsafe { (*p.add(2 * i), *p.add(2 * i + 1)) })
    }

    fn dense_ok(&self) -> Result<()> {
        if self.n > DENSE_MAX_QUBITS {
            bail!(
                "a dense 2^{} readout does not fit memory; use marginal(), prob_one(), expect_z(), sample_sparse() or amplitude()",
                self.n
            );
        }
        Ok(())
    }

    /// The raw complex amplitudes `(re, im)` as a `Vec` of length `2^n` (n ≤ 26).
    pub fn amplitudes(&mut self) -> Result<Vec<(f32, f32)>> {
        self.dense_ok()?;
        self.ready()?;
        let mut out = Vec::with_capacity(1usize << self.n);
        for &c in &self.chunks {
            let s = unsafe { std::slice::from_raw_parts(c as *const [f32; 2], 1usize << self.k) };
            out.extend(s.iter().map(|a| (a[0], a[1])));
        }
        Ok(out)
    }

    /// Measurement probabilities `|amp|^2 / norm`, length `2^n` (n ≤ 26).
    pub fn probabilities(&mut self) -> Result<Vec<f32>> {
        self.dense_ok()?;
        let norm = self.norm()?;
        let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
        let mut out = Vec::with_capacity(1usize << self.n);
        for &c in &self.chunks {
            let s = unsafe { std::slice::from_raw_parts(c as *const [f32; 2], 1usize << self.k) };
            out.extend(s.iter().map(|a| (((a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64)) * inv) as f32));
        }
        Ok(out)
    }

    /// Dense histogram of `shots` samples, length `2^n` (n ≤ 26). Prefer
    /// [`QuantumState::sample_sparse`] for large registers.
    pub fn sample(&mut self, shots: usize, seed: u64) -> Result<Vec<usize>> {
        self.dense_ok()?;
        let mut counts = vec![0usize; 1usize << self.n];
        for (i, c) in self.sample_sparse(shots, seed)? {
            counts[i as usize] = c;
        }
        Ok(counts)
    }

    /// Device pointers of the chunks (chunk `c` holds basis states `c·2^k .. (c+1)·2^k`).
    pub fn chunk_ptrs(&self) -> &[DevicePtr] {
        &self.chunks
    }

    /// Device pointer to the raw statevector, for interop. Only valid when the state is one
    /// chunk (n ≤ chunk bits, 27 by default); see [`QuantumState::chunk_ptrs`] otherwise.
    pub fn statevector_ptr(&self) -> DevicePtr {
        self.chunks[0]
    }
}

impl Drop for QuantumState {
    fn drop(&mut self) {
        let _ = self.rt.synchronize();
        for &p in &self.chunks {
            let _ = self.rt.free(p);
        }
        // Statevector chunks are huge: don't let the allocation pool keep 8 GiB alive.
        if self.n >= 24 {
            self.rt.trim_pool();
        }
    }
}

/// Matches `struct GateP` in `quantum_kernels.metal` (repr-C, 48 bytes).
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct MetalGateParams {
    target: u32,
    control: u32,
    has_control: u32,
    n: u32,
    m: [f32; 8],
}
