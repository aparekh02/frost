//! Large-statevector engine shared by every `QuantumState` backend (pure `std`, no GPU).
//!
//! The 30-qubit problem: a 2^30-amplitude `complex<f32>` state is 8 GiB. On a 16 GB M4
//! Mac mini that fits once, but not twice, and not in one Vulkan storage-buffer binding
//! (`maxStorageBufferRange` is a `u32`). So:
//!
//! * **Chunked storage.** The state is `2^(n-k)` separate buffers ("chunks") of `2^k`
//!   amplitudes each. Qubits `0..k` are *in-chunk*; qubits `k..n` select the chunk.
//! * **Gate fusion in f64.** Consecutive gates on the same qubit (and same control) are
//!   multiplied in f64 and rounded to f32 once ([`fuse`]); identities are dropped.
//! * **Tiled passes.** Instead of one full sweep of memory per gate, gates are grouped
//!   into [`Pass`]es ([`schedule`]). A pass picks a set of `b` *tile qubits* (the `low`
//!   lowest qubits, always included so loads stay contiguous, plus up to `b - low` others).
//!   The state splits into independent tiles of `2^b` amplitudes; each tile is loaded once
//!   (GPU: into workgroup memory, CPU: into L1), every gate of the pass is applied to it,
//!   and it is stored once. A gate fits a pass when its *target* is a tile qubit; its
//!   control may be anywhere (outside the tile it is constant per tile). **Diagonal gates
//!   (Z, S, T, Rz, phase, CZ, controlled-phase) fit every pass**: when their target is not
//!   a tile qubit that bit is constant per tile too, so they become a per-tile phase. Only
//!   non-diagonal gates whose target selects the chunk need a separate [`Op::Pair`] sweep.
//!   A 30-qubit QFT is ~900 gates; scheduled, it is a handful of memory passes.
//! * **Readouts never copy the state.** Norm, ⟨Z⟩, marginals and sampling stream over the
//!   chunks in place with f64 accumulation, normalised by the measured norm.
//!
//! [`CpuEngine`] executes the schedule on the CPU (all cores). The Vulkan backend runs
//! the *same* schedule with `quantum_tile.comp` / `quantum_pair.comp`, whose index
//! arithmetic mirrors [`apply_pass_tile`] line for line, so the CPU engine is also the
//! reference the GPU path is tested against.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest register supported. 2^31 amplitudes would overflow the 32-bit indices used in
/// the GPU kernels, and at 16 GiB would not fit a 16 GB machine anyway.
pub const MAX_QUBITS: u32 = 30;

/// A gate: a complex 2×2 matrix (row-major `[m00r,m00i, m01r,m01i, m10r,m10i, m11r,m11i]`)
/// on `target`, applied where `control` (if any) is 1. Matrices are kept in f64 until
/// they are scheduled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    pub target: u32,
    pub control: Option<u32>,
    pub m: [f64; 8],
}

impl Gate {
    pub fn new(target: u32, control: Option<u32>, m: [f64; 8]) -> Gate {
        Gate { target, control, m }
    }
    /// Off-diagonal entries are exactly zero (Z, S, T, Rz, phase, CZ, CPhase, …).
    pub fn is_diagonal(&self) -> bool {
        self.m[2] == 0.0 && self.m[3] == 0.0 && self.m[4] == 0.0 && self.m[5] == 0.0
    }
    fn is_identity(&self) -> bool {
        let e = 1e-15;
        (self.m[0] - 1.0).abs() < e && self.m[1].abs() < e && self.m[2].abs() < e && self.m[3].abs() < e
            && self.m[4].abs() < e && self.m[5].abs() < e && (self.m[6] - 1.0).abs() < e && self.m[7].abs() < e
    }
}

/// `a · b` for complex 2×2 matrices in the [`Gate::m`] layout (apply `b` first, then `a`).
pub fn matmul2(a: &[f64; 8], b: &[f64; 8]) -> [f64; 8] {
    let c = |i: usize| (a[2 * i], a[2 * i + 1]);
    let d = |i: usize| (b[2 * i], b[2 * i + 1]);
    let mul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let add = |x: (f64, f64), y: (f64, f64)| (x.0 + y.0, x.1 + y.1);
    // rows of a × columns of b; indices: 0=00, 1=01, 2=10, 3=11
    let r00 = add(mul(c(0), d(0)), mul(c(1), d(2)));
    let r01 = add(mul(c(0), d(1)), mul(c(1), d(3)));
    let r10 = add(mul(c(2), d(0)), mul(c(3), d(2)));
    let r11 = add(mul(c(2), d(1)), mul(c(3), d(3)));
    [r00.0, r00.1, r01.0, r01.1, r10.0, r10.1, r11.0, r11.1]
}

/// Peephole fusion: a gate is multiplied into the previous gate when that previous gate is
/// the last one to touch *both* of its qubits and has the same target and control.
/// (Everything between them acts on other qubits, so it commutes.) Fused identities
/// are removed. Exact in f64; the result is rounded to f32 once, at scheduling.
pub fn fuse(gates: &[Gate], n: u32) -> Vec<Gate> {
    let mut out: Vec<Option<Gate>> = Vec::with_capacity(gates.len());
    let mut last: Vec<Option<usize>> = vec![None; n as usize];
    for g in gates {
        let t = g.target as usize;
        let lt = last[t];
        let same = match (lt, g.control) {
            (Some(i), None) => out[i].is_some_and(|p| p.target == g.target && p.control.is_none()),
            (Some(i), Some(c)) => last[c as usize] == Some(i) && out[i].is_some_and(|p| p.target == g.target && p.control == Some(c)),
            _ => false,
        };
        if same {
            let i = lt.unwrap();
            let p = out[i].as_mut().unwrap();
            p.m = matmul2(&g.m, &p.m);
            continue;
        }
        out.push(Some(*g));
        let i = out.len() - 1;
        last[t] = Some(i);
        if let Some(c) = g.control {
            last[c as usize] = Some(i);
        }
    }
    out.into_iter().flatten().filter(|g| !g.is_identity()).collect()
}

/// How a state is split: `2^(n-k)` chunks of `2^k` amplitudes; tiles of `2^b` amplitudes
/// whose lowest `low` qubits are always tile qubits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub n: u32,
    pub k: u32,
    pub b: u32,
    pub low: u32,
}

impl Layout {
    /// `max_chunk_bits` bounds one buffer (GPU binding range / allocation size);
    /// `tile_bits` is the tile size (11 = 16 KiB of workgroup memory on the GPU).
    pub fn new(n: u32, max_chunk_bits: u32, tile_bits: u32) -> Layout {
        let k = n.min(max_chunk_bits).max(1);
        let b = tile_bits.min(k).max(1);
        let low = 5.min(b);
        Layout { n, k, b, low }
    }
    pub fn chunks(&self) -> usize {
        1usize << (self.n - self.k)
    }
    pub fn chunk_len(&self) -> usize {
        1usize << self.k
    }
}

/// A gate placed in a pass. `ttype` 0: `tpos` is the target's tile position and the gate
/// pairs amplitudes inside the tile. `ttype` 1 (diagonal only): `tpos` is the target's
/// *global* bit, constant per tile, so the gate is a per-tile phase (`m00` or `m11`).
/// `ttype` 2 (diagonal, target in the tile): elementwise phases, no pairing; amplitudes
/// whose factor is exactly 1 (e.g. `m00` of a controlled phase) are not touched.
/// `ctype` 0: no control; 1: `cbit` is the control's tile position; 2: `cbit` is the
/// control's global bit (constant per tile).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TGate {
    pub ttype: u32,
    pub tpos: u32,
    pub ctype: u32,
    pub cbit: u32,
    pub m: [f32; 8],
}

/// One tiled memory pass: tile qubits are `0..layout.low` plus `high` (sorted, each in
/// `low..k`). Tile position `p` is qubit `p` for `p < low`, else `high[p - low]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    pub high: Vec<u32>,
    pub gates: Vec<TGate>,
}

impl Pass {
    pub fn tile_bits(&self, l: &Layout) -> u32 {
        l.low + self.high.len() as u32
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Pass(Pass),
    /// A non-diagonal gate whose target is a chunk-selecting qubit (`>= k`): pairs whole
    /// chunks. Matrix already rounded to f32.
    Pair { target: u32, control: Option<u32>, m: [f32; 8] },
}

fn to_f32(m: &[f64; 8]) -> [f32; 8] {
    m.map(|v| v as f32)
}

/// Greedy scheduler: walk the (fused) gates in order, packing them into tiled passes.
pub fn schedule(gates: &[Gate], l: &Layout) -> Vec<Op> {
    let mut ops = Vec::new();
    let mut high: Vec<u32> = Vec::new();
    let mut cur: Vec<Gate> = Vec::new();
    let slots = (l.b - l.low) as usize;
    let close = |high: &mut Vec<u32>, cur: &mut Vec<Gate>, ops: &mut Vec<Op>| {
        if !cur.is_empty() {
            ops.push(Op::Pass(place(std::mem::take(high), cur, l)));
            cur.clear();
        }
        high.clear();
    };
    for g in gates {
        if g.is_diagonal() {
            cur.push(*g);
            continue;
        }
        let t = g.target;
        if t >= l.k {
            close(&mut high, &mut cur, &mut ops);
            ops.push(Op::Pair { target: t, control: g.control, m: to_f32(&g.m) });
            continue;
        }
        if t < l.low || high.contains(&t) {
            cur.push(*g);
        } else if high.len() < slots {
            high.push(t);
            high.sort_unstable();
            cur.push(*g);
        } else {
            close(&mut high, &mut cur, &mut ops);
            high.push(t);
            cur.push(*g);
        }
    }
    close(&mut high, &mut cur, &mut ops);
    ops
}

fn place(high: Vec<u32>, gates: &[Gate], l: &Layout) -> Pass {
    let pos = |q: u32| -> Option<u32> {
        if q < l.low {
            Some(q)
        } else {
            high.iter().position(|&h| h == q).map(|i| l.low + i as u32)
        }
    };
    let tg = gates
        .iter()
        .map(|g| {
            let (ttype, tpos) = match pos(g.target) {
                Some(p) => (if g.is_diagonal() { 2 } else { 0 }, p),
                None => {
                    debug_assert!(g.is_diagonal());
                    (1, g.target)
                }
            };
            let (ctype, cbit) = match g.control {
                None => (0, 0),
                Some(c) => match pos(c) {
                    Some(p) => (1, p),
                    None => (2, c),
                },
            };
            TGate { ttype, tpos, ctype, cbit, m: to_f32(&g.m) }
        })
        .collect();
    Pass { high, gates: tg }
}

/// Memory sweeps a schedule costs (1 per op), for reporting.
pub fn sweeps(ops: &[Op]) -> usize {
    ops.len()
}

// ------------------------------------------------------------------------------ storage

/// Raw view of a chunked state: `ptrs[c]` points at `2^k` interleaved `(re, im)` f32 pairs.
/// The memory is owned elsewhere (GPU allocations mapped into the process on unified-memory
/// machines, or `Vec`s in tests).
#[derive(Clone)]
pub struct Chunks {
    pub ptrs: Vec<*mut f32>,
    pub k: u32,
}
unsafe impl Send for Chunks {}
unsafe impl Sync for Chunks {}

impl Chunks {
    #[inline]
    unsafe fn get(&self, g: usize) -> [f32; 2] {
        let p = self.ptrs[g >> self.k].add(2 * (g & ((1usize << self.k) - 1)));
        [*p, *p.add(1)]
    }
    /// Mutable view of chunk `c` through a shared `Chunks`: the engines split work so that
    /// no two threads ever touch the same amplitudes, which is what makes this sound.
    ///
    /// # Safety
    /// The caller must hold the only live reference to the amplitudes it reads or writes.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn chunk(&self, c: usize) -> &mut [[f32; 2]] {
        std::slice::from_raw_parts_mut(self.ptrs[c] as *mut [f32; 2], 1usize << self.k)
    }
    pub fn len(&self) -> usize {
        self.ptrs.len() << self.k
    }
    pub fn is_empty(&self) -> bool {
        self.ptrs.is_empty()
    }
}

// ------------------------------------------------------------------------------ threads

/// Worker count for the CPU engine (`FROST_CPU_THREADS`, else all cores).
pub fn threads() -> usize {
    std::env::var("FROST_CPU_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&t: &usize| t > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

/// Run `f(item)` for `item in 0..items`, dynamically load-balanced over `threads` workers
/// (items are claimed in batches of `grain`). Single-threaded when there is little work.
pub(crate) fn par_for(items: usize, grain: usize, threads: usize, f: impl Fn(usize) + Sync) {
    let grain = grain.max(1);
    if threads <= 1 || items <= grain {
        (0..items).for_each(f);
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(items.div_ceil(grain)) {
            s.spawn(|| loop {
                let i0 = next.fetch_add(grain, Ordering::Relaxed);
                if i0 >= items {
                    break;
                }
                for i in i0..(i0 + grain).min(items) {
                    f(i);
                }
            });
        }
    });
}

/// Map-reduce of f64 partial sums over `0..items` (each worker keeps its own accumulator).
fn par_sum<const W: usize>(items: usize, grain: usize, threads: usize, f: impl Fn(usize, &mut [f64; W]) + Sync) -> [f64; W] {
    let grain = grain.max(1);
    if threads <= 1 || items <= grain {
        let mut acc = [0.0; W];
        (0..items).for_each(|i| f(i, &mut acc));
        return acc;
    }
    let next = AtomicUsize::new(0);
    let parts: Vec<[f64; W]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.min(items.div_ceil(grain)))
            .map(|_| {
                s.spawn(|| {
                    let mut acc = [0.0; W];
                    loop {
                        let i0 = next.fetch_add(grain, Ordering::Relaxed);
                        if i0 >= items {
                            break;
                        }
                        for i in i0..(i0 + grain).min(items) {
                            f(i, &mut acc);
                        }
                    }
                    acc
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut acc = [0.0; W];
    for p in parts {
        for w in 0..W {
            acc[w] += p[w];
        }
    }
    acc
}

// ------------------------------------------------------------------------------ kernels

#[inline]
fn cmul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
#[inline]
fn cadd(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
/// Insert a 0 bit at position `p` of `x` (bits at and above `p` move up by one).
#[inline]
pub fn insert0(x: usize, p: u32) -> usize {
    ((x >> p) << (p + 1)) | (x & ((1usize << p) - 1))
}

/// In-chunk base index of tile `t`: `t`'s bits spread over the non-tile qubit positions.
/// Mirrors the GPU kernel: insert `low` zeros at the bottom, then one zero at each high
/// tile qubit in ascending order.
#[inline]
pub fn tile_base(t: usize, l: &Layout, high: &[u32]) -> usize {
    let mut base = t << l.low;
    for &h in high {
        base = insert0(base, h);
    }
    base
}

/// In-chunk offsets of the tile's high part: `off[jh]` = bits of `jh` deposited at the
/// `high` positions.
pub fn high_offsets(high: &[u32]) -> Vec<usize> {
    (0..1usize << high.len())
        .map(|jh| high.iter().enumerate().filter(|(i, _)| (jh >> i) & 1 == 1).map(|(_, &h)| 1usize << h).sum())
        .collect()
}

/// Apply every gate of `pass` to one loaded tile `t[0..2^b]` whose global base index is
/// `gbase`. The GLSL kernel `quantum_tile.comp` does exactly this per workgroup.
pub fn apply_pass_tile(t: &mut [[f32; 2]], gbase: usize, pass: &Pass, b: u32) {
    let half = 1usize << (b - 1);
    // Whole-tile phases (diagonal gate, target and control both constant over the tile)
    // are multiplied together and applied once, before the next gate that needs the data.
    let mut scale = [1.0f32, 0.0];
    let flush = |t: &mut [[f32; 2]], scale: &mut [f32; 2]| {
        if *scale != [1.0, 0.0] {
            for a in t.iter_mut() {
                *a = cmul(*scale, *a);
            }
            *scale = [1.0, 0.0];
        }
    };
    for g in &pass.gates {
        if g.ctype == 2 && (gbase >> g.cbit) & 1 == 0 {
            continue; // control outside the tile is 0 for the whole tile
        }
        let m00 = [g.m[0], g.m[1]];
        let m01 = [g.m[2], g.m[3]];
        let m10 = [g.m[4], g.m[5]];
        let m11 = [g.m[6], g.m[7]];
        if g.ttype == 1 {
            let ph = if (gbase >> g.tpos) & 1 == 1 { m11 } else { m00 };
            if ph == [1.0, 0.0] {
                continue;
            }
            if g.ctype != 1 {
                scale = cmul(ph, scale);
                continue;
            }
            flush(t, &mut scale);
            // Only the half of the tile whose control bit is 1.
            let cmask = 1usize << g.cbit;
            for r in 0..half {
                let j = insert0(r, g.cbit) | cmask;
                t[j] = cmul(ph, t[j]);
            }
            continue;
        }
        flush(t, &mut scale);
        // Pairs (j0, j1 = j0 | target bit). With a tile control, enumerate only the quarter
        // of indices whose control bit is 1: insert a 0 at both positions, then set it.
        let (count, lo, hi, cmask) = if g.ctype == 1 {
            (half >> 1, g.tpos.min(g.cbit), g.tpos.max(g.cbit), 1usize << g.cbit)
        } else {
            (half, g.tpos, 0, 0)
        };
        let skip00 = m00 == [1.0, 0.0];
        for r in 0..count {
            let j0 = if g.ctype == 1 { insert0(insert0(r, lo), hi) | cmask } else { insert0(r, lo) };
            let j1 = j0 | (1usize << g.tpos);
            if g.ttype == 2 {
                if !skip00 {
                    t[j0] = cmul(m00, t[j0]);
                }
                t[j1] = cmul(m11, t[j1]);
            } else {
                let (a0, a1) = (t[j0], t[j1]);
                t[j0] = cadd(cmul(m00, a0), cmul(m01, a1));
                t[j1] = cadd(cmul(m10, a0), cmul(m11, a1));
            }
        }
    }
    flush(t, &mut scale);
}

// ------------------------------------------------------------------------------ CPU engine

thread_local! {
    static TILE: std::cell::RefCell<Vec<[f32; 2]>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Executes schedules and readouts on the CPU, in place over [`Chunks`].
pub struct CpuEngine {
    pub threads: usize,
}

impl Default for CpuEngine {
    fn default() -> Self {
        CpuEngine { threads: threads() }
    }
}

impl CpuEngine {
    /// Run `ops` (from [`schedule`] with layout `l`) on `s`.
    pub fn run(&self, s: &Chunks, l: &Layout, ops: &[Op]) {
        for op in ops {
            match op {
                Op::Pass(p) => self.run_pass(s, l, p),
                Op::Pair { target, control, m } => self.run_pair(s, l, *target, *control, m),
            }
        }
    }

    fn run_pass(&self, s: &Chunks, l: &Layout, p: &Pass) {
        let b = p.tile_bits(l);
        let tiles_per_chunk = 1usize << (l.k - b);
        let items = s.ptrs.len() * tiles_per_chunk;
        let off = high_offsets(&p.high);
        let run = 1usize << l.low;
        let grain = (1usize << 14 >> b).max(1);
        par_for(items, grain, self.threads, |item| {
            let c = item / tiles_per_chunk;
            let ti = item % tiles_per_chunk;
            let base = tile_base(ti, l, &p.high);
            let gbase = (c << l.k) | base;
            // Each worker gathers into its own reusable tile buffer.
            TILE.with(|cell| unsafe {
                let mut buf = cell.borrow_mut();
                if buf.len() < 1usize << b {
                    buf.resize(1usize << b, [0.0; 2]);
                }
                let tile = &mut buf[..1usize << b];
                let ch = s.chunk(c);
                for (jh, o) in off.iter().enumerate() {
                    tile[jh * run..(jh + 1) * run].copy_from_slice(&ch[base + o..base + o + run]);
                }
                apply_pass_tile(tile, gbase, p, b);
                for (jh, o) in off.iter().enumerate() {
                    ch[base + o..base + o + run].copy_from_slice(&tile[jh * run..(jh + 1) * run]);
                }
            });
        });
    }

    fn run_pair(&self, s: &Chunks, l: &Layout, target: u32, control: Option<u32>, m: &[f32; 8]) {
        let tb = 1usize << (target - l.k);
        let n_ch = s.ptrs.len();
        let pairs: Vec<(usize, usize)> = (0..n_ch)
            .filter(|c| c & tb == 0)
            .filter(|c| match control {
                Some(cq) if cq >= l.k => (c >> (cq - l.k)) & 1 == 1,
                _ => true,
            })
            .map(|c| (c, c | tb))
            .collect();
        let local_ctrl = control.filter(|&cq| cq < l.k);
        let blk = 1usize << 14;
        let per = (l.chunk_len() / blk).max(1);
        let m00 = [m[0], m[1]];
        let m01 = [m[2], m[3]];
        let m10 = [m[4], m[5]];
        let m11 = [m[6], m[7]];
        par_for(pairs.len() * per, 1, self.threads, |item| {
            let (c0, c1) = pairs[item / per];
            let start = (item % per) * blk;
            let end = (start + blk).min(l.chunk_len());
            unsafe {
                let x = s.chunk(c0);
                let y = s.chunk(c1);
                for i in start..end {
                    if let Some(cq) = local_ctrl {
                        if (i >> cq) & 1 == 0 {
                            continue;
                        }
                    }
                    let (a0, a1) = (x[i], y[i]);
                    x[i] = cadd(cmul(m00, a0), cmul(m01, a1));
                    y[i] = cadd(cmul(m10, a0), cmul(m11, a1));
                }
            }
        });
    }

    /// Set the state to |0…0⟩.
    pub fn reset(&self, s: &Chunks) {
        let blk = 1usize << 16;
        let per = (1usize << s.k).div_ceil(blk);
        par_for(s.ptrs.len() * per, 1, self.threads, |item| unsafe {
            let ch = s.chunk(item / per);
            let start = (item % per) * blk;
            let end = (start + blk).min(ch.len());
            ch[start..end].fill([0.0, 0.0]);
        });
        unsafe { s.chunk(0)[0] = [1.0, 0.0] };
    }

    /// Σ |a|² (f64). Readouts divide by this so f32 rounding drift in the gates does not
    /// bias probabilities.
    pub fn norm(&self, s: &Chunks) -> f64 {
        let blk = 1usize << 14;
        let total = s.len();
        let blocks = total.div_ceil(blk);
        let r = par_sum::<1>(blocks, 4, self.threads, |bi, acc| {
            let mut sum = 0f64;
            for g in bi * blk..((bi + 1) * blk).min(total) {
                let a = unsafe { s.get(g) };
                sum += (a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64);
            }
            acc[0] += sum;
        });
        r[0]
    }

    /// ⟨Z_q⟩ = P(q=0) − P(q=1), normalised.
    pub fn expect_z(&self, s: &Chunks, q: u32) -> f64 {
        let p1 = self.prob_one(s, q);
        1.0 - 2.0 * p1
    }

    /// P(qubit `q` = 1), normalised.
    pub fn prob_one(&self, s: &Chunks, q: u32) -> f64 {
        let blk = 1usize << 14;
        let total = s.len();
        let blocks = total.div_ceil(blk);
        let r = par_sum::<2>(blocks, 4, self.threads, |bi, acc| {
            let (mut all, mut one) = (0f64, 0f64);
            for g in bi * blk..((bi + 1) * blk).min(total) {
                let a = unsafe { s.get(g) };
                let p = (a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64);
                all += p;
                if (g >> q) & 1 == 1 {
                    one += p;
                }
            }
            acc[0] += all;
            acc[1] += one;
        });
        if r[0] > 0.0 { r[1] / r[0] } else { 0.0 }
    }

    /// Marginal distribution of `qubits` (length `2^qubits.len()`, index bit `i` = value of
    /// `qubits[i]`), normalised. Works at any register size without copying the state.
    pub fn marginal(&self, s: &Chunks, qubits: &[u32]) -> Vec<f64> {
        assert!(qubits.len() <= 20, "marginal over at most 20 qubits");
        let total = s.len();
        let blk = 1usize << 16;
        let blocks = total.div_ceil(blk);
        let width = 1usize << qubits.len();
        let parts = std::sync::Mutex::new(vec![0f64; width]);
        par_for(blocks, 1, self.threads, |bi| {
            let mut local = vec![0f64; width];
            for g in bi * blk..((bi + 1) * blk).min(total) {
                let a = unsafe { s.get(g) };
                let p = (a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64);
                let mut idx = 0;
                for (i, &q) in qubits.iter().enumerate() {
                    idx |= ((g >> q) & 1) << i;
                }
                local[idx] += p;
            }
            let mut all = parts.lock().unwrap();
            for (x, y) in all.iter_mut().zip(local) {
                *x += y;
            }
        });
        let mut v = parts.into_inner().unwrap();
        let sum: f64 = v.iter().sum();
        if sum > 0.0 {
            v.iter_mut().for_each(|x| *x /= sum);
        }
        v
    }

    /// Draw `shots` samples of the full register; returns `(basis index, count)` sorted by
    /// index. Never materialises a `2^n` array: per-block totals (1024 amplitudes each)
    /// plus one pass over only the blocks that were hit. Deterministic given `seed`.
    pub fn sample(&self, s: &Chunks, shots: usize, seed: u64) -> Vec<(u64, usize)> {
        let total = s.len();
        let blk = 1024usize;
        let nb = total.div_ceil(blk);
        // Block totals in parallel.
        let mut tot = vec![0f64; nb];
        {
            let tp = SendPtr(tot.as_mut_ptr());
            par_for(nb, 256, self.threads, |bi| {
                let mut sum = 0f64;
                for g in bi * blk..((bi + 1) * blk).min(total) {
                    let a = unsafe { s.get(g) };
                    sum += (a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64);
                }
                unsafe { *tp.get().add(bi) = sum };
            });
        }
        // Inclusive prefix sums.
        let mut acc = 0f64;
        for t in tot.iter_mut() {
            acc += *t;
            *t = acc;
        }
        let norm = acc;
        let mut rng = SplitMix64::new(seed);
        let mut rs: Vec<f64> = (0..shots).map(|_| rng.next_f64() * norm).collect();
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut out: Vec<(u64, usize)> = Vec::new();
        let mut i = 0;
        while i < rs.len() {
            let r = rs[i];
            let bi = tot.partition_point(|&c| c <= r).min(nb - 1);
            let mut c = if bi == 0 { 0.0 } else { tot[bi - 1] };
            let end = ((bi + 1) * blk).min(total);
            let mut g = bi * blk;
            // Walk the block once for every sample that lands in it.
            while i < rs.len() && (rs[i] < tot[bi] || bi == nb - 1) {
                let r = rs[i];
                loop {
                    let a = unsafe { s.get(g) };
                    let p = (a[0] as f64) * (a[0] as f64) + (a[1] as f64) * (a[1] as f64);
                    if r < c + p || g + 1 == end {
                        break;
                    }
                    c += p;
                    g += 1;
                }
                match out.last_mut() {
                    Some((idx, n)) if *idx == g as u64 => *n += 1,
                    _ => out.push((g as u64, 1)),
                }
                i += 1;
            }
        }
        out
    }
}

pub(crate) struct SendPtr<T>(pub(crate) *mut T);
// Manual impls: derive would demand T: Copy.
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

/// Small, well-mixed PRNG (no dependency), deterministic per seed.
pub struct SplitMix64 {
    s: u64,
}
impl SplitMix64 {
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { s: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1) with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ------------------------------------------------------------------------------ GPU plan

/// One GPU dispatch of a schedule, backend-neutral: which kernel, which chunks it binds,
/// its push-constant words and its workgroup count. Built by [`gpu_plan`], consumed by the
/// Vulkan backend (and by the kernel emulator in the tests).
#[derive(Clone, Debug, PartialEq)]
pub enum GpuDispatch {
    /// `quantum_tile.comp` on chunk `chunk`; push = `[first, count, hdr, chunk]`.
    Tile { chunk: usize, push: [u32; 4], groups: u64 },
    /// `quantum_pair.comp` on chunks `a` (target 0) and `b` (target 1); push = `[len, ctrl, gate]`.
    Pair { a: usize, b: usize, push: [u32; 3], groups: u64 },
}

/// Everything the GPU needs for a schedule: the pass-header words (`hdr[h..]` = k, b,
/// low, nhigh, high…), the placed-gate records (std430 `TG`: 4 u32 + 8 f32 bit patterns),
/// and the dispatches grouped into short submissions of at most `submit_bytes` of memory
/// traffic each (always at least one dispatch per submission).
#[derive(Clone, Debug, Default)]
pub struct GpuPlan {
    pub hdr: Vec<u32>,
    pub recs: Vec<[u32; 12]>,
    pub batches: Vec<Vec<GpuDispatch>>,
}

pub fn gpu_plan(ops: &[Op], l: &Layout, submit_bytes: u64) -> GpuPlan {
    let rec = |ttype: u32, tpos: u32, ctype: u32, cbit: u32, m: &[f32; 8]| {
        let mut r = [ttype, tpos, ctype, cbit, 0, 0, 0, 0, 0, 0, 0, 0];
        for i in 0..8 {
            r[4 + i] = m[i].to_bits();
        }
        r
    };
    let mut plan = GpuPlan::default();
    let chunk_bytes = 8u64 << l.k;
    let mut budget = 0u64;
    plan.batches.push(Vec::new());
    let mut push = |d: GpuDispatch, traffic: u64, batches: &mut Vec<Vec<GpuDispatch>>| {
        if budget > 0 && budget + traffic > submit_bytes {
            batches.push(Vec::new());
            budget = 0;
        }
        budget += traffic;
        batches.last_mut().unwrap().push(d);
    };
    let n_ch = l.chunks();
    for op in ops {
        match op {
            Op::Pass(p) => {
                let h = plan.hdr.len() as u32;
                let b = p.tile_bits(l);
                plan.hdr.extend_from_slice(&[l.k, b, l.low, p.high.len() as u32]);
                plan.hdr.extend_from_slice(&p.high);
                let first = plan.recs.len() as u32;
                plan.recs.extend(p.gates.iter().map(|t| rec(t.ttype, t.tpos, t.ctype, t.cbit, &t.m)));
                let count = p.gates.len() as u32;
                for c in 0..n_ch {
                    let d = GpuDispatch::Tile { chunk: c, push: [first, count, h, c as u32], groups: 1u64 << (l.k - b) };
                    push(d, 2 * chunk_bytes, &mut plan.batches);
                }
            }
            Op::Pair { target, control, m } => {
                let gi = plan.recs.len() as u32;
                plan.recs.push(rec(0, *target, 0, 0, m));
                let tb = 1usize << (target - l.k);
                let local = match control {
                    Some(c) if *c < l.k => *c,
                    _ => u32::MAX,
                };
                for c0 in (0..n_ch).filter(|c| c & tb == 0) {
                    if let Some(cq) = control {
                        if *cq >= l.k && (c0 >> (cq - l.k)) & 1 == 0 {
                            continue;
                        }
                    }
                    let len = 1u32 << l.k;
                    let d = GpuDispatch::Pair { a: c0, b: c0 | tb, push: [len, local, gi], groups: (len as u64).div_ceil(256) };
                    push(d, 4 * chunk_bytes, &mut plan.batches);
                }
            }
        }
    }
    plan.hdr.push(0); // never bind an empty buffer
    if plan.recs.is_empty() {
        plan.recs.push([0; 12]);
    }
    plan.batches.retain(|b| !b.is_empty());
    plan
}

// ------------------------------------------------------------------------------ gates

/// Standard gate matrices in f64 (exact constants, rounded to f32 only once scheduled).
pub mod mat {
    use std::f64::consts::FRAC_1_SQRT_2 as R;
    pub const X: [f64; 8] = [0., 0., 1., 0., 1., 0., 0., 0.];
    pub const Y: [f64; 8] = [0., 0., 0., -1., 0., 1., 0., 0.];
    pub const Z: [f64; 8] = [1., 0., 0., 0., 0., 0., -1., 0.];
    pub const H: [f64; 8] = [R, 0., R, 0., R, 0., -R, 0.];
    pub const S: [f64; 8] = [1., 0., 0., 0., 0., 0., 0., 1.];
    pub const SDG: [f64; 8] = [1., 0., 0., 0., 0., 0., 0., -1.];
    pub const T: [f64; 8] = [1., 0., 0., 0., 0., 0., R, R];
    pub const TDG: [f64; 8] = [1., 0., 0., 0., 0., 0., R, -R];
    pub fn rx(th: f64) -> [f64; 8] {
        let (c, s) = ((th / 2.).cos(), (th / 2.).sin());
        [c, 0., 0., -s, 0., -s, c, 0.]
    }
    pub fn ry(th: f64) -> [f64; 8] {
        let (c, s) = ((th / 2.).cos(), (th / 2.).sin());
        [c, 0., -s, 0., s, 0., c, 0.]
    }
    pub fn rz(th: f64) -> [f64; 8] {
        let (c, s) = ((th / 2.).cos(), (th / 2.).sin());
        [c, -s, 0., 0., 0., 0., c, s]
    }
    pub fn phase(l: f64) -> [f64; 8] {
        [1., 0., 0., 0., 0., 0., l.cos(), l.sin()]
    }
}

// ------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense f64 reference simulator, one gate at a time.
    fn reference(n: u32, gates: &[Gate]) -> Vec<[f64; 2]> {
        let mut s = vec![[0f64; 2]; 1 << n];
        s[0] = [1.0, 0.0];
        for g in gates {
            let m = g.m;
            for i in 0..(1usize << n) {
                if (i >> g.target) & 1 == 1 {
                    continue;
                }
                if let Some(c) = g.control {
                    if (i >> c) & 1 == 0 {
                        continue;
                    }
                }
                let j = i | (1 << g.target);
                let (a, b) = (s[i], s[j]);
                let mul = |x: f64, y: f64, z: [f64; 2]| [x * z[0] - y * z[1], x * z[1] + y * z[0]];
                let p = mul(m[0], m[1], a);
                let q = mul(m[2], m[3], b);
                let r = mul(m[4], m[5], a);
                let t = mul(m[6], m[7], b);
                s[i] = [p[0] + q[0], p[1] + q[1]];
                s[j] = [r[0] + t[0], r[1] + t[1]];
            }
        }
        s
    }

    fn random_circuit(n: u32, len: usize, seed: u64) -> Vec<Gate> {
        let mut r = SplitMix64::new(seed);
        let mut gates = Vec::new();
        for _ in 0..len {
            let t = (r.next_u64() % n as u64) as u32;
            let ctl = if n > 1 && r.next_f64() < 0.4 {
                let mut c = (r.next_u64() % (n as u64 - 1)) as u32;
                if c >= t {
                    c += 1;
                }
                Some(c)
            } else {
                None
            };
            let th = r.next_f64() * std::f64::consts::TAU;
            let m = match r.next_u64() % 9 {
                0 => mat::H,
                1 => mat::X,
                2 => mat::T,
                3 => mat::rz(th),
                4 => mat::rx(th),
                5 => mat::ry(th),
                6 => mat::phase(th),
                7 => mat::S,
                _ => mat::Y,
            };
            gates.push(Gate::new(t, ctl, m));
            // Runs of same-qubit gates exercise fusion.
            if r.next_f64() < 0.2 {
                gates.push(Gate::new(t, ctl, mat::rz(th * 0.5)));
            }
        }
        gates
    }

    struct Owned {
        bufs: Vec<Vec<f32>>,
        chunks: Chunks,
    }
    fn alloc(l: &Layout) -> Owned {
        let mut bufs: Vec<Vec<f32>> = (0..l.chunks()).map(|_| vec![0f32; 2 * l.chunk_len()]).collect();
        let ptrs = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let chunks = Chunks { ptrs, k: l.k };
        Owned { bufs, chunks }
    }

    fn run(n: u32, kmax: u32, b: u32, gates: &[Gate], threads: usize) -> (Owned, Layout, Vec<Op>) {
        let l = Layout::new(n, kmax, b);
        let o = alloc(&l);
        let e = CpuEngine { threads };
        e.reset(&o.chunks);
        let ops = schedule(&fuse(gates, n), &l);
        e.run(&o.chunks, &l, &ops);
        (o, l, ops)
    }

    /// `max` that propagates NaN (`f64::max` silently drops it, which would hide a NaN state).
    fn nan_max(a: f64, b: f64) -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    }

    fn max_err(o: &Owned, want: &[[f64; 2]]) -> f64 {
        let mut e = 0f64;
        for (g, w) in want.iter().enumerate() {
            let a = unsafe { o.chunks.get(g) };
            e = nan_max(nan_max(e, (a[0] as f64 - w[0]).abs()), (a[1] as f64 - w[1]).abs());
        }
        e
    }

    #[test]
    fn matches_reference_across_layouts() {
        for n in 1..=12u32 {
            for &(kmax, b) in &[(30, 11), (n.saturating_sub(2).max(1), 3), (n.saturating_sub(1).max(1), 6), (2, 2), (1, 1)] {
                for seed in 0..3 {
                    let gates = random_circuit(n, 60 + 10 * n as usize, seed * 100 + n as u64);
                    let want = reference(n, &gates);
                    let (o, l, _) = run(n, kmax, b, &gates, 3);
                    let e = max_err(&o, &want);
                    assert!(e < 2e-5, "n={n} layout={l:?} seed={seed}: max err {e}");
                }
            }
        }
    }

    #[test]
    fn fusion_is_exact_and_shrinks() {
        let n = 6;
        let gates = random_circuit(n, 300, 7);
        let f = fuse(&gates, n);
        assert!(f.len() < gates.len(), "{} -> {}", gates.len(), f.len());
        let a = reference(n, &gates);
        let b = reference(n, &f);
        for (x, y) in a.iter().zip(&b) {
            assert!((x[0] - y[0]).abs() < 1e-12 && (x[1] - y[1]).abs() < 1e-12);
        }
        // H·H = I disappears entirely.
        assert!(fuse(&[Gate::new(0, None, mat::H), Gate::new(0, None, mat::H)], 1).is_empty());
    }

    #[test]
    fn diagonal_gates_never_break_a_pass() {
        // QFT-like: one H per qubit and lots of controlled phases.
        let n = 20;
        let l = Layout::new(n, 17, 11);
        let mut g = Vec::new();
        for j in (0..n).rev() {
            g.push(Gate::new(j, None, mat::H));
            for k in 0..j {
                g.push(Gate::new(j, Some(k), mat::phase(std::f64::consts::PI / (1u64 << (j - k)) as f64)));
            }
        }
        let ops = schedule(&fuse(&g, n), &l);
        // 3 chunk-selecting H's need pair sweeps; the other 17 H's need ceil(12/6)+... passes.
        assert!(ops.len() <= 8, "{} ops for {} gates", ops.len(), g.len());
    }

    #[test]
    fn readouts() {
        let n = 10;
        let mut g = vec![Gate::new(0, None, mat::H)];
        for q in 1..n {
            g.push(Gate::new(q, Some(q - 1), mat::X)); // GHZ
        }
        g.push(Gate::new(3, None, mat::ry(0.7)));
        let want = reference(n, &g);
        let (o, l, _) = run(n, 7, 4, &g, 4);
        let e = CpuEngine { threads: 4 };
        assert!((e.norm(&o.chunks) - 1.0).abs() < 1e-6);
        for q in 0..n {
            let p1: f64 = want.iter().enumerate().filter(|(i, _)| (i >> q) & 1 == 1).map(|(_, a)| a[0] * a[0] + a[1] * a[1]).sum();
            assert!((e.prob_one(&o.chunks, q) - p1).abs() < 1e-6, "q{q}");
            assert!((e.expect_z(&o.chunks, q) - (1.0 - 2.0 * p1)).abs() < 2e-6);
        }
        let m = e.marginal(&o.chunks, &[0, 9]);
        let p = |i: usize| want.iter().enumerate().filter(|(g, _)| ((g & 1) | (((g >> 9) & 1) << 1)) == i).map(|(_, a)| a[0] * a[0] + a[1] * a[1]).sum::<f64>();
        for (i, mi) in m.iter().enumerate() {
            assert!((mi - p(i)).abs() < 1e-6, "marginal {i}");
        }
        let shots = 200_000;
        let smp = e.sample(&o.chunks, shots, 42);
        assert_eq!(smp.iter().map(|x| x.1).sum::<usize>(), shots);
        for (idx, cnt) in &smp {
            let pi = want[*idx as usize][0].powi(2) + want[*idx as usize][1].powi(2);
            let f = *cnt as f64 / shots as f64;
            assert!(pi > 0.0 && (f - pi).abs() < 5.0 * (pi / shots as f64).sqrt() + 1e-4, "idx {idx}: {f} vs {pi}");
        }
        let _ = l;
    }

    #[test]
    fn single_thread_equals_multi_thread() {
        let n = 14;
        let g = random_circuit(n, 200, 9);
        let (a, _, _) = run(n, 11, 8, &g, 1);
        let (b, _, _) = run(n, 11, 8, &g, 6);
        assert_eq!(a.bufs, b.bufs);
    }

    // ---- GLSL emulator ------------------------------------------------------------
    // A literal transcription of quantum_tile.comp / quantum_pair.comp `main()` (u32
    // arithmetic, 256 threads, every barrier-separated phase run for all threads before
    // the next), driven by exactly the buffers and dispatches `gpu_plan` produces, with the
    // grid folded the way `CudaRuntime::run_raw` folds it. If this matches the f64
    // reference, the packing, the plan and the kernels' index math are right; what remains
    // untested off-device is the GLSL compiler and the driver.
    const MAXX: u64 = 65535;
    fn f(bits: u32) -> f32 {
        f32::from_bits(bits)
    }
    fn gcmul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
    }
    fn gins(x: u32, p: u32) -> u32 {
        ((x >> p) << (p + 1)) | (x & ((1u32 << p) - 1))
    }
    fn is_one(v: [f32; 2]) -> bool {
        v[0] == 1.0 && v[1] == 0.0
    }
    fn mm(r: &[u32; 12], i: usize) -> [f32; 2] {
        [f(r[4 + 2 * i]), f(r[5 + 2 * i])]
    }

    fn emu_tile(s: &mut [[f32; 2]], hdr: &[u32], gates: &[[u32; 12]], pc: [u32; 4], groups: u64) {
        let (first, count, h, chunk) = (pc[0], pc[1], pc[2] as usize, pc[3]);
        let gx = groups.clamp(1, MAXX);
        let gy = groups.div_ceil(gx).max(1);
        for wy in 0..gy {
            for wx in 0..gx {
                let k = hdr[h];
                let b = hdr[h + 1];
                let low = hdr[h + 2];
                let nh = hdr[h + 3];
                let tile = (wx + wy * gx) as u32;
                if tile >= (1u32 << (k - b)) {
                    continue;
                }
                let chunk_index = |j: u32, base: u32| -> u32 {
                    let mut idx = base | (j & ((1u32 << low) - 1));
                    let jh = j >> low;
                    for i in 0..nh {
                        if (jh >> i) & 1 != 0 {
                            idx |= 1u32 << hdr[h + 4 + i as usize];
                        }
                    }
                    idx
                };
                let mut base = tile << low;
                for i in 0..nh {
                    base = gins(base, hdr[h + 4 + i as usize]);
                }
                let gbase = (chunk << k) | base;
                let size = 1u32 << b;
                let half = size >> 1;
                let mut t = vec![[0f32; 2]; 2048];
                for tid in 0..256u32 {
                    let mut j = tid;
                    while j < size {
                        t[j as usize] = s[chunk_index(j, base) as usize];
                        j += 256;
                    }
                }
                let mut scale = [1.0f32, 0.0];
                let scale_all = |t: &mut Vec<[f32; 2]>, sc: [f32; 2]| {
                    for tid in 0..256u32 {
                        let mut j = tid;
                        while j < size {
                            t[j as usize] = gcmul(sc, t[j as usize]);
                            j += 256;
                        }
                    }
                };
                for gi in 0..count {
                    let r = &gates[(first + gi) as usize];
                    let (ttype, tpos, ctype, cbit) = (r[0], r[1], r[2], r[3]);
                    if ctype == 2 && ((gbase >> cbit) & 1) == 0 {
                        continue;
                    }
                    let (m00, m01, m10, m11) = (mm(r, 0), mm(r, 1), mm(r, 2), mm(r, 3));
                    if ttype == 1 {
                        let ph = if (gbase >> tpos) & 1 != 0 { m11 } else { m00 };
                        if is_one(ph) {
                            continue;
                        }
                        if ctype != 1 {
                            scale = gcmul(ph, scale);
                            continue;
                        }
                        if !is_one(scale) {
                            scale_all(&mut t, scale);
                            scale = [1.0, 0.0];
                        }
                        let cm = 1u32 << cbit;
                        for tid in 0..256u32 {
                            let mut rr = tid;
                            while rr < half {
                                let j = gins(rr, cbit) | cm;
                                t[j as usize] = gcmul(ph, t[j as usize]);
                                rr += 256;
                            }
                        }
                        continue;
                    }
                    if !is_one(scale) {
                        scale_all(&mut t, scale);
                        scale = [1.0, 0.0];
                    }
                    let (mut cnt, mut lo, mut hi, mut cmask) = (half, tpos, 0u32, 0u32);
                    if ctype == 1 {
                        cnt = half >> 1;
                        lo = tpos.min(cbit);
                        hi = tpos.max(cbit);
                        cmask = 1u32 << cbit;
                    }
                    let skip00 = is_one(m00);
                    let tb = 1u32 << tpos;
                    for tid in 0..256u32 {
                        let mut rr = tid;
                        while rr < cnt {
                            let j0 = if ctype == 1 { gins(gins(rr, lo), hi) | cmask } else { gins(rr, lo) };
                            let j1 = j0 | tb;
                            let (j0, j1) = (j0 as usize, j1 as usize);
                            if ttype == 2 {
                                if !skip00 {
                                    t[j0] = gcmul(m00, t[j0]);
                                }
                                t[j1] = gcmul(m11, t[j1]);
                            } else {
                                let (a0, a1) = (t[j0], t[j1]);
                                let x = (gcmul(m00, a0), gcmul(m01, a1));
                                let y = (gcmul(m10, a0), gcmul(m11, a1));
                                t[j0] = [x.0[0] + x.1[0], x.0[1] + x.1[1]];
                                t[j1] = [y.0[0] + y.1[0], y.0[1] + y.1[1]];
                            }
                            rr += 256;
                        }
                    }
                }
                if !is_one(scale) {
                    scale_all(&mut t, scale);
                }
                for tid in 0..256u32 {
                    let mut j = tid;
                    while j < size {
                        s[chunk_index(j, base) as usize] = t[j as usize];
                        j += 256;
                    }
                }
            }
        }
    }

    fn emu_pair(a: &mut [[f32; 2]], bv: &mut [[f32; 2]], gates: &[[u32; 12]], pc: [u32; 3], groups: u64) {
        let gx = groups.clamp(1, MAXX);
        let gy = groups.div_ceil(gx).max(1);
        for wy in 0..gy {
            for wx in 0..gx {
                for tid in 0..256u64 {
                    let i = (wx * 256 + tid + wy * gx * 256) as u32;
                    if i >= pc[0] {
                        continue;
                    }
                    if pc[1] != 0xFFFF_FFFF && ((i >> pc[1]) & 1) == 0 {
                        continue;
                    }
                    let r = &gates[pc[2] as usize];
                    let (m00, m01, m10, m11) = (mm(r, 0), mm(r, 1), mm(r, 2), mm(r, 3));
                    let (a0, a1) = (a[i as usize], bv[i as usize]);
                    let x = (gcmul(m00, a0), gcmul(m01, a1));
                    let y = (gcmul(m10, a0), gcmul(m11, a1));
                    a[i as usize] = [x.0[0] + x.1[0], x.0[1] + x.1[1]];
                    bv[i as usize] = [y.0[0] + y.1[0], y.0[1] + y.1[1]];
                }
            }
        }
    }

    #[test]
    fn gpu_kernels_emulated_match_reference() {
        for n in 1..=13u32 {
            for &kmax in &[30u32, n.saturating_sub(1).max(1), n.saturating_sub(3).max(1)] {
                for seed in 0..2 {
                    let gates = random_circuit(n, 50 + 10 * n as usize, 1000 + seed * 31 + n as u64);
                    let want = reference(n, &gates);
                    let l = Layout::new(n, kmax, 11);
                    let ops = schedule(&fuse(&gates, n), &l);
                    // A tiny submit budget forces many submissions (each must stay non-empty).
                    let plan = gpu_plan(&ops, &l, 1);
                    assert!(plan.batches.iter().all(|b| !b.is_empty()));
                    let mut ch: Vec<Vec<[f32; 2]>> = vec![vec![[0.0; 2]; l.chunk_len()]; l.chunks()];
                    ch[0][0] = [1.0, 0.0];
                    for d in plan.batches.iter().flatten() {
                        match d {
                            GpuDispatch::Tile { chunk, push, groups } => emu_tile(&mut ch[*chunk], &plan.hdr, &plan.recs, *push, *groups),
                            GpuDispatch::Pair { a, b, push, groups } => {
                                let (lo, hi) = ch.split_at_mut(*b);
                                emu_pair(&mut lo[*a], &mut hi[0], &plan.recs, *push, *groups);
                            }
                        }
                    }
                    let mut e = 0f64;
                    for (g, w) in want.iter().enumerate() {
                        let a = ch[g >> l.k][g & (l.chunk_len() - 1)];
                        e = nan_max(nan_max(e, (a[0] as f64 - w[0]).abs()), (a[1] as f64 - w[1]).abs());
                    }
                    assert!(e < 2e-5, "n={n} layout={l:?} seed={seed}: emulated GPU max err {e}");
                }
            }
        }
    }

    #[test]
    fn gpu_plan_respects_submit_budget_and_grid() {
        let n = 30;
        let l = Layout::new(n, 27, 11);
        let mut g = vec![Gate::new(29, None, mat::H), Gate::new(3, Some(28), mat::X)];
        for q in 0..n {
            g.push(Gate::new(q, None, mat::H));
        }
        let ops = schedule(&fuse(&g, n), &l);
        let plan = gpu_plan(&ops, &l, 2u64 << 30);
        for b in &plan.batches {
            // 2 GiB budget = one 1 GiB-chunk tile dispatch (2 GiB traffic) per submission.
            assert_eq!(b.len(), 1);
        }
        let mut tiles = 0;
        for d in plan.batches.iter().flatten() {
            if let GpuDispatch::Tile { push, groups, .. } = d {
                // A pass's tile is low + |high| bits (sparse passes use smaller tiles).
                let (k, b) = (plan.hdr[push[2] as usize], plan.hdr[push[2] as usize + 1]);
                assert!(b <= 11 && b >= l.low);
                assert_eq!(*groups, 1u64 << (k - b));
                assert!(*groups > 65535); // beyond one grid row: folded to 2-D by run_raw
                tiles += 1;
            }
        }
        assert!(tiles > 0);
        // H(29)…H(29) fuse to identity and vanish; H(27) and H(28) select chunks: 8 chunks
        // -> 4 chunk pairs each. CX(28->3) has an in-chunk target, so it rides in a pass.
        let pairs = plan.batches.iter().flatten().filter(|d| matches!(d, GpuDispatch::Pair { .. })).count();
        assert_eq!(pairs, 4 + 4);

        // A chunk-selecting control on a chunk-selecting target visits only half the pairs.
        let ops = schedule(&fuse(&[Gate::new(29, Some(28), mat::X)], n), &l);
        let plan = gpu_plan(&ops, &l, u64::MAX);
        let pairs = plan.batches.iter().flatten().filter(|d| matches!(d, GpuDispatch::Pair { .. })).count();
        assert_eq!(pairs, 2);
    }

    /// The 30-qubit acceptance test (8 GiB; needs ~9 GB free RAM). Run with
    /// `--ignored --nocapture`. QFT then inverse QFT of a basis state must return it.
    #[test]
    #[ignore]
    fn thirty_qubits_qft_roundtrip() {
        let n: u32 = std::env::var("QSIM_N").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
        let l = Layout::new(n, 27, 13);
        let o = alloc(&l);
        let e = CpuEngine::default();
        let x: usize = 0x0B38_E967 & ((1usize << n) - 1);
        let mut g = Vec::new();
        for q in 0..n {
            if (x >> q) & 1 == 1 {
                g.push(Gate::new(q, None, mat::X));
            }
        }
        let qft = |g: &mut Vec<Gate>, inv: bool| {
            let sign = if inv { -1.0 } else { 1.0 };
            let mut v = Vec::new();
            for j in (0..n).rev() {
                v.push(Gate::new(j, None, mat::H));
                for k in 0..j {
                    v.push(Gate::new(j, Some(k), mat::phase(sign * std::f64::consts::PI / (1u64 << (j - k)) as f64)));
                }
            }
            if inv {
                v.reverse();
            }
            g.extend(v);
        };
        qft(&mut g, false);
        let mid = g.len();
        qft(&mut g, true);
        let t0 = std::time::Instant::now();
        e.reset(&o.chunks);
        let ops1 = schedule(&fuse(&g[..mid], n), &l);
        e.run(&o.chunks, &l, &ops1);
        let t_qft = t0.elapsed();
        let uni = e.marginal(&o.chunks, &[0, 7, n - 1]);
        let ops2 = schedule(&fuse(&g[mid..], n), &l);
        e.run(&o.chunks, &l, &ops2);
        let t_all = t0.elapsed();
        let norm = e.norm(&o.chunks);
        let px = { let a = unsafe { o.chunks.get(x) }; (a[0] as f64).powi(2) + (a[1] as f64).powi(2) } / norm;
        let smp = e.sample(&o.chunks, 1000, 1);
        eprintln!(
            "n={n}: {} gates -> {}+{} memory sweeps; QFT {:.2?}, QFT+QFT^-1 {:.2?}; norm-1 = {:.2e}; P(x) = {:.8}; \
             marginal after QFT = {:?}; samples = {:?}",
            g.len(), ops1.len(), ops2.len(), t_qft, t_all, norm - 1.0, px, uni, smp
        );
        assert!(px > 0.9999, "P(x) = {px}");
        assert!(uni.iter().all(|p| (p - 0.125).abs() < 1e-4), "{uni:?}");
        assert_eq!(smp, vec![(x as u64, 1000)]);
    }
}
