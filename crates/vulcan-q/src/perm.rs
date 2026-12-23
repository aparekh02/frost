//! Bitsliced permutation simulation: the right representation for a reversible oracle
//! under a Hadamard layer, and the one that actually reaches large `m`.
//!
//! # Why this exists next to the decision diagram
//!
//! After `H^⊗m` the state of a Grover oracle is `2^m` basis states at **identical**
//! amplitude `2^(−m/2)`, and every subsequent gate (`X`, `CX`, `CCX`) is a *permutation of
//! basis states*. Nothing ever interferes. So the entire quantum state is a **set of `2^m`
//! bitstrings**, and the amplitude is one global scalar.
//!
//! A decision diagram can represent that, but it pays for machinery the state does not
//! need: exact amplitude arithmetic, canonical hash-consing, and — the killer — an
//! immutable node structure, so every gate rebuilds the path from the root down to its
//! level. On the 2,593-qubit SHA-256 oracle that measured **266 s at m=0** and did not
//! finish m=4 inside 2,700 s. Decision diagrams earn their cost when amplitudes matter
//! (phases, interference, `Γ`, diffusion). For a pure permutation they are the wrong tool.
//!
//! Here the state is stored **transposed**: one bit-row per qubit, `2^m` bits wide, so
//! branch `i` occupies bit `i` of every row. Then
//!
//! ```text
//!     X(a)        row[a] = !row[a]
//!     CX(a,b)     row[b] ^= row[a]
//!     CCX(a,b,c)  row[c] ^= row[a] & row[b]
//! ```
//!
//! Each gate is a handful of word operations per 64 branches, and the cost per gate is
//! **independent of the register width**. 64 branches advance per instruction.
//!
//! # Tiling: why `m` stops being a memory question
//!
//! The branches are completely independent — no gate ever mixes them. So rather than
//! streaming all `2^m` branches past each gate in turn (which is RAM-bandwidth bound and
//! needs `n·2^m` bits resident), the circuit runs **tile by tile**: take `B` branches, run
//! the *entire* 601,076-gate circuit on them, reduce, discard, move on.
//!
//! With `B` chosen so the tile's working set (`rows × B / 8` bytes) fits in L2, the whole
//! circuit runs at cache bandwidth rather than memory bandwidth, and tiles are
//! embarrassingly parallel across cores with **zero sharing** — no locks, no atomics in
//! the inner loop, no false sharing.
//!
//! The consequence is that resident memory no longer depends on `m` at all. What depends
//! on `m` is how much of the *answer* you choose to keep, which is [`Output`].
//!
//! # Liveness: using fewer rows than qubits
//!
//! A reversible circuit names 2,593 qubits, but few are live at once — a schedule word is
//! consumed sixteen rounds later and then dead, an ancilla is reused. Because this is a
//! classical simulation, a row can be recycled as soon as no later gate reads it. That
//! shrinks the tile, which lets more threads' tiles sit in cache at once. Rows pinned by
//! [`Output`] (and the search rows) are never recycled.

use crate::fx::FxHashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// A gate in the source circuit, naming qubits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    X(u32),
    Cx(u32, u32),
    Ccx(u32, u32, u32),
}

/// A reversible circuit over `n` qubits.
#[derive(Clone, Debug)]
pub struct PermCircuit {
    pub n: usize,
    pub ops: Vec<Op>,
}

impl PermCircuit {
    pub fn toffoli_count(&self) -> usize {
        self.ops.iter().filter(|o| matches!(o, Op::Ccx(..))).count()
    }
}

/// What to keep from the run. This is the knob that trades memory against how much of the
/// answer survives.
#[derive(Clone, Debug)]
pub enum Output {
    /// Keep nothing. Each tile is reduced on the fly into a leading-zero histogram over
    /// the chosen big-endian bit order — the Bitcoin difficulty test, computed for every
    /// threshold at once. Memory is `O(tile)`, so `m` is bounded only by time.
    Count { msb_order: Vec<u32>, max_zeros: u32 },
    /// Keep the given qubits' rows for every branch, tile-major. Costs
    /// `rows × 2^m / 8` bytes, spilled to a file when that exceeds the RAM budget.
    Rows(Vec<u32>),
}

/// Tuning. Defaults are derived from the host unless overridden.
#[derive(Clone)]
pub struct PermOptions {
    /// log2 of branches per tile. The tile working set is `rows × 2^tile_bits / 8` bytes
    /// and wants to fit in per-core L2.
    pub tile_bits: u32,
    pub threads: usize,
    /// Recycle qubit rows once no later gate reads them.
    pub liveness: bool,
    /// Bytes of output kept in RAM before spilling to `spill_dir`.
    pub ram_budget: usize,
    pub spill_dir: Option<std::path::PathBuf>,
    /// Called with (tiles done, total tiles) occasionally.
    pub progress: Option<std::sync::Arc<dyn Fn(u64, u64) + Send + Sync>>,
}

impl std::fmt::Debug for PermOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PermOptions")
            .field("tile_bits", &self.tile_bits)
            .field("threads", &self.threads)
            .field("liveness", &self.liveness)
            .field("ram_budget", &self.ram_budget)
            .field("spill_dir", &self.spill_dir)
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

impl Default for PermOptions {
    fn default() -> Self {
        PermOptions {
            tile_bits: 12,
            threads: std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1),
            liveness: true,
            ram_budget: crate::default_ram_budget(),
            spill_dir: None,
            progress: None,
        }
    }
}

/// What the run measured.
#[derive(Clone, Debug, Default)]
pub struct PermReport {
    pub m: u32,
    pub branches: u64,
    pub qubits: usize,
    /// Rows actually allocated after liveness — the real width of the simulation.
    pub rows: usize,
    pub tile_bits: u32,
    pub tiles: u64,
    pub threads: usize,
    pub ops: usize,
    pub toffoli: usize,
    pub seconds: f64,
    /// Circuit gate-applications per second (`ops × branches / s`).
    pub branch_gates_per_sec: f64,
    /// Toffoli applications per second across all branches.
    pub toffoli_per_sec: f64,
    pub tile_bytes: usize,
    pub output_bytes: u64,
    pub spilled: bool,
    /// `counts[k]` = branches whose first `k` bits (in `msb_order`) are all zero.
    pub leading_zero_counts: Vec<u64>,
    /// `Output::Rows` result when it fitted in RAM, tile-major: tile, then row, then
    /// `2^tile_bits / 64` words. Decode with [`decode_branch`].
    pub out_ram: Vec<u64>,
    /// `Output::Rows` result when it was spilled instead.
    pub out_path: Option<std::path::PathBuf>,
}

/// Bit patterns for search qubit `j < 6` within one 64-branch word: bit `k` is set iff
/// bit `j` of `k` is set.
const SUB_WORD_MASK: [u64; 6] = [
    0xAAAA_AAAA_AAAA_AAAA,
    0xCCCC_CCCC_CCCC_CCCC,
    0xF0F0_F0F0_F0F0_F0F0,
    0xFF00_FF00_FF00_FF00,
    0xFFFF_0000_FFFF_0000,
    0xFFFF_FFFF_0000_0000,
];

/// A gate compiled to row indices, plus explicit zeroing when a row is (re)allocated.
#[derive(Clone, Copy, Debug)]
enum COp {
    Zero(u32),
    X(u32),
    Cx(u32, u32),
    Ccx(u32, u32, u32),
}

struct Compiled {
    ops: Vec<COp>,
    rows: usize,
    /// Row holding each search qubit, indexed by search position.
    search_rows: Vec<u32>,
    /// Row holding each pinned output qubit, in the order given.
    out_rows: Vec<u32>,
}

/// Assign rows to qubits, recycling them when liveness allows.
fn compile(
    circ: &PermCircuit,
    search: &[u32],
    pinned: &[u32],
    liveness: bool,
) -> Result<Compiled, String> {
    let n = circ.n;
    // Last op index that mentions each qubit.
    let mut last = vec![usize::MAX; n];
    for (i, op) in circ.ops.iter().enumerate() {
        match *op {
            Op::X(a) => last[a as usize] = i,
            Op::Cx(a, b) => {
                last[a as usize] = i;
                last[b as usize] = i;
            }
            Op::Ccx(a, b, c) => {
                last[a as usize] = i;
                last[b as usize] = i;
                last[c as usize] = i;
            }
        }
    }

    let mut pin = vec![false; n];
    for &q in search.iter().chain(pinned.iter()) {
        if (q as usize) >= n {
            return Err(format!("qubit {q} is outside the circuit's {n} qubits"));
        }
        pin[q as usize] = true;
    }

    let mut row_of: Vec<Option<u32>> = vec![None; n];
    let mut free: Vec<u32> = Vec::new();
    let mut next_row: u32 = 0;
    let mut ops: Vec<COp> = Vec::with_capacity(circ.ops.len() + n);

    // Search and pinned rows are allocated first and never recycled, so they keep stable
    // indices and the tile initialiser can write them directly.
    let mut search_rows = Vec::with_capacity(search.len());
    for &q in search {
        let r = next_row;
        next_row += 1;
        row_of[q as usize] = Some(r);
        search_rows.push(r);
    }
    let mut out_rows = Vec::with_capacity(pinned.len());
    for &q in pinned {
        let r = match row_of[q as usize] {
            Some(r) => r,
            None => {
                let r = next_row;
                next_row += 1;
                row_of[q as usize] = Some(r);
                // A pinned qubit that is not a search qubit starts at |0⟩.
                ops.push(COp::Zero(r));
                r
            }
        };
        out_rows.push(r);
    }

    let alloc = |q: u32,
                     row_of: &mut Vec<Option<u32>>,
                     free: &mut Vec<u32>,
                     next_row: &mut u32,
                     ops: &mut Vec<COp>|
     -> u32 {
        if let Some(r) = row_of[q as usize] {
            return r;
        }
        let r = match free.pop() {
            Some(r) => r,
            None => {
                let r = *next_row;
                *next_row += 1;
                r
            }
        };
        row_of[q as usize] = Some(r);
        // Every qubit that is not a search qubit begins in |0⟩, and a recycled row still
        // holds the previous occupant's bits, so it must be cleared either way.
        ops.push(COp::Zero(r));
        r
    };

    for (i, op) in circ.ops.iter().enumerate() {
        let c = match *op {
            Op::X(a) => {
                let ra = alloc(a, &mut row_of, &mut free, &mut next_row, &mut ops);
                COp::X(ra)
            }
            Op::Cx(a, b) => {
                let ra = alloc(a, &mut row_of, &mut free, &mut next_row, &mut ops);
                let rb = alloc(b, &mut row_of, &mut free, &mut next_row, &mut ops);
                if ra == rb {
                    return Err(format!("CX names qubit {a} twice at op {i}"));
                }
                COp::Cx(ra, rb)
            }
            Op::Ccx(a, b, c) => {
                let ra = alloc(a, &mut row_of, &mut free, &mut next_row, &mut ops);
                let rb = alloc(b, &mut row_of, &mut free, &mut next_row, &mut ops);
                let rc = alloc(c, &mut row_of, &mut free, &mut next_row, &mut ops);
                if ra == rb || rb == rc || ra == rc {
                    return Err(format!("CCX names a qubit twice at op {i}"));
                }
                COp::Ccx(ra, rb, rc)
            }
        };
        ops.push(c);

        if liveness {
            // Release any operand whose last mention was this op and that nothing pins.
            let release = |q: u32, row_of: &mut Vec<Option<u32>>, free: &mut Vec<u32>| {
                let qi = q as usize;
                if !pin[qi] && last[qi] == i {
                    if let Some(r) = row_of[qi].take() {
                        free.push(r);
                    }
                }
            };
            match *op {
                Op::X(a) => release(a, &mut row_of, &mut free),
                Op::Cx(a, b) => {
                    release(a, &mut row_of, &mut free);
                    release(b, &mut row_of, &mut free);
                }
                Op::Ccx(a, b, c) => {
                    release(a, &mut row_of, &mut free);
                    release(b, &mut row_of, &mut free);
                    release(c, &mut row_of, &mut free);
                }
            }
        }
    }

    Ok(Compiled { ops, rows: next_row as usize, search_rows, out_rows })
}

/// Apply the compiled circuit to one tile of `words × 64` branches.
///
/// # Safety contract
///
/// `compile` guarantees every multi-row op names distinct rows, and each row is a disjoint
/// `words`-long span of `state`. The raw-pointer form is used because the borrow checker
/// cannot express "three disjoint sub-slices chosen at run time", and this is the inner
/// loop of the whole engine.
#[inline]
fn run_tile(state: &mut [u64], words: usize, ops: &[COp], search_rows: &[u32], base: u64) {
    // Initialise the search rows: branch `base + i` puts bit `j` of its index into row `j`.
    for (j, &r) in search_rows.iter().enumerate() {
        let row = &mut state[r as usize * words..][..words];
        if j < 6 {
            row.fill(SUB_WORD_MASK[j]);
        } else {
            for (wi, slot) in row.iter_mut().enumerate() {
                let first = base + (wi as u64) * 64;
                *slot = if (first >> j) & 1 == 1 { u64::MAX } else { 0 };
            }
        }
    }

    let p = state.as_mut_ptr();
    for op in ops {
        match *op {
            COp::Zero(r) => {
                let row = &mut state[r as usize * words..][..words];
                row.fill(0);
            }
            COp::X(r) => {
                let row = &mut state[r as usize * words..][..words];
                for x in row.iter_mut() {
                    *x = !*x;
                }
            }
            COp::Cx(a, b) => {
                // SAFETY: a != b (checked in `compile`), both rows are in bounds, and the
                // two `words`-long spans are disjoint.
                unsafe {
                    let ra = p.add(a as usize * words);
                    let rb = p.add(b as usize * words);
                    for i in 0..words {
                        *rb.add(i) ^= *ra.add(i);
                    }
                }
            }
            COp::Ccx(a, b, c) => {
                // SAFETY: a, b, c are pairwise distinct (checked in `compile`), all in
                // bounds, and their spans are disjoint.
                unsafe {
                    let ra = p.add(a as usize * words);
                    let rb = p.add(b as usize * words);
                    let rc = p.add(c as usize * words);
                    for i in 0..words {
                        *rc.add(i) ^= *ra.add(i) & *rb.add(i);
                    }
                }
            }
        }
    }
}

/// Run `circ` with `search` qubits put into superposition over all `2^m` patterns.
pub fn run(
    circ: &PermCircuit,
    search: &[u32],
    out: &Output,
    opts: &PermOptions,
) -> Result<PermReport, String> {
    let m = search.len() as u32;
    if m > 40 {
        return Err(format!("m = {m} is more branches than this engine will enumerate"));
    }
    let tile_bits = opts.tile_bits.max(6).min(m.max(6));
    let branches: u64 = 1u64 << m;
    let tile_branches: u64 = 1u64 << tile_bits;
    let words = (tile_branches / 64) as usize;
    // 64 branches is the granularity of a word, so below m = 6 there is exactly one tile
    // and only its low `2^m` bit positions carry a distinct nonce; the rest repeat,
    // because the search register has no row for those index bits. `word_mask` selects
    // the real ones so the reduction does not count duplicates.
    let tiles = (branches / tile_branches).max(1);
    let word_mask: u64 = if m >= 6 { u64::MAX } else { (1u64 << (1u32 << m)) - 1 };
    let valid_per_tile = branches.min(tile_branches);

    let pinned: Vec<u32> = match out {
        Output::Rows(rows) => rows.clone(),
        Output::Count { msb_order, .. } => msb_order.clone(),
    };
    let liveness = opts.liveness;
    let c = compile(circ, search, &pinned, liveness)?;
    let tile_bytes = c.rows * words * 8;

    let threads = opts.threads.max(1).min(tiles as usize).max(1);
    let max_zeros = match out {
        Output::Count { max_zeros, msb_order } => (*max_zeros).min(msb_order.len() as u32),
        Output::Rows(_) => 0,
    };

    // Output sizing.
    let out_bytes: u64 = match out {
        Output::Count { .. } => 0,
        Output::Rows(rows) => rows.len() as u64 * branches / 8,
    };
    let spilled = out_bytes > opts.ram_budget as u64;
    let mut out_file: Option<std::fs::File> = None;
    let mut out_path: Option<std::path::PathBuf> = None;
    let mut out_ram: Vec<u64> = Vec::new();
    if let Output::Rows(rows) = out {
        if spilled {
            let dir = opts
                .spill_dir
                .clone()
                .ok_or_else(|| format!("output needs {out_bytes} B, over the RAM budget, and no spill dir was given"))?;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let path = dir.join(format!("vulcan-q-out-{}.bits", std::process::id()));
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .map_err(|e| e.to_string())?;
            f.set_len(out_bytes).map_err(|e| e.to_string())?;
            out_file = Some(f);
            out_path = Some(path);
        } else {
            out_ram = vec![0u64; rows.len() * words * tiles as usize];
        }
    }

    let counts: Vec<AtomicU64> = (0..=max_zeros).map(|_| AtomicU64::new(0)).collect();
    let next_tile = AtomicUsize::new(0);
    let done = AtomicU64::new(0);
    let out_ram_ptr = SendMut(out_ram.as_mut_ptr());
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut state = vec![0u64; c.rows * words];
                let mut local = vec![0u64; (max_zeros as usize + 1).max(1)];
                loop {
                    let t = next_tile.fetch_add(1, Ordering::Relaxed);
                    if t as u64 >= tiles {
                        break;
                    }
                    let base = t as u64 * tile_branches;
                    run_tile(&mut state, words, &c.ops, &c.search_rows, base);

                    match out {
                        Output::Count { .. } => {
                            // Branches whose first k bits are zero, for every k at once.
                            let mut acc = vec![u64::MAX; words];
                            acc[0] &= word_mask;
                            for k in 0..max_zeros as usize {
                                let row = &state[c.out_rows[k] as usize * words..][..words];
                                for i in 0..words {
                                    acc[i] &= !row[i];
                                }
                                let mut n = 0u64;
                                for w in acc.iter() {
                                    n += w.count_ones() as u64;
                                }
                                local[k + 1] += n;
                            }
                            local[0] += valid_per_tile;
                        }
                        Output::Rows(rows) => {
                            if let Some(f) = &out_file {
                                let mut buf = vec![0u64; rows.len() * words];
                                for (k, &r) in c.out_rows.iter().enumerate() {
                                    buf[k * words..][..words]
                                        .copy_from_slice(&state[r as usize * words..][..words]);
                                }
                                let off = t as u64 * (rows.len() * words * 8) as u64;
                                // SAFETY: `buf` is a plain `u64` slice with no padding.
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(
                                        buf.as_ptr() as *const u8,
                                        buf.len() * 8,
                                    )
                                };
                                #[cfg(unix)]
                                {
                                    use std::os::unix::fs::FileExt;
                                    f.write_all_at(bytes, off).expect("output write");
                                }
                            } else {
                                // SAFETY: each tile owns a disjoint `rows.len()*words`
                                // span of the output, indexed by its own tile number.
                                unsafe {
                                    let dst =
                                        out_ram_ptr.get().add(t * rows.len() * words);
                                    for (k, &r) in c.out_rows.iter().enumerate() {
                                        std::ptr::copy_nonoverlapping(
                                            state[r as usize * words..].as_ptr(),
                                            dst.add(k * words),
                                            words,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(p) = &opts.progress {
                        if d % 64 == 0 || d == tiles {
                            p(d, tiles);
                        }
                    }
                }
                for (k, v) in local.iter().enumerate() {
                    if *v > 0 {
                        counts[k].fetch_add(*v, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    let seconds = t0.elapsed().as_secs_f64();
    let applied = circ.ops.len() as f64 * branches as f64;
    Ok(PermReport {
        m,
        branches,
        qubits: circ.n,
        rows: c.rows,
        tile_bits,
        tiles,
        threads,
        ops: circ.ops.len(),
        toffoli: circ.toffoli_count(),
        seconds,
        branch_gates_per_sec: applied / seconds,
        toffoli_per_sec: circ.toffoli_count() as f64 * branches as f64 / seconds,
        tile_bytes,
        output_bytes: out_bytes,
        spilled,
        leading_zero_counts: counts.iter().map(|c| c.load(Ordering::Relaxed)).collect(),
        out_ram,
        out_path,
    })
}

/// Read one branch's pinned rows back out of an in-RAM `Output::Rows` result.
pub fn decode_branch(out_ram: &[u64], rows: usize, words: usize, branch: u64) -> Vec<bool> {
    let per_tile = rows * words;
    let tile_branches = (words * 64) as u64;
    let t = (branch / tile_branches) as usize;
    let within = (branch % tile_branches) as usize;
    (0..rows)
        .map(|k| {
            let w = out_ram[t * per_tile + k * words + within / 64];
            (w >> (within % 64)) & 1 == 1
        })
        .collect()
}

/// A raw pointer that may cross a scoped-thread boundary.
#[derive(Clone, Copy)]
struct SendMut(*mut u64);

impl SendMut {
    /// Taking the pointer through a method makes a closure capture the whole wrapper
    /// (which is `Send`) rather than a reference to the bare `*mut u64` field.
    #[inline]
    fn get(&self) -> *mut u64 {
        self.0
    }
}
// SAFETY: every thread writes only the span belonging to the tile index it claimed from
// the atomic counter, and those spans are disjoint by construction.
unsafe impl Send for SendMut {}
unsafe impl Sync for SendMut {}

/// Count how many qubits a circuit actually names, and how many rows liveness needs.
pub fn row_profile(circ: &PermCircuit, search: &[u32], pinned: &[u32]) -> (usize, usize) {
    let with = compile(circ, search, pinned, true).map(|c| c.rows).unwrap_or(circ.n);
    let without = compile(circ, search, pinned, false).map(|c| c.rows).unwrap_or(circ.n);
    (with, without)
}

/// Classical reference: apply the circuit to one concrete input assignment.
pub fn classical(circ: &PermCircuit, init: &FxHashMap<u32, bool>) -> Vec<bool> {
    let mut reg = vec![false; circ.n];
    for (&q, &v) in init {
        reg[q as usize] = v;
    }
    for op in &circ.ops {
        match *op {
            Op::X(a) => reg[a as usize] = !reg[a as usize],
            Op::Cx(a, b) => {
                if reg[a as usize] {
                    reg[b as usize] = !reg[b as usize];
                }
            }
            Op::Ccx(a, b, c) => {
                if reg[a as usize] && reg[b as usize] {
                    reg[c as usize] = !reg[c as usize];
                }
            }
        }
    }
    reg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(tile_bits: u32, threads: usize, liveness: bool) -> PermOptions {
        PermOptions { tile_bits, threads, liveness, ..Default::default() }
    }

    /// A small circuit that mixes its inputs thoroughly enough to catch row-aliasing bugs.
    fn mixer(n: usize) -> PermCircuit {
        let mut ops = Vec::new();
        for r in 0..6 {
            for i in 0..n as u32 {
                let a = i;
                let b = (i + 1 + r) as u32 % n as u32;
                let c = (i + 3 + 2 * r) as u32 % n as u32;
                if a != b && b != c && a != c {
                    ops.push(Op::Ccx(a, b, c));
                }
                let d = (i + 5 + r) as u32 % n as u32;
                if a != d {
                    ops.push(Op::Cx(a, d));
                }
            }
            ops.push(Op::X((r * 3) % n as u32));
        }
        PermCircuit { n, ops }
    }

    #[test]
    fn bitsliced_branches_equal_classical_evaluations() {
        let n = 20;
        let circ = mixer(n);
        let search: Vec<u32> = vec![2, 5, 9, 14];
        let m = search.len() as u32;
        let keep: Vec<u32> = (0..n as u32).collect();

        // Run with one tile so the whole result is a single decodable block.
        let o = Output::Rows(keep.clone());
        let mut opt = opts(6, 1, false);
        opt.tile_bits = 6;
        let rep = run(&circ, &search, &o, &opt).expect("run");
        assert_eq!(rep.rows, n, "liveness off must allocate one row per qubit");
        assert!(!rep.spilled);

        // The engine writes into its own buffer; re-run through `run_tile` directly so the
        // test can inspect the bits.
        let c = compile(&circ, &search, &keep, false).expect("compile");
        let words = 1;
        let mut state = vec![0u64; c.rows * words];
        run_tile(&mut state, words, &c.ops, &c.search_rows, 0);

        for i in 0..(1u64 << m) {
            let mut init = FxHashMap::default();
            for (j, &q) in search.iter().enumerate() {
                init.insert(q, (i >> j) & 1 == 1);
            }
            let want = classical(&circ, &init);
            for q in 0..n {
                let r = c.out_rows[q];
                let got = (state[r as usize * words] >> i) & 1 == 1;
                assert_eq!(got, want[q], "branch {i} qubit {q}");
            }
        }
    }

    #[test]
    fn liveness_recycles_rows_without_changing_the_answer() {
        let n = 20;
        let circ = mixer(n);
        let search: Vec<u32> = vec![0, 1, 2];
        let keep: Vec<u32> = vec![7, 11, 15];

        let (with, without) = row_profile(&circ, &search, &keep);
        assert!(with <= without, "liveness must not increase the row count");
        assert_eq!(without, n);

        let ca = compile(&circ, &search, &keep, true).expect("live");
        let cb = compile(&circ, &search, &keep, false).expect("dense");
        let mut sa = vec![0u64; ca.rows];
        let mut sb = vec![0u64; cb.rows];
        run_tile(&mut sa, 1, &ca.ops, &ca.search_rows, 0);
        run_tile(&mut sb, 1, &cb.ops, &cb.search_rows, 0);
        for k in 0..keep.len() {
            assert_eq!(
                sa[ca.out_rows[k] as usize], sb[cb.out_rows[k] as usize],
                "liveness changed the result for qubit {}", keep[k]
            );
        }
    }

    #[test]
    fn tiling_and_threading_do_not_change_the_result() {
        let n = 18;
        let circ = mixer(n);
        let search: Vec<u32> = vec![0, 3, 6, 9, 12];
        let msb: Vec<u32> = vec![1, 2, 4, 5, 7];
        let o = Output::Count { msb_order: msb.clone(), max_zeros: 5 };

        let a = run(&circ, &search, &o, &opts(6, 1, false)).expect("single tile");
        for (tb, th, live) in [(6u32, 4usize, false), (8, 1, true), (7, 10, true), (5, 3, true)] {
            let b = run(&circ, &search, &o, &opts(tb, th, live)).expect("run");
            assert_eq!(
                a.leading_zero_counts, b.leading_zero_counts,
                "tile_bits {tb} threads {th} liveness {live} disagreed"
            );
            assert_eq!(a.branches, b.branches);
        }
    }

    #[test]
    fn the_leading_zero_count_is_the_real_distribution() {
        // On a mixing circuit each extra required zero bit should roughly halve the count.
        let n = 22;
        let circ = mixer(n);
        let search: Vec<u32> = (0..14).collect();
        let msb: Vec<u32> = vec![15, 16, 17, 18, 19, 20];
        let o = Output::Count { msb_order: msb.clone(), max_zeros: 6 };
        let r = run(&circ, &search, &o, &opts(8, 4, true)).expect("run");
        assert_eq!(r.leading_zero_counts[0], 1 << 14);
        for k in 1..=6usize {
            let c = r.leading_zero_counts[k];
            assert!(c <= r.leading_zero_counts[k - 1], "counts must be monotone at k={k}");
        }
        // And it must agree with brute force.
        let mut want = vec![0u64; 7];
        for i in 0..(1u64 << 14) {
            let mut init = FxHashMap::default();
            for (j, &q) in search.iter().enumerate() {
                init.insert(q, (i >> j) & 1 == 1);
            }
            let reg = classical(&circ, &init);
            want[0] += 1;
            for k in 1..=6usize {
                if msb[..k].iter().all(|&q| !reg[q as usize]) {
                    want[k] += 1;
                } else {
                    break;
                }
            }
        }
        assert_eq!(r.leading_zero_counts, want, "bitsliced counts disagree with brute force");
    }

    #[test]
    fn a_zeroed_recycled_row_does_not_leak_its_previous_occupant() {
        // Qubit 5 is used early and dies; qubit 9 appears later and may reuse its row.
        let ops = vec![
            Op::X(5),
            Op::Cx(0, 5),
            Op::Cx(5, 1),       // qubit 5 dies here
            Op::Cx(0, 9),       // qubit 9 first appears; must start at |0>
            Op::Ccx(0, 1, 9),
        ];
        let circ = PermCircuit { n: 12, ops };
        let search = vec![0u32];
        let keep = vec![1u32, 9];
        let ca = compile(&circ, &search, &keep, true).expect("live");
        let cb = compile(&circ, &search, &keep, false).expect("dense");
        let mut sa = vec![0u64; ca.rows];
        let mut sb = vec![0u64; cb.rows];
        run_tile(&mut sa, 1, &ca.ops, &ca.search_rows, 0);
        run_tile(&mut sb, 1, &cb.ops, &cb.search_rows, 0);
        for k in 0..keep.len() {
            assert_eq!(sa[ca.out_rows[k] as usize], sb[cb.out_rows[k] as usize]);
        }
    }

    #[test]
    fn search_rows_hold_the_branch_index() {
        // Row j of the search register must equal bit j of the branch number, including
        // across word boundaries (j >= 6).
        let circ = PermCircuit { n: 40, ops: vec![Op::X(39)] };
        let search: Vec<u32> = (0..9).collect();
        let keep: Vec<u32> = (0..9).collect();
        let c = compile(&circ, &search, &keep, false).expect("compile");
        let words = 8; // 512 branches
        let mut state = vec![0u64; c.rows * words];
        run_tile(&mut state, words, &c.ops, &c.search_rows, 0);
        for i in 0..512u64 {
            for j in 0..9usize {
                let r = c.search_rows[j] as usize;
                let bit = (state[r * words + (i / 64) as usize] >> (i % 64)) & 1 == 1;
                assert_eq!(bit, (i >> j) & 1 == 1, "branch {i} search bit {j}");
            }
        }
    }

    #[test]
    fn tile_base_offsets_the_branch_index() {
        let circ = PermCircuit { n: 40, ops: vec![Op::X(39)] };
        let search: Vec<u32> = (0..10).collect();
        let c = compile(&circ, &search, &[], false).expect("compile");
        let words = 1;
        let mut state = vec![0u64; c.rows * words];
        let base = 256u64;
        run_tile(&mut state, words, &c.ops, &c.search_rows, base);
        for i in 0..64u64 {
            for j in 0..10usize {
                let r = c.search_rows[j] as usize;
                let bit = (state[r * words] >> i) & 1 == 1;
                assert_eq!(bit, ((base + i) >> j) & 1 == 1, "branch {} bit {j}", base + i);
            }
        }
    }
}
