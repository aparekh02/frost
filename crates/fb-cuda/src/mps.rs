//! Matrix-product-state (MPS) quantum simulator: the `tensornet-mps` idea, for circuits
//! with **tens to hundreds of thousands of qubits** as long as they stay lowly entangled
//! (shallow depth, mostly nearest-neighbour gates).
//!
//! The statevector engine in [`crate::quantum`] stores all 2ⁿ amplitudes, so it stops at
//! 30 qubits. An MPS stores one small tensor per qubit instead, `B[i]` of shape
//! `χ_left × 2 × χ_right`, and its memory is `Σ χ_left·χ_right·2·16 B`, which is linear in
//! `n`. The bond dimension `χ` measures entanglement across that cut. A product state has
//! `χ = 1`; GHZ has `χ = 2`; a brickwork circuit of depth `d` needs at most `χ = 2^d`
//! (exactly, with no truncation); a volume-law state needs `2^(n/2)` and an MPS is the wrong
//! tool for it.
//!
//! ## How it works
//!
//! * **Gauge**: the state is kept in right-canonical (Vidal/Hastings) form. Each site holds
//!   `B[i] = Γ[i]·Λ[i]`, and each bond holds its Schmidt values `Λ[k]`. Single-qubit
//!   gates act on one `B` in place.
//! * **Two-qubit gates on neighbours** use Hastings' update, which needs no division by
//!   singular values:
//!   1. `C = U·(B[i]·B[i+1])`
//!   2. SVD of `Λ[i-1]·C = X·S·Y`
//!   3. Set `B[i+1] = Y`, `B[i] = C·Y† / ‖S‖`, `Λ[i] = S / ‖S‖`
//!
//!   Truncation keeps the largest singular values until the discarded weight is at most
//!   `cutoff` (relative), and at most `max_bond` of them.
//! * **Gates on non-neighbours** are routed with SWAPs: the far qubit moves next to the near
//!   one, the gate is applied, and the qubit moves back. Cost grows with distance, so
//!   mostly-local circuits are the sweet spot.
//! * **Parallelism**: gates are queued. A flush fuses single-qubit runs into the adjacent
//!   two-qubit gate and layers the circuit ASAP into moments of qubit-disjoint gates. It
//!   then runs every moment across all CPU cores (`FROST_CPU_THREADS`). Disjoint
//!   neighbour updates are independent in this gauge: gate `(i, i+1)` writes `B[i]`,
//!   `B[i+1]`, `Λ[i]` and only reads `Λ[i-1]`, which no other gate in the moment writes.
//! * **SVD**: one-sided (Hestenes) Jacobi in complex f64, with no dependencies. It runs
//!   on whichever side of the matrix is narrower, and returns only `S` and `Vh`, which is
//!   all the update needs.
//! * **Exact readouts after truncation**: truncation makes the gauge drift slightly. Before
//!   the first readout after a truncation, [`MpsState::canonicalize`] runs once. It does a
//!   left-to-right isometry sweep, then a right-to-left SVD sweep, which restores exact
//!   right-canonical form. Local readouts then cost `O(χ²)` and are normalised.
//!
//! ## Readouts
//!
//! `expect_z`, `prob_one`, `expect_pauli` (any Pauli string, `O(span·χ³)`), `amplitude` of a
//! bitstring (`O(n·χ²)`), `sample` (`O(n·χ²)` per shot, shots in parallel), the per-bond
//! `bond_dims` and `entropy`, and `stats` (max χ, memory, discarded weight, and a fidelity
//! estimate `Π(1 − δ)` over every truncation).
//!
//! ## Why the CPU and not the GPU
//!
//! At low entanglement each two-site update is a few-microsecond SVD on a matrix of at most
//! `2χ × 2χ` (`χ ≤ 32` means ≤ 64×64). A GPU round trip through the Vulkan plane costs
//! ~58 µs on the M4, and much more than that on a discrete card over PCIe. That is longer
//! than the work, and small SVDs do not map well to compute shaders. GPU tensor-network
//! libraries (e.g. cuTensorNet) win at `χ` in the hundreds to thousands, which is the
//! highly entangled regime this engine does not target. The design is portable: nothing
//! here depends on a GPU vendor.

use crate::qsim::{self, par_for, SendPtr, SplitMix64};
use anyhow::{bail, Result};
use std::ops::{Add, AddAssign, Mul, Sub};

// ------------------------------------------------------------------------------ complex

/// A complex number in f64.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
    pub const ONE: C64 = C64 { re: 1.0, im: 0.0 };
    #[inline]
    pub const fn new(re: f64, im: f64) -> C64 {
        C64 { re, im }
    }
    #[inline]
    pub fn conj(self) -> C64 {
        C64 { re: self.re, im: -self.im }
    }
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
    #[inline]
    pub fn scale(self, k: f64) -> C64 {
        C64 { re: self.re * k, im: self.im * k }
    }
    /// `conj(self) * b`
    #[inline]
    fn conj_mul(self, b: C64) -> C64 {
        C64 { re: self.re * b.re + self.im * b.im, im: self.re * b.im - self.im * b.re }
    }
}
impl Add for C64 {
    type Output = C64;
    #[inline]
    fn add(self, b: C64) -> C64 {
        C64 { re: self.re + b.re, im: self.im + b.im }
    }
}
impl Sub for C64 {
    type Output = C64;
    #[inline]
    fn sub(self, b: C64) -> C64 {
        C64 { re: self.re - b.re, im: self.im - b.im }
    }
}
impl Mul for C64 {
    type Output = C64;
    #[inline]
    fn mul(self, b: C64) -> C64 {
        C64 { re: self.re * b.re - self.im * b.im, im: self.re * b.im + self.im * b.re }
    }
}
impl AddAssign for C64 {
    #[inline]
    fn add_assign(&mut self, b: C64) {
        self.re += b.re;
        self.im += b.im;
    }
}

/// A 2×2 gate, row-major: `[m00, m01, m10, m11]`.
pub type Mat2 = [C64; 4];
/// A 4×4 two-qubit gate, row-major, basis index `2·b(q0) + b(q1)` for `apply_2q(q0, q1, ..)`.
pub type Mat4 = [C64; 16];

/// Convert the statevector engine's `[re, im; 4]` layout (see [`qsim::mat`]).
pub fn mat2(m: [f64; 8]) -> Mat2 {
    [C64::new(m[0], m[1]), C64::new(m[2], m[3]), C64::new(m[4], m[5]), C64::new(m[6], m[7])]
}

fn mul2(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut o = [C64::ZERO; 16];
    for r in 0..4 {
        for k in 0..4 {
            let x = a[r * 4 + k];
            for c in 0..4 {
                o[r * 4 + c] += x * b[k * 4 + c];
            }
        }
    }
    o
}

/// `a ⊗ b` (a on the first/left qubit).
fn kron(a: &Mat2, b: &Mat2) -> Mat4 {
    let mut o = [C64::ZERO; 16];
    for s1 in 0..2 {
        for t1 in 0..2 {
            for s in 0..2 {
                for t in 0..2 {
                    o[(s1 * 2 + t1) * 4 + s * 2 + t] = a[s1 * 2 + s] * b[t1 * 2 + t];
                }
            }
        }
    }
    o
}

/// Swap the roles of the two qubits of a 4×4 gate.
fn flip4(m: &Mat4) -> Mat4 {
    let p = |i: usize| ((i & 1) << 1) | (i >> 1);
    let mut o = [C64::ZERO; 16];
    for r in 0..4 {
        for c in 0..4 {
            o[p(r) * 4 + p(c)] = m[r * 4 + c];
        }
    }
    o
}

fn controlled(u: &Mat2) -> Mat4 {
    let mut o = [C64::ZERO; 16];
    o[0] = C64::ONE;
    o[5] = C64::ONE;
    o[10] = u[0];
    o[11] = u[1];
    o[14] = u[2];
    o[15] = u[3];
    o
}

const SWAP: Mat4 = {
    let z = C64::ZERO;
    let o = C64::ONE;
    [o, z, z, z, z, z, o, z, z, o, z, z, z, z, z, o]
};

// ------------------------------------------------------------------------------ dense kernels

/// `out (m×n) = a (m×k) · b (k×n)`, all row-major.
fn gemm(a: &[C64], b: &[C64], m: usize, k: usize, n: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; m * n];
    for i in 0..m {
        let row = &mut out[i * n..(i + 1) * n];
        for kk in 0..k {
            let x = a[i * k + kk];
            if x.re == 0.0 && x.im == 0.0 {
                continue;
            }
            let br = &b[kk * n..(kk + 1) * n];
            for j in 0..n {
                row[j] += x * br[j];
            }
        }
    }
    out
}

/// `out (m×n) = a (m×k) · b†` where `b` is `n×k` row-major.
fn gemm_nh(a: &[C64], b: &[C64], m: usize, k: usize, n: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; m * n];
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let br = &b[j * k..(j + 1) * k];
            let mut s = C64::ZERO;
            for kk in 0..k {
                s += br[kk].conj_mul(ar[kk]);
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// One-sided Jacobi on `ncol` columns of length `len`, stored column-major in `w`.
/// Afterwards the columns are mutually orthogonal (`w = A·V`). If `v` is given (an
/// `ncol×ncol` column-major identity on entry), it accumulates `V`.
fn jacobi(w: &mut [C64], ncol: usize, len: usize, mut v: Option<&mut [C64]>) {
    let mut norms: Vec<f64> = (0..ncol).map(|j| w[j * len..(j + 1) * len].iter().map(|x| x.norm_sqr()).sum()).collect();
    let total: f64 = norms.iter().sum();
    if total == 0.0 {
        return;
    }
    // Columns this small hold singular values below 1e-15 of the total; they are always
    // truncated, and rotating them against each other only burns sweeps.
    let floor = 1e-30 * total;
    const TOL: f64 = 1e-14;
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..ncol {
            for q in p + 1..ncol {
                let (a, b) = (norms[p], norms[q]);
                if a < floor || b < floor {
                    continue;
                }
                let (lo, hi) = w.split_at_mut(q * len);
                let cp = &mut lo[p * len..(p + 1) * len];
                let cq = &mut hi[..len];
                let mut g = C64::ZERO;
                for i in 0..len {
                    g += cp[i].conj_mul(cq[i]);
                }
                let ga = g.abs();
                if ga <= TOL * (a * b).sqrt() {
                    continue;
                }
                rotated = true;
                let e = g.scale(1.0 / ga).conj(); // e^{-iφ}
                let zeta = (b - a) / (2.0 * ga);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..len {
                    let x = cp[i];
                    let y = cq[i] * e;
                    cp[i] = x.scale(c) - y.scale(s);
                    cq[i] = x.scale(s) + y.scale(c);
                }
                if let Some(v) = v.as_deref_mut() {
                    let (lo, hi) = v.split_at_mut(q * ncol);
                    let vp = &mut lo[p * ncol..(p + 1) * ncol];
                    let vq = &mut hi[..ncol];
                    for i in 0..ncol {
                        let x = vp[i];
                        let y = vq[i] * e;
                        vp[i] = x.scale(c) - y.scale(s);
                        vq[i] = x.scale(s) + y.scale(c);
                    }
                }
                norms[p] = a - t * ga;
                norms[q] = b + t * ga;
            }
        }
        if !rotated {
            break;
        }
        // Recompute exactly so the incremental updates cannot drift.
        for j in 0..ncol {
            norms[j] = w[j * len..(j + 1) * len].iter().map(|x| x.norm_sqr()).sum();
        }
    }
}

/// Thin SVD of `a` (`m×n`, row-major) that returns only the singular values (descending)
/// and the matching rows of `Vh` (`r×n` row-major, `r = min(m, n)`).
pub fn svd_s_vh(a: &[C64], m: usize, n: usize) -> (Vec<f64>, Vec<C64>) {
    let r = m.min(n);
    if n <= m {
        // Orthogonalise the n columns of A, accumulating V: A·V = U·S, so Vh = V†.
        let mut w = vec![C64::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                w[j * m + i] = a[i * n + j];
            }
        }
        let mut v = vec![C64::ZERO; n * n];
        for j in 0..n {
            v[j * n + j] = C64::ONE;
        }
        jacobi(&mut w, n, m, Some(&mut v));
        let mut sv: Vec<(f64, usize)> = (0..n).map(|j| (w[j * m..(j + 1) * m].iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt(), j)).collect();
        sv.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut vh = vec![C64::ZERO; r * n];
        for (row, &(_, j)) in sv.iter().take(r).enumerate() {
            for x in 0..n {
                vh[row * n + x] = v[j * n + x].conj();
            }
        }
        (sv.iter().take(r).map(|x| x.0).collect(), vh)
    } else {
        // Orthogonalise the m columns of A† (conjugated rows of A): A†·V' = U'·S, so
        // A = V'·S·U'† and Vh = U'†, i.e. row j of Vh is conj(column j)/σ_j.
        let mut w = vec![C64::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                w[i * n + j] = a[i * n + j].conj();
            }
        }
        jacobi(&mut w, m, n, None);
        let mut sv: Vec<(f64, usize)> = (0..m).map(|j| (w[j * n..(j + 1) * n].iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt(), j)).collect();
        sv.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut vh = vec![C64::ZERO; r * n];
        for (row, &(s, j)) in sv.iter().enumerate() {
            if s > 0.0 {
                let k = 1.0 / s;
                for x in 0..n {
                    vh[row * n + x] = w[j * n + x].conj().scale(k);
                }
            }
        }
        (sv.iter().map(|x| x.0).collect(), vh)
    }
}

/// How many singular values to keep: the smallest `k` whose discarded tail weight is at
/// most `cutoff` of the total, capped at `max_bond`, never keeping exact zeros. Returns
/// `(k, discarded_fraction)`.
fn keep(s: &[f64], max_bond: usize, cutoff: f64) -> (usize, f64) {
    let total: f64 = s.iter().map(|x| x * x).sum();
    if total == 0.0 {
        return (1, 0.0);
    }
    // Singular values below 1e-11 of the largest are numerical zeros: their singular
    // vectors are not accurately orthogonal to the rest, so keeping them would break the
    // canonical form. They are dropped whatever the cutoff (weight < 1e-22, not counted).
    let floor = 1e-11 * s[0];
    let mut k = s.len();
    let mut tail = 0.0;
    let mut noise = 0.0;
    while k > 1 && s[k - 1] <= floor {
        noise += s[k - 1] * s[k - 1];
        k -= 1;
    }
    let total = total - noise;
    while k > 1 {
        let w = s[k - 1] * s[k - 1];
        if tail + w <= cutoff * total {
            tail += w;
            k -= 1;
        } else {
            break;
        }
    }
    while k > max_bond.max(1) {
        tail += s[k - 1] * s[k - 1];
        k -= 1;
    }
    (k, tail / total)
}

// ------------------------------------------------------------------------------ state

#[derive(Clone, Debug)]
struct Site {
    l: usize,
    r: usize,
    /// `B[a][s][c]` at `(a·2 + s)·r + c`.
    b: Vec<C64>,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    One { q: usize, m: Mat2 },
    /// On neighbours `q` and `q+1`; basis index `2·b(q) + b(q+1)`.
    Two { q: usize, m: Mat4 },
}

impl Op {
    fn first(&self) -> usize {
        match *self {
            Op::One { q, .. } | Op::Two { q, .. } => q,
        }
    }
    fn last(&self) -> usize {
        match *self {
            Op::One { q, .. } => q,
            Op::Two { q, .. } => q + 1,
        }
    }
}

/// Settings for an [`MpsState`].
#[derive(Clone, Debug)]
pub struct MpsOptions {
    /// Largest bond dimension kept (`FROST_MPS_MAX_BOND`, default 64).
    pub max_bond: usize,
    /// Discarded-weight tolerance per truncation, relative (`FROST_MPS_CUTOFF`, default 1e-12).
    pub cutoff: f64,
    /// Worker threads (`FROST_CPU_THREADS`, default all cores).
    pub threads: usize,
    /// Fail instead of growing past this many bytes of tensors (default: 80% of available
    /// memory when the state is created).
    pub memory_budget: u64,
}

impl Default for MpsOptions {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        MpsOptions {
            max_bond: env("FROST_MPS_MAX_BOND").and_then(|v| v.parse().ok()).filter(|&b: &usize| b > 0).unwrap_or(64),
            cutoff: env("FROST_MPS_CUTOFF").and_then(|v| v.parse().ok()).filter(|&c: &f64| c >= 0.0).unwrap_or(1e-12),
            threads: qsim::threads(),
            memory_budget: crate::quantum::mem_available().map(|b| b / 10 * 8).unwrap_or(8 << 30),
        }
    }
}

/// Counters for an [`MpsState`].
#[derive(Clone, Debug, Default)]
pub struct MpsStats {
    /// Gates the caller applied.
    pub gates: u64,
    /// Neighbour updates run, including the SWAPs added for routing.
    pub two_site_updates: u64,
    /// SWAP updates added to route gates between non-neighbours.
    pub routing_swaps: u64,
    /// Parallel moments executed.
    pub moments: u64,
    /// Updates that discarded any weight.
    pub truncations: u64,
    /// Sum of discarded weights.
    pub discarded_weight: f64,
    /// `Π(1 − δ)` over every truncation; 1.0 means the simulation is exact.
    pub fidelity_estimate: f64,
    /// Exact-gauge restorations run before readouts.
    pub canonicalizations: u64,
    /// Largest bond dimension present now.
    pub max_bond: usize,
    /// Bytes held by site tensors and Schmidt values now.
    pub bytes: u64,
}

/// A matrix-product state on `n` qubits, initialised to |0…0⟩. See the module docs.
pub struct MpsState {
    n: usize,
    sites: Vec<Site>,
    /// `lam[k]`: Schmidt values on the bond between qubits `k` and `k+1`.
    lam: Vec<Vec<f64>>,
    /// Queued neighbour updates, each with its qubits' earlier one-qubit gates folded in.
    queue: Vec<Op>,
    /// One-qubit gates applied after the last queued update on that qubit, already
    /// multiplied together.
    pending: Vec<Option<Mat2>>,
    opt: MpsOptions,
    stats: MpsStats,
    /// A truncation happened since the gauge was last made exact.
    dirty: bool,
    bytes: u64,
}

const ONE_LAM: [f64; 1] = [1.0];
const ID2: Mat2 = [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE];
/// Queued updates before the queue runs itself (each is ~270 bytes).
const QUEUE_MAX: usize = 1 << 18;

fn site_bytes(s: &Site) -> u64 {
    (s.b.len() * 16) as u64
}

/// Per-update result, written by worker threads.
#[derive(Clone, Copy, Default)]
struct Upd {
    discarded: f64,
    bytes_delta: i64,
}

impl MpsState {
    pub fn new(n: usize) -> Result<MpsState> {
        Self::with_options(n, MpsOptions::default())
    }

    pub fn with_options(n: usize, opt: MpsOptions) -> Result<MpsState> {
        if n == 0 {
            bail!("an MPS needs at least one qubit");
        }
        let zero = Site { l: 1, r: 1, b: vec![C64::ONE, C64::ZERO] };
        let bytes = (n * (32 + 8)) as u64;
        if bytes > opt.memory_budget {
            bail!("{n} qubits need {bytes} bytes even as a product state; budget is {}", opt.memory_budget);
        }
        Ok(MpsState {
            n,
            sites: vec![zero; n],
            lam: vec![vec![1.0]; n.saturating_sub(1)],
            queue: Vec::new(),
            pending: vec![None; n],
            opt,
            stats: MpsStats { fidelity_estimate: 1.0, max_bond: 1, ..Default::default() },
            dirty: false,
            bytes,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    pub fn options(&self) -> &MpsOptions {
        &self.opt
    }

    /// Counters, with `max_bond` and `bytes` measured now (flushes queued gates first).
    pub fn stats(&mut self) -> Result<MpsStats> {
        self.flush()?;
        let mut s = self.stats.clone();
        s.max_bond = self.lam.iter().map(|l| l.len()).max().unwrap_or(1);
        s.bytes = self.bytes;
        Ok(s)
    }

    /// Bond dimension of every cut (`n − 1` values).
    pub fn bond_dims(&mut self) -> Result<Vec<usize>> {
        self.flush()?;
        Ok(self.lam.iter().map(|l| l.len()).collect())
    }

    /// Von Neumann entanglement entropy (bits) across the cut after qubit `k`.
    pub fn entropy(&mut self, k: usize) -> Result<f64> {
        self.ready()?;
        if k + 1 >= self.n {
            bail!("bond {k} out of range for {} qubits", self.n);
        }
        Ok(self.lam[k].iter().map(|s| s * s).filter(|&p| p > 0.0).map(|p| -p * p.log2()).sum())
    }

    fn check(&self, q: usize) -> Result<()> {
        if q >= self.n {
            bail!("qubit {q} out of range for {} qubits", self.n);
        }
        Ok(())
    }

    // ---------------------------------------------------------------------- gates

    /// Queue an arbitrary 2×2 gate on `q`.
    pub fn apply_1q(&mut self, q: usize, m: Mat2) -> Result<()> {
        self.check(q)?;
        self.stats.gates += 1;
        self.pending[q] = Some(match self.pending[q] { Some(p) => mul2(&m, &p), None => m });
        Ok(())
    }

    /// Queue a neighbour update on `(q, q+1)`, folding in pending one-qubit gates. The
    /// queue flushes itself every `QUEUE_MAX` updates, so building a circuit of millions
    /// of gates never holds more than ~70 MB of them.
    fn push_two(&mut self, q: usize, m: Mat4) -> Result<()> {
        let (a, b) = (self.pending[q].take(), self.pending[q + 1].take());
        let m = if a.is_some() || b.is_some() { mul4(&m, &kron(&a.unwrap_or(ID2), &b.unwrap_or(ID2))) } else { m };
        self.queue.push(Op::Two { q, m });
        if self.queue.len() >= QUEUE_MAX {
            self.run_queue()?;
        }
        Ok(())
    }

    /// Queue an arbitrary 4×4 gate on `(q0, q1)`, basis index `2·b(q0) + b(q1)`. Qubits
    /// that are not neighbours are brought together with SWAPs and moved back afterwards.
    pub fn apply_2q(&mut self, q0: usize, q1: usize, m: Mat4) -> Result<()> {
        self.check(q0)?;
        self.check(q1)?;
        if q0 == q1 {
            bail!("two-qubit gate on the same qubit {q0}");
        }
        self.stats.gates += 1;
        let (a, b, m) = if q0 < q1 { (q0, q1, m) } else { (q1, q0, flip4(&m)) };
        // Move b down next to a, apply, move it back.
        self.stats.routing_swaps += 2 * (b - a - 1) as u64;
        for k in (a + 1..b).rev() {
            self.push_two(k, SWAP)?;
        }
        self.push_two(a, m)?;
        for k in a + 1..b {
            self.push_two(k, SWAP)?;
        }
        Ok(())
    }

    fn g1(&mut self, q: usize, m: [f64; 8]) -> Result<()> {
        self.apply_1q(q, mat2(m))
    }
    pub fn x(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::X) }
    pub fn y(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::Y) }
    pub fn z(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::Z) }
    pub fn h(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::H) }
    pub fn s(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::S) }
    pub fn sdg(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::SDG) }
    pub fn t(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::T) }
    pub fn tdg(&mut self, q: usize) -> Result<()> { self.g1(q, qsim::mat::TDG) }
    pub fn rx(&mut self, q: usize, theta: f64) -> Result<()> { self.g1(q, qsim::mat::rx(theta)) }
    pub fn ry(&mut self, q: usize, theta: f64) -> Result<()> { self.g1(q, qsim::mat::ry(theta)) }
    pub fn rz(&mut self, q: usize, theta: f64) -> Result<()> { self.g1(q, qsim::mat::rz(theta)) }
    pub fn phase(&mut self, q: usize, lambda: f64) -> Result<()> { self.g1(q, qsim::mat::phase(lambda)) }

    /// Controlled arbitrary 2×2 gate.
    pub fn controlled_1q(&mut self, control: usize, target: usize, u: Mat2) -> Result<()> {
        self.apply_2q(control, target, controlled(&u))
    }
    pub fn cx(&mut self, c: usize, t: usize) -> Result<()> { self.controlled_1q(c, t, mat2(qsim::mat::X)) }
    pub fn cy(&mut self, c: usize, t: usize) -> Result<()> { self.controlled_1q(c, t, mat2(qsim::mat::Y)) }
    pub fn cz(&mut self, c: usize, t: usize) -> Result<()> { self.controlled_1q(c, t, mat2(qsim::mat::Z)) }
    pub fn cphase(&mut self, c: usize, t: usize, lambda: f64) -> Result<()> {
        self.controlled_1q(c, t, mat2(qsim::mat::phase(lambda)))
    }
    pub fn swap(&mut self, a: usize, b: usize) -> Result<()> {
        self.apply_2q(a, b, SWAP)
    }
    /// `exp(−i θ/2 · Z⊗Z)`, the Ising coupling.
    pub fn rzz(&mut self, a: usize, b: usize, theta: f64) -> Result<()> {
        let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
        let (p, m) = (C64::new(c, -s), C64::new(c, s));
        let mut u = [C64::ZERO; 16];
        u[0] = p;
        u[5] = m;
        u[10] = m;
        u[15] = p;
        self.apply_2q(a, b, u)
    }

    // ---------------------------------------------------------------------- execution

    /// Run every queued gate.
    pub fn flush(&mut self) -> Result<()> {
        self.run_queue()?;
        let mut ops = Vec::new();
        for q in 0..self.n {
            if let Some(m) = self.pending[q].take() {
                ops.push(Op::One { q, m });
            }
        }
        if !ops.is_empty() {
            self.run_moment(&ops)?;
        }
        Ok(())
    }

    /// Run the queued neighbour updates (pending one-qubit gates come after all of them,
    /// so they can stay pending).
    fn run_queue(&mut self) -> Result<()> {
        if self.queue.is_empty() {
            return Ok(());
        }
        let ops = std::mem::take(&mut self.queue);
        // ASAP layering into moments of qubit-disjoint updates.
        let mut level = vec![0u32; self.n];
        let mut moments: Vec<Vec<Op>> = Vec::new();
        for op in ops {
            let l = level[op.first()].max(level[op.last()]) as usize;
            if moments.len() <= l {
                moments.resize_with(l + 1, Vec::new);
            }
            moments[l].push(op);
            level[op.first()] = l as u32 + 1;
            level[op.last()] = l as u32 + 1;
        }
        // Run each moment in slices whose worst-case growth is a small part of the budget,
        // and check the real size after each, so the state cannot overshoot its budget by
        // much before failing.
        let slice_bytes = (self.opt.memory_budget / 20).max(64 << 20) as f64;
        let total = moments.len();
        for (i, moment) in moments.iter().enumerate() {
            let mut start = 0;
            while start < moment.len() {
                let mut grow = 0.0;
                let mut end = start;
                while end < moment.len() && (end == start || grow < slice_bytes) {
                    grow += self.growth_bound(&moment[end]);
                    end += 1;
                }
                self.run_moment(&moment[start..end])?;
                start = end;
                if self.bytes > self.opt.memory_budget {
                    bail!(
                        "the MPS grew to {:.2} GiB (bond dimension up to {}), over its {:.2} GiB budget, in moment {} of {}. \
                         The circuit is too entangled for max_bond={}: lower max_bond (FROST_MPS_MAX_BOND) or raise memory_budget. \
                         Memory is about n·χ²·32 bytes. The state is left part-way through that moment.",
                        self.bytes as f64 / (1u64 << 30) as f64,
                        self.lam.iter().map(|l| l.len()).max().unwrap_or(1),
                        self.opt.memory_budget as f64 / (1u64 << 30) as f64,
                        i + 1,
                        total,
                        self.opt.max_bond
                    );
                }
            }
        }
        Ok(())
    }

    /// Most bytes one update can add: the new bond is at most min(2·χl, 2·χr, 4·χ, max_bond).
    fn growth_bound(&self, op: &Op) -> f64 {
        match *op {
            Op::One { .. } => 0.0,
            Op::Two { q, .. } => {
                let (si, sj) = (&self.sites[q], &self.sites[q + 1]);
                let k = (2 * si.l).min(2 * sj.r).min(4 * si.r).min(self.opt.max_bond);
                let after = (2 * si.l * k + 2 * k * sj.r) * 16 + 8 * k;
                let before = (si.b.len() + sj.b.len()) * 16;
                after.saturating_sub(before) as f64
            }
        }
    }

    fn run_moment(&mut self, ops: &[Op]) -> Result<()> {
        self.stats.moments += 1;
        let mut res = vec![Upd::default(); ops.len()];
        let work: f64 = ops
            .iter()
            .map(|op| match *op {
                Op::One { q, .. } => self.sites[q].b.len() as f64,
                Op::Two { q, .. } => {
                    let (l, r) = (2 * self.sites[q].l, 2 * self.sites[q + 1].r);
                    let k = l.min(r) as f64;
                    l as f64 * r as f64 * k * 8.0
                }
            })
            .sum();
        let (max_bond, cutoff) = (self.opt.max_bond, self.opt.cutoff);
        let sites = SendPtr(self.sites.as_mut_ptr());
        let lam = SendPtr(self.lam.as_mut_ptr());
        let out = SendPtr(res.as_mut_ptr());
        let exec = |i: usize| {
            // SAFETY: the operations of one moment touch disjoint qubits. A neighbour update
            // on (q, q+1) writes sites q and q+1 and bond q, and reads bond q−1, which only
            // an update on (q−1, q) could write, and that would share qubit q.
            let r = unsafe {
                match ops[i] {
                    Op::One { q, m } => {
                        apply_one(&mut *sites.get().add(q), &m);
                        Upd::default()
                    }
                    Op::Two { q, m } => {
                        let lam_l: &[f64] = if q == 0 { &ONE_LAM } else { &*lam.get().add(q - 1) };
                        let (si, sj) = (&mut *sites.get().add(q), &mut *sites.get().add(q + 1));
                        let before = site_bytes(si) + site_bytes(sj) + 8 * (*lam.get().add(q)).len() as u64;
                        let (bi, l, bj, d) = two_site(lam_l, si, sj, &m, max_bond, cutoff);
                        *si = bi;
                        *sj = bj;
                        *lam.get().add(q) = l;
                        let after = site_bytes(si) + site_bytes(sj) + 8 * (*lam.get().add(q)).len() as u64;
                        Upd { discarded: d, bytes_delta: after as i64 - before as i64 }
                    }
                }
            };
            unsafe { *out.get().add(i) = r };
        };
        let threads = self.opt.threads;
        if threads > 1 && ops.len() > 1 && work > 2e5 {
            par_for(ops.len(), (ops.len() / (threads * 16)).max(1), threads, exec);
        } else {
            (0..ops.len()).for_each(exec);
        }
        for (op, r) in ops.iter().zip(&res) {
            if let Op::Two { .. } = op {
                self.stats.two_site_updates += 1;
            }
            if r.discarded > 0.0 {
                self.stats.truncations += 1;
                self.stats.discarded_weight += r.discarded;
                self.stats.fidelity_estimate *= 1.0 - r.discarded;
                self.dirty = true;
            }
            self.bytes = (self.bytes as i64 + r.bytes_delta) as u64;
        }
        Ok(())
    }

    // ---------------------------------------------------------------------- gauge

    /// Restore exact right-canonical form (and drop any weight below `cutoff`). This runs
    /// automatically before readouts when a truncation happened; it costs `O(n·χ³)`.
    pub fn canonicalize(&mut self) -> Result<()> {
        self.flush()?;
        let n = self.n;
        // Left to right: make every site a left isometry, pushing R = U†·M onward.
        for i in 0..n - 1 {
            let s = &self.sites[i];
            let (rows, r) = (2 * s.l, s.r);
            // svd(M†) gives Vh' = U† of M.
            let mut mh = vec![C64::ZERO; r * rows];
            for a in 0..rows {
                for c in 0..r {
                    mh[c * rows + a] = s.b[a * r + c].conj();
                }
            }
            let (sv, uh) = svd_s_vh(&mh, r, rows);
            let smax = sv.first().copied().unwrap_or(0.0);
            let k = sv.iter().take_while(|&&x| x > 1e-11 * smax).count().max(1);
            let uh = &uh[..k * rows];
            let rmat = gemm(uh, &s.b, k, rows, r); // U†·M, k×r
            let mut u = vec![C64::ZERO; rows * k];
            for a in 0..rows {
                for kk in 0..k {
                    u[a * k + kk] = uh[kk * rows + a].conj();
                }
            }
            let l = s.l;
            self.sites[i] = Site { l, r: k, b: u };
            let nx = &self.sites[i + 1];
            let nb = gemm(&rmat, &nx.b, k, r, 2 * nx.r);
            self.sites[i + 1] = Site { l: k, r: nx.r, b: nb };
        }
        // Right to left: SVD each site; Vh becomes B, the Schmidt values the bond, and U·S
        // folds into the site on the left.
        let mut discarded_total = 0.0;
        for i in (1..n).rev() {
            let s = &self.sites[i];
            let (l, cols) = (s.l, 2 * s.r);
            let (sv, vh) = svd_s_vh(&s.b, l, cols);
            let (k, d) = keep(&sv, self.opt.max_bond, self.opt.cutoff);
            if d > 0.0 {
                discarded_total += d;
                self.stats.truncations += 1;
                self.stats.discarded_weight += d;
                self.stats.fidelity_estimate *= 1.0 - d;
            }
            let norm = sv[..k].iter().map(|x| x * x).sum::<f64>().sqrt();
            let vh = vh[..k * cols].to_vec();
            let carry: Vec<C64> = gemm_nh(&s.b, &vh, l, cols, k).into_iter().map(|x| x.scale(1.0 / norm)).collect(); // U·S/‖S‖
            let r = s.r;
            self.sites[i] = Site { l: k, r, b: vh };
            self.lam[i - 1] = sv[..k].iter().map(|x| x / norm).collect();
            let pv = &self.sites[i - 1];
            let pb = gemm(&pv.b, &carry, 2 * pv.l, l, k);
            self.sites[i - 1] = Site { l: pv.l, r: k, b: pb };
        }
        let nrm = self.sites[0].b.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        for x in &mut self.sites[0].b {
            *x = x.scale(1.0 / nrm);
        }
        let _ = discarded_total;
        self.bytes = self.sites.iter().map(site_bytes).sum::<u64>() + 8 * self.lam.iter().map(|l| l.len() as u64).sum::<u64>();
        self.stats.canonicalizations += 1;
        self.dirty = false;
        Ok(())
    }

    fn ready(&mut self) -> Result<()> {
        self.flush()?;
        if self.dirty {
            self.canonicalize()?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------------- readouts

    fn lam_left(&self, q: usize) -> &[f64] {
        if q == 0 { &ONE_LAM } else { &self.lam[q - 1] }
    }

    /// ⟨Z_q⟩.
    pub fn expect_z(&mut self, q: usize) -> Result<f64> {
        self.check(q)?;
        self.ready()?;
        let (s, lam) = (&self.sites[q], self.lam_left(q));
        let (mut p0, mut p1) = (0.0, 0.0);
        for a in 0..s.l {
            let w = lam[a] * lam[a];
            let r0: f64 = s.b[(a * 2) * s.r..(a * 2 + 1) * s.r].iter().map(|x| x.norm_sqr()).sum();
            let r1: f64 = s.b[(a * 2 + 1) * s.r..(a * 2 + 2) * s.r].iter().map(|x| x.norm_sqr()).sum();
            p0 += w * r0;
            p1 += w * r1;
        }
        Ok((p0 - p1) / (p0 + p1))
    }

    /// P(qubit q measures 1).
    pub fn prob_one(&mut self, q: usize) -> Result<f64> {
        Ok((1.0 - self.expect_z(q)?) / 2.0)
    }

    /// ⟨P⟩ for a Pauli string, e.g. `&[(0, 'Z'), (99_999, 'Z')]` (`I X Y Z`, any order;
    /// repeated qubits are multiplied left to right). Costs `O(span·χ³)`.
    pub fn expect_pauli(&mut self, ops: &[(usize, char)]) -> Result<f64> {
        let mut per: std::collections::BTreeMap<usize, Mat2> = Default::default();
        for &(q, p) in ops {
            self.check(q)?;
            let m = match p.to_ascii_uppercase() {
                'I' => mat2([1., 0., 0., 0., 0., 0., 1., 0.]),
                'X' => mat2(qsim::mat::X),
                'Y' => mat2(qsim::mat::Y),
                'Z' => mat2(qsim::mat::Z),
                c => bail!("unknown Pauli '{c}'"),
            };
            let e = per.entry(q).or_insert(mat2([1., 0., 0., 0., 0., 0., 1., 0.]));
            *e = mul2(e, &m);
        }
        self.ready()?;
        let Some((&q0, _)) = per.iter().next() else { return Ok(1.0) };
        let q1 = *per.keys().last().unwrap();
        let id = mat2([1., 0., 0., 0., 0., 0., 1., 0.]);
        // E[a][a'] (ket a, bra a'), starting from Λ² on the left of q0.
        let lam = self.lam_left(q0);
        let l0 = self.sites[q0].l;
        let mut e = vec![C64::ZERO; l0 * l0];
        for a in 0..l0 {
            e[a * l0 + a] = C64::new(lam[a] * lam[a], 0.0);
        }
        let mut norm_e = e.clone();
        for q in q0..=q1 {
            let s = &self.sites[q];
            let o = per.get(&q).unwrap_or(&id);
            e = transfer(&e, s, o);
            if q == q0 {
                norm_e = transfer(&norm_e, s, &id);
            }
        }
        let tr: C64 = (0..self.sites[q1].r).fold(C64::ZERO, |acc, c| acc + e[c * self.sites[q1].r + c]);
        let r0 = self.sites[q0].r;
        let nrm: f64 = (0..r0).map(|c| norm_e[c * r0 + c].re).sum();
        Ok(tr.re / nrm)
    }

    /// ⟨b|ψ⟩ for a bitstring (`bits[q]` is 0 or 1). `O(n·χ²)`.
    pub fn amplitude(&mut self, bits: &[u8]) -> Result<C64> {
        if bits.len() != self.n {
            bail!("bitstring has {} bits, the state {}", bits.len(), self.n);
        }
        self.ready()?;
        let mut v = vec![C64::ONE];
        for (q, &bit) in bits.iter().enumerate() {
            let s = &self.sites[q];
            let mut w = vec![C64::ZERO; s.r];
            for a in 0..s.l {
                let x = v[a];
                let row = &s.b[(a * 2 + (bit & 1) as usize) * s.r..][..s.r];
                for c in 0..s.r {
                    w[c] += x * row[c];
                }
            }
            v = w;
        }
        Ok(v[0])
    }

    /// `shots` measurements of every qubit in the Z basis, run in parallel. Each shot is
    /// a bitstring packed into `u64` words (qubit q is bit `q % 64` of word `q / 64`).
    /// `O(n·χ²)` per shot.
    pub fn sample(&mut self, shots: usize, seed: u64) -> Result<Vec<Vec<u64>>> {
        self.ready()?;
        let words = self.n.div_ceil(64);
        let mut out = vec![vec![0u64; words]; shots];
        let ptr = SendPtr(out.as_mut_ptr());
        let sites = &self.sites;
        par_for(shots, 1, self.opt.threads, |shot| {
            let mut rng = SplitMix64::new(seed ^ (shot as u64).wrapping_mul(0xA24B_AED4_963E_E407));
            // SAFETY: each shot writes only its own row.
            let row = unsafe { &mut *ptr.get().add(shot) };
            let mut v = vec![C64::ONE];
            let mut w = [Vec::new(), Vec::new()];
            for (q, s) in sites.iter().enumerate() {
                let mut p = [0.0; 2];
                for bit in 0..2 {
                    let wb = &mut w[bit];
                    wb.clear();
                    wb.resize(s.r, C64::ZERO);
                    for a in 0..s.l {
                        let x = v[a];
                        if x.re == 0.0 && x.im == 0.0 {
                            continue;
                        }
                        let rr = &s.b[(a * 2 + bit) * s.r..][..s.r];
                        for c in 0..s.r {
                            wb[c] += x * rr[c];
                        }
                    }
                    p[bit] = wb.iter().map(|x| x.norm_sqr()).sum();
                }
                let bit = usize::from(rng.next_f64() * (p[0] + p[1]) >= p[0]);
                if bit == 1 {
                    row[q / 64] |= 1 << (q % 64);
                }
                let k = 1.0 / p[bit].sqrt();
                v = w[bit].iter().map(|x| x.scale(k)).collect();
            }
        });
        Ok(out)
    }

    /// ⟨ψ|ψ⟩ by full contraction, independent of the gauge (`O(n·χ³)`). For checks.
    pub fn norm_full(&mut self) -> Result<f64> {
        self.flush()?;
        let id = mat2([1., 0., 0., 0., 0., 0., 1., 0.]);
        let mut e = vec![C64::ONE];
        for s in &self.sites {
            e = transfer(&e, s, &id);
        }
        Ok(e[0].re)
    }
}

/// `E'[c][c'] = Σ E[a][a'] · B[a,s,c] · O[s',s] · conj(B[a',s',c'])`.
fn transfer(e: &[C64], s: &Site, o: &Mat2) -> Vec<C64> {
    let (l, r) = (s.l, s.r);
    // x[a'][s][c] = Σ_a E[a][a'] B[a][s][c]
    let mut x = vec![C64::ZERO; l * 2 * r];
    for a in 0..l {
        for ap in 0..l {
            let ev = e[a * l + ap];
            if ev.re == 0.0 && ev.im == 0.0 {
                continue;
            }
            let src = &s.b[a * 2 * r..(a + 1) * 2 * r];
            let dst = &mut x[ap * 2 * r..(ap + 1) * 2 * r];
            for i in 0..2 * r {
                dst[i] += ev * src[i];
            }
        }
    }
    // y[a'][s'][c] = Σ_s O[s'][s] x[a'][s][c]
    let mut y = vec![C64::ZERO; l * 2 * r];
    for ap in 0..l {
        for sp in 0..2 {
            for c in 0..r {
                y[(ap * 2 + sp) * r + c] = o[sp * 2] * x[(ap * 2) * r + c] + o[sp * 2 + 1] * x[(ap * 2 + 1) * r + c];
            }
        }
    }
    // E'[c][c'] = Σ_{a',s'} y[a's'][c] conj(B[a's'][c'])
    let mut out = vec![C64::ZERO; r * r];
    for row in 0..l * 2 {
        let yr = &y[row * r..(row + 1) * r];
        let br = &s.b[row * r..(row + 1) * r];
        for c in 0..r {
            let yv = yr[c];
            if yv.re == 0.0 && yv.im == 0.0 {
                continue;
            }
            let o = &mut out[c * r..(c + 1) * r];
            for cp in 0..r {
                o[cp] += br[cp].conj_mul(yv);
            }
        }
    }
    out
}

fn apply_one(s: &mut Site, m: &Mat2) {
    let r = s.r;
    for a in 0..s.l {
        let base = a * 2 * r;
        for c in 0..r {
            let x0 = s.b[base + c];
            let x1 = s.b[base + r + c];
            s.b[base + c] = m[0] * x0 + m[1] * x1;
            s.b[base + r + c] = m[2] * x0 + m[3] * x1;
        }
    }
}

/// Hastings' two-site update. Returns `(B[i], Λ[i], B[i+1], discarded_fraction)`.
fn two_site(lam_l: &[f64], bi: &Site, bj: &Site, u: &Mat4, max_bond: usize, cutoff: f64) -> (Site, Vec<f64>, Site, f64) {
    let (l, m, r) = (bi.l, bi.r, bj.r);
    debug_assert_eq!(m, bj.l);
    // C0[(a,s)][(t,c)] = Σ_b B_i[(a,s)][b] · B_j[b][(t,c)]
    let c0 = gemm(&bi.b, &bj.b, 2 * l, m, 2 * r);
    // C[a,s',t',c] = Σ_{s,t} U[s't'][st] · C0[a,s,t,c]
    let mut c = vec![C64::ZERO; 4 * l * r];
    for a in 0..l {
        for st in 0..4 {
            let src = &c0[((a * 2 + (st >> 1)) * 2 + (st & 1)) * r..][..r];
            for o in 0..4 {
                let g = u[o * 4 + st];
                if g.re == 0.0 && g.im == 0.0 {
                    continue;
                }
                let dst = &mut c[((a * 2 + (o >> 1)) * 2 + (o & 1)) * r..][..r];
                for x in 0..r {
                    dst[x] += g * src[x];
                }
            }
        }
    }
    // Θ = Λ_{i-1} · C, as a (2l)×(2r) matrix.
    let mut theta = c.clone();
    for a in 0..l {
        let k = lam_l[a];
        for x in &mut theta[a * 4 * r..(a + 1) * 4 * r] {
            *x = x.scale(k);
        }
    }
    let (sv, vh) = svd_s_vh(&theta, 2 * l, 2 * r);
    let (k, discarded) = keep(&sv, max_bond, cutoff);
    let norm = sv[..k].iter().map(|x| x * x).sum::<f64>().sqrt();
    let y = vh[..k * 2 * r].to_vec();
    let mut bnew = gemm_nh(&c, &y, 2 * l, 2 * r, k);
    let inv = 1.0 / norm;
    for x in &mut bnew {
        *x = x.scale(inv);
    }
    (Site { l, r: k, b: bnew }, sv[..k].iter().map(|x| x * inv).collect(), Site { l: k, r, b: y }, discarded)
}

// ------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense reference: amplitude index has qubit q at bit q.
    struct Dense {
        n: usize,
        v: Vec<C64>,
    }
    impl Dense {
        fn new(n: usize) -> Dense {
            let mut v = vec![C64::ZERO; 1 << n];
            v[0] = C64::ONE;
            Dense { n, v }
        }
        fn g1(&mut self, q: usize, m: &Mat2) {
            for i in 0..self.v.len() {
                if i >> q & 1 == 0 {
                    let j = i | 1 << q;
                    let (x0, x1) = (self.v[i], self.v[j]);
                    self.v[i] = m[0] * x0 + m[1] * x1;
                    self.v[j] = m[2] * x0 + m[3] * x1;
                }
            }
        }
        fn g2(&mut self, q0: usize, q1: usize, m: &Mat4) {
            for i in 0..self.v.len() {
                if i >> q0 & 1 == 0 && i >> q1 & 1 == 0 {
                    let idx = |b0: usize, b1: usize| i | b0 << q0 | b1 << q1;
                    let xs: Vec<C64> = (0..4).map(|k| self.v[idx(k >> 1, k & 1)]).collect();
                    for o in 0..4 {
                        let mut s = C64::ZERO;
                        for k in 0..4 {
                            s += m[o * 4 + k] * xs[k];
                        }
                        self.v[idx(o >> 1, o & 1)] = s;
                    }
                }
            }
        }
        fn bits(&self, i: usize) -> Vec<u8> {
            (0..self.n).map(|q| (i >> q & 1) as u8).collect()
        }
    }

    fn rnd_mat2(rng: &mut SplitMix64) -> Mat2 {
        let (a, b, c) = (rng.next_f64() * 6.3, rng.next_f64() * 6.3, rng.next_f64() * 6.3);
        mul2(&mat2(qsim::mat::rz(a)), &mul2(&mat2(qsim::mat::ry(b)), &mat2(qsim::mat::rz(c))))
    }

    fn opts(max_bond: usize, cutoff: f64) -> MpsOptions {
        MpsOptions { max_bond, cutoff, threads: 4, memory_budget: 1 << 30 }
    }

    #[test]
    fn svd_reconstructs_and_is_orthonormal() {
        let mut rng = SplitMix64::new(7);
        for &(m, n) in &[(4, 4), (6, 3), (3, 7), (16, 32), (32, 8), (1, 2), (2, 1)] {
            let a: Vec<C64> = (0..m * n).map(|_| C64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5)).collect();
            let (s, vh) = svd_s_vh(&a, m, n);
            let r = m.min(n);
            assert!(s.windows(2).all(|w| w[0] >= w[1]));
            // Vh rows orthonormal.
            for i in 0..r {
                for j in 0..r {
                    let d: C64 = (0..n).fold(C64::ZERO, |acc, x| acc + vh[j * n + x].conj_mul(vh[i * n + x]));
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((d.re - want).abs() < 1e-12 && d.im.abs() < 1e-12, "{m}x{n} vh not orthonormal");
                }
            }
            // ‖A·Vh†‖ columns equal s, and A = (A·Vh†)·Vh.
            let avh = gemm_nh(&a, &vh, m, n, r);
            for j in 0..r {
                let cn: f64 = (0..m).map(|i| avh[i * r + j].norm_sqr()).sum::<f64>().sqrt();
                assert!((cn - s[j]).abs() < 1e-12);
            }
            let back = gemm(&avh, &vh, m, r, n);
            for (x, y) in back.iter().zip(&a) {
                assert!((*x - *y).abs() < 1e-12, "{m}x{n} reconstruction");
            }
        }
    }

    fn compare(mps: &mut MpsState, d: &Dense) {
        let mut worst: f64 = 0.0;
        for i in 0..d.v.len() {
            let a = mps.amplitude(&d.bits(i)).unwrap();
            worst = worst.max((a - d.v[i]).abs());
        }
        assert!(worst < 1e-10, "amplitude error {worst}");
        for q in 0..d.n {
            let want: f64 = d.v.iter().enumerate().map(|(i, x)| if i >> q & 1 == 1 { -x.norm_sqr() } else { x.norm_sqr() }).sum();
            assert!((mps.expect_z(q).unwrap() - want).abs() < 1e-10);
        }
    }

    #[test]
    fn random_circuits_match_the_dense_reference() {
        let mut rng = SplitMix64::new(42);
        for trial in 0..6 {
            let n = 5 + trial;
            let mut d = Dense::new(n);
            let mut mps = MpsState::with_options(n, opts(1 << n, 0.0)).unwrap();
            for _ in 0..40 {
                if rng.next_u64() % 3 == 0 {
                    let q = (rng.next_u64() % n as u64) as usize;
                    let m = rnd_mat2(&mut rng);
                    d.g1(q, &m);
                    mps.apply_1q(q, m).unwrap();
                } else {
                    let a = (rng.next_u64() % n as u64) as usize;
                    let mut b = (rng.next_u64() % n as u64) as usize;
                    if a == b {
                        b = (a + 1) % n;
                    }
                    // A random entangling gate: CX dressed with random rotations.
                    let m = mul4(&controlled(&rnd_mat2(&mut rng)), &kron(&rnd_mat2(&mut rng), &rnd_mat2(&mut rng)));
                    d.g2(a, b, &m);
                    mps.apply_2q(a, b, m).unwrap();
                }
            }
            compare(&mut mps, &d);
            assert!((mps.norm_full().unwrap() - 1.0).abs() < 1e-10);
            let st = mps.stats().unwrap();
            assert_eq!(st.fidelity_estimate, 1.0);
        }
    }

    #[test]
    fn named_gates_and_pauli_strings() {
        let n = 7;
        let mut d = Dense::new(n);
        let mut mps = MpsState::with_options(n, opts(128, 0.0)).unwrap();
        let mut rng = SplitMix64::new(3);
        for q in 0..n {
            let m = rnd_mat2(&mut rng);
            d.g1(q, &m);
            mps.apply_1q(q, m).unwrap();
        }
        mps.cx(0, 3).unwrap();
        d.g2(0, 3, &controlled(&mat2(qsim::mat::X)));
        mps.cz(6, 2).unwrap();
        d.g2(6, 2, &controlled(&mat2(qsim::mat::Z)));
        mps.rzz(1, 5, 0.7).unwrap();
        let mut u = [C64::ZERO; 16];
        let (c, s) = (0.35f64.cos(), 0.35f64.sin());
        for (i, sign) in [(0, -1.0), (5, 1.0), (10, 1.0), (15, -1.0)] {
            u[i] = C64::new(c, sign * s);
        }
        d.g2(1, 5, &u);
        mps.cphase(4, 1, 1.1).unwrap();
        d.g2(4, 1, &controlled(&mat2(qsim::mat::phase(1.1))));
        mps.swap(0, 6).unwrap();
        d.g2(0, 6, &SWAP);
        mps.h(3).unwrap();
        d.g1(3, &mat2(qsim::mat::H));
        compare(&mut mps, &d);
        // <X0 Y3 Z6> against the dense state.
        let mut e = Dense { n, v: d.v.clone() };
        e.g1(0, &mat2(qsim::mat::X));
        e.g1(3, &mat2(qsim::mat::Y));
        e.g1(6, &mat2(qsim::mat::Z));
        let want: f64 = d.v.iter().zip(&e.v).map(|(a, b)| a.conj_mul(*b).re).sum();
        let got = mps.expect_pauli(&[(6, 'Z'), (0, 'X'), (3, 'Y')]).unwrap();
        assert!((got - want).abs() < 1e-10, "{got} vs {want}");
    }

    #[test]
    fn ghz_on_200k_qubits() {
        let n = 200_000;
        let mut mps = MpsState::with_options(n, opts(64, 1e-12)).unwrap();
        mps.h(0).unwrap();
        for q in 0..n - 1 {
            mps.cx(q, q + 1).unwrap();
        }
        let st = mps.stats().unwrap();
        assert_eq!(st.max_bond, 2);
        assert!((mps.prob_one(n / 2).unwrap() - 0.5).abs() < 1e-12);
        assert!((mps.expect_pauli(&[(0, 'Z'), (n - 1, 'Z')]).unwrap() - 1.0).abs() < 1e-9);
        assert!((mps.entropy(n / 3).unwrap() - 1.0).abs() < 1e-12);
        let a = mps.amplitude(&vec![1u8; n]).unwrap();
        assert!((a.norm_sqr() - 0.5).abs() < 1e-9);
        for shot in mps.sample(8, 1).unwrap() {
            let ones: u32 = shot.iter().map(|w| w.count_ones()).sum();
            assert!(ones == 0 || ones as usize == n, "GHZ shot with {ones} ones");
        }
    }

    #[test]
    fn truncation_is_tracked_and_the_gauge_restored() {
        // A deep random brickwork on 16 qubits needs χ = 256; cap at 8.
        let n = 16;
        let mut mps = MpsState::with_options(n, opts(8, 1e-12)).unwrap();
        let mut rng = SplitMix64::new(9);
        for layer in 0..10 {
            for q in (layer % 2..n - 1).step_by(2) {
                let m = mul4(&controlled(&mat2(qsim::mat::X)), &kron(&rnd_mat2(&mut rng), &rnd_mat2(&mut rng)));
                mps.apply_2q(q, q + 1, m).unwrap();
            }
        }
        let st = mps.stats().unwrap();
        assert!(st.max_bond <= 8);
        assert!(st.truncations > 0 && st.fidelity_estimate < 1.0);
        let z = mps.expect_z(5).unwrap();
        assert!(z.abs() <= 1.0);
        assert!((mps.norm_full().unwrap() - 1.0).abs() < 1e-10, "canonicalize renormalises");
        assert_eq!(mps.stats().unwrap().canonicalizations, 1);
    }
}
