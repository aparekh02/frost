//! The quantum state as a decision diagram, with gates and readouts.
//!
//! # The representation
//!
//! A state over `n` qubits is a function from `n`-bit strings to amplitudes. Written as a
//! binary decision tree over the qubits, with identical sub-trees merged and scalar factors
//! pushed onto the edges, that function becomes a **weighted DAG** — the decision diagram.
//! Its size is the number of *distinct* sub-functions, not the number of basis states.
//!
//! Three consequences matter here:
//!
//! * `|0…0⟩` is one node per level: `n` nodes.
//! * A uniform superposition over `m` qubits is **zero** nodes on those levels — both
//!   branches agree, so the levels are skipped entirely — plus `n − m` for the rest.
//! * A qubit the circuit is not currently touching (an ancilla at `|0⟩`, or any of the
//!   ~2,500 register qubits a SHA-256 oracle leaves alone between rounds) costs one node,
//!   regardless of how many branches are live. Dead-variable elimination is automatic.
//!
//! What it does *not* beat is entropy: after a hash function has mixed `m` free bits into
//! its output the sub-functions really are all distinct, and the diagram holds `Θ(2^m)`
//! nodes. That bound is the same theorem as `χ ≤ 2^m` for a matrix product state, wearing
//! different clothes. The win over MPS is not the bound, it is everything around it:
//!
//! * **No geometry.** MPS is a one-dimensional chain, so a gate between distant qubits is
//!   routed with SWAPs. On the reversible double-SHA-256 oracle that cost a measured 184.6
//!   SWAPs per gate — a 337× penalty. A decision diagram has no adjacency requirement; a
//!   gate between level 3 and level 2,500 costs the same as between neighbours.
//! * **No decomposition.** A Toffoli is applied directly as a permutation, and an
//!   `m`-controlled phase — the Bitcoin difficulty check, which needs ~75 ancillas and
//!   ~150 Toffoli gates on hardware — is `O(m)` nodes and one traversal.
//! * **No truncation.** Amplitudes are exact algebraic numbers ([`crate::amp`]), so there
//!   is no cutoff, no discarded weight and no fidelity estimate to caveat. A result is
//!   either computed or the machine ran out of room.
//!
//! # Variable order
//!
//! Diagram size depends sharply on the order the qubits are tested in, and the identity
//! order is usually a poor one. [`DdState::with_order`] takes a permutation mapping each
//! qubit to its level. The rule that works for a circuit like SHA-256 is to put the free
//! (superposed) qubits at the top and then follow the order in which values become
//! determined, so each intermediate sits near its inputs and dies quickly. There is no
//! dynamic reordering (sifting) here: the order is fixed at construction.
//!
//! # Gates
//!
//! * One-qubit gates act on a single level and need no special care.
//! * Controlled-`X` families ([`DdState::cx`], [`DdState::ccx`]) are applied as
//!   permutations of the `2^k` cofactors of the involved levels, walked in lockstep so
//!   that whatever structure lies *between* those levels is preserved and shared. This is
//!   what makes a control above, below or interleaved with its target all cost the same.
//! * Multi-controlled phases are diagonal and are applied by descending the all-ones path.
//!
//! Every operation memoises on node identity, which is what turns an exponential tree walk
//! into a DAG walk.

use crate::amp::{Amp, AmpId, AMP_ONE, AMP_ZERO};
use crate::store::{Edge, NodeStore, StoreStats, TERMINAL};
use crate::fx::FxHashMap as HashMap;

/// Counters for one simulation.
#[derive(Clone, Copy, Debug, Default)]
pub struct DdStats {
    pub gates: u64,
    pub one_qubit: u64,
    pub permutations: u64,
    pub phases: u64,
    /// Nodes in the current state's diagram at the last [`DdState::refresh_peak`].
    pub diagram_nodes: usize,
    /// Largest diagram ever seen.
    pub diagram_peak: usize,
    pub gc_runs: u64,
}

/// A key for the lockstep permutation memo. Fixed size, so hashing allocates nothing.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PermKey {
    tag: u32,
    li: u8,
    len: u8,
    edges: [u64; 8],
}

/// A quantum state held as a decision diagram.
pub struct DdState {
    /// The node arena. Public so callers can read [`StoreStats`] and drive collection.
    pub store: NodeStore,
    root: Edge,
    n: usize,
    /// `level_of[qubit]` is the level that qubit is tested at.
    level_of: Vec<u32>,
    add_cache: HashMap<(Edge, Edge), Edge>,
    one_cache: HashMap<(u32, u32, u32), Edge>,
    perm_cache: HashMap<PermKey, [Edge; 8]>,
    phase_cache: HashMap<(u32, u32, u32), Edge>,
    inner_cache: HashMap<(u32, u32, u32), AmpId>,
    weight_cache: HashMap<(u32, u32), f64>,
    /// Interned gate matrices, so the memo key can be a small tag.
    gate_tags: HashMap<[AmpId; 4], u32>,
    next_tag: u32,
    gc_threshold: usize,
    cache_cap: usize,
    stats: DdStats,
}

impl DdState {
    /// `|0…0⟩` on `n` qubits, identity variable order.
    pub fn new(n: usize) -> DdState {
        Self::with_store(n, NodeStore::new(), (0..n as u32).collect())
    }

    /// `|0…0⟩` on `n` qubits with an explicit variable order.
    ///
    /// `level_of[q]` is the level at which qubit `q` is tested; it must be a permutation of
    /// `0..n`.
    pub fn with_order(n: usize, level_of: Vec<u32>) -> DdState {
        Self::with_store(n, NodeStore::new(), level_of)
    }

    /// As [`DdState::with_order`], but on a caller-provided store — use
    /// [`NodeStore::with_spill`] to back the diagram with an SSD.
    pub fn with_store(n: usize, store: NodeStore, level_of: Vec<u32>) -> DdState {
        assert_eq!(level_of.len(), n, "the order must give a level for every qubit");
        let mut seen = vec![false; n];
        for &l in &level_of {
            assert!((l as usize) < n, "level {l} out of range for {n} qubits");
            assert!(!seen[l as usize], "level {l} used twice: the order must be a permutation");
            seen[l as usize] = true;
        }
        let mut s = DdState {
            store,
            root: Edge::ONE,
            n,
            level_of,
            add_cache: HashMap::default(),
            one_cache: HashMap::default(),
            perm_cache: HashMap::default(),
            phase_cache: HashMap::default(),
            inner_cache: HashMap::default(),
            weight_cache: HashMap::default(),
            gate_tags: HashMap::default(),
            next_tag: 0,
            gc_threshold: 1 << 22,
            cache_cap: 1 << 21,
            stats: DdStats::default(),
        };
        // |0…0⟩: at every level take the lo branch; the hi branch is zero.
        let mut e = Edge::ONE;
        for level in (0..n as u32).rev() {
            e = s.store.make_node(level, e, Edge::ZERO);
        }
        s.root = e;
        s
    }

    pub fn qubits(&self) -> usize {
        self.n
    }
    pub fn root(&self) -> Edge {
        self.root
    }
    pub fn stats(&self) -> DdStats {
        self.stats
    }
    pub fn store_stats(&self) -> StoreStats {
        self.store.stats()
    }

    /// Collect when the arena exceeds this many nodes. Set to `usize::MAX` to disable.
    pub fn set_gc_threshold(&mut self, nodes: usize) {
        self.gc_threshold = nodes;
    }

    /// Drop the memo tables once they hold more than this many entries in total.
    ///
    /// The memos are keyed on node identity and every gate allocates fresh nodes, so
    /// entries go stale continuously; without a cap they would outgrow the diagram itself.
    /// They are pure cache, so dropping them costs time and never correctness.
    pub fn set_cache_cap(&mut self, entries: usize) {
        self.cache_cap = entries;
    }

    /// Total entries across every memo table.
    pub fn cache_entries(&self) -> usize {
        self.add_cache.len()
            + self.one_cache.len()
            + self.perm_cache.len()
            + self.phase_cache.len()
            + self.inner_cache.len()
            + self.weight_cache.len()
    }

    /// Record the current diagram size into the stats (an `O(nodes)` walk).
    pub fn refresh_peak(&mut self) -> usize {
        let r = self.root;
        let c = self.store.count_nodes(r);
        self.stats.diagram_nodes = c;
        if c > self.stats.diagram_peak {
            self.stats.diagram_peak = c;
        }
        c
    }

    // ---- small helpers ------------------------------------------------------------

    #[inline]
    fn scale(&mut self, e: Edge, a: AmpId) -> Edge {
        if a == AMP_ZERO || e.is_zero() {
            return Edge::ZERO;
        }
        if a == AMP_ONE {
            return e;
        }
        Edge { amp: self.store.amps.mul(e.amp, a), node: e.node }
    }

    /// The two children of `e` at level `v`, with `e`'s weight folded in. If `e` skips
    /// level `v` (its variable is deeper, or it is the terminal) both children are `e`.
    fn children_at(&mut self, e: Edge, v: u32) -> (Edge, Edge) {
        if e.is_zero() {
            return (Edge::ZERO, Edge::ZERO);
        }
        let ev = self.store.var_of(e);
        if ev > v {
            return (e, e);
        }
        debug_assert_eq!(ev, v, "children_at must be called at or above the edge's level");
        let node = self.store.get(e.node);
        let lo = self.scale(node.lo(), e.amp);
        let hi = self.scale(node.hi(), e.amp);
        (lo, hi)
    }

    fn tag_for(&mut self, m: [AmpId; 4]) -> u32 {
        if let Some(&t) = self.gate_tags.get(&m) {
            return t;
        }
        let t = self.next_tag;
        self.next_tag += 1;
        self.gate_tags.insert(m, t);
        t
    }

    /// `x + y` on diagrams.
    pub fn add(&mut self, x: Edge, y: Edge) -> Edge {
        if x.is_zero() {
            return y;
        }
        if y.is_zero() {
            return x;
        }
        if x.node == y.node {
            let a = self.store.amps.add(x.amp, y.amp);
            return if a == AMP_ZERO { Edge::ZERO } else { Edge { amp: a, node: x.node } };
        }
        let key = if (x.node, x.amp) <= (y.node, y.amp) { (x, y) } else { (y, x) };
        if let Some(&r) = self.add_cache.get(&key) {
            return r;
        }
        let v = self.store.var_of(x).min(self.store.var_of(y));
        debug_assert!(v != u32::MAX, "two distinct terminals cannot exist");
        let (xl, xh) = self.children_at(x, v);
        let (yl, yh) = self.children_at(y, v);
        let lo = self.add(xl, yl);
        let hi = self.add(xh, yh);
        let r = self.store.make_node(v, lo, hi);
        self.add_cache.insert(key, r);
        r
    }

    /// A linear combination `Σ cᵢ·|φᵢ⟩`, exact.
    pub fn linear_comb(&mut self, terms: &[(AmpId, Edge)]) -> Edge {
        let mut acc = Edge::ZERO;
        for &(c, e) in terms {
            let t = self.scale(e, c);
            acc = self.add(acc, t);
        }
        acc
    }

    // ---- one-qubit gates ------------------------------------------------------------

    /// Apply a 2×2 matrix `[[m00, m01], [m10, m11]]` to one qubit.
    pub fn apply_1q(&mut self, q: usize, m: [Amp; 4]) {
        let ids = [
            self.store.amps.intern(m[0]),
            self.store.amps.intern(m[1]),
            self.store.amps.intern(m[2]),
            self.store.amps.intern(m[3]),
        ];
        let level = self.level_of[q];
        let tag = self.tag_for(ids);
        let r = self.root;
        self.root = self.g1(r, level, ids, tag);
        self.stats.gates += 1;
        self.stats.one_qubit += 1;
        self.maybe_gc();
    }

    fn g1(&mut self, e: Edge, level: u32, m: [AmpId; 4], tag: u32) -> Edge {
        if e.is_zero() {
            return Edge::ZERO;
        }
        // The operation is linear in the edge weight, so memoise on the node and rescale.
        let base = Edge { amp: AMP_ONE, node: e.node };
        let r = self.g1_base(base, level, m, tag);
        self.scale(r, e.amp)
    }

    fn g1_base(&mut self, e: Edge, level: u32, m: [AmpId; 4], tag: u32) -> Edge {
        let key = (tag, level, e.node);
        if let Some(&r) = self.one_cache.get(&key) {
            return r;
        }
        let v = self.store.var_of(e);
        let res = if v < level {
            let (lo, hi) = self.children_at(e, v);
            let nlo = self.g1(lo, level, m, tag);
            let nhi = self.g1(hi, level, m, tag);
            self.store.make_node(v, nlo, nhi)
        } else {
            // At the level, or past it (skipped): children_at handles both.
            let (lo, hi) = self.children_at(e, level);
            let a = self.scale(lo, m[0]);
            let b = self.scale(hi, m[1]);
            let nlo = self.add(a, b);
            let c = self.scale(lo, m[2]);
            let d = self.scale(hi, m[3]);
            let nhi = self.add(c, d);
            self.store.make_node(level, nlo, nhi)
        };
        self.one_cache.insert(key, res);
        res
    }

    pub fn h(&mut self, q: usize) {
        let r2 = Amp::ONE.div_sqrt2();
        self.apply_1q(q, [r2, r2, r2, r2.neg()]);
    }
    pub fn x(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ZERO, Amp::ONE, Amp::ONE, Amp::ZERO]);
    }
    pub fn y(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ZERO, Amp::I.neg(), Amp::I, Amp::ZERO]);
    }
    pub fn z(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ONE, Amp::ZERO, Amp::ZERO, Amp::NEG_ONE]);
    }
    pub fn s(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ONE, Amp::ZERO, Amp::ZERO, Amp::I]);
    }
    pub fn sdg(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ONE, Amp::ZERO, Amp::ZERO, Amp::I.neg()]);
    }
    /// The T gate — exact, because `ω = e^{iπ/4}` is a ring element.
    pub fn t(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ONE, Amp::ZERO, Amp::ZERO, Amp::OMEGA]);
    }
    pub fn tdg(&mut self, q: usize) {
        self.apply_1q(q, [Amp::ONE, Amp::ZERO, Amp::ZERO, Amp::OMEGA.conj()]);
    }

    // ---- permutations: X, CX, CCX, SWAP ---------------------------------------------

    /// Apply a permutation of the computational basis on `qs`, given as `perm[i] = j`
    /// meaning basis index `i` is sent to index `j`. Index bit ordering follows `qs`
    /// ascending by **level**, most significant first.
    ///
    /// At most 3 qubits (8 basis states), which covers `X`, `CX`, `CZ`, `SWAP` and `CCX`.
    pub fn apply_perm(&mut self, qs: &[usize], perm: &[u8]) {
        assert!(qs.len() <= 3, "apply_perm handles at most 3 qubits");
        assert_eq!(perm.len(), 1 << qs.len());
        let mut levels: Vec<u32> = qs.iter().map(|&q| self.level_of[q]).collect();
        levels.sort_unstable();
        for w in levels.windows(2) {
            assert_ne!(w[0], w[1], "a gate cannot name the same qubit twice");
        }
        let tag = self.next_tag;
        self.next_tag += 1;
        let r = self.root;
        let out = self.perm_rec(&[r], &levels, 0, perm, tag);
        self.root = out[0];
        self.stats.gates += 1;
        self.stats.permutations += 1;
        self.maybe_gc();
    }

    /// Walk `cur` (the `2^li` cofactors already resolved) down in lockstep.
    ///
    /// Lockstep is the point: levels between the gate's own levels are split and rebuilt
    /// identically across all cofactors, so structure between a control and a distant
    /// target is preserved and still shared. That is why a span of 2,500 levels costs the
    /// same as a span of one.
    fn perm_rec(
        &mut self,
        cur: &[Edge],
        levels: &[u32],
        li: usize,
        perm: &[u8],
        tag: u32,
    ) -> Vec<Edge> {
        if li == levels.len() {
            let mut out = vec![Edge::ZERO; cur.len()];
            for (i, &c) in cur.iter().enumerate() {
                out[perm[i] as usize] = c;
            }
            return out;
        }

        let mut key = PermKey { tag, li: li as u8, len: cur.len() as u8, edges: [0; 8] };
        for (i, &e) in cur.iter().enumerate() {
            key.edges[i] = ((e.amp as u64) << 32) | e.node as u64;
        }
        if let Some(&hit) = self.perm_cache.get(&key) {
            return hit[..cur.len()].to_vec();
        }

        let target = levels[li];
        let v = cur
            .iter()
            .map(|&e| self.store.var_of(e))
            .min()
            .expect("cofactor vector is never empty");

        let out: Vec<Edge> = if v < target {
            // An uninvolved level above the next gate level: split, recurse, rebuild.
            let mut los = Vec::with_capacity(cur.len());
            let mut his = Vec::with_capacity(cur.len());
            for &e in cur {
                let (l, h) = self.children_at(e, v);
                los.push(l);
                his.push(h);
            }
            let rlo = self.perm_rec(&los, levels, li, perm, tag);
            let rhi = self.perm_rec(&his, levels, li, perm, tag);
            (0..cur.len()).map(|i| self.store.make_node(v, rlo[i], rhi[i])).collect()
        } else {
            // At (or past, i.e. skipping) the gate level: split it and go one deeper.
            let mut next = Vec::with_capacity(cur.len() * 2);
            for &e in cur {
                let (l, h) = self.children_at(e, target);
                next.push(l);
                next.push(h);
            }
            let r = self.perm_rec(&next, levels, li + 1, perm, tag);
            (0..cur.len())
                .map(|i| self.store.make_node(target, r[2 * i], r[2 * i + 1]))
                .collect()
        };

        let mut store = [Edge::ZERO; 8];
        store[..out.len()].copy_from_slice(&out);
        self.perm_cache.insert(key, store);
        out
    }

    /// Build the permutation table for a controlled-`X` with the given controls and target,
    /// in the index convention [`DdState::apply_perm`] expects.
    fn cx_perm(&self, qs: &[usize], controls: &[usize], target: usize) -> Vec<u8> {
        // Sort the qubits by level; index bit 0 is the most significant.
        let mut by_level: Vec<usize> = qs.to_vec();
        by_level.sort_by_key(|&q| self.level_of[q]);
        let k = by_level.len();
        let pos = |q: usize| by_level.iter().position(|&x| x == q).expect("qubit in list");
        let tpos = pos(target);
        let cpos: Vec<usize> = controls.iter().map(|&c| pos(c)).collect();
        let bit = |i: usize, p: usize| (i >> (k - 1 - p)) & 1;
        (0..(1usize << k))
            .map(|i| {
                if cpos.iter().all(|&p| bit(i, p) == 1) {
                    (i ^ (1 << (k - 1 - tpos))) as u8
                } else {
                    i as u8
                }
            })
            .collect()
    }

    pub fn cx(&mut self, control: usize, target: usize) {
        let qs = [control, target];
        let perm = self.cx_perm(&qs, &[control], target);
        self.apply_perm(&qs, &perm);
    }

    pub fn ccx(&mut self, c1: usize, c2: usize, target: usize) {
        let qs = [c1, c2, target];
        let perm = self.cx_perm(&qs, &[c1, c2], target);
        self.apply_perm(&qs, &perm);
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        // In level order the two basis states 01 and 10 exchange.
        self.apply_perm(&[a, b], &[0, 2, 1, 3]);
    }

    // ---- diagonal multi-controlled phases --------------------------------------------

    /// Multiply the amplitude of every basis state whose `controls` are all `1` by `phase`.
    ///
    /// This is the Bitcoin difficulty check and the Grover phase oracle. On hardware an
    /// `m`-controlled gate needs a ladder of ancillas and `O(m)` Toffoli gates; here it is
    /// `O(m)` nodes and one traversal, with no ancillas and no decomposition.
    pub fn mc_phase(&mut self, controls: &[usize], phase: Amp) {
        let mut levels: Vec<u32> = controls.iter().map(|&q| self.level_of[q]).collect();
        levels.sort_unstable();
        let p = self.store.amps.intern(phase);
        let tag = self.next_tag;
        self.next_tag += 1;
        let r = self.root;
        self.root = self.phase_rec(r, &levels, 0, p, tag);
        self.stats.gates += 1;
        self.stats.phases += 1;
        self.maybe_gc();
    }

    /// `Z` on the all-ones pattern of `controls`.
    pub fn mcz(&mut self, controls: &[usize]) {
        self.mc_phase(controls, Amp::NEG_ONE);
    }

    fn phase_rec(&mut self, e: Edge, levels: &[u32], ci: usize, p: AmpId, tag: u32) -> Edge {
        if e.is_zero() {
            return Edge::ZERO;
        }
        if ci == levels.len() {
            return self.scale(e, p);
        }
        let base = Edge { amp: AMP_ONE, node: e.node };
        let key = (tag, ci as u32, e.node);
        let r = if let Some(&hit) = self.phase_cache.get(&key) {
            hit
        } else {
            let c = levels[ci];
            let v = self.store.var_of(base);
            let res = if v < c {
                let (lo, hi) = self.children_at(base, v);
                let nlo = self.phase_rec(lo, levels, ci, p, tag);
                let nhi = self.phase_rec(hi, levels, ci, p, tag);
                self.store.make_node(v, nlo, nhi)
            } else {
                let (lo, hi) = self.children_at(base, c);
                let nhi = self.phase_rec(hi, levels, ci + 1, p, tag);
                self.store.make_node(c, lo, nhi)
            };
            self.phase_cache.insert(key, res);
            res
        };
        self.scale(r, e.amp)
    }

    // ---- readouts --------------------------------------------------------------------

    /// The exact amplitude of one basis state, indexed by qubit (not by level).
    pub fn amplitude(&mut self, bits: &[bool]) -> Amp {
        assert_eq!(bits.len(), self.n);
        // Re-index by level.
        let mut by_level = vec![false; self.n];
        for (q, &b) in bits.iter().enumerate() {
            by_level[self.level_of[q] as usize] = b;
        }
        let mut e = self.root;
        let mut acc = self.store.amps.get(e.amp);
        for (level, &b) in by_level.iter().enumerate() {
            if e.is_zero() {
                return Amp::ZERO;
            }
            if e.node == TERMINAL {
                // Every remaining level is skipped: the amplitude does not depend on them.
                break;
            }
            let node = self.store.get(e.node);
            if node.var as usize > level {
                continue; // this level is skipped
            }
            let child = if b { node.hi() } else { node.lo() };
            if child.is_zero() {
                return Amp::ZERO;
            }
            acc = acc.mul(self.store.amps.get(child.amp));
            e = child;
        }
        acc
    }

    /// `⟨a|b⟩`, exact. Pass [`DdState::root`] for the current state.
    pub fn inner(&mut self, a: Edge, b: Edge) -> Amp {
        let id = self.inner_rec(a, b, 0);
        self.store.amps.get(id)
    }

    fn inner_rec(&mut self, a: Edge, b: Edge, level: u32) -> AmpId {
        if a.is_zero() || b.is_zero() {
            return AMP_ZERO;
        }
        // Linear in both weights: memoise on the node pair and rescale.
        let ca = self.store.amps.get(a.amp).conj();
        let ca = self.store.amps.intern(ca);
        let w = self.store.amps.mul(ca, b.amp);
        let base = self.inner_base(a.node, b.node, level);
        self.store.amps.mul(w, base)
    }

    fn inner_base(&mut self, an: u32, bn: u32, level: u32) -> AmpId {
        if level as usize == self.n {
            return AMP_ONE;
        }
        let key = if an <= bn { (an, bn, level) } else { (bn, an, level) };
        if let Some(&r) = self.inner_cache.get(&key) {
            return r;
        }
        let a = Edge { amp: AMP_ONE, node: an };
        let b = Edge { amp: AMP_ONE, node: bn };
        let va = self.store.var_of(a);
        let vb = self.store.var_of(b);
        let res = if va > level && vb > level {
            // Both skip this level, so both branches agree: the sum is doubled. Doubling
            // only shifts the exponent, so a long run of skipped levels (2^64 over a
            // 64-qubit uniform superposition) costs nothing and cannot overflow.
            let inner = self.inner_base(an, bn, level + 1);
            self.store.amps.mul_pow2(inner, 1)
        } else {
            let (al, ah) = self.children_at(a, level);
            let (bl, bh) = self.children_at(b, level);
            let lo = self.inner_rec(al, bl, level + 1);
            let hi = self.inner_rec(ah, bh, level + 1);
            self.store.amps.add(lo, hi)
        };
        self.inner_cache.insert(key, res);
        res
    }

    /// `⟨ψ|ψ⟩` for the current state. Exactly 1 for a normalised state.
    pub fn norm_sqr(&mut self) -> f64 {
        let r = self.root;
        let v = self.inner(r, r);
        v.to_c64().0
    }

    /// `Σ_x ψ(x)` — the unnormalised overlap with the uniform superposition, which is what
    /// `⟨ψ|O|ψ⟩` reduces to when `|ψ⟩` is uniform. One bottom-up pass, `O(nodes)`.
    pub fn sum_amplitudes(&mut self) -> Amp {
        let r = self.root;
        let id = self.sum_rec(r, 0);
        self.store.amps.get(id)
    }

    fn sum_rec(&mut self, e: Edge, level: u32) -> AmpId {
        if e.is_zero() {
            return AMP_ZERO;
        }
        if level as usize == self.n {
            return e.amp;
        }
        let v = self.store.var_of(e);
        if v > level {
            let inner = self.sum_rec(e, level + 1);
            return self.store.amps.mul_pow2(inner, 1);
        }
        let (lo, hi) = self.children_at(e, level);
        let a = self.sum_rec(lo, level + 1);
        let b = self.sum_rec(hi, level + 1);
        self.store.amps.add(a, b)
    }

    /// Total squared weight below `e` starting at `level` — the unnormalised probability.
    fn weight(&mut self, e: Edge, level: u32) -> f64 {
        if e.is_zero() {
            return 0.0;
        }
        let w = self.store.amps.get(e.amp).norm_sqr();
        w * self.weight_base(e.node, level)
    }

    fn weight_base(&mut self, node: u32, level: u32) -> f64 {
        if level as usize == self.n {
            return 1.0;
        }
        if let Some(&r) = self.weight_cache.get(&(node, level)) {
            return r;
        }
        let e = Edge { amp: AMP_ONE, node };
        let v = self.store.var_of(e);
        let res = if v > level {
            2.0 * self.weight_base(node, level + 1)
        } else {
            let (lo, hi) = self.children_at(e, level);
            self.weight(lo, level + 1) + self.weight(hi, level + 1)
        };
        self.weight_cache.insert((node, level), res);
        res
    }

    /// The probability that qubit `q` reads `1`.
    pub fn prob_one(&mut self, q: usize) -> f64 {
        let level = self.level_of[q];
        let total = self.weight(self.root, 0);
        if total == 0.0 {
            return 0.0;
        }
        let r = self.root;
        self.prob_one_rec(r, 0, level) / total
    }

    fn prob_one_rec(&mut self, e: Edge, level: u32, target: u32) -> f64 {
        if e.is_zero() {
            return 0.0;
        }
        if level == target {
            let (_, hi) = self.children_at(e, target);
            return self.weight(hi, target + 1);
        }
        let v = self.store.var_of(e);
        if v > level {
            // Level skipped: both branches identical, so each contributes half the weight.
            return 2.0 * self.prob_one_rec(e, level + 1, target);
        }
        let (lo, hi) = self.children_at(e, level);
        self.prob_one_rec(lo, level + 1, target) + self.prob_one_rec(hi, level + 1, target)
    }

    /// Draw `shots` measurement outcomes, each a vector of bits indexed by qubit.
    pub fn sample(&mut self, shots: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let z = z ^ (z >> 31);
            (z >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            let mut by_level = vec![false; self.n];
            let mut e = self.root;
            for level in 0..self.n as u32 {
                let (lo, hi) = self.children_at(e, level);
                let wl = self.weight(lo, level + 1);
                let wh = self.weight(hi, level + 1);
                let total = wl + wh;
                let take_hi = if total <= 0.0 { false } else { next() * total >= wl };
                by_level[level as usize] = take_hi;
                e = if take_hi { hi } else { lo };
            }
            let mut bits = vec![false; self.n];
            for q in 0..self.n {
                bits[q] = by_level[self.level_of[q] as usize];
            }
            out.push(bits);
        }
        out
    }

    /// Every basis state with a non-zero amplitude, or `None` if there are more than
    /// `limit` of them.
    ///
    /// This is the readout a decision diagram is uniquely good at and a statevector is
    /// not: the cost is proportional to the number of *live* branches, not to `2ⁿ`. After a
    /// reversible oracle over `m` superposed bits there are exactly `2^m` of them, however
    /// wide the register is, so the full answer set of a 2,593-qubit circuit can be read
    /// out in full and checked against a classical reference.
    pub fn basis_states(&mut self, limit: usize) -> Option<Vec<(Vec<bool>, Amp)>> {
        let mut out = Vec::new();
        let mut bits = vec![false; self.n];
        let root = self.root;
        if self.enumerate(root, 0, &mut bits, &mut out, limit) {
            // Re-index from level order to qubit order.
            for (b, _) in out.iter_mut() {
                let by_level = b.clone();
                for q in 0..self.n {
                    b[q] = by_level[self.level_of[q] as usize];
                }
            }
            Some(out)
        } else {
            None
        }
    }

    /// Depth-first walk collecting live paths. Returns false once `limit` is exceeded.
    ///
    /// `children_at` folds the incoming weight into the child it returns, so the edge
    /// reaching the terminal already carries the whole product and no separate accumulator
    /// is needed. A skipped level branches both ways with the same weight, which is
    /// exactly right: the amplitude does not depend on that qubit.
    fn enumerate(
        &mut self,
        e: Edge,
        level: u32,
        bits: &mut Vec<bool>,
        out: &mut Vec<(Vec<bool>, Amp)>,
        limit: usize,
    ) -> bool {
        if e.is_zero() {
            return true;
        }
        if level as usize == self.n {
            if out.len() >= limit {
                return false;
            }
            out.push((bits.clone(), self.store.amps.get(e.amp)));
            return true;
        }
        let (lo, hi) = self.children_at(e, level);
        for (b, child) in [(false, lo), (true, hi)] {
            if child.is_zero() {
                continue;
            }
            bits[level as usize] = b;
            if !self.enumerate(child, level + 1, bits, out, limit) {
                return false;
            }
        }
        bits[level as usize] = false;
        true
    }

    /// The full statevector, ordered by qubit index. Only for small `n` — it allocates
    /// `2^n` amplitudes and exists so the diagram can be checked against brute force.
    pub fn to_statevector(&mut self) -> Vec<(f64, f64)> {
        assert!(self.n <= 24, "to_statevector is a test aid; {} qubits is too many", self.n);
        let mut v = Vec::with_capacity(1 << self.n);
        for i in 0..(1u64 << self.n) {
            let bits: Vec<bool> = (0..self.n).map(|q| (i >> q) & 1 == 1).collect();
            v.push(self.amplitude(&bits).to_c64());
        }
        v
    }

    // ---- collection -------------------------------------------------------------------

    fn maybe_gc(&mut self) {
        if self.cache_entries() > self.cache_cap {
            self.clear_caches();
        }
        if self.store.stats().nodes >= self.gc_threshold {
            self.gc();
        }
    }

    /// Collect, keeping only the current state. Every memo is keyed on node identity and
    /// the collector renumbers nodes, so all caches are dropped here.
    pub fn gc(&mut self) {
        let mut roots = [self.root];
        self.store.gc(&mut roots);
        self.root = roots[0];
        self.add_cache.clear();
        self.one_cache.clear();
        self.perm_cache.clear();
        self.phase_cache.clear();
        self.inner_cache.clear();
        self.weight_cache.clear();
        self.stats.gc_runs += 1;
    }

    /// Collect while also keeping `extra` alive, rewriting it in place.
    pub fn gc_keeping(&mut self, extra: &mut [Edge]) {
        let mut roots = Vec::with_capacity(extra.len() + 1);
        roots.push(self.root);
        roots.extend_from_slice(extra);
        self.store.gc(&mut roots);
        self.root = roots[0];
        extra.copy_from_slice(&roots[1..]);
        self.add_cache.clear();
        self.one_cache.clear();
        self.perm_cache.clear();
        self.phase_cache.clear();
        self.inner_cache.clear();
        self.weight_cache.clear();
        self.stats.gc_runs += 1;
    }

    /// Drop every memo table without collecting. Caches are pure: this only costs time.
    pub fn clear_caches(&mut self) {
        self.add_cache.clear();
        self.one_cache.clear();
        self.perm_cache.clear();
        self.phase_cache.clear();
        self.inner_cache.clear();
        self.weight_cache.clear();
    }

    /// Replace the state (used by operators that build a new diagram, such as `Γ`).
    pub fn set_root(&mut self, e: Edge) {
        self.root = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn amp_close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
    }

    /// A plain dense simulator to check the diagram against.
    struct Dense {
        n: usize,
        v: Vec<(f64, f64)>,
    }
    impl Dense {
        fn new(n: usize) -> Dense {
            let mut v = vec![(0.0, 0.0); 1 << n];
            v[0] = (1.0, 0.0);
            Dense { n, v }
        }
        fn apply_1q(&mut self, q: usize, m: [(f64, f64); 4]) {
            let step = 1usize << q;
            for i in 0..(1usize << self.n) {
                if i & step != 0 {
                    continue;
                }
                let (a, b) = (self.v[i], self.v[i | step]);
                let mul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
                let add = |x: (f64, f64), y: (f64, f64)| (x.0 + y.0, x.1 + y.1);
                self.v[i] = add(mul(m[0], a), mul(m[1], b));
                self.v[i | step] = add(mul(m[2], a), mul(m[3], b));
            }
        }
        fn h(&mut self, q: usize) {
            let r = std::f64::consts::FRAC_1_SQRT_2;
            self.apply_1q(q, [(r, 0.0), (r, 0.0), (r, 0.0), (-r, 0.0)]);
        }
        fn x(&mut self, q: usize) {
            self.apply_1q(q, [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)]);
        }
        fn z(&mut self, q: usize) {
            self.apply_1q(q, [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)]);
        }
        fn t(&mut self, q: usize) {
            let r = std::f64::consts::FRAC_1_SQRT_2;
            self.apply_1q(q, [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (r, r)]);
        }
        fn cx(&mut self, c: usize, t: usize) {
            for i in 0..(1usize << self.n) {
                if i & (1 << c) != 0 && i & (1 << t) == 0 {
                    self.v.swap(i, i | (1 << t));
                }
            }
        }
        fn ccx(&mut self, a: usize, b: usize, t: usize) {
            for i in 0..(1usize << self.n) {
                if i & (1 << a) != 0 && i & (1 << b) != 0 && i & (1 << t) == 0 {
                    self.v.swap(i, i | (1 << t));
                }
            }
        }
    }

    #[test]
    fn the_initial_state_is_one_node_per_level() {
        let mut s = DdState::new(64);
        assert_eq!(s.refresh_peak(), 64);
        let bits = vec![false; 64];
        assert_eq!(s.amplitude(&bits), Amp::ONE);
        let mut one = vec![false; 64];
        one[7] = true;
        assert_eq!(s.amplitude(&one), Amp::ZERO);
        assert!((s.norm_sqr() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_uniform_superposition_costs_no_nodes_on_its_own_levels() {
        // The central claim about why a wide register is cheap: H on the top m levels
        // makes both branches equal, so those levels vanish from the diagram.
        let n = 200;
        let mut s = DdState::new(n);
        for q in 0..64 {
            s.h(q);
        }
        // 64 superposed levels contribute 0 nodes; the remaining 136 |0⟩ levels contribute
        // one each.
        assert_eq!(s.refresh_peak(), n - 64);
        assert!((s.norm_sqr() - 1.0).abs() < 1e-9);
        let bits = vec![false; n];
        let a = s.amplitude(&bits).to_c64();
        assert!((a.0 - 2f64.powf(-32.0)).abs() < 1e-18);
    }

    #[test]
    fn ghz_on_many_qubits() {
        let n = 500;
        let mut s = DdState::new(n);
        s.h(0);
        for q in 1..n {
            s.cx(0, q);
        }
        // |0…0⟩ + |1…1⟩ over √2. Unlike an MPS, where GHZ is χ = 2, a decision diagram
        // needs two chains below the top node — "all remaining are 0" and "all remaining
        // are 1" are different sub-functions — so 2n − 1 nodes, still linear in n.
        let nodes = s.refresh_peak();
        assert_eq!(nodes, 2 * n - 1, "GHZ should be 2n-1 nodes, got {nodes}");
        let zeros = vec![false; n];
        let ones = vec![true; n];
        let r = std::f64::consts::FRAC_1_SQRT_2;
        assert!(amp_close(s.amplitude(&zeros).to_c64(), (r, 0.0)));
        assert!(amp_close(s.amplitude(&ones).to_c64(), (r, 0.0)));
        let mut mixed = vec![false; n];
        mixed[3] = true;
        assert_eq!(s.amplitude(&mixed), Amp::ZERO);
        assert!((s.norm_sqr() - 1.0).abs() < 1e-9);
        assert!((s.prob_one(0) - 0.5).abs() < 1e-9);
        assert!((s.prob_one(n - 1) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn random_circuits_match_a_dense_simulator() {
        // The main correctness test: random Clifford+T circuits, every gate kind, with
        // controls and targets at arbitrary relative positions.
        let n = 9;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for trial in 0..24 {
            let mut dd = DdState::new(n);
            let mut dn = Dense::new(n);
            for _ in 0..70 {
                let kind = next() % 6;
                let a = (next() as usize) % n;
                let b = (next() as usize) % n;
                let c = (next() as usize) % n;
                match kind {
                    0 => {
                        dd.h(a);
                        dn.h(a);
                    }
                    1 => {
                        dd.x(a);
                        dn.x(a);
                    }
                    2 => {
                        dd.z(a);
                        dn.z(a);
                    }
                    3 => {
                        dd.t(a);
                        dn.t(a);
                    }
                    4 => {
                        if a != b {
                            dd.cx(a, b);
                            dn.cx(a, b);
                        }
                    }
                    _ => {
                        if a != b && b != c && a != c {
                            dd.ccx(a, b, c);
                            dn.ccx(a, b, c);
                        }
                    }
                }
            }
            let got = dd.to_statevector();
            for i in 0..(1usize << n) {
                assert!(
                    amp_close(got[i], dn.v[i]),
                    "trial {trial} index {i}: dd {:?} dense {:?}",
                    got[i],
                    dn.v[i]
                );
            }
        }
    }

    #[test]
    fn controls_work_at_any_distance_and_either_side_of_the_target() {
        // A control far below its target is the case that a naive top-down walk gets
        // wrong; it must agree with the dense result.
        let n = 12;
        for &(c, t) in &[(0usize, 11usize), (11, 0), (5, 6), (6, 5), (1, 9), (9, 1)] {
            let mut dd = DdState::new(n);
            let mut dn = Dense::new(n);
            for q in 0..n {
                dd.h(q);
                dn.h(q);
            }
            dd.t(t);
            dn.t(t);
            dd.cx(c, t);
            dn.cx(c, t);
            dd.ccx(c, t, (c + 3) % n);
            dn.ccx(c, t, (c + 3) % n);
            let got = dd.to_statevector();
            for i in 0..(1usize << n) {
                assert!(amp_close(got[i], dn.v[i]), "control {c} target {t} index {i}");
            }
        }
    }

    #[test]
    fn a_multi_controlled_phase_needs_no_ancillas() {
        let n = 10;
        let mut s = DdState::new(n);
        for q in 0..n {
            s.h(q);
        }
        let before = s.refresh_peak();
        let all: Vec<usize> = (0..n).collect();
        s.mcz(&all);
        let after = s.refresh_peak();
        // Only the all-ones path is touched, so the diagram grows by O(n), not 2^n.
        assert!(after <= before + n + 2, "mcz grew the diagram from {before} to {after}");
        let ones = vec![true; n];
        let zeros = vec![false; n];
        let amp = 2f64.powf(-(n as f64) / 2.0);
        assert!(amp_close(s.amplitude(&ones).to_c64(), (-amp, 0.0)));
        assert!(amp_close(s.amplitude(&zeros).to_c64(), (amp, 0.0)));
        assert!((s.norm_sqr() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn grover_finds_a_marked_state() {
        // Six iterations on six qubits with one marked item: the textbook optimum, and a
        // success probability of ~99.8%. Everything here is exact — there is no
        // floating-point state anywhere, and the final amplitude is an exact ring element.
        //
        // Six qubits rather than ten because exact rational amplitudes gain log2(N) bits
        // of denominator per diffusion; see the note in `crate::amp` on the depth limit.
        let n = 6;
        let marked: usize = 0b101101;
        let mut s = DdState::new(n);
        for q in 0..n {
            s.h(q);
        }
        // k* = 0.582781·√N is the expected-cost optimum; for a single run to maximum
        // success probability the right count is the nearest integer to
        // (π/4)/θ − 1/2 with sin θ = 1/√N, which is 6 here.
        let theta = (1.0f64 / (1u64 << n) as f64).sqrt().asin();
        let iters = ((std::f64::consts::FRAC_PI_4 / theta) - 0.5).round() as usize;
        assert_eq!(iters, 6);
        for _ in 0..iters {
            // Phase oracle: flip the marked basis state.
            let flip: Vec<usize> = (0..n).filter(|&q| (marked >> q) & 1 == 0).collect();
            for &q in &flip {
                s.x(q);
            }
            let all: Vec<usize> = (0..n).collect();
            s.mcz(&all);
            for &q in &flip {
                s.x(q);
            }
            // Diffusion: H, flip about |0…0⟩, H.
            for q in 0..n {
                s.h(q);
                s.x(q);
            }
            let all: Vec<usize> = (0..n).collect();
            s.mcz(&all);
            for q in 0..n {
                s.x(q);
                s.h(q);
            }
        }
        let bits: Vec<bool> = (0..n).map(|q| (marked >> q) & 1 == 1).collect();
        let p = s.amplitude(&bits).norm_sqr();
        assert!(p > 0.99, "marked amplitude probability was only {p}");
        assert!((s.norm_sqr() - 1.0).abs() < 1e-9);

        // Sampling must agree: nearly every shot returns the marked string.
        let shots = s.sample(64, 7);
        let hits = shots.iter().filter(|b| **b == bits).count();
        assert!(hits >= 60, "only {hits}/64 shots found the marked state");
    }

    #[test]
    fn inner_products_and_sums_are_exact() {
        let n = 6;
        let mut s = DdState::new(n);
        for q in 0..n {
            s.h(q);
        }
        let uniform = s.root();
        // ⟨ψ|ψ⟩ = 1 exactly, as a ring element.
        assert_eq!(s.inner(uniform, uniform), Amp::ONE);
        // Σ_x ψ(x) = 2^n · 2^(-n/2) = 2^(n/2).
        let sum = s.sum_amplitudes();
        assert!((sum.to_c64().0 - 8.0).abs() < 1e-12);

        // Phase-flip one state, then the overlap with the original is 1 − 2/2^n.
        s.x(0);
        let all: Vec<usize> = (0..n).collect();
        s.mcz(&all);
        s.x(0);
        let flipped = s.root();
        let ov = s.inner(uniform, flipped);
        assert!((ov.to_c64().0 - (1.0 - 2.0 / 64.0)).abs() < 1e-12, "overlap {ov:?}");
    }

    #[test]
    fn a_variable_order_changes_size_but_not_the_answer() {
        let n = 8;
        let rev: Vec<u32> = (0..n as u32).rev().collect();
        let mut a = DdState::new(n);
        let mut b = DdState::with_order(n, rev);
        for s in [&mut a, &mut b] {
            s.h(0);
            for q in 1..n {
                s.cx(0, q);
            }
            s.t(3);
            s.ccx(0, 1, 5);
        }
        let va = a.to_statevector();
        let vb = b.to_statevector();
        for i in 0..(1usize << n) {
            assert!(amp_close(va[i], vb[i]), "orders disagree at index {i}");
        }
    }

    #[test]
    fn collection_preserves_the_state() {
        let n = 10;
        let mut s = DdState::new(n);
        for q in 0..n {
            s.h(q);
        }
        for q in 0..n - 1 {
            s.cx(q, q + 1);
        }
        s.t(2);
        let before = s.to_statevector();
        let nodes_before = s.refresh_peak();
        s.gc();
        let after = s.to_statevector();
        assert_eq!(s.refresh_peak(), nodes_before, "collection must not change the diagram");
        for i in 0..(1usize << n) {
            assert!(amp_close(before[i], after[i]), "state changed at {i} across gc");
        }
        assert!(s.store_stats().gc_runs >= 1);
    }

    #[test]
    fn an_ssd_backed_store_gives_identical_results() {
        let dir = std::env::temp_dir().join(format!("vq-dd-spill-{}", std::process::id()));
        let n = 10;
        let store = NodeStore::with_spill(1 << 14, &dir).expect("spill store");
        let mut a = DdState::with_store(n, store, (0..n as u32).collect());
        let mut b = DdState::new(n);
        for s in [&mut a, &mut b] {
            for q in 0..n {
                s.h(q);
            }
            for q in 0..n - 1 {
                s.ccx(q, (q + 1) % n, (q + 5) % n);
            }
            s.t(1);
            s.mcz(&[0, 4, 9]);
        }
        let va = a.to_statevector();
        let vb = b.to_statevector();
        for i in 0..(1usize << n) {
            assert!(amp_close(va[i], vb[i]), "spilled store disagrees at index {i}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
