//! The node store: a hash-consed arena of decision-diagram nodes, a copying collector,
//! and a segment-paged spill file so the diagram can outgrow RAM.
//!
//! # Nodes and edges
//!
//! A node is a branch on one qubit variable with two outgoing edges, each carrying an
//! interned amplitude. Because amplitudes are interned ([`crate::amp::AmpTable`]) a node is
//! five `u32`s — **20 bytes** — which is what makes a billion-node diagram a storage
//! question rather than an impossible one.
//!
//! ```text
//!     Node { var, lo: (amp, node), hi: (amp, node) }      NodeId 0 is the terminal
//! ```
//!
//! # Hash-consing and canonical form
//!
//! Two structurally identical nodes are stored once. [`NodeStore::make_node`] enforces the
//! two rules that make the representation canonical:
//!
//! * **Variable skipping.** If both edges are identical the node carries no information
//!   about its variable, so it is not created at all and the child edge is returned. This
//!   is the trie's path compression, and it is why an ancilla left in `|0⟩`, or any of the
//!   ~2,500 register qubits a SHA-256 oracle is not currently touching, costs one node per
//!   level instead of one per branch.
//! * **Edge-weight normalisation.** The first non-zero edge weight is divided out of both
//!   edges and pushed up into the incoming edge. Two sub-diagrams that differ only by a
//!   scalar factor therefore become *the same node* with different incoming weights. That
//!   is the multiplicative sharing a plain binary trie cannot express, and it is why this
//!   beats storing a set of bitstrings.
//!
//! Both rules depend on exact amplitude equality, which is why [`crate::amp`] is an
//! algebraic ring and not `f64`.
//!
//! # Garbage collection
//!
//! Gates allocate heavily and orphan almost everything they allocate. The collector is a
//! **copying** one: live nodes are walked from the caller's roots into a fresh arena and
//! the roots are rewritten. That renumbers every `NodeId`, so all live edges must be handed
//! to [`NodeStore::gc`] — there is no way to hold a `NodeId` across a collection otherwise.
//! Copying was chosen over mark-sweep because it compacts for free, which keeps segments
//! dense and makes spilling worthwhile.
//!
//! # Spilling to SSD
//!
//! The arena is cut into fixed segments of `2^20` nodes (20 MiB). When resident bytes
//! exceed the RAM budget, the least-recently-used segment is written to an append-only file
//! and its `Vec` dropped; touching a node in it pages the whole segment back. Nodes are
//! **immutable and content-addressed**, so a segment is written once and never rewritten —
//! there is no write amplification and no endurance cost beyond the single write. That is
//! the property that makes SSD backing viable here and not for a statevector, which
//! rewrites its whole array on every gate.
//!
//! Measured on the development machine (Apple AP0256Z): 2.3 GB/s sequential read, so a
//! page-in costs ~9 ms; 585 MB/s write, so a spill costs ~34 ms.
//!
//! ## The honest cost of spilling
//!
//! The unique table is 32–40 bytes per entry — larger than the 20-byte node it indexes — so
//! spilling nodes while keeping their table entries would save nothing. On spill the
//! entries for that segment are therefore **dropped**. A node identical to a spilled one
//! that is created later will not find it and becomes a duplicate: the diagram stays
//! *correct* but loses some sharing. A Bloom filter over spilled keys counts how often this
//! can have happened, reported as [`StoreStats::possible_duplicates`], so the loss is
//! measured rather than assumed.

use crate::amp::{AmpId, AmpTable, AMP_ONE, AMP_ZERO};
use crate::fx::{FxHashMap as HashMap, FxHashSet};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Index of a node in the store. `0` is the terminal.
pub type NodeId = u32;

/// The terminal node, representing the scalar 1 before the edge weight is applied.
pub const TERMINAL: NodeId = 0;

/// Nodes per segment: 2²⁰ × 20 B = 20 MiB, about 9 ms to page in at the measured 2.3 GB/s.
const SEG_BITS: u32 = 20;
const SEG_SIZE: usize = 1 << SEG_BITS;
const SEG_MASK: u32 = (1 << SEG_BITS) - 1;
const NODE_BYTES: usize = std::mem::size_of::<Node>();

/// A weighted edge: an amplitude times the sub-diagram it points at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Edge {
    pub amp: AmpId,
    pub node: NodeId,
}

impl Edge {
    /// The zero edge. Its target is irrelevant and is pinned to the terminal so that zero
    /// has exactly one representation.
    pub const ZERO: Edge = Edge { amp: AMP_ZERO, node: TERMINAL };
    /// The scalar 1.
    pub const ONE: Edge = Edge { amp: AMP_ONE, node: TERMINAL };

    #[inline]
    pub fn is_zero(self) -> bool {
        self.amp == AMP_ZERO
    }
    #[inline]
    pub fn is_terminal(self) -> bool {
        self.node == TERMINAL
    }
}

/// One branch node. `#[repr(C)]` with only `u32` fields, so a slice of these is plain
/// bytes and can be written to and read from the spill file directly.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Node {
    /// The variable (qubit level) this node branches on.
    pub var: u32,
    pub lo_amp: AmpId,
    pub lo_node: NodeId,
    pub hi_amp: AmpId,
    pub hi_node: NodeId,
}

impl Node {
    #[inline]
    pub fn lo(&self) -> Edge {
        Edge { amp: self.lo_amp, node: self.lo_node }
    }
    #[inline]
    pub fn hi(&self) -> Edge {
        Edge { amp: self.hi_amp, node: self.hi_node }
    }
}

/// A slab of nodes, either resident in RAM or spilled to the file.
struct Segment {
    nodes: Option<Vec<Node>>,
    /// Byte offset in the spill file; meaningful only while `nodes` is `None`.
    file_off: u64,
    /// How many nodes the segment holds (the last segment is partial).
    len: usize,
    /// Monotonic tick of the last access, for LRU eviction.
    touched: u64,
}

/// A small Bloom filter recording the keys of spilled nodes, so that lost sharing can be
/// counted instead of guessed at.
struct Bloom {
    bits: Vec<u64>,
    mask: u64,
}

impl Bloom {
    fn new(expected: usize) -> Bloom {
        // 8 bits per expected key, rounded up to a power of two.
        let want = (expected * 8).max(1 << 16).next_power_of_two();
        Bloom { bits: vec![0; want / 64], mask: (want as u64) - 1 }
    }
    fn hashes(key: &Node) -> [u64; 2] {
        // Two independent 64-bit mixes; the four probes are h1 + i·h2.
        let mut h1 = 0xcbf2_9ce4_8422_2325u64;
        for w in [key.var, key.lo_amp, key.lo_node, key.hi_amp, key.hi_node] {
            h1 ^= w as u64;
            h1 = h1.wrapping_mul(0x100_0000_01b3);
        }
        let mut h2 = h1 ^ 0x9e37_79b9_7f4a_7c15;
        h2 = h2.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h2 ^= h2 >> 33;
        [h1 | 1, h2 | 1]
    }
    fn insert(&mut self, key: &Node) {
        let [h1, h2] = Self::hashes(key);
        for i in 0..4u64 {
            let b = h1.wrapping_add(i.wrapping_mul(h2)) & self.mask;
            self.bits[(b / 64) as usize] |= 1 << (b % 64);
        }
    }
    fn maybe_contains(&self, key: &Node) -> bool {
        let [h1, h2] = Self::hashes(key);
        (0..4u64).all(|i| {
            let b = h1.wrapping_add(i.wrapping_mul(h2)) & self.mask;
            self.bits[(b / 64) as usize] & (1 << (b % 64)) != 0
        })
    }
}

/// Counters describing what the store did. All are measured, none estimated.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreStats {
    /// Nodes currently allocated (live plus not-yet-collected garbage).
    pub nodes: usize,
    /// Largest `nodes` ever reached.
    pub nodes_peak: usize,
    /// Unique-table hits: nodes that were shared rather than created.
    pub hits: u64,
    /// Segments that currently exist.
    pub segments: usize,
    /// Segments currently written out to the spill file.
    pub segments_spilled: usize,
    /// Times a segment was written to the spill file.
    pub page_outs: u64,
    /// Times a segment was read back.
    pub page_ins: u64,
    /// Collections run.
    pub gc_runs: u64,
    /// Nodes freed by collection, cumulative.
    pub gc_freed: u64,
    /// Node creations that a Bloom filter says *may* have duplicated a spilled node.
    /// An upper bound on sharing lost to spilling.
    pub possible_duplicates: u64,
    /// Nodes whose edge weights could not be normalised because the quotient leaves the
    /// ring. Correctness is unaffected; some scalar-multiple sharing is lost.
    pub norm_fallbacks: u64,
    /// Bytes of node data resident in RAM.
    pub bytes_ram: usize,
    /// Bytes written to the spill file.
    pub bytes_disk: u64,
}

/// A hash-consed arena of decision-diagram nodes.
pub struct NodeStore {
    segs: Vec<Segment>,
    unique: HashMap<Node, NodeId>,
    /// Interned amplitudes. Public so operations can do exact arithmetic without a detour.
    pub amps: AmpTable,
    next: u32,
    ram_budget: usize,
    spill: Option<SpillFile>,
    bloom: Option<Bloom>,
    tick: u64,
    stats: StoreStats,
}

struct SpillFile {
    file: std::fs::File,
    path: std::path::PathBuf,
    end: u64,
    /// Remove the file when the store is dropped.
    temp: bool,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl Default for NodeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeStore {
    /// A store that lives entirely in RAM.
    pub fn new() -> NodeStore {
        NodeStore {
            segs: Vec::new(),
            unique: HashMap::default(),
            amps: AmpTable::new(),
            next: 0,
            ram_budget: usize::MAX,
            spill: None,
            bloom: None,
            tick: 0,
            stats: StoreStats::default(),
        }
    }

    /// A store that keeps at most `ram_budget` bytes of nodes in memory and spills the rest
    /// to a file under `dir`, deleted when the store is dropped.
    ///
    /// The budget applies to node storage only; the unique table and amplitude table are
    /// additional and stay resident.
    pub fn with_spill(
        ram_budget: usize,
        dir: impl AsRef<std::path::Path>,
    ) -> std::io::Result<NodeStore> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("vulcan-q-{}.nodes", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;
        let mut s = NodeStore::new();
        s.ram_budget = ram_budget;
        s.spill = Some(SpillFile { file, path, end: 0, temp: true });
        s.bloom = Some(Bloom::new(ram_budget / NODE_BYTES));
        Ok(s)
    }

    /// Where the spill file lives, if there is one.
    pub fn spill_path(&self) -> Option<&std::path::Path> {
        self.spill.as_ref().map(|s| s.path.as_path())
    }

    pub fn stats(&self) -> StoreStats {
        let mut st = self.stats;
        // Slot 0 is the reserved terminal placeholder, not a real node.
        st.nodes = (self.next as usize).saturating_sub(1);
        st.segments = self.segs.len();
        st.segments_spilled = self.segs.iter().filter(|s| s.nodes.is_none()).count();
        st.bytes_ram = self.segs.iter().filter_map(|s| s.nodes.as_ref()).map(|v| v.len() * NODE_BYTES).sum();
        st
    }

    /// Total bytes held, including the unique and amplitude tables.
    pub fn bytes_total(&self) -> usize {
        self.stats().bytes_ram
            + self.unique.len() * (NODE_BYTES + 4 + 8)
            + self.amps.bytes()
    }

    // ---- node access -------------------------------------------------------------

    /// Read a node, paging its segment back in if it has been spilled.
    pub fn get(&mut self, id: NodeId) -> Node {
        debug_assert_ne!(id, TERMINAL, "the terminal has no node record");
        let seg = (id >> SEG_BITS) as usize;
        let idx = (id & SEG_MASK) as usize;
        self.tick += 1;
        let t = self.tick;
        if self.segs[seg].nodes.is_none() {
            self.page_in(seg);
        }
        let s = &mut self.segs[seg];
        s.touched = t;
        s.nodes.as_ref().expect("segment resident after page-in")[idx]
    }

    /// Read a node without the possibility of paging. Panics if the segment is spilled.
    /// Used on hot paths that have already ensured residency.
    #[inline]
    fn get_resident(&self, id: NodeId) -> Option<Node> {
        let seg = (id >> SEG_BITS) as usize;
        let idx = (id & SEG_MASK) as usize;
        self.segs.get(seg)?.nodes.as_ref().map(|v| v[idx])
    }

    /// The variable a node branches on; the terminal is treated as level `u32::MAX`.
    pub fn var_of(&mut self, e: Edge) -> u32 {
        if e.is_terminal() {
            u32::MAX
        } else {
            self.get(e.node).var
        }
    }

    // ---- construction ------------------------------------------------------------

    /// Build (or find) the node branching on `var` with the given edges, returning the
    /// incoming edge with the normalising factor folded in.
    ///
    /// This is where both canonicalisation rules live. Every diagram-building operation
    /// must go through it; constructing a `Node` directly would break canonicity.
    pub fn make_node(&mut self, var: u32, lo: Edge, hi: Edge) -> Edge {
        // Rule 1 — variable skipping: a node whose branches agree carries no information.
        if lo == hi {
            return lo;
        }
        // Both edges zero cannot reach here (they would be equal), so at least one is
        // non-zero. Rule 2 — normalise by the first non-zero weight.
        //
        // The ring is not a field, so the division can fail. It must then be abandoned
        // *entirely*: dividing one edge but not the other, or keeping the factor on the
        // incoming edge without removing it from the children, would change the value.
        let first = if lo.is_zero() { hi.amp } else { lo.amp };
        let (norm, lo, hi) = if first == AMP_ONE {
            (AMP_ONE, lo, hi)
        } else {
            match (self.try_div(lo.amp, first), self.try_div(hi.amp, first)) {
                (Some(a), Some(b)) => (
                    first,
                    Edge { amp: a, node: lo.node },
                    Edge { amp: b, node: hi.node },
                ),
                _ => {
                    self.stats.norm_fallbacks += 1;
                    (AMP_ONE, lo, hi)
                }
            }
        };

        let key = Node {
            var,
            lo_amp: lo.amp,
            lo_node: lo.node,
            hi_amp: hi.amp,
            hi_node: hi.node,
        };
        if let Some(&id) = self.unique.get(&key) {
            self.stats.hits += 1;
            return Edge { amp: norm, node: id };
        }
        if let Some(b) = &self.bloom {
            if b.maybe_contains(&key) {
                self.stats.possible_duplicates += 1;
            }
        }
        let id = self.alloc(key);
        self.unique.insert(key, id);
        Edge { amp: norm, node: id }
    }

    /// Exact division of interned amplitudes, or `None` when the quotient leaves the ring.
    /// See [`crate::amp::Amp::checked_div`].
    fn try_div(&mut self, x: AmpId, y: AmpId) -> Option<AmpId> {
        if x == AMP_ZERO {
            return Some(AMP_ZERO);
        }
        if y == AMP_ONE {
            return Some(x);
        }
        if x == y {
            return Some(AMP_ONE);
        }
        let q = self.amps.get(x).checked_div(self.amps.get(y))?;
        Some(self.amps.intern(q))
    }

    /// Allocate, reserving slot 0 for the terminal on first use.
    fn alloc(&mut self, n: Node) -> NodeId {
        if self.next == TERMINAL {
            // NodeId 0 means "terminal", so no real node may occupy it.
            self.alloc_raw(Node::default());
        }
        self.alloc_raw(n)
    }

    fn alloc_raw(&mut self, n: Node) -> NodeId {
        let id = self.next;
        let seg = (id >> SEG_BITS) as usize;
        if seg >= self.segs.len() {
            self.maybe_spill();
            self.segs.push(Segment {
                nodes: Some(Vec::with_capacity(SEG_SIZE)),
                file_off: 0,
                len: 0,
                touched: self.tick,
            });
        }
        if self.segs[seg].nodes.is_none() {
            self.page_in(seg);
        }
        let s = &mut self.segs[seg];
        let v = s.nodes.as_mut().expect("current segment resident");
        v.push(n);
        s.len = v.len();
        self.next += 1;
        if self.next as usize > self.stats.nodes_peak {
            self.stats.nodes_peak = self.next as usize;
        }
        id
    }

    // ---- spilling ----------------------------------------------------------------

    fn resident_bytes(&self) -> usize {
        self.segs.iter().filter_map(|s| s.nodes.as_ref()).map(|v| v.len() * NODE_BYTES).sum()
    }

    /// Evict least-recently-used segments until the budget is met. Never evicts the
    /// segment currently being filled.
    fn maybe_spill(&mut self) {
        self.maybe_spill_pinning(usize::MAX)
    }

    /// Evict to meet the budget, never touching the segment being filled nor `pinned`.
    ///
    /// Pinning matters on the page-in path: without it, a just-faulted segment is the
    /// least-recently-used candidate and would be written straight back out, so a read
    /// under a tight budget would never terminate.
    fn maybe_spill_pinning(&mut self, pinned: usize) {
        if self.spill.is_none() || self.ram_budget == usize::MAX {
            return;
        }
        let current = (self.next >> SEG_BITS) as usize;
        while self.resident_bytes() > self.ram_budget {
            let victim = self
                .segs
                .iter()
                .enumerate()
                .filter(|(i, s)| *i != current && *i != pinned && s.nodes.is_some() && s.len > 0)
                .min_by_key(|(_, s)| s.touched)
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    if self.page_out(i).is_err() {
                        return; // out of disk: keep it in RAM and let the caller hit the wall
                    }
                }
                None => return,
            }
        }
    }

    fn page_out(&mut self, seg: usize) -> std::io::Result<()> {
        #[cfg(not(unix))]
        {
            let _ = seg;
            return Ok(());
        }
        #[cfg(unix)]
        {
            let nodes = match self.segs[seg].nodes.take() {
                Some(v) => v,
                None => return Ok(()),
            };
            let sp = self.spill.as_mut().expect("spill file present");
            // SAFETY: `Node` is `#[repr(C)]` with five `u32` fields, so it has no padding,
            // no pointers and no invalid bit patterns. A slice of them is plain bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(nodes.as_ptr() as *const u8, nodes.len() * NODE_BYTES)
            };
            let off = sp.end;
            if let Err(e) = sp.file.write_all_at(bytes, off) {
                self.segs[seg].nodes = Some(nodes); // put it back; we are still correct
                return Err(e);
            }
            sp.end += bytes.len() as u64;
            self.stats.bytes_disk = sp.end;
            self.segs[seg].file_off = off;
            self.segs[seg].len = nodes.len();
            self.stats.page_outs += 1;

            // Drop this segment's unique-table entries: keeping them would cost more RAM
            // than the nodes we just freed. Record the keys in the Bloom filter so the
            // sharing we may lose is counted.
            let lo = (seg as u32) << SEG_BITS;
            let hi = lo + SEG_MASK;
            if let Some(b) = self.bloom.as_mut() {
                for (k, v) in self.unique.iter() {
                    if *v >= lo && *v <= hi {
                        b.insert(k);
                    }
                }
            }
            self.unique.retain(|_, v| !(*v >= lo && *v <= hi));
            Ok(())
        }
    }

    fn page_in(&mut self, seg: usize) {
        #[cfg(not(unix))]
        {
            panic!("vulcan-q: segment {seg} is spilled but this platform has no spill support");
        }
        #[cfg(unix)]
        {
            let len = self.segs[seg].len;
            let off = self.segs[seg].file_off;
            let sp = self.spill.as_ref().expect("spilled segment implies a spill file");
            let mut v = vec![Node::default(); len];
            // SAFETY: as in `page_out` — `Node` is plain data, so the destination slice is
            // a valid byte buffer of exactly `len * NODE_BYTES`.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * NODE_BYTES)
            };
            sp.file
                .read_exact_at(bytes, off)
                .expect("vulcan-q: spill file read failed");
            self.segs[seg].nodes = Some(v);
            self.stats.page_ins += 1;
            // Paging in may push us over budget; evict someone else, but not this one.
            self.maybe_spill_pinning(seg);
        }
    }

    // ---- collection --------------------------------------------------------------

    /// Copy the diagrams reachable from `roots` into a fresh arena and rewrite `roots`.
    ///
    /// Every live edge must be passed in: ids not reachable from `roots` are freed, and all
    /// surviving ids change.
    pub fn gc(&mut self, roots: &mut [Edge]) {
        let before = self.next as usize;

        let mut fresh = NodeStore {
            segs: Vec::new(),
            unique: HashMap::with_capacity_and_hasher(self.unique.len() / 2 + 16, Default::default()),
            amps: std::mem::replace(&mut self.amps, AmpTable::new()),
            next: 0,
            ram_budget: self.ram_budget,
            spill: self.spill.take(),
            bloom: self.bloom.take(),
            tick: self.tick,
            stats: self.stats,
        };
        // The spill file's existing contents are unreachable after a copy, so reuse it from
        // the start rather than growing it forever.
        if let Some(sp) = fresh.spill.as_mut() {
            sp.end = 0;
            let _ = sp.file.set_len(0);
        }
        if let Some(b) = fresh.bloom.as_mut() {
            b.bits.iter_mut().for_each(|w| *w = 0);
        }

        let mut map: HashMap<NodeId, Edge> = HashMap::default();
        for r in roots.iter_mut() {
            *r = Self::copy_into(self, &mut fresh, &mut map, *r);
        }

        fresh.stats.gc_runs += 1;
        fresh.stats.gc_freed += before.saturating_sub(fresh.next as usize) as u64;
        fresh.amps.clear_cache();
        *self = fresh;
    }

    /// Iterative post-order copy, so a diagram thousands of levels deep cannot overflow the
    /// stack.
    fn copy_into(
        src: &mut NodeStore,
        dst: &mut NodeStore,
        map: &mut HashMap<NodeId, Edge>,
        root: Edge,
    ) -> Edge {
        if root.is_terminal() || root.is_zero() {
            return root;
        }
        enum Step {
            Visit(NodeId),
            Build(NodeId),
        }
        let mut stack = vec![Step::Visit(root.node)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(id) => {
                    if map.contains_key(&id) {
                        continue;
                    }
                    let n = src.get(id);
                    stack.push(Step::Build(id));
                    for child in [n.hi_node, n.lo_node] {
                        if child != TERMINAL && !map.contains_key(&child) {
                            stack.push(Step::Visit(child));
                        }
                    }
                }
                Step::Build(id) => {
                    if map.contains_key(&id) {
                        continue;
                    }
                    let n = src.get(id);
                    let lo = Self::remap(dst, map, n.lo());
                    let hi = Self::remap(dst, map, n.hi());
                    let e = dst.make_node(n.var, lo, hi);
                    map.insert(id, e);
                }
            }
        }
        Self::remap(dst, map, root)
    }

    /// Translate an edge of the old arena into the new one.
    ///
    /// The copy's `make_node` performs its own edge normalisation, so the rebuilt node
    /// carries a factor of its own. That factor must be **multiplied into** the original
    /// edge's weight; taking either one alone changes the value the diagram represents.
    fn remap(dst: &mut NodeStore, map: &HashMap<NodeId, Edge>, e: Edge) -> Edge {
        if e.is_zero() {
            return Edge::ZERO;
        }
        if e.is_terminal() {
            return e;
        }
        let t = map[&e.node];
        let amp = dst.amps.mul(e.amp, t.amp);
        if amp == AMP_ZERO {
            return Edge::ZERO;
        }
        Edge { amp, node: t.node }
    }

    /// Multiply two interned amplitudes (a convenience so callers need not reach inside).
    #[inline]
    pub fn mul_amp(&mut self, x: AmpId, y: AmpId) -> AmpId {
        self.amps.mul(x, y)
    }

    /// Count the distinct nodes reachable from `e` — the true size of one diagram, as
    /// opposed to the arena's allocation high-water mark.
    pub fn count_nodes(&mut self, e: Edge) -> usize {
        let mut seen = FxHashSet::default();
        let mut stack = vec![e.node];
        while let Some(id) = stack.pop() {
            if id == TERMINAL || !seen.insert(id) {
                continue;
            }
            let n = self.get(id);
            stack.push(n.lo_node);
            stack.push(n.hi_node);
        }
        seen.len()
    }

    /// Whether every segment is currently resident (useful for tests).
    pub fn all_resident(&self) -> bool {
        self.segs.iter().all(|s| s.nodes.is_some())
    }

    /// Force the least-recently-used segment out to disk. Test and benchmark hook.
    pub fn force_spill_one(&mut self) -> bool {
        let current = (self.next >> SEG_BITS) as usize;
        let victim = self
            .segs
            .iter()
            .enumerate()
            .filter(|(i, s)| *i != current && s.nodes.is_some() && s.len > 0)
            .min_by_key(|(_, s)| s.touched)
            .map(|(i, _)| i);
        match victim {
            Some(i) => self.page_out(i).is_ok(),
            None => false,
        }
    }

    /// Resident lookup used by tests to confirm a node survived a spill round trip.
    pub fn peek_resident(&self, id: NodeId) -> Option<Node> {
        self.get_resident(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amp::Amp;

    #[test]
    fn identical_nodes_are_shared() {
        let mut s = NodeStore::new();
        let a = s.make_node(3, Edge::ONE, Edge::ZERO);
        let b = s.make_node(3, Edge::ONE, Edge::ZERO);
        assert_eq!(a, b);
        assert_eq!(s.stats().nodes, 1, "the second request must hit the unique table");
        assert_eq!(s.stats().hits, 1);
    }

    #[test]
    fn a_node_with_equal_branches_is_not_created() {
        let mut s = NodeStore::new();
        let e = s.make_node(7, Edge::ONE, Edge::ONE);
        assert_eq!(e, Edge::ONE, "variable skipping must collapse the node away");
        assert_eq!(s.stats().nodes, 0);
    }

    #[test]
    fn edges_are_normalised_so_scalar_multiples_share_a_node() {
        let mut s = NodeStore::new();
        let two = s.amps.intern(Amp::int(2));
        let four = s.amps.intern(Amp::int(4));
        // (2, 4) and (1, 2) differ by a global factor of 2 and must reach the same node.
        let a = s.make_node(0, Edge { amp: two, node: TERMINAL }, Edge { amp: four, node: TERMINAL });
        let b = s.make_node(0, Edge::ONE, Edge { amp: two, node: TERMINAL });
        assert_eq!(a.node, b.node, "scalar multiples must share structure");
        assert_eq!(s.amps.get(a.amp), Amp::int(2));
        assert_eq!(s.amps.get(b.amp), Amp::ONE);
        assert_eq!(s.stats().nodes, 1);
    }

    #[test]
    fn collection_keeps_live_diagrams_and_frees_the_rest() {
        let mut s = NodeStore::new();
        let keep = s.make_node(1, Edge::ONE, Edge::ZERO);
        let keep = s.make_node(0, keep, Edge::ZERO);
        // Build garbage that nothing points at.
        for v in 2..50u32 {
            let _ = s.make_node(v, Edge::ZERO, Edge::ONE);
        }
        let before = s.stats().nodes;
        assert!(before >= 50);

        let mut roots = [keep];
        s.gc(&mut roots);
        let after = s.stats().nodes;
        assert_eq!(after, 2, "only the two live nodes should survive");
        assert!(s.stats().gc_freed >= (before - after) as u64);

        // The surviving diagram still has the same shape and amplitudes.
        let r = roots[0];
        let top = s.get(r.node);
        assert_eq!(top.var, 0);
        assert_eq!(top.hi(), Edge::ZERO);
        let child = s.get(top.lo_node);
        assert_eq!(child.var, 1);
        assert_eq!(child.lo(), Edge::ONE);
        assert_eq!(child.hi(), Edge::ZERO);
    }

    #[test]
    fn spilled_segments_come_back_byte_identical() {
        let dir = std::env::temp_dir().join(format!("vq-spill-test-{}", std::process::id()));
        // A zero budget forces every finished segment out as soon as the next one opens.
        let mut s = NodeStore::with_spill(0, &dir).expect("spill file");

        // Fill more than one segment so there is something evictable. Distinct `var`s make
        // every node distinct, so none are shared away.
        let n = SEG_SIZE + 4096;
        let mut ids = Vec::with_capacity(n);
        for v in 0..n as u32 {
            let e = s.make_node(v, Edge::ONE, Edge::ZERO);
            ids.push(e.node);
        }
        assert!(s.stats().segments >= 2, "the test needs at least two segments");
        assert!(s.stats().page_outs >= 1, "segment 0 should have been written out");
        assert!(!s.all_resident());

        // Sample across the spilled region: every node must read back exactly as written.
        for (k, &id) in ids.iter().enumerate().step_by(997) {
            let got = s.get(id);
            assert_eq!(got.var, k as u32, "node {id} changed across the spill round trip");
            assert_eq!(got.lo(), Edge::ONE);
            assert_eq!(got.hi(), Edge::ZERO);
        }
        assert!(s.stats().page_ins >= 1, "reading a spilled node must page it back in");
        assert!(s.stats().bytes_disk > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn node_is_twenty_bytes() {
        // The whole storage argument rests on this.
        assert_eq!(std::mem::size_of::<Node>(), 20);
    }
}
