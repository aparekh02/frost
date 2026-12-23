//! Run a dumped reversible circuit through the decision-diagram engine.
//!
//! The circuit this is built for is the reversible double-SHA-256 Bitcoin block-header
//! oracle emitted by `cargo run -p fb-cuda --release --example sha256_circuit -- --dump
//! <path>`: **2,593 qubits, 601,076 gates** (6,292 X, 455,008 CX, 139,776 CCX), with a mean
//! multi-qubit operand span of 941 qubits.
//!
//! That span is the point. The matrix-product-state engine in `fb_cuda::mps` is a
//! one-dimensional chain and had to route every one of those gates with SWAPs — a measured
//! 109,780,879 of them, 184.6 per gate, a 337× penalty. A decision diagram has no
//! geometry, so the same circuit runs with no routing at all.
//!
//! # Verification
//!
//! The dumped circuit hashes the **Bitcoin genesis block header**, whose double-SHA-256 is
//! published and known. With no qubits superposed, the simulated digest register must hold
//! exactly that value — an end-to-end check of the engine over 601,076 gates and 2,593
//! qubits that assumes nothing about this crate.
//!
//! With `m` nonce qubits superposed the state must be a uniform superposition of exactly
//! `2^m` basis states, the all-zero branch must still be the genesis digest, and the `2^m`
//! digests must be distinct — the oracle is injective on the search bits, which is the
//! property Grover needs.
//!
//! # Usage
//!
//! ```text
//! vq_oracle <gates-file> [m] [--order natural|search-first] [--spill <dir>] [--max-ops N]
//! ```

use std::collections::HashSet;
use std::time::Instant;
use vulcan_q::{DdState, NodeStore};

/// Published double-SHA-256 of the Bitcoin genesis block header, little-endian as the
/// circuit's digest register holds it.
const GENESIS_DIGEST: &str = "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000";

/// First qubit of the 32-bit nonce field in the dumped layout.
const NONCE_Q0: usize = 1057 + 3 * 32;

enum Op {
    X(u32),
    Cx(u32, u32),
    Ccx(u32, u32, u32),
}

struct Circuit {
    qubits: usize,
    digest: Vec<u32>,
    ops: Vec<Op>,
}

fn parse(path: &str) -> Circuit {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {path}: {e}\n\
             generate it with: cargo run -p fb-cuda --release --example sha256_circuit -- --dump {path}"));
    let mut qubits = 0usize;
    let mut digest = Vec::new();
    let mut ops = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("#") => match it.next() {
                Some("qubits") => qubits = it.next().unwrap().parse().unwrap(),
                Some("digest") => digest = it.map(|w| w.parse().unwrap()).collect(),
                _ => {}
            },
            Some("X") => ops.push(Op::X(it.next().unwrap().parse().unwrap())),
            Some("CX") => {
                let a = it.next().unwrap().parse().unwrap();
                let b = it.next().unwrap().parse().unwrap();
                ops.push(Op::Cx(a, b));
            }
            Some("CCX") => {
                let a = it.next().unwrap().parse().unwrap();
                let b = it.next().unwrap().parse().unwrap();
                let c = it.next().unwrap().parse().unwrap();
                ops.push(Op::Ccx(a, b, c));
            }
            _ => {}
        }
    }
    assert!(qubits > 0, "the dump has no '# qubits' header");
    Circuit { qubits, digest, ops }
}

/// Read the 8 big-endian digest words out of one basis state and hex-encode them the way
/// `sha256sum` prints a Bitcoin block hash.
fn digest_hex(bits: &[bool], words: &[u32]) -> String {
    let mut s = String::new();
    for &base in words {
        let mut w: u32 = 0;
        for j in 0..32 {
            if bits[base as usize + j] {
                w |= 1 << j;
            }
        }
        for b in w.to_be_bytes() {
            s.push_str(&format!("{b:02x}"));
        }
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: vq_oracle <gates-file> [m] [--order natural|search-first] [--spill <dir>] [--max-ops N]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let m: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut order_mode = "search-first".to_string();
    let mut spill_dir: Option<String> = None;
    let mut max_ops = usize::MAX;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--order" => {
                order_mode = args[i + 1].clone();
                i += 2;
            }
            "--spill" => {
                spill_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-ops" => {
                max_ops = args[i + 1].parse().unwrap();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }

    let t0 = Instant::now();
    let circ = parse(&path);
    let n = circ.qubits;
    println!("circuit     {} qubits, {} ops, parsed in {:?}", n, circ.ops.len(), t0.elapsed());

    let search: Vec<usize> = (0..m).map(|j| NONCE_Q0 + j).collect();

    // Variable order. "search-first" lifts the superposed qubits to the top of the
    // diagram, which is the rule of thumb for a circuit whose whole branching structure is
    // driven by a handful of free bits; everything below them is a determined function.
    let level_of: Vec<u32> = match order_mode.as_str() {
        "natural" => (0..n as u32).collect(),
        "search-first" => {
            let is_search: Vec<bool> = {
                let set: HashSet<usize> = search.iter().copied().collect();
                (0..n).map(|q| set.contains(&q)).collect()
            };
            let mut level = vec![0u32; n];
            let mut next = 0u32;
            for q in 0..n {
                if is_search[q] {
                    level[q] = next;
                    next += 1;
                }
            }
            for q in 0..n {
                if !is_search[q] {
                    level[q] = next;
                    next += 1;
                }
            }
            level
        }
        other => panic!("unknown order {other}"),
    };

    let store = match &spill_dir {
        Some(d) => {
            let budget = vulcan_q::default_ram_budget();
            println!("storage     SSD-backed, RAM budget {:.2} GiB, spill dir {d}",
                     budget as f64 / (1 << 30) as f64);
            NodeStore::with_spill(budget, d).expect("spill store")
        }
        None => {
            println!("storage     RAM only");
            NodeStore::new()
        }
    };

    let mut s = DdState::with_store(n, store, level_of);
    for &q in &search {
        s.h(q);
    }
    println!("order       {order_mode};  m = {m} superposed nonce bits (qubits {NONCE_Q0}..{})",
             NONCE_Q0 + m);
    println!("after H     {} nodes", s.refresh_peak());

    let t = Instant::now();
    let total = circ.ops.len().min(max_ops);
    let mut report = total / 20;
    if report == 0 {
        report = 1;
    }
    for (k, op) in circ.ops.iter().take(total).enumerate() {
        match *op {
            Op::X(a) => s.x(a as usize),
            Op::Cx(a, b) => s.cx(a as usize, b as usize),
            Op::Ccx(a, b, c) => s.ccx(a as usize, b as usize, c as usize),
        }
        if k > 0 && k % report == 0 {
            let st = s.store_stats();
            println!(
                "  {:>7}/{} {:5.1}%  {:7.1}s  arena {:>10} nodes  {:>6.1} MiB  {:.0} ops/s",
                k,
                total,
                100.0 * k as f64 / total as f64,
                t.elapsed().as_secs_f64(),
                st.nodes,
                st.bytes_ram as f64 / (1 << 20) as f64,
                k as f64 / t.elapsed().as_secs_f64()
            );
        }
    }
    let evolve = t.elapsed();

    let nodes = s.refresh_peak();
    let st = s.store_stats();
    let ds = s.stats();
    println!("\n-- measured --");
    println!("evolve         {:.2} s  ({:.0} ops/s)", evolve.as_secs_f64(), total as f64 / evolve.as_secs_f64());
    println!("routing SWAPs  0  (a decision diagram has no qubit adjacency)");
    println!("final diagram  {nodes} nodes");
    println!("arena peak     {} nodes", st.nodes_peak);
    println!("unique hits    {}", st.hits);
    println!("collections    {} (freed {} nodes)", st.gc_runs, st.gc_freed);
    println!("node RAM       {:.1} MiB", st.bytes_ram as f64 / (1 << 20) as f64);
    println!("page in/out    {} / {}  ({:.1} MiB written)", st.page_ins, st.page_outs,
             st.bytes_disk as f64 / (1 << 20) as f64);
    println!("spill dups     {} (upper bound on sharing lost to spilling)", st.possible_duplicates);
    println!("norm fallbacks {} (edge weights that would leave the ring)", st.norm_fallbacks);
    println!("gates applied  {} ({} 1q, {} perm, {} phase)", ds.gates, ds.one_qubit, ds.permutations, ds.phases);

    if total < circ.ops.len() {
        println!("\n(stopped early at --max-ops, skipping verification)");
        return;
    }

    // ---- verification -------------------------------------------------------------
    println!("\n-- verification --");
    let norm = s.norm_sqr();
    println!("norm^2         {norm:.12} (exact arithmetic; must be 1)");
    assert!((norm - 1.0).abs() < 1e-9, "the state is not normalised");

    let limit = (1usize << m) + 1;
    match s.basis_states(limit) {
        None => println!("branches       more than {limit}: not enumerated"),
        Some(states) => {
            println!("branches       {} (expected {})", states.len(), 1usize << m);
            assert_eq!(states.len(), 1usize << m, "a permutation oracle must preserve the branch count");

            // Every branch is checked against an independent classical evaluation of the
            // same circuit, as an unordered *set* of digests.
            //
            // Two earlier versions of this check were wrong, both for the same underlying
            // reason: the nonce register is not preserved by the circuit. It is reused as
            // working space, so a branch's final nonce bits are neither its input nonce
            // nor unique to it — at m = 2, branches 0 and 1 both end with nonce bits `11`.
            // So there is no usable key. Checking "the branch whose search qubits end at
            // zero" picks an arbitrary branch, and keying a map on the final nonce value
            // silently drops colliding branches. Comparing sets needs no key and is the
            // strongest statement available: the diagram's branches are exactly the
            // classical images of the 2^m inputs.
            let pc = vulcan_q::perm::PermCircuit {
                n,
                ops: circ
                    .ops
                    .iter()
                    .map(|o| match *o {
                        Op::X(a) => vulcan_q::perm::Op::X(a),
                        Op::Cx(a, b) => vulcan_q::perm::Op::Cx(a, b),
                        Op::Ccx(a, b, c) => vulcan_q::perm::Op::Ccx(a, b, c),
                    })
                    .collect(),
            };
            let mut reference: HashSet<String> = HashSet::new();
            for i in 0..(1u64 << m) {
                let mut init = vulcan_q::FxHashMap::default();
                for (j, &q) in search.iter().enumerate() {
                    init.insert(q as u32, (i >> j) & 1 == 1);
                }
                let reg = vulcan_q::perm::classical(&pc, &init);
                reference.insert(digest_hex(&reg, &circ.digest));
            }

            let digests: HashSet<String> =
                states.iter().map(|(bits, _)| digest_hex(bits, &circ.digest)).collect();
            println!("distinct       {} digests", digests.len());
            assert_eq!(digests.len(), states.len(), "the oracle must be injective on the search bits");
            assert_eq!(
                reference.len(),
                digests.len(),
                "the classical reference is not injective on the search bits"
            );
            assert_eq!(
                digests, reference,
                "the diagram's branches are not the classical images of the 2^m inputs"
            );
            println!("cross-check    all {} branches match an independent classical evaluation",
                     states.len());

            assert!(
                digests.contains(GENESIS_DIGEST),
                "the genesis digest is not among the {} simulated branches",
                digests.len()
            );
            println!("genesis digest {GENESIS_DIGEST} — found among the branches");
            println!("\nPASS: {} gates on {} qubits, {} branches, digest matches the Bitcoin genesis block.",
                     total, n, states.len());
        }
    }
}
