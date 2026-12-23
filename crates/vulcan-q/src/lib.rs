//! # vulcan-q — exact decision-diagram quantum simulation, backed by SSD
//!
//! A third quantum backend for this repository, complementary to the two that already
//! exist rather than a replacement for either:
//!
//! | backend | representation | good at | limit |
//! |---|---|---|---|
//! | [`fb_cuda::quantum`] | dense statevector, Vulkan or CPU | anything, up to 30 qubits | `2ⁿ` amplitudes |
//! | [`fb_cuda::mps`] | matrix product state | 100,000+ qubits, shallow and local | `χ ≤ 2^m`, and routing |
//! | **`vulcan-q`** | weighted decision diagram | wide, structured, long-range circuits | distinct sub-functions |
//!
//! ## Why a third one
//!
//! The matrix-product-state engine is a one-dimensional chain, so a gate between distant
//! qubits must be routed with SWAPs. Measured on a reversible double-SHA-256 oracle (2,593
//! qubits, 601,076 gates, mean operand span 941): **184.6 routing SWAPs per gate**,
//! 109,780,879 in total, and a **337× slowdown** against the same circuit with no routing.
//! That is not a tuning problem — it is the geometry.
//!
//! A decision diagram has no geometry. Qubit order affects diagram *size*, but there is no
//! adjacency requirement and no routing at all: a gate spanning 2,500 levels costs the same
//! as one between neighbours. Three further properties matter for this class of circuit:
//!
//! * **Gates apply directly.** A Toffoli is a permutation of cofactors, not six CNOTs and
//!   seven T gates. An `m`-controlled phase — the Bitcoin difficulty check, which costs
//!   ~75 ancillas and ~150 Toffoli gates on hardware — is `O(m)` nodes and one traversal.
//! * **Idle qubits are free.** A level whose two branches agree is deleted outright, so a
//!   register qubit or a spent ancilla at `|0⟩` costs one node no matter how many branches
//!   are live. Dead-variable elimination is structural, not an optimisation pass.
//! * **Results are exact.** No truncation, no cutoff, no fidelity estimate to caveat.
//!
//! ## Exact amplitudes, and why they are not optional
//!
//! Hash-consing — merging identical sub-diagrams — is the entire source of compression, and
//! it is decided by an equality test on amplitudes. With `f64`, two mathematically equal
//! sub-diagrams reached by different routes differ in the last bits, fail to merge, and the
//! diagram grows exponentially while still producing approximately-right answers. The
//! failure is silent and would be very hard to attribute.
//!
//! So [`amp::Amp`] is an exact element of the cyclotomic ring `Z[ζ₈][1/√2]`, which is
//! closed under the whole Clifford+T gate set. Amplitudes are interned, so a diagram edge
//! costs four bytes and a node costs **20**.
//!
//! ## SSD backing
//!
//! Diagram nodes are **immutable and content-addressed**: once written, a node is never
//! modified. [`store::NodeStore::with_spill`] keeps a RAM budget of nodes resident and
//! pages 20 MiB segments out to an append-only file, read back on demand.
//!
//! This is the property that makes SSD backing worth doing here and *not* for a
//! statevector. A statevector rewrites its entire array on every gate, so an SSD-backed one
//! is write-bound, and on the development machine's 150 TBW soldered drive it would consume
//! the drive's whole rated endurance in about 71 hours. A decision diagram writes each
//! segment once. Measured on that machine (Apple AP0256Z, 23 GB free): 2.3 GB/s sequential
//! read — a 9 ms page-in — against 585 MB/s write, and reads dominate.
//!
//! The honest limit is stated in [`store`]: spilling drops the unique-table entries for the
//! spilled segment, because those entries are larger than the nodes they index. Cold nodes
//! can therefore be duplicated later, costing sharing but never correctness, and a Bloom
//! filter counts how often that can have happened
//! ([`store::StoreStats::possible_duplicates`]).
//!
//! ## What this does not do
//!
//! It does not beat the exponential. After a hash function mixes `m` free bits, its output
//! sub-functions really are all distinct and the diagram holds `Θ(2^m)` nodes — the same
//! statement as `χ ≤ 2^m` for an MPS. Simulating `2^m` superposed branches costs at least
//! `2^m` work, so a simulated Grover search can never be faster than the classical loop it
//! is simulating. What this backend changes is the constant and the reachable `m`, which is
//! the difference between verifying an oracle on 32 inputs and verifying it on 16 million.
//!
//! ## Example
//!
//! ```
//! use vulcan_q::DdState;
//!
//! // A 2,000-qubit register with 20 bits in superposition: the superposed levels cost
//! // nothing at all, and the rest cost one node each.
//! let mut s = DdState::new(2000);
//! for q in 0..20 { s.h(q); }
//! assert_eq!(s.refresh_peak(), 1980);
//!
//! // A gate spanning 1,900 levels is no more expensive than a local one.
//! s.ccx(0, 1, 1999);
//! assert!((s.norm_sqr() - 1.0).abs() < 1e-9);
//! ```

pub mod amp;
pub mod dd;
pub mod fx;
pub mod perm;
pub mod store;

pub use amp::{Amp, AmpId, AmpTable};
pub use dd::{DdState, DdStats};
pub use fx::{FxHashMap, FxHashSet};
pub use perm::{Op, Output, PermCircuit, PermOptions, PermReport};
pub use store::{Edge, Node, NodeId, NodeStore, StoreStats};

/// Read a byte budget from an environment variable, falling back to a default.
///
/// Accepts a bare byte count or a `K`/`M`/`G`/`T` suffix (binary, case-insensitive, with
/// an optional trailing `B`): `64M`, `2g`, `1TiB`, `8192`. A value that does not parse
/// falls back to `default` — silently, which is why the suffixes are supported rather
/// than left to fail: `VULCAN_Q_RAM_BUDGET=64M` previously parsed as nothing and ran with
/// the full default budget, which looks identical to the setting having been applied.
pub fn parse_bytes(v: &str) -> Option<usize> {
    let v = v.trim();
    let digits = v.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let suffix = v[digits.len()..].trim().to_ascii_lowercase();
    let n: usize = digits.trim().parse().ok()?;
    let scale: usize = match suffix.trim_end_matches('b') {
        "" => 1,
        "k" | "ki" => 1 << 10,
        "m" | "mi" => 1 << 20,
        "g" | "gi" => 1 << 30,
        "t" | "ti" => 1usize << 40,
        _ => return None,
    };
    n.checked_mul(scale)
}

/// Read a byte budget from an environment variable, falling back to a default.
/// See [`parse_bytes`] for the accepted forms.
pub fn env_bytes(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| parse_bytes(&v)).unwrap_or(default)
}

/// `MemAvailable` from `/proc/meminfo`, in bytes, if it can be read.
pub fn mem_available() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// A sensible default RAM budget for node storage: 60% of available memory, leaving room
/// for the unique table, the amplitude table and the memo caches, which stay resident.
pub fn default_ram_budget() -> usize {
    env_bytes("VULCAN_Q_RAM_BUDGET", mem_available().map(|m| m * 6 / 10).unwrap_or(1 << 30))
}

#[cfg(test)]
mod tests {
    use super::parse_bytes;

    #[test]
    fn byte_budgets_accept_the_usual_suffixes() {
        assert_eq!(parse_bytes("8192"), Some(8192));
        assert_eq!(parse_bytes(" 64M "), Some(64 << 20));
        assert_eq!(parse_bytes("64m"), Some(64 << 20));
        assert_eq!(parse_bytes("64MB"), Some(64 << 20));
        assert_eq!(parse_bytes("64MiB"), Some(64 << 20));
        assert_eq!(parse_bytes("2g"), Some(2 << 30));
        assert_eq!(parse_bytes("1K"), Some(1024));
        assert_eq!(parse_bytes("1T"), Some(1usize << 40));
        // Junk must be rejected rather than silently read as a number, because the caller
        // falls back to a large default and the mistake is otherwise invisible.
        assert_eq!(parse_bytes("lots"), None);
        assert_eq!(parse_bytes("64X"), None);
        assert_eq!(parse_bytes(""), None);
        assert_eq!(parse_bytes("-5"), None);
    }
}
