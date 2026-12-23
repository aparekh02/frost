# vulcan-q

Exact decision-diagram quantum simulation with SSD-backed node storage, for **wide,
structured, long-range** circuits — the class both of this repository's other quantum
engines handle badly.

```rust
use vulcan_q::DdState;

// 2,593 qubits, 20 of them in superposition.
let mut s = DdState::new(2593);
for q in 1153..1173 { s.h(q); }

// A gate spanning 2,500 levels costs the same as one between neighbours.
s.ccx(1153, 1154, 2560);
```

## Why a third quantum backend

| | `fb_cuda::quantum` | `fb_cuda::mps` | **`vulcan-q`** |
|---|---|---|---|
| Representation | dense statevector (f32) | matrix product state | weighted decision diagram |
| Runs on | Vulkan/Metal GPU or CPU | CPU, all cores | CPU |
| Scales with | `2ⁿ` amplitudes | `n·χ²`, `χ ≤ 2^m` | distinct sub-functions |
| Ceiling | 30 qubits | 100,000+ qubits, shallow and local | wide, but `Θ(2^m)` after mixing |
| Gate locality | irrelevant | **critical** — a chain, so distant gates are routed | irrelevant |
| Arithmetic | f32 | f64, truncated | **exact** |

The MPS engine is a one-dimensional chain. On the reversible double-SHA-256 Bitcoin
header oracle — 2,593 qubits, 601,076 gates, mean multi-qubit operand span **941** — it
paid a measured **184.6 routing SWAPs per gate**, 109,780,879 in total, and ran **337×**
slower than the same circuit with no routing. That is geometry, not tuning.

A decision diagram has no geometry at all. Variable order affects diagram *size*, but
there is no adjacency requirement and no routing.

Three further properties matter for this circuit class:

* **Gates apply directly.** A Toffoli is a permutation of cofactors, not 6 CNOTs and 7 T
  gates. An `m`-controlled phase — the Bitcoin difficulty check, ~75 ancillas and ~150
  Toffoli gates on hardware — is `O(m)` nodes and one traversal.
* **Idle qubits are free.** A level whose branches agree is deleted outright, so a
  register qubit or spent ancilla at `|0⟩` costs one node however many branches are live.
  Dead-variable elimination is structural, not a pass.
* **No truncation.** No cutoff, no discarded weight, no fidelity estimate to caveat.

## Exact amplitudes, and why they are not optional

Hash-consing — merging identical sub-diagrams — is the whole source of compression, and it
is decided by an equality test on amplitudes. With `f64`, two mathematically identical
sub-diagrams reached by different routes differ in the last bits, fail to merge, and the
diagram grows exponentially while still producing approximately-right answers. The failure
is silent and extremely hard to attribute.

So amplitudes are exact elements of the cyclotomic ring

```
    Z[ζ₈][1/√2] = { (a + b·ω + c·ω² + d·ω³) / (√2)^k },   ω = e^{iπ/4}
```

which is closed under the entire Clifford+T gate set. `{1, ω, ω², ω³}` is a `Z`-basis, so
with `k` minimal the four coefficients are unique — exactly the canonical form hash-consing
needs. Amplitudes are interned, so an edge costs 4 bytes and a **node costs 20**.

Division in a ring is not always possible, so edge-weight normalisation goes through the
**field norm** of `Q(ζ₈)` and declines rather than rounding when the quotient would leave
the ring. (`y·conj(y)` is not enough: for `y = 1 + ω` it is `2 + √2`, real but irrational.)
Declined normalisations are counted in `StoreStats::norm_fallbacks`.

### The one real limit of exactness

A Grover diffusion divides by `N`, so exact amplitudes gain `log₂N` bits of denominator per
iteration. On `N = 2ⁿ` the `i128` coefficients run out at roughly `t ≈ 127/n` iterations —
about 12 for `n = 10`. Past that the checked operations fail loudly instead of wrapping.
**Simulating a full-depth Grover run is not what this is for; verifying the oracle inside
one is.**

## SSD backing

Diagram nodes are **immutable and content-addressed**: written once, never modified.
`NodeStore::with_spill` keeps a RAM budget resident and pages 20 MiB segments to an
append-only file.

That immutability is why SSD backing is worth doing here and *not* for a statevector. A
statevector rewrites its whole array every gate, so an SSD-backed one is write-bound — on
the development machine's 150 TBW soldered drive it would burn the entire rated endurance
in about **71 hours**. A decision diagram writes each segment once.

Measured on that machine (Apple AP0256Z, 23 GB free on the Linux side):

| | measured |
|---|---|
| Sequential read, O_DIRECT | 2.3 GB/s → ~9 ms per page-in |
| Sequential write, O_DIRECT | 585 MB/s → ~34 ms per spill |
| Random 4 KiB read | 12,796 IOPS |

**The honest cost.** A unique-table entry is 32–40 bytes — larger than the 20-byte node it
indexes — so spilling nodes while keeping their entries would save nothing. On spill those
entries are dropped. A node identical to a spilled one created later becomes a duplicate:
the diagram stays correct but loses some sharing. A Bloom filter over spilled keys counts
how often that can have happened (`StoreStats::possible_duplicates`), so the loss is
measured rather than assumed.

## Variable order

Diagram size depends sharply on the order qubits are tested in. `DdState::with_order` takes
a permutation from qubit to level. The rule that works for a circuit like SHA-256: put the
free (superposed) qubits at the top, then follow the order in which values become
determined, so each intermediate sits near its inputs and dies quickly. There is no dynamic
reordering (sifting); the order is fixed at construction.

## What this does not do

It does not beat the exponential. After a hash function mixes `m` free bits its output
sub-functions really are all distinct, and the diagram holds `Θ(2^m)` nodes — the same
theorem as `χ ≤ 2^m` for an MPS, wearing different clothes.

More bluntly: **simulating `2^m` superposed branches costs at least `2^m` work, and
classically grinding `2^m` nonces costs `2^m` work.** A simulated Grover search can never
beat the loop it is simulating. What this backend changes is the constant and the reachable
`m` — the difference between verifying an oracle on 32 inputs and verifying it on millions.

## Verification

`examples/vq_oracle.rs` replays the dumped reversible double-SHA-256 circuit and checks the
simulated digest register against the **published Bitcoin genesis block hash** — an
end-to-end test over 601,076 gates and 2,593 qubits that assumes nothing about this crate.
With `m` nonce bits superposed it additionally requires exactly `2^m` branches, all digests
distinct (the oracle is injective on the search bits, which is what Grover needs), and the
all-zero branch still equal to the genesis digest.

```sh
# generate the circuit
cargo run -p fb-cuda --release --example sha256_circuit -- --dump /tmp/oracle.gates

# replay it exactly
cargo run -p vulcan-q --release --example vq_oracle -- /tmp/oracle.gates 8
cargo run -p vulcan-q --release --example vq_oracle -- /tmp/oracle.gates 12 --spill /var/tmp/vq
```

**Measured** (M4 Mac mini, 10 cores, 15.3 GiB, `m = 0`):

| | |
|---|---|
| Result | **PASS** — digest = `6fe28c0a…` = the genesis block hash |
| Gates | 601,076 on 2,593 qubits (6,292 one-qubit, 594,784 permutations) |
| Wall | 265.87 s, 2,261 ops/s |
| **Routing SWAPs** | **0** (MPS needed 109,780,879 for the same circuit) |
| Final diagram | 2,593 nodes — exactly one per qubit, as a product state must be |
| Arena peak | 4,196,638 nodes; 42 collections freed 176,085,075 |
| Unique-table hits | 655,300,853 |
| Node RAM | 6.2 MiB |
| Normalisation fallbacks | 0 — exact ring division never failed on this circuit |
| `norm²` | 1.000000000000 |

The per-gate cost is the honest trade against MPS: a decision diagram pays no routing but
must rebuild the path from the root to the gate's level, which is `O(depth)` on a
2,593-level diagram. MPS pays no rebuild but routed 184.6 SWAPs per gate.

## Environment

| variable | meaning |
|---|---|
| `VULCAN_Q_RAM_BUDGET` | bytes of node storage kept resident before spilling; default 60% of `MemAvailable` |

## Tests

```sh
cargo test -p vulcan-q --release
```

Covers the ring (canonicity, exact division including the `1 + ω` case, overflow reported
rather than wrapped), the store (hash-consing, variable skipping, scalar-multiple sharing,
copying GC, spill round trip), and the engine (random Clifford+T circuits against a dense
reference, controls at arbitrary distance and on either side of their target, GHZ, Grover,
exact inner products, order-independence of results, and an SSD-backed store producing
identical output to a RAM one).
