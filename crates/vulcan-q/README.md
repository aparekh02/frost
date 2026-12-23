# vulcan-q

Two simulation engines for **wide, structured, long-range** circuits — the class both of
this repository's other quantum backends handle badly.

* **`dd`** — an exact weighted decision diagram with SSD-backed nodes. General: it carries
  exact amplitudes and handles phases, interference and diffusion.
* **`perm`** — a tiled, multi-threaded bitsliced permutation engine. Specialised: it is
  only valid while the circuit is a pure permutation of basis states, and on that class it
  is **measured 54,700× faster** than the decision diagram at `m = 0`.

Both replay the same 2,593-qubit, 601,076-gate reversible double-SHA-256 Bitcoin header
oracle and are checked against the published genesis block hash.

```rust
use vulcan_q::DdState;

// 2,593 qubits, 20 of them in superposition.
let mut s = DdState::new(2593);
for q in 1153..1173 { s.h(q); }

// A gate spanning 2,500 levels costs the same as one between neighbours.
s.ccx(1153, 1154, 2560);
```

For the exact qubit map of the SHA-256 oracle, where its constant zeros are, and how a
leading-zero difficulty predicate maps onto qubits, see **[ORACLE-INTERFACE.md](ORACLE-INTERFACE.md)**.

## Which engine, and the measurement that decides it

| | `fb_cuda::quantum` | `fb_cuda::mps` | `vulcan_q::dd` | `vulcan_q::perm` |
|---|---|---|---|---|
| Representation | dense statevector (f32) | matrix product state | weighted decision diagram | transposed bit-matrix |
| Scales with | `2ⁿ` amplitudes | `n·χ²`, `χ ≤ 2^m` | distinct sub-functions | `2^m` branches, streamed |
| Ceiling | 30 qubits | 100,000+, shallow and local | wide, `Θ(2^m)` after mixing | register width irrelevant |
| Gate locality | irrelevant | **critical** — routed | irrelevant | irrelevant |
| Arithmetic | f32 | f64, truncated | **exact** | exact (it is classical) |
| Superposition | any | any | any | **Hadamard layer only** |
| Phases / interference | yes | yes | yes | **no** |

### The honest numbers on the SHA-256 oracle

All on the same machine (Apple M4 Mac mini, 4P+6E cores, 15.3 GiB), same circuit, same
gate file.

| engine | `m = 0` | `m = 2` | `m = 4` | `m = 24` |
|---|---|---|---|---|
| `fb_cuda::mps` | — | — | 833 s | — |
| `vulcan_q::dd` | **125.77 s** | 428.22 s | **1,670.15 s** | — |
| `vulcan_q::perm` | **0.0023 s** | 0.0023 s | 0.0023 s | **4.27 s** |

(DD `m = 0` was measured three times at 122.35, 123.28 and 125.77 s; the slowest is
quoted.)

Read that table before believing any claim about decision diagrams, including ones made
earlier in this repository's history. **At `m = 4` the decision diagram is almost exactly
2× slower than the MPS engine it was built to beat** (1,670 s against 833 s), and both are
hopeless next to the bitslice engine. The DD avoids MPS's 109,780,879 routing SWAPs, and
that was real — but it replaces them with an `O(depth)` root-to-level rebuild on every
gate, and on a 2,593-level diagram that is the larger cost. Avoiding one asymptotic
penalty is not the same as being fast.

The DD also degrades much faster in `m`: 125.77 s → 1,670.15 s is 13× for four extra
superposed bits, because the diagram really does acquire `Θ(2^m)` distinct sub-functions
once the hash has mixed them. The bitslice engine's cost over the same step is unchanged
(all three runs are a single 64-branch tile).

The decision diagram earns its place where the bitslice engine is simply *wrong*: anything
with a phase, an interference pattern, a diffusion operator, or a non-uniform
superposition. For a pure permutation under a Hadamard layer it is the wrong tool, and
this crate now says so in its own benchmark.

## The bitslice engine (`perm`)

### Why it is allowed

After `H^⊗m` a reversible oracle's state is `2^m` basis states at **identical** amplitude
`2^(−m/2)`, and every subsequent `X`, `CX` and `CCX` is a permutation of basis states.
Nothing interferes, so the entire quantum state is a *set of `2^m` bitstrings* plus one
global scalar. Storing that set transposed — one bit-row per qubit, `2^m` bits wide, so
branch `i` is bit `i` of every row — makes each gate a word operation:

```
    X(a)        row[a] = !row[a]
    CX(a,b)     row[b] ^= row[a]
    CCX(a,b,c)  row[c] ^= row[a] & row[b]
```

64 branches advance per instruction, and the cost per gate does not depend on the register
width at all.

This is only valid for the permutation fragment. Apply it to a circuit with a phase in it
and it will return a confident wrong answer, which is why `Output` and the API talk about
branches rather than amplitudes.

### Tiling: why `m` stops being a memory question

Branches never mix. So rather than streaming all `2^m` branches past each gate in turn —
RAM-bandwidth bound, `n·2^m` bits resident — the engine takes `B` branches, runs the
**entire** 601,076-gate circuit on them, reduces, discards, and moves on. At `B = 2^12` the
working set is 784 KiB, which is L2-resident, and tiles are embarrassingly parallel with
zero sharing: no locks and no atomics in the inner loop.

Measured, `m = 20`, 10 threads:

| tile | working set / thread | wall |
|---|---|---|
| 2^6 | 12.3 KiB | 1.85 s |
| 2^8 | 49.0 KiB | 0.74 s |
| 2^10 | 196.1 KiB | 0.39 s |
| **2^12** | **784.5 KiB** | **0.27 s** |
| 2^14 | 3.1 MiB | 0.30 s |
| 2^16 | 12.3 MiB | 0.36 s |

Thread scaling at `m = 20`, tile 2^12 — 4.2× on 4 performance + 6 efficiency cores:

| threads | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| wall | 1.12 s | 0.60 s | 0.47 s | 0.37 s | 0.31 s | **0.27 s** |

### Liveness: fewer rows than qubits

The circuit names 2,593 qubits but few are live at once — a schedule word is consumed
sixteen rounds later and then dead, an ancilla is reused. Because this is classical, a row
can be recycled as soon as no later gate reads it. Measured on the oracle: **1,569 rows for
2,593 qubits (60.5%)**. Rows pinned by the output and the search register are never
recycled.

What that buys is memory, not time. At `m = 22` with a deliberately oversized 2^18 tile,
liveness took the working set from **81.0 MiB to 49.0 MiB per thread** and the wall time
was 2.33 s with it against 2.29 s without — i.e. no measurable speed difference. It
matters because it decides how large a tile still fits in cache, and therefore how far the
tile-size curve above can be pushed, not because recycling is itself faster.

### Output modes: the "how much of each" knob

`m` is bounded by three different things depending on what you keep, and the answers differ
by orders of magnitude.

| mode | keeps | storage | what bounds `m` |
|---|---|---|---|
| `Count` | a leading-zero histogram, reduced per tile | `O(tile)` — nothing grows with `m` | **time only** |
| `Rows(qubits)` | chosen rows for every branch | `rows · 2^m / 8` B | storage, then time |

`Count` is the one that matters: it computes, for every threshold at once, how many
branches meet a given leading-zero target — the actual Bitcoin difficulty test — and
discards each tile afterwards. Nothing about `m` is a memory question in that mode. The
simulator will accept `m = 40`; it just will not finish.

`Rows` in digest mode costs 32 B/branch: 512 MiB at `m = 24`, 8 GiB at `m = 28`, 128 GiB
at `m = 32`. Past the RAM budget it is written to a file, tile-major and write-once —
sequential, the one access pattern the drive is good at.

Measured, `m = 24` digest mode, 512 MiB of output:

| | wall | result |
|---|---|---|
| in RAM | 4.27 s | genesis digest correct |
| spilled to SSD (`VULCAN_Q_RAM_BUDGET=64M`) | **4.30 s** | genesis digest correct, read back from the file |

Spilling costs **0.7%**, because the writes are sequential, 128 KiB per tile, and overlap
the next tile's compute. At `m = 14` the full injectivity check was run against the
spilled file as well: 16,384 distinct digests, identical to the RAM path.

### Measured scaling

Count mode, tile 2^12, 10 threads, `--max-zeros 44`:

| `m` | branches | wall | branch-gates/s | Toffoli/s | oracle evals/s |
|---|---|---|---|---|---|
| 16 | 65,536 | 0.02 s | 2.059e12 | 4.787e11 | 3.43e6 |
| 18 | 262,144 | 0.08 s | 2.096e12 | 4.874e11 | 3.49e6 |
| 20 | 1,048,576 | 0.27 s | 2.337e12 | 5.434e11 | 3.89e6 |
| 22 | 4,194,304 | 1.07 s | 2.356e12 | 5.478e11 | 3.92e6 |
| 24 | 16,777,216 | 4.27 s | 2.361e12 | 5.490e11 | 3.93e6 |
| 26 | 67,108,864 | 17.21 s | 2.344e12 | 5.451e11 | 3.90e6 |
| 28 | 268,435,456 | 70.49 s | 2.289e12 | 5.323e11 | 3.81e6 |
| 30 | 1,073,741,824 | 287.37 s | 2.246e12 | 5.223e11 | 3.74e6 |

Flat from `m = 20` up, which is what "cache-resident and embarrassingly parallel" is
supposed to look like. The headline rate is **5.5 × 10¹¹ Toffoli applications per second**.

For scale: the same machine's *native* Bitcoin double-SHA-256 rate, using the ARMv8 SHA-2
instructions, measured **15.22 MH/s** across 10 threads. This engine does **3.93 M/s**
while simulating the same hash as 601,076 individual reversible gates on 2,593 qubits.
Gate-level reversible simulation of this circuit costs about **3.9×** native, not the
several orders of magnitude one would normally assume.

### The end-to-end check that matters

At `m = 24` the engine searches 16,777,216 nonces around the genesis header and reports the
leading-zero histogram:

```
  k   branches with >= k leading zeros      fraction
  0   16777216                              1.000000e0
  1   8391703                               5.001845e-1
  2   4198516                               2.502511e-1
  ...
  20  14                                    8.344650e-7
  24  3                                     1.788139e-7
  ...
  43  1                                     5.960464e-8
  44  0 (and nothing beyond)
```

A clean 2⁻ᵏ halving curve, terminating at **exactly 43 leading zero bits with exactly one
branch**. The real Bitcoin genesis block hash is `000000000019d668…`, which is 43 leading
zero bits. The simulator found the one historical solution, at the right difficulty,
through a full gate-level reversible double-SHA-256 — with no knowledge of the answer
anywhere in the engine.

## Exact amplitudes, and why they are not optional

*(This section is about the decision diagram. The bitslice engine has no amplitudes.)*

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

### Hashing

The tables are keyed on node identities and amplitude ids the engine produced itself, never
on untrusted input, and one replay of the oracle took **655,300,853** unique-table lookups.
Rust's default SipHash-1-3 is chosen to resist hash-flooding, which buys nothing here and
costs a large share of total runtime. Switching to the `rustc`-derived FxHash (one multiply
and one rotate per word, `src/fx.rs`) is the single biggest change to decision-diagram
speed in this crate:

| | before | after |
|---|---|---|
| `m = 0` wall | 265.87 s | **125.77 s** (2.11×) |
| ops/s | 2,261 | 4,779 |
| arena peak | 4,196,638 | 4,196,638 |
| unique hits | 655,300,853 | 655,300,853 |
| collections | 42, freeing 176,085,075 | 42, freeing 176,085,075 |

Every structural counter is identical, so the diagram built is bit-for-bit the same one and
the entire difference is hashing cost.

### The one real limit of exactness

A Grover diffusion divides by `N`, so exact amplitudes gain `log₂N` bits of denominator per
iteration and the `i128` coefficients run out. Measured with `examples/vq_grover.rs`, one
process per `n` because the workspace builds release with `panic = "abort"` and the
overflow therefore cannot be caught in-process:

| `n` | `N` | `k* = 0.582781·√N` | iterations actually reachable | `t·n` | full run fits? |
|---|---|---|---|---|---|
| 4 | 16 | 2 | 62 | 248 | yes |
| 6 | 64 | 5 | 31 | 186 | yes |
| 7 | 128 | 7 | 24 | 168 | yes |
| 8 | 256 | 9 | 20 | 160 | yes |
| **9** | **512** | **13** | **17** | **153** | **yes — the last one** |
| 10 | 1,024 | 19 | 15 | 150 | no |
| 12 | 4,096 | 37 | 12 | 144 | no |
| 14 | 16,384 | 75 | 10 | 140 | no |
| 16 | 65,536 | 149 | 8 | 128 | no |
| 18 | 262,144 | 298 | 7 | 126 | no |
| 20 | 1,048,576 | 597 | 6 | 120 | no |

`t·n` converges on ~126, confirming the `t ≈ 127/n` law, with some extra headroom at small
`n`. The iteration budget *falls* as `n` grows while `k*` grows as `√N`, so the two cross
once and never come back: **`n = 9` is the largest search space whose full Grover run this
engine can simulate exactly.** Past it you can verify the oracle, and run a bounded prefix
of the loop, but not the whole loop.

(`k*` is the expected-cost optimum from `tan u = 2u`, not the textbook `π/4·√N`, which
overshoots expected cost by 34.8%.)

## SSD backing

Diagram nodes are **immutable and content-addressed**: written once, never modified.
`NodeStore::with_spill` keeps a RAM budget resident and pages 20 MiB segments to an
append-only file.

That immutability is why SSD backing is worth doing here and *not* for a statevector. A
statevector rewrites its whole array every gate, so an SSD-backed one is write-bound — on
the development machine's 150 TBW soldered drive it would burn the entire rated endurance
in about **71 hours**. A decision diagram writes each segment once, and the bitslice
engine's spilled output is written exactly once and never re-read during the run.

Measured on that machine (Apple AP0256Z, 23 GB free on the Linux side, incompressible data,
`chattr +C`, O_DIRECT):

| | measured |
|---|---|
| Sequential read | 2.3 GB/s → ~9 ms per page-in |
| Sequential write | 585 MB/s → ~34 ms per spill |
| Random 4 KiB read | 12,796 IOPS |

**The honest cost for the DD.** A unique-table entry is 32–40 bytes — larger than the
20-byte node it indexes — so spilling nodes while keeping their entries would save nothing.
On spill those entries are dropped. A node identical to a spilled one created later becomes
a duplicate: the diagram stays correct but loses some sharing. A Bloom filter over spilled
keys counts how often that can have happened (`StoreStats::possible_duplicates`), so the
loss is measured rather than assumed.

## Variable order

Diagram size depends sharply on the order qubits are tested in. `DdState::with_order` takes
a permutation from qubit to level. The rule that works for a circuit like SHA-256: put the
free (superposed) qubits at the top, then follow the order in which values become
determined, so each intermediate sits near its inputs and dies quickly. There is no dynamic
reordering (sifting); the order is fixed at construction.

## What this does not do

It does not beat the exponential, and no amount of engineering in here will.

**Simulating `2^m` superposed branches costs at least `2^m` work, and classically grinding
`2^m` nonces costs `2^m` work.** A simulated Grover search can never beat the loop it is
simulating; Grover's advantage is in the *number of oracle calls*, and both engines here
make classical calls. The bitslice engine buys a very large constant factor — more than 1.1 million×
over the decision diagram at the largest `m` where both were run, and within 4× of native
hardware SHA — and nothing else. At
3.93 × 10⁶ oracle evaluations per second, exhausting a 32-bit nonce takes 18 minutes and a
64-bit space takes 149,000 years.

That constant is still worth having. It is the difference between verifying an oracle on 32
inputs and verifying it on 268 million, which is what turned a plausible-looking circuit
into one demonstrably producing the genesis block hash at the correct difficulty.

## Verification

Both engines replay the dumped reversible double-SHA-256 circuit and check the simulated
digest against the **published Bitcoin genesis block hash** — an end-to-end test over
601,076 gates and 2,593 qubits that assumes nothing about this crate. With `m` nonce bits
superposed they additionally require exactly `2^m` branches with all digests distinct (the
oracle is injective on the search bits, which is what Grover needs), and the decision
diagram's branches must equal, **as a set**, the classical images of the `2^m` inputs
computed independently by `perm::classical`. At `m = 2` that is a full cross-engine
equivalence check: 4 branches, 4 distinct digests, matching the classical reference
exactly, with the genesis digest among them.

The set comparison is deliberate. The nonce register is **not preserved** by the circuit —
it is reused as working space, so a branch's final nonce bits are neither its input nonce
nor unique to it (at `m = 2`, branches 0 and 1 both end with nonce bits `11`). There is
therefore no usable key, and two earlier versions of this check were wrong because they
assumed one: "the branch whose search qubits end at zero" picks an arbitrary branch and is
vacuously true at `m = 0`, and keying a map on the final nonce value silently drops
colliding branches. `vq_perm --show N` prints the per-branch table that makes this
visible.

```sh
# generate the circuit
cargo run -p fb-cuda --release --example sha256_circuit -- --dump /tmp/oracle.gates

# bitslice engine: verify, then search
cargo run -p vulcan-q --release --example vq_perm -- /tmp/oracle.gates 14 --mode digest --verify
cargo run -p vulcan-q --release --example vq_perm -- /tmp/oracle.gates 24 --mode count

# what fits, and how long it would take, on this machine
cargo run -p vulcan-q --release --example vq_plan -- /tmp/oracle.gates --rate 3.93e6

# decision diagram: exact, general, and far slower on this circuit
cargo run -p vulcan-q --release --example vq_oracle -- /tmp/oracle.gates 0
```

**Decision diagram, measured** (`m = 0`):

| | |
|---|---|
| Result | **PASS** — digest = `6fe28c0a…` = the genesis block hash |
| Gates | 601,076 on 2,593 qubits (6,292 one-qubit, 594,784 permutations) |
| Wall | **125.77 s**, 4,779 ops/s |
| **Routing SWAPs** | **0** (MPS needed 109,780,879 for the same circuit) |
| Final diagram | 2,593 nodes — exactly one per qubit, as a product state must be |
| Arena peak | 4,196,638 nodes; 42 collections freed 176,085,075 |
| Unique-table hits | 655,300,853 |
| Node RAM | 6.2 MiB |
| Normalisation fallbacks | 0 — exact ring division never failed on this circuit |
| `norm²` | 1.000000000000 |

**Bitslice engine, measured** (`m = 0`, same gate file):

| | |
|---|---|
| Result | **PASS** — same digest |
| Wall | 0.0023 s, from the measured 2.644e8 branch-gates/s — **54,700× the DD's 125.77 s** |
| Rows | 1,569 live of 2,593 qubits |
| Tile | 2^12 branches, 784.5 KiB per thread |

## Environment

| variable | meaning |
|---|---|
| `VULCAN_Q_RAM_BUDGET` | bytes kept resident before spilling; default 60% of `MemAvailable`. Accepts `K`/`M`/`G`/`T` suffixes (binary, optional trailing `B`): `64M`, `2g`, `1TiB`. An unparseable value falls back to the default, which is indistinguishable from the setting having worked — hence the suffixes are parsed rather than left to fail. |

## Tests

```sh
cargo test -p vulcan-q --release
```

Covers the ring (canonicity, exact division including the `1 + ω` case, overflow reported
rather than wrapped), the store (hash-consing, variable skipping, scalar-multiple sharing,
copying GC, spill round trip), the DD engine (random Clifford+T circuits against a dense
reference, controls at arbitrary distance and on either side of their target, GHZ, Grover,
exact inner products, order-independence of results, SSD-backed store producing identical
output to a RAM one), and the bitslice engine (every branch against a classical reference
evaluation, liveness not changing any answer, tile size and thread count not changing any
answer, recycled rows not leaking their previous occupant, the search register holding the
branch index across word boundaries and tile offsets, and the leading-zero histogram
against brute force).
