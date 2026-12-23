//! Measure the decision diagram's capacity for *phase-bearing* circuits.
//!
//! The bitslice engine cannot run these at all: a diffusion operator interferes, and
//! interference is exactly what a set of bitstrings cannot represent. So this is the
//! engine any algorithm with a real Grover loop, a phase oracle, or a non-unitary operator
//! built from them has to use, and this measures where it stops.
//!
//! Two different limits bind in different places:
//!
//! * **Diagram size** — after the oracle marks a state the diagram holds `Θ(2^m)` distinct
//!   sub-functions, so nodes and time grow with the search space.
//! * **Exact-arithmetic headroom** — each diffusion divides by `N = 2ⁿ`, so the `i128`
//!   coefficients gain `n` bits of denominator per iteration and run out at roughly
//!   `t ≈ 127/n`. This is a hard wall. It fails loudly rather than wrapping — but the
//!   workspace builds release with `panic = "abort"`, so the failure cannot be caught
//!   in-process. One `n` per process is therefore the only honest way to find the wall:
//!   each completed iteration is printed and flushed, and the caller reads the last line
//!   the process managed to emit.
//!
//! ```text
//! vq_grover <n> [max_iterations]
//! ```

use std::io::Write;
use vulcan_q::DdState;

/// Grover's expected-cost optimum from `tan u = 2u`, not the textbook `π/4·√N`, which
/// overshoots the expected-cost optimum by 34.8%.
pub fn optimal_iterations(n: u32) -> u32 {
    let nn = (2f64).powi(n as i32);
    (0.582781 * nn.sqrt()).round().max(1.0) as u32
}

fn main() {
    let n: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("usage: vq_grover <n> [max_iterations]");
    let kstar = optimal_iterations(n);
    let cap: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(kstar);

    let mut s = DdState::new(n as usize);
    for q in 0..n as usize {
        s.h(q);
    }
    let controls: Vec<usize> = (0..n as usize).collect();
    let t0 = std::time::Instant::now();

    for k in 1..=cap {
        // Phase oracle: flip the sign of the all-ones basis state.
        s.mcz(&controls);
        // Diffusion: H^n, phase flip about |0…0>, H^n.
        for q in 0..n as usize {
            s.h(q);
            s.x(q);
        }
        s.mcz(&controls);
        for q in 0..n as usize {
            s.x(q);
            s.h(q);
        }
        println!(
            "n={n} N={} kstar={kstar} iter={k} nodes={} wall={:.3}",
            1u64 << n,
            s.store_stats().nodes,
            t0.elapsed().as_secs_f64()
        );
        std::io::stdout().flush().ok();
    }
}
