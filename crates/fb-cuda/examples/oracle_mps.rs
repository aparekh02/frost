//! Replay a verified reversible double-SHA-256 oracle gate stream through the MPS engine
//! with s header bits in superposition (so chi -> 2^s), and time it.
//!
//!   oracle_mps <gates-file> <s> [max_ops]
//!
//! Qubits are routed lazily: a gate's operands are walked to adjacent positions with
//! nearest-neighbour SWAPs and LEFT there, so the ordering adapts to the circuit instead
//! of paying 2x distance per gate for a fixed ordering.
use fb_cuda::mps::{MpsOptions, MpsState};
use std::io::{BufRead, BufWriter, Write};
use std::time::Instant;

/// Nonce word of the Bitcoin header = block-1 message window, word 3.
const NONCE_Q0: usize = 1057 + 3 * 32;

struct Router {
    q: MpsState,
    pos: Vec<usize>,
    occ: Vec<usize>,
    swaps: u64,
}

impl Router {
    fn new(q: MpsState, n: usize) -> Router {
        Router { q, pos: (0..n).collect(), occ: (0..n).collect(), swaps: 0 }
    }
    /// Physically move logical qubit `l` one step toward `to`, repeatedly.
    fn walk(&mut self, l: usize, to: usize) -> anyhow::Result<()> {
        while self.pos[l] != to {
            let p = self.pos[l];
            let nxt = if self.pos[l] < to { p + 1 } else { p - 1 };
            let other = self.occ[nxt];
            self.q.swap(p, nxt)?;
            self.swaps += 1;
            self.pos[l] = nxt;
            self.pos[other] = p;
            self.occ[nxt] = l;
            self.occ[p] = other;
        }
        Ok(())
    }
    /// Bring `b` (and optionally `c`) adjacent to `a`; returns their physical positions.
    fn gather(&mut self, a: usize, b: usize, c: Option<usize>) -> anyhow::Result<(usize, usize, usize)> {
        let pa = self.pos[a];
        let want_b = if self.pos[b] > pa { pa + 1 } else { pa.saturating_sub(1) };
        self.walk(b, want_b)?;
        let (pa, pb) = (self.pos[a], self.pos[b]);
        let pc = match c {
            None => usize::MAX,
            Some(c) => {
                let far = pa.max(pb);
                let near = pa.min(pb);
                let want_c = if self.pos[c] > far { far + 1 } else { near.saturating_sub(1) };
                self.walk(c, want_c)?;
                self.pos[c]
            }
        };
        Ok((self.pos[a], pb, pc))
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or_else(|| "oracle.gates".into());
    let s: u32 = args.get(2).map(|a| a.parse().unwrap()).unwrap_or(3);
    let max_ops: usize = args.get(3).map(|a| a.parse().unwrap()).unwrap_or(usize::MAX);

    let f = std::fs::File::open(&path)?;
    let mut n = 0usize;
    let mut ops: Vec<(u8, u32, u32, u32)> = Vec::new();
    for line in std::io::BufReader::new(f).lines() {
        let line = line?;
        if let Some(r) = line.strip_prefix("# qubits ") { n = r.trim().parse()?; continue; }
        if line.starts_with('#') { continue; }
        let p: Vec<&str> = line.split_whitespace().collect();
        match p[0] {
            "X" => ops.push((0, p[1].parse()?, 0, 0)),
            "CX" => ops.push((1, p[1].parse()?, p[2].parse()?, 0)),
            "CCX" => ops.push((2, p[1].parse()?, p[2].parse()?, p[3].parse()?)),
            _ => {}
        }
    }
    let total = ops.len();
    println!("{} qubits, {} ops from {}", n, total, path);
    println!("superposing {s} nonce bits (qubits {}..{}) -> chi <= 2^{s} = {}", NONCE_Q0, NONCE_Q0 + s as usize, 1u64 << s);

    let budget: u64 = 7 << 30;
    let opt = MpsOptions { max_bond: 1usize << s, cutoff: 1e-14, memory_budget: budget, ..Default::default() };
    let mut r = Router::new(MpsState::with_options(n, opt)?, n);
    for i in 0..s as usize { r.q.h(NONCE_Q0 + i)?; }

    let t0 = Instant::now();
    let mut done = 0usize;
    let report = (total / 200).max(2000);
    let mut log = BufWriter::new(std::fs::File::create(format!("{path}.progress.s{s}"))?);
    for (i, &(k, a, b, c)) in ops.iter().enumerate() {
        if i >= max_ops { break; }
        let (a, b, c) = (a as usize, b as usize, c as usize);
        match k {
            0 => { let p = r.pos[a]; r.q.x(p)?; }
            1 => { let (pa, pb, _) = r.gather(a, b, None)?; r.q.cx(pa, pb)?; }
            _ => {
                let (pa, pb, pc) = r.gather(a, b, Some(c))?;
                // CCX(pa, pb, pc) = 6 CX + 7 single-qubit, all on gathered neighbours.
                r.q.h(pc)?;
                r.q.cx(pb, pc)?; r.q.tdg(pc)?; r.q.cx(pa, pc)?; r.q.t(pc)?;
                r.q.cx(pb, pc)?; r.q.tdg(pc)?; r.q.cx(pa, pc)?; r.q.t(pb)?; r.q.t(pc)?;
                r.q.h(pc)?;
                r.q.cx(pa, pb)?; r.q.t(pa)?; r.q.tdg(pb)?; r.q.cx(pa, pb)?;
            }
        }
        done = i + 1;
        if done % report == 0 {
            let el = t0.elapsed().as_secs_f64();
            let st = r.q.stats()?;
            let line = format!("{done}/{total} ops {:.1}% {el:.1}s  chi {} swaps {} mem {:.0} MiB  ops/s {:.0}",
                100.0 * done as f64 / total as f64, st.max_bond, r.swaps, st.bytes as f64 / 1048576.0, done as f64 / el);
            println!("{line}");
            writeln!(log, "{line}")?; log.flush()?;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    let st = r.q.stats()?;
    println!("\nFINAL s={s} chi_cap={} : {done}/{total} ops in {el:.2} s ({:.0} ops/s)",
             1u64 << s, done as f64 / el);
    println!("  routing SWAPs: {}  max chi reached: {}  tensors {:.1} MiB  truncations {}",
             r.swaps, st.max_bond, st.bytes as f64 / 1048576.0, st.truncations);
    println!("  complete oracle call: {}", if done == total { format!("YES, {el:.2} s") } else { format!("NO - stopped at {:.2}%", 100.0 * done as f64 / total as f64) });
    Ok(())
}
