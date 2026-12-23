//! Replay the dumped reversible SHA-256 oracle on the bitsliced permutation engine.
//!
//! This is the companion to `vq_oracle`, which replays the same circuit on the decision
//! diagram. The two exist to be compared honestly: the DD is the general engine (it
//! carries exact amplitudes and handles interference), the bitslice engine is the
//! specialised one (it is only correct while the circuit is a pure permutation, which the
//! oracle is, and it is several orders of magnitude faster there).
//!
//! Verification is the same in both: with `m = 0` the all-zero branch must reproduce the
//! Bitcoin genesis block hash; with `m > 0` branch 0 must still be the genesis hash and
//! the `2^m` digests must be distinct, which is what makes the oracle a usable Grover
//! predicate.
//!
//! ```text
//! vq_perm <gates-file> [m] [--mode count|digest] [--tile-bits B] [--threads T]
//!                      [--no-liveness] [--spill DIR] [--max-zeros K] [--verify]
//! ```

use std::collections::HashSet;
use vulcan_q::perm::{self, Op, Output, PermCircuit, PermOptions};

/// The digest the dumped circuit must produce for the all-zero nonce: the SHA-256d of the
/// Bitcoin genesis header, in internal (not display) byte order.
const GENESIS_DIGEST: &str = "6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000";

/// First qubit of the 32-bit nonce field in the dumped layout.
const NONCE_Q0: u32 = 1057 + 3 * 32;

struct Circuit {
    circ: PermCircuit,
    digest: Vec<u32>,
}

fn parse(path: &str) -> Circuit {
    let text = std::fs::read_to_string(path).expect("read gate file");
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
    Circuit { circ: PermCircuit { n: qubits, ops }, digest }
}

/// Every digest qubit, in the order `digest_hex` reads them.
fn digest_qubits(words: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(256);
    for &base in words {
        for j in 0..32 {
            v.push(base + j);
        }
    }
    v
}

/// The 256 digest qubits ordered most-significant bit first **as a mining integer**.
///
/// Bitcoin compares the double-SHA output to the target as a 256-bit *little-endian*
/// number, so the most significant byte is the last byte of the internal digest, and the
/// leading zeros everyone quotes sit at the end of the internal hex string. Word `k`
/// holds internal bytes `4k..4k+4` and qubit `base+j` is bit `j` of that word, so the
/// mining-order scan runs words high to low, bytes low to high within a word, and bits
/// high to low within a byte.
fn mining_msb_order(words: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(256);
    for &base in words.iter().rev() {
        for byte in 0..4u32 {
            for bit in (0..8u32).rev() {
                v.push(base + 8 * byte + bit);
            }
        }
    }
    v
}

fn digest_hex(bits: &[bool]) -> String {
    let mut s = String::new();
    for w in 0..8 {
        let mut x: u32 = 0;
        for j in 0..32 {
            if bits[w * 32 + j] {
                x |= 1 << j;
            }
        }
        for b in x.to_be_bytes() {
            s.push_str(&format!("{b:02x}"));
        }
    }
    s
}

fn human(bytes: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < 4 {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.1} {}", U[i])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: vq_perm <gates-file> [m] [--mode count|digest] [--tile-bits B]\n\
             \x20            [--threads T] [--no-liveness] [--spill DIR] [--max-zeros K] [--verify]"
        );
        std::process::exit(2);
    }
    let path = args[1].clone();
    let m: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut mode = "count".to_string();
    let mut opts = PermOptions::default();
    let mut max_zeros = 48u32;
    let mut verify = false;
    let mut show = 0usize;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = args[i + 1].clone();
                i += 1;
            }
            "--tile-bits" => {
                opts.tile_bits = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--threads" => {
                opts.threads = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--no-liveness" => opts.liveness = false,
            "--spill" => {
                opts.spill_dir = Some(args[i + 1].clone().into());
                i += 1;
            }
            "--max-zeros" => {
                max_zeros = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--show" => {
                show = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--verify" => verify = true,
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let t0 = std::time::Instant::now();
    let c = parse(&path);
    let n = c.circ.n;
    let toff = c.circ.toffoli_count();
    println!(
        "circuit     {n} qubits, {} ops ({toff} CCX), parsed in {:?}",
        c.circ.ops.len(),
        t0.elapsed()
    );

    let search: Vec<u32> = (0..m).map(|j| NONCE_Q0 + j).collect();
    println!(
        "search      m = {m} superposed nonce bits (qubits {NONCE_Q0}..{}), {} branches",
        NONCE_Q0 + m,
        1u64 << m
    );

    let dq = digest_qubits(&c.digest);
    // With `--show` the search register is kept too, so each branch can be printed as
    // (final nonce bits, digest). The circuit *sets* the nonce with X gates, so a
    // branch's final nonce register is not its branch index, and anything keyed on the
    // nonce value needs the real mapping rather than an assumption about it.
    let mut keep = dq.clone();
    if show > 0 {
        keep.extend(search.iter().copied());
    }
    let out = match mode.as_str() {
        "count" => Output::Count { msb_order: mining_msb_order(&c.digest), max_zeros },
        "digest" => Output::Rows(keep.clone()),
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    };

    let pinned = match &out {
        Output::Count { msb_order, .. } => msb_order.clone(),
        Output::Rows(r) => r.clone(),
    };
    let (live, dense) = perm::row_profile(&c.circ, &search, &pinned);
    println!(
        "rows        {live} live (of {dense} qubits) — {:.1}% of the register is ever resident",
        100.0 * live as f64 / dense as f64
    );
    let used_rows = if opts.liveness { live } else { dense };
    println!(
        "tile        2^{} branches, {} working set per thread, {} threads",
        opts.tile_bits,
        human((used_rows * (1usize << opts.tile_bits) / 8) as u64),
        opts.threads
    );
    println!("mode        {mode}");

    let rep = perm::run(&c.circ, &search, &out, &opts).expect("run");

    println!();
    println!("evolve      {:.2} s", rep.seconds);
    println!("tiles       {} of 2^{} branches", rep.tiles, rep.tile_bits);
    println!(
        "throughput  {:.3e} branch-gates/s, {:.3e} Toffoli/s",
        rep.branch_gates_per_sec, rep.toffoli_per_sec
    );
    println!("            {:.1} full oracle evaluations/s", rep.branches as f64 / rep.seconds);
    if rep.output_bytes > 0 {
        println!(
            "output      {} ({})",
            human(rep.output_bytes),
            if rep.spilled { "spilled to SSD" } else { "in RAM" }
        );
    }

    match &out {
        Output::Count { .. } => {
            println!();
            println!("leading zero bits of the digest as a mining integer:");
            println!("  k   branches with >= k leading zeros      fraction");
            let total = rep.branches as f64;
            for (k, &v) in rep.leading_zero_counts.iter().enumerate() {
                if k > 0 && v == 0 {
                    println!("  {k:<3} 0 (and nothing beyond)");
                    break;
                }
                println!("  {k:<3} {v:<38} {:.6e}", v as f64 / total);
            }
            let best = rep
                .leading_zero_counts
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0)
                .map(|(k, _)| k)
                .max()
                .unwrap_or(0);
            println!();
            println!("best branch had >= {best} leading zero bits");
            println!(
                "PASS: {} gates on {} qubits, {} branches searched, difficulty histogram above.",
                rep.ops, n, rep.branches
            );
        }
        Output::Rows(rows) => {
            let words = (1usize << rep.tile_bits) / 64;
            let per_tile = rows.len() * words;
            // A spilled result is read back one tile block at a time, which is how it was
            // written: sequential, 128 KiB at a time. Verifying the spilled file rather
            // than skipping it is the only way the SSD path is actually exercised.
            let mut spill = rep.out_path.as_ref().map(|p| {
                let f = std::fs::File::open(p).expect("reopen spilled output");
                (f, vec![0u64; per_tile])
            });
            let mut load = |tile: u64, buf: &mut Vec<u64>| -> bool {
                match &mut spill {
                    Some((f, scratch)) => {
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            // SAFETY: `scratch` is a plain `u64` slice with no padding.
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    scratch.as_mut_ptr() as *mut u8,
                                    scratch.len() * 8,
                                )
                            };
                            f.read_exact_at(bytes, tile * (per_tile * 8) as u64)
                                .expect("read spilled tile");
                        }
                        std::mem::swap(buf, scratch);
                        true
                    }
                    None => false,
                }
            };

            let mut tile_buf: Vec<u64> = vec![0u64; per_tile];
            let b0 = if load(0, &mut tile_buf) {
                perm::decode_branch(&tile_buf, rows.len(), words, 0)
            } else {
                perm::decode_branch(&rep.out_ram, rows.len(), words, 0)
            };
            let got = digest_hex(&b0);
            println!();
            if rep.spilled {
                println!("read back      {} (from the spilled file)", rep.out_path.as_ref().unwrap().display());
            }
            println!("genesis digest {got}");
            println!("expected       {GENESIS_DIGEST}");
            assert_eq!(got, GENESIS_DIGEST, "branch 0 is not the genesis block hash");

            if verify {
                let mut seen = HashSet::new();
                let tiles = rep.tiles;
                let per = (words * 64) as u64;
                for t in 0..tiles {
                    let block: &[u64] = if load(t, &mut tile_buf) {
                        &tile_buf
                    } else {
                        &rep.out_ram[t as usize * per_tile..][..per_tile]
                    };
                    for i in 0..per.min(rep.branches) {
                        let bits = perm::decode_branch(block, rows.len(), words, i);
                        if !seen.insert(digest_hex(&bits)) {
                            panic!("two nonces produced the same digest — oracle is not injective");
                        }
                    }
                }
                println!("distinct       {} digests (oracle is injective on the nonce)", seen.len());
            }
            if show > 0 {
                println!();
                println!("branch  final nonce bits (q{NONCE_Q0}..)  digest");
                for b in 0..rep.branches.min(show as u64) {
                    let block: &[u64] = if load(b / (words as u64 * 64), &mut tile_buf) {
                        &tile_buf
                    } else {
                        &rep.out_ram[(b / (words as u64 * 64)) as usize * per_tile..][..per_tile]
                    };
                    let bits = perm::decode_branch(block, rows.len(), words, b % (words as u64 * 64));
                    let nonce: String =
                        bits[256..].iter().map(|&x| if x { '1' } else { '0' }).collect();
                    let d = digest_hex(&bits[..256]);
                    let mark = if d == GENESIS_DIGEST { "  <== GENESIS" } else { "" };
                    println!("{b:<7} {nonce:<24} {d}{mark}");
                }
            }
            println!(
                "\nPASS: {} gates on {} qubits, {} branches, digest matches the Bitcoin genesis block.",
                rep.ops, n, rep.branches
            );
        }
    }
}
