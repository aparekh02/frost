//! Print the feasible `(m, mode)` frontier for a circuit on this machine.
//!
//! The point of this tool is that "how many qubits can I simulate" has three different
//! answers depending on what you keep, and the difference between them is many orders of
//! magnitude. It reports all three against the host's actual RAM and free disk, and —
//! given a measured throughput — the wall time, so the choice is made on numbers rather
//! than on which limit happened to be noticed first.
//!
//! ```text
//! vq_plan <gates-file> [--rate BRANCHES_PER_SEC] [--tile-bits B] [--threads T]
//! ```
//!
//! `--rate` is a *measured* branches/s figure from a `vq_perm` run on the same circuit and
//! machine; there is no built-in model, because a modelled number here would be a guess
//! dressed up as a plan.

use vulcan_q::perm::{self, Op, PermCircuit};

const NONCE_Q0: u32 = 1057 + 3 * 32;

fn parse(path: &str) -> (PermCircuit, Vec<u32>) {
    let text = std::fs::read_to_string(path).expect("read gate file");
    let mut qubits = 0usize;
    let mut digest: Vec<u32> = Vec::new();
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
    (PermCircuit { n: qubits, ops }, digest)
}

fn human(bytes: u64) -> String {
    const U: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < 5 {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.1} {}", U[i])
}

/// Like `human`, but for sizes that exceed `u64`.
fn human_f(bytes: f64) -> String {
    const U: [&str; 8] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB", "ZiB"];
    let mut v = bytes;
    let mut i = 0;
    while v >= 1024.0 && i < 7 {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.1} {}", U[i])
}

fn duration(secs: f64) -> String {
    if secs < 1.0 {
        format!("{:.0} ms", secs * 1000.0)
    } else if secs < 90.0 {
        format!("{secs:.1} s")
    } else if secs < 5400.0 {
        format!("{:.1} min", secs / 60.0)
    } else if secs < 2.0 * 86400.0 {
        format!("{:.1} h", secs / 3600.0)
    } else if secs < 3.0 * 31_557_600.0 {
        format!("{:.1} days", secs / 86400.0)
    } else {
        format!("{:.3e} years", secs / 31_557_600.0)
    }
}

fn free_disk(path: &str) -> u64 {
    let out = std::process::Command::new("df")
        .args(["-B1", "--output=avail", path])
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout)
            .lines()
            .nth(1)
            .and_then(|l| l.trim().parse().ok())
            .unwrap_or(0),
        Err(_) => 0,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: vq_plan <gates-file> [--rate BRANCHES_PER_SEC] [--tile-bits B] [--threads T]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let mut rate: Option<f64> = None;
    let mut tile_bits = 12u32;
    let mut threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--rate" => {
                rate = args[i + 1].parse().ok();
                i += 1;
            }
            "--tile-bits" => {
                tile_bits = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--threads" => {
                threads = args[i + 1].parse().unwrap();
                i += 1;
            }
            o => {
                eprintln!("unknown argument {o}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let (circ, digest) = parse(&path);
    let dq: Vec<u32> = digest.iter().flat_map(|&b| (0..32).map(move |j| b + j)).collect();
    let search: Vec<u32> = (0..32).map(|j| NONCE_Q0 + j).collect();
    let (live, dense) = perm::row_profile(&circ, &search, &dq);

    let ram = vulcan_q::mem_available().unwrap_or(0) as u64;
    let ssd = free_disk("/home");
    let tile = live * (1usize << tile_bits) / 8;
    let working = (tile * threads) as u64;

    println!("circuit        {} qubits, {} ops ({} CCX)", circ.n, circ.ops.len(), circ.toffoli_count());
    println!("rows           {live} live of {dense} named (liveness frees {})", dense - live);
    println!("host           {} MemAvailable, {} free on /home, {threads} threads", human(ram), human(ssd));
    println!("tile           2^{tile_bits} branches = {} per thread, {} resident in all",
             human(tile as u64), human(working));
    match rate {
        Some(r) => println!("rate           {r:.3e} branches/s (measured, supplied on the command line)"),
        None => println!("rate           not supplied; pass --rate from a vq_perm run for wall-time columns"),
    }
    println!();

    // The three output modes, and what each one makes `m` bound by.
    println!("  m   count mode            digest mode (256 b/branch)   full mode ({} b/branch)", live);
    println!("      (resident, O(tile))   storage        fits          storage        fits");
    println!("  --  --------------------  -------------  ------------  -------------  ------------");
    for m in [16u32, 20, 24, 26, 28, 30, 32, 34, 36, 40, 48, 64] {
        // These sizes run past u64 well before m = 64, so the comparison is done in f64
        // and only the display is narrowed. Doing it in u64 silently wrapped and reported
        // that a 16-exabyte output "fits in RAM".
        let b = (2f64).powi(m as i32);
        let dig = b * 32.0;
        let full = b * live as f64 / 8.0;
        let fit = |need: f64| -> &'static str {
            if working as f64 + need <= ram as f64 {
                "RAM"
            } else if need <= ram as f64 + ssd as f64 {
                "RAM+SSD"
            } else {
                "no"
            }
        };
        println!(
            "  {m:<3} {:<21} {:<14} {:<13} {:<14} {}",
            if working <= ram { human(working) } else { "no".into() },
            human_f(dig),
            fit(dig),
            human_f(full),
            fit(full),
        );
    }

    if let Some(r) = rate {
        println!();
        println!("wall time at the measured rate (count mode, where storage never binds):");
        println!("  m    branches        time");
        for m in [20u32, 24, 28, 30, 32, 34, 36, 40, 44, 48, 56, 64] {
            let b = (2f64).powi(m as i32);
            println!("  {m:<4} 2^{m:<13} {}", duration(b / r));
        }
        println!();
        println!("That column is the whole point: in count mode nothing about `m` is a memory");
        println!("question any more. The simulator will happily accept m = 64; it will just not");
        println!("finish. Grover's advantage is in the *number of oracle calls*, and this engine");
        println!("makes classical calls, so it buys throughput, never the square-root speedup.");
    }
}
