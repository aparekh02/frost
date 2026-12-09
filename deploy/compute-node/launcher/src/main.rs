//! fb-compute — a multi-backend kernel launcher for a Linux Mac mini.
//!
//! One tool, three backends, chosen per launch:
//!   * cuda   — real NVIDIA execution (cudarc + nvrtc)         [--features cuda]
//!   * opencl — the Mac/Intel GPU on Linux (Mesa rusticl etc.) [--features opencl]
//!   * cpu    — portable Rust reference, always available
//!
//! This is the project's "customize CUDA for this box": the same saxpy/vadd kernel exists
//! as CUDA C and OpenCL C (kernels/*.cu, *.cl); you pick which hardware runs it.

mod backend;

use anyhow::{Context, Result};
use backend::{Backend, Job, KernelKind};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "fb-compute",
    version,
    about = "Multi-backend kernel launcher (CUDA / OpenCL / CPU) for a Linux Mac mini"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List backends compiled in and the device each would use.
    Info,
    /// Run one kernel on a chosen backend.
    Run {
        /// Kernel: saxpy | vadd
        kernel: String,
        /// Backend: cpu | opencl | cuda
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Number of elements.
        #[arg(long, default_value_t = 1_000_000)]
        n: usize,
        /// saxpy scalar a.
        #[arg(long, default_value_t = 2.0)]
        a: f32,
        /// Custom kernel source file (.cl for opencl, .cu for cuda).
        #[arg(long)]
        source: Option<PathBuf>,
        /// Custom entry-point name (defaults to the kernel name).
        #[arg(long)]
        name: Option<String>,
        /// Skip verification against the CPU reference.
        #[arg(long)]
        no_verify: bool,
        /// Emit JSON instead of a human line.
        #[arg(long)]
        json: bool,
    },
    /// Watch a directory for *.toml job files and run each one.
    Daemon {
        #[arg(long, default_value = "/var/lib/fb-compute/jobs")]
        jobs_dir: PathBuf,
        #[arg(long, default_value = "/var/lib/fb-compute/results")]
        results_dir: PathBuf,
        /// Poll interval in seconds.
        #[arg(long, default_value_t = 2)]
        interval_s: u64,
        /// Process existing jobs once, then exit.
        #[arg(long)]
        once: bool,
    },
}

#[derive(serde::Deserialize)]
struct JobFile {
    kernel: String,
    #[serde(default = "d_backend")]
    backend: String,
    n: usize,
    #[serde(default = "d_a")]
    a: f32,
    source: Option<String>,
    source_file: Option<PathBuf>,
    name: Option<String>,
    #[serde(default = "d_true")]
    verify: bool,
}
fn d_backend() -> String {
    "cpu".into()
}
fn d_a() -> f32 {
    2.0
}
fn d_true() -> bool {
    true
}

fn job_from_file(jf: JobFile, base: &Path) -> Result<Job> {
    let source = match (jf.source, jf.source_file) {
        (Some(s), _) => Some(s),
        (None, Some(p)) => {
            let path = if p.is_absolute() { p } else { base.join(p) };
            Some(std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?)
        }
        (None, None) => None,
    };
    Ok(Job {
        kind: KernelKind::parse(&jf.kernel)?,
        backend: Backend::parse(&jf.backend)?,
        n: jf.n,
        a: jf.a,
        source,
        name: jf.name,
        verify: jf.verify,
    })
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Info => cmd_info(),
        Cmd::Run {
            kernel,
            backend,
            n,
            a,
            source,
            name,
            no_verify,
            json,
        } => {
            let source = match source {
                Some(p) => Some(std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?),
                None => None,
            };
            let job = Job {
                kind: KernelKind::parse(&kernel)?,
                backend: Backend::parse(&backend)?,
                n,
                a,
                source,
                name,
                verify: !no_verify,
            };
            let out = backend::run(&job)?;
            if json {
                println!("{}", serde_json::to_string(&out)?);
            } else {
                print_outcome(&out);
            }
            Ok(())
        }
        Cmd::Daemon {
            jobs_dir,
            results_dir,
            interval_s,
            once,
        } => daemon(&jobs_dir, &results_dir, interval_s, once),
    }
}

fn cmd_info() -> Result<()> {
    println!("fb-compute backends:");
    for (name, compiled, detail) in backend::available() {
        let mark = if compiled { "✓" } else { "·" };
        println!("  {mark} {name:<7} {detail}");
    }
    println!("\nRun a kernel:  fb-compute run saxpy --backend <cpu|opencl|cuda> --n 1000000");
    Ok(())
}

fn print_outcome(o: &backend::Outcome) {
    let thrpt = if o.ms > 0.0 {
        format!("{:.1} Melem/s", (o.n as f64 / 1e6) / (o.ms / 1e3))
    } else {
        "-".into()
    };
    let v = match o.verified {
        Some(true) => "verified ✓",
        Some(false) => "VERIFY FAILED ✗",
        None => "unverified",
    };
    println!(
        "{:<6} {:<28} {:<6} n={:<10} {:>8.3} ms  {:>14}  checksum={:.3}  {}",
        o.backend, o.device, o.kernel, o.n, o.ms, thrpt, o.checksum, v
    );
}

fn daemon(jobs_dir: &Path, results_dir: &Path, interval_s: u64, once: bool) -> Result<()> {
    std::fs::create_dir_all(jobs_dir).with_context(|| format!("creating {}", jobs_dir.display()))?;
    std::fs::create_dir_all(results_dir).ok();
    println!(
        "fb-compute daemon: watching {} (results -> {}), every {interval_s}s",
        jobs_dir.display(),
        results_dir.display()
    );
    loop {
        match process_once(jobs_dir, results_dir) {
            Ok(n) if n > 0 => println!("processed {n} job(s)"),
            Ok(_) => {}
            Err(e) => eprintln!("daemon pass error: {e:#}"),
        }
        if once {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_secs(interval_s.max(1)));
    }
}

fn process_once(jobs_dir: &Path, results_dir: &Path) -> Result<usize> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(jobs_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "toml").unwrap_or(false))
        .collect();
    entries.sort();

    let mut count = 0;
    for path in entries {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("job").to_string();
        let result_path = results_dir.join(format!("{stem}.json"));
        let done_path = path.with_extension("toml.done");

        let outcome = (|| -> Result<backend::Outcome> {
            let text = std::fs::read_to_string(&path)?;
            let jf: JobFile = toml::from_str(&text)?;
            let job = job_from_file(jf, jobs_dir)?;
            backend::run(&job)
        })();

        let json = match &outcome {
            Ok(o) => {
                print!("job {stem}: ");
                print_outcome(o);
                serde_json::json!({"job": stem, "ok": true, "result": o})
            }
            Err(e) => {
                eprintln!("job {stem}: ERROR {e:#}");
                serde_json::json!({"job": stem, "ok": false, "error": format!("{e:#}")})
            }
        };
        std::fs::write(&result_path, serde_json::to_string_pretty(&json)?).ok();
        std::fs::rename(&path, &done_path).ok(); // mark processed so it isn't re-run
        count += 1;
    }
    Ok(count)
}
