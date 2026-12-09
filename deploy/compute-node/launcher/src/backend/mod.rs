//! Backend-agnostic model: a Job (which kernel, which backend, how big), deterministic
//! inputs so any backend can self-verify against the CPU reference, and dispatch.

use anyhow::{bail, Result};

pub mod cpu;
#[cfg(feature = "opencl")]
pub mod opencl;
#[cfg(feature = "cuda")]
pub mod cuda;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Opencl,
    Cuda,
}

impl Backend {
    pub fn parse(s: &str) -> Result<Backend> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "cpu" => Backend::Cpu,
            "opencl" | "ocl" | "gpu" | "mac" => Backend::Opencl,
            "cuda" | "nvidia" => Backend::Cuda,
            other => bail!("unknown backend '{other}' (expected cpu | opencl | cuda)"),
        })
    }
    #[allow(dead_code)] // handy for callers; not used on every feature combination
    pub fn as_str(&self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Opencl => "opencl",
            Backend::Cuda => "cuda",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    Saxpy,
    Vadd,
}

impl KernelKind {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "saxpy" => Self::Saxpy,
            "vadd" => Self::Vadd,
            other => bail!("unknown kernel '{other}' (expected saxpy | vadd)"),
        })
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Saxpy => "saxpy",
            Self::Vadd => "vadd",
        }
    }
}

/// One unit of work.
#[derive(Clone, Debug)]
pub struct Job {
    pub kind: KernelKind,
    pub backend: Backend,
    pub n: usize,
    /// saxpy scalar `a` (ignored by vadd).
    pub a: f32,
    /// Custom kernel source (OpenCL C or CUDA C). None => the built-in kernel for `kind`.
    pub source: Option<String>,
    /// Custom entry-point name. None => `kind.as_str()`.
    pub name: Option<String>,
    pub verify: bool,
}

impl Job {
    pub fn entry(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.kind.as_str().to_string())
    }
}

/// Result of running a job.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Outcome {
    pub backend: &'static str,
    pub device: String,
    pub kernel: String,
    pub n: usize,
    pub ms: f64,
    pub checksum: f64,
    pub verified: Option<bool>,
}

// ----------------------------------------------------------------- deterministic data
/// The two input buffers for a kernel. For saxpy that is (x, y_initial); for vadd (a, b).
pub fn inputs(_kind: KernelKind, n: usize) -> (Vec<f32>, Vec<f32>) {
    let first: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
    let second: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25).collect();
    (first, second)
}

/// CPU reference output, used to verify every backend.
pub fn reference(kind: KernelKind, n: usize, a: f32) -> Vec<f32> {
    let (x, y) = inputs(kind, n);
    match kind {
        KernelKind::Saxpy => (0..n).map(|i| a * x[i] + y[i]).collect(),
        KernelKind::Vadd => (0..n).map(|i| x[i] + y[i]).collect(),
    }
}

pub fn checksum(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum()
}

pub fn verify(got: &[f32], kind: KernelKind, n: usize, a: f32) -> bool {
    let r = reference(kind, n, a);
    got.len() == r.len()
        && got
            .iter()
            .zip(&r)
            .all(|(g, e)| (g - e).abs() <= 1e-3 * (1.0 + e.abs()))
}

// ----------------------------------------------------------------- built-in kernels
// Each is used only by its matching GPU backend module, so it is "dead" when that feature
// is off (e.g. builtin_cu with only --features opencl).
#[allow(dead_code)]
pub fn builtin_cl(kind: KernelKind) -> &'static str {
    match kind {
        KernelKind::Saxpy => include_str!("../../kernels/saxpy.cl"),
        KernelKind::Vadd => include_str!("../../kernels/vadd.cl"),
    }
}
#[allow(dead_code)]
pub fn builtin_cu(kind: KernelKind) -> &'static str {
    match kind {
        KernelKind::Saxpy => include_str!("../../kernels/saxpy.cu"),
        KernelKind::Vadd => include_str!("../../kernels/vadd.cu"),
    }
}

// ----------------------------------------------------------------- dispatch
pub fn run(job: &Job) -> Result<Outcome> {
    match job.backend {
        Backend::Cpu => cpu::run(job),
        Backend::Opencl => {
            #[cfg(feature = "opencl")]
            {
                opencl::run(job)
            }
            #[cfg(not(feature = "opencl"))]
            {
                bail!("opencl backend not compiled in; rebuild with --features opencl")
            }
        }
        Backend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                cuda::run(job)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("cuda backend not compiled in; rebuild with --features cuda")
            }
        }
    }
}

/// (name, compiled_in, device-or-reason) for `fb-compute info`.
pub fn available() -> Vec<(&'static str, bool, String)> {
    let mut v = vec![("cpu", true, cpu::device_name())];

    #[cfg(feature = "opencl")]
    v.push((
        "opencl",
        true,
        opencl::device_name().unwrap_or_else(|e| format!("compiled, no usable device: {e}")),
    ));
    #[cfg(not(feature = "opencl"))]
    v.push(("opencl", false, "not compiled (build with --features opencl)".into()));

    #[cfg(feature = "cuda")]
    v.push((
        "cuda",
        true,
        cuda::device_name().unwrap_or_else(|e| format!("compiled, no usable device: {e}")),
    ));
    #[cfg(not(feature = "cuda"))]
    v.push(("cuda", false, "not compiled (build with --features cuda)".into()));

    v
}
