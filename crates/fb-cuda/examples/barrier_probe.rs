//! Diagnose `__syncthreads()` across SIMD groups: a shared-memory tree reduction at block
//! sizes 32..1024, each in several barrier variants, repeated to catch races.
//!
//!     cargo run -p fb-cuda --release --example barrier_probe [runs]

use fb_cuda::{Arg, CudaRuntime};

const BODY: &str = r#"
extern "C" __global__ void NAME(const float* x, float* out, int n) {
    __shared__ float tmp[1024];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    tmp[tid] = (i < n) ? x[i] : 0.0f;
    SYNC;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) tmp[tid] += tmp[tid + s];
        SYNC;
    }
    if (tid == 0) out[blockIdx.x] = tmp[0];
}
"#;

/// Same reduction, but each step reads into a register, syncs, then writes: no thread ever
/// reads a slot that another thread writes in the same barrier interval.
const TWO_PHASE: &str = r#"
extern "C" __global__ void twophase(const float* x, float* out, int n) {
    __shared__ float tmp[1024];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    tmp[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        float v = 0.0f;
        if (tid < s) v = tmp[tid + s];
        __syncthreads();
        if (tid < s) tmp[tid] += v;
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = tmp[0];
}
"#;

const VARIANTS: [(&str, &str); 2] = [("plain", "__syncthreads()"), ("double", "__syncthreads(); __syncthreads()")];

fn main() -> anyhow::Result<()> {
    let runs: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let rt = CudaRuntime::new()?;
    println!("device: {}  runs per cell: {runs}", rt.device_name());
    let src: String = VARIANTS.iter().map(|(name, sync)| BODY.replace("NAME", name).replace("SYNC", sync)).collect::<String>() + TWO_PHASE;
    let module = rt.load_cuda_source(&src)?;

    let n = 1usize << 20;
    let dx = rt.malloc(n * 4)?;
    rt.copy_to_device(dx, &vec![1.0f32; n])?;
    let dout = rt.malloc(n / 32 * 4)?;

    print!("{:<10}", "variant");
    let blocks = [32u32, 64, 128, 256, 512, 1024];
    for b in blocks {
        print!(" {:>9}", format!("b={b}"));
    }
    println!("   (cells: failed runs / runs)");
    let mut any_bad = false;
    for name in VARIANTS.iter().map(|v| v.0).chain(["twophase"]) {
        let f = module.function(name)?;
        print!("{name:<10}");
        for b in blocks {
            let grid = (n as u32) / b;
            let mut bad = 0;
            for _ in 0..runs {
                f.launch_sync([grid, 1, 1], [b, 1, 1], &[Arg::Ptr(dx), Arg::Ptr(dout), Arg::scalar(n as i32)])?;
                let mut part = vec![0f32; grid as usize];
                rt.copy_from_device(&mut part, dout)?;
                if part.iter().any(|&v| v != b as f32) {
                    bad += 1;
                }
            }
            any_bad |= bad > 0;
            print!(" {:>9}", format!("{bad}/{runs}"));
        }
        println!();
    }
    if any_bad {
        anyhow::bail!("shared-memory barrier is not reliable on this device");
    }
    println!("all barrier variants correct at every block size");
    Ok(())
}
