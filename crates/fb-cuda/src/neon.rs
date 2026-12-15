//! ARM NEON SGEMM for Linux on Apple Silicon (and any aarch64), plus the small persistent
//! thread pool it runs on.
//!
//! macOS has Accelerate (AMX/SME) for the CPU GEMM path; Linux has neither Accelerate nor
//! a usable SME toolchain, and before this module the "CPU" GEMM backend on Linux fell
//! through to the GPU. On an M4 a P-core retires four 128-bit FMAs per cycle, so a
//! register-blocked NEON kernel across the cores beats the GPU's tiled GEMM for small
//! and medium shapes. It also beats it for every decode-shaped (M ≤ 8) product: those
//! are bandwidth-bound, and the CPU path has no submission latency.
//!
//! Two kernels, both reading the operands in place (fb-cuda device memory is
//! host-mapped, CPU-cached unified memory, so there is no copy):
//! * **small-M** (M ≤ 8): stream B row by row once, `C[r, j..j+16] += A[r,k] · B[k, j..j+16]`,
//!   parallel over column chunks. Bandwidth-bound: B is read exactly once.
//! * **blocked**: K blocks of [`KC`]; B is packed into 12-wide panels (shared by every
//!   worker), A into 8-row strips per task, and an 8×12 micro-kernel keeps 24 NEON
//!   accumulators in registers (24 FMAs per 5 loads).
//!
//! Work is split into many small tasks handed out by an atomic counter, so the faster
//! P-cores take more of them than the E-cores do; no static partition. Inside a capsule,
//! `available_parallelism` follows the CPU affinity frostd set (P-cores for
//! `class = "performance"`), so the pool only uses the cores the capsule was given.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------------------ thread pool

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    ntasks: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}
// The raw closure pointer is only dereferenced for claimed task indices < ntasks, and the
// submitting thread does not return until every claimed task has finished.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.ntasks {
                return;
            }
            unsafe { (*self.f)(i) };
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

struct Shared {
    gen: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    cv: Condvar,
    sleepers: AtomicUsize,
}

/// Persistent workers that spin briefly for the next job, then park (so an idle pool
/// costs nothing, and back-to-back GEMMs — a decode loop — skip the futex wake-up).
pub struct Pool {
    sh: Arc<Shared>,
    workers: usize,
    run_lock: Mutex<()>,
}

const SPIN: Duration = Duration::from_micros(200);

impl Pool {
    fn new(threads: usize) -> Pool {
        let sh = Arc::new(Shared { gen: AtomicU64::new(0), job: Mutex::new(None), cv: Condvar::new(), sleepers: AtomicUsize::new(0) });
        let workers = threads.saturating_sub(1);
        for w in 0..workers {
            let sh = sh.clone();
            std::thread::Builder::new()
                .name(format!("fb-neon-{w}"))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        // Spin for a new generation, then park on the condvar.
                        let t0 = Instant::now();
                        let mut g = sh.gen.load(Ordering::Acquire);
                        while g == seen && t0.elapsed() < SPIN {
                            std::hint::spin_loop();
                            g = sh.gen.load(Ordering::Acquire);
                        }
                        if g == seen {
                            let mut guard = sh.job.lock().unwrap();
                            sh.sleepers.fetch_add(1, Ordering::AcqRel);
                            while sh.gen.load(Ordering::Acquire) == seen {
                                guard = sh.cv.wait(guard).unwrap();
                            }
                            sh.sleepers.fetch_sub(1, Ordering::AcqRel);
                            drop(guard);
                            g = sh.gen.load(Ordering::Acquire);
                        }
                        seen = g;
                        let job = sh.job.lock().unwrap().clone();
                        if let Some(j) = job {
                            j.work();
                        }
                    }
                })
                .expect("spawn fb-neon worker");
        }
        Pool { sh, workers, run_lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Run `f(0..ntasks)` across the pool (the caller participates) and return when all
    /// tasks are done.
    pub fn run(&self, ntasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if ntasks == 0 {
            return;
        }
        if ntasks == 1 || self.workers == 0 {
            (0..ntasks).for_each(f);
            return;
        }
        let _one_at_a_time = self.run_lock.lock().unwrap();
        // Erase the borrow's lifetime: see the safety note on `Job`.
        let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let job = Arc::new(Job { f: fp, ntasks, next: AtomicUsize::new(0), done: AtomicUsize::new(0) });
        {
            let mut slot = self.sh.job.lock().unwrap();
            *slot = Some(job.clone());
            self.sh.gen.fetch_add(1, Ordering::AcqRel);
            if self.sh.sleepers.load(Ordering::Acquire) > 0 {
                self.sh.cv.notify_all();
            }
        }
        job.work();
        while job.done.load(Ordering::Acquire) < ntasks {
            std::hint::spin_loop();
        }
        *self.sh.job.lock().unwrap() = None;
    }
}

/// The process-wide pool. Size: `FROST_CPU_THREADS`, else the CPUs this process may run on.
pub fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("FROST_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
        Pool::new(n.max(1))
    })
}

#[derive(Clone, Copy)]
struct P<T>(T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T: Copy> P<T> {
    // A method call makes closures capture the whole wrapper (edition 2021 would otherwise
    // capture the raw-pointer field alone, which is not Send/Sync).
    #[inline(always)]
    fn get(self) -> T {
        self.0
    }
}

// ------------------------------------------------------------------------------ SGEMM

pub const AVAILABLE: bool = cfg!(target_arch = "aarch64");

const MR: usize = 8;
const NR: usize = 12;
const KC: usize = 384;

/// `C = alpha·A·B + beta·C`, row-major, packed (lda = k, ldb = n, ldc = n).
///
/// # Safety
/// `a`, `b`, `c` must point to `m·k`, `k·n`, `m·n` valid f32s; `c` must not alias `a`/`b`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sgemm(m: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        scale(m * n, beta, c);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if m <= 8 {
            small_m(m, n, k, alpha, a, b, beta, c);
        } else {
            blocked(m, n, k, alpha, a, b, beta, c);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        reference(m, n, k, alpha, a, b, beta, c);
    }
}

unsafe fn scale(len: usize, beta: f32, c: *mut f32) {
    for i in 0..len {
        *c.add(i) = if beta == 0.0 { 0.0 } else { beta * *c.add(i) };
    }
}

/// Plain triple loop (non-aarch64 builds and tests).
#[allow(clippy::too_many_arguments, dead_code)]
pub unsafe fn reference(m: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += *a.add(i * k + p) * *b.add(p * n + j);
            }
            let o = c.add(i * n + j);
            *o = alpha * acc + if beta == 0.0 { 0.0 } else { beta * *o };
        }
    }
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// M ≤ 8: one pass over B. Task = 64 columns; inner tiles of 16 columns × up to 4 rows
/// keep 16 accumulators in registers.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn small_m(m: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    const TW: usize = 64;
    let tasks = n.div_ceil(TW);
    let (pa, pb, pc) = (P(a), P(b), P(c));
    let task = move |t: usize| {
        let (a, b, c) = (pa.get(), pb.get(), pc.get());
        let j0 = t * TW;
        let j1 = (j0 + TW).min(n);
        let mut j = j0;
        if m == 1 {
            // GEMV (decode): 64 columns at a time, 16 accumulators, so each B row is
            // read as one 256-byte run (the 16-wide tile jumped a 16 KB row stride every
            // 64 bytes and ran at ~35 GB/s).
            while j + 64 <= j1 {
                gemv64(j, n, k, alpha, a, b, beta, c);
                j += 64;
            }
        }
        while j + 16 <= j1 {
            let mut r0 = 0;
            while r0 < m {
                let rows = (m - r0).min(4);
                tile16(rows, r0, j, n, k, alpha, a, b, beta, c);
                r0 += rows;
            }
            j += 16;
        }
        // Column tail (< 16): scalar.
        for jj in j..j1 {
            for r in 0..m {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += *a.add(r * k + p) * *b.add(p * n + jj);
                }
                let o = c.add(r * n + jj);
                *o = alpha * acc + if beta == 0.0 { 0.0 } else { beta * *o };
            }
        }
    };
    if (m * n * k) < 64 * 1024 {
        (0..tasks).for_each(task);
    } else {
        pool().run(tasks, &task);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv64(j: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    let z = vdupq_n_f32(0.0);
    let mut acc = [z; 16];
    for p in 0..k {
        let s = *a.add(p);
        let bp = b.add(p * n + j);
        for v in 0..16 {
            acc[v] = vfmaq_n_f32(acc[v], vld1q_f32(bp.add(v * 4)), s);
        }
    }
    let cp = c.add(j);
    for v in 0..16 {
        let mut out = vmulq_n_f32(acc[v], alpha);
        if beta != 0.0 {
            out = vfmaq_n_f32(out, vld1q_f32(cp.add(v * 4)), beta);
        }
        vst1q_f32(cp.add(v * 4), out);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile16(rows: usize, r0: usize, j: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    let z = vdupq_n_f32(0.0);
    let mut acc = [[z; 4]; 4];
    let ar: [*const f32; 4] = std::array::from_fn(|r| a.add((r0 + r.min(rows - 1)) * k));
    for p in 0..k {
        let bp = b.add(p * n + j);
        let b0 = vld1q_f32(bp);
        let b1 = vld1q_f32(bp.add(4));
        let b2 = vld1q_f32(bp.add(8));
        let b3 = vld1q_f32(bp.add(12));
        for r in 0..4 {
            let s = *ar[r].add(p);
            acc[r][0] = vfmaq_n_f32(acc[r][0], b0, s);
            acc[r][1] = vfmaq_n_f32(acc[r][1], b1, s);
            acc[r][2] = vfmaq_n_f32(acc[r][2], b2, s);
            acc[r][3] = vfmaq_n_f32(acc[r][3], b3, s);
        }
    }
    for r in 0..rows {
        let cp = c.add((r0 + r) * n + j);
        for v in 0..4 {
            let mut out = vmulq_n_f32(acc[r][v], alpha);
            if beta != 0.0 {
                out = vfmaq_n_f32(out, vld1q_f32(cp.add(v * 4)), beta);
            }
            vst1q_f32(cp.add(v * 4), out);
        }
    }
}

/// General case: KC-blocked, B packed into NR-wide panels, 8×12 micro-kernel.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn blocked(m: usize, n: usize, k: usize, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32) {
    let panels = n.div_ceil(NR);
    let strips = m.div_ceil(MR);
    let pool = pool();
    let mut bp = vec![0f32; panels * NR * KC.min(k)];
    let (pa, pb, pc) = (P(a), P(b), P(c));
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let first = k0 == 0;
        // Pack B[k0..k0+kc, :] into panels: bp[p][kk][NR], zero-padded on the right.
        let pbp = P(bp.as_mut_ptr());
        let pack = move |p: usize| {
            let (b, bp) = (pb.get(), pbp.get());
            let j0 = p * NR;
            let w = NR.min(n - j0);
            let dst = bp.add(p * NR * kc);
            for kk in 0..kc {
                let src = b.add((k0 + kk) * n + j0);
                let d = dst.add(kk * NR);
                if w == NR {
                    std::ptr::copy_nonoverlapping(src, d, NR);
                } else {
                    for j in 0..NR {
                        *d.add(j) = if j < w { *src.add(j) } else { 0.0 };
                    }
                }
            }
        };
        if panels * kc > 16 * 1024 {
            pool.run(panels, &pack);
        } else {
            (0..panels).for_each(pack);
        }
        // Tasks: (strip, group of panels). Aim for ≥ 8 tasks per thread for balance.
        let want = pool.threads() * 8;
        let gp = (panels * strips).div_ceil(want).clamp(1, 16).min(panels);
        let groups = panels.div_ceil(gp);
        let bpc = P(bp.as_ptr());
        let task = move |t: usize| {
            let (a, c, bp) = (pa.get(), pc.get(), bpc.get());
            let s = t / groups;
            let g = t % groups;
            let i0 = s * MR;
            let rows = MR.min(m - i0);
            // Pack the A strip: ap[kk][MR], zero rows past m.
            let mut ap = [0f32; MR * KC];
            for r in 0..rows {
                let src = a.add((i0 + r) * k + k0);
                for kk in 0..kc {
                    ap[kk * MR + r] = *src.add(kk);
                }
            }
            for p in g * gp..((g + 1) * gp).min(panels) {
                let mut acc = [[vdupq_n_f32(0.0); 3]; MR];
                kernel_8x12(kc, ap.as_ptr(), bp.add(p * NR * kc), &mut acc);
                let j0 = p * NR;
                let w = NR.min(n - j0);
                for r in 0..rows {
                    let cp = c.add((i0 + r) * n + j0);
                    let mut tmp = [0f32; NR];
                    for v in 0..3 {
                        vst1q_f32(tmp.as_mut_ptr().add(v * 4), acc[r][v]);
                    }
                    for j in 0..w {
                        let prev = if first { if beta == 0.0 { 0.0 } else { beta * *cp.add(j) } } else { *cp.add(j) };
                        *cp.add(j) = prev + alpha * tmp[j];
                    }
                }
            }
        };
        pool.run(strips * groups, &task);
        k0 += kc;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn kernel_8x12(kc: usize, ap: *const f32, bp: *const f32, out: &mut [[float32x4_t; 3]; MR]) {
    let z = vdupq_n_f32(0.0);
    let (mut c00, mut c01, mut c02, mut c10, mut c11, mut c12) = (z, z, z, z, z, z);
    let (mut c20, mut c21, mut c22, mut c30, mut c31, mut c32) = (z, z, z, z, z, z);
    let (mut c40, mut c41, mut c42, mut c50, mut c51, mut c52) = (z, z, z, z, z, z);
    let (mut c60, mut c61, mut c62, mut c70, mut c71, mut c72) = (z, z, z, z, z, z);
    for kk in 0..kc {
        let a0 = vld1q_f32(ap.add(kk * MR));
        let a1 = vld1q_f32(ap.add(kk * MR + 4));
        let b0 = vld1q_f32(bp.add(kk * NR));
        let b1 = vld1q_f32(bp.add(kk * NR + 4));
        let b2 = vld1q_f32(bp.add(kk * NR + 8));
        c00 = vfmaq_laneq_f32::<0>(c00, b0, a0);
        c01 = vfmaq_laneq_f32::<0>(c01, b1, a0);
        c02 = vfmaq_laneq_f32::<0>(c02, b2, a0);
        c10 = vfmaq_laneq_f32::<1>(c10, b0, a0);
        c11 = vfmaq_laneq_f32::<1>(c11, b1, a0);
        c12 = vfmaq_laneq_f32::<1>(c12, b2, a0);
        c20 = vfmaq_laneq_f32::<2>(c20, b0, a0);
        c21 = vfmaq_laneq_f32::<2>(c21, b1, a0);
        c22 = vfmaq_laneq_f32::<2>(c22, b2, a0);
        c30 = vfmaq_laneq_f32::<3>(c30, b0, a0);
        c31 = vfmaq_laneq_f32::<3>(c31, b1, a0);
        c32 = vfmaq_laneq_f32::<3>(c32, b2, a0);
        c40 = vfmaq_laneq_f32::<0>(c40, b0, a1);
        c41 = vfmaq_laneq_f32::<0>(c41, b1, a1);
        c42 = vfmaq_laneq_f32::<0>(c42, b2, a1);
        c50 = vfmaq_laneq_f32::<1>(c50, b0, a1);
        c51 = vfmaq_laneq_f32::<1>(c51, b1, a1);
        c52 = vfmaq_laneq_f32::<1>(c52, b2, a1);
        c60 = vfmaq_laneq_f32::<2>(c60, b0, a1);
        c61 = vfmaq_laneq_f32::<2>(c61, b1, a1);
        c62 = vfmaq_laneq_f32::<2>(c62, b2, a1);
        c70 = vfmaq_laneq_f32::<3>(c70, b0, a1);
        c71 = vfmaq_laneq_f32::<3>(c71, b1, a1);
        c72 = vfmaq_laneq_f32::<3>(c72, b2, a1);
    }
    *out = [
        [c00, c01, c02],
        [c10, c11, c12],
        [c20, c21, c22],
        [c30, c31, c32],
        [c40, c41, c42],
        [c50, c51, c52],
        [c60, c61, c62],
        [c70, c71, c72],
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(m: usize, n: usize, k: usize, beta: f32) {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 5 + 1) % 13) as f32 * 0.1 - 0.6).collect();
        let c0: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 * 0.5).collect();
        let (mut got, mut want) = (c0.clone(), c0.clone());
        unsafe {
            sgemm(m, n, k, 1.5, a.as_ptr(), b.as_ptr(), beta, got.as_mut_ptr());
            reference(m, n, k, 1.5, a.as_ptr(), b.as_ptr(), beta, want.as_mut_ptr());
        }
        for i in 0..m * n {
            assert!((got[i] - want[i]).abs() <= 1e-3 * (1.0 + want[i].abs()), "{m}x{n}x{k} beta {beta} at {i}: {} vs {}", got[i], want[i]);
        }
    }
    #[test]
    fn neon_sgemm_shapes() {
        for &(m, n, k) in &[(1, 1, 1), (1, 4096, 300), (3, 50, 37), (8, 16, 16), (9, 13, 29), (64, 64, 64), (100, 77, 900), (257, 129, 513)] {
            check(m, n, k, 0.0);
            check(m, n, k, 0.5);
        }
    }
}
