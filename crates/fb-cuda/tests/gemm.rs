//! Correctness of the Metal GEMM (both the simdgroup-matrix fast path and the tiled path)
//! against a CPU reference, plus alpha/beta.

use fb_cuda::CudaRuntime;

fn cpu_gemm(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = alpha * acc + beta * c[i * n + j];
        }
    }
}

fn gen(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| (((i + seed) % 13) as f32) * 0.1 - 0.6).collect()
}

fn rnd(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn check(m: usize, n: usize, k: usize) {
    let rt = CudaRuntime::new().unwrap();
    let a = gen(m * k, 1);
    let b = gen(k * n, 7);
    let da = rt.malloc(m * k * 4).unwrap();
    let db = rt.malloc(k * n * 4).unwrap();
    let dc = rt.malloc(m * n * 4).unwrap();
    rt.copy_to_device(da, &a).unwrap();
    rt.copy_to_device(db, &b).unwrap();
    rt.copy_to_device(dc, &vec![0f32; m * n]).unwrap();

    rt.sgemm_sync(m, n, k, 1.0, da, db, 0.0, dc).unwrap();

    let mut got = vec![0f32; m * n];
    rt.copy_from_device(&mut got, dc).unwrap();
    let mut exp = vec![0f32; m * n];
    cpu_gemm(m, n, k, 1.0, &a, &b, 0.0, &mut exp);
    for i in 0..m * n {
        assert!(
            (got[i] - exp[i]).abs() <= 1e-2 * (1.0 + exp[i].abs()),
            "{m}x{n}x{k} mismatch at {i}: gpu {} vs cpu {}",
            got[i],
            exp[i]
        );
    }
}

#[test]
fn gemm_aligned_square() {
    // multiples of 8 and alpha=1/beta=0 -> exercises the simdgroup-matrix fast path.
    check(64, 64, 64);
}

#[test]
fn gemm_unaligned() {
    // odd sizes -> tiled path.
    check(50, 37, 29);
}

#[test]
fn gemm_rectangular() {
    check(128, 96, 64);
    check(96, 128, 72);
    check(200, 136, 600);
}

#[test]
fn stream_orders_launches_and_host_copies() {
    // Launches are recorded and submitted together; a host read without an explicit
    // synchronize must still see every prior launch (cudaMemcpy is stream-ordered).
    use fb_cuda::Arg;
    let rt = CudaRuntime::new().unwrap();
    let m = rt
        .load_cuda_source("extern \"C\" __global__ void inc(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = x[i] + 1.0f; }")
        .unwrap();
    let f = m.function("inc").unwrap();
    let n = 4096usize;
    let d = rt.malloc(n * 4).unwrap();
    rt.copy_to_device(d, &vec![0f32; n]).unwrap();
    for _ in 0..1000 {
        rt.launch(&f, [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], &[Arg::Ptr(d), Arg::scalar(n as i32)]).unwrap();
    }
    let mut out = vec![0f32; n];
    rt.copy_from_device(&mut out, d).unwrap();
    assert!(out.iter().all(|&v| v == 1000.0), "first {}", out[0]);
}

#[test]
fn gemm_alpha_beta() {
    let rt = CudaRuntime::new().unwrap();
    let (m, n, k) = (24, 24, 24);
    let a = gen(m * k, 2);
    let b = gen(k * n, 3);
    let c0 = gen(m * n, 5);
    let (da, db, dc) = (rt.malloc(m * k * 4).unwrap(), rt.malloc(k * n * 4).unwrap(), rt.malloc(m * n * 4).unwrap());
    rt.copy_to_device(da, &a).unwrap();
    rt.copy_to_device(db, &b).unwrap();
    rt.copy_to_device(dc, &c0).unwrap();

    rt.sgemm_sync(m, n, k, 2.0, da, db, 3.0, dc).unwrap(); // alpha/beta -> tiled

    let mut got = vec![0f32; m * n];
    rt.copy_from_device(&mut got, dc).unwrap();
    let mut exp = c0.clone();
    cpu_gemm(m, n, k, 2.0, &a, &b, 3.0, &mut exp);
    for i in 0..m * n {
        assert!((got[i] - exp[i]).abs() <= 1e-2 * (1.0 + exp[i].abs()), "ab mismatch at {i}: {} vs {}", got[i], exp[i]);
    }
}

#[test]
fn gemm_backends_match_reference() {
    use fb_cuda::gemm::GemmBackend;
    let rt = CudaRuntime::new().unwrap();
    // Large K matters: a workgroup-barrier race only shows after many K tiles (the old
    // 16x16 kernel passed K <= 64 while being wrong at K = 512). Pseudo-random data so a
    // wrong tile cannot coincidentally produce the right sum.
    for &(m, n, k) in &[(64usize, 64, 64), (50, 37, 29), (130, 200, 520), (1, 1000, 777), (9, 64, 300), (256, 256, 1024)] {
        let a = rnd(m * k, 11);
        let b = rnd(k * n, 13);
        let mut exp = vec![0f32; m * n];
        cpu_gemm(m, n, k, 1.0, &a, &b, 0.0, &mut exp);
        for backend in [GemmBackend::Gpu, GemmBackend::Cpu] {
            rt.set_gemm_backend(backend);
            let da = rt.malloc(m * k * 4).unwrap();
            let db = rt.malloc(k * n * 4).unwrap();
            let dc = rt.malloc(m * n * 4).unwrap();
            rt.copy_to_device(da, &a).unwrap();
            rt.copy_to_device(db, &b).unwrap();
            rt.copy_to_device(dc, &vec![0f32; m * n]).unwrap();
            rt.sgemm_sync(m, n, k, 1.0, da, db, 0.0, dc).unwrap();
            let mut got = vec![0f32; m * n];
            rt.copy_from_device(&mut got, dc).unwrap();
            for i in 0..m * n {
                assert!(
                    (got[i] - exp[i]).abs() <= 1e-2 * (1.0 + exp[i].abs()),
                    "{backend:?} {m}x{n}x{k} at {i}: {} vs {}",
                    got[i],
                    exp[i]
                );
            }
            rt.free(da).unwrap();
            rt.free(db).unwrap();
            rt.free(dc).unwrap();
        }
    }
    rt.set_gemm_backend(GemmBackend::Auto);
}

#[test]
#[cfg(target_os = "macos")] // simdgroup matrices are an Apple-GPU Metal feature
fn simd_gemm_available_on_this_device() {
    // Informational on failure, not fatal elsewhere; on Apple Silicon it should be true.
    let rt = CudaRuntime::new().unwrap();
    assert!(rt.has_simd_gemm(), "simdgroup-matrix GEMM failed to compile on this device");
}

#[test]
fn cublas_sgemm_column_major_matches_cpu() {
    use fb_cuda::driver::*;
    use std::ffi::c_void;
    use std::ptr;

    assert_eq!(cuInit(0), CUDA_SUCCESS);
    let (m, n, k) = (16usize, 12usize, 20usize);
    // Column-major packed inputs: A[r + c*m], B[p + c*k].
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 5) as f32) * 0.2 - 0.4).collect();

    let mut handle: *mut c_void = ptr::null_mut();
    assert_eq!(cublasCreate_v2(&mut handle), CUBLAS_STATUS_SUCCESS);

    let (mut da, mut db, mut dc) = (0u64, 0u64, 0u64);
    assert_eq!(cuMemAlloc_v2(&mut da, m * k * 4), CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut db, k * n * 4), CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut dc, m * n * 4), CUDA_SUCCESS);
    assert_eq!(cuMemcpyHtoD_v2(da, a.as_ptr() as *const c_void, m * k * 4), CUDA_SUCCESS);
    assert_eq!(cuMemcpyHtoD_v2(db, b.as_ptr() as *const c_void, k * n * 4), CUDA_SUCCESS);
    let zero = vec![0f32; m * n];
    assert_eq!(cuMemcpyHtoD_v2(dc, zero.as_ptr() as *const c_void, m * n * 4), CUDA_SUCCESS);

    let (alpha, beta) = (1.0f32, 0.0f32);
    let st = cublasSgemm_v2(
        handle, 0, 0, m as i32, n as i32, k as i32,
        &alpha, da as *const f32, m as i32, db as *const f32, k as i32,
        &beta, dc as *mut f32, m as i32,
    );
    assert_eq!(st, CUBLAS_STATUS_SUCCESS, "cublasSgemm_v2 returned {st}");

    let mut got = vec![0f32; m * n];
    assert_eq!(cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, dc, m * n * 4), CUDA_SUCCESS);

    // CPU column-major reference.
    let mut exp = vec![0f32; m * n];
    for col in 0..n {
        for row in 0..m {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[row + p * m] * b[p + col * k];
            }
            exp[row + col * m] = acc;
        }
    }
    for i in 0..m * n {
        assert!(
            (got[i] - exp[i]).abs() <= 1e-2 * (1.0 + exp[i].abs()),
            "cublas mismatch at {i}: {} vs {}",
            got[i],
            exp[i]
        );
    }
    assert_eq!(cublasDestroy_v2(handle), CUBLAS_STATUS_SUCCESS);
}

#[test]
fn malloc_reuses_freed_buffer() {
    let rt = CudaRuntime::new().unwrap();
    let p1 = rt.malloc(4096).unwrap();
    rt.free(p1).unwrap();
    let p2 = rt.malloc(4096).unwrap(); // should reuse the pooled buffer
    assert_eq!(p1, p2, "pool should have handed back the same buffer address");
}
