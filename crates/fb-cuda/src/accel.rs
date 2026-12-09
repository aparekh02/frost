//! ARM acceleration for the CPU path via Apple's **Accelerate** framework (vecLib BLAS),
//! which runs on the Apple Silicon **AMX matrix coprocessor**. Because the runtime's device
//! pointers are addresses of `StorageModeShared` buffers (unified memory), Accelerate reads
//! and writes the *same* bytes the GPU would — zero copy. This gives a fast CPU/AMX GEMM for
//! the sizes where a GPU dispatch's fixed overhead would dominate, so [`crate::gemm`] can
//! pick ARM-CPU for small matmuls and Metal for large ones.

/// True when the Accelerate (AMX) BLAS path is compiled in (Apple Silicon macOS).
pub const AVAILABLE: bool = cfg!(all(target_arch = "aarch64", target_os = "macos"));

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod imp {
    // CBLAS enums.
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn cblas_sgemm(
            order: i32,
            transa: i32,
            transb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    /// Row-major `C = alpha*A*B + beta*C` on the AMX units. A is m×k, B is k×n, C is m×n,
    /// all packed. Pointers are plain CPU-visible addresses (the unified-memory device ptrs).
    ///
    /// # Safety
    /// The three regions must be valid for the given dimensions.
    pub unsafe fn sgemm_rowmajor(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: *const f32,
        b: *const f32,
        beta: f32,
        c: *mut f32,
    ) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a,
            k as i32, // lda
            b,
            n as i32, // ldb
            beta,
            c,
            n as i32, // ldc
        );
    }
}

#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
mod imp {
    /// # Safety
    /// Never callable on this target (AVAILABLE is false); present only so the crate builds.
    pub unsafe fn sgemm_rowmajor(
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f32,
        _a: *const f32,
        _b: *const f32,
        _beta: f32,
        _c: *mut f32,
    ) {
        unreachable!("Accelerate BLAS is only available on Apple Silicon macOS");
    }
}

pub use imp::sgemm_rowmajor;
