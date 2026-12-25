//! Minimal Apple Accelerate FFI bindings (`cblas_sgemm`, `cblas_sgemv`, `vDSP_DFT_zrop`).

use std::ffi::c_void;

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

const VDSP_DFT_FORWARD: i32 = 1;
const VDSP_DFT_INVERSE: i32 = -1;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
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

    fn cblas_sgemv(
        order: i32,
        trans_a: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );

    fn vDSP_DFT_zrop_CreateSetup(
        previous: *mut c_void,
        length: usize,
        direction: i32,
    ) -> *mut c_void;

    fn vDSP_DFT_Execute(
        setup: *mut c_void,
        ir: *const f32,
        ii: *const f32,
        or: *mut f32,
        oi: *mut f32,
    );

    fn vDSP_DFT_DestroySetup(setup: *mut c_void);

    fn vvexpf(out: *mut f32, inp: *const f32, n: *const i32);
    fn vvtanhf(out: *mut f32, inp: *const f32, n: *const i32);
    fn vvlogf(out: *mut f32, inp: *const f32, n: *const i32);
    fn vDSP_mtrans(a: *const f32, ia: isize, c: *mut f32, ic: isize, m: usize, n: usize);
}

#[inline]
pub fn vlogf(inp: &[f32], out: &mut [f32]) {
    let n = inp.len().min(out.len()) as i32;
    if n <= 0 {
        return;
    }
    // SAFETY: slice lengths verified >= n.
    unsafe { vvlogf(out.as_mut_ptr(), inp.as_ptr(), &n) };
}

/// 2D matrix transpose: `src` is `rows x cols`, `dst` is `cols x rows`.
#[inline]
pub fn mtrans(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    if rows == 0 || cols == 0 {
        return;
    }
    debug_assert!(src.len() >= rows * cols);
    debug_assert!(dst.len() >= rows * cols);
    // vDSP_mtrans(A, 1, C, 1, M=cols, N=rows) transposes N x M (rows x cols) into M x N (cols x rows).
    unsafe {
        vDSP_mtrans(src.as_ptr(), 1, dst.as_mut_ptr(), 1, cols, rows);
    }
}

#[inline]
pub fn vexpf(inp: &[f32], out: &mut [f32]) {
    let n = inp.len().min(out.len()) as i32;
    if n <= 0 {
        return;
    }
    // SAFETY: slice lengths verified >= n.
    unsafe { vvexpf(out.as_mut_ptr(), inp.as_ptr(), &n) };
}

#[inline]
pub fn vtanhf(inp: &[f32], out: &mut [f32]) {
    let n = inp.len().min(out.len()) as i32;
    if n <= 0 {
        return;
    }
    // SAFETY: slice lengths verified >= n.
    unsafe { vvtanhf(out.as_mut_ptr(), inp.as_ptr(), &n) };
}

/// Row-major `C = alpha * op(A) * op(B) + beta * C`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
    let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
    debug_assert!(a.len() >= (if trans_a { k } else { m }) * lda);
    debug_assert!(b.len() >= (if trans_b { n } else { k }) * ldb);
    debug_assert!(c.len() >= m * ldc);
    // SAFETY: slice bounds checked above; row-major CBLAS signature matches Accelerate.
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// Row-major `y = alpha * A * x + beta * y`, where `A` is `m x n`.
#[inline]
pub fn sgemv(m: usize, n: usize, alpha: f32, a: &[f32], x: &[f32], beta: f32, y: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(a.len() >= m * n);
    debug_assert!(x.len() >= n);
    debug_assert!(y.len() >= m);
    // SAFETY: slice bounds checked above; row-major CBLAS signature matches Accelerate.
    unsafe {
        cblas_sgemv(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            m as i32,
            n as i32,
            alpha,
            a.as_ptr(),
            n as i32,
            x.as_ptr(),
            1,
            beta,
            y.as_mut_ptr(),
            1,
        );
    }
}

/// Out-of-place real-to-complex / complex-to-real DFT using Apple vDSP.
/// Supports `n = 960 = 15 * 2^6` natively.
pub struct RealDft {
    n: usize,
    fwd: *mut c_void,
    inv: *mut c_void,
    in_r: Vec<f32>,
    in_i: Vec<f32>,
    out_r: Vec<f32>,
    out_i: Vec<f32>,
}

// SAFETY: vDSP_DFT_Setup handles are immutable once created and owned exclusively by RealDft.
unsafe impl Send for RealDft {}

impl RealDft {
    pub fn new(n: usize) -> Option<Self> {
        assert!(n.is_multiple_of(2) && n > 0);
        // SAFETY: vDSP_DFT_zrop_CreateSetup returns null if `n` is unsupported.
        let fwd = unsafe { vDSP_DFT_zrop_CreateSetup(std::ptr::null_mut(), n, VDSP_DFT_FORWARD) };
        if fwd.is_null() {
            return None;
        }
        let inv = unsafe { vDSP_DFT_zrop_CreateSetup(fwd, n, VDSP_DFT_INVERSE) };
        if inv.is_null() {
            unsafe { vDSP_DFT_DestroySetup(fwd) };
            return None;
        }
        let half = n / 2;
        Some(Self {
            n,
            fwd,
            inv,
            in_r: vec![0.0; half],
            in_i: vec![0.0; half],
            out_r: vec![0.0; half],
            out_i: vec![0.0; half],
        })
    }

    /// Forward unnormalized real FFT: `time[n]` -> interleaved `(re, im)` of length `(n/2 + 1) * 2`.
    pub fn forward(&mut self, time: &[f32], freq: &mut [f32]) {
        let half = self.n / 2;
        debug_assert_eq!(time.len(), self.n);
        debug_assert_eq!(freq.len(), (half + 1) * 2);

        for k in 0..half {
            self.in_r[k] = time[2 * k];
            self.in_i[k] = time[2 * k + 1];
        }
        // SAFETY: buffers are distinct and sized to `half = n/2`.
        unsafe {
            vDSP_DFT_Execute(
                self.fwd,
                self.in_r.as_ptr(),
                self.in_i.as_ptr(),
                self.out_r.as_mut_ptr(),
                self.out_i.as_mut_ptr(),
            );
        }
        // vDSP_DFT_zrop forward scales by 2.0 and packs DC in out_r[0], Nyquist in out_i[0].
        freq[0] = 0.5 * self.out_r[0];
        freq[1] = 0.0;
        freq[half * 2] = 0.5 * self.out_i[0];
        freq[half * 2 + 1] = 0.0;
        for k in 1..half {
            freq[2 * k] = 0.5 * self.out_r[k];
            freq[2 * k + 1] = 0.5 * self.out_i[k];
        }
    }

    /// Inverse real FFT (`1/N` normalized): interleaved `(re, im)` of length `(n/2 + 1) * 2` -> `time[n]`.
    pub fn inverse(&mut self, freq: &[f32], time: &mut [f32]) {
        let half = self.n / 2;
        debug_assert_eq!(freq.len(), (half + 1) * 2);
        debug_assert_eq!(time.len(), self.n);

        // Pack DC in in_r[0], Nyquist in in_i[0].
        self.in_r[0] = freq[0];
        self.in_i[0] = freq[half * 2];
        for k in 1..half {
            self.in_r[k] = freq[2 * k];
            self.in_i[k] = freq[2 * k + 1];
        }
        // SAFETY: buffers are distinct and sized to `half = n/2`.
        unsafe {
            vDSP_DFT_Execute(
                self.inv,
                self.in_r.as_ptr(),
                self.in_i.as_ptr(),
                self.out_r.as_mut_ptr(),
                self.out_i.as_mut_ptr(),
            );
        }
        // vDSP_DFT_zrop inverse produces `N * x` (when given unscaled standard rfft bins).
        let scale = 1.0 / (self.n as f32);
        for k in 0..half {
            time[2 * k] = self.out_r[k] * scale;
            time[2 * k + 1] = self.out_i[k] * scale;
        }
    }
}

impl Drop for RealDft {
    fn drop(&mut self) {
        // SAFETY: both setups were created by vDSP_DFT_zrop_CreateSetup and are destroyed once.
        unsafe {
            vDSP_DFT_DestroySetup(self.inv);
            vDSP_DFT_DestroySetup(self.fwd);
        }
    }
}
