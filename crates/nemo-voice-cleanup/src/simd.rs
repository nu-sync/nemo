//! ARM64 NEON fast math & small-GEMV kernels for DPDFNet2.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Fast NEON `exp(x)` on 4 lanes (`max_rel_err < 5e-7` over `[-87, 88]`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vexpq_f32_fast(x: float32x4_t) -> float32x4_t {
    unsafe {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.33654)), vdupq_n_f32(88.0));
        let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
        let ln2_hi = vdupq_n_f32(0.69314575);
        let ln2_lo = vdupq_n_f32(1.4286068e-6);

        let z = vmulq_f32(x, log2e);
        let n_f = vrndnq_f32(z);
        let n_i = vcvtq_s32_f32(n_f);

        // Cody-Waite range reduction: f = x - n * ln(2), |f| <= ln(2)/2.
        let f = vfmsq_f32(vfmsq_f32(x, n_f, ln2_hi), n_f, ln2_lo);

        // Degree-6 Taylor/Horner polynomial for exp(f) on [-0.3466, 0.3466].
        let mut p = vdupq_n_f32(0.0013888889);
        p = vfmaq_f32(vdupq_n_f32(0.008333334), p, f);
        p = vfmaq_f32(vdupq_n_f32(0.041666668), p, f);
        p = vfmaq_f32(vdupq_n_f32(0.16666667), p, f);
        p = vfmaq_f32(vdupq_n_f32(0.5), p, f);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, f);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, f);

        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n_i, vdupq_n_s32(127))));
        vmulq_f32(p, pow2n)
    }
}

/// Pipelined NEON 24-bit accurate `1.0 / b` (2 Newton-Raphson steps; avoids slow `vdivq_f32`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vrecipq_f32_fast(b: float32x4_t) -> float32x4_t {
    unsafe {
        let mut r = vrecpeq_f32(b);
        r = vmulq_f32(vrecpsq_f32(b, r), r);
        vmulq_f32(vrecpsq_f32(b, r), r)
    }
}

/// Fast NEON `sigmoid(x) = 1 / (1 + exp(-x))` on 4 lanes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vsigmoidq_f32_fast(x: float32x4_t) -> float32x4_t {
    unsafe {
        let one = vdupq_n_f32(1.0);
        let e = vexpq_f32_fast(vnegq_f32(x));
        vrecipq_f32_fast(vaddq_f32(one, e))
    }
}

/// Fast NEON `tanh(x)` on 4 lanes (`max_abs_err < 5e-7`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vtanhq_f32_fast(x: float32x4_t) -> float32x4_t {
    unsafe {
        let xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-9.0)), vdupq_n_f32(9.0));
        let e2x = vexpq_f32_fast(vaddq_f32(xc, xc));
        let one = vdupq_n_f32(1.0);
        vmulq_f32(vsubq_f32(e2x, one), vrecipq_f32_fast(vaddq_f32(e2x, one)))
    }
}

/// Vectorized `dst[i] = 1 / (1 + exp(-src[i]))`.
#[inline]
pub fn sigmoid_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        let mut i = 0;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            while i + 8 <= n {
                let v0 = vld1q_f32(sp.add(i));
                let v1 = vld1q_f32(sp.add(i + 4));
                vst1q_f32(dp.add(i), vsigmoidq_f32_fast(v0));
                vst1q_f32(dp.add(i + 4), vsigmoidq_f32_fast(v1));
                i += 8;
            }
            while i + 4 <= n {
                let v = vld1q_f32(sp.add(i));
                vst1q_f32(dp.add(i), vsigmoidq_f32_fast(v));
                i += 4;
            }
        }
        while i < n {
            dst[i] = 1.0 / (1.0 + (-src[i]).exp());
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] = 1.0 / (1.0 + (-src[i]).exp());
        }
    }
}

/// Vectorized `dst[i] = tanh(src[i])`.
#[inline]
pub fn tanh_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        let mut i = 0;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            while i + 8 <= n {
                let v0 = vld1q_f32(sp.add(i));
                let v1 = vld1q_f32(sp.add(i + 4));
                vst1q_f32(dp.add(i), vtanhq_f32_fast(v0));
                vst1q_f32(dp.add(i + 4), vtanhq_f32_fast(v1));
                i += 8;
            }
            while i + 4 <= n {
                let v = vld1q_f32(sp.add(i));
                vst1q_f32(dp.add(i), vtanhq_f32_fast(v));
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i].tanh();
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] = src[i].tanh();
        }
    }
}

/// Pack row-major `R[3H, H]` into tile layout `[3H/32, H, 32]` for 8-accumulator
/// column-streaming NEON GEMV with zero horizontal reductions.
pub fn pack_gru_r_tiles(r_mat: &[f32], h: usize) -> Vec<f32> {
    let h3 = 3 * h;
    assert!(h3.is_multiple_of(32));
    let tiles = h3 / 32;
    let mut packed = vec![0.0f32; h3 * h];
    for tile in 0..tiles {
        for k in 0..h {
            let dst_off = (tile * h + k) * 32;
            for j in 0..32 {
                packed[dst_off + j] = r_mat[(tile * 32 + j) * h + k];
            }
        }
    }
    packed
}

/// Fused single-timestep GRU update for `linear_before_reset == true`, `batch == 1`,
/// where `3*H` is a multiple of 32 (in DPDFNet2, `H = 64`, `3H = 192 = 6 * 32`):
/// - Computes `hr[0..3H] = R_packed @ h_prev[H]` via 8-accumulator column-streaming NEON FMAs.
/// - Computes fused `z`, `r`, `h_tilde`, and updates `h_prev` in-place using inline NEON `exp`/`tanh`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gru_step_lbr_neon_packed(
    h: usize,
    r_packed: &[f32],
    xw_t: &[f32],
    b_zr: &[f32],
    wb_n: &[f32],
    rb_n: &[f32],
    hr: &mut [f32],
    h_prev: &mut [f32],
) {
    let h3 = 3 * h;
    debug_assert!(h3.is_multiple_of(32) && h.is_multiple_of(4));
    debug_assert!(r_packed.len() >= h3 * h);
    debug_assert!(xw_t.len() >= h3);
    debug_assert!(b_zr.len() >= 2 * h);
    debug_assert!(wb_n.len() >= h && rb_n.len() >= h);
    debug_assert!(hr.len() >= h3 && h_prev.len() >= h);

    let tiles = h3 / 32;
    unsafe {
        let r_ptr = r_packed.as_ptr();
        let x_ptr = h_prev.as_ptr();
        let hr_ptr = hr.as_mut_ptr();

        // 8-accumulator column-streaming GEMV unrolled 4x in `k` via `vfmaq_laneq_f32`:
        // zero horizontal reductions, 100% sequential loads, 1 vector load of h_prev per 32 FMAs.
        for tile in 0..tiles {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut a4 = vdupq_n_f32(0.0);
            let mut a5 = vdupq_n_f32(0.0);
            let mut a6 = vdupq_n_f32(0.0);
            let mut a7 = vdupq_n_f32(0.0);
            let mut rp = r_ptr.add(tile * h * 32);

            let mut k = 0;
            while k + 4 <= h {
                let x4 = vld1q_f32(x_ptr.add(k));
                // k + 0
                a0 = vfmaq_laneq_f32::<0>(a0, vld1q_f32(rp), x4);
                a1 = vfmaq_laneq_f32::<0>(a1, vld1q_f32(rp.add(4)), x4);
                a2 = vfmaq_laneq_f32::<0>(a2, vld1q_f32(rp.add(8)), x4);
                a3 = vfmaq_laneq_f32::<0>(a3, vld1q_f32(rp.add(12)), x4);
                a4 = vfmaq_laneq_f32::<0>(a4, vld1q_f32(rp.add(16)), x4);
                a5 = vfmaq_laneq_f32::<0>(a5, vld1q_f32(rp.add(20)), x4);
                a6 = vfmaq_laneq_f32::<0>(a6, vld1q_f32(rp.add(24)), x4);
                a7 = vfmaq_laneq_f32::<0>(a7, vld1q_f32(rp.add(28)), x4);
                // k + 1
                let rp1 = rp.add(32);
                a0 = vfmaq_laneq_f32::<1>(a0, vld1q_f32(rp1), x4);
                a1 = vfmaq_laneq_f32::<1>(a1, vld1q_f32(rp1.add(4)), x4);
                a2 = vfmaq_laneq_f32::<1>(a2, vld1q_f32(rp1.add(8)), x4);
                a3 = vfmaq_laneq_f32::<1>(a3, vld1q_f32(rp1.add(12)), x4);
                a4 = vfmaq_laneq_f32::<1>(a4, vld1q_f32(rp1.add(16)), x4);
                a5 = vfmaq_laneq_f32::<1>(a5, vld1q_f32(rp1.add(20)), x4);
                a6 = vfmaq_laneq_f32::<1>(a6, vld1q_f32(rp1.add(24)), x4);
                a7 = vfmaq_laneq_f32::<1>(a7, vld1q_f32(rp1.add(28)), x4);
                // k + 2
                let rp2 = rp.add(64);
                a0 = vfmaq_laneq_f32::<2>(a0, vld1q_f32(rp2), x4);
                a1 = vfmaq_laneq_f32::<2>(a1, vld1q_f32(rp2.add(4)), x4);
                a2 = vfmaq_laneq_f32::<2>(a2, vld1q_f32(rp2.add(8)), x4);
                a3 = vfmaq_laneq_f32::<2>(a3, vld1q_f32(rp2.add(12)), x4);
                a4 = vfmaq_laneq_f32::<2>(a4, vld1q_f32(rp2.add(16)), x4);
                a5 = vfmaq_laneq_f32::<2>(a5, vld1q_f32(rp2.add(20)), x4);
                a6 = vfmaq_laneq_f32::<2>(a6, vld1q_f32(rp2.add(24)), x4);
                a7 = vfmaq_laneq_f32::<2>(a7, vld1q_f32(rp2.add(28)), x4);
                // k + 3
                let rp3 = rp.add(96);
                a0 = vfmaq_laneq_f32::<3>(a0, vld1q_f32(rp3), x4);
                a1 = vfmaq_laneq_f32::<3>(a1, vld1q_f32(rp3.add(4)), x4);
                a2 = vfmaq_laneq_f32::<3>(a2, vld1q_f32(rp3.add(8)), x4);
                a3 = vfmaq_laneq_f32::<3>(a3, vld1q_f32(rp3.add(12)), x4);
                a4 = vfmaq_laneq_f32::<3>(a4, vld1q_f32(rp3.add(16)), x4);
                a5 = vfmaq_laneq_f32::<3>(a5, vld1q_f32(rp3.add(20)), x4);
                a6 = vfmaq_laneq_f32::<3>(a6, vld1q_f32(rp3.add(24)), x4);
                a7 = vfmaq_laneq_f32::<3>(a7, vld1q_f32(rp3.add(28)), x4);

                rp = rp.add(128);
                k += 4;
            }
            let hp = hr_ptr.add(tile * 32);
            vst1q_f32(hp, a0);
            vst1q_f32(hp.add(4), a1);
            vst1q_f32(hp.add(8), a2);
            vst1q_f32(hp.add(12), a3);
            vst1q_f32(hp.add(16), a4);
            vst1q_f32(hp.add(20), a5);
            vst1q_f32(hp.add(24), a6);
            vst1q_f32(hp.add(28), a7);
        }

        // Fused gate activation + hidden state update (8 lanes at a time to saturate NEON pipes).
        let xw_ptr = xw_t.as_ptr();
        let bzr_ptr = b_zr.as_ptr();
        let wbn_ptr = wb_n.as_ptr();
        let rbn_ptr = rb_n.as_ptr();
        let hp_ptr = h_prev.as_mut_ptr();
        let one = vdupq_n_f32(1.0);

        let mut i = 0;
        while i + 8 <= h {
            let z_pre0 = vaddq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(i)), vld1q_f32(hr_ptr.add(i))),
                vld1q_f32(bzr_ptr.add(i)),
            );
            let z_pre1 = vaddq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(i + 4)), vld1q_f32(hr_ptr.add(i + 4))),
                vld1q_f32(bzr_ptr.add(i + 4)),
            );
            let r_pre0 = vaddq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(h + i)), vld1q_f32(hr_ptr.add(h + i))),
                vld1q_f32(bzr_ptr.add(h + i)),
            );
            let r_pre1 = vaddq_f32(
                vaddq_f32(
                    vld1q_f32(xw_ptr.add(h + i + 4)),
                    vld1q_f32(hr_ptr.add(h + i + 4)),
                ),
                vld1q_f32(bzr_ptr.add(h + i + 4)),
            );
            let z0 = vsigmoidq_f32_fast(z_pre0);
            let z1 = vsigmoidq_f32_fast(z_pre1);
            let r0 = vsigmoidq_f32_fast(r_pre0);
            let r1 = vsigmoidq_f32_fast(r_pre1);

            let n_rec0 = vaddq_f32(vld1q_f32(hr_ptr.add(2 * h + i)), vld1q_f32(rbn_ptr.add(i)));
            let n_rec1 = vaddq_f32(
                vld1q_f32(hr_ptr.add(2 * h + i + 4)),
                vld1q_f32(rbn_ptr.add(i + 4)),
            );
            let n_pre0 = vfmaq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(2 * h + i)), vld1q_f32(wbn_ptr.add(i))),
                r0,
                n_rec0,
            );
            let n_pre1 = vfmaq_f32(
                vaddq_f32(
                    vld1q_f32(xw_ptr.add(2 * h + i + 4)),
                    vld1q_f32(wbn_ptr.add(i + 4)),
                ),
                r1,
                n_rec1,
            );
            let ht0 = vtanhq_f32_fast(n_pre0);
            let ht1 = vtanhq_f32_fast(n_pre1);
            let hp0 = vld1q_f32(hp_ptr.add(i));
            let hp1 = vld1q_f32(hp_ptr.add(i + 4));
            vst1q_f32(
                hp_ptr.add(i),
                vfmaq_f32(vmulq_f32(vsubq_f32(one, z0), ht0), z0, hp0),
            );
            vst1q_f32(
                hp_ptr.add(i + 4),
                vfmaq_f32(vmulq_f32(vsubq_f32(one, z1), ht1), z1, hp1),
            );
            i += 8;
        }
        while i + 4 <= h {
            let z_pre = vaddq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(i)), vld1q_f32(hr_ptr.add(i))),
                vld1q_f32(bzr_ptr.add(i)),
            );
            let r_pre = vaddq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(h + i)), vld1q_f32(hr_ptr.add(h + i))),
                vld1q_f32(bzr_ptr.add(h + i)),
            );
            let z = vsigmoidq_f32_fast(z_pre);
            let r = vsigmoidq_f32_fast(r_pre);

            let n_rec = vaddq_f32(vld1q_f32(hr_ptr.add(2 * h + i)), vld1q_f32(rbn_ptr.add(i)));
            let n_pre = vfmaq_f32(
                vaddq_f32(vld1q_f32(xw_ptr.add(2 * h + i)), vld1q_f32(wbn_ptr.add(i))),
                r,
                n_rec,
            );
            let h_tilde = vtanhq_f32_fast(n_pre);
            let hp = vld1q_f32(hp_ptr.add(i));
            let h_new = vfmaq_f32(vmulq_f32(vsubq_f32(one, z), h_tilde), z, hp);
            vst1q_f32(hp_ptr.add(i), h_new);
            i += 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_sigmoid_and_tanh_accuracy() {
        let xs: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.1).collect();
        let mut sig = vec![0.0f32; xs.len()];
        let mut th = vec![0.0f32; xs.len()];
        sigmoid_slice(&xs, &mut sig);
        tanh_slice(&xs, &mut th);
        let mut max_sig = 0.0f32;
        let mut max_th = 0.0f32;
        for (i, &x) in xs.iter().enumerate() {
            let ref_s = 1.0 / (1.0 + (-x).exp());
            let ref_t = x.tanh();
            max_sig = max_sig.max((sig[i] - ref_s).abs());
            max_th = max_th.max((th[i] - ref_t).abs());
        }
        assert!(max_sig < 1e-6, "max_sig={max_sig}");
        assert!(max_th < 1e-6, "max_th={max_th}");
    }
}
