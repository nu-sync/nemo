//! Exact incremental 48 kHz -> 16 kHz FIR decimation using macOS Accelerate `vDSP_desampD`.
//!
//! Emits immutable 16 kHz `f32` samples as soon as their 192-sample right FIR halo arrives,
//! guaranteeing bit-for-bit equality between chunked streaming and whole-buffer decimation.

use crate::taps::{CAPTURE_TAPS, DOWNSAMPLE, HALO};
use anyhow::{Result, ensure};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_desampD(a: *const f64, df: isize, f: *const f64, c: *mut f64, n: usize, p: usize);
    fn vDSP_vspdp(a: *const f32, ia: isize, c: *mut f64, ic: isize, n: usize);
    fn vDSP_vdpsp(a: *const f64, ia: isize, c: *mut f32, ic: isize, n: usize);
    fn vDSP_maxmgv(a: *const f32, ia: isize, c: *mut f32, n: usize);
}

#[inline]
fn max_abs_f32(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut peak = 0.0f32;
    // SAFETY: `samples` is a valid non-empty slice of `f32` elements.
    unsafe {
        vDSP_maxmgv(samples.as_ptr(), 1, &mut peak, samples.len());
    }
    peak
}

#[inline]
fn extend_f64_from_f32(dst: &mut Vec<f64>, samples: &[f32]) {
    if samples.is_empty() {
        return;
    }
    dst.reserve(samples.len());
    let old_len = dst.len();
    // SAFETY: `dst` has reserved capacity for `samples.len()` elements past `old_len`.
    unsafe {
        vDSP_vspdp(
            samples.as_ptr(),
            1,
            dst.as_mut_ptr().add(old_len),
            1,
            samples.len(),
        );
        dst.set_len(old_len + samples.len());
    }
}

#[inline]
fn decimate_block(
    buf: &[f64],
    start_idx: usize,
    count: usize,
    scratch_f64: &mut Vec<f64>,
    out: &mut Vec<f32>,
) {
    if count == 0 {
        return;
    }
    debug_assert!(start_idx + (count - 1) * DOWNSAMPLE + CAPTURE_TAPS.len() <= buf.len());
    scratch_f64.clear();
    scratch_f64.reserve(count);
    out.reserve(count);
    let out_old = out.len();
    // SAFETY:
    // - `buf[start_idx..]` holds at least `(count - 1) * DOWNSAMPLE + CAPTURE_TAPS.len()` elements.
    // - `scratch_f64` has reserved capacity for `count` `f64` outputs.
    // - `out` has reserved capacity for `count` `f32` outputs past `out_old`.
    unsafe {
        vDSP_desampD(
            buf.as_ptr().add(start_idx),
            DOWNSAMPLE as isize,
            CAPTURE_TAPS.as_ptr(),
            scratch_f64.as_mut_ptr(),
            count,
            CAPTURE_TAPS.len(),
        );
        scratch_f64.set_len(count);
        vDSP_vdpsp(
            scratch_f64.as_ptr(),
            1,
            out.as_mut_ptr().add(out_old),
            1,
            count,
        );
        out.set_len(out_old + count);
    }
}

pub enum StreamingResampler {
    PassThrough16k {
        emitted: usize,
        peak_abs: f32,
    },
    Decimate48k {
        /// Sliding f64 buffer starting at logical input index `buf_origin` (starts at -(HALO as isize)).
        buf: Vec<f64>,
        /// Reusable f64 scratch buffer for block `vDSP_desampD` outputs.
        out_f64: Vec<f64>,
        buf_origin: isize,
        total_in: usize,
        last_in: f64,
        next_out: usize,
        peak_abs: f32,
        finished: bool,
    },
    /// Streaming linear-interpolation fallback for non-48/16 kHz live microphones
    /// (e.g., 44.1 kHz USB interfaces or 24 kHz Bluetooth headsets).
    LinearArbitrary {
        step: f64,
        buf: Vec<f64>,
        buf_origin: usize,
        total_in: usize,
        next_out: usize,
        peak_abs: f32,
        finished: bool,
    },
}

impl StreamingResampler {
    pub fn new(sample_rate: u32) -> Result<Self> {
        match sample_rate {
            16_000 => Ok(Self::PassThrough16k {
                emitted: 0,
                peak_abs: 0.0,
            }),
            48_000 => Ok(Self::Decimate48k {
                buf: Vec::with_capacity(8192),
                out_f64: Vec::with_capacity(2048),
                buf_origin: -(HALO as isize),
                total_in: 0,
                last_in: 0.0,
                next_out: 0,
                peak_abs: 0.0,
                finished: false,
            }),
            other => {
                anyhow::bail!("unsupported input sample rate {other} Hz (expected 48000 or 16000)")
            }
        }
    }

    /// Construct a live-capture resampler: exact 385-tap vDSP FIR for 48 kHz, exact
    /// pass-through for 16 kHz, and streaming linear fallback for other valid rates.
    pub fn new_live(sample_rate: u32) -> Result<Self> {
        match sample_rate {
            16_000 | 48_000 => Self::new(sample_rate),
            8_000..=192_000 => Ok(Self::LinearArbitrary {
                step: f64::from(sample_rate) / 16_000.0,
                buf: Vec::with_capacity(4096),
                buf_origin: 0,
                total_in: 0,
                next_out: 0,
                peak_abs: 0.0,
                finished: false,
            }),
            other => anyhow::bail!("unsupported live input sample rate {other} Hz"),
        }
    }

    pub fn peak_abs(&self) -> f32 {
        match self {
            Self::PassThrough16k { peak_abs, .. }
            | Self::Decimate48k { peak_abs, .. }
            | Self::LinearArbitrary { peak_abs, .. } => *peak_abs,
        }
    }

    pub fn emitted_16k(&self) -> usize {
        match self {
            Self::PassThrough16k { emitted, .. } => *emitted,
            Self::Decimate48k { next_out, .. } | Self::LinearArbitrary { next_out, .. } => {
                *next_out
            }
        }
    }

    /// Push live mono `f32` samples in `[-1.0, 1.0]` and append all newly finalized
    /// 16 kHz `f32` outputs into `out`.
    pub fn push_f32(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        match self {
            Self::PassThrough16k { emitted, peak_abs } => {
                let chunk_peak = max_abs_f32(samples);
                if chunk_peak > *peak_abs {
                    *peak_abs = chunk_peak;
                }
                out.extend_from_slice(samples);
                *emitted += samples.len();
                Ok(())
            }
            Self::Decimate48k {
                buf,
                out_f64,
                buf_origin,
                total_in,
                last_in,
                next_out,
                peak_abs,
                finished,
            } => {
                ensure!(!*finished, "cannot push samples after finish()");
                if *total_in == 0 {
                    buf.resize(HALO, f64::from(samples[0]));
                    *buf_origin = -(HALO as isize);
                }
                let chunk_peak = max_abs_f32(samples);
                if chunk_peak > *peak_abs {
                    *peak_abs = chunk_peak;
                }
                extend_f64_from_f32(buf, samples);
                *last_in = f64::from(*samples.last().unwrap());
                *total_in += samples.len();

                // Emit every output k whose right halo 3*k + HALO < total_in in one vDSP block call.
                let ready_end = total_in.saturating_sub(HALO + 1);
                if *total_in > HALO {
                    let max_k = ready_end / DOWNSAMPLE;
                    if max_k >= *next_out {
                        let count = max_k - *next_out + 1;
                        let start = (*next_out * DOWNSAMPLE) as isize - HALO as isize - *buf_origin;
                        decimate_block(buf, start as usize, count, out_f64, out);
                        *next_out += count;
                    }
                }

                // Compact consumed prefix periodically so memory stays O(1).
                let needed_logical = (*next_out * DOWNSAMPLE) as isize - HALO as isize;
                let drop = (needed_logical - *buf_origin).max(0) as usize;
                if drop >= 4096 {
                    buf.drain(..drop);
                    *buf_origin += drop as isize;
                }
                Ok(())
            }
            Self::LinearArbitrary { .. } => {
                self.push_iter(samples.len(), samples.iter().map(|&s| f64::from(s)), out)
            }
        }
    }

    /// Push raw PCM16 samples scaled by `scale` (32768.0 for Recording, 32767.0 for CapturedWav)
    /// and append all newly finalized 16 kHz `f32` outputs into `out`.
    pub fn push_i16(&mut self, samples: &[i16], scale: f64, out: &mut Vec<f32>) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        self.push_iter(
            samples.len(),
            samples.iter().map(|&s| f64::from(s) / scale),
            out,
        )
    }

    fn push_iter(
        &mut self,
        len: usize,
        mut iter: impl Iterator<Item = f64>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::PassThrough16k { emitted, peak_abs } => {
                out.reserve(len);
                for v in iter {
                    let vf = v as f32;
                    let a = vf.abs();
                    if a > *peak_abs {
                        *peak_abs = a;
                    }
                    out.push(vf);
                }
                *emitted += len;
                Ok(())
            }
            Self::Decimate48k {
                buf,
                out_f64,
                buf_origin,
                total_in,
                last_in,
                next_out,
                peak_abs,
                finished,
            } => {
                ensure!(!*finished, "cannot push samples after finish()");
                let Some(first) = iter.next() else {
                    return Ok(());
                };
                if *total_in == 0 {
                    buf.resize(HALO, first);
                    *buf_origin = -(HALO as isize);
                }
                buf.reserve(len);
                for v in std::iter::once(first).chain(iter) {
                    let a = (v as f32).abs();
                    if a > *peak_abs {
                        *peak_abs = a;
                    }
                    buf.push(v);
                    *last_in = v;
                }
                *total_in += len;

                // Emit every output k whose right halo 3*k + HALO < total_in in one vDSP block call.
                let ready_end = total_in.saturating_sub(HALO + 1);
                if *total_in > HALO {
                    let max_k = ready_end / DOWNSAMPLE;
                    if max_k >= *next_out {
                        let count = max_k - *next_out + 1;
                        let start = (*next_out * DOWNSAMPLE) as isize - HALO as isize - *buf_origin;
                        decimate_block(buf, start as usize, count, out_f64, out);
                        *next_out += count;
                    }
                }

                // Compact consumed prefix periodically so memory stays O(1).
                let needed_logical = (*next_out * DOWNSAMPLE) as isize - HALO as isize;
                let drop = (needed_logical - *buf_origin).max(0) as usize;
                if drop >= 4096 {
                    buf.drain(..drop);
                    *buf_origin += drop as isize;
                }
                Ok(())
            }
            Self::LinearArbitrary {
                step,
                buf,
                buf_origin,
                total_in,
                next_out,
                peak_abs,
                finished,
            } => {
                ensure!(!*finished, "cannot push samples after finish()");
                buf.reserve(len);
                for v in iter {
                    let a = (v as f32).abs();
                    if a > *peak_abs {
                        *peak_abs = a;
                    }
                    buf.push(v);
                }
                *total_in += len;

                while ((*next_out as f64) * *step).floor() as usize + 1 < *total_in {
                    let pos = (*next_out as f64) * *step;
                    let idx0 = pos.floor() as usize;
                    let frac = pos - idx0 as f64;
                    let rel = idx0 - *buf_origin;
                    let s0 = buf[rel];
                    let s1 = buf[rel + 1];
                    out.push((s0 + (s1 - s0) * frac) as f32);
                    *next_out += 1;
                }

                let needed = ((*next_out as f64) * *step).floor() as usize;
                let drop = needed.saturating_sub(*buf_origin);
                if drop >= 4096 {
                    buf.drain(..drop);
                    *buf_origin += drop;
                }
                Ok(())
            }
        }
    }

    /// Flush the final right-edge-padded 16 kHz samples at Stop.
    pub fn finish(&mut self, out: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::PassThrough16k { .. } => Ok(()),
            Self::Decimate48k {
                buf,
                out_f64,
                buf_origin,
                total_in,
                last_in,
                next_out,
                finished,
                ..
            } => {
                ensure!(!*finished, "finish() called twice");
                *finished = true;
                if *total_in == 0 {
                    return Ok(());
                }
                let target_out = (*total_in).div_ceil(DOWNSAMPLE);
                let needed_end = ((target_out - 1) * DOWNSAMPLE + HALO + 1) as isize;
                let current_end = *buf_origin + buf.len() as isize;
                if needed_end > current_end {
                    buf.resize(buf.len() + (needed_end - current_end) as usize, *last_in);
                }
                let count = target_out.saturating_sub(*next_out);
                if count > 0 {
                    let start = (*next_out * DOWNSAMPLE) as isize - HALO as isize - *buf_origin;
                    decimate_block(buf, start as usize, count, out_f64, out);
                    *next_out = target_out;
                }
                Ok(())
            }
            Self::LinearArbitrary {
                step,
                buf,
                buf_origin,
                total_in,
                next_out,
                finished,
                ..
            } => {
                ensure!(!*finished, "finish() called twice");
                *finished = true;
                if *total_in == 0 {
                    return Ok(());
                }
                let target_out = ((*total_in as f64) / *step).ceil() as usize;
                out.reserve(target_out.saturating_sub(*next_out));
                while *next_out < target_out {
                    let pos = (*next_out as f64) * *step;
                    let idx0 = (pos.floor() as usize).min(*total_in - 1);
                    let idx1 = (idx0 + 1).min(*total_in - 1);
                    let frac = pos - pos.floor();
                    let s0 = buf[idx0 - *buf_origin];
                    let s1 = buf[idx1 - *buf_origin];
                    out.push((s0 + (s1 - s0) * frac) as f32);
                    *next_out += 1;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_48k(n: usize) -> Vec<i16> {
        (0..n)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                let v = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f64::consts::PI * 1320.0 * t).cos();
                (v * 30_000.0).round() as i16
            })
            .collect()
    }

    #[test]
    fn chunked_streaming_matches_whole_buffer_bit_for_bit() {
        let pcm = synthetic_48k(48_000 * 3 + 173); // 3.0036 s (non-multiple of 3)

        let mut whole_r = StreamingResampler::new(48_000).unwrap();
        let mut whole = Vec::new();
        whole_r.push_i16(&pcm, 32_768.0, &mut whole).unwrap();
        whole_r.finish(&mut whole).unwrap();

        for chunk_size in [1, 17, 480, 2400, 7777] {
            let mut stream_r = StreamingResampler::new(48_000).unwrap();
            let mut streamed = Vec::new();
            for chunk in pcm.chunks(chunk_size) {
                stream_r.push_i16(chunk, 32_768.0, &mut streamed).unwrap();
            }
            stream_r.finish(&mut streamed).unwrap();
            assert_eq!(whole.len(), streamed.len(), "chunk_size={chunk_size}");
            assert!(
                whole
                    .iter()
                    .zip(streamed.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "mismatch at chunk_size={chunk_size}"
            );
        }
    }

    #[test]
    fn short_clip_shorter_than_halo_works() {
        let pcm = synthetic_48k(50);
        let mut r = StreamingResampler::new(48_000).unwrap();
        let mut out = Vec::new();
        r.push_i16(&pcm, 32_768.0, &mut out).unwrap();
        assert!(out.is_empty());
        r.finish(&mut out).unwrap();
        assert_eq!(out.len(), 50usize.div_ceil(3));
    }

    #[test]
    fn dc_signal_preserves_unity_gain() {
        let pcm = vec![16_384i16; 48_000];
        let mut r = StreamingResampler::new(48_000).unwrap();
        let mut out = Vec::new();
        r.push_i16(&pcm, 32_768.0, &mut out).unwrap();
        r.finish(&mut out).unwrap();
        assert_eq!(out.len(), 16_000);
        for &v in &out {
            assert!((v - 0.5).abs() < 1e-4, "expected ~0.5, got {v}");
        }
    }

    #[test]
    fn push_f32_matches_push_i16_bit_for_bit_at_48k() {
        let pcm = synthetic_48k(48_000 + 211);
        let f32_samples: Vec<f32> = pcm
            .iter()
            .map(|&s| (f64::from(s) / 32_768.0) as f32)
            .collect();

        let mut r_i16 = StreamingResampler::new(48_000).unwrap();
        let mut out_i16 = Vec::new();
        r_i16.push_i16(&pcm, 32_768.0, &mut out_i16).unwrap();
        r_i16.finish(&mut out_i16).unwrap();

        let mut r_f32 = StreamingResampler::new_live(48_000).unwrap();
        let mut out_f32 = Vec::new();
        for chunk in f32_samples.chunks(960) {
            r_f32.push_f32(chunk, &mut out_f32).unwrap();
        }
        r_f32.finish(&mut out_f32).unwrap();

        assert_eq!(out_i16.len(), out_f32.len());
        assert!(
            out_i16
                .iter()
                .zip(out_f32.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "push_f32 diverged from push_i16 on 48 kHz vDSP FIR path"
        );
    }

    #[test]
    fn live_arbitrary_rate_44100_resamples_cleanly() {
        let samples = vec![0.25f32; 44_100];
        let mut r = StreamingResampler::new_live(44_100).unwrap();
        let mut out = Vec::new();
        for chunk in samples.chunks(512) {
            r.push_f32(chunk, &mut out).unwrap();
        }
        r.finish(&mut out).unwrap();
        assert_eq!(out.len(), 16_000);
        assert!((r.peak_abs() - 0.25).abs() < 1e-6);
        for &v in &out {
            assert!((v - 0.25).abs() < 1e-5, "expected ~0.25, got {v}");
        }
    }

    #[test]
    fn vdsp_desamp_matches_dotpr_reference_within_one_ulp() {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn vDSP_dotprD(
                a: *const f64,
                ia: isize,
                b: *const f64,
                ib: isize,
                c: *mut f64,
                n: usize,
            );
        }

        let pcm = synthetic_48k(48_000 * 2 + 521);
        let f32_samples: Vec<f32> = pcm
            .iter()
            .map(|&s| (f64::from(s) / 32_768.0) as f32)
            .collect();

        // Build padded reference input matching edge-replicated halo.
        let mut padded = Vec::with_capacity(HALO + f32_samples.len() + HALO + DOWNSAMPLE);
        padded.resize(HALO, f64::from(f32_samples[0]));
        padded.extend(f32_samples.iter().map(|&s| f64::from(s)));
        let target_out = f32_samples.len().div_ceil(DOWNSAMPLE);
        let needed_len = (target_out - 1) * DOWNSAMPLE + CAPTURE_TAPS.len();
        if padded.len() < needed_len {
            padded.resize(needed_len, f64::from(*f32_samples.last().unwrap()));
        }

        let mut reference = Vec::with_capacity(target_out);
        for k in 0..target_out {
            let mut sum = 0.0f64;
            unsafe {
                vDSP_dotprD(
                    padded.as_ptr().add(k * DOWNSAMPLE),
                    1,
                    CAPTURE_TAPS.as_ptr(),
                    1,
                    &mut sum,
                    CAPTURE_TAPS.len(),
                );
            }
            reference.push(sum as f32);
        }

        let mut r = StreamingResampler::new_live(48_000).unwrap();
        let mut actual = Vec::new();
        for chunk in f32_samples.chunks(480) {
            r.push_f32(chunk, &mut actual).unwrap();
        }
        r.finish(&mut actual).unwrap();

        assert_eq!(actual.len(), reference.len());
        let mut max_ulp = 0u32;
        for (idx, (&a, &b)) in actual.iter().zip(reference.iter()).enumerate() {
            let ulp = a.to_bits().abs_diff(b.to_bits());
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            assert!(
                ulp <= 1,
                "vDSP_desampD diverged from vDSP_dotprD at sample {idx}: actual={a} ref={b} ulp={ulp}"
            );
        }
        // Verify peak tracking matches scalar abs max exactly.
        let expected_peak = f32_samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert_eq!(r.peak_abs().to_bits(), expected_peak.to_bits());
        assert!(max_ulp <= 1);
    }
}
