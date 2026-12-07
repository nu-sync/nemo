//! Exact incremental 48 kHz -> 16 kHz FIR decimation using macOS Accelerate `vDSP_dotprD`.
//!
//! Emits immutable 16 kHz `f32` samples as soon as their 192-sample right FIR halo arrives,
//! guaranteeing bit-for-bit equality between chunked streaming and whole-buffer decimation.

use crate::taps::{CAPTURE_TAPS, DOWNSAMPLE, HALO};
use anyhow::{Result, ensure};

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

#[inline]
fn dot_385(window: &[f64]) -> f32 {
    debug_assert_eq!(window.len(), CAPTURE_TAPS.len());
    let mut sum = 0.0f64;
    unsafe {
        vDSP_dotprD(
            window.as_ptr(),
            1,
            CAPTURE_TAPS.as_ptr(),
            1,
            &mut sum,
            CAPTURE_TAPS.len(),
        );
    }
    sum as f32
}

pub enum StreamingResampler {
    PassThrough16k {
        emitted: usize,
        peak_abs: f32,
    },
    Decimate48k {
        /// Sliding f64 buffer starting at logical input index `buf_origin` (starts at -(HALO as isize)).
        buf: Vec<f64>,
        buf_origin: isize,
        total_in: usize,
        last_in: f64,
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
                buf_origin: -(HALO as isize),
                total_in: 0,
                last_in: 0.0,
                next_out: 0,
                peak_abs: 0.0,
                finished: false,
            }),
            other => anyhow::bail!("unsupported input sample rate {other} Hz (expected 48000 or 16000)"),
        }
    }

    pub fn peak_abs(&self) -> f32 {
        match self {
            Self::PassThrough16k { peak_abs, .. } | Self::Decimate48k { peak_abs, .. } => {
                *peak_abs
            }
        }
    }

    pub fn emitted_16k(&self) -> usize {
        match self {
            Self::PassThrough16k { emitted, .. } => *emitted,
            Self::Decimate48k { next_out, .. } => *next_out,
        }
    }

    /// Push raw PCM16 samples scaled by `scale` (32768.0 for Recording, 32767.0 for CapturedWav)
    /// and append all newly finalized 16 kHz `f32` outputs into `out`.
    pub fn push_i16(&mut self, samples: &[i16], scale: f64, out: &mut Vec<f32>) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        match self {
            Self::PassThrough16k { emitted, peak_abs } => {
                out.reserve(samples.len());
                for &s in samples {
                    let v = (f64::from(s) / scale) as f32;
                    let a = v.abs();
                    if a > *peak_abs {
                        *peak_abs = a;
                    }
                    out.push(v);
                }
                *emitted += samples.len();
                Ok(())
            }
            Self::Decimate48k {
                buf,
                buf_origin,
                total_in,
                last_in,
                next_out,
                peak_abs,
                finished,
            } => {
                ensure!(!*finished, "cannot push samples after finish()");
                if *total_in == 0 {
                    let first = f64::from(samples[0]) / scale;
                    buf.resize(HALO, first);
                    *buf_origin = -(HALO as isize);
                }
                buf.reserve(samples.len());
                for &s in samples {
                    let v = f64::from(s) / scale;
                    let a = (v as f32).abs();
                    if a > *peak_abs {
                        *peak_abs = a;
                    }
                    buf.push(v);
                    *last_in = v;
                }
                *total_in += samples.len();

                // Emit every output k whose right halo 3*k + HALO < total_in.
                let ready_end = total_in.saturating_sub(HALO + 1);
                if *total_in > HALO {
                    let max_k = ready_end / DOWNSAMPLE;
                    if max_k >= *next_out {
                        out.reserve(max_k - *next_out + 1);
                        while *next_out <= max_k {
                            let start = (*next_out * DOWNSAMPLE) as isize - HALO as isize - *buf_origin;
                            let idx = start as usize;
                            out.push(dot_385(&buf[idx..idx + CAPTURE_TAPS.len()]));
                            *next_out += 1;
                        }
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
        }
    }

    /// Flush the final right-edge-padded 16 kHz samples at Stop.
    pub fn finish(&mut self, out: &mut Vec<f32>) -> Result<()> {
        match self {
            Self::PassThrough16k { .. } => Ok(()),
            Self::Decimate48k {
                buf,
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
                out.reserve(target_out.saturating_sub(*next_out));
                while *next_out < target_out {
                    let start = (*next_out * DOWNSAMPLE) as isize - HALO as isize - *buf_origin;
                    let idx = start as usize;
                    out.push(dot_385(&buf[idx..idx + CAPTURE_TAPS.len()]));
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
}
