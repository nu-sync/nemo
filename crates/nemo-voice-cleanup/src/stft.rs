//! Streaming Vorbis-windowed STFT / iSTFT for DPDFNet2 48 kHz HR (`n_fft=960`, `hop=480`).

use crate::accelerate::RealDft;
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI};

pub const N_FFT: usize = 960;
pub const HOP: usize = 480;
pub const FREQ_BINS: usize = N_FFT / 2 + 1; // 481

/// Vorbis window: `sin(pi/2 * sin^2(pi * (n + 0.5) / N))`.
/// Satisfies exact COLA (`w[n]^2 + w[n + N/2]^2 == 1.0`).
pub fn vorbis_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let s = (PI * (i as f64 + 0.5) / n as f64).sin();
            (FRAC_PI_2 * s * s).sin() as f32
        })
        .collect()
}

pub struct StreamingStft {
    dft: RealDft,
    window: Vec<f32>,
    in_buf: VecDeque<f32>,
    ola_buf: [f32; HOP],
    frame_time: [f32; N_FFT],
    frame_spec: [f32; FREQ_BINS * 2],
    spec_out: [f32; FREQ_BINS * 2],
    has_prev_frame: bool,
    started: bool,
    total_input: usize,
    total_emitted: usize,
}

impl StreamingStft {
    pub fn new() -> Result<Self> {
        let dft = RealDft::new(N_FFT).context("Failed to initialize vDSP 960-pt real DFT")?;
        Ok(Self {
            dft,
            window: vorbis_window(N_FFT),
            in_buf: VecDeque::with_capacity(N_FFT * 4),
            ola_buf: [0.0; HOP],
            frame_time: [0.0; N_FFT],
            frame_spec: [0.0; FREQ_BINS * 2],
            spec_out: [0.0; FREQ_BINS * 2],
            has_prev_frame: false,
            started: false,
            total_input: 0,
            total_emitted: 0,
        })
    }

    pub fn reset(&mut self) {
        self.in_buf.clear();
        self.ola_buf.fill(0.0);
        self.has_prev_frame = false;
        self.started = false;
        self.total_input = 0;
        self.total_emitted = 0;
    }

    /// Push input samples and process all complete STFT frames through `run_frame`.
    pub fn push_and_process<F>(
        &mut self,
        input: &[f32],
        end: bool,
        out: &mut Vec<f32>,
        mut run_frame: F,
    ) -> Result<()>
    where
        F: FnMut(&[f32; FREQ_BINS * 2], &mut [f32; FREQ_BINS * 2]) -> Result<()>,
    {
        if !input.is_empty() {
            if !self.started {
                // center=1 left pad of N_FFT / 2 = 480 zeros (matches online causal streaming).
                // Note: we will verify zero vs reflect left-pad against sherpa-onnx in integration tests!
                self.in_buf.extend(std::iter::repeat_n(0.0f32, HOP));
                self.started = true;
            }
            self.in_buf.extend(input.iter().copied());
            self.total_input += input.len();
        }

        while self.in_buf.len() >= N_FFT {
            self.process_one_frame(out, &mut run_frame)?;
        }

        if end && self.total_input > self.total_emitted {
            // Pad right side with zeros until we have emitted all `total_input` samples.
            let remaining = self.total_input - self.total_emitted;
            let mut flush_out = Vec::with_capacity(remaining + HOP);
            while flush_out.len() < remaining {
                while self.in_buf.len() < N_FFT {
                    self.in_buf.push_back(0.0);
                }
                self.process_one_frame(&mut flush_out, &mut run_frame)?;
            }
            out.extend_from_slice(&flush_out[..remaining]);
            self.total_emitted += remaining;
        }

        Ok(())
    }

    fn process_one_frame<F>(&mut self, out: &mut Vec<f32>, run_frame: &mut F) -> Result<()>
    where
        F: FnMut(&[f32; FREQ_BINS * 2], &mut [f32; FREQ_BINS * 2]) -> Result<()>,
    {
        for i in 0..N_FFT {
            self.frame_time[i] = self.in_buf[i] * self.window[i];
        }
        self.in_buf.drain(..HOP);

        self.dft.forward(&self.frame_time, &mut self.frame_spec);
        run_frame(&self.frame_spec, &mut self.spec_out)?;
        self.dft.inverse(&self.spec_out, &mut self.frame_time);

        for i in 0..N_FFT {
            self.frame_time[i] *= self.window[i];
        }

        if self.has_prev_frame {
            out.reserve(HOP);
            for i in 0..HOP {
                out.push(self.ola_buf[i] + self.frame_time[i]);
            }
            self.total_emitted += HOP;
        } else {
            self.has_prev_frame = true;
        }
        self.ola_buf.copy_from_slice(&self.frame_time[HOP..N_FFT]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vdsp_dft_matches_naive_dft_and_roundtrips() {
        let mut dft = RealDft::new(N_FFT).unwrap();
        let mut time = [0.0f32; N_FFT];
        for (i, x) in time.iter_mut().enumerate() {
            *x = (0.13 * i as f32).sin() + 0.5 * (0.71 * i as f32).cos() + 0.2;
        }
        let mut freq = [0.0f32; FREQ_BINS * 2];
        dft.forward(&time, &mut freq);

        // Spot-check bins 0, 1, 7, 123, 480 against naive DFT.
        for &k in &[0usize, 1, 7, 123, 480] {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &x) in time.iter().enumerate() {
                let angle = -2.0 * PI * (k as f64) * (n as f64) / (N_FFT as f64);
                re += (x as f64) * angle.cos();
                im += (x as f64) * angle.sin();
            }
            let diff_re = (freq[2 * k] as f64 - re).abs();
            let diff_im = (freq[2 * k + 1] as f64 - im).abs();
            assert!(
                diff_re < 1e-3 && diff_im < 1e-3,
                "bin {k}: got ({}, {}), expected ({re}, {im})",
                freq[2 * k],
                freq[2 * k + 1]
            );
        }

        let mut recon = [0.0f32; N_FFT];
        dft.inverse(&freq, &mut recon);
        let max_err = time
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "roundtrip max_err={max_err}");
    }

    #[test]
    fn vorbis_window_cola_exact() {
        let w = vorbis_window(N_FFT);
        for i in 0..HOP {
            let sum = w[i] * w[i] + w[i + HOP] * w[i + HOP];
            assert!((sum - 1.0).abs() < 1e-6, "COLA failed at {i}: {sum}");
        }
    }
}
