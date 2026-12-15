//! Streaming version of listening take B. A local noise estimate replaces
//! the offline whole-file percentile. Only the capture worker owns this state.
use anyhow::Result;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::{f32::consts::TAU, sync::Arc};

const BANDS: usize = 7;
const HISTORY: usize = 128;
const WARMUP: usize = 4;
// Normalize the FFT to the window sum and express power relative to −140 dBFS.
const POWER_SCALE: f32 = 4e14;

fn sigmoid(x: f32, power: f32) -> f32 {
    1. / (1. + x.max(1e-10).powf(-power))
}

struct Bin {
    weights: [f32; BANDS],
    high: f32,
    eq: f32,
    rolloff: f32,
}

impl Bin {
    fn new(hz: f32) -> Self {
        let mut weights = std::array::from_fn(|j| {
            let d = ((hz.max(1.) / 2400.).log2() * 2. - j as f32) / 0.66;
            (-0.5 * d * d).exp()
        });
        let sum = weights.iter().sum::<f32>().max(1e-16);
        for w in &mut weights {
            *w /= sum;
        }
        let body = (-0.5 * (((hz + 1.) / 320.).log2() / 1.12).powi(2)).exp();
        Self {
            weights,
            high: sigmoid(hz / 2350., 9.),
            eq: 10f32.powf((-0.74031 * body - 0.85829 * sigmoid(hz / 3300., 4.)) / 20.),
            rolloff: sigmoid(hz / 76., 6.),
        }
    }
}

pub(super) struct Balanced {
    fft: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    window: Vec<f32>,
    work: Vec<f32>,
    raw: Vec<f32>,
    base: Vec<f32>,
    mix: Vec<Complex32>,
    clean: Vec<Complex32>,
    overlap: Vec<f32>,
    bins: Vec<Bin>,
    first_high: usize,
    sums: [f32; BANDS],
    power: Vec<f32>,
    floor: Vec<f32>,
    history: Vec<[f32; HISTORY]>,
    frames: usize,
    previous: [f32; BANDS],
    skip: usize,
    outstanding: usize,
}

impl Balanced {
    pub(super) fn new(rate: u32) -> Self {
        // About 64 ms, rounded to a smooth FFT size for nonstandard rates.
        let n = (rate as usize).div_ceil(2000) * 128;
        let mut planner = RealFftPlanner::new();
        let fft = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch =
            vec![Complex32::default(); fft.get_scratch_len().max(inverse.get_scratch_len())];
        let hz = rate as f32 / n as f32;
        let bins: Vec<_> = (0..=n / 2).map(|i| Bin::new(i as f32 * hz)).collect();
        let first_high = (2100. / hz).ceil() as usize;
        let sums = std::array::from_fn(|j| {
            bins[first_high..]
                .iter()
                .map(|b| b.weights[j])
                .sum::<f32>()
                .max(1.)
        });
        let skip = 3 * n / 4;
        Self {
            mix: fft.make_output_vec(),
            clean: fft.make_output_vec(),
            fft,
            inverse,
            scratch,
            window: (0..n)
                .map(|i| 0.5 - 0.5 * (TAU * i as f32 / n as f32).cos())
                .collect(),
            work: vec![0.; n],
            raw: vec![0.; skip],
            base: vec![0.; skip],
            overlap: vec![0.; n],
            power: vec![0.; bins.len()],
            floor: vec![0.; bins.len()],
            history: vec![[0.; HISTORY]; bins.len()],
            bins,
            first_high,
            sums,
            frames: 0,
            previous: [0.; BANDS],
            skip,
            outstanding: 0,
        }
    }

    // Use the 19th percentile over roughly two seconds of prior input.
    // Refresh every eight hops. Do not learn from zero-padded boundaries.
    fn estimate(&mut self, full: bool) {
        let n = self.window.len() as f32;
        let scale = POWER_SCALE / (n * n);
        for (i, v) in self.mix.iter_mut().enumerate() {
            *v *= self.bins[i].rolloff;
            self.power[i] = v.norm_sqr() * scale;
        }
        if !full || self.skip != 0 {
            return;
        }
        let len = (self.frames + 1).min(HISTORY);
        for (h, p) in self.history.iter_mut().zip(&self.power) {
            h[self.frames % HISTORY] = *p;
        }
        self.frames += 1;
        if self.frames != WARMUP && !self.frames.is_multiple_of(8) {
            return;
        }
        let k = (len as f32 * 0.19).round() as usize;
        for (i, h) in self.history.iter().enumerate() {
            let mut tmp = *h;
            let q = *tmp[..len].select_nth_unstable_by(k, f32::total_cmp).1;
            self.floor[i] = (q / 0.210721).max(1.);
        }
    }

    fn shape(&mut self) {
        // Pool adjacent frequencies so quiet room noise does not break
        // into individual whistling tones. Keep the first onset intact.
        if self.frames < WARMUP {
            // During startup keep the original consonants from the crossover.
            // Do not blend room noise back in before we have a noise profile.
            for (v, bin) in self.clean.iter_mut().zip(&self.bins) {
                *v *= bin.eq;
            }
            return;
        }
        let scale = POWER_SCALE / (self.window.len() as f32).powi(2);
        let mut energy = [0.; BANDS];
        let last = self.bins.len() - 1;
        for i in self.first_high..=last {
            let snr = (self.power[i] / self.floor[i].max(1.)).min(180.);
            for (a, w) in energy.iter_mut().zip(self.bins[i].weights) {
                *a += w * snr;
            }
        }
        let bands: [f32; BANDS] = std::array::from_fn(|j| {
            let now = energy[j] / self.sums[j];
            let val = 0.78 * now + 0.22 * self.previous[j];
            self.previous[j] = now;
            val
        });
        let global = sigmoid(
            (bands[1..5].iter().copied().fold(0., f32::max) - 1.55) / 3.4,
            1.93,
        );
        let gains = bands.map(|v| sigmoid((v - 1.45) / 2.8, 1.85));
        for (i, bin) in self.bins.iter().enumerate() {
            let floor = self.floor[i].max(1.);
            let left = i.saturating_sub(1);
            let right = (i + 1).min(last);
            let power = 0.6 * self.power[i] + 0.2 * (self.power[left] + self.power[right]);
            let base = self.clean[i];

            let mask = sigmoid(base.norm_sqr() * scale / floor / 1.1, 1.15);
            let blend = 0.15955 * sigmoid(power / floor / 6.53079, 1.4) * (0.17 + 0.83 * mask);
            let local = bin
                .weights
                .iter()
                .zip(gains)
                .map(|(w, v)| w * v)
                .sum::<f32>();
            let presence = 0.3 * local + 0.7 * global;
            let gain = bin.eq * (1. - bin.high * 0.89741 * (1. - presence));
            self.clean[i] = (base + (self.mix[i] - base) * blend) * gain;
        }
    }

    fn frame(&mut self, full: bool) -> Result<()> {
        for (data, spectrum) in [(&self.raw, &mut self.mix), (&self.base, &mut self.clean)] {
            for ((x, s), w) in self.work.iter_mut().zip(data).zip(&self.window) {
                *x = *s * w;
            }
            self.fft
                .process_with_scratch(&mut self.work, spectrum, &mut self.scratch)?;
        }
        self.estimate(full);
        self.shape();
        self.inverse
            .process_with_scratch(&mut self.clean, &mut self.work, &mut self.scratch)?;
        // Four overlapping squared periodic Hann windows sum to 1.5.
        let scale = 1. / (1.5 * self.window.len() as f32);
        for ((v, w), x) in self.overlap.iter_mut().zip(&self.window).zip(&self.work) {
            *v += x * w * scale;
        }
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        raw: &[f32],
        base: &[f32],
        end: bool,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        debug_assert_eq!(raw.len(), base.len());
        self.outstanding += raw.len();
        out.clear();
        let n = self.window.len();
        let hop = n / 4;
        let mut pos = 0;
        while pos < raw.len() || (end && self.outstanding > 0) {
            let count = (n - self.raw.len()).min(raw.len() - pos);
            self.raw.extend_from_slice(&raw[pos..pos + count]);
            self.base.extend_from_slice(&base[pos..pos + count]);
            pos += count;
            let full = self.raw.len() == n;
            if !full && !end {
                break;
            }
            self.raw.resize(n, 0.);
            self.base.resize(n, 0.);
            self.frame(full)?;
            if self.skip > 0 {
                self.skip -= hop;
            } else {
                let take = self.outstanding.min(hop);
                out.extend_from_slice(&self.overlap[..take]);
                self.outstanding -= take;
            }
            self.overlap.copy_within(hop.., 0);
            self.overlap[n - hop..].fill(0.);
            self.raw.drain(..hop);
            self.base.drain(..hop);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_across_boundaries_and_bounded_after_long_pauses() -> Result<()> {
        for rate in [8000, 16000, 44100, 48000, 96000] {
            let mut stream = Balanced::new(rate);
            let len = stream.window.len();
            let mut data = vec![0.; len * 4 + 19];
            let end = data.len() - 1;
            for i in [0, len + 11, end] {
                data[i] = 0.55;
            }
            let mut result = Vec::new();
            let mut out = Vec::new();
            for chunk in data.chunks(311) {
                stream.push(chunk, chunk, false, &mut out)?;
                result.extend_from_slice(&out);
                assert!(stream.raw.len() < len && stream.outstanding < len);
            }
            stream.push(&[], &[], true, &mut out)?;
            result.extend_from_slice(&out);
            assert_eq!(result.len(), data.len());
            for i in [0, len + 11, end] {
                assert!(result[i] > 0.38);
            }
            let mut whole = Balanced::new(rate);
            whole.push(&data, &data, true, &mut out)?;
            assert_eq!(out, result);
        }
        Ok(())
    }

    #[test]
    fn stationary_hiss_falls_but_a_bright_onset_survives() -> Result<()> {
        let mut filter = Balanced::new(48000);
        let mut seed = 5321u32;
        let mix: Vec<_> = (0..48000 * 3)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let hiss = (seed as i32 as f32 / i32::MAX as f32) * 0.008;
                if (96000..100800).contains(&i) {
                    hiss * 22.
                } else {
                    hiss
                }
            })
            .collect();
        let mut out = vec![];
        filter.push(&mix, &mix, true, &mut out)?;
        let power = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>();
        assert!(power(&out[72000..90000]) < 0.3 * power(&mix[72000..90000]));
        assert!(power(&out[96000..100800]) > 0.55 * power(&mix[96000..100800]));
        Ok(())
    }
}
