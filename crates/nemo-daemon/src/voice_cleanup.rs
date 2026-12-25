//! One pass per take. DPDFNet2 HR proposes a correction. Apply only its
//! low frequencies, keeping the microphone's own consonants and timing.
//! All buffers here scale with a drain block and fixed context, not duration.
mod runtime;
pub use runtime::available;

use anyhow::{Result, ensure};
use runtime::Denoiser;
use std::f64::consts::PI;

const RATE: u32 = 48_000;
const HOP: usize = 480;
const DELAY: usize = 4 * HOP;
const HEADROOM: f32 = 0.8;
const HALF: usize = 48;
const TAPS: usize = HALF * 2 + 1;

/// Centered Hann-windowed sinc. At 48 kHz the output filter is exactly the
/// experiment's firwin(97, 2500, fs=48000, window="hann"). Other input rates
/// use the same filter at fractional positions, with an integer sample clock.
struct Filter {
    step: usize,
    rate: usize,
    kernels: Vec<[f32; TAPS]>,
    history: Vec<f32>,
    next: usize,
}

impl Filter {
    fn new(from: u32, to: u32, cutoff: f64) -> Self {
        let (mut a, mut b) = (from, to);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let step = (from / a) as usize;
        let rate = (to / a) as usize;
        // Typical rates need at most 160 distinct phases (44.1 -> 48 kHz).
        let phases = rate.min(512);
        let width = 2.0 * cutoff / f64::from(from);
        let kernels = (0..phases)
            .map(|phase| {
                let taps: [f64; TAPS] = std::array::from_fn(|i| {
                    let k = i as f64 - HALF as f64 - phase as f64 / phases as f64;
                    if k.abs() >= HALF as f64 {
                        return 0.;
                    }
                    let sinc = if k == 0. {
                        width
                    } else {
                        (PI * k * width).sin() / (PI * k)
                    };
                    sinc * (0.5 + 0.5 * (PI * k / HALF as f64).cos())
                });
                let sum: f64 = taps.iter().sum();
                taps.map(|t| (t / sum) as f32)
            })
            .collect();
        Self {
            step,
            rate,
            kernels,
            history: vec![0.; HALF],
            next: 0,
        }
    }

    fn push(&mut self, samples: &[f32], end: bool, output: &mut Vec<f32>) {
        self.history.extend_from_slice(samples);
        if end {
            self.history.extend([0.; HALF]);
        }
        while self.next / self.rate + TAPS <= self.history.len() {
            let start = self.next / self.rate;
            let phase = (self.next % self.rate) * self.kernels.len() / self.rate;
            let data = &self.history[start..start + TAPS];
            let taps = &self.kernels[phase];
            // Fixed-order 4-way unrolled dot product: auto-vectorizes to NEON `fmla.4s`
            // while remaining bit-for-bit identical regardless of slice alignment.
            let mut acc = [0.0f32; 4];
            let mut i = 0;
            while i + 4 <= TAPS {
                acc[0] += data[i] * taps[i];
                acc[1] += data[i + 1] * taps[i + 1];
                acc[2] += data[i + 2] * taps[i + 2];
                acc[3] += data[i + 3] * taps[i + 3];
                i += 4;
            }
            let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            while i < TAPS {
                sum += data[i] * taps[i];
                i += 1;
            }
            output.push(sum);
            self.next += self.step;
        }
        let used = self.next / self.rate;
        self.history.drain(..used);
        self.next -= used * self.rate;
    }
}

pub(crate) struct Processor {
    denoiser: Denoiser,
    to_model: Option<Filter>,
    correction: Filter,
    // Keep only samples awaiting the aligned, low-passed correction.
    original: Vec<f32>,
    pending: Vec<f32>,
    fed: usize,
    skip: usize,
    model_out: Vec<f32>,
    output: Vec<f32>,
}

impl Processor {
    pub(crate) fn open(rate: u32) -> Result<Self> {
        Self::new(rate, Denoiser::open()?)
    }

    fn new(rate: u32, denoiser: Denoiser) -> Result<Self> {
        ensure!(
            (8_000..=192_000).contains(&rate),
            "Unsupported microphone rate"
        );
        Ok(Self {
            denoiser,
            to_model: (rate != RATE)
                .then(|| Filter::new(rate, RATE, 0.46 * f64::from(rate.min(RATE)))),
            correction: Filter::new(RATE, rate, 2500.),
            original: Vec::new(),
            pending: Vec::new(),
            fed: 0,
            skip: DELAY,
            model_out: Vec::new(),
            output: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn fixture(rate: u32) -> Result<Option<Self>> {
        Denoiser::fixture()?.map(|d| Self::new(rate, d)).transpose()
    }

    /// Pass end=true on the final drain, even when that drain is empty.
    pub(crate) fn push(&mut self, input: &[f32], end: bool) -> Result<&[f32]> {
        self.original.extend_from_slice(input);
        let old = self.pending.len();
        if let Some(filter) = &mut self.to_model {
            filter.push(input, end, &mut self.pending);
        } else {
            self.pending.extend_from_slice(input);
        }
        for sample in &mut self.pending[old..] {
            *sample = (*sample * HEADROOM).clamp(-1., 1.);
        }
        let real = self.pending.len();
        let unconsumed = real - self.fed;
        let count = if end {
            // DPDFNet2 is strictly causal with a 4-hop (`DELAY`) output lag, and
            // `StreamingStft` supplies its own final OLA zero-pad hop on `end = true`.
            // Padding by `DELAY` flushes every delayed sample with bit-for-bit parity.
            unconsumed.next_multiple_of(HOP) + DELAY
        } else {
            unconsumed / HOP * HOP
        };
        if count == 0 {
            return Ok(&[]);
        }
        if end {
            self.pending.resize(self.fed + count, 0.);
        }
        let next = self.fed + count;
        self.model_out.clear();
        self.denoiser
            .process(&self.pending[self.fed..next], end, &mut self.model_out)?;
        let skipped = self.skip.min(self.model_out.len());
        self.skip -= skipped;
        self.model_out.drain(..skipped);
        if end {
            ensure!(
                self.skip == 0 && self.model_out.len() == next - DELAY,
                "Incomplete voice cleanup tail"
            );
            self.model_out.truncate(real);
            self.pending.truncate(real);
            self.fed = 0;
        } else {
            // Bound the live queue. Exclude the artificial flush padding.
            let aligned = self.model_out.len();
            ensure!(
                aligned <= next && next - aligned <= DELAY + 2 * HOP,
                "Invalid voice cleanup delay"
            );
            self.fed = next - aligned;
        }
        let aligned = self.model_out.len();
        for (clean, original) in self.model_out.iter_mut().zip(&self.pending) {
            *clean = (*clean - original) / HEADROOM;
        }
        self.pending.drain(..aligned);
        self.output.clear();
        self.correction.push(&self.model_out, end, &mut self.output);
        if end {
            // Rounding up both conversions may produce a fractional frame
            // of extra time. Always preserve the exact native sample count.
            self.output.truncate(self.original.len());
            ensure!(
                self.output.len() == self.original.len(),
                "Incomplete voice cleanup output"
            );
        }
        ensure!(
            self.output.len() <= self.original.len(),
            "Excess voice cleanup output"
        );
        let produced = self.output.len();
        for (delta, raw) in self.output.iter_mut().zip(self.original.drain(..produced)) {
            *delta += raw;
        }
        ensure!(
            self.output.iter().all(|s| s.is_finite()),
            "Invalid voice cleanup sample"
        );
        Ok(&self.output)
    }

    /// Flush any remaining buffered native-rate samples without running the
    /// denoiser flush hops. Preserves the exact native sample count in O(N) memcpy.
    pub(crate) fn drain_raw_tail(&mut self, input: &[f32]) -> &[f32] {
        self.output.clear();
        self.output.extend_from_slice(&self.original);
        self.output.extend_from_slice(input);
        self.original.clear();
        self.pending.clear();
        self.fed = 0;
        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(rate: u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (0.10 * (2. * PI * 150. * t).sin() + 0.07 * (2. * PI * 3500. * t).sin()) as f32
            })
            .collect()
    }

    #[test]
    fn crossover_keeps_the_original_treble_and_has_no_time_shift() {
        let mut f = Filter::new(RATE, RATE, 2500.);
        let taps = &f.kernels[0];
        assert_eq!(
            taps.as_slice(),
            taps.iter().rev().copied().collect::<Vec<_>>()
        );
        let gain = |hz: f64| {
            taps.iter()
                .enumerate()
                .map(|(i, &v)| {
                    f64::from(v) * (2. * PI * hz * (i as f64 - HALF as f64) / f64::from(RATE)).cos()
                })
                .sum::<f64>()
        };
        assert!((gain(0.) - 1.).abs() < 1e-6);
        assert!(gain(1000.) > 0.99);
        assert!((gain(2500.) - 0.5).abs() < 0.001);
        assert!(gain(4500.).abs() < 0.001);
        let mut impulse = vec![0.; 231];
        impulse[100] = 1.;
        let mut out = vec![];
        for chunk in impulse.chunks(11) {
            f.push(chunk, false, &mut out);
        }
        assert_eq!(out.len(), impulse.len() - HALF);
        f.push(&[], true, &mut out);
        assert_eq!(out.len(), impulse.len());
        assert_eq!(out[100], f.kernels[0][HALF]);
    }

    #[test]
    fn alternate_input_rates_keep_the_sample_clock_across_partial_blocks() {
        for rate in [
            8000, 16000, 22050, 24000, 44100, 48000, 88200, 96000, 192000,
        ] {
            let x = signal(rate, 4663);
            let mut whole = vec![];
            Filter::new(rate, RATE, 3400.).push(&x, true, &mut whole);
            assert_eq!(
                whole.len(),
                (x.len() * RATE as usize).div_ceil(rate as usize)
            );
            let mut split = vec![];
            let mut filter = Filter::new(rate, RATE, 3400.);
            for chunk in x.chunks(71) {
                filter.push(chunk, false, &mut split);
                assert!(filter.history.len() < TAPS);
            }
            filter.push(&[], true, &mut split);
            assert_eq!(split, whole);
        }
    }

    #[test]
    fn pinned_model_stream_matches_whole_take_and_keeps_partial_tail() -> Result<()> {
        for rate in [RATE, 44100, 16000, 96000] {
            let Some(mut streaming) = Processor::fixture(rate)? else {
                return Ok(());
            };
            let x = signal(rate, rate as usize / 3 + 11);
            let mut split = Vec::new();
            let mut blocks = x.chunks_exact(257);
            for chunk in &mut blocks {
                split.extend_from_slice(streaming.push(chunk, false)?);
                assert!(streaming.pending.len() < HOP * 7);
                assert!(streaming.original.len() < rate as usize / 10);
            }
            assert!(!split.is_empty());
            split.extend_from_slice(streaming.push(blocks.remainder(), true)?);
            let mut whole = Processor::fixture(rate)?.unwrap();
            let reference = whole.push(&x, true)?;
            assert_eq!(split.len(), x.len());
            let max_diff = split
                .iter()
                .zip(reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                split.iter().all(|v| v.is_finite()) && max_diff < 1e-5,
                "rate={rate} max_diff={max_diff:.6e} (len={})",
                split.len()
            );
            assert!(split.iter().zip(&x).any(|(a, b)| (a - b).abs() > 0.005));
        }
        Ok(())
    }

    #[test]
    fn canceled_context_cannot_bleed_into_short_next_take() -> Result<()> {
        let Some(mut canceled) = Processor::fixture(RATE)? else {
            return Ok(());
        };
        canceled.push(&signal(RATE, 3951), false)?;
        drop(canceled);
        for n in [0, 1, 479, 480, 481, 2928] {
            let mut next = Processor::fixture(RATE)?.unwrap();
            let mut y = next.push(&vec![0.; n], false)?.to_vec();
            y.extend_from_slice(next.push(&[], true)?);
            assert_eq!(y.len(), n);
            assert!(y.iter().all(|s| s.abs() < 1e-5));
        }
        Ok(())
    }
}
