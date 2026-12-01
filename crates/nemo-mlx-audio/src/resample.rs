use std::ffi::c_void;

const LOG_SIZE: usize = 13;
const SIZE: usize = 1 << LOG_SIZE;
const HALF: usize = SIZE / 2;
const OVERLAP: usize = 384;
const STEP: usize = 3;
const ADVANCE: usize = (SIZE - OVERLAP) / STEP * STEP;
const FORWARD: i32 = 1;
const INVERSE: i32 = -1;
const EDGE: usize = OVERLAP / 2;
const OUTPUT_BLOCK: usize = ADVANCE / STEP;

pub struct PreviewMemo {
    // Hold only the exact PCM prefix used by the reusable physical windows.
    pcm: Vec<u8>,
    output: Vec<f32>,
}

fn decoded_pcm(raw: &[u8]) -> Vec<i16> {
    raw.chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

fn full_blocks(frames: usize) -> usize {
    frames
        .checked_sub(SIZE - EDGE)
        .map_or(0, |remainder| remainder / ADVANCE + 1)
}

fn block_end(block: usize) -> usize {
    (block * ADVANCE + SIZE - EDGE) * 2
}

impl PreviewMemo {
    pub fn build(resampler: &Resampler, pcm: &[u8], previous: Option<&Self>) -> Option<Self> {
        let blocks = full_blocks(pcm.len() / 2);
        if blocks == 0 {
            return None;
        }
        // A later preview can extend the overlap-verified prefix of an earlier one.
        let (mut output, _) = resampler.decimate_pcm(pcm, previous);
        output.truncate(blocks * OUTPUT_BLOCK);
        Some(Self {
            pcm: pcm[..block_end(blocks - 1)].to_vec(),
            output,
        })
    }

    fn reuse_blocks(&self, pcm: &[u8]) -> usize {
        let blocks = full_blocks(pcm.len() / 2).min(self.output.len() / OUTPUT_BLOCK);
        let mut verified = 0;
        for block in 0..blocks {
            let end = block_end(block);
            if self.pcm[verified..end] != pcm[verified..end] {
                return block;
            }
            verified = end;
        }
        blocks
    }
}

#[repr(C)]
struct SplitComplex {
    real: *mut f64,
    imaginary: *mut f64,
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_create_fftsetupD(log2_len: usize, radix: i32) -> *mut c_void;
    fn vDSP_destroy_fftsetupD(setup: *mut c_void);
    fn vDSP_fft_zripD(
        setup: *mut c_void,
        values: *const SplitComplex,
        stride: isize,
        log2_len: usize,
        direction: i32,
    );
}

pub struct Resampler {
    setup: *mut c_void,
    filter_real: Vec<f64>,
    filter_imaginary: Vec<f64>,
}

impl Resampler {
    pub fn new(taps: &[f64]) -> Self {
        let setup = unsafe { vDSP_create_fftsetupD(LOG_SIZE, 0) };
        assert!(!setup.is_null());
        let mut real = vec![0.0; HALF];
        let mut imaginary = vec![0.0; HALF];
        for (index, value) in taps.iter().enumerate() {
            let slot = if index % 2 == 0 {
                &mut real
            } else {
                &mut imaginary
            };
            slot[index / 2] = *value;
        }
        Self::transform(setup, &mut real, &mut imaginary, FORWARD);
        // Accelerate's real FFT forward output carries a factor of two.
        for value in real.iter_mut().chain(imaginary.iter_mut()) {
            *value *= 0.5;
        }
        Self {
            setup,
            filter_real: real,
            filter_imaginary: imaginary,
        }
    }

    fn transform(setup: *mut c_void, real: &mut [f64], imaginary: &mut [f64], direction: i32) {
        debug_assert_eq!(real.len(), HALF);
        debug_assert_eq!(imaginary.len(), HALF);
        let values = SplitComplex {
            real: real.as_mut_ptr(),
            imaginary: imaginary.as_mut_ptr(),
        };
        unsafe { vDSP_fft_zripD(setup, &values, 1, LOG_SIZE, direction) };
    }

    pub fn decimate(&self, pcm: &[i16]) -> Vec<f32> {
        let scale = |sample: i16| sample as f64 / 32768.0;
        let mut samples = Vec::with_capacity(pcm.len() + SIZE);
        samples.resize(OVERLAP / 2, scale(pcm[0]));
        samples.extend(pcm.iter().copied().map(scale));
        samples.resize(samples.len() + OVERLAP / 2, scale(pcm[pcm.len() - 1]));
        // Each trailing overlap-save block zero-extends beyond the edge padding.
        samples.resize(((pcm.len() - 1) / ADVANCE) * ADVANCE + SIZE, 0.0);

        let mut output = Vec::with_capacity(pcm.len().div_ceil(STEP));
        self.append_blocks(&samples, pcm.len(), &mut output);
        output
    }

    pub fn decimate_pcm(&self, pcm: &[u8], memo: Option<&PreviewMemo>) -> (Vec<f32>, usize) {
        let reuse = memo.map_or(0, |memo| memo.reuse_blocks(pcm));
        if reuse == 0 {
            return (self.decimate(&decoded_pcm(pcm)), 0);
        }

        // Start the first remaining window at its original overlap-save phase.
        let frames = pcm.len() / 2;
        let offset = reuse * ADVANCE;
        let first = offset - EDGE;
        let remaining = frames - offset;
        let scale = |pair: &[u8]| i16::from_le_bytes([pair[0], pair[1]]) as f64 / 32768.0;
        let mut samples = Vec::with_capacity(remaining + SIZE);
        samples.extend(pcm[first * 2..].chunks_exact(2).map(scale));
        samples.resize(samples.len() + EDGE, scale(&pcm[pcm.len() - 2..]));
        samples.resize(((remaining - 1) / ADVANCE) * ADVANCE + SIZE, 0.0);

        let mut output = Vec::with_capacity(frames.div_ceil(STEP));
        let memo = memo.expect("reused blocks require a memo");
        output.extend_from_slice(&memo.output[..reuse * OUTPUT_BLOCK]);
        self.append_blocks(&samples, remaining, &mut output);
        (output, reuse)
    }

    fn append_blocks(&self, samples: &[f64], frames: usize, output: &mut Vec<f32>) {
        let mut real = vec![0.0; HALF];
        let mut imaginary = vec![0.0; HALF];
        for (block, offset) in (0..frames).step_by(ADVANCE).enumerate() {
            for (index, values) in samples[offset..offset + SIZE].chunks_exact(2).enumerate() {
                real[index] = values[0];
                imaginary[index] = values[1];
            }
            Self::transform(self.setup, &mut real, &mut imaginary, FORWARD);
            // DC and Nyquist share the first pair of the split array.
            real[0] *= self.filter_real[0];
            imaginary[0] *= self.filter_imaginary[0];
            for index in 1..HALF {
                let a = real[index];
                let b = imaginary[index];
                let c = self.filter_real[index];
                let d = self.filter_imaginary[index];
                real[index] = a * c - b * d;
                imaginary[index] = a * d + b * c;
            }
            Self::transform(self.setup, &mut real, &mut imaginary, INVERSE);
            let count = (frames - block * ADVANCE).min(ADVANCE).div_ceil(STEP);
            output.extend((0..count).map(|index| {
                let frame = OVERLAP + index * STEP;
                let value = if frame.is_multiple_of(2) {
                    real[frame / 2]
                } else {
                    imaginary[frame / 2]
                };
                (value / (SIZE * 2) as f64) as f32
            }));
        }
    }
}

impl Drop for Resampler {
    fn drop(&mut self) {
        unsafe { vDSP_destroy_fftsetupD(self.setup) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm(frames: usize) -> Vec<u8> {
        (0..frames)
            .flat_map(|i| ((i as i16).wrapping_mul(257)).to_le_bytes())
            .collect()
    }

    fn exact(left: &[f32], right: &[f32]) {
        assert_eq!(left.len(), right.len());
        assert!(
            left.iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn cached_physical_windows_match_after_preview_silence() {
        let mut taps = [0.0; 385];
        taps[191..194].copy_from_slice(&[0.2, 0.6, 0.2]);
        let resampler = Resampler::new(&taps);
        let final_pcm = pcm(50_000);
        let mut first = final_pcm[..26_000].to_vec();
        first.resize(30_000, 0);
        let first = PreviewMemo::build(&resampler, &first, None).unwrap();
        let mut preview = final_pcm[..68_000].to_vec();
        preview.resize(83_360, 0);
        let memo = PreviewMemo::build(&resampler, &preview, Some(&first)).unwrap();
        let (expected, _) = resampler.decimate_pcm(&final_pcm, None);
        let (got, reuse) = resampler.decimate_pcm(&final_pcm, Some(&memo));
        assert_eq!(reuse, 4);
        exact(&expected, &got);
    }

    #[test]
    fn changed_prefix_uses_complete_resampler() {
        let mut taps = [0.0; 385];
        taps[192] = 1.0;
        let resampler = Resampler::new(&taps);
        let final_pcm = pcm(25_000);
        let mut preview = final_pcm.clone();
        preview[1] ^= 1;
        let memo = PreviewMemo::build(&resampler, &preview, None).unwrap();
        let (expected, _) = resampler.decimate_pcm(&final_pcm, None);
        let (got, reuse) = resampler.decimate_pcm(&final_pcm, Some(&memo));
        assert_eq!(reuse, 0);
        exact(&expected, &got);
        assert!(PreviewMemo::build(&resampler, &preview[..100], None).is_none());
    }
}
