//! Exact Cohere Transcribe 2 log-mel audio frontend (16 kHz -> 128-bin log-mel).
//!
//! Matches `CohereAudioFrontend` in `engine/nemo_engine/cohere_v2.py`:
//! pre-emphasis 0.97, 512-pt FFT, 400-sample centered Hann window (periodic=false),
//! 128-bin Slaney mel filterbank, `log(mel + 2^-24)`, per-feature mean/std norm.

use std::f32::consts::PI;

#[repr(C)]
struct DSPSplitComplex {
    realp: *mut f32,
    imagp: *mut f32,
}

type FFTSetup = *mut std::ffi::c_void;

unsafe extern "C" {
    fn vDSP_create_fftsetup(log2n: usize, radix: i32) -> FFTSetup;
    fn vDSP_destroy_fftsetup(setup: FFTSetup);
    fn vDSP_ctoz(c: *const f32, ic: isize, z: *const DSPSplitComplex, iz: isize, n: usize);
    fn vDSP_fft_zrip(
        setup: FFTSetup,
        z: *const DSPSplitComplex,
        iz: isize,
        log2n: usize,
        direction: i32,
    );
    // Apple Accelerate BLAS (runs on Apple Silicon AMX in <0.1 ms)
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
}
const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;
const K_FFT_RADIX2: i32 = 0;
const K_FFT_FORWARD: i32 = 1;
const LOG2_N_FFT: usize = 9; // 2^9 = 512

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const N_FREQS: usize = N_FFT / 2 + 1;
const PREEMPH: f32 = 0.97;
const LOG_ZERO_GUARD: f32 = 1.0 / 16_777_216.0; // 2^-24

pub struct MelFrontend {
    window: [f32; N_FFT],
    mel_fb: Vec<f32>, // [N_MELS, N_FREQS] row-major
    fft_setup: FFTSetup,
}

unsafe impl Send for MelFrontend {}
unsafe impl Sync for MelFrontend {}

impl Drop for MelFrontend {
    fn drop(&mut self) {
        if !self.fft_setup.is_null() {
            unsafe { vDSP_destroy_fftsetup(self.fft_setup) };
        }
    }
}

impl Default for MelFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl MelFrontend {
    pub fn new() -> Self {
        let mut window = [0.0f32; N_FFT];
        let left_pad = (N_FFT - WIN_LENGTH) / 2; // 56
        let denom = (WIN_LENGTH - 1) as f64;
        for n in 0..WIN_LENGTH {
            window[left_pad + n] =
                (0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / denom).cos())) as f32;
        }

        let mel_fb = build_slaney_mel_filters(SAMPLE_RATE, N_FFT, N_MELS);
        let fft_setup = unsafe { vDSP_create_fftsetup(LOG2_N_FFT, K_FFT_RADIX2) };
        let _ = PI;

        Self {
            window,
            mel_fb,
            fft_setup,
        }
    }

    /// Compute normalized `[seq_len, 128]` f32 log-mel spectrogram from 16 kHz mono PCM.
    /// Returns `(mel_f32, seq_len)`.
    pub fn extract(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let n = audio.len();
        if n == 0 {
            return (Vec::new(), 0);
        }

        // 1) Pre-emphasis
        let half_fft = N_FFT / 2;
        let pad_len = n + 2 * half_fft;
        let mut x_pad = vec![0.0f32; pad_len];
        x_pad[half_fft] = audio[0];
        for i in 1..n {
            x_pad[half_fft + i] = audio[i] - PREEMPH * audio[i - 1];
        }

        let total_frames = 1 + (pad_len - N_FFT) / HOP_LENGTH;
        let seq_len = (n / HOP_LENGTH).min(total_frames);
        if seq_len == 0 {
            return (Vec::new(), 0);
        }

        // 2) Hardware-accelerated vDSP real FFT -> power [seq_len, N_FREQS] -> AMX cblas_sgemm -> log
        let mut power_all = vec![0.0f32; seq_len * N_FREQS];
        let mut frame = [0.0f32; N_FFT];
        let mut realp = [0.0f32; N_FFT / 2];
        let mut imagp = [0.0f32; N_FFT / 2];
        let split = DSPSplitComplex {
            realp: realp.as_mut_ptr(),
            imagp: imagp.as_mut_ptr(),
        };

        for t in 0..seq_len {
            let start = t * HOP_LENGTH;
            let src = &x_pad[start..start + N_FFT];
            for i in 0..N_FFT {
                frame[i] = src[i] * self.window[i];
            }
            unsafe {
                vDSP_ctoz(frame.as_ptr(), 2, &split, 1, N_FFT / 2);
                vDSP_fft_zrip(self.fft_setup, &split, 1, LOG2_N_FFT, K_FFT_FORWARD);
            }
            // vDSP_fft_zrip scales output by 2.0, so power scales by 0.25.
            // DC is in realp[0], Nyquist is in imagp[0].
            let prow = &mut power_all[t * N_FREQS..(t + 1) * N_FREQS];
            prow[0] = 0.25 * realp[0] * realp[0];
            for k in 1..(N_FFT / 2) {
                let r = realp[k];
                let im = imagp[k];
                prow[k] = 0.25 * (r * r + im * im);
            }
            prow[N_FFT / 2] = 0.25 * imagp[0] * imagp[0];
        }

        let mut mel = vec![0.0f32; seq_len * N_MELS];
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                seq_len as i32,
                N_MELS as i32,
                N_FREQS as i32,
                1.0,
                power_all.as_ptr(),
                N_FREQS as i32,
                self.mel_fb.as_ptr(),
                N_FREQS as i32,
                0.0,
                mel.as_mut_ptr(),
                N_MELS as i32,
            );
        }
        for v in &mut mel {
            *v = (*v + LOG_ZERO_GUARD).ln();
        }

        // 3) Cache-friendly row-major per-feature normalization (unbiased variance: div by seq_len - 1)
        let mut sum = [0.0f64; N_MELS];
        let mut sum_sq = [0.0f64; N_MELS];
        for t in 0..seq_len {
            let row = &mel[t * N_MELS..(t + 1) * N_MELS];
            for m in 0..N_MELS {
                let v = row[m] as f64;
                sum[m] += v;
                sum_sq[m] += v * v;
            }
        }
        let mut mean = [0.0f32; N_MELS];
        let mut inv_std = [0.0f32; N_MELS];
        let n_f = seq_len as f64;
        for m in 0..N_MELS {
            let mu = sum[m] / n_f;
            mean[m] = mu as f32;
            let std = if seq_len > 1 {
                let var = ((sum_sq[m] - n_f * mu * mu) / (seq_len - 1) as f64).max(0.0);
                (var.sqrt() as f32) + 1e-5
            } else {
                1e-5
            };
            inv_std[m] = 1.0 / std;
        }
        for t in 0..seq_len {
            let row = &mut mel[t * N_MELS..(t + 1) * N_MELS];
            for m in 0..N_MELS {
                row[m] = (row[m] - mean[m]) * inv_std[m];
            }
        }

        (mel, seq_len)
    }
}

fn build_slaney_mel_filters(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let f_sp = 200.0f64 / 3.0;
    let min_log_hz = 1000.0f64;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;

    let hz_to_mel = |freq: f64| -> f64 {
        if freq >= min_log_hz {
            min_log_mel + (freq / min_log_hz).ln() / logstep
        } else {
            freq / f_sp
        }
    };

    let n_freqs = n_fft / 2 + 1;
    let max_hz = (sample_rate / 2) as f64;
    let all_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| max_hz * (i as f64) / ((n_freqs - 1) as f64))
        .collect();

    let m_min = hz_to_mel(0.0);
    let m_max = hz_to_mel(max_hz);
    let m_pts: Vec<f64> = (0..(n_mels + 2))
        .map(|i| m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64))
        .collect();
    let f_pts: Vec<f64> = m_pts
        .iter()
        .map(|&m| {
            if m >= min_log_mel {
                min_log_hz * (logstep * (m - min_log_mel)).exp()
            } else {
                f_sp * m
            }
        })
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..n_freqs {
            let f = all_freqs[k];
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let val = down.min(up).max(0.0) * enorm;
            fb[m * n_freqs + k] = val as f32;
        }
    }
    fb
}
