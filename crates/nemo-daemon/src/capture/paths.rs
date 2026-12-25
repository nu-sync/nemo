//! Route a single continuous microphone timeline to capture and recognition.
//! The choice is fixed at Start, before the user chooses how to finish.
use crate::{audio_clip::AudioClip, settings::VoiceCleanup, voice_cleanup::Processor};
use anyhow::{Context, Result, ensure};
use nemo_audio::resample::StreamingResampler;

/// 10 ms frame RMS threshold for studio-quiet room bypass: -52 dBFS (10^(-52/20) ~= 0.00251).
const QUIET_ROOM_RMS_THRESHOLD: f32 = 0.0025;
const QUIET_ROOM_MEAN_SQ_THRESHOLD: f64 =
    (QUIET_ROOM_RMS_THRESHOLD as f64) * (QUIET_ROOM_RMS_THRESHOLD as f64);
/// Ignore the first 200 ms (20 x 10 ms frames) so CoreAudio stream-open zeros
/// cannot poison the ambient noise floor estimate.
const FLOOR_WARMUP_FRAMES: usize = 20;
/// Require at least 5 post-warmup frames (50 ms) before confirming quiet or noisy.
const FLOOR_MIN_WINDOW_FRAMES: usize = 5;
/// Sliding window of 300 post-warmup 10 ms frames (3.0 s) for the 10th-percentile floor.
const FLOOR_WINDOW_FRAMES: usize = 300;

fn adaptive_bypass_enabled() -> bool {
    !std::env::var_os("NEMO_VOICE_CLEANUP_ALWAYS_RUN")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

struct AmbientFloor {
    frame_samples: usize,
    acc_samples: usize,
    acc_sum_sq: f64,
    total_frames: usize,
    ring: [bool; FLOOR_WINDOW_FRAMES],
    ring_pos: usize,
    window_len: usize,
    quiet_count: usize,
}

impl AmbientFloor {
    fn new(sample_rate: u32) -> Self {
        Self {
            frame_samples: (sample_rate as usize / 100).max(1),
            acc_samples: 0,
            acc_sum_sq: 0.0,
            total_frames: 0,
            ring: [false; FLOOR_WINDOW_FRAMES],
            ring_pos: 0,
            window_len: 0,
            quiet_count: 0,
        }
    }

    fn push(&mut self, samples: &[f32]) {
        let mut idx = 0;
        while idx < samples.len() {
            let need = self.frame_samples - self.acc_samples;
            let take = need.min(samples.len() - idx);
            let mut sum_sq = 0.0f64;
            for &s in &samples[idx..idx + take] {
                let v = f64::from(s);
                sum_sq += v * v;
            }
            self.acc_sum_sq += sum_sq;
            self.acc_samples += take;
            idx += take;
            if self.acc_samples == self.frame_samples {
                let mean_sq = self.acc_sum_sq / self.frame_samples as f64;
                self.acc_samples = 0;
                self.acc_sum_sq = 0.0;
                self.total_frames += 1;
                if self.total_frames > FLOOR_WARMUP_FRAMES {
                    let is_quiet_frame = mean_sq < QUIET_ROOM_MEAN_SQ_THRESHOLD;
                    if self.window_len == FLOOR_WINDOW_FRAMES {
                        if self.ring[self.ring_pos] {
                            self.quiet_count -= 1;
                        }
                    } else {
                        self.window_len += 1;
                    }
                    self.ring[self.ring_pos] = is_quiet_frame;
                    if is_quiet_frame {
                        self.quiet_count += 1;
                    }
                    self.ring_pos = (self.ring_pos + 1) % FLOOR_WINDOW_FRAMES;
                }
            }
        }
    }

    /// True once at least 250 ms have elapsed and the 10th-percentile 10 ms RMS
    /// over the recent post-warmup window is below -52 dBFS.
    fn is_quiet(&self) -> bool {
        self.window_len >= FLOOR_MIN_WINDOW_FRAMES && self.quiet_count * 10 >= self.window_len
    }

    /// True once at least 250 ms have elapsed and the 10th-percentile 10 ms RMS
    /// is at or above -52 dBFS.
    fn is_noisy_confirmed(&self) -> bool {
        self.window_len >= FLOOR_MIN_WINDOW_FRAMES && self.quiet_count * 10 < self.window_len
    }
}

pub(super) struct AudioPaths {
    mode: VoiceCleanup,
    processor: Option<Box<Processor>>,
    keep_clip: bool,
    clip_peak: f32,
    pub(super) clip: AudioClip,
    resampler: StreamingResampler,
    ambient: AmbientFloor,
    adaptive_bypass: bool,
    #[cfg(test)]
    use_fixture: bool,
}

impl AudioPaths {
    pub(super) fn new(rate: u32, mode: VoiceCleanup, keep_clip: bool) -> Result<Self> {
        // Setup is always a local text test.
        let mode = if keep_clip {
            mode
        } else if mode.transcription() {
            VoiceCleanup::Transcription
        } else {
            VoiceCleanup::Off
        };
        Ok(Self {
            mode,
            processor: None,
            keep_clip,
            clip_peak: 0.,
            clip: AudioClip::new(rate),
            resampler: StreamingResampler::new_live(rate)?,
            ambient: AmbientFloor::new(rate),
            adaptive_bypass: adaptive_bypass_enabled(),
            #[cfg(test)]
            use_fixture: false,
        })
    }

    fn cleanup_available(&self) -> bool {
        #[cfg(test)]
        if self.use_fixture {
            return true;
        }
        crate::voice_cleanup::available()
    }

    fn open_processor(&mut self) -> Result<&mut Processor> {
        let rate = self.clip.sample_rate();
        #[cfg(test)]
        if self.use_fixture {
            let proc = Processor::fixture(rate)?.context("Voice cleanup fixture unavailable")?;
            return Ok(self.processor.insert(Box::new(proc)));
        }
        let proc = Processor::open(rate)
            .context("Voice cleanup could not start. Try turning it off in Dictation settings")?;
        Ok(self.processor.insert(Box::new(proc)))
    }

    pub(super) fn peak(&self, audio_stop: bool) -> f32 {
        if audio_stop && self.mode.clips() != self.mode.transcription() {
            self.clip_peak
        } else {
            self.resampler.peak_abs()
        }
    }

    pub(super) fn push(&mut self, raw: &[f32], full_16k: &mut Vec<f32>) -> Result<()> {
        self.route(raw, full_16k, false, self.keep_clip)
    }

    pub(super) fn finish(
        &mut self,
        raw: &[f32],
        full_16k: &mut Vec<f32>,
        audio_stop: bool,
    ) -> Result<()> {
        ensure!(
            !audio_stop || self.keep_clip,
            "No audio recording for a setup test"
        );
        self.route(raw, full_16k, true, audio_stop)?;
        self.resampler.finish(full_16k)
    }

    fn route(&mut self, raw: &[f32], full_16k: &mut Vec<f32>, end: bool, clip: bool) -> Result<()> {
        self.ambient.push(raw);

        // Avoid flushing the clip-only model when Stop requests text. A
        // processing failure must never silently substitute raw microphone audio.
        let need_cleanup = self.mode.transcription() || (clip && self.mode.clips());
        let clip_needs_cleanup = clip && self.mode.clips();
        let can_bypass = self.adaptive_bypass && !clip_needs_cleanup;
        let quiet_bypass = can_bypass && self.ambient.is_quiet();
        let defer_open =
            can_bypass && self.processor.is_none() && !self.ambient.is_noisy_confirmed();

        let cleaned = if need_cleanup && (self.processor.is_some() || !raw.is_empty()) {
            if self.processor.is_none() && !self.cleanup_available() {
                self.open_processor()?;
            }
            if end && quiet_bypass {
                if let Some(processor) = self.processor.as_mut() {
                    processor.drain_raw_tail(raw)
                } else {
                    raw
                }
            } else if (quiet_bypass || defer_open) && self.processor.is_none() {
                raw
            } else {
                if self.processor.is_none() {
                    self.open_processor()?;
                }
                self.processor
                    .as_mut()
                    .expect("processor initialized")
                    .push(raw, end)?
            }
        } else {
            &[]
        };
        if clip {
            let samples = if self.mode.clips() { cleaned } else { raw };
            // Keep the silence decision independent of the other output.
            if self.mode.clips() != self.mode.transcription() {
                self.clip_peak = samples
                    .iter()
                    .fold(self.clip_peak, |peak, v| peak.max(v.abs()));
            }
            self.clip.append(samples);
        }
        let speech = if self.mode.transcription() {
            cleaned
        } else {
            raw
        };
        self.resampler.push_f32(speech, full_16k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_never_buffers_a_clip_or_initializes_clip_only_cleanup() -> Result<()> {
        let mut paths = AudioPaths::new(48000, VoiceCleanup::AudioClips, false)?;
        let mut text = vec![];
        paths.push(&[0.1; 3000], &mut text)?;
        paths.finish(&[0.2; 101], &mut text, false)?;
        assert_eq!(paths.clip.frames(), 0);
        assert!(paths.processor.is_none());
        assert_eq!(text.len(), 3101_usize.div_ceil(3));
        assert_eq!(
            AudioPaths::new(48000, VoiceCleanup::Both, false)?.mode,
            VoiceCleanup::Transcription
        );
        Ok(())
    }

    #[test]
    fn voice_cleanup_routes_the_same_pcm_to_each_requested_destination() -> Result<()> {
        let sample_rate = 48000;
        let x: Vec<_> = (0..9577).map(|i| (i as f32 * 0.027).sin() * 0.13).collect();
        let Some(mut model) = Processor::fixture(sample_rate)? else {
            return Ok(());
        };
        let clean = model.push(&x, true)?;
        for mode in VoiceCleanup::ALL {
            for audio_stop in [true, false] {
                let mut paths = AudioPaths::new(sample_rate, mode, true)?;
                if mode != VoiceCleanup::Off {
                    paths.processor = Processor::fixture(sample_rate)?.map(Box::new);
                }
                let mut actual = vec![];
                let mut parts = x.chunks_exact(654);
                for chunk in &mut parts {
                    paths.push(chunk, &mut actual)?;
                }
                let prefix = actual.clone();
                assert!(!prefix.is_empty());
                paths.finish(parts.remainder(), &mut actual, audio_stop)?;
                assert!(actual.starts_with(&prefix));
                let mut expected = vec![];
                let mut reference = StreamingResampler::new_live(sample_rate)?;
                let voice = if mode.transcription() { clean } else { &x };
                reference.push_f32(voice, &mut expected)?;
                reference.finish(&mut expected)?;
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() < 1e-5)
                );
                if !mode.transcription() {
                    assert_eq!(actual, expected);
                }
                if audio_stop {
                    let clip_data = if mode.clips() { clean } else { &x };
                    let mut expected_clip = AudioClip::new(sample_rate);
                    expected_clip.append(clip_data);
                    if mode.clips() {
                        assert_eq!(paths.clip.pcm().len(), expected_clip.pcm().len());
                        assert!(
                            paths
                                .clip
                                .pcm()
                                .iter()
                                .zip(expected_clip.pcm())
                                .all(|(&a, &b)| (i32::from(a) - i32::from(b)).abs() <= 1)
                        );
                    } else {
                        assert_eq!(paths.clip, expected_clip);
                    }
                    let peak = clip_data.iter().map(|v| v.abs()).fold(0_f32, f32::max);
                    assert!((paths.peak(true) - peak).abs() < 1e-5);
                } else {
                    assert!((paths.peak(false) - reference.peak_abs()).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quiet_room_bypasses_transcription_cleanup_and_noisy_room_engages() -> Result<()> {
        let sample_rate = 48_000u32;
        if Processor::fixture(sample_rate)?.is_none() {
            return Ok(());
        }

        // Helper: deterministic pseudo-random noise at target RMS.
        let make_noise = |len: usize, target_rms: f32, seed: u64| -> Vec<f32> {
            let mut state = seed;
            // Uniform[-1, 1] has RMS = 1/sqrt(3) ~= 0.57735.
            let scale = target_rms * 3.0f32.sqrt();
            (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                    u * scale
                })
                .collect()
        };

        // 1. Studio-quiet room (-65 dBFS = 0.000562 RMS) with speech burst (-26 dBFS = 0.05 RMS)
        //    in the middle: Transcription mode should NEVER open DPDFNet2 and finalize < 0.5 ms.
        let mut quiet_take = make_noise(sample_rate as usize, 0.00056, 0x1111); // 1.0 s
        for (i, s) in quiet_take[16_000..36_000].iter_mut().enumerate() {
            let t = i as f32 / sample_rate as f32;
            *s += 0.07 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
        }

        let mut paths = AudioPaths::new(sample_rate, VoiceCleanup::Transcription, true)?;
        paths.use_fixture = true;
        paths.adaptive_bypass = true;
        let mut out_16k = Vec::new();
        let mut chunks = quiet_take.chunks_exact(480);
        for chunk in &mut chunks {
            paths.push(chunk, &mut out_16k)?;
        }
        assert!(
            paths.processor.is_none(),
            "quiet-room Transcription should bypass DPDFNet2"
        );
        let t0 = std::time::Instant::now();
        paths.finish(chunks.remainder(), &mut out_16k, false)?;
        let finish_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(
            paths.processor.is_none(),
            "quiet-room Transcription finish should not open DPDFNet2"
        );
        assert!(
            finish_ms < 2.0,
            "quiet-room finish took {finish_ms:.3} ms (expected < 0.5 ms in release)"
        );

        let mut raw_ref = Vec::new();
        let mut resampler = StreamingResampler::new_live(sample_rate)?;
        resampler.push_f32(&quiet_take, &mut raw_ref)?;
        resampler.finish(&mut raw_ref)?;
        assert_eq!(out_16k, raw_ref);

        // 2. Studio-quiet room in VoiceCleanup::Both:
        //    - audio_stop == false (text-stop) drains raw tail without DPDFNet2 flush.
        //    - audio_stop == true (audio-stop) runs full DPDFNet2 flush for the clip.
        let mut both_text = AudioPaths::new(sample_rate, VoiceCleanup::Both, true)?;
        both_text.use_fixture = true;
        both_text.adaptive_bypass = true;
        let mut both_text_16k = Vec::new();
        for chunk in quiet_take.chunks(480) {
            both_text.push(chunk, &mut both_text_16k)?;
        }
        assert!(both_text.processor.is_some());
        let t_both = std::time::Instant::now();
        both_text.finish(&[], &mut both_text_16k, false)?;
        let both_text_ms = t_both.elapsed().as_secs_f64() * 1e3;
        assert_eq!(both_text_16k.len(), raw_ref.len());
        assert!(
            both_text_ms < 2.0,
            "quiet-room Both text-stop took {both_text_ms:.3} ms"
        );

        // 3. Noisy room (~-35 dBFS = 0.018 RMS) with 150 ms of CoreAudio startup zeros:
        //    startup zeros must NOT poison the floor; DPDFNet2 must engage seamlessly.
        let mut noisy_take = vec![0.0f32; 7_200]; // 150 ms startup zeros
        let mut noisy_body = make_noise(sample_rate as usize, 0.018, 0x2222);
        for (i, s) in noisy_body.iter_mut().enumerate() {
            let t = i as f32 / sample_rate as f32;
            *s += 0.10 * (2.0 * std::f32::consts::PI * 180.0 * t).sin();
        }
        noisy_take.extend_from_slice(&noisy_body);

        let mut noisy_paths = AudioPaths::new(sample_rate, VoiceCleanup::Transcription, true)?;
        noisy_paths.use_fixture = true;
        noisy_paths.adaptive_bypass = true;
        let mut noisy_16k = Vec::new();
        for chunk in noisy_take.chunks(480) {
            noisy_paths.push(chunk, &mut noisy_16k)?;
        }
        assert!(
            noisy_paths.processor.is_some(),
            "noisy room (>= -52 dBFS) must engage DPDFNet2 even after startup zeros"
        );
        noisy_paths.finish(&[], &mut noisy_16k, false)?;

        let mut noisy_raw_16k = Vec::new();
        let mut resampler = StreamingResampler::new_live(sample_rate)?;
        resampler.push_f32(&noisy_take, &mut noisy_raw_16k)?;
        resampler.finish(&mut noisy_raw_16k)?;
        assert_eq!(noisy_16k.len(), noisy_raw_16k.len());
        assert!(
            noisy_16k
                .iter()
                .zip(&noisy_raw_16k)
                .any(|(a, b)| (a - b).abs() > 0.005),
            "noisy room output must reflect DPDFNet2 cleanup"
        );

        // 4. Opt-out (adaptive_bypass = false) forces DPDFNet2 even in a studio-quiet room.
        let mut forced = AudioPaths::new(sample_rate, VoiceCleanup::Transcription, true)?;
        forced.use_fixture = true;
        forced.adaptive_bypass = false;
        let mut forced_16k = Vec::new();
        for chunk in quiet_take.chunks(480) {
            forced.push(chunk, &mut forced_16k)?;
        }
        assert!(
            forced.processor.is_some(),
            "adaptive_bypass = false must always open DPDFNet2"
        );
        forced.finish(&[], &mut forced_16k, false)?;
        assert_eq!(forced_16k.len(), raw_ref.len());

        Ok(())
    }
}
