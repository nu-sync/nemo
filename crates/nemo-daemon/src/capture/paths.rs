//! Route a single continuous microphone timeline to capture and recognition.
//! The choice is fixed at Start, before the user chooses how to finish.
use crate::{audio_clip::AudioClip, settings::VoiceCleanup, voice_cleanup::Processor};
use anyhow::{Context, Result, ensure};
use nemo_audio::resample::StreamingResampler;

pub(super) struct AudioPaths {
    mode: VoiceCleanup,
    processor: Option<Box<Processor>>,
    keep_clip: bool,
    clip_peak: f32,
    pub(super) clip: AudioClip,
    resampler: StreamingResampler,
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
        })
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
        // Avoid flushing the clip-only model when Stop requests text. A
        // processing failure must never silently substitute raw microphone audio.
        let need_cleanup = self.mode.transcription() || (clip && self.mode.clips());
        let cleaned = if need_cleanup && (self.processor.is_some() || !raw.is_empty()) {
            let processor = match self.processor.as_mut() {
                Some(loaded) => loaded,
                None => {
                    self.processor
                        .insert(Box::new(Processor::open(self.clip.sample_rate()).context(
                        "Voice cleanup could not start. Try turning it off in Dictation settings",
                    )?))
                }
            };
            processor.push(raw, end)?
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
}
