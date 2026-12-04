use crate::{
    audio::{self, RecordingPreview},
    config::Config,
    engines::Engines,
    output, telemetry,
};
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::BufReader,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub enum Input {
    Recording,
    CapturedWav,
}

impl Input {
    fn silence_floor(self) -> f32 {
        match self {
            Input::Recording => audio::SILENCE_FLOOR,
            Input::CapturedWav => {
                // A mic sample just above the live threshold quantizes to 32.
                // 31 is the largest PCM magnitude the recorder always rejects.
                let scale = f32::from(i16::MAX);
                ((audio::SILENCE_FLOOR * scale).floor() - 1.0) / scale
            }
        }
    }
}

#[derive(serde::Serialize)]
pub struct ReplayResult {
    pub text: String,
    pub formatted: String,
    pub stop_to_text_ms: f64,
    pub preview_tokens: usize,
}

pub fn transcribe(
    path: &Path,
    input: Input,
    engines: &mut Engines,
    config: &Config,
    canceled: &AtomicBool,
) -> Result<ReplayResult> {
    with_frames(path, input, engines, config, canceled, |_, _| {})
}

pub fn with_frames(
    path: &Path,
    input: Input,
    engines: &mut Engines,
    config: &Config,
    canceled: &AtomicBool,
    mut frame: impl FnMut(f32, &RecordingPreview),
) -> Result<ReplayResult> {
    let (pcm, sample_rate) = read_pcm(path, input)?;
    let chunk_frames = (sample_rate as usize / 100).max(1);
    let scale = match input {
        Input::Recording => 32_768.0,
        // Nemo already quantized these samples with audio::wav. Invert its scale
        // so running normal finalization at Stop reproduces the same engine input.
        Input::CapturedWav => f32::from(i16::MAX),
    };
    engines.ready(canceled)?;

    let samples = Arc::new(Mutex::new(Vec::with_capacity(pcm.len())));
    let preview = config
        .recording_previews()
        .then(|| RecordingPreview::new(&samples, sample_rate));
    let started = Instant::now();
    let mut end = 0;
    let mut triggers = audio::RecordingTriggers::default();
    let mut speech_boundary_submissions = 0;
    for chunk in pcm.chunks(chunk_frames) {
        let start = end;
        end += chunk.len();
        let deadline = started + Duration::from_secs_f64(end as f64 / f64::from(sample_rate));
        thread::sleep(deadline.saturating_duration_since(Instant::now()));
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        let mut captured = samples.lock().unwrap();
        captured.extend(chunk.iter().map(|value| f32::from(*value) / scale));
        let rms = audio::block_rms(&captured[start..]);
        drop(captured);
        if end < pcm.len()
            && let Some(preview) = &preview
        {
            frame(rms, preview);
            triggers.dispatch(start..end, sample_rate, rms, config.nemo_fast, |work| {
                engines.recording_work(preview, work);
                speech_boundary_submissions +=
                    usize::from(work == audio::RecordingWork::SpeechBoundary);
            });
        }
    }

    let stopped = Instant::now();
    let _budget = engines.replay_stop(stopped, stopped.duration_since(started));
    let hint = preview
        .map(|preview| preview.ready())
        .unwrap_or_default()
        .for_frames(end);
    let wav = audio::finish_samples(&samples.lock().unwrap(), sample_rate, input.silence_floor())?;
    let raw = engines.transcribe(wav, canceled, &hint)?;
    let formatted = output::format_transcript(&raw, config.remove_trailing_period).to_owned();
    let elapsed_ms = stopped.elapsed().as_secs_f64() * 1_000.0;
    telemetry::emit(
        "recording_replay",
        serde_json::json!({"stop_to_text_ms": elapsed_ms, "preview_tokens": hint.tokens.len(), "speech_boundary_submissions": speech_boundary_submissions}),
    );
    Ok(ReplayResult {
        text: raw,
        formatted,
        stop_to_text_ms: elapsed_ms,
        preview_tokens: hint.tokens.len(),
    })
}

fn read_pcm(path: &Path, input: Input) -> Result<(Vec<i16>, u32)> {
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut reader = hound::WavReader::new(BufReader::new(file))?;
    let spec = reader.spec();
    let mono_pcm16 = spec.channels == 1
        && spec.bits_per_sample == 16
        && spec.sample_format == hound::SampleFormat::Int;
    match input {
        Input::Recording => ensure!(
            mono_pcm16 && spec.sample_rate == 48_000,
            "Recording replay requires a 48 kHz mono PCM16 WAV"
        ),
        Input::CapturedWav => ensure!(
            mono_pcm16 && spec.sample_rate > 0,
            "Captured WAV replay requires a mono PCM16 WAV with a positive sample rate"
        ),
    }
    ensure!(
        u64::from(reader.duration()) <= 300 * u64::from(spec.sample_rate),
        "WAV input exceeds the five-minute dictation limit"
    );
    let pcm = reader.samples::<i16>().collect::<Result<Vec<_>, _>>()?;
    if matches!(input, Input::CapturedWav) {
        ensure!(
            !pcm.contains(&i16::MIN),
            "Captured WAV contains -32768, which Nemo's recorder cannot emit"
        );
    }
    Ok((pcm, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::fake;

    #[test]
    fn captured_replay_sends_the_original_wav_to_the_engine() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("captured.wav");
        let config = Config {
            mtp_draft_tokens: Some(0),
            ..Config::default()
        };
        for (rate, peak) in [(44_100, i16::MAX), (48_000, i16::MAX), (48_000, 32)] {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&path, spec).unwrap();
            let samples = (-peak..=peak).cycle();
            let frames = (2 * peak as usize + 1).max(rate as usize / 4);
            for sample in samples.take(frames) {
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            let original = std::fs::read(&path).unwrap();
            let (backend, server) = fake::engine(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 16\r\nconnection: close\r\n\r\n{\"text\":\"test.\"}",
            );
            let mut engines = Engines::fake(backend, None);
            let reply = transcribe(
                &path,
                Input::CapturedWav,
                &mut engines,
                &config,
                &AtomicBool::new(false),
            )
            .unwrap();
            assert_eq!(reply.text, "test.");
            let request = server.join().unwrap();
            let start = request.windows(4).position(|word| word == b"RIFF").unwrap();
            assert!(request[start..].starts_with(&original));
            assert!(request[start + original.len()..].starts_with(b"\r\n--"));
        }
    }

    #[test]
    fn captured_replay_rejects_peaks_that_could_only_have_come_from_silence() {
        let scale = f32::from(i16::MAX);
        let samples = vec![-31.0 / scale; 12_000];
        assert!(
            audio::finish_samples(&samples, 48_000, Input::CapturedWav.silence_floor()).is_err()
        );
        let samples = vec![32.0 / scale; 12_000];
        assert!(audio::finish_samples(&samples, 48_000, Input::Recording.silence_floor()).is_err());
    }
}
