//! Explicit, file-only comparison harness for the signed app. No hotkey,
//! microphone, engine process, global preferences, clipboard or telemetry.
use super::paths::AudioPaths;
use crate::settings::VoiceCleanup;
use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavSpec, WavWriter};
use nemo_audio::wav::read_mono_pcm16;
use std::{
    fs::{DirBuilder, OpenOptions},
    io::BufWriter,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

fn save(path: &Path, rate: u32, samples: impl Iterator<Item = i16>) -> Result<()> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut wav = WavWriter::new(BufWriter::new(file), spec)?;
    for sample in samples {
        wav.write_sample(sample)?;
    }
    wav.finalize()?;
    Ok(())
}

struct Replay {
    paths: AudioPaths,
    speech: Vec<f32>,
    processing: Duration,
    final_drain: Duration,
}

fn replay(pcm: &[i16], rate: u32, mode: VoiceCleanup, clip: bool) -> Result<Replay> {
    let mut paths = AudioPaths::new(rate, mode, clip)?;
    let mut speech = Vec::new();
    let start = Instant::now();
    let block = rate as usize / 100;
    let mut chunks = pcm.chunks_exact(block);
    let mut raw = Vec::with_capacity(block);
    for chunk in &mut chunks {
        raw.clear();
        raw.extend(chunk.iter().map(|&s| f32::from(s) / 32768.));
        paths.push(&raw, &mut speech)?;
    }
    raw.clear();
    raw.extend(chunks.remainder().iter().map(|&s| f32::from(s) / 32768.));
    let stop = Instant::now();
    paths.finish(&raw, &mut speech, clip)?;
    let end = Instant::now();
    ensure!(
        (!clip || paths.clip.frames() == pcm.len())
            && speech.len() == pcm.len().div_ceil((rate / 16000) as usize),
        "Audio frame count changed"
    );
    Ok(Replay {
        paths,
        speech,
        processing: end - start,
        final_drain: end - stop,
    })
}

pub(crate) fn cleaned_speech(pcm: &[i16], rate: u32) -> Result<Vec<f32>> {
    Ok(replay(pcm, rate, VoiceCleanup::Transcription, false)?.speech)
}

pub fn preview_voice_cleanup(wav: &Path, output: &Path, mode: VoiceCleanup) -> Result<()> {
    let (pcm, rate) = read_mono_pcm16(wav)?;
    ensure!(
        !pcm.is_empty() && pcm.len() <= super::MAX_RECORDING_SECONDS * rate as usize,
        "Use a take up to {} minutes long",
        super::MAX_RECORDING_SECONDS / 60
    );
    ensure!(!output.try_exists()?, "Choose a new private output folder");
    let Replay {
        paths,
        speech,
        processing,
        final_drain,
    } = replay(&pcm, rate, mode, true)?;
    DirBuilder::new().mode(0o700).create(output)?;
    let clip = paths
        .clip
        .encode(output, &AtomicBool::new(false))?
        .context("Canceled")?;
    clip.persist_noclobber(output.join("clip.m4a"))?;
    save(
        &output.join("clip.wav"),
        rate,
        paths.clip.pcm().iter().copied(),
    )?;
    save(
        &output.join("speech.wav"),
        16000,
        speech.iter().map(|s| (s * 32768.).round() as i16),
    )?;
    println!(
        "{}",
        serde_json::json!({
            "voice_cleanup": mode, "rate": rate, "frames": pcm.len(),
            "speech_frames": speech.len(),
            "processing_ms": processing.as_secs_f64() * 1000.,
            "final_drain_ms": final_drain.as_secs_f64() * 1000.,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn preview_is_private_and_never_replaces_an_existing_run() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wav = dir.path().join("input.wav");
        let output = dir.path().join("result");
        save(
            &wav,
            48000,
            (0..4097).map(|i| if i == 201 { 4000 } else { 0 }),
        )?;
        preview_voice_cleanup(&wav, &output, VoiceCleanup::Off)?;
        assert_eq!(
            std::fs::metadata(&output)?.permissions().mode() & 0o777,
            0o700
        );
        for name in ["clip.m4a", "clip.wav", "speech.wav"] {
            assert_eq!(
                std::fs::metadata(output.join(name))?.permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(
            read_mono_pcm16(&wav)?,
            read_mono_pcm16(&output.join("clip.wav"))?
        );
        assert_eq!(
            read_mono_pcm16(&output.join("speech.wav"))?.0.len(),
            4097_usize.div_ceil(3)
        );
        assert!(preview_voice_cleanup(&wav, &output, VoiceCleanup::Both).is_err());
        Ok(())
    }

    #[test]
    fn no_bundle_means_no_silent_substitution_for_enhanced_files() {
        if !crate::voice_cleanup::available() {
            assert!(cleaned_speech(&[1; 4096], 48000).is_err());
        }
    }
}
