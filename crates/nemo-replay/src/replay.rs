//! Paced streaming replay & whole-file transcription matching Nemo v1's replay contract,
//! using zero-copy incremental 16 kHz FIR decimation and UDS `STOP_TAIL` finalization.

use crate::{
    conditions::{AtStop, Conditions, Watch},
    engine::Engine,
    format::format_transcript,
};
use anyhow::Result;
use clap::{Args, ValueEnum};
use nemo_audio::{SILENCE_FLOOR, resample::StreamingResampler, wav::read_mono_pcm16};
use nemo_protocol::{Crc32, FinalMetrics};
use serde::Serialize;
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CaptureFrames {
    #[value(name = "480")]
    TenMs,
    #[value(name = "512")]
    Device,
}

#[derive(Debug, Clone, Copy, Args)]
pub struct Pacing {
    /// Frames per callback at 48 kHz. The default is the original 10 ms schedule.
    #[arg(long, value_enum, default_value = "480")]
    capture_frames: CaptureFrames,
    /// Maximum deterministic callback delay. Stop stays at the exact audio boundary.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=4))]
    callback_jitter_ms: u8,
}

impl Pacing {
    pub fn is_default(self) -> bool {
        matches!(self.capture_frames, CaptureFrames::TenMs) && self.callback_jitter_ms == 0
    }

    fn tick_frames(self, sample_rate: u32) -> Result<usize> {
        match self.capture_frames {
            CaptureFrames::TenMs => Ok((sample_rate as usize / 100).max(1)),
            CaptureFrames::Device if sample_rate == 48_000 => Ok(512),
            CaptureFrames::Device => anyhow::bail!("512-frame replay requires 48 kHz PCM"),
        }
    }

    fn arrival(self, tick: usize, end: usize, sample_rate: u32, stop: Duration) -> Duration {
        let nominal = Duration::from_secs_f64(end as f64 / f64::from(sample_rate));
        if self.callback_jitter_ms == 0 {
            return nominal;
        }
        // Index-based jitter keeps both arms in sync, without accumulating drift.
        // The last partial callback may coincide with Stop but never arrives later.
        let phase = (tick as u64 + 1).wrapping_mul(2_654_435_761) & 0xffff;
        let delay_us = phase * u64::from(self.callback_jitter_ms) * 1000 / 0xffff;
        (nominal + Duration::from_micros(delay_us)).min(stop)
    }
}

#[derive(Debug, Serialize)]
pub struct ReplayReport {
    pub file: String,
    pub text: String,
    pub formatted: String,
    pub stop_to_text_ms: f64,
    pub rust_finalize_ms: f64,
    pub ipc_and_engine_ms: f64,
    pub mode: String,
    pub decision: String,
    pub audio_seconds: f64,
    pub tail_samples_sent: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_draft: Option<String>,
    pub metrics: FinalMetrics,
    /// Paced replay only. Missing where macOS does not answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conditions: Option<Conditions>,
}

pub fn transcribe_replay(
    path: &Path,
    engine: &mut Engine,
    remove_trailing_period: bool,
    want_draft: bool,
    clean_mode: bool,
    pacing: Pacing,
) -> Result<ReplayReport> {
    let (pcm, sample_rate) = read_mono_pcm16(path)?;
    let audio_seconds = pcm.len() as f64 / f64::from(sample_rate);
    let session_id = engine.alloc_session();

    let mut resampler = StreamingResampler::new(sample_rate)?;
    let expected_16k = if sample_rate == 48_000 {
        pcm.len().div_ceil(3)
    } else {
        pcm.len()
    };
    let mut full_16k: Vec<f32> = Vec::with_capacity(expected_16k);
    let mut crc = Crc32::new();

    let tick_frames = pacing.tick_frames(sample_rate)?;
    let recording_duration = Duration::from_secs_f64(audio_seconds);
    let stream_stride_16k = 800usize; // 50 ms @ 16 kHz
    let mut sent_offset: usize = 0;
    let mut end: usize = 0;
    let watch = engine.pid().and_then(Watch::start);
    let started = Instant::now();

    for (tick, chunk) in pcm.chunks(tick_frames).enumerate() {
        end += chunk.len();
        let arrival = pacing.arrival(tick, end, sample_rate, recording_duration);
        let deadline = started + arrival;
        if let Some(wait) = deadline.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        let prev_len = full_16k.len();
        resampler.push_i16(chunk, 32_768.0, &mut full_16k)?;
        if full_16k.len() > prev_len {
            crc.update_f32(&full_16k[prev_len..]);
        }

        // Stream 50 ms deltas while recording is open (strictly before Stop boundary).
        if arrival < recording_duration
            && full_16k.len().saturating_sub(sent_offset) >= stream_stride_16k
        {
            let delta = &full_16k[sent_offset..];
            engine.send_chunk(
                session_id,
                sent_offset as u64,
                delta,
                want_draft,
                clean_mode,
            )?;
            sent_offset = full_16k.len();
        }
    }

    let at_stop = watch.and_then(Watch::stop);
    // ---- STOP CLOCK STARTS HERE ----
    let stopped = Instant::now();
    let prev_len = full_16k.len();
    resampler.finish(&mut full_16k)?;
    if full_16k.len() > prev_len {
        crc.update_f32(&full_16k[prev_len..]);
    }
    let tail = &full_16k[sent_offset..];
    let tail_samples_sent = tail.len();
    let rust_finalize_ms = stopped.elapsed().as_secs_f64() * 1000.0;

    if resampler.peak_abs() < SILENCE_FLOOR {
        return Ok(ReplayReport {
            file: path.display().to_string(),
            text: String::new(),
            formatted: String::new(),
            stop_to_text_ms: rust_finalize_ms,
            rust_finalize_ms,
            ipc_and_engine_ms: 0.0,
            mode: "silence".into(),
            decision: "silence".into(),
            audio_seconds,
            tail_samples_sent,
            last_draft: None,
            metrics: FinalMetrics::default(),
            conditions: None,
        });
    }

    let ipc_start = Instant::now();
    let reply = engine.finish_tail(
        session_id,
        full_16k.len() as u64,
        crc.finalize(),
        tail,
        &full_16k,
        clean_mode,
    )?;
    let ipc_and_engine_ms = ipc_start.elapsed().as_secs_f64() * 1000.0;
    let formatted = format_transcript(&reply.text, remove_trailing_period).to_owned();
    let stop_to_text_ms = stopped.elapsed().as_secs_f64() * 1000.0;
    let conditions = at_stop.and_then(AtStop::finish);

    Ok(ReplayReport {
        file: path.display().to_string(),
        text: reply.text,
        formatted,
        stop_to_text_ms,
        rust_finalize_ms,
        ipc_and_engine_ms,
        mode: if reply.metrics.streamed != 0 {
            "streamed".into()
        } else {
            "whole".into()
        },
        decision: reply.metrics.decision().as_str().into(),
        audio_seconds,
        tail_samples_sent,
        last_draft: reply.last_draft,
        metrics: reply.metrics,
        conditions,
    })
}

pub fn transcribe_whole_file(
    path: &Path,
    engine: &mut Engine,
    remove_trailing_period: bool,
    clean_mode: bool,
) -> Result<ReplayReport> {
    let (pcm, sample_rate) = read_mono_pcm16(path)?;
    let audio_seconds = pcm.len() as f64 / f64::from(sample_rate);
    let session_id = engine.alloc_session();

    let stopped = Instant::now();
    let mut resampler = StreamingResampler::new(sample_rate)?;
    let mut full_16k =
        Vec::with_capacity(
            pcm.len()
                .div_ceil(if sample_rate == 48_000 { 3 } else { 1 }),
        );
    resampler.push_i16(&pcm, 32_768.0, &mut full_16k)?;
    resampler.finish(&mut full_16k)?;
    let rust_finalize_ms = stopped.elapsed().as_secs_f64() * 1000.0;

    let ipc_start = Instant::now();
    let reply = engine.transcribe_whole(session_id, &full_16k, clean_mode)?;
    let ipc_and_engine_ms = ipc_start.elapsed().as_secs_f64() * 1000.0;
    let formatted = format_transcript(&reply.text, remove_trailing_period).to_owned();
    let stop_to_text_ms = stopped.elapsed().as_secs_f64() * 1000.0;

    Ok(ReplayReport {
        file: path.display().to_string(),
        text: reply.text,
        formatted,
        stop_to_text_ms,
        rust_finalize_ms,
        ipc_and_engine_ms,
        mode: "whole".into(),
        decision: reply.metrics.decision().as_str().into(),
        audio_seconds,
        tail_samples_sent: full_16k.len(),
        last_draft: reply.last_draft,
        metrics: reply.metrics,
        conditions: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_delays_are_reproducible_and_keep_the_same_stop() {
        let total = 48_001;
        let stop = Duration::from_secs_f64(total as f64 / 48_000.0);
        for (frames, expected) in [(CaptureFrames::TenMs, 480), (CaptureFrames::Device, 512)] {
            let pacing = Pacing {
                capture_frames: frames,
                callback_jitter_ms: 4,
            };
            let tick_frames = pacing.tick_frames(48_000).unwrap();
            assert_eq!(tick_frames, expected);
            let mut previous = Duration::ZERO;
            for (tick, start) in (0..total).step_by(tick_frames).enumerate() {
                let end = (start + tick_frames).min(total);
                let nominal = Duration::from_secs_f64(end as f64 / 48_000.0);
                let arrival = pacing.arrival(tick, end, 48_000, stop);
                assert_eq!(arrival, pacing.arrival(tick, end, 48_000, stop));
                assert!(arrival >= previous && arrival >= nominal);
                assert!(arrival <= nominal + Duration::from_millis(4));
                if tick == 0 {
                    assert!(arrival > nominal);
                }
                previous = arrival;
            }
            assert_eq!(previous, stop);
        }
    }
}
