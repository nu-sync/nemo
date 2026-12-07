//! Paced streaming replay & whole-file transcription matching Nemo v1's replay contract,
//! using zero-copy incremental 16 kHz FIR decimation and UDS `STOP_TAIL` finalization.

use crate::{engine::Engine, format::format_transcript};
use anyhow::Result;
use serde::Serialize;
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};
use twin_audio::{SILENCE_FLOOR, resample::StreamingResampler, wav::read_mono_pcm16};
use twin_protocol::{Crc32, FinalMetrics};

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
}

pub fn transcribe_replay(
    path: &Path,
    engine: &mut Engine,
    remove_trailing_period: bool,
    want_draft: bool,
    clean_mode: bool,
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

    // Match v1's exact 10 ms capture pacing and 50 ms streaming cadence.
    let tick_frames = (sample_rate as usize / 100).max(1);
    let stream_stride_16k = 800usize; // 50 ms @ 16 kHz
    let mut sent_offset: usize = 0;
    let mut end: usize = 0;
    let started = Instant::now();

    for chunk in pcm.chunks(tick_frames) {
        end += chunk.len();
        let deadline = started + Duration::from_secs_f64(end as f64 / f64::from(sample_rate));
        if let Some(wait) = deadline.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        let prev_len = full_16k.len();
        resampler.push_i16(chunk, 32_768.0, &mut full_16k)?;
        if full_16k.len() > prev_len {
            crc.update_f32(&full_16k[prev_len..]);
        }

        // Stream 50 ms deltas while recording is open (strictly before Stop boundary).
        if end < pcm.len() && full_16k.len().saturating_sub(sent_offset) >= stream_stride_16k {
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
    })
}
