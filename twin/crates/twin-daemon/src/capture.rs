//! Lock-free CoreAudio capture (`cpal`) -> SPSC ring -> persistent audio worker thread.
//!
//! Real-time safety contract:
//! - The CoreAudio data callback performs ZERO locks, ZERO heap allocations, ZERO
//!   channel sends, and ZERO syscalls/logging. It downmixes interleaved input into a
//!   fixed stack array and pushes into `twin_audio::spsc::Producer<f32>`.
//! - The CoreAudio error callback sets only a single `AtomicBool` (no `Mutex<Option<String>>`).
//! - One persistent `twin-audio-worker` thread lives for the lifetime of the daemon:
//!   idle when not recording (zero wakeups), draining the SPSC ring every ~20 ms while
//!   recording, running `StreamingResampler` (48->16 kHz vDSP FIR), tracking peak
//!   silence & incremental CRC-32, streaming 50 ms `AUDIO_16K` deltas directly to the
//!   engine worker, and closing `cpal::Stream` AFTER handing off `StopTail` so CoreAudio
//!   teardown (~18 ms) never sits on the Stop-to-paste critical path.

use crate::{
    audio_devices::{Inputs, Microphone},
    engine_worker::{EngineCmd, EngineWorkerHandle},
    telemetry::Telemetry,
};
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    FromSample, Sample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use twin_audio::{
    SILENCE_FLOOR,
    resample::StreamingResampler,
    spsc::{self, Consumer, Producer},
};
use twin_protocol::Crc32;

/// 20 ms SPSC drain cadence while recording (wakes immediately on Stop/Cancel).
const DRAIN_INTERVAL: Duration = Duration::from_millis(20);
/// 50 ms streaming stride at 16 kHz mono (`AUDIO_16K` wire deltas).
pub const STREAM_STRIDE_16K: usize = 800;
/// SPSC ring capacity: 131,072 mono f32 samples (~2.7 s @ 48 kHz; power-of-two).
const SPSC_CAPACITY: usize = 131_072;
/// Fixed stack scratch size inside the real-time CoreAudio callback (zero heap allocs).
const RT_STACK_CHUNK: usize = 512;
/// Maximum single recording length (prevents unbounded memory growth if left open).
const MAX_RECORDING_SECONDS: usize = 120;

/// Real-time safe downmix & wait-free push into `twin_audio::spsc::Producer<f32>`.
///
/// Guarantees: ZERO locks, ZERO heap allocations, ZERO channel sends, ZERO syscalls.
#[inline]
pub fn rt_push_interleaved<T: Sample>(
    data: &[T],
    channels: usize,
    active: &AtomicBool,
    producer: &Producer<f32>,
    dropped: &AtomicU64,
) where
    f32: FromSample<T>,
{
    if !active.load(Ordering::Relaxed) || data.is_empty() {
        return;
    }
    let ch = channels.max(1);
    let mut stack_buf = [0.0f32; RT_STACK_CHUNK];
    let mut len = 0usize;

    if ch == 1 {
        for &s in data {
            stack_buf[len] = f32::from_sample(s);
            len += 1;
            if len == RT_STACK_CHUNK {
                let pushed = producer.push_slice(&stack_buf);
                if pushed < len {
                    dropped.fetch_add((len - pushed) as u64, Ordering::Relaxed);
                }
                len = 0;
            }
        }
    } else {
        let inv_ch = 1.0 / (ch as f32);
        for frame in data.chunks_exact(ch) {
            let mut sum = 0.0f32;
            for &s in frame {
                sum += f32::from_sample(s);
            }
            stack_buf[len] = sum * inv_ch;
            len += 1;
            if len == RT_STACK_CHUNK {
                let pushed = producer.push_slice(&stack_buf);
                if pushed < len {
                    dropped.fetch_add((len - pushed) as u64, Ordering::Relaxed);
                }
                len = 0;
            }
        }
    }

    if len > 0 {
        let pushed = producer.push_slice(&stack_buf[..len]);
        if pushed < len {
            dropped.fetch_add((len - pushed) as u64, Ordering::Relaxed);
        }
    }
}

/// An open live audio capture stream. Dropping `_guard` closes the stream.
pub struct LiveStream {
    pub sample_rate: u32,
    pub microphone: Microphone,
    pub _guard: Box<dyn Send>,
}

/// Pluggable capture backend (CoreAudio `cpal` in production; synthetic SPSC source in tests).
pub trait CaptureBackend: Send + Sync + 'static {
    fn open(
        &self,
        selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
    ) -> Result<LiveStream>;
}

/// Production macOS CoreAudio capture backend using `cpal` with a wait-free RT callback.
pub struct CoreAudioCapture;

impl CoreAudioCapture {
    fn open_device(
        microphone: &Microphone,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
    ) -> Result<LiveStream> {
        let device = cpal::default_host()
            .device_by_id(&microphone.id.parse()?)
            .context("Microphone disconnected before recording started")?;
        ensure!(
            device.supports_input(),
            "Selected audio device has no input stream"
        );
        let supported = device.default_input_config().context(
            "Cannot open microphone. Check System Settings -> Privacy & Security -> Microphone",
        )?;
        let sample_rate = supported.sample_rate();
        let channels = usize::from(supported.channels()).max(1);
        let config: cpal::StreamConfig = supported.clone().into();

        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => build_rt_stream::<f32>(
                &device,
                &config,
                channels,
                producer,
                active,
                dropped,
                stream_error,
            )?,
            cpal::SampleFormat::I16 => build_rt_stream::<i16>(
                &device,
                &config,
                channels,
                producer,
                active,
                dropped,
                stream_error,
            )?,
            cpal::SampleFormat::U16 => build_rt_stream::<u16>(
                &device,
                &config,
                channels,
                producer,
                active,
                dropped,
                stream_error,
            )?,
            fmt => bail!("Unsupported microphone sample format: {fmt}"),
        };
        stream.play().context("start CoreAudio input stream")?;
        Ok(LiveStream {
            sample_rate,
            microphone: microphone.clone(),
            _guard: Box::new(stream),
        })
    }
}

fn build_rt_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    producer: Producer<f32>,
    active: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let err_flag = Arc::clone(&stream_error);
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _info: &cpal::InputCallbackInfo| {
            // Strictly wait-free: no locks, no allocations, no channel sends.
            rt_push_interleaved(data, channels, &active, &producer, &dropped);
        },
        move |_err| {
            // Strictly wait-free: single atomic store.
            err_flag.store(true, Ordering::Release);
        },
        None,
    )?;
    Ok(stream)
}

impl CaptureBackend for CoreAudioCapture {
    fn open(
        &self,
        selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
    ) -> Result<LiveStream> {
        let inputs = Inputs::current()?;
        let mic = inputs
            .resolve(selected)
            .context("No microphone available. Connect an input device")?;
        match Self::open_device(mic, producer, active, dropped, stream_error) {
            Ok(stream) => Ok(stream),
            Err(err) => Err(err).with_context(|| format!("Could not open microphone {}", mic.name)),
        }
    }
}

/// Notifications emitted by `AudioWorker` back to the UI/control layer.
#[derive(Debug)]
pub enum AudioEvent {
    Started {
        session_id: u32,
        microphone: Microphone,
        sample_rate: u32,
    },
    StartFailed {
        session_id: u32,
        error: String,
    },
    FinishedSilence {
        session_id: u32,
        audio_seconds: f64,
        audio_finalize_ms: f64,
    },
    StreamError {
        session_id: u32,
        error: String,
    },
    Canceled {
        session_id: u32,
    },
}

enum AudioCmd {
    Start {
        session_id: u32,
        selected_mic: Option<Microphone>,
        want_draft: bool,
        canceled: Arc<AtomicBool>,
    },
    Stop {
        session_id: u32,
        stopped_at: Instant,
    },
    Cancel {
        session_id: u32,
    },
    Shutdown,
}

/// Handle to the single persistent `twin-audio-worker` thread.
pub struct AudioWorker {
    tx: mpsc::Sender<AudioCmd>,
    /// Shared active-capture gate flipped immediately at Stop to freeze the audio
    /// boundary before `cpal::Stream` teardown.
    active_gate: Arc<AtomicBool>,
    /// Latest drained input RMS level (`f32::to_bits()`) for the live waveform meter.
    /// Updated lock-free every 20 ms while recording; zero overhead while idle.
    live_rms: Arc<AtomicU32>,
    handle: Option<JoinHandle<()>>,
}

impl AudioWorker {
    pub fn spawn(
        backend: Arc<dyn CaptureBackend>,
        engine: EngineWorkerHandle,
        telemetry: Telemetry,
        on_event: Arc<dyn Fn(AudioEvent) + Send + Sync>,
    ) -> Result<Self> {
        let (tx, rx) = mpsc::channel();
        let active_gate = Arc::new(AtomicBool::new(false));
        let live_rms = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let gate_worker = Arc::clone(&active_gate);
        let rms_worker = Arc::clone(&live_rms);
        let handle = thread::Builder::new()
            .name("twin-audio-worker".into())
            .spawn(move || {
                run_audio_worker(
                    rx,
                    gate_worker,
                    rms_worker,
                    backend,
                    engine,
                    telemetry,
                    on_event,
                );
            })
            .context("spawn twin-audio-worker")?;
        Ok(Self {
            tx,
            active_gate,
            live_rms,
            handle: Some(handle),
        })
    }

    /// Read the most recent captured RMS amplitude (`0.0..=1.0`) without locking.
    pub fn live_rms(&self) -> f32 {
        f32::from_bits(self.live_rms.load(Ordering::Relaxed))
    }

    pub fn start(
        &self,
        session_id: u32,
        selected_mic: Option<Microphone>,
        want_draft: bool,
        canceled: Arc<AtomicBool>,
    ) {
        let _ = self.tx.send(AudioCmd::Start {
            session_id,
            selected_mic,
            want_draft,
            canceled,
        });
    }

    /// Immediately freeze the RT audio gate and instruct the persistent audio worker
    /// to finalize the tail and hand off `StopTail` directly to the engine worker.
    pub fn stop(&self, session_id: u32, stopped_at: Instant) {
        self.active_gate.store(false, Ordering::Release);
        let _ = self.tx.send(AudioCmd::Stop {
            session_id,
            stopped_at,
        });
    }

    pub fn cancel(&self, session_id: u32) {
        self.active_gate.store(false, Ordering::Release);
        let _ = self.tx.send(AudioCmd::Cancel { session_id });
    }

    pub fn shutdown(&mut self) {
        self.active_gate.store(false, Ordering::Release);
        let _ = self.tx.send(AudioCmd::Shutdown);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ActiveSession {
    session_id: u32,
    sample_rate: u32,
    want_draft: bool,
    canceled: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
    consumer: Consumer<f32>,
    resampler: StreamingResampler,
    crc: Crc32,
    sent_offset: usize,
    total_input_samples: usize,
    stream: LiveStream,
}

fn run_audio_worker(
    rx: mpsc::Receiver<AudioCmd>,
    active_gate: Arc<AtomicBool>,
    live_rms: Arc<AtomicU32>,
    backend: Arc<dyn CaptureBackend>,
    engine: EngineWorkerHandle,
    telemetry: Telemetry,
    on_event: Arc<dyn Fn(AudioEvent) + Send + Sync>,
) {
    let mut drain_buf: Vec<f32> = Vec::with_capacity(4096);
    let mut full_16k: Vec<f32> = Vec::with_capacity(16_000 * 16);
    let mut active: Option<ActiveSession> = None;

    loop {
        let next_cmd = if active.is_some() {
            match rx.recv_timeout(DRAIN_INTERVAL) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        };

        // Drain SPSC on every tick while recording.
        if let Some(sess) = active.as_mut() {
            if let Err(err) =
                drain_and_stream(sess, &mut drain_buf, &mut full_16k, &engine, &live_rms)
            {
                let sid = sess.session_id;
                active_gate.store(false, Ordering::Release);
                live_rms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                active = None;
                full_16k.clear();
                engine.send(EngineCmd::DiscardSession { session_id: sid });
                on_event(AudioEvent::StreamError {
                    session_id: sid,
                    error: format!("{err:#}"),
                });
            } else if sess.stream_error.load(Ordering::Acquire) {
                let sid = sess.session_id;
                active_gate.store(false, Ordering::Release);
                live_rms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                active = None;
                full_16k.clear();
                engine.send(EngineCmd::DiscardSession { session_id: sid });
                on_event(AudioEvent::StreamError {
                    session_id: sid,
                    error: "CoreAudio input stream reported a hardware error".into(),
                });
            } else if sess.total_input_samples >= sess.sample_rate as usize * MAX_RECORDING_SECONDS
            {
                // Auto-finalize cleanly if max recording cap is reached.
                live_rms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                let sess = active.take().unwrap();
                finalize_session(
                    sess,
                    Instant::now(),
                    &active_gate,
                    &mut drain_buf,
                    &mut full_16k,
                    &engine,
                    &telemetry,
                    &on_event,
                );
            }
        }

        let Some(cmd) = next_cmd else {
            continue;
        };

        match cmd {
            AudioCmd::Start {
                session_id,
                selected_mic,
                want_draft,
                canceled,
            } => {
                if canceled.load(Ordering::Acquire) {
                    on_event(AudioEvent::Canceled { session_id });
                    continue;
                }
                // Drop any lingering stream defensively.
                active_gate.store(false, Ordering::Release);
                active = None;
                full_16k.clear();
                if full_16k.capacity() < 16_000 * 16 {
                    full_16k.reserve(16_000 * 16);
                }
                drain_buf.clear();

                let open_started = Instant::now();
                let (producer, consumer) = spsc::channel::<f32>(SPSC_CAPACITY);
                let dropped = Arc::new(AtomicU64::new(0));
                let stream_error = Arc::new(AtomicBool::new(false));
                active_gate.store(true, Ordering::Release);

                match backend.open(
                    selected_mic.as_ref(),
                    producer,
                    Arc::clone(&active_gate),
                    Arc::clone(&dropped),
                    Arc::clone(&stream_error),
                ) {
                    Ok(stream) => {
                        let open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
                        if canceled.load(Ordering::Acquire) {
                            active_gate.store(false, Ordering::Release);
                            drop(stream);
                            on_event(AudioEvent::Canceled { session_id });
                            continue;
                        }
                        match StreamingResampler::new_live(stream.sample_rate) {
                            Ok(resampler) => {
                                let mic = stream.microphone.clone();
                                let sr = stream.sample_rate;
                                telemetry.emit(
                                    Some(session_id),
                                    "capture_start",
                                    serde_json::json!({
                                        "microphone_start_ms": open_ms,
                                        "sample_rate": sr,
                                        "success": true,
                                    }),
                                );
                                active = Some(ActiveSession {
                                    session_id,
                                    sample_rate: sr,
                                    want_draft,
                                    canceled,
                                    dropped,
                                    stream_error,
                                    consumer,
                                    resampler,
                                    crc: Crc32::new(),
                                    sent_offset: 0,
                                    total_input_samples: 0,
                                    stream,
                                });
                                on_event(AudioEvent::Started {
                                    session_id,
                                    microphone: mic,
                                    sample_rate: sr,
                                });
                            }
                            Err(err) => {
                                active_gate.store(false, Ordering::Release);
                                drop(stream);
                                telemetry.emit(
                                    Some(session_id),
                                    "capture_start",
                                    serde_json::json!({
                                        "microphone_start_ms": open_ms,
                                        "success": false,
                                        "error": format!("{err:#}"),
                                    }),
                                );
                                on_event(AudioEvent::StartFailed {
                                    session_id,
                                    error: format!("{err:#}"),
                                });
                            }
                        }
                    }
                    Err(err) => {
                        active_gate.store(false, Ordering::Release);
                        let open_ms = open_started.elapsed().as_secs_f64() * 1000.0;
                        telemetry.emit(
                            Some(session_id),
                            "capture_start",
                            serde_json::json!({
                                "microphone_start_ms": open_ms,
                                "success": false,
                                "error": format!("{err:#}"),
                            }),
                        );
                        on_event(AudioEvent::StartFailed {
                            session_id,
                            error: format!("{err:#}"),
                        });
                    }
                }
            }
            AudioCmd::Stop {
                session_id,
                stopped_at,
            } => {
                live_rms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                if let Some(sess) = active.take() {
                    if sess.session_id == session_id {
                        finalize_session(
                            sess,
                            stopped_at,
                            &active_gate,
                            &mut drain_buf,
                            &mut full_16k,
                            &engine,
                            &telemetry,
                            &on_event,
                        );
                    } else {
                        // Put back mismatched session (cannot occur under single-session state).
                        active = Some(sess);
                    }
                }
            }
            AudioCmd::Cancel { session_id } => {
                active_gate.store(false, Ordering::Release);
                live_rms.store(0.0_f32.to_bits(), Ordering::Relaxed);
                if let Some(sess) = active.take() {
                    drop(sess.stream);
                }
                full_16k.clear();
                drain_buf.clear();
                engine.send(EngineCmd::CancelSession { session_id });
                on_event(AudioEvent::Canceled { session_id });
            }
            AudioCmd::Shutdown => {
                active_gate.store(false, Ordering::Release);
                if let Some(sess) = active.take() {
                    drop(sess.stream);
                }
                break;
            }
        }
    }
}

fn drain_and_stream(
    sess: &mut ActiveSession,
    drain_buf: &mut Vec<f32>,
    full_16k: &mut Vec<f32>,
    engine: &EngineWorkerHandle,
    live_rms: &AtomicU32,
) -> Result<()> {
    drain_buf.clear();
    let count = sess.consumer.drain_into(drain_buf);
    if count == 0 {
        return Ok(());
    }
    let sum_sq: f32 = drain_buf.iter().map(|&s| s * s).sum();
    let rms = (sum_sq / count as f32).sqrt().clamp(0.0, 1.0);
    live_rms.store(rms.to_bits(), Ordering::Relaxed);
    sess.total_input_samples += count;
    let prev_len = full_16k.len();
    sess.resampler.push_f32(drain_buf, full_16k)?;
    if full_16k.len() > prev_len {
        sess.crc.update_f32(&full_16k[prev_len..]);
    }
    // Stream 50 ms deltas (`AUDIO_16K`) while recording is open.
    if full_16k.len().saturating_sub(sess.sent_offset) >= STREAM_STRIDE_16K {
        let delta = full_16k[sess.sent_offset..].to_vec();
        let offset = sess.sent_offset as u64;
        sess.sent_offset = full_16k.len();
        engine.send(EngineCmd::AudioChunk {
            session_id: sess.session_id,
            sample_offset: offset,
            samples: delta,
            want_draft: sess.want_draft,
            canceled: Arc::clone(&sess.canceled),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_session(
    mut sess: ActiveSession,
    stopped_at: Instant,
    active_gate: &AtomicBool,
    drain_buf: &mut Vec<f32>,
    full_16k: &mut Vec<f32>,
    engine: &EngineWorkerHandle,
    telemetry: &Telemetry,
    on_event: &Arc<dyn Fn(AudioEvent) + Send + Sync>,
) {
    active_gate.store(false, Ordering::Release);

    // Final SPSC drain + right-edge FIR flush before tearing down CoreAudio stream.
    drain_buf.clear();
    let remaining = sess.consumer.drain_into(drain_buf);
    sess.total_input_samples += remaining;
    let prev_len = full_16k.len();
    let push_ok = sess.resampler.push_f32(drain_buf, full_16k);
    let finish_ok = push_ok.and_then(|()| sess.resampler.finish(full_16k));
    if full_16k.len() > prev_len {
        sess.crc.update_f32(&full_16k[prev_len..]);
    }

    let audio_finalize_ms = stopped_at.elapsed().as_secs_f64() * 1000.0;
    let audio_seconds = sess.total_input_samples as f64 / f64::from(sess.sample_rate.max(1));
    let dropped_frames = sess.dropped.load(Ordering::Relaxed);
    let sid = sess.session_id;

    // Extract stream handle so we drop it ONLY AFTER handing off `StopTail`!
    let stream_to_close = sess.stream;

    if let Err(err) = finish_ok {
        full_16k.clear();
        engine.send(EngineCmd::DiscardSession { session_id: sid });
        on_event(AudioEvent::StreamError {
            session_id: sid,
            error: format!("{err:#}"),
        });
        drop(stream_to_close);
        return;
    }

    if sess.canceled.load(Ordering::Acquire) {
        full_16k.clear();
        engine.send(EngineCmd::CancelSession { session_id: sid });
        on_event(AudioEvent::Canceled { session_id: sid });
        drop(stream_to_close);
        return;
    }

    if full_16k.is_empty() || sess.resampler.peak_abs() < SILENCE_FLOOR {
        full_16k.clear();
        engine.send(EngineCmd::DiscardSession { session_id: sid });
        telemetry.emit(
            Some(sid),
            "audio_silence",
            serde_json::json!({
                "audio_seconds": audio_seconds,
                "audio_finalize_ms": audio_finalize_ms,
                "peak_abs": sess.resampler.peak_abs(),
                "dropped_frames": dropped_frames,
            }),
        );
        on_event(AudioEvent::FinishedSilence {
            session_id: sid,
            audio_seconds,
            audio_finalize_ms,
        });
        drop(stream_to_close);
        return;
    }

    let tail = full_16k[sess.sent_offset..].to_vec();
    let total_samples = full_16k.len() as u64;
    let crc32 = sess.crc.finalize();
    // Move `full_16k` with zero copy and restore capacity lazily on next Start.
    let owned_full = std::mem::take(full_16k);

    engine.send(EngineCmd::StopTail {
        session_id: sid,
        total_samples,
        crc32,
        tail,
        full_16k: owned_full,
        canceled: sess.canceled,
        stopped_at,
        audio_finalize_ms,
        audio_seconds,
        dropped_frames,
    });

    // Teardown CoreAudio stream OFF the Stop-to-paste critical path!
    drop(stream_to_close);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_push_downmixes_stereo_and_respects_active_gate() {
        let (tx, rx) = spsc::channel::<f32>(16);
        let active = AtomicBool::new(true);
        let dropped = AtomicU64::new(0);

        // 4 stereo frames -> 4 mono averages.
        let stereo = [0.2f32, 0.6, -0.4, 0.4, 1.0, 1.0, -0.5, -0.5];
        rt_push_interleaved(&stereo, 2, &active, &tx, &dropped);
        assert_eq!(dropped.load(Ordering::Relaxed), 0);

        // Inactive gate drops incoming frames without touching SPSC.
        active.store(false, Ordering::Release);
        rt_push_interleaved(&[0.9f32, 0.9], 2, &active, &tx, &dropped);

        let mut out = Vec::new();
        rx.drain_into(&mut out);
        assert_eq!(out.len(), 4);
        assert!((out[0] - 0.4).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);
        assert!((out[3] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn rt_push_counts_overflow_without_blocking() {
        let (tx, rx) = spsc::channel::<f32>(4);
        let active = AtomicBool::new(true);
        let dropped = AtomicU64::new(0);
        let samples = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        rt_push_interleaved(&samples, 1, &active, &tx, &dropped);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        let mut out = Vec::new();
        rx.drain_into(&mut out);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4]);
    }
}
