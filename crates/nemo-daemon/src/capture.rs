#![forbid(unsafe_code)]
//! Lock-free CoreAudio capture (`cpal`) -> SPSC ring -> persistent audio worker thread.
//!
//! Real-time safety & anti-spying capture contract (`Capture.tla`):
//! - Opening a live microphone stream requires consuming a linear [`RecordingPermit`]
//!   minted exclusively by [`crate::state::DaemonState::begin_start`].
//! - Dropping the underlying OS audio stream (`LiveStream::close`) ALWAYS precedes
//!   retiring the permit into a [`StreamClosedReceipt`], which unlocks `DaemonState`'s
//!   return to `Idle`.
//! - The CoreAudio data callback performs ZERO locks, ZERO heap allocations, ZERO
//!   channel sends, and ZERO syscalls/logging. When `active` is `false` (flipped
//!   synchronously at Stop/Cancel/Shutdown), incoming frames are dropped immediately.
//! - The CoreAudio error callback sets only a single `AtomicBool` (no `Mutex<Option<String>>`).
//! - One persistent `nemo-audio-worker` thread lives for the lifetime of the daemon:
//!   idle when not recording (zero wakeups), draining the SPSC ring every ~10 ms while
//!   recording, running `StreamingResampler` (48->16 kHz vDSP FIR), tracking peak
//!   silence & incremental CRC-32, streaming 50 ms `AUDIO_16K` deltas directly to the
//!   engine worker, closing `cpal::Stream` AFTER handing off zero-copy `StopTail` (so CoreAudio
//!   teardown ~18 ms never sits on the Stop-to-paste critical path), and then emitting
//!   `AudioEvent::StreamClosed { receipt }`.

mod levels;
mod paths;
#[cfg(feature = "native-capture")]
mod prepared;
#[cfg(feature = "native-capture")]
pub mod probe;
mod replay;
#[cfg(test)]
mod timing;
use levels::MeterLevel;
pub use levels::{VoiceBin, VoiceFrame, voice_bins};
use paths::AudioPaths;
pub(crate) use replay::cleaned_speech;
pub use replay::preview_voice_cleanup;

use crate::{
    audio_devices::{CaptureDevice, Inputs, Microphone},
    engine_worker::{EngineCmd, EngineWorkerHandle},
    session::Output,
    settings::VoiceCleanup,
    state::{RecordingPermit, StreamClosedReceipt},
    telemetry::Telemetry,
};
use anyhow::{Context, Result, bail, ensure};
use cpal::{
    FromSample, Sample, SizedSample,
    traits::{DeviceTrait, StreamTrait},
};
use nemo_audio::{
    SILENCE_FLOOR,
    spsc::{self, Consumer, Producer},
};
use nemo_protocol::Crc32;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// 5 ms monotonic SPSC drain cadence while recording so each 10 ms denoiser hop runs
/// promptly as soon as 480 samples arrive, leaving `< 1 hop` unconsumed at Stop
/// (wakes immediately on Stop/Cancel).
const DRAIN_INTERVAL: Duration = Duration::from_millis(5);
// Only the worker looks at the clock. The RT callback still performs just the
// gate checks and SPSC writes. Observe readiness promptly, then resume 10 ms ticks.
const FIRST_INPUT_INTERVAL: Duration = Duration::from_millis(2);
const FIRST_INPUT_TIMEOUT: Duration = Duration::from_secs(5);
/// 50 ms streaming stride at 16 kHz mono (`AUDIO_16K` wire deltas).
pub const STREAM_STRIDE_16K: usize = 800;
/// SPSC ring capacity: 131,072 mono f32 samples (~2.7 s @ 48 kHz; power-of-two).
const SPSC_CAPACITY: usize = 131_072;
/// Fixed stack scratch size inside the real-time CoreAudio callback (zero heap allocs).
const RT_STACK_CHUNK: usize = 512;
/// Longest single recording. Stops one that was left running, with a ten-second countdown.
pub(crate) const MAX_RECORDING_SECONDS: usize = 10 * 60;

/// Real-time safe zero-copy push for mono `f32` CoreAudio buffers directly into `Producer<f32>`.
///
/// Guarantees: ZERO locks, ZERO heap allocations, ZERO intermediate stack copy, ZERO syscalls.
#[inline]
pub fn rt_push_f32_mono(
    data: &[f32],
    active: &AtomicBool,
    producer: &Producer<f32>,
    dropped: &AtomicU64,
) {
    if !active.load(Ordering::Acquire) || data.is_empty() {
        return;
    }
    let pushed = producer.push_slice(data);
    if pushed < data.len() {
        dropped.fetch_add((data.len() - pushed) as u64, Ordering::Relaxed);
    }
}

/// Real-time safe downmix & wait-free push into `nemo_audio::spsc::Producer<f32>`.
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
    if !active.load(Ordering::Acquire) || data.is_empty() {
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

/// An open live audio capture stream bound to a unique linear [`RecordingPermit`].
///
/// Calling [`LiveStream::close`] drops the underlying OS audio stream FIRST and
/// only then retires the permit into a [`StreamClosedReceipt`].
pub struct LiveStream {
    pub sample_rate: u32,
    pub microphone: Microphone,
    permit: RecordingPermit,
    guard: Option<Box<dyn Send>>,
    timings: Option<OpenTimings>,
    #[cfg(feature = "native-capture")]
    native_error: Option<Arc<AtomicBool>>,
}

impl LiveStream {
    pub fn new(
        permit: RecordingPermit,
        sample_rate: u32,
        microphone: Microphone,
        guard: Box<dyn Send>,
    ) -> Self {
        Self {
            sample_rate,
            microphone,
            permit,
            guard: Some(guard),
            timings: None,
            #[cfg(feature = "native-capture")]
            native_error: None,
        }
    }

    pub fn session_id(&self) -> u32 {
        self.permit.session_id()
    }

    /// Close the underlying OS audio stream synchronously, then retire the linear
    /// capability permit and return its [`StreamClosedReceipt`].
    pub fn close(mut self) -> StreamClosedReceipt {
        drop(self.guard.take());
        self.permit.revoke()
    }
}

/// Pluggable capture backend (native CoreAudio or CPAL in production; synthetic SPSC source in tests).
///
/// Opening a stream requires consuming a [`RecordingPermit`]. On error the backend
/// returns the unconsumed permit so the worker can revoke it cleanly.
pub trait CaptureBackend: Send + Sync + 'static {
    /// Only register an inert callback here. Only open may activate input.
    #[cfg(feature = "native-capture")]
    fn prepare_idle(&self) {}

    #[allow(clippy::too_many_arguments)]
    fn open(
        &self,
        permit: RecordingPermit,
        selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        canceled: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
    ) -> std::result::Result<LiveStream, (anyhow::Error, RecordingPermit)>;
}

/// Production macOS CoreAudio capture backend using `cpal` with a wait-free RT callback.
pub struct CoreAudioCapture;

pub fn packaged_backend() -> Arc<dyn CaptureBackend> {
    #[cfg(feature = "native-capture")]
    if let Some(backend) = prepared::Native::configured() {
        return Arc::new(backend);
    }
    Arc::new(CoreAudioCapture)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputPath {
    Standard,
    Fast,
    #[cfg(test)]
    Native,
    #[cfg(any(test, feature = "native-capture"))]
    CompareCpal,
}

struct OpenTimings {
    #[cfg(any(test, feature = "native-capture"))]
    native: bool,
    #[cfg(feature = "native-capture")]
    native_frames: Option<u32>,
    discovery_ms: f64,
    config: ConfigTimings,
    build_ms: f64,
    play_ms: f64,
    cached: bool,
    refreshed: bool,
}

impl OpenTimings {
    fn backend(&self) -> &'static str {
        #[cfg(any(test, feature = "native-capture"))]
        if self.native {
            return "native_hal";
        }
        "cpal"
    }
}

#[derive(Default)]
struct ConfigTimings {
    capability_ms: f64,
    format_ms: f64,
    fast_path: bool,
}

impl ConfigTimings {
    fn probe(
        &mut self,
        input: &CaptureDevice,
        allow_fast: bool,
    ) -> Result<cpal::SupportedStreamConfig> {
        fn timed<T>(ms: &mut f64, read: impl FnOnce() -> T) -> T {
            let start = Instant::now();
            let value = read();
            *ms += start.elapsed().as_secs_f64() * 1000.0;
            value
        }

        if allow_fast
            && timed(&mut self.capability_ms, || input.builtin_input_only()).unwrap_or(false)
            && let Some(config) = timed(&mut self.format_ms, || input.current_input_format())
        {
            self.fast_path = true;
            return Ok(config);
        }

        // On any ambiguous HAL result, use the original CPAL preflight and
        // re-read the current format after it in case the route changed.
        ensure!(
            timed(&mut self.capability_ms, || input.device.supports_input()),
            "Selected audio device has no input stream"
        );
        timed(&mut self.format_ms, || {
            if let Some(config) = input.current_input_format() {
                return Ok(config);
            }
            input.device.default_input_config().context(
                "Cannot open microphone. Check System Settings -> Privacy & Security -> Microphone",
            )
        })
    }
}

/// CPAL consumes the unique producer when building the stream. Only retry
/// metadata lookup, before ownership or any audio can transfer.
fn prepare_input<T>(
    active: &AtomicBool,
    canceled: &AtomicBool,
    mut prepare: impl FnMut(bool) -> Result<T>,
) -> Result<T> {
    let allowed = || active.load(Ordering::Acquire) && !canceled.load(Ordering::Acquire);
    ensure!(allowed(), "Capture stopped before input discovery");
    let resolved = match prepare(false) {
        Err(_) if allowed() => prepare(true)?,
        result => result?,
    };
    ensure!(allowed(), "Capture stopped before opening the microphone");
    Ok(resolved)
}

impl CoreAudioCapture {
    #[allow(clippy::too_many_arguments)]
    fn open_device_stream(
        selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        canceled: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
        path: InputPath,
    ) -> Result<(Microphone, u32, Box<dyn Send>, OpenTimings)> {
        let mut discovery_ms = 0.0;
        let mut config_timings = ConfigTimings::default();
        let allow_fast = path != InputPath::Standard;
        let prepare = |refresh| -> Result<_> {
            let started = Instant::now();
            let resolved = Inputs::capture_device(selected, refresh);
            discovery_ms += started.elapsed().as_secs_f64() * 1000.0;
            let input = resolved?;
            let supported = config_timings.probe(&input, allow_fast);
            Ok((input, supported?, refresh))
        };
        let (input, supported, refreshed) = prepare_input(&active, &canceled, prepare)?;

        #[cfg(any(test, feature = "native-capture"))]
        if !matches!(path, InputPath::Standard | InputPath::Fast) {
            ensure!(
                selected == Some(&input.microphone)
                    && config_timings.fast_path
                    && supported.channels() == 1
                    && supported.sample_format() == cpal::SampleFormat::F32
                    && !input.running_somewhere()?,
                "timing test route changed or busy"
            );
        }
        let sample_rate = supported.sample_rate();
        let channels = usize::from(supported.channels()).max(1);
        let config = supported.config();

        let build_started = Instant::now();
        #[cfg(test)]
        if path == InputPath::Native {
            ensure!(config_timings.fast_path, "ineligible input");
            let gate = Arc::clone(&active);
            let stop = Arc::clone(&canceled);
            let mut stream = input.register_mono(sample_rate, stream_error, move |data| {
                if !stop.load(Ordering::Acquire) {
                    rt_push_f32_mono(data, &gate, &producer, &dropped);
                }
            })?;
            let play_started = Instant::now();
            ensure!(
                active.load(Ordering::Acquire) && !canceled.load(Ordering::Acquire),
                "canceled before start"
            );
            stream.start()?;
            let timings = OpenTimings {
                native: true,
                #[cfg(feature = "native-capture")]
                native_frames: None,
                discovery_ms,
                config: config_timings,
                build_ms: play_started.duration_since(build_started).as_secs_f64() * 1000.0,
                play_ms: play_started.elapsed().as_secs_f64() * 1000.0,
                cached: input.cached,
                refreshed,
            };
            return Ok((input.microphone, sample_rate, Box::new(stream), timings));
        }
        let device = input.device;
        let stream = match (supported.sample_format(), channels) {
            (cpal::SampleFormat::F32, 1) => build_rt_stream_f32_mono(
                &device,
                &config,
                producer,
                active,
                canceled,
                dropped,
                stream_error,
            )?,
            (cpal::SampleFormat::F32, _) => build_rt_stream::<f32>(
                &device,
                &config,
                channels,
                producer,
                active,
                canceled,
                dropped,
                stream_error,
            )?,
            (cpal::SampleFormat::I16, _) => build_rt_stream::<i16>(
                &device,
                &config,
                channels,
                producer,
                active,
                canceled,
                dropped,
                stream_error,
            )?,
            (cpal::SampleFormat::U16, _) => build_rt_stream::<u16>(
                &device,
                &config,
                channels,
                producer,
                active,
                canceled,
                dropped,
                stream_error,
            )?,
            (fmt, _) => bail!("Unsupported microphone sample format: {fmt}"),
        };
        let play_started = Instant::now();
        stream.play().context("start CoreAudio input stream")?;
        let timings = OpenTimings {
            #[cfg(any(test, feature = "native-capture"))]
            native: false,
            #[cfg(feature = "native-capture")]
            native_frames: None,
            discovery_ms,
            config: config_timings,
            build_ms: play_started.duration_since(build_started).as_secs_f64() * 1000.0,
            play_ms: play_started.elapsed().as_secs_f64() * 1000.0,
            cached: input.cached,
            refreshed,
        };
        Ok((input.microphone, sample_rate, Box::new(stream), timings))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_rt_stream_f32_mono(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    producer: Producer<f32>,
    active: Arc<AtomicBool>,
    canceled: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
) -> Result<cpal::Stream> {
    let err_flag = Arc::clone(&stream_error);
    let stream = device.build_input_stream(
        config,
        move |data: &[f32], _info: &cpal::InputCallbackInfo| {
            // Strictly wait-free direct push with zero intermediate stack copy.
            if !canceled.load(Ordering::Acquire) {
                rt_push_f32_mono(data, &active, &producer, &dropped);
            }
        },
        move |_err| {
            // Strictly wait-free: single atomic store.
            err_flag.store(true, Ordering::Release);
        },
        None,
    )?;
    Ok(stream)
}

#[allow(clippy::too_many_arguments)]
fn build_rt_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    producer: Producer<f32>,
    active: Arc<AtomicBool>,
    canceled: Arc<AtomicBool>,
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
            // Strictly wait-free: monotonic `canceled` veto + Stop `active` gate.
            if !canceled.load(Ordering::Acquire) {
                rt_push_interleaved(data, channels, &active, &producer, &dropped);
            }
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
        permit: RecordingPermit,
        selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        canceled: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        stream_error: Arc<AtomicBool>,
    ) -> std::result::Result<LiveStream, (anyhow::Error, RecordingPermit)> {
        let path = if std::env::var("NEMO_EXPERIMENT_HAL_INPUT").as_deref() == Ok("1") {
            InputPath::Fast
        } else {
            InputPath::Standard
        };
        #[cfg(feature = "native-capture")]
        let path = if std::env::var("NEMO_TEST_MICROPHONE").as_deref() == Ok("1") {
            InputPath::CompareCpal
        } else {
            path
        };
        match Self::open_device_stream(
            selected,
            producer,
            active,
            canceled,
            dropped,
            stream_error,
            path,
        ) {
            Ok((mic, sample_rate, stream, timings)) => {
                let mut live = LiveStream::new(permit, sample_rate, mic, stream);
                live.timings = Some(timings);
                Ok(live)
            }
            Err(err) => {
                Inputs::invalidate_cache();
                Err((err.context("Could not open microphone"), permit))
            }
        }
    }
}

/// Notifications emitted by `AudioWorker` back to the UI/control layer.
///
/// Every terminal audio event carries the linear [`StreamClosedReceipt`] proving
/// the OS capture stream is closed (or never opened).
#[derive(Debug)]
pub enum AudioEvent {
    /// Stream open. Queued Stop can proceed but nobody should cue speech yet.
    Started {
        session_id: u32,
        microphone: Microphone,
        sample_rate: u32,
    },
    /// Worker accepted the first nonempty buffer, including digital silence.
    Ready {
        session_id: u32,
        accepted_at: Instant,
    },
    LimitReached {
        session_id: u32,
        stopped_at: Instant,
    },
    StartFailed {
        receipt: StreamClosedReceipt,
        error: String,
    },
    /// CoreAudio stream teardown completed after handing off `StopTail`.
    StreamClosed {
        receipt: StreamClosedReceipt,
    },
    FinishedSilence {
        receipt: StreamClosedReceipt,
        audio_seconds: f64,
        audio_finalize_ms: f64,
    },
    StreamError {
        receipt: StreamClosedReceipt,
        error: String,
    },
    Canceled {
        receipt: StreamClosedReceipt,
    },
}

fn stopped_before_open(permit: RecordingPermit) -> AudioEvent {
    let elapsed = permit
        .context()
        .stopped
        .get()
        .map_or(0.0, |stop| stop.at.elapsed().as_secs_f64() * 1000.0);
    AudioEvent::FinishedSilence {
        receipt: permit.revoke(),
        audio_seconds: 0.0,
        audio_finalize_ms: elapsed,
    }
}

enum AudioCmd {
    Start {
        permit: RecordingPermit,
        selected_mic: Option<Microphone>,
        want_draft: bool,
        cleanup: VoiceCleanup,
        canceled: Arc<AtomicBool>,
        frozen: Arc<AtomicBool>,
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

/// Handle to the single persistent `nemo-audio-worker` thread.
pub struct AudioWorker {
    tx: mpsc::Sender<AudioCmd>,
    /// Shared active-capture gate flipped immediately at Stop/Cancel/Shutdown to
    /// freeze the audio boundary before `cpal::Stream` teardown.
    active_gate: Arc<AtomicBool>,
    /// Set even when Stop wins before the worker begins processing Start.
    frozen: Arc<AtomicBool>,
    levels: Arc<MeterLevel>,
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
        let levels = Arc::new(MeterLevel::default());
        let gate_worker = Arc::clone(&active_gate);
        let worker_levels = Arc::clone(&levels);
        let handle = thread::Builder::new()
            .name("nemo-audio-worker".into())
            .spawn(move || {
                run_audio_worker(
                    rx,
                    gate_worker,
                    worker_levels,
                    backend,
                    engine,
                    telemetry,
                    on_event,
                );
            })
            .context("spawn nemo-audio-worker")?;
        Ok(Self {
            tx,
            active_gate,
            frozen: Arc::new(AtomicBool::new(false)),
            levels,
            handle: Some(handle),
        })
    }

    /// The display consumes completed 5 ms bins without retaining the
    /// worker or posting an event per frame.
    pub fn level_reader(&self) -> impl Fn() -> VoiceFrame + 'static {
        let levels = Arc::clone(&self.levels);
        let cursor = std::cell::Cell::new(0);
        move || levels.read(&cursor)
    }

    /// Inspect whether the real-time capture gate is currently open.
    pub fn is_gate_open(&self) -> bool {
        self.active_gate.load(Ordering::Acquire) && !self.frozen.load(Ordering::Acquire)
    }

    pub fn start(
        &self,
        permit: RecordingPermit,
        selected_mic: Option<Microphone>,
        want_draft: bool,
        canceled: Arc<AtomicBool>,
    ) {
        self.start_with_cleanup(
            permit,
            selected_mic,
            want_draft,
            VoiceCleanup::Off,
            canceled,
        );
    }

    pub fn start_with_cleanup(
        &self,
        permit: RecordingPermit,
        selected_mic: Option<Microphone>,
        want_draft: bool,
        cleanup: VoiceCleanup,
        canceled: Arc<AtomicBool>,
    ) {
        // The linear permit guarantees the previous stream has already closed.
        self.frozen.store(false, Ordering::SeqCst);
        let _ = self.tx.send(AudioCmd::Start {
            permit,
            selected_mic,
            want_draft,
            cleanup,
            canceled,
            frozen: Arc::clone(&self.frozen),
        });
    }

    /// Freeze synchronously even during startup, before the controller can
    /// transition to finalizing and send Stop.
    pub fn freeze(&self) {
        self.frozen.store(true, Ordering::SeqCst);
        self.active_gate.store(false, Ordering::SeqCst);
    }

    /// Immediately freeze the RT audio gate and instruct the persistent audio worker
    /// to finalize the tail and hand off `StopTail` directly to the engine worker.
    pub fn stop(&self, session_id: u32, stopped_at: Instant) {
        self.freeze();
        let _ = self.tx.send(AudioCmd::Stop {
            session_id,
            stopped_at,
        });
    }

    pub fn cancel(&self, session_id: u32) {
        self.freeze();
        let _ = self.tx.send(AudioCmd::Cancel { session_id });
    }

    pub fn shutdown(&mut self) {
        self.freeze();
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
    opened_at: Instant,
    sample_rate: u32,
    want_draft: bool,
    canceled: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
    stream_error: Arc<AtomicBool>,
    consumer: Consumer<f32>,
    audio: AudioPaths,
    crc: Crc32,
    sent_offset: usize,
    total_input_samples: usize,
    stream: LiveStream,
}

fn run_audio_worker(
    rx: mpsc::Receiver<AudioCmd>,
    active_gate: Arc<AtomicBool>,
    levels: Arc<MeterLevel>,
    backend: Arc<dyn CaptureBackend>,
    engine: EngineWorkerHandle,
    telemetry: Telemetry,
    on_event: Arc<dyn Fn(AudioEvent) + Send + Sync>,
) {
    crate::set_thread_qos_user_interactive();

    let mut drain_buf: Vec<f32> = Vec::with_capacity(4096);
    // Lazily allocated on Start so idle daemon holds zero audio capture memory, and
    // recycled from `EngineWorker` across back-to-back dictations (released on idle/unload).
    let mut full_16k: Vec<f32> = Vec::new();
    let full_16k_pool: Arc<Mutex<Option<Vec<f32>>>> = Arc::new(Mutex::new(None));
    let mut recycled_ring: Option<(Producer<f32>, Consumer<f32>)> = None;
    let mut active: Option<ActiveSession> = None;
    let mut just_opened = false;
    let mut next_drain: Option<Instant> = None;

    loop {
        let next_cmd = if let Some(session) = &active {
            // CPAL may have already queued input by the time play() returns.
            let delay = if std::mem::take(&mut just_opened) {
                Duration::ZERO
            } else if session.total_input_samples == 0 {
                #[cfg(feature = "native-capture")]
                let interval = prepared::first_poll(
                    session
                        .stream
                        .timings
                        .as_ref()
                        .and_then(|t| t.native_frames),
                    session.opened_at.elapsed(),
                );
                #[cfg(not(feature = "native-capture"))]
                let interval = FIRST_INPUT_INTERVAL;
                interval
            } else {
                let now = Instant::now();
                let deadline = next_drain.unwrap_or_else(|| now + DRAIN_INTERVAL);
                next_drain = Some(deadline);
                deadline.saturating_duration_since(now)
            };
            match rx.recv_timeout(delay) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if session.total_input_samples > 0 {
                        let now = Instant::now();
                        let next = next_drain.map_or(now + DRAIN_INTERVAL, |d| {
                            let advanced = d + DRAIN_INTERVAL;
                            if advanced <= now {
                                now + DRAIN_INTERVAL
                            } else {
                                advanced
                            }
                        });
                        next_drain = Some(next);
                    }
                    None
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            next_drain = None;
            #[cfg(feature = "native-capture")]
            backend.prepare_idle();
            match rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        };

        // Drain SPSC on periodic ticks while recording, EXCEPT when Stop/Cancel/Shutdown
        // just arrived:
        // - On Stop, `finalize_session` drains the ring + flushes the FIR and sends ALL
        //   unsent samples in ONE `StopTail` frame, avoiding a stale `AudioChunk` 50 µs
        //   before `StopTail` that could launch a doomed GPU preview!
        // - On Cancel/Shutdown, skip resampling/CRC/streaming work entirely.
        let skip_tick_drain = matches!(
            next_cmd,
            Some(AudioCmd::Stop { .. } | AudioCmd::Cancel { .. } | AudioCmd::Shutdown)
        );
        // The controller freezes the gate before taking the destination
        // snapshot. Do not launch another preview in that interval.
        if !skip_tick_drain
            && active_gate.load(Ordering::Acquire)
            && let Some(sess) = active.as_mut()
        {
            drain_buf.clear();
            let count = sess.consumer.drain_into(&mut drain_buf);
            // Signal actual captured input before loading optional cleanup on
            // this worker. The callback keeps filling the ring during startup.
            if sess.total_input_samples == 0
                && count > 0
                && active_gate.load(Ordering::Acquire)
                && !sess.canceled.load(Ordering::Acquire)
                && !sess.stream_error.load(Ordering::Acquire)
            {
                let accepted_at = Instant::now();
                let session_id = sess.session_id;
                on_event(AudioEvent::Ready {
                    session_id,
                    accepted_at,
                });
                #[cfg(feature = "native-capture")]
                if let Some(t) = sess.stream.timings.as_ref().filter(|t| t.native) {
                    telemetry.emit(
                        Some(session_id),
                        "native_input_ready",
                        serde_json::json!({
                            "prepared": t.cached,
                            "requested_frames": t.native_frames,
                            "first_drain_frames": count,
                            "first_drain_nonzero": drain_buf.iter().any(|v| *v != 0.0),
                        }),
                    );
                }
                telemetry.emit(
                    Some(session_id),
                    "capture_first_input",
                    serde_json::json!({
                        "session_kind": sess.stream.permit.context().kind(),
                        "open_to_first_input_ms": accepted_at.duration_since(sess.opened_at).as_secs_f64() * 1000.0,
                        "start_to_first_input_ms": accepted_at.saturating_duration_since(sess.stream.permit.context().requested).as_secs_f64() * 1000.0,
                    }),
                );
            }
            let drain = drain_and_stream(sess, &drain_buf, &mut full_16k, &engine, &levels)
                .and_then(|()| {
                    ensure!(
                        !sess.stream_error.load(Ordering::Acquire),
                        "CoreAudio input stream reported a hardware error"
                    );
                    ensure!(
                        sess.total_input_samples != 0
                            || !active_gate.load(Ordering::Acquire)
                            || sess.opened_at.elapsed() < FIRST_INPUT_TIMEOUT,
                        "No audio from the microphone. Check the selected input in Settings"
                    );
                    Ok(())
                });
            if let Err(err) = drain {
                let sid = sess.session_id;
                active_gate.store(false, Ordering::Release);
                levels.reset();
                let sess = active.take().unwrap();
                let consumer = sess.consumer;
                let receipt = sess.stream.close();
                recycled_ring = consumer.try_recycle();
                full_16k = Vec::new();
                if let Ok(mut slot) = full_16k_pool.lock() {
                    *slot = None;
                }
                engine.send(EngineCmd::DiscardSession { session_id: sid });
                on_event(AudioEvent::StreamError {
                    receipt,
                    error: format!("{err:#}"),
                });
            } else if sess.total_input_samples >= sess.sample_rate as usize * MAX_RECORDING_SECONDS
                && active_gate.swap(false, Ordering::SeqCst)
            {
                // Auto-finalize cleanly if max recording cap is reached.
                let stopped_at = Instant::now();
                sess.stream.permit.context().stop(stopped_at, Output::Text);
                on_event(AudioEvent::LimitReached {
                    session_id: sess.session_id,
                    stopped_at,
                });
                levels.reset();
                let sess = active.take().unwrap();
                recycled_ring = finalize_session(
                    sess,
                    stopped_at,
                    &active_gate,
                    &mut drain_buf,
                    &mut full_16k,
                    &full_16k_pool,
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
                permit,
                selected_mic,
                want_draft,
                cleanup,
                canceled,
                frozen,
            } => {
                let session_id = permit.session_id();
                if canceled.load(Ordering::Acquire) {
                    let receipt = permit.revoke();
                    on_event(AudioEvent::Canceled { receipt });
                    continue;
                }
                if cleanup != VoiceCleanup::Off
                    && !crate::voice_cleanup::available()
                    && (permit.context().test.is_none() || cleanup.transcription())
                {
                    on_event(AudioEvent::StartFailed {
                        receipt: permit.revoke(),
                        error: "Voice cleanup unavailable. Choose Off in Settings → Dictation."
                            .into(),
                    });
                    continue;
                }
                // Drop any lingering stream defensively (unreachable under single-permit state).
                active_gate.store(false, Ordering::Release);
                if let Some(prev) = active.take() {
                    let consumer = prev.consumer;
                    let receipt = prev.stream.close();
                    recycled_ring = consumer.try_recycle();
                    on_event(AudioEvent::StreamClosed { receipt });
                }
                if full_16k.capacity() == 0
                    && let Ok(mut slot) = full_16k_pool.lock()
                    && let Some(mut pooled) = slot.take()
                {
                    pooled.clear();
                    full_16k = pooled;
                }
                levels.reset();
                full_16k.clear();
                if full_16k.capacity() < 16_000 * 16 {
                    full_16k.reserve(16_000 * 16);
                }
                drain_buf.clear();

                // Reuse recycled SPSC ring when available (avoids 512 KiB alloc + page-fault
                // inside `microphone_start_ms`), allocating outside the timer on cold start.
                let (producer, consumer) = recycled_ring
                    .take()
                    .unwrap_or_else(|| spsc::channel::<f32>(SPSC_CAPACITY));
                let open_started = Instant::now();
                let dropped = Arc::new(AtomicU64::new(0));
                let stream_error = Arc::new(AtomicBool::new(false));
                // Dekker fence with `request_cancel()` + `AudioWorker::cancel()`:
                // store active_gate first, then re-check monotonic `canceled` so a
                // concurrent cancel never leaves `active_gate == true` or opens the mic.
                active_gate.store(true, Ordering::SeqCst);
                if canceled.load(Ordering::SeqCst) {
                    active_gate.store(false, Ordering::SeqCst);
                    recycled_ring = Some((producer, consumer));
                    let receipt = permit.revoke();
                    on_event(AudioEvent::Canceled { receipt });
                    continue;
                }
                if frozen.load(Ordering::SeqCst) {
                    active_gate.store(false, Ordering::SeqCst);
                    recycled_ring = Some((producer, consumer));
                    on_event(stopped_before_open(permit));
                    continue;
                }

                match backend.open(
                    permit,
                    selected_mic.as_ref(),
                    producer,
                    Arc::clone(&active_gate),
                    Arc::clone(&canceled),
                    Arc::clone(&dropped),
                    Arc::clone(&stream_error),
                ) {
                    Ok(stream) => {
                        #[cfg(feature = "native-capture")]
                        let stream_error = stream.native_error.clone().unwrap_or(stream_error);
                        let opened_at = Instant::now();
                        let open_ms = opened_at.duration_since(open_started).as_secs_f64() * 1000.0;
                        if canceled.load(Ordering::Acquire) {
                            active_gate.store(false, Ordering::Release);
                            let receipt = stream.close();
                            recycled_ring = consumer.try_recycle();
                            on_event(AudioEvent::Canceled { receipt });
                            continue;
                        }
                        match AudioPaths::new(
                            stream.sample_rate,
                            cleanup,
                            stream.permit.context().test.is_none(),
                        ) {
                            Ok(audio) => {
                                let mic = stream.microphone.clone();
                                let sr = stream.sample_rate;
                                let t = stream.timings.as_ref();
                                telemetry.emit(
                                    Some(session_id),
                                    "capture_start",
                                    serde_json::json!({
                                        "session_kind": stream.permit.context().kind(),
                                        "microphone_start_ms": open_ms,
                                        "stream_open_ms": open_ms,
                                        "capture_backend": t.map_or("custom", OpenTimings::backend),
                                        "input_discovery_ms": t.map(|t| t.discovery_ms),
                                        "input_config_ms": t.map(|t| t.config.capability_ms + t.config.format_ms),
                                        "input_capability_ms": t.map(|t| t.config.capability_ms),
                                        "input_format_ms": t.map(|t| t.config.format_ms),
                                        "input_fast_path": t.map(|t| t.config.fast_path),
                                        "stream_build_ms": t.map(|t| t.build_ms),
                                        "stream_play_ms": t.map(|t| t.play_ms),
                                        "input_cache_hit": t.map(|t| t.cached),
                                        "input_refreshed": t.map(|t| t.refreshed),
                                        "sample_rate": sr,
                                        "voice_cleanup": cleanup,
                                        "success": true,
                                    }),
                                );
                                active = Some(ActiveSession {
                                    session_id,
                                    opened_at,
                                    sample_rate: sr,
                                    want_draft,
                                    canceled,
                                    dropped,
                                    stream_error,
                                    consumer,
                                    audio,
                                    crc: Crc32::new(),
                                    sent_offset: 0,
                                    total_input_samples: 0,
                                    stream,
                                });
                                just_opened = true;
                                next_drain = None;
                                on_event(AudioEvent::Started {
                                    session_id,
                                    microphone: mic,
                                    sample_rate: sr,
                                });
                            }
                            Err(err) => {
                                active_gate.store(false, Ordering::Release);
                                let receipt = stream.close();
                                recycled_ring = consumer.try_recycle();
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
                                    receipt,
                                    error: format!("{err:#}"),
                                });
                            }
                        }
                    }
                    Err((err, permit)) => {
                        active_gate.store(false, Ordering::Release);
                        recycled_ring = consumer.try_recycle();
                        if canceled.load(Ordering::Acquire) {
                            on_event(AudioEvent::Canceled {
                                receipt: permit.revoke(),
                            });
                            continue;
                        }
                        if frozen.load(Ordering::Acquire) {
                            on_event(stopped_before_open(permit));
                            continue;
                        }
                        let receipt = permit.revoke();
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
                            receipt,
                            error: format!("{err:#}"),
                        });
                    }
                }
            }
            AudioCmd::Stop {
                session_id,
                stopped_at,
            } => {
                if let Some(sess) = active.take() {
                    if sess.session_id == session_id {
                        levels.reset();
                        recycled_ring = finalize_session(
                            sess,
                            stopped_at,
                            &active_gate,
                            &mut drain_buf,
                            &mut full_16k,
                            &full_16k_pool,
                            &engine,
                            &telemetry,
                            &on_event,
                        );
                    } else {
                        // Put back mismatched session (unreachable under single-permit state).
                        active = Some(sess);
                    }
                }
            }
            AudioCmd::Cancel { session_id } => {
                active_gate.store(false, Ordering::Release);
                levels.reset();
                full_16k = Vec::new();
                if let Ok(mut slot) = full_16k_pool.lock() {
                    *slot = None;
                }
                drain_buf.clear();
                engine.send(EngineCmd::CancelSession { session_id });
                if let Some(sess) = active.take() {
                    let consumer = sess.consumer;
                    let receipt = sess.stream.close();
                    recycled_ring = consumer.try_recycle();
                    on_event(AudioEvent::Canceled { receipt });
                }
            }
            AudioCmd::Shutdown => {
                active_gate.store(false, Ordering::Release);
                levels.reset();
                if let Ok(mut slot) = full_16k_pool.lock() {
                    *slot = None;
                }
                if let Some(sess) = active.take() {
                    let _receipt = sess.stream.close();
                }
                break;
            }
        }
    }
}

fn drain_and_stream(
    sess: &mut ActiveSession,
    drain_buf: &[f32],
    full_16k: &mut Vec<f32>,
    engine: &EngineWorkerHandle,
    levels: &MeterLevel,
) -> Result<()> {
    if drain_buf.is_empty() {
        return Ok(());
    }
    sess.total_input_samples += drain_buf.len();
    let prev_len = full_16k.len();
    sess.audio.push(drain_buf, full_16k)?;
    if full_16k.len() > prev_len {
        sess.crc.update_f32(&full_16k[prev_len..]);
        levels.publish(full_16k, prev_len);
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
    full_16k_pool: &Arc<Mutex<Option<Vec<f32>>>>,
    engine: &EngineWorkerHandle,
    telemetry: &Telemetry,
    on_event: &Arc<dyn Fn(AudioEvent) + Send + Sync>,
) -> Option<(Producer<f32>, Consumer<f32>)> {
    active_gate.store(false, Ordering::Release);

    // Final SPSC drain + right-edge FIR flush before tearing down CoreAudio stream.
    drain_buf.clear();
    let remaining = sess.consumer.drain_into(drain_buf);
    sess.total_input_samples += remaining;
    let prev_len = full_16k.len();
    let context = Arc::clone(sess.stream.permit.context());
    let audio_stop = context
        .stopped
        .get()
        .is_some_and(|stop| stop.output == Output::Audio);
    let finish_ok = sess.audio.finish(drain_buf, full_16k, audio_stop);
    if full_16k.len() > prev_len {
        sess.crc.update_f32(&full_16k[prev_len..]);
    }

    let audio_finalize_ms = stopped_at.elapsed().as_secs_f64() * 1000.0;
    let audio_seconds = sess.total_input_samples as f64 / f64::from(sess.sample_rate.max(1));
    let dropped_frames = sess.dropped.load(Ordering::Relaxed);
    let sid = sess.session_id;

    // Extract stream handle and consumer so we close the stream ONLY AFTER handing off `StopTail`,
    // then recycle the 512 KiB SPSC ring off the critical path.
    let stream_to_close = sess.stream;
    let consumer = sess.consumer;

    if let Err(err) = finish_ok {
        *full_16k = Vec::new();
        let receipt = stream_to_close.close();
        engine.send(EngineCmd::DiscardSession { session_id: sid });
        on_event(AudioEvent::StreamError {
            receipt,
            error: format!("{err:#}"),
        });
        return consumer.try_recycle();
    }

    if sess.canceled.load(Ordering::Acquire) {
        *full_16k = Vec::new();
        let receipt = stream_to_close.close();
        engine.send(EngineCmd::CancelSession { session_id: sid });
        on_event(AudioEvent::Canceled { receipt });
        return consumer.try_recycle();
    }

    if full_16k.is_empty() || sess.audio.peak(audio_stop) < SILENCE_FLOOR {
        *full_16k = Vec::new();
        let receipt = stream_to_close.close();
        engine.send(EngineCmd::DiscardSession { session_id: sid });
        telemetry.emit(
            Some(sid),
            "audio_silence",
            serde_json::json!({
                "audio_seconds": audio_seconds,
                "audio_finalize_ms": audio_finalize_ms,
                "peak_abs": sess.audio.peak(audio_stop),
                "dropped_frames": dropped_frames,
            }),
        );
        on_event(AudioEvent::FinishedSilence {
            receipt,
            audio_seconds,
            audio_finalize_ms,
        });
        return consumer.try_recycle();
    }

    if audio_stop {
        debug_assert_eq!(sess.audio.clip.frames(), sess.total_input_samples);
        *full_16k = Vec::new();
        engine.send(EngineCmd::DeliverClip {
            context,
            clip: sess.audio.clip,
            audio_finalize_ms: stopped_at.elapsed().as_secs_f64() * 1000.0,
            dropped_frames,
        });
    } else {
        let total_samples = full_16k.len() as u64;
        let tail_offset = sess.sent_offset.min(full_16k.len());
        let crc32 = sess.crc.finalize();
        // Move `full_16k` with zero copy and slice the unsent tail directly via `tail_offset`
        // (zero allocation on the Stop critical path); `EngineWorker` recycles the buffer back
        // into `full_16k_pool` after delivery and releases it on idle unload.
        let owned_full = std::mem::take(full_16k);

        engine.send(EngineCmd::StopTailSliced {
            context,
            session_id: sid,
            total_samples,
            crc32,
            tail_offset,
            full_16k: owned_full,
            recycle_pool: Some(Arc::clone(full_16k_pool)),
            canceled: sess.canceled,
            stopped_at,
            audio_finalize_ms,
            audio_seconds,
            dropped_frames,
        });
    }

    // Teardown CoreAudio stream OFF the Stop-to-paste critical path, then return
    // the linear receipt unlocking `DaemonState`'s return to `Idle`.
    let receipt = stream_to_close.close();
    on_event(AudioEvent::StreamClosed { receipt });
    consumer.try_recycle()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a built-in input-only default microphone, queries metadata only"]
    fn profile_metadata() {
        let input = Inputs::capture_device(None, true).unwrap();
        let mut times = [Vec::new(), Vec::new()];
        let mut expected = None;
        for i in 0..100 {
            for j in [i % 2, 1 - i % 2] {
                let mut timings = ConfigTimings::default();
                let t = Instant::now();
                let config = timings.probe(&input, j == 1).unwrap();
                times[j].push(t.elapsed().as_micros());
                assert_eq!(timings.fast_path, j == 1);
                let settings = (config.config(), config.sample_format());
                assert_eq!(expected.get_or_insert_with(|| settings.clone()), &settings);
            }
        }
        for mut values in times {
            values.sort();
            eprintln!(
                "p50/p95/p99 us: {} {} {}",
                values[49], values[94], values[98]
            );
        }
    }

    #[test]
    fn stale_input_refreshes_once_and_honors_stop_and_cancel() {
        let active = AtomicBool::new(true);
        let canceled = AtomicBool::new(false);
        let mut attempts = Vec::new();
        let rate = prepare_input(&active, &canceled, |refresh| {
            attempts.push(refresh);
            ensure!(refresh, "stale device");
            Ok(44_100)
        })
        .unwrap();
        assert_eq!(rate, 44_100);
        assert_eq!(attempts, [false, true]);

        let mut calls = 0;
        assert!(
            prepare_input::<()>(&active, &canceled, |_| {
                calls += 1;
                bail!("disconnected")
            })
            .is_err()
        );
        assert_eq!(calls, 2);

        assert!(
            prepare_input::<()>(&active, &canceled, |refresh| {
                assert!(!refresh);
                active.store(false, Ordering::Release);
                bail!("stale device")
            })
            .is_err()
        );
        active.store(true, Ordering::Release);
        assert!(
            prepare_input(&active, &canceled, |_| {
                canceled.store(true, Ordering::Release);
                Ok(48_000)
            })
            .is_err()
        );
        assert!(prepare_input::<()>(&active, &canceled, |_| panic!("pre-canceled")).is_err());
    }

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

    #[test]
    fn rt_push_f32_mono_pushes_directly_and_respects_active_gate_and_overflow() {
        let (tx, rx) = spsc::channel::<f32>(4);
        let active = AtomicBool::new(false);
        let dropped = AtomicU64::new(0);

        rt_push_f32_mono(&[0.5, -0.5], &active, &tx, &dropped);
        let mut out = Vec::new();
        assert_eq!(rx.drain_into(&mut out), 0);
        assert_eq!(dropped.load(Ordering::Relaxed), 0);

        active.store(true, Ordering::Release);
        rt_push_f32_mono(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &active, &tx, &dropped);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert_eq!(rx.drain_into(&mut out), 4);
        assert_eq!(out, vec![0.1, 0.2, 0.3, 0.4]);
    }
}
