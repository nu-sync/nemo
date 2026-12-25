//! One-shot HAL registration. Idle holds no producer, audio or permit.
//! Take the registration once, validate the device again, then bind a new gate.
use super::*;
use crate::audio_devices::{
    NativeInputFormat,
    native::{Registration, size},
};
use std::sync::OnceLock;

// A 32-frame packet spans 667 us. Bound the quicker wait to the first
// three packet periods. Stop/Cancel still wake the worker immediately.
pub(super) fn first_poll(frames: Option<u32>, elapsed: Duration) -> Duration {
    if frames == Some(32) && elapsed < FIRST_INPUT_INTERVAL {
        Duration::from_micros(250)
    } else {
        FIRST_INPUT_INTERVAL
    }
}

#[test]
fn quick_wait_only_for_initial_small_packets() {
    assert_eq!(
        first_poll(Some(32), Duration::ZERO),
        Duration::from_micros(250)
    );
    assert_eq!(
        first_poll(Some(32), FIRST_INPUT_INTERVAL),
        FIRST_INPUT_INTERVAL
    );
    for f in [None, Some(512)] {
        assert_eq!(first_poll(f, Duration::ZERO), FIRST_INPUT_INTERVAL);
    }
}

struct Target {
    producer: Producer<f32>,
    active: Arc<AtomicBool>,
    canceled: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
}

impl Target {
    fn allowed(&self) -> bool {
        self.active.load(Ordering::Acquire) && !self.canceled.load(Ordering::Acquire)
    }
    fn push(&self, samples: &[f32]) {
        if self.allowed() {
            rt_push_f32_mono(samples, &self.active, &self.producer, &self.dropped);
        }
    }
}

struct Pending {
    device: CaptureDevice,
    format: NativeInputFormat,
    registration: Registration,
    target: Arc<OnceLock<Target>>,
    error: Arc<AtomicBool>,
}

fn eligible(input: &CaptureDevice) -> Option<NativeInputFormat> {
    let format = input.native_input_format()?;
    size(input).ok()?;
    Some(format)
}

impl Pending {
    fn new(device: CaptureDevice, format: NativeInputFormat, allow_running: bool) -> Result<Self> {
        if !allow_running {
            ensure!(!device.running_somewhere()?, "active input");
        }
        let target = Arc::new(OnceLock::<Target>::new());
        let error = Arc::new(AtomicBool::new(false));
        let slot = target.clone();
        let fault = error.clone();
        let registration = device.register_native(format, error.clone(), move |samples| {
            if let Some(sink) = slot.get() {
                sink.push(samples);
            } else {
                fault.store(true, Ordering::Release);
            }
        })?;
        Ok(Self {
            device,
            format,
            registration,
            target,
            error,
        })
    }
}

pub(super) struct Native {
    frames: u32,
    pending: Mutex<Option<Pending>>,
    strict: bool,
}

fn native_frames(mode: Option<&std::ffi::OsStr>) -> Option<u32> {
    match mode.map(std::ffi::OsStr::to_str) {
        None | Some(Some("32")) => Some(32),
        Some(Some("512")) => Some(512),
        _ => None,
    }
}

#[test]
fn default_is_small_buffers_with_a_cpal_escape_hatch() {
    assert_eq!(native_frames(None), Some(32));
    assert_eq!(native_frames(Some("32".as_ref())), Some(32));
    assert_eq!(native_frames(Some("512".as_ref())), Some(512));
    assert_eq!(native_frames(Some("cpal".as_ref())), None);
}

impl Native {
    pub(super) fn configured() -> Option<Self> {
        let mode = std::env::var_os("NEMO_EXPERIMENT_NATIVE_INPUT");
        let frames = native_frames(mode.as_deref())?;
        Some(Self {
            frames,
            pending: Mutex::new(None),
            strict: std::env::var("NEMO_TEST_MICROPHONE").as_deref() == Ok("1"),
        })
    }
}

impl CaptureBackend for Native {
    fn prepare_idle(&self) {
        let Ok(mut slot) = self.pending.lock() else {
            return;
        };
        if slot.is_none() && crate::permissions::PermissionsSnapshot::current().recording_allowed()
        {
            *slot = Inputs::capture_device(None, true).ok().and_then(|device| {
                let format = eligible(&device)?;
                Pending::new(device, format, false).ok()
            });
        }
    }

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
        let begin = Instant::now();
        let mut pending = self.pending.lock().ok().and_then(|mut s| s.take());
        let resolved = Inputs::capture_device(selected, true);
        let discovery_ms = begin.elapsed().as_secs_f64() * 1000.;
        let config_begin = Instant::now();
        let allowed = || active.load(Ordering::Acquire) && !canceled.load(Ordering::Acquire);
        // Finish fallible setup before handing the producer to HAL. On failure,
        // dropping the registration restores the buffer before CPAL takes over.
        let setup = (|| -> Result<_> {
            // Resolve the saved UID afresh on each Start, including reconnection.
            let input = resolved?;
            ensure!(allowed(), "capture canceled before native input check");
            let format = eligible(&input).context("ineligible native input")?;
            let config_ms = config_begin.elapsed().as_secs_f64() * 1000.;
            let build = Instant::now();
            let cached = pending.take().filter(|p| {
                p.device.same_device(&input)
                    && p.format == format
                    && !p.error.load(Ordering::Acquire)
            });
            let reused = cached.is_some();
            let mut prepared = match cached {
                Some(p) => p,
                None => Pending::new(input, format, true)?,
            };
            ensure!(
                !prepared.error.load(Ordering::Acquire),
                "unexpected idle callback"
            );
            let play = Instant::now();
            ensure!(allowed(), "capture canceled before buffer setup");
            let effective_frames = prepared
                .registration
                .prepare_frames(&prepared.device, self.frames)?;
            Ok((prepared, effective_frames, config_ms, build, reused, play))
        })();
        let (mut prepared, effective_frames, config_ms, build, reused, play) = match setup {
            Ok(setup) => setup,
            Err(error) if self.strict || !allowed() => return Err((error, permit)),
            Err(_) => {
                drop(pending);
                return CoreAudioCapture.open(
                    permit,
                    selected,
                    producer,
                    active,
                    canceled,
                    dropped,
                    stream_error,
                );
            }
        };
        let result = (|| -> Result<_> {
            let sink = prepared.target.get_or_init(|| Target {
                producer,
                active,
                canceled,
                dropped,
            });
            // Recheck after blocking property calls. Never retry after binding.
            ensure!(sink.allowed(), "capture stopped before native device start");
            prepared.registration.start()?;
            let timings = OpenTimings {
                native: true,
                native_frames: Some(effective_frames),
                discovery_ms,
                config: ConfigTimings {
                    capability_ms: config_ms,
                    format_ms: 0.,
                    fast_path: true,
                },
                build_ms: (play - build).as_secs_f64() * 1000.,
                play_ms: play.elapsed().as_secs_f64() * 1000.,
                cached: reused,
                refreshed: true,
            };
            Ok((prepared, timings))
        })();
        match result {
            Ok((p, timings)) => {
                let mut live = LiveStream::new(
                    permit,
                    p.format.sample_rate,
                    p.device.microphone,
                    Box::new(p.registration),
                );
                live.native_error = Some(p.error);
                live.timings = Some(timings);
                Ok(live)
            }
            Err(error) => Err((error, permit)),
        }
    }
}

#[test]
fn canceled_or_frozen_target_never_writes() {
    let (producer, consumer) = spsc::channel(8);
    let slot = Target {
        producer,
        active: Arc::new(AtomicBool::new(false)),
        canceled: Arc::new(AtomicBool::new(false)),
        dropped: Arc::new(AtomicU64::new(0)),
    };
    slot.push(&[1.]);
    slot.active.store(true, Ordering::Release);
    slot.push(&[2.]);
    slot.canceled.store(true, Ordering::Release);
    slot.push(&[3.]);
    let mut out = vec![];
    consumer.drain_into(&mut out);
    assert_eq!(out, [2.]);
    assert_eq!(slot.dropped.load(Ordering::Acquire), 0);
}

#[test]
fn active_target_counts_dropped_samples_when_spsc_is_full() {
    let (producer, consumer) = spsc::channel(4);
    let dropped = Arc::new(AtomicU64::new(0));
    let slot = Target {
        producer,
        active: Arc::new(AtomicBool::new(true)),
        canceled: Arc::new(AtomicBool::new(false)),
        dropped: Arc::clone(&dropped),
    };
    slot.push(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    let mut out = vec![];
    consumer.drain_into(&mut out);
    assert_eq!(out.len() + dropped.load(Ordering::Acquire) as usize, 6);
    assert!(dropped.load(Ordering::Acquire) > 0);
}
