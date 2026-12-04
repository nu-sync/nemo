mod devices;

use anyhow::{Context, Result, bail, ensure};
use cpal::{
    FromSample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Microphone {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub devices: Vec<Microphone>,
    pub default: Option<Microphone>,
}

impl Inputs {
    pub fn current() -> Result<Self> {
        devices::current()
    }

    pub fn resolve(&self, selected: Option<&Microphone>) -> Option<&Microphone> {
        selected
            .and_then(|selected| self.devices.iter().find(|d| d.id == selected.id))
            .or(self.default.as_ref())
    }
}

#[derive(Default)]
struct LevelMeter(AtomicU32);

impl LevelMeter {
    fn publish(&self, samples: &[f32]) -> f32 {
        let rms = block_rms(samples);
        self.0.fetch_max(rms.to_bits(), Ordering::Relaxed);
        rms
    }

    fn take(&self) -> f32 {
        f32::from_bits(self.0.swap(0, Ordering::Relaxed))
    }
}

pub struct Recording {
    stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    error: Arc<Mutex<Option<String>>>,
    sample_rate: u32,
    level: Arc<LevelMeter>,
    pub microphone: Microphone,
    pub preview: Option<Arc<RecordingPreview>>,
}

/// A microphone that is still open. Dropping it closes the stream.
pub struct OpenMicrophone(#[allow(dead_code)] cpal::Stream);

/// What Stop leaves of a recording, and what `audio_finalized` records about it.
pub struct FinishedRecording {
    pub wav: Vec<u8>,
    pub hint: RecordingHint,
    /// Seconds of audio covered by the preview the hint came from. `None` without a hint.
    pub preview_seconds: Option<usize>,
    pub trailing_quiet_ms: f64,
}

/// When a recording's opening is previewed. Every second while it is short, so the hint
/// at Stop is at most a second old: on the M5 Max that cut the final request by 14% on
/// 5-15 second recordings, against previews at 2, 4, 8 and 12 seconds. Then the 18- and
/// 24-second previews, which have rules of their own.
const PREVIEW_SECONDS: [usize; 17] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 24];
type PreviewSlots = [OnceLock<Vec<u32>>; PREVIEW_SECONDS.len()];

#[derive(Clone)]
pub struct RecordingCallback {
    pub stream: bool,
    pub submit: Arc<dyn Fn(Weak<RecordingPreview>, RecordingWork) + Send + Sync>,
}

pub fn block_rms(samples: &[f32]) -> f32 {
    let power = samples.iter().map(|sample| sample * sample).sum::<f32>();
    (power / samples.len().max(1) as f32).sqrt().clamp(0.0, 1.0)
}

/// The level at or above which a block counts as voice, about −40 dBFS.
const VOICE_RMS: f32 = 0.01;

/// Milliseconds from the end of the last sound at the voice level to the end of the
/// recording, in 10 ms windows counted back from the end. A recording with no such sound
/// reports its whole length. It reads until the first window with sound and copies nothing.
fn trailing_quiet_ms(samples: &[f32], sample_rate: u32) -> f64 {
    let window = (sample_rate as usize / 100).max(1);
    let quiet: usize = samples
        .rchunks(window)
        .take_while(|block| block_rms(block) < VOICE_RMS)
        .map(<[f32]>::len)
        .sum();
    quiet as f64 * 1000.0 / f64::from(sample_rate)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingWork {
    /// The first audio arrived. Nothing has run for this recording yet.
    Started,
    Chunk,
    Preview,
    PausePreview {
        frames: usize,
        slot: usize,
    },
    SpeechBoundary,
}

/// The first audio and a likely end of speech can prime Metal for Stop. Count captured
/// frames so sustained silence and a stopped input stream cannot generate repeat wakes.
#[derive(Default)]
pub struct RecordingTriggers {
    heard_speech: bool,
    quiet_frames: usize,
    offered_pause: bool,
    last_voice_frame: Option<usize>,
    last_job_frame: usize,
    advanced_slot: Option<usize>,
}

impl RecordingTriggers {
    /// Live capture and replay use the same frame boundaries. Keep the standard
    /// triggers available if the primary has already failed over to MLX.
    pub fn dispatch(
        &mut self,
        range: std::ops::Range<usize>,
        rate: u32,
        rms: f32,
        stream: bool,
        mut submit: impl FnMut(RecordingWork),
    ) {
        let interval = (rate as usize / 20).max(1);
        if stream && range.start / interval != range.end / interval {
            submit(RecordingWork::Chunk);
        }
        if let Some(work) = self.observe(range.start, range.end, rate, rms) {
            submit(work);
        }
    }

    pub fn observe(
        &mut self,
        start: usize,
        end: usize,
        rate: u32,
        rms: f32,
    ) -> Option<RecordingWork> {
        if start == end {
            return None;
        }
        let scheduled = RecordingPreview::crosses_threshold(start, end, rate);
        let rate = rate as usize;
        // Hysteresis at about −40 / −48 dBFS keeps low-level noise from rearming a pause.
        let resumed = rms >= VOICE_RMS
            && !self.heard_speech
            && self
                .last_voice_frame
                .is_some_and(|last| start - last >= rate / 2);
        if rms >= VOICE_RMS {
            self.last_voice_frame = Some(end);
            self.heard_speech = true;
            self.offered_pause = false;
            self.quiet_frames = 0;
        } else if rms < 0.004 {
            self.quiet_frames += end - start;
        } else {
            self.quiet_frames = 0;
        }
        let next_slot = PREVIEW_SECONDS.partition_point(|seconds| seconds * rate <= end);
        let lead = PREVIEW_SECONDS
            .get(next_slot)
            .map(|seconds| seconds * rate - end);
        // Far from the scheduled preview, wait briefly for speech to resume before
        // spending this slot. Sustained silence can still offer the ending before Stop.
        let quiet_ms = if lead.is_some_and(|frames| frames > rate * 450 / 1000) {
            100
        } else {
            70
        };
        let early_pause =
            self.heard_speech && !self.offered_pause && self.quiet_frames >= rate * quiet_ms / 1000;
        self.offered_pause |= early_pause;
        let pause = self.heard_speech && self.quiet_frames >= rate * 140 / 1000;
        let advanced = self.advanced_slot;
        if advanced.is_some_and(|slot| slot < next_slot) {
            self.advanced_slot = None;
        }
        let can_advance = early_pause
            && end >= 5 * rate
            && end - self.last_job_frame >= rate * 350 / 1000
            && advanced != Some(next_slot)
            && PREVIEW_SECONDS
                .get(next_slot)
                .is_some_and(|seconds| *seconds <= 16)
            && lead.is_some_and(|frames| frames >= rate * 120 / 1000);
        if pause {
            self.heard_speech = false;
        }
        let work = if scheduled {
            if advanced == next_slot.checked_sub(1) {
                // If the pause preview was skipped because another preview was busy,
                // let the worker pick up this slot at its original time.
                return Some(RecordingWork::Preview);
            }
            RecordingWork::Preview
        } else if can_advance {
            self.advanced_slot = Some(next_slot);
            // Waiting for confirmation does not change the acoustic endpoint
            // represented by the draft. Keep the first 70 ms of the pause.
            let confirmed_after = rate * (quiet_ms - 70) / 1000;
            RecordingWork::PausePreview {
                frames: end - confirmed_after,
                slot: next_slot,
            }
        } else if start == 0 {
            RecordingWork::Started
        } else if (pause || resumed) && end > 8 * rate && end - self.last_job_frame >= rate / 2 {
            RecordingWork::SpeechBoundary
        } else {
            return None;
        };
        self.last_job_frame = end;
        Some(work)
    }
}

/// Only the live recording owns this result. A late preview cannot reach the next recording.
pub struct RecordingPreview {
    samples: Weak<Mutex<Vec<f32>>>,
    sample_rate: u32,
    submitted: AtomicUsize,
    pub(crate) id: usize,
    pub(crate) stream: OnceLock<crate::backend::Stream>,
    // Owned only by this recording. Never used for finalization or delivery.
    draft: Mutex<(Arc<str>, bool)>,
    latest_pause: AtomicUsize,
    latest_scheduled: AtomicUsize,
    in_flight: AtomicBool,
    tokens: Arc<PreviewSlots>,
}

/// Offers that had finished when the user pressed Stop.
#[derive(Default)]
pub struct ReadyPreview {
    stream: Option<crate::backend::Stream>,
    slots: Option<Arc<PreviewSlots>>,
    published: [bool; PREVIEW_SECONDS.len()],
    sample_rate: usize,
    pause: Option<(usize, String)>,
    scheduled_partial: Option<(usize, usize)>,
}

#[derive(Default)]
pub struct RecordingHint {
    pub(crate) stream: Option<crate::backend::Stream>,
    pub tokens: Vec<u32>,
    pub pause: Option<String>,
    pub alternates: Vec<Vec<u32>>,
    pub scheduled_partial: Option<String>,
}

impl ReadyPreview {
    fn for_frames_with_seconds(self, frames: usize) -> (Option<usize>, RecordingHint) {
        let pause = self
            .pause
            .filter(|(limit, _)| frames <= *limit)
            .map(|(_, tag)| tag);
        let mut hint = RecordingHint {
            stream: self.stream,
            pause,
            ..Default::default()
        };
        let mut offers = PREVIEW_SECONDS
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(slot, &seconds)| {
                // Stream shutdown can append a final buffer past the 24 s boundary.
                if !self.published[slot] || (seconds == 18 && frames >= 24 * self.sample_rate) {
                    return None;
                }
                Some((seconds, self.slots.as_ref()?[slot].get()?))
            });
        let Some((seconds, primary)) = offers.next() else {
            return (None, hint);
        };
        hint.tokens = primary.clone();
        if let Some((slot, id)) = self.scheduled_partial
            && hint.pause.is_none()
            && primary.len() >= 8
            && !self.published[slot]
            && (5 * self.sample_rate..=15 * self.sample_rate).contains(&frames)
        {
            let end = PREVIEW_SECONDS[slot] * self.sample_rate;
            if (end..=end + self.sample_rate / 4).contains(&frames) {
                hint.scheduled_partial = Some(format!("{id}-{slot}"));
            }
        }
        if frames > 15 * self.sample_rate && frames <= 30 * self.sample_rate {
            for (_, older) in offers {
                // A correction must leave eight rejected primary tokens and three later
                // IDs in the older draft for the helper to rejoin the primary suffix.
                let difference = primary.iter().zip(older).position(|(a, b)| a != b);
                if older.len() >= 8
                    && difference.is_some_and(|i| primary.len() - i >= 8 && older.len() - i >= 4)
                    && !hint.alternates.contains(older)
                {
                    hint.alternates.push(older.clone());
                    if hint.alternates.len() == 4 {
                        break;
                    }
                }
            }
        }
        (Some(seconds), hint)
    }

    pub fn for_frames(self, frames: usize) -> RecordingHint {
        self.for_frames_with_seconds(frames).1
    }
}

impl RecordingPreview {
    pub fn new(samples: &Arc<Mutex<Vec<f32>>>, sample_rate: u32) -> Arc<Self> {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
        Arc::new(Self {
            samples: Arc::downgrade(samples),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            stream: OnceLock::new(),
            draft: Mutex::default(),
            latest_pause: AtomicUsize::new(0),
            latest_scheduled: AtomicUsize::new(0),
            sample_rate,
            submitted: AtomicUsize::new(0),
            in_flight: AtomicBool::new(false),
            tokens: Default::default(),
        })
    }

    pub fn draft(&self) -> (Arc<str>, bool) {
        self.draft.lock().unwrap().clone()
    }

    pub(crate) fn set_draft(&self, text: &str, busy: bool) {
        let mut current = self.draft.lock().unwrap();
        if current.0.as_ref() != text {
            current.0 = Arc::from(text);
        }
        current.1 = busy;
    }

    pub(crate) fn tail(&self, offset: usize) -> Option<(Vec<f32>, u32)> {
        let samples = self.samples.upgrade()?;
        let samples = samples.lock().unwrap();
        Some((samples.get(offset..)?.to_vec(), self.sample_rate))
    }

    pub fn crosses_threshold(start: usize, end: usize, sample_rate: u32) -> bool {
        let rate = sample_rate as usize;
        PREVIEW_SECONDS.iter().any(|seconds| {
            let frame = seconds * rate;
            start < frame && frame <= end
        })
    }

    pub fn take_prefix(&self, work: RecordingWork) -> Option<(usize, Vec<f32>, u32)> {
        let submitted = self.submitted.load(Ordering::Relaxed);
        if submitted == PREVIEW_SECONDS.len() {
            return None;
        }
        let samples = self.samples.upgrade()?;
        let samples = samples.lock().unwrap();
        let rate = self.sample_rate as usize;
        let (available, frames, pause) = match work {
            RecordingWork::PausePreview { frames, slot } => (slot + 1, frames, true),
            _ => {
                let available = PREVIEW_SECONDS.partition_point(|s| s * rate <= samples.len());
                let frames = available
                    .checked_sub(1)
                    .map_or(0, |slot| PREVIEW_SECONDS[slot] * rate);
                (available, frames, false)
            }
        };
        if available <= submitted {
            return None;
        }
        // One at a time: the helper drops the preview it is answering when another arrives,
        // so previews slower than their spacing would never finish. The next one catches up.
        if self.in_flight.swap(true, Ordering::AcqRel) {
            return None;
        }
        if self.submitted.fetch_max(available, Ordering::Relaxed) >= available {
            self.in_flight.store(false, Ordering::Release);
            return None;
        }
        self.latest_pause
            .store(if pause { available } else { 0 }, Ordering::Release);
        let mut prefix = samples[..frames].to_vec();
        drop(samples);
        // A scheduled preview can anticipate an endpoint as speech becomes quiet.
        // Only its draft hears the extra silence. Stop verifies the captured samples.
        if !pause && (5 * rate..=15 * rate).contains(&frames) {
            let end = &prefix[frames.saturating_sub(rate / 10)..];
            let quiet = trailing_quiet_ms(end, self.sample_rate);
            if (10.0..70.0).contains(&quiet) {
                prefix.resize(frames + rate * 160 / 1000, 0.0);
            }
        }
        Some((available - 1, prefix, self.sample_rate))
    }

    /// The preview `take_prefix` handed out has been answered, or never will be.
    pub fn finished(&self) {
        self.in_flight.store(false, Ordering::Release);
    }

    fn slot(seconds: usize) -> usize {
        PREVIEW_SECONDS
            .iter()
            .position(|scheduled| *scheduled == seconds)
            .expect("a scheduled preview")
    }

    pub fn token_limit(index: usize) -> usize {
        if PREVIEW_SECONDS[index] == 24 { 80 } else { 64 }
    }

    pub fn publish(&self, index: usize, tokens: Vec<u32>) {
        if tokens.is_empty() {
            return;
        }
        if PREVIEW_SECONDS[index] == 18
            && !self.tokens[Self::slot(12)]
                .get()
                .is_some_and(|previous| tokens.starts_with(previous))
        {
            return;
        }
        let _ = self.tokens[index].set(tokens);
    }

    pub fn pause_tag(&self, slot: usize) -> String {
        format!("{}-{slot}", self.id)
    }

    pub fn track_scheduled_preview(&self, slot: Option<usize>) -> Option<String> {
        let slot = slot.filter(|&slot| (5..=15).contains(&PREVIEW_SECONDS[slot]));
        self.latest_scheduled
            .store(slot.map_or(0, |slot| slot + 1), Ordering::Release);
        slot.map(|slot| self.pause_tag(slot))
    }

    pub fn seed_for(&self, slot: usize) -> Vec<u32> {
        if PREVIEW_SECONDS[slot] > 16 {
            return Vec::new();
        }
        self.tokens[..slot]
            .iter()
            .rev()
            .find_map(OnceLock::get)
            .cloned()
            .unwrap_or_default()
    }

    pub fn ready(&self) -> ReadyPreview {
        // Retain the immutable token vectors without keeping the recording or its
        // microphone callback alive. A publication after this snapshot cannot enter it.
        ReadyPreview {
            stream: self.stream.get().cloned(),
            slots: Some(self.tokens.clone()),
            published: std::array::from_fn(|slot| self.tokens[slot].get().is_some()),
            sample_rate: self.sample_rate as usize,
            pause: self
                .latest_pause
                .load(Ordering::Acquire)
                .checked_sub(1)
                .map(|slot| (15 * self.sample_rate as usize, self.pause_tag(slot))),
            scheduled_partial: self
                .latest_scheduled
                .load(Ordering::Acquire)
                .checked_sub(1)
                .map(|slot| (slot, self.id)),
        }
    }
}

fn frame_limit(rate: u32, limit: std::time::Duration) -> usize {
    (u128::from(rate) * limit.as_millis() / 1000) as usize
}

impl Recording {
    pub fn start(
        limit: std::time::Duration,
        selected: Option<&Microphone>,
        on_recording_work: Option<RecordingCallback>,
    ) -> Result<Self> {
        let inputs = Inputs::current()?;
        let microphone = inputs
            .resolve(selected)
            .context("No microphone available. Connect one or choose an input in Nemo Settings")?;
        match Self::open(limit, microphone, on_recording_work.clone()) {
            Ok(recording) => Ok(recording),
            Err(error) => {
                // macOS may have changed the default while the first input was opening.
                let refreshed = Inputs::current().ok();
                let fallback = refreshed
                    .as_ref()
                    .and_then(|inputs| inputs.resolve(None))
                    .filter(|device| device.id != microphone.id);
                if let Some(fallback) = fallback {
                    eprintln!("Could not open {}: {error:#}", microphone.name);
                    return Self::open(limit, fallback, on_recording_work)
                        .with_context(|| format!("Could not open {}", fallback.name));
                }
                Err(error).with_context(|| {
                    format!(
                        "Could not open {}. Choose another input in Nemo Settings",
                        microphone.name
                    )
                })
            }
        }
    }

    fn open(
        limit: std::time::Duration,
        microphone: &Microphone,
        on_recording_work: Option<RecordingCallback>,
    ) -> Result<Self> {
        let device = cpal::default_host()
            .device_by_id(&microphone.id.parse()?)
            .context("Microphone disconnected before recording started")?;
        ensure!(
            device.supports_input(),
            "The selected device no longer has a microphone input"
        );
        let supported = device.default_input_config().context(
            "Cannot open microphone. Check System Settings → Privacy & Security → Microphone",
        )?;
        let sample_rate = supported.sample_rate();
        let config: cpal::StreamConfig = supported.clone().into();
        let samples = Arc::new(Mutex::new(Vec::new()));
        let error = Arc::new(Mutex::new(None));
        let level = Arc::new(LevelMeter::default());
        let preview = on_recording_work
            .as_ref()
            .map(|_| RecordingPreview::new(&samples, sample_rate));
        let notify = on_recording_work.zip(preview.as_ref().map(Arc::downgrade));
        let cap = frame_limit(sample_rate, limit);
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => {
                build::<f32>(&device, &config, &samples, &error, &level, cap, notify)?
            }
            cpal::SampleFormat::I16 => {
                build::<i16>(&device, &config, &samples, &error, &level, cap, notify)?
            }
            cpal::SampleFormat::U16 => {
                build::<u16>(&device, &config, &samples, &error, &level, cap, notify)?
            }
            format => bail!("Unsupported microphone sample format: {format}"),
        };
        stream.play()?;
        Ok(Self {
            microphone: microphone.clone(),
            preview,
            stream,
            samples,
            error,
            sample_rate,
            level,
        })
    }

    pub fn take_level(&self) -> f32 {
        self.level.take()
    }

    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    /// The recording as it stood at Stop, and the microphone still to close.
    ///
    /// Closing the stream took a fixed 18 ms of every dictation while it came first. The
    /// transcript does not need it, so the caller closes the microphone after handing the
    /// recording on. Audio that arrives after Stop is not part of the dictation.
    pub fn finish(self, preview: ReadyPreview) -> (Result<FinishedRecording>, OpenMicrophone) {
        let finished = (|| {
            if let Some(error) = self.error.lock().unwrap().take() {
                bail!("Microphone failed: {error}");
            }
            let samples = self.samples.lock().unwrap();
            let wav = finish_samples(&samples, self.sample_rate, SILENCE_FLOOR)?;
            let (preview_seconds, hint) = preview.for_frames_with_seconds(samples.len());
            Ok(FinishedRecording {
                wav,
                hint,
                preview_seconds,
                trailing_quiet_ms: trailing_quiet_ms(&samples, self.sample_rate),
            })
        })();
        (finished, OpenMicrophone(self.stream))
    }
}

pub const SILENCE_FLOOR: f32 = 0.001;

pub fn finish_samples(samples: &[f32], sample_rate: u32, silence_floor: f32) -> Result<Vec<u8>> {
    ensure!(
        samples.len() >= sample_rate as usize / 4,
        "Recording was shorter than 250 ms"
    );
    ensure!(
        samples.iter().any(|s| s.abs() > silence_floor),
        "No audio detected. Check the microphone and its permission"
    );
    wav(samples, sample_rate)
}

pub fn probe(microphone: &Microphone) -> Result<String> {
    let device = cpal::default_host()
        .device_by_id(&microphone.id.parse()?)
        .context("Microphone disconnected before its stream could be checked")?;
    ensure!(
        device.supports_input(),
        "The selected device no longer has a microphone input"
    );
    let supported = device
        .default_input_config()
        .context("Cannot read the microphone's default input configuration")?;
    let config: cpal::StreamConfig = supported.clone().into();
    let _stream = match supported.sample_format() {
        cpal::SampleFormat::F32 => probe_stream::<f32>(&device, &config),
        cpal::SampleFormat::I16 => probe_stream::<i16>(&device, &config),
        cpal::SampleFormat::U16 => probe_stream::<u16>(&device, &config),
        format => bail!("Unsupported microphone sample format: {format}"),
    }
    .context("Cannot build the microphone input stream")?;
    Ok(format!(
        "{} Hz, {} channel(s), {:?}",
        config.sample_rate,
        config.channels,
        supported.sample_format()
    ))
}

fn probe_stream<T>(device: &cpal::Device, config: &cpal::StreamConfig) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    Ok(device.build_input_stream(config, |_: &[T], _| {}, |_| {}, None)?)
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    samples: &Arc<Mutex<Vec<f32>>>,
    error: &Arc<Mutex<Option<String>>>,
    level: &Arc<LevelMeter>,
    cap: usize,
    notify: Option<(RecordingCallback, Weak<RecordingPreview>)>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let samples = samples.clone();
    let error = error.clone();
    let level = level.clone();
    let channels = config.channels as usize;
    let rate = config.sample_rate;
    let mut triggers = RecordingTriggers::default();
    Ok(device.build_input_stream(
        config,
        move |data: &[T], _| {
            let mut samples = samples.lock().unwrap();
            let start = samples.len();
            let remaining = cap.saturating_sub(start);
            samples.extend(data.chunks_exact(channels).take(remaining).map(|frame| {
                frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32
            }));
            let rms = level.publish(&samples[start..]);
            let end = samples.len();
            drop(samples);
            if let Some((callback, preview)) = &notify {
                triggers.dispatch(start..end, rate, rms, callback.stream, |work| {
                    (callback.submit)(preview.clone(), work);
                });
            }
        },
        move |err| {
            *error.lock().unwrap() = Some(err.to_string());
        },
        None,
    )?)
}

/// File transcription also accepts stereo and higher precision WAVs. Convert
/// only those files to the helper's capture format, outside the live Stop path.
pub fn fast_file_wav(bytes: Vec<u8>) -> Result<Vec<u8>> {
    use hound::SampleFormat::{Float, Int};
    let mut reader = hound::WavReader::new(bytes.as_slice()).context("Cannot read WAV input")?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    ensure!(
        channels > 0 && (8000..=192000).contains(&spec.sample_rate),
        "Nemo Fast requires WAV audio at 8–192 kHz"
    );
    ensure!(
        reader.duration() > 0 && reader.duration() <= 300 * spec.sample_rate,
        "WAV input must contain up to five minutes of audio"
    );
    if channels == 1 && spec.sample_format == Int && spec.bits_per_sample == 16 {
        return Ok(bytes);
    }
    let mut mono = vec![0.0; reader.duration() as usize];
    let mut mix = |i: usize, sample: f32| -> Result<()> {
        ensure!(sample.is_finite(), "Non-finite WAV sample");
        *mono.get_mut(i / channels).context("Incomplete WAV frame")? += sample / channels as f32;
        Ok(())
    };
    match spec.sample_format {
        Float => {
            for (i, sample) in reader.samples::<f32>().enumerate() {
                mix(i, sample?)?;
            }
        }
        Int => {
            ensure!(
                (1..=32).contains(&spec.bits_per_sample),
                "Unsupported WAV bit depth"
            );
            let scale = 2.0_f32.powi(i32::from(spec.bits_per_sample) - 1);
            for (i, sample) in reader.samples::<i32>().enumerate() {
                mix(i, sample? as f32 / scale)?;
            }
        }
    }
    wav(&mono, spec.sample_rate)
}

/// Mono PCM16 WAV bytes, written in one pass. A sample-by-sample writer took 0.28 ms per
/// second of audio, inside the wait after Stop.
pub fn wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    const HEADER: usize = 44;
    let data = u32::try_from(samples.len() * 2)
        .ok()
        .filter(|data| *data <= u32::MAX - 36)
        .context("Recording is too long for a WAV file")?;
    let mut output = Vec::with_capacity(HEADER + data as usize);
    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&(36 + data).to_le_bytes());
    output.extend_from_slice(b"WAVEfmt ");
    output.extend_from_slice(&16_u32.to_le_bytes());
    // PCM, one channel, then the rate, bytes per second, bytes per frame and bits per sample.
    output.extend_from_slice(&1_u16.to_le_bytes());
    output.extend_from_slice(&1_u16.to_le_bytes());
    output.extend_from_slice(&sample_rate.to_le_bytes());
    output.extend_from_slice(&sample_rate.saturating_mul(2).to_le_bytes());
    output.extend_from_slice(&2_u16.to_le_bytes());
    output.extend_from_slice(&16_u16.to_le_bytes());
    output.extend_from_slice(b"data");
    output.extend_from_slice(&data.to_le_bytes());
    output.resize(HEADER + data as usize, 0);
    for (bytes, sample) in output[HEADER..].chunks_exact_mut(2).zip(samples) {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_file_input_preserves_capture_and_downmixes_other_wavs() {
        let original = wav(&[0.1, -0.3], 48000).unwrap();
        assert_eq!(fast_file_wav(original.clone()).unwrap(), original);
        for (sample_format, bits_per_sample) in [
            (hound::SampleFormat::Int, 24),
            (hound::SampleFormat::Float, 32),
        ] {
            let mut data = std::io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(
                &mut data,
                hound::WavSpec {
                    channels: 2,
                    sample_rate: 44100,
                    bits_per_sample,
                    sample_format,
                },
            )
            .unwrap();
            for sample in [0.5_f32, -0.5, 0.5, 0.0] {
                if sample_format == hound::SampleFormat::Float {
                    writer.write_sample(sample).unwrap();
                } else {
                    writer.write_sample((sample * 8388608.0) as i32).unwrap();
                }
            }
            writer.finalize().unwrap();
            assert_eq!(
                fast_file_wav(data.into_inner()).unwrap(),
                wav(&[0.0, 0.25], 44100).unwrap()
            );
        }
    }
    use std::io::Cursor;
    fn microphone(id: &str, name: &str) -> Microphone {
        Microphone {
            id: id.into(),
            name: name.into(),
        }
    }

    #[test]
    fn selection_uses_identity_even_when_names_match_and_devices_reorder() {
        let first = microphone("first", "USB microphone");
        let second = microphone("second", "USB microphone");
        let inputs = Inputs {
            devices: vec![second.clone(), first.clone()],
            default: Some(first),
        };
        assert_eq!(inputs.resolve(Some(&second)), Some(&second));
    }

    #[test]
    fn disconnected_selection_resolves_to_default_and_reconnect_restores_it() {
        let selected = microphone("headset", "Headset");
        let built_in = microphone("built-in", "Built-in microphone");
        let mut inputs = Inputs {
            devices: vec![built_in.clone()],
            default: Some(built_in.clone()),
        };
        assert_eq!(inputs.resolve(Some(&selected)), Some(&built_in));
        inputs.devices.push(selected.clone());
        assert_eq!(inputs.resolve(Some(&selected)), Some(&selected));
        assert_eq!(inputs.resolve(None), Some(&built_in));
    }

    #[test]
    fn no_microphone_or_missing_default_never_selects_an_arbitrary_input() {
        let selected = microphone("headset", "Headset");
        let mut inputs = Inputs::default();
        assert_eq!(inputs.resolve(None), None);
        assert_eq!(inputs.resolve(Some(&selected)), None);
        inputs.devices.push(selected.clone());
        assert_eq!(inputs.resolve(Some(&selected)), Some(&selected));
        assert_eq!(inputs.resolve(None), None);
    }

    #[test]
    fn system_default_is_resolved_again_without_changing_explicit_selection() {
        let built_in = microphone("built-in", "Built-in microphone");
        let headset = microphone("headset", "Headset");
        let mut inputs = Inputs {
            devices: vec![built_in.clone(), headset.clone()],
            default: Some(built_in.clone()),
        };
        assert_eq!(inputs.resolve(None), Some(&built_in));
        inputs.default = Some(headset.clone());
        assert_eq!(inputs.resolve(None), Some(&headset));
        assert_eq!(inputs.resolve(Some(&built_in)), Some(&built_in));
    }

    #[test]
    fn capture_never_exceeds_the_last_displayable_hundredth() {
        assert_eq!(frame_limit(48_000, crate::config::FAST_LIMIT), 47_999_520);
        assert_eq!(frame_limit(44_100, crate::config::FAST_LIMIT), 44_099_559);
        assert_eq!(frame_limit(192_000, crate::config::FAST_LIMIT), 191_998_080);
    }

    #[test]
    #[ignore = "requires an available microphone and macOS microphone permission"]
    fn real_microphone_opens_by_id_and_automatically_falls_back() {
        let inputs = Inputs::current().unwrap();
        let default = inputs
            .default
            .as_ref()
            .expect("System default microphone required");
        let missing = microphone(
            "coreaudio:nemo-test-disconnected-input",
            "Disconnected test input",
        );
        for selection in [Some(&missing), None, Some(default)] {
            let recording =
                Recording::start(std::time::Duration::from_secs(1), selection, None).unwrap();
            assert_eq!(recording.microphone.id, default.id);
            std::thread::sleep(std::time::Duration::from_millis(400));
            assert!(recording.error().is_none(), "{:?}", recording.error());
            {
                let samples = recording.samples.lock().unwrap();
                assert!(!samples.is_empty(), "Input stream produced no samples");
                let level = recording.take_level();
                assert!(level.is_finite() && (0.0..=1.0).contains(&level));
                if samples.iter().any(|sample| sample.abs() > 0.0) {
                    assert!(
                        level > 0.0,
                        "Captured audio never reached the display meter"
                    );
                }
            }
            drop(recording);
        }
    }

    #[test]
    fn meter_reports_captured_power_and_retains_activity_between_display_frames() {
        let meter = LevelMeter::default();
        meter.publish(&[0.0; 8]);
        assert_eq!(meter.take(), 0.0);
        meter.publish(&[-0.25, 0.25, -0.25, 0.25]);
        meter.publish(&[0.0; 8]);
        assert_eq!(meter.take(), 0.25);
        assert_eq!(meter.take(), 0.0);
        meter.publish(&[]);
        assert_eq!(meter.take(), 0.0);
        meter.publish(&[-2.0, 2.0]);
        assert_eq!(meter.take(), 1.0);
    }

    #[test]
    fn capture_requests_one_preview_at_each_complete_audio_prefix() {
        let observed: Vec<_> = (0..60)
            .filter(|frame| RecordingPreview::crosses_threshold(*frame, frame + 1, 2))
            .map(|frame| frame + 1)
            .collect();
        let every_second = (2..=16).map(|seconds| seconds * 2);
        assert_eq!(observed, every_second.chain([36, 48]).collect::<Vec<_>>());
        assert!(!RecordingPreview::crosses_threshold(48, 48, 2));
    }

    #[test]
    fn only_the_24_second_preview_accepts_more_than_64_tokens() {
        let limits: Vec<_> = (0..PREVIEW_SECONDS.len())
            .map(RecordingPreview::token_limit)
            .collect();
        let (last, earlier) = limits.split_last().unwrap();
        assert!(earlier.iter().all(|limit| *limit == 64));
        assert_eq!(*last, 80);
    }

    #[test]
    fn speech_boundaries_wake_once_and_respect_recent_recording_work() {
        let mut triggers = RecordingTriggers::default();
        let jobs: Vec<_> = (0..3_000)
            .filter_map(|frame| {
                // A synthetic 100 Hz envelope with 10 ms blocks.
                let speech = matches!(frame, 300..=350 | 1_160..=1_195 | 1_300..=1_309
                    | 1_320..=1_330 | 1_340..=1_350 | 1_400..=1_410 | 1_500..=1_520);
                let rms = if speech { 0.05 } else { 0.001 };
                triggers
                    .observe(frame, frame + 1, 100, rms)
                    .map(|work| (frame + 1, work))
            })
            .collect();
        use RecordingWork::{PausePreview, Preview, SpeechBoundary, Started};
        // Pause previews can advance a slot. Their original trigger can still recover a skipped preview.
        let mut expected: Vec<_> = (2..=16).map(|second| (second * 100, Preview)).collect();
        expected.extend([
            (1, Started),
            (1_161, SpeechBoundary),
            (
                1_358,
                PausePreview {
                    frames: 1_358,
                    slot: 12,
                },
            ),
            (
                1_421,
                PausePreview {
                    frames: 1_418,
                    slot: 13,
                },
            ),
            (1_501, SpeechBoundary),
            (1_800, Preview),
            (2_400, Preview),
        ]);
        expected.sort_by_key(|(frame, _)| *frame);
        assert_eq!(jobs, expected);
    }

    #[test]
    fn steady_sound_and_silence_only_trigger_the_scheduled_previews() {
        for rms in [0.0, 0.006, 0.25] {
            for block in [128, 480, 1_024] {
                let mut triggers = RecordingTriggers::default();
                let jobs: Vec<_> = (0..48_000 * 60)
                    .step_by(block)
                    .filter_map(|start| triggers.observe(start, start + block, 48_000, rms))
                    .collect();
                // The first audio, then nothing but the previews.
                assert_eq!(jobs[0], RecordingWork::Started);
                assert_eq!(jobs[1..], [RecordingWork::Preview; PREVIEW_SECONDS.len()]);
            }
        }
    }

    #[test]
    fn pause_preview_advances_one_slot_and_keeps_the_scheduled_hint_as_fallback() {
        let rate = 100;
        let samples = Arc::new(Mutex::new(vec![1.0; 760]));
        let preview = RecordingPreview::new(&samples, rate);
        let other = RecordingPreview::new(&samples, rate);
        let slot = RecordingPreview::slot(8);
        preview.publish(RecordingPreview::slot(7), vec![7]);
        let work = RecordingWork::PausePreview { frames: 750, slot };
        let (submitted, samples_at_pause, _) = preview.take_prefix(work).unwrap();
        assert_eq!((submitted, samples_at_pause.len()), (slot, 750));
        preview.finished();
        let ready = preview.ready().for_frames(760);
        assert_eq!(ready.tokens, vec![7]);
        assert_eq!(ready.pause, Some(preview.pause_tag(slot)));
        assert_ne!(ready.pause, Some(other.pause_tag(slot)));
        assert!(preview.ready().for_frames(1501).pause.is_none());

        samples.lock().unwrap().resize(800, 1.0);
        assert!(preview.take_prefix(RecordingWork::Preview).is_none());
        samples.lock().unwrap().resize(900, 1.0);
        assert!(preview.take_prefix(RecordingWork::Preview).is_some());
        assert!(preview.ready().for_frames(900).pause.is_none());
    }

    #[test]
    fn an_early_pause_must_outlast_a_brief_gap_in_speech() {
        let mut triggers = RecordingTriggers::default();
        let jobs: Vec<_> = (0..6_000)
            .step_by(10)
            .filter_map(|start| {
                let quiet = (5_360..5_430).contains(&start) || start >= 5_440;
                let work =
                    triggers.observe(start, start + 10, 1_000, if quiet { 0.0 } else { 0.1 });
                work.filter(|job| matches!(job, RecordingWork::PausePreview { .. }))
            })
            .collect();
        assert_eq!(
            jobs,
            vec![RecordingWork::PausePreview {
                frames: 5_510,
                slot: RecordingPreview::slot(6),
            }]
        );
    }

    #[test]
    fn only_a_scheduled_preview_fills_an_emerging_pause() {
        let rate = 1000;
        for (quiet, padded) in [(0, false), (10, true), (60, true), (70, false)] {
            let mut capture = vec![1.0; 5 * rate];
            capture[5 * rate - quiet..].fill(0.0);
            let samples = Arc::new(Mutex::new(capture));
            let preview = RecordingPreview::new(&samples, rate as u32);
            let (_, prefix, _) = preview.take_prefix(RecordingWork::Preview).unwrap();
            assert_eq!(prefix.len(), 5 * rate + if padded { 160 } else { 0 });
            assert_eq!(&prefix[..5 * rate], samples.lock().unwrap().as_slice());
            assert!(prefix[5 * rate..].iter().all(|&sample| sample == 0.0));

            let preview = RecordingPreview::new(&samples, rate as u32);
            let pause = RecordingWork::PausePreview {
                frames: 5 * rate,
                slot: RecordingPreview::slot(5),
            };
            assert_eq!(preview.take_prefix(pause).unwrap().1.len(), 5 * rate);
        }
    }

    #[test]
    fn recording_offers_the_latest_available_prefix_and_keeps_the_newest_result() {
        let samples = Arc::new(Mutex::new(vec![1.0; 3]));
        let preview = RecordingPreview::new(&samples, 2);
        assert!(preview.take_prefix(RecordingWork::Preview).is_none());
        samples.lock().unwrap().push(1.0);
        let (first, prefix, rate) = preview.take_prefix(RecordingWork::Preview).unwrap();
        assert_eq!((first, prefix.len(), rate), (0, 4, 2));
        assert!(preview.take_prefix(RecordingWork::Preview).is_none());
        samples.lock().unwrap().resize(26, 2.0);
        assert!(
            preview.take_prefix(RecordingWork::Preview).is_none(),
            "the first preview is still being answered"
        );
        preview.finished();
        let (latest, prefix, _) = preview.take_prefix(RecordingWork::Preview).unwrap();
        assert_eq!((PREVIEW_SECONDS[latest], prefix.len()), (13, 26));
        preview.publish(latest, vec![3]);
        preview.publish(first, vec![1]);
        preview.finished();
        assert_eq!(preview.ready().for_frames(26).tokens, [3]);
        samples.lock().unwrap().resize(36, 3.0);
        let (middle, prefix, _) = preview.take_prefix(RecordingWork::Preview).unwrap();
        assert_eq!(prefix.len(), 36);
        assert_eq!(RecordingPreview::token_limit(middle), 64);
        preview.finished();
        samples.lock().unwrap().resize(50, 3.0);
        let (last, prefix, _) = preview.take_prefix(RecordingWork::Preview).unwrap();
        assert_eq!(prefix.len(), 48);
        assert_eq!(RecordingPreview::token_limit(last), 80);
        preview.publish(last, vec![]);
        assert_eq!(preview.ready().for_frames(50).tokens, [3]);
        assert!(preview.take_prefix(RecordingWork::Preview).is_none());
        assert!(
            RecordingPreview::new(&samples, 2)
                .ready()
                .for_frames(50)
                .tokens
                .is_empty()
        );
    }

    #[test]
    fn intermediate_preview_requires_a_completed_matching_twelve_second_offer() {
        let samples = Arc::new(Mutex::new(vec![0.0; 40]));
        let (twelve, sixteen, eighteen) = (
            RecordingPreview::slot(12),
            RecordingPreview::slot(16),
            RecordingPreview::slot(18),
        );
        let missing = RecordingPreview::new(&samples, 2);
        missing.publish(eighteen, vec![1, 2, 3]);
        missing.publish(twelve, vec![1, 2]);
        assert_eq!(missing.ready().for_frames(40).tokens, [1, 2]);

        let divergent = RecordingPreview::new(&samples, 2);
        divergent.publish(twelve, vec![1, 2]);
        divergent.publish(eighteen, vec![1, 7, 3]);
        assert_eq!(divergent.ready().for_frames(40).tokens, [1, 2]);

        // The rule is about the 12-second preview, whatever came between it and 18 seconds.
        let later = RecordingPreview::new(&samples, 2);
        later.publish(twelve, vec![1, 2]);
        later.publish(sixteen, vec![1, 9, 9]);
        later.publish(eighteen, vec![1, 2, 3]);
        assert_eq!(later.ready().for_frames(40).tokens, [1, 2, 3]);
    }

    #[test]
    fn stop_uses_final_frames_and_only_hints_already_published() {
        let samples = Arc::new(Mutex::new(vec![0.0; 47]));
        let ready = RecordingPreview::new(&samples, 2);
        ready.publish(RecordingPreview::slot(12), vec![1, 2]);
        let before_extension = ready.ready();
        ready.publish(RecordingPreview::slot(18), vec![1, 2, 3]);
        assert_eq!(before_extension.for_frames(47).tokens, [1, 2]);
        assert_eq!(ready.ready().for_frames(47).tokens, [1, 2, 3]);
        let at_stop = ready.ready();
        samples.lock().unwrap().push(0.0);
        ready.publish(RecordingPreview::slot(24), vec![9, 8]);
        assert_eq!(
            at_stop.for_frames(samples.lock().unwrap().len()).tokens,
            [1, 2]
        );
        assert_eq!(ready.ready().for_frames(48).tokens, [9, 8]);
    }

    #[test]
    fn a_recent_unpublished_scheduled_preview_is_scoped_to_its_recording() {
        let samples = Arc::new(Mutex::new(vec![1.0; 6000]));
        let recording = RecordingPreview::new(&samples, 1000);
        recording.publish(RecordingPreview::slot(5), vec![1; 20]);
        let (six, _, _) = recording.take_prefix(RecordingWork::Preview).unwrap();
        assert!(
            recording
                .ready()
                .for_frames(6144)
                .scheduled_partial
                .is_none()
        );
        let tag = recording.track_scheduled_preview(Some(six));
        let hint = recording.ready().for_frames(6144);
        assert_eq!(hint.tokens, [1; 20]);
        assert_eq!(hint.scheduled_partial, tag);
        let previous_tag = hint.scheduled_partial;
        assert!(
            recording
                .ready()
                .for_frames(6251)
                .scheduled_partial
                .is_none()
        );
        assert!(
            recording
                .ready()
                .for_frames(5999)
                .scheduled_partial
                .is_none()
        );
        recording.publish(six, vec![2; 28]);
        recording.finished();
        assert!(
            recording
                .ready()
                .for_frames(6144)
                .scheduled_partial
                .is_none()
        );

        let next = RecordingPreview::new(&samples, 1000);
        let (slot, _, _) = next.take_prefix(RecordingWork::Preview).unwrap();
        assert!(next.ready().for_frames(6144).scheduled_partial.is_none());
        assert_ne!(next.track_scheduled_preview(Some(slot)), previous_tag);
    }

    #[test]
    fn the_hint_at_stop_names_the_seconds_of_audio_its_preview_covered() {
        let samples = Arc::new(Mutex::new(vec![0.0; 47]));
        let preview = RecordingPreview::new(&samples, 2);
        let chosen = |frames| {
            let (seconds, hint) = preview.ready().for_frames_with_seconds(frames);
            seconds.map(|seconds| (seconds, hint.tokens))
        };
        assert_eq!(chosen(47), None);
        preview.publish(RecordingPreview::slot(9), vec![1]);
        preview.publish(RecordingPreview::slot(12), vec![1, 2]);
        assert_eq!(chosen(47), Some((12, vec![1, 2])));
        // An 18-second offer that does not extend the 12-second one is not the hint.
        preview.publish(RecordingPreview::slot(18), vec![1, 7, 3]);
        assert_eq!(chosen(47), Some((12, vec![1, 2])));
        preview.publish(RecordingPreview::slot(18), vec![1, 2, 3]);
        assert_eq!(chosen(47), Some((18, vec![1, 2, 3])));
        assert_eq!(preview.ready().for_frames(47).tokens, [1, 2, 3]);
        // At the 24-second boundary the 18-second offer gives way, with its seconds.
        assert_eq!(chosen(48), Some((12, vec![1, 2])));
        assert_eq!(preview.ready().for_frames(48).tokens, [1, 2]);
        preview.publish(RecordingPreview::slot(24), vec![9, 8]);
        assert_eq!(chosen(48), Some((24, vec![9, 8])));
    }

    #[test]
    fn long_stop_keeps_four_distinct_earlier_corrections_from_its_recording() {
        let samples = Arc::new(Mutex::new(vec![1.0; 60]));
        let preview = RecordingPreview::new(&samples, 2);
        let primary: Vec<u32> = (1..=20).collect();
        let corrected = |token| {
            let mut older = primary[..12].to_vec();
            older[2] = token;
            older
        };
        for seconds in 4..=10 {
            // Two slots produced the same complete draft.
            preview.publish(
                RecordingPreview::slot(seconds),
                corrected(seconds.min(9) as u32 + 20),
            );
        }
        preview.publish(RecordingPreview::slot(11), primary[..12].to_vec());
        let mut provisional_end = primary[..12].to_vec();
        provisional_end[11] = 99;
        preview.publish(RecordingPreview::slot(12), provisional_end);
        preview.publish(RecordingPreview::slot(14), primary.clone());
        assert_eq!(preview.seed_for(RecordingPreview::slot(16)), primary);
        assert!(preview.seed_for(RecordingPreview::slot(18)).is_empty());
        assert!(preview.seed_for(RecordingPreview::slot(24)).is_empty());

        let expected = [corrected(29), corrected(28), corrected(27), corrected(26)];
        assert!(preview.ready().for_frames(30).alternates.is_empty());
        assert_eq!(preview.ready().for_frames(31).alternates, expected);
        assert_eq!(preview.ready().for_frames(60).alternates, expected);
        assert!(preview.ready().for_frames(61).alternates.is_empty());

        let at_stop = preview.ready();
        preview.publish(RecordingPreview::slot(13), corrected(40));
        let owner = Arc::downgrade(&preview);
        drop(preview);
        assert!(owner.upgrade().is_none());
        let hint = at_stop.for_frames(40);
        assert_eq!(hint.tokens, primary);
        assert_eq!(hint.alternates, expected);
        assert!(
            RecordingPreview::new(&samples, 2)
                .ready()
                .for_frames(40)
                .alternates
                .is_empty()
        );
    }

    #[test]
    fn the_expired_eighteen_second_offer_cannot_supply_a_long_stop_correction() {
        let samples = Arc::new(Mutex::new(vec![1.0; 50]));
        let preview = RecordingPreview::new(&samples, 2);
        let primary: Vec<u32> = (1..=30).collect();
        let mut older = primary[..23].to_vec();
        older[15] = 99;
        preview.publish(RecordingPreview::slot(12), primary[..15].to_vec());
        preview.publish(RecordingPreview::slot(18), older.clone());
        assert_eq!(preview.ready().for_frames(47).tokens, older);
        preview.publish(RecordingPreview::slot(24), primary);
        assert!(preview.ready().for_frames(48).alternates.is_empty());
    }

    #[test]
    fn trailing_quiet_runs_from_the_last_sound_to_the_end_of_the_recording() {
        // At 1,000 Hz a sample is a millisecond and a window is 10 samples.
        let recording = |parts: &[(usize, f32)]| -> Vec<f32> {
            parts
                .iter()
                .flat_map(|(samples, level)| vec![*level; *samples])
                .collect()
        };
        for (parts, expected) in [
            (&[(300, 0.5)][..], 0.0),
            (&[(305, 0.0)], 305.0),
            (&[(300, 0.5), (400, 0.0)], 400.0),
            // Only the last pause counts, and sound under the voice level is quiet.
            (&[(100, 0.5), (200, 0.0), (100, 0.5), (30, 0.009)], 30.0),
            (&[(100, 0.5), (30, 0.011)], 0.0),
            // The window the sound ends in is not quiet.
            (&[(95, 0.5), (25, 0.0)], 20.0),
            (&[], 0.0),
        ] {
            assert_eq!(
                trailing_quiet_ms(&recording(parts), 1_000),
                expected,
                "{parts:?}"
            );
        }
        assert_eq!(
            trailing_quiet_ms(&recording(&[(48_000, 0.0)]), 48_000),
            1_000.0
        );
        let spoken = recording(&[(48_000, 0.5), (19_200, 0.0)]);
        assert_eq!(trailing_quiet_ms(&spoken, 48_000), 400.0);
    }

    #[test]
    fn incremental_notifications_are_opt_in_and_follow_frames() {
        for stream in [false, true] {
            let mut triggers = RecordingTriggers::default();
            let mut chunks = 0;
            let mut previews = 0;
            for start in (0..88_200).step_by(441) {
                triggers.dispatch(start..start + 441, 44_100, 0.1, stream, |work| {
                    chunks += usize::from(work == RecordingWork::Chunk);
                    previews += usize::from(work == RecordingWork::Preview);
                });
            }
            assert_eq!(chunks, if stream { 40 } else { 0 });
            assert_eq!(previews, 1);
        }
    }

    #[test]
    fn wav_preserves_duration_and_clips_pcm() {
        let bytes = wav(&[-2.0, -0.5, 0.0, 0.5, 2.0], 16000).unwrap();
        let mut reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(reader.spec().sample_rate, 16000);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(
            reader
                .samples::<i16>()
                .collect::<Result<Vec<_>, _>>()
                .unwrap(),
            vec![-32767, -16383, 0, 16383, 32767]
        );
    }

    #[test]
    fn wav_bytes_are_what_a_wav_writer_produces() {
        let samples: Vec<f32> = (0..4_801)
            .map(|index| (index as f32 * 0.37).sin() * 1.2)
            .collect();
        for (samples, rate) in [
            (&samples[..], 48_000),
            (&samples[..1], 16_000),
            (&[][..], 48_000),
        ] {
            let mut expected = Cursor::new(Vec::new());
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::new(&mut expected, spec).unwrap();
            for sample in samples {
                writer
                    .write_sample((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
                    .unwrap();
            }
            writer.finalize().unwrap();
            assert_eq!(wav(samples, rate).unwrap(), expected.into_inner());
        }
    }
}
