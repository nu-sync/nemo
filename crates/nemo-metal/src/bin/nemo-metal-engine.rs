//! Drop-in native Rust + Metal 4 NAX NTM2 Unix Domain Socket engine for Nemo.
//!
//! Features:
//! - Background preview worker thread with 4-layer CB `AtomicBool` preemption so
//!   rolling drafts never block `StopTail` (`pending_ms < 1.5 ms`).
//! - 8-band `room.rs` pause detector with `<1 ms` `Decision.SPEAKER` fast-accept.
//! - Sentence-prefix freezing (reuses completed sentences after 3.5 s + 350 ms quiet
//!   pause so long recordings only re-encode the trailing active sentence). Speech with
//!   no such pause is frozen at a quiet point before it outgrows one 35 s encoder chunk.

use anyhow::{Context, Result, bail};
use clap::Parser;
use nemo_metal::chunks::{first_chunk_end, join_text};
use nemo_metal::engine::CohereMetalEngine;
use nemo_metal::metal::Gpu;
use nemo_metal::room::Room;
use nemo_protocol::{
    Decision, FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, Op, read_frame, write_frame,
};
use std::fs;
use std::io::Write;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const FIRST_DRAFT_SAMPLES: usize = 5_600; // 350 ms
const DRAFT_CADENCE_SAMPLES: usize = 3_200; // 200 ms
const TRAILING_EDGE_CADENCE_SAMPLES: usize = 1_600; // 100 ms
const FREEZE_MIN_SAMPLES: usize = 56_000; // 3.5 s
const FREEZE_PAUSE_SAMPLES: usize = 5_600; // 350 ms
const FREEZE_MARGIN_SAMPLES: usize = 2_400; // 150 ms
const SPEAKER_PAUSE_MS: f32 = 120.0;
const SPEAKER_TOTAL_PAUSE_MS: f32 = 140.0;

const DEFAULT_CLOCK_HOLD_MS: u64 = 15;
const CLOCK_HOLD_BUF_BYTES: u64 = 4 * 1024;
const CLOCK_HOLD_ITERS: u32 = 500;

const CLOCK_HOLD_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void clock_hold_pulse(
    device uint* buf [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint v = buf[tid];
    for (uint i = 0; i < iters; ++i) {
        v = v * 1664525u + 1013904223u;
    }
    buf[tid] = v;
}
"#;

fn clock_hold_ms_from_env() -> u64 {
    std::env::var("NEMO_METAL_CLOCK_HOLD_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CLOCK_HOLD_MS)
}

struct ClockHoldShared {
    epoch: Instant,
    recording_active: AtomicBool,
    gpu_busy: AtomicBool,
    last_gpu_done_ns: AtomicU64,
    shutdown: AtomicBool,
    wake: (Mutex<()>, Condvar),
}

impl ClockHoldShared {
    #[inline]
    fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
}

/// Lock-free, separate-`MTLCommandQueue` GPU clock-hold controller.
///
/// Active ONLY between first `Audio16k` and `StopTail`/`Cancel`. Once the main
/// inference engine has been idle for `onset_ms` (default 15 ms, `0` disables),
/// submits tiny 4 KB compute command buffers on its own `MTLCommandQueue` to
/// hold Apple Silicon GPU P-states above idle downclocking without ever touching
/// `engine.lock()` or queuing ahead of `StopTail`.
struct ClockHold {
    shared: Arc<ClockHoldShared>,
    handle: Option<thread::JoinHandle<()>>,
}

struct GpuWorkGuard<'a> {
    shared: &'a ClockHoldShared,
}

impl Drop for GpuWorkGuard<'_> {
    fn drop(&mut self) {
        self.shared
            .last_gpu_done_ns
            .store(self.shared.now_ns(), Ordering::Release);
        self.shared.gpu_busy.store(false, Ordering::Release);
    }
}

impl ClockHold {
    fn start(onset_ms: u64) -> Result<Self> {
        let shared = Arc::new(ClockHoldShared {
            epoch: Instant::now(),
            recording_active: AtomicBool::new(false),
            gpu_busy: AtomicBool::new(false),
            last_gpu_done_ns: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            wake: (Mutex::new(()), Condvar::new()),
        });

        if onset_ms == 0 {
            return Ok(Self {
                shared,
                handle: None,
            });
        }

        // Dedicated MTLCommandQueue + tiny pre-allocated 4 KB buffer (zero contention with inference).
        let gpu = Gpu::open()?;
        let lib = gpu.compile_library(CLOCK_HOLD_MSL, false)?;
        let pipe = lib.pipeline("clock_hold_pulse", &[])?;
        let n_u32 = (CLOCK_HOLD_BUF_BYTES / 4) as usize;
        let grid_x = (n_u32 / 256).max(1) as u32;
        let buf = gpu.buffer((grid_x as u64) * 256 * 4)?;

        let s = Arc::clone(&shared);
        let onset_ns = onset_ms.saturating_mul(1_000_000);
        let iters = CLOCK_HOLD_ITERS;

        let handle = thread::Builder::new()
            .name("nemo-clock-hold".to_string())
            .spawn(move || {
                let busy_poll = Duration::from_millis(2);
                loop {
                    if s.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if !s.recording_active.load(Ordering::Acquire) {
                        let (lock, cv) = &s.wake;
                        let mut g = lock.lock().unwrap();
                        while !s.shutdown.load(Ordering::Acquire)
                            && !s.recording_active.load(Ordering::Acquire)
                        {
                            g = cv.wait(g).unwrap();
                        }
                        continue;
                    }
                    if s.gpu_busy.load(Ordering::Acquire) {
                        thread::sleep(busy_poll);
                        continue;
                    }
                    let now = s.now_ns();
                    let last = s.last_gpu_done_ns.load(Ordering::Acquire);
                    let idle_ns = now.saturating_sub(last);
                    if idle_ns < onset_ns {
                        let rem = Duration::from_nanos(onset_ns - idle_ns);
                        thread::sleep(rem);
                        continue;
                    }
                    // Final lock-free guard right before submit.
                    if !s.recording_active.load(Ordering::Acquire)
                        || s.gpu_busy.load(Ordering::Acquire)
                    {
                        continue;
                    }
                    if let Ok(mut enc) = gpu.begin_cb(false) {
                        enc.set_pipeline(&pipe);
                        if enc.set_buf(0, &buf, 0).is_ok() && enc.set_bytes(1, &iters).is_ok() {
                            enc.dispatch((grid_x, 1, 1), (256, 1, 1));
                            if let Ok(cb) = enc.commit() {
                                let _ = cb.wait();
                            }
                        }
                    }
                }
            })
            .context("spawn nemo-clock-hold thread")?;

        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    #[inline]
    fn set_recording_active(&self, active: bool) {
        let prev = self.shared.recording_active.swap(active, Ordering::AcqRel);
        if active && !prev {
            let (lock, cv) = &self.shared.wake;
            let _g = lock.lock().unwrap();
            cv.notify_one();
        }
    }

    #[inline]
    fn begin_gpu_work(&self) -> GpuWorkGuard<'_> {
        self.shared.gpu_busy.store(true, Ordering::Release);
        GpuWorkGuard {
            shared: &self.shared,
        }
    }
}

impl Drop for ClockHold {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.recording_active.store(false, Ordering::Release);
        {
            let (lock, cv) = &self.shared.wake;
            let _g = lock.lock().unwrap();
            cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Parser)]
struct Args {
    /// Path to pinned Cohere Transcribe 2 model directory.
    #[arg(long)]
    model_dir: PathBuf,
    /// Unix domain socket path to bind (NTM2 server mode).
    #[arg(long)]
    socket: Option<PathBuf>,
    /// Optional shared multi-client Unix socket path (accepted for daemon CLI parity).
    #[arg(long)]
    shared_socket: Option<PathBuf>,
    /// Optional 16 kHz mono PCM16 WAV file to transcribe directly (standalone mode).
    #[arg(long)]
    transcribe: Option<PathBuf>,
    /// Use Clean mode (default true, matching Nemo).
    #[arg(long, default_value_t = true)]
    clean: bool,
    /// Explicit verbatim mode override.
    #[arg(long, default_value_t = false)]
    verbatim: bool,
    /// Language code (default "en").
    #[arg(long, default_value = "en")]
    language: String,
    /// Optional explicit path to pre-quantized w8a8 safetensors cache.
    #[arg(long)]
    w8a8_cache: Option<PathBuf>,
}

fn phys_footprint_mb() -> f32 {
    let mut info = [0u64; 64];
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            4, /* RUSAGE_INFO_V4 */
            info.as_mut_ptr() as *mut _,
        )
    };
    if rc == 0 {
        (info[9] as f64 / (1024.0 * 1024.0)) as f32
    } else {
        0.0
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn crc32_update(crc: u32, bytes: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in bytes {
        c = (c >> 8) ^ CRC32_TABLE[((c ^ b as u32) & 0xFF) as usize];
    }
    !c
}

fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        bail!("not a valid WAV file: {}", path.display());
    }
    let mut off = 12usize;
    let mut bits_per_sample = 16u16;
    while off + 8 <= data.len() {
        let id = &data[off..off + 4];
        let sz = u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]])
            as usize;
        off += 8;
        if off + sz > data.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            bits_per_sample = u16::from_le_bytes([data[off + 14], data[off + 15]]);
        } else if id == b"data" {
            let chunk = &data[off..off + sz];
            return match bits_per_sample {
                16 => Ok(chunk
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect()),
                32 => Ok(chunk
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()),
                other => bail!("unsupported WAV bits_per_sample={other}"),
            };
        }
        off += sz + (sz & 1);
    }
    bail!("WAV missing data chunk: {}", path.display())
}

fn parse_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_final_payload(text: &str, metrics: &FinalMetrics) -> Vec<u8> {
    let tb = text.as_bytes();
    let enc = metrics.encode();
    let mut out = Vec::with_capacity(4 + tb.len() + enc.len());
    out.extend_from_slice(&(tb.len() as u32).to_le_bytes());
    out.extend_from_slice(tb);
    out.extend_from_slice(&enc);
    out
}

fn encode_draft_payload(rev: u32, text: &str) -> Vec<u8> {
    let tb = text.as_bytes();
    let mut out = Vec::with_capacity(4 + tb.len());
    out.extend_from_slice(&rev.to_le_bytes());
    out.extend_from_slice(tb);
    out
}

fn ends_sentence(text: &str) -> bool {
    matches!(text.trim_end().chars().last(), Some('.' | '?' | '!'))
}

struct SessionState {
    session_id: u32,
    audio: Vec<f32>,
    audio_crc: u32,
    room: Room,
    want_draft: bool,
    clean_mode: bool,

    // Rolling draft state (for active unfrozen tail `audio[freeze_sample..]`)
    draft_tokens: Vec<u32>,
    draft_text: String,
    draft_clean_mode: bool,
    draft_sample_len: usize,
    draft_quiet_ms: f32,
    draft_rev: u32,
    preview_work_ms: f32,

    // Finished text for `audio[..freeze_sample]`
    freeze_sample: usize,
    frozen_prefix: String,
    frozen_tokens: usize,
    freeze_cand_sample: Option<usize>,
    freeze_cand_text: String,
    freeze_cand_tokens: usize,

    // Worker coordination
    preview_requested: bool,
    preview_running: bool,
    shutdown: bool,
}

impl SessionState {
    fn new() -> Self {
        Self {
            session_id: 0,
            audio: Vec::new(),
            audio_crc: 0,
            room: Room::new(),
            want_draft: false,
            clean_mode: true,
            draft_tokens: Vec::new(),
            draft_text: String::new(),
            draft_clean_mode: true,
            draft_sample_len: 0,
            draft_quiet_ms: 0.0,
            draft_rev: 0,
            preview_work_ms: 0.0,
            freeze_sample: 0,
            frozen_prefix: String::new(),
            frozen_tokens: 0,
            freeze_cand_sample: None,
            freeze_cand_text: String::new(),
            freeze_cand_tokens: 0,
            preview_requested: false,
            preview_running: false,
            shutdown: false,
        }
    }

    fn reset(&mut self, sid: u32) {
        self.session_id = sid;
        self.audio.clear();
        self.audio_crc = 0;
        self.room.reset();
        self.want_draft = false;
        self.draft_tokens.clear();
        self.draft_text.clear();
        self.draft_sample_len = 0;
        self.draft_quiet_ms = 0.0;
        self.draft_rev = 0;
        self.preview_work_ms = 0.0;
        self.freeze_sample = 0;
        self.frozen_prefix.clear();
        self.frozen_tokens = 0;
        self.freeze_cand_sample = None;
        self.freeze_cand_text.clear();
        self.freeze_cand_tokens = 0;
        self.preview_requested = false;
    }

    /// Audio the next preview transcribes, and whether it is a full chunk to freeze
    /// because the unfrozen audio no longer fits in one.
    fn preview_span(&self) -> (std::ops::Range<usize>, bool) {
        let start = self.freeze_sample;
        match first_chunk_end(&self.audio[start..]) {
            Some(end) => (start..start + end, true),
            None => (start..self.audio.len(), false),
        }
    }

    /// Whether `span` is silence after frozen text. The model can invent words for it.
    fn is_leftover_silence(&self, span: std::ops::Range<usize>) -> bool {
        self.freeze_sample > 0 && self.room.is_quiet(&self.audio, span)
    }

    /// Keep `text` as the finished transcript up to `sample` and start a new draft there.
    fn freeze(&mut self, sample: usize, text: &str, tokens: usize) {
        self.frozen_prefix = join_text(&self.frozen_prefix, text);
        self.frozen_tokens += tokens;
        self.freeze_sample = sample;
        self.freeze_cand_sample = None;
        self.freeze_cand_text.clear();
        self.freeze_cand_tokens = 0;
        self.draft_tokens.clear();
        self.draft_text.clear();
        self.draft_sample_len = sample;
        self.draft_quiet_ms = 0.0;
    }

    fn find_freeze_cut(&self) -> Option<usize> {
        if self.freeze_cand_sample.is_some()
            || self.draft_sample_len <= self.freeze_sample
            || !self.room.known()
            || !ends_sentence(&self.draft_text)
        {
            return None;
        }
        let covered = self.draft_sample_len;
        let pause_start = covered.saturating_sub((self.draft_quiet_ms * 16.0) as usize);
        let new_sound = self.room.first_sound(covered, false)?;
        if new_sound.saturating_sub(pause_start) < FREEZE_PAUSE_SAMPLES {
            return None;
        }
        let cut = (pause_start + FREEZE_MARGIN_SAMPLES)
            .max(new_sound.saturating_sub(FREEZE_MARGIN_SAMPLES))
            .min(new_sound.saturating_sub(320));
        let cut = cut - (cut % 320);
        if cut.saturating_sub(self.freeze_sample) >= FREEZE_MIN_SAMPLES
            && (cut >= covered || self.room.first_sound(cut, false) == Some(new_sound))
        {
            Some(cut)
        } else {
            None
        }
    }

    fn should_request_preview(&self) -> bool {
        let active_len = self.audio.len().saturating_sub(self.freeze_sample);
        if active_len < FIRST_DRAFT_SAMPLES || self.preview_running {
            return false;
        }
        let since_last = self.audio.len().saturating_sub(self.draft_sample_len);
        let regular = since_last >= DRAFT_CADENCE_SAMPLES
            && (!self.room.known()
                || self.draft_sample_len <= self.freeze_sample
                || self
                    .room
                    .has_sound_after(&self.audio, self.draft_sample_len, false)
                || since_last >= 24_000);
        let trailing_edge = self.room.known()
            && self.room.quiet_ms() >= SPEAKER_PAUSE_MS
            && self.draft_sample_len < self.audio.len()
            && self.draft_quiet_ms < SPEAKER_PAUSE_MS
            && since_last >= TRAILING_EDGE_CADENCE_SAMPLES;
        regular || trailing_edge
    }

    fn can_fast_accept(&self, clean_mode: bool) -> bool {
        self.draft_clean_mode == clean_mode
            && self.draft_sample_len > self.freeze_sample
            && self.draft_quiet_ms >= SPEAKER_PAUSE_MS
            && self.room.quiet_ms() >= SPEAKER_TOTAL_PAUSE_MS
            && !self
                .room
                .has_sound_after(&self.audio, self.draft_sample_len, true)
    }
}

fn handle_client(
    stream: UnixStream,
    engine: Arc<Mutex<CohereMetalEngine>>,
    clock_hold: Arc<ClockHold>,
    language: String,
) -> Result<bool> {
    let mut read_stream = stream.try_clone()?;
    let write_stream = Arc::new(Mutex::new(stream));
    let state = Arc::new((Mutex::new(SessionState::new()), Condvar::new()));
    let cancel = Arc::new(AtomicBool::new(false));

    // Background preview worker thread (4-layer interruptible CBs, never blocks StopTail)
    let w_state = Arc::clone(&state);
    let w_engine = Arc::clone(&engine);
    let w_clock = Arc::clone(&clock_hold);
    let w_cancel = Arc::clone(&cancel);
    let w_write = Arc::clone(&write_stream);
    let w_lang = language.clone();

    let worker = thread::spawn(move || {
        loop {
            let (
                sid,
                audio_tail,
                total_len,
                chunk_full,
                clean_mode,
                prev_tokens,
                frozen_prefix,
                quiet_ms,
                want_draft,
            ) = {
                let (lock, cv) = &*w_state;
                let mut st = lock.lock().unwrap();
                while !st.shutdown && !st.preview_requested {
                    st = cv.wait(st).unwrap();
                }
                if st.shutdown {
                    return;
                }
                st.preview_requested = false;
                if st.audio.len() < st.freeze_sample + FIRST_DRAFT_SAMPLES {
                    continue;
                }
                let (span, chunk_full) = st.preview_span();
                if st.is_leftover_silence(span.clone()) {
                    if chunk_full {
                        st.freeze(span.end, "", 0);
                    }
                    continue;
                }
                st.preview_running = true;
                let prev = if st.draft_clean_mode == st.clean_mode && !st.draft_tokens.is_empty() {
                    Some(st.draft_tokens.clone())
                } else {
                    None
                };
                (
                    st.session_id,
                    st.audio[span.clone()].to_vec(),
                    span.end,
                    chunk_full,
                    st.clean_mode,
                    prev,
                    st.frozen_prefix.clone(),
                    st.room.quiet_ms(),
                    st.want_draft,
                )
            };

            let res = {
                let mut eng = w_engine.lock().unwrap();
                let _busy = w_clock.begin_gpu_work();
                eng.transcribe(
                    &audio_tail,
                    &w_lang,
                    clean_mode,
                    prev_tokens.as_deref(),
                    4, // 4-layer interruptible CB chunks!
                    Some(&w_cancel),
                )
            };

            let emit_draft = {
                let (lock, cv) = &*w_state;
                let mut st = lock.lock().unwrap();
                st.preview_running = false;
                cv.notify_all();
                match res {
                    Ok(r) if !r.cancelled && st.session_id == sid => {
                        st.preview_work_ms += r.total_ms;
                        let sentence_end = st.freeze_cand_sample.filter(|&cand| {
                            total_len > cand
                                && st.room.has_sound_after(&st.audio, cand, false)
                                && r.text.len() > st.freeze_cand_text.len() + 2
                        });
                        if chunk_full {
                            st.freeze(total_len, &r.text, r.tokens.len());
                            // The audio after the cut is waiting. Draft it now.
                            st.preview_requested = true;
                            None
                        } else if let Some(cand) = sentence_end {
                            let text = std::mem::take(&mut st.freeze_cand_text);
                            let tokens = st.freeze_cand_tokens;
                            st.freeze(cand, &text, tokens);
                            None
                        } else {
                            st.draft_tokens = r.tokens;
                            st.draft_text = r.text;
                            st.draft_clean_mode = clean_mode;
                            st.draft_sample_len = total_len;
                            st.draft_quiet_ms = quiet_ms;
                            st.draft_rev += 1;
                            want_draft
                                .then(|| (st.draft_rev, join_text(&frozen_prefix, &st.draft_text)))
                        }
                    }
                    _ => None,
                }
            };

            if let Some((rev, full_text)) = emit_draft {
                let payload = encode_draft_payload(rev, &full_text);
                if let Ok(mut ws) = w_write.lock() {
                    let _ = write_frame(&mut *ws, Op::DraftEvent, 0, sid, &payload);
                }
            }
        }
    });

    let mut unload = false;
    loop {
        let frame = match read_frame(&mut read_stream) {
            Ok(f) => f,
            Err(_) => break,
        };

        match frame.op {
            Op::Ping => {
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::Ack, 0, frame.session_id, &[])?;
            }
            Op::Unload => {
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::Ack, 0, frame.session_id, &[])?;
                unload = true;
                break;
            }
            Op::Cancel => {
                clock_hold.set_recording_active(false);
                cancel.store(true, Ordering::Relaxed);
                let (lock, cv) = &*state;
                let mut st = lock.lock().unwrap();
                while st.preview_running {
                    st = cv.wait(st).unwrap();
                }
                cancel.store(false, Ordering::Relaxed);
                st.reset(0);
                drop(st);
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::Ack, 0, frame.session_id, &[])?;
            }
            Op::Audio16k => {
                clock_hold.set_recording_active(true);
                if frame.payload.len() >= 8 {
                    let offset =
                        u64::from_le_bytes(frame.payload[0..8].try_into().unwrap()) as usize;
                    let pcm_bytes = &frame.payload[8..];
                    let samples = parse_f32_le(pcm_bytes);
                    let want_draft = (frame.flags & FLAG_WANT_DRAFT) != 0;
                    let clean_mode = (frame.flags & FLAG_CLEAN_MODE) != 0;

                    let (lock, cv) = &*state;
                    let mut st = lock.lock().unwrap();
                    if frame.session_id != st.session_id {
                        st.reset(frame.session_id);
                    }
                    st.want_draft = want_draft;
                    st.clean_mode = clean_mode;
                    if offset == st.audio.len() {
                        st.audio_crc = crc32_update(st.audio_crc, pcm_bytes);
                        st.audio.extend_from_slice(&samples);
                        let audio_ptr = st.audio.as_ptr();
                        let audio_len = st.audio.len();
                        let slice = unsafe { std::slice::from_raw_parts(audio_ptr, audio_len) };
                        st.room.push(slice);
                    }
                    // Check sentence-prefix freeze trigger when new speech arrives after >= 350 ms pause
                    // (matching `_finished_sentence` in `cohere_scheduler.py`).
                    if let Some(cut) = st.find_freeze_cut() {
                        st.freeze_cand_sample = Some(cut);
                        st.freeze_cand_text = st.draft_text.clone();
                        st.freeze_cand_tokens = st.draft_tokens.len();
                    }
                    if st.should_request_preview() {
                        st.preview_requested = true;
                        cv.notify_one();
                    }
                }
            }
            Op::StopTail => {
                clock_hold.set_recording_active(false);
                let t0 = Instant::now();
                let clean_mode = (frame.flags & FLAG_CLEAN_MODE) != 0;

                // Immediately preempt any in-flight 4-layer preview CB (<1.5 ms)!
                cancel.store(true, Ordering::Relaxed);
                let (lock, cv) = &*state;
                let mut st = lock.lock().unwrap();
                while st.preview_running {
                    st = cv.wait(st).unwrap();
                }
                cancel.store(false, Ordering::Relaxed);
                let pending_ms = t0.elapsed().as_secs_f32() * 1000.0;

                if frame.payload.len() < 12 {
                    drop(st);
                    let mut ws = write_stream.lock().unwrap();
                    write_frame(&mut *ws, Op::NeedFull, 0, frame.session_id, &[])?;
                    continue;
                }
                let total_samples =
                    u64::from_le_bytes(frame.payload[0..8].try_into().unwrap()) as usize;
                let expected_crc = u32::from_le_bytes(frame.payload[8..12].try_into().unwrap());
                let tail_bytes = &frame.payload[12..];

                if frame.session_id == st.session_id
                    && st.audio.len() + tail_bytes.len() / 4 == total_samples
                {
                    st.audio_crc = crc32_update(st.audio_crc, tail_bytes);
                    st.audio.extend_from_slice(&parse_f32_le(tail_bytes));
                    if st.audio_crc != expected_crc {
                        drop(st);
                        let mut ws = write_stream.lock().unwrap();
                        write_frame(&mut *ws, Op::NeedFull, 0, frame.session_id, &[])?;
                        continue;
                    }
                    let audio_ptr = st.audio.as_ptr();
                    let audio_len = st.audio.len();
                    let slice = unsafe { std::slice::from_raw_parts(audio_ptr, audio_len) };
                    st.room.push(slice);
                } else {
                    drop(st);
                    let mut ws = write_stream.lock().unwrap();
                    write_frame(&mut *ws, Op::NeedFull, 0, frame.session_id, &[])?;
                    continue;
                }

                // Check Decision.SPEAKER fast-accept (<1 ms!)
                let can_fast_accept = st.can_fast_accept(clean_mode);

                let only_silence_left = st.is_leftover_silence(st.freeze_sample..st.audio.len());

                let (final_text, metrics) = if can_fast_accept || only_silence_left {
                    let text = join_text(&st.frozen_prefix, &st.draft_text);
                    let m = FinalMetrics {
                        pending_ms,
                        total_engine_ms: t0.elapsed().as_secs_f32() * 1000.0,
                        preview_work_ms: st.preview_work_ms,
                        phys_footprint_mb: phys_footprint_mb(),
                        decision_code: Decision::Speaker as u8,
                        streamed: 1,
                        output_tokens: (st.frozen_tokens + st.draft_tokens.len()) as u32,
                        total_samples_16k: st.audio.len() as u32,
                        ..Default::default()
                    };
                    (text, m)
                } else {
                    let use_draft =
                        if st.draft_clean_mode == clean_mode && !st.draft_tokens.is_empty() {
                            Some(st.draft_tokens.as_slice())
                        } else {
                            None
                        };
                    let mut eng = engine.lock().unwrap();
                    let _busy = clock_hold.begin_gpu_work();
                    let res = eng.transcribe(
                        &st.audio[st.freeze_sample..],
                        &language,
                        clean_mode,
                        use_draft,
                        0, // single CB on Stop
                        None,
                    )?;
                    let text = join_text(&st.frozen_prefix, &res.text);
                    let m = FinalMetrics {
                        encode_ms: res.encode_ms,
                        score_ms: res.decode_ms,
                        pending_ms,
                        total_engine_ms: t0.elapsed().as_secs_f32() * 1000.0,
                        preview_work_ms: st.preview_work_ms,
                        phys_footprint_mb: phys_footprint_mb(),
                        decision_code: Decision::Score as u8,
                        streamed: 1,
                        output_tokens: (st.frozen_tokens + res.tokens.len()) as u32,
                        total_samples_16k: st.audio.len() as u32,
                        ..Default::default()
                    };
                    (text, m)
                };

                st.reset(0);
                drop(st);
                let payload = encode_final_payload(&final_text, &metrics);
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::FinalText, 0, frame.session_id, &payload)?;
            }
            Op::FullAudio => {
                let t0 = Instant::now();
                let clean_mode = (frame.flags & FLAG_CLEAN_MODE) != 0;
                let samples = if frame.payload.len() >= 12 {
                    parse_f32_le(&frame.payload[12..])
                } else {
                    Vec::new()
                };
                let mut eng = engine.lock().unwrap();
                let _busy = clock_hold.begin_gpu_work();
                let res = eng.transcribe(&samples, &language, clean_mode, None, 0, None)?;
                let metrics = FinalMetrics {
                    encode_ms: res.encode_ms,
                    score_ms: res.decode_ms,
                    total_engine_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    phys_footprint_mb: phys_footprint_mb(),
                    decision_code: Decision::Whole as u8,
                    streamed: 0,
                    output_tokens: res.tokens.len() as u32,
                    total_samples_16k: samples.len() as u32,
                    ..Default::default()
                };
                let payload = encode_final_payload(&res.text, &metrics);
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::FinalText, 0, frame.session_id, &payload)?;
            }
            _ => {
                let mut ws = write_stream.lock().unwrap();
                write_frame(&mut *ws, Op::Error, 0, frame.session_id, b"unexpected op")?;
            }
        }
    }

    clock_hold.set_recording_active(false);
    {
        cancel.store(true, Ordering::Relaxed);
        let (lock, cv) = &*state;
        let mut st = lock.lock().unwrap();
        st.shutdown = true;
        cv.notify_all();
    }
    let _ = worker.join();
    Ok(unload)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let clean_mode = if args.verbatim { false } else { args.clean };

    let t0 = Instant::now();
    let mut engine = CohereMetalEngine::open(&args.model_dir, args.w8a8_cache.as_deref())?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(wav_path) = args.transcribe {
        let audio = read_wav_16k_mono(&wav_path)?;
        let _ = engine.transcribe(&audio, &args.language, clean_mode, None, 0, None)?;
        let res = engine.transcribe(&audio, &args.language, clean_mode, None, 0, None)?;
        println!(
            "load={:.1}ms encode={:.2}ms decode={:.2}ms total={:.2}ms tokens={} text={:?}",
            load_ms,
            res.encode_ms,
            res.decode_ms,
            res.total_ms,
            res.tokens.len(),
            res.text
        );
        return Ok(());
    }

    let sock_path = args
        .socket
        .context("--socket or --transcribe is required")?;
    if sock_path.exists() {
        let _ = fs::remove_file(&sock_path);
    }
    let listener =
        UnixListener::bind(&sock_path).with_context(|| format!("bind {}", sock_path.display()))?;

    let warm_pcm = vec![0.0f32; 8000];
    let _ = engine.transcribe(&warm_pcm, &args.language, clean_mode, None, 0, None);

    let clock_hold = Arc::new(ClockHold::start(clock_hold_ms_from_env())?);

    println!("READY");
    let _ = std::io::stdout().flush();

    let engine = Arc::new(Mutex::new(engine));
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                if handle_client(
                    stream,
                    Arc::clone(&engine),
                    Arc::clone(&clock_hold),
                    args.language.clone(),
                )? {
                    break;
                }
            }
            Err(e) => {
                eprintln!("accept error: {e}");
                break;
            }
        }
    }
    let _ = fs::remove_file(&sock_path);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemo_metal::chunks::MAX_CHUNK_SAMPLES;

    /// Deterministic low-amplitude broadband room floor (~-60 dBFS) so `Room::known()`
    /// calibrates after 200 ms without depending on external files or randomness.
    fn push_room_noise(buf: &mut Vec<f32>, samples: usize) {
        let mut s: u32 = 0x1234_5678 ^ (buf.len() as u32);
        for _ in 0..samples {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = ((s >> 8) as f32 / ((1u32 << 24) as f32) - 0.5) * 2.0;
            buf.push(n * 0.0005);
        }
    }

    /// Speech-like 440 Hz + 880 Hz tone well above room floor.
    fn push_speech(buf: &mut Vec<f32>, samples: usize) {
        let start = buf.len();
        for i in 0..samples {
            let t = (start + i) as f32 / 16_000.0;
            let sig = 0.15 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.08 * (2.0 * std::f32::consts::PI * 880.0 * t).sin();
            buf.push(sig);
        }
    }

    fn feed_state(st: &mut SessionState, audio: Vec<f32>) {
        st.audio = audio;
        let ptr = st.audio.as_ptr();
        let len = st.audio.len();
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        st.room.push(slice);
    }

    #[test]
    fn freeze_cut_fires_on_350ms_pause_after_3_5s() {
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        // 300 ms room floor to calibrate Room::known(), then 3.5 s speech (total 3.8 s = 60_800).
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 56_000);
        // 400 ms quiet pause (comfortably >= 350 ms FREEZE_PAUSE_SAMPLES = 5_600).
        push_room_noise(&mut audio, 6_400);
        let draft_end = audio.len() - 1_600; // draft ran 300 ms into the pause
        // New speech arrives after the pause.
        push_speech(&mut audio, 3_200);
        feed_state(&mut st, audio);

        assert!(st.room.known(), "room floor should be calibrated");
        st.draft_sample_len = draft_end;
        st.draft_quiet_ms = 280.0;
        st.draft_text = "This is the first sentence.".to_string();

        let cut = st
            .find_freeze_cut()
            .expect("should find freeze cut after 3.5s + >=350ms pause");
        assert_eq!(cut % 320, 0, "cut must be 20 ms frame aligned");
        assert!(
            cut >= FREEZE_MIN_SAMPLES,
            "cut {cut} should be >= FREEZE_MIN_SAMPLES ({FREEZE_MIN_SAMPLES})"
        );
        assert!(
            cut < st.audio.len() - 3_200,
            "cut {cut} should land inside the quiet pause before new speech"
        );
    }

    #[test]
    fn freeze_cut_rejects_short_audio_and_short_pause_and_incomplete_sentence() {
        // 1. Audio shorter than 3.5 s (FREEZE_MIN_SAMPLES = 56_000) must not freeze.
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 32_000); // 2.0 s speech -> total 2.3 s
        push_room_noise(&mut audio, 8_000); // 500 ms pause
        let draft_end = audio.len() - 1_600;
        push_speech(&mut audio, 3_200);
        feed_state(&mut st, audio);
        st.draft_sample_len = draft_end;
        st.draft_quiet_ms = 380.0;
        st.draft_text = "Short sentence.".to_string();
        assert!(
            st.find_freeze_cut().is_none(),
            "must not freeze when cut < 3.5 s"
        );

        // 2. Pause shorter than 350 ms must not freeze.
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 56_000);
        push_room_noise(&mut audio, 3_200); // only 200 ms pause
        let draft_end = audio.len() - 800;
        push_speech(&mut audio, 3_200);
        feed_state(&mut st, audio);
        st.draft_sample_len = draft_end;
        st.draft_quiet_ms = 140.0;
        st.draft_text = "Long enough sentence.".to_string();
        assert!(
            st.find_freeze_cut().is_none(),
            "must not freeze on a 200 ms pause (< 350 ms)"
        );

        // 3. Draft without terminal punctuation must not freeze.
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 56_000);
        push_room_noise(&mut audio, 6_400);
        let draft_end = audio.len() - 1_600;
        push_speech(&mut audio, 3_200);
        feed_state(&mut st, audio);
        st.draft_sample_len = draft_end;
        st.draft_quiet_ms = 280.0;
        st.draft_text = "Incomplete clause without punctuation".to_string();
        assert!(
            st.find_freeze_cut().is_none(),
            "must not freeze mid-sentence"
        );
    }

    #[test]
    fn speech_without_a_pause_freezes_in_full_chunks_and_loses_nothing() {
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 100 * 16_000);
        feed_state(&mut st, audio);

        let (mut covered, mut chunks) = (0, 0);
        loop {
            let (span, full) = st.preview_span();
            assert_eq!(span.start, covered, "a gap would drop spoken words");
            assert!(span.len() <= MAX_CHUNK_SAMPLES);
            covered = span.end;
            if !full {
                break;
            }
            chunks += 1;
            // A pending sentence cut must not survive into the next chunk.
            st.freeze_cand_sample = Some(span.start + 1);
            st.freeze(span.end, &format!("part {chunks}"), 2);
            assert!(st.freeze_cand_sample.is_none());
            assert!(
                !st.can_fast_accept(true),
                "audio after the cut has no draft yet"
            );
        }
        assert_eq!(covered, st.audio.len());
        assert_eq!(st.frozen_prefix, "part 1 part 2");
        assert_eq!(st.frozen_tokens, 4);
    }

    #[test]
    fn silence_left_after_a_full_chunk_is_not_transcribed_but_speech_is() {
        let mut quiet = Vec::new();
        push_room_noise(&mut quiet, 4_800);
        push_speech(&mut quiet, 33 * 16_000);
        let spoken = quiet.len();
        push_room_noise(&mut quiet, 4 * 16_000);
        let mut speech = quiet[..spoken + 2 * 16_000].to_vec();
        push_speech(&mut speech, 16_000);

        for (audio, leftover_silence) in [(quiet, true), (speech, false)] {
            let mut st = SessionState::new();
            feed_state(&mut st, audio);
            let (span, full) = st.preview_span();
            assert!(full && span.end >= spoken);
            assert!(!st.is_leftover_silence(span.clone()));
            st.freeze(span.end, "All of it.", 3);
            let rest = st.freeze_sample..st.audio.len();
            assert_eq!(st.is_leftover_silence(rest), leftover_silence);
        }
    }

    #[test]
    fn trailing_edge_preview_and_speaker_fast_accept() {
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        // 300 ms room floor + 1.0 s speech.
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 16_000);
        let speech_end = audio.len();
        // Add 170 ms of quiet tail after speech (2_720 samples < 3_200 regular cadence).
        // Room's 5-hop (50 ms) long-window detector reports ~125 ms quiet here.
        push_room_noise(&mut audio, 2_720);
        feed_state(&mut st, audio);

        assert!(st.room.known());
        assert!(
            st.room.quiet_ms() >= SPEAKER_PAUSE_MS,
            "expected quiet_ms >= {SPEAKER_PAUSE_MS}, got {}",
            st.room.quiet_ms()
        );

        // Simulate last draft taken right at end of speech (draft_quiet_ms = 0).
        // since_last = 2_720 >= 1_600 (100 ms) but < 3_200 (200 ms regular cadence),
        // and no sound arrived after draft -> trailing-edge preview MUST fire once!
        st.draft_sample_len = speech_end;
        st.draft_quiet_ms = 0.0;
        st.draft_text = "Hello world.".to_string();
        assert!(
            st.should_request_preview(),
            "trailing-edge preview should fire once when speaker goes quiet"
        );

        // After the trailing-edge preview completes, draft covers audio and records quiet_ms.
        st.draft_sample_len = st.audio.len();
        st.draft_quiet_ms = st.room.quiet_ms();

        // Add another 40 ms of quiet before Stop (total quiet >= 140 ms).
        let mut more = st.audio.clone();
        push_room_noise(&mut more, 640);
        feed_state(&mut st, more);

        assert!(
            !st.should_request_preview(),
            "must not fire a second trailing-edge preview while still quiet"
        );
        assert!(
            st.can_fast_accept(true),
            "Decision.SPEAKER fast-accept should fire on settled quiet tail"
        );
        assert!(
            !st.can_fast_accept(false),
            "must not fast-accept when clean_mode mismatches draft"
        );
    }

    #[test]
    fn speaker_fast_accept_rejects_speech_after_draft() {
        let mut st = SessionState::new();
        let mut audio = Vec::new();
        // 300 ms room floor + 1.0 s speech + 200 ms quiet.
        push_room_noise(&mut audio, 4_800);
        push_speech(&mut audio, 16_000);
        push_room_noise(&mut audio, 3_200);
        let draft_end = audio.len();
        feed_state(&mut st, audio.clone());

        st.draft_sample_len = draft_end;
        st.draft_quiet_ms = st.room.quiet_ms();
        st.draft_text = "First part.".to_string();
        assert!(st.can_fast_accept(true));

        // Now new speech arrives AFTER the draft, followed by another 200 ms quiet!
        push_speech(&mut audio, 3_200);
        push_room_noise(&mut audio, 3_200);
        feed_state(&mut st, audio);

        assert!(
            st.room.quiet_ms() >= SPEAKER_TOTAL_PAUSE_MS,
            "room is quiet again at Stop"
        );
        assert!(
            !st.can_fast_accept(true),
            "Decision.SPEAKER MUST reject when any speech arrived after draft_sample_len"
        );
    }

    #[test]
    fn clock_hold_disabled_spawns_no_thread() {
        let ch = ClockHold::start(0).expect("disabled clock hold should succeed");
        assert!(ch.handle.is_none());
        ch.set_recording_active(true);
        assert!(ch.shared.recording_active.load(Ordering::Acquire));
        {
            let _g = ch.begin_gpu_work();
            assert!(ch.shared.gpu_busy.load(Ordering::Acquire));
        }
        assert!(!ch.shared.gpu_busy.load(Ordering::Acquire));
        assert!(ch.shared.last_gpu_done_ns.load(Ordering::Acquire) > 0);
        ch.set_recording_active(false);
        assert!(!ch.shared.recording_active.load(Ordering::Acquire));
    }

    #[test]
    fn clock_hold_enabled_runs_and_stops_cleanly() {
        let ch = ClockHold::start(DEFAULT_CLOCK_HOLD_MS).expect("enabled clock hold should start");
        assert!(ch.handle.is_some());
        ch.set_recording_active(true);
        thread::sleep(Duration::from_millis(30));
        {
            let _g = ch.begin_gpu_work();
            assert!(ch.shared.gpu_busy.load(Ordering::Acquire));
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!ch.shared.gpu_busy.load(Ordering::Acquire));
        ch.set_recording_active(false);
        drop(ch);
    }
}
