//! Drop-in native Rust + Metal 4 NAX NTM2 Unix Domain Socket engine for Nemo.
//!
//! Features:
//! - Background preview worker thread with 4-layer CB `AtomicBool` preemption so
//!   rolling drafts never block `StopTail` (`pending_ms < 1.5 ms`).
//! - 8-band `room.rs` pause detector with `<1 ms` `Decision.SPEAKER` fast-accept.
//! - Sentence-prefix freezing (reuses completed sentences after 4.5 s + 600 ms quiet
//!   pause so long recordings only re-encode the trailing active sentence).

use anyhow::{Context, Result, bail};
use clap::Parser;
use nemo_metal::engine::CohereMetalEngine;
use nemo_metal::room::Room;
use nemo_protocol::{
    Decision, FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, Op, read_frame, write_frame,
};
use std::fs;
use std::io::Write;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

const FIRST_DRAFT_SAMPLES: usize = 5_600; // 350 ms
const DRAFT_CADENCE_SAMPLES: usize = 3_200; // 200 ms
const FREEZE_MIN_SAMPLES: usize = 72_000; // 4.5 s
const FREEZE_PAUSE_SAMPLES: usize = 9_600; // 600 ms
const FREEZE_MARGIN_SAMPLES: usize = 2_880; // 180 ms
const SPEAKER_PAUSE_MS: f32 = 180.0;
const SPEAKER_TOTAL_PAUSE_MS: f32 = 200.0;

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

fn join_prefix(prefix: &str, tail: &str) -> String {
    match (prefix.is_empty(), tail.is_empty()) {
        (true, _) => tail.to_owned(),
        (false, true) => prefix.to_owned(),
        (false, false) => format!("{prefix} {tail}"),
    }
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

    // Sentence-prefix freezing state
    freeze_sample: usize,
    frozen_prefix: String,
    freeze_cand_sample: Option<usize>,
    freeze_cand_text: String,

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
            freeze_cand_sample: None,
            freeze_cand_text: String::new(),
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
        self.freeze_cand_sample = None;
        self.freeze_cand_text.clear();
        self.preview_requested = false;
    }
}

fn handle_client(
    stream: UnixStream,
    engine: Arc<Mutex<CohereMetalEngine>>,
    language: String,
) -> Result<bool> {
    let mut read_stream = stream.try_clone()?;
    let write_stream = Arc::new(Mutex::new(stream));
    let state = Arc::new((Mutex::new(SessionState::new()), Condvar::new()));
    let cancel = Arc::new(AtomicBool::new(false));

    // Background preview worker thread (4-layer interruptible CBs, never blocks StopTail)
    let w_state = Arc::clone(&state);
    let w_engine = Arc::clone(&engine);
    let w_cancel = Arc::clone(&cancel);
    let w_write = Arc::clone(&write_stream);
    let w_lang = language.clone();

    let worker = thread::spawn(move || {
        loop {
            let (
                sid,
                audio_tail,
                total_len,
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
                st.preview_running = true;
                let prev = if st.draft_clean_mode == st.clean_mode && !st.draft_tokens.is_empty() {
                    Some(st.draft_tokens.clone())
                } else {
                    None
                };
                (
                    st.session_id,
                    st.audio[st.freeze_sample..].to_vec(),
                    st.audio.len(),
                    st.clean_mode,
                    prev,
                    st.frozen_prefix.clone(),
                    st.room.quiet_ms(),
                    st.want_draft,
                )
            };

            let res = {
                let mut eng = w_engine.lock().unwrap();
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
                        // Check sentence-prefix freeze eligibility
                        if let Some(cand_sample) = st.freeze_cand_sample {
                            if total_len > cand_sample
                                && st.room.has_sound_after(&st.audio, cand_sample, false)
                                && r.text.len() > st.freeze_cand_text.len() + 2
                            {
                                // Lock in the frozen sentence!
                                let new_prefix =
                                    join_prefix(&st.frozen_prefix, &st.freeze_cand_text);
                                st.frozen_prefix = new_prefix;
                                st.freeze_sample = cand_sample;
                                st.freeze_cand_sample = None;
                                st.freeze_cand_text.clear();
                                st.draft_tokens.clear();
                                st.draft_text.clear();
                                st.draft_sample_len = cand_sample;
                                None
                            } else {
                                st.draft_tokens = r.tokens;
                                st.draft_text = r.text;
                                st.draft_clean_mode = clean_mode;
                                st.draft_sample_len = total_len;
                                st.draft_quiet_ms = quiet_ms;
                                st.draft_rev += 1;
                                if want_draft {
                                    Some((
                                        st.draft_rev,
                                        join_prefix(&frozen_prefix, &st.draft_text),
                                    ))
                                } else {
                                    None
                                }
                            }
                        } else {
                            st.draft_tokens = r.tokens;
                            st.draft_text = r.text;
                            st.draft_clean_mode = clean_mode;
                            st.draft_sample_len = total_len;
                            st.draft_quiet_ms = quiet_ms;
                            st.draft_rev += 1;
                            if want_draft {
                                Some((st.draft_rev, join_prefix(&frozen_prefix, &st.draft_text)))
                            } else {
                                None
                            }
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
                    // Check sentence-prefix freeze trigger when new speech arrives after >= 600 ms pause
                    // (matching `_finished_sentence` in `cohere_scheduler.py`).
                    if st.freeze_cand_sample.is_none()
                        && st.draft_sample_len > st.freeze_sample
                        && st.room.known()
                        && ends_sentence(&st.draft_text)
                    {
                        let covered = st.draft_sample_len;
                        let pause_start =
                            covered.saturating_sub((st.draft_quiet_ms * 16.0) as usize);
                        if let Some(new_sound) = st.room.first_sound(covered, false)
                            && new_sound.saturating_sub(pause_start) >= FREEZE_PAUSE_SAMPLES
                        {
                            let cut = (pause_start + FREEZE_MARGIN_SAMPLES)
                                .max(new_sound.saturating_sub(FREEZE_MARGIN_SAMPLES))
                                .min(new_sound.saturating_sub(320));
                            let cut = cut - (cut % 320);
                            if cut.saturating_sub(st.freeze_sample) >= FREEZE_MIN_SAMPLES
                                && (cut >= covered
                                    || st.room.first_sound(cut, false) == Some(new_sound))
                            {
                                st.freeze_cand_sample = Some(cut);
                                st.freeze_cand_text = st.draft_text.clone();
                            }
                        }
                    }
                    let active_len = st.audio.len().saturating_sub(st.freeze_sample);
                    let since_last = st.audio.len().saturating_sub(st.draft_sample_len);
                    let need_preview = active_len >= FIRST_DRAFT_SAMPLES
                        && since_last >= DRAFT_CADENCE_SAMPLES
                        && !st.preview_running
                        && (!st.room.known()
                            || st.draft_sample_len == 0
                            || st
                                .room
                                .has_sound_after(&st.audio, st.draft_sample_len, false)
                            || since_last >= 24_000);
                    if need_preview {
                        st.preview_requested = true;
                        cv.notify_one();
                    }
                }
            }
            Op::StopTail => {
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
                let can_fast_accept = st.draft_clean_mode == clean_mode
                    && st.draft_sample_len > st.freeze_sample
                    && st.draft_quiet_ms >= SPEAKER_PAUSE_MS
                    && st.room.quiet_ms() >= SPEAKER_TOTAL_PAUSE_MS
                    && !st
                        .room
                        .has_sound_after(&st.audio, st.draft_sample_len, true);

                let (final_text, metrics) = if can_fast_accept {
                    let text = join_prefix(&st.frozen_prefix, &st.draft_text);
                    let m = FinalMetrics {
                        pending_ms,
                        total_engine_ms: t0.elapsed().as_secs_f32() * 1000.0,
                        preview_work_ms: st.preview_work_ms,
                        phys_footprint_mb: phys_footprint_mb(),
                        decision_code: Decision::Speaker as u8,
                        streamed: 1,
                        output_tokens: st.draft_tokens.len() as u32,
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
                    let res = eng.transcribe(
                        &st.audio[st.freeze_sample..],
                        &language,
                        clean_mode,
                        use_draft,
                        0, // single CB on Stop
                        None,
                    )?;
                    let text = join_prefix(&st.frozen_prefix, &res.text);
                    let m = FinalMetrics {
                        encode_ms: res.encode_ms,
                        score_ms: res.decode_ms,
                        pending_ms,
                        total_engine_ms: t0.elapsed().as_secs_f32() * 1000.0,
                        preview_work_ms: st.preview_work_ms,
                        phys_footprint_mb: phys_footprint_mb(),
                        decision_code: Decision::Score as u8,
                        streamed: 1,
                        output_tokens: res.tokens.len() as u32,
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

    println!("READY");
    let _ = std::io::stdout().flush();

    let engine = Arc::new(Mutex::new(engine));
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                if handle_client(stream, Arc::clone(&engine), args.language.clone())? {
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
