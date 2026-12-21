//! Standalone CLI WAV transcription using a confined `nemo-engine` subprocess over a
//! temporary owner-only (`0700` / `0600`) Unix domain socket.
//!
//! Emits content-free structured JSON telemetry (`model_load` and `transcription` events)
//! to both `<data_dir>/inference.log` (`0600`) and `stderr` matching `scripts/verify-offline.py`,
//! and guarantees `killpg(SIGKILL)` + `wait()` cleanup in a drop guard so no engine process leaks.

use crate::{
    engine_worker::{helper_path_for_home, resolve_locked_engine_python},
    format::format_transcript,
    sandbox::ENGINE_LOCAL_ONLY_PROFILE,
    telemetry::rfc3339_utc,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use nemo_audio::{resample::StreamingResampler, wav::read_mono_pcm16};
use nemo_protocol::{
    Crc32, FLAG_CLEAN_MODE, FinalMetrics, FrameReader, Op, decode_final_text,
    write_audio_chunk_frame, write_frame, write_stop_tail_frame,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    ffi::OsStr,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            fs::{OpenOptionsExt, PermissionsExt},
            net::UnixStream,
            process::CommandExt,
        },
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tempfile::TempDir;

const READY_TIMEOUT: Duration = Duration::from_secs(120);
const FINAL_TIMEOUT: Duration = Duration::from_secs(120);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const UNLOAD_GRACE: Duration = Duration::from_millis(500);
/// 0.5 s @ 16 kHz mono f32 (32 KiB per `Op::Audio16k` chunk).
const STREAM_CHUNK_SAMPLES: usize = 8_000;

/// Configuration for one-shot or batch CLI WAV transcription.
#[derive(Clone, Debug)]
pub struct TranscribeConfig {
    pub engine_cmd: PathBuf,
    pub model_dir: PathBuf,
    pub data_dir: PathBuf,
    pub sandbox: bool,
    pub remove_trailing_period: bool,
    pub clean_transcript: bool,
    pub voice_cleanup: crate::settings::VoiceCleanup,
    pub extra_env: Vec<(String, String)>,
}

/// Transcription output and engine stage telemetry for one WAV file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub text: String,
    pub formatted: String,
    pub raw_text: String,
    pub metrics: FinalMetrics,
    pub load_ms: f64,
    pub transcribe_ms: f64,
}

/// Read a 16 kHz or 48 kHz mono PCM16 WAV file and return 16 kHz mono `f32` samples and duration.
pub fn read_wav_as_16k_mono(wav_path: &Path) -> Result<(Vec<f32>, f64)> {
    let (pcm, sample_rate) = read_mono_pcm16(wav_path)?;
    let audio_seconds = pcm.len() as f64 / f64::from(sample_rate);
    let mut resampler = StreamingResampler::new(sample_rate)?;
    let expected_16k = if sample_rate == 48_000 {
        pcm.len().div_ceil(3)
    } else {
        pcm.len()
    };
    let mut full_16k = Vec::with_capacity(expected_16k);
    resampler.push_i16(&pcm, 32_768.0, &mut full_16k)?;
    resampler.finish(&mut full_16k)?;
    Ok((full_16k, audio_seconds))
}

/// Transcribe a single 16 kHz or 48 kHz mono PCM16 WAV file using a confined `nemo-engine`.
pub fn transcribe_wav(wav_path: &Path, cfg: &TranscribeConfig) -> Result<TranscribeResult> {
    let mut results = transcribe_wavs(&[wav_path.to_path_buf()], cfg)?;
    results
        .pop()
        .ok_or_else(|| anyhow!("no transcription result produced"))
}

/// Transcribe one or more WAV files sharing a single confined `nemo-engine` subprocess.
pub fn transcribe_wavs(
    wav_paths: &[PathBuf],
    cfg: &TranscribeConfig,
) -> Result<Vec<TranscribeResult>> {
    ensure!(!wav_paths.is_empty(), "at least one WAV path is required");

    // Validate and resample inputs up front so invalid files fail fast before loading weights.
    let mut prepared = Vec::with_capacity(wav_paths.len());
    for path in wav_paths {
        if cfg.voice_cleanup.transcription() {
            let (pcm, rate) = read_mono_pcm16(path)?;
            let seconds = pcm.len() as f64 / f64::from(rate);
            prepared.push((crate::capture::cleaned_speech(&pcm, rate)?, seconds));
        } else {
            prepared.push(read_wav_as_16k_mono(path)?);
        }
    }

    let log_path = cfg.data_dir.join("inference.log");
    let mut session = match TranscribeEngine::spawn(cfg) {
        Ok(engine) => {
            emit_inference_event(
                &log_path,
                "model_load",
                serde_json::json!({
                    "success": true,
                    "load_ms": engine.load_ms,
                    "sandbox": cfg.sandbox,
                    "python_cache_hit": engine.python_cache_hit,
                    "python_resolve_ms": engine.python_resolve_ms,
                    "spawn_to_ready_ms": engine.spawn_to_ready_ms,
                    "uds_connect_ms": engine.uds_connect_ms,
                }),
            );
            engine
        }
        Err(err) => {
            emit_inference_event(
                &log_path,
                "model_load",
                serde_json::json!({
                    "success": false,
                    "sandbox": cfg.sandbox,
                    "error": format!("{err:#}"),
                }),
            );
            return Err(err);
        }
    };

    let mut out = Vec::with_capacity(prepared.len());
    for (idx, (samples_16k, audio_seconds)) in prepared.into_iter().enumerate() {
        let session_id = (idx as u32).saturating_add(1);
        let started = Instant::now();
        match session.transcribe_samples(session_id, &samples_16k, cfg.clean_transcript) {
            Ok((raw_text, metrics)) => {
                let transcribe_ms = started.elapsed().as_secs_f64() * 1000.0;
                let formatted = format_transcript(&raw_text, cfg.remove_trailing_period).to_owned();
                emit_inference_event(
                    &log_path,
                    "transcription",
                    serde_json::json!({
                        "success": true,
                        "audio_seconds": audio_seconds,
                        "stop_to_final_ms": transcribe_ms,
                        "decision": metrics.decision().as_str(),
                        "streamed": metrics.streamed != 0,
                        "encode_ms": metrics.encode_ms,
                        "ctc_ms": metrics.ctc_ms,
                        "score_ms": metrics.score_ms,
                        "pending_ms": metrics.pending_ms,
                        "total_engine_ms": metrics.total_engine_ms,
                        "preview_work_ms": metrics.preview_work_ms,
                        "pulse_updates": metrics.pulse_updates,
                        "commit_updates": metrics.commit_updates,
                        "phys_footprint_mb": metrics.phys_footprint_mb,
                        "output_tokens": metrics.output_tokens,
                        "total_samples_16k": metrics.total_samples_16k,
                    }),
                );
                out.push(TranscribeResult {
                    text: formatted.clone(),
                    formatted,
                    raw_text,
                    metrics,
                    load_ms: session.load_ms,
                    transcribe_ms,
                });
            }
            Err(err) => {
                let transcribe_ms = started.elapsed().as_secs_f64() * 1000.0;
                emit_inference_event(
                    &log_path,
                    "transcription",
                    serde_json::json!({
                        "success": false,
                        "audio_seconds": audio_seconds,
                        "stop_to_final_ms": transcribe_ms,
                        "error": format!("{err:#}"),
                    }),
                );
                session.shutdown();
                return Err(err);
            }
        }
    }

    session.shutdown();
    Ok(out)
}

fn validated_python_override(raw: Option<&OsStr>) -> Option<PathBuf> {
    let raw = raw?;
    let path = Path::new(raw);
    if !path.is_absolute() {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    if meta.is_file() && (meta.permissions().mode() & 0o111 != 0) {
        Some(path.to_path_buf())
    } else {
        None
    }
}

/// Build the confined `nemo-engine` command with `.env_clear()` and a minimal allowlist.
pub fn build_transcribe_command(cfg: &TranscribeConfig, sock_path: &Path) -> Command {
    build_transcribe_command_with_python(cfg, sock_path, None)
}

fn build_transcribe_command_with_python(
    cfg: &TranscribeConfig,
    sock_path: &Path,
    resolved_python: Option<&Path>,
) -> Command {
    let mut cmd = if cfg.sandbox {
        let mut c = Command::new("/usr/bin/sandbox-exec");
        c.arg("-p")
            .arg(ENGINE_LOCAL_ONLY_PROFILE)
            .arg(&cfg.engine_cmd);
        c
    } else {
        Command::new(&cfg.engine_cmd)
    };
    let home = std::env::var_os("HOME");
    let fixed_path = helper_path_for_home(home.as_deref());
    cmd.arg("--model-dir")
        .arg(&cfg.model_dir)
        .arg("--socket")
        .arg(sock_path)
        .env_clear()
        .env("PATH", fixed_path);
    if let Some(home) = home {
        cmd.env("HOME", home);
    }
    if let Some(cache) = std::env::var_os("UV_CACHE_DIR") {
        cmd.env("UV_CACHE_DIR", cache);
    }
    if let Some(py) = validated_python_override(std::env::var_os("NEMO_PYTHON").as_deref()) {
        cmd.env("NEMO_PYTHON", py);
    } else if let Some(py) =
        resolved_python.and_then(|p| validated_python_override(Some(p.as_os_str())))
    {
        cmd.env("NEMO_PYTHON", py);
    }
    for (k, v) in crate::paths::engine_vocabulary_env(&cfg.extra_env) {
        cmd.env(k, v);
    }
    for (k, v) in &cfg.extra_env {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .process_group(0);
    cmd
}

/// Drop guard guaranteeing `killpg(SIGKILL)` + `wait()` + socket removal on any exit path.
struct EngineProcessGuard {
    _run_dir: TempDir,
    sock_path: PathBuf,
    child: Option<Child>,
}

impl EngineProcessGuard {
    fn reap_now(&mut self) -> Option<std::process::ExitStatus> {
        let status = self
            .child
            .take()
            .and_then(|mut child| reap_child(&mut child));
        let _ = fs::remove_file(&self.sock_path);
        status
    }

    fn shutdown_graceful(&mut self, stream: Option<&mut UnixStream>) {
        if let Some(stream) = stream {
            let _ = write_frame(stream, Op::Unload, 0, 0, &[]);
            let _ = stream.flush();
        }
        if let Some(mut child) = self.child.take() {
            let deadline = Instant::now() + UNLOAD_GRACE;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    _ => {
                        let _ = reap_child(&mut child);
                        break;
                    }
                }
            }
        }
        let _ = fs::remove_file(&self.sock_path);
    }
}

impl Drop for EngineProcessGuard {
    fn drop(&mut self) {
        if self.child.is_some() {
            let _ = self.reap_now();
        } else {
            let _ = fs::remove_file(&self.sock_path);
        }
    }
}

fn reap_child(child: &mut Child) -> Option<std::process::ExitStatus> {
    let pid = child.id() as libc::pid_t;
    if pid > 0 {
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
    }
    child.wait().ok()
}

struct TranscribeEngine {
    guard: EngineProcessGuard,
    stream: Option<UnixStream>,
    reader: FrameReader,
    load_ms: f64,
    python_cache_hit: bool,
    python_resolve_ms: f64,
    spawn_to_ready_ms: f64,
    uds_connect_ms: f64,
}

impl TranscribeEngine {
    fn spawn(cfg: &TranscribeConfig) -> Result<Self> {
        let cache_file = cfg.data_dir.join("run/engine-python-cache.json");
        let sandbox_profile = cfg.sandbox.then_some(ENGINE_LOCAL_ONLY_PROFILE);
        let resolved =
            resolve_locked_engine_python(&cfg.engine_cmd, Some(&cache_file), sandbox_profile, None);
        match Self::spawn_attempt(cfg, &resolved) {
            Ok(engine) => Ok(engine),
            Err(_err) if resolved.from_cache => {
                let _ = fs::remove_file(&cache_file);
                let fresh = resolve_locked_engine_python(
                    &cfg.engine_cmd,
                    Some(&cache_file),
                    sandbox_profile,
                    None,
                );
                Self::spawn_attempt(cfg, &fresh)
            }
            Err(err) => Err(err),
        }
    }

    fn spawn_attempt(
        cfg: &TranscribeConfig,
        resolved: &crate::engine_worker::ResolvedEnginePython,
    ) -> Result<Self> {
        let started = Instant::now();
        let run_dir = tempfile::Builder::new()
            .prefix("nemo-cli-")
            .tempdir()
            .context("create temporary UDS directory")?;
        fs::set_permissions(run_dir.path(), fs::Permissions::from_mode(0o700))
            .context("chmod 0700 temporary UDS directory")?;
        let sock_path = run_dir.path().join("engine.sock");

        let mut cmd =
            build_transcribe_command_with_python(cfg, &sock_path, resolved.path.as_deref());
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn nemo-engine {}", cfg.engine_cmd.display()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing nemo-engine stdout pipe"))?;

        let mut guard = EngineProcessGuard {
            _run_dir: run_dir,
            sock_path: sock_path.clone(),
            child: Some(child),
        };

        if let Err(err) = wait_for_ready_line(&mut stdout, READY_TIMEOUT) {
            let status = guard.reap_now();
            return Err(err.context(format!("exit={status:?}")));
        }

        let spawn_to_ready_ms = started.elapsed().as_secs_f64() * 1000.0;
        // Enforce owner-only 0600 mode on the bound engine socket.
        if sock_path.exists() {
            let _ = fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600));
        }

        let connect_started = Instant::now();
        let stream = UnixStream::connect(&sock_path)
            .with_context(|| format!("connect engine UDS {}", sock_path.display()))?;
        crate::tune_uds_socket(stream.as_raw_fd());
        stream.set_read_timeout(Some(FINAL_TIMEOUT))?;
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let uds_connect_ms = connect_started.elapsed().as_secs_f64() * 1000.0;

        let load_ms = started.elapsed().as_secs_f64() * 1000.0 + resolved.resolve_ms;
        Ok(Self {
            guard,
            stream: Some(stream),
            reader: FrameReader::new(),
            load_ms,
            python_cache_hit: resolved.cache_hit,
            python_resolve_ms: resolved.resolve_ms,
            spawn_to_ready_ms,
            uds_connect_ms,
        })
    }

    fn transcribe_samples(
        &mut self,
        session_id: u32,
        full_16k: &[f32],
        clean_transcript: bool,
    ) -> Result<(String, FinalMetrics)> {
        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| anyhow!("engine UDS stream already closed"))?;

        let mut crc = Crc32::new();
        crc.update_f32(full_16k);
        let expected_crc = crc.finalize();
        let flags = if clean_transcript { FLAG_CLEAN_MODE } else { 0 };

        // Stream 16 kHz chunks via `Op::Audio16k`, reserving the final tail for `Op::StopTail`.
        let mut offset = 0usize;
        while offset + STREAM_CHUNK_SAMPLES < full_16k.len() {
            let end = offset + STREAM_CHUNK_SAMPLES;
            write_audio_chunk_frame(
                stream,
                flags,
                session_id,
                offset as u64,
                &full_16k[offset..end],
            )?;
            offset = end;
        }
        let tail = &full_16k[offset..];
        write_stop_tail_frame(
            stream,
            Op::StopTail,
            flags,
            session_id,
            full_16k.len() as u64,
            expected_crc,
            tail,
        )?;

        loop {
            let frame = self.reader.read_frame(stream)?;
            if frame.session_id != session_id && frame.op != Op::Error {
                continue;
            }
            match frame.op {
                Op::DraftEvent => continue,
                Op::NeedFull => {
                    write_stop_tail_frame(
                        stream,
                        Op::FullAudio,
                        flags,
                        session_id,
                        full_16k.len() as u64,
                        expected_crc,
                        full_16k,
                    )?;
                }
                Op::FinalText => {
                    return decode_final_text(&frame.payload);
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(&frame.payload);
                    bail!("nemo-engine error: {msg}");
                }
                other => {
                    bail!("unexpected reply op {other:?} during WAV transcription");
                }
            }
        }
    }

    fn shutdown(&mut self) {
        let mut stream = self.stream.take();
        self.guard.shutdown_graceful(stream.as_mut());
    }
}

impl Drop for TranscribeEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn wait_for_ready_line(stdout: &mut std::process::ChildStdout, timeout: Duration) -> Result<()> {
    let fd = stdout.as_raw_fd();
    let deadline = Instant::now() + timeout;
    let mut line_bytes = Vec::with_capacity(32);

    loop {
        let now = Instant::now();
        if now >= deadline {
            bail!(
                "nemo-engine timed out waiting for READY after {} s",
                timeout.as_secs()
            );
        }
        let rem_ms = deadline
            .duration_since(now)
            .as_millis()
            .clamp(1, i32::MAX as u128) as libc::c_int;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err).context("poll nemo-engine stdout");
        }
        if rc == 0 {
            bail!(
                "nemo-engine timed out waiting for READY after {} s",
                timeout.as_secs()
            );
        }

        let mut byte = [0u8; 1];
        match stdout.read(&mut byte) {
            Ok(0) => {
                let partial = String::from_utf8_lossy(&line_bytes);
                bail!("nemo-engine exited before READY (got {:?})", partial.trim());
            }
            Ok(_) => {
                line_bytes.push(byte[0]);
                if byte[0] == b'\n' || line_bytes.len() >= 128 {
                    let line = String::from_utf8_lossy(&line_bytes);
                    if line.trim() == "READY" {
                        return Ok(());
                    }
                    bail!("unexpected nemo-engine readiness line: {:?}", line.trim());
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err).context("read nemo-engine READY line"),
        }
    }
}

/// Write a single content-free structured telemetry JSON line to `<data_dir>/inference.log`
/// (created with mode `0600`) AND to `stderr`.
fn emit_inference_event(log_path: &Path, event: &str, fields: Value) {
    let mut map = match fields {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    let unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    map.insert("event".into(), event.into());
    map.insert("ts".into(), rfc3339_utc(unix_ms).into());
    map.insert("version".into(), env!("CARGO_PKG_VERSION").into());
    map.insert("process_pid".into(), std::process::id().into());

    let Ok(line) = serde_json::to_string(&Value::Object(map)) else {
        return;
    };

    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut file) = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(log_path)
    {
        let _ = fs::set_permissions(log_path, fs::Permissions::from_mode(0o600));
        let _ = writeln!(file, "{line}");
        let _ = file.flush();
    }
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "{line}");
    let _ = stderr.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_wav_16k(path: &Path, num_samples: usize) {
        let sample_rate: u32 = 16_000;
        let data_bytes = (num_samples * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
        buf.extend_from_slice(&2u16.to_le_bytes()); // block align
        buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let t = i as f64 / f64::from(sample_rate);
            let sample = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 12_000.0) as i16;
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        fs::write(path, buf).unwrap();
    }

    fn write_mock_engine_script(path: &Path, transcript: &str, force_need_full: bool) {
        let need_full_py = if force_need_full { "True" } else { "False" };
        let script = format!(
            r#"#!/usr/bin/python3
import argparse, os, socket, struct, sys, zlib

MAGIC = b"NTM2"
HDR = struct.Struct("<4sBBHII")
METRICS = struct.Struct("<7fIIBB2xII")

def recv_exact(conn, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:])
        if r == 0:
            return None if got == 0 else (_ for _ in ()).throw(EOFError())
        got += r
    return bytes(buf)

def read_frame(conn):
    h = recv_exact(conn, HDR.size)
    if h is None:
        return None
    magic, op, flags, _res, sid, plen = HDR.unpack(h)
    assert magic == MAGIC
    payload = recv_exact(conn, plen)
    return op, flags, sid, payload

def write_frame(conn, op, sid, payload=b""):
    conn.sendall(HDR.pack(MAGIC, op, 0, 0, sid, len(payload)) + payload)

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", required=True)
parser.add_argument("--socket", required=True)
args = parser.parse_args()

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
os.chmod(args.socket, 0o600)
srv.listen(2)
sys.stdout.write("READY\n")
sys.stdout.flush()

conn, _ = srv.accept()
with conn:
    buf = bytearray()
    chunks_seen = 0
    seen_audio_clean = False
    force_need_full = {need_full_py}
    while True:
        frame = read_frame(conn)
        if frame is None:
            break
        op, flags, sid, payload = frame
        if op == 0x01:  # AUDIO_16K
            (offset,) = struct.unpack_from("<Q", payload, 0)
            assert offset == len(buf) // 4, (offset, len(buf) // 4)
            buf.extend(payload[8:])
            chunks_seen += 1
            seen_audio_clean = bool(flags & 0x02)
        elif op == 0x02:  # STOP_TAIL
            total, expected_crc = struct.unpack_from("<QI", payload, 0)
            tail = payload[12:]
            buf.extend(tail)
            assert len(buf) // 4 == total, (len(buf) // 4, total)
            actual_crc = zlib.crc32(buf) & 0xFFFFFFFF
            assert actual_crc == expected_crc, (actual_crc, expected_crc)
            if force_need_full:
                force_need_full = False
                write_frame(conn, 0x06, sid)  # NEED_FULL
            else:
                out_text = {transcript:?}
                if os.environ.get("MOCK_ECHO_CLEAN") == "1":
                    out_text = f"audio={{int(seen_audio_clean)}};stop={{int(bool(flags & 0x02))}}"
                text = out_text.encode("utf-8")
                metrics = METRICS.pack(1.5, 0.4, 2.1, 0.2, 4.2, 0.0, 128.0, chunks_seen, 1, 1, 1, 4, total)
                write_frame(conn, 0x05, sid, struct.pack("<I", len(text)) + text + metrics)
        elif op == 0x07:  # FULL_AUDIO
            total, expected_crc = struct.unpack_from("<QI", payload, 0)
            full = payload[12:]
            assert len(full) // 4 == total
            assert (zlib.crc32(full) & 0xFFFFFFFF) == expected_crc
            out_text = {transcript:?}
            if os.environ.get("MOCK_ECHO_CLEAN") == "1":
                out_text = f"full={{int(bool(flags & 0x02))}}"
            text = out_text.encode("utf-8")
            metrics = METRICS.pack(2.0, 0.5, 3.0, 0.0, 5.5, 0.0, 128.0, 0, 0, 0, 0, 4, total)
            write_frame(conn, 0x05, sid, struct.pack("<I", len(text)) + text + metrics)
        elif op == 0x0A:  # UNLOAD
            write_frame(conn, 0x08, sid)
            break
srv.close()
"#
        );
        fs::write(path, script).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn transcribe_wav_streams_chunks_writes_0600_log_and_never_leaks_transcript() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("sample.wav");
        let engine_path = tmp.path().join("mock-engine.py");
        let model_dir = tmp.path().join("model");
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&model_dir).unwrap();

        // 1.25 s @ 16 kHz = 20,000 samples -> sends 2 Audio16k chunks + 4,000-sample StopTail.
        write_test_wav_16k(&wav_path, 20_000);
        write_mock_engine_script(&engine_path, "Secret walnut telescope phrase.", false);

        let cfg = TranscribeConfig {
            engine_cmd: engine_path,
            model_dir,
            data_dir: data_dir.clone(),
            sandbox: true,
            remove_trailing_period: true,
            clean_transcript: false,
            voice_cleanup: crate::settings::VoiceCleanup::Off,
            extra_env: vec![],
        };

        let result = transcribe_wav(&wav_path, &cfg).expect("transcribe_wav succeeds");
        assert_eq!(result.raw_text, "Secret walnut telescope phrase.");
        assert_eq!(result.formatted, "Secret walnut telescope phrase");
        assert_eq!(result.text, "Secret walnut telescope phrase");
        assert_eq!(result.metrics.total_samples_16k, 20_000);
        assert_eq!(result.metrics.pulse_updates, 2);
        assert!(result.load_ms >= 0.0);
        assert!(result.transcribe_ms >= 0.0);

        let log_path = data_dir.join("inference.log");
        let mode = fs::metadata(&log_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "inference.log must be owner-only 0600");

        let log_text = fs::read_to_string(&log_path).unwrap();
        let events: Vec<Value> = log_text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(
            events
                .iter()
                .any(|e| e["event"] == "model_load" && e["success"] == true),
            "expected successful model_load event in {events:?}"
        );
        assert!(
            events.iter().any(|e| {
                e["event"] == "transcription"
                    && e["success"] == true
                    && e["audio_seconds"].as_f64().is_some()
                    && e["stop_to_final_ms"].as_f64().is_some()
            }),
            "expected successful transcription event in {events:?}"
        );

        let lower = log_text.to_lowercase();
        for forbidden in ["secret", "walnut", "telescope", "phrase"] {
            assert!(
                !lower.contains(forbidden),
                "transcript word {forbidden:?} leaked into inference.log: {log_text}"
            );
        }
    }

    #[test]
    fn transcribe_wav_handles_need_full_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("fallback.wav");
        let engine_path = tmp.path().join("mock-need-full.py");
        let model_dir = tmp.path().join("model");
        let data_dir = tmp.path().join("data");
        fs::create_dir_all(&model_dir).unwrap();

        write_test_wav_16k(&wav_path, 12_000);
        write_mock_engine_script(&engine_path, "Recovered via full audio.", true);

        let cfg = TranscribeConfig {
            engine_cmd: engine_path,
            model_dir,
            data_dir,
            sandbox: false,
            remove_trailing_period: false,
            clean_transcript: false,
            voice_cleanup: crate::settings::VoiceCleanup::Off,
            extra_env: vec![],
        };

        let result = transcribe_wav(&wav_path, &cfg).expect("NeedFull fallback succeeds");
        assert_eq!(result.raw_text, "Recovered via full audio.");
        assert_eq!(result.formatted, "Recovered via full audio.");
        assert_eq!(result.metrics.streamed, 0);
    }

    #[test]
    fn transcribe_command_clears_env_and_applies_seatbelt() {
        let cfg = TranscribeConfig {
            engine_cmd: PathBuf::from("/runtime/nemo-engine"),
            model_dir: PathBuf::from("/models/48365bd"),
            data_dir: PathBuf::from("/tmp/data"),
            sandbox: true,
            remove_trailing_period: true,
            clean_transcript: true,
            voice_cleanup: crate::settings::VoiceCleanup::Off,
            extra_env: vec![("NEMO_COHERE_DECODER_Q8".into(), "1".into())],
        };
        let cmd = build_transcribe_command(&cfg, Path::new("/tmp/run/engine.sock"));
        assert_eq!(cmd.get_program(), "/usr/bin/sandbox-exec");
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args.first().map(String::as_str), Some("-p"));
        assert!(
            args.get(1).is_some_and(
                |p| p.contains("(deny network*)") && p.contains("(deny device-microphone)")
            ),
            "transcribe engine sandbox must deny both network and microphone: {args:?}"
        );
        let envs: Vec<(String, Option<String>)> = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|s| s.to_string_lossy().into_owned()),
                )
            })
            .collect();
        for (k, _) in &envs {
            assert!(
                matches!(
                    k.as_str(),
                    "PATH"
                        | "HOME"
                        | "UV_CACHE_DIR"
                        | "NEMO_PYTHON"
                        | "NEMO_COHERE_DECODER_Q8"
                        | "NEMO_VOCABULARY_PATH"
                        | "NEMO_VOCABULARY_BIAS"
                        | "NEMO_COHERE_HIDDEN_DRAFT_MS"
                ),
                "unexpected env var leaked: {k}"
            );
        }
    }

    #[test]
    fn transcribe_wav_passes_clean_mode_flag_on_stream_and_full_audio() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("clean.wav");
        let engine_stream = tmp.path().join("mock-clean-stream.py");
        let engine_full = tmp.path().join("mock-clean-full.py");
        let model_dir = tmp.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();

        write_test_wav_16k(&wav_path, 20_000);
        write_mock_engine_script(&engine_stream, "ignored", false);
        write_mock_engine_script(&engine_full, "ignored", true);

        let stream_res = transcribe_wav(
            &wav_path,
            &TranscribeConfig {
                engine_cmd: engine_stream,
                model_dir: model_dir.clone(),
                data_dir: tmp.path().join("data1"),
                sandbox: false,
                remove_trailing_period: false,
                clean_transcript: true,
                voice_cleanup: crate::settings::VoiceCleanup::Off,
                extra_env: vec![("MOCK_ECHO_CLEAN".into(), "1".into())],
            },
        )
        .unwrap();
        assert_eq!(stream_res.text, "audio=1;stop=1");

        let full_res = transcribe_wav(
            &wav_path,
            &TranscribeConfig {
                engine_cmd: engine_full,
                model_dir,
                data_dir: tmp.path().join("data2"),
                sandbox: false,
                remove_trailing_period: false,
                clean_transcript: true,
                voice_cleanup: crate::settings::VoiceCleanup::Off,
                extra_env: vec![("MOCK_ECHO_CLEAN".into(), "1".into())],
            },
        )
        .unwrap();
        assert_eq!(full_res.text, "full=1");
    }
}
