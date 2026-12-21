//! End-to-end mock-UDS integration tests for `nemo-daemon`.
//!
//! Exercises the real Rust binary protocol (`NTM2`), lock-free SPSC ring, 48->16 kHz
//! Accelerate vDSP FIR resampler, persistent `AudioWorker`, persistent `EngineWorker`,
//! fail-closed Seatbelt `sandbox-exec` confinement, direct-from-worker delivery,
//! background buffered JSON telemetry, cancellation/reaping (`Fast.tla`), and idle
//! auto-unload — using a lightweight stdlib Python mock UDS server (ZERO GPU/MLX!).

use anyhow::Result;
use nemo_audio::spsc::Producer;
use nemo_daemon::{
    audio_devices::Microphone,
    capture::{AudioEvent, AudioWorker, CaptureBackend, LiveStream, rt_push_interleaved},
    delivery::{DeliveryOutcome, DeliverySink, DryRunDeliverySink, LastDictation},
    engine_launcher::EngineLauncher,
    engine_worker::{EngineCmd, EngineEvent, EngineWorker, EngineWorkerConfig},
    sandbox,
    session::Output,
    state::{
        Activity, AudioCloseTransition, CancelTarget, DaemonState, RecordingPermit,
        SessionFinishTransition,
    },
    telemetry::Telemetry,
};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const MOCK_ENGINE_PY: &str = r#"#!/usr/bin/env python3
import argparse
import os
import signal
import socket
import struct
import sys
import time
import zlib

MAGIC = b"NTM2"
HEADER = struct.Struct("<4sBBHII")
METRICS = struct.Struct("<7fIIBBBBII")

OP_AUDIO_16K = 0x01
OP_STOP_TAIL = 0x02
OP_CANCEL = 0x03
OP_DRAFT_EVENT = 0x04
OP_FINAL_TEXT = 0x05
OP_NEED_FULL = 0x06
OP_FULL_AUDIO = 0x07
OP_ACK = 0x08
OP_ERROR = 0x09
OP_UNLOAD = 0x0A
OP_PING = 0x0B

FLAG_WANT_DRAFT = 1 << 0
FLAG_CLEAN_MODE = 1 << 1


def recv_exact(conn, n):
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            if got == 0:
                return None
            raise EOFError("truncated frame")
        got += r
    return bytes(buf)


def read_frame(conn):
    hdr = recv_exact(conn, HEADER.size)
    if hdr is None:
        return None
    magic, op, flags, _res, sid, plen = HEADER.unpack(hdr)
    assert magic == MAGIC, f"bad magic {magic!r}"
    payload = recv_exact(conn, plen)
    if payload is None:
        raise EOFError("truncated payload")
    return op, flags, sid, payload


def write_frame(conn, op, flags, sid, payload=b""):
    hdr = HEADER.pack(MAGIC, op, flags, 0, sid, len(payload))
    conn.sendall(hdr + payload)


def encode_final(text, total_samples, streamed=1):
    raw = text.encode("utf-8")
    metrics = METRICS.pack(
        1.2, 0.4, 3.1, 0.2, 4.9, 10.0, 128.0,
        3, 1, 1, streamed, 9, 13, max(1, len(text.split())), total_samples,
    )
    return struct.pack("<I", len(raw)) + raw + metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--socket", required=True)
    args = ap.parse_args()

    fault = os.environ.get("MOCK_FINAL_FAULT")
    if fault:
        trace = os.path.join(args.model_dir, "attempts")
        with open(trace, "a+") as log:
            log.seek(0)
            previous = log.readlines()
            print(os.getpid(), file=log)
        if len(previous) == 1:
            if fault == "cancel_restart":
                time.sleep(60)
                return
            if fault == "failed_restart":
                sys.exit(1)

    if os.environ.get("MOCK_HANG_READY") == "1":
        # Stay blocked before READY so parent cancel must killpg + reap.
        time.sleep(60)
        return

    net_status = "unprobed"
    if os.environ.get("MOCK_PROBE_NET") == "1":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            s.connect(("1.1.1.1", 443))
            net_status = "net_allowed"
        except PermissionError:
            net_status = "net_denied"
        except OSError as e:
            net_status = f"net_err_{e.errno}"
        finally:
            s.close()

    sock_path = args.socket
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o600)
    srv.listen(4)

    stop_flag = False
    def _on_sig(_s, _f):
        nonlocal stop_flag
        stop_flag = True
        try:
            srv.close()
        except OSError:
            pass
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    force_need_full = os.environ.get("MOCK_FORCE_NEED_FULL") == "1"
    final_delay = float(os.environ.get("MOCK_FINAL_DELAY_SECS", "0"))
    final_text = os.environ.get("MOCK_FINAL_TEXT", "Move the review to Thursday at three.")
    if os.environ.get("MOCK_PROBE_NET") == "1":
        final_text = net_status
    elif os.environ.get("MOCK_PROBE_ENV") == "1":
        import shutil
        leaked = "CARGO_MANIFEST_DIR" in os.environ
        path_val = os.environ.get("PATH", "")
        has_uv = shutil.which("uv") is not None
        final_text = f"leaked={int(leaked)};uv={int(has_uv)};path={path_val}"

    sessions = {}
    session_clean = {}
    need_full_sent = set()

    try:
        while not stop_flag:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                while not stop_flag:
                    frame = read_frame(conn)
                    if frame is None:
                        break
                    op, flags, sid, payload = frame
                    if op == OP_AUDIO_16K:
                        (offset,) = struct.unpack_from("<Q", payload, 0)
                        pcm_bytes = payload[8:]
                        buf = sessions.setdefault(sid, bytearray())
                        if offset * 4 == len(buf):
                            buf.extend(pcm_bytes)
                        session_clean[sid] = bool(flags & FLAG_CLEAN_MODE)
                        if flags & FLAG_WANT_DRAFT:
                            rev = len(buf) // 3200
                            draft = f"Draft rev {rev}"
                            write_frame(
                                conn,
                                OP_DRAFT_EVENT,
                                0,
                                sid,
                                struct.pack("<I", rev) + draft.encode("utf-8"),
                            )
                            if fault == "send_disconnect" and sid == 1:
                                # Drop the connection partway through the oversized tail.
                                # Reading the header prevents a race with draft polling.
                                hdr = recv_exact(conn, HEADER.size)
                                assert HEADER.unpack(hdr)[1] == OP_STOP_TAIL
                                conn.close()
                                time.sleep(60)
                                return
                    elif op == OP_STOP_TAIL:
                        if fault and sid == 1:
                            if fault == "model_error":
                                write_frame(conn, OP_ERROR, 0, sid, b"model rejected audio")
                                continue
                            # Drop only the connection. The worker must retire this still-live
                            # process before sending the full recording to its replacement.
                            conn.close()
                            time.sleep(60)
                            return
                        total, expected_crc = struct.unpack_from("<QI", payload, 0)
                        tail_bytes = payload[12:]
                        buf = sessions.get(sid, bytearray())
                        buf.extend(tail_bytes)
                        actual_crc = zlib.crc32(buf) & 0xFFFFFFFF
                        if (force_need_full and sid not in need_full_sent) or len(buf) != total * 4 or actual_crc != expected_crc:
                            need_full_sent.add(sid)
                            write_frame(conn, OP_NEED_FULL, 0, sid)
                        else:
                            if final_delay > 0:
                                time.sleep(final_delay)
                            audio_clean = session_clean.pop(sid, False)
                            sessions.pop(sid, None)
                            out = final_text
                            if os.environ.get("MOCK_ECHO_CLEAN") == "1":
                                out = f"model={os.path.basename(args.model_dir)};audio={int(audio_clean)};stop={int(bool(flags & FLAG_CLEAN_MODE))}"
                            write_frame(conn, OP_FINAL_TEXT, 0xF1, sid, encode_final(out, total, streamed=1))
                    elif op == OP_FULL_AUDIO:
                        if fault == "disconnect_twice" and sid == 1:
                            return
                        total, expected_crc = struct.unpack_from("<QI", payload, 0)
                        full_bytes = payload[12:]
                        actual_crc = zlib.crc32(full_bytes) & 0xFFFFFFFF
                        if len(full_bytes) != total * 4 or actual_crc != expected_crc:
                            write_frame(conn, OP_ERROR, 0, sid, b"CRC mismatch on FullAudio")
                        else:
                            if final_delay > 0:
                                time.sleep(final_delay)
                            session_clean.pop(sid, None)
                            sessions.pop(sid, None)
                            out = final_text
                            if os.environ.get("MOCK_ECHO_CLEAN") == "1":
                                out = f"model={os.path.basename(args.model_dir)};full={int(bool(flags & FLAG_CLEAN_MODE))}"
                            write_frame(conn, OP_FINAL_TEXT, 0, sid, encode_final(out, total, streamed=0))
                    elif op == OP_CANCEL:
                        sessions.pop(sid, None)
                        write_frame(conn, OP_ACK, 0, sid)
                    elif op == OP_PING:
                        write_frame(conn, OP_ACK, 0, sid)
                    elif op == OP_UNLOAD:
                        write_frame(conn, OP_ACK, 0, sid)
                        stop_flag = True
                        break
    finally:
        try:
            srv.close()
        except OSError:
            pass
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
"#;

/// A deadline for something that should happen promptly. Hosted runners are small, shared
/// virtual machines that can take tens of milliseconds to wake a thread, so they get four
/// times as long. A development Mac keeps the strict limit.
fn latency_limit(millis: u64) -> Duration {
    let hosted = std::env::var_os("GITHUB_ACTIONS").is_some();
    Duration::from_millis(if hosted { 4 * millis } else { millis })
}

fn create_mock_fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("mock-engine.py");
    fs::write(&script, MOCK_ENGINE_PY).unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let model_dir = dir.path().join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        br#"{"model_type":"cohere_asr_v2"}"#,
    )
    .unwrap();
    fs::write(model_dir.join("model.safetensors"), b"mock-weights").unwrap();
    fs::write(model_dir.join("tokenizer.json"), b"{}").unwrap();
    fs::write(model_dir.join("processor_config.json"), b"{}").unwrap();

    (dir, script, model_dir)
}

/// Synthetic lock-free capture backend pushing 48 kHz stereo audio through `rt_push_interleaved`
/// into `nemo_audio::spsc::Producer<f32>` just like CoreAudio `cpal`.
struct SyntheticCapture {
    sample_rate: u32,
    channels: usize,
    amplitude: f32,
    total_frames: usize,
    chunk_frames: usize,
    chunk_interval: Duration,
}

impl CaptureBackend for SyntheticCapture {
    fn open(
        &self,
        permit: RecordingPermit,
        _selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        canceled: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        _stream_error: Arc<AtomicBool>,
    ) -> std::result::Result<LiveStream, (anyhow::Error, RecordingPermit)> {
        let stop_feeder = Arc::new(AtomicBool::new(false));
        let stop_feeder_bg = Arc::clone(&stop_feeder);
        let sr = self.sample_rate;
        let ch = self.channels;
        let amp = self.amplitude;
        let total = self.total_frames;
        let chunk = self.chunk_frames;
        let interval = self.chunk_interval;

        let handle = thread::spawn(move || {
            let mut pushed = 0usize;
            let mut buf = vec![0.0f32; chunk * ch];
            while pushed < total && !stop_feeder_bg.load(Ordering::Acquire) {
                let n = (total - pushed).min(chunk);
                for i in 0..n {
                    let t = (pushed + i) as f32 / sr as f32;
                    let sample = amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
                    for c in 0..ch {
                        buf[i * ch + c] = sample;
                    }
                }
                if !canceled.load(Ordering::Acquire) {
                    rt_push_interleaved(&buf[..n * ch], ch, &active, &producer, &dropped);
                }
                pushed += n;
                if !interval.is_zero() {
                    thread::sleep(interval);
                }
            }
        });

        struct FeederGuard {
            stop: Arc<AtomicBool>,
            handle: Option<thread::JoinHandle<()>>,
        }
        impl Drop for FeederGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }

        Ok(LiveStream::new(
            permit,
            sr,
            Microphone {
                id: "CoreAudio:mock-mic".into(),
                name: "Mock Mic".into(),
            },
            Box::new(FeederGuard {
                stop: stop_feeder,
                handle: Some(handle),
            }),
        ))
    }
}

/// Delivery sink wrapper that also records WHICH thread performed clipboard & paste dispatch,
/// proving direct-from-worker execution (zero AppKit runloop bounce, zero ephemeral spawns).
struct ThreadRecordingSink {
    inner: DryRunDeliverySink,
    copy_threads: Mutex<Vec<Option<String>>>,
    paste_threads: Mutex<Vec<Option<String>>>,
}

impl ThreadRecordingSink {
    fn new(trusted: bool) -> Self {
        Self {
            inner: DryRunDeliverySink::new(trusted),
            copy_threads: Mutex::new(Vec::new()),
            paste_threads: Mutex::new(Vec::new()),
        }
    }
}

impl DeliverySink for ThreadRecordingSink {
    fn copy_to_clipboard(&self, text: &str) -> Result<()> {
        self.copy_threads
            .lock()
            .unwrap()
            .push(thread::current().name().map(str::to_owned));
        self.inner.copy_to_clipboard(text)
    }

    fn can_paste(&self) -> bool {
        self.inner.can_paste()
    }

    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool> {
        self.paste_threads
            .lock()
            .unwrap()
            .push(thread::current().name().map(str::to_owned));
        self.inner.post_paste(canceled)
    }
}

fn wait_until_dead(pid: u32) -> bool {
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    false
}

fn base_cfg(
    script: &Path,
    model_dir: &Path,
    sandbox: bool,
    extra_env: Vec<(String, String)>,
    idle_unload: Duration,
) -> EngineWorkerConfig {
    EngineWorkerConfig {
        engine_cmd: script.to_path_buf(),
        model_dir: model_dir.to_path_buf(),
        shared_socket_path: None,
        sandbox,
        extra_env,
        idle_unload,
        remove_trailing_period: true,
        paste_enabled: true,
        clean_transcript: true,
    }
}

#[test]
fn end_to_end_spsc_resample_uds_drafts_direct_worker_delivery_and_telemetry() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let log_path = _tmp.path().join("Nemo/daemon.log");
    let telemetry = Telemetry::start(Some(&log_path), false, Some("abc123456789".into())).unwrap();

    let sink = Arc::new(ThreadRecordingSink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();
    let (aev_tx, aev_rx) = mpsc::channel::<AudioEvent>();

    let mut engine = EngineWorker::spawn(
        base_cfg(&script, &model_dir, true, vec![], Duration::from_secs(60)),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    // 0.35 s @ 48 kHz stereo -> enough for multiple 50 ms AUDIO_16K deltas + drafts.
    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 2,
        amplitude: 0.4,
        total_frames: 48_000 * 35 / 100,
        chunk_frames: 960, // 20 ms
        chunk_interval: Duration::from_millis(12),
    });

    let mut audio = AudioWorker::spawn(
        capture,
        ehandle.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, true, Arc::clone(&h1.canceled));

    match aev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        AudioEvent::Started {
            session_id,
            sample_rate,
            ..
        } => {
            assert_eq!(session_id, 1);
            assert_eq!(sample_rate, 48_000);
        }
        other => panic!("expected AudioEvent::Started, got {other:?}"),
    }

    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Ready { session_id: 1, .. }
    ));

    // Let SPSC stream several 50 ms deltas + drafts before pressing Stop.
    thread::sleep(Duration::from_millis(260));
    // Wait for a draft instead of assuming one arrived: a busy machine can still be
    // starting the helper at this point.
    loop {
        match ev_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("expected live DraftEvent during streaming")
        {
            EngineEvent::Draft {
                session_id, text, ..
            } => {
                assert_eq!(session_id, 1);
                assert!(text.starts_with("Draft rev "));
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected engine event before Stop: {other:?}"),
        }
    }
    audio.stop(1, Instant::now());

    let mut delivered = None;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Draft {
                session_id, text, ..
            } => {
                assert_eq!(session_id, 1);
                assert!(text.starts_with("Draft rev "));
            }
            EngineEvent::Delivered {
                session_id,
                outcome,
                stop_to_dispatch_ms,
                metrics,
                ..
            } => {
                assert_eq!(session_id, 1);
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                assert!(stop_to_dispatch_ms >= 0.0);
                assert_eq!(metrics.streamed, 1);
                delivered = Some(outcome);
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected engine event: {other:?}"),
        }
    }

    assert!(
        delivered.is_some(),
        "did not receive EngineEvent::Delivered"
    );
    assert_eq!(
        ehandle.active_helpers(),
        1,
        "helpers must equal 1 while warm"
    );

    // Verify exact formatted final text was copied & pasted ONCE (drafts NEVER pasted!).
    assert_eq!(
        sink.inner.copied(),
        vec!["Move the review to Thursday at three"]
    );
    assert_eq!(
        sink.inner.pasted(),
        vec!["Move the review to Thursday at three"]
    );
    assert_eq!(
        last.get().as_deref(),
        Some("Move the review to Thursday at three")
    );

    // Verify ZERO AppKit runloop bounce & ZERO ephemeral thread spawn: delivery ran directly
    // on the persistent `nemo-engine-worker` thread!
    assert_eq!(
        *sink.copy_threads.lock().unwrap(),
        vec![Some("nemo-engine-worker".to_owned())]
    );
    assert_eq!(
        *sink.paste_threads.lock().unwrap(),
        vec![Some("nemo-engine-worker".to_owned())]
    );

    // Clean shutdown reaps helper -> helpers == 0, and joins the worker thread so
    // post-dispatch background telemetry has definitely been enqueued before flush.
    let pid = ehandle.engine_pid().unwrap();
    audio.shutdown();
    engine.shutdown();
    assert_eq!(ehandle.active_helpers(), 0);
    assert!(
        wait_until_dead(pid),
        "engine child was not reaped on shutdown"
    );

    // Verify background buffered telemetry flushed with 0600 perms and ZERO transcript leakage.
    telemetry.flush();
    let log_mode = fs::metadata(&log_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(log_mode, 0o600);
    let log_text = fs::read_to_string(&log_path).unwrap();
    assert!(
        !log_text.contains("Thursday"),
        "transcript leaked into telemetry!"
    );
    assert!(
        !log_text.contains("Draft rev"),
        "draft leaked into telemetry!"
    );
    assert_eq!(
        log_text
            .matches("\"event\":\"capture_first_input\"")
            .count(),
        1
    );
    assert!(log_text.contains("\"start_to_first_input_ms\""));
    assert!(log_text.contains("\"event\":\"delivery\""));
    assert!(log_text.contains("\"stop_to_dispatch_ms\""));
    assert!(log_text.contains("\"speech_profile\":\"cohere-transcribe-2\""));
    assert!(log_text.contains("\"clean_transcript\":true"));
    // Why Stop was not instant, and what room it was in: one number each.
    let delivery: serde_json::Value = log_text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .find(|row: &serde_json::Value| row["event"] == "delivery")
        .unwrap();
    assert_eq!(delivery["draft_reuse"], "sound_after_draft");
    assert_eq!(delivery["preview_trial"], "parallel_v1");
    assert_eq!(delivery["preview_at_stop"], "preempt");
    assert_eq!(delivery["verification_path"], "tree_alternative");
    assert_eq!(delivery["rewound_tokens_band"], "16+");
    assert_eq!(delivery["sound_over_limit_db"], 6.5);
    for field in ["voice_dbfs", "room_dbfs", "quiet_before_stop_ms"] {
        assert!(delivery[field].is_i64(), "{field}: {}", delivery[field]);
    }

    telemetry.shutdown();
}

#[test]
fn need_full_crc_recovery_end_to_end() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![
                ("MOCK_FORCE_NEED_FULL".into(), "1".into()),
                ("MOCK_FINAL_TEXT".into(), "Recovered full audio.".into()),
            ],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();

    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 1,
        amplitude: 0.3,
        total_frames: 48_000 / 4,
        chunk_frames: 960,
        chunk_interval: Duration::from_millis(5),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        engine.handle(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, false, h1.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { .. }
    ));
    thread::sleep(Duration::from_millis(120));
    audio.stop(1, Instant::now());

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered {
                outcome, metrics, ..
            } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                assert_eq!(metrics.streamed, 0, "FullAudio fallback expected");
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(sink.pasted(), vec!["Recovered full audio"]);
    audio.shutdown();
    engine.shutdown();
}

#[test]
fn queued_stop_while_opening_cannot_accept_a_late_buffer_or_emit_ready() {
    // Hold open() until the controller freezes the gate, then attempt a real
    // write through the exact RT helper used in production. Session 2 verifies
    // the gate reopens and even digital silence counts as an accepted buffer.
    struct PausedOpen {
        opening: mpsc::Sender<()>,
        proceed: Mutex<mpsc::Receiver<()>>,
    }
    impl CaptureBackend for PausedOpen {
        fn open(
            &self,
            permit: RecordingPermit,
            _selected: Option<&Microphone>,
            producer: Producer<f32>,
            active: Arc<AtomicBool>,
            _canceled: Arc<AtomicBool>,
            dropped: Arc<AtomicU64>,
            _stream_error: Arc<AtomicBool>,
        ) -> std::result::Result<LiveStream, (anyhow::Error, RecordingPermit)> {
            self.opening.send(()).unwrap();
            self.proceed
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            rt_push_interleaved(&[0.0_f32; 512], 1, &active, &producer, &dropped);
            Ok(LiveStream::new(
                permit,
                48_000,
                Microphone {
                    id: "mock".into(),
                    name: "mock".into(),
                },
                Box::new(producer),
            ))
        }
    }

    let (_tmp, script, model_dir) = create_mock_fixture();
    let mut engine = EngineWorker::spawn(
        base_cfg(&script, &model_dir, false, vec![], Duration::from_secs(60)),
        Arc::new(DryRunDeliverySink::new(true)),
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(|_| {}),
    )
    .unwrap();
    let (opened_tx, opened_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (event_tx, event_rx) = mpsc::channel();
    let mut audio = AudioWorker::spawn(
        Arc::new(PausedOpen {
            opening: opened_tx,
            proceed: Mutex::new(go_rx),
        }),
        engine.handle(),
        Telemetry::noop(),
        Arc::new(move |event| event_tx.send(event).unwrap()),
    )
    .unwrap();
    let mut state = DaemonState::new();
    let next = || event_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    for id in [1, 2] {
        let (handle, permit) = state.begin_start().unwrap();
        audio.start(permit, None, false, handle.canceled);
        opened_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let started = Instant::now();
        if id == 1 {
            assert!(state.queue_stop_during_start());
            audio.freeze();
            assert!(!audio.is_gate_open());
        }
        go_tx.send(()).unwrap();
        assert!(matches!(next(), AudioEvent::Started { session_id, .. } if session_id == id));
        assert_eq!(
            state.on_recording_started_with_queued_stop(id, started),
            Some(id == 1)
        );
        if id == 2 {
            assert!(
                matches!(next(), AudioEvent::Ready {session_id: 2, accepted_at} if accepted_at >= started)
            );
        }
        let stopped = if id == 1 { started } else { Instant::now() };
        assert!(state.begin_stop(stopped).is_some());
        audio.stop(id, stopped);
        let AudioEvent::FinishedSilence {
            receipt,
            audio_seconds,
            ..
        } = next()
        else {
            panic!("expected only terminal silence after Stop");
        };
        assert_eq!(audio_seconds, if id == 1 { 0.0 } else { 512.0 / 48_000.0 });
        assert_eq!(
            state.on_audio_terminated(receipt),
            AudioCloseTransition::BecameIdle { canceled: false }
        );
    }
    audio.shutdown();
    engine.shutdown();
}

#[test]
fn audio_stop_keeps_live_drafts_and_the_next_recording_delivers_only_text() {
    let (tmp, script, model_dir) = create_mock_fixture();
    let log = tmp.path().join("events");
    let telemetry = Telemetry::start(Some(&log), false, None).unwrap();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    last.set("Earlier note");
    let (tx, events) = mpsc::channel();
    let (audio_tx, audio_events) = mpsc::channel();
    let timeout = Duration::from_secs(5);
    let mut engine = EngineWorker::spawn(
        base_cfg(&script, &model_dir, true, vec![], Duration::from_secs(60)),
        sink.clone(),
        last.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = tx.send(ev);
        }),
    )
    .unwrap();
    let frames = 12_123;
    let mut audio = AudioWorker::spawn(
        Arc::new(SyntheticCapture {
            sample_rate: 48_000,
            channels: 1,
            amplitude: 0.4,
            total_frames: frames,
            chunk_frames: frames,
            chunk_interval: Duration::ZERO,
        }),
        engine.handle(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = audio_tx.send(ev);
        }),
    )
    .unwrap();
    let mut state = DaemonState::new();
    for output in [Output::Audio, Output::Text] {
        let (handle, permit) = state.begin_start().unwrap();
        let id = handle.session_id;
        let context = Arc::clone(permit.context());
        audio.start(permit, None, true, handle.canceled);
        assert!(matches!(
            audio_events.recv_timeout(timeout).unwrap(),
            AudioEvent::Started { .. }
        ));
        assert!(matches!(
            audio_events.recv_timeout(timeout).unwrap(),
            AudioEvent::Ready { .. }
        ));
        assert!(state.on_recording_started(id, Instant::now()));
        loop {
            match events.recv_timeout(timeout).unwrap() {
                EngineEvent::Loaded { .. } => continue,
                EngineEvent::Draft {
                    session_id, text, ..
                } => {
                    assert_eq!(session_id, id);
                    assert!(state.on_draft(id, text));
                    break;
                }
                other => panic!("expected draft before stop, got {other:?}"),
            }
        }
        let at = Instant::now();
        audio.freeze();
        context.stop(at, output);
        state.begin_stop(at).unwrap();
        audio.stop(id, at);
        let AudioEvent::StreamClosed { receipt } = audio_events.recv_timeout(timeout).unwrap()
        else {
            panic!("microphone did not close");
        };
        state.on_stream_closed(receipt, Instant::now());
        assert!(matches!(events.recv_timeout(timeout).unwrap(),
            EngineEvent::Delivered { session_id, outcome: DeliveryOutcome::Pasted, .. } if session_id == id));
        state.on_session_finished(id);
        assert_eq!(state.activity(), Activity::Idle);
        if output == Output::Audio {
            assert_eq!(sink.pasted(), ["[audio.m4a]"]);
            assert_eq!(last.get().as_deref(), Some("Earlier note"));
        }
    }
    audio.shutdown();
    engine.shutdown();
    telemetry.shutdown();
    assert_eq!(*sink.clips.lock().unwrap(), [(48_000, frames)]);
    assert_eq!(
        sink.pasted(),
        ["[audio.m4a]", "Move the review to Thursday at three"]
    );
    assert_eq!(sink.copied(), sink.pasted());
    let log = fs::read_to_string(log).unwrap();
    assert_eq!(log.matches(r#""audio_clip""#).count(), 1);
    assert!(!log.contains("Draft rev") && !log.contains(".m4a"));
}

#[test]
fn silence_recording_never_touches_clipboard_or_last_dictation() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    last.set("Earlier note");
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(&script, &model_dir, false, vec![], Duration::from_secs(60)),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        Telemetry::noop(),
        Arc::new(|_| {}),
    )
    .unwrap();

    // Amplitude 1e-5 is strictly below SILENCE_FLOOR (1e-3).
    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 1,
        amplitude: 1e-5,
        total_frames: 48_000 / 4,
        chunk_frames: 960,
        chunk_interval: Duration::from_millis(5),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        engine.handle(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, false, h1.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { .. }
    ));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Ready { session_id: 1, .. }
    ));
    thread::sleep(Duration::from_millis(80));
    audio.stop(1, Instant::now());

    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::FinishedSilence { ref receipt, .. } if receipt.session_id() == 1
    ));
    assert!(sink.copied().is_empty());
    assert!(sink.pasted().is_empty());
    assert_eq!(last.get().as_deref(), Some("Earlier note"));

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn empty_final_text_never_touches_clipboard_or_paste() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_FINAL_TEXT".into(), "   ".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();

    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 1,
        amplitude: 0.3,
        total_frames: 48_000 / 5,
        chunk_frames: 960,
        chunk_interval: Duration::from_millis(5),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        engine.handle(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, false, h1.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { .. }
    ));
    thread::sleep(Duration::from_millis(100));
    audio.stop(1, Instant::now());

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered { outcome, .. } => {
                assert_eq!(outcome, DeliveryOutcome::Empty);
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert!(sink.copied().is_empty());
    assert!(sink.pasted().is_empty());
    assert!(!last.is_available());

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn cancel_during_recording_retains_warm_engine_and_only_delivers_next_session() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_FINAL_TEXT".into(), "Second recording wins.".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    // Pre-warm engine so we can assert the exact same PID survives recording cancel.
    ehandle.send(EngineCmd::Prepare {
        session_id: None,
        canceled: Arc::new(AtomicBool::new(false)),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let warm_pid = ehandle.engine_pid().unwrap();

    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 1,
        amplitude: 0.4,
        total_frames: 48_000,
        chunk_frames: 960,
        chunk_interval: Duration::from_millis(10),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        ehandle.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    // Session 1: start, stream briefly, then cancel.
    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    let c1 = Arc::clone(&h1.canceled);
    audio.start(permit1, None, true, Arc::clone(&c1));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { session_id: 1, .. }
    ));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Ready { session_id: 1, .. }
    ));
    assert!(state.on_recording_started(1, Instant::now()));
    thread::sleep(Duration::from_millis(120));
    assert_eq!(state.request_cancel(), CancelTarget::Recording(1));
    ehandle.wake_cancel();
    audio.cancel(1);

    match aev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        AudioEvent::Canceled { receipt } => {
            assert_eq!(receipt.session_id(), 1);
            assert_eq!(
                state.on_audio_canceled(receipt),
                AudioCloseTransition::StillBusy
            );
        }
        other => panic!("expected AudioEvent::Canceled, got {other:?}"),
    }
    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::SessionCanceled {
                session_id: 1,
                engine_reaped,
            } => {
                assert!(
                    !engine_reaped,
                    "warm engine should stay loaded on recording cancel"
                );
                assert_eq!(
                    state.on_session_finished(1),
                    SessionFinishTransition::BecameIdle
                );
                break;
            }
            EngineEvent::Draft { .. } => {}
            other => panic!("unexpected event during cancel: {other:?}"),
        }
    }
    assert_eq!(ehandle.active_helpers(), 1);
    assert_eq!(ehandle.engine_pid(), Some(warm_pid));
    assert!(sink.copied().is_empty());
    assert!(sink.pasted().is_empty());

    // Session 2: complete normally on the same warm engine.
    let (h2, permit2) = state.begin_start().unwrap();
    audio.start(permit2, None, false, h2.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { session_id: 2, .. }
    ));
    thread::sleep(Duration::from_millis(120));
    audio.stop(2, Instant::now());

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered {
                session_id: 2,
                outcome,
                ..
            } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                break;
            }
            EngineEvent::Draft { .. } => {}
            other => panic!("unexpected event in session 2: {other:?}"),
        }
    }
    assert_eq!(ehandle.engine_pid(), Some(warm_pid));
    assert_eq!(sink.pasted(), vec!["Second recording wins"]);

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn cancel_during_slow_stop_tail_reaps_helper_immediately_and_vetoes_paste() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_FINAL_DELAY_SECS".into(), "15".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let capture = Arc::new(SyntheticCapture {
        sample_rate: 48_000,
        channels: 1,
        amplitude: 0.4,
        total_frames: 48_000 / 5,
        chunk_frames: 960,
        chunk_interval: Duration::from_millis(5),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        ehandle.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    let canceled = Arc::clone(&h1.canceled);
    audio.start(permit1, None, false, Arc::clone(&canceled));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { .. }
    ));
    thread::sleep(Duration::from_millis(120));
    audio.stop(1, Instant::now());

    // Wait for engine to be loaded and blocked inside slow STOP_TAIL.
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let pid = ehandle.engine_pid().unwrap();
    assert_eq!(ehandle.active_helpers(), 1);
    thread::sleep(Duration::from_millis(80));

    // Trigger Escape cancel during Transcribing -> must wake instantly & reap!
    let cancel_started = Instant::now();
    canceled.store(true, Ordering::Release);
    ehandle.wake_cancel();
    ehandle.send(EngineCmd::CancelSession { session_id: 1 });

    match ev_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
        EngineEvent::SessionCanceled {
            session_id: 1,
            engine_reaped,
        } => {
            assert!(engine_reaped, "in-flight StopTail cancel must reap engine");
        }
        other => panic!("expected SessionCanceled, got {other:?}"),
    }
    let cancel_ms = cancel_started.elapsed().as_millis();
    assert!(
        cancel_ms < 1000,
        "cancel waited too long ({cancel_ms} ms); self-pipe wakeup failed"
    );
    assert_eq!(
        ehandle.active_helpers(),
        0,
        "Fast.tla NoPrematureIdle violated"
    );
    assert!(wait_until_dead(pid), "reaped helper PID still alive");
    assert!(
        sink.copied().is_empty(),
        "NoCanceledPaste violated (copied)"
    );
    assert!(
        sink.pasted().is_empty(),
        "NoCanceledPaste violated (pasted)"
    );

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn cancel_during_cold_load_kills_and_reaps_child_immediately() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_HANG_READY".into(), "1".into())],
            Duration::from_secs(60),
        ),
        sink,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let canceled = Arc::new(AtomicBool::new(false));
    ehandle.send(EngineCmd::Prepare {
        session_id: Some(7),
        canceled: Arc::clone(&canceled),
    });

    // Wait until child has spawned and holds the single helper slot.
    let wait_deadline = Instant::now() + Duration::from_secs(3);
    let pid = loop {
        if let Some(p) = ehandle.engine_pid() {
            break p;
        }
        assert!(Instant::now() < wait_deadline, "child never spawned");
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(ehandle.active_helpers(), 1);

    let cancel_started = Instant::now();
    canceled.store(true, Ordering::Release);
    ehandle.wake_cancel();

    match ev_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
        EngineEvent::SessionCanceled {
            session_id: 7,
            engine_reaped,
        } => {
            assert!(engine_reaped);
        }
        other => panic!("expected SessionCanceled on cold load cancel, got {other:?}"),
    }
    assert!(cancel_started.elapsed() < Duration::from_secs(1));
    assert_eq!(ehandle.active_helpers(), 0);
    assert!(wait_until_dead(pid), "cold-load child PID was not reaped");

    engine.shutdown();
}

fn test_launcher() -> EngineLauncher {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nemo-daemon"));
    command
        .args(["engine-launcher", "--parent-pid"])
        .arg(std::process::id().to_string())
        .env_clear();
    EngineLauncher::start(&mut command).unwrap()
}

fn exercise_final_fault(fault: &str, through_launcher: bool) {
    let (tmp, script, model_dir) = create_mock_fixture();
    let log_path = tmp.path().join("daemon.log");
    let telemetry = Telemetry::start(Some(&log_path), false, None).unwrap();
    let attempts = model_dir.join("attempts");
    let pids = || {
        fs::read_to_string(&attempts)
            .unwrap()
            .lines()
            .map(|pid| pid.parse::<u32>().unwrap())
            .collect::<Vec<_>>()
    };
    let cfg = base_cfg(
        &script,
        &model_dir,
        false,
        vec![
            ("MOCK_FINAL_FAULT".into(), fault.into()),
            ("MOCK_ECHO_CLEAN".into(), "1".into()),
        ],
        Duration::from_secs(60),
    );
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (tx, events) = mpsc::channel();
    let mut worker = EngineWorker::spawn_with_launcher(
        cfg,
        through_launcher.then(test_launcher),
        sink.clone(),
        LastDictation::default(),
        telemetry.clone(),
        Arc::new(move |event| {
            let _ = tx.send(event);
        }),
    )
    .unwrap();
    let engine = worker.handle();
    let next = || loop {
        let event = events.recv_timeout(Duration::from_secs(5)).unwrap();
        if !matches!(event, EngineEvent::Loaded { .. }) {
            break event;
        }
    };
    let mut expected = vec![];
    for session_id in [1, 2] {
        let canceled = Arc::new(AtomicBool::new(false));
        // Wait for the draft so the prefix cannot be coalesced into the StopTail.
        let samples = if fault == "send_disconnect" && session_id == 1 {
            1_600_000
        } else {
            1600
        };
        let mut pcm = vec![0.25f32; samples];
        pcm[800..].fill(-0.125);
        engine.send(EngineCmd::AudioChunk {
            session_id,
            sample_offset: 0,
            samples: pcm[..800].to_vec(),
            want_draft: true,
            canceled: canceled.clone(),
        });
        assert!(matches!(next(), EngineEvent::Draft { session_id: id, .. } if id == session_id));
        let mut crc = nemo_protocol::Crc32::new();
        crc.update_f32(&pcm);
        engine.send(EngineCmd::StopTail {
            session_id,
            total_samples: pcm.len() as u64,
            crc32: crc.finalize(),
            tail: pcm[800..].to_vec(),
            full_16k: pcm,
            canceled: canceled.clone(),
            stopped_at: Instant::now(),
            audio_finalize_ms: 0.1,
            audio_seconds: samples as f64 / 16_000.,
            dropped_frames: 0,
        });
        if session_id == 1 && fault == "cancel_restart" {
            let deadline = Instant::now() + Duration::from_secs(5);
            while pids().len() < 2 {
                assert!(Instant::now() < deadline, "replacement never started");
                thread::sleep(Duration::from_millis(5));
            }
            canceled.store(true, Ordering::Release);
            engine.wake_cancel();
        }
        let outcome = next();
        match (session_id, fault, &outcome) {
            (
                1,
                "disconnect" | "send_disconnect",
                EngineEvent::Delivered {
                    session_id: 1,
                    metrics,
                    ..
                },
            ) => {
                assert_eq!(metrics.streamed, 0);
                assert_eq!(metrics.total_samples_16k as usize, samples);
                expected.push("model=model;full=1");
            }
            (1, "cancel_restart", EngineEvent::SessionCanceled { session_id: 1, .. }) => {}
            (
                1,
                "model_error" | "failed_restart" | "disconnect_twice",
                EngineEvent::SessionFailed {
                    session_id: 1,
                    delivery: false,
                    ..
                },
            ) => {}
            (2, _, EngineEvent::Delivered { session_id: 2, .. }) => {
                expected.push("model=model;audio=1;stop=1")
            }
            _ => panic!("{fault}: unexpected outcome {outcome:?}"),
        }
        if session_id == 1 {
            let attempts = pids();
            assert_eq!(
                attempts.len(),
                if fault == "model_error" { 1 } else { 2 },
                "{fault}"
            );
            assert!(wait_until_dead(attempts[0]));
        }
        assert_eq!(sink.pasted(), expected, "{fault}");
        assert_eq!(sink.copied(), expected, "{fault}");
    }
    worker.shutdown();
    assert_eq!(engine.active_helpers(), 0);
    assert!(pids().into_iter().all(wait_until_dead));
    telemetry.shutdown();
    let log = fs::read_to_string(log_path).unwrap();
    assert!(!log.contains("model=model") && !log.contains("model rejected audio"));
    let failures: Vec<serde_json::Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .filter(|row: &serde_json::Value| row["event"] == "finalization_failure")
        .collect();
    assert_eq!(failures.len(), 1);
    let failure = &failures[0];
    assert_eq!(failure["retry_count"], u8::from(fault != "model_error"));
    if fault == "disconnect" || fault == "send_disconnect" {
        assert_eq!(failure["recovery_outcome"], "recovered");
        assert_eq!(failure["initial_failure"], "disconnect");
    }
}

#[test]
fn final_disconnect_replays_full_audio_once_direct_and_through_launcher() {
    for launcher in [false, true] {
        exercise_final_fault("disconnect", launcher);
    }
    exercise_final_fault("send_disconnect", false);
}

#[test]
fn final_disconnect_has_one_retry_and_model_errors_have_none() {
    for fault in ["disconnect_twice", "failed_restart", "model_error"] {
        exercise_final_fault(fault, false);
    }
}

#[test]
fn final_disconnect_cancel_during_restart_never_delivers() {
    exercise_final_fault("cancel_restart", true);
}

fn assert_a_failed_start_is_explained(through_launcher: bool) {
    let (tmp, script, model_dir) = create_mock_fixture();
    // How a Python engine fails before it is ready.
    fs::write(
        &script,
        "#!/bin/sh\necho Traceback >&2\necho 'ValueError: the weights are damaged' >&2\nexit 1\n",
    )
    .unwrap();
    // The app starts its engine through this helper, the command line without it.
    let launcher = through_launcher.then(test_launcher);
    let log_path = tmp.path().join("daemon.log");
    let telemetry = Telemetry::start(Some(&log_path), false, None).unwrap();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();
    let mut engine = EngineWorker::spawn_with_launcher(
        base_cfg(
            &script,
            &model_dir,
            false,
            Vec::new(),
            Duration::from_secs(60),
        ),
        launcher,
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let pcm = vec![0.2f32; 3200];
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    engine.handle().send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: crc.finalize(),
        tail: pcm.clone(),
        full_16k: pcm,
        canceled: Arc::new(AtomicBool::new(false)),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.2,
        audio_seconds: 0.2,
        dropped_frames: 0,
    });
    let event = ev_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        matches!(
            event,
            EngineEvent::SessionFailed {
                startup: true,
                delivery: false,
                session_id: 1,
                ..
            }
        ),
        "{event:?}"
    );
    assert!(sink.pasted().is_empty());

    engine.handle().send(EngineCmd::Prepare {
        session_id: None,
        canceled: Arc::new(AtomicBool::new(false)),
    });
    let event = ev_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(
        matches!(event, EngineEvent::PrepareFailed { .. }),
        "{event:?}"
    );
    engine.shutdown();

    // Setup & Repair sends people to this file for the reason.
    telemetry.flush();
    let log = fs::read_to_string(&log_path).unwrap();
    let reasons: Vec<_> = log
        .lines()
        .filter(|line| line.contains("\"model_load\""))
        .collect();
    assert_eq!(reasons.len(), 2, "{log}");
    for line in reasons {
        assert!(
            line.contains("ValueError: the weights are damaged"),
            "{line}"
        );
    }
}

#[test]
fn a_failed_engine_start_is_reported_and_logged_with_its_reason() {
    assert_a_failed_start_is_explained(false);
}

#[test]
fn the_engine_launcher_reports_why_the_engine_failed_to_start() {
    assert_a_failed_start_is_explained(true);
}

#[test]
fn idle_auto_unload_reaps_and_subsequent_dictation_respawns_cleanly() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_FINAL_TEXT".into(), "Back after idle unload.".into())],
            Duration::from_millis(250),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    ehandle.send(EngineCmd::Prepare {
        session_id: None,
        canceled: Arc::new(AtomicBool::new(false)),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let pid1 = ehandle.engine_pid().unwrap();
    assert_eq!(ehandle.active_helpers(), 1);

    // Wait for automatic idle unload timer to fire.
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(3)).unwrap(),
        EngineEvent::Unloaded { reason: "idle" }
    ));
    assert_eq!(ehandle.active_helpers(), 0);
    assert!(wait_until_dead(pid1), "idle-unloaded child not reaped");

    // Next session respawns a brand new single helper and succeeds cleanly.
    let pcm = vec![0.2f32; 3200];
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    ehandle.send(EngineCmd::StopTail {
        session_id: 2,
        total_samples: pcm.len() as u64,
        crc32: crc.finalize(),
        tail: pcm.clone(),
        full_16k: pcm,
        canceled: Arc::new(AtomicBool::new(false)),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.2,
        audio_seconds: 0.2,
        dropped_frames: 0,
    });

    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let pid2 = ehandle.engine_pid().unwrap();
    assert_ne!(pid1, pid2);
    assert_eq!(ehandle.active_helpers(), 1);

    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Delivered {
            session_id: 2,
            outcome: DeliveryOutcome::Pasted,
            ..
        }
    ));
    assert_eq!(sink.pasted(), vec!["Back after idle unload"]);

    engine.shutdown();
    assert_eq!(ehandle.active_helpers(), 0);
}

#[test]
fn seatbelt_sandbox_denies_external_network_while_allowing_uds() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            true, // Real fail-closed Seatbelt `sandbox-exec -p ENGINE_LOCAL_ONLY_PROFILE`!
            vec![("MOCK_PROBE_NET".into(), "1".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let pcm = vec![0.25f32; 1600];
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    ehandle.send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: crc.finalize(),
        tail: pcm.clone(),
        full_16k: pcm,
        canceled: Arc::new(AtomicBool::new(false)),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.1,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered { outcome, .. } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(
        sink.pasted(),
        vec!["net_denied"],
        "Seatbelt sandbox must deny external TCP with EPERM while allowing UDS"
    );

    engine.shutdown();
}

#[test]
fn shutdown_during_cold_preload_interrupts_and_reaps_immediately() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_HANG_READY".into(), "1".into())],
            Duration::from_secs(60),
        ),
        sink,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(|_| {}),
    )
    .unwrap();
    let ehandle = engine.handle();

    // Uncancellable background preload (session_id: None) interrupted by daemon shutdown.
    ehandle.send(EngineCmd::Prepare {
        session_id: None,
        canceled: Arc::new(AtomicBool::new(false)),
    });

    let wait_deadline = Instant::now() + Duration::from_secs(3);
    let pid = loop {
        if let Some(p) = ehandle.engine_pid() {
            break p;
        }
        assert!(Instant::now() < wait_deadline, "child never spawned");
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(ehandle.active_helpers(), 1);

    let t0 = Instant::now();
    engine.shutdown();
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "shutdown hung waiting for cold preload READY"
    );
    assert_eq!(ehandle.active_helpers(), 0);
    assert!(
        wait_until_dead(pid),
        "cold-preload child not reaped on shutdown"
    );
}

#[test]
fn spawned_engine_child_never_inherits_parent_env_and_gets_fixed_path() {
    // Sanity check: Cargo always sets CARGO_MANIFEST_DIR in this parent test process.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());

    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            true,
            vec![("MOCK_PROBE_ENV".into(), "1".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let pcm = vec![0.25f32; 1600];
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    ehandle.send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: crc.finalize(),
        tail: pcm.clone(),
        full_16k: pcm,
        canceled: Arc::new(AtomicBool::new(false)),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.1,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered { outcome, .. } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    let expected_path =
        nemo_daemon::engine_worker::helper_path_for_home(std::env::var_os("HOME").as_deref())
            .to_string_lossy()
            .into_owned();
    let expected = format!("leaked=0;uv=1;path={expected_path}");
    assert_eq!(sink.pasted(), vec![expected]);

    engine.shutdown();
}

#[test]
fn cli_identity_outputs_canonical_nemo_bundle_json() {
    let bin = env!("CARGO_BIN_EXE_nemo-daemon");
    let out = Command::new(bin)
        .arg("--identity")
        .output()
        .expect("run nemo-daemon --identity");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["bundle_id"], "computer.nemo.dictate");
    assert_eq!(json["app"], "Nemo");
    assert!(json["sha256"].as_str().unwrap().len() == 64);
}

#[test]
fn clean_mode_toggles_without_restart_and_model_switch_reaps_warm_helper() {
    let (_tmp, script, model_dir_a) = create_mock_fixture();
    let model_dir_b = _tmp.path().join("cohere-transcribe-2");
    fs::create_dir_all(&model_dir_b).unwrap();
    fs::write(
        model_dir_b.join("config.json"),
        br#"{"model_type":"cohere_asr_v2"}"#,
    )
    .unwrap();

    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel();

    let mut cfg = base_cfg(
        &script,
        &model_dir_a,
        false,
        vec![("MOCK_ECHO_CLEAN".into(), "1".into())],
        Duration::from_secs(60),
    );
    cfg.clean_transcript = true;

    let mut engine = EngineWorker::spawn(
        cfg,
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    // Warm helper on model A first so AudioChunk + StopTail run on warm socket.
    ehandle.send(EngineCmd::Prepare {
        session_id: None,
        canceled: Arc::new(AtomicBool::new(false)),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let pid_a = ehandle.engine_pid().unwrap();

    // Session 1: clean_transcript = true -> FLAG_CLEAN_MODE set on Audio16k & StopTail.
    let pcm = vec![0.25f32; 1600];
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    let digest = crc.finalize();
    let canceled = Arc::new(AtomicBool::new(false));
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 0,
        samples: pcm[..800].to_vec(),
        want_draft: false,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm[800..].to_vec(),
        full_16k: pcm.clone(),
        canceled: Arc::clone(&canceled),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.1,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Delivered { session_id: 1, .. }
    ));
    assert_eq!(ehandle.engine_pid(), Some(pid_a));

    // Toggle Clean Mode off live -> ZERO engine restart (exact same PID!).
    ehandle.send(EngineCmd::SetCleanTranscript(false));
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 2,
        sample_offset: 0,
        samples: pcm[..800].to_vec(),
        want_draft: false,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::StopTail {
        session_id: 2,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm[800..].to_vec(),
        full_16k: pcm.clone(),
        canceled: Arc::clone(&canceled),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.1,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Delivered { session_id: 2, .. }
    ));
    assert_eq!(
        ehandle.engine_pid(),
        Some(pid_a),
        "toggling Clean Mode must NOT restart the warm engine"
    );

    // Switch model directory -> warm helper MUST be unloaded/reaped (`Fast.tla`: helpers <= 1).
    ehandle.send(EngineCmd::SetCleanTranscript(true));
    ehandle.send(EngineCmd::SetModelDir(model_dir_b));
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Unloaded {
            reason: "model_change"
        }
    ));
    assert_eq!(ehandle.active_helpers(), 0);
    assert!(wait_until_dead(pid_a), "old helper PID must be reaped");

    // Session 3 spawns fresh helper against model B and passes FLAG_CLEAN_MODE on FullAudio.
    ehandle.send(EngineCmd::StopTail {
        session_id: 3,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm.clone(),
        full_16k: pcm,
        canceled,
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.1,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let pid_b = ehandle.engine_pid().unwrap();
    assert_ne!(pid_a, pid_b);
    assert_eq!(ehandle.active_helpers(), 1);
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Delivered { session_id: 3, .. }
    ));

    assert_eq!(
        sink.pasted(),
        vec![
            "model=model;audio=1;stop=1",
            "model=model;audio=0;stop=0",
            "model=cohere-transcribe-2;full=1",
        ]
    );
    engine.shutdown();
    assert_eq!(ehandle.active_helpers(), 0);
}

/// Capture backend whose stream `Drop` blocks until `release_close` is signaled,
/// simulating slow CoreAudio teardown while verifying linear receipt & gate guarantees.
struct SlowCloseCapture {
    stream_open: Arc<AtomicBool>,
    release_close: Arc<AtomicBool>,
    post_stop_attempts: Arc<AtomicU64>,
}

impl CaptureBackend for SlowCloseCapture {
    fn open(
        &self,
        permit: RecordingPermit,
        _selected: Option<&Microphone>,
        producer: Producer<f32>,
        active: Arc<AtomicBool>,
        canceled: Arc<AtomicBool>,
        dropped: Arc<AtomicU64>,
        _stream_error: Arc<AtomicBool>,
    ) -> std::result::Result<LiveStream, (anyhow::Error, RecordingPermit)> {
        self.stream_open.store(true, Ordering::Release);
        let stream_open = Arc::clone(&self.stream_open);
        let release_close = Arc::clone(&self.release_close);
        let post_stop_attempts = Arc::clone(&self.post_stop_attempts);
        let stop_feeder = Arc::new(AtomicBool::new(false));
        let stop_feeder_bg = Arc::clone(&stop_feeder);

        let feeder = thread::spawn(move || {
            let mut idx = 0usize;
            let mut buf = vec![0.0f32; 960];
            while !stop_feeder_bg.load(Ordering::Acquire) {
                for s in &mut buf {
                    let t = idx as f32 / 48_000.0;
                    *s = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
                    idx += 1;
                }
                if !active.load(Ordering::Acquire) {
                    post_stop_attempts.fetch_add(1, Ordering::Relaxed);
                }
                if !canceled.load(Ordering::Acquire) {
                    rt_push_interleaved(&buf, 1, &active, &producer, &dropped);
                }
                thread::sleep(Duration::from_millis(5));
            }
        });

        struct SlowGuard {
            stream_open: Arc<AtomicBool>,
            release_close: Arc<AtomicBool>,
            stop_feeder: Arc<AtomicBool>,
            feeder: Option<thread::JoinHandle<()>>,
        }

        impl Drop for SlowGuard {
            fn drop(&mut self) {
                while !self.release_close.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(5));
                }
                self.stop_feeder.store(true, Ordering::Release);
                if let Some(h) = self.feeder.take() {
                    let _ = h.join();
                }
                self.stream_open.store(false, Ordering::Release);
            }
        }

        Ok(LiveStream::new(
            permit,
            48_000,
            Microphone {
                id: "CoreAudio:slow-close-mic".into(),
                name: "Slow Close Mock Mic".into(),
            },
            Box::new(SlowGuard {
                stream_open,
                release_close,
                stop_feeder,
                feeder: Some(feeder),
            }),
        ))
    }
}

struct ReleaseOnDrop(Arc<AtomicBool>);
impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn deferred_stream_close_keeps_daemon_out_of_idle_until_receipt_without_delaying_paste() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![(
                "MOCK_FINAL_TEXT".into(),
                "Fast paste before mic drop.".into(),
            )],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last,
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let stream_open = Arc::new(AtomicBool::new(false));
    let release_close = Arc::new(AtomicBool::new(false));
    let _release_guard = ReleaseOnDrop(Arc::clone(&release_close));
    let post_stop_attempts = Arc::new(AtomicU64::new(0));
    let capture = Arc::new(SlowCloseCapture {
        stream_open: Arc::clone(&stream_open),
        release_close: Arc::clone(&release_close),
        post_stop_attempts: Arc::clone(&post_stop_attempts),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        ehandle,
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, false, h1.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { session_id: 1, .. }
    ));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Ready { session_id: 1, .. }
    ));
    assert!(state.on_recording_started(1, Instant::now()));
    assert!(stream_open.load(Ordering::Acquire));

    thread::sleep(Duration::from_millis(80));
    let stopped_at = Instant::now();
    assert!(state.begin_stop(stopped_at).is_some());
    audio.stop(1, stopped_at);
    assert!(
        !audio.is_gate_open(),
        "Stop must close RT gate synchronously"
    );

    // Engine delivers and pastes BEFORE SlowGuard finishes dropping!
    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Delivered {
                session_id: 1,
                outcome,
                ..
            } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                assert_eq!(
                    state.on_session_finished(1),
                    SessionFinishTransition::WaitingForAudioClose
                );
                break;
            }
            EngineEvent::Loaded { .. } => {}
            other => panic!("unexpected engine event: {other:?}"),
        }
    }

    // Paste already succeeded, yet DaemonState MUST NOT be Idle while stream_open == true!
    assert_eq!(sink.pasted(), vec!["Fast paste before mic drop"]);
    assert!(stream_open.load(Ordering::Acquire));
    assert!(state.is_closing_audio());
    assert!(state.awaiting_stream_close());
    assert_ne!(state.activity(), Activity::Idle);
    assert!(state.begin_start().is_none());

    // Release slow CoreAudio teardown -> receipt arrives -> Idle with stream_open == false!
    release_close.store(true, Ordering::Release);
    match aev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        AudioEvent::StreamClosed { receipt } => {
            assert!(!stream_open.load(Ordering::Acquire));
            assert_eq!(
                state.on_stream_closed(receipt, Instant::now()),
                AudioCloseTransition::BecameIdle { canceled: false }
            );
        }
        other => panic!("expected AudioEvent::StreamClosed, got {other:?}"),
    }
    assert_eq!(state.activity(), Activity::Idle);
    assert!(!state.awaiting_stream_close());
    assert!(!stream_open.load(Ordering::Acquire));
    assert!(
        post_stop_attempts.load(Ordering::Relaxed) > 0,
        "expected feeder to attempt post-Stop callbacks while stream was dropping"
    );

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn cancel_during_transcribing_waits_for_slow_stream_close_before_idle() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel();
    let (aev_tx, aev_rx) = mpsc::channel();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![("MOCK_FINAL_DELAY_SECS".into(), "15".into())],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last,
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();

    let stream_open = Arc::new(AtomicBool::new(false));
    let release_close = Arc::new(AtomicBool::new(false));
    let _release_guard = ReleaseOnDrop(Arc::clone(&release_close));
    let post_stop_attempts = Arc::new(AtomicU64::new(0));
    let capture = Arc::new(SlowCloseCapture {
        stream_open: Arc::clone(&stream_open),
        release_close: Arc::clone(&release_close),
        post_stop_attempts: Arc::clone(&post_stop_attempts),
    });
    let mut audio = AudioWorker::spawn(
        capture,
        ehandle.clone(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = aev_tx.send(ev);
        }),
    )
    .unwrap();

    let mut state = DaemonState::new();
    let (h1, permit1) = state.begin_start().unwrap();
    audio.start(permit1, None, false, h1.canceled);
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Started { session_id: 1, .. }
    ));
    assert!(matches!(
        aev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        AudioEvent::Ready { session_id: 1, .. }
    ));
    assert!(state.on_recording_started(1, Instant::now()));

    thread::sleep(Duration::from_millis(80));
    let stopped_at = Instant::now();
    assert!(state.begin_stop(stopped_at).is_some());
    audio.stop(1, stopped_at);

    // Wait for engine to load and block in slow STOP_TAIL while stream is STILL dropping.
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    thread::sleep(Duration::from_millis(80));
    assert!(stream_open.load(Ordering::Acquire));

    // User cancels during Transcribing while CoreAudio stream is still closing!
    assert_eq!(state.request_cancel(), CancelTarget::Transcribing(1));
    ehandle.wake_cancel();
    ehandle.send(EngineCmd::CancelSession { session_id: 1 });

    // Engine cancels FIRST -> DaemonState MUST stay Canceling until stream close receipt!
    match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        EngineEvent::SessionCanceled { session_id: 1, .. } => {}
        other => panic!("expected EngineEvent::SessionCanceled for session 1, got {other:?}"),
    }
    assert_eq!(
        state.on_session_finished(1),
        SessionFinishTransition::WaitingForAudioClose
    );
    assert_eq!(state.activity(), Activity::Canceling);
    assert!(state.awaiting_stream_close());
    assert!(state.begin_start().is_none());

    // Now finish dropping stream -> receipt arrives -> Idle with stream_open == false!
    release_close.store(true, Ordering::Release);
    match aev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        AudioEvent::StreamClosed { receipt } => {
            assert!(!stream_open.load(Ordering::Acquire));
            assert_eq!(
                state.on_stream_closed(receipt, Instant::now()),
                AudioCloseTransition::BecameIdle { canceled: true }
            );
        }
        other => panic!("expected AudioEvent::StreamClosed, got {other:?}"),
    }
    assert_eq!(state.activity(), Activity::Idle);
    assert!(!state.awaiting_stream_close());
    assert!(sink.pasted().is_empty());

    audio.shutdown();
    engine.shutdown();
}

#[test]
fn confined_daemon_runs_microphone_denied_python_engine_via_preconfined_launcher() {
    const MARKER: &str = "NEMO_CONFINED_LAUNCHER_E2E";
    if std::env::var_os(MARKER).is_some() {
        let daemon_bin = env!("CARGO_BIN_EXE_nemo-daemon");
        // 1. Spawn the REAL `nemo-daemon engine-launcher` BEFORE confining this daemon!
        let mut launcher_cmd = Command::new(daemon_bin);
        launcher_cmd
            .arg("engine-launcher")
            .arg("--parent-pid")
            .arg(std::process::id().to_string())
            .env_clear();
        let launcher = EngineLauncher::start(&mut launcher_cmd).unwrap();

        // 2. Confine this process into LOCAL_ONLY_PROFILE (just like `nemo-daemon`!).
        sandbox::confine_local_only().unwrap();

        // 3. Create a Python mock UDS engine that reports its OWN macOS kernel Seatbelt
        //    `sandbox_check("device-microphone")` + outbound TCP `EPERM` inside the transcript!
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();
        let script = tmp.path().join("probe-uds-engine.py");
        fs::write(
            &script,
            r#"#!/usr/bin/python3
import argparse, ctypes, errno, os, socket, struct, sys, zlib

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
    return op, flags, sid, recv_exact(conn, plen)

def write_frame(conn, op, sid, payload=b""):
    conn.sendall(HDR.pack(MAGIC, op, 0, 0, sid, len(payload)) + payload)

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", required=True)
parser.add_argument("--socket", required=True)
args = parser.parse_args()

lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
mic_denied = lib.sandbox_check(lib.getpid(), b"device-microphone", 0)
net_errno = 0
try:
    s = socket.create_connection(("1.1.1.1", 443), timeout=2)
    s.close()
except OSError as e:
    net_errno = e.errno

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
os.chmod(args.socket, 0o600)
srv.listen(2)
sys.stdout.write("READY\n")
sys.stdout.flush()

conn, _ = srv.accept()
with conn:
    while True:
        frame = read_frame(conn)
        if frame is None:
            break
        op, _flags, sid, payload = frame
        if op in (0x02, 0x07):  # STOP_TAIL / FULL_AUDIO
            total, _crc = struct.unpack_from("<QI", payload, 0)
            text = f"mic_denied={mic_denied};net_eperm={int(net_errno == errno.EPERM)}".encode("utf-8")
            metrics = METRICS.pack(1.0, 0.2, 1.0, 0.0, 2.2, 0.0, 64.0, 0, 1, 1, 1, 2, total)
            write_frame(conn, 0x05, sid, struct.pack("<I", len(text)) + text + metrics)
        elif op == 0x0A:  # UNLOAD
            write_frame(conn, 0x08, sid)
            break
srv.close()
"#,
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let sink = Arc::new(DryRunDeliverySink::new(true));
        let (ev_tx, ev_rx) = mpsc::channel();
        let mut engine = EngineWorker::spawn_with_launcher(
            base_cfg(&script, &model_dir, true, vec![], Duration::from_secs(60)),
            Some(launcher),
            Arc::clone(&sink) as Arc<dyn DeliverySink>,
            LastDictation::default(),
            Telemetry::noop(),
            Arc::new(move |ev| {
                let _ = ev_tx.send(ev);
            }),
        )
        .unwrap();
        let ehandle = engine.handle();

        let pcm = vec![0.25f32; 1600];
        let mut crc = nemo_protocol::Crc32::new();
        crc.update_f32(&pcm);
        ehandle.send(EngineCmd::StopTail {
            session_id: 1,
            total_samples: pcm.len() as u64,
            crc32: crc.finalize(),
            tail: pcm.clone(),
            full_16k: pcm,
            canceled: Arc::new(AtomicBool::new(false)),
            stopped_at: Instant::now(),
            audio_finalize_ms: 0.1,
            audio_seconds: 0.1,
            dropped_frames: 0,
        });

        // The first start of /usr/bin/python3 looks up the real interpreter inside Xcode.
        assert!(matches!(
            ev_rx.recv_timeout(latency_limit(5_000)).unwrap(),
            EngineEvent::Loaded { .. }
        ));
        let child_pid = ehandle.engine_pid().unwrap();
        assert!(matches!(
            ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            EngineEvent::Delivered {
                session_id: 1,
                outcome: DeliveryOutcome::Pasted,
                ..
            }
        ));
        assert_eq!(sink.pasted(), vec!["mic_denied=1;net_eperm=1"]);

        engine.shutdown();
        assert_eq!(ehandle.active_helpers(), 0);
        assert!(wait_until_dead(child_pid));
        return;
    }

    let result = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "confined_daemon_runs_microphone_denied_python_engine_via_preconfined_launcher",
            "--nocapture",
        ])
        .env(MARKER, "1")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

/// Every engine file that the runtime check expects, without content.
fn create_empty_engine(dir: &Path) {
    fs::create_dir_all(dir.join("nemo_engine")).unwrap();
    for name in [
        "run-engine.sh",
        "nemo-engine.py",
        "nemo-engine.py.lock",
        "nemo_engine/__init__.py",
        "nemo_engine/cohere_decoder.py",
        "nemo_engine/cohere_kernels.py",
        "nemo_engine/cohere_scheduler.py",
        "nemo_engine/cohere_v2.py",
        "nemo_engine/protocol.py",
        "nemo_engine/room.py",
        "nemo_engine/server.py",
        "nemo_engine/vocabulary.py",
    ] {
        fs::write(dir.join(name), "").unwrap();
    }
}

#[test]
fn a_confined_daemon_can_check_the_engine_runtime() {
    // The running app checks from inside its own sandbox, where macOS only accepts a
    // nested sandbox with the same profile.
    const MARKER: &str = "NEMO_CONFINED_CHECK_E2E";
    if std::env::var_os(MARKER).is_some() {
        sandbox::confine_local_only().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        create_empty_engine(tmp.path());
        let check = || {
            nemo_daemon::engine_runtime::check_engine_runtime(
                &tmp.path().join("run-engine.sh"),
                None,
                Some(sandbox::LOCAL_ONLY_PROFILE),
                true,
            )
        };
        assert_eq!(check(), Ok(()));
        fs::write(
            tmp.path().join("nemo_engine/cohere_scheduler.py"),
            "import nemo_package_that_does_not_exist",
        )
        .unwrap();
        let failure = check().unwrap_err();
        assert_eq!(failure.problem.code(), "packages_broken");
        assert!(
            failure
                .detail
                .unwrap()
                .contains("nemo_package_that_does_not_exist")
        );
        return;
    }

    let result = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_confined_daemon_can_check_the_engine_runtime",
            "--nocapture",
        ])
        .env(MARKER, "1")
        .env("NEMO_PYTHON", "/usr/bin/python3")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn damaged_packages_are_reinstalled_once_from_the_cache() {
    // uv calls an environment complete from its package list, so only an import notices a
    // damaged file. A stand-in for uv repairs the stand-in interpreter on `--reinstall`.
    const MARKER: &str = "NEMO_REINSTALL_E2E";
    if let Some(home) = std::env::var_os(MARKER).map(PathBuf::from) {
        sandbox::confine_local_only().unwrap();
        let engine = home.join("engine/run-engine.sh");
        let cache = home.join("python-cache.json");
        let calls = || fs::read_to_string(home.join("calls")).unwrap_or_default();
        let reinstalls = || calls().matches("--offline --locked --reinstall").count();
        let check_with = |repair| {
            nemo_daemon::engine_runtime::check_engine_runtime(
                &engine,
                Some(&cache),
                Some(sandbox::LOCAL_ONLY_PROFILE),
                repair,
            )
        };
        let check = || check_with(true);

        // Damaged, and the cache holds good packages.
        fs::write(home.join("cache-is-good"), "").unwrap();
        assert_eq!(check(), Ok(()), "{}", calls());
        assert_eq!(reinstalls(), 1);
        assert_eq!(check(), Ok(()));
        assert_eq!(reinstalls(), 1, "a working engine is left alone");

        // Damaged again, now with a saved Python path.
        fs::remove_file(home.join("repaired")).unwrap();
        assert_eq!(check(), Ok(()));
        assert_eq!(reinstalls(), 2);

        // Damaged in the cache too: say so after one attempt.
        fs::remove_file(home.join("repaired")).unwrap();
        fs::remove_file(home.join("cache-is-good")).unwrap();
        assert_eq!(check().unwrap_err().problem.code(), "packages_broken");
        assert_eq!(reinstalls(), 3);
        let failure = check_with(false).unwrap_err();
        assert_eq!(failure.problem.code(), "packages_broken");
        assert_eq!(reinstalls(), 3);
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().canonicalize().unwrap();
    create_empty_engine(&home.join("engine"));
    let executable = |path: PathBuf, text: String| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    };
    let at = home.display();
    executable(
        home.join("venv/bin/python3"),
        format!(
            "#!/bin/sh\n[ -f '{at}/repaired' ] || {{ echo 'ImportError: damaged' >&2; exit 1; }}\n"
        ),
    );
    fs::write(home.join("venv/pyvenv.cfg"), "").unwrap();
    executable(
        home.join(".local/bin/uv"),
        format!(
            "#!/bin/sh\necho \"$@\" >> '{at}/calls'\ncase \"$*\" in\n\
             *--reinstall*) [ -f '{at}/cache-is-good' ] && touch '{at}/repaired' ;;\n\
             'python find'*) echo '{at}/venv/bin/python3' ;;\nesac\nexit 0\n"
        ),
    );
    let result = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "damaged_packages_are_reinstalled_once_from_the_cache",
            "--nocapture",
        ])
        .env(MARKER, &home)
        .env("HOME", &home)
        .env_remove("NEMO_PYTHON")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn coalesces_stale_audio_chunks_into_stop_tail_and_emits_forensics_telemetry() {
    let (_tmp, script, model_dir) = create_mock_fixture();
    let log_path = _tmp.path().join("Nemo/forensics.log");
    let telemetry = Telemetry::start(Some(&log_path), false, Some("deadbeef1234".into())).unwrap();

    let sink = Arc::new(DryRunDeliverySink::new(true));
    let last = LastDictation::default();
    let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();

    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![(
                "MOCK_FINAL_TEXT".into(),
                "Secret cedar horizon phrase.".into(),
            )],
            Duration::from_secs(60),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        last,
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();
    let canceled = Arc::new(AtomicBool::new(false));

    // Preload warm engine first so cold-load latency doesn't mask coalescing.
    ehandle.send(EngineCmd::Prepare {
        session_id: Some(1),
        canceled: Arc::clone(&canceled),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));

    // Stream 0.5 s @ 16 kHz (`8_000` samples) across two initial chunks so a live DraftEvent
    // arrives and the session crosses the 450 ms fold threshold, then burst two stale trailing
    // chunks + StopTail back-to-back so EngineWorker folds them directly into StopTail via
    // vectored writev with exact CRC32 (zero NeedFull).
    let pcm: Vec<f32> = (0..12_000)
        .map(|i| ((i as f32) * 0.01).sin() * 0.2)
        .collect();
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    let digest = crc.finalize();

    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 0,
        samples: pcm[0..4000].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    thread::sleep(Duration::from_millis(30));
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 4000,
        samples: pcm[4000..8000].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    // Chunk 1 drains chunk 0's DraftEvent from the UDS socket.
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Draft { session_id: 1, .. }
    ));

    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 8000,
        samples: pcm[8000..9600].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 9600,
        samples: pcm[9600..11200].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm[11200..].to_vec(),
        full_16k: pcm.clone(),
        canceled: Arc::clone(&canceled),
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.08,
        audio_seconds: 0.75,
        dropped_frames: 0,
    });

    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Draft { .. } => {}
            EngineEvent::Delivered {
                session_id: 1,
                outcome,
                metrics,
                ..
            } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                assert_eq!(
                    metrics.streamed, 1,
                    "coalesced StopTail must keep streamed=1"
                );
                break;
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(sink.pasted(), vec!["Secret cedar horizon phrase"]);

    // Session 2: force cold-load backlog folding by unloading first, then queueing
    // 0.6s (`9_600 >= 7_200` samples) across 2 AudioChunks + StopTail immediately.
    // Because cold spawn takes >15 ms, both chunks + StopTail are guaranteed queued
    // together when READY arrives -> `coalesced_audio_chunks == 2` and `streamed == 1`.
    ehandle.send(EngineCmd::Unload);
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Unloaded { .. }
    ));
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 2,
        sample_offset: 0,
        samples: pcm[0..4800].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 2,
        sample_offset: 4800,
        samples: pcm[4800..9600].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });
    ehandle.send(EngineCmd::StopTail {
        session_id: 2,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm[9600..].to_vec(),
        full_16k: pcm,
        canceled,
        stopped_at: Instant::now(),
        audio_finalize_ms: 0.05,
        audio_seconds: 0.75,
        dropped_frames: 0,
    });
    loop {
        match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            EngineEvent::Loaded { .. } | EngineEvent::Draft { .. } => {}
            EngineEvent::Delivered {
                session_id: 2,
                outcome,
                metrics,
                ..
            } => {
                assert_eq!(outcome, DeliveryOutcome::Pasted);
                assert_eq!(
                    metrics.streamed, 1,
                    "folded StopTail must pass CRC with streamed=1"
                );
                break;
            }
            other => panic!("unexpected event in session 2: {other:?}"),
        }
    }

    engine.shutdown();
    telemetry.flush();
    telemetry.shutdown();

    let raw = fs::read_to_string(&log_path).unwrap();
    let lower = raw.to_lowercase();
    for forbidden in ["secret", "cedar", "horizon", "phrase"] {
        assert!(!lower.contains(forbidden), "leaked {forbidden:?} into log");
    }

    let events: Vec<serde_json::Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let load_ev = events
        .iter()
        .find(|e| e["event"] == "model_load" && e["success"] == true)
        .expect("missing model_load event");
    for field in [
        "load_ms",
        "python_cache_hit",
        "python_resolve_ms",
        "spawn_to_ready_ms",
        "uds_connect_ms",
    ] {
        assert!(
            load_ev.get(field).is_some(),
            "missing {field} in model_load: {load_ev}"
        );
    }

    let deliv_ev1 = events
        .iter()
        .find(|e| e["event"] == "delivery" && e["session_id"] == 1)
        .expect("missing delivery event for session 1");
    for field in [
        "preview_work_ms",
        "pulse_updates",
        "commit_updates",
        "ipc_overhead_ms",
        "audio_to_engine_queue_ms",
        "clipboard_ms",
        "paste_ms",
        "tail_samples_16k",
        "need_full_fallback",
        "coalesced_audio_chunks",
        "total_samples_16k",
        "gap_since_last_draft_ms",
        "gap_since_last_chunk_ms",
    ] {
        assert!(
            deliv_ev1.get(field).is_some(),
            "missing {field} in delivery: {deliv_ev1}"
        );
    }
    assert_eq!(deliv_ev1["need_full_fallback"], false);

    let deliv_ev2 = events
        .iter()
        .find(|e| e["event"] == "delivery" && e["session_id"] == 2)
        .expect("missing delivery event for session 2");
    assert_eq!(deliv_ev2["coalesced_audio_chunks"], 2);
    assert_eq!(deliv_ev2["tail_samples_16k"], 12_000);
    assert_eq!(deliv_ev2["need_full_fallback"], false);
    assert!(deliv_ev2.get("time_since_last_dictation_ms").is_some());
}

#[test]
fn event_driven_uds_drains_async_drafts_without_waiting_for_next_audio_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("mock-async-draft-engine.py");
    let model_dir = dir.path().join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        br#"{"model_type":"cohere_asr_v2"}"#,
    )
    .unwrap();
    fs::write(model_dir.join("model.safetensors"), b"mock-weights").unwrap();

    fs::write(
        &script,
        r#"#!/usr/bin/env python3
import argparse
import os
import socket
import struct
import sys
import threading
import time
import zlib

MAGIC = b"NTM2"
HEADER = struct.Struct("<4sBBHII")
METRICS = struct.Struct("<7fIIBB2xII")
OP_AUDIO_16K = 0x01
OP_STOP_TAIL = 0x02
OP_DRAFT_EVENT = 0x04
OP_FINAL_TEXT = 0x05
OP_ACK = 0x08
OP_UNLOAD = 0x0A
FLAG_WANT_DRAFT = 1 << 0

def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            return None if got == 0 else (_ for _ in ()).throw(EOFError())
        got += r
    return bytes(buf)

def read_frame(conn):
    hdr = recv_exact(conn, HEADER.size)
    if hdr is None:
        return None
    magic, op, flags, _res, sid, plen = HEADER.unpack(hdr)
    assert magic == MAGIC
    payload = recv_exact(conn, plen) if plen else b""
    return op, flags, sid, payload

def write_frame(conn, lock, op, sid, payload=b""):
    frame = HEADER.pack(MAGIC, op, 0, 0, sid, len(payload)) + payload
    with lock:
        conn.sendall(frame)

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--socket", required=True)
args = ap.parse_args()

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
os.chmod(args.socket, 0o600)
srv.listen(2)
sys.stdout.write("READY\n")
sys.stdout.flush()

conn, _ = srv.accept()
send_lock = threading.Lock()
sessions = {}
with conn:
    while True:
        frame = read_frame(conn)
        if frame is None:
            break
        op, flags, sid, payload = frame
        if op == OP_AUDIO_16K:
            (offset,) = struct.unpack_from("<Q", payload, 0)
            buf = sessions.setdefault(sid, bytearray())
            if offset * 4 == len(buf):
                buf.extend(payload[8:])
            if flags & FLAG_WANT_DRAFT:
                def emit_delayed_drafts(session_id=sid):
                    time.sleep(0.03)
                    write_frame(
                        conn,
                        send_lock,
                        OP_DRAFT_EVENT,
                        session_id,
                        struct.pack("<I", 1) + b"Async draft one",
                    )
                    time.sleep(0.025)
                    write_frame(
                        conn,
                        send_lock,
                        OP_DRAFT_EVENT,
                        session_id,
                        struct.pack("<I", 2) + b"Async draft two",
                    )
                threading.Thread(target=emit_delayed_drafts, daemon=True).start()
        elif op == OP_STOP_TAIL:
            total, expected_crc = struct.unpack_from("<QI", payload, 0)
            buf = sessions.pop(sid, bytearray())
            buf.extend(payload[12:])
            assert len(buf) == total * 4 and (zlib.crc32(buf) & 0xFFFFFFFF) == expected_crc
            raw = b"Event driven drafts work."
            metrics = METRICS.pack(0.5, 0.2, 0.5, 0.1, 1.3, 1.0, 64.0, 2, 1, 1, 1, 4, total)
            write_frame(conn, send_lock, OP_FINAL_TEXT, sid, struct.pack("<I", len(raw)) + raw + metrics)
        elif op == OP_UNLOAD:
            write_frame(conn, send_lock, OP_ACK, sid)
            break
srv.close()
"#,
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();
    let mut engine = EngineWorker::spawn(
        base_cfg(
            &script,
            &model_dir,
            false,
            vec![],
            Duration::from_millis(200),
        ),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();
    let canceled = Arc::new(AtomicBool::new(false));

    // Preload warm engine.
    ehandle.send(EngineCmd::Prepare {
        session_id: Some(1),
        canceled: Arc::clone(&canceled),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));

    // Send a single AudioChunk and NO further AudioChunks or StopTail.
    // Both delayed async drafts MUST arrive via event-driven UDS poll(2).
    let pcm: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.02).sin() * 0.2).collect();
    let mut crc = nemo_protocol::Crc32::new();
    crc.update_f32(&pcm);
    let digest = crc.finalize();

    let chunk_sent = Instant::now();
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 0,
        samples: pcm[..800].to_vec(),
        want_draft: true,
        canceled: Arc::clone(&canceled),
    });

    match ev_rx.recv_timeout(latency_limit(500)).unwrap() {
        EngineEvent::Draft {
            session_id,
            revision,
            text,
        } => {
            assert_eq!(session_id, 1);
            assert_eq!(revision, 1);
            assert_eq!(text, "Async draft one");
        }
        other => panic!("expected first async Draft, got {other:?}"),
    }
    let rev1_at = Instant::now();
    // Mock sleeps 30 ms before rev 1; verify prompt event-driven wakeup (< 250 ms total).
    assert!(
        chunk_sent.elapsed() < latency_limit(250),
        "rev 1 draft took too long: {:?}",
        chunk_sent.elapsed()
    );

    match ev_rx.recv_timeout(latency_limit(500)).unwrap() {
        EngineEvent::Draft {
            session_id,
            revision,
            text,
        } => {
            assert_eq!(session_id, 1);
            assert_eq!(revision, 2);
            assert_eq!(text, "Async draft two");
        }
        other => panic!("expected second async Draft, got {other:?}"),
    }
    // Mock sleeps 25 ms between rev 1 and rev 2; verify < 50 ms delivery overhead.
    assert!(
        rev1_at.elapsed() < latency_limit(75),
        "rev 2 draft waited too long after rev 1: {:?}",
        rev1_at.elapsed()
    );

    // Now send StopTail and confirm ultra-fast Stop dispatch + clean delivery.
    let stop_sent = Instant::now();
    ehandle.send(EngineCmd::StopTail {
        session_id: 1,
        total_samples: pcm.len() as u64,
        crc32: digest,
        tail: pcm[800..].to_vec(),
        full_16k: pcm,
        canceled,
        stopped_at: stop_sent,
        audio_finalize_ms: 0.05,
        audio_seconds: 0.1,
        dropped_frames: 0,
    });
    match ev_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
        EngineEvent::Delivered {
            session_id,
            outcome,
            metrics,
            ..
        } => {
            assert_eq!(session_id, 1);
            assert_eq!(outcome, DeliveryOutcome::Pasted);
            assert_eq!(metrics.streamed, 1);
        }
        other => panic!("expected Delivered after StopTail, got {other:?}"),
    }
    assert_eq!(sink.pasted(), vec!["Event driven drafts work"]);

    // Verify idle mode transitions back cleanly to blocking `idle_unload` and shuts down.
    assert!(
        ev_rx.recv_timeout(Duration::from_millis(60)).is_err(),
        "must not spuriously unload or emit events while idle before timeout"
    );
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        EngineEvent::Unloaded { reason: "idle" }
    ));

    engine.shutdown();
    assert_eq!(ehandle.active_helpers(), 0);
}

#[test]
fn active_session_uds_hup_reaps_without_busy_spin_and_recovers_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("mock-hup-engine.py");
    let model_dir = dir.path().join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        br#"{"model_type":"cohere_asr_v2"}"#,
    )
    .unwrap();
    fs::write(model_dir.join("model.safetensors"), b"mock-weights").unwrap();

    fs::write(
        &script,
        r#"#!/usr/bin/env python3
import argparse
import os
import socket
import struct
import sys
import time

HEADER = struct.Struct("<4sBBHII")

def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            return None
        got += r
    return bytes(buf)

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--socket", required=True)
args = ap.parse_args()

srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.socket)
os.chmod(args.socket, 0o600)
srv.listen(2)
sys.stdout.write("READY\n")
sys.stdout.flush()

conn, _ = srv.accept()
hdr = recv_exact(conn, HEADER.size)
if hdr is not None:
    _m, _op, _f, _r, _sid, plen = HEADER.unpack(hdr)
    if plen:
        recv_exact(conn, plen)
time.sleep(0.015)
conn.close()
srv.close()
"#,
    )
    .unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let sink = Arc::new(DryRunDeliverySink::new(true));
    let (ev_tx, ev_rx) = mpsc::channel::<EngineEvent>();
    let mut engine = EngineWorker::spawn(
        base_cfg(&script, &model_dir, false, vec![], Duration::from_secs(60)),
        Arc::clone(&sink) as Arc<dyn DeliverySink>,
        LastDictation::default(),
        Telemetry::noop(),
        Arc::new(move |ev| {
            let _ = ev_tx.send(ev);
        }),
    )
    .unwrap();
    let ehandle = engine.handle();
    let canceled = Arc::new(AtomicBool::new(false));

    ehandle.send(EngineCmd::Prepare {
        session_id: Some(1),
        canceled: Arc::clone(&canceled),
    });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        EngineEvent::Loaded { .. }
    ));
    let child_pid = ehandle.engine_pid().unwrap();
    assert_eq!(ehandle.active_helpers(), 1);

    // Send a single chunk; the mock engine closes the UDS socket 15 ms later without any
    // further commands from the daemon. The poll(2) loop must detect POLLHUP, reap cleanly,
    // and fall back to blocking rx.recv() instead of busy-spinning.
    ehandle.send(EngineCmd::AudioChunk {
        session_id: 1,
        sample_offset: 0,
        samples: vec![0.1f32; 800],
        want_draft: true,
        canceled,
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && ehandle.active_helpers() != 0 {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        ehandle.active_helpers(),
        0,
        "POLLHUP during active session must reap the closed engine helper promptly"
    );
    assert!(wait_until_dead(child_pid));

    // Worker must still respond cleanly to commands and shut down without hanging.
    ehandle.send(EngineCmd::CancelSession { session_id: 1 });
    assert!(matches!(
        ev_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        EngineEvent::SessionCanceled {
            session_id: 1,
            engine_reaped: false,
        }
    ));

    engine.shutdown();
    assert_eq!(ehandle.active_helpers(), 0);
}
