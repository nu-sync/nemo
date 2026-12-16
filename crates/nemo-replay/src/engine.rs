//! Supervised `nemo-engine` child lifecycle and persistent binary UDS client.
//!
//! Enforces `Fast.tla` single-helper ownership (`helpers <= 1`) and confirmed `Reap`
//! (kill + `wait()`) before process slot reuse, and uses a zero-poll
//! stdout readiness pipe instead of 100 ms `/health` sleeps.

use crate::sandbox::ENGINE_LOCAL_ONLY_PROFILE;
use anyhow::{Context, Result, anyhow, bail, ensure};
use nemo_protocol::{
    Crc32, FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, FrameReader, Op, decode_draft_event,
    decode_final_text, write_audio_chunk_frame, write_frame, write_stop_tail_frame,
};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::{
        fd::AsRawFd,
        unix::{fs::PermissionsExt, net::UnixStream, process::CommandExt},
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use tempfile::TempDir;

fn tune_uds_socket(fd: std::os::fd::RawFd) {
    const UDS_BUF_BYTES: libc::c_int = 256 * 1024;
    let one: libc::c_int = 1;
    unsafe {
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            (&UDS_BUF_BYTES as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            (&UDS_BUF_BYTES as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        #[cfg(target_os = "macos")]
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

pub struct EngineConfig {
    pub engine_cmd: PathBuf,
    pub model_dir: PathBuf,
    pub sandbox: bool,
    pub extra_env: Vec<(String, String)>,
}

pub struct EngineReply {
    pub text: String,
    pub metrics: FinalMetrics,
    pub last_draft: Option<String>,
}

pub struct Engine {
    _run_dir: TempDir,
    sock_path: PathBuf,
    child: Option<Child>,
    stream: UnixStream,
    reader: FrameReader,
    pending_last_draft: Option<(u32, String)>,
    next_session: u32,
    pub load_ms: f64,
}

impl Engine {
    pub fn spawn(cfg: &EngineConfig) -> Result<Self> {
        let started = Instant::now();
        let run_dir = tempfile::Builder::new()
            .prefix("nemo-replay-")
            .tempdir()
            .context("create engine run dir")?;
        fs::set_permissions(run_dir.path(), fs::Permissions::from_mode(0o700))
            .context("chmod 0700 engine run dir")?;
        let sock_path = run_dir.path().join("engine.sock");

        let mut cmd = if cfg.sandbox {
            let mut c = Command::new("/usr/bin/sandbox-exec");
            c.arg("-p")
                .arg(ENGINE_LOCAL_ONLY_PROFILE)
                .arg(&cfg.engine_cmd);
            c
        } else {
            Command::new(&cfg.engine_cmd)
        };
        cmd.arg("--model-dir")
            .arg(&cfg.model_dir)
            .arg("--socket")
            .arg(&sock_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        // The benchmark supervisor already owns a dedicated process group.
        // Its deadline must retire the MLX worker even if replay dies mid-read.
        if std::env::var_os("NEMO_FRONTIER_DEADLINE").is_none()
            || unsafe { libc::getpgrp() } != std::process::id() as libc::pid_t
        {
            cmd.process_group(0);
        }

        for (k, v) in &cfg.extra_env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn nemo-engine {}", cfg.engine_cmd.display()))?;

        // Zero-poll readiness: wait for single "READY\n" line on child stdout pipe.
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing nemo-engine stdout pipe"))?;
        let mut reader = BufReader::new(stdout);
        let mut ready_line = String::new();
        let read_res = reader.read_line(&mut ready_line);
        if read_res.is_err() || ready_line.trim() != "READY" {
            let status = reap_child(&mut child);
            bail!(
                "nemo-engine failed before READY (got {:?}, exit={:?})",
                ready_line.trim(),
                status
            );
        }

        let stream = UnixStream::connect(&sock_path)
            .with_context(|| format!("connect UDS {}", sock_path.display()))?;
        tune_uds_socket(stream.as_raw_fd());
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;

        let load_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            _run_dir: run_dir,
            sock_path,
            child: Some(child),
            stream,
            reader: FrameReader::new(),
            pending_last_draft: None,
            next_session: 1,
            load_ms,
        })
    }

    /// Non-blocking drain of any `Op::DraftEvent` frames already waiting on the UDS socket
    /// during paced streaming so unread drafts never pile up and inflate `finish_tail`.
    fn drain_drafts(&mut self, session_id: u32) -> Result<()> {
        let fd = self.stream.as_raw_fd();
        loop {
            if !self.reader.has_buffered() {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
                if rc <= 0 || (pfd.revents & libc::POLLIN == 0) {
                    break;
                }
            }
            let frame = self.reader.read_frame_ref(&mut self.stream)?;
            match frame.op {
                Op::Error => {
                    let msg = String::from_utf8_lossy(frame.payload);
                    bail!("nemo-engine error: {msg}");
                }
                Op::DraftEvent if frame.session_id == session_id => {
                    if let Ok((_rev, text)) = decode_draft_event(frame.payload) {
                        self.pending_last_draft = Some((session_id, text));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn alloc_session(&mut self) -> u32 {
        let id = self.next_session;
        self.next_session = self.next_session.wrapping_add(1).max(1);
        id
    }

    pub fn send_chunk(
        &mut self,
        session_id: u32,
        sample_offset: u64,
        samples_16k: &[f32],
        want_draft: bool,
        clean_mode: bool,
    ) -> Result<()> {
        if samples_16k.is_empty() {
            return Ok(());
        }
        let mut flags = 0u8;
        if want_draft {
            flags |= FLAG_WANT_DRAFT;
        }
        if clean_mode {
            flags |= FLAG_CLEAN_MODE;
        }
        write_audio_chunk_frame(
            &mut self.stream,
            flags,
            session_id,
            sample_offset,
            samples_16k,
        )?;
        if want_draft {
            self.drain_drafts(session_id)?;
        }
        Ok(())
    }

    pub fn finish_tail(
        &mut self,
        session_id: u32,
        total_samples: u64,
        crc32: u32,
        tail_16k: &[f32],
        full_16k: &[f32],
        clean_mode: bool,
    ) -> Result<EngineReply> {
        let flags = if clean_mode { FLAG_CLEAN_MODE } else { 0 };
        write_stop_tail_frame(
            &mut self.stream,
            Op::StopTail,
            flags,
            session_id,
            total_samples,
            crc32,
            tail_16k,
        )?;

        let mut last_draft: Option<String> = self
            .pending_last_draft
            .take()
            .and_then(|(sid, text)| (sid == session_id).then_some(text));
        loop {
            let frame = self.reader.read_frame_ref(&mut self.stream)?;
            if frame.session_id != session_id && frame.op != Op::Error {
                // Ignore stale drafts from any prior session.
                continue;
            }
            match frame.op {
                Op::DraftEvent => {
                    if let Ok((_rev, text)) = decode_draft_event(frame.payload) {
                        last_draft = Some(text);
                    }
                }
                Op::NeedFull => {
                    write_stop_tail_frame(
                        &mut self.stream,
                        Op::FullAudio,
                        flags,
                        session_id,
                        full_16k.len() as u64,
                        crc32,
                        full_16k,
                    )?;
                }
                Op::FinalText => {
                    let (text, metrics) = decode_final_text(frame.payload)?;
                    return Ok(EngineReply {
                        text,
                        metrics,
                        last_draft,
                    });
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(frame.payload);
                    bail!("nemo-engine error: {msg}");
                }
                other => {
                    bail!("unexpected reply op {other:?} during finish_tail");
                }
            }
        }
    }

    pub fn transcribe_whole(
        &mut self,
        session_id: u32,
        full_16k: &[f32],
        clean_mode: bool,
    ) -> Result<EngineReply> {
        let flags = if clean_mode { FLAG_CLEAN_MODE } else { 0 };
        let mut crc = Crc32::new();
        crc.update_f32(full_16k);
        write_stop_tail_frame(
            &mut self.stream,
            Op::FullAudio,
            flags,
            session_id,
            full_16k.len() as u64,
            crc.finalize(),
            full_16k,
        )?;

        loop {
            let frame = self.reader.read_frame_ref(&mut self.stream)?;
            match frame.op {
                Op::FinalText => {
                    let (text, metrics) = decode_final_text(frame.payload)?;
                    return Ok(EngineReply {
                        text,
                        metrics,
                        last_draft: None,
                    });
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(frame.payload);
                    bail!("nemo-engine error: {msg}");
                }
                Op::DraftEvent => continue,
                other => bail!("unexpected reply op {other:?} during transcribe_whole"),
            }
        }
    }

    pub fn shutdown(&mut self) {
        let _ = write_frame(&mut self.stream, Op::Unload, 0, 0, &[]);
        let _ = self.stream.flush();
        if let Some(mut child) = self.child.take() {
            // Brief grace period before confirmed SIGKILL + reap (`Fast.tla`).
            let deadline = Instant::now() + Duration::from_millis(500);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(10));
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

    /// The launcher replaces itself with the engine, so this is the engine's own process.
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    pub fn socket_path(&self) -> &Path {
        &self.sock_path
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn reap_child(child: &mut Child) -> Option<std::process::ExitStatus> {
    let pid = child.id() as libc::pid_t;
    // Never signal the parent group during normal supervised shutdown.
    if pid > 0 && unsafe { libc::getpgid(pid) } == pid {
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
    } else {
        let _ = child.kill();
    }
    child.wait().ok()
}

pub fn check_model_dir(dir: &Path) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "model directory does not exist: {}",
        dir.display()
    );
    let config_path = dir.join("config.json");
    ensure!(
        config_path.is_file(),
        "missing config.json in {}",
        dir.display()
    );
    let config_raw = fs::read_to_string(&config_path)
        .with_context(|| format!("read {}", config_path.display()))?;
    let config_json: serde_json::Value = serde_json::from_str(&config_raw)
        .with_context(|| format!("parse {}", config_path.display()))?;
    let model_type = config_json
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    ensure!(
        model_type == "cohere_asr_v2",
        "unsupported model_type {:?} in {} (expected \"cohere_asr_v2\")",
        model_type,
        config_path.display()
    );
    for required in [
        "model.safetensors",
        "tokenizer.json",
        "processor_config.json",
    ] {
        ensure!(
            dir.join(required).is_file(),
            "missing {required} in {}",
            dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reaps_both_independent_and_supervised_workers() {
        for own_group in [true, false] {
            let mut cmd = Command::new("/bin/sleep");
            cmd.arg("2");
            if own_group {
                cmd.process_group(0);
            }
            let mut child = cmd.spawn().unwrap();
            assert!(!reap_child(&mut child).unwrap().success());
            assert!(child.try_wait().unwrap().is_some());
        }
    }

    #[test]
    fn check_model_dir_validates_cohere_v2_and_rejects_other_models() {
        let tmp = tempfile::tempdir().unwrap();
        let invalid = tmp.path().join("other");
        fs::create_dir_all(&invalid).unwrap();
        fs::write(invalid.join("config.json"), b"{}").unwrap();
        assert!(check_model_dir(&invalid).is_err());

        let cohere = tmp.path().join("cohere");
        fs::create_dir_all(&cohere).unwrap();
        fs::write(
            cohere.join("config.json"),
            br#"{"model_type":"cohere_asr_v2"}"#,
        )
        .unwrap();
        assert!(check_model_dir(&cohere).is_err());
        fs::write(cohere.join("model.safetensors"), b"weights").unwrap();
        fs::write(cohere.join("tokenizer.json"), b"{}").unwrap();
        assert!(check_model_dir(&cohere).is_err());
        fs::write(cohere.join("processor_config.json"), b"{}").unwrap();
        assert!(check_model_dir(&cohere).is_ok());
    }

    #[test]
    fn send_chunk_drains_pending_draft_events_nonblocking() {
        let (client, mut server) = UnixStream::pair().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let sock_path = tmp.path().join("unused.sock");
        let mut engine = Engine {
            _run_dir: tmp,
            sock_path,
            child: None,
            stream: client,
            reader: FrameReader::new(),
            pending_last_draft: None,
            next_session: 1,
            load_ms: 0.0,
        };

        // Pre-enqueue two DraftEvent frames on the server side before send_chunk.
        for (rev, text) in [(1u32, "hello"), (2u32, "hello world")] {
            let mut payload = Vec::new();
            payload.extend_from_slice(&rev.to_le_bytes());
            payload.extend_from_slice(text.as_bytes());
            write_frame(&mut server, Op::DraftEvent, 0, 7, &payload).unwrap();
        }
        server.flush().unwrap();

        engine
            .send_chunk(7, 0, &[0.1, -0.2, 0.3], true, true)
            .unwrap();
        assert_eq!(
            engine.pending_last_draft,
            Some((7, "hello world".to_owned())),
            "send_chunk must drain queued DraftEvents non-blockingly"
        );
        assert!(
            !engine.reader.has_buffered(),
            "all queued DraftEvents should be drained before finish_tail"
        );

        // Mid-stream Op::Error from the engine must surface immediately during send_chunk.
        write_frame(&mut server, Op::Error, 0, 7, b"mid-stream boom").unwrap();
        server.flush().unwrap();
        let err = engine
            .send_chunk(7, 3, &[0.4, 0.5], true, true)
            .unwrap_err();
        assert!(
            err.to_string().contains("mid-stream boom"),
            "expected Op::Error to surface from drain_drafts, got: {err:#}"
        );
    }
}
