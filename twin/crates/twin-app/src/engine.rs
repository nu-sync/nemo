//! Supervised `twin-engine` child lifecycle and persistent binary UDS client.
//!
//! Enforces `Fast.tla` single-helper ownership (`helpers <= 1`) and confirmed `Reap`
//! (`killpg(SIGKILL)` + `wait()`) before process slot reuse, and uses a zero-poll
//! stdout readiness pipe instead of 100 ms `/health` sleeps.

use crate::sandbox::LOCAL_ONLY_PROFILE;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    os::unix::{fs::PermissionsExt, net::UnixStream, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use tempfile::TempDir;
use twin_protocol::{
    Crc32, FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, Op, decode_draft_event,
    decode_final_text, encode_audio_chunk, encode_stop_tail, read_frame, write_frame,
};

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
    next_session: u32,
    pub load_ms: f64,
}

impl Engine {
    pub fn spawn(cfg: &EngineConfig) -> Result<Self> {
        let started = Instant::now();
        let run_dir = tempfile::Builder::new()
            .prefix("nemo-twin-")
            .tempdir()
            .context("create twin run dir")?;
        fs::set_permissions(run_dir.path(), fs::Permissions::from_mode(0o700))
            .context("chmod 0700 twin run dir")?;
        let sock_path = run_dir.path().join("engine.sock");

        let mut cmd = if cfg.sandbox {
            let mut c = Command::new("/usr/bin/sandbox-exec");
            c.arg("-p").arg(LOCAL_ONLY_PROFILE).arg(&cfg.engine_cmd);
            c
        } else {
            Command::new(&cfg.engine_cmd)
        };
        cmd.arg("--model-dir")
            .arg(&cfg.model_dir)
            .arg("--socket")
            .arg(&sock_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .process_group(0);

        for (k, v) in &cfg.extra_env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn twin-engine {}", cfg.engine_cmd.display()))?;

        // Zero-poll readiness: wait for single "READY\n" line on child stdout pipe.
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing twin-engine stdout pipe"))?;
        let mut reader = BufReader::new(stdout);
        let mut ready_line = String::new();
        let read_res = reader.read_line(&mut ready_line);
        if read_res.is_err() || ready_line.trim() != "READY" {
            let status = reap_child(&mut child);
            bail!(
                "twin-engine failed before READY (got {:?}, exit={:?})",
                ready_line.trim(),
                status
            );
        }

        let stream = UnixStream::connect(&sock_path)
            .with_context(|| format!("connect UDS {}", sock_path.display()))?;
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;

        let load_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            _run_dir: run_dir,
            sock_path,
            child: Some(child),
            stream,
            next_session: 1,
            load_ms,
        })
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
        let payload = encode_audio_chunk(sample_offset, samples_16k);
        let mut flags = 0u8;
        if want_draft {
            flags |= FLAG_WANT_DRAFT;
        }
        if clean_mode {
            flags |= FLAG_CLEAN_MODE;
        }
        write_frame(&mut self.stream, Op::Audio16k, flags, session_id, &payload)?;
        self.stream.flush()?;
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
        let payload = encode_stop_tail(total_samples, crc32, tail_16k);
        {
            let mut writer = BufWriter::new(&mut self.stream);
            write_frame(&mut writer, Op::StopTail, flags, session_id, &payload)?;
            writer.flush()?;
        }

        let mut last_draft: Option<String> = None;
        loop {
            let frame = read_frame(&mut self.stream)?;
            if frame.session_id != session_id && frame.op != Op::Error {
                // Ignore stale drafts from any prior session.
                continue;
            }
            match frame.op {
                Op::DraftEvent => {
                    if let Ok((_rev, text)) = decode_draft_event(&frame.payload) {
                        last_draft = Some(text);
                    }
                }
                Op::NeedFull => {
                    let full_payload = encode_stop_tail(full_16k.len() as u64, crc32, full_16k);
                    write_frame(
                        &mut self.stream,
                        Op::FullAudio,
                        flags,
                        session_id,
                        &full_payload,
                    )?;
                    self.stream.flush()?;
                }
                Op::FinalText => {
                    let (text, metrics) = decode_final_text(&frame.payload)?;
                    return Ok(EngineReply {
                        text,
                        metrics,
                        last_draft,
                    });
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(&frame.payload);
                    bail!("twin-engine error: {msg}");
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
        let payload = encode_stop_tail(full_16k.len() as u64, crc.finalize(), full_16k);
        write_frame(&mut self.stream, Op::FullAudio, flags, session_id, &payload)?;
        self.stream.flush()?;

        loop {
            let frame = read_frame(&mut self.stream)?;
            match frame.op {
                Op::FinalText => {
                    let (text, metrics) = decode_final_text(&frame.payload)?;
                    return Ok(EngineReply {
                        text,
                        metrics,
                        last_draft: None,
                    });
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(&frame.payload);
                    bail!("twin-engine error: {msg}");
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
    if pid > 0 {
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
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
    let is_cohere = fs::read_to_string(&config_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(|m| m.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|model_type| model_type == "cohere_asr_v2");
    if is_cohere {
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
    } else {
        ensure!(
            dir.join("nemo_mlx/pipeline.py").is_file(),
            "missing nemo_mlx/pipeline.py in {}",
            dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_model_dir_validates_both_nemotron_and_cohere_v2() {
        let tmp = tempfile::tempdir().unwrap();
        let nemo = tmp.path().join("nemo");
        fs::create_dir_all(nemo.join("nemo_mlx")).unwrap();
        fs::write(nemo.join("config.json"), b"{}").unwrap();
        assert!(check_model_dir(&nemo).is_err());
        fs::write(nemo.join("nemo_mlx/pipeline.py"), b"# ok").unwrap();
        assert!(check_model_dir(&nemo).is_ok());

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
        fs::write(cohere.join("processor_config.json"), b"{}").unwrap();
        assert!(check_model_dir(&cohere).is_ok());
    }
}
