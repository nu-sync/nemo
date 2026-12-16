//! Background buffered JSON-lines telemetry thread (`nemo-telemetry`).
//!
//! Callers enqueue structured events via a non-blocking channel so disk/stderr I/O
//! NEVER sits on the Stop-to-paste critical path. Events never contain audio or
//! transcript text.

use anyhow::{Context, Result};
use serde_json::{Map, Value};
use std::{
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// How loud a recording was, in whole numbers, so that the log can tell in what rooms Nemo is used.
#[derive(Debug, PartialEq, Eq)]
pub struct SoundLevels {
    /// 95th percentile of the 20 ms levels.
    pub voice_dbfs: i32,
    /// 10th percentile. In a recording without a pause this is soft speech, not the room.
    pub room_dbfs: i32,
    /// Time since a frame was last a quarter of the way from the room to the voice, or 6 dB over
    /// the room if that is more. A soft word ending counts as sound.
    pub quiet_before_stop_ms: u32,
}

impl SoundLevels {
    /// Measure at most the last minute of a 16 kHz recording. `None` under 20 ms.
    pub fn measure(samples_16k: &[f32]) -> Option<Self> {
        const FRAME: usize = 320;
        let recent = &samples_16k[samples_16k.len().saturating_sub(60 * 16_000)..];
        // The newest frame comes first.
        let levels: Vec<f32> = recent
            .rchunks_exact(FRAME)
            .map(|frame| {
                let power = frame.iter().map(|s| s * s).sum::<f32>() / FRAME as f32;
                10.0 * power.max(1e-12).log10()
            })
            .collect();
        let mut sorted = levels.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let last = sorted.len().checked_sub(1)?;
        let (voice, room) = (sorted[last * 95 / 100], sorted[last / 10]);
        let sound = room + ((voice - room) / 4.0).max(6.0);
        let quiet = levels.iter().position(|&level| level > sound);
        Some(Self {
            voice_dbfs: voice.round() as i32,
            room_dbfs: room.round() as i32,
            quiet_before_stop_ms: quiet.unwrap_or(levels.len()) as u32 * 20,
        })
    }
}

enum Msg {
    Event {
        unix_ms: u64,
        monotonic_ms: f64,
        session_id: Option<u32>,
        event: &'static str,
        fields: Value,
    },
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

#[derive(Clone)]
pub struct Telemetry {
    tx: mpsc::Sender<Msg>,
    started: Instant,
    handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl Telemetry {
    /// Start the persistent background buffered telemetry writer thread.
    ///
    /// Opens `log_path` in append mode with `0600` permissions if provided.
    pub fn start(
        log_path: Option<&Path>,
        mirror_stderr: bool,
        build_sha_prefix: Option<String>,
    ) -> Result<Self> {
        let file = match log_path {
            Some(path) => {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).with_context(|| {
                        format!("create telemetry parent dir {}", parent.display())
                    })?;
                }
                let f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .mode(0o600)
                    .open(path)
                    .with_context(|| format!("open telemetry log {}", path.display()))?;
                Some(BufWriter::with_capacity(16 * 1024, f))
            }
            None => None,
        };

        let (tx, rx) = mpsc::channel::<Msg>();
        let pid = std::process::id();
        let build = build_sha_prefix;
        let handle = thread::Builder::new()
            .name("nemo-telemetry".into())
            .spawn(move || run_writer(rx, file, mirror_stderr, pid, build))
            .context("spawn nemo-telemetry thread")?;

        Ok(Self {
            tx,
            started: Instant::now(),
            handle: Arc::new(Mutex::new(Some(handle))),
        })
    }

    /// Create an in-memory/null telemetry handle for lightweight unit tests.
    pub fn noop() -> Self {
        Self::start(None, false, None).expect("spawn noop telemetry thread")
    }

    /// Use the same process-local origin as the event envelope.
    pub fn offset_ms(&self, when: Instant) -> f64 {
        when.saturating_duration_since(self.started).as_secs_f64() * 1000.0
    }

    /// Non-blocking enqueue of a content-free structured telemetry event.
    pub fn emit(&self, session_id: Option<u32>, event: &'static str, fields: Value) {
        let msg = Msg::Event {
            unix_ms: unix_ms(),
            monotonic_ms: self.started.elapsed().as_secs_f64() * 1000.0,
            session_id,
            event,
            fields,
        };
        let _ = self.tx.send(msg);
    }

    /// Wait until all previously enqueued events have been flushed to disk.
    pub fn flush(&self) {
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        if self.tx.send(Msg::Flush(done_tx)).is_ok() {
            let _ = done_rx.recv();
        }
    }

    /// Flush buffered records and join the background telemetry thread cleanly.
    pub fn shutdown(&self) {
        let _ = self.tx.send(Msg::Shutdown);
        if let Ok(mut guard) = self.handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

fn run_writer(
    rx: mpsc::Receiver<Msg>,
    mut file: Option<BufWriter<fs::File>>,
    mirror_stderr: bool,
    pid: u32,
    build: Option<String>,
) {
    crate::set_thread_qos_utility();
    let mut stderr = mirror_stderr.then(|| BufWriter::new(io::stderr()));
    let mut line_buf: Vec<u8> = Vec::with_capacity(512);

    while let Ok(first) = rx.recv() {
        let mut shutdown = false;
        let mut flush_waiters = Vec::new();

        // Process the waking message and drain any burst before a single flush syscall.
        let mut current = Some(first);
        while let Some(msg) = current {
            match msg {
                Msg::Event {
                    unix_ms,
                    monotonic_ms,
                    session_id,
                    event,
                    fields,
                } => {
                    let obj = format_envelope(
                        unix_ms,
                        monotonic_ms,
                        pid,
                        build.as_deref(),
                        session_id,
                        event,
                        fields,
                    );
                    line_buf.clear();
                    if serde_json::to_writer(&mut line_buf, &obj).is_ok() {
                        line_buf.push(b'\n');
                        if let Some(f) = file.as_mut() {
                            let _ = f.write_all(&line_buf);
                        }
                        if let Some(err) = stderr.as_mut() {
                            let _ = err.write_all(&line_buf);
                        }
                    }
                }
                Msg::Flush(reply) => flush_waiters.push(reply),
                Msg::Shutdown => {
                    shutdown = true;
                    break;
                }
            }
            current = rx.try_recv().ok();
        }

        if let Some(f) = file.as_mut() {
            let _ = f.flush();
        }
        if let Some(err) = stderr.as_mut() {
            let _ = err.flush();
        }
        for reply in flush_waiters {
            let _ = reply.send(());
        }
        if shutdown {
            break;
        }
    }
}

fn format_envelope(
    unix_ms: u64,
    monotonic_ms: f64,
    pid: u32,
    build: Option<&str>,
    session_id: Option<u32>,
    event: &str,
    fields: Value,
) -> Value {
    let mut map = match fields {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    map.insert("event".into(), event.into());
    map.insert("ts".into(), rfc3339_utc(unix_ms).into());
    map.insert("version".into(), env!("CARGO_PKG_VERSION").into());
    map.insert("process_pid".into(), pid.into());
    map.insert("monotonic_ms".into(), monotonic_ms.into());
    if let Some(b) = build {
        map.insert("build".into(), b.into());
    }
    if let Some(sid) = session_id {
        map.insert("session_id".into(), sid.into());
    }
    Value::Object(map)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// RFC 3339 UTC timestamp with millisecond precision.
pub fn rfc3339_utc(unix_ms: u64) -> String {
    let (days, ms) = (unix_ms / 86_400_000, unix_ms % 86_400_000);
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1_000 % 60,
        ms % 1_000
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn buffered_writer_creates_0600_log_and_flushes_json_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("daemon.log");
        let tel = Telemetry::start(Some(&path), false, Some("deadbeef1234".into())).unwrap();
        tel.emit(
            Some(7),
            "delivery",
            serde_json::json!({
                "stop_to_dispatch_ms": 22.5,
                "outcome": "pasted",
            }),
        );
        tel.flush();
        tel.shutdown();

        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let content = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed["event"], "delivery");
        assert_eq!(parsed["session_id"], 7);
        assert_eq!(parsed["build"], "deadbeef1234");
        assert_eq!(parsed["stop_to_dispatch_ms"], 22.5);
    }

    fn tone(ms: usize, amplitude: f32) -> impl Iterator<Item = f32> {
        // A square wave, so that its level is its amplitude.
        (0..ms * 16).map(move |i| {
            if i / 20 % 2 == 0 {
                amplitude
            } else {
                -amplitude
            }
        })
    }

    #[test]
    fn sound_levels_tell_the_voice_the_room_and_the_pause_before_stop() {
        let measure = |pieces: &[(usize, f32)]| {
            let audio: Vec<f32> = pieces.iter().flat_map(|&(ms, a)| tone(ms, a)).collect();
            SoundLevels::measure(&audio)
        };
        let levels = |voice_dbfs, room_dbfs, quiet_before_stop_ms| {
            Some(SoundLevels {
                voice_dbfs,
                room_dbfs,
                quiet_before_stop_ms,
            })
        };
        // A room at -40 dBFS, above any level that the old rule called quiet.
        let (voice, room) = (0.1, 0.01);
        assert_eq!(
            measure(&[(3000, voice), (800, room)]),
            levels(-20, -40, 800)
        );
        assert_eq!(
            measure(&[(1000, voice), (800, room), (1000, voice)]),
            levels(-20, -40, 0)
        );
        // The soft end of a word is not a pause. Noise that rises by 5 dB is one.
        let (ending, louder_room) = (0.022, 0.0178);
        assert_eq!(
            measure(&[(2000, voice), (800, room), (200, ending), (100, room)]),
            levels(-20, -40, 100)
        );
        assert_eq!(
            measure(&[(2000, voice), (800, room), (200, louder_room), (100, room)]),
            levels(-20, -40, 1100)
        );
        // Digital silence has a level too, and a click of 20 ms counts as sound.
        assert_eq!(
            measure(&[(1000, voice), (500, 0.0), (20, voice), (100, 0.0)]),
            levels(-20, -120, 100)
        );
        // Only the last minute counts.
        assert_eq!(
            measure(&[(5000, 0.5), (59_000, voice), (10_000, room)]),
            levels(-20, -40, 10_000)
        );
        assert_eq!(measure(&[(100, room)]), levels(-40, -40, 100));
        assert_eq!(measure(&[(19, voice)]), None);
    }

    #[test]
    fn rfc3339_handles_leap_days() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(rfc3339_utc(951_782_400_000), "2000-02-29T00:00:00.000Z");
        assert_eq!(rfc3339_utc(1_798_761_599_000), "2026-12-31T23:59:59.000Z");
    }
}
