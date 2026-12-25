//! Persistent single-helper `nemo-engine` supervisor, binary UDS client, and
//! direct-from-worker delivery thread.
//!
//! Enforces:
//! - `Fast.tla`: `helpers <= 1` (`NoOverlap`), confirmed `killpg(SIGKILL)` + `wait()`
//!   reaping before process slot reuse (`Reap` / `NoPrematureIdle`), `NoCanceledPaste`,
//!   and `NoCanceledRetry`.
//! - `Offline.tla`: fail-closed `/usr/bin/sandbox-exec` Seatbelt confinement on child
//!   `nemo-engine` (`InferenceConfined`) and owner-only `0700`/`0600` UDS transport.
//! - Zero-poll readiness (`READY\n` over stdout pipe) + POSIX self-pipe `poll(2)`
//!   for immediate cancellation wakeups without spinning or spawning extra threads.
//! - Direct-from-worker clipboard + `CGEventPost(Cmd+V)` delivery on `FinalText`
//!   (ZERO AppKit runloop bounce, ZERO ephemeral thread spawns).
//! - macOS memory pressure (`memory_pressure.rs`): a zero-polling GCD source wakes the worker
//!   only when the system level changes. `Warn`/`Critical` unload an idle warm engine at once
//!   and defer (never interrupt) an unload while a dictation is in flight; calm `Normal`
//!   pressure lets the default idle timeout stretch to 20 minutes.

mod memory_pressure;

pub use memory_pressure::MemoryPressureLevel;

mod final_io;

use crate::{
    audio_clip::AudioClip,
    delivery::{
        DeliveryOutcome, DeliverySink, DeliveryTarget, LastDictation, deliver_audio,
        deliver_transcript_to,
    },
    engine_launcher::{EngineLauncher, LauncherEvent},
    engine_stderr::StderrTail,
    sandbox::{ENGINE_LOCAL_ONLY_PROFILE, LOCAL_ONLY_PROFILE},
    session::Session,
    telemetry::{SoundLevels, Telemetry},
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use memory_pressure::{MemoryPressureSource, PressureAction, PressureState, effective_idle_unload};
use nemo_protocol::{
    FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, FrameReader, Op, decode_draft_event,
    decode_final_text, write_audio_chunk_frame, write_audio_chunk_slices_frame, write_frame,
    write_stop_tail_slices_frame,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashSet, VecDeque},
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    os::fd::{AsRawFd, RawFd},
    os::unix::{
        fs::{OpenOptionsExt, PermissionsExt},
        net::UnixStream,
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tempfile::TempDir;

const READY_TIMEOUT: Duration = Duration::from_secs(120);
const FINAL_TIMEOUT: Duration = Duration::from_secs(60);
const CANCEL_ACK_TIMEOUT: Duration = Duration::from_millis(500);
const UNLOAD_GRACE: Duration = Duration::from_millis(500);
/// A `Prepare` for a numbered session counts as "about to dictate" for this long, so a memory
/// pressure unload never reaps an engine that was warmed for the recording that just started.
const PREPARE_IN_FLIGHT_GRACE: Duration = Duration::from_secs(10);
/// Fixed system PATH base for spawned engine helpers (never inherits caller's PATH or secrets).
pub const HELPER_SYSTEM_PATH: &str = "/nix/var/nix/profiles/default/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";

/// Build the fixed allowlist `PATH` for spawned engine helpers: standard user tool
/// directories (`$HOME/.local/bin`, `$HOME/.nix-profile/bin`, `$HOME/.cargo/bin`)
/// ahead of `HELPER_SYSTEM_PATH`, without inheriting the caller's `PATH`.
pub fn helper_path_for_home(home: Option<&std::ffi::OsStr>) -> std::ffi::OsString {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(10);
    if let Some(h) = home.filter(|h| !h.is_empty()) {
        let home_path = std::path::Path::new(h);
        dirs.push(home_path.join(".local/bin"));
        dirs.push(home_path.join(".nix-profile/bin"));
        dirs.push(home_path.join(".cargo/bin"));
    }
    for sys_dir in HELPER_SYSTEM_PATH.split(':') {
        dirs.push(PathBuf::from(sys_dir));
    }
    std::env::join_paths(dirs).unwrap_or_else(|_| std::ffi::OsString::from(HELPER_SYSTEM_PATH))
}

fn validated_python_override(raw: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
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

/// Verify a cached `uv` venv Python path is still an absolute executable inside a valid venv.
fn validated_cached_venv_python(path: &Path) -> bool {
    if validated_python_override(Some(path.as_os_str())).is_none() {
        return false;
    }
    path.parent()
        .and_then(Path::parent)
        .is_some_and(|venv_root| venv_root.join("pyvenv.cfg").is_file())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PythonCacheEntry {
    lock_key: String,
    python_path: PathBuf,
}

/// Resolution outcome for the offline locked `nemo-engine` Python environment.
#[derive(Debug, Clone)]
pub struct ResolvedEnginePython {
    pub path: Option<PathBuf>,
    pub cache_hit: bool,
    pub from_cache: bool,
    pub resolve_ms: f64,
    lock_key: Option<String>,
}

impl ResolvedEnginePython {
    /// uv's own environment for this engine, rather than a `NEMO_PYTHON` override.
    pub fn is_locked_environment(&self) -> bool {
        self.path.is_some() && self.lock_key.is_some()
    }
}

fn lock_cache_key(script_path: &Path, lock_path: &Path) -> Result<String> {
    let canonical_script = script_path
        .canonicalize()
        .unwrap_or_else(|_| script_path.to_path_buf());
    let lock_bytes = fs::read(lock_path)?;
    let uv_cache = std::env::var_os("UV_CACHE_DIR")
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut digest = Sha256::new();
    digest.update(canonical_script.to_string_lossy().as_bytes());
    digest.update([0]);
    digest.update(uv_cache.as_bytes());
    digest.update([0]);
    digest.update(&lock_bytes);
    Ok(digest
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn read_python_cache_file(cache_file: &Path) -> Option<PythonCacheEntry> {
    let raw = fs::read_to_string(cache_file).ok()?;
    serde_json::from_str(&raw).ok()
}

fn write_python_cache_file(cache_file: &Path, entry: &PythonCacheEntry) {
    let Some(parent) = cache_file.parent() else {
        return;
    };
    let _ = fs::create_dir_all(parent);
    let Ok(bytes) = serde_json::to_vec(entry) else {
        return;
    };
    let tmp = parent.join(format!(".engine-python-cache-{}.tmp", std::process::id()));
    let write_ok = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut f| f.write_all(&bytes));
    if write_ok.is_ok() {
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        if fs::rename(&tmp, cache_file).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

fn run_confined_uv(
    args: &[&std::ffi::OsStr],
    sandbox_profile: Option<&str>,
) -> Result<std::process::Output> {
    let mut cmd = if let Some(profile) = sandbox_profile {
        let mut c = Command::new("/usr/bin/sandbox-exec");
        c.arg("-p").arg(profile).arg("uv");
        c
    } else {
        Command::new("uv")
    };
    let home = std::env::var_os("HOME");
    let fixed_path = helper_path_for_home(home.as_deref());
    cmd.args(args)
        .env_clear()
        .env("PATH", fixed_path)
        .stdin(Stdio::null());
    if let Some(home) = home {
        cmd.env("HOME", home);
    }
    if let Some(cache) = std::env::var_os("UV_CACHE_DIR") {
        cmd.env("UV_CACHE_DIR", cache);
    }
    cmd.output().context("invoke offline uv")
}

/// Replace the locked packages of this copy of the engine with fresh ones from uv's cache.
/// `uv sync` alone skips packages that are listed as installed, even if files are damaged.
pub fn reinstall_locked_engine_packages(engine_cmd: &Path, sandbox_profile: Option<&str>) -> bool {
    let script = engine_cmd.with_file_name("nemo-engine.py");
    let mut args = [
        "sync",
        "--quiet",
        "--offline",
        "--locked",
        "--reinstall",
        "--script",
    ]
    .map(std::ffi::OsStr::new)
    .to_vec();
    args.push(script.as_os_str());
    run_confined_uv(&args, sandbox_profile).is_ok_and(|out| out.status.success())
}

/// Resolve and cache the pre-synced offline Python executable for `run-engine.sh`,
/// avoiding repeated `uv sync` + `uv python find` (~45–300 ms) on every engine spawn
/// while preserving `Offline.tla` / `Capture.tla` Seatbelt confinement and
/// `NEMO_PYTHON` overrides.
pub fn resolve_locked_engine_python(
    engine_cmd: &Path,
    cache_file: Option<&Path>,
    sandbox_profile: Option<&str>,
    in_memory: Option<&(String, PathBuf)>,
) -> ResolvedEnginePython {
    // 1. Explicit env override always wins.
    if let Some(py) = validated_python_override(std::env::var_os("NEMO_PYTHON").as_deref()) {
        return ResolvedEnginePython {
            path: Some(py),
            cache_hit: true,
            from_cache: false,
            resolve_ms: 0.0,
            lock_key: None,
        };
    }

    // 2. Only cache standard `run-engine.sh` paired with sibling `nemo-engine.py` + `.lock`.
    if engine_cmd.file_name().and_then(|s| s.to_str()) != Some("run-engine.sh") {
        return ResolvedEnginePython {
            path: None,
            cache_hit: false,
            from_cache: false,
            resolve_ms: 0.0,
            lock_key: None,
        };
    }
    let Some(dir) = engine_cmd.parent() else {
        return ResolvedEnginePython {
            path: None,
            cache_hit: false,
            from_cache: false,
            resolve_ms: 0.0,
            lock_key: None,
        };
    };
    let script_path = dir.join("nemo-engine.py");
    let lock_path = dir.join("nemo-engine.py.lock");
    if !script_path.is_file() || !lock_path.is_file() {
        return ResolvedEnginePython {
            path: None,
            cache_hit: false,
            from_cache: false,
            resolve_ms: 0.0,
            lock_key: None,
        };
    }

    let Ok(lock_key) = lock_cache_key(&script_path, &lock_path) else {
        return ResolvedEnginePython {
            path: None,
            cache_hit: false,
            from_cache: false,
            resolve_ms: 0.0,
            lock_key: None,
        };
    };

    // 3. Fast in-memory cache hit (e.g. post-idle respawn in the same daemon process).
    if let Some((cached_key, cached_py)) = in_memory
        && *cached_key == lock_key
        && validated_cached_venv_python(cached_py)
    {
        return ResolvedEnginePython {
            path: Some(cached_py.clone()),
            cache_hit: true,
            from_cache: true,
            resolve_ms: 0.0,
            lock_key: Some(lock_key),
        };
    }

    // 4. Persistent `0600` cache file hit (survives daemon restarts & CLI `transcribe`).
    if let Some(file) = cache_file
        && let Some(entry) = read_python_cache_file(file)
        && entry.lock_key == lock_key
        && validated_cached_venv_python(&entry.python_path)
    {
        return ResolvedEnginePython {
            path: Some(entry.python_path),
            cache_hit: true,
            from_cache: true,
            resolve_ms: 0.0,
            lock_key: Some(lock_key),
        };
    }

    // 5. Cache miss: run confined offline `uv sync` + `uv python find` once and persist.
    let started = Instant::now();
    let script_os = script_path.as_os_str();
    let sync_ok = run_confined_uv(
        &[
            std::ffi::OsStr::new("sync"),
            std::ffi::OsStr::new("--quiet"),
            std::ffi::OsStr::new("--offline"),
            std::ffi::OsStr::new("--locked"),
            std::ffi::OsStr::new("--script"),
            script_os,
        ],
        sandbox_profile,
    )
    .is_ok_and(|out| out.status.success());

    if !sync_ok {
        return ResolvedEnginePython {
            path: None,
            cache_hit: false,
            from_cache: false,
            resolve_ms: started.elapsed().as_secs_f64() * 1000.0,
            lock_key: Some(lock_key),
        };
    }

    let resolved = run_confined_uv(
        &[
            std::ffi::OsStr::new("python"),
            std::ffi::OsStr::new("find"),
            std::ffi::OsStr::new("--offline"),
            std::ffi::OsStr::new("--script"),
            script_os,
        ],
        sandbox_profile,
    )
    .ok()
    .filter(|out| out.status.success())
    .and_then(|out| {
        let raw = String::from_utf8(out.stdout).ok()?;
        let trimmed = raw.trim();
        let path = PathBuf::from(trimmed);
        validated_cached_venv_python(&path).then_some(path)
    });

    let resolve_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref py) = resolved
        && let Some(file) = cache_file
    {
        write_python_cache_file(
            file,
            &PythonCacheEntry {
                lock_key: lock_key.clone(),
                python_path: py.clone(),
            },
        );
    }

    ResolvedEnginePython {
        path: resolved,
        cache_hit: false,
        from_cache: false,
        resolve_ms,
        lock_key: Some(lock_key),
    }
}

#[derive(Clone, Debug)]
pub struct EngineWorkerConfig {
    pub engine_cmd: PathBuf,
    pub model_dir: PathBuf,
    pub shared_socket_path: Option<PathBuf>,
    pub sandbox: bool,
    pub extra_env: Vec<(String, String)>,
    pub idle_unload: Duration,
    pub remove_trailing_period: bool,
    pub paste_enabled: bool,
    pub clean_transcript: bool,
}

#[derive(Debug)]
pub enum EngineCmd {
    /// Warm / pre-spawn `nemo-engine` ahead of or overlapping with recording startup.
    Prepare {
        session_id: Option<u32>,
        canceled: Arc<AtomicBool>,
    },
    /// Stream a 50 ms 16 kHz mono delta over the persistent `0600` UDS socket.
    AudioChunk {
        session_id: u32,
        sample_offset: u64,
        samples: Vec<f32>,
        want_draft: bool,
        canceled: Arc<AtomicBool>,
    },
    /// Finalize recording via `STOP_TAIL` -> `FINAL_TEXT` and deliver directly from worker.
    StopTail {
        session_id: u32,
        total_samples: u64,
        crc32: u32,
        tail: Vec<f32>,
        full_16k: Vec<f32>,
        canceled: Arc<AtomicBool>,
        stopped_at: Instant,
        audio_finalize_ms: f64,
        audio_seconds: f64,
        dropped_frames: u64,
    },
    /// Zero-copy variant of [`Self::StopTail`] where the unsent tail is sliced directly from
    /// `&full_16k[tail_offset..]` and `full_16k` is recycled back into `recycle_pool` after use.
    StopTailSliced {
        context: Arc<Session>,
        session_id: u32,
        total_samples: u64,
        crc32: u32,
        tail_offset: usize,
        full_16k: Vec<f32>,
        recycle_pool: Option<Arc<Mutex<Option<Vec<f32>>>>>,
        canceled: Arc<AtomicBool>,
        stopped_at: Instant,
        audio_finalize_ms: f64,
        audio_seconds: f64,
        dropped_frames: u64,
    },
    /// Retire the preview without asking the model for a final transcript.
    DeliverClip {
        context: Arc<Session>,
        clip: AudioClip,
        audio_finalize_ms: f64,
        dropped_frames: u64,
    },
    /// Cancel a session cleanly (`Op::Cancel` + `Op::Ack` when idle, or reap if wedged).
    CancelSession { session_id: u32 },
    /// Discard engine-side streamed buffer after local silence or stream error (no cancel event).
    DiscardSession { session_id: u32 },
    /// Update paste toggle at runtime.
    SetPasteEnabled(bool),
    /// Update trailing period formatting at runtime.
    SetRemoveTrailingPeriod(bool),
    /// Update Clean Mode (`FLAG_CLEAN_MODE`) at runtime with zero engine restart.
    SetCleanTranscript(bool),
    /// Update idle auto-unload timeout at runtime.
    SetIdleUnload(Duration),
    /// Update model directory after Setup & Repair prepares weights.
    SetModelDir(PathBuf),
    /// Explicitly unload engine and confirm reap.
    Unload,
    /// macOS memory pressure changed level (sent by the GCD source, or by tests).
    MemoryPressure(MemoryPressureLevel),
    /// Graceful shutdown + confirmed reap.
    Shutdown,
}

#[derive(Debug)]
pub enum EngineEvent {
    Loaded {
        load_ms: f64,
    },
    Unloaded {
        reason: &'static str,
    },
    Draft {
        session_id: u32,
        revision: u32,
        text: String,
    },
    Delivered {
        session_id: u32,
        outcome: DeliveryOutcome,
        dispatched_at: Instant,
        stop_to_dispatch_ms: f64,
        audio_finalize_ms: f64,
        ipc_and_engine_ms: f64,
        delivery_ms: f64,
        metrics: FinalMetrics,
    },
    SessionCanceled {
        session_id: u32,
        engine_reaped: bool,
    },
    SessionFailed {
        delivery: bool,
        /// The engine never became ready, so trying again may not help.
        startup: bool,
        session_id: u32,
        error: String,
    },
    PrepareFailed {
        error: String,
    },
}

fn create_nonblocking_pipe() -> Result<(RawFd, RawFd)> {
    let mut fds = [0 as libc::c_int; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error()).context("create engine wake pipe");
    }
    for &fd in &fds {
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            let fd_flags = libc::fcntl(fd, libc::F_GETFD);
            libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
        }
    }
    Ok((fds[0], fds[1]))
}

/// Self-pipe wakeup primitive (`pipe(2)`) so cancellation interrupts `poll(2)` immediately
/// without polling loops or extra threads.
struct WakePipe {
    read_fd: RawFd,
    write_fd: RawFd,
}

impl WakePipe {
    fn new() -> Result<Self> {
        let (read_fd, write_fd) = create_nonblocking_pipe()?;
        Ok(Self { read_fd, write_fd })
    }

    fn wake(&self) {
        let byte: u8 = 1;
        loop {
            let rc = unsafe { libc::write(self.write_fd, (&byte as *const u8).cast(), 1) };
            if rc < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
    }

    fn drain(&self) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { libc::read(self.read_fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if n == 0 {
                break;
            }
        }
    }
}

impl Drop for WakePipe {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.read_fd);
            libc::close(self.write_fd);
        }
    }
}

/// Write-half of the coalesced command wakeup self-pipe shared across `EngineWorkerHandle`s.
///
/// Separate from `WakePipe` (cancellation) so command sends never wake `poll_fd_or_cancel`,
/// and dropping the last `EngineWorkerHandle` closes `write_fd` (`POLLHUP` on `read_fd`).
struct CmdWakeSender {
    write_fd: RawFd,
    pending: Arc<AtomicBool>,
}

impl CmdWakeSender {
    fn notify(&self) {
        // `SeqCst` RMW pairs with `CmdWakeReceiver::drain_and_arm`'s `swap(false, SeqCst)`:
        // if a sender observes `pending == true` and skips `write(2)`, its preceding
        // `mpsc::Sender::send` formally synchronizes-with and happens-before `rx.try_recv()`.
        if !self.pending.swap(true, Ordering::SeqCst) {
            let byte: u8 = 1;
            loop {
                let rc = unsafe { libc::write(self.write_fd, (&byte as *const u8).cast(), 1) };
                if rc < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
        }
    }
}

impl Drop for CmdWakeSender {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.write_fd);
        }
    }
}

/// Read-half of the coalesced command wakeup self-pipe owned exclusively by `nemo-engine-worker`.
struct CmdWakeReceiver {
    read_fd: RawFd,
    pending: Arc<AtomicBool>,
}

impl CmdWakeReceiver {
    fn drain_and_arm(&self) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { libc::read(self.read_fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if n == 0 {
                break;
            }
        }
        // Clear `pending` *after* draining pipe bytes and *before* checking `rx.try_recv()`
        // using an Acquire-Release `SeqCst` RMW (`swap`) so it reads from the release
        // sequence of any sender's `swap(true, SeqCst)`: every sender that observed `true`
        // and skipped `write(2)` formally happens-before `rx.try_recv()`, and any sender
        // after this swap observes `false` and writes 1 byte after the drain, waking `poll(2)`.
        let _ = self.pending.swap(false, Ordering::SeqCst);
    }

    #[inline]
    fn read_fd(&self) -> RawFd {
        self.read_fd
    }
}

impl Drop for CmdWakeReceiver {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.read_fd);
        }
    }
}

fn create_cmd_wake_pair() -> Result<(CmdWakeSender, CmdWakeReceiver)> {
    let (read_fd, write_fd) = create_nonblocking_pipe()?;
    let pending = Arc::new(AtomicBool::new(false));
    Ok((
        CmdWakeSender {
            write_fd,
            pending: Arc::clone(&pending),
        },
        CmdWakeReceiver { read_fd, pending },
    ))
}

/// Cloneable handle to send commands or immediate cancellation wakeups to `EngineWorker`.
#[derive(Clone)]
pub struct EngineWorkerHandle {
    // Field drop order matters: `tx` drops before `cmd_wake`, so when the last handle drops,
    // `rx` is already disconnected by the time `cmd_wake`'s `write_fd` closes (`POLLHUP`).
    tx: mpsc::Sender<EngineCmd>,
    cmd_wake: Arc<CmdWakeSender>,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
}

impl EngineWorkerHandle {
    /// Local capture diagnostic. No engine, helper, delivery or file writer.
    #[cfg(feature = "native-capture")]
    pub(crate) fn probe_sink() -> Result<(Self, mpsc::Receiver<EngineCmd>, impl Send)> {
        let (tx, rx) = mpsc::channel();
        let (writer, reader) = create_cmd_wake_pair()?;
        Ok((
            Self {
                tx,
                cmd_wake: Arc::new(writer),
                wake: Arc::new(WakePipe::new()?),
                shutting_down: Arc::new(AtomicBool::new(false)),
                active_helpers: Arc::new(AtomicUsize::new(0)),
                engine_pid: Arc::new(AtomicU32::new(0)),
            },
            rx,
            reader,
        ))
    }

    pub fn send(&self, cmd: EngineCmd) {
        if self.tx.send(cmd).is_ok() {
            self.cmd_wake.notify();
        }
    }

    /// Report a system memory pressure transition. The macOS listener calls this; tests and
    /// diagnostics may inject any level.
    pub fn notify_memory_pressure(&self, level: MemoryPressureLevel) {
        self.send(EngineCmd::MemoryPressure(level));
    }

    /// Wake the engine worker immediately if it is blocked inside `poll(2)` on READY or UDS.
    pub fn wake_cancel(&self) {
        self.wake.wake();
    }

    /// Number of currently live helper processes (`Fast.tla`: always 0 or 1).
    pub fn active_helpers(&self) -> usize {
        self.active_helpers.load(Ordering::Acquire)
    }

    /// PID of the currently running helper process, if any.
    pub fn engine_pid(&self) -> Option<u32> {
        let pid = self.engine_pid.load(Ordering::Acquire);
        (pid != 0).then_some(pid)
    }
}

/// Owns the persistent `nemo-engine-worker` thread and reaps its child on `Drop`.
pub struct EngineWorker {
    handle: EngineWorkerHandle,
    join: Option<JoinHandle<()>>,
    /// Kernel memory-pressure source. Dropped first on shutdown so no event outlives the worker.
    memory_pressure: Option<MemoryPressureSource>,
}

/// Where the worker's memory pressure levels come from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PressureFeed {
    /// The real macOS dispatch source.
    System,
    /// Only levels sent through `EngineWorkerHandle::notify_memory_pressure` (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    Injected,
}

impl EngineWorker {
    pub fn spawn(
        cfg: EngineWorkerConfig,
        delivery_sink: Arc<dyn DeliverySink>,
        last_dictation: LastDictation,
        telemetry: Telemetry,
        on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
    ) -> Result<Self> {
        Self::spawn_with_launcher(
            cfg,
            None,
            delivery_sink,
            last_dictation,
            telemetry,
            on_event,
        )
    }

    pub fn spawn_with_launcher(
        cfg: EngineWorkerConfig,
        launcher: Option<EngineLauncher>,
        delivery_sink: Arc<dyn DeliverySink>,
        last_dictation: LastDictation,
        telemetry: Telemetry,
        on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
    ) -> Result<Self> {
        Self::spawn_with_launcher_and_python_cache(
            cfg,
            launcher,
            None,
            delivery_sink,
            last_dictation,
            telemetry,
            on_event,
        )
    }

    pub fn spawn_with_launcher_and_python_cache(
        cfg: EngineWorkerConfig,
        launcher: Option<EngineLauncher>,
        python_cache_file: Option<PathBuf>,
        delivery_sink: Arc<dyn DeliverySink>,
        last_dictation: LastDictation,
        telemetry: Telemetry,
        on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
    ) -> Result<Self> {
        Self::spawn_with_pressure_feed(
            cfg,
            launcher,
            python_cache_file,
            delivery_sink,
            last_dictation,
            telemetry,
            on_event,
            PressureFeed::System,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_with_pressure_feed(
        cfg: EngineWorkerConfig,
        launcher: Option<EngineLauncher>,
        python_cache_file: Option<PathBuf>,
        delivery_sink: Arc<dyn DeliverySink>,
        last_dictation: LastDictation,
        telemetry: Telemetry,
        on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
        feed: PressureFeed,
    ) -> Result<Self> {
        let initial_pressure = match feed {
            PressureFeed::System => memory_pressure::current_level(),
            PressureFeed::Injected => MemoryPressureLevel::Normal,
        };
        let (tx, rx) = mpsc::channel();
        let (cmd_wake_tx, cmd_wake_rx) = create_cmd_wake_pair()?;
        let wake = Arc::new(WakePipe::new()?);
        let shutting_down = Arc::new(AtomicBool::new(false));
        let active_helpers = Arc::new(AtomicUsize::new(0));
        let engine_pid = Arc::new(AtomicU32::new(0));

        let handle = EngineWorkerHandle {
            tx,
            cmd_wake: Arc::new(cmd_wake_tx),
            wake: Arc::clone(&wake),
            shutting_down: Arc::clone(&shutting_down),
            active_helpers: Arc::clone(&active_helpers),
            engine_pid: Arc::clone(&engine_pid),
        };

        let join = thread::Builder::new()
            .name("nemo-engine-worker".into())
            .spawn(move || {
                run_engine_worker(
                    cfg,
                    launcher,
                    python_cache_file,
                    rx,
                    cmd_wake_rx,
                    wake,
                    shutting_down,
                    active_helpers,
                    engine_pid,
                    delivery_sink,
                    last_dictation,
                    telemetry,
                    on_event,
                    initial_pressure,
                );
            })
            .context("spawn nemo-engine-worker")?;

        // Best effort: without the source the worker simply keeps its idle-timeout behavior.
        let memory_pressure = (feed == PressureFeed::System)
            .then(|| {
                let pressure_handle = handle.clone();
                MemoryPressureSource::start(Arc::new(move |level| {
                    pressure_handle.notify_memory_pressure(level);
                }))
            })
            .flatten();

        Ok(Self {
            handle,
            join: Some(join),
            memory_pressure,
        })
    }

    pub fn handle(&self) -> EngineWorkerHandle {
        self.handle.clone()
    }

    pub fn shutdown(&mut self) {
        // Cancel the kernel source first so no pressure event races worker teardown.
        self.memory_pressure.take();
        self.handle.shutting_down.store(true, Ordering::Release);
        self.handle.wake_cancel();
        self.handle.send(EngineCmd::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for EngineWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum LiveEngineChild {
    Direct(Child),
    Launched,
}

struct LiveEngine {
    python: ResolvedEnginePython,
    _run_dir: TempDir,
    sock_path: PathBuf,
    child: LiveEngineChild,
    stream: UnixStream,
    reader: FrameReader,
}

enum PollResult {
    Readable,
    Canceled,
    TimedOut,
}

fn poll_fd_or_cancel(
    target_fd: RawFd,
    wake: &WakePipe,
    canceled: &AtomicBool,
    shutting_down: &AtomicBool,
    deadline: Instant,
) -> Result<PollResult> {
    poll_io_or_cancel(
        target_fd,
        libc::POLLIN,
        wake,
        canceled,
        shutting_down,
        deadline,
    )
}

fn poll_io_or_cancel(
    target_fd: RawFd,
    events: i16,
    wake: &WakePipe,
    canceled: &AtomicBool,
    shutting_down: &AtomicBool,
    deadline: Instant,
) -> Result<PollResult> {
    loop {
        if canceled.load(Ordering::Acquire) || shutting_down.load(Ordering::Acquire) {
            wake.drain();
            return Ok(PollResult::Canceled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(PollResult::TimedOut);
        }
        let rem_ms = deadline
            .duration_since(now)
            .as_millis()
            .clamp(1, i32::MAX as u128) as libc::c_int;
        let mut fds = [
            libc::pollfd {
                fd: target_fd,
                events,
                revents: 0,
            },
            libc::pollfd {
                fd: wake.read_fd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, rem_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err).context("poll target_fd / wake_pipe");
        }
        if rc == 0 {
            return Ok(PollResult::TimedOut);
        }
        if fds[1].revents & libc::POLLIN != 0 {
            wake.drain();
            if canceled.load(Ordering::Acquire) || shutting_down.load(Ordering::Acquire) {
                return Ok(PollResult::Canceled);
            }
        }
        if fds[0].revents & (events | libc::POLLHUP | libc::POLLERR) != 0 {
            return Ok(PollResult::Readable);
        }
    }
}

/// Direct Python execution parameters bypassing `env` + `bash` + `run-engine.sh`
/// when `engine_cmd` is `run-engine.sh` paired with sibling `nemo-engine.py` and a
/// validated pre-resolved Python binary is available.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectPythonExec {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
}

/// Return true when the host CPU is Apple M5 or newer (Metal 4 NAX hardware).
fn host_supports_m5_nax() -> bool {
    let mut buf = [0u8; 128];
    let mut len = buf.len();
    let name = b"machdep.cpu.brand_string\0";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr().cast(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return false;
    }
    let brand = String::from_utf8_lossy(&buf[..len.saturating_sub(1)]);
    brand.contains("Apple M5") || brand.contains("Apple M6") || brand.contains("Apple M7")
}

fn has_w8a8_cache_in(cache_dir: &Path) -> bool {
    fs::read_dir(cache_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let p = e.path();
            p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
        })
}

fn has_nonempty_vocabulary_file(extra_env: &[(String, String)]) -> bool {
    let vocab_env = crate::paths::engine_vocabulary_env(extra_env);
    let path = vocab_env
        .into_iter()
        .find(|(k, _)| k == "NEMO_VOCABULARY_PATH")
        .map(|(_, v)| PathBuf::from(v))
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join("Library/Application Support/Nemo/vocabulary.txt"))
        });
    let Some(p) = path else {
        return false;
    };
    fs::read_to_string(p).is_ok_and(|content| {
        content.lines().any(|line| {
            let t = line.trim();
            !t.is_empty() && !t.starts_with('#')
        })
    })
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

fn sibling_metal_engine_bin(engine_cmd: &Path) -> Option<PathBuf> {
    // Inside `Nemo.app/Contents/Resources/engine/run-engine.sh` -> `../../MacOS/nemo-metal-engine`
    let bundled = engine_cmd
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(|contents| contents.join("MacOS/nemo-metal-engine"));
    if let Some(p) = bundled
        && is_executable_file(&p)
    {
        return Some(p);
    }
    let next_to_exe = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|d| d.join("nemo-metal-engine")));
    if let Some(p) = next_to_exe
        && is_executable_file(&p)
    {
        return Some(p);
    }
    None
}

/// Resolve the native Rust + Metal 4 NAX engine binary (`nemo-metal-engine`) when
/// running on Apple M5+, the pre-quantized `w8a8` cache exists, no custom
/// `vocabulary.txt` entries are configured, and `NEMO_ENGINE_BACKEND` is not `"python"`.
pub fn resolve_metal_engine_exec(
    engine_cmd: &Path,
    extra_env: &[(String, String)],
) -> Option<PathBuf> {
    let backend_override = extra_env
        .iter()
        .rev()
        .find(|(k, _)| k == "NEMO_ENGINE_BACKEND")
        .map(|(_, v)| v.clone())
        .or_else(|| std::env::var("NEMO_ENGINE_BACKEND").ok());
    let cache_dir = std::env::var_os("NEMO_COHERE_W8A8_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join("Library/Caches/Nemo/cohere-v2-quant-cache"))
        })?;
    resolve_metal_engine_exec_with(
        engine_cmd,
        backend_override.as_deref(),
        host_supports_m5_nax(),
        &cache_dir,
        has_nonempty_vocabulary_file(extra_env),
        sibling_metal_engine_bin(engine_cmd),
    )
}

fn resolve_metal_engine_exec_with(
    engine_cmd: &Path,
    backend_override: Option<&str>,
    m5_nax: bool,
    cache_dir: &Path,
    has_vocab: bool,
    metal_bin: Option<PathBuf>,
) -> Option<PathBuf> {
    if engine_cmd.file_name().and_then(|s| s.to_str()) != Some("run-engine.sh") {
        return None;
    }
    if backend_override.is_some_and(|v| v.eq_ignore_ascii_case("python")) {
        return None;
    }
    if !m5_nax || has_vocab || !has_w8a8_cache_in(cache_dir) {
        return None;
    }
    metal_bin.filter(|p| is_executable_file(p))
}

/// Resolve direct `python3 -B <nemo-engine.py>` invocation when `engine_cmd` is
/// `run-engine.sh` alongside `nemo-engine.py` and a validated Python executable is known.
pub fn resolve_direct_python_exec(
    engine_cmd: &Path,
    resolved_python: Option<&Path>,
) -> Option<DirectPythonExec> {
    if engine_cmd.file_name().and_then(|s| s.to_str()) != Some("run-engine.sh") {
        return None;
    }
    let py = validated_python_override(std::env::var_os("NEMO_PYTHON").as_deref())
        .or_else(|| resolved_python.and_then(|p| validated_python_override(Some(p.as_os_str()))))?;
    let script_path = engine_cmd.parent()?.join("nemo-engine.py");
    if !script_path.is_file() {
        return None;
    }
    let canonical_script = script_path.canonicalize().unwrap_or(script_path);
    Some(DirectPythonExec {
        program: py,
        prefix_args: vec![
            "-B".to_owned(),
            canonical_script.to_string_lossy().into_owned(),
        ],
    })
}

/// Build the minimal allowlisted environment passed to `nemo-engine`.
///
/// When `direct_python` is true, also injects the static offline/MLX env vars normally
/// exported by `run-engine.sh` (honoring any explicit override in `cfg.extra_env`).
fn build_engine_env(
    cfg: &EngineWorkerConfig,
    resolved_python: Option<&Path>,
    direct_python: bool,
) -> Vec<(String, String)> {
    let home = std::env::var_os("HOME");
    let fixed_path = helper_path_for_home(home.as_deref())
        .to_string_lossy()
        .into_owned();
    let mut env = vec![("PATH".into(), fixed_path)];
    if let Some(home) = home {
        env.push(("HOME".into(), home.to_string_lossy().into_owned()));
    }
    if let Some(cache) = std::env::var_os("UV_CACHE_DIR") {
        env.push(("UV_CACHE_DIR".into(), cache.to_string_lossy().into_owned()));
    }
    if let Some(py) = validated_python_override(std::env::var_os("NEMO_PYTHON").as_deref()) {
        env.push(("NEMO_PYTHON".into(), py.to_string_lossy().into_owned()));
    } else if let Some(py) =
        resolved_python.and_then(|p| validated_python_override(Some(p.as_os_str())))
    {
        env.push(("NEMO_PYTHON".into(), py.to_string_lossy().into_owned()));
    }
    if direct_python {
        env.push(("HF_HUB_OFFLINE".into(), "1".into()));
        env.push(("TRANSFORMERS_OFFLINE".into(), "1".into()));
        env.push(("PYTHONDONTWRITEBYTECODE".into(), "1".into()));
        if !cfg
            .extra_env
            .iter()
            .any(|(k, _)| k == "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS")
        {
            env.push((
                "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS".into(),
                "1000".into(),
            ));
        }
    }
    // The engine runs with a cleared environment: hand it the personal-vocabulary path
    // (inside the data directory, never `$HOME`, when `NEMO_DATA_DIR` isolates a run).
    env.extend(crate::paths::engine_vocabulary_env(&cfg.extra_env));
    for (k, v) in &cfg.extra_env {
        env.push((k.clone(), v.clone()));
    }
    env
}

/// Construct the spawned `nemo-engine` command with `env_clear()`, a minimal fixed
/// allowlist (`PATH` covering standard `uv`/Homebrew/Nix/system dirs, `HOME`,
/// `UV_CACHE_DIR`, and validated absolute executable `NEMO_PYTHON`), optional
/// explicit `extra_env`, and fail-closed Seatbelt confinement when `cfg.sandbox` is enabled.
///
/// Never inherits the parent process's `PATH`, tokens, or secrets.
pub fn build_engine_command(cfg: &EngineWorkerConfig, sock_path: &Path) -> Command {
    build_engine_command_with_python(cfg, sock_path, None)
}

/// Same as [`build_engine_command`], optionally injecting a pre-resolved, lockfile-verified
/// Python executable to exec `python3 -B nemo-engine.py` directly (skipping `env`/`bash`/`run-engine.sh`).
pub fn build_engine_command_with_python(
    cfg: &EngineWorkerConfig,
    sock_path: &Path,
    resolved_python: Option<&Path>,
) -> Command {
    let metal_bin = resolve_metal_engine_exec(&cfg.engine_cmd, &cfg.extra_env);
    let direct = if metal_bin.is_none() {
        resolve_direct_python_exec(&cfg.engine_cmd, resolved_python)
    } else {
        None
    };
    let mut cmd = if cfg.sandbox {
        let mut c = Command::new("/usr/bin/sandbox-exec");
        c.arg("-p").arg(ENGINE_LOCAL_ONLY_PROFILE);
        if let Some(ref bin) = metal_bin {
            c.arg(bin);
        } else if let Some(ref exec) = direct {
            c.arg(&exec.program).args(&exec.prefix_args);
        } else {
            c.arg(&cfg.engine_cmd);
        }
        c
    } else if let Some(ref bin) = metal_bin {
        Command::new(bin)
    } else if let Some(ref exec) = direct {
        let mut c = Command::new(&exec.program);
        c.args(&exec.prefix_args);
        c
    } else {
        Command::new(&cfg.engine_cmd)
    };
    cmd.arg("--model-dir")
        .arg(&cfg.model_dir)
        .arg("--socket")
        .arg(sock_path);
    if let Some(ref shared) = cfg.shared_socket_path {
        cmd.arg("--shared-socket").arg(shared);
    }
    cmd.env_clear();
    for (k, v) in build_engine_env(cfg, resolved_python, direct.is_some()) {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .process_group(0);
    cmd
}
/// Confirmed process-group kill + `wait()` reaping (`Fast.tla`: `Reap`).
fn reap_child(child: &mut Child) -> Option<std::process::ExitStatus> {
    let pid = child.id() as libc::pid_t;
    if pid > 0 {
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
    }
    child.wait().ok()
}

struct EngineSupervisor {
    cfg: EngineWorkerConfig,
    launcher: Option<EngineLauncher>,
    python_cache_file: Option<PathBuf>,
    cached_python: Option<(String, PathBuf)>,
    live: Option<LiveEngine>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
}

#[derive(Clone, Copy, Debug)]
struct SpawnTelemetry {
    load_ms: f64,
    python_cache_hit: bool,
    python_resolve_ms: f64,
    spawn_to_ready_ms: f64,
    uds_connect_ms: f64,
}

enum SpawnOutcome {
    Ready(SpawnTelemetry),
    Canceled,
}

impl EngineSupervisor {
    fn new(
        cfg: EngineWorkerConfig,
        launcher: Option<EngineLauncher>,
        python_cache_file: Option<PathBuf>,
        active_helpers: Arc<AtomicUsize>,
        engine_pid: Arc<AtomicU32>,
        wake: Arc<WakePipe>,
        shutting_down: Arc<AtomicBool>,
    ) -> Self {
        Self {
            cfg,
            launcher,
            python_cache_file,
            cached_python: None,
            live: None,
            active_helpers,
            engine_pid,
            wake,
            shutting_down,
        }
    }

    fn is_loaded(&self) -> bool {
        self.live.is_some()
    }

    fn ensure_loaded(&mut self, canceled: &AtomicBool) -> Result<Option<SpawnOutcome>> {
        if self.live.is_some() {
            return Ok(None);
        }
        Ok(Some(self.spawn_engine(canceled)?))
    }

    fn invalidate_python_cache(&mut self) {
        self.cached_python = None;
        if let Some(ref file) = self.python_cache_file {
            let _ = fs::remove_file(file);
        }
    }

    fn uv_sandbox_profile(&self) -> Option<&'static str> {
        if !self.cfg.sandbox {
            None
        } else if self.launcher.is_some() {
            // Live daemon is already confined under `LOCAL_ONLY_PROFILE`; matching profile avoids
            // macOS Seatbelt cross-profile nested `sandbox_apply` EPERM while `EngineLauncher`
            // spawns `nemo-engine` under `ENGINE_LOCAL_ONLY_PROFILE` (`(deny device-microphone)`).
            Some(LOCAL_ONLY_PROFILE)
        } else {
            Some(ENGINE_LOCAL_ONLY_PROFILE)
        }
    }

    fn spawn_engine(&mut self, canceled: &AtomicBool) -> Result<SpawnOutcome> {
        let uv_profile = self.uv_sandbox_profile();
        let resolved = resolve_locked_engine_python(
            &self.cfg.engine_cmd,
            self.python_cache_file.as_deref(),
            uv_profile,
            self.cached_python.as_ref(),
        );
        if let (Some(key), Some(py)) = (&resolved.lock_key, &resolved.path) {
            self.cached_python = Some((key.clone(), py.clone()));
        }

        match self.spawn_engine_attempt(canceled, &resolved, None) {
            Ok(outcome) => Ok(outcome),
            Err(_err)
                if resolved.from_cache
                    && !canceled.load(Ordering::Acquire)
                    && !self.shutting_down.load(Ordering::Acquire) =>
            {
                // Self-heal if a cached venv was externally cleaned: clear cache and re-sync via uv.
                self.invalidate_python_cache();
                let fresh = resolve_locked_engine_python(
                    &self.cfg.engine_cmd,
                    self.python_cache_file.as_deref(),
                    uv_profile,
                    None,
                );
                if let (Some(key), Some(py)) = (&fresh.lock_key, &fresh.path) {
                    self.cached_python = Some((key.clone(), py.clone()));
                }
                self.spawn_engine_attempt(canceled, &fresh, None)
            }
            Err(err) => Err(err),
        }
    }

    fn spawn_engine_attempt(
        &mut self,
        canceled: &AtomicBool,
        resolved: &ResolvedEnginePython,
        final_deadline: Option<Instant>,
    ) -> Result<SpawnOutcome> {
        // `Fast.tla` `NoOverlap`: never spawn while any helper slot is occupied.
        ensure!(
            self.live.is_none() && self.active_helpers.load(Ordering::Acquire) == 0,
            "Fast.tla invariant violation: attempted to spawn helper while helpers > 0"
        );
        if canceled.load(Ordering::Acquire) || self.shutting_down.load(Ordering::Acquire) {
            return Ok(SpawnOutcome::Canceled);
        }

        let started = Instant::now();
        let run_dir = tempfile::Builder::new()
            .prefix("nemo-engine-")
            .tempdir()
            .context("create engine run dir")?;
        fs::set_permissions(run_dir.path(), fs::Permissions::from_mode(0o700))
            .context("chmod 0700 engine run dir")?;
        let sock_path = run_dir.path().join("engine.sock");

        if final_deadline.is_some_and(|end| Instant::now() >= end) {
            return Err(io::Error::from(io::ErrorKind::TimedOut))
                .context("finalization deadline expired before restart");
        }
        let child_handle = if let Some(launcher) = self.launcher.as_mut() {
            let metal_bin = resolve_metal_engine_exec(&self.cfg.engine_cmd, &self.cfg.extra_env);
            let direct = if metal_bin.is_none() {
                resolve_direct_python_exec(&self.cfg.engine_cmd, resolved.path.as_deref())
            } else {
                None
            };
            let env = build_engine_env(&self.cfg, resolved.path.as_deref(), direct.is_some());
            if let Some(ref bin) = metal_bin {
                launcher.send_spawn_with_shared_socket(
                    bin,
                    &[],
                    &self.cfg.model_dir,
                    &sock_path,
                    self.cfg.shared_socket_path.as_deref(),
                    &env,
                )?;
            } else if let Some(ref exec) = direct {
                launcher.send_spawn_with_shared_socket(
                    &exec.program,
                    &exec.prefix_args,
                    &self.cfg.model_dir,
                    &sock_path,
                    self.cfg.shared_socket_path.as_deref(),
                    &env,
                )?;
            } else {
                launcher.send_spawn_with_shared_socket(
                    &self.cfg.engine_cmd,
                    &[],
                    &self.cfg.model_dir,
                    &sock_path,
                    self.cfg.shared_socket_path.as_deref(),
                    &env,
                )?;
            }

            let deadline = final_deadline.unwrap_or_else(|| Instant::now() + READY_TIMEOUT);
            let mut spawned_counted = false;
            let ready_res: Result<bool> = loop {
                if !launcher.has_buffered_line() {
                    match poll_fd_or_cancel(
                        launcher.stdout_fd(),
                        &self.wake,
                        canceled,
                        &self.shutting_down,
                        deadline,
                    ) {
                        Ok(PollResult::Canceled) => break Ok(false),
                        Ok(PollResult::TimedOut) => {
                            break Err(io::Error::from(io::ErrorKind::TimedOut))
                                .context("nemo-engine timed out waiting for READY");
                        }
                        Ok(PollResult::Readable) => {}
                        Err(e) => break Err(e),
                    }
                }
                match launcher.try_read_event_nonblocking() {
                    Ok(None) => continue,
                    Ok(Some(LauncherEvent::Spawned { pid })) => {
                        if !spawned_counted {
                            let prev = self.active_helpers.fetch_add(1, Ordering::AcqRel);
                            debug_assert_eq!(prev, 0, "helpers exceeded 1");
                            spawned_counted = true;
                        }
                        self.engine_pid.store(pid, Ordering::Release);
                    }
                    Ok(Some(LauncherEvent::Ready)) => break Ok(true),
                    Ok(Some(LauncherEvent::Failed { error })) => break Err(anyhow!("{error}")),
                    Ok(Some(LauncherEvent::Reaped)) => {
                        break Err(anyhow!("nemo-engine reaped unexpectedly during startup"));
                    }
                    Err(err) => break Err(err),
                }
            };

            match ready_res {
                Ok(false) => {
                    let _ = launcher.reap_child_sync();
                    self.engine_pid.store(0, Ordering::Release);
                    if spawned_counted {
                        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    }
                    let _ = fs::remove_file(&sock_path);
                    if let Some(ref shared) = self.cfg.shared_socket_path {
                        let _ = fs::remove_file(shared);
                    }
                    return Ok(SpawnOutcome::Canceled);
                }
                Err(err) => {
                    let _ = launcher.reap_child_sync();
                    self.engine_pid.store(0, Ordering::Release);
                    if spawned_counted {
                        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    }
                    let _ = fs::remove_file(&sock_path);
                    if let Some(ref shared) = self.cfg.shared_socket_path {
                        let _ = fs::remove_file(shared);
                    }
                    return Err(err);
                }
                Ok(true) => {
                    if !spawned_counted {
                        let prev = self.active_helpers.fetch_add(1, Ordering::AcqRel);
                        debug_assert_eq!(prev, 0, "helpers exceeded 1");
                    }
                    LiveEngineChild::Launched
                }
            }
        } else {
            let mut cmd =
                build_engine_command_with_python(&self.cfg, &sock_path, resolved.path.as_deref());

            let (stderr, errors) = StderrTail::capture();
            cmd.stderr(stderr);

            let mut child = cmd.spawn().with_context(|| {
                format!(
                    "failed to spawn nemo-engine {}",
                    self.cfg.engine_cmd.display()
                )
            })?;
            drop(cmd);
            let pid = child.id();
            let prev = self.active_helpers.fetch_add(1, Ordering::AcqRel);
            debug_assert_eq!(prev, 0, "helpers exceeded 1");
            self.engine_pid.store(pid, Ordering::Release);

            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| anyhow!("missing nemo-engine stdout pipe"))?;
            let stdout_fd = stdout.as_raw_fd();
            let deadline = final_deadline.unwrap_or_else(|| Instant::now() + READY_TIMEOUT);
            let mut line_bytes = Vec::with_capacity(32);

            let ready_res: Result<bool> = loop {
                match poll_fd_or_cancel(
                    stdout_fd,
                    &self.wake,
                    canceled,
                    &self.shutting_down,
                    deadline,
                ) {
                    Ok(PollResult::Canceled) => break Ok(false),
                    Ok(PollResult::TimedOut) => {
                        break Err(io::Error::from(io::ErrorKind::TimedOut))
                            .context("nemo-engine timed out waiting for READY");
                    }
                    Ok(PollResult::Readable) => {
                        let mut buf = [0u8; 64];
                        match stdout.read(&mut buf) {
                            Ok(0) => {
                                let partial = String::from_utf8_lossy(&line_bytes);
                                break Err(anyhow!(
                                    "nemo-engine exited before READY (got {:?})",
                                    partial.trim()
                                ));
                            }
                            Ok(n) => {
                                line_bytes.extend_from_slice(&buf[..n]);
                                if let Some(nl) = line_bytes.iter().position(|&b| b == b'\n') {
                                    let line = String::from_utf8_lossy(&line_bytes[..=nl]);
                                    if line.trim() == "READY" {
                                        break Ok(true);
                                    }
                                    break Err(anyhow!(
                                        "unexpected nemo-engine readiness line: {:?}",
                                        line.trim()
                                    ));
                                } else if line_bytes.len() >= 128 {
                                    let line = String::from_utf8_lossy(&line_bytes);
                                    break Err(anyhow!(
                                        "unexpected nemo-engine readiness line: {:?}",
                                        line.trim()
                                    ));
                                }
                            }
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(e) => break Err(e).context("read nemo-engine READY line"),
                        }
                    }
                    Err(e) => break Err(e),
                }
            };

            match ready_res {
                Ok(false) => {
                    // Canceled during cold load: confirmed killpg(SIGKILL) + wait().
                    let _ = reap_child(&mut child);
                    self.engine_pid.store(0, Ordering::Release);
                    self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    let _ = fs::remove_file(&sock_path);
                    if let Some(ref shared) = self.cfg.shared_socket_path {
                        let _ = fs::remove_file(shared);
                    }
                    return Ok(SpawnOutcome::Canceled);
                }
                Err(err) => {
                    let status = reap_child(&mut child);
                    self.engine_pid.store(0, Ordering::Release);
                    self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    let _ = fs::remove_file(&sock_path);
                    if let Some(ref shared) = self.cfg.shared_socket_path {
                        let _ = fs::remove_file(shared);
                    }
                    let reason = errors.and_then(|errors| errors.last_line());
                    return Err(match reason {
                        Some(reason) => err.context(format!("{reason} (exit={status:?})")),
                        None => err.context(format!("exit={status:?}")),
                    });
                }
                Ok(true) => LiveEngineChild::Direct(child),
            }
        };

        let spawn_to_ready_ms = started.elapsed().as_secs_f64() * 1000.0;
        let connect_started = Instant::now();
        let stream = match UnixStream::connect(&sock_path)
            .with_context(|| format!("connect UDS {}", sock_path.display()))
        {
            Ok(s) => s,
            Err(err) => {
                match child_handle {
                    LiveEngineChild::Direct(mut child) => {
                        let _ = reap_child(&mut child);
                    }
                    LiveEngineChild::Launched => {
                        if let Some(launcher) = self.launcher.as_mut() {
                            let _ = launcher.reap_child_sync();
                        }
                    }
                }
                self.engine_pid.store(0, Ordering::Release);
                self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                let _ = fs::remove_file(&sock_path);
                if let Some(ref shared) = self.cfg.shared_socket_path {
                    let _ = fs::remove_file(shared);
                }
                return Err(err);
            }
        };
        crate::tune_uds_socket(stream.as_raw_fd());
        stream.set_read_timeout(Some(FINAL_TIMEOUT))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;
        let uds_connect_ms = connect_started.elapsed().as_secs_f64() * 1000.0;

        let load_ms = started.elapsed().as_secs_f64() * 1000.0 + resolved.resolve_ms;
        self.live = Some(LiveEngine {
            python: resolved.clone(),
            _run_dir: run_dir,
            sock_path,
            child: child_handle,
            stream,
            reader: FrameReader::new(),
        });
        Ok(SpawnOutcome::Ready(SpawnTelemetry {
            load_ms,
            python_cache_hit: resolved.cache_hit,
            python_resolve_ms: resolved.resolve_ms,
            spawn_to_ready_ms,
            uds_connect_ms,
        }))
    }

    /// Graceful `Op::Unload` followed by bounded grace wait and confirmed `killpg` + `wait()`.
    fn unload_graceful(&mut self) -> bool {
        let Some(mut live) = self.live.take() else {
            return false;
        };
        let _ = write_frame(&mut live.stream, Op::Unload, 0, 0, &[]);
        let _ = live.stream.flush();
        match &mut live.child {
            LiveEngineChild::Direct(child) => {
                let deadline = Instant::now() + UNLOAD_GRACE;
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        Ok(None) if Instant::now() < deadline => {
                            thread::sleep(Duration::from_millis(10));
                        }
                        _ => {
                            let _ = reap_child(child);
                            break;
                        }
                    }
                }
            }
            LiveEngineChild::Launched => {
                if let Some(launcher) = self.launcher.as_mut() {
                    let _ = launcher.wait_graceful_sync(UNLOAD_GRACE);
                }
            }
        }
        let _ = fs::remove_file(&live.sock_path);
        if let Some(ref shared) = self.cfg.shared_socket_path {
            let _ = fs::remove_file(shared);
        }
        self.engine_pid.store(0, Ordering::Release);
        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// Immediate confirmed process-group kill + `wait()` reap (`Fast.tla`: `Reap`).
    fn force_reap(&mut self) -> bool {
        self.reap_until(Instant::now() + FINAL_TIMEOUT)
    }

    fn reap_until(&mut self, deadline: Instant) -> bool {
        let Some(mut live) = self.live.take() else {
            return false;
        };
        let confirmed = match &mut live.child {
            LiveEngineChild::Direct(child) => {
                let _ = unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break true,
                        Ok(None) if Instant::now() < deadline => {
                            thread::sleep(Duration::from_millis(1))
                        }
                        _ => break false,
                    }
                }
            }
            LiveEngineChild::Launched => self
                .launcher
                .as_mut()
                .is_some_and(|l| l.reap_child_until(deadline).is_ok()),
        };
        // Leave the helper slot occupied on uncertain exit. Never start a second owner.
        if !confirmed {
            return false;
        }
        let _ = fs::remove_file(&live.sock_path);
        if let Some(ref shared) = self.cfg.shared_socket_path {
            let _ = fs::remove_file(shared);
        }
        self.engine_pid.store(0, Ordering::Release);
        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
        true
    }

    fn uds_fd(&self) -> Option<RawFd> {
        self.live.as_ref().map(|live| live.stream.as_raw_fd())
    }

    fn has_buffered_uds_bytes(&self) -> bool {
        self.live
            .as_ref()
            .is_some_and(|live| live.reader.has_buffered())
    }

    /// Non-blocking drain of any already-buffered `Op::DraftEvent` frames on the UDS socket.
    /// Returns `Ok(true)` if at least one matching draft for `active_session_id` was emitted.
    fn drain_drafts(
        &mut self,
        active_session_id: u32,
        canceled: &AtomicBool,
        on_event: &Arc<dyn Fn(EngineEvent) + Send + Sync>,
    ) -> Result<bool> {
        let Some(live) = self.live.as_mut() else {
            return Ok(false);
        };
        let fd = live.stream.as_raw_fd();
        let mut saw_draft = false;
        loop {
            if !live.reader.has_buffered() {
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
                if rc < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err).context("poll engine UDS for drafts");
                }
                if rc == 0 {
                    break;
                }
                if pfd.revents & libc::POLLIN == 0 {
                    if pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
                        bail!(
                            "engine UDS socket closed or errored while draining drafts (revents=0x{:x})",
                            pfd.revents
                        );
                    }
                    break;
                }
            }
            let frame = live.reader.read_frame_ref(&mut live.stream)?;
            if frame.op == Op::DraftEvent
                && frame.session_id == active_session_id
                && !canceled.load(Ordering::Acquire)
                && let Ok((revision, text)) = decode_draft_event(frame.payload)
            {
                saw_draft = true;
                // Drafts ONLY go to UI — NEVER to DeliverySink or LastDictation!
                on_event(EngineEvent::Draft {
                    session_id: active_session_id,
                    revision,
                    text,
                });
            }
        }
        Ok(saw_draft)
    }

    /// Send `Op::Cancel` for a recording session and wait briefly for `Op::Ack`.
    /// Returns `false` if engine cleanly acknowledged and stayed warm, or
    /// `true` if engine had to be reaped.
    fn cancel_warm_session(&mut self, session_id: u32) -> bool {
        let Some(live) = self.live.as_mut() else {
            return false;
        };
        if write_frame(&mut live.stream, Op::Cancel, 0, session_id, &[]).is_err() {
            return self.force_reap();
        }
        let deadline = Instant::now() + CANCEL_ACK_TIMEOUT;
        let fd = live.stream.as_raw_fd();
        let never_cancel = AtomicBool::new(false);
        loop {
            let ready = if live.reader.has_buffered() {
                Ok(PollResult::Readable)
            } else {
                poll_fd_or_cancel(fd, &self.wake, &never_cancel, &self.shutting_down, deadline)
            };
            match ready {
                Ok(PollResult::Readable) => match live.reader.read_frame_ref(&mut live.stream) {
                    Ok(frame) if frame.op == Op::Ack && frame.session_id == session_id => {
                        return false;
                    }
                    Ok(frame) if frame.op == Op::DraftEvent => continue,
                    Ok(frame) if frame.session_id != session_id => continue,
                    _ => return self.force_reap(),
                },
                _ => return self.force_reap(),
            }
        }
    }
}

impl Drop for EngineSupervisor {
    fn drop(&mut self) {
        self.unload_graceful();
    }
}

fn emit_model_load(
    telemetry: &Telemetry,
    session_id: Option<u32>,
    sandbox: bool,
    tel: SpawnTelemetry,
) {
    telemetry.emit(
        session_id,
        "model_load",
        serde_json::json!({
            "load_ms": tel.load_ms,
            "sandbox": sandbox,
            "success": true,
            "python_cache_hit": tel.python_cache_hit,
            "python_resolve_ms": tel.python_resolve_ms,
            "spawn_to_ready_ms": tel.spawn_to_ready_ms,
            "uds_connect_ms": tel.uds_connect_ms,
        }),
    );
}

fn emit_model_load_failure(telemetry: &Telemetry, session_id: Option<u32>, err: &anyhow::Error) {
    telemetry.emit(
        session_id,
        "model_load",
        serde_json::json!({"success": false, "error": format!("{err:#}")}),
    );
}

fn prune_canceled_sessions(canceled_sessions: &mut HashSet<u32>, current_session_id: u32) {
    if canceled_sessions.len() > 64 {
        let floor = current_session_id.saturating_sub(64);
        canceled_sessions.retain(|&sid| sid >= floor);
    }
}

struct ActiveSession {
    session_id: u32,
    canceled: Arc<AtomicBool>,
}

enum ChannelDrain {
    HasCommands,
    Empty,
    Disconnected,
}

fn drain_channel_into_pending(
    rx: &mpsc::Receiver<EngineCmd>,
    pending_cmds: &mut VecDeque<EngineCmd>,
) -> ChannelDrain {
    let mut disconnected = false;
    loop {
        match rx.try_recv() {
            Ok(cmd) => pending_cmds.push_back(cmd),
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                disconnected = true;
                break;
            }
        }
    }
    if !pending_cmds.is_empty() {
        ChannelDrain::HasCommands
    } else if disconnected {
        ChannelDrain::Disconnected
    } else {
        ChannelDrain::Empty
    }
}

enum NextCmd {
    Cmd(EngineCmd),
    IdleTimeout,
    Disconnected,
}

#[allow(clippy::too_many_arguments)]
fn wait_next_cmd(
    rx: &mpsc::Receiver<EngineCmd>,
    cmd_wake: &CmdWakeReceiver,
    pending_cmds: &mut VecDeque<EngineCmd>,
    sup: &mut EngineSupervisor,
    active_session: Option<&ActiveSession>,
    idle_unload: Duration,
    last_draft_at: &mut Option<(u32, Instant)>,
    on_event: &Arc<dyn Fn(EngineEvent) + Send + Sync>,
) -> NextCmd {
    if let Some(queued) = pending_cmds.pop_front() {
        return NextCmd::Cmd(queued);
    }

    // While a recording session is active and the engine UDS socket is open, multiplex
    // the coalesced command wakeup pipe and the UDS socket in a single zero-timer `poll(2)`
    // (`timeout = -1`) so live `DraftEvent`s reach the UI immediately (<1 ms) instead of
    // waiting up to 50 ms for the next `AudioChunk`.
    if let Some(active) = active_session {
        loop {
            // Drain any pending command wake byte, re-arm `pending = false`, and check `rx`
            // before sleeping so commands (`StopTail`, `CancelSession`, `AudioChunk`) are
            // never lost or starved.
            cmd_wake.drain_and_arm();
            match drain_channel_into_pending(rx, pending_cmds) {
                ChannelDrain::HasCommands => {
                    return NextCmd::Cmd(pending_cmds.pop_front().unwrap());
                }
                ChannelDrain::Disconnected => return NextCmd::Disconnected,
                ChannelDrain::Empty => {}
            }

            let Some(uds_fd) = sup.uds_fd() else {
                break;
            };

            if sup.has_buffered_uds_bytes() {
                match sup.drain_drafts(active.session_id, &active.canceled, on_event) {
                    Ok(true) => *last_draft_at = Some((active.session_id, Instant::now())),
                    Ok(false) => {}
                    Err(_) => {
                        let _ = sup.force_reap();
                        break;
                    }
                }
                continue;
            }

            let mut fds = [
                libc::pollfd {
                    fd: cmd_wake.read_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: uds_fd,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }

            let cmd_revents = fds[0].revents;
            let uds_revents = fds[1].revents;
            const ERR_MASK: libc::c_short = libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;

            // Check commands first when both fds fire together so `StopTail` dispatch has
            // zero extra UDS syscalls/latency (<0.05 ms) and `AudioChunk`/`CancelSession`
            // are never starved by draft traffic. On `StopTail`/`StopTailSliced`,
            // `DaemonState` is already in `Transcribing` (late drafts are ignored) and
            // `execute_stop_tail` skips `Op::DraftEvent`, so only drain alongside active
            // non-stop, non-cancel commands (e.g. `AudioChunk`).
            if cmd_revents & (libc::POLLIN | ERR_MASK) != 0 {
                cmd_wake.drain_and_arm();
                match drain_channel_into_pending(rx, pending_cmds) {
                    ChannelDrain::HasCommands => {
                        let skip_draft_drain = matches!(
                            pending_cmds.front(),
                            Some(
                                EngineCmd::StopTail { .. }
                                    | EngineCmd::StopTailSliced { .. }
                                    | EngineCmd::DeliverClip { .. }
                                    | EngineCmd::CancelSession { .. }
                                    | EngineCmd::DiscardSession { .. }
                                    | EngineCmd::Shutdown
                            )
                        );
                        if !skip_draft_drain && uds_revents & (libc::POLLIN | ERR_MASK) != 0 {
                            let uds_closed = uds_revents & ERR_MASK != 0;
                            match sup.drain_drafts(active.session_id, &active.canceled, on_event) {
                                Ok(true) => {
                                    *last_draft_at = Some((active.session_id, Instant::now()));
                                    if uds_closed {
                                        let _ = sup.force_reap();
                                    }
                                }
                                Ok(false) => {
                                    if uds_closed {
                                        let _ = sup.force_reap();
                                    }
                                }
                                Err(_) => {
                                    let _ = sup.force_reap();
                                }
                            }
                        }
                        return NextCmd::Cmd(pending_cmds.pop_front().unwrap());
                    }
                    ChannelDrain::Disconnected => return NextCmd::Disconnected,
                    ChannelDrain::Empty => {
                        if cmd_revents & ERR_MASK != 0 {
                            break;
                        }
                    }
                }
            }

            if uds_revents & (libc::POLLIN | ERR_MASK) != 0 {
                let uds_closed = uds_revents & ERR_MASK != 0;
                match sup.drain_drafts(active.session_id, &active.canceled, on_event) {
                    Ok(true) => {
                        *last_draft_at = Some((active.session_id, Instant::now()));
                        if uds_closed {
                            let _ = sup.force_reap();
                            break;
                        }
                    }
                    Ok(false) => {
                        if uds_closed {
                            let _ = sup.force_reap();
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = sup.force_reap();
                        break;
                    }
                }
            }
        }
    }

    // Idle (or active session without a live UDS socket): pure blocking receive with zero
    // timer polling or idle wakeups.
    let recv = if sup.is_loaded() && !idle_unload.is_zero() && active_session.is_none() {
        rx.recv_timeout(idle_unload)
    } else {
        rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
    };
    match recv {
        Ok(cmd) => NextCmd::Cmd(cmd),
        Err(mpsc::RecvTimeoutError::Timeout) => NextCmd::IdleTimeout,
        Err(mpsc::RecvTimeoutError::Disconnected) => NextCmd::Disconnected,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_engine_worker(
    cfg: EngineWorkerConfig,
    launcher: Option<EngineLauncher>,
    python_cache_file: Option<PathBuf>,
    rx: mpsc::Receiver<EngineCmd>,
    cmd_wake: CmdWakeReceiver,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
    delivery_sink: Arc<dyn DeliverySink>,
    last_dictation: LastDictation,
    telemetry: Telemetry,
    on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
    initial_pressure: MemoryPressureLevel,
) {
    crate::set_thread_qos_user_interactive();
    // Warm NSPasteboard, CGEvent, and CGPreflightPostEventAccess once off the critical path
    // so Dictation #1 never pays the ~1.5–2 ms cold XPC bind penalty.
    delivery_sink.warm();

    let mut idle_unload = cfg.idle_unload;
    let mut remove_trailing_period = cfg.remove_trailing_period;
    let mut paste_enabled = cfg.paste_enabled;
    let mut clean_transcript = cfg.clean_transcript;
    let mut sup = EngineSupervisor::new(
        cfg,
        launcher,
        python_cache_file,
        active_helpers,
        engine_pid,
        wake,
        Arc::clone(&shutting_down),
    );
    let mut canceled_sessions: HashSet<u32> = HashSet::new();
    let mut active_session: Option<ActiveSession> = None;
    let mut pending_cmds: VecDeque<EngineCmd> = VecDeque::new();
    let mut last_draft_at: Option<(u32, Instant)> = None;
    let mut last_chunk_at: Option<(u32, Instant)> = None;
    let mut last_dictation_end_at: Option<Instant> = None;
    let mut last_recycle_pool: Option<Arc<Mutex<Option<Vec<f32>>>>> = None;
    let mut pressure = PressureState::new(initial_pressure);
    // When a numbered session's `Prepare` arrived; cleared once audio, stop or cancel follows.
    let mut prepared_at: Option<Instant> = None;

    loop {
        // Deferred memory-pressure unload: runs the moment the dictation that blocked it has
        // ended (and nothing else is queued to use the engine).
        if pressure.take_due_unload(
            sup.is_loaded(),
            session_in_flight(active_session.as_ref(), prepared_at, &pending_cmds),
        ) {
            release_recycle_pool(&mut last_recycle_pool);
            unload_for_memory_pressure(&mut sup, &telemetry, &on_event, pressure.level());
        }

        // `Normal` pressure stretches the default idle timeout. After a pressure-deferred
        // request with only a fresh `Prepare` pending, wake exactly when that grace ends.
        let wait_timeout = match prepared_at {
            Some(at) if pressure.deferred() && active_session.is_none() => (at
                + PREPARE_IN_FLIGHT_GRACE)
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1)),
            _ => effective_idle_unload(idle_unload, pressure.level()),
        };
        let cmd = match wait_next_cmd(
            &rx,
            &cmd_wake,
            &mut pending_cmds,
            &mut sup,
            active_session.as_ref(),
            wait_timeout,
            &mut last_draft_at,
            &on_event,
        ) {
            NextCmd::Cmd(cmd) => cmd,
            NextCmd::IdleTimeout => {
                if pressure.deferred() {
                    // Woke for the end of a `Prepare` grace window; the unload is handled at
                    // the top of the loop, never as a plain idle unload.
                    continue;
                }
                release_recycle_pool(&mut last_recycle_pool);
                if sup.unload_graceful() {
                    telemetry.emit(None, "model_unload", serde_json::json!({"reason": "idle"}));
                    on_event(EngineEvent::Unloaded { reason: "idle" });
                }
                continue;
            }
            NextCmd::Disconnected => break,
        };

        match cmd {
            EngineCmd::MemoryPressure(level) => {
                let in_flight =
                    session_in_flight(active_session.as_ref(), prepared_at, &pending_cmds);
                match pressure.on_level(level, sup.is_loaded(), in_flight) {
                    PressureAction::None => {}
                    PressureAction::UnloadNow => {
                        release_recycle_pool(&mut last_recycle_pool);
                        unload_for_memory_pressure(&mut sup, &telemetry, &on_event, level);
                    }
                    PressureAction::Defer => {
                        emit_engine_memory_pressure(&telemetry, level, "deferred");
                    }
                    PressureAction::CancelDeferral => {
                        emit_engine_memory_pressure(&telemetry, level, "deferral_canceled");
                    }
                }
            }
            EngineCmd::Prepare {
                session_id,
                canceled,
            } => {
                if session_id.is_some() && !canceled.load(Ordering::Acquire) {
                    prepared_at = Some(Instant::now());
                }
                // Refresh macOS paste authorization off the Stop-to-paste critical path.
                delivery_sink.refresh_paste_trust();
                if canceled.load(Ordering::Acquire) {
                    if let Some(sid) = session_id {
                        canceled_sessions.insert(sid);
                        prune_canceled_sessions(&mut canceled_sessions, sid);
                        on_event(EngineEvent::SessionCanceled {
                            session_id: sid,
                            engine_reaped: false,
                        });
                    }
                    continue;
                }
                match sup.ensure_loaded(&canceled) {
                    Ok(Some(SpawnOutcome::Ready(tel))) => {
                        emit_model_load(&telemetry, session_id, sup.cfg.sandbox, tel);
                        on_event(EngineEvent::Loaded {
                            load_ms: tel.load_ms,
                        });
                    }
                    Ok(Some(SpawnOutcome::Canceled)) => {
                        if let Some(sid) = session_id {
                            canceled_sessions.insert(sid);
                            prune_canceled_sessions(&mut canceled_sessions, sid);
                            on_event(EngineEvent::SessionCanceled {
                                session_id: sid,
                                engine_reaped: true,
                            });
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        emit_model_load_failure(&telemetry, session_id, &err);
                        on_event(EngineEvent::PrepareFailed {
                            error: format!("{err:#}"),
                        });
                    }
                }
            }
            EngineCmd::AudioChunk {
                session_id,
                sample_offset,
                samples,
                want_draft,
                canceled,
            } => {
                prepared_at = None;
                if canceled_sessions.contains(&session_id) || canceled.load(Ordering::Acquire) {
                    continue;
                }
                active_session = Some(ActiveSession {
                    session_id,
                    canceled: Arc::clone(&canceled),
                });
                let freshly_spawned_here = match sup.ensure_loaded(&canceled) {
                    Ok(Some(SpawnOutcome::Ready(tel))) => {
                        emit_model_load(&telemetry, Some(session_id), sup.cfg.sandbox, tel);
                        on_event(EngineEvent::Loaded {
                            load_ms: tel.load_ms,
                        });
                        true
                    }
                    Ok(Some(SpawnOutcome::Canceled)) => {
                        canceled_sessions.insert(session_id);
                        prune_canceled_sessions(&mut canceled_sessions, session_id);
                        active_session = None;
                        on_event(EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped: true,
                        });
                        continue;
                    }
                    Ok(None) => false,
                    Err(err) => {
                        // Do not abort capture on cold load failure yet; `StopTail` will report cleanly.
                        telemetry.emit(
                            Some(session_id),
                            "audio_stream_load_error",
                            serde_json::json!({"error": format!("{err:#}")}),
                        );
                        continue;
                    }
                };

                // Drain any already-queued commands from `rx` so we can:
                // 1. Immediately drop chunks if Cancel/Discard is already queued.
                // 2. Fold stale `AudioChunk`s directly into a queued `StopTail` whenever the
                //    session has reached >= 450 ms (`7_200` samples @ 16 kHz, safely below
                //    `cohere_scheduler.py`'s `FIRST_DRAFT_MS`), preventing doomed GPU previews
                //    50 µs before Stop while preserving individual `Audio16k` frames on tiny
                //    sub-450 ms clips (which never trigger GPU previews).
                // 3. Coalesce contiguous backlog chunks (e.g. during cold model load) into a
                //    single zero-copy vectored `Op::Audio16k` frame when still recording.
                const FOLD_INTO_STOP_MIN_SAMPLES: u64 = 7_200; // 450 ms @ 16 kHz

                while let Ok(next) = rx.try_recv() {
                    pending_cmds.push_back(next);
                }

                let mut contiguous_chunks = 0usize;
                let mut expected_next_offset = sample_offset.saturating_add(samples.len() as u64);
                for queued in &pending_cmds {
                    match queued {
                        EngineCmd::AudioChunk {
                            session_id: next_sid,
                            sample_offset: next_off,
                            samples: next_samples,
                            ..
                        } if *next_sid == session_id && *next_off == expected_next_offset => {
                            contiguous_chunks += 1;
                            expected_next_offset =
                                expected_next_offset.saturating_add(next_samples.len() as u64);
                        }
                        _ => break,
                    }
                }

                let after_contiguous = pending_cmds.get(contiguous_chunks);
                let cancel_or_discard_behind = matches!(
                    after_contiguous,
                    Some(
                        EngineCmd::CancelSession { session_id: sid }
                            | EngineCmd::DiscardSession { session_id: sid }
                    ) if *sid == session_id
                );
                if cancel_or_discard_behind
                    || matches!(after_contiguous,
                    Some(EngineCmd::DeliverClip {context, ..}) if context.id == session_id)
                {
                    for _ in 0..contiguous_chunks {
                        let _ = pending_cmds.pop_front();
                    }
                    continue;
                }

                let stop_tail_behind = matches!(
                    after_contiguous,
                    Some(
                        EngineCmd::StopTail { session_id: sid, .. }
                            | EngineCmd::StopTailSliced { session_id: sid, .. }
                    ) if *sid == session_id
                );
                let should_fold_into_stop =
                    stop_tail_behind && expected_next_offset >= FOLD_INTO_STOP_MIN_SAMPLES;
                let should_coalesce_chunks = should_fold_into_stop || !stop_tail_behind;

                // Fast path for the common single non-coalesced `AudioChunk`: zero extra `Vec` allocs.
                if !should_fold_into_stop && (!should_coalesce_chunks || contiguous_chunks == 0) {
                    if let Some(live) = sup.live.as_mut() {
                        let mut flags = 0u8;
                        if want_draft {
                            flags |= FLAG_WANT_DRAFT;
                        }
                        if clean_transcript {
                            flags |= FLAG_CLEAN_MODE;
                        }
                        let write_res = write_audio_chunk_frame(
                            &mut live.stream,
                            flags,
                            session_id,
                            sample_offset,
                            &samples,
                        );
                        if write_res.is_err() {
                            let _ = sup.force_reap();
                            continue;
                        }
                        last_chunk_at = Some((session_id, Instant::now()));
                        match sup.drain_drafts(session_id, &canceled, &on_event) {
                            Ok(true) => last_draft_at = Some((session_id, Instant::now())),
                            Ok(false) => {}
                            Err(_) => {
                                let _ = sup.force_reap();
                            }
                        }
                    }
                    continue;
                }

                let mut coalesced: Vec<Vec<f32>> = Vec::with_capacity(1 + contiguous_chunks);
                coalesced.push(samples);
                let mut effective_want_draft = want_draft;
                if should_coalesce_chunks {
                    for _ in 0..contiguous_chunks {
                        let Some(EngineCmd::AudioChunk {
                            samples: next_samples,
                            want_draft: next_wd,
                            ..
                        }) = pending_cmds.pop_front()
                        else {
                            unreachable!()
                        };
                        effective_want_draft = next_wd;
                        coalesced.push(next_samples);
                    }
                }

                if should_fold_into_stop {
                    let coalesced_count = coalesced.len();
                    let missing_prefix = freshly_spawned_here && sample_offset > 0;
                    match pending_cmds.pop_front() {
                        Some(EngineCmd::StopTail {
                            session_id,
                            total_samples,
                            crc32,
                            tail,
                            full_16k,
                            canceled,
                            stopped_at,
                            audio_finalize_ms,
                            audio_seconds,
                            dropped_frames,
                        }) => {
                            handle_stop_tail(
                                &mut sup,
                                &mut active_session,
                                &mut canceled_sessions,
                                &mut last_draft_at,
                                &mut last_chunk_at,
                                &mut last_dictation_end_at,
                                &delivery_sink,
                                &last_dictation,
                                &telemetry,
                                &on_event,
                                remove_trailing_period,
                                paste_enabled,
                                clean_transcript,
                                freshly_spawned_here,
                                missing_prefix,
                                session_id,
                                total_samples,
                                crc32,
                                &coalesced,
                                coalesced_count,
                                &tail,
                                &full_16k,
                                canceled,
                                stopped_at,
                                audio_finalize_ms,
                                audio_seconds,
                                dropped_frames,
                                None,
                            );
                        }
                        Some(EngineCmd::StopTailSliced {
                            context,
                            session_id,
                            total_samples,
                            crc32,
                            tail_offset,
                            full_16k,
                            recycle_pool,
                            canceled,
                            stopped_at,
                            audio_finalize_ms,
                            audio_seconds,
                            dropped_frames,
                        }) => {
                            let tail = &full_16k[tail_offset.min(full_16k.len())..];
                            handle_stop_tail(
                                &mut sup,
                                &mut active_session,
                                &mut canceled_sessions,
                                &mut last_draft_at,
                                &mut last_chunk_at,
                                &mut last_dictation_end_at,
                                &delivery_sink,
                                &last_dictation,
                                &telemetry,
                                &on_event,
                                remove_trailing_period,
                                paste_enabled,
                                clean_transcript,
                                freshly_spawned_here,
                                missing_prefix,
                                session_id,
                                total_samples,
                                crc32,
                                &coalesced,
                                coalesced_count,
                                tail,
                                &full_16k,
                                canceled,
                                stopped_at,
                                audio_finalize_ms,
                                audio_seconds,
                                dropped_frames,
                                Some(&context),
                            );
                            recycle_full_16k(full_16k, recycle_pool, &mut last_recycle_pool);
                        }
                        _ => unreachable!(),
                    }
                    continue;
                }

                if let Some(live) = sup.live.as_mut() {
                    let mut flags = 0u8;
                    if effective_want_draft {
                        flags |= FLAG_WANT_DRAFT;
                    }
                    if clean_transcript {
                        flags |= FLAG_CLEAN_MODE;
                    }
                    let slice_refs: Vec<&[f32]> = coalesced.iter().map(Vec::as_slice).collect();
                    let write_res = write_audio_chunk_slices_frame(
                        &mut live.stream,
                        flags,
                        session_id,
                        sample_offset,
                        &slice_refs,
                    );
                    if write_res.is_err() {
                        // Engine socket broken; reap cleanly so `StopTail` can recover or report.
                        let _ = sup.force_reap();
                        continue;
                    }
                    last_chunk_at = Some((session_id, Instant::now()));
                    match sup.drain_drafts(session_id, &canceled, &on_event) {
                        Ok(true) => last_draft_at = Some((session_id, Instant::now())),
                        Ok(false) => {}
                        Err(_) => {
                            let _ = sup.force_reap();
                        }
                    }
                }
            }
            EngineCmd::StopTail {
                session_id,
                total_samples,
                crc32,
                tail,
                full_16k,
                canceled,
                stopped_at,
                audio_finalize_ms,
                audio_seconds,
                dropped_frames,
            } => {
                prepared_at = None;
                handle_stop_tail(
                    &mut sup,
                    &mut active_session,
                    &mut canceled_sessions,
                    &mut last_draft_at,
                    &mut last_chunk_at,
                    &mut last_dictation_end_at,
                    &delivery_sink,
                    &last_dictation,
                    &telemetry,
                    &on_event,
                    remove_trailing_period,
                    paste_enabled,
                    clean_transcript,
                    false,
                    false,
                    session_id,
                    total_samples,
                    crc32,
                    &[],
                    0,
                    &tail,
                    &full_16k,
                    canceled,
                    stopped_at,
                    audio_finalize_ms,
                    audio_seconds,
                    dropped_frames,
                    None,
                );
            }
            EngineCmd::StopTailSliced {
                context,
                session_id,
                total_samples,
                crc32,
                tail_offset,
                full_16k,
                recycle_pool,
                canceled,
                stopped_at,
                audio_finalize_ms,
                audio_seconds,
                dropped_frames,
            } => {
                prepared_at = None;
                let tail = &full_16k[tail_offset.min(full_16k.len())..];
                handle_stop_tail(
                    &mut sup,
                    &mut active_session,
                    &mut canceled_sessions,
                    &mut last_draft_at,
                    &mut last_chunk_at,
                    &mut last_dictation_end_at,
                    &delivery_sink,
                    &last_dictation,
                    &telemetry,
                    &on_event,
                    remove_trailing_period,
                    paste_enabled,
                    clean_transcript,
                    false,
                    false,
                    session_id,
                    total_samples,
                    crc32,
                    &[],
                    0,
                    tail,
                    &full_16k,
                    canceled,
                    stopped_at,
                    audio_finalize_ms,
                    audio_seconds,
                    dropped_frames,
                    Some(&context),
                );
                recycle_full_16k(full_16k, recycle_pool, &mut last_recycle_pool);
            }
            EngineCmd::DeliverClip {
                context,
                clip,
                audio_finalize_ms,
                dropped_frames,
            } => {
                prepared_at = None;
                active_session = None;
                let session_id = context.id;
                // Escape and the final capture drain can enqueue in either order.
                // Whichever retires the preview first owns the acknowledgment.
                if canceled_sessions.remove(&session_id) {
                    continue;
                }
                let started = Instant::now();
                let result = deliver_audio(&clip, &context, paste_enabled, delivery_sink.as_ref());
                last_dictation_end_at = Some(Instant::now());
                match result {
                    Ok(report)
                        if matches!(
                            report.outcome,
                            DeliveryOutcome::CanceledBeforeCopy
                                | DeliveryOutcome::CanceledBeforePaste
                        ) =>
                    {
                        canceled_sessions.insert(session_id);
                        prune_canceled_sessions(&mut canceled_sessions, session_id);
                        on_event(EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped: sup.cancel_warm_session(session_id),
                        });
                        continue;
                    }
                    Ok(report) => {
                        let stop = context.stopped.get().expect("audio Stop");
                        let stop_to_dispatch_ms = report
                            .completed_at
                            .saturating_duration_since(stop.at)
                            .as_secs_f64()
                            * 1000.;
                        let delivery_ms = report
                            .completed_at
                            .saturating_duration_since(started)
                            .as_secs_f64()
                            * 1000.;
                        on_event(EngineEvent::Delivered {
                            session_id,
                            outcome: report.outcome,
                            dispatched_at: report.completed_at,
                            stop_to_dispatch_ms,
                            audio_finalize_ms,
                            ipc_and_engine_ms: 0.,
                            delivery_ms,
                            metrics: FinalMetrics::default(),
                        });
                        // Keep clip timings separate from Stop-to-text percentiles.
                        telemetry.emit(Some(session_id), "audio_clip", serde_json::json!({
                            "session_kind": context.kind(),
                            "outcome": report.outcome.as_str(),
                            "delivery_target": report.outcome.target_str(),
                            "audio_seconds": clip.frames() as f64 / f64::from(clip.sample_rate()),
                            "dropped_frames": dropped_frames,
                            "stop_to_dispatch_ms": stop_to_dispatch_ms,
                            "audio_finalize_ms": audio_finalize_ms,
                            "delivery_ms": delivery_ms,
                            "clipboard_ms": report.clipboard_ms,
                            "paste_ms": report.paste_ms,
                        }));
                    }
                    Err(err) => on_event(EngineEvent::SessionFailed {
                        delivery: true,
                        startup: false,
                        session_id,
                        error: format!("{err:#}"),
                    }),
                }
                // A clip needs no FINAL_TEXT. Drain the preview session before
                // serving another recording, off the dispatch path.
                if sup.cancel_warm_session(session_id) {
                    on_event(EngineEvent::Unloaded {
                        reason: "preview_cleanup",
                    });
                }
            }
            EngineCmd::CancelSession { session_id } => {
                prepared_at = None;
                active_session = None;
                // Avoid double-emitting if StopTail/Prepare already handled this session.
                if canceled_sessions.remove(&session_id) {
                    continue;
                }
                canceled_sessions.insert(session_id);
                prune_canceled_sessions(&mut canceled_sessions, session_id);
                let reaped = sup.cancel_warm_session(session_id);
                on_event(EngineEvent::SessionCanceled {
                    session_id,
                    engine_reaped: reaped,
                });
            }
            EngineCmd::DiscardSession { session_id } => {
                prepared_at = None;
                active_session = None;
                // Discard has no completion event. A racing CancelSession still owes
                // the controller an acknowledgement after the helper drains.
                let _ = sup.cancel_warm_session(session_id);
            }
            EngineCmd::SetPasteEnabled(enabled) => {
                paste_enabled = enabled;
            }
            EngineCmd::SetRemoveTrailingPeriod(remove) => {
                remove_trailing_period = remove;
            }
            EngineCmd::SetCleanTranscript(enabled) => {
                clean_transcript = enabled;
            }
            EngineCmd::SetIdleUnload(timeout) => {
                idle_unload = timeout;
            }
            EngineCmd::SetModelDir(model_dir) => {
                if sup.cfg.model_dir != model_dir {
                    if sup.unload_graceful() {
                        telemetry.emit(
                            None,
                            "model_unload",
                            serde_json::json!({"reason": "model_change"}),
                        );
                        on_event(EngineEvent::Unloaded {
                            reason: "model_change",
                        });
                    }
                    sup.cfg.model_dir = model_dir;
                }
            }
            EngineCmd::Unload => {
                release_recycle_pool(&mut last_recycle_pool);
                if sup.unload_graceful() {
                    telemetry.emit(
                        None,
                        "model_unload",
                        serde_json::json!({"reason": "manual"}),
                    );
                    on_event(EngineEvent::Unloaded { reason: "manual" });
                }
            }
            EngineCmd::Shutdown => {
                release_recycle_pool(&mut last_recycle_pool);
                sup.unload_graceful();
                break;
            }
        }
    }
}

/// True while a dictation owns, or is about to use, the engine: an active recording, a fresh
/// numbered `Prepare`, or queued commands. Finalization runs inline on the worker thread, so a
/// pressure event can only be handled after it finishes.
fn session_in_flight(
    active_session: Option<&ActiveSession>,
    prepared_at: Option<Instant>,
    pending_cmds: &VecDeque<EngineCmd>,
) -> bool {
    active_session.is_some()
        || !pending_cmds.is_empty()
        || prepared_at.is_some_and(|at| at.elapsed() < PREPARE_IN_FLIGHT_GRACE)
}

/// Content-free `engine_memory_pressure` telemetry: only a level and the action taken.
fn emit_engine_memory_pressure(telemetry: &Telemetry, level: MemoryPressureLevel, action: &str) {
    telemetry.emit(
        None,
        "engine_memory_pressure",
        serde_json::json!({"level": level.as_str(), "action": action}),
    );
}

/// Unload and reap the idle warm engine because macOS is short on memory.
fn unload_for_memory_pressure(
    sup: &mut EngineSupervisor,
    telemetry: &Telemetry,
    on_event: &Arc<dyn Fn(EngineEvent) + Send + Sync>,
    level: MemoryPressureLevel,
) {
    if sup.unload_graceful() {
        emit_engine_memory_pressure(telemetry, level, "unloaded");
        telemetry.emit(
            None,
            "model_unload",
            serde_json::json!({"reason": "memory_pressure"}),
        );
        on_event(EngineEvent::Unloaded {
            reason: "memory_pressure",
        });
    }
}

/// Cap recycled warm audio buffer capacity at 2 MiB (32 s @ 16 kHz f32) so long recordings
/// never pin oversized allocations, while typical 5–15 s dictations reuse a warm 1 MiB buffer.
const MAX_RECYCLED_FULL_16K_CAP: usize = 16_000 * 32;

fn recycle_full_16k(
    mut full_16k: Vec<f32>,
    pool: Option<Arc<Mutex<Option<Vec<f32>>>>>,
    last_pool: &mut Option<Arc<Mutex<Option<Vec<f32>>>>>,
) {
    let Some(pool) = pool else {
        return;
    };
    if full_16k.capacity() > 0 && full_16k.capacity() <= MAX_RECYCLED_FULL_16K_CAP {
        full_16k.clear();
        if let Ok(mut slot) = pool.lock() {
            *slot = Some(full_16k);
        }
        *last_pool = Some(pool);
    } else if let Ok(mut slot) = pool.lock() {
        *slot = None;
    }
}

fn release_recycle_pool(last_pool: &mut Option<Arc<Mutex<Option<Vec<f32>>>>>) {
    if let Some(pool) = last_pool.take()
        && let Ok(mut slot) = pool.lock()
    {
        *slot = None;
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_stop_tail(
    sup: &mut EngineSupervisor,
    active_session: &mut Option<ActiveSession>,
    canceled_sessions: &mut HashSet<u32>,
    last_draft_at: &mut Option<(u32, Instant)>,
    last_chunk_at: &mut Option<(u32, Instant)>,
    last_dictation_end_at: &mut Option<Instant>,
    delivery_sink: &Arc<dyn DeliverySink>,
    last_dictation: &LastDictation,
    telemetry: &Telemetry,
    on_event: &Arc<dyn Fn(EngineEvent) + Send + Sync>,
    remove_trailing_period: bool,
    paste_enabled: bool,
    clean_transcript: bool,
    spawned_in_audio_chunk: bool,
    missing_prefix: bool,
    session_id: u32,
    total_samples: u64,
    crc32: u32,
    coalesced_prefix: &[Vec<f32>],
    coalesced_audio_chunks: usize,
    tail: &[f32],
    full_16k: &[f32],
    canceled: Arc<AtomicBool>,
    stopped_at: Instant,
    audio_finalize_ms: f64,
    audio_seconds: f64,
    dropped_frames: u64,
    context: Option<&Session>,
) {
    *active_session = None;
    if canceled_sessions.remove(&session_id) || canceled.load(Ordering::Acquire) {
        let reaped = sup.cancel_warm_session(session_id);
        on_event(EngineEvent::SessionCanceled {
            session_id,
            engine_reaped: reaped,
        });
        return;
    }

    // Ensure engine is ready (handles cold start or crash during recording).
    let spawned_in_stop = match sup.ensure_loaded(&canceled) {
        Ok(Some(SpawnOutcome::Ready(tel))) => {
            emit_model_load(telemetry, Some(session_id), sup.cfg.sandbox, tel);
            on_event(EngineEvent::Loaded {
                load_ms: tel.load_ms,
            });
            true
        }
        Ok(Some(SpawnOutcome::Canceled)) => {
            canceled_sessions.insert(session_id);
            prune_canceled_sessions(canceled_sessions, session_id);
            on_event(EngineEvent::SessionCanceled {
                session_id,
                engine_reaped: true,
            });
            return;
        }
        Ok(None) => false,
        Err(err) => {
            emit_model_load_failure(telemetry, Some(session_id), &err);
            on_event(EngineEvent::SessionFailed {
                delivery: false,
                startup: true,
                session_id,
                error: format!("{err:#}"),
            });
            return;
        }
    };
    let freshly_spawned = spawned_in_audio_chunk || spawned_in_stop;
    let send_full_directly = spawned_in_stop || missing_prefix;

    let ipc_start = Instant::now();
    let audio_to_engine_queue_ms = (ipc_start
        .saturating_duration_since(stopped_at)
        .as_secs_f64()
        * 1000.0
        - audio_finalize_ms)
        .max(0.0);
    let gap_since_last_draft_ms = last_draft_at
        .filter(|(sid, _)| *sid == session_id)
        .map(|(_, at)| ipc_start.saturating_duration_since(at).as_secs_f64() * 1000.0);
    let gap_since_last_chunk_ms = last_chunk_at
        .filter(|(sid, _)| *sid == session_id)
        .map(|(_, at)| ipc_start.saturating_duration_since(at).as_secs_f64() * 1000.0);
    let time_since_last_dictation_ms = last_dictation_end_at
        .map(|at| ipc_start.saturating_duration_since(at).as_secs_f64() * 1000.0);

    let deadline = ipc_start + FINAL_TIMEOUT;
    let attempt = |sup: &mut EngineSupervisor, full| {
        execute_stop_tail(
            sup,
            session_id,
            total_samples,
            crc32,
            coalesced_prefix,
            tail,
            full_16k,
            full,
            clean_transcript,
            &canceled,
            deadline,
        )
    };
    let mut retried = false;
    let mut finish_res = attempt(sup, send_full_directly);
    if let Err(first) = &finish_res {
        let cause = final_failure(first);
        let mut stage = "initial";
        if cause == "disconnect"
            && !full_16k.is_empty()
            && full_16k.len() as u64 == total_samples
            && !canceled.load(Ordering::Acquire)
            && !sup.shutting_down.load(Ordering::Acquire)
            && Instant::now() < deadline
        {
            // Reuse the known launch configuration. No uv probe, cache repair or second
            // readiness budget on this path. Delivery is outside the retry boundary.
            let python = sup.live.as_ref().map(|live| live.python.clone());
            stage = "retire";
            finish_res = (|| -> Result<StopTailResult> {
                let mut python = python.context("missing engine configuration")?;
                ensure!(sup.reap_until(deadline), "could not confirm engine exit");
                if canceled.load(Ordering::Acquire) || sup.shutting_down.load(Ordering::Acquire) {
                    return Ok(StopTailResult::Canceled);
                }
                if Instant::now() >= deadline {
                    return Err(io::Error::from(io::ErrorKind::TimedOut))
                        .context("finalization deadline expired");
                }
                stage = "restart";
                retried = true;
                python.resolve_ms = 0.0;
                match sup.spawn_engine_attempt(&canceled, &python, Some(deadline))? {
                    SpawnOutcome::Canceled => return Ok(StopTailResult::Canceled),
                    SpawnOutcome::Ready(tel) => {
                        emit_model_load(telemetry, Some(session_id), sup.cfg.sandbox, tel);
                        on_event(EngineEvent::Loaded {
                            load_ms: tel.load_ms,
                        });
                    }
                }
                stage = "replay";
                attempt(sup, true)
            })();
        }
        // Escape may race the initial disconnect or a failed restart.
        if canceled.load(Ordering::Acquire) || sup.shutting_down.load(Ordering::Acquire) {
            finish_res = Ok(StopTailResult::Canceled);
        }
        let outcome = match &finish_res {
            Ok(StopTailResult::Canceled) => "canceled",
            Ok(StopTailResult::Final { .. }) => "recovered",
            Err(err) => final_failure(err),
        };
        telemetry.emit(
            Some(session_id),
            "finalization_failure",
            serde_json::json!({
                "initial_failure": cause,
                "retry_count": u8::from(retried),
                "finalization_stage": stage,
                "recovery_outcome": outcome,
                "finalization_elapsed_ms": ipc_start.elapsed().as_secs_f64() * 1000.0,
            }),
        );
    }

    match finish_res {
        Ok(StopTailResult::Canceled) => {
            // In-flight `StopTail` was canceled: confirm reap (`Fast.tla`).
            let reaped = sup.force_reap();
            canceled_sessions.insert(session_id);
            prune_canceled_sessions(canceled_sessions, session_id);
            on_event(EngineEvent::SessionCanceled {
                session_id,
                engine_reaped: reaped,
            });
        }
        Ok(StopTailResult::Final {
            text,
            metrics,
            response_flags,
            need_full_fallback,
        }) => {
            let ipc_and_engine_ms = ipc_start.elapsed().as_secs_f64() * 1000.0;

            // ---- DIRECT-FROM-WORKER DELIVERY (ZERO UI RUNLOOP BOUNCE) ----
            let delivery_start = Instant::now();
            let stop = context.and_then(|s| s.stopped.get());
            let fallback = DeliveryTarget::default();
            let target = stop.map(|s| &s.target).unwrap_or(&fallback);
            let recovery = context
                .and_then(|s| s.test.as_ref())
                .map_or(last_dictation, |t| &t.expected);
            let delivery_res = deliver_transcript_to(
                &text,
                remove_trailing_period,
                paste_enabled && context.is_none_or(Session::paste_allowed),
                &canceled,
                delivery_sink.as_ref(),
                recovery,
                target,
            );
            *last_dictation_end_at = Some(Instant::now());

            // ---- ONLY AFTER DISPATCH: NOTIFY UI + TELEMETRY ----
            match delivery_res {
                Ok(report) => {
                    let outcome = report.outcome;
                    let delivery_ms = report
                        .completed_at
                        .saturating_duration_since(delivery_start)
                        .as_secs_f64()
                        * 1000.;
                    let stop_to_dispatch_ms = report
                        .completed_at
                        .saturating_duration_since(stopped_at)
                        .as_secs_f64()
                        * 1000.;
                    let stop_to_formatted_text_ms = report
                        .formatted_at
                        .saturating_duration_since(stopped_at)
                        .as_secs_f64()
                        * 1000.;
                    on_event(EngineEvent::Delivered {
                        session_id,
                        outcome,
                        dispatched_at: report.completed_at,
                        stop_to_dispatch_ms,
                        audio_finalize_ms,
                        ipc_and_engine_ms,
                        delivery_ms,
                        metrics,
                    });
                    let delivered_ok = matches!(
                        outcome,
                        DeliveryOutcome::Pasted
                            | DeliveryOutcome::CopiedOnly
                            | DeliveryOutcome::CopiedTargetChanged
                            | DeliveryOutcome::CopiedAccessibilityMissing
                    );
                    let tail_samples_16k: usize =
                        coalesced_prefix.iter().map(Vec::len).sum::<usize>() + tail.len();
                    let ipc_overhead_ms =
                        (ipc_and_engine_ms - f64::from(metrics.total_engine_ms)).max(0.0);
                    let mut fields = serde_json::json!({
                        "dictation": session_id,
                        "speech_profile": crate::model_store::PROFILE_NAME,
                        "clean_transcript": clean_transcript,
                        "success": delivered_ok,
                        "reused_model": !freshly_spawned && !retried,
                        "outcome": outcome.as_str(),
                        "delivery_target": outcome.target_str(),
                        "stop_to_dispatch_ms": stop_to_dispatch_ms,
                        "stop_to_formatted_text_ms": stop_to_formatted_text_ms,
                        "stop_monotonic_ms": telemetry.offset_ms(stopped_at),
                        "audio_finalize_ms": audio_finalize_ms,
                        "audio_to_engine_queue_ms": audio_to_engine_queue_ms,
                        "ipc_and_engine_ms": ipc_and_engine_ms,
                        "ipc_overhead_ms": ipc_overhead_ms,
                        "delivery_ms": delivery_ms,
                        "clipboard_ms": report.clipboard_ms,
                        "paste_ms": report.paste_ms,
                        "audio_seconds": audio_seconds,
                        "dropped_frames": dropped_frames,
                        "decision": metrics.decision().as_str(),
                        "draft_reuse": metrics.draft_reuse(),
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
                        "tail_samples_16k": tail_samples_16k,
                        "need_full_fallback": need_full_fallback,
                        "coalesced_audio_chunks": coalesced_audio_chunks,
                        "session_kind": context.map_or("dry_run", Session::kind),
                    });
                    if let Some(obj) = fields.as_object_mut() {
                        add_preview_telemetry(obj, response_flags);
                        if let Some(gap) = gap_since_last_draft_ms {
                            obj.insert("gap_since_last_draft_ms".into(), gap.into());
                        }
                        if let Some(gap) = gap_since_last_chunk_ms {
                            obj.insert("gap_since_last_chunk_ms".into(), gap.into());
                        }
                        if let Some(gap) = time_since_last_dictation_ms {
                            obj.insert("time_since_last_dictation_ms".into(), gap.into());
                        }
                        if let Some(db) = metrics.sound_over_limit_db() {
                            obj.insert("sound_over_limit_db".into(), db.into());
                        }
                        if let Some(levels) = SoundLevels::measure(full_16k) {
                            obj.insert("voice_dbfs".into(), levels.voice_dbfs.into());
                            obj.insert("room_dbfs".into(), levels.room_dbfs.into());
                            obj.insert(
                                "quiet_before_stop_ms".into(),
                                levels.quiet_before_stop_ms.into(),
                            );
                        }
                    }
                    telemetry.emit(Some(session_id), "delivery", fields);
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    on_event(EngineEvent::SessionFailed {
                        delivery: true,
                        startup: false,
                        session_id,
                        error: msg,
                    });
                }
            }
        }
        Err(err) => {
            let _ = sup.force_reap();
            let msg = format!("{err:#}");
            on_event(EngineEvent::SessionFailed {
                delivery: false,
                startup: false,
                session_id,
                error: msg,
            });
        }
    }
}

fn final_failure(err: &anyhow::Error) -> &'static str {
    use io::ErrorKind::*;
    match err.downcast_ref::<io::Error>().map(io::Error::kind) {
        Some(BrokenPipe | ConnectionReset | ConnectionAborted | UnexpectedEof | NotConnected) => {
            "disconnect"
        }
        Some(TimedOut) => "timeout",
        Some(_) => "io",
        None => "engine_or_protocol",
    }
}

/// Decode only content-free FINAL_TEXT response flags. Legacy engines send zero.
/// The request flags and the fixed 48-byte metrics payload are unchanged.
fn add_preview_telemetry(fields: &mut serde_json::Map<String, serde_json::Value>, flags: u8) {
    if flags & 0x80 == 0 {
        return;
    }
    let preview = ["none", "preempt", "adopt", "bypass"][usize::from(flags & 3)];
    let verification = [
        "none",
        "linear_match",
        "linear_repair",
        "tree_primary",
        "tree_alternative",
        "tree_partial",
        "tree_miss",
        "unknown",
    ][usize::from((flags >> 2) & 7)];
    fields.insert("preview_trial".into(), "parallel_v1".into());
    fields.insert("preview_at_stop".into(), preview.into());
    fields.insert("verification_path".into(), verification.into());
    if !matches!(verification, "none" | "unknown") {
        let rewind = ["0", "1-3", "4-15", "16+"][usize::from((flags >> 5) & 3)];
        fields.insert("rewound_tokens_band".into(), rewind.into());
    }
}

enum StopTailResult {
    Final {
        text: String,
        metrics: FinalMetrics,
        response_flags: u8,
        need_full_fallback: bool,
    },
    Canceled,
}

#[allow(clippy::too_many_arguments)]
fn execute_stop_tail(
    sup: &mut EngineSupervisor,
    session_id: u32,
    total_samples: u64,
    crc32: u32,
    coalesced_prefix: &[Vec<f32>],
    tail: &[f32],
    full_16k: &[f32],
    send_full_directly: bool,
    clean_transcript: bool,
    canceled: &AtomicBool,
    deadline: Instant,
) -> Result<StopTailResult> {
    if canceled.load(Ordering::Acquire) {
        return Ok(StopTailResult::Canceled);
    }
    let live = sup
        .live
        .as_mut()
        .ok_or_else(|| anyhow!("engine not running during StopTail"))?;
    live.stream.set_nonblocking(true)?;
    let mut stream = final_io::FinalIo {
        stream: &mut live.stream,
        wake: &sup.wake,
        canceled,
        shutting_down: &sup.shutting_down,
        deadline,
    };
    let result = (|| -> Result<StopTailResult> {
        let flags = if clean_transcript { FLAG_CLEAN_MODE } else { 0 };

        if send_full_directly {
            write_stop_tail_slices_frame(
                &mut stream,
                Op::FullAudio,
                flags,
                session_id,
                full_16k.len() as u64,
                crc32,
                &[full_16k],
            )?;
        } else if coalesced_prefix.is_empty() {
            write_stop_tail_slices_frame(
                &mut stream,
                Op::StopTail,
                flags,
                session_id,
                total_samples,
                crc32,
                &[tail],
            )?;
        } else if coalesced_prefix.len() <= 7 {
            let mut stack_slices: [&[f32]; 8] = [&[]; 8];
            let mut count = 0usize;
            for chunk in coalesced_prefix {
                stack_slices[count] = chunk.as_slice();
                count += 1;
            }
            if !tail.is_empty() {
                stack_slices[count] = tail;
                count += 1;
            }
            write_stop_tail_slices_frame(
                &mut stream,
                Op::StopTail,
                flags,
                session_id,
                total_samples,
                crc32,
                &stack_slices[..count],
            )?;
        } else {
            let mut slices: Vec<&[f32]> = Vec::with_capacity(coalesced_prefix.len() + 1);
            for chunk in coalesced_prefix {
                slices.push(chunk.as_slice());
            }
            if !tail.is_empty() {
                slices.push(tail);
            }
            write_stop_tail_slices_frame(
                &mut stream,
                Op::StopTail,
                flags,
                session_id,
                total_samples,
                crc32,
                &slices,
            )?;
        }

        let mut need_full_fallback = false;
        loop {
            let frame = live.reader.read_frame_ref(&mut stream)?;
            if frame.session_id != session_id && frame.op != Op::Error {
                continue;
            }
            match frame.op {
                // Unchecked drafts are NEVER delivered as final text.
                Op::DraftEvent => continue,
                Op::NeedFull => {
                    if canceled.load(Ordering::Acquire) {
                        return Ok(StopTailResult::Canceled);
                    }
                    need_full_fallback = true;
                    write_stop_tail_slices_frame(
                        &mut stream,
                        Op::FullAudio,
                        flags,
                        session_id,
                        full_16k.len() as u64,
                        crc32,
                        &[full_16k],
                    )?;
                }
                Op::FinalText => {
                    let (text, metrics) = decode_final_text(frame.payload)?;
                    if canceled.load(Ordering::Acquire) {
                        return Ok(StopTailResult::Canceled);
                    }
                    return Ok(StopTailResult::Final {
                        text,
                        metrics,
                        response_flags: frame.flags,
                        need_full_fallback,
                    });
                }
                Op::Error => {
                    let msg = String::from_utf8_lossy(frame.payload);
                    bail!("nemo-engine error: {msg}");
                }
                other => {
                    bail!("unexpected op {other:?} while awaiting FinalText");
                }
            }
        }
    })();
    let restored = live.stream.set_nonblocking(false);
    if canceled.load(Ordering::Acquire) || sup.shutting_down.load(Ordering::Acquire) {
        return Ok(StopTailResult::Canceled);
    }
    restored?;
    if Instant::now() >= deadline {
        return Err(io::Error::from(io::ErrorKind::TimedOut))
            .context("finalization deadline expired");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_flags_distinguish_old_engines_reuse_and_partial_recovery() {
        let mut fields = serde_json::Map::new();
        add_preview_telemetry(&mut fields, 0);
        assert!(fields.is_empty());
        add_preview_telemetry(&mut fields, 0x83);
        assert_eq!(fields["preview_at_stop"], "bypass");
        assert_eq!(fields["verification_path"], "none");
        assert!(!fields.contains_key("rewound_tokens_band"));
        add_preview_telemetry(&mut fields, 0xd6);
        assert_eq!(fields["preview_at_stop"], "adopt");
        assert_eq!(fields["verification_path"], "tree_partial");
        assert_eq!(fields["rewound_tokens_band"], "4-15");
    }

    #[test]
    fn audio_stop_racing_cancel_completes_once_then_a_short_clip_needs_no_draft() {
        use crate::{
            delivery::DryRunDeliverySink,
            session::{Origin, Output},
        };

        let cfg = EngineWorkerConfig {
            engine_cmd: "/unused".into(),
            model_dir: "/unused".into(),
            shared_socket_path: None,
            sandbox: true,
            extra_env: vec![],
            idle_unload: Duration::from_secs(60),
            remove_trailing_period: true,
            paste_enabled: true,
            clean_transcript: true,
        };
        let telemetry = Telemetry::start(None, false, None).unwrap();
        let sink = Arc::new(DryRunDeliverySink::new(true));
        let (tx, events) = std::sync::mpsc::channel();
        let mut worker = EngineWorker::spawn(
            cfg,
            sink.clone(),
            LastDictation::default(),
            telemetry.clone(),
            Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
        )
        .unwrap();
        let engine = worker.handle();
        for id in 1..=3 {
            let now = Instant::now();
            let context = Arc::new(Session::new(
                id,
                Arc::default(),
                Origin::Shortcut,
                now,
                true,
                true,
            ));
            context.stop(now, Output::Audio);
            context.canceled.store(id != 3, Ordering::Release);
            let mut clip = AudioClip::new(48_000);
            clip.append(&[0.5; 512]);
            if id == 1 {
                engine.send(EngineCmd::CancelSession { session_id: id });
            }
            engine.send(EngineCmd::DeliverClip {
                context,
                clip,
                audio_finalize_ms: 0.,
                dropped_frames: 0,
            });
            if id == 2 {
                engine.send(EngineCmd::CancelSession { session_id: id });
            }
        }
        let next = || events.recv_timeout(Duration::from_secs(3)).unwrap();
        for id in [1, 2] {
            assert!(
                matches!(next(), EngineEvent::SessionCanceled { session_id, .. } if session_id == id)
            );
        }
        assert!(matches!(
            next(),
            EngineEvent::Delivered {
                session_id: 3,
                outcome: DeliveryOutcome::Pasted,
                ..
            }
        ));
        worker.shutdown();
        telemetry.shutdown();
        assert_eq!(sink.pasted(), ["[audio.m4a]"]);
    }

    #[test]
    fn engine_command_clears_parent_env_and_applies_minimal_allowlist() {
        let cfg = EngineWorkerConfig {
            engine_cmd: PathBuf::from("/runtime/nemo-engine"),
            model_dir: PathBuf::from("/models/48365bd"),
            shared_socket_path: None,
            sandbox: true,
            extra_env: vec![("NEMO_COHERE_DECODER_Q8".into(), "1".into())],
            idle_unload: Duration::from_secs(300),
            remove_trailing_period: true,
            paste_enabled: true,
            clean_transcript: true,
        };
        let cmd = build_engine_command(&cfg, std::path::Path::new("/tmp/engine.sock"));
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
            "engine sandbox must deny both network and microphone: {args:?}"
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

        let expected_path = helper_path_for_home(std::env::var_os("HOME").as_deref())
            .to_string_lossy()
            .into_owned();
        assert!(
            envs.iter()
                .any(|(k, v)| k == "PATH" && v.as_deref() == Some(expected_path.as_str())),
            "expected fixed allowlist PATH {expected_path:?}, got {envs:?}"
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "NEMO_COHERE_DECODER_Q8" && v.as_deref() == Some("1")),
            "expected explicit extra_env, got {envs:?}"
        );
        // Must only contain allowlisted keys (+ explicit extra_env), never arbitrary parent vars.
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
                "unexpected env key leaked into helper command: {k}"
            );
        }
    }

    #[test]
    fn helper_path_includes_standard_uv_locations_without_inheriting_caller_path() {
        let built = helper_path_for_home(Some(std::ffi::OsStr::new("/Users/tester")));
        let parts: Vec<PathBuf> = std::env::split_paths(&built).collect();
        assert!(parts.contains(&PathBuf::from("/Users/tester/.local/bin")));
        assert!(parts.contains(&PathBuf::from("/Users/tester/.nix-profile/bin")));
        assert!(parts.contains(&PathBuf::from("/Users/tester/.cargo/bin")));
        assert!(parts.contains(&PathBuf::from("/nix/var/nix/profiles/default/bin")));
        assert!(parts.contains(&PathBuf::from("/opt/homebrew/bin")));
        assert!(parts.contains(&PathBuf::from("/usr/bin")));
    }

    #[test]
    fn python_override_requires_absolute_executable_file() {
        assert!(validated_python_override(Some(std::ffi::OsStr::new("python3"))).is_none());
        assert!(
            validated_python_override(Some(std::ffi::OsStr::new("/nonexistent/python3"))).is_none()
        );
        assert!(
            validated_python_override(Some(std::ffi::OsStr::new("/usr/bin/python3"))).is_some()
        );
    }

    #[test]
    fn python_cache_hits_on_matching_lock_and_invalidates_on_lock_change() {
        let tmp = tempfile::tempdir().unwrap();
        let engine_dir = tmp.path().join("engine");
        let venv_bin = tmp.path().join("venv/bin");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&venv_bin).unwrap();

        let run_sh = engine_dir.join("run-engine.sh");
        let script_py = engine_dir.join("nemo-engine.py");
        let lock_file = engine_dir.join("nemo-engine.py.lock");
        let fake_py = venv_bin.join("python3");
        let cache_file = tmp.path().join("run/engine-python-cache.json");

        fs::write(&run_sh, "#!/bin/bash\n").unwrap();
        fs::write(&script_py, "# script\n").unwrap();
        fs::write(&lock_file, "version = 1\n# lock-a\n").unwrap();
        fs::write(tmp.path().join("venv/pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        fs::write(&fake_py, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755)).unwrap();

        let key_a = lock_cache_key(&script_py, &lock_file).unwrap();
        write_python_cache_file(
            &cache_file,
            &PythonCacheEntry {
                lock_key: key_a.clone(),
                python_path: fake_py.clone(),
            },
        );
        let mode = fs::metadata(&cache_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "python cache file must be owner-only 0600");

        // Persistent disk cache hit (only if NEMO_PYTHON is unset in test env).
        if std::env::var_os("NEMO_PYTHON").is_none() {
            let disk_hit = resolve_locked_engine_python(&run_sh, Some(&cache_file), None, None);
            assert!(disk_hit.cache_hit);
            assert!(disk_hit.from_cache);
            assert_eq!(disk_hit.path.as_deref(), Some(fake_py.as_path()));

            // In-memory cache hit succeeds even when disk cache file is removed.
            fs::remove_file(&cache_file).unwrap();
            let mem_entry = (key_a.clone(), fake_py.clone());
            let mem_hit =
                resolve_locked_engine_python(&run_sh, Some(&cache_file), None, Some(&mem_entry));
            assert!(mem_hit.cache_hit);
            assert!(mem_hit.from_cache);
            assert_eq!(mem_hit.path.as_deref(), Some(fake_py.as_path()));

            // Changing lockfile content changes key so stale cache entry no longer matches.
            fs::write(&lock_file, "version = 1\n# lock-b\n").unwrap();
            let key_b = lock_cache_key(&script_py, &lock_file).unwrap();
            assert_ne!(key_a, key_b);
        }
    }

    #[test]
    fn direct_cached_python_command_skips_shell_preserves_sandbox_and_offline_env() {
        let tmp = tempfile::tempdir().unwrap();
        let engine_dir = tmp.path().join("engine");
        fs::create_dir_all(&engine_dir).unwrap();
        let run_sh = engine_dir.join("run-engine.sh");
        let script_py = engine_dir.join("nemo-engine.py");
        let fake_py = tmp.path().join("python3");
        fs::write(&run_sh, "#!/bin/bash\n").unwrap();
        fs::write(&script_py, "# engine\n").unwrap();
        fs::write(&fake_py, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = EngineWorkerConfig {
            engine_cmd: run_sh.clone(),
            model_dir: PathBuf::from("/models/cohere"),
            shared_socket_path: None,
            sandbox: true,
            extra_env: vec![],
            idle_unload: Duration::from_secs(300),
            remove_trailing_period: true,
            paste_enabled: true,
            clean_transcript: true,
        };
        let cmd =
            build_engine_command_with_python(&cfg, Path::new("/tmp/engine.sock"), Some(&fake_py));
        assert_eq!(cmd.get_program(), "/usr/bin/sandbox-exec");
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args[0], "-p");
        assert!(args[1].contains("(deny network*)"));
        assert!(args[1].contains("(deny device-microphone)"));
        if std::env::var_os("NEMO_PYTHON").is_none() {
            assert_eq!(args[2], fake_py.to_string_lossy());
        }
        assert_eq!(args[3], "-B");
        assert_eq!(args[4], script_py.canonicalize().unwrap().to_string_lossy());
        assert_eq!(args[5], "--model-dir");
        assert_eq!(args[6], "/models/cohere");
        assert_eq!(args[7], "--socket");
        assert_eq!(args[8], "/tmp/engine.sock");

        let cfg_with_shared = EngineWorkerConfig {
            shared_socket_path: Some(PathBuf::from("/tmp/nemo-data/engine.sock")),
            ..cfg
        };
        let cmd_shared = build_engine_command_with_python(
            &cfg_with_shared,
            Path::new("/tmp/engine.sock"),
            Some(&fake_py),
        );
        let shared_args: Vec<String> = cmd_shared
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(shared_args[9], "--shared-socket");
        assert_eq!(shared_args[10], "/tmp/nemo-data/engine.sock");

        let envs: Vec<(String, Option<String>)> = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|s| s.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(
            envs.iter()
                .any(|(k, v)| k == "HF_HUB_OFFLINE" && v.as_deref() == Some("1"))
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "TRANSFORMERS_OFFLINE" && v.as_deref() == Some("1"))
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "PYTHONDONTWRITEBYTECODE" && v.as_deref() == Some("1"))
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"
                    && v.as_deref() == Some("1000"))
        );

        // Non-`run-engine.sh` engine commands never rewrite into `python3 -B`.
        assert!(
            resolve_direct_python_exec(Path::new("/tmp/mock-engine.py"), Some(&fake_py)).is_none()
        );
    }

    #[test]
    fn full_16k_recycle_pool_reuses_typical_buffers_and_releases_on_idle_or_oversize() {
        let pool: Arc<Mutex<Option<Vec<f32>>>> = Arc::new(Mutex::new(None));
        let mut last_pool = None;

        // Typical 16 s warm buffer (1 MiB) is cleared and recycled back to pool.
        let mut buf = Vec::with_capacity(16_000 * 16);
        buf.extend_from_slice(&[0.25, -0.5, 0.75]);
        let ptr = buf.as_ptr();
        recycle_full_16k(buf, Some(Arc::clone(&pool)), &mut last_pool);
        {
            let guard = pool.lock().unwrap();
            let recycled = guard.as_ref().expect("typical buffer must be recycled");
            assert!(recycled.is_empty());
            assert_eq!(recycled.as_ptr(), ptr);
        }

        // Idle unload clears the pool back to zero retained audio memory.
        release_recycle_pool(&mut last_pool);
        assert!(pool.lock().unwrap().is_none());

        // Oversized (> 32 s) buffer is dropped instead of pinned in the pool.
        let huge = Vec::with_capacity(MAX_RECYCLED_FULL_16K_CAP + 1024);
        recycle_full_16k(huge, Some(Arc::clone(&pool)), &mut last_pool);
        assert!(pool.lock().unwrap().is_none());
    }

    // ---- Memory pressure lifecycle (`memory_pressure.rs` policy wired into the worker) ----

    const PRESSURE_MOCK_ENGINE_PY: &str = r#"#!/usr/bin/env python3
import argparse, os, socket, struct, sys

MAGIC = b"NTM2"
HEADER = struct.Struct("<4sBBHII")
METRICS = struct.Struct("<7fIIBBBBII")


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send(conn, op, sid, payload=b""):
    conn.sendall(HEADER.pack(MAGIC, op, 0, 0, sid, len(payload)) + payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--socket", required=True)
    args = ap.parse_args()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    srv.listen(4)
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    conn, _ = srv.accept()
    while True:
        hdr = recv_exact(conn, HEADER.size)
        if hdr is None:
            break
        _magic, op, _flags, _res, sid, plen = HEADER.unpack(hdr)
        payload = recv_exact(conn, plen) if plen else b""
        if op == 0x02 or op == 0x07:  # STOP_TAIL / FULL_AUDIO
            raw = b"pressure ok"
            metrics = METRICS.pack(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
            send(conn, 0x05, sid, struct.pack("<I", len(raw)) + raw + metrics)
        elif op == 0x03 or op == 0x0B:  # CANCEL / PING
            send(conn, 0x08, sid)
        elif op == 0x0A:  # UNLOAD
            send(conn, 0x08, sid)
            break


main()
"#;

    struct PressureRig {
        _dir: tempfile::TempDir,
        worker: EngineWorker,
        handle: EngineWorkerHandle,
        events: mpsc::Receiver<EngineEvent>,
        sink: Arc<crate::delivery::DryRunDeliverySink>,
        telemetry: Telemetry,
        log: PathBuf,
    }

    impl PressureRig {
        fn start(idle_unload: Duration) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let script = dir.path().join("pressure-mock-engine.py");
            fs::write(&script, PRESSURE_MOCK_ENGINE_PY).unwrap();
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
            let log = dir.path().join("daemon.log");
            let telemetry = Telemetry::start(Some(&log), false, None).unwrap();
            let sink = Arc::new(crate::delivery::DryRunDeliverySink::new(true));
            let (tx, events) = mpsc::channel();
            let worker = EngineWorker::spawn_with_pressure_feed(
                EngineWorkerConfig {
                    engine_cmd: script,
                    model_dir: dir.path().join("model"),
                    shared_socket_path: None,
                    sandbox: false,
                    extra_env: vec![],
                    idle_unload,
                    remove_trailing_period: true,
                    paste_enabled: true,
                    clean_transcript: true,
                },
                None,
                None,
                sink.clone(),
                LastDictation::default(),
                telemetry.clone(),
                Arc::new(move |ev| {
                    let _ = tx.send(ev);
                }),
                PressureFeed::Injected,
            )
            .unwrap();
            let handle = worker.handle();
            Self {
                _dir: dir,
                worker,
                handle,
                events,
                sink,
                telemetry,
                log,
            }
        }

        fn next(&self) -> EngineEvent {
            self.events.recv_timeout(Duration::from_secs(10)).unwrap()
        }

        fn expect_quiet(&self, window: Duration) {
            if let Ok(ev) = self.events.recv_timeout(window) {
                panic!("unexpected engine event: {ev:?}");
            }
        }

        fn warm(&self) -> u32 {
            self.handle.send(EngineCmd::Prepare {
                session_id: None,
                canceled: Arc::new(AtomicBool::new(false)),
            });
            assert!(matches!(self.next(), EngineEvent::Loaded { .. }));
            assert_eq!(self.handle.active_helpers(), 1);
            self.handle.engine_pid().unwrap()
        }

        fn chunk(&self, session_id: u32, samples: &[f32], offset: u64) {
            self.handle.send(EngineCmd::AudioChunk {
                session_id,
                sample_offset: offset,
                samples: samples.to_vec(),
                want_draft: false,
                canceled: Arc::new(AtomicBool::new(false)),
            });
        }

        fn stop(&self, session_id: u32, pcm: &[f32]) {
            let mut crc = nemo_protocol::Crc32::new();
            crc.update_f32(pcm);
            self.handle.send(EngineCmd::StopTail {
                session_id,
                total_samples: pcm.len() as u64,
                crc32: crc.finalize(),
                tail: Vec::new(),
                full_16k: pcm.to_vec(),
                canceled: Arc::new(AtomicBool::new(false)),
                stopped_at: Instant::now(),
                audio_finalize_ms: 0.1,
                audio_seconds: 0.2,
                dropped_frames: 0,
            });
        }

        /// `(level, action)` pairs of every `engine_memory_pressure` event logged so far.
        fn pressure_events(&self) -> Vec<(String, String)> {
            self.telemetry.flush();
            fs::read_to_string(&self.log)
                .unwrap_or_default()
                .lines()
                .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
                .filter(|v| v["event"] == "engine_memory_pressure")
                .map(|v| {
                    (
                        v["level"].as_str().unwrap().to_owned(),
                        v["action"].as_str().unwrap().to_owned(),
                    )
                })
                .collect()
        }

        fn finish(mut self) {
            self.worker.shutdown();
            self.telemetry.shutdown();
        }
    }

    fn pid_is_gone(pid: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
            if rc == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                return true;
            }
            thread::sleep(Duration::from_millis(10));
        }
        false
    }

    #[test]
    fn warn_and_critical_unload_an_idle_warm_engine_immediately() {
        for level in [MemoryPressureLevel::Warn, MemoryPressureLevel::Critical] {
            let rig = PressureRig::start(Duration::from_secs(300));
            let pid = rig.warm();

            rig.handle.notify_memory_pressure(level);
            assert!(matches!(
                rig.next(),
                EngineEvent::Unloaded {
                    reason: "memory_pressure"
                }
            ));
            assert_eq!(rig.handle.active_helpers(), 0);
            assert!(pid_is_gone(pid), "pressure-unloaded helper not reaped");
            assert_eq!(
                rig.pressure_events(),
                [(level.as_str().to_owned(), "unloaded".to_owned())]
            );
            rig.finish();
        }
    }

    #[test]
    fn pressure_with_no_loaded_engine_does_nothing() {
        let rig = PressureRig::start(Duration::from_secs(300));
        rig.handle
            .notify_memory_pressure(MemoryPressureLevel::Critical);
        rig.handle
            .notify_memory_pressure(MemoryPressureLevel::Normal);
        rig.expect_quiet(Duration::from_millis(300));
        assert_eq!(rig.handle.active_helpers(), 0);
        assert!(rig.pressure_events().is_empty());
        rig.finish();
    }

    #[test]
    fn active_recording_is_never_interrupted_and_unloads_when_it_finishes() {
        let rig = PressureRig::start(Duration::from_secs(300));
        let pid = rig.warm();
        let pcm = vec![0.2f32; 3_200];
        rig.chunk(1, &pcm, 0);
        rig.handle.notify_memory_pressure(MemoryPressureLevel::Warn);

        // Mid-session: the engine stays up and nothing is unloaded.
        rig.expect_quiet(Duration::from_millis(400));
        assert_eq!(rig.handle.active_helpers(), 1);
        assert_eq!(rig.handle.engine_pid(), Some(pid));
        assert_eq!(
            rig.pressure_events(),
            [("warn".to_owned(), "deferred".to_owned())]
        );

        // Stop: the dictation is delivered first, then the deferred unload runs.
        rig.stop(1, &pcm);
        assert!(matches!(
            rig.next(),
            EngineEvent::Delivered {
                session_id: 1,
                outcome: DeliveryOutcome::Pasted,
                ..
            }
        ));
        assert_eq!(rig.sink.pasted(), ["pressure ok"]);
        assert!(matches!(
            rig.next(),
            EngineEvent::Unloaded {
                reason: "memory_pressure"
            }
        ));
        assert_eq!(rig.handle.active_helpers(), 0);
        assert!(pid_is_gone(pid));
        assert_eq!(
            rig.pressure_events(),
            [
                ("warn".to_owned(), "deferred".to_owned()),
                ("warn".to_owned(), "unloaded".to_owned()),
            ]
        );
        rig.finish();
    }

    #[test]
    fn normal_pressure_mid_session_cancels_the_deferred_unload() {
        let rig = PressureRig::start(Duration::from_secs(300));
        let pid = rig.warm();
        let pcm = vec![0.2f32; 3_200];
        rig.chunk(1, &pcm, 0);
        rig.handle
            .notify_memory_pressure(MemoryPressureLevel::Critical);
        rig.handle
            .notify_memory_pressure(MemoryPressureLevel::Normal);
        rig.stop(1, &pcm);

        assert!(matches!(
            rig.next(),
            EngineEvent::Delivered { session_id: 1, .. }
        ));
        // Pressure recovered before the stop, so the warm engine stays for the next dictation.
        rig.expect_quiet(Duration::from_millis(500));
        assert_eq!(rig.handle.active_helpers(), 1);
        assert_eq!(rig.handle.engine_pid(), Some(pid));
        assert_eq!(
            rig.pressure_events(),
            [
                ("critical".to_owned(), "deferred".to_owned()),
                ("normal".to_owned(), "deferral_canceled".to_owned()),
            ]
        );
        rig.finish();
    }

    #[test]
    fn canceling_a_prepared_session_releases_the_deferred_pressure_unload() {
        let rig = PressureRig::start(Duration::from_secs(300));
        let pid = rig.warm();
        // A numbered `Prepare` means the user just pressed Start: do not reap the engine yet.
        rig.handle.send(EngineCmd::Prepare {
            session_id: Some(7),
            canceled: Arc::new(AtomicBool::new(false)),
        });
        rig.handle.notify_memory_pressure(MemoryPressureLevel::Warn);
        rig.expect_quiet(Duration::from_millis(300));
        assert_eq!(rig.handle.engine_pid(), Some(pid));

        rig.handle.send(EngineCmd::CancelSession { session_id: 7 });
        assert!(matches!(
            rig.next(),
            EngineEvent::SessionCanceled {
                session_id: 7,
                engine_reaped: false
            }
        ));
        assert!(matches!(
            rig.next(),
            EngineEvent::Unloaded {
                reason: "memory_pressure"
            }
        ));
        assert_eq!(rig.handle.active_helpers(), 0);
        rig.finish();
    }

    #[test]
    fn short_explicit_idle_timeouts_stay_exact_at_every_pressure_level() {
        for level in [
            MemoryPressureLevel::Normal,
            MemoryPressureLevel::Warn,
            MemoryPressureLevel::Critical,
        ] {
            let rig = PressureRig::start(Duration::from_millis(250));
            // The level is set before the engine loads. A transition cannot unload an engine
            // that does not exist yet, so the exact explicit timeout governs at every level.
            rig.handle.notify_memory_pressure(level);
            rig.warm();
            let started = Instant::now();
            assert!(matches!(
                rig.next(),
                EngineEvent::Unloaded { reason: "idle" }
            ));
            let waited = started.elapsed();
            assert!(
                waited >= Duration::from_millis(200) && waited < Duration::from_secs(3),
                "{level:?}: idle unload ran after {waited:?}, not the exact 250 ms timeout"
            );
            assert_eq!(rig.handle.active_helpers(), 0);
            rig.finish();
        }
    }

    #[test]
    fn cmd_wake_pipe_coalesces_writes_and_signals_hup_on_drop() {
        let (tx, rx) = create_cmd_wake_pair().unwrap();

        // Repeated notifies coalesce into a single 1-byte write(2).
        for _ in 0..16 {
            tx.notify();
        }
        assert!(tx.pending.load(Ordering::SeqCst));

        let mut buf = [0u8; 8];
        let first_read = unsafe { libc::read(rx.read_fd(), buf.as_mut_ptr().cast(), buf.len()) };
        assert_eq!(
            first_read, 1,
            "coalesced notifies must write exactly 1 byte"
        );
        let second_read = unsafe { libc::read(rx.read_fd(), buf.as_mut_ptr().cast(), buf.len()) };
        assert_eq!(second_read, -1);
        assert_eq!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock);

        // `drain_and_arm` resets `pending` so the next cross-thread `notify` wakes `poll(2)`.
        rx.drain_and_arm();
        assert!(!tx.pending.load(Ordering::SeqCst));

        let tx_arc = Arc::new(tx);
        let tx_bg = Arc::clone(&tx_arc);
        let notifier = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            tx_bg.notify();
        });

        let started = Instant::now();
        let mut pfd = libc::pollfd {
            fd: rx.read_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 2_000) };
        assert_eq!(rc, 1);
        assert_ne!(pfd.revents & libc::POLLIN, 0);
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "poll should wake promptly on notify"
        );
        notifier.join().unwrap();

        rx.drain_and_arm();
        drop(tx_arc);

        // Dropping the last sender closes `write_fd`, causing immediate `POLLHUP`.
        let mut hup_pfd = libc::pollfd {
            fd: rx.read_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut hup_pfd, 1, 1_000) };
        assert_eq!(rc, 1);
        assert_ne!(hup_pfd.revents & libc::POLLHUP, 0);
    }

    #[test]
    fn metal_engine_auto_select_and_fallbacks() {
        let tmp = tempfile::tempdir().unwrap();
        let engine_cmd = tmp.path().join("run-engine.sh");
        let custom_cmd = tmp.path().join("custom-engine");
        let metal_bin = tmp.path().join("nemo-metal-engine");
        fs::write(&metal_bin, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&metal_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let cache_dir = tmp.path().join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        // Missing w8a8 cache -> fallback to Python.
        assert_eq!(
            resolve_metal_engine_exec_with(
                &engine_cmd,
                None,
                true,
                &cache_dir,
                false,
                Some(metal_bin.clone()),
            ),
            None
        );

        // Create w8a8 cache -> selects native Metal binary on M5+.
        fs::write(cache_dir.join("test.safetensors"), b"ok").unwrap();
        assert_eq!(
            resolve_metal_engine_exec_with(
                &engine_cmd,
                None,
                true,
                &cache_dir,
                false,
                Some(metal_bin.clone()),
            ),
            Some(metal_bin.clone())
        );

        // Escape hatch `NEMO_ENGINE_BACKEND=python` -> fallback.
        assert_eq!(
            resolve_metal_engine_exec_with(
                &engine_cmd,
                Some("python"),
                true,
                &cache_dir,
                false,
                Some(metal_bin.clone()),
            ),
            None
        );

        // Non-NAX Mac -> fallback.
        assert_eq!(
            resolve_metal_engine_exec_with(
                &engine_cmd,
                None,
                false,
                &cache_dir,
                false,
                Some(metal_bin.clone()),
            ),
            None
        );

        // Non-empty personal vocabulary -> fallback to Python trie bias.
        assert_eq!(
            resolve_metal_engine_exec_with(
                &engine_cmd,
                None,
                true,
                &cache_dir,
                true,
                Some(metal_bin.clone()),
            ),
            None
        );

        // Custom non-default engine command -> never hijacked.
        assert_eq!(
            resolve_metal_engine_exec_with(
                &custom_cmd,
                None,
                true,
                &cache_dir,
                false,
                Some(metal_bin),
            ),
            None
        );
    }
}
