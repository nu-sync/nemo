//! Persistent single-helper `twin-engine` supervisor, binary UDS client, and
//! direct-from-worker delivery thread.
//!
//! Enforces:
//! - `Fast.tla`: `helpers <= 1` (`NoOverlap`), confirmed `killpg(SIGKILL)` + `wait()`
//!   reaping before process slot reuse (`Reap` / `NoPrematureIdle`), `NoCanceledPaste`,
//!   and `NoCanceledRetry`.
//! - `Offline.tla`: fail-closed `/usr/bin/sandbox-exec` Seatbelt confinement on child
//!   `twin-engine` (`InferenceConfined`) and owner-only `0700`/`0600` UDS transport.
//! - Zero-poll readiness (`READY\n` over stdout pipe) + POSIX self-pipe `poll(2)`
//!   for immediate cancellation wakeups without spinning or spawning extra threads.
//! - Direct-from-worker clipboard + `CGEventPost(Cmd+V)` delivery on `FinalText`
//!   (ZERO AppKit runloop bounce, ZERO ephemeral thread spawns).

use crate::{
    delivery::{DeliveryOutcome, DeliverySink, LastDictation, deliver_transcript},
    engine_launcher::{EngineLauncher, LauncherEvent},
    sandbox::ENGINE_LOCAL_ONLY_PROFILE,
    telemetry::Telemetry,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::{
    collections::HashSet,
    fs,
    io::{self, BufWriter, Read, Write},
    os::fd::{AsRawFd, RawFd},
    os::unix::{fs::PermissionsExt, net::UnixStream, process::CommandExt},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tempfile::TempDir;
use twin_protocol::{
    FLAG_CLEAN_MODE, FLAG_WANT_DRAFT, FinalMetrics, Op, decode_draft_event, decode_final_text,
    encode_audio_chunk, encode_stop_tail, read_frame, write_frame,
};

const READY_TIMEOUT: Duration = Duration::from_secs(120);
const FINAL_TIMEOUT: Duration = Duration::from_secs(60);
const CANCEL_ACK_TIMEOUT: Duration = Duration::from_millis(500);
const UNLOAD_GRACE: Duration = Duration::from_millis(500);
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
    let path = std::path::Path::new(raw);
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

#[derive(Clone, Debug)]
pub struct EngineWorkerConfig {
    pub engine_cmd: PathBuf,
    pub model_dir: PathBuf,
    pub sandbox: bool,
    pub extra_env: Vec<(String, String)>,
    pub idle_unload: Duration,
    pub remove_trailing_period: bool,
    pub paste_enabled: bool,
    pub clean_transcript: bool,
}

#[derive(Debug)]
pub enum EngineCmd {
    /// Warm / pre-spawn `twin-engine` ahead of or overlapping with recording startup.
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
        session_id: u32,
        error: String,
    },
    PrepareFailed {
        error: String,
    },
}

/// Self-pipe wakeup primitive (`pipe(2)`) so cancellation interrupts `poll(2)` immediately
/// without polling loops or extra threads.
struct WakePipe {
    read_fd: RawFd,
    write_fd: RawFd,
}

impl WakePipe {
    fn new() -> Result<Self> {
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
        Ok(Self {
            read_fd: fds[0],
            write_fd: fds[1],
        })
    }

    fn wake(&self) {
        let byte: u8 = 1;
        unsafe {
            let _ = libc::write(self.write_fd, (&byte as *const u8).cast(), 1);
        }
    }

    fn drain(&self) {
        let mut buf = [0u8; 64];
        loop {
            let n = unsafe { libc::read(self.read_fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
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

/// Cloneable handle to send commands or immediate cancellation wakeups to `EngineWorker`.
#[derive(Clone)]
pub struct EngineWorkerHandle {
    tx: mpsc::Sender<EngineCmd>,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
}

impl EngineWorkerHandle {
    pub fn send(&self, cmd: EngineCmd) {
        let _ = self.tx.send(cmd);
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

/// Owns the persistent `twin-engine-worker` thread and reaps its child on `Drop`.
pub struct EngineWorker {
    handle: EngineWorkerHandle,
    join: Option<JoinHandle<()>>,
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
        let (tx, rx) = mpsc::channel();
        let wake = Arc::new(WakePipe::new()?);
        let shutting_down = Arc::new(AtomicBool::new(false));
        let active_helpers = Arc::new(AtomicUsize::new(0));
        let engine_pid = Arc::new(AtomicU32::new(0));

        let handle = EngineWorkerHandle {
            tx,
            wake: Arc::clone(&wake),
            shutting_down: Arc::clone(&shutting_down),
            active_helpers: Arc::clone(&active_helpers),
            engine_pid: Arc::clone(&engine_pid),
        };

        let join = thread::Builder::new()
            .name("twin-engine-worker".into())
            .spawn(move || {
                run_engine_worker(
                    cfg,
                    launcher,
                    rx,
                    wake,
                    shutting_down,
                    active_helpers,
                    engine_pid,
                    delivery_sink,
                    last_dictation,
                    telemetry,
                    on_event,
                );
            })
            .context("spawn twin-engine-worker")?;

        Ok(Self {
            handle,
            join: Some(join),
        })
    }

    pub fn handle(&self) -> EngineWorkerHandle {
        self.handle.clone()
    }

    pub fn shutdown(&mut self) {
        self.handle.shutting_down.store(true, Ordering::Release);
        self.handle.wake_cancel();
        let _ = self.handle.tx.send(EngineCmd::Shutdown);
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
    _run_dir: TempDir,
    sock_path: PathBuf,
    child: LiveEngineChild,
    stream: UnixStream,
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
                events: libc::POLLIN,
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
        if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            return Ok(PollResult::Readable);
        }
    }
}

/// Build the minimal allowlisted environment passed to `twin-engine`.
fn build_engine_env(cfg: &EngineWorkerConfig) -> Vec<(String, String)> {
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
    if let Some(py) = validated_python_override(std::env::var_os("NEMO_TWIN_PYTHON").as_deref()) {
        env.push(("NEMO_TWIN_PYTHON".into(), py.to_string_lossy().into_owned()));
    }
    for (k, v) in &cfg.extra_env {
        env.push((k.clone(), v.clone()));
    }
    env
}

/// Construct the spawned `twin-engine` command with `env_clear()`, a minimal fixed
/// allowlist (`PATH` covering standard `uv`/Homebrew/Nix/system dirs, `HOME`,
/// `UV_CACHE_DIR`, and validated absolute executable `NEMO_TWIN_PYTHON`), optional
/// explicit `extra_env`, and fail-closed Seatbelt confinement when `cfg.sandbox` is enabled.
///
/// Never inherits the parent process's `PATH`, tokens, or secrets.
pub fn build_engine_command(cfg: &EngineWorkerConfig, sock_path: &std::path::Path) -> Command {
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
        .arg(sock_path)
        .env_clear();
    for (k, v) in build_engine_env(cfg) {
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
    live: Option<LiveEngine>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
}

enum SpawnOutcome {
    Ready { load_ms: f64 },
    Canceled,
}

impl EngineSupervisor {
    fn new(
        cfg: EngineWorkerConfig,
        launcher: Option<EngineLauncher>,
        active_helpers: Arc<AtomicUsize>,
        engine_pid: Arc<AtomicU32>,
        wake: Arc<WakePipe>,
        shutting_down: Arc<AtomicBool>,
    ) -> Self {
        Self {
            cfg,
            launcher,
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

    fn spawn_engine(&mut self, canceled: &AtomicBool) -> Result<SpawnOutcome> {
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
            .prefix("nemo-twin-")
            .tempdir()
            .context("create twin run dir")?;
        fs::set_permissions(run_dir.path(), fs::Permissions::from_mode(0o700))
            .context("chmod 0700 twin run dir")?;
        let sock_path = run_dir.path().join("engine.sock");

        let child_handle = if let Some(launcher) = self.launcher.as_mut() {
            let env = build_engine_env(&self.cfg);
            launcher.send_spawn(&self.cfg.engine_cmd, &self.cfg.model_dir, &sock_path, &env)?;

            let deadline = Instant::now() + READY_TIMEOUT;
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
                            break Err(anyhow!(
                                "twin-engine timed out waiting for READY after {} s",
                                READY_TIMEOUT.as_secs()
                            ));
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
                        break Err(anyhow!("twin-engine reaped unexpectedly during startup"));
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
                    return Ok(SpawnOutcome::Canceled);
                }
                Err(err) => {
                    let _ = launcher.reap_child_sync();
                    self.engine_pid.store(0, Ordering::Release);
                    if spawned_counted {
                        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    }
                    let _ = fs::remove_file(&sock_path);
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
            let mut cmd = build_engine_command(&self.cfg, &sock_path);

            let mut child = cmd.spawn().with_context(|| {
                format!(
                    "failed to spawn twin-engine {}",
                    self.cfg.engine_cmd.display()
                )
            })?;
            let pid = child.id();
            let prev = self.active_helpers.fetch_add(1, Ordering::AcqRel);
            debug_assert_eq!(prev, 0, "helpers exceeded 1");
            self.engine_pid.store(pid, Ordering::Release);

            let mut stdout = child
                .stdout
                .take()
                .ok_or_else(|| anyhow!("missing twin-engine stdout pipe"))?;
            let stdout_fd = stdout.as_raw_fd();
            let deadline = Instant::now() + READY_TIMEOUT;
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
                        break Err(anyhow!(
                            "twin-engine timed out waiting for READY after {} s",
                            READY_TIMEOUT.as_secs()
                        ));
                    }
                    Ok(PollResult::Readable) => {
                        let mut byte = [0u8; 1];
                        match stdout.read(&mut byte) {
                            Ok(0) => {
                                let partial = String::from_utf8_lossy(&line_bytes);
                                break Err(anyhow!(
                                    "twin-engine exited before READY (got {:?})",
                                    partial.trim()
                                ));
                            }
                            Ok(_) => {
                                line_bytes.push(byte[0]);
                                if byte[0] == b'\n' || line_bytes.len() >= 128 {
                                    let line = String::from_utf8_lossy(&line_bytes);
                                    if line.trim() == "READY" {
                                        break Ok(true);
                                    }
                                    break Err(anyhow!(
                                        "unexpected twin-engine readiness line: {:?}",
                                        line.trim()
                                    ));
                                }
                            }
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(e) => break Err(e).context("read twin-engine READY line"),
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
                    return Ok(SpawnOutcome::Canceled);
                }
                Err(err) => {
                    let status = reap_child(&mut child);
                    self.engine_pid.store(0, Ordering::Release);
                    self.active_helpers.fetch_sub(1, Ordering::AcqRel);
                    let _ = fs::remove_file(&sock_path);
                    return Err(err.context(format!("exit={status:?}")));
                }
                Ok(true) => LiveEngineChild::Direct(child),
            }
        };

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
                return Err(err);
            }
        };
        stream.set_read_timeout(Some(FINAL_TIMEOUT))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;

        let load_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.live = Some(LiveEngine {
            _run_dir: run_dir,
            sock_path,
            child: child_handle,
            stream,
        });
        Ok(SpawnOutcome::Ready { load_ms })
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
        self.engine_pid.store(0, Ordering::Release);
        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// Immediate confirmed process-group kill + `wait()` reap (`Fast.tla`: `Reap`).
    fn force_reap(&mut self) -> bool {
        let Some(mut live) = self.live.take() else {
            return false;
        };
        match &mut live.child {
            LiveEngineChild::Direct(child) => {
                let _ = reap_child(child);
            }
            LiveEngineChild::Launched => {
                if let Some(launcher) = self.launcher.as_mut() {
                    let _ = launcher.reap_child_sync();
                }
            }
        }
        let _ = fs::remove_file(&live.sock_path);
        self.engine_pid.store(0, Ordering::Release);
        self.active_helpers.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// Non-blocking drain of any already-buffered `Op::DraftEvent` frames on the UDS socket.
    fn drain_drafts(
        &mut self,
        active_session_id: u32,
        canceled: &AtomicBool,
        on_event: &Arc<dyn Fn(EngineEvent) + Send + Sync>,
    ) -> Result<()> {
        let Some(live) = self.live.as_mut() else {
            return Ok(());
        };
        let fd = live.stream.as_raw_fd();
        loop {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
            if rc <= 0 || (pfd.revents & libc::POLLIN == 0) {
                break;
            }
            let frame = read_frame(&mut live.stream)?;
            if frame.op == Op::DraftEvent
                && frame.session_id == active_session_id
                && !canceled.load(Ordering::Acquire)
                && let Ok((revision, text)) = decode_draft_event(&frame.payload)
            {
                // Drafts ONLY go to UI — NEVER to DeliverySink or LastDictation!
                on_event(EngineEvent::Draft {
                    session_id: active_session_id,
                    revision,
                    text,
                });
            }
        }
        Ok(())
    }

    /// Send `Op::Cancel` for a recording session and wait briefly for `Op::Ack`.
    /// Returns `Ok(false)` if engine cleanly acknowledged and stayed warm, or
    /// `Ok(true)` if engine had to be reaped.
    fn cancel_warm_session(&mut self, session_id: u32) -> bool {
        let Some(live) = self.live.as_mut() else {
            return false;
        };
        if write_frame(&mut live.stream, Op::Cancel, 0, session_id, &[]).is_err()
            || live.stream.flush().is_err()
        {
            return self.force_reap();
        }
        let deadline = Instant::now() + CANCEL_ACK_TIMEOUT;
        let fd = live.stream.as_raw_fd();
        let never_cancel = AtomicBool::new(false);
        loop {
            match poll_fd_or_cancel(fd, &self.wake, &never_cancel, &self.shutting_down, deadline) {
                Ok(PollResult::Readable) => match read_frame(&mut live.stream) {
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

#[allow(clippy::too_many_arguments)]
fn run_engine_worker(
    cfg: EngineWorkerConfig,
    launcher: Option<EngineLauncher>,
    rx: mpsc::Receiver<EngineCmd>,
    wake: Arc<WakePipe>,
    shutting_down: Arc<AtomicBool>,
    active_helpers: Arc<AtomicUsize>,
    engine_pid: Arc<AtomicU32>,
    delivery_sink: Arc<dyn DeliverySink>,
    last_dictation: LastDictation,
    telemetry: Telemetry,
    on_event: Arc<dyn Fn(EngineEvent) + Send + Sync>,
) {
    let mut idle_unload = cfg.idle_unload;
    let mut remove_trailing_period = cfg.remove_trailing_period;
    let mut paste_enabled = cfg.paste_enabled;
    let mut clean_transcript = cfg.clean_transcript;
    let mut sup = EngineSupervisor::new(
        cfg,
        launcher,
        active_helpers,
        engine_pid,
        wake,
        Arc::clone(&shutting_down),
    );
    let mut canceled_sessions: HashSet<u32> = HashSet::new();
    let mut session_in_progress = false;

    loop {
        let recv = if sup.is_loaded() && !idle_unload.is_zero() && !session_in_progress {
            rx.recv_timeout(idle_unload)
        } else {
            rx.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };

        let cmd = match recv {
            Ok(cmd) => cmd,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if sup.unload_graceful() {
                    telemetry.emit(None, "model_unload", serde_json::json!({"reason": "idle"}));
                    on_event(EngineEvent::Unloaded { reason: "idle" });
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        match cmd {
            EngineCmd::Prepare {
                session_id,
                canceled,
            } => {
                if canceled.load(Ordering::Acquire) {
                    if let Some(sid) = session_id {
                        canceled_sessions.insert(sid);
                        on_event(EngineEvent::SessionCanceled {
                            session_id: sid,
                            engine_reaped: false,
                        });
                    }
                    continue;
                }
                match sup.ensure_loaded(&canceled) {
                    Ok(Some(SpawnOutcome::Ready { load_ms })) => {
                        telemetry.emit(
                            session_id,
                            "model_load",
                            serde_json::json!({
                                "load_ms": load_ms,
                                "sandbox": sup.cfg.sandbox,
                                "success": true,
                            }),
                        );
                        on_event(EngineEvent::Loaded { load_ms });
                    }
                    Ok(Some(SpawnOutcome::Canceled)) => {
                        if let Some(sid) = session_id {
                            canceled_sessions.insert(sid);
                            on_event(EngineEvent::SessionCanceled {
                                session_id: sid,
                                engine_reaped: true,
                            });
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        telemetry.emit(
                            session_id,
                            "model_load",
                            serde_json::json!({
                                "success": false,
                                "error": format!("{err:#}"),
                            }),
                        );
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
                if canceled_sessions.contains(&session_id) || canceled.load(Ordering::Acquire) {
                    continue;
                }
                session_in_progress = true;
                match sup.ensure_loaded(&canceled) {
                    Ok(Some(SpawnOutcome::Ready { load_ms })) => {
                        telemetry.emit(
                            Some(session_id),
                            "model_load",
                            serde_json::json!({
                                "load_ms": load_ms,
                                "sandbox": sup.cfg.sandbox,
                                "success": true,
                            }),
                        );
                        on_event(EngineEvent::Loaded { load_ms });
                    }
                    Ok(Some(SpawnOutcome::Canceled)) => {
                        canceled_sessions.insert(session_id);
                        session_in_progress = false;
                        on_event(EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped: true,
                        });
                        continue;
                    }
                    Ok(None) => {}
                    Err(err) => {
                        // Do not abort capture on cold load failure yet; `StopTail` will report cleanly.
                        telemetry.emit(
                            Some(session_id),
                            "audio_stream_load_error",
                            serde_json::json!({"error": format!("{err:#}")}),
                        );
                        continue;
                    }
                }

                if let Some(live) = sup.live.as_mut() {
                    let payload = encode_audio_chunk(sample_offset, &samples);
                    let mut flags = 0u8;
                    if want_draft {
                        flags |= FLAG_WANT_DRAFT;
                    }
                    if clean_transcript {
                        flags |= FLAG_CLEAN_MODE;
                    }
                    let write_res =
                        write_frame(&mut live.stream, Op::Audio16k, flags, session_id, &payload)
                            .and_then(|()| live.stream.flush().context("flush Audio16k frame"));
                    if write_res.is_err() {
                        // Engine socket broken; reap cleanly so `StopTail` can recover or report.
                        let _ = sup.force_reap();
                        continue;
                    }
                    if sup.drain_drafts(session_id, &canceled, &on_event).is_err() {
                        let _ = sup.force_reap();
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
                session_in_progress = false;
                if canceled_sessions.remove(&session_id) || canceled.load(Ordering::Acquire) {
                    let reaped = sup.cancel_warm_session(session_id);
                    on_event(EngineEvent::SessionCanceled {
                        session_id,
                        engine_reaped: reaped,
                    });
                    continue;
                }

                // Ensure engine is ready (handles cold start or crash during recording).
                let freshly_spawned = match sup.ensure_loaded(&canceled) {
                    Ok(Some(SpawnOutcome::Ready { load_ms })) => {
                        telemetry.emit(
                            Some(session_id),
                            "model_load",
                            serde_json::json!({
                                "load_ms": load_ms,
                                "sandbox": sup.cfg.sandbox,
                                "success": true,
                            }),
                        );
                        on_event(EngineEvent::Loaded { load_ms });
                        true
                    }
                    Ok(Some(SpawnOutcome::Canceled)) => {
                        canceled_sessions.insert(session_id);
                        on_event(EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped: true,
                        });
                        continue;
                    }
                    Ok(None) => false,
                    Err(err) => {
                        telemetry.emit(
                            Some(session_id),
                            "dictation",
                            serde_json::json!({
                                "outcome": "failed",
                                "phase": "transcription",
                                "error": format!("{err:#}"),
                            }),
                        );
                        on_event(EngineEvent::SessionFailed {
                            session_id,
                            error: format!("{err:#}"),
                        });
                        continue;
                    }
                };

                let ipc_start = Instant::now();
                let finish_res = execute_stop_tail(
                    &mut sup,
                    session_id,
                    total_samples,
                    crc32,
                    &tail,
                    &full_16k,
                    freshly_spawned,
                    clean_transcript,
                    &canceled,
                );

                match finish_res {
                    Ok(StopTailResult::Canceled) => {
                        // In-flight `StopTail` was canceled: confirm reap (`Fast.tla`).
                        let reaped = sup.force_reap();
                        canceled_sessions.insert(session_id);
                        telemetry.emit(
                            Some(session_id),
                            "dictation",
                            serde_json::json!({
                                "outcome": "canceled",
                                "phase": "transcription",
                                "engine_reaped": reaped,
                            }),
                        );
                        on_event(EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped: reaped,
                        });
                    }
                    Ok(StopTailResult::Final { text, metrics }) => {
                        let ipc_and_engine_ms = ipc_start.elapsed().as_secs_f64() * 1000.0;

                        // ---- DIRECT-FROM-WORKER DELIVERY (ZERO UI RUNLOOP BOUNCE) ----
                        let delivery_start = Instant::now();
                        let delivery_res = deliver_transcript(
                            &text,
                            remove_trailing_period,
                            paste_enabled,
                            &canceled,
                            delivery_sink.as_ref(),
                            &last_dictation,
                        );
                        let delivery_ms = delivery_start.elapsed().as_secs_f64() * 1000.0;
                        let stop_to_dispatch_ms = stopped_at.elapsed().as_secs_f64() * 1000.0;

                        // ---- ONLY AFTER DISPATCH: NOTIFY UI + BACKGROUND TELEMETRY ----
                        match delivery_res {
                            Ok(outcome) => {
                                on_event(EngineEvent::Delivered {
                                    session_id,
                                    outcome,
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
                                        | DeliveryOutcome::CopiedAccessibilityMissing
                                );
                                telemetry.emit(
                                    Some(session_id),
                                    "delivery",
                                    serde_json::json!({
                                        "dictation": session_id,
                                        "speech_profile": crate::model_store::PROFILE_NAME,
                                        "clean_transcript": clean_transcript,
                                        "success": delivered_ok,
                                        "reused_model": !freshly_spawned,
                                        "outcome": outcome.as_str(),
                                        "delivery_target": outcome.target_str(),
                                        "stop_to_dispatch_ms": stop_to_dispatch_ms,
                                        "audio_finalize_ms": audio_finalize_ms,
                                        "ipc_and_engine_ms": ipc_and_engine_ms,
                                        "delivery_ms": delivery_ms,
                                        "audio_seconds": audio_seconds,
                                        "dropped_frames": dropped_frames,
                                        "decision": metrics.decision().as_str(),
                                        "streamed": metrics.streamed != 0,
                                        "encode_ms": metrics.encode_ms,
                                        "ctc_ms": metrics.ctc_ms,
                                        "score_ms": metrics.score_ms,
                                        "pending_ms": metrics.pending_ms,
                                        "total_engine_ms": metrics.total_engine_ms,
                                        "phys_footprint_mb": metrics.phys_footprint_mb,
                                        "output_tokens": metrics.output_tokens,
                                    }),
                                );
                                telemetry.emit(
                                    Some(session_id),
                                    "dictation",
                                    serde_json::json!({
                                        "dictation": session_id,
                                        "speech_profile": crate::model_store::PROFILE_NAME,
                                        "clean_transcript": clean_transcript,
                                        "outcome": if delivered_ok {
                                            "delivered"
                                        } else if outcome == DeliveryOutcome::Empty {
                                            "empty"
                                        } else {
                                            "canceled"
                                        },
                                        "phase": "delivery",
                                        "audio_seconds": audio_seconds,
                                        "stop_to_dispatch_ms": stop_to_dispatch_ms,
                                        "decision": metrics.decision().as_str(),
                                    }),
                                );
                            }
                            Err(err) => {
                                let msg = format!("{err:#}");
                                on_event(EngineEvent::SessionFailed {
                                    session_id,
                                    error: msg.clone(),
                                });
                                telemetry.emit(
                                    Some(session_id),
                                    "dictation",
                                    serde_json::json!({
                                        "outcome": "failed",
                                        "phase": "delivery",
                                        "error": msg,
                                    }),
                                );
                            }
                        }
                    }
                    Err(err) => {
                        let _ = sup.force_reap();
                        let msg = format!("{err:#}");
                        on_event(EngineEvent::SessionFailed {
                            session_id,
                            error: msg.clone(),
                        });
                        telemetry.emit(
                            Some(session_id),
                            "dictation",
                            serde_json::json!({
                                "outcome": "failed",
                                "phase": "transcription",
                                "error": msg,
                            }),
                        );
                    }
                }
            }
            EngineCmd::CancelSession { session_id } => {
                session_in_progress = false;
                // Avoid double-emitting if StopTail/Prepare already handled this session.
                if canceled_sessions.remove(&session_id) {
                    continue;
                }
                canceled_sessions.insert(session_id);
                let reaped = sup.cancel_warm_session(session_id);
                telemetry.emit(
                    Some(session_id),
                    "dictation",
                    serde_json::json!({
                        "outcome": "canceled",
                        "phase": "recording",
                        "engine_reaped": reaped,
                    }),
                );
                on_event(EngineEvent::SessionCanceled {
                    session_id,
                    engine_reaped: reaped,
                });
            }
            EngineCmd::DiscardSession { session_id } => {
                session_in_progress = false;
                canceled_sessions.insert(session_id);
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
                sup.unload_graceful();
                break;
            }
        }
    }
}

enum StopTailResult {
    Final { text: String, metrics: FinalMetrics },
    Canceled,
}

#[allow(clippy::too_many_arguments)]
fn execute_stop_tail(
    sup: &mut EngineSupervisor,
    session_id: u32,
    total_samples: u64,
    crc32: u32,
    tail: &[f32],
    full_16k: &[f32],
    send_full_directly: bool,
    clean_transcript: bool,
    canceled: &AtomicBool,
) -> Result<StopTailResult> {
    if canceled.load(Ordering::Acquire) {
        return Ok(StopTailResult::Canceled);
    }
    let live = sup
        .live
        .as_mut()
        .ok_or_else(|| anyhow!("engine not running during StopTail"))?;
    let flags = if clean_transcript { FLAG_CLEAN_MODE } else { 0 };

    if send_full_directly {
        let payload = encode_stop_tail(full_16k.len() as u64, crc32, full_16k);
        let mut writer = BufWriter::new(&mut live.stream);
        write_frame(&mut writer, Op::FullAudio, flags, session_id, &payload)?;
        writer.flush()?;
    } else {
        let payload = encode_stop_tail(total_samples, crc32, tail);
        let mut writer = BufWriter::new(&mut live.stream);
        write_frame(&mut writer, Op::StopTail, flags, session_id, &payload)?;
        writer.flush()?;
    }

    let deadline = Instant::now() + FINAL_TIMEOUT;
    let fd = live.stream.as_raw_fd();
    loop {
        match poll_fd_or_cancel(fd, &sup.wake, canceled, &sup.shutting_down, deadline)? {
            PollResult::Canceled => return Ok(StopTailResult::Canceled),
            PollResult::TimedOut => bail!("twin-engine timed out waiting for FinalText"),
            PollResult::Readable => {
                let frame = read_frame(&mut live.stream)?;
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
                        let full_payload = encode_stop_tail(full_16k.len() as u64, crc32, full_16k);
                        write_frame(
                            &mut live.stream,
                            Op::FullAudio,
                            flags,
                            session_id,
                            &full_payload,
                        )?;
                        live.stream.flush()?;
                    }
                    Op::FinalText => {
                        let (text, metrics) = decode_final_text(&frame.payload)?;
                        if canceled.load(Ordering::Acquire) {
                            return Ok(StopTailResult::Canceled);
                        }
                        return Ok(StopTailResult::Final { text, metrics });
                    }
                    Op::Error => {
                        let msg = String::from_utf8_lossy(&frame.payload);
                        bail!("twin-engine error: {msg}");
                    }
                    other => {
                        bail!("unexpected op {other:?} while awaiting FinalText");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_command_clears_parent_env_and_applies_minimal_allowlist() {
        let cfg = EngineWorkerConfig {
            engine_cmd: PathBuf::from("/runtime/twin-engine"),
            model_dir: PathBuf::from("/models/48365bd"),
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
                        | "NEMO_TWIN_PYTHON"
                        | "NEMO_COHERE_DECODER_Q8"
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
}
