//! Pre-confined `engine-launcher` helper for macOS Seatbelt microphone isolation
//! (`Offline.tla` + `Capture.tla`).
//!
//! Why this exists: macOS `sandbox_apply` refuses to switch a process from one
//! Seatbelt profile (`local-only.sb`, which allows `device-microphone` for
//! `CoreAudioCapture`) to a *different* profile (`engine-local-only.sb`, which
//! adds `(deny device-microphone)`), returning `EPERM` even when the child
//! profile is strictly more restrictive.
//!
//! Mirroring [`crate::downloader::Downloader`], the live daemon spawns a tiny
//! `engine-launcher` subprocess BEFORE calling `confine_local_only()`. The
//! launcher immediately applies `confine_engine_local_only()` (fail-closed
//! `(deny network*)(deny device-microphone)`) before acknowledging `"ready\n"`,
//! so every `nemo-engine` (Python/MLX) subprocess it subsequently spawns inherits
//! kernel-enforced network AND microphone denial with zero hot-path IPC overhead
//! (audio/inference still talk directly over the owner-only `0600` UDS socket).

use crate::{engine_stderr::StderrTail, sandbox};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    os::{
        fd::{AsRawFd, RawFd},
        unix::process::CommandExt,
    },
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum LauncherRequest {
    Spawn {
        engine_cmd: String,
        #[serde(default)]
        args: Vec<String>,
        model_dir: String,
        socket: String,
        #[serde(default)]
        shared_socket: Option<String>,
        env: Vec<(String, String)>,
    },
    Reap,
    WaitGraceful {
        grace_ms: u64,
    },
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LauncherEvent {
    Spawned { pid: u32 },
    Ready,
    Failed { error: String },
    Reaped,
}

/// Parent-side handle to the pre-confined `engine-launcher` subprocess.
pub struct EngineLauncher {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    read_buf: Vec<u8>,
    awaiting_reap: bool,
}

impl EngineLauncher {
    /// Spawn `current_exe() engine-launcher --parent-pid <pid>` with `.env_clear()`
    /// and wait until it confirms fail-closed `ENGINE_LOCAL_ONLY_PROFILE` confinement.
    pub fn spawn() -> Result<Self> {
        let mut command = Command::new(std::env::current_exe()?);
        command
            .arg("engine-launcher")
            .arg("--parent-pid")
            .arg(std::process::id().to_string())
            .env_clear();
        Self::start(&mut command)
    }

    /// Spawn a custom launcher command (used by unit tests to launch the test binary
    /// in launcher mode).
    pub fn start(command: &mut Command) -> Result<Self> {
        let mut child = command
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("Cannot start the confined engine launcher")?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        set_nonblocking(stdout.as_raw_fd()).inspect_err(|_| {
            let _ = kill_and_wait(&mut child);
        })?;

        let mut launcher = Self {
            child,
            stdin,
            stdout,
            read_buf: Vec::with_capacity(256),
            awaiting_reap: false,
        };
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        let greeting = launcher
            .read_line_until(deadline)
            .context("Engine launcher did not become ready")?;
        ensure!(
            greeting.trim() == "ready",
            "Invalid engine launcher greeting: {:?}",
            greeting.trim()
        );
        Ok(launcher)
    }

    pub fn stdout_fd(&self) -> RawFd {
        self.stdout.as_raw_fd()
    }

    pub fn has_buffered_line(&self) -> bool {
        self.read_buf.contains(&b'\n')
    }

    /// Ask the confined launcher to spawn `nemo-engine` with explicit allowlisted env.
    pub fn send_spawn(
        &mut self,
        engine_cmd: &Path,
        model_dir: &Path,
        socket: &Path,
        env: &[(String, String)],
    ) -> Result<()> {
        self.send_spawn_with_args(engine_cmd, &[], model_dir, socket, env)
    }

    /// Ask the confined launcher to spawn `engine_cmd` with leading arguments (e.g.
    /// direct `python3 -B nemo-engine.py` on cache hit) and explicit allowlisted env.
    pub fn send_spawn_with_args(
        &mut self,
        engine_cmd: &Path,
        args: &[String],
        model_dir: &Path,
        socket: &Path,
        env: &[(String, String)],
    ) -> Result<()> {
        self.send_spawn_with_shared_socket(engine_cmd, args, model_dir, socket, None, env)
    }

    /// Ask the confined launcher to spawn `engine_cmd` with leading arguments, an optional
    /// well-known shared socket path, and explicit allowlisted env.
    pub fn send_spawn_with_shared_socket(
        &mut self,
        engine_cmd: &Path,
        args: &[String],
        model_dir: &Path,
        socket: &Path,
        shared_socket: Option<&Path>,
        env: &[(String, String)],
    ) -> Result<()> {
        ensure!(!self.awaiting_reap, "previous engine exit is unconfirmed");
        self.send(&LauncherRequest::Spawn {
            engine_cmd: engine_cmd.to_string_lossy().into_owned(),
            args: args.to_vec(),
            model_dir: model_dir.to_string_lossy().into_owned(),
            socket: socket.to_string_lossy().into_owned(),
            shared_socket: shared_socket.map(|p| p.to_string_lossy().into_owned()),
            env: env.to_vec(),
        })
    }

    /// Ask the launcher to immediately `killpg(SIGKILL)` + `wait()` the active engine
    /// and wait for confirmed `"reaped"` acknowledgement (`Fast.tla`).
    pub fn reap_child_sync(&mut self) -> Result<()> {
        self.reap_child_until(Instant::now() + CONTROL_TIMEOUT)
    }

    pub fn reap_child_until(&mut self, deadline: Instant) -> Result<()> {
        self.retire(
            &LauncherRequest::Reap,
            deadline.min(Instant::now() + CONTROL_TIMEOUT),
        )
    }

    /// Ask the launcher to wait up to `grace` for graceful exit (after `Op::Unload`),
    /// then `killpg(SIGKILL)` + `wait()` and confirm `"reaped"`.
    pub fn wait_graceful_sync(&mut self, grace: Duration) -> Result<()> {
        self.retire(
            &LauncherRequest::WaitGraceful {
                grace_ms: grace.as_millis().clamp(1, u64::MAX as u128) as u64,
            },
            Instant::now() + grace + CONTROL_TIMEOUT,
        )
    }

    fn retire(&mut self, request: &LauncherRequest, deadline: Instant) -> Result<()> {
        // Never queue two retirements. A late acknowledgement must not be mistaken
        // for proof that a subsequent engine has exited.
        if !self.awaiting_reap {
            self.awaiting_reap = true;
            self.send(request)?;
        }
        loop {
            ensure!(
                Instant::now() < deadline,
                "timed out waiting for engine exit"
            );
            match self.read_event_until(deadline)? {
                LauncherEvent::Reaped => {
                    self.awaiting_reap = false;
                    return Ok(());
                }
                LauncherEvent::Ready
                | LauncherEvent::Failed { .. }
                | LauncherEvent::Spawned { .. } => {
                    continue;
                }
            }
        }
    }

    /// Non-blocking attempt to read one complete JSON event line after `poll(2)` reports
    /// `stdout_fd` readable. Returns `Ok(None)` if only a partial line is available so far.
    pub fn try_read_event_nonblocking(&mut self) -> Result<Option<LauncherEvent>> {
        if let Some(line) = self.take_buffered_line() {
            return Ok(Some(parse_event(&line)?));
        }
        let mut tmp = [0u8; 256];
        loop {
            match self.stdout.read(&mut tmp) {
                Ok(0) => bail!("confined engine launcher exited unexpectedly"),
                Ok(n) => {
                    self.read_buf.extend_from_slice(&tmp[..n]);
                    if let Some(line) = self.take_buffered_line() {
                        return Ok(Some(parse_event(&line)?));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("read engine launcher stdout"),
            }
        }
    }

    fn send(&mut self, req: &LauncherRequest) -> Result<()> {
        let line = serde_json::to_string(req)?;
        writeln!(self.stdin, "{line}").context("write command to engine launcher")?;
        self.stdin.flush().context("flush engine launcher stdin")?;
        Ok(())
    }

    fn take_buffered_line(&mut self) -> Option<String> {
        let pos = self.read_buf.iter().position(|&b| b == b'\n')?;
        let line = String::from_utf8_lossy(&self.read_buf[..pos]).into_owned();
        self.read_buf.drain(..=pos);
        Some(line)
    }

    fn read_line_until(&mut self, deadline: Instant) -> Result<String> {
        if let Some(line) = self.take_buffered_line() {
            return Ok(line);
        }
        let fd = self.stdout.as_raw_fd();
        let mut tmp = [0u8; 256];
        loop {
            let now = Instant::now();
            if now >= deadline {
                bail!("timed out waiting for confined engine launcher");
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
                return Err(err).context("poll engine launcher stdout");
            }
            if rc == 0 {
                bail!("timed out waiting for confined engine launcher");
            }
            match self.stdout.read(&mut tmp) {
                Ok(0) => bail!("confined engine launcher exited before replying"),
                Ok(n) => {
                    self.read_buf.extend_from_slice(&tmp[..n]);
                    if let Some(line) = self.take_buffered_line() {
                        return Ok(line);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("read engine launcher stdout"),
            }
        }
    }

    fn read_event_until(&mut self, deadline: Instant) -> Result<LauncherEvent> {
        let line = self.read_line_until(deadline)?;
        parse_event(&line)
    }

    pub fn shutdown(&mut self) {
        let _ = self.send(&LauncherRequest::Shutdown);
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                _ => {
                    let _ = kill_and_wait(&mut self.child);
                    return;
                }
            }
        }
    }
}

impl Drop for EngineLauncher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn parse_event(line: &str) -> Result<LauncherEvent> {
    serde_json::from_str(line.trim())
        .with_context(|| format!("invalid engine launcher event JSON: {:?}", line.trim()))
}

fn set_nonblocking(fd: RawFd) -> Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    ensure!(flags >= 0, io::Error::last_os_error());
    let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    ensure!(rc >= 0, io::Error::last_os_error());
    Ok(())
}

fn kill_and_wait(child: &mut Child) -> Option<std::process::ExitStatus> {
    let pid = child.id() as libc::pid_t;
    if pid > 0 {
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
    }
    child.wait().ok()
}

/// An error terminates the launcher without sending Reaped. Only an observed
/// exit (or a slot that was already empty) permits another Spawn.
fn retire_active(
    active: &Mutex<Option<Child>>,
    grace: Option<Instant>,
) -> Result<Option<std::process::ExitStatus>> {
    let mut slot = active.lock().ok().context("launcher child lock poisoned")?;
    let Some(child) = slot.as_mut() else {
        return Ok(None);
    };
    let status = loop {
        if grace.is_some_and(|until| Instant::now() < until) {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(_) => {}
            }
        }
        break kill_and_wait(child).context("cannot confirm engine exit")?;
    };
    *slot = None;
    Ok(Some(status))
}

fn emit_event(out: &mut impl Write, ev: &LauncherEvent) -> Result<()> {
    let line = serde_json::to_string(ev)?;
    writeln!(out, "{line}")?;
    out.flush()?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParentWatchOutcome {
    ParentExited,
    Stopped,
}

struct FdGuard(RawFd);

impl Drop for FdGuard {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

/// Zero-wakeup parent-exit monitor using macOS `kqueue(2)` `EVFILT_PROC` + `NOTE_EXIT`.
///
/// Parks in the kernel with zero periodic timers until `parent` exits or `stop_read_fd`
/// becomes readable. Handles `ESRCH` cleanly when `parent` has already exited before
/// registration, and verifies `getppid() == parent` when `verify_ppid` is true.
fn wait_for_parent_exit_kqueue(
    parent: libc::pid_t,
    stop_read_fd: Option<RawFd>,
    verify_ppid: bool,
) -> io::Result<ParentWatchOutcome> {
    if verify_ppid && unsafe { libc::getppid() } != parent {
        return Ok(ParentWatchOutcome::ParentExited);
    }
    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err(io::Error::last_os_error());
    }
    let _kq_guard = FdGuard(kq);

    let changes = [
        libc::kevent {
            ident: parent as usize,
            filter: libc::EVFILT_PROC,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
            fflags: libc::NOTE_EXIT,
            data: 0,
            udata: std::ptr::null_mut(),
        },
        libc::kevent {
            ident: stop_read_fd.unwrap_or(0) as usize,
            filter: libc::EVFILT_READ,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
            fflags: 0,
            data: 0,
            udata: std::ptr::null_mut(),
        },
    ];
    let nchanges = if stop_read_fd.is_some() { 2 } else { 1 };
    let mut reg_out = [unsafe { std::mem::zeroed::<libc::kevent>() }; 2];
    let zero_timeout = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };

    // Register filters with a zero timeout so `EV_ERROR` (e.g. `ESRCH` if parent already
    // exited) is observed immediately without blocking.
    let reg_rc = loop {
        let rc = unsafe {
            libc::kevent(
                kq,
                changes.as_ptr(),
                nchanges,
                reg_out.as_mut_ptr(),
                nchanges,
                &zero_timeout,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if err.raw_os_error() == Some(libc::ESRCH) {
                return Ok(ParentWatchOutcome::ParentExited);
            }
            return Err(err);
        }
        break rc;
    };

    for ev in &reg_out[..reg_rc as usize] {
        if ev.flags & libc::EV_ERROR != 0 {
            let code = ev.data as i32;
            if ev.filter == libc::EVFILT_PROC && code == libc::ESRCH {
                return Ok(ParentWatchOutcome::ParentExited);
            }
            if code != 0 {
                return Err(io::Error::from_raw_os_error(code));
            }
        } else if ev.filter == libc::EVFILT_PROC {
            return Ok(ParentWatchOutcome::ParentExited);
        } else if ev.filter == libc::EVFILT_READ {
            return Ok(ParentWatchOutcome::Stopped);
        }
    }

    // Re-check ppid after successful registration to close any tiny PID-reuse window.
    if verify_ppid && unsafe { libc::getppid() } != parent {
        return Ok(ParentWatchOutcome::ParentExited);
    }

    // Park indefinitely with ZERO wakeups until parent exits or shutdown pipe fires.
    let mut out = unsafe { std::mem::zeroed::<libc::kevent>() };
    loop {
        let rc = unsafe { libc::kevent(kq, std::ptr::null(), 0, &mut out, 1, std::ptr::null()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc > 0 {
            if out.filter == libc::EVFILT_PROC {
                return Ok(ParentWatchOutcome::ParentExited);
            }
            if out.filter == libc::EVFILT_READ {
                return Ok(ParentWatchOutcome::Stopped);
            }
        }
    }
}

/// Entry point for the internal `engine-launcher` subprocess.
///
/// Immediately applies fail-closed `ENGINE_LOCAL_ONLY_PROFILE` (`(deny network*)`
/// and `(deny device-microphone)`) before acknowledging `"ready\n"`.
pub fn run_worker(parent_pid: u32) -> Result<()> {
    // 1. Confine IMMEDIATELY before any I/O or child spawning (`Capture.tla` + `Offline.tla`).
    sandbox::confine_engine_local_only()?;

    let active_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let shutting_down = Arc::new(AtomicBool::new(false));
    let mut stop_pipe = [-1 as libc::c_int; 2];
    let has_stop_pipe = unsafe { libc::pipe(stop_pipe.as_mut_ptr()) } == 0;
    if has_stop_pipe {
        for &fd in &stop_pipe {
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                let fd_flags = libc::fcntl(fd, libc::F_GETFD);
                libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
            }
        }
    }
    let stop_read_fd = has_stop_pipe.then_some(stop_pipe[0]);
    let stop_write_guard = has_stop_pipe.then_some(FdGuard(stop_pipe[1]));

    // 2. Zero-wakeup `kqueue` parent-death watchdog so an abrupt daemon crash reaps
    //    `nemo-engine` immediately while consuming 0 idle wakeups/hour.
    let watchdog_child = Arc::clone(&active_child);
    let watchdog_stop = Arc::clone(&shutting_down);
    thread::Builder::new()
        .name("nemo-engine-launcher-watchdog".into())
        .spawn(move || {
            let _read_guard = stop_read_fd.map(FdGuard);
            let parent = parent_pid as libc::pid_t;
            match wait_for_parent_exit_kqueue(parent, stop_read_fd, true) {
                Ok(ParentWatchOutcome::Stopped) => return,
                Ok(ParentWatchOutcome::ParentExited) => {}
                Err(_) => {
                    // Fallback only if `kqueue(2)` itself is unavailable.
                    while !watchdog_stop.load(Ordering::Acquire) {
                        let alive = unsafe { libc::getppid() } == parent
                            && (unsafe { libc::kill(parent, 0) } == 0
                                || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM));
                        if !alive {
                            break;
                        }
                        thread::sleep(Duration::from_millis(250));
                    }
                    if watchdog_stop.load(Ordering::Acquire) {
                        return;
                    }
                }
            }
            if watchdog_stop.load(Ordering::Acquire) {
                return;
            }
            if let Ok(mut guard) = watchdog_child.lock()
                && let Some(mut child) = guard.take()
            {
                let _ = kill_and_wait(&mut child);
            }
            unsafe {
                libc::_exit(0);
            }
        })
        .context("spawn engine launcher watchdog")?;

    // 3. Signal confinement complete.
    let stdout = io::stdout();
    let mut out = stdout.lock();
    writeln!(out, "ready")?;
    out.flush()?;

    // 4. Command loop over stdin.
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: LauncherRequest = match serde_json::from_str(trimmed) {
            Ok(req) => req,
            Err(err) => {
                emit_event(
                    &mut out,
                    &LauncherEvent::Failed {
                        error: format!("malformed launcher request: {err}"),
                    },
                )?;
                continue;
            }
        };

        match req {
            LauncherRequest::Spawn {
                engine_cmd,
                args,
                model_dir,
                socket,
                shared_socket,
                env,
            } => {
                // Enforce `Fast.tla` `helpers <= 1` defensively before spawning.
                retire_active(&active_child, None)?;

                let mut cmd = Command::new(&engine_cmd);
                cmd.args(&args)
                    .arg("--model-dir")
                    .arg(&model_dir)
                    .arg("--socket")
                    .arg(&socket);
                if let Some(ref shared) = shared_socket {
                    cmd.arg("--shared-socket").arg(shared);
                }
                cmd.env_clear();
                for (k, v) in env {
                    cmd.env(k, v);
                }
                let (stderr, errors) = StderrTail::capture();
                cmd.stdout(Stdio::piped()).stderr(stderr).process_group(0);

                let spawned = cmd.spawn();
                drop(cmd);
                let mut child = match spawned {
                    Ok(child) => child,
                    Err(err) => {
                        emit_event(
                            &mut out,
                            &LauncherEvent::Failed {
                                error: format!("failed to spawn nemo-engine {engine_cmd}: {err}"),
                            },
                        )?;
                        continue;
                    }
                };
                let pid = child.id();
                let mut child_stdout = match child.stdout.take() {
                    Some(s) => s,
                    None => {
                        kill_and_wait(&mut child).context("cannot confirm engine exit")?;
                        emit_event(
                            &mut out,
                            &LauncherEvent::Failed {
                                error: "missing nemo-engine stdout pipe".into(),
                            },
                        )?;
                        continue;
                    }
                };
                *active_child.lock().expect("launcher child lock poisoned") = Some(child);
                emit_event(&mut out, &LauncherEvent::Spawned { pid })?;

                // Poll child stdout AND parent stdin concurrently so a `Reap` cancel
                // interrupts cold load immediately without blocking!
                let child_fd = child_stdout.as_raw_fd();
                let stdin_fd = libc::STDIN_FILENO;
                let mut ready_bytes = Vec::with_capacity(32);
                let outcome: Result<bool, String> = loop {
                    let mut fds = [
                        libc::pollfd {
                            fd: child_fd,
                            events: libc::POLLIN,
                            revents: 0,
                        },
                        libc::pollfd {
                            fd: stdin_fd,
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
                        break Err(format!("poll child stdout: {err}"));
                    }
                    if fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                        // Parent sent a control command (e.g., Reap or Shutdown) or closed stdin!
                        break Ok(false);
                    }
                    if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                        let mut buf = [0u8; 64];
                        match child_stdout.read(&mut buf) {
                            Ok(0) => {
                                let partial = String::from_utf8_lossy(&ready_bytes);
                                break Err(format!(
                                    "nemo-engine exited before READY (got {:?})",
                                    partial.trim()
                                ));
                            }
                            Ok(n) => {
                                ready_bytes.extend_from_slice(&buf[..n]);
                                if let Some(nl) = ready_bytes.iter().position(|&b| b == b'\n') {
                                    let ready_line = String::from_utf8_lossy(&ready_bytes[..=nl]);
                                    if ready_line.trim() == "READY" {
                                        break Ok(true);
                                    } else {
                                        break Err(format!(
                                            "unexpected nemo-engine readiness line: {:?}",
                                            ready_line.trim()
                                        ));
                                    }
                                } else if ready_bytes.len() >= 128 {
                                    let ready_line = String::from_utf8_lossy(&ready_bytes);
                                    break Err(format!(
                                        "unexpected nemo-engine readiness line: {:?}",
                                        ready_line.trim()
                                    ));
                                }
                            }
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(e) => {
                                break Err(format!("read nemo-engine READY line: {e}"));
                            }
                        }
                    }
                };

                match outcome {
                    Ok(true) => {
                        emit_event(&mut out, &LauncherEvent::Ready)?;
                    }
                    Ok(false) => {
                        // Interrupted by parent command/EOF on stdin; the outer loop will
                        // immediately read and handle `Reap`/`Shutdown`.
                    }
                    Err(err) => {
                        let status = retire_active(&active_child, None)?;
                        let mut error = format!("{err} (exit={status:?})");
                        if let Some(reason) = errors.and_then(|errors| errors.last_line()) {
                            error = format!("{reason}: {error}");
                        }
                        emit_event(&mut out, &LauncherEvent::Failed { error })?;
                    }
                }
            }
            LauncherRequest::Reap => {
                retire_active(&active_child, None)?;
                emit_event(&mut out, &LauncherEvent::Reaped)?;
            }
            LauncherRequest::WaitGraceful { grace_ms } => {
                retire_active(
                    &active_child,
                    Some(Instant::now() + Duration::from_millis(grace_ms)),
                )?;
                emit_event(&mut out, &LauncherEvent::Reaped)?;
            }
            LauncherRequest::Shutdown => {
                break;
            }
        }
    }

    shutting_down.store(true, Ordering::Release);
    if let Some(ref wfd) = stop_write_guard {
        let byte: u8 = 1;
        unsafe {
            let _ = libc::write(wfd.0, (&byte as *const u8).cast(), 1);
        }
    }
    if let Ok(mut guard) = active_child.lock()
        && let Some(mut child) = guard.take()
    {
        let _ = kill_and_wait(&mut child);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retirement_waits_for_exit_before_clearing_slot() {
        let child = Command::new("/bin/sleep")
            .arg("10")
            .process_group(0)
            .spawn()
            .unwrap();
        let active = Mutex::new(Some(child));
        let status = retire_active(&active, None).unwrap().unwrap();
        assert!(!status.success());
        assert!(active.lock().unwrap().is_none());
        assert!(retire_active(&active, None).unwrap().is_none());
    }

    #[test]
    fn reap_obeys_deadline_and_blocks_spawn_until_late_ack() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            r#"echo ready
            read -r request
            echo '{"event":"ready"}'
            sleep 0.1
            echo '{"event":"reaped"}'
            read -r request"#,
        ]);
        let mut launcher = EngineLauncher::start(&mut cmd).unwrap();
        assert!(
            launcher
                .reap_child_until(Instant::now() + Duration::from_millis(10))
                .is_err()
        );
        let path = Path::new("/unused");
        assert!(launcher.send_spawn(path, path, path, &[]).is_err());
        launcher.reap_child_sync().unwrap();
        assert!(!launcher.awaiting_reap);
    }

    #[test]
    fn launcher_exit_without_reaped_is_not_success() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo ready; read -r request; exit 1"]);
        let mut launcher = EngineLauncher::start(&mut cmd).unwrap();
        assert!(launcher.reap_child_sync().is_err());
    }

    #[test]
    fn launcher_rejects_invalid_greeting_and_reaps_child() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "printf 'not-ready\\n'; sleep 10"]);
        let err = EngineLauncher::start(&mut cmd)
            .err()
            .expect("invalid greeting must fail");
        assert!(err.to_string().contains("Invalid engine launcher greeting"));
    }

    #[test]
    fn kqueue_watchdog_detects_live_exit_esrch_and_stop_wakeup() {
        // 1. Live short-lived child process -> wakes promptly on NOTE_EXIT.
        let mut child = Command::new("/bin/sh")
            .args(["-c", "sleep 0.05"])
            .spawn()
            .unwrap();
        let child_pid = child.id() as libc::pid_t;
        let started = Instant::now();
        let outcome = wait_for_parent_exit_kqueue(child_pid, None, false).unwrap();
        let _ = child.wait();
        assert_eq!(outcome, ParentWatchOutcome::ParentExited);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "kqueue EVFILT_PROC should wake immediately on process exit"
        );

        // 2. Already-reaped PID -> ESRCH returns ParentExited immediately without blocking.
        let started = Instant::now();
        let esrch_outcome = wait_for_parent_exit_kqueue(child_pid, None, false).unwrap();
        assert_eq!(esrch_outcome, ParentWatchOutcome::ParentExited);
        assert!(started.elapsed() < Duration::from_secs(2));

        // 3. Shutdown pipe wakes kqueue cleanly while watched process (self) is still alive.
        let mut fds = [-1 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let read_fd = fds[0];
        let write_fd = fds[1];
        let self_pid = std::process::id() as libc::pid_t;
        let handle =
            thread::spawn(move || wait_for_parent_exit_kqueue(self_pid, Some(read_fd), false));
        thread::sleep(Duration::from_millis(20));
        let byte: u8 = 1;
        assert_eq!(
            unsafe { libc::write(write_fd, (&byte as *const u8).cast(), 1) },
            1
        );
        let stop_outcome = handle.join().unwrap().unwrap();
        unsafe {
            libc::close(read_fd);
            libc::close(write_fd);
        }
        assert_eq!(stop_outcome, ParentWatchOutcome::Stopped);
    }
}
