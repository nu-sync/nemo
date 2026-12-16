//! Owner-only local Unix control socket (`control.sock`), single-instance lock (`daemon.lock`),
//! CLI client, and machine-readable status/readiness wire payloads for `nemo-daemon`.
//!
//! Zero idle CPU wakeups: the accept thread sleeps in `poll(2)` on the non-blocking
//! `UnixListener` plus a POSIX self-pipe awakened only on `Drop`.

use crate::state::Activity;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    os::{
        fd::{AsRawFd, RawFd},
        unix::{
            fs::{OpenOptionsExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(3);
const REPLY_TIMEOUT: Duration = Duration::from_secs(5);
const SHUTDOWN_POLL_SLICE: Duration = Duration::from_millis(50);
const MAX_COMMAND_BYTES: u64 = 4096;

/// Directory holding the single-instance lock and control socket (`<data_dir>/run`).
pub fn run_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("run")
}

/// Path to the owner-only control socket (`<data_dir>/run/control.sock`).
pub fn socket_path(data_dir: &Path) -> PathBuf {
    run_dir(data_dir).join("control.sock")
}

/// Path to the single-instance advisory lock file (`<data_dir>/run/daemon.lock`).
pub fn lock_path(data_dir: &Path) -> PathBuf {
    run_dir(data_dir).join("daemon.lock")
}

/// Parsed single-line control commands accepted on `control.sock`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ControlCommand {
    Identity,
    Status,
    StatusJson,
    Readiness,
    Permissions,
    Start,
    Stop,
    Cancel,
    CopyLast,
    Warm,
    Unload,
    Settings,
    Setup,
    Menu,
    Relaunch,
    Quit,
    QuitIfIdle,
    SetClean(bool),
    UpgradeStatus {
        deferred: bool,
    },
    Pause {
        seconds: u64,
        pid: Option<u32>,
        preempt: bool,
        reason: Option<String>,
    },
    Resume,
    Unknown(String),
}

impl ControlCommand {
    /// Parse one trimmed command line received over `control.sock`.
    pub fn parse(line: &str) -> Self {
        let trimmed = line.trim();
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.first().copied() == Some("pause") {
            let mut seconds: u64 = 1800;
            let mut pid: Option<u32> = None;
            let mut preempt = false;
            let mut reason: Option<String> = None;
            let mut i = 1;
            while i < tokens.len() {
                match tokens[i] {
                    "--seconds" => {
                        let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok())
                        else {
                            return Self::Unknown(trimmed.to_owned());
                        };
                        seconds = val;
                        i += 2;
                    }
                    "--pid" => {
                        let Some(val) = tokens.get(i + 1).and_then(|s| s.parse::<u32>().ok())
                        else {
                            return Self::Unknown(trimmed.to_owned());
                        };
                        pid = Some(val);
                        i += 2;
                    }
                    "--preempt" => {
                        preempt = true;
                        i += 1;
                    }
                    "--reason" => {
                        let rest = &tokens[i + 1..];
                        if rest.is_empty() {
                            return Self::Unknown(trimmed.to_owned());
                        }
                        reason = Some(rest.join(" "));
                        break;
                    }
                    _ => return Self::Unknown(trimmed.to_owned()),
                }
            }
            return Self::Pause {
                seconds,
                pid,
                preempt,
                reason,
            };
        }
        let first = tokens.first().copied();
        let second = tokens.get(1).copied();
        let third = tokens.get(2).copied();
        if tokens.len() > 3 {
            return Self::Unknown(trimmed.to_owned());
        }
        match (first, second, third) {
            (Some("identity"), None, None) => Self::Identity,
            (Some("status"), None, None) => Self::Status,
            (Some("status-json"), None, None) | (Some("status"), Some("--json"), None) => {
                Self::StatusJson
            }
            (Some("readiness"), None, None) => Self::Readiness,
            (Some("permissions"), None, None) => Self::Permissions,
            (Some("start"), None, None) => Self::Start,
            (Some("stop"), None, None) => Self::Stop,
            (Some("cancel"), None, None) => Self::Cancel,
            (Some("copy-last"), None, None) => Self::CopyLast,
            (Some("warm"), None, None) => Self::Warm,
            (Some("unload"), None, None) => Self::Unload,
            (Some("settings"), None, None) => Self::Settings,
            (Some("setup"), None, None) => Self::Setup,
            (Some("menu"), None, None) => Self::Menu,
            (Some("relaunch"), None, None) => Self::Relaunch,
            (Some("quit"), None, None) => Self::Quit,
            (Some("quit-idle"), None, None) | (Some("quit"), Some("--if-idle"), None) => {
                Self::QuitIfIdle
            }
            (Some("set-clean"), Some(flag), None) => match flag {
                "on" | "true" | "1" => Self::SetClean(true),
                "off" | "false" | "0" => Self::SetClean(false),
                _ => Self::Unknown(trimmed.to_owned()),
            },
            (Some("upgrade-status"), None, None) => Self::UpgradeStatus { deferred: false },
            (Some("upgrade-status"), Some("--deferred"), None) => {
                Self::UpgradeStatus { deferred: true }
            }
            (Some("resume"), None, None) => Self::Resume,
            _ => Self::Unknown(trimmed.to_owned()),
        }
    }
}

/// Incoming request delivered to the daemon's handler with a one-shot reply channel.
#[derive(Debug)]
pub struct ControlRequest {
    pub command: ControlCommand,
    reply_tx: mpsc::SyncSender<String>,
}

impl ControlRequest {
    /// Send a single-line reply back to the waiting control socket client.
    pub fn respond(self, line: impl Into<String>) {
        let _ = self.reply_tx.send(line.into());
    }
}

/// Wire activity string matching `scripts/nemo_status.py` and `operate-nemo/scripts/verify.py`.
pub fn activity_wire_name(activity: Activity) -> &'static str {
    match activity {
        Activity::Idle => "idle",
        Activity::Starting => "opening_microphone",
        Activity::Recording => "recording",
        Activity::Transcribing => "transcribing",
        Activity::Canceling => "canceling",
    }
}

/// Completed dictation outcome embedded in [`StatusJson`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletedResult {
    pub id: u32,
    /// One of `"delivered"`, `"failed"`, or `"canceled"`.
    pub outcome: String,
}

/// Exact 4-key response contract for `status --json` / `status-json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusJson {
    pub activity: String,
    pub active_dictation_id: Option<u32>,
    pub last_completed: Option<CompletedResult>,
    pub can_copy_last: bool,
}

/// Response contract for `readiness` queried by `scripts/nemo_status.py` and `verify-offline.py`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessJson {
    pub activity: String,
    pub engine_loaded: bool,
    pub engine_pid: Option<u32>,
    /// Whether the engine can start on this Mac. `None` while the check runs.
    pub engine_runtime_ready: Option<bool>,
    pub model_ready: bool,
    pub microphone_ready: bool,
    pub accessibility_ready: bool,
    pub post_events_ready: bool,
    pub paste_ready: bool,
    pub relaunch_required_for_paste: bool,
}

/// Self-pipe wakeup primitive so `Drop` interrupts `poll(2)` immediately without polling sleeps.
struct WakePipe {
    read_fd: RawFd,
    write_fd: RawFd,
}

impl WakePipe {
    fn new() -> Result<Self> {
        let mut fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error()).context("create control server wake pipe");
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

/// Single-instance owner-only Unix domain socket server for daemon control commands.
pub struct ControlServer {
    lock: File,
    socket_path: PathBuf,
    shutting_down: Arc<AtomicBool>,
    wake: Arc<WakePipe>,
    join: Option<JoinHandle<()>>,
}

impl ControlServer {
    /// Acquire `<data_dir>/run/daemon.lock`, bind `<data_dir>/run/control.sock` with `0600`
    /// permissions, and spawn the background accept thread.
    pub fn bind<F>(data_dir: &Path, on_request: F) -> Result<Self>
    where
        F: Fn(ControlRequest) + Send + Sync + 'static,
    {
        let dir = run_dir(data_dir);
        fs::create_dir_all(&dir)
            .with_context(|| format!("create control run dir {}", dir.display()))?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 {}", dir.display()))?;

        let lock_file_path = lock_path(data_dir);
        let lock = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_file_path)
            .with_context(|| format!("open daemon lock {}", lock_file_path.display()))?;
        let flock_rc = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        ensure!(flock_rc == 0, "Nemo is already running");

        let sock_path = socket_path(data_dir);
        let _ = fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path)
            .with_context(|| format!("bind control socket {}", sock_path.display()))?;
        fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))
            .with_context(|| format!("chmod 0600 {}", sock_path.display()))?;
        listener
            .set_nonblocking(true)
            .context("set control listener nonblocking")?;

        let shutting_down = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(WakePipe::new()?);

        let thread_shutdown = Arc::clone(&shutting_down);
        let thread_wake = Arc::clone(&wake);
        let handler: Arc<dyn Fn(ControlRequest) + Send + Sync> = Arc::new(on_request);

        let join = thread::Builder::new()
            .name("nemo-control-server".into())
            .spawn(move || {
                accept_loop(listener, thread_shutdown, thread_wake, handler);
            })
            .context("spawn nemo-control-server thread")?;

        Ok(Self {
            lock,
            socket_path: sock_path,
            shutting_down,
            wake,
            join: Some(join),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.shutting_down.store(true, Ordering::Release);
        self.wake.wake();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        // Remove the socket while `lock` is still held so a successor instance cannot race.
        let _ = fs::remove_file(&self.socket_path);
        // A concurrent fork can briefly retain a duplicate until exec closes
        // it. Release the advisory lock here so a relaunch can bind at once.
        // SAFETY: this server still owns the locked file descriptor.
        unsafe { libc::flock(self.lock.as_raw_fd(), libc::LOCK_UN) };
    }
}

fn accept_loop(
    listener: UnixListener,
    shutting_down: Arc<AtomicBool>,
    wake: Arc<WakePipe>,
    handler: Arc<dyn Fn(ControlRequest) + Send + Sync>,
) {
    let listener_fd = listener.as_raw_fd();
    while !shutting_down.load(Ordering::Acquire) {
        let mut fds = [
            libc::pollfd {
                fd: listener_fd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: wake.read_fd,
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
        if fds[1].revents & libc::POLLIN != 0 {
            wake.drain();
            if shutting_down.load(Ordering::Acquire) {
                break;
            }
        }
        if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            loop {
                if shutting_down.load(Ordering::Acquire) {
                    return;
                }
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        handle_client(stream, &shutting_down, &handler);
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return,
                }
            }
        }
    }
}

fn handle_client(
    mut stream: UnixStream,
    shutting_down: &AtomicBool,
    handler: &Arc<dyn Fn(ControlRequest) + Send + Sync>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));

    let mut line = String::new();
    {
        let mut reader = BufReader::new((&stream).take(MAX_COMMAND_BYTES));
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            return;
        }
    }

    let command = ControlCommand::parse(&line);
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    handler(ControlRequest { command, reply_tx });

    let deadline = Instant::now() + REPLY_TIMEOUT;
    let reply = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break "unresponsive".to_owned();
        }
        let slice = remaining.min(SHUTDOWN_POLL_SLICE);
        match reply_rx.recv_timeout(slice) {
            Ok(text) => break text,
            Err(mpsc::RecvTimeoutError::Disconnected) => break "stopping".to_owned(),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if shutting_down.load(Ordering::Acquire) {
                    break "stopping".to_owned();
                }
            }
        }
    };

    let sanitized = reply.replace(['\r', '\n'], " ");
    let _ = writeln!(stream, "{sanitized}");
    let _ = stream.flush();
}

/// Send one command line to a running daemon at `<data_dir>/run/control.sock` and read one trimmed reply.
pub fn send(data_dir: &Path, command: &str) -> Result<String> {
    let path = socket_path(data_dir);
    let mut stream = UnixStream::connect(&path)
        .context("Nemo is not running. Open Nemo.app or run `nemo run`")?;
    stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT))?;
    stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT))?;
    writeln!(stream, "{command}")?;
    stream.flush()?;
    let mut response = String::new();
    BufReader::new(stream).read_line(&mut response)?;
    ensure!(!response.is_empty(), "Daemon disconnected");
    Ok(response.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn parse_covers_all_control_commands_and_aliases() {
        assert_eq!(
            ControlCommand::parse("identity\n"),
            ControlCommand::Identity
        );
        assert_eq!(ControlCommand::parse("status"), ControlCommand::Status);
        assert_eq!(
            ControlCommand::parse("status --json"),
            ControlCommand::StatusJson
        );
        assert_eq!(
            ControlCommand::parse("status-json"),
            ControlCommand::StatusJson
        );
        assert_eq!(
            ControlCommand::parse("  status   --json  \n"),
            ControlCommand::StatusJson
        );
        assert_eq!(
            ControlCommand::parse("readiness"),
            ControlCommand::Readiness
        );
        assert_eq!(
            ControlCommand::parse("permissions"),
            ControlCommand::Permissions
        );
        assert_eq!(ControlCommand::parse("start"), ControlCommand::Start);
        assert_eq!(ControlCommand::parse("stop"), ControlCommand::Stop);
        assert_eq!(ControlCommand::parse("cancel"), ControlCommand::Cancel);
        assert_eq!(ControlCommand::parse("copy-last"), ControlCommand::CopyLast);
        assert_eq!(ControlCommand::parse("warm"), ControlCommand::Warm);
        assert_eq!(ControlCommand::parse("unload"), ControlCommand::Unload);
        assert_eq!(ControlCommand::parse("settings"), ControlCommand::Settings);
        assert_eq!(ControlCommand::parse("setup"), ControlCommand::Setup);
        assert_eq!(ControlCommand::parse("menu"), ControlCommand::Menu);
        assert_eq!(ControlCommand::parse("relaunch"), ControlCommand::Relaunch);
        assert_eq!(ControlCommand::parse("quit"), ControlCommand::Quit);
        assert_eq!(
            ControlCommand::parse("quit-idle"),
            ControlCommand::QuitIfIdle
        );
        assert_eq!(
            ControlCommand::parse("quit --if-idle"),
            ControlCommand::QuitIfIdle
        );
        assert_eq!(
            ControlCommand::parse("set-clean on"),
            ControlCommand::SetClean(true)
        );
        assert_eq!(
            ControlCommand::parse("set-clean off"),
            ControlCommand::SetClean(false)
        );
        assert_eq!(
            ControlCommand::parse("upgrade-status"),
            ControlCommand::UpgradeStatus { deferred: false }
        );
        assert_eq!(
            ControlCommand::parse("upgrade-status --deferred"),
            ControlCommand::UpgradeStatus { deferred: true }
        );
        assert_eq!(
            ControlCommand::parse("bogus --flag"),
            ControlCommand::Unknown("bogus --flag".into())
        );
    }

    #[test]
    fn status_json_has_exact_four_key_contract() {
        let initial = StatusJson {
            activity: activity_wire_name(Activity::Idle).into(),
            active_dictation_id: None,
            last_completed: None,
            can_copy_last: false,
        };
        let v: Value = serde_json::to_value(&initial).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 4);
        assert_eq!(obj.get("activity"), Some(&Value::String("idle".into())));
        assert_eq!(obj.get("active_dictation_id"), Some(&Value::Null));
        assert_eq!(obj.get("last_completed"), Some(&Value::Null));
        assert_eq!(obj.get("can_copy_last"), Some(&Value::Bool(false)));

        let completed = StatusJson {
            activity: activity_wire_name(Activity::Idle).into(),
            active_dictation_id: None,
            last_completed: Some(CompletedResult {
                id: 7,
                outcome: "delivered".into(),
            }),
            can_copy_last: true,
        };
        let roundtrip: StatusJson =
            serde_json::from_str(&serde_json::to_string(&completed).unwrap()).unwrap();
        assert_eq!(roundtrip, completed);
    }

    #[test]
    fn activity_wire_names_match_nemo_status_script() {
        assert_eq!(activity_wire_name(Activity::Idle), "idle");
        assert_eq!(activity_wire_name(Activity::Starting), "opening_microphone");
        assert_eq!(activity_wire_name(Activity::Recording), "recording");
        assert_eq!(activity_wire_name(Activity::Transcribing), "transcribing");
        assert_eq!(activity_wire_name(Activity::Canceling), "canceling");
    }

    #[test]
    fn server_enforces_single_instance_lock_permissions_and_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let server = ControlServer::bind(tmp.path(), |req| match req.command {
            ControlCommand::StatusJson => {
                let payload = StatusJson {
                    activity: activity_wire_name(Activity::Idle).into(),
                    active_dictation_id: None,
                    last_completed: None,
                    can_copy_last: false,
                };
                req.respond(serde_json::to_string(&payload).unwrap());
            }
            ControlCommand::Readiness => {
                let payload = ReadinessJson {
                    activity: activity_wire_name(Activity::Recording).into(),
                    engine_loaded: true,
                    engine_pid: Some(4242),
                    engine_runtime_ready: Some(true),
                    model_ready: true,
                    microphone_ready: true,
                    accessibility_ready: true,
                    post_events_ready: false,
                    paste_ready: false,
                    relaunch_required_for_paste: true,
                };
                req.respond(serde_json::to_string(&payload).unwrap());
            }
            ControlCommand::UpgradeStatus { deferred } => {
                req.respond(if deferred { "deferred-ok" } else { "ready" });
            }
            ControlCommand::Unknown(_) => req.respond("unknown command"),
            _ => req.respond("accepted"),
        })
        .unwrap();

        // Directory is 0700 and socket is 0600.
        let dir_mode = fs::metadata(run_dir(tmp.path()))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        let sock_mode = fs::metadata(socket_path(tmp.path()))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(sock_mode, 0o600);

        // Second bind on the same data_dir must fail with the exact single-instance message.
        let dup_err = match ControlServer::bind(tmp.path(), |_| {}) {
            Ok(_) => panic!("second ControlServer must fail"),
            Err(err) => err,
        };
        assert!(
            dup_err.to_string().contains("Nemo is already running"),
            "unexpected duplicate lock error: {dup_err:#}"
        );

        // Full client <-> server round-trips.
        let status_raw = send(tmp.path(), "status --json").unwrap();
        let status: StatusJson = serde_json::from_str(&status_raw).unwrap();
        assert_eq!(status.activity, "idle");
        assert!(!status.can_copy_last);

        let readiness_raw = send(tmp.path(), "readiness").unwrap();
        let readiness: ReadinessJson = serde_json::from_str(&readiness_raw).unwrap();
        assert_eq!(readiness.activity, "recording");
        assert!(readiness.engine_loaded);
        assert_eq!(readiness.engine_pid, Some(4242));
        assert!(readiness.accessibility_ready);
        assert!(!readiness.post_events_ready);
        assert!(!readiness.paste_ready);
        assert!(readiness.relaunch_required_for_paste);

        assert_eq!(
            send(tmp.path(), "upgrade-status --deferred").unwrap(),
            "deferred-ok"
        );
        assert_eq!(send(tmp.path(), "start").unwrap(), "accepted");
        assert_eq!(send(tmp.path(), "quit-idle").unwrap(), "accepted");
        assert_eq!(send(tmp.path(), "quit --if-idle").unwrap(), "accepted");
        assert_eq!(send(tmp.path(), "nonsense").unwrap(), "unknown command");

        // Model a concurrent spawn holding an inherited descriptor through shutdown.
        let inherited = server.lock.try_clone().unwrap();
        drop(server);
        assert!(!socket_path(tmp.path()).exists());
        assert!(send(tmp.path(), "status").is_err());

        // Re-binding succeeds immediately after drop.
        let server2 = ControlServer::bind(tmp.path(), |req| req.respond("rebound")).unwrap();
        assert_eq!(send(tmp.path(), "status").unwrap(), "rebound");
        drop(inherited);
        drop(server2);
    }

    #[test]
    fn parses_pause_and_resume_commands() {
        assert_eq!(
            ControlCommand::parse("pause"),
            ControlCommand::Pause {
                seconds: 1800,
                pid: None,
                preempt: false,
                reason: None,
            }
        );
        assert_eq!(
            ControlCommand::parse(
                "pause --seconds 600 --pid 1234 --preempt --reason benchmarks running"
            ),
            ControlCommand::Pause {
                seconds: 600,
                pid: Some(1234),
                preempt: true,
                reason: Some("benchmarks running".into()),
            }
        );
        assert_eq!(ControlCommand::parse("resume"), ControlCommand::Resume);
        assert!(matches!(
            ControlCommand::parse("pause --seconds nope"),
            ControlCommand::Unknown(_)
        ));
    }
}
