mod coordinator;
use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use coordinator::{Coordinator, Workers, compact_finish};
use nemo_daemon::session::{Origin, Outcome, Output};
use nemo_daemon::{
    audio_devices::{DeviceChangeListener, Inputs},
    capture::{AudioEvent, AudioWorker, packaged_backend},
    control::{
        self, ControlCommand, ControlRequest, ControlServer, ReadinessJson, StatusJson,
        activity_wire_name,
    },
    delivery::{
        DeliveryOutcome, DeliverySink, DryRunDeliverySink, LastDictation, MacOsDeliverySink,
        copy_last_dictation,
    },
    downloader::{self, Downloader},
    engine_launcher::{self, EngineLauncher},
    engine_runtime::{EngineRuntime, RuntimeProblem, check_engine_runtime},
    engine_worker::{EngineCmd, EngineEvent, EngineWorker, EngineWorkerConfig},
    hotkey::{HotkeyAction, RightOptionMonitor},
    model_store::{MODEL_LABEL, MODEL_STATUS_LABEL, ModelStore, PROFILE_NAME, ProfileState},
    paths::{
        APP_NAME, BUNDLE_ID, app_bundle_path, bundle_is_adhoc_signed, check_model_dir,
        default_data_dir, default_engine_cmd, engine_socket_path, ensure_data_dir,
        resolve_model_dir,
    },
    permissions::{
        self, AccessibilityObserver, MicrophonePrompt, MicrophoneStatus, PermissionRecheck,
        PermissionsSnapshot, RelaunchHandoff,
    },
    preferences::{
        Pane, PreferencesAction, PreferencesWindow, SettingsSnapshot, SetupSnapshot,
        render_preferences_preview_suite,
    },
    sandbox,
    settings::{Settings, SoundPack},
    setup_prompt::{Parts, SetupGuide},
    sounds::{Cue, SoundPlayer},
    startup,
    state::{Activity, AudioCloseTransition, CancelTarget, DaemonState, PauseLease},
    telemetry::Telemetry,
    transcribe::{TranscribeConfig, transcribe_wavs},
    ui::{
        MenuAction, MenuSnapshot, OverlayAction, OverlayController, TrayController,
        display_link::LiveOverlay, render_overlay_preview_suite,
    },
};
use objc2::MainThreadMarker;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tao::{
    event::{Event as TaoEvent, StartCause, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    platform::macos::{ActivationPolicy, EventLoopExtMacOS},
};
use tray_icon::menu::{MenuEvent, MenuId};

#[derive(Parser, Debug)]
#[command(
    name = "nemo-daemon",
    version,
    about = "Nemo local live dictation daemon & CLI"
)]
struct Cli {
    /// Print this executable's identity JSON and exit.
    #[arg(long, global = true)]
    identity: bool,

    /// Override prepared model directory.
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,

    /// Enable Clean Mode (`FLAG_CLEAN_MODE`) to remove filler words and repetitions.
    #[arg(long, global = true, conflicts_with = "verbatim")]
    clean: bool,

    /// Keep verbatim transcript (disable Clean Mode) for this invocation.
    #[arg(long, global = true, conflicts_with = "clean")]
    verbatim: bool,

    /// Override data directory.
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,

    /// Override nemo-engine launcher script or binary.
    #[arg(long, global = true)]
    engine_cmd: Option<PathBuf>,

    /// Override idle auto-unload timeout in seconds (0 disables automatic unload).
    #[arg(long, global = true)]
    idle_unload_secs: Option<u64>,

    /// Warm and load the model immediately at startup.
    #[arg(long, global = true)]
    preload: bool,

    /// Keep trailing period instead of stripping it.
    #[arg(long, global = true)]
    keep_period: bool,

    /// Copy finalized transcripts to clipboard without posting Cmd+V.
    #[arg(long, global = true)]
    clipboard_only: bool,

    /// Hide live draft text in the overlay (streaming remains active).
    #[arg(long, global = true)]
    no_drafts: bool,

    /// Simulate clipboard & Cmd+V delivery in memory without modifying the real clipboard or typing.
    #[arg(long, global = true)]
    dry_run_delivery: bool,

    /// Disable Seatbelt local-only sandbox (debug builds only; release builds are always fail-closed).
    #[cfg(debug_assertions)]
    #[arg(long, global = true)]
    no_sandbox: bool,

    /// Mirror structured JSON telemetry lines to stderr in addition to daemon.log.
    #[arg(long, global = true)]
    log_stderr: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Isolated microphone timing with no speech engine or delivery.
    #[cfg(feature = "native-capture")]
    #[command(hide = true)]
    ProbeCapture,
    /// Run the menu-bar live dictation daemon (default when no subcommand is given).
    Run,
    /// Query the running daemon's identity JSON (or print this executable's identity with --self).
    Identity {
        #[arg(long = "self")]
        self_only: bool,
    },
    /// Query daemon status (or machine-readable JSON with --json).
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Query daemon readiness JSON.
    Readiness,
    /// Query daemon permissions JSON (or this CLI process's permissions with --self).
    Permissions {
        #[arg(long = "self")]
        self_only: bool,
    },
    /// Start dictation (retry-safe).
    Start,
    /// Stop dictation (queued if microphone is still opening).
    Stop,
    /// Cancel active dictation or transcription.
    Cancel,
    /// Temporarily pause dictation (e.g. while GPU benchmarks run) with an auto-expiring lease.
    Pause {
        /// Lease TTL in seconds (clamped to 1..=86400).
        #[arg(long, default_value_t = 1800)]
        seconds: u64,
        /// Optional holder PID; if that process exits, the pause lease expires automatically.
        #[arg(long)]
        pid: Option<u32>,
        /// Cancel any active recording/transcription and play the warning cue immediately.
        #[arg(long)]
        preempt: bool,
        /// Optional human-readable reason shown in status.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Clear an active pause lease and allow dictation immediately.
    Resume,
    /// Copy the most recent finalized dictation to the clipboard.
    CopyLast,
    /// Preload the speech model in the running daemon.
    Warm,
    /// Unload the speech model in the running daemon.
    Unload,
    /// Open the Settings window in the running daemon.
    Settings,
    /// Open the Setup & Repair window in the running daemon.
    Setup,
    /// Open the preferences window for inspection.
    Menu,
    /// Gracefully relaunch the packaged app when idle (refuses if busy or downloading).
    Relaunch,
    /// Gracefully quit the running daemon (with --if-idle, refuse if busy or downloading).
    Quit {
        #[arg(long)]
        if_idle: bool,
    },
    /// Print post-install readiness summary.
    UpgradeStatus {
        #[arg(long)]
        deferred: bool,
    },
    /// Print effective configuration TOML.
    Config,
    /// Check whether this Mac can start the speech engine, without loading the model.
    CheckEngine,
    /// Transcribe one or more WAV files offline using a confined nemo-engine subprocess.
    Transcribe {
        #[arg(long)]
        json: bool,
        #[arg(required = true)]
        wavs: Vec<PathBuf>,
    },
    /// Inspect, verify, or download the pinned Cohere Transcribe 2 (2B) speech model.
    Model {
        #[command(subcommand)]
        action: ModelCommand,
    },
    /// Internal constrained download helper (`Offline.tla`).
    #[command(hide = true)]
    DownloadWorker {
        #[arg(long)]
        parent_pid: u32,
        #[arg(long)]
        data_dir: PathBuf,
    },
    /// Internal pre-confined microphone-denied launcher for `nemo-engine` (`Capture.tla`).
    #[command(hide = true)]
    EngineLauncher {
        #[arg(long)]
        parent_pid: u32,
    },
    /// Replay a private mono PCM16 WAV through capture without microphone or paste.
    #[command(hide = true)]
    PreviewVoiceCleanup {
        wav: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value = "both")]
        mode: nemo_daemon::settings::VoiceCleanup,
    },
    /// Render offscreen PNG snapshots of the live overlay states for visual verification.
    #[command(hide = true)]
    PreviewOverlay {
        #[arg(long)]
        output: PathBuf,
    },
    /// Render offscreen PNG snapshots of the Settings and Setup & Repair panes for visual verification.
    #[command(hide = true)]
    PreviewPreferences {
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum ModelCommand {
    /// Print pinned model provisioning status.
    Status,
    /// Verify SHA-256 digests of all pinned model files.
    Verify,
    /// Download or resume missing/corrupt pinned model files inside the download sandbox.
    Download,
}

impl Cli {
    fn sandbox_enabled(&self) -> bool {
        #[cfg(debug_assertions)]
        {
            !self.no_sandbox
        }
        #[cfg(not(debug_assertions))]
        {
            true
        }
    }

    fn extra_env(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    fn effective_clean_transcript(&self, settings: &Settings) -> bool {
        if self.verbatim {
            false
        } else if self.clean {
            true
        } else {
            settings.clean_transcript
        }
    }
}

#[derive(Debug)]
enum DaemonEvent {
    Hotkey(HotkeyAction, Instant),
    Overlay(OverlayAction, Instant),
    Menu(MenuId, Instant),
    Preferences(PreferencesAction, Instant),
    Control(ControlRequest, Instant),
    AudioDevicesChanged,
    AccessibilityChanged,
    PermissionsChanged,
    PermissionsRefresh,
    Audio(AudioEvent),
    Engine(EngineEvent),
    EngineChecked(Result<(), RuntimeProblem>),
    DownloadProgress(u8),
    DownloadFinished(Result<(), String>),
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EventUiImpact {
    hotkey: bool,
    menu: bool,
    overlay: bool,
    prefs: bool,
}

impl EventUiImpact {
    const ALL: Self = Self {
        hotkey: true,
        menu: true,
        overlay: true,
        prefs: true,
    };

    const NONE: Self = Self {
        hotkey: false,
        menu: false,
        overlay: false,
        prefs: false,
    };
}

/// Classify which UI/monitor surfaces a `DaemonEvent` can possibly affect so
/// high-frequency `DraftEvent`s (2–3×/s during speech) and read-only control queries
/// skip menu-snapshot allocations, `last_dictation` lock probes, and prefs refreshes.
fn classify_daemon_event_impact(ev: &DaemonEvent) -> EventUiImpact {
    match ev {
        DaemonEvent::Hotkey(HotkeyAction::Prewarm, _) => EventUiImpact::NONE,
        DaemonEvent::Engine(EngineEvent::Draft { .. }) => EventUiImpact {
            hotkey: false,
            menu: false,
            overlay: true,
            prefs: false,
        },
        DaemonEvent::Preferences(PreferencesAction::EditPreview(_), _) => EventUiImpact {
            hotkey: false,
            menu: false,
            overlay: true,
            prefs: true,
        },
        DaemonEvent::DownloadProgress(_) => EventUiImpact {
            hotkey: false,
            menu: false,
            overlay: false,
            prefs: true,
        },
        DaemonEvent::Control(req, _) => match req.command {
            ControlCommand::Identity
            | ControlCommand::Status
            | ControlCommand::StatusJson
            | ControlCommand::UpgradeStatus { .. }
            | ControlCommand::Unknown(_) => EventUiImpact::NONE,
            _ => EventUiImpact::ALL,
        },
        _ => EventUiImpact::ALL,
    }
}

/// Only run overlay and permission-recheck deadlines on timer wakes
/// (`ResumeTimeReached`) or once per event-loop turn (`MainEventsCleared`), avoiding
/// redundant `Instant::now()` / tick evaluations on every low-level `TaoEvent`.
fn should_run_loop_timers<T>(event: &TaoEvent<'_, T>) -> bool {
    matches!(
        event,
        TaoEvent::MainEventsCleared | TaoEvent::NewEvents(StartCause::ResumeTimeReached { .. })
    )
}

fn sha256_file(path: &Path) -> Result<String> {
    // Stream through a 64 KiB stack buffer instead of `fs::read()` so the daemon never
    // allocates a ~5 MiB MALLOC_LARGE region that macOS libmalloc retains dirty when idle.
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn self_identity_json(exe: &Path, exe_sha256: &str) -> String {
    serde_json::json!({
        "app": APP_NAME,
        "bundle_id": BUNDLE_ID,
        "executable": exe.display().to_string(),
        "pid": std::process::id(),
        "sha256": exe_sha256,
    })
    .to_string()
}

fn resolve_data_dir(cli: &Cli) -> Result<PathBuf> {
    match &cli.data_dir {
        Some(p) => Ok(p.clone()),
        None => default_data_dir(),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let exe = env::current_exe()?.canonicalize()?;

    // Internal constrained workers must run BEFORE any extra disk/IPC initialization.
    if let Some(Command::DownloadWorker {
        parent_pid,
        data_dir,
    }) = cli.command
    {
        return downloader::worker(parent_pid, &data_dir);
    }
    if let Some(Command::EngineLauncher { parent_pid }) = cli.command {
        return engine_launcher::run_worker(parent_pid);
    }

    if cli.identity {
        let exe_sha256 = sha256_file(&exe)?;
        println!("{}", self_identity_json(&exe, &exe_sha256));
        return Ok(());
    }

    // Standalone unsandboxed Accessibility reset confirmation requested via LaunchServices
    // (`tccutil` refuses Seatbelt-confined callers). Exits before opening sockets or audio.
    if cli.command.is_none() && permissions::take_accessibility_repair_request() {
        return permissions::confirm_accessibility_reset(BUNDLE_ID, APP_NAME);
    }

    match &cli.command {
        #[cfg(feature = "native-capture")]
        Some(Command::ProbeCapture) => {
            sandbox::confine_local_only()?;
            nemo_daemon::capture::probe::run()
        }
        None | Some(Command::Run) => {
            let exe_sha256 = sha256_file(&exe)?;
            run_daemon(cli, exe, exe_sha256)
        }
        Some(Command::Identity { self_only }) => {
            if *self_only {
                let exe_sha256 = sha256_file(&exe)?;
                println!("{}", self_identity_json(&exe, &exe_sha256));
                Ok(())
            } else {
                let data_dir = resolve_data_dir(&cli)?;
                println!("{}", control::send(&data_dir, "identity")?);
                Ok(())
            }
        }
        Some(Command::Status { json }) => {
            let data_dir = resolve_data_dir(&cli)?;
            let cmd = if *json { "status --json" } else { "status" };
            println!("{}", control::send(&data_dir, cmd)?);
            Ok(())
        }
        Some(Command::Readiness) => {
            let data_dir = resolve_data_dir(&cli)?;
            println!("{}", control::send(&data_dir, "readiness")?);
            Ok(())
        }
        Some(Command::Permissions { self_only }) => {
            if *self_only {
                println!(
                    "{}",
                    serde_json::to_string(&PermissionsSnapshot::current())?
                );
                Ok(())
            } else {
                let data_dir = resolve_data_dir(&cli)?;
                println!("{}", control::send(&data_dir, "permissions")?);
                Ok(())
            }
        }
        Some(Command::Start) => send_and_print(&cli, "start"),
        Some(Command::Stop) => send_and_print(&cli, "stop"),
        Some(Command::Cancel) => send_and_print(&cli, "cancel"),
        Some(Command::Pause {
            seconds,
            pid,
            preempt,
            reason,
        }) => {
            let mut cmd = format!("pause --seconds {seconds}");
            if let Some(holder_pid) = pid {
                cmd.push_str(&format!(" --pid {holder_pid}"));
            }
            if *preempt {
                cmd.push_str(" --preempt");
            }
            if let Some(text) = reason {
                let clean = text.trim();
                if !clean.is_empty() {
                    cmd.push_str(&format!(" --reason {clean}"));
                }
            }
            let data_dir = resolve_data_dir(&cli)?;
            let reply = control::send(&data_dir, &cmd)?;
            if let Some(err) = reply.strip_prefix("ERR:") {
                eprintln!("{err}");
                std::process::exit(1);
            }
            println!("{reply}");
            Ok(())
        }
        Some(Command::Resume) => send_and_print(&cli, "resume"),
        Some(Command::CopyLast) => {
            let data_dir = resolve_data_dir(&cli)?;
            let reply = control::send(&data_dir, "copy-last")?;
            if let Some(err) = reply.strip_prefix("ERR:") {
                eprintln!("{err}");
                std::process::exit(1);
            }
            println!("{reply}");
            Ok(())
        }
        Some(Command::Warm) => send_and_print(&cli, "warm"),
        Some(Command::Unload) => send_and_print(&cli, "unload"),
        Some(Command::Settings) => send_and_print(&cli, "settings"),
        Some(Command::Setup) => send_and_print(&cli, "setup"),
        Some(Command::Menu) => send_and_print(&cli, "menu"),
        Some(Command::Relaunch) => send_and_print(&cli, "relaunch"),
        Some(Command::Quit { if_idle: false }) => send_and_print(&cli, "quit"),
        Some(Command::Quit { if_idle: true }) => {
            let data_dir = resolve_data_dir(&cli)?;
            let response = control::send(&data_dir, "quit-idle")?;
            ensure!(
                response == "accepted",
                "Safe quit refused ({response}). Finish or cancel the current operation; quit older Nemo versions manually before upgrading"
            );
            println!("accepted");
            Ok(())
        }
        Some(Command::UpgradeStatus { deferred }) => {
            let data_dir = resolve_data_dir(&cli)?;
            if *deferred {
                println!(
                    "Installed {APP_NAME} (launch deferred). Open {APP_NAME} to verify permissions."
                );
                return Ok(());
            }
            match control::send(&data_dir, "upgrade-status") {
                Ok(line) => {
                    println!("{line}");
                    Ok(())
                }
                Err(_) => {
                    let perms = PermissionsSnapshot::current();
                    let model_dir = resolve_model_dir(&data_dir, cli.model_dir.clone());
                    let model_ok = ModelStore::at_directory(model_dir).state().is_usable();
                    println!(
                        "{APP_NAME}: model={}, microphone={:?}, accessibility={}, post_events={}, model_ready={}",
                        PROFILE_NAME,
                        perms.microphone,
                        perms.accessibility,
                        perms.post_events,
                        model_ok
                    );
                    Ok(())
                }
            }
        }
        Some(Command::Config) => {
            let data_dir = resolve_data_dir(&cli)?;
            let mut settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
            settings.clean_transcript = cli.effective_clean_transcript(&settings);
            let model_dir = resolve_model_dir(&data_dir, cli.model_dir.clone());
            let engine_cmd = match &cli.engine_cmd {
                Some(p) => p.clone(),
                None => default_engine_cmd()?,
            };
            print!("{}", settings.to_config_toml(&model_dir, &engine_cmd));
            Ok(())
        }
        Some(Command::CheckEngine) => {
            let data_dir = ensure_data_dir(&resolve_data_dir(&cli)?)?;
            let engine_cmd = match &cli.engine_cmd {
                Some(p) => p.clone(),
                None => default_engine_cmd()?,
            };
            let profile = cli
                .sandbox_enabled()
                .then_some(sandbox::ENGINE_LOCAL_ONLY_PROFILE);
            let cache = engine_python_cache(&data_dir);
            match check_engine_runtime(&engine_cmd, Some(&cache), profile, true) {
                Ok(()) => {
                    println!("The speech engine can start.");
                    Ok(())
                }
                Err(failure) => {
                    if let Some(detail) = &failure.detail {
                        eprintln!("{detail}");
                    }
                    bail!(engine_problem_text(failure.problem))
                }
            }
        }
        Some(Command::Transcribe { json, wavs }) => {
            let data_dir = ensure_data_dir(&resolve_data_dir(&cli)?)?;
            let settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
            let model_dir = resolve_model_dir(&data_dir, cli.model_dir.clone());
            check_model_dir(&model_dir)?;
            let engine_cmd = match &cli.engine_cmd {
                Some(p) => p.clone(),
                None => default_engine_cmd()?,
            };
            let sandbox_enabled = cli.sandbox_enabled();
            if sandbox_enabled {
                // CLI file transcription never accesses the microphone; deny both
                // external network and device-microphone up front so child
                // `sandbox-exec -p ENGINE_LOCAL_ONLY_PROFILE` matches identically.
                sandbox::confine_engine_local_only()?;
            }
            let remove_period = if cli.keep_period {
                false
            } else {
                settings.remove_trailing_period
            };
            let clean_transcript = cli.effective_clean_transcript(&settings);
            let cfg = TranscribeConfig {
                engine_cmd,
                model_dir,
                data_dir,
                sandbox: sandbox_enabled,
                remove_trailing_period: remove_period,
                clean_transcript,
                voice_cleanup: settings.voice_cleanup,
                extra_env: cli.extra_env(),
            };
            let results = transcribe_wavs(wavs, &cfg).map_err(|err| {
                // Say what is missing, not only that the engine exited.
                let profile = cfg.sandbox.then_some(sandbox::ENGINE_LOCAL_ONLY_PROFILE);
                let cache = engine_python_cache(&cfg.data_dir);
                match check_engine_runtime(&cfg.engine_cmd, Some(&cache), profile, true) {
                    Ok(()) => err,
                    Err(failure) => err.context(engine_problem_text(failure.problem)),
                }
            })?;
            if *json {
                if results.len() == 1 {
                    println!("{}", serde_json::to_string_pretty(&results[0])?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&results)?);
                }
            } else {
                for res in results {
                    println!("{}", res.formatted);
                }
            }
            Ok(())
        }
        Some(Command::Model { action }) => run_model_command(&cli, action),
        Some(Command::DownloadWorker { .. } | Command::EngineLauncher { .. }) => unreachable!(),
        Some(Command::PreviewVoiceCleanup { wav, output, mode }) => {
            sandbox::confine_engine_local_only()?;
            nemo_daemon::capture::preview_voice_cleanup(wav, output, *mode)
        }
        Some(Command::PreviewOverlay { output }) => run_preview_overlay(output),
        Some(Command::PreviewPreferences { output }) => run_preview_preferences(output),
    }
}

/// Where the daemon and the CLI remember the engine's resolved Python.
fn engine_python_cache(data_dir: &Path) -> PathBuf {
    data_dir.join("run/engine-python-cache.json")
}

fn engine_problem_text(problem: RuntimeProblem) -> String {
    format!("{}. {}", problem.summary(), problem.guidance())
}

fn send_and_print(cli: &Cli, command: &str) -> Result<()> {
    let data_dir = resolve_data_dir(cli)?;
    let reply = control::send(&data_dir, command)?;
    if let Some(err) = reply.strip_prefix("ERR:") {
        bail!("{err}");
    }
    println!("{reply}");
    Ok(())
}

fn run_model_command(cli: &Cli, action: &ModelCommand) -> Result<()> {
    let data_dir = ensure_data_dir(&resolve_data_dir(cli)?)?;
    let model_dir = resolve_model_dir(&data_dir, cli.model_dir.clone());
    let store = ModelStore::at_directory(model_dir);
    match action {
        ModelCommand::Status => {
            let state = store.state();
            println!(
                "{}",
                serde_json::json!({
                    "profile": PROFILE_NAME,
                    "label": MODEL_LABEL,
                    "repository": store.manifest().repository,
                    "directory": store.directory().display().to_string(),
                    "revision": store.manifest().revision,
                    "usable": state.is_usable(),
                    "state": format!("{state:?}"),
                    "downloaded_bytes": store.downloaded_bytes(),
                    "total_bytes": store.total_bytes(),
                })
            );
            Ok(())
        }
        ModelCommand::Verify => {
            let canceled = Arc::new(AtomicBool::new(false));
            let cancel_flag = Arc::clone(&canceled);
            let _ = ctrlc::set_handler(move || {
                cancel_flag.store(true, Ordering::Release);
            });
            let state = store.verify_state(&canceled)?;
            println!(
                "Verified {PROFILE_NAME} at {}: {state:?}",
                store.directory().display()
            );
            ensure!(
                state.is_usable(),
                "{}",
                state
                    .reason()
                    .unwrap_or_else(|| "Model is not usable".into())
            );
            Ok(())
        }
        ModelCommand::Download => {
            let canceled = Arc::new(AtomicBool::new(false));
            let cancel_flag = Arc::clone(&canceled);
            let _ = ctrlc::set_handler(move || {
                cancel_flag.store(true, Ordering::Release);
            });
            let mut helper = Downloader::spawn(&data_dir)?;
            helper.download(&canceled)?;
            println!(
                "Model ({PROFILE_NAME}) ready at {}",
                ModelStore::at_data_dir(&data_dir).directory().display()
            );
            Ok(())
        }
    }
}

fn run_daemon(cli: Cli, exe: PathBuf, exe_sha256: String) -> Result<()> {
    let sandbox_enabled = cli.sandbox_enabled();
    let relaunch_handoff = permissions::take_relaunch_handoff();
    let has_env_data_override = env::var_os("NEMO_DATA_DIR")
        .filter(|v| !v.is_empty())
        .is_some();
    let has_env_model_override = env::var_os("NEMO_MODEL_DIR")
        .filter(|v| !v.is_empty())
        .is_some();
    let explicit_data_dir = cli.data_dir.clone().or_else(|| {
        (!has_env_data_override)
            .then(|| {
                relaunch_handoff
                    .as_ref()
                    .and_then(|handoff| handoff.data_dir.clone())
            })
            .flatten()
    });
    let explicit_model_dir = cli.model_dir.clone().or_else(|| {
        (!has_env_model_override)
            .then(|| {
                relaunch_handoff
                    .as_ref()
                    .and_then(|handoff| handoff.model_dir.clone())
            })
            .flatten()
    });
    let data_dir = ensure_data_dir(&match explicit_data_dir.clone() {
        Some(p) => p,
        None => default_data_dir()?,
    })?;
    let mut settings = Settings::load_from_dir(&data_dir).unwrap_or_default();

    // CLI flags override persisted settings for this session without mutating disk.
    settings.clean_transcript = cli.effective_clean_transcript(&settings);
    if cli.clipboard_only {
        settings.paste = false;
    }
    if cli.keep_period {
        settings.remove_trailing_period = false;
    }
    if cli.no_drafts {
        settings.show_live_draft = false;
    }
    if let Some(secs) = cli.idle_unload_secs {
        settings.idle_unload_secs = secs;
    }
    if cli.preload {
        settings.preload_model = true;
    }

    let model_dir = resolve_model_dir(&data_dir, explicit_model_dir.clone());
    let mut model_state = ModelStore::at_directory(model_dir.clone()).state();
    // If an explicit --model-dir points to a minimal/mock Cohere v2 directory,
    // treat it as usable for isolated/mock runs.
    let explicit_model_usable = explicit_model_dir.is_some() && check_model_dir(&model_dir).is_ok();
    let mut model_ready = model_state.is_usable() || explicit_model_usable;
    let relaunch_data_dir =
        (has_env_data_override || explicit_data_dir.is_some()).then(|| data_dir.clone());
    let relaunch_model_dir =
        (has_env_model_override || explicit_model_dir.is_some()).then(|| model_dir.clone());

    let engine_cmd = match cli.engine_cmd.clone() {
        Some(p) => p,
        None => default_engine_cmd()?,
    };

    // Offline.tla ChooseStartup:
    // - If weights are already usable, spawn ZERO download helper.
    // - If weights are unprovisioned/corrupt, reserve ONE confined download helper BEFORE
    //   locking the controller into local-only Seatbelt confinement.
    let reserved_downloader: Arc<Mutex<Option<Downloader>>> =
        if !model_ready && !cli.dry_run_delivery {
            Arc::new(Mutex::new(Downloader::spawn(&data_dir).ok()))
        } else {
            Arc::new(Mutex::new(None))
        };

    // Spawn pre-confined `engine-launcher` (`(deny network*)(deny device-microphone)`)
    // BEFORE `confine_local_only()` so every `nemo-engine` subprocess inherits kernel-level
    // microphone denial despite macOS Seatbelt disallowing cross-profile nested `sandbox_apply`.
    let engine_launcher = if sandbox_enabled {
        Some(EngineLauncher::spawn()?)
    } else {
        None
    };

    // Fail-closed Seatbelt local-only confinement (`Offline.tla`: `OperationalConfined`).
    if sandbox_enabled {
        sandbox::confine_local_only()?;
    }

    let build_prefix: String = exe_sha256.chars().take(12).collect();
    let telemetry = Telemetry::start(
        Some(&data_dir.join("daemon.log")),
        cli.log_stderr,
        Some(build_prefix),
    )?;
    telemetry.emit(
        None,
        "daemon_started",
        serde_json::json!({
            "app": APP_NAME,
            "bundle_id": BUNDLE_ID,
            "sandbox": sandbox_enabled,
            "dry_run_delivery": cli.dry_run_delivery,
            "paste_enabled": settings.paste,
            "drafts_enabled": settings.show_live_draft,
            "idle_unload_secs": settings.idle_unload_secs,
            "preload": settings.preload_model,
            "speech_profile": PROFILE_NAME,
            "clean_transcript": settings.clean_transcript,
            "model_ready": model_ready,
        }),
    );

    let mut event_loop = EventLoopBuilder::<DaemonEvent>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    let proxy = event_loop.create_proxy();

    // Owner-only single-instance control socket (`<data_dir>/run/control.sock`).
    let control_server = {
        let ctl_proxy = proxy.clone();
        ControlServer::bind(&data_dir, move |req| {
            let _ = ctl_proxy.send_event(DaemonEvent::Control(req, Instant::now()));
        })?
    };

    // Forward SIGINT/SIGTERM into graceful shutdown on the event loop.
    {
        let quit_proxy = proxy.clone();
        let _ = ctrlc::set_handler(move || {
            let _ = quit_proxy.send_event(DaemonEvent::Quit);
        });
    }

    // Event-driven CoreAudio HAL device change listener (zero polling loops / thread spawns).
    let _device_listener = {
        let dev_proxy = proxy.clone();
        DeviceChangeListener::register(move || {
            let _ = dev_proxy.send_event(DaemonEvent::AudioDevicesChanged);
        })
        .context("register CoreAudio HAL device change listener")?
    };

    let delivery_sink: Arc<dyn DeliverySink> = if cli.dry_run_delivery {
        Arc::new(DryRunDeliverySink::new(true))
    } else {
        Arc::new(MacOsDeliverySink::new(relaunch_data_dir.as_deref()))
    };
    let last_dictation = LastDictation::default();
    let sound_player = SoundPlayer::new().ok();

    let engine_cfg = EngineWorkerConfig {
        engine_cmd,
        model_dir: model_dir.clone(),
        shared_socket_path: Some(engine_socket_path(&data_dir)),
        sandbox: sandbox_enabled,
        extra_env: cli.extra_env(),
        idle_unload: Duration::from_secs(settings.idle_unload_secs),
        remove_trailing_period: settings.remove_trailing_period,
        paste_enabled: settings.paste,
        clean_transcript: settings.clean_transcript,
    };

    let engine_proxy = proxy.clone();
    let python_cache_file = engine_python_cache(&data_dir);
    let engine_check = EngineCheck {
        engine_cmd: engine_cfg.engine_cmd.clone(),
        cache_file: python_cache_file.clone(),
        // The same profile as this process, which macOS requires for a nested sandbox.
        sandbox_profile: sandbox_enabled.then_some(sandbox::LOCAL_ONLY_PROFILE),
        running: Arc::default(),
        repair_failed: Arc::default(),
        telemetry: telemetry.clone(),
        proxy: proxy.clone(),
    };
    let mut engine_worker = Some(EngineWorker::spawn_with_launcher_and_python_cache(
        engine_cfg,
        engine_launcher,
        Some(python_cache_file),
        Arc::clone(&delivery_sink),
        last_dictation.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = engine_proxy.send_event(DaemonEvent::Engine(ev));
        }),
    )?);
    let engine_handle = engine_worker.as_ref().unwrap().handle();

    let audio_proxy = proxy.clone();
    let mut audio_worker = Some(AudioWorker::spawn(
        packaged_backend(),
        engine_handle.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = audio_proxy.send_event(DaemonEvent::Audio(ev));
        }),
    )?);

    let (mut hotkey_monitor, mut status_note) = try_register_hotkey(&proxy);
    let mut observed_perms = PermissionsSnapshot::current();
    let mut permission_recheck = PermissionRecheck::default();

    let menu_proxy = proxy.clone();
    MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
        let _ = menu_proxy.send_event(DaemonEvent::Menu(ev.id, Instant::now()));
    }));

    let mtm = MainThreadMarker::new().context("daemon UI must run on the macOS main thread")?;

    // Event-driven macOS Accessibility TCC change observer (zero idle wakeups).
    let mut accessibility_observer = {
        let ax_proxy = proxy.clone();
        AccessibilityObserver::register(mtm, move || {
            let _ = ax_proxy.send_event(DaemonEvent::AccessibilityChanged);
        })
        .ok()
    };
    let mut inputs = Inputs::current().unwrap_or_default();
    let mut coordinator = Coordinator::default();
    let mut unloaded_status_hint = false;
    let mut mic_prompt = MicrophonePrompt::default();
    let mut downloading = false;
    let mut download_progress: Option<u8> = None;
    let mut download_cancel = Arc::new(AtomicBool::new(false));
    let mut test_message = String::new();
    let mut pending_test: Option<PendingTest> = None;
    let mut settings_message = String::new();
    let mut setup_guide = SetupGuide::new(&data_dir, !cli.dry_run_delivery, move || {
        engine_check.start()
    });

    let app_bundle = app_bundle_path(&exe);
    let can_relaunch = app_bundle.as_ref().is_some_and(|p| p.is_dir());
    let adhoc_signed = app_bundle.as_deref().is_some_and(bundle_is_adhoc_signed);
    let app_path_for_reveal = app_bundle.clone().unwrap_or_else(|| exe.clone());
    let app_path_display = app_path_for_reveal.display().to_string();

    let initial_menu = build_menu_snapshot(
        &coordinator.state,
        coordinator.state.engine_loaded(),
        last_dictation.is_available(),
        &settings,
        &inputs,
        can_relaunch,
        observed_perms.needs_relaunch_for_paste(),
        status_note.as_deref(),
    );
    let mut tray = TrayController::new(&initial_menu)?;

    let overlay_proxy = proxy.clone();
    let overlay = OverlayController::new(
        move |act| {
            let _ = overlay_proxy.send_event(DaemonEvent::Overlay(act, Instant::now()));
        },
        mtm,
    );
    let overlay = LiveOverlay::new(overlay, audio_worker.as_ref().unwrap().level_reader());
    // Record every time WindowServer was not showing the panel and what fixed it.
    let overlay_session = Rc::new(Cell::new(None));
    overlay.observe_presence({
        let telemetry = telemetry.clone();
        let session = overlay_session.clone();
        move |report| {
            telemetry.emit(
                session.get(),
                "overlay_presence",
                serde_json::json!({
                    "repair": report.repair.as_str(),
                    "misses": report.misses,
                    "appkit_visible": report.appkit_visible,
                    "appkit_on_active_space": report.appkit_on_active_space,
                }),
            );
        }
    });

    // Construct PreferencesWindow lazily on first Settings / Setup open so the background
    // menu-bar daemon saves ~15–20 MB of idle AppKit/CoreAnimation memory.
    let mut prefs: Option<PreferencesWindow> = None;

    // Open Setup & Repair at once after "Relaunch Nemo", so people see the updated
    // Shortcut & paste status, and on a launch without the speech model or a permission.
    // The engine check can open it a moment later.
    let reopen_setup = permissions::take_reopen_setup(&data_dir);
    let parts = Parts {
        model_ready,
        permissions: observed_perms,
    };
    if setup_guide.launched(reopen_setup, parts) {
        let prefs_proxy = proxy.clone();
        if let Ok(win) = PreferencesWindow::new(&event_loop, move |act| {
            let _ = prefs_proxy.send_event(DaemonEvent::Preferences(act, Instant::now()));
        }) {
            win.show(Pane::Setup);
            let mut setup_snap = build_setup_snapshot(
                observed_perms,
                mic_prompt,
                inputs.resolve(settings.microphone.as_ref()).is_some(),
                can_relaunch,
                adhoc_signed,
                model_ready,
                model_state,
                downloading,
                download_progress,
                setup_guide.engine(),
                coordinator.state.engine_loaded(),
                false,
                &test_message,
                &app_path_display,
            );
            setup_snap.paste_enabled = settings.paste;
            let _ = win.apply_setup(&setup_snap);
            prefs = Some(win);
        }
    }

    if settings.preload_model && model_ready {
        engine_handle.send(EngineCmd::Prepare {
            session_id: None,
            canceled: Arc::new(AtomicBool::new(false)),
        });
    }

    let mut control_server = Some(control_server);
    let identity_payload = self_identity_json(&exe, &exe_sha256);
    let mut auto_relaunched_for_paste = false;
    let dry_run = cli.dry_run_delivery;

    event_loop.run(move |event, window_target, control_flow| {
        let run_timers = should_run_loop_timers(&event);
        let ensure_prefs_show = |prefs: &mut Option<PreferencesWindow>, pane: Pane| {
            if prefs.is_none() {
                let prefs_proxy = proxy.clone();
                if let Ok(win) = PreferencesWindow::new(window_target, move |act| {
                    let _ = prefs_proxy.send_event(DaemonEvent::Preferences(act, Instant::now()));
                }) {
                    *prefs = Some(win);
                }
            }
            if let Some(win) = prefs.as_ref() {
                win.show(pane);
            }
        };

        let Some(audio) = audio_worker.as_ref() else { return };
        let workers = Workers {
            audio,
            engine: &engine_handle,
            sounds: sound_player.as_ref(),
            telemetry: &telemetry,
        };
        match event {
            TaoEvent::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } if prefs.as_ref().is_some_and(|p| p.window_id() == window_id) => {
                if let Some(p) = prefs.as_ref() {
                    coordinator.lose_test_focus(&workers);
                    p.clear_test();
                    test_message.clear();
                    pending_test = None;
                    p.hide();
                    setup_guide.closed(Parts { model_ready, permissions: observed_perms });
                }
            }
            TaoEvent::WindowEvent {
                window_id,
                event: WindowEvent::Focused(true),
                ..
            } if prefs.as_ref().is_some_and(|p| p.window_id() == window_id) => {
                let _ = proxy.send_event(DaemonEvent::PermissionsRefresh);
                setup_guide.focused();
            }
            TaoEvent::UserEvent(daemon_ev) => {
                let mut notice: Option<&'static str> = None;
                let was_idle = !coordinator.state.is_busy();
                let mut should_quit = false;
                let mut should_relaunch = false;
                let mut impact = classify_daemon_event_impact(&daemon_ev);
                let preview_only = matches!(&daemon_ev, DaemonEvent::Preferences(PreferencesAction::EditPreview(_), _))
                    && settings_message.is_empty();

                match daemon_ev {
                    DaemonEvent::Hotkey(HotkeyAction::Prewarm, at) => {
                        if coordinator.state.activity() == Activity::Idle
                            && !coordinator.state.is_paused(Instant::now(), pid_is_alive)
                            && setup_guide.blocker(model_ready).is_none()
                        {
                            coordinator.prewarm(&workers, at);
                        }
                    }
                    DaemonEvent::Hotkey(
                        action @ (HotkeyAction::StartLatched
                        | HotkeyAction::StartHold
                        | HotkeyAction::Toggle),
                        at,
                    ) => {
                        if coordinator.state.activity() == Activity::Idle {
                            if coordinator.state.is_paused(Instant::now(), pid_is_alive) {
                                if let Some(sp) = sound_player.as_ref() {
                                    sp.play_warning();
                                }
                                status_note = Some(pause_status_note(&coordinator.state));
                            } else if let Some(blocker) = setup_guide.blocker(model_ready) {
                                status_note = Some(blocker.note().into());
                                ensure_prefs_show(&mut prefs, Pane::Setup);
                            } else {
                                let testing =
                                    prefs.as_ref().is_some_and(PreferencesWindow::test_focused);
                                if !testing || (pending_test.is_none()
                                    && prefs.as_ref().is_some_and(PreferencesWindow::begin_test))
                                {
                                    let origin = if testing {
                                        Origin::Setup
                                    } else {
                                        Origin::Shortcut
                                    };
                                    coordinator.start(&workers, origin, at, dry_run, &settings);
                                }
                            }
                        } else if action == HotkeyAction::Toggle {
                            coordinator.stop(&workers, at, Output::Text, settings.sound_pack);
                        }
                    }
                    DaemonEvent::Hotkey(HotkeyAction::Stop, at) => {
                        coordinator.stop(&workers, at, Output::Text, settings.sound_pack);
                    }
                    DaemonEvent::Hotkey(HotkeyAction::StopWithAudio, at) => {
                        coordinator.stop(&workers, at, Output::Audio, settings.sound_pack);
                    }
                    DaemonEvent::Hotkey(HotkeyAction::Cancel, _) => {
                        coordinator.cancel(&workers);
                    }
                    DaemonEvent::Overlay(OverlayAction::Stop, at) => {
                        coordinator.stop(&workers, at, Output::Text, settings.sound_pack);
                    }
                    DaemonEvent::Menu(menu_id, at) => {
                        if let Some(action) = tray.classify_menu_id(&menu_id) {
                            match action {
                                MenuAction::Toggle => {
                                    if coordinator.state.activity() == Activity::Idle {
                                        if coordinator.state.is_paused(Instant::now(), pid_is_alive) {
                                            coordinator.state.clear_pause_lease();
                                            status_note = None;
                                        } else if let Some(blocker) = setup_guide.blocker(model_ready) {
                                            status_note = Some(blocker.note().into());
                                            ensure_prefs_show(&mut prefs, Pane::Setup);
                                        } else {
                                            coordinator.start(&workers, Origin::Menu, at, dry_run, &settings);
                                        }
                                    } else {
                                        coordinator.stop(&workers, at, Output::Text, settings.sound_pack);
                                    }
                                }
                                MenuAction::Cancel => { coordinator.cancel(&workers); }
                                MenuAction::CopyLast => {
                                    if let Err(err) = copy_last_dictation(
                                        &last_dictation,
                                        delivery_sink.as_ref(),
                                    ) {
                                        status_note = Some(format!("Copy failed: {err:#}"));
                                    }
                                }
                                MenuAction::TogglePaste => {
                                    settings.paste = !settings.paste;
                                    engine_handle.send(EngineCmd::SetPasteEnabled(settings.paste));
                                    let _ = settings.save_to_dir(&data_dir);
                                }
                                MenuAction::ToggleDrafts => {
                                    settings.show_live_draft = !settings.show_live_draft;
                                    let _ = settings.save_to_dir(&data_dir);
                                }
                                MenuAction::ToggleModel => {
                                    if coordinator.state.engine_loaded() {
                                        engine_handle.send(EngineCmd::Unload);
                                    } else if setup_guide.blocker(model_ready).is_none() {
                                        engine_handle.send(EngineCmd::Prepare {
                                            session_id: None,
                                            canceled: Arc::new(AtomicBool::new(false)),
                                        });
                                    } else {
                                        ensure_prefs_show(&mut prefs, Pane::Setup);
                                    }
                                }
                                MenuAction::OpenSettings => {
                                    ensure_prefs_show(&mut prefs, Pane::Dictation);
                                }
                                MenuAction::OpenSetup => {
                                    ensure_prefs_show(&mut prefs, Pane::Setup);
                                    sync_permissions_and_hotkey(
                                        &mut observed_perms,
                                        &mut hotkey_monitor,
                                        &mut status_note,
                                        &mut permission_recheck,
                                        &proxy,
                                        &telemetry,
                                    );
                                }
                                MenuAction::Relaunch => {
                                    if coordinator.state.is_busy() || downloading {
                                        status_note = Some(
                                            "Finish active dictation or download before relaunching"
                                                .into(),
                                        );
                                    } else if can_relaunch {
                                        if prefs.as_ref().is_some_and(|p| p.is_visible(Pane::Setup))
                                        {
                                            permissions::mark_reopen_setup(&data_dir);
                                        }
                                        should_relaunch = true;
                                        should_quit = true;
                                    } else {
                                        status_note = Some(
                                            "Quit and reopen Nemo to activate auto-paste".into(),
                                        );
                                    }
                                }
                                MenuAction::Quit => should_quit = true,
                            }
                        }
                    }
                    DaemonEvent::Preferences(action, at) => {
                        settings_message.clear();
                        match action {
                            PreferencesAction::ToggleDetails => {
                                if let Some(p) = &prefs { p.toggle_details(); }
                            }
                            PreferencesAction::SelectPane(pane) => {
                                if pane != Pane::Setup {
                                    coordinator.lose_test_focus(&workers);
                                    if let Some(p) = &prefs { p.clear_test(); }
                                    pending_test = None;
                                    test_message.clear();
                                }
                                if let Some(p) = prefs.as_ref() {
                                    p.select(pane);
                                }
                                sync_permissions_and_hotkey(
                                    &mut observed_perms,
                                    &mut hotkey_monitor,
                                    &mut status_note,
                                    &mut permission_recheck,
                                    &proxy,
                                    &telemetry,
                                );
                            }
                            PreferencesAction::SelectMicrophone(mic) => {
                                settings.microphone = mic;
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::SelectVoiceCleanup(mode) => {
                                let previous = settings.voice_cleanup;
                                settings.voice_cleanup = mode;
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings.voice_cleanup = previous;
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::TogglePaste(enabled) => {
                                settings.paste = enabled;
                                engine_handle.send(EngineCmd::SetPasteEnabled(enabled));
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::ToggleRemoveTrailingPeriod(remove) => {
                                settings.remove_trailing_period = remove;
                                engine_handle.send(EngineCmd::SetRemoveTrailingPeriod(remove));
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::ToggleShowLiveDraft(show) => {
                                settings.show_live_draft = show;
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::EditPreview(edit) => {
                                settings.preview = edit.apply(settings.preview);
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::ToggleCleanTranscript(clean) => {
                                settings.clean_transcript = clean;
                                engine_handle.send(EngineCmd::SetCleanTranscript(clean));
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::SelectSoundPack(idx) => {
                                if let Some(&pack) = SoundPack::ALL.get(idx) {
                                    settings.sound_pack = pack;
                                    if let Err(err) = settings.save_to_dir(&data_dir) {
                                        settings_message = format!("Save failed: {err:#}");
                                    }
                                }
                            }
                            PreferencesAction::PreviewSound(which) => {
                                if let Some(sp) = sound_player.as_ref() {
                                    let cue = match which {
                                        0 => Cue::Start,
                                        1 => Cue::Stop,
                                        _ => Cue::Complete,
                                    };
                                    sp.play(settings.sound_pack, cue);
                                }
                            }
                            PreferencesAction::SelectIdleUnloadSecs(secs) => {
                                settings.idle_unload_secs = secs;
                                engine_handle
                                    .send(EngineCmd::SetIdleUnload(Duration::from_secs(secs)));
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::ToggleLaunchOnStartup(enabled) => {
                                if let Err(err) = startup::set_enabled(enabled) {
                                    settings_message = format!("{err:#}");
                                }
                            }
                            PreferencesAction::ToggleCompactFinishCue(compact) => {
                                settings.compact_finish_cue = compact;
                                if let Err(err) = settings.save_to_dir(&data_dir) {
                                    settings_message = format!("Save failed: {err:#}");
                                }
                            }
                            PreferencesAction::RequestMicrophone => {
                                let perms = PermissionsSnapshot::current();
                                if mic_prompt.begin(perms.microphone) {
                                    let p = proxy.clone();
                                    permissions::request_microphone(move || {
                                        let _ = p.send_event(DaemonEvent::PermissionsChanged);
                                    });
                                } else {
                                    permissions::open_microphone_settings();
                                }
                            }
                            PreferencesAction::OpenMicrophoneSettings => {
                                permissions::open_microphone_settings();
                            }
                            PreferencesAction::OpenAccessibilitySettings => {
                                permissions::request_accessibility();
                                permissions::open_accessibility_settings();
                                permission_recheck.arm(Instant::now());
                            }
                            PreferencesAction::RelaunchApp => {
                                if coordinator.state.is_busy() || downloading {
                                    status_note = Some(
                                        "Finish active dictation or download before relaunching"
                                            .into(),
                                    );
                                } else if can_relaunch {
                                    permissions::mark_reopen_setup(&data_dir);
                                    should_relaunch = true;
                                    should_quit = true;
                                } else {
                                    status_note = Some(
                                        "Quit and reopen Nemo to activate auto-paste".into(),
                                    );
                                }
                            }
                            PreferencesAction::ResetAccessibility => {
                                if coordinator.state.is_busy() || downloading {
                                    status_note = Some(
                                        "Finish active dictation or download before resetting Accessibility"
                                            .into(),
                                    );
                                } else if let Some(bundle) = app_bundle.as_deref() {
                                    match permissions::launch_accessibility_repair(bundle) {
                                        Ok(()) => {
                                            status_note = Some(
                                                "Confirm Accessibility reset in the dialog, then re-enable Nemo"
                                                    .into(),
                                            );
                                        }
                                        Err(err) => {
                                            status_note = Some(format!(
                                                "Accessibility reset failed: {err:#}"
                                            ));
                                        }
                                    }
                                } else {
                                    match permissions::reset_accessibility_for_bundle(BUNDLE_ID) {
                                        Ok(()) => {
                                            permissions::open_accessibility_settings();
                                            status_note = Some(
                                                "Accessibility reset; re-enable in System Settings"
                                                    .into(),
                                            );
                                        }
                                        Err(err) => {
                                            status_note = Some(format!(
                                                "Accessibility reset failed: {err:#}"
                                            ));
                                        }
                                    }
                                }
                            }
                            PreferencesAction::RevealApp => {
                                permissions::reveal_path_in_finder(&app_path_for_reveal);
                            }
                            PreferencesAction::CopyAppPath => {
                                let _ = delivery_sink.copy_to_clipboard(&app_path_display);
                            }
                            PreferencesAction::DownloadModel => {
                                if !downloading && !model_ready {
                                    let helper = reserved_downloader
                                        .lock()
                                        .ok()
                                        .and_then(|mut g| g.take());
                                    if let Some(mut helper) = helper {
                                        downloading = true;
                                        download_progress = Some(0);
                                        download_cancel = Arc::new(AtomicBool::new(false));
                                        let cancel_ref = Arc::clone(&download_cancel);
                                        let dl_proxy = proxy.clone();
                                        let dl_data_dir = data_dir.clone();
                                        let dl_slot = Arc::clone(&reserved_downloader);
                                        thread::Builder::new()
                                            .name("nemo-download-ui".into())
                                            .spawn(move || {
                                                let done = Arc::new(AtomicBool::new(false));
                                                let prog_done = Arc::clone(&done);
                                                let prog_proxy = dl_proxy.clone();
                                                let prog_dir = dl_data_dir.clone();
                                                let poller = thread::spawn(move || {
                                                    let store = ModelStore::at_data_dir(&prog_dir);
                                                    let total = store.total_bytes().max(1);
                                                    while !prog_done.load(Ordering::Acquire) {
                                                        let pct = ((store.downloaded_bytes() * 100)
                                                            / total)
                                                            .min(99)
                                                            as u8;
                                                        let _ = prog_proxy.send_event(
                                                            DaemonEvent::DownloadProgress(pct),
                                                        );
                                                        thread::sleep(Duration::from_millis(500));
                                                    }
                                                });
                                                let res = helper.download(&cancel_ref);
                                                done.store(true, Ordering::Release);
                                                let _ = poller.join();
                                                if !helper.retired()
                                                    && let Ok(mut guard) = dl_slot.lock()
                                                {
                                                    *guard = Some(helper);
                                                }
                                                let _ = dl_proxy.send_event(
                                                    DaemonEvent::DownloadFinished(
                                                        res.map_err(|e| format!("{e:#}")),
                                                    ),
                                                );
                                            })
                                            .ok();
                                    } else {
                                        status_note = Some(
                                            "Run `nemo model download` or reopen app to prepare model"
                                                .into(),
                                        );
                                    }
                                }
                            }
                            PreferencesAction::CancelDownload => {
                                if downloading {
                                    download_cancel.store(true, Ordering::Release);
                                }
                            }
                            PreferencesAction::CheckEngine => setup_guide.check_again(),
                            PreferencesAction::StartEngine => {
                                if setup_guide.try_again(
                                    coordinator.state.engine_loaded(),
                                    coordinator.state.is_busy(),
                                    model_ready,
                                ) {
                                    engine_handle.send(EngineCmd::Prepare {
                                        session_id: None,
                                        canceled: Arc::new(AtomicBool::new(false)),
                                    });
                                }
                            }
                            PreferencesAction::StartTest => {
                                if coordinator.state.activity() == Activity::Idle
                                    && pending_test.is_none()
                                    && model_ready
                                    && !coordinator.state.is_paused(Instant::now(), pid_is_alive)
                                    && prefs.as_ref().is_some_and(PreferencesWindow::begin_test)
                                {
                                    coordinator.start(&workers, Origin::Setup, at, dry_run, &settings);
                                }
                            }
                            PreferencesAction::StopTest => {
                                if coordinator.testing() {
                                    coordinator.stop(&workers, at, Output::Text, settings.sound_pack);
                                }
                            }
                        }
                    }
                    DaemonEvent::Control(req, at) => match req.command {
                        ControlCommand::Identity => {
                            req.respond(identity_payload.clone());
                        }
                        ControlCommand::Status => {
                            let label = if downloading {
                                "Downloading model"
                            } else if coordinator.state.activity() == Activity::Idle
                                && coordinator.state.is_paused(Instant::now(), pid_is_alive)
                            {
                                "Paused"
                            } else {
                                match coordinator.state.activity() {
                                    Activity::Idle if coordinator.state.engine_loaded() => "Model loaded",
                                    Activity::Idle if unloaded_status_hint => "Model unloaded",
                                    Activity::Idle => "Idle",
                                    Activity::Starting => "Opening microphone",
                                    Activity::Recording => "Recording",
                                    Activity::Transcribing => "Transcribing",
                                    Activity::Canceling => "Canceling",
                                }
                            };
                            req.respond(label);
                        }
                        ControlCommand::StatusJson => {
                            let payload = StatusJson {
                                activity: activity_wire_name(coordinator.state.activity()).into(),
                                active_dictation_id: coordinator.state.active_session_id(),
                                last_completed: coordinator.state.last_completed().cloned(),
                                can_copy_last: last_dictation.is_available(),
                            };
                            req.respond(
                                serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Readiness => {
                            sync_permissions_and_hotkey(
                                &mut observed_perms,
                                &mut hotkey_monitor,
                                &mut status_note,
                                &mut permission_recheck,
                                &proxy,
                                &telemetry,
                            );
                            let perms = observed_perms;
                            let payload = ReadinessJson {
                                activity: activity_wire_name(coordinator.state.activity()).into(),
                                engine_loaded: coordinator.state.engine_loaded(),
                                engine_pid: engine_handle.engine_pid(),
                                engine_runtime_ready: match setup_guide.engine() {
                                    EngineRuntime::Checking => None,
                                    state => Some(state == EngineRuntime::Ready),
                                },
                                model_ready,
                                microphone_ready: perms.recording_allowed(),
                                accessibility_ready: perms.accessibility,
                                post_events_ready: perms.post_events,
                                paste_ready: perms.paste_allowed(),
                                relaunch_required_for_paste: perms.needs_relaunch_for_paste(),
                            };
                            req.respond(
                                serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Permissions => {
                            sync_permissions_and_hotkey(
                                &mut observed_perms,
                                &mut hotkey_monitor,
                                &mut status_note,
                                &mut permission_recheck,
                                &proxy,
                                &telemetry,
                            );
                            req.respond(
                                serde_json::to_string(&observed_perms)
                                    .unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Start => match coordinator.state.activity() {
                            Activity::Idle => {
                                if coordinator.state.is_paused(Instant::now(), pid_is_alive) {
                                    if let Some(sp) = sound_player.as_ref() {
                                        sp.play_warning();
                                    }
                                    status_note = Some(pause_status_note(&coordinator.state));
                                    req.respond("ERR:paused");
                                } else if let Some(blocker) = setup_guide.blocker(model_ready) {
                                    req.respond(blocker.refusal());
                                } else if coordinator.start(&workers, Origin::Control, at, dry_run, &settings) {
                                    req.respond("starting");
                                } else {
                                    req.respond("ERR:busy");
                                }
                            }
                            Activity::Starting => req.respond("starting"),
                            Activity::Recording => req.respond("recording"),
                            Activity::Transcribing | Activity::Canceling => req.respond("ERR:busy"),
                        },
                        ControlCommand::Stop => {
                            req.respond(if coordinator.stop(&workers, at, Output::Text, settings.sound_pack) {
                                "stopping"
                            } else { "already-stopped" });
                        }
                        ControlCommand::Cancel => {
                            let target = coordinator.cancel(&workers);
                            if target == CancelTarget::None {
                                req.respond("idle");
                            } else {
                                req.respond("canceling");
                            }
                        }
                        ControlCommand::CopyLast => {
                            if coordinator.state.is_busy() {
                                req.respond("ERR:copy-last: busy");
                            } else {
                                match copy_last_dictation(&last_dictation, delivery_sink.as_ref()) {
                                    Ok(true) => req.respond("copied"),
                                    Ok(false) => req.respond("ERR:copy-last: empty"),
                                    Err(err) => req.respond(format!("ERR:copy-last: {err:#}")),
                                }
                            }
                        }
                        ControlCommand::Warm => {
                            if let Some(blocker) = setup_guide.blocker(model_ready) {
                                req.respond(blocker.refusal());
                            } else {
                                unloaded_status_hint = false;
                                engine_handle.send(EngineCmd::Prepare {
                                    session_id: None,
                                    canceled: Arc::new(AtomicBool::new(false)),
                                });
                                req.respond("warming");
                            }
                        }
                        ControlCommand::Unload => {
                            engine_handle.send(EngineCmd::Unload);
                            req.respond("unloading");
                        }
                        ControlCommand::Settings | ControlCommand::Menu => {
                            ensure_prefs_show(&mut prefs, Pane::Dictation);
                            req.respond("ok");
                        }
                        ControlCommand::Setup => {
                            ensure_prefs_show(&mut prefs, Pane::Setup);
                            sync_permissions_and_hotkey(
                                &mut observed_perms,
                                &mut hotkey_monitor,
                                &mut status_note,
                                &mut permission_recheck,
                                &proxy,
                                &telemetry,
                            );
                            req.respond("ok");
                        }
                        ControlCommand::Relaunch => {
                            if coordinator.state.is_busy() || downloading {
                                req.respond("ERR:busy");
                            } else if !can_relaunch {
                                req.respond("ERR:relaunch requires packaged .app bundle");
                            } else {
                                if prefs.as_ref().is_some_and(|p| p.is_visible(Pane::Setup)) {
                                    permissions::mark_reopen_setup(&data_dir);
                                }
                                req.respond("relaunching");
                                should_relaunch = true;
                                should_quit = true;
                            }
                        }
                        ControlCommand::UpgradeStatus { .. } => {
                            sync_permissions_and_hotkey(
                                &mut observed_perms,
                                &mut hotkey_monitor,
                                &mut status_note,
                                &mut permission_recheck,
                                &proxy,
                                &telemetry,
                            );
                            let perms = observed_perms;
                            let suffix = if perms.needs_relaunch_for_paste() {
                                " (relaunch required for auto-paste)"
                            } else {
                                ""
                            };
                            req.respond(format!(
                                "{} running (pid {}): microphone={:?}, accessibility={}, post_events={}, model_ready={}{}",
                                APP_NAME,
                                std::process::id(),
                                perms.microphone,
                                perms.accessibility,
                                perms.post_events,
                                model_ready,
                                suffix
                            ));
                        }
                        ControlCommand::Quit => {
                            req.respond("quitting");
                            should_quit = true;
                        }
                        ControlCommand::QuitIfIdle => {
                            if coordinator.state.is_busy() || downloading {
                                req.respond("busy");
                            } else {
                                req.respond("accepted");
                                should_quit = true;
                            }
                        }
                        ControlCommand::SetClean(clean) => {
                            settings.clean_transcript = clean;
                            engine_handle.send(EngineCmd::SetCleanTranscript(clean));
                            let _ = settings.save_to_dir(&data_dir);
                            req.respond(if clean { "clean" } else { "verbatim" });
                        }
                        ControlCommand::Pause {
                            seconds,
                            pid,
                            preempt,
                            ref reason,
                        } => {
                            let ttl = Duration::from_secs(seconds.clamp(1, 86_400));
                            let lease = PauseLease {
                                expires_at: Instant::now() + ttl,
                                holder_pid: pid,
                                reason: reason.clone(),
                            };
                            if coordinator.state.is_busy() {
                                if !preempt {
                                    req.respond("ERR:busy");
                                } else {
                                    let _ = coordinator.cancel(&workers);
                                    if let Some(sp) = sound_player.as_ref() {
                                        sp.play_warning();
                                    }
                                    coordinator.state.set_pause_lease(lease);
                                    status_note = Some(pause_status_note(&coordinator.state));
                                    req.respond("paused:preempted");
                                }
                            } else {
                                coordinator.state.set_pause_lease(lease);
                                status_note = Some(pause_status_note(&coordinator.state));
                                req.respond("paused");
                            }
                        }
                        ControlCommand::Resume => {
                            let was_paused = coordinator.state.clear_pause_lease();
                            if was_paused {
                                status_note = None;
                                req.respond("resumed");
                            } else {
                                req.respond("already-active");
                            }
                        }
                        ControlCommand::Unknown(_) => {
                            req.respond("unknown command");
                        }
                    },
                    DaemonEvent::AudioDevicesChanged => {
                        if let Ok(refreshed) = Inputs::current() {
                            inputs = refreshed;
                            telemetry.emit(
                                coordinator.state.active_session_id(),
                                "audio_devices_changed",
                                serde_json::json!({ "device_count": inputs.devices.len() }),
                            );
                        }
                    }
                    DaemonEvent::AccessibilityChanged => {
                        overlay.refresh_reduce_motion();
                        if let Some(window) = &prefs {
                            window.refresh_preview_motion();
                        }
                        permission_recheck.arm(Instant::now());
                        let granted_edge = sync_permissions_and_hotkey(
                            &mut observed_perms,
                            &mut hotkey_monitor,
                            &mut status_note,
                            &mut permission_recheck,
                            &proxy,
                            &telemetry,
                        );
                        if should_auto_relaunch_for_paste(
                            granted_edge,
                            observed_perms,
                            coordinator.state.activity(),
                            downloading,
                            prefs.as_ref().is_some_and(|p| p.is_visible(Pane::Setup)),
                            can_relaunch,
                            auto_relaunched_for_paste,
                        ) {
                            auto_relaunched_for_paste = true;
                            permissions::mark_reopen_setup(&data_dir);
                            telemetry.emit(
                                None,
                                "auto_relaunch_for_paste",
                                serde_json::json!({ "source": "accessibility_changed" }),
                            );
                            should_relaunch = true;
                            should_quit = true;
                        }
                    }
                    DaemonEvent::PermissionsChanged => {
                        mic_prompt.finish();
                        sync_permissions_and_hotkey(
                            &mut observed_perms,
                            &mut hotkey_monitor,
                            &mut status_note,
                            &mut permission_recheck,
                            &proxy,
                            &telemetry,
                        );
                    }
                    DaemonEvent::PermissionsRefresh => {
                        overlay.refresh_reduce_motion();
                        if let Some(window) = &prefs {
                            window.refresh_preview_motion();
                        }
                        let granted_edge = sync_permissions_and_hotkey(
                            &mut observed_perms,
                            &mut hotkey_monitor,
                            &mut status_note,
                            &mut permission_recheck,
                            &proxy,
                            &telemetry,
                        );
                        if should_auto_relaunch_for_paste(
                            granted_edge,
                            observed_perms,
                            coordinator.state.activity(),
                            downloading,
                            prefs.as_ref().is_some_and(|p| p.is_visible(Pane::Setup)),
                            can_relaunch,
                            auto_relaunched_for_paste,
                        ) {
                            auto_relaunched_for_paste = true;
                            permissions::mark_reopen_setup(&data_dir);
                            telemetry.emit(
                                None,
                                "auto_relaunch_for_paste",
                                serde_json::json!({ "source": "permissions_refresh" }),
                            );
                            should_relaunch = true;
                            should_quit = true;
                        }
                    }
                    DaemonEvent::DownloadProgress(pct) => {
                        download_progress = Some(pct);
                    }
                    DaemonEvent::DownloadFinished(res) => {
                        downloading = false;
                        match res {
                            Ok(()) => {
                                download_progress = Some(100);
                                let store = ModelStore::at_data_dir(&data_dir);
                                let ready_dir = store.directory().to_path_buf();
                                model_state = store.state();
                                model_ready = model_state.is_usable();
                                engine_handle.send(EngineCmd::SetModelDir(ready_dir));
                                status_note = None;
                                setup_guide
                                    .refresh(Parts { model_ready, permissions: observed_perms });
                            }
                            Err(err) => {
                                download_progress = None;
                                status_note = Some(format!("Download failed: {err}"));
                            }
                        }
                    }
                    DaemonEvent::Audio(audio_ev) => match audio_ev {
                        AudioEvent::Started { session_id, .. } => {
                            coordinator.opened(&workers, session_id)
                        }
                        AudioEvent::Ready {
                            session_id,
                            accepted_at,
                        } => {
                            coordinator.ready(
                                &workers,
                                session_id,
                                accepted_at,
                                settings.sound_pack,
                            );
                        }
                        AudioEvent::LimitReached {
                            session_id,
                            stopped_at,
                        } => {
                            coordinator.limit(
                                session_id,
                                stopped_at,
                                &workers,
                                settings.sound_pack,
                            );
                        }
                        AudioEvent::StartFailed { receipt, .. }
                        | AudioEvent::StreamError { receipt, .. } => {
                            let id = receipt.session_id();
                            if let AudioCloseTransition::BecameIdle { canceled } =
                                coordinator.state.on_audio_terminated(receipt)
                            {
                                coordinator.audio_ended(
                                    id,
                                    if canceled {
                                        Outcome::Canceled
                                    } else {
                                        Outcome::Failed
                                    },
                                );
                                if !canceled {
                                    notice = Some("Check the mic in Setup & Repair");
                                    status_note = notice.map(str::to_owned);
                                }
                            }
                        }
                        AudioEvent::StreamClosed { receipt } => {
                            let id = receipt.session_id();
                            let now = Instant::now();
                            if coordinator.state.on_stream_closed(receipt, now)
                                != AudioCloseTransition::Ignored
                            {
                                let elapsed = coordinator
                                    .session()
                                    .and_then(|s| s.stopped.get())
                                    .map(|stop| {
                                        now.saturating_duration_since(stop.at).as_secs_f64() * 1000.
                                    });
                                telemetry.emit(
                                    Some(id),
                                    "stream_closed",
                                    serde_json::json!({"stop_to_close_ms": elapsed}),
                                );
                            }
                        }
                        AudioEvent::FinishedSilence { receipt, .. } => {
                            let id = receipt.session_id();
                            if let AudioCloseTransition::BecameIdle { canceled } =
                                coordinator.state.on_audio_terminated(receipt)
                            {
                                coordinator.audio_ended(
                                    id,
                                    if canceled {
                                        Outcome::Canceled
                                    } else {
                                        Outcome::Empty
                                    },
                                );
                                if coordinator.testing() {
                                    test_message = "No speech detected. Try again.".into();
                                }
                            }
                        }
                        AudioEvent::Canceled { receipt } => {
                            let _ = coordinator.state.on_audio_canceled(receipt);
                        }
                    },
                    DaemonEvent::Engine(engine_ev) => match engine_ev {
                        EngineEvent::Loaded { .. } => {
                            coordinator.state.set_engine_loaded(true);
                            setup_guide
                                .engine_loaded(Parts { model_ready, permissions: observed_perms });
                            unloaded_status_hint = false;
                        }
                        EngineEvent::Unloaded { .. } => {
                            coordinator.state.set_engine_loaded(false);
                            unloaded_status_hint = true;
                        }
                        EngineEvent::Draft {
                            session_id, text, ..
                        } => {
                            if !coordinator.state.on_draft(session_id, text) {
                                impact.overlay = false;
                            }
                        }
                        EngineEvent::Delivered {
                            session_id,
                            outcome,
                            stop_to_dispatch_ms,
                            dispatched_at,
                            ..
                        } => {
                            if coordinator.engine_finished(session_id, outcome.into(), "delivery") {
                                let canceled = coordinator
                                    .session()
                                    .is_some_and(|s| s.canceled.load(Ordering::Acquire));
                                if let Some(test) =
                                    coordinator.session().and_then(|s| s.test.as_ref())
                                {
                                    test_message = match outcome {
                                        DeliveryOutcome::Pasted if !canceled => {
                                            pending_test = Some(PendingTest::new(
                                                session_id,
                                                test.expected.get().unwrap_or_default(),
                                                dispatched_at,
                                            ));
                                            "Checking insertion…"
                                        }
                                        DeliveryOutcome::Empty => "No speech detected. Try again.",
                                        DeliveryOutcome::CanceledBeforeCopy
                                        | DeliveryOutcome::CanceledBeforePaste
                                        | DeliveryOutcome::Pasted => "Test canceled.",
                                        _ => "Copied only. Paste was not tested.",
                                    }
                                    .into();
                                }
                                if !canceled {
                                    match outcome {
                                        DeliveryOutcome::Pasted | DeliveryOutcome::CopiedOnly => {
                                            status_note = None;
                                            if let Some(sp) = sound_player.as_ref()
                                                && !compact_finish(
                                                    settings.compact_finish_cue,
                                                    stop_to_dispatch_ms,
                                                )
                                            {
                                                sp.resolve_complete(
                                                    settings.sound_pack,
                                                    session_id,
                                                );
                                            }
                                        }
                                        DeliveryOutcome::CopiedAccessibilityMissing
                                        | DeliveryOutcome::CopiedTargetChanged => {
                                            if outcome
                                                == DeliveryOutcome::CopiedAccessibilityMissing
                                            {
                                                sync_permissions_and_hotkey(
                                                    &mut observed_perms,
                                                    &mut hotkey_monitor,
                                                    &mut status_note,
                                                    &mut permission_recheck,
                                                    &proxy,
                                                    &telemetry,
                                                );
                                            }
                                            notice = Some("Copied. Press ⌘V to paste.");
                                            status_note = notice.map(str::to_owned);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped,
                        } => {
                            if coordinator.engine_finished(
                                session_id,
                                Outcome::Canceled,
                                "transcription",
                            ) && engine_reaped
                            {
                                coordinator.state.set_engine_loaded(false);
                            }
                        }
                        EngineEvent::SessionFailed {
                            session_id,
                            delivery,
                            startup,
                            ..
                        } => {
                            if startup {
                                setup_guide.engine_start_failed();
                            }
                            if coordinator.engine_finished(
                                session_id,
                                Outcome::Failed,
                                if delivery {
                                    "delivery"
                                } else {
                                    "transcription"
                                },
                            ) {
                                coordinator
                                    .state
                                    .set_engine_loaded(engine_handle.active_helpers() > 0);
                                notice = Some(if startup {
                                    test_message.clear();
                                    ENGINE_START_FAILED
                                } else if coordinator.testing() {
                                    test_message = "Test failed. Try again.".into();
                                    "Test failed. Try again."
                                } else if coordinator.session().and_then(|s| s.stopped.get())
                                    .is_some_and(|stop| stop.output == Output::Audio) {
                                    "Couldn’t deliver the audio clip. Try recording again."
                                } else if delivery {
                                    "Delivery failed. Try Copy Last Dictation."
                                } else {
                                    "Transcription failed. Try again."
                                });
                                status_note = notice.map(str::to_owned);
                            }
                        }
                        // The reason is in the `model_load` event of daemon.log.
                        EngineEvent::PrepareFailed { .. } => {
                            coordinator.state.set_engine_loaded(false);
                            setup_guide.engine_start_failed();
                            status_note = Some(ENGINE_START_FAILED.into());
                        }
                    },
                    DaemonEvent::EngineChecked(result) => {
                        if setup_guide.engine_checked(
                            result,
                            coordinator.state.engine_loaded(),
                            coordinator.state.is_busy(),
                            Parts { model_ready, permissions: observed_perms },
                            &mut status_note,
                        ) {
                            ensure_prefs_show(&mut prefs, Pane::Setup);
                        }
                    }
                    DaemonEvent::Quit => {
                        should_quit = true;
                    }
                }

                if was_idle && coordinator.state.is_busy() {
                    test_message.clear();
                    pending_test = None;
                    status_note = None;
                    unloaded_status_hint = false;
                }
                if should_quit {
                    coordinator.cancel(&workers);
                    // Drop observers and control server first so no new requests arrive
                    // and `daemon.lock` is released before any relaunch starts.
                    let _ = accessibility_observer.take();
                    let _ = control_server.take();
                    download_cancel.store(true, Ordering::Release);
                    if let Ok(mut guard) = reserved_downloader.lock() {
                        let _ = guard.take();
                    }
                    if let Some(mut aw) = audio_worker.take() {
                        aw.shutdown();
                    }
                    if let Some(mut ew) = engine_worker.take() {
                        ew.shutdown();
                    }
                    coordinator.shutdown(&telemetry);
                    telemetry.emit(
                        None,
                        "daemon_stopped",
                        serde_json::json!({ "relaunch": should_relaunch }),
                    );
                    if should_relaunch
                        && let Some(bundle) = app_bundle.as_deref()
                    {
                        let wrote_handoff =
                            if relaunch_data_dir.is_some() || relaunch_model_dir.is_some() {
                                permissions::write_relaunch_handoff(&RelaunchHandoff {
                                    data_dir: relaunch_data_dir.clone(),
                                    model_dir: relaunch_model_dir.clone(),
                                })
                                .is_ok()
                            } else {
                                false
                            };
                        if let Err(err) = permissions::relaunch_app(bundle) {
                            if wrote_handoff {
                                permissions::clear_relaunch_handoff();
                            }
                            telemetry.emit(
                                None,
                                "relaunch_failed",
                                serde_json::json!({ "error": format!("{err:#}") }),
                            );
                        }
                    }
                    telemetry.shutdown();
                    *control_flow = ControlFlow::Exit;
                    return;
                }

                coordinator.finish_if_idle(&telemetry);
                if impact.hotkey
                    && let Some(mon) = hotkey_monitor.as_ref()
                {
                    mon.set_cancel_active(coordinator.state.cancel_hotkey_active());
                }

                if impact.menu {
                    let next_menu = build_menu_snapshot(
                        &coordinator.state,
                        coordinator.state.engine_loaded(),
                        last_dictation.is_available(),
                        &settings,
                        &inputs,
                        can_relaunch,
                        observed_perms.needs_relaunch_for_paste(),
                        status_note.as_deref(),
                    );
                    let _ = tray.apply(&next_menu);
                }

                if impact.overlay {
                    let recording_started_at = coordinator.session().and_then(|s| s.ready.get().copied());
                    let activity = if coordinator.state.is_closing_audio() { Activity::Idle }
                        else if coordinator.state.has_queued_stop() { Activity::Transcribing }
                        else { coordinator.state.activity() };
                    let next_overlay = nemo_daemon::preview::OverlaySnapshot::from_state(
                        activity,
                        settings.show_live_draft,
                        coordinator.state.latest_draft(),
                    );
                    if let Some(id) = coordinator.state.active_session_id() {
                        overlay_session.set(Some(id));
                    }
                    overlay.apply(&next_overlay, settings.preview, recording_started_at, notice);
                }

                if impact.prefs
                    && let Some(p) = prefs.as_ref()
                    && p.visible()
                {
                    if preview_only && settings_message.is_empty() {
                        p.apply_preview(settings.preview, settings.show_live_draft);
                    } else {
                        let mut setup_snap = build_setup_snapshot(
                            observed_perms,
                            mic_prompt,
                            inputs.resolve(settings.microphone.as_ref()).is_some(),
                            can_relaunch,
                            adhoc_signed,
                            model_ready,
                            model_state,
                            downloading,
                            download_progress,
                            setup_guide.engine(),
                            coordinator.state.engine_loaded(),
                            coordinator.testing() && coordinator.state.activity() == Activity::Recording,
                            &test_message,
                            &app_path_display,
                        );
                        setup_snap.test_opening = coordinator.testing()
                            && coordinator.state.activity() == Activity::Starting
                            && !coordinator.state.has_queued_stop();
                        setup_snap.paste_enabled = settings.paste;
                        setup_snap.busy = coordinator.state.is_busy() || pending_test.is_some();
                        let _ = p.apply_setup(&setup_snap);
                        if p.selected() != Pane::Setup {
                            let settings_snap =
                                build_settings_snapshot(&settings, &inputs, &settings_message);
                            let _ = p.apply_settings(&settings_snap);
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some(p) = &prefs {
            if coordinator.testing() && !p.test_focused() {
                coordinator.lose_test_focus(&workers);
                p.clear_test();
                test_message.clear();
            }
            if !p.is_visible(Pane::Setup) {
                pending_test = None;
                test_message.clear();
            }
        }
        if !run_timers {
            return;
        }

        // Bounded TCC lag follow-up after `com.apple.accessibility.api` (returns to Wait after 1 s).
        let now = Instant::now();
        if let Some(check) = &mut pending_test {
            let observed = prefs.as_ref().filter(|p| p.test_focused()).map(PreferencesWindow::test_text);
            if let Some(confirmed) = check.observe(observed.as_deref(), now) {
                telemetry.emit(Some(check.id), "setup_insertion", serde_json::json!({
                    "confirmed": confirmed,
                    "dispatch_to_observed_ms": check.first_match.map(|d| d.as_secs_f64() * 1000.),
                    "observation_ms": now.saturating_duration_since(check.sent).as_secs_f64() * 1000.,
                }));
                pending_test = None;
                test_message = if confirmed { "Inserted once. You’re ready to dictate." } else { "Couldn’t confirm insertion. Try again." }.into();
                let _ = proxy.send_event(DaemonEvent::PermissionsRefresh);
            }
        }
        if permission_recheck.poll_due(now) {
            let _ = proxy.send_event(DaemonEvent::PermissionsRefresh);
        }

        // AppKit drives frames directly. The event loop covers stalls and dismissal.
        let overlay_deadline = overlay.poll_deadline(now);
        let test_tick = pending_test.as_ref().map(|_| now + Duration::from_millis(20));
        let tick = overlay_deadline.into_iter().chain(test_tick).min();
        let next_deadline = match (tick, permission_recheck.next_deadline()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        *control_flow = match next_deadline {
            Some(deadline) => ControlFlow::WaitUntil(deadline),
            None => ControlFlow::Wait,
        };
    });
}

const ENGINE_START_FAILED: &str = "Speech engine didn’t start. Open Setup & Repair.";

/// Looks for the engine's runtime on a separate thread, one check at a time.
struct EngineCheck {
    engine_cmd: PathBuf,
    cache_file: PathBuf,
    sandbox_profile: Option<&'static str>,
    running: Arc<AtomicBool>,
    /// Reinstalling did not help. Do not repeat it each time the window gets focus.
    repair_failed: Arc<AtomicBool>,
    telemetry: Telemetry,
    proxy: tao::event_loop::EventLoopProxy<DaemonEvent>,
}

impl EngineCheck {
    /// Report through [`DaemonEvent::EngineChecked`]. A request during a check is dropped,
    /// because the result already on its way answers it.
    fn start(&self) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        let (engine_cmd, cache_file) = (self.engine_cmd.clone(), self.cache_file.clone());
        let (profile, telemetry) = (self.sandbox_profile, self.telemetry.clone());
        let (running, proxy) = (Arc::clone(&self.running), self.proxy.clone());
        let repair_failed = Arc::clone(&self.repair_failed);
        let spawned = thread::Builder::new()
            .name("nemo-engine-check".into())
            .spawn(move || {
                let started = Instant::now();
                let repair = !repair_failed.load(Ordering::Relaxed);
                let result =
                    check_engine_runtime(&engine_cmd, Some(&cache_file), profile, repair);
                let broken = matches!(&result, Err(failure) if failure.problem == RuntimeProblem::PackagesBroken);
                repair_failed.store(broken, Ordering::Relaxed);
                telemetry.emit(
                    None,
                    "engine_check",
                    serde_json::json!({
                        "ready": result.is_ok(),
                        "problem": result.as_ref().err().map(|failure| failure.problem.code()),
                        "error": result.as_ref().err().and_then(|failure| failure.detail.clone()),
                        "check_ms": started.elapsed().as_secs_f64() * 1000.,
                    }),
                );
                running.store(false, Ordering::Release);
                let _ = proxy.send_event(DaemonEvent::EngineChecked(
                    result.map_err(|failure| failure.problem),
                ));
            });
        if spawned.is_err() {
            // Unknown is not broken: let a dictation find out.
            self.running.store(false, Ordering::Release);
            let _ = self.proxy.send_event(DaemonEvent::EngineChecked(Ok(())));
        }
    }
}

/// Only the Setup field is observed. Sample for a bounded interval so a
/// late duplicate, edit or loss of focus cannot receive a success message.
struct PendingTest {
    id: u32,
    expected: String,
    sent: Instant,
    first_match: Option<Duration>,
}

impl PendingTest {
    fn new(id: u32, expected: String, sent: Instant) -> Self {
        Self {
            id,
            expected,
            sent,
            first_match: None,
        }
    }

    fn observe(&mut self, observed: Option<&str>, now: Instant) -> Option<bool> {
        let elapsed = now.saturating_duration_since(self.sent);
        match observed {
            Some("") if self.first_match.is_none() && !self.expected.is_empty() => {}
            Some(text) if text == self.expected && !text.is_empty() => {
                self.first_match.get_or_insert(elapsed);
            }
            _ => return Some(false),
        }
        (elapsed >= Duration::from_millis(500)).then_some(self.first_match.is_some())
    }
}

fn run_preview_overlay(output_dir: &Path) -> Result<()> {
    let mut event_loop = EventLoopBuilder::<()>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    let mtm =
        MainThreadMarker::new().context("overlay preview must run on the macOS main thread")?;
    let paths = render_overlay_preview_suite(output_dir, mtm)?;
    for path in paths {
        println!("{}", path.display());
    }
    drop(event_loop);
    Ok(())
}

fn run_preview_preferences(output_dir: &Path) -> Result<()> {
    let mut event_loop = EventLoopBuilder::<()>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    let paths = render_preferences_preview_suite(&event_loop, output_dir)?;
    for path in paths {
        println!("{}", path.display());
    }
    drop(event_loop);
    Ok(())
}

fn should_auto_relaunch_for_paste(
    accessibility_granted_edge: bool,
    perms: PermissionsSnapshot,
    activity: Activity,
    downloading: bool,
    setup_visible: bool,
    can_relaunch: bool,
    auto_relaunched_for_paste: bool,
) -> bool {
    accessibility_granted_edge
        && perms.needs_relaunch_for_paste()
        && activity == Activity::Idle
        && !downloading
        && setup_visible
        && can_relaunch
        && !auto_relaunched_for_paste
}

fn sync_permissions_and_hotkey(
    observed: &mut PermissionsSnapshot,
    hotkey_monitor: &mut Option<RightOptionMonitor>,
    status_note: &mut Option<String>,
    permission_recheck: &mut PermissionRecheck,
    proxy: &tao::event_loop::EventLoopProxy<DaemonEvent>,
    telemetry: &Telemetry,
) -> bool {
    let was_accessibility_trusted = observed.accessibility;
    let current = PermissionsSnapshot::current();
    if hotkey_monitor.is_none() && current.accessibility {
        let (mon, note) = try_register_hotkey(proxy);
        *hotkey_monitor = mon;
        if hotkey_monitor.is_some() {
            if status_note.as_deref().is_some_and(|s| {
                s.starts_with("Hotkey inactive:")
                    || s.starts_with("Copied; enable Accessibility")
                    || s.starts_with("Accessibility reset")
                    || s.starts_with("Confirm Accessibility reset")
            }) {
                *status_note = note;
            }
            telemetry.emit(
                None,
                "hotkey_registered",
                serde_json::json!({
                    "source": "live_accessibility_update",
                    "post_events": current.post_events,
                }),
            );
        }
    } else if hotkey_monitor.is_some() && !current.accessibility {
        *hotkey_monitor = None;
        *status_note = Some("Hotkey inactive: Accessibility permission revoked".into());
        telemetry.emit(None, "hotkey_revoked", serde_json::json!({}));
    }

    if current != *observed {
        *observed = current;
        telemetry.emit(
            None,
            "permissions_changed",
            serde_json::json!({
                "accessibility": current.accessibility,
                "post_events": current.post_events,
                "paste_allowed": current.paste_allowed(),
                "needs_relaunch_for_paste": current.needs_relaunch_for_paste(),
                "microphone": current.microphone,
            }),
        );
    }

    if hotkey_monitor.is_some() && current.paste_allowed() {
        permission_recheck.clear();
    }

    !was_accessibility_trusted && current.accessibility
}

fn try_register_hotkey(
    proxy: &tao::event_loop::EventLoopProxy<DaemonEvent>,
) -> (Option<RightOptionMonitor>, Option<String>) {
    let hotkey_proxy = proxy.clone();
    match RightOptionMonitor::register(move |act| {
        let _ = hotkey_proxy.send_event(DaemonEvent::Hotkey(act, Instant::now()));
    }) {
        Ok(mon) => (Some(mon), None),
        Err(err) => (None, Some(format!("Hotkey inactive: {err:#}"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_menu_snapshot(
    state: &DaemonState,
    engine_loaded: bool,
    can_copy_last: bool,
    settings: &Settings,
    inputs: &Inputs,
    can_relaunch: bool,
    needs_relaunch_for_paste: bool,
    status_note: Option<&str>,
) -> MenuSnapshot {
    MenuSnapshot {
        app_name: APP_NAME.to_owned(),
        activity: state.activity(),
        engine_loaded,
        can_copy_last,
        paste_enabled: settings.paste,
        drafts_enabled: settings.show_live_draft,
        active_mic_name: inputs
            .resolve(settings.microphone.as_ref())
            .map(|m| m.name.clone()),
        mic_count: inputs.devices.len(),
        can_relaunch,
        needs_relaunch_for_paste,
        status_note: status_note.map(str::to_owned),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_setup_snapshot(
    perms: PermissionsSnapshot,
    mic_prompt: MicrophonePrompt,
    input_available: bool,
    can_relaunch: bool,
    adhoc_signed: bool,
    model_ready: bool,
    model_state: ProfileState,
    model_downloading: bool,
    model_progress_fraction: Option<u8>,
    engine: EngineRuntime,
    engine_loaded: bool,
    test_recording: bool,
    test_message: &str,
    app_path_display: &str,
) -> SetupSnapshot {
    let microphone_status_text = match perms.microphone {
        MicrophoneStatus::Authorized => "Authorized".into(),
        MicrophoneStatus::NotDetermined => "Permission not requested yet".into(),
        MicrophoneStatus::Denied => "Denied — enable in System Settings".into(),
        MicrophoneStatus::Restricted => "Restricted by system policy".into(),
    };
    let accessibility_status_text = if perms.paste_allowed() {
        "Authorized for shortcuts and paste".into()
    } else if perms.needs_relaunch_for_paste() {
        "Right Option active — relaunch Nemo to enable auto-paste".into()
    } else if adhoc_signed {
        "Turn on this copy of Nemo in Accessibility.".into()
    } else {
        "Enable in Privacy & Security → Accessibility".into()
    };
    let model_status_text = if model_downloading {
        match model_progress_fraction {
            Some(pct) => format!("Downloading {MODEL_LABEL}… {pct}%"),
            None => format!("Downloading {MODEL_LABEL}…"),
        }
    } else if model_ready && engine == EngineRuntime::Ready {
        format!("Ready — {MODEL_STATUS_LABEL}")
    } else if model_ready {
        format!("Downloaded — {MODEL_STATUS_LABEL}")
    } else if matches!(model_state, ProfileState::Unprovisioned { missing, total } if missing == total)
    {
        "Not downloaded yet (4.3 GB)".into()
    } else {
        format!(
            "{MODEL_LABEL} — {}",
            model_state
                .reason()
                .unwrap_or_else(|| "Model weights need preparation".into())
        )
    };
    let engine_status_text = if engine_loaded {
        format!("Warm — {MODEL_LABEL} resident in Seatbelt sandbox")
    } else {
        match engine {
            EngineRuntime::Checking => "Checking whether the speech engine can start…".into(),
            EngineRuntime::Ready => "Loads on demand in a local sandbox".into(),
            EngineRuntime::Unavailable(problem) => problem.summary().into(),
        }
    };
    SetupSnapshot {
        microphone_authorized: perms.recording_allowed(),
        input_available,
        microphone_status_text,
        microphone_can_request: perms.microphone == MicrophoneStatus::NotDetermined
            && mic_prompt == MicrophonePrompt::Available,
        accessibility_trusted: perms.accessibility,
        post_events_allowed: perms.post_events,
        can_relaunch,
        adhoc_signed,
        accessibility_status_text,
        model_ready,
        model_downloading,
        model_progress_fraction,
        model_status_text,
        engine,
        engine_status_text,
        test_recording,
        test_opening: false,
        test_message: test_message.to_owned(),
        paste_enabled: false,
        busy: test_recording,
        app_path_display: app_path_display.to_owned(),
    }
}

fn build_settings_snapshot(
    settings: &Settings,
    inputs: &Inputs,
    status_message: &str,
) -> SettingsSnapshot {
    let sound_pack_index = SoundPack::ALL
        .iter()
        .position(|&p| p == settings.sound_pack)
        .unwrap_or(0);
    let sound_pack_labels = SoundPack::ALL
        .iter()
        .map(|p| p.label().to_owned())
        .collect();
    SettingsSnapshot {
        engine_label: MODEL_LABEL.to_owned(),
        inputs: inputs.clone(),
        selected_microphone: settings.microphone.clone(),
        voice_cleanup: settings.voice_cleanup,
        cleanup_available: nemo_daemon::voice_cleanup::available(),
        paste_enabled: settings.paste,
        remove_trailing_period: settings.remove_trailing_period,
        show_live_draft: settings.show_live_draft,
        preview: settings.preview,
        clean_transcript: settings.clean_transcript,
        sound_pack_index,
        sound_pack_labels,
        idle_unload_secs: settings.idle_unload_secs,
        launch_on_startup: startup::is_enabled(),
        launch_on_startup_available: startup::available(),
        compact_finish_cue: settings.compact_finish_cue,
        status_message: status_message.to_owned(),
    }
}

fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn pause_status_note(state: &DaemonState) -> String {
    match state.pause_reason() {
        Some(reason) if !reason.trim().is_empty() => {
            format!("Paused ({}) — click menu to resume", reason.trim())
        }
        _ => "Paused — click menu to resume".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_only_credits_exactly_one_observed_insertion() {
        let start = Instant::now();
        let later = start + Duration::from_millis(500);
        let mut test = PendingTest::new(7, "ok".into(), start);
        assert_eq!(test.observe(Some(""), start), None);
        assert_eq!(
            test.observe(Some("ok"), start + Duration::from_millis(33)),
            None
        );
        assert_eq!(test.observe(Some("ok"), later), Some(true));
        assert_eq!(test.first_match, Some(Duration::from_millis(33)));
        for observed in [Some("okok"), Some(""), Some("earlier"), None] {
            let mut test = PendingTest::new(7, "ok".into(), start);
            assert_eq!(test.observe(Some("ok"), start), None);
            assert_eq!(test.observe(observed, start), Some(false));
        }
        let mut missing = PendingTest::new(9, "ok".into(), start);
        assert_eq!(missing.observe(Some(""), later), Some(false));
    }

    #[test]
    fn cli_parses_quit_if_idle_and_clean_verbatim_flags() {
        let quit_idle = Cli::try_parse_from(["nemo-daemon", "quit", "--if-idle"]).unwrap();
        assert!(matches!(
            quit_idle.command,
            Some(Command::Quit { if_idle: true })
        ));

        let quit_force = Cli::try_parse_from(["nemo-daemon", "quit"]).unwrap();
        assert!(matches!(
            quit_force.command,
            Some(Command::Quit { if_idle: false })
        ));

        let defaults = Settings::default();
        assert!(defaults.clean_transcript);

        let default_cli = Cli::try_parse_from(["nemo-daemon", "config"]).unwrap();
        assert!(default_cli.effective_clean_transcript(&defaults));

        let verbatim_cli = Cli::try_parse_from(["nemo-daemon", "--verbatim", "config"]).unwrap();
        assert!(!verbatim_cli.effective_clean_transcript(&defaults));

        let clean_override = Settings {
            clean_transcript: false,
            ..Settings::default()
        };
        let clean_cli = Cli::try_parse_from(["nemo-daemon", "--clean", "config"]).unwrap();
        assert!(clean_cli.effective_clean_transcript(&clean_override));

        assert!(Cli::try_parse_from(["nemo-daemon", "--clean", "--verbatim"]).is_err());

        let relaunch = Cli::try_parse_from(["nemo-daemon", "relaunch"]).unwrap();
        assert!(matches!(relaunch.command, Some(Command::Relaunch)));

        let preview =
            Cli::try_parse_from(["nemo-daemon", "preview-preferences", "--output", "/tmp/out"])
                .unwrap();
        assert!(matches!(
            preview.command,
            Some(Command::PreviewPreferences { ref output }) if output == Path::new("/tmp/out")
        ));
    }

    #[test]
    fn setup_never_calls_speech_ready_without_a_working_engine() {
        let snapshot = |engine| {
            build_setup_snapshot(
                PermissionsSnapshot {
                    accessibility: true,
                    post_events: true,
                    microphone: MicrophoneStatus::Authorized,
                },
                MicrophonePrompt::Finished,
                true, // Input connected.
                true,
                false,
                true, // Model downloaded.
                ProfileState::Verified,
                false,
                None,
                engine,
                false,
                false,
                "",
                "~/Applications/Nemo.app",
            )
        };
        let ready = snapshot(EngineRuntime::Ready);
        assert!(ready.all_ready());
        assert!(ready.model_status_text.starts_with("Ready"));
        for engine in [
            EngineRuntime::Checking,
            EngineRuntime::Unavailable(RuntimeProblem::UvMissing),
            EngineRuntime::Unavailable(RuntimeProblem::PackagesMissing),
            EngineRuntime::Unavailable(RuntimeProblem::StartFailed),
        ] {
            let setup = snapshot(engine);
            assert!(!setup.all_ready(), "{engine:?}");
            assert!(!setup.model_status_text.contains("Ready"), "{engine:?}");
        }
        let absent = snapshot(EngineRuntime::Unavailable(RuntimeProblem::UvMissing));
        assert!(absent.engine_status_text.contains("uv isn’t installed"));
    }

    #[test]
    fn setup_snapshot_distinguishes_missing_ax_stale_post_events_and_ready() {
        let missing = build_setup_snapshot(
            PermissionsSnapshot {
                accessibility: false,
                post_events: false,
                microphone: MicrophoneStatus::Authorized,
            },
            MicrophonePrompt::Finished,
            true, // Input connected.
            true,
            false,
            true,
            ProfileState::Verified,
            false,
            None,
            EngineRuntime::Ready,
            false,
            false,
            "",
            "~/Applications/Nemo.app",
        );
        assert!(!missing.shortcut_and_paste_ready());
        assert!(
            missing
                .accessibility_status_text
                .contains("Privacy & Security")
        );

        let adhoc_missing = build_setup_snapshot(
            PermissionsSnapshot {
                accessibility: false,
                post_events: false,
                microphone: MicrophoneStatus::Authorized,
            },
            MicrophonePrompt::Finished,
            true, // Input connected.
            true,
            true,
            true,
            ProfileState::Verified,
            false,
            None,
            EngineRuntime::Ready,
            false,
            false,
            "",
            "~/Applications/Nemo.app",
        );
        assert!(adhoc_missing.adhoc_signed);
        assert!(
            adhoc_missing
                .accessibility_status_text
                .contains("this copy")
        );

        let stale_post = build_setup_snapshot(
            PermissionsSnapshot {
                accessibility: true,
                post_events: false,
                microphone: MicrophoneStatus::Authorized,
            },
            MicrophonePrompt::Finished,
            true, // Input connected.
            true,
            false,
            true,
            ProfileState::Verified,
            false,
            None,
            EngineRuntime::Ready,
            false,
            false,
            "",
            "~/Applications/Nemo.app",
        );
        assert!(stale_post.accessibility_trusted);
        assert!(!stale_post.post_events_allowed);
        assert!(!stale_post.shortcut_and_paste_ready());
        assert!(stale_post.accessibility_status_text.contains("relaunch"));

        let ready = build_setup_snapshot(
            PermissionsSnapshot {
                accessibility: true,
                post_events: true,
                microphone: MicrophoneStatus::Authorized,
            },
            MicrophonePrompt::Finished,
            true, // Input connected.
            true,
            false,
            true,
            ProfileState::Verified,
            false,
            None,
            EngineRuntime::Ready,
            false,
            false,
            "",
            "~/Applications/Nemo.app",
        );
        assert!(ready.shortcut_and_paste_ready());
        assert!(ready.all_ready());
        assert!(ready.accessibility_status_text.contains("Authorized"));
    }

    #[test]
    fn auto_relaunch_for_paste_fires_only_on_live_idle_visible_edge() {
        let needs_relaunch = PermissionsSnapshot {
            accessibility: true,
            post_events: false,
            microphone: MicrophoneStatus::Authorized,
        };
        let paste_ready = PermissionsSnapshot {
            accessibility: true,
            post_events: true,
            microphone: MicrophoneStatus::Authorized,
        };

        // Fires when all safety conditions hold on a live false -> true edge.
        assert!(should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Idle,
            false,
            true,
            true,
            false,
        ));
        // One-shot guard prevents repeated relaunches.
        assert!(!should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Idle,
            false,
            true,
            true,
            true,
        ));
        // Does not fire without a live false -> true edge.
        assert!(!should_auto_relaunch_for_paste(
            false,
            needs_relaunch,
            Activity::Idle,
            false,
            true,
            true,
            false,
        ));
        // Does not fire if PostEvent is already active, busy, downloading, hidden, or unbundled.
        assert!(!should_auto_relaunch_for_paste(
            true,
            paste_ready,
            Activity::Idle,
            false,
            true,
            true,
            false,
        ));
        assert!(!should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Recording,
            false,
            true,
            true,
            false,
        ));
        assert!(!should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Idle,
            true,
            true,
            true,
            false,
        ));
        assert!(!should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Idle,
            false,
            false,
            true,
            false,
        ));
        assert!(!should_auto_relaunch_for_paste(
            true,
            needs_relaunch,
            Activity::Idle,
            false,
            true,
            false,
            false,
        ));
    }

    #[test]
    fn streaming_sha256_matches_one_shot_digest_across_multi_chunk_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("blob.bin");
        let payload: Vec<u8> = (0..(200 * 1024 + 137))
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect();
        fs::write(&path, &payload).unwrap();
        let expected: String = Sha256::digest(&payload)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(sha256_file(&path).unwrap(), expected);
    }

    #[test]
    fn draft_events_skip_menu_hotkey_and_prefs_rebuilds() {
        let draft_ev = DaemonEvent::Engine(EngineEvent::Draft {
            session_id: 1,
            revision: 3,
            text: "Move the review to Thursday".into(),
        });
        assert_eq!(
            classify_daemon_event_impact(&draft_ev),
            EventUiImpact {
                hotkey: false,
                menu: false,
                overlay: true,
                prefs: false,
            }
        );

        let edit = nemo_daemon::preview::Edit::Waveform(nemo_daemon::preview::Waveform::Flow);
        let style = DaemonEvent::Preferences(PreferencesAction::EditPreview(edit), Instant::now());
        assert_eq!(
            classify_daemon_event_impact(&style),
            EventUiImpact {
                hotkey: false,
                menu: false,
                overlay: true,
                prefs: true,
            }
        );
        let progress_ev = DaemonEvent::DownloadProgress(42);
        assert_eq!(
            classify_daemon_event_impact(&progress_ev),
            EventUiImpact {
                hotkey: false,
                menu: false,
                overlay: false,
                prefs: true,
            }
        );

        let toggle_ev = DaemonEvent::Hotkey(HotkeyAction::Toggle, Instant::now());
        assert_eq!(classify_daemon_event_impact(&toggle_ev), EventUiImpact::ALL);

        let prewarm_ev = DaemonEvent::Hotkey(HotkeyAction::Prewarm, Instant::now());
        assert_eq!(
            classify_daemon_event_impact(&prewarm_ev),
            EventUiImpact::NONE
        );

        let start_hold_ev = DaemonEvent::Hotkey(HotkeyAction::StartHold, Instant::now());
        assert_eq!(
            classify_daemon_event_impact(&start_hold_ev),
            EventUiImpact::ALL
        );

        let loaded_ev = DaemonEvent::Engine(EngineEvent::Loaded { load_ms: 1200.0 });
        assert_eq!(classify_daemon_event_impact(&loaded_ev), EventUiImpact::ALL);
    }

    #[test]
    fn loop_timers_only_run_on_resume_or_main_events_cleared() {
        assert!(should_run_loop_timers::<DaemonEvent>(
            &TaoEvent::MainEventsCleared
        ));
        assert!(!should_run_loop_timers::<DaemonEvent>(
            &TaoEvent::RedrawEventsCleared
        ));
        assert!(!should_run_loop_timers::<DaemonEvent>(
            &TaoEvent::NewEvents(StartCause::Init)
        ));
        assert!(!should_run_loop_timers::<DaemonEvent>(
            &TaoEvent::NewEvents(StartCause::Poll)
        ));
        assert!(!should_run_loop_timers::<DaemonEvent>(
            &TaoEvent::UserEvent(DaemonEvent::Hotkey(HotkeyAction::Toggle, Instant::now()))
        ));
    }
}
