use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use objc2::MainThreadMarker;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tao::{
    event::{Event as TaoEvent, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    platform::macos::{ActivationPolicy, EventLoopExtMacOS},
};
use tray_icon::menu::{MenuEvent, MenuId};
use twin_daemon::{
    audio_devices::{DeviceChangeListener, Inputs},
    capture::{AudioEvent, AudioWorker, CoreAudioCapture},
    control::{
        self, ControlCommand, ControlRequest, ControlServer, ReadinessJson, StatusJson,
        activity_wire_name,
    },
    delivery::{
        DeliveryOutcome, DeliverySink, DryRunDeliverySink, LastDictation, MacOsDeliverySink,
        copy_last_dictation,
    },
    downloader::{self, Downloader},
    engine_worker::{EngineCmd, EngineEvent, EngineWorker, EngineWorkerConfig},
    hotkey::{HotkeyAction, RightOptionMonitor},
    model_store::{ModelStore, ProfileState},
    paths::{
        RuntimeIdentity, app_bundle_path, check_model_dir, default_data_dir_for,
        default_engine_cmd, ensure_data_dir, resolve_model_dir_for_profile,
    },
    permissions::{self, MicrophonePrompt, MicrophoneStatus, PermissionsSnapshot},
    preferences::{
        Pane, PreferencesAction, PreferencesWindow, SettingsSnapshot, SetupSnapshot,
        render_preferences_preview_suite,
    },
    sandbox,
    settings::{Settings, SoundPack, SpeechModel},
    sounds::{Cue, SoundPlayer},
    startup,
    state::{Activity, CancelTarget, DaemonState},
    telemetry::Telemetry,
    transcribe::{TranscribeConfig, transcribe_wavs},
    ui::{
        MenuAction, MenuSnapshot, OverlayAction, OverlayController, OverlaySnapshot,
        TrayController, render_overlay_preview_suite,
    },
};

#[derive(Parser, Debug)]
#[command(
    name = "nemo-twin-daemon",
    version,
    about = "Greenfield Nemo Digital Twin live dictation daemon & CLI"
)]
struct Cli {
    /// Print this executable's identity JSON and exit.
    #[arg(long, global = true)]
    identity: bool,

    /// Run with official Nemo identity (`computer.nemo.dictate` / ~/Library/Application Support/Nemo).
    #[arg(long, global = true)]
    official: bool,

    /// Override prepared model directory.
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,

    /// Select speech model profile (`nemo-fast` or `cohere-transcribe-2`).
    #[arg(long, alias = "profile", global = true)]
    model_profile: Option<String>,

    /// Enable Clean Mode (`FLAG_CLEAN_MODE`) to remove filler words and repetitions.
    #[arg(long, global = true)]
    clean: bool,

    /// Override data directory.
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,

    /// Override twin-engine launcher script or binary.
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

    /// Disable custom Metal kernel fusions (ablation toggle).
    #[arg(long, global = true)]
    no_fusions: bool,

    /// Override MTP decode speculation depth at Stop (1, 2, or 3).
    #[arg(long, global = true)]
    mtp_k: Option<u8>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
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
    /// Gracefully quit the running daemon.
    Quit,
    /// Print post-install readiness summary.
    UpgradeStatus {
        #[arg(long)]
        deferred: bool,
    },
    /// Print effective configuration TOML.
    Config,
    /// Transcribe one or more WAV files offline using a confined twin-engine subprocess.
    Transcribe {
        #[arg(long)]
        json: bool,
        #[arg(required = true)]
        wavs: Vec<PathBuf>,
    },
    /// Inspect, verify, or download the pinned 4-bit speech model.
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
    /// Verify SHA-256 digests of all pinned model files for the active profile.
    Verify,
    /// Download or resume missing/corrupt pinned model files inside the download sandbox.
    Download,
    /// Persist active speech model profile (`nemo-fast` or `cohere-transcribe-2`) in settings.json.
    Use {
        /// Manifest profile name (`nemo-fast` or `cohere-transcribe-2`).
        profile: String,
    },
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
        let mut extra = Vec::new();
        if self.no_fusions {
            extra.push(("NEMO_TWIN_FUSIONS".into(), "0".into()));
        }
        if let Some(k) = self.mtp_k {
            extra.push(("NEMO_TWIN_MTP_K".into(), k.to_string()));
        }
        extra
    }
}

#[derive(Debug)]
enum DaemonEvent {
    Hotkey(HotkeyAction),
    Overlay(OverlayAction),
    Menu(MenuId),
    Preferences(PreferencesAction),
    Control(ControlRequest),
    AudioDevicesChanged,
    PermissionsChanged,
    Audio(AudioEvent),
    Engine(EngineEvent),
    DownloadProgress(u8),
    DownloadFinished(Result<(), String>),
    Quit,
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn self_identity_json(identity: RuntimeIdentity, exe: &Path, exe_sha256: &str) -> String {
    serde_json::json!({
        "app": identity.app_name,
        "bundle_id": identity.bundle_id,
        "executable": exe.display().to_string(),
        "pid": std::process::id(),
        "sha256": exe_sha256,
        "twin_daemon": true,
        "official": identity.official,
    })
    .to_string()
}

fn resolve_data_dir(cli: &Cli, identity: RuntimeIdentity) -> Result<PathBuf> {
    match &cli.data_dir {
        Some(p) => Ok(p.clone()),
        None => default_data_dir_for(identity),
    }
}

fn resolve_speech_model(cli: &Cli, settings: &Settings) -> Result<SpeechModel> {
    match cli.model_profile.as_deref() {
        Some(raw) => SpeechModel::parse_profile(raw),
        None => Ok(settings.speech_model),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let exe = env::current_exe()?.canonicalize()?;
    let identity = RuntimeIdentity::detect(cli.official, &exe);

    // Internal constrained download worker must run BEFORE any extra disk/IPC initialization.
    if let Some(Command::DownloadWorker {
        parent_pid,
        data_dir,
    }) = cli.command
    {
        return downloader::worker(parent_pid, &data_dir);
    }

    let exe_sha256 = sha256_file(&exe)?;
    if cli.identity {
        println!("{}", self_identity_json(identity, &exe, &exe_sha256));
        return Ok(());
    }

    match &cli.command {
        None | Some(Command::Run) => run_daemon(cli, identity, exe, exe_sha256),
        Some(Command::Identity { self_only }) => {
            if *self_only {
                println!("{}", self_identity_json(identity, &exe, &exe_sha256));
                Ok(())
            } else {
                let data_dir = resolve_data_dir(&cli, identity)?;
                println!("{}", control::send(&data_dir, "identity")?);
                Ok(())
            }
        }
        Some(Command::Status { json }) => {
            let data_dir = resolve_data_dir(&cli, identity)?;
            let cmd = if *json { "status --json" } else { "status" };
            println!("{}", control::send(&data_dir, cmd)?);
            Ok(())
        }
        Some(Command::Readiness) => {
            let data_dir = resolve_data_dir(&cli, identity)?;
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
                let data_dir = resolve_data_dir(&cli, identity)?;
                println!("{}", control::send(&data_dir, "permissions")?);
                Ok(())
            }
        }
        Some(Command::Start) => send_and_print(&cli, identity, "start"),
        Some(Command::Stop) => send_and_print(&cli, identity, "stop"),
        Some(Command::Cancel) => send_and_print(&cli, identity, "cancel"),
        Some(Command::CopyLast) => {
            let data_dir = resolve_data_dir(&cli, identity)?;
            let reply = control::send(&data_dir, "copy-last")?;
            if let Some(err) = reply.strip_prefix("ERR:") {
                eprintln!("{err}");
                std::process::exit(1);
            }
            println!("{reply}");
            Ok(())
        }
        Some(Command::Warm) => send_and_print(&cli, identity, "warm"),
        Some(Command::Unload) => send_and_print(&cli, identity, "unload"),
        Some(Command::Settings) => send_and_print(&cli, identity, "settings"),
        Some(Command::Setup) => send_and_print(&cli, identity, "setup"),
        Some(Command::Menu) => send_and_print(&cli, identity, "menu"),
        Some(Command::Quit) => send_and_print(&cli, identity, "quit"),
        Some(Command::UpgradeStatus { deferred }) => {
            let data_dir = resolve_data_dir(&cli, identity)?;
            if *deferred {
                println!(
                    "Installed {} (launch deferred). Open {} to verify permissions.",
                    identity.app_name, identity.app_name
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
                    let settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
                    let speech_model = resolve_speech_model(&cli, &settings)?;
                    let profile = speech_model.profile_name();
                    let model_dir =
                        resolve_model_dir_for_profile(&data_dir, profile, cli.model_dir.clone());
                    let model_ok = ModelStore::at_directory_for_profile(model_dir, profile)?
                        .state()
                        .is_usable();
                    println!(
                        "{}: model={}, microphone={:?}, accessibility={}, model_ready={}",
                        identity.app_name, profile, perms.microphone, perms.accessibility, model_ok
                    );
                    Ok(())
                }
            }
        }
        Some(Command::Config) => {
            let data_dir = resolve_data_dir(&cli, identity)?;
            let mut settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
            settings.speech_model = resolve_speech_model(&cli, &settings)?;
            if cli.clean {
                settings.clean_transcript = true;
            }
            let model_dir = resolve_model_dir_for_profile(
                &data_dir,
                settings.speech_model.profile_name(),
                cli.model_dir.clone(),
            );
            let engine_cmd = match &cli.engine_cmd {
                Some(p) => p.clone(),
                None => default_engine_cmd()?,
            };
            print!("{}", settings.to_config_toml(&model_dir, &engine_cmd));
            Ok(())
        }
        Some(Command::Transcribe { json, wavs }) => {
            let data_dir = ensure_data_dir(&resolve_data_dir(&cli, identity)?)?;
            let settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
            let speech_model = resolve_speech_model(&cli, &settings)?;
            let model_dir = resolve_model_dir_for_profile(
                &data_dir,
                speech_model.profile_name(),
                cli.model_dir.clone(),
            );
            check_model_dir(&model_dir)?;
            let engine_cmd = match &cli.engine_cmd {
                Some(p) => p.clone(),
                None => default_engine_cmd()?,
            };
            let sandbox_enabled = cli.sandbox_enabled();
            if sandbox_enabled {
                sandbox::confine_local_only()?;
            }
            let remove_period = if cli.keep_period {
                false
            } else {
                settings.remove_trailing_period
            };
            let clean_transcript = cli.clean || settings.clean_transcript;
            let cfg = TranscribeConfig {
                engine_cmd,
                model_dir,
                data_dir,
                sandbox: sandbox_enabled,
                remove_trailing_period: remove_period,
                clean_transcript,
                extra_env: cli.extra_env(),
            };
            let results = transcribe_wavs(wavs, &cfg)?;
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
        Some(Command::Model { action }) => run_model_command(&cli, identity, action),
        Some(Command::DownloadWorker { .. }) => unreachable!(),
        Some(Command::PreviewOverlay { output }) => run_preview_overlay(output),
        Some(Command::PreviewPreferences { output }) => run_preview_preferences(output),
    }
}

fn send_and_print(cli: &Cli, identity: RuntimeIdentity, command: &str) -> Result<()> {
    let data_dir = resolve_data_dir(cli, identity)?;
    let reply = control::send(&data_dir, command)?;
    if let Some(err) = reply.strip_prefix("ERR:") {
        bail!("{err}");
    }
    println!("{reply}");
    Ok(())
}

fn run_model_command(cli: &Cli, identity: RuntimeIdentity, action: &ModelCommand) -> Result<()> {
    let data_dir = ensure_data_dir(&resolve_data_dir(cli, identity)?)?;
    let mut settings = Settings::load_from_dir(&data_dir).unwrap_or_default();
    if let ModelCommand::Use { profile } = action {
        let model = SpeechModel::parse_profile(profile)?;
        settings.speech_model = model;
        settings.save_to_dir(&data_dir)?;
        let _ = control::send(&data_dir, &format!("set-model {}", model.profile_name()));
        println!(
            "Selected speech model {} ({})",
            model.label(),
            model.profile_name()
        );
        return Ok(());
    }
    let speech_model = resolve_speech_model(cli, &settings)?;
    let profile = speech_model.profile_name();
    let model_dir = resolve_model_dir_for_profile(&data_dir, profile, cli.model_dir.clone());
    let store = ModelStore::at_directory_for_profile(model_dir, profile)?;
    match action {
        ModelCommand::Status => {
            let state = store.state();
            println!(
                "{}",
                serde_json::json!({
                    "profile": profile,
                    "label": speech_model.label(),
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
                "Verified {profile} at {}: {state:?}",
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
            helper.download_profile(profile, &canceled)?;
            println!(
                "Model ({profile}) ready at {}",
                ModelStore::for_profile(&data_dir, profile)?
                    .directory()
                    .display()
            );
            Ok(())
        }
        ModelCommand::Use { .. } => unreachable!(),
    }
}

fn run_daemon(cli: Cli, identity: RuntimeIdentity, exe: PathBuf, exe_sha256: String) -> Result<()> {
    let sandbox_enabled = cli.sandbox_enabled();
    let data_dir = ensure_data_dir(&resolve_data_dir(&cli, identity)?)?;
    let mut settings = Settings::load_from_dir(&data_dir).unwrap_or_default();

    // CLI flags override persisted settings for this session without mutating disk.
    settings.speech_model = resolve_speech_model(&cli, &settings)?;
    if cli.clean {
        settings.clean_transcript = true;
    }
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

    let model_dir = resolve_model_dir_for_profile(
        &data_dir,
        settings.speech_model.profile_name(),
        cli.model_dir.clone(),
    );
    let mut model_state = ModelStore::at_directory_for_profile(
        model_dir.clone(),
        settings.speech_model.profile_name(),
    )?
    .state();
    // If an explicit --model-dir points to a minimal/mock directory with config.json + required
    // weights/pipeline files, treat it as usable for isolated/mock runs.
    let explicit_model_usable = cli.model_dir.is_some() && check_model_dir(&model_dir).is_ok();
    let mut model_ready = model_state.is_usable() || explicit_model_usable;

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
            "app": identity.app_name,
            "bundle_id": identity.bundle_id,
            "official": identity.official,
            "sandbox": sandbox_enabled,
            "dry_run_delivery": cli.dry_run_delivery,
            "paste_enabled": settings.paste,
            "drafts_enabled": settings.show_live_draft,
            "idle_unload_secs": settings.idle_unload_secs,
            "preload": settings.preload_model,
            "speech_model": settings.speech_model,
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
            let _ = ctl_proxy.send_event(DaemonEvent::Control(req));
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
        Arc::new(MacOsDeliverySink)
    };
    let last_dictation = LastDictation::default();
    let sound_player = SoundPlayer::new().ok();

    let engine_cfg = EngineWorkerConfig {
        engine_cmd,
        model_dir: model_dir.clone(),
        sandbox: sandbox_enabled,
        extra_env: cli.extra_env(),
        idle_unload: Duration::from_secs(settings.idle_unload_secs),
        remove_trailing_period: settings.remove_trailing_period,
        paste_enabled: settings.paste,
        clean_transcript: settings.clean_transcript,
        speech_profile: settings.speech_model.telemetry_profile().to_owned(),
    };

    let engine_proxy = proxy.clone();
    let mut engine_worker = Some(EngineWorker::spawn(
        engine_cfg,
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
        Arc::new(CoreAudioCapture),
        engine_handle.clone(),
        telemetry.clone(),
        Arc::new(move |ev| {
            let _ = audio_proxy.send_event(DaemonEvent::Audio(ev));
        }),
    )?);

    let (mut hotkey_monitor, mut status_note) = try_register_hotkey(&proxy);

    let menu_proxy = proxy.clone();
    MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
        let _ = menu_proxy.send_event(DaemonEvent::Menu(ev.id));
    }));

    let mtm = MainThreadMarker::new().context("daemon UI must run on the macOS main thread")?;
    let mut inputs = Inputs::current().unwrap_or_default();
    let mut state = DaemonState::new();
    let mut engine_loaded = false;
    let mut unloaded_status_hint = false;
    let mut mic_prompt = MicrophonePrompt::default();
    let mut downloading = false;
    let mut download_progress: Option<u8> = None;
    let mut download_cancel = Arc::new(AtomicBool::new(false));
    let mut test_transcript = String::new();
    let mut settings_message = String::new();

    let app_path_for_reveal = app_bundle_path(&exe).unwrap_or_else(|| exe.clone());
    let app_path_display = app_path_for_reveal.display().to_string();

    let initial_menu = build_menu_snapshot(
        identity,
        &state,
        engine_loaded,
        last_dictation.is_available(),
        &settings,
        &inputs,
        status_note.as_deref(),
    );
    let mut tray = TrayController::new(&initial_menu)?;

    let overlay_proxy = proxy.clone();
    let mut overlay = OverlayController::new(
        move |act| {
            let _ = overlay_proxy.send_event(DaemonEvent::Overlay(act));
        },
        mtm,
    );

    let prefs_proxy = proxy.clone();
    let prefs = PreferencesWindow::new(&event_loop, move |act| {
        let _ = prefs_proxy.send_event(DaemonEvent::Preferences(act));
    })?;
    let prefs_window_id = prefs.window_id();

    if settings.preload_model && model_ready {
        engine_handle.send(EngineCmd::Prepare {
            session_id: None,
            canceled: Arc::new(AtomicBool::new(false)),
        });
    }

    let mut control_server = Some(control_server);
    let identity_payload = self_identity_json(identity, &exe, &exe_sha256);
    let mut recording_started_at: Option<Instant> = None;
    let mut next_overlay_tick: Option<Instant> = None;

    event_loop.run(move |event, _, control_flow| {
        match event {
            TaoEvent::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } if window_id == prefs_window_id => {
                prefs.hide();
            }
            TaoEvent::UserEvent(daemon_ev) => {
                let mut should_quit = false;

                match daemon_ev {
                    DaemonEvent::Hotkey(HotkeyAction::Toggle) => match state.activity() {
                        Activity::Idle => {
                            if !model_ready {
                                status_note =
                                    Some("Speech model not ready — open Setup & Repair".into());
                                prefs.show(Pane::Setup);
                            } else if let Some(handle) = state.begin_start() {
                                status_note = None;
                                unloaded_status_hint = false;
                                if let Some(sp) = sound_player.as_ref() {
                                    sp.play_recording(
                                        settings.sound_pack,
                                        Cue::Start,
                                        Arc::clone(&handle.canceled),
                                    );
                                }
                                engine_handle.send(EngineCmd::Prepare {
                                    session_id: Some(handle.session_id),
                                    canceled: Arc::clone(&handle.canceled),
                                });
                                if let Some(aw) = audio_worker.as_ref() {
                                    aw.start(
                                        handle.session_id,
                                        settings.microphone.clone(),
                                        settings.show_live_draft,
                                        handle.canceled,
                                    );
                                }
                            }
                        }
                        Activity::Starting => {
                            state.queue_stop_during_start();
                        }
                        Activity::Recording => {
                            let stopped_at = Instant::now();
                            if let Some(handle) = state.begin_stop(stopped_at) {
                                if let Some(sp) = sound_player.as_ref() {
                                    sp.play_recording(
                                        settings.sound_pack,
                                        Cue::Stop,
                                        Arc::clone(&handle.canceled),
                                    );
                                }
                                if let Some(aw) = audio_worker.as_ref() {
                                    aw.stop(handle.session_id, stopped_at);
                                }
                            }
                        }
                        _ => {}
                    },
                    DaemonEvent::Hotkey(HotkeyAction::Cancel)
                    | DaemonEvent::Overlay(OverlayAction::Cancel) => {
                        trigger_cancel(&mut state, audio_worker.as_ref(), &engine_handle);
                    }
                    DaemonEvent::Overlay(OverlayAction::Stop) => {
                        let stopped_at = Instant::now();
                        if let Some(handle) = state.begin_stop(stopped_at) {
                            if let Some(sp) = sound_player.as_ref() {
                                sp.play_recording(
                                    settings.sound_pack,
                                    Cue::Stop,
                                    Arc::clone(&handle.canceled),
                                );
                            }
                            if let Some(aw) = audio_worker.as_ref() {
                                aw.stop(handle.session_id, stopped_at);
                            }
                        }
                    }
                    DaemonEvent::Menu(menu_id) => {
                        if let Some(action) = tray.classify_menu_id(&menu_id) {
                            match action {
                                MenuAction::Toggle => match state.activity() {
                                    Activity::Idle => {
                                        if !model_ready {
                                            status_note = Some(
                                                "Speech model not ready — open Setup & Repair"
                                                    .into(),
                                            );
                                            prefs.show(Pane::Setup);
                                        } else if let Some(handle) = state.begin_start() {
                                            status_note = None;
                                            unloaded_status_hint = false;
                                            if let Some(sp) = sound_player.as_ref() {
                                                sp.play_recording(
                                                    settings.sound_pack,
                                                    Cue::Start,
                                                    Arc::clone(&handle.canceled),
                                                );
                                            }
                                            engine_handle.send(EngineCmd::Prepare {
                                                session_id: Some(handle.session_id),
                                                canceled: Arc::clone(&handle.canceled),
                                            });
                                            if let Some(aw) = audio_worker.as_ref() {
                                                aw.start(
                                                    handle.session_id,
                                                    settings.microphone.clone(),
                                                    settings.show_live_draft,
                                                    handle.canceled,
                                                );
                                            }
                                        }
                                    }
                                    Activity::Starting => {
                                        state.queue_stop_during_start();
                                    }
                                    Activity::Recording => {
                                        let stopped_at = Instant::now();
                                        if let Some(handle) = state.begin_stop(stopped_at) {
                                            if let Some(sp) = sound_player.as_ref() {
                                                sp.play_recording(
                                                    settings.sound_pack,
                                                    Cue::Stop,
                                                    Arc::clone(&handle.canceled),
                                                );
                                            }
                                            if let Some(aw) = audio_worker.as_ref() {
                                                aw.stop(handle.session_id, stopped_at);
                                            }
                                        }
                                    }
                                    _ => {}
                                },
                                MenuAction::Cancel => {
                                    trigger_cancel(
                                        &mut state,
                                        audio_worker.as_ref(),
                                        &engine_handle,
                                    );
                                }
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
                                    if engine_loaded {
                                        engine_handle.send(EngineCmd::Unload);
                                    } else if model_ready {
                                        engine_handle.send(EngineCmd::Prepare {
                                            session_id: None,
                                            canceled: Arc::new(AtomicBool::new(false)),
                                        });
                                    } else {
                                        prefs.show(Pane::Setup);
                                    }
                                }
                                MenuAction::OpenSettings => {
                                    prefs.show(Pane::Settings);
                                }
                                MenuAction::OpenSetup => {
                                    prefs.show(Pane::Setup);
                                }
                                MenuAction::Quit => should_quit = true,
                            }
                        }
                    }
                    DaemonEvent::Preferences(action) => {
                        settings_message.clear();
                        match action {
                            PreferencesAction::SelectPane(pane) => {
                                prefs.select(pane);
                                if hotkey_monitor.is_none()
                                    && PermissionsSnapshot::current().accessibility
                                {
                                    let (mon, note) = try_register_hotkey(&proxy);
                                    hotkey_monitor = mon;
                                    if hotkey_monitor.is_some() {
                                        status_note = note;
                                    }
                                }
                            }
                            PreferencesAction::SelectSpeechModel(model) => {
                                if model != settings.speech_model {
                                    if state.is_busy() {
                                        settings_message =
                                            "Finish or cancel dictation before switching speech model."
                                                .into();
                                    } else if downloading {
                                        settings_message =
                                            "Wait for or cancel the current model download before switching."
                                                .into();
                                    } else {
                                        settings.speech_model = model;
                                        if let Err(err) = settings.save_to_dir(&data_dir) {
                                            settings_message = format!("Save failed: {err:#}");
                                        }
                                        let next_dir = resolve_model_dir_for_profile(
                                            &data_dir,
                                            model.profile_name(),
                                            None,
                                        );
                                        model_state = ModelStore::at_directory_for_profile(
                                            next_dir.clone(),
                                            model.profile_name(),
                                        )
                                        .map(|s| s.state())
                                        .unwrap_or(ProfileState::Unprovisioned {
                                            missing: 1,
                                            total: 1,
                                        });
                                        model_ready = model_state.is_usable();
                                        engine_handle.send(EngineCmd::SetSpeechProfile(
                                            model.telemetry_profile().to_owned(),
                                        ));
                                        engine_handle.send(EngineCmd::SetModelDir(next_dir));
                                        if !model_ready {
                                            settings_message = format!(
                                                "{} is not downloaded yet — open Setup & Repair.",
                                                model.label()
                                            );
                                        }
                                    }
                                }
                            }
                            PreferencesAction::SelectMicrophone(mic) => {
                                settings.microphone = mic;
                                if let Err(err) = settings.save_to_dir(&data_dir) {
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
                            PreferencesAction::ToggleKeepRecentRecordings(keep) => {
                                settings.keep_recent_recordings = keep;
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
                            }
                            PreferencesAction::ResetAccessibility => {
                                match permissions::reset_accessibility_for_bundle(
                                    identity.bundle_id,
                                ) {
                                    Ok(()) => {
                                        permissions::open_accessibility_settings();
                                        status_note = Some(
                                            "Accessibility reset; re-enable in System Settings"
                                                .into(),
                                        );
                                    }
                                    Err(err) => {
                                        status_note =
                                            Some(format!("Accessibility reset failed: {err:#}"));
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
                                        let dl_profile = settings.speech_model.profile_name();
                                        let dl_slot = Arc::clone(&reserved_downloader);
                                        thread::Builder::new()
                                            .name("twin-download-ui".into())
                                            .spawn(move || {
                                                let done = Arc::new(AtomicBool::new(false));
                                                let prog_done = Arc::clone(&done);
                                                let prog_proxy = dl_proxy.clone();
                                                let prog_dir = dl_data_dir.clone();
                                                let poller = thread::spawn(move || {
                                                    let Ok(store) =
                                                        ModelStore::for_profile(&prog_dir, dl_profile)
                                                    else {
                                                        return;
                                                    };
                                                    let total = store.total_bytes().max(1);
                                                    while !prog_done.load(Ordering::Acquire) {
                                                        let pct = ((store.downloaded_bytes()
                                                            * 100)
                                                            / total)
                                                            .min(99)
                                                            as u8;
                                                        let _ = prog_proxy.send_event(
                                                            DaemonEvent::DownloadProgress(pct),
                                                        );
                                                        thread::sleep(Duration::from_millis(500));
                                                    }
                                                });
                                                let res =
                                                    helper.download_profile(dl_profile, &cancel_ref);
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
                                        status_note = Some(format!(
                                            "Run `model download --profile {}` or reopen app to prepare model",
                                            settings.speech_model.profile_name()
                                        ));
                                    }
                                }
                            }
                            PreferencesAction::CancelDownload => {
                                if downloading {
                                    download_cancel.store(true, Ordering::Release);
                                }
                            }
                            PreferencesAction::StartTest => {
                                if state.activity() == Activity::Idle
                                    && model_ready
                                    && let Some(handle) = state.begin_start()
                                {
                                    test_transcript.clear();
                                    engine_handle.send(EngineCmd::Prepare {
                                        session_id: Some(handle.session_id),
                                        canceled: Arc::clone(&handle.canceled),
                                    });
                                    if let Some(aw) = audio_worker.as_ref() {
                                        aw.start(
                                            handle.session_id,
                                            settings.microphone.clone(),
                                            settings.show_live_draft,
                                            handle.canceled,
                                        );
                                    }
                                }
                            }
                            PreferencesAction::StopTest => {
                                if state.activity() == Activity::Recording {
                                    let stopped_at = Instant::now();
                                    if let Some(handle) = state.begin_stop(stopped_at)
                                        && let Some(aw) = audio_worker.as_ref()
                                    {
                                        aw.stop(handle.session_id, stopped_at);
                                    }
                                }
                            }
                        }
                    }
                    DaemonEvent::Control(req) => match req.command {
                        ControlCommand::Identity => {
                            req.respond(identity_payload.clone());
                        }
                        ControlCommand::Status => {
                            let label = match state.activity() {
                                Activity::Idle if engine_loaded => "Model loaded",
                                Activity::Idle if unloaded_status_hint => "Model unloaded",
                                Activity::Idle => "Idle",
                                Activity::Starting => "Opening microphone",
                                Activity::Recording => "Recording",
                                Activity::Transcribing => "Transcribing",
                                Activity::Canceling => "Canceling",
                            };
                            req.respond(label);
                        }
                        ControlCommand::StatusJson => {
                            let payload = StatusJson {
                                activity: activity_wire_name(state.activity()).into(),
                                active_dictation_id: state.active_session_id(),
                                last_completed: state.last_completed().cloned(),
                                can_copy_last: last_dictation.is_available(),
                            };
                            req.respond(
                                serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Readiness => {
                            let perms = PermissionsSnapshot::current();
                            let payload = ReadinessJson {
                                activity: activity_wire_name(state.activity()).into(),
                                engine_loaded,
                                engine_pid: engine_handle.engine_pid(),
                                model_ready,
                                microphone_ready: perms.recording_allowed(),
                                accessibility_ready: perms.accessibility,
                            };
                            req.respond(
                                serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Permissions => {
                            let perms = PermissionsSnapshot::current();
                            req.respond(
                                serde_json::to_string(&perms).unwrap_or_else(|_| "{}".into()),
                            );
                        }
                        ControlCommand::Start => match state.activity() {
                            Activity::Idle => {
                                if !model_ready {
                                    req.respond("ERR:model not ready");
                                } else if let Some(handle) = state.begin_start() {
                                    status_note = None;
                                    unloaded_status_hint = false;
                                    if let Some(sp) = sound_player.as_ref() {
                                        sp.play_recording(
                                            settings.sound_pack,
                                            Cue::Start,
                                            Arc::clone(&handle.canceled),
                                        );
                                    }
                                    engine_handle.send(EngineCmd::Prepare {
                                        session_id: Some(handle.session_id),
                                        canceled: Arc::clone(&handle.canceled),
                                    });
                                    if let Some(aw) = audio_worker.as_ref() {
                                        aw.start(
                                            handle.session_id,
                                            settings.microphone.clone(),
                                            settings.show_live_draft,
                                            handle.canceled,
                                        );
                                    }
                                    req.respond("starting");
                                } else {
                                    req.respond("ERR:busy");
                                }
                            }
                            Activity::Starting => req.respond("starting"),
                            Activity::Recording => req.respond("recording"),
                            Activity::Transcribing | Activity::Canceling => req.respond("ERR:busy"),
                        },
                        ControlCommand::Stop => match state.activity() {
                            Activity::Starting => {
                                if state.queue_stop_during_start() {
                                    req.respond("stopping");
                                } else {
                                    req.respond("already-stopped");
                                }
                            }
                            Activity::Recording => {
                                let stopped_at = Instant::now();
                                if let Some(handle) = state.begin_stop(stopped_at) {
                                    if let Some(sp) = sound_player.as_ref() {
                                        sp.play_recording(
                                            settings.sound_pack,
                                            Cue::Stop,
                                            Arc::clone(&handle.canceled),
                                        );
                                    }
                                    if let Some(aw) = audio_worker.as_ref() {
                                        aw.stop(handle.session_id, stopped_at);
                                    }
                                    req.respond("stopping");
                                } else {
                                    req.respond("already-stopped");
                                }
                            }
                            Activity::Idle | Activity::Transcribing | Activity::Canceling => {
                                req.respond("already-stopped");
                            }
                        },
                        ControlCommand::Cancel => {
                            let target =
                                trigger_cancel(&mut state, audio_worker.as_ref(), &engine_handle);
                            if target == CancelTarget::None {
                                req.respond("idle");
                            } else {
                                req.respond("canceling");
                            }
                        }
                        ControlCommand::CopyLast => {
                            if state.is_busy() {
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
                            if !model_ready {
                                req.respond("ERR:model not ready");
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
                            prefs.show(Pane::Settings);
                            req.respond("ok");
                        }
                        ControlCommand::Setup => {
                            prefs.show(Pane::Setup);
                            req.respond("ok");
                        }
                        ControlCommand::UpgradeStatus { .. } => {
                            let perms = PermissionsSnapshot::current();
                            req.respond(format!(
                                "{} running (pid {}): microphone={:?}, accessibility={}, model_ready={}",
                                identity.app_name,
                                std::process::id(),
                                perms.microphone,
                                perms.accessibility,
                                model_ready
                            ));
                        }
                        ControlCommand::Quit => {
                            req.respond("quitting");
                            should_quit = true;
                        }
                        ControlCommand::SetModel(model) => {
                            if state.is_busy() || downloading {
                                req.respond("ERR:busy");
                            } else {
                                if model != settings.speech_model {
                                    settings.speech_model = model;
                                    let _ = settings.save_to_dir(&data_dir);
                                    let next_dir = resolve_model_dir_for_profile(
                                        &data_dir,
                                        model.profile_name(),
                                        None,
                                    );
                                    model_state = ModelStore::at_directory_for_profile(
                                        next_dir.clone(),
                                        model.profile_name(),
                                    )
                                    .map(|s| s.state())
                                    .unwrap_or(ProfileState::Unprovisioned {
                                        missing: 1,
                                        total: 1,
                                    });
                                    model_ready = model_state.is_usable();
                                    engine_handle.send(EngineCmd::SetSpeechProfile(
                                        model.telemetry_profile().to_owned(),
                                    ));
                                    engine_handle.send(EngineCmd::SetModelDir(next_dir));
                                }
                                req.respond(model.profile_name());
                            }
                        }
                        ControlCommand::SetClean(clean) => {
                            settings.clean_transcript = clean;
                            engine_handle.send(EngineCmd::SetCleanTranscript(clean));
                            let _ = settings.save_to_dir(&data_dir);
                            req.respond(if clean { "clean" } else { "verbatim" });
                        }
                        ControlCommand::Unknown(_) => {
                            req.respond("unknown command");
                        }
                    },
                    DaemonEvent::AudioDevicesChanged => {
                        if let Ok(refreshed) = Inputs::current() {
                            inputs = refreshed;
                            telemetry.emit(
                                state.active_session_id(),
                                "audio_devices_changed",
                                serde_json::json!({ "device_count": inputs.devices.len() }),
                            );
                        }
                    }
                    DaemonEvent::PermissionsChanged => {
                        mic_prompt.finish();
                        if hotkey_monitor.is_none() && PermissionsSnapshot::current().accessibility
                        {
                            let (mon, note) = try_register_hotkey(&proxy);
                            hotkey_monitor = mon;
                            if hotkey_monitor.is_some() {
                                status_note = note;
                            }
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
                                let profile = settings.speech_model.profile_name();
                                if let Ok(store) = ModelStore::for_profile(&data_dir, profile) {
                                    let ready_dir = store.directory().to_path_buf();
                                    model_state = store.state();
                                    model_ready = model_state.is_usable();
                                    engine_handle.send(EngineCmd::SetModelDir(ready_dir));
                                }
                                status_note = None;
                            }
                            Err(err) => {
                                download_progress = None;
                                status_note = Some(format!("Download failed: {err}"));
                            }
                        }
                    }
                    DaemonEvent::Audio(audio_ev) => match audio_ev {
                        AudioEvent::Started { session_id, .. } => {
                            if let Some(stop_queued) =
                                state.on_recording_started_with_queued_stop(
                                    session_id,
                                    Instant::now(),
                                )
                                && stop_queued
                            {
                                let stopped_at = Instant::now();
                                if let Some(handle) = state.begin_stop(stopped_at)
                                    && let Some(aw) = audio_worker.as_ref()
                                {
                                    aw.stop(handle.session_id, stopped_at);
                                }
                            }
                        }
                        AudioEvent::StartFailed { session_id, error } => {
                            if state.on_start_failed(session_id) {
                                state.record_completed(session_id, "failed");
                                status_note = Some(error);
                            }
                        }
                        AudioEvent::FinishedSilence { session_id, .. } => {
                            if state.on_session_finished(session_id) {
                                state.record_completed(session_id, "delivered");
                            }
                        }
                        AudioEvent::StreamError { session_id, error } => {
                            if state.on_session_finished(session_id) {
                                state.record_completed(session_id, "failed");
                                status_note = Some(error);
                            }
                        }
                        AudioEvent::Canceled { session_id } => {
                            if state.on_audio_canceled(session_id) {
                                state.record_completed(session_id, "canceled");
                            }
                        }
                    },
                    DaemonEvent::Engine(engine_ev) => match engine_ev {
                        EngineEvent::Loaded { .. } => {
                            engine_loaded = true;
                            unloaded_status_hint = false;
                        }
                        EngineEvent::Unloaded { .. } => {
                            engine_loaded = false;
                            unloaded_status_hint = true;
                        }
                        EngineEvent::Draft {
                            session_id, text, ..
                        } => {
                            let _ = state.on_draft(session_id, text);
                        }
                        EngineEvent::Delivered {
                            session_id,
                            outcome,
                            ..
                        } => {
                            let _ = state.on_session_finished(session_id);
                            match outcome {
                                DeliveryOutcome::Pasted | DeliveryOutcome::CopiedOnly => {
                                    state.record_completed(session_id, "delivered");
                                    status_note = None;
                                    if let Some(sp) = sound_player.as_ref() {
                                        sp.play(settings.sound_pack, Cue::Complete);
                                    }
                                    if let Some(text) = last_dictation.get() {
                                        test_transcript = text;
                                    }
                                }
                                DeliveryOutcome::CopiedAccessibilityMissing => {
                                    state.record_completed(session_id, "delivered");
                                    status_note = Some(
                                        "Copied; enable Accessibility permission to auto-paste"
                                            .into(),
                                    );
                                    if let Some(text) = last_dictation.get() {
                                        test_transcript = text;
                                    }
                                }
                                DeliveryOutcome::Empty => {
                                    state.record_completed(session_id, "delivered");
                                }
                                DeliveryOutcome::CanceledBeforeCopy
                                | DeliveryOutcome::CanceledBeforePaste => {
                                    state.record_completed(session_id, "canceled");
                                }
                            }
                        }
                        EngineEvent::SessionCanceled {
                            session_id,
                            engine_reaped,
                        } => {
                            if engine_reaped {
                                engine_loaded = false;
                            }
                            if state.on_session_finished(session_id) {
                                state.record_completed(session_id, "canceled");
                            }
                        }
                        EngineEvent::SessionFailed { session_id, error } => {
                            engine_loaded = engine_handle.active_helpers() > 0;
                            if state.on_session_finished(session_id) {
                                state.record_completed(session_id, "failed");
                                status_note = Some(error);
                            }
                        }
                        EngineEvent::PrepareFailed { error } => {
                            engine_loaded = false;
                            status_note = Some(format!("Model load failed: {error}"));
                        }
                    },
                    DaemonEvent::Quit => {
                        should_quit = true;
                    }
                }

                if should_quit {
                    // Drop control server first so no new requests arrive during teardown.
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
                    telemetry.emit(None, "daemon_stopped", serde_json::json!({}));
                    telemetry.shutdown();
                    *control_flow = ControlFlow::Exit;
                    return;
                }

                if let Some(mon) = hotkey_monitor.as_ref() {
                    mon.set_cancel_active(state.cancel_hotkey_active());
                }

                let next_menu = build_menu_snapshot(
                    identity,
                    &state,
                    engine_loaded,
                    last_dictation.is_available(),
                    &settings,
                    &inputs,
                    status_note.as_deref(),
                );
                let _ = tray.apply(&next_menu);

                if state.activity() == Activity::Recording {
                    recording_started_at.get_or_insert_with(Instant::now);
                } else {
                    recording_started_at = None;
                }

                let next_overlay = OverlaySnapshot::from_state(
                    state.activity(),
                    settings.show_live_draft,
                    state.latest_draft(),
                );
                let _ = overlay.apply(&next_overlay);

                if prefs.is_visible(Pane::Setup) {
                    let setup_snap = build_setup_snapshot(
                        PermissionsSnapshot::current(),
                        mic_prompt,
                        settings.speech_model,
                        model_ready,
                        model_state,
                        downloading,
                        download_progress,
                        engine_loaded,
                        state.activity() == Activity::Recording,
                        &test_transcript,
                        &app_path_display,
                    );
                    let _ = prefs.apply_setup(&setup_snap);
                }
                if prefs.is_visible(Pane::Settings) {
                    let settings_snap = build_settings_snapshot(
                        &settings,
                        model_ready,
                        &inputs,
                        &settings_message,
                    );
                    let _ = prefs.apply_settings(&settings_snap);
                }
            }
            _ => {}
        }

        // Active-only 30 fps overlay tick (waveform, elapsed timer, transcribing spinner).
        // When Idle, park indefinitely in ControlFlow::Wait (zero wakeups).
        if matches!(state.activity(), Activity::Recording | Activity::Transcribing) {
            let now = Instant::now();
            if next_overlay_tick.is_none_or(|deadline| now >= deadline) {
                let elapsed = recording_started_at
                    .map(|started| now.saturating_duration_since(started))
                    .unwrap_or_default();
                let rms = audio_worker.as_ref().map(|aw| aw.live_rms()).unwrap_or(0.0);
                let _ = overlay.tick(elapsed, rms);
                next_overlay_tick = Some(now + Duration::from_millis(33));
            }
            *control_flow = ControlFlow::WaitUntil(next_overlay_tick.unwrap());
        } else {
            next_overlay_tick = None;
            *control_flow = ControlFlow::Wait;
        }
    });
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

fn try_register_hotkey(
    proxy: &tao::event_loop::EventLoopProxy<DaemonEvent>,
) -> (Option<RightOptionMonitor>, Option<String>) {
    let hotkey_proxy = proxy.clone();
    match RightOptionMonitor::register(move |act| {
        let _ = hotkey_proxy.send_event(DaemonEvent::Hotkey(act));
    }) {
        Ok(mon) => (Some(mon), None),
        Err(err) => (None, Some(format!("Hotkey inactive: {err:#}"))),
    }
}

fn build_menu_snapshot(
    identity: RuntimeIdentity,
    state: &DaemonState,
    engine_loaded: bool,
    can_copy_last: bool,
    settings: &Settings,
    inputs: &Inputs,
    status_note: Option<&str>,
) -> MenuSnapshot {
    MenuSnapshot {
        app_name: identity.app_name.to_owned(),
        activity: state.activity(),
        engine_loaded,
        can_copy_last,
        paste_enabled: settings.paste,
        drafts_enabled: settings.show_live_draft,
        active_mic_name: inputs
            .resolve(settings.microphone.as_ref())
            .map(|m| m.name.clone()),
        mic_count: inputs.devices.len(),
        status_note: status_note.map(str::to_owned),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_setup_snapshot(
    perms: PermissionsSnapshot,
    mic_prompt: MicrophonePrompt,
    speech_model: SpeechModel,
    model_ready: bool,
    model_state: ProfileState,
    model_downloading: bool,
    model_progress_fraction: Option<u8>,
    engine_loaded: bool,
    test_recording: bool,
    test_transcript: &str,
    app_path_display: &str,
) -> SetupSnapshot {
    let microphone_status_text = match perms.microphone {
        MicrophoneStatus::Authorized => "Authorized".into(),
        MicrophoneStatus::NotDetermined => "Permission not requested yet".into(),
        MicrophoneStatus::Denied => "Denied — enable in System Settings".into(),
        MicrophoneStatus::Restricted => "Restricted by system policy".into(),
    };
    let accessibility_status_text = if perms.accessibility {
        "Authorized (Right Option hotkey & auto-paste enabled)".into()
    } else {
        "Enable in Privacy & Security → Accessibility".into()
    };
    let model_status_text = if model_downloading {
        match model_progress_fraction {
            Some(pct) => format!("Downloading {}… {pct}%", speech_model.label()),
            None => format!("Downloading {}…", speech_model.label()),
        }
    } else if model_ready {
        format!("Ready — {}", speech_model.status_label())
    } else {
        format!(
            "{} — {}",
            speech_model.label(),
            model_state
                .reason()
                .unwrap_or_else(|| "Model weights need preparation".into())
        )
    };
    let engine_status_text = if engine_loaded {
        format!(
            "Warm — {} resident in Seatbelt sandbox",
            speech_model.label()
        )
    } else {
        format!(
            "On demand — {} loads automatically in Seatbelt sandbox when recording",
            speech_model.label()
        )
    };
    SetupSnapshot {
        microphone_authorized: perms.recording_allowed(),
        microphone_status_text,
        microphone_can_request: perms.microphone == MicrophoneStatus::NotDetermined
            && mic_prompt == MicrophonePrompt::Available,
        accessibility_trusted: perms.accessibility,
        accessibility_status_text,
        model_ready,
        model_downloading,
        model_progress_fraction,
        speech_model_label: speech_model.label().to_owned(),
        model_status_text,
        engine_status_text,
        test_recording,
        test_transcript: test_transcript.to_owned(),
        app_path_display: app_path_display.to_owned(),
    }
}

fn build_settings_snapshot(
    settings: &Settings,
    model_ready: bool,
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
    let speech_model_status = if model_ready {
        format!("Ready · {}", settings.speech_model.status_label())
    } else {
        format!(
            "Not downloaded · Open Setup & Repair to prepare {}",
            settings.speech_model.label()
        )
    };
    SettingsSnapshot {
        speech_model: settings.speech_model,
        speech_model_status,
        inputs: inputs.clone(),
        selected_microphone: settings.microphone.clone(),
        paste_enabled: settings.paste,
        remove_trailing_period: settings.remove_trailing_period,
        show_live_draft: settings.show_live_draft,
        clean_transcript: settings.clean_transcript,
        sound_pack_index,
        sound_pack_labels,
        idle_unload_secs: settings.idle_unload_secs,
        launch_on_startup: startup::is_enabled(),
        launch_on_startup_available: startup::available(),
        keep_recent_recordings: settings.keep_recent_recordings,
        status_message: status_message.to_owned(),
    }
}

fn trigger_cancel(
    state: &mut DaemonState,
    audio_worker: Option<&AudioWorker>,
    engine_handle: &twin_daemon::engine_worker::EngineWorkerHandle,
) -> CancelTarget {
    let target = state.request_cancel();
    match target {
        CancelTarget::None => {}
        CancelTarget::Starting(sid) | CancelTarget::Recording(sid) => {
            engine_handle.wake_cancel();
            if let Some(aw) = audio_worker {
                aw.cancel(sid);
            }
        }
        CancelTarget::Transcribing(sid) => {
            engine_handle.wake_cancel();
            engine_handle.send(EngineCmd::CancelSession { session_id: sid });
        }
    }
    target
}
