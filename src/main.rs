mod assist;
mod audio;
mod backend;
mod bootstrap;
mod config;
mod control;
mod doctor;
mod download;
mod engines;
mod indicator;
mod model;
mod network;
mod output;
mod permissions;
mod preferences;
mod prerequisite;
mod presence;
mod readiness;
mod replay;
mod replay_capture;
mod settings;
mod setup;
mod shortcut;
mod sounds;
mod startup;
mod storage;
mod telemetry;
mod theme;
mod themes;
mod upgrade;
mod window_style;

use anyhow::Result;
use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use config::Config;
use preferences::{Pane, Preferences};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use tao::{
    event::Event as TaoEvent,
    event_loop::{ControlFlow, EventLoopBuilder},
    platform::macos::{ActivationPolicy, EventLoopExtMacOS},
};
use tray_icon::{
    Icon, TrayIconBuilder,
    menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem},
};

#[derive(Parser)]
#[command(name = "nemo", version, about = "Local Nemotron dictation")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    #[command(hide = true)]
    DownloadWorker {
        #[arg(long)]
        parent_pid: u32,
        #[arg(long, default_value = "nemo-speech")]
        profile: String,
    },
    /// Install from this Cargo build or a prebuilt Nemo.app.
    Install {
        /// Use this prebuilt application instead of building the runtime.
        #[arg(long, value_name = "NEMO.APP")]
        from: Option<PathBuf>,
        #[arg(long, hide = true, requires = "from")]
        repair_on_launch: bool,
        /// Allow an update that may require granting macOS permissions again.
        #[arg(long)]
        allow_permission_reset: bool,
    },
    /// Manage pinned model weights in Application Support.
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Inspect and select an inference backend, and check what it needs.
    Backend {
        #[command(subcommand)]
        command: BackendCommand,
    },
    /// Run the menu bar daemon directly, without installing an app.
    Run,
    #[cfg(feature = "preview-tools")]
    /// Try one live draft without hotkeys, paste, or a daemon. Optionally replay a WAV.
    PreviewDictation {
        #[arg(long)]
        wav: Option<PathBuf>,
        /// Render WAV drafts offscreen as PNGs for inspection.
        #[arg(long, requires = "wav")]
        frames: Option<PathBuf>,
    },
    /// Preview the recording indicator without microphone access or sound.
    PreviewIndicator {
        /// Save a PNG of each visible phase in this directory.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Report the running daemon's executable and startup fingerprint.
    Identity,
    #[command(hide = true)]
    PrepareApp {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        binary: PathBuf,
        #[arg(long)]
        destination: PathBuf,
        #[arg(long)]
        allow_permission_reset: bool,
        #[arg(long)]
        confirm_launch: bool,
    },
    /// Begin a recording. Repeating this while recording keeps the same session.
    Start,
    /// Finish a recording. Repeating this leaves the microphone stopped.
    Stop,
    /// Start recording, or stop and transcribe.
    Toggle,
    /// Copy the latest remembered dictation to the clipboard.
    CopyLast,
    /// Keep a private temporary WAV if the next microphone recording is delivered.
    SaveNextRecording,
    /// Discard the current recording or transcription.
    Cancel,
    /// Open the running daemon's settings.
    Settings,
    /// Open the running daemon's menu-bar menu.
    Menu,
    /// Report readiness after an upgrade and open Setup & Repair if attention is needed.
    UpgradeStatus {
        #[arg(long, hide = true)]
        deferred: bool,
    },
    /// Print the daemon's current state.
    Status {
        /// Print machine-readable activity, dictation IDs and recall availability.
        #[arg(long)]
        json: bool,
    },
    /// Load the model ahead of the next dictation.
    Warm,
    /// Stop the daemon and release the model.
    Quit {
        /// Refuse to interrupt recording, microphone setup, or model work.
        #[arg(long)]
        if_idle: bool,
    },
    /// Transcribe WAV files without changing the clipboard unless requested.
    ///
    /// Several files share one engine process: the first pays the model load and the
    /// rest reuse it, which is how the app itself serves consecutive dictations.
    Transcribe {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Time recording previews and Stop on a saved 48 kHz mono PCM16 WAV, at recording speed.
        #[arg(long, conflicts_with_all = ["copy", "paste"])]
        replay_recording: bool,
        /// Replay a finalized Nemo WAV at its original sample rate, preserving the final engine input.
        #[arg(long, conflicts_with_all = ["replay_recording", "copy", "paste"])]
        replay_captured_wav: bool,
        #[arg(long)]
        copy: bool,
        #[arg(long)]
        paste: bool,
        /// Print one JSON object per file instead of the bare transcript.
        #[arg(long)]
        json: bool,
    },
    /// Inspect paths, devices, and permissions.
    Doctor {
        /// Color diagnostic output. Auto respects NO_COLOR and redirected output.
        #[arg(long, value_enum, default_value = "auto")]
        color: doctor::Color,
    },
    /// Explain and speak the next blocker, then open the relevant settings.
    Assist {
        /// Print guidance without speech.
        #[arg(long)]
        silent: bool,
        /// Print guidance without speaking or opening settings.
        #[arg(long)]
        dry_run: bool,
    },
    /// Report this process's permission state without opening the microphone.
    Permissions,
    /// Print configuration, or set a shortcut. Restart the daemon after changing it.
    Config {
        #[arg(long)]
        hotkey: Option<String>,
    },
}

#[derive(Subcommand)]
enum BackendCommand {
    /// Every backend, its engine, and what still blocks it.
    List,
    /// Select a backend. Reopen Nemo to apply it to a running app.
    Use {
        /// Backend name as printed by `nemo backend list`.
        name: String,
    },
    /// Prepare a backend's requirements and verify its weights.
    Setup {
        /// Backend name as printed by `nemo backend list`.
        name: String,
    },
    /// Register the local Nemo Fast launcher and checkpoint for selection in Settings.
    RegisterNemoFast { launcher: PathBuf, model: PathBuf },
    /// Forget external Fast paths and return to the bundled helper without deleting files.
    UnregisterNemoFast,
    /// Make a prepared Rust/Metal launcher available in Settings.
    RegisterRustMetal {
        /// Absolute path to the prepared executable launcher.
        launcher: PathBuf,
        /// The launcher supports native continuation and tagged scheduled previews.
        #[arg(long)]
        continuation: bool,
    },
}

#[derive(Subcommand)]
enum ModelCommand {
    Path,
    Download,
    Verify,
    /// Import existing weights and leave compatibility links for the running app.
    Migrate {
        #[arg(long)]
        from: PathBuf,
    },
}

enum Event {
    IndicatorAction(indicator::Action),
    Action(String),
    Control(String, mpsc::Sender<String>),
    SaveNextRecording(std::os::unix::net::UnixStream, Instant),
    SettingsChanged(settings::Change),
    ThemeChanged(themes::Change),
    SetupAction(setup::Action),
    UpdateFinished(Result<Option<PathBuf>>),
    RuntimePrepared(Result<()>),
    MicrophonePromptFinished,
    QuitIfIdle(mpsc::Sender<bool>),
    RecordingStarted(u64, Result<audio::Recording>),
    RecordingFinished(u64, Result<(Vec<u8>, audio::RecordingHint)>, Instant),
    InputsChanged(Instant, Result<audio::Inputs>),
    Finished(u64, Result<Outcome>),
    Retired(u64, Result<()>),
    WorkerUnloaded,
    /// The person came back and the model is loaded again.
    WorkerLoaded,
}
enum Job {
    DuringRecording(Weak<audio::RecordingPreview>, audio::RecordingWork),
    Prepare(Arc<AtomicBool>),
    Download(u64, model::Store, Arc<AtomicBool>),
    Warm(u64, Arc<AtomicBool>),
    Transcribe(u64, Vec<u8>, Arc<AtomicBool>, Instant, audio::RecordingHint),
}

enum Outcome {
    ModelLoaded,
    ModelDownloaded,
    Transcript(String, TranscriptTiming),
    DeliveryFinished(String, Result<()>),
}

struct TranscriptTiming {
    stopped: Instant,
    worker_returned: Instant,
    worker_publishing: Instant,
}

impl TranscriptTiming {
    fn new(stopped: Instant) -> Self {
        let worker_returned = Instant::now();
        Self {
            stopped,
            worker_returned,
            worker_publishing: worker_returned,
        }
    }
}

struct StopCueTiming {
    id: u64,
    requested: Instant,
    enqueued: Instant,
    callback_exiting: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkKind {
    Warm,
    Download,
    FinalizeAudio,
    Transcribe,
    Deliver,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Completion {
    Microphone,
    Audio,
    Worker,
    Retirement,
    WorkerAndRetirement,
}

enum CancelAction {
    None,
    DiscardRecording,
    WaitMicrophone,
    /// The audio or delivery thread is finishing; the engine is not involved.
    WaitThread,
    /// The work may be running on the engine, so the engine is stopped under it.
    StopWorker(u64),
}

enum State {
    Idle,
    Canceling {
        id: u64,
        canceled: Arc<AtomicBool>,
        awaiting: Completion,
        warn_at: Option<Instant>,
    },
    Starting {
        id: u64,
        canceled: Arc<AtomicBool>,
    },
    Recording {
        audio: audio::Recording,
        started: Instant,
        canceled: Arc<AtomicBool>,
    },
    Working {
        id: u64,
        canceled: Arc<AtomicBool>,
        kind: WorkKind,
    },
}

impl State {
    fn request_cancel(&mut self) -> CancelAction {
        let (id, canceled, awaiting, action) = match self {
            Self::Idle | Self::Canceling { .. } => return CancelAction::None,
            Self::Recording { canceled, .. } => {
                canceled.store(true, Ordering::Release);
                *self = Self::Idle;
                return CancelAction::DiscardRecording;
            }
            Self::Starting { id, canceled } => (
                *id,
                canceled.clone(),
                Completion::Microphone,
                CancelAction::WaitMicrophone,
            ),
            Self::Working { id, canceled, kind } => {
                let (awaiting, action) = match kind {
                    WorkKind::FinalizeAudio => (Completion::Audio, CancelAction::WaitThread),
                    WorkKind::Deliver => (Completion::Worker, CancelAction::WaitThread),
                    WorkKind::Warm | WorkKind::Download | WorkKind::Transcribe => (
                        Completion::WorkerAndRetirement,
                        CancelAction::StopWorker(*id),
                    ),
                };
                (*id, canceled.clone(), awaiting, action)
            }
        };
        canceled.store(true, Ordering::Release);
        *self = Self::Canceling {
            id,
            canceled,
            awaiting,
            warn_at: (awaiting == Completion::WorkerAndRetirement)
                .then(|| Instant::now() + Duration::from_secs(5)),
        };
        action
    }

    fn audio_finalized(&mut self, id: u64) -> Option<Arc<AtomicBool>> {
        let Self::Working {
            id: current,
            canceled,
            kind: WorkKind::FinalizeAudio,
        } = self
        else {
            return None;
        };
        if *current != id {
            return None;
        }
        let canceled = canceled.clone();
        *self = Self::Working {
            id,
            canceled: canceled.clone(),
            kind: WorkKind::Transcribe,
        };
        Some(canceled)
    }

    fn accepts_result(&self, id: u64, result: &Result<Outcome>) -> bool {
        let Self::Working {
            id: current, kind, ..
        } = self
        else {
            return false;
        };
        *current == id
            && matches!(
                (kind, result),
                (WorkKind::Warm, Ok(Outcome::ModelLoaded))
                    | (WorkKind::Download, Ok(Outcome::ModelDownloaded))
                    | (WorkKind::Transcribe, Ok(Outcome::Transcript(..)))
                    | (WorkKind::Deliver, Ok(Outcome::DeliveryFinished(..)))
                    | (
                        WorkKind::Warm
                            | WorkKind::Download
                            | WorkKind::Transcribe
                            | WorkKind::Deliver,
                        Err(_)
                    )
            )
    }

    fn finish_cancellation(&mut self, id: u64, completion: Completion) -> bool {
        let Self::Canceling {
            id: current,
            awaiting,
            ..
        } = self
        else {
            return false;
        };
        if *current != id {
            return false;
        }
        // Hold this attempt until both the job and its stop thread have finished.
        // In particular, a late stop can never land on the next recording's helper.
        match (*awaiting, completion) {
            (Completion::WorkerAndRetirement, Completion::Worker) => {
                *awaiting = Completion::Retirement
            }
            (Completion::WorkerAndRetirement, Completion::Retirement) => {
                *awaiting = Completion::Worker
            }
            (expected, actual) if expected == actual => {
                *self = Self::Idle;
                return true;
            }
            _ => {}
        }
        false
    }

    /// Whether an operation is under way, which holds off the idle unload.
    fn busy(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    fn activity(&self) -> readiness::Activity {
        use readiness::Activity;
        match self {
            Self::Idle => Activity::Idle,
            Self::Recording { .. } => Activity::Recording,
            Self::Canceling { .. } => Activity::Canceling,
            Self::Starting { .. } => Activity::OpeningMicrophone,
            Self::Working { kind, .. } => match kind {
                WorkKind::Warm => Activity::LoadingModel,
                WorkKind::Download => Activity::DownloadingModel,
                WorkKind::FinalizeAudio | WorkKind::Transcribe | WorkKind::Deliver => {
                    Activity::Transcribing
                }
            },
        }
    }

    fn indicator_phase(&self) -> indicator::Phase {
        match self {
            Self::Recording { .. } => indicator::Phase::Recording,
            Self::Working {
                kind: WorkKind::FinalizeAudio | WorkKind::Transcribe | WorkKind::Deliver,
                ..
            } => indicator::Phase::Transcribing,
            Self::Idle | Self::Starting { .. } | Self::Working { .. } | Self::Canceling { .. } => {
                indicator::Phase::Hidden
            }
        }
    }
}

const SIGNING_IDENTITY_CHANGED_EXIT: i32 = 3;

fn main() {
    if let Err(error) = execute() {
        eprintln!("{error:#}");
        std::process::exit(
            if error.is::<nemo_build::install::SigningIdentityChanged>() {
                SIGNING_IDENTITY_CHANGED_EXIT
            } else {
                1
            },
        );
    }
}

fn execute() -> Result<()> {
    let cli = Cli::parse();
    let command = match cli.command {
        Some(Command::DownloadWorker {
            parent_pid,
            profile,
        }) => return download::worker(parent_pid, &profile),
        None if !bootstrap::bundled() => return bootstrap::launch(),
        Some(Command::Install {
            from: Some(source),
            allow_permission_reset,
            repair_on_launch,
        }) => return bootstrap::install_bundle(&source, allow_permission_reset, repair_on_launch),
        Some(Command::Install {
            from: None,
            allow_permission_reset,
            ..
        }) => {
            let app = bootstrap::install(allow_permission_reset)?;
            println!("Installed {}. Run `nemo` to open it.", app.display());
            nemo_build::install::report_install(&app, false);
            return Ok(());
        }
        Some(Command::UpgradeStatus { deferred }) => {
            network::local_only()?;
            return upgrade::report(deferred);
        }
        Some(Command::Assist { silent, dry_run }) => {
            network::local_only()?;
            return assist::run(silent, dry_run);
        }
        Some(Command::PreviewIndicator { output }) => {
            network::local_only()?;
            return indicator::preview(output.as_deref());
        }
        Some(Command::PrepareApp {
            root,
            binary,
            destination,
            allow_permission_reset,
            confirm_launch,
        }) => {
            return bootstrap::prepare(
                root,
                binary,
                destination,
                allow_permission_reset,
                confirm_launch,
            );
        }
        None if setup::take_repair_request() => return setup::confirm_accessibility_reset(),
        None => Command::Run,
        Some(command) => command,
    };
    let mut config = Config::load()?;
    telemetry::set_speech_profile(config.speech_profile());
    // Dependency provisioning is an explicit CLI operation. The installed daemon
    // and its inference children remain offline.
    if let Command::Backend {
        command: BackendCommand::Setup { name },
    } = &command
        && matches!(name.as_str(), "nemo-fast" | "mlx-audio")
    {
        let mut setup_config = config.clone();
        setup_config.select_backend(config::Backend::MlxAudio);
        if name == "nemo-fast" {
            setup_config.nemo_fast = true;
            setup_config.nemo_fast_runtime = None;
            setup_config.nemo_fast_model = None;
        }
        prerequisite::prepare_mlx(&setup_config)?;
    }
    let download_profile = match &command {
        Command::Model {
            command: ModelCommand::Download,
        } => {
            anyhow::ensure!(
                config.managed_model_at(&config::data_dir()).is_some(),
                "Restore the configured model files or select a managed profile before downloading"
            );
            Some(config.weight_profile())
        }
        Command::Backend {
            command: BackendCommand::Setup { name },
        } => {
            let profile = model::Store::profile_names()
                .find(|p| *p == name)
                .with_context(|| format!("Unknown backend '{name}'"))?;
            (!model::Store::profile_at(&config::data_dir(), profile)?
                .state()
                .is_usable())
            .then_some(profile)
        }
        _ => None,
    };
    let mut downloader = download_profile
        .map(download::Downloader::spawn)
        .transpose()?;
    if !matches!(command, Command::Run) {
        network::local_only()?;
    }
    match command {
        Command::DownloadWorker { .. }
        | Command::Install { .. }
        | Command::UpgradeStatus { .. }
        | Command::Assist { .. }
        | Command::PreviewIndicator { .. }
        | Command::PrepareApp { .. } => {
            unreachable!()
        }
        Command::Run => run(config),
        #[cfg(feature = "preview-tools")]
        Command::PreviewDictation { wav, frames } => indicator::demo(config, wav, frames),
        Command::CopyLast => checked_control("copy-last", &["copied"]),
        Command::SaveNextRecording => {
            let response = control::send("save-next-recording")?;
            anyhow::ensure!(
                std::path::Path::new(&response).is_absolute(),
                "save-next-recording: {response}"
            );
            println!("{response}");
            Ok(())
        }
        Command::Start => checked_control("start", &["starting", "recording"]),
        Command::Stop => checked_control("stop", &["stopping", "already-stopped"]),
        Command::Toggle => remote("toggle"),
        Command::Cancel => remote("cancel"),
        Command::Status { json: false } => remote("status"),
        Command::Status { json: true } => {
            let response = control::send("status-json")?;
            let snapshot: serde_json::Value = serde_json::from_str(&response)
                .context("Expected structured status from the running Nemo app")?;
            println!("{snapshot}");
            Ok(())
        }
        Command::Identity => remote("identity"),
        Command::Settings => remote("settings"),
        Command::Menu => {
            let response = control::send("menu")?;
            anyhow::ensure!(
                response == "accepted",
                "Nemo could not open its menu ({response}). Start the updated Nemo app and try again"
            );
            println!("{response}");
            Ok(())
        }
        Command::Warm => remote("warm"),
        Command::Quit { if_idle: false } => remote("quit"),
        Command::Quit { if_idle: true } => {
            let response = control::send("quit-idle")?;
            anyhow::ensure!(
                response == "accepted",
                "Safe quit refused ({response}). Finish or cancel the current operation; quit older Nemo versions manually before upgrading"
            );
            println!("accepted");
            Ok(())
        }
        Command::Permissions => {
            println!(
                "{}",
                serde_json::to_string(&permissions::Snapshot::current())?
            );
            Ok(())
        }
        Command::Config { hotkey } => {
            if let Some(hotkey) = hotkey {
                config = Config::update(|config| {
                    config.hotkey = hotkey.parse()?;
                    Ok(())
                })?;
            }
            print!("{}", toml::to_string_pretty(&config)?);
            Ok(())
        }
        Command::Backend { command } => {
            let data = config::data_dir();
            match command {
                BackendCommand::List => {
                    let selected = config.speech_profile();
                    let mark = |p| if selected == p { "* " } else { "  " };
                    let mut fast = config.clone();
                    fast.backend = config::Backend::MlxAudio;
                    fast.nemo_fast = true;
                    println!(
                        "{}nemo-fast: preferred, {}, {}",
                        mark(config::SpeechProfile::NemoFast),
                        if fast.uses_bundled_fast() {
                            "bundled"
                        } else {
                            "registered"
                        },
                        if fast.check_assets().is_ok() {
                            "assets present"
                        } else {
                            "setup needed"
                        }
                    );
                    println!(
                        "{}rust-metal: deprecated, {}",
                        mark(config::SpeechProfile::RustMetal),
                        if config.rust_metal_available() {
                            "registered"
                        } else {
                            "launcher unavailable"
                        }
                    );
                    for backend in config::Backend::all() {
                        let weights = model::Store::profile_at(&data, backend.profile())
                            .map(|store| store.state())
                            .unwrap_or(model::ProfileState::Unprovisioned {
                                missing: 0,
                                total: 0,
                            });
                        let mut probe = config.clone();
                        probe.select_backend(backend);
                        let engine = probe.runtime_available();
                        let tools = match backend {
                            config::Backend::MlxAudio => {
                                Some(crate::prerequisite::Observed::current().state())
                            }
                            config::Backend::NemoSpeech => None,
                        };
                        println!(
                            "{}{}: deprecated, weights {}, engine {}{}",
                            mark(probe.speech_profile()),
                            backend.profile(),
                            if weights.is_usable() {
                                "ready"
                            } else {
                                "not provisioned"
                            },
                            if engine { "present" } else { "missing" },
                            tools
                                .map(|state| format!(
                                    ", tools {}",
                                    state.reason().unwrap_or_else(|| "ready".into())
                                ))
                                .unwrap_or_default()
                        );
                    }
                    Ok(())
                }
                BackendCommand::UnregisterNemoFast => {
                    Config::update(|saved| {
                        saved.nemo_fast_runtime = None;
                        saved.nemo_fast_model = None;
                        Ok(())
                    })?;
                    println!(
                        "Nemo Fast now uses bundled paths. Run nemo backend setup nemo-fast and reopen Nemo."
                    );
                    Ok(())
                }
                BackendCommand::RegisterNemoFast { launcher, model } => {
                    Config::update(|saved| {
                        saved.nemo_fast_runtime = Some(launcher);
                        saved.nemo_fast_model = Some(model);
                        saved.check_registered_fast()
                    })?;
                    println!(
                        "Nemo Fast registered. Select it in Settings or run nemo backend use nemo-fast."
                    );
                    Ok(())
                }
                BackendCommand::Use { name } if name == "nemo-fast" || name == "rust-metal" => {
                    let profile = if name == "nemo-fast" {
                        config::SpeechProfile::NemoFast
                    } else {
                        config::SpeechProfile::RustMetal
                    };
                    Config::update(|saved| saved.select_speech_profile(profile))?;
                    println!("Selected {}. Reopen Nemo to apply.", profile.label());
                    Ok(())
                }
                BackendCommand::Use { name } => {
                    let backend = config::Backend::from_profile(&name).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Unknown backend '{name}'. Run nemo backend list for available engines."
                        )
                    })?;
                    Config::update(|config| {
                        config.select_backend(backend);
                        Ok(())
                    })?;
                    println!("Selected backend: {}", backend.label());
                    Ok(())
                }
                BackendCommand::RegisterRustMetal {
                    launcher,
                    continuation,
                } => {
                    Config::update(|saved| {
                        saved.rust_metal_runtime = Some(launcher);
                        saved.rust_metal_continuation = continuation;
                        anyhow::ensure!(
                            saved.rust_metal_available(),
                            "The Rust/Metal launcher must be an absolute path to an executable file"
                        );
                        Ok(())
                    })?;
                    println!(
                        "Rust/Metal launcher registered. Choose Rust/Metal (Deprecated) in Settings."
                    );
                    Ok(())
                }
                BackendCommand::Setup { name } => {
                    let store = model::Store::profile_at(&data, &name)?;
                    let canceled = Arc::new(AtomicBool::new(false));
                    let mut state = store.state();
                    if !state.is_usable() {
                        let downloader = downloader.as_mut().ok_or_else(|| {
                            anyhow::anyhow!(
                                "{}",
                                state.reason().unwrap_or_else(|| "weights unusable".into())
                            )
                        })?;
                        downloader.download(&canceled)?;
                    }
                    state = store.verify_state(&canceled)?;
                    if !state.is_usable() {
                        bail!(
                            "{}",
                            state.reason().unwrap_or_else(|| "weights unusable".into())
                        );
                    }
                    println!(
                        "Weights [{}]: {}",
                        name,
                        match state {
                            model::ProfileState::Verified => "verified",
                            _ => "present, hashes not checked",
                        }
                    );
                    Ok(())
                }
            }
        }
        Command::Model { command } => {
            if matches!(command, ModelCommand::Path) {
                println!("{}", config.model_path().display());
                return Ok(());
            }
            let canceled = Arc::new(AtomicBool::new(false));
            let stopping = canceled.clone();
            ctrlc::set_handler(move || stopping.store(true, Ordering::Release))?;
            match command {
                ModelCommand::Download => downloader.as_mut().unwrap().download(&canceled)?,
                ModelCommand::Verify => {
                    if let Some(store) = config.managed_model_at(&config::data_dir()) {
                        store.verify(&canceled)?;
                    } else {
                        config.check_model_assets()?;
                        println!(
                            "Configured model files are present: {}",
                            config.model_path().display()
                        );
                        return Ok(());
                    }
                }
                ModelCommand::Migrate { from } => {
                    let store = model::Store::managed();
                    store.migrate(&from, &canceled)?;
                    Config::update(|config| {
                        config.model = store.decoder();
                        Ok(())
                    })?;
                    println!("Model verified: {}", store.decoder().display());
                    return Ok(());
                }
                ModelCommand::Path => unreachable!(),
            }
            println!("Model verified: {}", config.model_path().display());
            Ok(())
        }
        Command::Transcribe {
            files,
            replay_recording,
            replay_captured_wav,
            copy,
            paste,
            json,
        } => {
            anyhow::ensure!(
                files.len() == 1 || !(copy || paste),
                "--copy and --paste deliver one transcript; pass a single file"
            );
            let process = backend::Process::for_transcription();
            let stopping = process.clone();
            let canceled = Arc::new(AtomicBool::new(false));
            let interrupt = canceled.clone();
            ctrlc::set_handler(move || {
                interrupt.store(true, Ordering::Release);
                telemetry::emit("cancel_received", serde_json::json!({"source":"interrupt"}));
                stopping.shutdown();
            })?;
            let remove_trailing_period = config.remove_trailing_period;
            let mut engines =
                engines::Engines::new(config.clone(), process, engines::Status::default())?;
            let replay_input = if replay_captured_wav {
                Some(replay::Input::CapturedWav)
            } else if replay_recording {
                Some(replay::Input::Recording)
            } else {
                None
            };
            for file in files {
                anyhow::ensure!(
                    fs::metadata(&file)?.len() <= 64 * 1024 * 1024,
                    "WAV input exceeds 64 MiB"
                );
                if let Some(input) = replay_input {
                    let replay =
                        replay::transcribe(&file, input, &mut engines, &config, &canceled)?;
                    if json {
                        let mut row = serde_json::to_value(&replay)?;
                        row["file"] = serde_json::json!(file);
                        println!("{row}");
                    } else {
                        println!("{}", replay.formatted);
                    }
                    continue;
                }
                let wav = fs::read(&file)?;
                let wav = if config.nemo_fast {
                    audio::fast_file_wav(wav)?
                } else {
                    wav
                };
                let text = engines.transcribe(wav, &canceled, &Default::default())?;
                let text = output::format_transcript(&text, remove_trailing_period);
                if copy || paste {
                    output::deliver(text, paste, &AtomicBool::new(false))?;
                }
                if json {
                    println!("{}", serde_json::json!({"file": file, "text": text}));
                } else {
                    println!("{text}");
                }
            }
            Ok(())
        }
        Command::Doctor { color } => {
            doctor::run(&config, color);
            Ok(())
        }
    }
}

fn checked_control(command: &str, successes: &[&str]) -> Result<()> {
    let response = control::send(command)?;
    anyhow::ensure!(
        successes.contains(&response.as_str()),
        "{command}: {response}"
    );
    println!("{response}");
    Ok(())
}

fn remote(command: &str) -> Result<()> {
    println!("{}", control::send(command)?);
    Ok(())
}

fn icon(color: [u8; 3]) -> Icon {
    let mut rgba = vec![0; 22 * 22 * 4];
    for y in 0_i32..22 {
        for x in 0_i32..22 {
            if (x - 11).pow(2) + (y - 11).pow(2) < 64 {
                let i = ((y * 22 + x) * 4) as usize;
                rgba[i..i + 3].copy_from_slice(&color);
                rgba[i + 3] = 255;
            }
        }
    }
    Icon::from_rgba(rgba, 22, 22).expect("valid icon")
}

fn startup_action(config: &Config) -> Option<&'static str> {
    if config.preload_model && config.check_assets().is_ok() {
        Some(
            if config.backend == config::Backend::MlxAudio || config.idle_seconds() == 0 {
                "prepare"
            } else {
                "warm"
            },
        )
    } else {
        None
    }
}

fn start_recording(
    proxy: tao::event_loop::EventLoopProxy<Event>,
    id: u64,
    limit: Duration,
    microphone: Option<audio::Microphone>,
    on_recording_work: Option<audio::RecordingCallback>,
) {
    let requested = Instant::now();
    thread::spawn(move || {
        let result = audio::Recording::start(limit, microphone.as_ref(), on_recording_work);
        telemetry::emit_result(
            "capture_start",
            &result,
            serde_json::json!({
                "microphone_start_ms": requested.elapsed().as_secs_f64() * 1000.0,
                "recording_started": result.is_ok(),
            }),
        );
        let _ = proxy.send_event(Event::RecordingStarted(id, result));
    });
}

/// The one thread that owns the engine: it runs jobs in order and unloads the model
/// after `idle_timeout` without one. `report` returns false once the event loop is gone.
/// `since_input` says how long ago the person last touched the machine, or `None` when
/// the idle timeout should count from the last dictation alone. With it, the model stays
/// loaded while they are there, unloads once they have been away for the timeout, and is
/// loaded again when they return. `stopped` is the flag a stop of the engine sets.
#[allow(clippy::too_many_arguments)]
fn worker(
    receiver: mpsc::Receiver<Job>,
    mut backend: engines::Engines,
    mut downloader: Option<download::Downloader>,
    idle_timeout: Duration,
    busy: Arc<AtomicBool>,
    since_input: impl Fn() -> Option<Duration>,
    stopped: Arc<AtomicBool>,
    report: impl Fn(Event) -> bool,
) {
    // Unloaded because the person left. Their return loads the model again.
    let mut left = false;
    let mut wait = idle_timeout;
    loop {
        let loaded = backend.loaded();
        left &= !loaded;
        let received = if !idle_timeout.is_zero() && loaded {
            receiver.recv_timeout(wait)
        } else if left {
            receiver.recv_timeout(presence::RETURN_POLL)
        } else {
            receiver
                .recv()
                .map_err(|_| mpsc::RecvTimeoutError::Disconnected)
        };
        match received {
            Ok(job) => {
                wait = idle_timeout;
                let (id, mut result) = match job {
                    Job::DuringRecording(session, work) => {
                        if let Some(recording) = session.upgrade() {
                            backend.recording_work(&recording, work);
                        }
                        continue;
                    }
                    Job::Prepare(canceled) => {
                        if let Err(error) = backend.ready(&canceled) {
                            eprintln!("Model preparation failed: {error:#}");
                            if backend::at_fault(&error) {
                                backend.unload();
                            }
                        }
                        continue;
                    }
                    Job::Warm(id, canceled) => {
                        (id, backend.ready(&canceled).map(|_| Outcome::ModelLoaded))
                    }
                    Job::Download(id, store, canceled) => {
                        backend.unload();
                        let result = match &mut downloader {
                            Some(downloader) => downloader.download(&canceled),
                            None => store
                                .verify_state(&canceled)
                                .and_then(|state| match state.is_usable() {
                                    true => Ok(()),
                                    false => anyhow::bail!(
                                        "{}",
                                        state.reason().unwrap_or_else(|| "weights unusable".into())
                                    ),
                                })
                                .map_err(|error| {
                                    error.context("Reopen Nemo before retrying a download")
                                }),
                        };
                        if downloader
                            .as_ref()
                            .is_some_and(download::Downloader::retired)
                        {
                            downloader.take();
                        }
                        (id, result.map(|_| Outcome::ModelDownloaded))
                    }
                    Job::Transcribe(id, wav, canceled, stopped, hint) => {
                        telemetry::emit(
                            "inference_started",
                            serde_json::json!({
                                "stop_to_inference_ms": stopped.elapsed().as_secs_f64() * 1000.0,
                            }),
                        );
                        (
                            id,
                            backend.transcribe(wav, &canceled, &hint).map(|text| {
                                Outcome::Transcript(text, TranscriptTiming::new(stopped))
                            }),
                        )
                    }
                };
                if result.as_ref().is_err_and(backend::at_fault) {
                    backend.unload();
                }
                telemetry::emit(
                    "worker_completed",
                    serde_json::json!({"job":id, "success":result.is_ok()}),
                );
                if let Ok(Outcome::Transcript(_, timing)) = &mut result {
                    timing.worker_publishing = Instant::now();
                }
                if !report(Event::Finished(id, result)) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) if left => {
                // A return preload resets the shared stop flag. Never let it race
                // an outstanding cancellation or replace the helper under its stop.
                if !busy.load(Ordering::Acquire) && presence::returned(since_input()) {
                    left = false;
                    // A stop of the engine during this load must read as a cancel.
                    stopped.store(false, Ordering::Release);
                    match backend.ready(&stopped) {
                        Ok(_) => {
                            report(Event::WorkerLoaded);
                        }
                        Err(error) => {
                            eprintln!("Model preparation failed: {error:#}");
                            if backend::at_fault(&error) {
                                backend.unload();
                            }
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                match presence::idle_step(idle_timeout, since_input()) {
                    presence::Idle::Stay(longer) => wait = longer,
                    presence::Idle::Unload { away } => {
                        wait = idle_timeout;
                        if !busy.load(Ordering::Acquire) && backend.unload() {
                            left = away;
                            telemetry::emit(
                                "model_unload",
                                serde_json::json!({"reason": if away { "away" } else { "idle" }}),
                            );
                            report(Event::WorkerUnloaded);
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Stop the engine under canceled work. A load nobody is waiting for may be the job the
/// stop lands on, so it is canceled too: the worker then sees a cancel, not a broken engine.
fn stop_worker(
    process: &backend::Process,
    preload_canceled: &AtomicBool,
    report: impl FnOnce(Result<()>) + Send + 'static,
) -> std::io::Result<()> {
    preload_canceled.store(true, Ordering::Release);
    let process = process.clone();
    // Even acquiring the process lock can wait behind a spawn or another retirement.
    thread::Builder::new()
        .name("nemo-retire".into())
        .spawn(move || {
            report(process.stop_confirmed());
        })?;
    Ok(())
}

/// The load a recording starts. It belongs to the engine, not to the dictation: discarding
/// the recording leaves it running, so the next dictation finds the model loaded. Stopping
/// the engine cancels it, and a stop from an earlier dictation does not.
fn prepare(stopped: &Arc<AtomicBool>) -> Job {
    stopped.store(false, Ordering::Release);
    Job::Prepare(stopped.clone())
}

/// Report an operation's failure. A failed dictation also ends here; a failed model load
/// or download has no dictation to end.
fn fail(set_status: &impl Fn(&str), message: String) {
    set_status(&message);
    output::sound("Basso");
    telemetry::finish_dictation(telemetry::Ending::Failed(message));
}

/// What a finished cancellation reports. A cancel can arrive after the paste happened.
fn canceled_status(result: &Result<Outcome>) -> &'static str {
    match result {
        Ok(Outcome::DeliveryFinished(_, Ok(()))) => "Transcript delivered",
        Ok(Outcome::DeliveryFinished(_, Err(error))) if error.is::<output::PasteCanceled>() => {
            "Text copied. Paste canceled."
        }
        _ => "Canceled",
    }
}

/// Return true when the menu item should become available for the first time.
fn remember_dictation(last: &mut Option<String>, text: String) -> bool {
    if text.is_empty() {
        return false;
    }
    last.replace(text).is_none()
}

/// What `audio_finalized` records. `preview_seconds` is always written: null says no
/// preview hinted the recording, and only a build older than the field leaves it out.
fn finalized_fields(
    recording: &Result<audio::FinishedRecording>,
    finalization_ms: f64,
) -> serde_json::Value {
    let audio = recording.as_ref().ok();
    serde_json::json!({
        "finalization_ms": finalization_ms,
        "preview_seconds": audio.and_then(|audio| audio.preview_seconds),
        "trailing_quiet_ms": audio.map(|audio| audio.trailing_quiet_ms),
    })
}

fn run(mut config: Config) -> Result<()> {
    let server = control::Server::bind()?;
    if !config::path().exists() {
        config = Config::update(|_| Ok(()))?;
    }
    let selected_store = model::Store::profile_at(&config::data_dir(), config.weight_profile())?;
    let can_download = config.managed_model_at(&config::data_dir()).is_some();
    let downloader = (can_download && !selected_store.state().is_usable())
        .then(|| download::Downloader::spawn(config.weight_profile()))
        .transpose();
    network::local_only()?;
    fs::create_dir_all(config::data_dir())?;
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(config::data_dir().join("daemon.log"))?;
    use std::os::unix::fs::PermissionsExt;
    log.set_permissions(fs::Permissions::from_mode(0o600))?;
    use std::os::fd::AsRawFd;
    unsafe {
        libc::dup2(log.as_raw_fd(), libc::STDERR_FILENO);
    }
    let downloader = downloader.unwrap_or_else(|error| {
        eprintln!("Cannot start model download helper: {error:#}");
        None
    });
    let mut event_loop = EventLoopBuilder::<Event>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    event_loop.set_activate_ignoring_other_apps(false);
    let proxy = event_loop.create_proxy();
    ctrlc::set_handler(move || {
        let _ = proxy.send_event(Event::Action("quit".into()));
    })?;
    let shortcut_proxy = event_loop.create_proxy();
    let mut hotkeys = None;
    eprintln!("Shortcut: {}", config.hotkey);

    let menu = Menu::new();
    let status_item = MenuItem::new("Idle", false, None);
    let readiness_item = MenuItem::new("Checking readiness…", false, None);
    let toggle_item = MenuItem::new(format!("Record ({})", config.hotkey), true, None);
    let cancel_item = MenuItem::new("Cancel", false, None);
    let copy_last_item = MenuItem::new("Copy Last Dictation", false, None);
    let warm_item = MenuItem::new("Load model", true, None);
    let download_item = MenuItem::new("Prepare selected model…", can_download, None);
    let settings_item = MenuItem::new("Settings…", true, None);
    let config_item = MenuItem::new("Open configuration", true, None);
    let permissions_item = MenuItem::new("Accessibility settings", true, None);
    let input_item = MenuItem::new("Checking microphones…", false, None);
    let microphone_item = MenuItem::new("Microphone settings", true, None);
    let quit_item = MenuItem::new("Quit", true, None);
    menu.append_items(&[
        &readiness_item,
        &status_item,
        &input_item,
        &toggle_item,
        &cancel_item,
        &copy_last_item,
        &warm_item,
        &download_item,
        &settings_item,
        &config_item,
        &permissions_item,
        &microphone_item,
        &PredefinedMenuItem::separator(),
        &quit_item,
    ])?;
    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_icon(icon([160, 160, 160]))
        .with_tooltip("Nemo — Checking readiness")
        .build()?;
    let menu_tray = tray.clone();
    let readiness_id = readiness_item.id().clone();
    let toggle_id = toggle_item.id().clone();
    let cancel_id = cancel_item.id().clone();
    let copy_last_id = copy_last_item.id().clone();
    let warm_id = warm_item.id().clone();
    let download_id = download_item.id().clone();
    let settings_id = settings_item.id().clone();
    let config_id = config_item.id().clone();
    let permissions_id = permissions_item.id().clone();
    let microphone_id = microphone_item.id().clone();
    let quit_id = quit_item.id().clone();
    let readiness = Arc::new(Mutex::new(readiness::Readiness::checking(&config.hotkey)));
    let menu_readiness = readiness.clone();
    let setup_readiness = readiness.clone();
    let proxy = event_loop.create_proxy();
    MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
        let action = if event.id == readiness_id {
            let snapshot = menu_readiness.lock().unwrap();
            let Some(action) = snapshot
                .blockers
                .first()
                .and_then(readiness::Blocker::action)
            else {
                return;
            };
            if matches!(action, "download" | "microphone" | "permissions") {
                "setup"
            } else {
                action
            }
        } else if event.id == toggle_id {
            "toggle"
        } else if event.id == cancel_id {
            telemetry::emit("cancel_received", serde_json::json!({"source":"menu"}));
            "cancel"
        } else if event.id == copy_last_id {
            "copy-last"
        } else if event.id == warm_id {
            "warm"
        } else if event.id == download_id {
            "setup"
        } else if event.id == settings_id {
            "preferences"
        } else if event.id == config_id {
            "config"
        } else if event.id == permissions_id {
            "permissions"
        } else if event.id == microphone_id {
            "microphone"
        } else if event.id == quit_id {
            "quit"
        } else {
            return;
        };
        let _ = proxy.send_event(Event::Action(action.into()));
    }));

    let status = Arc::new(Mutex::new(String::from("Idle")));
    // Set only when the selected engine failed and the included one took over.
    let engine_status = engines::Status::default();
    let executable_sha256 = nemo_build::sha256(&std::env::current_exe()?)?;
    telemetry::set_build(&executable_sha256);
    telemetry::emit(
        "daemon_started",
        serde_json::json!({
            "backend": config.backend.label(),
            "idle_unload_seconds": config.idle_seconds(),
            "stay_loaded_while_present": config.stays_loaded_while_present(),
            "preload_model": config.preload_model,
            "paste": config.paste,
            "max_recording_seconds": config.recording_limit().as_secs_f64(),
        }),
    );
    let identity = serde_json::json!({
        "pid": std::process::id(),
        "executable": std::env::current_exe().ok(),
        "sha256": executable_sha256,
    });
    let socket_identity = identity.to_string();
    let socket_status = status.clone();
    let socket_readiness = readiness.clone();
    let socket_engine = engine_status.clone();
    let proxy = event_loop.create_proxy();
    let listener = server.listener.try_clone()?;
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
            let mut command = String::new();
            if BufReader::new(&stream).read_line(&mut command).is_err() {
                continue;
            }
            let command = command.trim();
            let response = if command == "status" {
                let snapshot = socket_readiness.lock().unwrap();
                let reported =
                    format!("{} · {}", snapshot.summary(), socket_status.lock().unwrap());
                match *socket_engine.lock().unwrap() {
                    Some(engine) => format!("{reported} · {engine}"),
                    None => reported,
                }
            } else if command == "readiness" {
                serde_json::to_string(&*socket_readiness.lock().unwrap()).unwrap()
            } else if command == "permissions" {
                serde_json::to_string(&permissions::Snapshot::current()).unwrap()
            } else if command == "identity" {
                socket_identity.clone()
            } else if command == "save-next-recording" {
                let deadline = Instant::now() + Duration::from_secs(2);
                if stream.set_nonblocking(true).is_ok() {
                    let _ = proxy.send_event(Event::SaveNextRecording(stream, deadline));
                }
                continue;
            } else if matches!(
                command,
                "copy-last" | "status-json" | "upgrade-status" | "start" | "stop"
            ) {
                let (reply, receiver) = mpsc::channel();
                if proxy
                    .send_event(Event::Control(command.into(), reply))
                    .is_err()
                {
                    "stopping".into()
                } else {
                    receiver
                        .recv_timeout(Duration::from_secs(2))
                        .unwrap_or_else(|_| "unresponsive".into())
                }
            } else if command == "quit-idle" {
                let (reply, receiver) = mpsc::channel();
                if proxy.send_event(Event::QuitIfIdle(reply)).is_err() {
                    "stopping".into()
                } else {
                    match receiver.recv_timeout(Duration::from_secs(2)) {
                        Ok(true) => "accepted".into(),
                        Ok(false) => "busy".into(),
                        Err(_) => "unresponsive".into(),
                    }
                }
            } else if [
                "toggle", "cancel", "warm", "settings", "menu", "setup", "quit",
            ]
            .contains(&command)
            {
                if command == "cancel" {
                    telemetry::emit("cancel_received", serde_json::json!({"source":"control"}));
                }
                if proxy.send_event(Event::Action(command.into())).is_ok() {
                    "accepted".into()
                } else {
                    "stopping".into()
                }
            } else {
                "unknown command".into()
            };
            let _ = writeln!(stream, "{response}");
        }
    });

    let process = backend::Process::default();
    let backend = engines::Engines::new(config.clone(), process.clone(), engine_status.clone())?;
    let (jobs, receiver) = mpsc::channel();
    let proxy = event_loop.create_proxy();
    let idle_timeout = Duration::from_secs(config.idle_seconds());
    let on_recording_work = config.recording_previews().then(|| {
        let jobs = jobs.clone();
        audio::RecordingCallback {
            stream: config.nemo_fast,
            submit: Arc::new(move |session, work| {
                let _ = jobs.send(Job::DuringRecording(session, work));
            }),
        }
    });
    // Set while the event loop is anything but idle, so the idle timer cannot unload the
    // model in the middle of a dictation that outlasts it.
    let busy = Arc::new(AtomicBool::new(false));
    let worker_busy = busy.clone();
    // Set when the engine is stopped under a load nobody is waiting for: the launch preload
    // and the load that greets a person's return.
    let preload_canceled = Arc::new(AtomicBool::new(false));
    let worker_stopped = preload_canceled.clone();
    let watch_presence = config.stays_loaded_while_present();
    thread::spawn(move || {
        worker(
            receiver,
            backend,
            downloader,
            idle_timeout,
            worker_busy,
            move || watch_presence.then(presence::since_input).flatten(),
            worker_stopped,
            |event| proxy.send_event(event).is_ok(),
        )
    });

    let proxy = event_loop.create_proxy();
    let preferences = Preferences::new(&event_loop, move |pane| {
        let action = match pane {
            Pane::Settings => "settings",
            Pane::Setup => "setup",
            Pane::Themes => "themes",
        };
        let _ = proxy.send_event(Event::Action(action.into()));
    })?;
    let proxy = event_loop.create_proxy();
    let settings = settings::Settings::new(
        &preferences.content(Pane::Settings),
        &config,
        move |change| {
            let _ = proxy.send_event(Event::SettingsChanged(change));
        },
    );
    let proxy = event_loop.create_proxy();
    let mut themes = themes::Themes::new(
        &preferences.content(Pane::Themes),
        config.theme,
        move |change| {
            let _ = proxy.send_event(Event::ThemeChanged(change));
        },
    );
    let proxy = event_loop.create_proxy();
    let setup = setup::Setup::new(preferences.content(Pane::Setup), move |action| {
        if matches!(action, setup::Action::CancelDownload) {
            telemetry::emit("cancel_received", serde_json::json!({"source":"setup"}));
        }
        let _ = proxy.send_event(Event::SetupAction(action));
    });
    let show_setup = config::data_dir().join("setup-seen");
    let update_error = config::data_dir().join("update-error.txt");
    let repair_after_update = config::data_dir().join("setup-after-update");
    if bootstrap::bundled() && (!show_setup.exists() || repair_after_update.exists()) {
        let _ = fs::remove_file(&repair_after_update);
        let grants = permissions::Snapshot::current();
        if config.check_assets().is_err()
            || grants.microphone != permissions::Microphone::Authorized
            || ((config.paste || !grants.shortcut_allowed(&config.hotkey)) && !grants.accessibility)
        {
            preferences.show(Pane::Setup);
        }
        let _ = storage::atomic_write(&show_setup, b"1");
    }
    let sounds = sounds::Player::new()?;
    let indicator_proxy = event_loop.create_proxy();
    let mut indicator = indicator::Indicator::new(move |action| {
        if action == indicator::Action::Cancel {
            telemetry::emit("cancel_received", serde_json::json!({"source":"indicator"}));
        }
        let _ = indicator_proxy.send_event(Event::IndicatorAction(action));
    });
    let mut state = State::Idle;
    let mut replay_capture = replay_capture::Capture::default();
    replay_capture.set_automatic(config.keep_recent_recordings);
    let mut last_dictation = None;
    let mut copy_after_delivery = false;
    let mut stop_cue = None;
    let remember = move |last: &mut Option<String>, text: String| {
        if remember_dictation(last, text) {
            copy_last_item.set_enabled(true);
        }
    };
    let copy_dictation = |last: &Option<String>| {
        let Some(text) = last else { return "empty" };
        match output::copy_text(&objc2_foundation::NSString::from_str(text)) {
            Ok(()) => "copied",
            Err(error) => {
                eprintln!("Cannot copy the last dictation: {error:#}");
                output::sound("Basso");
                "clipboard-error"
            }
        }
    };
    let recording_proxy = event_loop.create_proxy();
    let mut next_id = 0;
    let mut stop_on_open = None;
    let mut last_toggle = Instant::now() - Duration::from_secs(1);
    let shortcut = config.hotkey.clone();
    let render_controls = move |state: &State,
                                settings: &settings::Settings,
                                inputs: &audio::Inputs,
                                config: &Config| {
        let active = match state {
            State::Recording { audio, .. } => Some(&audio.microphone),
            _ => None,
        };
        settings.set_inputs(
            inputs,
            config.microphone.as_ref(),
            active,
            !matches!(state, State::Idle),
        );
        let input = active.or_else(|| inputs.resolve(config.microphone.as_ref()));
        input_item.set_text(match input {
            Some(device) => format!("Input: {}", device.name),
            None => "No microphone available".into(),
        });

        busy.store(state.busy(), Ordering::Release);
        let recording = matches!(state, State::Recording { .. });
        toggle_item.set_text(if recording {
            "Stop recording".into()
        } else {
            format!("Record ({shortcut})")
        });
        toggle_item.set_enabled(!matches!(
            state,
            State::Working { .. } | State::Starting { .. } | State::Canceling { .. }
        ));
        cancel_item.set_enabled(!matches!(state, State::Idle));
        warm_item.set_enabled(matches!(state, State::Idle));
    };
    let hide_live_draft = config.hide_live_draft;
    let indicator_process = process.clone();
    let indicator_engine = engine_status.clone();
    let mut previous_label = None;
    let mut animate_indicator = move |state: &State, theme: theme::Theme| {
        indicator.set_theme(theme);
        let phase = state.indicator_phase();
        indicator.set_phase(phase);
        let label = (phase == indicator::Phase::Transcribing).then(|| {
            if let Some(recovery) = *indicator_engine.lock().unwrap() {
                recovery.label()
            } else if indicator_process.loading() {
                "Loading model"
            } else {
                "Transcribing"
            }
        });
        if label != previous_label {
            if let Some(label) = label {
                indicator.set_progress_label(label);
            }
            previous_label = label;
        }
        if let State::Recording { audio, started, .. } = state {
            let (text, busy) = audio
                .preview
                .as_ref()
                .map(|p| p.draft())
                .unwrap_or_default();
            indicator.recording(
                *started,
                (
                    if hide_live_draft {
                        Default::default()
                    } else {
                        text
                    },
                    busy,
                ),
            );
        }
        indicator.animate(|| match state {
            State::Recording { audio, .. } => audio.take_level(),
            _ => 0.0,
        })
    };
    let setup_status = status.clone();
    let set_status = move |message: &str| {
        let normalized = message.replace('\n', " ");
        let mut current = status.lock().unwrap();
        if *current == normalized {
            return;
        }
        *current = normalized;
        drop(current);
        eprintln!("{message}");
        status_item.set_text(message.chars().take(100).collect::<String>());
    };

    let mut inputs = audio::Inputs::default();
    let mut scanning_inputs = false;
    let input_proxy = event_loop.create_proxy();
    let mut next_permissions_check = Instant::now();
    let mut observed_permissions = permissions::Snapshot::current();
    let mut input_readiness = readiness::Input::Checking;
    let mut assets = (
        config.check_model_assets().is_ok(),
        config.runtime_available(),
    );
    let render_readiness = move |state: &State,
                                 permissions,
                                 registered,
                                 input: &readiness::Input,
                                 config: &Config,
                                 assets: (bool, bool)| {
        download_item.set_enabled(can_download && !assets.0 && matches!(state, State::Idle));
        let snapshot = readiness::Readiness::observe(
            state.activity(),
            &config.hotkey,
            permissions,
            registered,
            input,
            assets.0,
            assets.1,
        );
        let mut previous = readiness.lock().unwrap();
        if *previous != snapshot {
            let summary = snapshot.summary();
            eprintln!("Readiness: {summary}");
            readiness_item.set_text(&summary);
            readiness_item.set_enabled(
                snapshot
                    .blockers
                    .first()
                    .and_then(readiness::Blocker::action)
                    .is_some(),
            );
            let _ = tray.set_icon(Some(icon(snapshot.color())));
            let _ = tray.set_tooltip(Some(format!(
                "Nemo — {} · {}",
                snapshot.activity.label(),
                summary
            )));
            *previous = snapshot;
        }
    };
    let download_size = can_download.then(|| {
        format!(
            "{:.1} GB",
            selected_store.total_bytes() as f64 / 1_000_000_000.0
        )
    });
    let mut download_progress = None;
    let mut runtime_preparation = setup::RuntimePreparation::for_config(&config);
    let mut testing_dictation = false;
    let mut updating = false;
    let mut update_message = String::new();
    let verify_update = |proxy: tao::event_loop::EventLoopProxy<Event>, source, allow_reset| {
        thread::spawn(move || {
            let result = (|| {
                let mut command = std::process::Command::new(std::env::current_exe()?);
                command
                    .args(["install", "--repair-on-launch", "--from"])
                    .arg(&source);
                if allow_reset {
                    command.arg("--allow-permission-reset");
                }
                let output = command.output()?;
                if !allow_reset && output.status.code() == Some(SIGNING_IDENTITY_CHANGED_EXIT) {
                    return Ok(Some(source));
                }
                anyhow::ensure!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr).trim()
                );
                Ok(None)
            })();
            let _ = proxy.send_event(Event::UpdateFinished(result));
        });
    };
    match startup_action(&config) {
        Some("prepare") => {
            let _ = jobs.send(Job::Prepare(preload_canceled.clone()));
        }
        Some(action) => {
            let _ = event_loop
                .create_proxy()
                .send_event(Event::Action(action.into()));
        }
        None => {}
    }
    event_loop.run(move |event, _, flow| {
        let callback_entered = Instant::now();
        let mut cue_request = None;
        let _keep_alive = (&server, &hotkeys);
        if let State::Canceling { warn_at, .. } = &mut state
            && warn_at.is_some_and(|at| Instant::now() >= at)
        {
            *warn_at = None;
            set_status("Still canceling. Waiting for the previous job and helper to stop.");
        }
        if Instant::now() >= next_permissions_check {
            let observed = permissions::Snapshot::current();
            observed_permissions = observed;
            if observed.recording_allowed() && !scanning_inputs {
                scanning_inputs = true;
                let proxy = input_proxy.clone();
                thread::spawn(move || {
                    let scanned_at = Instant::now();
                    let _ = proxy
                        .send_event(Event::InputsChanged(scanned_at, audio::Inputs::current()));
                });
            }
            if let State::Recording {
                audio, canceled, ..
            } = &state
                && let Some(error) = audio.error()
            {
                canceled.store(true, Ordering::Release);
                state = State::Idle;
                let message = format!("Microphone failed: {error}. Recording discarded");
                set_status(&message);
                telemetry::finish_dictation(telemetry::Ending::Failed(message));
                output::sound("Basso");
            }

            if preferences.is_visible(Pane::Settings) {
                settings.refresh_startup();
            }
            let permissions = observed;
            if !permissions.shortcut_allowed(&config.hotkey) {
                hotkeys = None;
            } else if hotkeys.is_none() {
                let proxy = shortcut_proxy.clone();
                match shortcut::Binding::register(&config.hotkey, move || {
                    let _ = proxy.send_event(Event::Action("shortcut-toggle".into()));
                }) {
                    Ok(binding) => {
                        hotkeys = Some(binding);
                        eprintln!("Shortcut registered: {}", config.hotkey);
                    }
                    Err(error) => eprintln!("Shortcut unavailable: {error:#}"),
                }
            }
            assets = (config.check_model_assets().is_ok(), config.runtime_available());
            if let Ok(message) = fs::read_to_string(&update_error) {
                set_status(&message);
                update_message = message;
                let _ = fs::remove_file(&update_error);
            }
            download_progress = (state.activity() == readiness::Activity::DownloadingModel)
                .then(|| (selected_store.downloaded_bytes(), selected_store.total_bytes()));
            next_permissions_check = Instant::now() + Duration::from_secs(2);
        }
        if preferences.is_visible(Pane::Setup) && matches!(state, State::Idle)
            && runtime_preparation == setup::RuntimePreparation::Unchecked && assets.1
        {
            runtime_preparation = setup::RuntimePreparation::Checking;
            let runtime = if config.uses_bundled_fast() {
                config.runtime_path()
            } else {
                config.standard_runtime_path()
            };
            let proxy = recording_proxy.clone();
            thread::spawn(move || {
                let result = prerequisite::prepare_mlx_offline(&runtime);
                let _ = proxy.send_event(Event::RuntimePrepared(result));
            });
        }
        let mut start_reply = None;
        let action = match event {
            TaoEvent::UserEvent(Event::IndicatorAction(action)) => {
                action.command(state.indicator_phase()).map(str::to_owned)
            }
            TaoEvent::UserEvent(Event::RuntimePrepared(result)) => {
                runtime_preparation = match result {
                    Ok(()) => setup::RuntimePreparation::Ready,
                    Err(error) => {
                        eprintln!("MLX runtime setup: {error:#}");
                        setup::RuntimePreparation::NeedsSetup
                    }
                };
                None
            }
            TaoEvent::UserEvent(Event::UpdateFinished(result)) => {
                updating = false;
                update_message = match result {
                    Ok(Some(source)) if preferences.window.is_visible() => {
                        preferences.show(Pane::Setup);
                        if setup.confirm_identity_change() {
                            updating = true;
                            verify_update(recording_proxy.clone(), source, true);
                            "Installing update…".into()
                        } else {
                            "Update canceled. Keep using the current build.".into()
                        }
                    }
                    Ok(Some(_)) => "Update canceled. Keep using the current build.".into(),
                    Ok(None) => "Update checked.".into(),
                    Err(error) => format!("Update failed: {error:#}"),
                };
                let _ = fs::remove_file(&update_error);
                None
            }
            TaoEvent::UserEvent(Event::MicrophonePromptFinished) => {
                setup.finish_microphone_prompt();
                next_permissions_check = Instant::now();
                None
            }
            TaoEvent::UserEvent(Event::SetupAction(action)) => {
                use setup::Action::*;
                match action {
                    RequestMicrophone => {
                        if setup.begin_microphone_prompt(permissions::Snapshot::current().microphone) {
                            let proxy = recording_proxy.clone();
                            permissions::request_microphone(move || {
                                let _ = proxy.send_event(Event::MicrophonePromptFinished);
                            });
                        }
                        None
                    }
                    MicrophoneSettings => Some("microphone".into()),
                    AccessibilitySettings => {
                        if permissions::Snapshot::current().accessibility {
                            next_permissions_check = Instant::now();
                            None
                        } else if setup.begin_accessibility_prompt() {
                            permissions::request_accessibility();
                            None
                        } else {
                            Some("permissions".into())
                        }
                    }
                    ResetAccessibility => {
                        if !updating && matches!(state, State::Idle)
                            && preferences.is_visible(Pane::Setup) && !output::trusted() {
                            setup.reset_accessibility();
                        }
                        None
                    }
                    RevealApp => {
                        setup.reveal_running_app();
                        None
                    }
                    CopyAppPath => {
                        setup.copy_running_app_path();
                        None
                    }
                    InputSettings => Some("settings".into()),
                    Download => Some("download".into()),
                    CancelDownload if state.activity() == readiness::Activity::DownloadingModel => Some("cancel".into()),
                    CancelDownload => None,
                    StartTest if !updating && matches!(state, State::Idle) && preferences.is_visible(Pane::Setup) => {
                        setup.focus_test();
                        Some("setup-start".into())
                    }
                    StopTest if testing_dictation && matches!(state, State::Recording { .. }) => {
                        setup.focus_test();
                        Some("stop".into())
                    }
                    StartTest | StopTest => None,
                    PrepareRuntime => {
                        runtime_preparation = setup::RuntimePreparation::Unchecked;
                        *flow = ControlFlow::WaitUntil(Instant::now());
                        None
                    }
                    ChooseUpdate if !updating && matches!(state, State::Idle) => {
                        if let Some(source) = setup.choose_update() {
                            updating = true;
                            update_message = "Verifying update…".into();
                            verify_update(recording_proxy.clone(), source, false);
                        }
                        None
                    }
                    ChooseUpdate => None,
                }
            }
            TaoEvent::UserEvent(Event::InputsChanged(scanned_at, result)) => {
                scanning_inputs = false;
                if !permissions::Snapshot::current().recording_allowed() {
                    return;
                }
                match result {
                    Ok(observed) => {
                        if let State::Recording {
                            audio,
                            started,
                            canceled,
                            ..
                        } = &state
                            && scanned_at >= *started
                            && !observed.devices.iter().any(|d| d.id == audio.microphone.id)
                        {
                            canceled.store(true, Ordering::Release);
                            let message = format!(
                                "{} disconnected. Recording discarded",
                                audio.microphone.name
                            );
                            state = State::Idle;
                            set_status(&message);
                            telemetry::finish_dictation(telemetry::Ending::Failed(message));
                            output::sound("Basso");
                        }
                        input_readiness = readiness::Input::from_inputs(&observed, config.microphone.as_ref());
                        inputs = observed;
                    }
                    Err(error) => {
                        input_readiness = readiness::Input::Failed(format!("{error:#}"));
                        settings.set_error("Could not list microphones.");
                        eprintln!("Cannot list microphones: {error:#}");
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::Microphone(
                microphone,
            ))) => {
                if matches!(state, State::Idle) {
                    match Config::update(|saved| {
                        saved.microphone = microphone.clone();
                        Ok(())
                    }) {
                        Ok(_) => {
                            config.microphone = microphone;
                            input_readiness = readiness::Input::from_inputs(&inputs, config.microphone.as_ref());
                            settings.set_error("");
                        }
                        Err(error) => {
                            settings.set_error("Could not save microphone.");
                            eprintln!("Cannot save microphone: {error:#}");
                        }
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::SpeechEngine(profile))) => {
                match Config::update(|saved| saved.select_speech_profile(profile)) {
                    Ok(saved) => {
                        settings.set_engine_choice(&saved, config.speech_profile());
                        settings.set_error("");
                    }
                    Err(error) => {
                        settings.restore_engine_choice();
                        settings.set_error("Could not save the speech engine.");
                        eprintln!("Cannot save speech engine: {error:#}");
                    }
                }
                None
            }

            TaoEvent::UserEvent(Event::QuitIfIdle(reply)) => {
                let idle = matches!(state, State::Idle);
                let _ = reply.send(idle);
                if idle {
                    // A load still under way ends as a cancel, not as a broken engine.
                    preload_canceled.store(true, Ordering::Release);
                    process.shutdown();
                    *flow = ControlFlow::Exit;
                    return;
                }
                None
            }
            TaoEvent::WindowEvent {
                window_id,
                event: tao::event::WindowEvent::CloseRequested,
                ..
            } if window_id == preferences.window.id() => {
                preferences.window.set_visible(false);
                setup.clear_test();
                None
            }
            TaoEvent::WindowEvent {
                window_id,
                event: tao::event::WindowEvent::Focused(true),
                ..
            } if window_id == preferences.window.id() => {
                next_permissions_check = Instant::now();
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(
                settings::Change::RemoveTrailingPeriod(enabled),
            )) => {
                match Config::update(|saved| {
                    saved.remove_trailing_period = enabled;
                    Ok(())
                }) {
                    Ok(_) => {
                        config.remove_trailing_period = enabled;
                        settings.set_error("");
                    }
                    Err(error) => {
                        settings.set_remove_trailing_period(config.remove_trailing_period);
                        settings.set_error("Could not save settings.");
                        eprintln!("Cannot save settings: {error:#}");
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::KeepRecentRecordings(enabled))) => {
                if enabled
                    && let Err(error) = replay_capture::directory()
                        .and_then(|path| Ok(tempfile::tempfile_in(path)?))
                {
                    settings.set_keep_recent_recordings(config.keep_recent_recordings);
                    settings.set_error("Could not write to the private recordings folder.");
                    eprintln!("Cannot enable recent recordings: {error:#}");
                    return;
                }
                match Config::update(|saved| {
                    saved.keep_recent_recordings = enabled;
                    Ok(())
                }) {
                    Ok(_) => {
                        config.keep_recent_recordings = enabled;
                        replay_capture.set_automatic(enabled);
                        settings.set_keep_recent_recordings(enabled);
                        settings.set_error("");
                    }
                    Err(error) => {
                        settings.set_keep_recent_recordings(config.keep_recent_recordings);
                        settings.set_error("Could not save recording preferences.");
                        eprintln!("Cannot save recording preferences: {error:#}");
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::ShowRecentRecordings)) => {
                if config.keep_recent_recordings {
                    match settings.open_recordings_folder() {
                        Ok(()) => settings.set_error(""),
                        Err(error) => {
                            settings.set_error("Could not open the recordings folder.");
                            eprintln!("Cannot open the recordings folder: {error:#}");
                        }
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::LaunchOnStartup(
                enabled,
            ))) => {
                match startup::set_enabled(enabled) {
                    Ok(()) => settings.set_error(""),
                    Err(error) => {
                        settings.set_error("Could not change launch on startup.");
                        eprintln!("Cannot change launch on startup: {error:#}");
                    }
                }
                settings.refresh_startup();
                None
            }
            TaoEvent::UserEvent(Event::ThemeChanged(change)) => {
                match change {
                    themes::Change::Sample(play) => themes.play(play),
                    themes::Change::Save(theme) => {
                        let result = Config::update(|saved| {
                            saved.theme = theme;
                            Ok(())
                        });
                        if let Err(error) = &result {
                            eprintln!("Cannot save recording theme: {error:#}");
                        } else {
                            config.theme = theme;
                        }
                        themes.show(config.theme, result.is_err());
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::SoundPack(pack))) => {
                match Config::update(|saved| {
                    saved.sound_pack = pack;
                    Ok(())
                }) {
                    Ok(_) => {
                        config.sound_pack = pack;
                        settings.set_error("");
                    }
                    Err(error) => {
                        settings.set_sound_pack(config.sound_pack);
                        settings.set_error("Could not save sound pack.");
                        eprintln!("Cannot save sound pack: {error:#}");
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::SettingsChanged(settings::Change::PreviewSound(cue))) => {
                sounds.play(config.sound_pack, cue);
                None
            }
            TaoEvent::UserEvent(Event::SaveNextRecording(mut reply, deadline)) => {
                if matches!(state, State::Idle) {
                    let _ = replay_capture.arm(&mut reply, deadline);
                } else {
                    let _ = writeln!(reply, "busy");
                }
                return;
            }
            TaoEvent::UserEvent(Event::Control(command, reply)) => {
                if command == "upgrade-status" {
                    let grants = permissions::Snapshot::current();
                    let readiness = readiness::Readiness::observe(
                        state.activity(), &config.hotkey, grants, hotkeys.is_some(),
                        &input_readiness, assets.0, assets.1,
                    );
                    let report = upgrade::Report::new(&identity, &config, grants, &readiness);
                    let _ = reply.send(serde_json::to_string(&report).unwrap());
                    return;
                }
                if command == "status-json" {
                    let snapshot = telemetry::operation_status(state.activity(), last_dictation.is_some());
                    let _ = reply.send(snapshot.to_string());
                    return;
                }
                match (command.as_str(), &state) {
                    ("start", State::Idle) => {
                        start_reply = Some(reply);
                        Some("start".into())
                    }
                    ("stop", State::Recording { .. }) => {
                        let _ = reply.send("stopping".into());
                        Some("stop".into())
                    }
                    _ => {
                        let response = match (command.as_str(), &state) {
                            ("start", State::Starting { id, .. }) if stop_on_open != Some(*id) => "starting",
                            ("start", State::Recording { .. }) => "recording",
                            ("start", _) => "busy",
                            ("stop", State::Starting { id, .. }) => {
                                stop_on_open = Some(*id);
                                "stopping"
                            }
                            ("stop", _) => "already-stopped",
                            ("copy-last", State::Working { kind: WorkKind::Deliver, .. } | State::Canceling { .. }) => "busy",
                            ("copy-last", _) => copy_dictation(&last_dictation),
                            _ => "unknown command",
                        };
                        let _ = reply.send(response.into());
                        return;
                    }
                }
            }
            TaoEvent::UserEvent(Event::Action(action)) => Some(action),
            TaoEvent::UserEvent(Event::RecordingStarted(id, result)) => {
                if state.finish_cancellation(id, Completion::Microphone) {
                    set_status("Canceled");
                    telemetry::finish_dictation(telemetry::Ending::Canceled);
                }
                if let State::Starting {
                    id: current,
                    canceled,
                } = &state
                    && *current == id
                {
                    let canceled = canceled.clone();
                    state = State::Idle;
                    match result {
                            Ok(audio) => {
                                let canceled = canceled.clone();
                                state = State::Recording {
                                    audio,
                                    started: Instant::now(),
                                    canceled: canceled.clone(),
                                };
                                set_status("Recording");
                                telemetry::advance_dictation(telemetry::Phase::Recording);
                                sounds.play_recording(config.sound_pack, sounds::Cue::Start, canceled);
                            }
                            Err(error) => {
                                canceled.store(true, Ordering::Release);
                                state = State::Idle;
                                fail(&set_status, format!("{error:#}"));
                            }
                    }
                }
                (stop_on_open.take() == Some(id) && matches!(state, State::Recording { .. })).then(|| "stop".into())
            }
            TaoEvent::NewEvents(tao::event::StartCause::ResumeTimeReached { .. }) => match &state {
                State::Recording { started, .. }
                    if started.elapsed() >= config.recording_limit() =>
                {
                    Some("toggle".into())
                }
                _ => None,
            },
            TaoEvent::UserEvent(Event::RecordingFinished(id, result, stopped)) => {
                if state.finish_cancellation(id, Completion::Audio) {
                    set_status("Canceled");
                    telemetry::finish_dictation(telemetry::Ending::Canceled);
                }
                if let State::Working { id: current, canceled, kind: WorkKind::FinalizeAudio } = &state
                    && *current == id
                {
                    match result {
                            Ok((wav, hint)) => {
                                let canceled = state.audio_finalized(id).unwrap();
                                replay_capture.finalized(&wav);
                                let _ = jobs.send(Job::Transcribe(id, wav, canceled.clone(), stopped, hint));
                                telemetry::advance_dictation(telemetry::Phase::Transcription);
                                let requested = Instant::now();
                                sounds.play_recording(config.sound_pack, sounds::Cue::Stop, canceled);
                                cue_request = Some((id, requested, Instant::now()));
                            }
                            Err(error) => {
                                sounds.play(config.sound_pack, sounds::Cue::Stop);
                                canceled.store(true, Ordering::Release);
                                state = State::Idle;
                                fail(&set_status, format!("{error:#}"));
                            }
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::Retired(id, result)) => {
                if let Err(error) = result {
                    if let State::Canceling { id: current, warn_at, .. } = &mut state
                        && *current == id
                    {
                        *warn_at = None;
                        eprintln!("Cannot confirm retirement: {error:#}");
                        set_status("Cannot confirm the helper stopped. Reopen Nemo before recording again.");
                    }
                } else if state.finish_cancellation(id, Completion::Retirement) {
                    set_status("Canceled");
                    telemetry::finish_dictation(telemetry::Ending::Canceled);
                    if std::mem::take(&mut copy_after_delivery) {
                        copy_dictation(&last_dictation);
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::Finished(id, result)) => {
                if state.finish_cancellation(id, Completion::Worker) {
                    set_status(canceled_status(&result));
                    telemetry::finish_dictation(match &result {
                        Ok(Outcome::DeliveryFinished(_, Ok(()))) => telemetry::Ending::Delivered,
                        _ => telemetry::Ending::Canceled,
                    });
                    if let Ok(Outcome::DeliveryFinished(text, delivery)) = result
                        && (delivery.is_ok() || delivery.is_err_and(|e| e.is::<output::PasteCanceled>()))
                    {
                        remember(&mut last_dictation, text);
                    }
                    if std::mem::take(&mut copy_after_delivery) {
                        copy_dictation(&last_dictation);
                    }
                } else if let State::Working { id: current, canceled, kind: WorkKind::Warm | WorkKind::Download | WorkKind::Transcribe | WorkKind::Deliver } = &state
                    && *current == id
                    && state.accepts_result(id, &result)
                {
                    let canceled = canceled.clone();
                    match result {
                            Ok(Outcome::Transcript(mut transcript, transcript_timing)) => {
                                let accepted = Instant::now();
                                let cue = stop_cue.take().filter(|cue: &StopCueTiming| cue.id == id);
                                let TranscriptTiming { stopped, worker_returned, worker_publishing } = transcript_timing;
                                state = State::Working { id, canceled: canceled.clone(), kind: WorkKind::Deliver };
                                telemetry::advance_dictation(telemetry::Phase::Delivery);
                                let proxy = recording_proxy.clone();
                                let paste = config.paste;
                                let remove_period = config.remove_trailing_period;
                                let target = setup::DeliveryTarget::for_recording(
                                    paste,
                                    testing_dictation,
                                    paste && testing_dictation && setup.expects_paste(),
                                );
                                let deliver = move |test: Option<&setup::Setup>| {
                                    let started = Instant::now();
                                    let text = output::format_transcript(&transcript, remove_period);
                                    let formatted = Instant::now();
                                    let result = output::deliver(text, target == setup::DeliveryTarget::FrontmostApp, &canceled)
                                        .and_then(|()| {
                                            if let Some(test) = test {
                                                test.paste_transcript(text)?;
                                            }
                                            Ok(())
                                        });
                                    let completed = Instant::now();
                                    let from_stop = |instant: Instant| instant.duration_since(stopped).as_secs_f64() * 1000.0;
                                    let mut timing = serde_json::json!({
                                        "delivery_target": target,
                                        "stop_to_worker_return_ms": from_stop(worker_returned),
                                        "stop_to_worker_publish_ms": from_stop(worker_publishing),
                                        "stop_to_callback_entry_ms": from_stop(callback_entered),
                                        "stop_to_transcript_accept_ms": from_stop(accepted),
                                        "stop_to_delivery_start_ms": from_stop(started),
                                        "stop_to_formatted_text_ms": from_stop(formatted),
                                        "delivery_ms": completed.duration_since(started).as_secs_f64() * 1000.0,
                                        "stop_to_dispatch_ms": from_stop(completed),
                                    });
                                    if let Some(cue) = cue {
                                        timing["stop_to_cue_request_ms"] = from_stop(cue.requested).into();
                                        timing["stop_to_cue_request_return_ms"] = from_stop(cue.enqueued).into();
                                        timing["stop_to_cue_callback_exit_ms"] = from_stop(cue.callback_exiting).into();
                                    }
                                    telemetry::emit_result("delivery", &result, timing);
                                    transcript.truncate(text.len());
                                    let _ = proxy.send_event(Event::Finished(id, Ok(Outcome::DeliveryFinished(transcript, result))));
                                };
                                if target == setup::DeliveryTarget::Field {
                                    deliver(Some(&setup));
                                } else {
                                    thread::spawn(move || deliver(None));
                                }
                            }
                            other => {
                                state = State::Idle;
                                let delivered = matches!(&other, Ok(Outcome::DeliveryFinished(_, Ok(()))));
                                replay_capture.complete(delivered);
                                match other {
                                    Ok(Outcome::DeliveryFinished(text, result)) => {
                                        remember(&mut last_dictation, text);
                                        if std::mem::take(&mut copy_after_delivery) {
                                            copy_dictation(&last_dictation);
                                        }
                                        match result {
                                            Ok(()) => {
                                                if testing_dictation && !config.paste && preferences.is_visible(Pane::Setup) {
                                                    setup.confirm_clipboard_test();
                                                }
                                                set_status("Transcript delivered");
                                                telemetry::finish_dictation(telemetry::Ending::Delivered);
                                                sounds.play(config.sound_pack, sounds::Cue::Complete);
                                            }
                                            Err(error) => {
                                                setup.clear_test();
                                                fail(&set_status, format!("{error:#}"));
                                            }
                                        }
                                    }
                                    Ok(Outcome::ModelLoaded) => set_status("Model loaded"),
                                    Ok(Outcome::ModelDownloaded) => {
                                        assets.0 = config.check_model_assets().is_ok();
                                        set_status("Model downloaded");
                                    }
                                    Err(error) => {
                                        setup.clear_test();
                                        fail(&set_status, format!("{error:#}"));
                                    }
                                    Ok(Outcome::Transcript(..)) => unreachable!(),
                                }
                            }
                    }
                }
                None
            }
            TaoEvent::UserEvent(Event::WorkerUnloaded) => {
                if matches!(state, State::Idle) {
                    set_status("Model unloaded");
                }
                None
            }
            TaoEvent::UserEvent(Event::WorkerLoaded) => {
                if matches!(state, State::Idle) {
                    set_status("Model loaded");
                }
                None
            }
            _ => None,
        };
        render_controls(&state, &settings, &inputs, &config);
        render_readiness(
            &state,
            observed_permissions,
            hotkeys.is_some(),
            &input_readiness,
            &config,
            assets,
        );
        if preferences.is_visible(Pane::Setup) {
            let operation = setup_status.lock().unwrap().clone();
            setup.render(&setup_readiness.lock().unwrap(), observed_permissions, &config,
                download_size.as_deref(), setup::Status {
                    runtime: runtime_preparation, operation: &operation, download: download_progress,
                    testing_dictation,
                });
            setup.set_update_state(bootstrap::bundled() && !updating && matches!(state, State::Idle),
                &update_message);
        }
        let deadline = match &state {
            State::Recording { started, .. } => next_permissions_check
                .min(*started + config.recording_limit()),
            _ => next_permissions_check,
        };
        let deadline = themes.deadline(preferences.is_visible(Pane::Themes), deadline);
        let frame = animate_indicator(&state, config.theme);
        *flow = ControlFlow::WaitUntil(frame.map_or(deadline, |frame| frame.min(deadline)));
        let Some(action) = action else {
            if let Some((id, requested, enqueued)) = cue_request {
                stop_cue = Some(StopCueTiming { id, requested, enqueued, callback_exiting: Instant::now() });
            }
            return;
        };
        match action.as_str() {
            "menu" => menu_tray.show_menu(),
            "quit" => {
                if let State::Working { canceled, .. }
                | State::Starting { canceled, .. }
                | State::Canceling { canceled, .. }
                | State::Recording { canceled, .. } = &state
                {
                    canceled.store(true, Ordering::Release);
                }
                telemetry::quit_dictation();
                preload_canceled.store(true, Ordering::Release);
                process.shutdown();
                *flow = ControlFlow::Exit;
            }
            "preferences" | "settings" | "setup" | "themes" => {
                let pane = match action.as_str() {
                    "settings" => Pane::Settings,
                    "setup" => Pane::Setup,
                    "themes" => Pane::Themes,
                    _ => preferences.selected(),
                };
                match pane {
                    Pane::Settings => {
                        settings.prepare_to_show();
                        if let Ok(saved) = Config::load() {
                            settings.set_engine_choice(&saved, config.speech_profile());
                        }
                    }
                    Pane::Setup => next_permissions_check = Instant::now(),
                    Pane::Themes => {}
                }
                preferences.show(pane);
            }
            "config" => {
                if !config::path().exists() {
                    let _ = config.save();
                }
                let _ = std::process::Command::new("/usr/bin/open")
                    .arg("-e")
                    .arg(config::path())
                    .spawn();
            }
            "permissions" => {
                let _ = std::process::Command::new("/usr/bin/open")
                    .arg(readiness::ACCESSIBILITY_URL)
                    .spawn();
            }
            "microphone" => {
                let _ = std::process::Command::new("/usr/bin/open")
                    .arg(readiness::MICROPHONE_URL)
                    .spawn();
            }
            "copy-last" => {
                if matches!(state, State::Working { kind: WorkKind::Deliver, .. } | State::Canceling { awaiting: Completion::Worker, .. }) {
                    copy_after_delivery = true;
                } else {
                    copy_dictation(&last_dictation);
                }
            }
            "cancel" => {
                telemetry::emit("cancel_handled", serde_json::json!({}));
                replay_capture.cancel();
                match state.request_cancel() {
                    CancelAction::StopWorker(id) => {
                        set_status("Canceling");
                        let proxy = recording_proxy.clone();
                        if let Err(error) = stop_worker(&process, &preload_canceled, move |result| {
                            let _ = proxy.send_event(Event::Retired(id, result));
                        }) {
                            let _ = recording_proxy.send_event(Event::Retired(id, Err(error.into())));
                        }
                    }
                    CancelAction::WaitThread => set_status("Canceling"),
                    CancelAction::DiscardRecording => {
                        output::sound("Pop");
                        set_status("Canceled");
                        telemetry::finish_dictation(telemetry::Ending::Canceled);
                    }
                    CancelAction::WaitMicrophone => set_status("Canceling microphone request"),
                    CancelAction::None => {}
                }
            }
            "warm" if matches!(state, State::Idle) => {
                next_id += 1;
                let canceled = Arc::new(AtomicBool::new(false));
                let _ = jobs.send(Job::Warm(next_id, canceled.clone()));
                state = State::Working {
                    id: next_id,
                    canceled,
                    kind: WorkKind::Warm,
                };
                set_status("Loading model");
            }
            "download" if matches!(state, State::Idle) => {
                if !can_download {
                    set_status("Set model to the managed path before downloading");
                    return;
                }
                if config.check_model_assets().is_ok() {
                    assets.0 = true;
                    set_status("Model already available");
                    return;
                }
                next_id += 1;
                let canceled = Arc::new(AtomicBool::new(false));
                let store = model::Store::profile_at(&config::data_dir(), config.weight_profile())
                    .expect("selected profile is bundled");
                let _ = jobs.send(Job::Download(next_id, store, canceled.clone()));
                state = State::Working {
                    id: next_id,
                    canceled,
                    kind: WorkKind::Download,
                };
                set_status("Downloading model");
            }
            "toggle" | "shortcut-toggle" | "setup-start" | "start" | "stop" => {
                if action == "stop" && !matches!(state, State::Recording { .. }) {
                    return;
                }
                if !matches!(action.as_str(), "start" | "stop") && last_toggle.elapsed() < Duration::from_millis(200) {
                    return;
                }
                last_toggle = Instant::now();
                if matches!(state, State::Working { .. } | State::Starting { .. } | State::Canceling { .. }) {
                    return;
                }
                match std::mem::replace(&mut state, State::Idle) {
                    State::Idle => {
                        testing_dictation = action == "setup-start" || setup.expects_paste();
                        setup.clear_test();
                        replay_capture.begin(telemetry::begin_dictation());
                        let permissions = permissions::Snapshot::current();
                        if !permissions.recording_allowed() {
                            if let Some(reply) = start_reply {
                                let _ = reply.send("microphone-permission-required".into());
                            }
                            preferences.show(Pane::Setup);
                            set_status("Enable Microphone");
                            telemetry::finish_dictation(telemetry::Ending::Failed(
                                "Enable Microphone".into(),
                            ));
                            return;
                        }
                        next_id += 1;
                        let id = next_id;
                        let canceled = Arc::new(AtomicBool::new(false));
                        let _ = jobs.send(prepare(&preload_canceled));
                        state = State::Starting { id, canceled };
                        if let Some(reply) = start_reply {
                            let _ = reply.send("starting".into());
                        }
                        set_status("Opening microphone");
                        let proxy = recording_proxy.clone();
                        let limit = config.recording_limit();
                        let microphone = config.microphone.clone();
                        start_recording(proxy, id, limit, microphone, on_recording_work.clone());
                    }
                    State::Recording {
                        mut audio, canceled, started
                    } => {
                        let stopped = Instant::now();
                        if config.nemo_fast {
                            process.begin_fast_stop(stopped, stopped.duration_since(started), &canceled);
                        }
                        telemetry::emit("stop", serde_json::json!({}));
                        telemetry::advance_dictation(telemetry::Phase::Audio);
                        let preview = audio.preview.take().map(|session| session.ready()).unwrap_or_default();
                        next_id += 1;
                        let id = next_id;
                        let proxy = recording_proxy.clone();
                        thread::spawn(move || {
                            let (recording, microphone) = audio.finish(preview);
                            let fields = finalized_fields(&recording, stopped.elapsed().as_secs_f64() * 1000.0);
                            telemetry::emit_result("audio_finalized", &recording, fields);
                            let recording = recording.map(|audio| (audio.wav, audio.hint));
                            let _ = proxy.send_event(Event::RecordingFinished(id, recording, stopped));
                            // Closing takes about 18 ms. The recording is already on its way.
                            drop(microphone);
                        });
                        state = State::Working {
                            id,
                            canceled,
                            kind: WorkKind::FinalizeAudio,
                        };
                        set_status("Transcribing");
                    }
                    State::Working { .. } | State::Starting { .. } | State::Canceling { .. } => unreachable!(),
                }
            }
            _ => {}
        }
        render_readiness(
            &state,
            observed_permissions,
            hotkeys.is_some(),
            &input_readiness,
            &config,
            assets,
        );
        render_controls(
            if matches!(*flow, ControlFlow::Exit) {
                &State::Idle
            } else {
                &state
            },
            &settings,
            &inputs,
            &config,
        );
        let frame = animate_indicator(if matches!(*flow, ControlFlow::Exit) {
            &State::Idle
        } else {
            &state
        }, config.theme);
        if !matches!(*flow, ControlFlow::Exit) {
            let deadline = match &state {
                State::Recording { started, .. } => next_permissions_check
                    .min(*started + config.recording_limit()),
                _ => next_permissions_check,
            };
            let deadline = themes.deadline(preferences.is_visible(Pane::Themes), deadline);
            *flow = ControlFlow::WaitUntil(frame.map_or(deadline, |frame| frame.min(deadline)));
        }
    });
}

#[cfg(test)]
mod indicator_tests {
    use super::*;
    use indicator::Phase;

    #[test]
    fn finalization_accepts_only_the_current_audio_once() {
        let signal = Arc::new(AtomicBool::new(false));
        let mut state = State::Working {
            id: 7,
            canceled: signal.clone(),
            kind: WorkKind::FinalizeAudio,
        };
        assert!(state.audio_finalized(6).is_none());
        assert!(matches!(
            state,
            State::Working {
                kind: WorkKind::FinalizeAudio,
                ..
            }
        ));
        assert!(Arc::ptr_eq(&state.audio_finalized(7).unwrap(), &signal));
        assert!(matches!(
            state,
            State::Working {
                kind: WorkKind::Transcribe,
                ..
            }
        ));
        assert!(state.audio_finalized(7).is_none());
        state.request_cancel();
        assert_eq!(state.activity(), readiness::Activity::Canceling);
        assert!(!state.finish_cancellation(7, Completion::Audio));
        assert!(!state.finish_cancellation(7, Completion::Worker));
        assert!(state.finish_cancellation(7, Completion::Retirement));
        assert_eq!(state.activity(), readiness::Activity::Idle);
    }

    #[test]
    fn worker_results_must_match_the_current_phase_and_attempt() {
        let mut state = State::Working {
            id: 4,
            canceled: Arc::new(AtomicBool::new(false)),
            kind: WorkKind::FinalizeAudio,
        };
        let transcript = Ok(Outcome::Transcript(
            "hello".into(),
            TranscriptTiming::new(Instant::now()),
        ));
        assert!(!state.accepts_result(4, &transcript));
        state.audio_finalized(4).unwrap();
        assert!(!state.accepts_result(3, &transcript));
        assert!(state.accepts_result(4, &transcript));
        let delivered = Ok(Outcome::DeliveryFinished("hello".into(), Ok(())));
        assert!(!state.accepts_result(4, &delivered));
        if let State::Working { kind, .. } = &mut state {
            *kind = WorkKind::Deliver;
        }
        assert!(!state.accepts_result(4, &transcript));
        assert!(state.accepts_result(4, &delivered));
        state.request_cancel();
        assert!(!state.accepts_result(4, &delivered));
    }

    #[test]
    fn cancellation_waits_for_its_own_operation_and_ignores_duplicates() {
        for (initial, completion) in [
            (None, Completion::Microphone),
            (Some(WorkKind::FinalizeAudio), Completion::Audio),
            (Some(WorkKind::Transcribe), Completion::Worker),
            (Some(WorkKind::Deliver), Completion::Worker),
            (Some(WorkKind::Warm), Completion::Worker),
            (Some(WorkKind::Download), Completion::Worker),
        ] {
            let canceled = Arc::new(AtomicBool::new(false));
            let mut state = match initial {
                None => State::Starting {
                    id: 9,
                    canceled: canceled.clone(),
                },
                Some(kind) => State::Working {
                    id: 9,
                    canceled: canceled.clone(),
                    kind,
                },
            };
            if matches!(state.request_cancel(), CancelAction::StopWorker(9)) {
                assert!(!state.finish_cancellation(9, Completion::Retirement));
            }
            assert!(canceled.load(Ordering::Acquire));
            assert!(matches!(state.request_cancel(), CancelAction::None));
            assert!(!state.finish_cancellation(8, completion));
            assert_eq!(state.activity(), readiness::Activity::Canceling);
            assert!(state.audio_finalized(9).is_none());
            assert!(state.finish_cancellation(9, completion));
            assert!(!state.finish_cancellation(9, completion));
            assert!(matches!(state, State::Idle));
        }
    }

    #[test]
    fn canceled_transcription_needs_both_acknowledgments_in_either_order() {
        for (first, last) in [
            (Completion::Worker, Completion::Retirement),
            (Completion::Retirement, Completion::Worker),
        ] {
            let mut state = State::Working {
                id: 42,
                canceled: Arc::new(AtomicBool::new(false)),
                kind: WorkKind::Transcribe,
            };
            assert!(matches!(
                state.request_cancel(),
                CancelAction::StopWorker(42)
            ));
            assert!(!state.finish_cancellation(42, first));
            assert!(!state.finish_cancellation(42, first));
            assert!(!state.finish_cancellation(41, last));
            assert!(state.busy());
            assert!(!state.accepts_result(
                42,
                &Ok(Outcome::Transcript(
                    "late".into(),
                    TranscriptTiming::new(Instant::now())
                ))
            ));
            assert!(state.finish_cancellation(42, last));
            assert!(!state.busy());
        }
    }

    #[test]
    fn cancel_stops_the_engine_only_under_work_that_runs_on_it() {
        let cancel = |kind| {
            State::Working {
                id: 1,
                canceled: Arc::new(AtomicBool::new(false)),
                kind,
            }
            .request_cancel()
        };
        for kind in [WorkKind::Warm, WorkKind::Download, WorkKind::Transcribe] {
            assert!(matches!(cancel(kind), CancelAction::StopWorker(1)));
        }
        // The worker is not serving these, so a loaded model survives the cancel.
        for kind in [WorkKind::FinalizeAudio, WorkKind::Deliver] {
            assert!(matches!(cancel(kind), CancelAction::WaitThread));
        }
    }

    #[test]
    fn only_transcription_shows_a_processing_indicator() {
        let state = |kind| State::Working {
            id: 1,
            canceled: Arc::new(AtomicBool::new(false)),
            kind,
        };
        assert_eq!(state(WorkKind::Warm).indicator_phase(), Phase::Hidden);
        assert_eq!(state(WorkKind::Download).indicator_phase(), Phase::Hidden);
        assert_eq!(
            state(WorkKind::Transcribe).indicator_phase(),
            Phase::Transcribing
        );
    }

    #[test]
    fn canceling_transcription_hides_the_indicator_before_the_worker_finishes() {
        let canceled = Arc::new(AtomicBool::new(false));
        let mut state = State::Working {
            id: 1,
            canceled: canceled.clone(),
            kind: WorkKind::Transcribe,
        };
        assert_eq!(state.indicator_phase(), Phase::Transcribing);
        state.request_cancel();
        assert!(canceled.load(Ordering::Acquire));
        assert_eq!(state.indicator_phase(), Phase::Hidden);
        assert_eq!(State::Idle.indicator_phase(), Phase::Hidden);
    }

    #[test]
    fn microphone_setup_does_not_claim_to_be_recording() {
        let canceled = Arc::new(AtomicBool::new(false));
        let mut state = State::Starting {
            id: 1,
            canceled: canceled.clone(),
        };
        assert_eq!(state.indicator_phase(), Phase::Hidden);
        state.request_cancel();
        assert!(canceled.load(Ordering::Acquire));
        assert_eq!(state.indicator_phase(), Phase::Hidden);
    }
}

#[cfg(test)]
mod worker_tests {
    use super::*;
    use backend::fake;

    struct Running {
        jobs: mpsc::Sender<Job>,
        events: mpsc::Receiver<Event>,
        busy: Arc<AtomicBool>,
        process: backend::Process,
    }

    /// A worker serving a loaded engine that answers `response` once.
    fn start(response: &'static str, idle_timeout: Duration) -> Running {
        start_watching(response, idle_timeout, || None)
    }

    /// The same, told by `since_input` how long ago the person touched the machine.
    fn start_watching(
        response: &'static str,
        idle_timeout: Duration,
        since_input: impl Fn() -> Option<Duration> + Send + 'static,
    ) -> Running {
        let (engine, _server) = fake::engine(response);
        let process = engine.process.clone();
        let (jobs, receiver) = mpsc::channel();
        let (sender, events) = mpsc::channel();
        let busy = Arc::new(AtomicBool::new(false));
        let worker_busy = busy.clone();
        thread::spawn(move || {
            worker(
                receiver,
                engines::Engines::fake(engine, None),
                None,
                idle_timeout,
                worker_busy,
                since_input,
                flag(false),
                |event| sender.send(event).is_ok(),
            )
        });
        Running {
            jobs,
            events,
            busy,
            process,
        }
    }

    fn flag(canceled: bool) -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(canceled))
    }

    fn next(running: &Running) -> Event {
        running
            .events
            .recv_timeout(Duration::from_secs(5))
            .expect("the worker reports")
    }

    #[test]
    fn a_dictation_with_no_speech_reports_the_error_and_keeps_the_model() {
        let running = start(fake::NO_SPEECH, Duration::ZERO);
        let job = Job::Transcribe(
            3,
            fake::wav(),
            flag(false),
            Instant::now(),
            Default::default(),
        );
        running.jobs.send(job).unwrap();
        let Event::Finished(3, Err(error)) = next(&running) else {
            panic!("expected the transcription to fail");
        };
        assert_eq!(error.to_string(), "No speech recognized");
        assert!(running.process.loaded());
    }

    #[test]
    fn a_failing_engine_is_unloaded() {
        let running = start(
            "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            Duration::ZERO,
        );
        let job = Job::Transcribe(
            1,
            fake::wav(),
            flag(false),
            Instant::now(),
            Default::default(),
        );
        running.jobs.send(job).unwrap();
        assert!(matches!(next(&running), Event::Finished(1, Err(_))));
        assert!(!running.process.loaded());
    }

    #[test]
    fn jobs_canceled_before_they_start_keep_the_model() {
        let running = start(fake::NO_SPEECH, Duration::ZERO);
        running.jobs.send(Job::Prepare(flag(true))).unwrap();
        running.jobs.send(Job::Warm(1, flag(true))).unwrap();
        assert!(matches!(next(&running), Event::Finished(1, Err(_))));
        let job = Job::Transcribe(
            2,
            fake::wav(),
            flag(true),
            Instant::now(),
            Default::default(),
        );
        running.jobs.send(job).unwrap();
        assert!(matches!(next(&running), Event::Finished(2, Err(_))));
        assert!(running.process.loaded());
        // The model they left alone serves the next request without a load.
        running.jobs.send(Job::Warm(3, flag(false))).unwrap();
        assert!(matches!(
            next(&running),
            Event::Finished(3, Ok(Outcome::ModelLoaded))
        ));
    }

    #[test]
    fn the_idle_timer_waits_for_the_event_loop_to_be_idle() {
        let idle = Duration::from_millis(50);
        let running = start(fake::NO_SPEECH, idle);
        running.busy.store(true, Ordering::Release);
        assert!(
            running.events.recv_timeout(idle * 6).is_err(),
            "nothing is unloaded during a dictation"
        );
        assert!(running.process.loaded());
        running.busy.store(false, Ordering::Release);
        assert!(matches!(next(&running), Event::WorkerUnloaded));
        assert!(!running.process.loaded());
    }

    #[test]
    fn a_person_at_the_machine_keeps_the_model_past_the_idle_timeout() {
        let idle = Duration::from_millis(50);
        let quiet_ms = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let clock = quiet_ms.clone();
        let running = start_watching(fake::NO_SPEECH, idle, move || {
            Some(Duration::from_millis(clock.load(Ordering::Acquire)))
        });
        assert!(
            running.events.recv_timeout(idle * 6).is_err(),
            "they touched the machine a moment ago"
        );
        assert!(running.process.loaded());
        // They leave: no input for longer than the timeout.
        quiet_ms.store(60_000, Ordering::Release);
        assert!(matches!(next(&running), Event::WorkerUnloaded));
        assert!(!running.process.loaded());
    }

    /// The real engine through a whole absence: unloaded once the person has been away
    /// for the timeout, and loaded again when they return. Give it a data directory of
    /// its own, with a `config.toml` that selects `mlx-audio` and a `models` directory:
    /// the engine writes `inference.log` there.
    #[test]
    #[ignore = "loads the provisioned MLX model twice; needs an isolated NEMO_DATA_DIR"]
    fn the_real_model_unloads_when_the_person_leaves_and_returns_with_them() {
        let config = config::Config::load().unwrap();
        assert!(config.stays_loaded_while_present());
        let process = backend::Process::default();
        let mut engine =
            engines::Engines::new(config, process.clone(), engines::Status::default()).unwrap();
        engine.ready(&AtomicBool::new(false)).unwrap();
        let quiet_ms = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let clock = quiet_ms.clone();
        let (_jobs, receiver) = mpsc::channel();
        let (sender, events) = mpsc::channel();
        thread::spawn(move || {
            worker(
                receiver,
                engine,
                None,
                Duration::from_millis(300),
                flag(false),
                move || Some(Duration::from_millis(clock.load(Ordering::Acquire))),
                flag(false),
                |event| sender.send(event).is_ok(),
            )
        });
        assert!(
            events.recv_timeout(Duration::from_secs(3)).is_err(),
            "the person is at the machine"
        );
        assert!(process.loaded());
        quiet_ms.store(3_600_000, Ordering::Release);
        let unloaded = events.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(matches!(unloaded, Event::WorkerUnloaded));
        assert!(!process.loaded());
        assert!(
            events.recv_timeout(Duration::from_secs(6)).is_err(),
            "nothing loads while they are away"
        );
        quiet_ms.store(200, Ordering::Release);
        let returned = Instant::now();
        let loaded = events.recv_timeout(Duration::from_secs(120)).unwrap();
        assert!(matches!(loaded, Event::WorkerLoaded));
        assert!(process.loaded());
        eprintln!(
            "loaded again {:.1} s after the return",
            returned.elapsed().as_secs_f64()
        );
        process.shutdown();
    }

    #[test]
    fn every_state_but_idle_holds_off_the_idle_timer() {
        let canceled = flag(false);
        assert!(!State::Idle.busy());
        assert!(
            State::Starting {
                id: 1,
                canceled: canceled.clone()
            }
            .busy()
        );
        for kind in [
            WorkKind::Warm,
            WorkKind::Download,
            WorkKind::FinalizeAudio,
            WorkKind::Transcribe,
            WorkKind::Deliver,
        ] {
            let mut state = State::Working {
                id: 1,
                canceled: canceled.clone(),
                kind,
            };
            assert!(state.busy());
            state.request_cancel();
            assert!(state.busy(), "canceling is not idle yet");
        }
    }

    #[test]
    fn a_recording_s_load_outlives_its_dictation_and_ends_when_the_engine_is_stopped() {
        let (engine, _server) = fake::engine(fake::NO_SPEECH);
        // An earlier dictation was canceled by stopping the engine.
        let stopped = flag(true);
        let Job::Prepare(load) = prepare(&stopped) else {
            panic!("a recording starts a load");
        };
        assert!(
            !load.load(Ordering::Acquire),
            "an earlier stop does not cancel this load"
        );
        // Canceling the dictation before or during the recording sets its own flag only.
        let dictation = flag(false);
        let mut state = State::Starting {
            id: 1,
            canceled: dictation.clone(),
        };
        assert!(matches!(
            state.request_cancel(),
            CancelAction::WaitMicrophone
        ));
        assert!(dictation.load(Ordering::Acquire));
        assert!(!load.load(Ordering::Acquire), "the load goes on");
        let (tx, rx) = mpsc::channel();
        stop_worker(&engine.process, &stopped, move |result| {
            tx.send(result).unwrap()
        })
        .unwrap();
        rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert!(load.load(Ordering::Acquire), "stopping the engine ends it");
    }

    #[test]
    fn stopping_the_worker_cancels_the_launch_preload_it_may_land_on() {
        let (engine, _server) = fake::engine(fake::NO_SPEECH);
        let preload = flag(false);
        let (tx, rx) = mpsc::channel();
        stop_worker(&engine.process, &preload, move |result| {
            tx.send(result).unwrap()
        })
        .unwrap();
        rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert!(preload.load(Ordering::Acquire));
        assert!(!engine.process.loaded());
        // With its flag set, the preload's failure is a cancel, never an engine fault.
        assert!(!engines::should_fall_back(
            true,
            true,
            "Inference runtime exited"
        ));
    }

    #[test]
    fn a_cancel_that_loses_the_race_with_the_paste_says_so() {
        assert_eq!(
            canceled_status(&Ok(Outcome::DeliveryFinished(
                "hi".into(),
                Err(output::PasteCanceled.into())
            ))),
            "Text copied. Paste canceled."
        );
        assert_eq!(
            canceled_status(&Ok(Outcome::DeliveryFinished("hi".into(), Ok(())))),
            "Transcript delivered"
        );
        assert_eq!(
            canceled_status(&Ok(Outcome::Transcript(
                "hi".into(),
                TranscriptTiming::new(Instant::now())
            ))),
            "Canceled"
        );
        assert_eq!(
            canceled_status(&Err(anyhow::anyhow!("Canceled"))),
            "Canceled"
        );
    }

    #[test]
    fn copy_last_dictation_becomes_available_once_and_keeps_the_latest_nonempty_text() {
        let mut last = None;
        assert!(!remember_dictation(&mut last, String::new()));
        assert!(last.is_none());
        assert!(remember_dictation(&mut last, "First".into()));
        assert!(!remember_dictation(&mut last, String::new()));
        assert_eq!(last.as_deref(), Some("First"));
        assert!(!remember_dictation(&mut last, "Second".into()));
        assert_eq!(last.as_deref(), Some("Second"));
    }

    #[test]
    fn audio_finalized_says_which_preview_hinted_the_recording_or_that_none_did() {
        let finished = |preview_seconds| {
            Ok(audio::FinishedRecording {
                wav: vec![],
                hint: Default::default(),
                preview_seconds,
                trailing_quiet_ms: 430.0,
            })
        };
        assert_eq!(
            finalized_fields(&finished(Some(7)), 21.5),
            serde_json::json!({"finalization_ms": 21.5, "preview_seconds": 7, "trailing_quiet_ms": 430.0})
        );
        let unhinted = finalized_fields(&finished(None), 21.5);
        assert_eq!(
            unhinted.get("preview_seconds"),
            Some(&serde_json::Value::Null)
        );
        let failed = finalized_fields(&Err(anyhow::anyhow!("No audio detected")), 3.0);
        assert_eq!(
            failed,
            serde_json::json!({"finalization_ms": 3.0, "preview_seconds": null, "trailing_quiet_ms": null})
        );
    }
}

#[cfg(test)]
mod startup_tests {
    use super::*;

    #[test]
    fn startup_preloads_only_when_assets_are_present() {
        let root = tempfile::tempdir().unwrap();
        let config = Config {
            backend: config::Backend::NemoSpeech,
            model: root.path().join("decoder.gguf"),
            runtime: root.path().join("nemo-speech"),
            preload_model: true,
            ..Config::default()
        };
        assert_eq!(startup_action(&config), None);
        fs::write(&config.model, b"decoder").unwrap();
        fs::write(&config.runtime, b"runtime").unwrap();
        assert_eq!(startup_action(&config), Some("warm"));
        let resident = Config {
            idle_unload_seconds: Some(0),
            ..config
        };
        assert_eq!(startup_action(&resident), Some("prepare"));
    }

    #[test]
    fn mlx_never_downloads_the_included_profile_on_first_launch() {
        let config = Config {
            backend: config::Backend::MlxAudio,
            ..Config::default()
        };
        assert_eq!(startup_action(&config), None);
    }

    #[test]
    fn startup_without_preloading_stays_idle() {
        assert_eq!(startup_action(&Config::default()), None);
    }
}
