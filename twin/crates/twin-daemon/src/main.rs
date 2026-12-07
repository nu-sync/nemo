use anyhow::{Context, Result};
use clap::Parser;
use objc2::MainThreadMarker;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};
use tao::{
    event::Event as TaoEvent,
    event_loop::{ControlFlow, EventLoopBuilder},
    platform::macos::{ActivationPolicy, EventLoopExtMacOS},
};
use tray_icon::menu::{MenuEvent, MenuId};
use twin_daemon::{
    audio_devices::{DeviceChangeListener, Inputs, Microphone},
    capture::{AudioEvent, AudioWorker, CoreAudioCapture},
    delivery::{
        DeliveryOutcome, DeliverySink, DryRunDeliverySink, LastDictation, MacOsDeliverySink,
        copy_last_dictation,
    },
    engine_worker::{EngineCmd, EngineEvent, EngineWorker, EngineWorkerConfig},
    hotkey::{HotkeyAction, RightOptionMonitor},
    paths::{
        APP_NAME, BUNDLE_ID, check_model_dir, default_data_dir, default_engine_cmd,
        default_model_dir, ensure_data_dir,
    },
    sandbox,
    state::{Activity, CancelTarget, DaemonState},
    telemetry::Telemetry,
    ui::{MenuAction, MenuSnapshot, OverlayAction, OverlayController, OverlaySnapshot, TrayController},
};

#[derive(Parser, Debug)]
#[command(
    name = "nemo-twin-daemon",
    version,
    about = "Greenfield Nemo Digital Twin (Milestone 1) live dictation daemon"
)]
struct Cli {
    /// Print executable identity JSON and exit.
    #[arg(long)]
    identity: bool,

    /// Override read-only prepared model directory (defaults to shared cf036bb store).
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Override isolated data directory (defaults to ~/Library/Application Support/NemoTwin).
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Override twin-engine launcher script or binary.
    #[arg(long)]
    engine_cmd: Option<PathBuf>,

    /// Idle auto-unload timeout in seconds (0 disables automatic unload).
    #[arg(long, default_value_t = 300)]
    idle_unload_secs: u64,

    /// Warm and load the model immediately at startup.
    #[arg(long)]
    preload: bool,

    /// Keep trailing period instead of stripping it.
    #[arg(long)]
    keep_period: bool,

    /// Copy finalized transcripts to clipboard without posting Cmd+V.
    #[arg(long)]
    clipboard_only: bool,

    /// Hide live draft text in the overlay (streaming remains active).
    #[arg(long)]
    no_drafts: bool,

    /// Simulate clipboard & Cmd+V delivery in memory without modifying the real clipboard or typing.
    #[arg(long)]
    dry_run_delivery: bool,

    /// Disable Seatbelt local-only sandbox (debug builds only; release builds are always fail-closed).
    #[cfg(debug_assertions)]
    #[arg(long)]
    no_sandbox: bool,

    /// Mirror structured JSON telemetry lines to stderr in addition to daemon.log.
    #[arg(long)]
    log_stderr: bool,

    /// Disable custom Metal kernel fusions (ablation toggle).
    #[arg(long)]
    no_fusions: bool,

    /// Override MTP decode speculation depth at Stop (1, 2, or 3).
    #[arg(long)]
    mtp_k: Option<u8>,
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
}

#[derive(Debug)]
enum DaemonEvent {
    Hotkey(HotkeyAction),
    Overlay(OverlayAction),
    Menu(MenuId),
    AudioDevicesChanged,
    Audio(AudioEvent),
    Engine(EngineEvent),
    Quit,
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let exe = env::current_exe()?.canonicalize()?;
    let exe_sha256 = sha256_file(&exe)?;
    if cli.identity {
        println!(
            "{}",
            serde_json::json!({
                "app": APP_NAME,
                "bundle_id": BUNDLE_ID,
                "executable": exe.display().to_string(),
                "pid": std::process::id(),
                "sha256": exe_sha256,
                "twin_daemon": true,
            })
        );
        return Ok(());
    }

    let sandbox_enabled = cli.sandbox_enabled();

    let model_dir = match cli.model_dir {
        Some(p) => p,
        None => default_model_dir()?,
    };
    check_model_dir(&model_dir)?;

    let engine_cmd = match cli.engine_cmd {
        Some(p) => p,
        None => default_engine_cmd()?,
    };

    let data_dir = match cli.data_dir {
        Some(p) => ensure_data_dir(&p)?,
        None => ensure_data_dir(&default_data_dir()?)?,
    };

    // Fail-closed Seatbelt local-only confinement (`Offline.tla`: `OperationalConfined`).
    // Release builds unconditionally enforce Seatbelt confinement.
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
            "bundle_id": BUNDLE_ID,
            "sandbox": sandbox_enabled,
            "dry_run_delivery": cli.dry_run_delivery,
            "paste_enabled": !cli.clipboard_only,
            "drafts_enabled": !cli.no_drafts,
            "idle_unload_secs": cli.idle_unload_secs,
            "preload": cli.preload,
        }),
    );

    let mut event_loop = EventLoopBuilder::<DaemonEvent>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    let proxy = event_loop.create_proxy();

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

    let mut extra_env = Vec::new();
    if cli.no_fusions {
        extra_env.push(("NEMO_TWIN_FUSIONS".into(), "0".into()));
    }
    if let Some(k) = cli.mtp_k {
        extra_env.push(("NEMO_TWIN_MTP_K".into(), k.to_string()));
    }

    let delivery_sink: Arc<dyn DeliverySink> = if cli.dry_run_delivery {
        Arc::new(DryRunDeliverySink::new(true))
    } else {
        Arc::new(MacOsDeliverySink)
    };
    let last_dictation = LastDictation::default();

    let engine_cfg = EngineWorkerConfig {
        engine_cmd,
        model_dir,
        sandbox: sandbox_enabled,
        extra_env,
        idle_unload: Duration::from_secs(cli.idle_unload_secs),
        remove_trailing_period: !cli.keep_period,
        paste_enabled: !cli.clipboard_only,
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

    // Zero-idle-wakeup Right Option hotkey monitor (`FlagsChanged` only while idle).
    let hotkey_proxy = proxy.clone();
    let (hotkey_monitor, mut status_note) = match RightOptionMonitor::register(move |act| {
        let _ = hotkey_proxy.send_event(DaemonEvent::Hotkey(act));
    }) {
        Ok(mon) => (Some(mon), None),
        Err(err) => (None, Some(format!("Hotkey inactive: {err:#}"))),
    };

    let menu_proxy = proxy.clone();
    MenuEvent::set_event_handler(Some(move |ev: MenuEvent| {
        let _ = menu_proxy.send_event(DaemonEvent::Menu(ev.id));
    }));

    let mtm = MainThreadMarker::new().context("daemon UI must run on the macOS main thread")?;
    let mut inputs = Inputs::current().unwrap_or_default();
    let selected_mic: Option<Microphone> = None;
    let mut state = DaemonState::new();
    let mut engine_loaded = false;
    let mut paste_enabled = !cli.clipboard_only;
    let mut drafts_enabled = !cli.no_drafts;

    let initial_menu = build_menu_snapshot(
        &state,
        engine_loaded,
        last_dictation.is_available(),
        paste_enabled,
        drafts_enabled,
        &inputs,
        selected_mic.as_ref(),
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

    if cli.preload {
        engine_handle.send(EngineCmd::Prepare {
            session_id: None,
            canceled: Arc::new(AtomicBool::new(false)),
        });
    }

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        let TaoEvent::UserEvent(daemon_ev) = event else {
            return;
        };

        let mut should_quit = false;

        match daemon_ev {
            DaemonEvent::Hotkey(HotkeyAction::Toggle) => match state.activity() {
                Activity::Idle => {
                    if let Some(handle) = state.begin_start() {
                        status_note = None;
                        // Overlap model preparation with microphone open.
                        engine_handle.send(EngineCmd::Prepare {
                            session_id: Some(handle.session_id),
                            canceled: Arc::clone(&handle.canceled),
                        });
                        if let Some(aw) = audio_worker.as_ref() {
                            aw.start(
                                handle.session_id,
                                selected_mic.clone(),
                                drafts_enabled,
                                handle.canceled,
                            );
                        }
                    }
                }
                Activity::Recording => {
                    let stopped_at = Instant::now();
                    if let Some(handle) = state.begin_stop(stopped_at)
                        && let Some(aw) = audio_worker.as_ref()
                    {
                        // Flip capture gate & hand off StopTail BEFORE touching any UI.
                        aw.stop(handle.session_id, stopped_at);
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
                if let Some(handle) = state.begin_stop(stopped_at)
                    && let Some(aw) = audio_worker.as_ref()
                {
                    aw.stop(handle.session_id, stopped_at);
                }
            }
            DaemonEvent::Menu(menu_id) => {
                if let Some(action) = tray.classify_menu_id(&menu_id) {
                    match action {
                        MenuAction::Toggle => match state.activity() {
                            Activity::Idle => {
                                if let Some(handle) = state.begin_start() {
                                    status_note = None;
                                    engine_handle.send(EngineCmd::Prepare {
                                        session_id: Some(handle.session_id),
                                        canceled: Arc::clone(&handle.canceled),
                                    });
                                    if let Some(aw) = audio_worker.as_ref() {
                                        aw.start(
                                            handle.session_id,
                                            selected_mic.clone(),
                                            drafts_enabled,
                                            handle.canceled,
                                        );
                                    }
                                }
                            }
                            Activity::Recording => {
                                let stopped_at = Instant::now();
                                if let Some(handle) = state.begin_stop(stopped_at)
                                    && let Some(aw) = audio_worker.as_ref()
                                {
                                    aw.stop(handle.session_id, stopped_at);
                                }
                            }
                            _ => {}
                        },
                        MenuAction::Cancel => {
                            trigger_cancel(&mut state, audio_worker.as_ref(), &engine_handle);
                        }
                        MenuAction::CopyLast => {
                            if let Err(err) =
                                copy_last_dictation(&last_dictation, delivery_sink.as_ref())
                            {
                                status_note = Some(format!("Copy failed: {err:#}"));
                            }
                        }
                        MenuAction::TogglePaste => {
                            paste_enabled = !paste_enabled;
                            engine_handle.send(EngineCmd::SetPasteEnabled(paste_enabled));
                        }
                        MenuAction::ToggleDrafts => {
                            drafts_enabled = !drafts_enabled;
                        }
                        MenuAction::ToggleModel => {
                            if engine_loaded {
                                engine_handle.send(EngineCmd::Unload);
                            } else {
                                engine_handle.send(EngineCmd::Prepare {
                                    session_id: None,
                                    canceled: Arc::new(AtomicBool::new(false)),
                                });
                            }
                        }
                        MenuAction::Quit => should_quit = true,
                    }
                }
            }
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
            DaemonEvent::Audio(audio_ev) => match audio_ev {
                AudioEvent::Started { session_id, .. } => {
                    let _ = state.on_recording_started(session_id, Instant::now());
                }
                AudioEvent::StartFailed { session_id, error } => {
                    if state.on_start_failed(session_id) {
                        status_note = Some(error);
                    }
                }
                AudioEvent::FinishedSilence { session_id, .. } => {
                    let _ = state.on_session_finished(session_id);
                }
                AudioEvent::StreamError { session_id, error } => {
                    if state.on_session_finished(session_id) {
                        status_note = Some(error);
                    }
                }
                AudioEvent::Canceled { session_id } => {
                    let _ = state.on_audio_canceled(session_id);
                }
            },
            DaemonEvent::Engine(engine_ev) => match engine_ev {
                EngineEvent::Loaded { .. } => {
                    engine_loaded = true;
                }
                EngineEvent::Unloaded { .. } => {
                    engine_loaded = false;
                }
                EngineEvent::Draft {
                    session_id, text, ..
                } => {
                    // Drafts update ONLY the overlay (never clipboard or paste).
                    let _ = state.on_draft(session_id, text);
                }
                EngineEvent::Delivered {
                    session_id,
                    outcome,
                    ..
                } => {
                    let _ = state.on_session_finished(session_id);
                    if outcome == DeliveryOutcome::CopiedAccessibilityMissing {
                        status_note = Some(
                            "Copied; enable Accessibility permission to auto-paste".into(),
                        );
                    } else if outcome == DeliveryOutcome::Pasted
                        || outcome == DeliveryOutcome::CopiedOnly
                    {
                        status_note = None;
                    }
                }
                EngineEvent::SessionCanceled {
                    session_id,
                    engine_reaped,
                } => {
                    if engine_reaped {
                        engine_loaded = false;
                    }
                    let _ = state.on_session_finished(session_id);
                }
                EngineEvent::SessionFailed { session_id, error } => {
                    engine_loaded = engine_handle.active_helpers() > 0;
                    if state.on_session_finished(session_id) {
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

        // Sync zero-idle-wakeup hotkey Escape monitor dynamically.
        if let Some(mon) = hotkey_monitor.as_ref() {
            mon.set_cancel_active(state.cancel_hotkey_active());
        }

        // Diffed UI updates (zero repaint / zero menu mutation when unchanged).
        let next_menu = build_menu_snapshot(
            &state,
            engine_loaded,
            last_dictation.is_available(),
            paste_enabled,
            drafts_enabled,
            &inputs,
            selected_mic.as_ref(),
            status_note.as_deref(),
        );
        let _ = tray.apply(&next_menu);

        let next_overlay =
            OverlaySnapshot::from_state(state.activity(), drafts_enabled, state.latest_draft());
        let _ = overlay.apply(&next_overlay);
    });
}

#[allow(clippy::too_many_arguments)]
fn build_menu_snapshot(
    state: &DaemonState,
    engine_loaded: bool,
    can_copy_last: bool,
    paste_enabled: bool,
    drafts_enabled: bool,
    inputs: &Inputs,
    selected_mic: Option<&Microphone>,
    status_note: Option<&str>,
) -> MenuSnapshot {
    MenuSnapshot {
        activity: state.activity(),
        engine_loaded,
        can_copy_last,
        paste_enabled,
        drafts_enabled,
        active_mic_name: inputs.resolve(selected_mic).map(|m| m.name.clone()),
        mic_count: inputs.devices.len(),
        status_note: status_note.map(str::to_owned),
    }
}

fn trigger_cancel(
    state: &mut DaemonState,
    audio_worker: Option<&AudioWorker>,
    engine_handle: &twin_daemon::engine_worker::EngineWorkerHandle,
) {
    match state.request_cancel() {
        CancelTarget::None => {}
        CancelTarget::Starting(sid) => {
            engine_handle.wake_cancel();
            if let Some(aw) = audio_worker {
                aw.cancel(sid);
            }
        }
        CancelTarget::Recording(sid) => {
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
}
