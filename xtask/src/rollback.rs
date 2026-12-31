use crate::{confirm_running, install_checkout, output, words};
use anyhow::{Context, Result, anyhow, bail, ensure};
use nemo_build::install;
use serde_json::Value;
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

const DAEMON_READY_TIMEOUT: Duration = Duration::from_secs(20);
const DAEMON_POLL_INTERVAL: Duration = Duration::from_millis(250);
const DAEMON_LOG_TAIL_BYTES: u64 = 512 * 1024;
// The engine transcribes at most 35 s at once. A longer recording also proves that it
// joins several chunks without losing words, which a short fixture cannot show.
const CORPUS_AUDIO_REL: &str = "benchmarks/speech/audio/100s-incident-handoff.flac";
const CORPUS_TEXT_REL: &str = "benchmarks/speech/text/100s-incident-handoff.txt";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackSnapshot {
    pub destination: PathBuf,
    pub backup_path: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreOutcome {
    RestoredPrevious { backup_path: PathBuf },
    RemovedFreshInstall,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DaemonHealthReport {
    pub pid: u64,
    pub build: String,
    pub sandbox: bool,
    pub activity: String,
    pub engine_loaded: bool,
    pub model_ready: bool,
    pub accessibility_ready: bool,
    pub paste_ready: bool,
    pub relaunch_required_for_paste: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscribeHealthReport {
    pub text: String,
    pub sandbox: bool,
    pub load_ms: Option<f64>,
    pub transcribe_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HealthSummary {
    pub daemon: DaemonHealthReport,
    pub transcribe: TranscribeHealthReport,
}

pub fn build_sha_prefix(sha256: &str) -> String {
    sha256.chars().take(12).collect()
}

pub fn rollback_backup_path(destination: &Path, pid: u32) -> Result<PathBuf> {
    let parent = destination
        .parent()
        .context("Install destination has no parent directory")?;
    let name = destination
        .file_name()
        .context("Install destination has no filename")?
        .to_string_lossy();
    Ok(parent.join(format!(".{name}.rollback-{pid}")))
}

/// Snapshot an existing `.app` bundle to a sibling backup path using `ditto`
/// so code signatures, symlinks, and extended attributes are preserved bit-for-bit.
pub fn snapshot_existing_app(destination: &Path, pid: u32) -> Result<RollbackSnapshot> {
    if !destination.exists() {
        return Ok(RollbackSnapshot {
            destination: destination.to_path_buf(),
            backup_path: None,
        });
    }
    let backup_path = rollback_backup_path(destination, pid)?;
    if backup_path.exists() {
        fs::remove_dir_all(&backup_path)
            .with_context(|| format!("Remove stale rollback backup {}", backup_path.display()))?;
    }
    let result = Command::new("/usr/bin/ditto")
        .arg(destination)
        .arg(&backup_path)
        .output()
        .context("Cannot invoke /usr/bin/ditto to create rollback snapshot")?;
    ensure!(
        result.status.success(),
        "ditto rollback snapshot failed ({}): {}",
        result.status,
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(RollbackSnapshot {
        destination: destination.to_path_buf(),
        backup_path: Some(backup_path),
    })
}

/// Restore a previously snapshotted `.app` bundle into place (or remove a fresh install).
pub fn restore_snapshot(snapshot: &RollbackSnapshot) -> Result<RestoreOutcome> {
    let Some(backup_path) = &snapshot.backup_path else {
        if snapshot.destination.exists() {
            fs::remove_dir_all(&snapshot.destination).with_context(|| {
                format!(
                    "Remove unhealthy fresh install at {}",
                    snapshot.destination.display()
                )
            })?;
        }
        return Ok(RestoreOutcome::RemovedFreshInstall);
    };

    ensure!(
        backup_path.exists(),
        "Rollback backup missing at {}",
        backup_path.display()
    );

    let parent = snapshot
        .destination
        .parent()
        .context("Install destination has no parent directory")?;
    let name = snapshot
        .destination
        .file_name()
        .context("Install destination has no filename")?
        .to_string_lossy();
    let failed_path = parent.join(format!(".{name}.failed-{}", std::process::id()));
    if failed_path.exists() {
        let _ = fs::remove_dir_all(&failed_path);
    }

    let moved_failed = if snapshot.destination.exists() {
        fs::rename(&snapshot.destination, &failed_path).with_context(|| {
            format!(
                "Move unhealthy app {} aside before rollback",
                snapshot.destination.display()
            )
        })?;
        true
    } else {
        false
    };

    if let Err(err) = fs::rename(backup_path, &snapshot.destination) {
        if moved_failed {
            let _ = fs::rename(&failed_path, &snapshot.destination);
        }
        return Err(err).with_context(|| {
            format!(
                "Restore rollback backup {} to {}",
                backup_path.display(),
                snapshot.destination.display()
            )
        });
    }

    if moved_failed && failed_path.exists() {
        let _ = fs::remove_dir_all(&failed_path);
    }

    Ok(RestoreOutcome::RestoredPrevious {
        backup_path: backup_path.clone(),
    })
}

pub fn cleanup_snapshot(snapshot: &RollbackSnapshot) -> Result<()> {
    if let Some(backup_path) = &snapshot.backup_path
        && backup_path.exists()
    {
        fs::remove_dir_all(backup_path)
            .with_context(|| format!("Delete rollback backup {}", backup_path.display()))?;
    }
    Ok(())
}

/// Find the latest `daemon_started` telemetry JSON event for `pid`.
pub fn find_daemon_started_event(log_text: &str, pid: u64) -> Option<Value> {
    log_text.lines().rev().find_map(|line| {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            return None;
        }
        let parsed: Value = serde_json::from_str(trimmed).ok()?;
        let is_started = parsed.get("event").and_then(Value::as_str) == Some("daemon_started");
        let matches_pid = parsed.get("process_pid").and_then(Value::as_u64) == Some(pid);
        (is_started && matches_pid).then_some(parsed)
    })
}

fn find_daemon_started_in_file(log_path: &Path, pid: u64) -> Result<Option<Value>> {
    let Ok(mut file) = fs::File::open(log_path) else {
        return Ok(None);
    };
    let len = file.metadata()?.len();
    if len > DAEMON_LOG_TAIL_BYTES {
        file.seek(SeekFrom::Start(len - DAEMON_LOG_TAIL_BYTES))?;
        let mut tail = String::new();
        file.read_to_string(&mut tail)?;
        if let Some(found) = find_daemon_started_event(&tail, pid) {
            return Ok(Some(found));
        }
        // Fall back to streaming the entire file if the daemon has been running long enough
        // that its startup event scrolled past the tail window.
        file.seek(SeekFrom::Start(0))?;
    }
    let mut latest = None;
    for line in BufReader::new(file).lines() {
        let line = line?;
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
            && parsed.get("event").and_then(Value::as_str) == Some("daemon_started")
            && parsed.get("process_pid").and_then(Value::as_u64) == Some(pid)
        {
            latest = Some(parsed);
        }
    }
    Ok(latest)
}

/// Validate combined daemon identity, readiness, and `daemon_started` telemetry JSON payloads.
pub fn validate_daemon_health(
    identity: &Value,
    readiness: &Value,
    daemon_started: Option<&Value>,
    expected_exe: &Path,
    expected_sha256: &str,
) -> Result<DaemonHealthReport> {
    let expected_build = build_sha_prefix(expected_sha256);
    let mut failures = Vec::new();

    let pid = identity
        .get("pid")
        .and_then(Value::as_u64)
        .filter(|&p| p > 0);
    if pid.is_none() {
        failures.push("identity missing positive pid".to_owned());
    }

    let identity_sha = identity.get("sha256").and_then(Value::as_str);
    match identity_sha {
        Some(actual) if actual == expected_sha256 => {}
        Some(actual) => failures.push(format!(
            "identity sha256 mismatch (expected {expected_build}…, got {}…)",
            build_sha_prefix(actual)
        )),
        None => failures.push("identity missing sha256".to_owned()),
    }

    match identity.get("executable").and_then(Value::as_str) {
        Some(reported) => {
            let reported_path = Path::new(reported);
            let same = reported_path == expected_exe
                || reported_path
                    .canonicalize()
                    .ok()
                    .zip(expected_exe.canonicalize().ok())
                    .is_some_and(|(a, b)| a == b);
            if !same {
                failures.push(format!(
                    "identity executable mismatch (expected {}, got {reported})",
                    expected_exe.display()
                ));
            }
        }
        None => failures.push("identity missing executable".to_owned()),
    }

    let (reported_build, sandbox) = match daemon_started {
        Some(event) => {
            let build = event.get("build").and_then(Value::as_str);
            match build {
                Some(actual) if actual == expected_build => {}
                Some(actual) => failures.push(format!(
                    "daemon_started build mismatch (expected {expected_build}, got {actual})"
                )),
                None => failures.push("daemon_started missing build field".to_owned()),
            }
            let sandbox = event.get("sandbox").and_then(Value::as_bool);
            if sandbox != Some(true) {
                failures.push(format!(
                    "daemon sandbox not enabled (expected sandbox=true, got {:?})",
                    sandbox
                ));
            }
            (build.unwrap_or("").to_owned(), sandbox.unwrap_or(false))
        }
        None => {
            failures.push(
                "missing daemon_started telemetry event (cannot verify build and sandbox=true)"
                    .to_owned(),
            );
            (String::new(), false)
        }
    };

    let activity = readiness
        .get("activity")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();

    let engine_loaded = readiness.get("engine_loaded").and_then(Value::as_bool);
    if engine_loaded != Some(true) {
        failures.push(format!("engine_loaded={engine_loaded:?} (expected true)"));
    }

    let model_ready = readiness.get("model_ready").and_then(Value::as_bool);
    if model_ready != Some(true) {
        failures.push(format!("model_ready={model_ready:?} (expected true)"));
    }

    let accessibility_ready = readiness
        .get("accessibility_ready")
        .and_then(Value::as_bool);
    if accessibility_ready != Some(true) {
        failures.push(format!(
            "accessibility_ready={accessibility_ready:?} (expected true)"
        ));
    }

    let paste_ready = readiness.get("paste_ready").and_then(Value::as_bool);
    if paste_ready != Some(true) {
        failures.push(format!("paste_ready={paste_ready:?} (expected true)"));
    }

    let relaunch_required_for_paste = readiness
        .get("relaunch_required_for_paste")
        .and_then(Value::as_bool);
    if relaunch_required_for_paste != Some(false) {
        failures.push(format!(
            "relaunch_required_for_paste={relaunch_required_for_paste:?} (expected false)"
        ));
    }

    ensure!(
        failures.is_empty(),
        "Daemon health gate failed: {}",
        failures.join("; ")
    );

    Ok(DaemonHealthReport {
        pid: pid.unwrap_or(0),
        build: reported_build,
        sandbox,
        activity,
        engine_loaded: true,
        model_ready: true,
        accessibility_ready: true,
        paste_ready: true,
        relaunch_required_for_paste: false,
    })
}

/// Validate isolated `nemo transcribe --json` stdout and telemetry lines (`stderr` / `inference.log`).
pub fn validate_transcribe_health(
    stdout: &str,
    telemetry_lines: &str,
    expected_transcript: &str,
) -> Result<TranscribeHealthReport> {
    let parsed: Value = serde_json::from_str(stdout.trim())
        .context("Failed to parse `nemo transcribe --json` stdout as JSON")?;
    let actual_text = parsed
        .get("formatted")
        .and_then(Value::as_str)
        .or_else(|| parsed.get("text").and_then(Value::as_str))
        .context("`nemo transcribe --json` output missing `formatted`/`text` field")?;

    let mut failures = Vec::new();
    if words(actual_text) != words(expected_transcript) {
        failures.push(format!(
            "transcript mismatch (expected {:?}, got {:?})",
            expected_transcript.trim(),
            actual_text.trim()
        ));
    }

    let mut saw_model_load = false;
    let mut model_load_ok = false;
    let mut sandbox_ok = false;
    let mut transcription_ok = false;

    for line in telemetry_lines.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        match event.get("event").and_then(Value::as_str) {
            Some("model_load") => {
                saw_model_load = true;
                if event.get("success").and_then(Value::as_bool) == Some(true) {
                    model_load_ok = true;
                }
                if event.get("sandbox").and_then(Value::as_bool) == Some(true) {
                    sandbox_ok = true;
                }
            }
            Some("transcription")
                if event.get("success").and_then(Value::as_bool) == Some(true) =>
            {
                transcription_ok = true;
            }
            _ => {}
        }
    }

    if !saw_model_load {
        failures.push("missing model_load telemetry event (cannot verify sandbox=true)".to_owned());
    } else {
        if !model_load_ok {
            failures.push("model_load telemetry event reported success!=true".to_owned());
        }
        if !sandbox_ok {
            failures.push("model_load telemetry event did not confirm sandbox=true".to_owned());
        }
    }

    if !transcription_ok {
        failures.push("missing successful transcription telemetry event".to_owned());
    }

    ensure!(
        failures.is_empty(),
        "Isolated transcribe health gate failed: {}",
        failures.join("; ")
    );

    Ok(TranscribeHealthReport {
        text: actual_text.to_owned(),
        sandbox: true,
        load_ms: parsed.get("load_ms").and_then(Value::as_f64),
        transcribe_ms: parsed.get("transcribe_ms").and_then(Value::as_f64),
    })
}

/// Pure, injectable orchestration for snapshot -> install -> health gate -> rollback-or-cleanup.
pub fn run_verify_or_rollback_flow<FInstall, FGate, FStop, FRelaunch>(
    destination: &Path,
    pid: u32,
    perform_install: FInstall,
    run_health_gate: FGate,
    stop_unhealthy: FStop,
    relaunch_restored: FRelaunch,
) -> Result<HealthSummary>
where
    FInstall: FnOnce() -> Result<()>,
    FGate: FnOnce(&Path) -> Result<HealthSummary>,
    FStop: FnOnce(&Path) -> Result<()>,
    FRelaunch: FnOnce(&Path) -> Result<()>,
{
    let snapshot = snapshot_existing_app(destination, pid)?;
    if let Err(install_err) = perform_install() {
        // `nemo_build::install::install_with` already restores its own atomic swap on failure.
        // If destination was somehow left absent while we have a snapshot, restore it before cleanup.
        if !destination.exists() && snapshot.backup_path.is_some() {
            let _ = restore_snapshot(&snapshot);
        }
        let _ = cleanup_snapshot(&snapshot);
        return Err(install_err);
    }

    match run_health_gate(destination) {
        Ok(summary) => {
            cleanup_snapshot(&snapshot)?;
            Ok(summary)
        }
        Err(gate_err) => {
            eprintln!("Post-install health gate FAILED: {gate_err:#}");
            eprintln!("Rolling back {}...", destination.display());

            let rollback_result: Result<RestoreOutcome> = (|| {
                stop_unhealthy(destination)?;
                let outcome = restore_snapshot(&snapshot)?;
                if matches!(outcome, RestoreOutcome::RestoredPrevious { .. }) {
                    relaunch_restored(destination)?;
                }
                Ok(outcome)
            })();

            match rollback_result {
                Ok(RestoreOutcome::RestoredPrevious { .. }) => {
                    bail!(
                        "ROLLED BACK: post-install health gate failed ({gate_err:#}); restored previous {} and confirmed it is running",
                        destination.display()
                    );
                }
                Ok(RestoreOutcome::RemovedFreshInstall) => {
                    bail!(
                        "ROLLED BACK: post-install health gate failed ({gate_err:#}); removed unhealthy fresh install at {}",
                        destination.display()
                    );
                }
                Err(rollback_err) => {
                    bail!(
                        "ROLLBACK FAILED after health gate failure ({gate_err:#}): {rollback_err:#}"
                    );
                }
            }
        }
    }
}

pub fn install_with_verify_or_rollback(
    root: &Path,
    destination: PathBuf,
    allow_permission_reset: bool,
) -> Result<()> {
    let summary = run_verify_or_rollback_flow(
        &destination,
        std::process::id(),
        || install_checkout(root, destination.clone(), allow_permission_reset, true),
        |installed| run_post_install_health_gates(root, installed),
        stop_unhealthy_app,
        |restored| {
            install::verify(restored)?;
            confirm_running(&restored.join("Contents/MacOS/nemo"), restored)
        },
    )?;

    println!(
        "Post-install health gate PASSED: build={} sandbox={} engine_loaded={} model_ready={} accessibility_ready={} paste_ready={} relaunch_required_for_paste={} transcribe={:?} (sandbox={})",
        summary.daemon.build,
        summary.daemon.sandbox,
        summary.daemon.engine_loaded,
        summary.daemon.model_ready,
        summary.daemon.accessibility_ready,
        summary.daemon.paste_ready,
        summary.daemon.relaunch_required_for_paste,
        summary.transcribe.text,
        summary.transcribe.sandbox,
    );
    Ok(())
}

fn run_post_install_health_gates(root: &Path, installed_app: &Path) -> Result<HealthSummary> {
    verify_codesign_strict(installed_app)?;
    let daemon = poll_daemon_health(installed_app, DAEMON_READY_TIMEOUT)?;
    let transcribe = run_isolated_transcribe_gate(root, installed_app)?;
    Ok(HealthSummary { daemon, transcribe })
}

fn verify_codesign_strict(app: &Path) -> Result<()> {
    let result = Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(app)
        .output()
        .context("Cannot run codesign --verify --deep --strict")?;
    ensure!(
        result.status.success(),
        "codesign --verify --deep --strict failed for {}: {}",
        app.display(),
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(())
}

fn active_data_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Library/Application Support/Nemo"))
}

enum DaemonPollState {
    Ready(DaemonHealthReport),
    Retry {
        error: anyhow::Error,
        should_warm: bool,
    },
    Fatal(anyhow::Error),
}

fn poll_daemon_health(installed_app: &Path, timeout: Duration) -> Result<DaemonHealthReport> {
    let exe = installed_app.join("Contents/MacOS/nemo");
    let expected_sha256 = nemo_build::sha256(&exe)
        .with_context(|| format!("Compute SHA-256 of {}", exe.display()))?;
    let expected_build = build_sha_prefix(&expected_sha256);
    let data_dir = active_data_dir()?;
    let log_path = data_dir.join("daemon.log");

    let deadline = Instant::now() + timeout;
    let mut warmed = false;
    let mut last_error = anyhow!(
        "Installed daemon at {} did not pass health gate within {:.0}s",
        installed_app.display(),
        timeout.as_secs_f64()
    );

    while Instant::now() < deadline {
        match check_daemon_once(&exe, &expected_sha256, &expected_build, &log_path) {
            DaemonPollState::Ready(report) => return Ok(report),
            DaemonPollState::Fatal(err) => return Err(err),
            DaemonPollState::Retry { error, should_warm } => {
                if should_warm && !warmed {
                    warmed = true;
                    let _ = Command::new(&exe).arg("warm").output();
                }
                last_error = error;
                thread::sleep(DAEMON_POLL_INTERVAL);
            }
        }
    }

    Err(last_error)
}

fn check_daemon_once(
    exe: &Path,
    expected_sha256: &str,
    expected_build: &str,
    log_path: &Path,
) -> DaemonPollState {
    let identity_raw = match output(Command::new(exe).arg("identity")) {
        Ok(raw) => raw,
        Err(err) => {
            return DaemonPollState::Retry {
                error: err.context("Query installed daemon identity"),
                should_warm: false,
            };
        }
    };
    let identity: Value = match serde_json::from_str(&identity_raw) {
        Ok(val) => val,
        Err(err) => {
            return DaemonPollState::Retry {
                error: anyhow!("Invalid JSON from `nemo identity`: {err}"),
                should_warm: false,
            };
        }
    };

    let readiness_raw = match output(Command::new(exe).arg("readiness")) {
        Ok(raw) => raw,
        Err(err) => {
            return DaemonPollState::Retry {
                error: err.context("Query installed daemon readiness"),
                should_warm: false,
            };
        }
    };
    let readiness: Value = match serde_json::from_str(&readiness_raw) {
        Ok(val) => val,
        Err(err) => {
            return DaemonPollState::Retry {
                error: anyhow!("Invalid JSON from `nemo readiness`: {err}"),
                should_warm: false,
            };
        }
    };

    // Also verify `status --json` control path responds with valid JSON.
    let status_raw = match output(Command::new(exe).args(["status", "--json"])) {
        Ok(raw) => raw,
        Err(err) => {
            return DaemonPollState::Retry {
                error: err.context("Query installed daemon `status --json`"),
                should_warm: false,
            };
        }
    };
    if let Err(err) = serde_json::from_str::<Value>(&status_raw) {
        return DaemonPollState::Retry {
            error: anyhow!("Invalid JSON from `nemo status --json`: {err}"),
            should_warm: false,
        };
    }

    let pid = identity.get("pid").and_then(Value::as_u64).unwrap_or(0);
    let daemon_started = if pid > 0 {
        find_daemon_started_in_file(log_path, pid).ok().flatten()
    } else {
        None
    };

    // Fail fast on immutable startup violations once we have the startup event for this PID.
    if let Some(event) = daemon_started.as_ref() {
        if event.get("sandbox").and_then(Value::as_bool) == Some(false) {
            return DaemonPollState::Fatal(anyhow!(
                "Daemon health gate failed: daemon_started reported sandbox=false for pid {pid}"
            ));
        }
        if let Some(actual_build) = event.get("build").and_then(Value::as_str)
            && actual_build != expected_build
        {
            return DaemonPollState::Fatal(anyhow!(
                "Daemon health gate failed: daemon_started build mismatch (expected {expected_build}, got {actual_build})"
            ));
        }
    }

    let should_warm = readiness.get("model_ready").and_then(Value::as_bool) == Some(true)
        && readiness.get("engine_loaded").and_then(Value::as_bool) == Some(false);

    match validate_daemon_health(
        &identity,
        &readiness,
        daemon_started.as_ref(),
        exe,
        expected_sha256,
    ) {
        Ok(report) => DaemonPollState::Ready(report),
        Err(error) => DaemonPollState::Retry { error, should_warm },
    }
}

fn run_isolated_transcribe_gate(
    root: &Path,
    installed_app: &Path,
) -> Result<TranscribeHealthReport> {
    let audio_fixture = root.join(CORPUS_AUDIO_REL);
    let text_fixture = root.join(CORPUS_TEXT_REL);
    ensure!(
        audio_fixture.is_file(),
        "Frozen corpus audio fixture missing: {}",
        audio_fixture.display()
    );
    ensure!(
        text_fixture.is_file(),
        "Frozen corpus reference text missing: {}",
        text_fixture.display()
    );
    let expected_transcript = fs::read_to_string(&text_fixture)
        .with_context(|| format!("Read {}", text_fixture.display()))?;

    let isolated = tempfile::Builder::new()
        .prefix("nemo-health-transcribe-")
        .tempdir()?;
    let wav_path = isolated.path().join("fixture.wav");
    let convert = Command::new("/usr/bin/afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(&audio_fixture)
        .arg(&wav_path)
        .output()
        .context("Cannot run /usr/bin/afconvert to prepare isolated WAV fixture")?;
    ensure!(
        convert.status.success(),
        "afconvert failed for {}: {}",
        audio_fixture.display(),
        String::from_utf8_lossy(&convert.stderr).trim()
    );

    let isolated_data = isolated.path().join("data");
    fs::create_dir_all(&isolated_data)?;
    if env::var_os("NEMO_MODEL_DIR").is_none()
        && let Ok(active_data) = active_data_dir()
    {
        let active_models = active_data.join("models");
        if active_models.is_dir() {
            let _ = std::os::unix::fs::symlink(&active_models, isolated_data.join("models"));
        }
    }

    let exe = installed_app.join("Contents/MacOS/nemo");
    let result = Command::new(&exe)
        .args(["transcribe", "--json"])
        .arg(&wav_path)
        .env("NEMO_DATA_DIR", &isolated_data)
        .env("NEMO_APP_PATH", installed_app)
        .output()
        .with_context(|| format!("Cannot invoke {} transcribe --json", exe.display()))?;

    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    ensure!(
        result.status.success(),
        "Isolated `nemo transcribe --json` failed ({}): {}",
        result.status,
        stderr.trim()
    );

    let mut telemetry = stderr.into_owned();
    let inference_log = isolated_data.join("inference.log");
    if let Ok(log_text) = fs::read_to_string(&inference_log) {
        telemetry.push('\n');
        telemetry.push_str(&log_text);
    }

    validate_transcribe_health(&stdout, &telemetry, &expected_transcript)
}

fn same_path(reported: &Path, expected: &Path) -> bool {
    reported == expected
        || (reported.is_absolute()
            && reported.file_name() == expected.file_name()
            && reported
                .canonicalize()
                .ok()
                .zip(expected.canonicalize().ok())
                .is_some_and(|(actual, expected)| actual == expected))
}

fn running_pids(executable: &Path) -> Result<Vec<u32>> {
    let processes = output(Command::new("/bin/ps").args(["-A", "-o", "pid=,comm="]))?;
    Ok(processes
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let (pid, name) = line.split_once(char::is_whitespace)?;
            let pid = pid.parse::<u32>().ok()?;
            (pid != std::process::id() && same_path(Path::new(name.trim()), executable))
                .then_some(pid)
        })
        .collect())
}

fn stop_unhealthy_app(app: &Path) -> Result<()> {
    let exe = app.join("Contents/MacOS/nemo");
    if exe.is_file() {
        let _ = Command::new(&exe).arg("quit").output();
    }
    let graceful_deadline = Instant::now() + Duration::from_secs(3);
    while !running_pids(&exe)?.is_empty() && Instant::now() < graceful_deadline {
        thread::sleep(Duration::from_millis(50));
    }

    let remaining = running_pids(&exe)?;
    if remaining.is_empty() {
        return Ok(());
    }
    for pid in &remaining {
        let _ = Command::new("/bin/kill")
            .args(["-TERM", &pid.to_string()])
            .status();
    }
    let term_deadline = Instant::now() + Duration::from_secs(5);
    while !running_pids(&exe)?.is_empty() && Instant::now() < term_deadline {
        thread::sleep(Duration::from_millis(50));
    }

    let stubborn = running_pids(&exe)?;
    if stubborn.is_empty() {
        return Ok(());
    }
    for pid in &stubborn {
        let _ = Command::new("/bin/kill")
            .args(["-KILL", &pid.to_string()])
            .status();
    }
    let kill_deadline = Instant::now() + Duration::from_secs(2);
    while !running_pids(&exe)?.is_empty() && Instant::now() < kill_deadline {
        thread::sleep(Duration::from_millis(50));
    }

    ensure!(
        running_pids(&exe)?.is_empty(),
        "Unhealthy app at {} did not exit before rollback",
        exe.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;

    fn sample_sha() -> String {
        "a1b2c3d4e5f60718293a4b5c6d7e8f901234567890abcdef1234567890abcdef".into()
    }

    fn healthy_identity(exe: &Path, sha: &str) -> Value {
        json!({
            "app": "Nemo",
            "bundle_id": "computer.nemo.dictate",
            "executable": exe.display().to_string(),
            "pid": 4242,
            "sha256": sha,
        })
    }

    fn healthy_readiness() -> Value {
        json!({
            "activity": "idle",
            "engine_loaded": true,
            "engine_pid": 4243,
            "model_ready": true,
            "microphone_ready": true,
            "accessibility_ready": true,
            "post_events_ready": true,
            "paste_ready": true,
            "relaunch_required_for_paste": false,
        })
    }

    fn healthy_started(sha: &str) -> Value {
        json!({
            "event": "daemon_started",
            "process_pid": 4242,
            "build": build_sha_prefix(sha),
            "sandbox": true,
            "model_ready": true,
        })
    }

    fn create_signed_dummy_app(path: &Path, version: &str) {
        fs::create_dir_all(path.join("Contents/MacOS")).unwrap();
        fs::create_dir_all(path.join("Contents/Resources")).unwrap();
        fs::copy("/usr/bin/true", path.join("Contents/MacOS/nemo")).unwrap();
        fs::write(path.join("Contents/Resources/version.txt"), version).unwrap();
        std::os::unix::fs::symlink(
            "version.txt",
            path.join("Contents/Resources/version-link.txt"),
        )
        .unwrap();
        let info = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\
<plist version=\"1.0\"><dict>\
<key>CFBundleIdentifier</key><string>computer.nemo.dictate</string>\
<key>CFBundleExecutable</key><string>nemo</string>\
<key>CFBundleVersion</key><string>{version}</string>\
</dict></plist>"
        );
        fs::write(path.join("Contents/Info.plist"), info).unwrap();
        let status = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(path)
            .status()
            .unwrap();
        assert!(status.success(), "codesign dummy app failed");
    }

    fn read_dummy_version(path: &Path) -> String {
        fs::read_to_string(path.join("Contents/Resources/version.txt")).unwrap()
    }

    #[test]
    fn daemon_health_gate_passes_on_valid_payloads() {
        let exe = Path::new("/tmp/Nemo.app/Contents/MacOS/nemo");
        let sha = sample_sha();
        let report = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &healthy_readiness(),
            Some(&healthy_started(&sha)),
            exe,
            &sha,
        )
        .unwrap();
        assert_eq!(report.pid, 4242);
        assert_eq!(report.build, "a1b2c3d4e5f6");
        assert!(report.sandbox);
        assert!(report.engine_loaded);
        assert!(report.model_ready);
        assert!(report.accessibility_ready);
        assert!(report.paste_ready);
        assert!(!report.relaunch_required_for_paste);
    }

    #[test]
    fn daemon_health_gate_rejects_missing_or_disabled_sandbox() {
        let exe = Path::new("/tmp/Nemo.app/Contents/MacOS/nemo");
        let sha = sample_sha();

        let err_missing = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &healthy_readiness(),
            None,
            exe,
            &sha,
        )
        .unwrap_err();
        assert!(format!("{err_missing:#}").contains("sandbox=true"));

        let mut unsandboxed = healthy_started(&sha);
        unsandboxed["sandbox"] = json!(false);
        let err_false = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &healthy_readiness(),
            Some(&unsandboxed),
            exe,
            &sha,
        )
        .unwrap_err();
        assert!(format!("{err_false:#}").contains("sandbox"));
    }

    #[test]
    fn daemon_health_gate_rejects_mismatched_build_and_sha() {
        let exe = Path::new("/tmp/Nemo.app/Contents/MacOS/nemo");
        let sha = sample_sha();

        let mut wrong_build = healthy_started(&sha);
        wrong_build["build"] = json!("deadbeef0000");
        let err = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &healthy_readiness(),
            Some(&wrong_build),
            exe,
            &sha,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("build mismatch"));

        let wrong_sha = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        let err_sha = validate_daemon_health(
            &healthy_identity(exe, wrong_sha),
            &healthy_readiness(),
            Some(&healthy_started(&sha)),
            exe,
            &sha,
        )
        .unwrap_err();
        assert!(format!("{err_sha:#}").contains("sha256 mismatch"));
    }

    #[test]
    fn daemon_health_gate_rejects_relaunch_required_and_unready_flags() {
        let exe = Path::new("/tmp/Nemo.app/Contents/MacOS/nemo");
        let sha = sample_sha();

        let mut readiness = healthy_readiness();
        readiness["relaunch_required_for_paste"] = json!(true);
        let err = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &readiness,
            Some(&healthy_started(&sha)),
            exe,
            &sha,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("relaunch_required_for_paste"));

        let mut unready = healthy_readiness();
        unready["engine_loaded"] = json!(false);
        unready["model_ready"] = json!(false);
        unready["accessibility_ready"] = json!(false);
        unready["paste_ready"] = json!(false);
        let err_all = validate_daemon_health(
            &healthy_identity(exe, &sha),
            &unready,
            Some(&healthy_started(&sha)),
            exe,
            &sha,
        )
        .unwrap_err();
        let msg = format!("{err_all:#}");
        assert!(msg.contains("engine_loaded"));
        assert!(msg.contains("model_ready"));
        assert!(msg.contains("accessibility_ready"));
        assert!(msg.contains("paste_ready"));
    }

    #[test]
    fn find_daemon_started_event_returns_latest_matching_pid() {
        let log = "\
not json\n\
{\"event\":\"daemon_started\",\"process_pid\":100,\"build\":\"111111111111\",\"sandbox\":false}\n\
{\"event\":\"daemon_started\",\"process_pid\":4242,\"build\":\"aaaaaaaaaaaa\",\"sandbox\":false}\n\
{\"event\":\"delivery\",\"process_pid\":4242,\"outcome\":\"pasted\"}\n\
{\"event\":\"daemon_started\",\"process_pid\":4242,\"build\":\"bbbbbbbbbbbb\",\"sandbox\":true}\n";
        let found = find_daemon_started_event(log, 4242).unwrap();
        assert_eq!(found["build"], "bbbbbbbbbbbb");
        assert_eq!(found["sandbox"], true);
        assert!(find_daemon_started_event(log, 9999).is_none());
    }

    #[test]
    fn transcribe_health_gate_validates_transcript_and_sandbox() {
        let stdout = json!({
            "text": "Sounds good",
            "formatted": "Sounds good",
            "raw_text": "Sounds good.",
            "load_ms": 1200.0,
            "transcribe_ms": 42.5,
        })
        .to_string();
        let telemetry = "\
{\"event\":\"model_load\",\"success\":true,\"sandbox\":true,\"load_ms\":1200.0}\n\
{\"event\":\"transcription\",\"success\":true,\"stop_to_final_ms\":42.5}\n";

        let report = validate_transcribe_health(&stdout, telemetry, "Sounds good.\n").unwrap();
        assert_eq!(report.text, "Sounds good");
        assert!(report.sandbox);
        assert_eq!(report.load_ms, Some(1200.0));

        // Transcript mismatch fails.
        let mismatch =
            validate_transcribe_health(&stdout, telemetry, "Different phrase.").unwrap_err();
        assert!(format!("{mismatch:#}").contains("transcript mismatch"));

        // Missing or false sandbox fails.
        let unsandboxed_tel = "\
{\"event\":\"model_load\",\"success\":true,\"sandbox\":false}\n\
{\"event\":\"transcription\",\"success\":true}\n";
        let unsandboxed =
            validate_transcribe_health(&stdout, unsandboxed_tel, "Sounds good.").unwrap_err();
        assert!(format!("{unsandboxed:#}").contains("sandbox=true"));

        // Failed transcription event fails.
        let failed_tel = "\
{\"event\":\"model_load\",\"success\":true,\"sandbox\":true}\n\
{\"event\":\"transcription\",\"success\":false,\"error\":\"boom\"}\n";
        let failed = validate_transcribe_health(&stdout, failed_tel, "Sounds good.").unwrap_err();
        assert!(format!("{failed:#}").contains("transcription"));

        // Invalid stdout JSON fails.
        assert!(validate_transcribe_health("not-json", telemetry, "Sounds good.").is_err());
    }

    #[test]
    fn verify_or_rollback_flow_cleans_up_backup_on_pass() {
        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("Nemo.app");
        create_signed_dummy_app(&dest, "1.0");
        let pid = 77771;
        let expected_backup = rollback_backup_path(&dest, pid).unwrap();

        let summary = run_verify_or_rollback_flow(
            &dest,
            pid,
            || {
                // Backup must exist before install modifies destination.
                assert!(expected_backup.is_dir());
                assert_eq!(read_dummy_version(&expected_backup), "1.0");
                fs::remove_dir_all(&dest)?;
                create_signed_dummy_app(&dest, "2.0");
                Ok(())
            },
            |installed| {
                assert_eq!(read_dummy_version(installed), "2.0");
                verify_codesign_strict(installed)?;
                Ok(HealthSummary {
                    daemon: DaemonHealthReport {
                        pid: 4242,
                        build: "a1b2c3d4e5f6".into(),
                        sandbox: true,
                        activity: "idle".into(),
                        engine_loaded: true,
                        model_ready: true,
                        accessibility_ready: true,
                        paste_ready: true,
                        relaunch_required_for_paste: false,
                    },
                    transcribe: TranscribeHealthReport {
                        text: "Sounds good".into(),
                        sandbox: true,
                        load_ms: Some(1000.0),
                        transcribe_ms: Some(35.0),
                    },
                })
            },
            |_| panic!("stop_unhealthy must not run on pass"),
            |_| panic!("relaunch_restored must not run on pass"),
        )
        .unwrap();

        assert_eq!(summary.daemon.build, "a1b2c3d4e5f6");
        assert_eq!(read_dummy_version(&dest), "2.0");
        assert!(
            !expected_backup.exists(),
            "temporary rollback backup must be deleted on pass"
        );
    }

    #[test]
    fn verify_or_rollback_flow_restores_previous_bundle_and_symlink_on_gate_failure() {
        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("Nemo.app");
        create_signed_dummy_app(&dest, "1.0");
        let pid = 77772;
        let expected_backup = rollback_backup_path(&dest, pid).unwrap();

        let stopped = Cell::new(false);
        let relaunched = Cell::new(false);

        let err = run_verify_or_rollback_flow(
            &dest,
            pid,
            || {
                fs::remove_dir_all(&dest)?;
                create_signed_dummy_app(&dest, "2.0");
                Ok(())
            },
            |_| bail!("paste_ready=false; relaunch_required_for_paste=true"),
            |unhealthy| {
                assert_eq!(read_dummy_version(unhealthy), "2.0");
                stopped.set(true);
                Ok(())
            },
            |restored| {
                assert_eq!(read_dummy_version(restored), "1.0");
                verify_codesign_strict(restored)?;
                relaunched.set(true);
                Ok(())
            },
        )
        .unwrap_err();

        let msg = format!("{err:#}");
        assert!(msg.contains("ROLLED BACK"), "{msg}");
        assert!(msg.contains("relaunch_required_for_paste=true"), "{msg}");
        assert!(stopped.get());
        assert!(relaunched.get());
        assert_eq!(read_dummy_version(&dest), "1.0");
        assert!(
            dest.join("Contents/Resources/version-link.txt")
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink(),
            "ditto snapshot must preserve symlinks across rollback"
        );
        verify_codesign_strict(&dest).unwrap();
        assert!(!expected_backup.exists());
    }

    #[test]
    fn verify_or_rollback_flow_removes_fresh_install_on_gate_failure() {
        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("Nemo.app");
        let stopped = Cell::new(false);

        let err = run_verify_or_rollback_flow(
            &dest,
            77773,
            || {
                create_signed_dummy_app(&dest, "2.0");
                Ok(())
            },
            |_| bail!("model_ready=false"),
            |_| {
                stopped.set(true);
                Ok(())
            },
            |_| panic!("relaunch_restored must not run when no prior bundle existed"),
        )
        .unwrap_err();

        let msg = format!("{err:#}");
        assert!(msg.contains("ROLLED BACK"), "{msg}");
        assert!(msg.contains("model_ready=false"), "{msg}");
        assert!(stopped.get());
        assert!(!dest.exists());
    }
}
