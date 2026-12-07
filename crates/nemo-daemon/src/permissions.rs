//! macOS permission queries, live Accessibility change observer, prompt helpers,
//! System Settings deep links, Finder reveal, safe app relaunch, and LaunchServices
//! Accessibility TCC repair.

use anyhow::{Context, Result, ensure};
use objc2::MainThreadMarker;
use objc2_app_kit::{NSAlert, NSAlertFirstButtonReturn, NSApplication, NSWorkspace};
use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
use objc2_core_foundation::{CFBoolean, CFDictionary, CFRetained, CFString};
use objc2_foundation::{NSArray, NSString, NSURL};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    ffi::c_void,
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

pub const MICROPHONE_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
pub const ACCESSIBILITY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
pub const INPUT_SETTINGS_URL: &str = "x-apple.systempreferences:com.apple.preference.sound?input";
pub const ACCESSIBILITY_CHANGED_NOTIFICATION: &str = "com.apple.accessibility.api";

const CF_NOTIFICATION_SUSPENSION_BEHAVIOR_DELIVER_IMMEDIATELY: isize = 4;
const EPHEMERAL_REQUEST_MAX_AGE: Duration = Duration::from_secs(30);
const RELAUNCH_ENV_VARS: &[&str] = &["NEMO_DATA_DIR", "NEMO_MODEL_DIR"];
const RECHECK_OFFSETS_MS: [u64; 2] = [250, 1000];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicrophoneStatus {
    NotDetermined,
    Authorized,
    Denied,
    Restricted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsSnapshot {
    pub accessibility: bool,
    pub post_events: bool,
    pub microphone: MicrophoneStatus,
}

impl PermissionsSnapshot {
    pub fn current() -> Self {
        let status = unsafe {
            AVCaptureDevice::authorizationStatusForMediaType(
                AVMediaTypeAudio.expect("audio media type"),
            )
        };
        let microphone = match status {
            AVAuthorizationStatus::Authorized => MicrophoneStatus::Authorized,
            AVAuthorizationStatus::NotDetermined => MicrophoneStatus::NotDetermined,
            AVAuthorizationStatus::Denied => MicrophoneStatus::Denied,
            _ => MicrophoneStatus::Restricted,
        };
        Self {
            accessibility: crate::delivery::is_accessibility_trusted(),
            post_events: crate::delivery::can_post_events(),
            microphone,
        }
    }

    pub fn recording_allowed(self) -> bool {
        self.microphone == MicrophoneStatus::Authorized
    }

    pub fn hotkey_allowed(self) -> bool {
        self.accessibility
    }

    pub fn paste_allowed(self) -> bool {
        self.accessibility && self.post_events
    }

    /// True when Accessibility trust flipped live in this process, while macOS
    /// WindowServer's per-PID `PostEvent` cache still reports `false` until relaunch.
    pub fn needs_relaunch_for_paste(self) -> bool {
        self.accessibility && !self.post_events
    }
}

/// Bounded follow-up schedule after `com.apple.accessibility.api` fires.
///
/// macOS TCC sometimes propagates `AXIsProcessTrusted()` ~100-300 ms after posting
/// the distributed notification. Scheduling two bounded follow-ups covers that lag
/// while returning the event loop to zero-wakeup `ControlFlow::Wait` immediately after.
#[derive(Clone, Debug, Default)]
pub struct PermissionRecheck {
    deadlines: VecDeque<Instant>,
}

impl PermissionRecheck {
    pub fn arm(&mut self, now: Instant) {
        self.deadlines.clear();
        for offset_ms in RECHECK_OFFSETS_MS {
            self.deadlines
                .push_back(now + Duration::from_millis(offset_ms));
        }
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.deadlines.front().copied()
    }

    pub fn poll_due(&mut self, now: Instant) -> bool {
        let mut fired = false;
        while self
            .deadlines
            .front()
            .is_some_and(|deadline| *deadline <= now)
        {
            self.deadlines.pop_front();
            fired = true;
        }
        fired
    }

    pub fn clear(&mut self) {
        self.deadlines.clear();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MicrophonePrompt {
    #[default]
    Available,
    Pending,
    Finished,
}

impl MicrophonePrompt {
    pub fn begin(&mut self, microphone: MicrophoneStatus) -> bool {
        if *self == Self::Available && microphone == MicrophoneStatus::NotDetermined {
            *self = Self::Pending;
            return true;
        }
        false
    }

    pub fn finish(&mut self) {
        *self = Self::Finished;
    }
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    static kAXTrustedCheckOptionPrompt: &'static CFString;
    fn AXIsProcessTrustedWithOptions(options: &CFDictionary<CFString, CFBoolean>) -> bool;
}

/// Prompt macOS to present the Accessibility trust sheet asynchronously.
/// Read actual trust separately via `PermissionsSnapshot::current()`.
pub fn request_accessibility() {
    let options = CFDictionary::from_slices(
        &[unsafe { kAXTrustedCheckOptionPrompt }],
        &[CFBoolean::new(true)],
    );
    unsafe { AXIsProcessTrustedWithOptions(&options) };
}

/// Trigger macOS's native microphone permission sheet and invoke `on_complete`
/// once the user responds.
pub fn request_microphone(on_complete: impl Fn() + Send + Sync + 'static) {
    let callback = block2::RcBlock::new(move |_| on_complete());
    unsafe {
        AVCaptureDevice::requestAccessForMediaType_completionHandler(
            AVMediaTypeAudio.expect("audio media type"),
            &callback,
        );
    }
}

fn open_system_settings_url(raw: &str) {
    objc2::rc::autoreleasepool(|_| {
        let s = NSString::from_str(raw);
        if let Some(url) = NSURL::URLWithString(&s) {
            NSWorkspace::sharedWorkspace().openURL(&url);
        }
    });
}

pub fn open_microphone_settings() {
    open_system_settings_url(MICROPHONE_SETTINGS_URL);
}

pub fn open_accessibility_settings() {
    open_system_settings_url(ACCESSIBILITY_SETTINGS_URL);
}

pub fn open_input_settings() {
    open_system_settings_url(INPUT_SETTINGS_URL);
}

pub fn reveal_path_in_finder(path: &Path) {
    objc2::rc::autoreleasepool(|_| {
        let url = if path.is_dir() {
            NSURL::from_directory_path(path)
        } else {
            NSURL::from_file_path(path)
        }
        .unwrap_or_else(|| NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy())));
        let urls = NSArray::from_slice(&[&*url]);
        NSWorkspace::sharedWorkspace().activateFileViewerSelectingURLs(&urls);
    });
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFNotificationCenterGetDistributedCenter() -> *mut c_void;
    fn CFNotificationCenterAddObserver(
        center: *mut c_void,
        observer: *const c_void,
        call_back: extern "C" fn(
            center: *mut c_void,
            observer: *mut c_void,
            name: *const c_void,
            object: *const c_void,
            user_info: *const c_void,
        ),
        name: *const CFString,
        object: *const c_void,
        suspension_behavior: isize,
    );
    fn CFNotificationCenterRemoveObserver(
        center: *mut c_void,
        observer: *const c_void,
        name: *const CFString,
        object: *const c_void,
    );
}

extern "C" fn distributed_notification_callback(
    _center: *mut c_void,
    observer: *mut c_void,
    _name: *const c_void,
    _object: *const c_void,
    _user_info: *const c_void,
) {
    if observer.is_null() {
        return;
    }
    // SAFETY: `observer` is the boxed closure allocated in `AccessibilityObserver::register_for_name`
    // and remains valid until `CFNotificationCenterRemoveObserver` completes in `Drop`.
    let callback = unsafe { &*(observer as *const Box<dyn Fn() + Send + Sync>) };
    callback();
}

/// Event-driven observer for macOS `com.apple.accessibility.api` distributed notifications.
///
/// Delivers immediately even while Nemo is a background menu-bar (`Accessory`) app and
/// unregisters cleanly on `Drop`. `CFNotificationCenterGetDistributedCenter` always
/// delivers on the main `CFRunLoop`, so registration requires [`MainThreadMarker`].
pub struct AccessibilityObserver {
    name: CFRetained<CFString>,
    callback: *mut Box<dyn Fn() + Send + Sync>,
    _main_thread: MainThreadMarker,
}

impl AccessibilityObserver {
    pub fn register(
        mtm: MainThreadMarker,
        on_change: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self> {
        Self::register_for_name(mtm, ACCESSIBILITY_CHANGED_NOTIFICATION, on_change)
    }

    pub fn register_for_name(
        mtm: MainThreadMarker,
        notification_name: &str,
        on_change: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self> {
        let center = unsafe { CFNotificationCenterGetDistributedCenter() };
        ensure!(
            !center.is_null(),
            "CFNotificationCenterGetDistributedCenter returned null"
        );
        let name = CFString::from_str(notification_name);
        let boxed: Box<Box<dyn Fn() + Send + Sync>> = Box::new(Box::new(on_change));
        let callback = Box::into_raw(boxed);
        // SAFETY: `center` is non-null, `name` is retained for the lifetime of `Self`,
        // and `callback` stays valid until `CFNotificationCenterRemoveObserver` in `Drop`.
        unsafe {
            CFNotificationCenterAddObserver(
                center,
                callback.cast(),
                distributed_notification_callback,
                &*name,
                std::ptr::null(),
                CF_NOTIFICATION_SUSPENSION_BEHAVIOR_DELIVER_IMMEDIATELY,
            );
        }
        Ok(Self {
            name,
            callback,
            _main_thread: mtm,
        })
    }
}

impl Drop for AccessibilityObserver {
    fn drop(&mut self) {
        // SAFETY: Unregister from CoreFoundation before freeing the boxed callback.
        unsafe {
            let center = CFNotificationCenterGetDistributedCenter();
            if !center.is_null() {
                CFNotificationCenterRemoveObserver(
                    center,
                    self.callback.cast(),
                    &*self.name,
                    std::ptr::null(),
                );
            }
            drop(Box::from_raw(self.callback));
        }
    }
}

/// Build the `/usr/bin/open -g -n` command that relaunches a packaged `.app` bundle
/// with a fresh PID, WindowServer connection, and Seatbelt lifecycle.
pub fn build_relaunch_command(app_bundle: &Path) -> Result<Command> {
    ensure!(
        app_bundle.extension().is_some_and(|ext| ext == "app") && app_bundle.is_dir(),
        "Relaunch requires a packaged .app bundle: {}",
        app_bundle.display()
    );
    let mut command = Command::new("/usr/bin/open");
    command.args(["-g", "-n"]);
    for name in RELAUNCH_ENV_VARS {
        if let Some(value) = std::env::var_os(name) {
            let mut assignment = std::ffi::OsString::from(name);
            assignment.push("=");
            assignment.push(value);
            command.arg("--env").arg(assignment);
        }
    }
    command.arg(app_bundle);
    Ok(command)
}

/// Launch a fresh instance of `app_bundle` via LaunchServices. Call only after
/// releasing `ControlServer` (`daemon.lock`) and shutting down workers.
pub fn relaunch_app(app_bundle: &Path) -> Result<()> {
    let mut command = build_relaunch_command(app_bundle)?;
    let status = command
        .status()
        .context("Failed to invoke /usr/bin/open to relaunch Nemo")?;
    ensure!(
        status.success(),
        "Relaunch via /usr/bin/open failed ({status})"
    );
    Ok(())
}

fn reopen_setup_marker(data_dir: &Path) -> PathBuf {
    crate::control::run_dir(data_dir).join("reopen-setup")
}

/// Record a single-use, short-lived hint so the relaunched app reopens Setup & Repair.
pub fn mark_reopen_setup(data_dir: &Path) {
    let marker = reopen_setup_marker(data_dir);
    let _ = create_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE);
}

/// Consume the single-use Setup & Repair reopen hint if it is still fresh.
pub fn take_reopen_setup(data_dir: &Path) -> bool {
    consume_ephemeral_dir(&reopen_setup_marker(data_dir), EPHEMERAL_REQUEST_MAX_AGE)
}

/// Non-default path overrides carried across a LaunchServices self-relaunch
/// (macOS strips `--env` and `--args` when `/usr/bin/open` is called inside Seatbelt).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelaunchHandoff {
    pub data_dir: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
}

fn relaunch_handoff_path() -> Result<PathBuf> {
    let exe = std::env::current_exe()?.metadata()?;
    Ok(darwin_user_temp_dir().join(format!("nemo-relaunch-{}-{}.json", exe.dev(), exe.ino())))
}

fn write_handoff_file(path: &Path, handoff: &RelaunchHandoff) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let _ = fs::remove_file(path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(&serde_json::to_vec(handoff)?)?;
    file.flush()?;
    Ok(())
}

fn consume_handoff_file(path: &Path, max_age: Duration) -> Option<RelaunchHandoff> {
    let meta = fs::symlink_metadata(path).ok()?;
    let valid_owner_and_mode = meta.file_type().is_file()
        && meta.uid() == unsafe { libc::geteuid() }
        && (meta.mode() & 0o077) == 0;
    let fresh = meta
        .modified()
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|age| age < max_age);
    let bytes = if valid_owner_and_mode && fresh {
        fs::read(path).ok()
    } else {
        None
    };
    let _ = fs::remove_file(path);
    serde_json::from_slice(&bytes?).ok()
}

/// Persist single-use `0600` non-default directory overrides for the relaunched process.
pub fn write_relaunch_handoff(handoff: &RelaunchHandoff) -> Result<()> {
    let path = relaunch_handoff_path()?;
    write_handoff_file(&path, handoff)
}

/// Remove any pending relaunch handoff file (used if `/usr/bin/open` fails).
pub fn clear_relaunch_handoff() {
    if let Ok(path) = relaunch_handoff_path() {
        let _ = fs::remove_file(path);
    }
}

/// Consume a fresh single-use relaunch handoff for this exact executable, if present.
pub fn take_relaunch_handoff() -> Option<RelaunchHandoff> {
    let path = relaunch_handoff_path().ok()?;
    consume_handoff_file(&path, EPHEMERAL_REQUEST_MAX_AGE)
}

fn darwin_user_temp_dir() -> PathBuf {
    let mut buf = vec![0u8; libc::PATH_MAX as usize];
    let len = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            buf.as_mut_ptr().cast::<libc::c_char>(),
            buf.len(),
        )
    };
    if len > 1 && len <= buf.len() {
        let path_str = String::from_utf8_lossy(&buf[..len - 1]);
        let candidate = PathBuf::from(path_str.as_ref());
        if candidate.is_dir() {
            return candidate;
        }
    }
    std::env::temp_dir()
}

// `tccutil` refuses Seatbelt-sandboxed callers. LaunchServices starts an
// unsandboxed confirmation instance of the exact same app executable, signaled
// by an empty, short-lived, single-use directory carrying no arguments or consent.
fn accessibility_repair_request_path() -> Result<PathBuf> {
    let exe = std::env::current_exe()?.metadata()?;
    Ok(darwin_user_temp_dir().join(format!("nemo-repair-{}-{}", exe.dev(), exe.ino())))
}

fn create_ephemeral_dir(path: &Path, max_age: Duration) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let fresh = path
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age < max_age);
        if fresh {
            return Ok(());
        }
        let _ = fs::remove_dir(path);
    }
    fs::create_dir(path)?;
    Ok(())
}

fn consume_ephemeral_dir(path: &Path, max_age: Duration) -> bool {
    let age = path
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
    fs::remove_dir(path).is_ok() && age.is_some_and(|elapsed| elapsed < max_age)
}

/// Request a fresh LaunchServices instance to confirm and execute `tccutil reset Accessibility`.
pub fn launch_accessibility_repair(app_bundle: &Path) -> Result<()> {
    ensure!(
        app_bundle.extension().is_some_and(|ext| ext == "app") && app_bundle.is_dir(),
        "Accessibility repair requires a packaged .app bundle: {}",
        app_bundle.display()
    );
    let request = accessibility_repair_request_path()?;
    create_ephemeral_dir(&request, EPHEMERAL_REQUEST_MAX_AGE)?;
    let status = Command::new("/usr/bin/open")
        .arg("-n")
        .arg(app_bundle)
        .status();
    if !status.is_ok_and(|s| s.success()) {
        let _ = fs::remove_dir(&request);
        anyhow::bail!("Could not launch Accessibility repair confirmation");
    }
    Ok(())
}

/// Return `true` iff a fresh single-use Accessibility repair request exists for this executable.
pub fn take_accessibility_repair_request() -> bool {
    accessibility_repair_request_path()
        .is_ok_and(|path| consume_ephemeral_dir(&path, EPHEMERAL_REQUEST_MAX_AGE))
}

fn show_reset_failure_alert(mtm: MainThreadMarker, reason: &str) {
    let alert = NSAlert::new(mtm);
    alert.setMessageText(&NSString::from_str("Accessibility was not reset"));
    alert.setInformativeText(&NSString::from_str(&format!(
        "{reason}\n\nSelect the old entry and click −. Drag the running app from Setup & Repair into Accessibility and turn it on. If settings are locked, contact your administrator."
    )));
    alert.runModal();
}

/// Execute the atomic unsandboxed Accessibility repair sequence:
/// 1. Clear stale TCC rows scoped to `bundle_id` (`tccutil reset Accessibility <bundle_id>`).
/// 2. Trigger `AXIsProcessTrustedWithOptions(kAXTrustedCheckOptionPrompt=true)` from this exact
///    executable so System Settings auto-populates a fresh Nemo row bound to the current build.
/// 3. Open System Settings -> Privacy & Security -> Accessibility.
fn execute_atomic_accessibility_repair(
    bundle_id: &str,
    reset: impl FnOnce(&str) -> Result<()>,
    prompt: impl FnOnce(),
    open_settings: impl FnOnce(),
) -> Result<()> {
    reset(bundle_id)?;
    prompt();
    open_settings();
    Ok(())
}

/// Standalone unsandboxed confirmation dialog invoked via LaunchServices before
/// the daemon binds sockets, opens audio, or enters Seatbelt confinement.
pub fn confirm_accessibility_reset(bundle_id: &str, app_name: &str) -> Result<()> {
    let exe = std::env::current_exe()?.canonicalize()?;
    ensure!(
        crate::paths::app_bundle_path(&exe).is_some(),
        "Open Accessibility repair from the installed app"
    );
    let mtm = MainThreadMarker::new().context("Accessibility repair must run on main thread")?;
    let app = NSApplication::sharedApplication(mtm);
    app.finishLaunching();
    app.activate();

    let alert = NSAlert::new(mtm);
    alert.setMessageText(&NSString::from_str(&format!(
        "Reset & Open Accessibility for {app_name}?"
    )));
    alert.setInformativeText(&NSString::from_str(&format!(
        "This clears stale Accessibility entries from older builds, registers this build of {app_name}, and opens System Settings so you can flip the toggle ON. Microphone access is unchanged."
    )));
    alert.addButtonWithTitle(&NSString::from_str("Reset & Open Accessibility"));
    alert.addButtonWithTitle(&NSString::from_str("Cancel"));
    if alert.runModal() != NSAlertFirstButtonReturn || crate::delivery::is_accessibility_trusted() {
        return Ok(());
    }
    let open_settings = || {
        let _ = Command::new("/usr/bin/open")
            .arg(ACCESSIBILITY_SETTINGS_URL)
            .status();
    };
    if let Err(err) = execute_atomic_accessibility_repair(
        bundle_id,
        reset_accessibility_for_bundle,
        request_accessibility,
        open_settings,
    ) {
        show_reset_failure_alert(mtm, &format!("{err:#}"));
        open_settings();
    }
    Ok(())
}

fn reset_accessibility_command(bundle_id: &str) -> Result<Command> {
    let trimmed = bundle_id.trim();
    ensure!(
        !trimmed.is_empty(),
        "Cannot reset Accessibility without a non-empty bundle identifier"
    );
    let mut command = Command::new("/usr/bin/tccutil");
    command.args(["reset", "Accessibility", trimmed]);
    Ok(command)
}

/// Reset macOS Accessibility TCC entries scoped strictly to `bundle_id`.
pub fn reset_accessibility_for_bundle(bundle_id: &str) -> Result<()> {
    let mut command = reset_accessibility_command(bundle_id)?;
    let output = command
        .output()
        .context("Failed to invoke /usr/bin/tccutil")?;
    ensure!(
        output.status.success(),
        "tccutil reset Accessibility failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_run_blocks_recording_hotkey_and_paste_until_granted() {
        let first = PermissionsSnapshot {
            accessibility: false,
            post_events: false,
            microphone: MicrophoneStatus::NotDetermined,
        };
        assert!(!first.recording_allowed());
        assert!(!first.hotkey_allowed());
        assert!(!first.paste_allowed());

        let mut prompt = MicrophonePrompt::default();
        assert_eq!(prompt, MicrophonePrompt::Available);
        assert!(prompt.begin(first.microphone));
        assert_eq!(prompt, MicrophonePrompt::Pending);
        assert!(!prompt.begin(first.microphone));
        prompt.finish();
        assert_eq!(prompt, MicrophonePrompt::Finished);
        assert!(!prompt.begin(first.microphone));
    }

    #[test]
    fn granted_permissions_unlock_recording_hotkey_and_paste() {
        let granted = PermissionsSnapshot {
            accessibility: true,
            post_events: true,
            microphone: MicrophoneStatus::Authorized,
        };
        assert!(granted.recording_allowed());
        assert!(granted.hotkey_allowed());
        assert!(granted.paste_allowed());
    }

    #[test]
    fn paste_requires_both_accessibility_and_post_events() {
        let ax_only = PermissionsSnapshot {
            accessibility: true,
            post_events: false,
            microphone: MicrophoneStatus::Authorized,
        };
        assert!(ax_only.recording_allowed());
        assert!(ax_only.hotkey_allowed());
        assert!(!ax_only.paste_allowed());
        assert!(ax_only.needs_relaunch_for_paste());

        let post_only = PermissionsSnapshot {
            accessibility: false,
            post_events: true,
            microphone: MicrophoneStatus::Authorized,
        };
        assert!(post_only.recording_allowed());
        assert!(!post_only.hotkey_allowed());
        assert!(!post_only.paste_allowed());
        assert!(!post_only.needs_relaunch_for_paste());

        let both = PermissionsSnapshot {
            accessibility: true,
            post_events: true,
            microphone: MicrophoneStatus::Authorized,
        };
        assert!(!both.needs_relaunch_for_paste());
    }

    #[test]
    fn denied_or_restricted_microphone_never_starts_prompt() {
        for status in [
            MicrophoneStatus::Denied,
            MicrophoneStatus::Restricted,
            MicrophoneStatus::Authorized,
        ] {
            let mut prompt = MicrophonePrompt::default();
            assert!(!prompt.begin(status));
            assert_eq!(prompt, MicrophonePrompt::Available);
        }

        for status in [MicrophoneStatus::Denied, MicrophoneStatus::Restricted] {
            let snap = PermissionsSnapshot {
                accessibility: true,
                post_events: true,
                microphone: status,
            };
            assert!(!snap.recording_allowed());
            assert!(snap.hotkey_allowed());
            assert!(snap.paste_allowed());
        }
    }

    #[test]
    fn microphone_status_serializes_as_snake_case() {
        assert_eq!(
            serde_json::to_string(&MicrophoneStatus::NotDetermined).unwrap(),
            "\"not_determined\""
        );
        assert_eq!(
            serde_json::to_string(&MicrophoneStatus::Authorized).unwrap(),
            "\"authorized\""
        );
        assert_eq!(
            serde_json::to_string(&MicrophoneStatus::Denied).unwrap(),
            "\"denied\""
        );
        assert_eq!(
            serde_json::to_string(&MicrophoneStatus::Restricted).unwrap(),
            "\"restricted\""
        );
    }

    #[test]
    fn accessibility_reset_rejects_empty_bundle_id_and_scopes_tccutil() {
        for bad in ["", "   ", "\t\n"] {
            assert!(reset_accessibility_command(bad).is_err());
        }
        let cmd = reset_accessibility_command("computer.nemo.dictate").unwrap();
        assert_eq!(cmd.get_program(), "/usr/bin/tccutil");
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            ["reset", "Accessibility", "computer.nemo.dictate"]
        );

        let steps = std::cell::RefCell::new(Vec::new());
        execute_atomic_accessibility_repair(
            "computer.nemo.dictate",
            |id| {
                steps.borrow_mut().push(format!("reset:{id}"));
                Ok(())
            },
            || steps.borrow_mut().push("prompt".into()),
            || steps.borrow_mut().push("open".into()),
        )
        .unwrap();
        assert_eq!(
            *steps.borrow(),
            vec!["reset:computer.nemo.dictate", "prompt", "open"]
        );

        let err_steps = std::cell::RefCell::new(Vec::new());
        let err = execute_atomic_accessibility_repair(
            "computer.nemo.dictate",
            |_| anyhow::bail!("tccutil denied"),
            || err_steps.borrow_mut().push("prompt"),
            || err_steps.borrow_mut().push("open"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("tccutil denied"));
        assert!(err_steps.borrow().is_empty());
    }

    #[test]
    fn permission_recheck_is_bounded_and_returns_to_idle() {
        let mut recheck = PermissionRecheck::default();
        assert!(recheck.next_deadline().is_none());

        let t0 = Instant::now();
        recheck.arm(t0);
        let d1 = recheck.next_deadline().unwrap();
        assert_eq!(d1, t0 + Duration::from_millis(250));
        assert!(!recheck.poll_due(t0 + Duration::from_millis(100)));
        assert!(recheck.poll_due(t0 + Duration::from_millis(250)));

        let d2 = recheck.next_deadline().unwrap();
        assert_eq!(d2, t0 + Duration::from_millis(1000));
        assert!(!recheck.poll_due(t0 + Duration::from_millis(999)));
        assert!(recheck.poll_due(t0 + Duration::from_millis(1000)));
        assert!(recheck.next_deadline().is_none());

        // Re-arming coalesces rather than growing unboundedly, and clear() cancels early.
        recheck.arm(t0);
        recheck.arm(t0 + Duration::from_millis(50));
        assert_eq!(
            recheck.next_deadline(),
            Some(t0 + Duration::from_millis(300))
        );
        recheck.clear();
        assert!(recheck.next_deadline().is_none());
    }

    #[test]
    fn relaunch_command_requires_app_bundle_and_uses_open_gn() {
        let tmp = tempfile::tempdir().unwrap();
        let not_bundle = tmp.path().join("nemo");
        fs::write(&not_bundle, b"bin").unwrap();
        assert!(build_relaunch_command(&not_bundle).is_err());

        let app = tmp.path().join("Nemo.app");
        fs::create_dir_all(&app).unwrap();
        let cmd = build_relaunch_command(&app).unwrap();
        assert_eq!(cmd.get_program(), "/usr/bin/open");
        let args: Vec<_> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args[0], "-g");
        assert_eq!(args[1], "-n");
        assert_eq!(args.last().unwrap(), &app.to_string_lossy());
    }

    #[test]
    fn ephemeral_requests_and_reopen_setup_are_single_use_and_expire() {
        let tmp = tempfile::tempdir().unwrap();
        let marker = tmp.path().join("repair");
        assert!(!consume_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE));

        create_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE).unwrap();
        assert!(consume_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE));
        assert!(!consume_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE));

        // Expired marker is rejected and removed.
        create_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE).unwrap();
        fs::File::open(&marker)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert!(!consume_ephemeral_dir(&marker, EPHEMERAL_REQUEST_MAX_AGE));
        assert!(!marker.exists());

        // Setup reopen marker round-trip.
        assert!(!take_reopen_setup(tmp.path()));
        mark_reopen_setup(tmp.path());
        assert!(take_reopen_setup(tmp.path()));
        assert!(!take_reopen_setup(tmp.path()));

        // Relaunch handoff file is 0600, single-use, and expires cleanly.
        let handoff_path = tmp.path().join("relaunch-handoff.json");
        let handoff = RelaunchHandoff {
            data_dir: Some(tmp.path().join("isolated-data")),
            model_dir: Some(tmp.path().join("isolated-model")),
        };
        write_handoff_file(&handoff_path, &handoff).unwrap();
        assert_eq!(fs::metadata(&handoff_path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(
            consume_handoff_file(&handoff_path, EPHEMERAL_REQUEST_MAX_AGE),
            Some(handoff.clone())
        );
        assert_eq!(
            consume_handoff_file(&handoff_path, EPHEMERAL_REQUEST_MAX_AGE),
            None
        );

        write_handoff_file(&handoff_path, &handoff).unwrap();
        fs::File::open(&handoff_path)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert_eq!(
            consume_handoff_file(&handoff_path, EPHEMERAL_REQUEST_MAX_AGE),
            None
        );
        assert!(!handoff_path.exists());
    }
}
