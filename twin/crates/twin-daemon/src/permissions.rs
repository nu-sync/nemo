//! macOS permission queries, prompt helpers, System Settings deep links,
//! Finder reveal, and scoped TCC Accessibility reset.

use anyhow::{Context, Result, ensure};
use objc2_app_kit::NSWorkspace;
use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
use objc2_core_foundation::{CFBoolean, CFDictionary, CFString};
use objc2_foundation::{NSArray, NSString, NSURL};
use serde::{Deserialize, Serialize};
use std::{path::Path, process::Command};

pub const MICROPHONE_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
pub const ACCESSIBILITY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
pub const INPUT_SETTINGS_URL: &str = "x-apple.systempreferences:com.apple.preference.sound?input";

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

        let post_only = PermissionsSnapshot {
            accessibility: false,
            post_events: true,
            microphone: MicrophoneStatus::Authorized,
        };
        assert!(post_only.recording_allowed());
        assert!(!post_only.hotkey_allowed());
        assert!(!post_only.paste_allowed());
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
        let cmd = reset_accessibility_command("com.nemo.twin").unwrap();
        assert_eq!(cmd.get_program(), "/usr/bin/tccutil");
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            ["reset", "Accessibility", "com.nemo.twin"]
        );
    }
}
