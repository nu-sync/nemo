use crate::shortcut::Shortcut;
use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
use objc2_core_foundation::{CFBoolean, CFDictionary, CFString};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Microphone {
    NotDetermined,
    Authorized,
    Denied,
    Restricted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Snapshot {
    pub accessibility: bool,
    pub microphone: Microphone,
}

impl Snapshot {
    pub fn current() -> Self {
        let status = unsafe {
            AVCaptureDevice::authorizationStatusForMediaType(
                AVMediaTypeAudio.expect("audio media type"),
            )
        };
        let microphone = match status {
            AVAuthorizationStatus::Authorized => Microphone::Authorized,
            AVAuthorizationStatus::NotDetermined => Microphone::NotDetermined,
            AVAuthorizationStatus::Denied => Microphone::Denied,
            _ => Microphone::Restricted,
        };
        Self {
            accessibility: crate::output::trusted(),
            microphone,
        }
    }

    pub fn shortcut_allowed(self, shortcut: &Shortcut) -> bool {
        !matches!(shortcut, Shortcut::RightOption) || self.accessibility
    }

    pub fn recording_allowed(self) -> bool {
        self.microphone == Microphone::Authorized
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
    pub fn begin(&mut self, microphone: Microphone) -> bool {
        if *self == Self::Available && microphone == Microphone::NotDetermined {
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

pub fn request_accessibility() {
    // The system presents its prompt asynchronously. Read actual trust separately.
    let options = CFDictionary::from_slices(
        &[unsafe { kAXTrustedCheckOptionPrompt }],
        &[CFBoolean::new(true)],
    );
    unsafe { AXIsProcessTrustedWithOptions(&options) };
}

pub fn request_microphone(on_complete: impl Fn() + Send + Sync + 'static) {
    let callback = block2::RcBlock::new(move |_| on_complete());
    unsafe {
        AVCaptureDevice::requestAccessForMediaType_completionHandler(
            AVMediaTypeAudio.expect("audio media type"),
            &callback,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_run_requests_permission_before_opening_the_microphone() {
        let first = Snapshot {
            accessibility: false,
            microphone: Microphone::NotDetermined,
        };
        assert!(!first.shortcut_allowed(&Shortcut::RightOption));
        assert!(!first.recording_allowed());
        let mut prompt = MicrophonePrompt::default();
        assert!(prompt.begin(first.microphone));
        assert!(!prompt.begin(first.microphone));
        prompt.finish();
        assert!(!prompt.begin(first.microphone));
    }
    #[test]
    fn granting_accessibility_enables_the_shortcut() {
        let granted = Snapshot {
            accessibility: true,
            microphone: Microphone::Authorized,
        };
        assert!(granted.shortcut_allowed(&Shortcut::RightOption));
        assert!(granted.recording_allowed());
    }
    #[test]
    fn revoked_microphone_access_blocks_capture_but_not_settings_or_shortcuts() {
        for microphone in [Microphone::Denied, Microphone::Restricted] {
            let permissions = Snapshot {
                accessibility: true,
                microphone,
            };
            assert!(!permissions.recording_allowed());
            assert!(!MicrophonePrompt::default().begin(microphone));
            assert!(permissions.shortcut_allowed(&Shortcut::RightOption));
        }
    }
    #[test]
    fn combinations_remain_available_for_clipboard_only_use() {
        let permissions = Snapshot {
            accessibility: false,
            microphone: Microphone::Authorized,
        };
        let key = "Control+Shift+Space".parse().unwrap();
        assert!(permissions.shortcut_allowed(&key));
    }
}
