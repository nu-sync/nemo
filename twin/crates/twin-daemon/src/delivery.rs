//! Direct-from-worker clipboard and paste delivery.
//!
//! Runs directly on the persistent engine/delivery worker thread with ZERO AppKit
//! runloop bounces and ZERO ephemeral thread spawns.
//!
//! Safety invariants:
//! - Silence / empty / whitespace-only transcripts never touch clipboard or paste.
//! - Cancellation atomic is checked before clipboard write AND at the last instant
//!   before `CGEventPost(Cmd+V)` (`NoCanceledPaste`).
//! - Unchecked drafts are never passed to this module.
//! - Completed non-empty transcripts are retained in memory for `Copy Last Dictation`.

use crate::format::format_transcript;
use anyhow::{Result, bail, ensure};
use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
use objc2_foundation::NSString;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn CGPreflightPostEventAccess() -> bool;
    fn CGEventCreateKeyboardEvent(
        source: *const std::ffi::c_void,
        key: u16,
        down: bool,
    ) -> *mut std::ffi::c_void;
    fn CGEventSetFlags(event: *mut std::ffi::c_void, flags: u64);
    fn CGEventPost(tap: u32, event: *mut std::ffi::c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(value: *const std::ffi::c_void);
}

const KEYCODE_ANSI_V: u16 = 9;
const CG_EVENT_FLAG_COMMAND: u64 = 1 << 20;
const CG_HID_EVENT_TAP: u32 = 0;

/// Check macOS Accessibility trust.
pub fn is_accessibility_trusted() -> bool {
    unsafe { AXIsProcessTrusted() }
}

/// Check macOS synthetic event posting authorization.
pub fn can_post_events() -> bool {
    unsafe { CGPreflightPostEventAccess() }
}

/// Best-effort name of the currently frontmost macOS application (for post-dispatch telemetry).
pub fn frontmost_app_name() -> String {
    objc2::rc::autoreleasepool(|_| {
        objc2_app_kit::NSWorkspace::sharedWorkspace()
            .frontmostApplication()
            .and_then(|app| app.localizedName())
            .map(|name| name.to_string())
            .unwrap_or_else(|| "unknown".into())
    })
}

/// In-memory store for `Copy Last Dictation`.
#[derive(Clone, Default)]
pub struct LastDictation {
    inner: Arc<Mutex<Option<String>>>,
}

impl LastDictation {
    pub fn set(&self, text: impl Into<String>) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(text.into());
        }
    }

    pub fn get(&self) -> Option<String> {
        self.inner.lock().ok().and_then(|g| g.clone())
    }

    pub fn is_available(&self) -> bool {
        self.inner.lock().ok().is_some_and(|g| g.is_some())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryOutcome {
    /// Empty or whitespace-only transcript — clipboard and paste untouched.
    Empty,
    /// Canceled before touching clipboard — previous clipboard preserved.
    CanceledBeforeCopy,
    /// Copied to clipboard, then canceled right before `CGEventPost`.
    CanceledBeforePaste,
    /// Copied to clipboard in clipboard-only mode.
    CopiedOnly,
    /// Copied to clipboard, but macOS Accessibility/event-post trust was missing.
    CopiedAccessibilityMissing,
    /// Copied to clipboard and `Cmd+V` dispatched.
    Pasted,
}

impl DeliveryOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::CanceledBeforeCopy => "canceled_before_copy",
            Self::CanceledBeforePaste => "canceled_before_paste",
            Self::CopiedOnly => "copied_only",
            Self::CopiedAccessibilityMissing => "copied_accessibility_missing",
            Self::Pasted => "pasted",
        }
    }

    pub fn target_str(self) -> &'static str {
        match self {
            Self::Pasted => "frontmost_app",
            Self::CopiedOnly | Self::CopiedAccessibilityMissing => "clipboard",
            Self::Empty | Self::CanceledBeforeCopy | Self::CanceledBeforePaste => "none",
        }
    }
}

/// Abstraction over macOS pasteboard + `CGEventPost` so `--dry-run-delivery` and
/// integration tests can exercise the exact delivery path without touching the real
/// clipboard or keyboard stream.
pub trait DeliverySink: Send + Sync {
    fn copy_to_clipboard(&self, text: &str) -> Result<()>;
    fn can_paste(&self) -> bool;
    /// Post `Cmd+V` only if `!canceled.load(Ordering::Acquire)` right before commit.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if vetoed by `canceled`.
    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool>;
}

/// Real macOS delivery sink writing `NSPasteboard` and posting `CGEventPost(Cmd+V)`.
pub struct MacOsDeliverySink;

impl DeliverySink for MacOsDeliverySink {
    fn copy_to_clipboard(&self, text: &str) -> Result<()> {
        objc2::rc::autoreleasepool(|_| {
            let ns_text = NSString::from_str(text);
            let pb = NSPasteboard::generalPasteboard();
            pb.clearContents();
            ensure!(
                pb.setString_forType(&ns_text, unsafe { NSPasteboardTypeString }),
                "NSPasteboard setString_forType failed"
            );
            Ok(())
        })
    }

    fn can_paste(&self) -> bool {
        is_accessibility_trusted() && can_post_events()
    }

    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool> {
        unsafe {
            let down = CGEventCreateKeyboardEvent(std::ptr::null(), KEYCODE_ANSI_V, true);
            let up = CGEventCreateKeyboardEvent(std::ptr::null(), KEYCODE_ANSI_V, false);
            if down.is_null() || up.is_null() {
                if !down.is_null() {
                    CFRelease(down);
                }
                if !up.is_null() {
                    CFRelease(up);
                }
                bail!("macOS could not create Cmd+V CGEvent");
            }
            CGEventSetFlags(down, CG_EVENT_FLAG_COMMAND);
            CGEventSetFlags(up, CG_EVENT_FLAG_COMMAND);

            // Last-instant cancel check right before commit; once committed, always
            // post the matching key-up event.
            let commit = !canceled.load(Ordering::Acquire);
            if commit {
                CGEventPost(CG_HID_EVENT_TAP, down);
                CGEventPost(CG_HID_EVENT_TAP, up);
            }
            CFRelease(down);
            CFRelease(up);
            Ok(commit)
        }
    }
}

/// Dry-run delivery sink for `--dry-run-delivery` and tests (never touches system
/// clipboard or keyboard events).
#[derive(Default)]
pub struct DryRunDeliverySink {
    pub accessibility_trusted: AtomicBool,
    pub clipboard_history: Mutex<Vec<String>>,
    pub pasted_history: Mutex<Vec<String>>,
}

impl DryRunDeliverySink {
    pub fn new(accessibility_trusted: bool) -> Self {
        Self {
            accessibility_trusted: AtomicBool::new(accessibility_trusted),
            clipboard_history: Mutex::new(Vec::new()),
            pasted_history: Mutex::new(Vec::new()),
        }
    }

    pub fn copied(&self) -> Vec<String> {
        self.clipboard_history.lock().unwrap().clone()
    }

    pub fn pasted(&self) -> Vec<String> {
        self.pasted_history.lock().unwrap().clone()
    }
}

impl DeliverySink for DryRunDeliverySink {
    fn copy_to_clipboard(&self, text: &str) -> Result<()> {
        self.clipboard_history.lock().unwrap().push(text.to_owned());
        Ok(())
    }

    fn can_paste(&self) -> bool {
        self.accessibility_trusted.load(Ordering::Acquire)
    }

    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool> {
        if canceled.load(Ordering::Acquire) {
            return Ok(false);
        }
        let latest = self
            .clipboard_history
            .lock()
            .unwrap()
            .last()
            .cloned()
            .unwrap_or_default();
        self.pasted_history.lock().unwrap().push(latest);
        Ok(true)
    }
}

/// Format and deliver a finalized transcript directly from the worker thread.
pub fn deliver_transcript(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
) -> Result<DeliveryOutcome> {
    let trimmed = raw_text.trim();
    let formatted = format_transcript(trimmed, remove_trailing_period);
    if formatted.trim().is_empty() {
        return Ok(DeliveryOutcome::Empty);
    }

    if canceled.load(Ordering::Acquire) {
        return Ok(DeliveryOutcome::CanceledBeforeCopy);
    }

    sink.copy_to_clipboard(formatted)?;
    last_dictation.set(formatted);

    if !paste {
        return Ok(DeliveryOutcome::CopiedOnly);
    }
    if canceled.load(Ordering::Acquire) {
        return Ok(DeliveryOutcome::CanceledBeforePaste);
    }
    if !sink.can_paste() {
        return Ok(DeliveryOutcome::CopiedAccessibilityMissing);
    }

    if sink.post_paste(canceled)? {
        Ok(DeliveryOutcome::Pasted)
    } else {
        Ok(DeliveryOutcome::CanceledBeforePaste)
    }
}

/// Copy the most recent remembered dictation to clipboard without pasting.
pub fn copy_last_dictation(last: &LastDictation, sink: &dyn DeliverySink) -> Result<bool> {
    let Some(text) = last.get() else {
        return Ok(false);
    };
    sink.copy_to_clipboard(&text)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_copies_pastes_and_remembers_last_dictation() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        let canceled = AtomicBool::new(false);

        let out = deliver_transcript(
            "Move the review to Thursday at three.",
            true,
            true,
            &canceled,
            &sink,
            &last,
        )
        .unwrap();
        assert_eq!(out, DeliveryOutcome::Pasted);
        assert_eq!(sink.copied(), vec!["Move the review to Thursday at three"]);
        assert_eq!(sink.pasted(), vec!["Move the review to Thursday at three"]);
        assert_eq!(
            last.get().as_deref(),
            Some("Move the review to Thursday at three")
        );
    }

    #[test]
    fn empty_or_whitespace_never_touches_clipboard_or_last_dictation() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        last.set("Previous dictation");
        let canceled = AtomicBool::new(false);

        for raw in ["", "   ", ".", " . "] {
            let out = deliver_transcript(raw, true, true, &canceled, &sink, &last).unwrap();
            assert_eq!(out, DeliveryOutcome::Empty);
        }
        assert!(sink.copied().is_empty());
        assert!(sink.pasted().is_empty());
        assert_eq!(last.get().as_deref(), Some("Previous dictation"));
    }

    #[test]
    fn cancel_before_copy_preserves_clipboard_and_vetoes_paste() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        let canceled = AtomicBool::new(true);

        let out = deliver_transcript("Hello world.", true, true, &canceled, &sink, &last).unwrap();
        assert_eq!(out, DeliveryOutcome::CanceledBeforeCopy);
        assert!(sink.copied().is_empty());
        assert!(sink.pasted().is_empty());
        assert!(!last.is_available());
    }

    #[test]
    fn cancel_between_copy_and_paste_vetoes_cgevent_commit() {
        struct CancelDuringCopySink {
            flag: Arc<AtomicBool>,
            copied: Mutex<Vec<String>>,
            pasted: AtomicBool,
        }
        impl DeliverySink for CancelDuringCopySink {
            fn copy_to_clipboard(&self, text: &str) -> Result<()> {
                self.copied.lock().unwrap().push(text.to_owned());
                // Simulate Escape arriving right after clipboard write, before Cmd+V.
                self.flag.store(true, Ordering::Release);
                Ok(())
            }
            fn can_paste(&self) -> bool {
                true
            }
            fn post_paste(&self, canceled: &AtomicBool) -> Result<bool> {
                if canceled.load(Ordering::Acquire) {
                    return Ok(false);
                }
                self.pasted.store(true, Ordering::Release);
                Ok(true)
            }
        }

        let flag = Arc::new(AtomicBool::new(false));
        let sink = CancelDuringCopySink {
            flag: Arc::clone(&flag),
            copied: Mutex::new(Vec::new()),
            pasted: AtomicBool::new(false),
        };
        let last = LastDictation::default();
        let out = deliver_transcript("Important note.", true, true, &flag, &sink, &last).unwrap();
        assert_eq!(out, DeliveryOutcome::CanceledBeforePaste);
        assert!(!sink.pasted.load(Ordering::Acquire));
        assert_eq!(last.get().as_deref(), Some("Important note"));
    }

    #[test]
    fn missing_accessibility_copies_without_failing_or_pasting() {
        let sink = DryRunDeliverySink::new(false);
        let last = LastDictation::default();
        let canceled = AtomicBool::new(false);

        let out = deliver_transcript("Hello.", true, true, &canceled, &sink, &last).unwrap();
        assert_eq!(out, DeliveryOutcome::CopiedAccessibilityMissing);
        assert_eq!(sink.copied(), vec!["Hello"]);
        assert!(sink.pasted().is_empty());
        assert_eq!(last.get().as_deref(), Some("Hello"));
    }

    #[test]
    fn copy_last_dictation_recalls_memory_without_pasting() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        assert!(!copy_last_dictation(&last, &sink).unwrap());
        last.set("Remembered phrase");
        assert!(copy_last_dictation(&last, &sink).unwrap());
        assert_eq!(sink.copied(), vec!["Remembered phrase"]);
        assert!(sink.pasted().is_empty());
    }
}
