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
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::Instant,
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
const KEYCODE_RETURN: u16 = 36;
const CG_EVENT_FLAG_COMMAND: u64 = 1 << 20;
const CG_HID_EVENT_TAP: u32 = 0;
/// Short settle pause between `Cmd+V` and synthetic `Return` so the target app
/// commits the pasted text before receiving Enter.
const AUTO_SUBMIT_DELAY_MS: u64 = 25;

/// Process-wide cached `CGPreflightPostEventAccess()` trust state so the Stop-to-paste
/// critical path avoids synchronous `tccd` Mach IPC round-trips (0.3–80 ms) while still
/// checking `AXIsProcessTrusted()` (~0.5 µs) live on every paste and refreshing on `Prepare`.
/// `0` = unchecked, `1` = untrusted, `2` = trusted.
const TRUST_UNKNOWN: u8 = 0;
const TRUST_DENIED: u8 = 1;
const TRUST_GRANTED: u8 = 2;
static POST_EVENTS_TRUST_CACHE: AtomicU8 = AtomicU8::new(TRUST_UNKNOWN);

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
///
/// Tracks availability with a dedicated `AtomicBool` so UI/control queries
/// (`is_available()`) never contend on the text `Mutex`.
#[derive(Clone, Default)]
pub struct LastDictation {
    inner: Arc<Mutex<Option<String>>>,
    available: Arc<AtomicBool>,
}

impl LastDictation {
    pub fn set(&self, text: impl Into<String>) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(text.into());
            self.available.store(true, Ordering::Release);
        }
    }

    pub fn get(&self) -> Option<String> {
        self.inner.lock().ok().and_then(|g| g.clone())
    }

    pub fn is_available(&self) -> bool {
        self.available.load(Ordering::Acquire)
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
    /// Optional one-time startup warm-up executed off the Stop-to-paste critical path
    /// (must NEVER modify the user's clipboard or emit synthetic keyboard events).
    fn warm(&self) {}
    /// Optional off-critical-path refresh of OS paste authorization (called at dictation Start).
    fn refresh_paste_trust(&self) {}
    fn copy_to_clipboard(&self, text: &str) -> Result<()>;
    fn can_paste(&self) -> bool;
    /// Post `Cmd+V` only if `!canceled.load(Ordering::Acquire)` right before commit.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if vetoed by `canceled`.
    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool>;
    /// Post plain `Return` after paste for per-dictation auto-submit,
    /// unless `canceled` flips true before commit.
    fn post_submit(&self, _canceled: &AtomicBool) -> Result<bool> {
        Ok(false)
    }
}

/// Real macOS delivery sink writing `NSPasteboard` and posting `CGEventPost(Cmd+V)`.
pub struct MacOsDeliverySink;

impl DeliverySink for MacOsDeliverySink {
    fn warm(&self) {
        objc2::rc::autoreleasepool(|_| {
            // 1. Touch `generalPasteboard().changeCount()` read-only to establish the `pboard`
            //    XPC connection without ever reading or mutating clipboard contents.
            let _ = NSPasteboard::generalPasteboard().changeCount();
            // 2. Warm AppKit's pasteboard writer + UTType cache on an isolated throwaway
            //    private pasteboard so Dictation #1 avoids the ~1.5 ms first-write cold penalty.
            let scratch = NSPasteboard::pasteboardWithUniqueName();
            scratch.clearContents();
            let empty = NSString::from_str("");
            let _ = scratch.setString_forType(&empty, unsafe { NSPasteboardTypeString });
            unsafe {
                let _: () = objc2::msg_send![&*scratch, releaseGlobally];
            }
        });
        // 3. Warm CoreGraphics keyboard event creation (without posting any event).
        unsafe {
            let ev = CGEventCreateKeyboardEvent(std::ptr::null(), KEYCODE_ANSI_V, true);
            if !ev.is_null() {
                CFRelease(ev);
            }
        }
        // 4. Populate `CGPreflightPostEventAccess()` cache off the Stop critical path.
        self.refresh_paste_trust();
    }

    fn refresh_paste_trust(&self) {
        // `AXIsProcessTrusted()` is cached in-process (~0.5 µs). Only invoke synchronous
        // `tccd` Mach IPC (`CGPreflightPostEventAccess()`, 0.3–80 ms) when trust is not
        // yet cached `TRUST_GRANTED`, since WindowServer's per-PID `PostEvent` grant is
        // sticky until relaunch or Accessibility revocation.
        if !is_accessibility_trusted() {
            POST_EVENTS_TRUST_CACHE.store(TRUST_DENIED, Ordering::Release);
            return;
        }
        if POST_EVENTS_TRUST_CACHE.load(Ordering::Acquire) == TRUST_GRANTED {
            return;
        }
        let granted = can_post_events();
        POST_EVENTS_TRUST_CACHE.store(
            if granted { TRUST_GRANTED } else { TRUST_DENIED },
            Ordering::Release,
        );
    }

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
        // `AXIsProcessTrusted()` is cached in-process by macOS (~0.5 µs).
        if !is_accessibility_trusted() {
            POST_EVENTS_TRUST_CACHE.store(TRUST_DENIED, Ordering::Release);
            return false;
        }
        // Avoid synchronous `tccd` XPC (`CGPreflightPostEventAccess()`, 0.3–80 ms) on the
        // Stop-to-paste hot path once trust has been verified during warm-up / `Prepare`.
        if POST_EVENTS_TRUST_CACHE.load(Ordering::Acquire) == TRUST_GRANTED {
            return true;
        }
        let granted = can_post_events();
        POST_EVENTS_TRUST_CACHE.store(
            if granted { TRUST_GRANTED } else { TRUST_DENIED },
            Ordering::Release,
        );
        granted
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

    fn post_submit(&self, canceled: &AtomicBool) -> Result<bool> {
        // Wait briefly in small steps so `Cmd+V` lands before `Return` while still
        // allowing `Escape` to abort submission cleanly.
        let step = std::time::Duration::from_millis(5);
        let steps = AUTO_SUBMIT_DELAY_MS / 5;
        for _ in 0..steps {
            if canceled.load(Ordering::Acquire) {
                return Ok(false);
            }
            std::thread::sleep(step);
        }
        unsafe {
            let down = CGEventCreateKeyboardEvent(std::ptr::null(), KEYCODE_RETURN, true);
            let up = CGEventCreateKeyboardEvent(std::ptr::null(), KEYCODE_RETURN, false);
            if down.is_null() || up.is_null() {
                if !down.is_null() {
                    CFRelease(down);
                }
                if !up.is_null() {
                    CFRelease(up);
                }
                bail!("macOS could not create Return CGEvent");
            }
            // Explicitly clear modifier flags so Return is delivered cleanly even if
            // the user's finger is still lifting off Right Command/Option.
            CGEventSetFlags(down, 0);
            CGEventSetFlags(up, 0);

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
    pub submitted_history: Mutex<Vec<String>>,
}

impl DryRunDeliverySink {
    pub fn new(accessibility_trusted: bool) -> Self {
        Self {
            accessibility_trusted: AtomicBool::new(accessibility_trusted),
            clipboard_history: Mutex::new(Vec::new()),
            pasted_history: Mutex::new(Vec::new()),
            submitted_history: Mutex::new(Vec::new()),
        }
    }

    pub fn copied(&self) -> Vec<String> {
        self.clipboard_history.lock().unwrap().clone()
    }

    pub fn pasted(&self) -> Vec<String> {
        self.pasted_history.lock().unwrap().clone()
    }

    pub fn submitted(&self) -> Vec<String> {
        self.submitted_history.lock().unwrap().clone()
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

    fn post_submit(&self, canceled: &AtomicBool) -> Result<bool> {
        if canceled.load(Ordering::Acquire) {
            return Ok(false);
        }
        let latest = self
            .pasted_history
            .lock()
            .unwrap()
            .last()
            .cloned()
            .unwrap_or_default();
        self.submitted_history.lock().unwrap().push(latest);
        Ok(true)
    }
}

/// Per-stage timing breakdown for clipboard copy vs synthetic paste dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeliveryReport {
    pub outcome: DeliveryOutcome,
    pub clipboard_ms: f64,
    pub paste_ms: f64,
}

/// Format and deliver a finalized transcript directly from the worker thread, returning
/// both the outcome and separated clipboard vs `CGEventPost` timings.
pub fn deliver_transcript_timed(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
) -> Result<DeliveryReport> {
    let trimmed = raw_text.trim();
    let formatted = format_transcript(trimmed, remove_trailing_period);
    if formatted.trim().is_empty() {
        return Ok(DeliveryReport {
            outcome: DeliveryOutcome::Empty,
            clipboard_ms: 0.0,
            paste_ms: 0.0,
        });
    }

    if canceled.load(Ordering::Acquire) {
        return Ok(DeliveryReport {
            outcome: DeliveryOutcome::CanceledBeforeCopy,
            clipboard_ms: 0.0,
            paste_ms: 0.0,
        });
    }

    let copy_started = Instant::now();
    sink.copy_to_clipboard(formatted)?;
    let clipboard_ms = copy_started.elapsed().as_secs_f64() * 1000.0;

    if !paste {
        last_dictation.set(formatted);
        return Ok(DeliveryReport {
            outcome: DeliveryOutcome::CopiedOnly,
            clipboard_ms,
            paste_ms: 0.0,
        });
    }
    if canceled.load(Ordering::Acquire) {
        last_dictation.set(formatted);
        return Ok(DeliveryReport {
            outcome: DeliveryOutcome::CanceledBeforePaste,
            clipboard_ms,
            paste_ms: 0.0,
        });
    }
    let paste_started = Instant::now();
    if !sink.can_paste() {
        let paste_ms = paste_started.elapsed().as_secs_f64() * 1000.0;
        last_dictation.set(formatted);
        return Ok(DeliveryReport {
            outcome: DeliveryOutcome::CopiedAccessibilityMissing,
            clipboard_ms,
            paste_ms,
        });
    }

    // Dispatch `Cmd+V` BEFORE updating `last_dictation` so neither `String` allocation
    // nor `Mutex` acquisition sits between clipboard copy and `CGEventPost`, while still
    // recording `last_dictation` even if `post_paste` returns an error (dictation-spec.md).
    let paste_res = sink.post_paste(canceled);
    let paste_ms = paste_started.elapsed().as_secs_f64() * 1000.0;
    last_dictation.set(formatted);
    let posted = paste_res?;
    Ok(DeliveryReport {
        outcome: if posted {
            DeliveryOutcome::Pasted
        } else {
            DeliveryOutcome::CanceledBeforePaste
        },
        clipboard_ms,
        paste_ms,
    })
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
    deliver_transcript_timed(
        raw_text,
        remove_trailing_period,
        paste,
        canceled,
        sink,
        last_dictation,
    )
    .map(|report| report.outcome)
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

    #[test]
    fn last_dictation_is_available_is_lock_free_and_updates_after_post_paste() {
        let last = LastDictation::default();
        assert!(!last.is_available());

        // Hold the internal text mutex on the current thread while calling `is_available()`:
        // if `is_available()` tried to lock `inner`, this would deadlock immediately.
        let guard = last.inner.lock().unwrap();
        assert!(!last.is_available());
        drop(guard);

        last.set("First phrase");
        let guard = last.inner.lock().unwrap();
        assert!(last.is_available());
        drop(guard);

        // Verify `post_paste` executes BEFORE `last_dictation.set` updates to the new transcript.
        struct OrderCheckSink {
            last: LastDictation,
            seen_before_paste: Mutex<Option<String>>,
        }
        impl DeliverySink for OrderCheckSink {
            fn copy_to_clipboard(&self, _text: &str) -> Result<()> {
                Ok(())
            }
            fn can_paste(&self) -> bool {
                true
            }
            fn post_paste(&self, _canceled: &AtomicBool) -> Result<bool> {
                *self.seen_before_paste.lock().unwrap() = self.last.get();
                Ok(true)
            }
        }

        let sink = OrderCheckSink {
            last: last.clone(),
            seen_before_paste: Mutex::new(None),
        };
        let canceled = AtomicBool::new(false);
        let report =
            deliver_transcript_timed("Second phrase.", true, true, &canceled, &sink, &last)
                .unwrap();
        assert_eq!(report.outcome, DeliveryOutcome::Pasted);
        assert_eq!(
            sink.seen_before_paste.lock().unwrap().as_deref(),
            Some("First phrase"),
            "last_dictation must be updated after post_paste so it never sits before Cmd+V"
        );
        assert_eq!(last.get().as_deref(), Some("Second phrase"));
        assert!(last.is_available());

        // Verify `post_paste` error still preserves the copied transcript in `last_dictation`.
        struct FailingPasteSink;
        impl DeliverySink for FailingPasteSink {
            fn copy_to_clipboard(&self, _text: &str) -> Result<()> {
                Ok(())
            }
            fn can_paste(&self) -> bool {
                true
            }
            fn post_paste(&self, _canceled: &AtomicBool) -> Result<bool> {
                bail!("synthetic CGEventPost failure")
            }
        }
        let err = deliver_transcript_timed(
            "Third phrase.",
            true,
            true,
            &canceled,
            &FailingPasteSink,
            &last,
        )
        .unwrap_err();
        assert!(err.to_string().contains("synthetic CGEventPost failure"));
        assert_eq!(last.get().as_deref(), Some("Third phrase"));
        assert!(last.is_available());
    }

    #[test]
    fn dry_run_sink_records_auto_submit_and_respects_cancel() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        let canceled = AtomicBool::new(false);

        let report =
            deliver_transcript_timed("Send this.", true, true, &canceled, &sink, &last).unwrap();
        assert_eq!(report.outcome, DeliveryOutcome::Pasted);
        assert!(sink.post_submit(&canceled).unwrap());
        assert_eq!(sink.submitted(), vec!["Send this"]);

        // Canceled before submit -> suppressed cleanly.
        let canceled_late = AtomicBool::new(true);
        assert!(!sink.post_submit(&canceled_late).unwrap());
        assert_eq!(sink.submitted(), vec!["Send this"]);
    }
}
