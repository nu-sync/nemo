//! Direct-from-worker clipboard and paste delivery.
//!
//! Runs directly on the persistent engine/delivery worker thread with ZERO AppKit
//! runloop bounces and ZERO ephemeral thread spawns.
//!
//! Safety invariants:
//! - Silence / empty / whitespace-only transcripts never touch clipboard or paste.
//! - Cancellation atomic is checked before clipboard write AND at the last instant
//!   before `CGEventPostToPid(Cmd+V)` (`NoCanceledPaste`).
//! - Unchecked drafts are never passed to this module.
//! - Completed non-empty transcripts are retained in memory for `Copy Last Dictation`.

mod destination;
pub use destination::DeliveryTarget;

use crate::format::format_transcript;
use anyhow::{Context, Result, bail, ensure};
use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};
use objc2_foundation::{NSArray, NSString};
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
    fn CGEventPostToPid(pid: i32, event: *mut std::ffi::c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(value: *const std::ffi::c_void);
}

const KEYCODE_ANSI_V: u16 = 9;
const KEYCODE_RETURN: u16 = 36;
const CG_EVENT_FLAG_COMMAND: u64 = 1 << 20;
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

/// Standalone verification probe only. Never include a destination name in telemetry.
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
    /// A changed or unavailable destination stopped automatic delivery.
    CopiedTargetChanged,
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
            Self::CopiedTargetChanged => "copied_target_changed",
            Self::Pasted => "pasted",
        }
    }

    pub fn target_str(self) -> &'static str {
        match self {
            Self::Pasted => "frontmost_app",
            Self::CopiedOnly | Self::CopiedAccessibilityMissing | Self::CopiedTargetChanged => {
                "clipboard"
            }
            Self::Empty | Self::CanceledBeforeCopy | Self::CanceledBeforePaste => "none",
        }
    }
}

/// The macOS sink supplies its pasteboard generation so we can detect a
/// concurrent writer without reading clipboard contents.
pub struct ClipboardWrite(Option<isize>);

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
    fn write_for_delivery(&self, text: &str) -> Result<ClipboardWrite> {
        self.copy_to_clipboard(text)?;
        Ok(ClipboardWrite(None))
    }
    fn can_paste(&self) -> bool;
    /// Post `Cmd+V` only if `!canceled.load(Ordering::Acquire)` right before commit.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if vetoed by `canceled`.
    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool>;
    /// Simulated submission only. The real sink has no unguarded Return path.
    fn post_submit(&self, _canceled: &AtomicBool) -> Result<bool> {
        Ok(false)
    }
}

/// Real macOS delivery sink writing `NSPasteboard` and posting `CGEventPostToPid(Cmd+V)`.
pub struct MacOsDeliverySink;

fn write_string(pasteboard: &NSPasteboard, text: &NSString) -> Result<ClipboardWrite> {
    // Claim this type explicitly so the returned generation belongs to this
    // write even if another process replaces the clipboard before we can query
    // changeCount. Never read the user's clipboard.
    let kind = unsafe { NSPasteboardTypeString };
    let types = NSArray::from_slice(&[kind]);
    // SAFETY: nil owner is valid when we provide the data immediately.
    let generation = unsafe { pasteboard.declareTypes_owner(&types, None) };
    ensure!(
        pasteboard.setString_forType(text, kind),
        "NSPasteboard setString_forType failed"
    );
    Ok(ClipboardWrite(Some(generation)))
}

impl DeliverySink for MacOsDeliverySink {
    fn warm(&self) {
        objc2::rc::autoreleasepool(|_| {
            // 1. Touch `generalPasteboard().changeCount()` read-only to establish the `pboard`
            //    XPC connection without ever reading or mutating clipboard contents.
            let _ = NSPasteboard::generalPasteboard().changeCount();
            // 2. Warm AppKit's pasteboard writer + UTType cache on an isolated throwaway
            //    private pasteboard so Dictation #1 avoids the ~1.5 ms first-write cold penalty.
            let scratch = NSPasteboard::pasteboardWithUniqueName();
            let _ = write_string(&scratch, &NSString::from_str(""));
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
        self.write_for_delivery(text).map(|_| ())
    }

    fn write_for_delivery(&self, text: &str) -> Result<ClipboardWrite> {
        objc2::rc::autoreleasepool(|_| {
            write_string(
                &NSPasteboard::generalPasteboard(),
                &NSString::from_str(text),
            )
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
        // Standalone immediate paste for the isolated verification probe.
        // The dictation path always uses the target bound at Stop.
        let Some(pid) = destination::frontmost_pid() else {
            return Ok(false);
        };
        post_key_pair(pid, KEYCODE_ANSI_V, CG_EVENT_FLAG_COMMAND, canceled, || {
            destination::frontmost_pid() == Some(pid)
        })
    }
}

fn post_key_pair(
    pid: i32,
    key: u16,
    flags: u64,
    canceled: &AtomicBool,
    still_valid: impl FnOnce() -> bool,
) -> Result<bool> {
    // SAFETY: the two +1 CGEvent objects are released on every path. Targeting
    // the PID also prevents the key-up leaking to another app during a switch.
    unsafe {
        let down = CGEventCreateKeyboardEvent(std::ptr::null(), key, true);
        let up = CGEventCreateKeyboardEvent(std::ptr::null(), key, false);
        if down.is_null() || up.is_null() {
            if !down.is_null() {
                CFRelease(down);
            }
            if !up.is_null() {
                CFRelease(up);
            }
            bail!("macOS could not create a keyboard event");
        }
        CGEventSetFlags(down, flags);
        CGEventSetFlags(up, flags);
        let commit = still_valid() && !canceled.load(Ordering::Acquire);
        if commit {
            CGEventPostToPid(pid, down);
            CGEventPostToPid(pid, up);
        }
        CFRelease(down);
        CFRelease(up);
        Ok(commit)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitOutcome {
    Submitted,
    Canceled,
    Changed,
    Unconfirmed,
    TimedOut,
    Failed,
}

impl SubmitOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Submitted => "submitted",
            Self::Canceled => "canceled",
            Self::Changed => "changed",
            Self::Unconfirmed => "unconfirmed",
            Self::TimedOut => "timed_out",
            Self::Failed => "failed",
        }
    }
}

enum PendingSubmit {
    Simulated,
    Real(destination::Confirmation, Instant),
}

/// Per-stage timings end at paste dispatch. A pending submission is single-use
/// and may hold private text, so never include it in debug output or telemetry.
pub struct DeliveryReport {
    pub outcome: DeliveryOutcome,
    pub clipboard_ms: f64,
    pub paste_ms: f64,
    pub(crate) formatted_at: Instant,
    pub(crate) completed_at: Instant,
    pending: Option<PendingSubmit>,
}

impl std::fmt::Debug for DeliveryReport {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("DeliveryReport")
            .field("outcome", &self.outcome)
            .field("clipboard_ms", &self.clipboard_ms)
            .field("paste_ms", &self.paste_ms)
            .finish_non_exhaustive()
    }
}

impl DeliveryReport {
    fn new(outcome: DeliveryOutcome) -> Self {
        Self {
            outcome,
            clipboard_ms: 0.0,
            paste_ms: 0.0,
            formatted_at: Instant::now(),
            completed_at: Instant::now(),
            pending: None,
        }
    }

    /// Call on the worker only, after capturing the Stop-to-dispatch clock.
    pub fn submit_if_confirmed(
        &mut self,
        sink: &dyn DeliverySink,
        canceled: &AtomicBool,
    ) -> SubmitOutcome {
        match self.pending.take() {
            Some(PendingSubmit::Real(confirmation, posted_at)) => {
                confirmation.submit(canceled, posted_at)
            }
            Some(PendingSubmit::Simulated) => match sink.post_submit(canceled) {
                Ok(true) => SubmitOutcome::Submitted,
                Ok(false) if canceled.load(Ordering::Acquire) => SubmitOutcome::Canceled,
                Ok(false) => SubmitOutcome::Unconfirmed,
                Err(_) => SubmitOutcome::Failed,
            },
            None => SubmitOutcome::Unconfirmed,
        }
    }
}

/// Immediate delivery for callers without a Stop event, including the standalone
/// verification probe. Daemon dictations must use `deliver_transcript_to`.
pub fn deliver_transcript_timed(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
) -> Result<DeliveryReport> {
    deliver(
        raw_text,
        remove_trailing_period,
        paste,
        canceled,
        sink,
        last_dictation,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn deliver_transcript_to(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
    target: &DeliveryTarget,
    auto_submit: bool,
) -> Result<DeliveryReport> {
    deliver(
        raw_text,
        remove_trailing_period,
        paste,
        canceled,
        sink,
        last_dictation,
        Some((target, auto_submit)),
    )
}

fn deliver(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
    intent: Option<(&DeliveryTarget, bool)>,
) -> Result<DeliveryReport> {
    let formatted = format_transcript(raw_text.trim(), remove_trailing_period);
    if formatted.trim().is_empty() {
        return Ok(DeliveryReport::new(DeliveryOutcome::Empty));
    }
    if canceled.load(Ordering::Acquire) || intent.is_some_and(|(target, _)| !target.valid()) {
        return Ok(DeliveryReport::new(DeliveryOutcome::CanceledBeforeCopy));
    }

    let mut report = DeliveryReport::new(DeliveryOutcome::CopiedOnly);
    let copy_started = report.formatted_at;
    let receipt = match sink.write_for_delivery(formatted) {
        Ok(receipt) => receipt,
        Err(error) => {
            last_dictation.set(formatted);
            return Err(error).context("Couldn’t copy. Try Copy Last Dictation.");
        }
    };
    report.clipboard_ms = copy_started.elapsed().as_secs_f64() * 1000.0;
    // Store recovery after dispatch so its allocation and lock stay off the
    // hot path. Do this even if the OS refuses to construct the event.
    let result = if !paste {
        Ok(DeliveryOutcome::CopiedOnly)
    } else if canceled.load(Ordering::Acquire) {
        Ok(DeliveryOutcome::CanceledBeforePaste)
    } else {
        let paste_started = Instant::now();
        let result = if !sink.can_paste() {
            Ok(DeliveryOutcome::CopiedAccessibilityMissing)
        } else if intent.is_some_and(|(target, _)| !target.valid()) {
            Ok(DeliveryOutcome::CopiedTargetChanged)
        } else if let ClipboardWrite(Some(generation)) = receipt {
            let immediate;
            let (target, submit) = match intent {
                Some(intent) => intent,
                None => {
                    immediate = DeliveryTarget::capture();
                    (&immediate, false)
                }
            };
            target
                .paste(canceled, formatted, submit, generation)
                .map(|(outcome, confirmation)| {
                    report.pending =
                        confirmation.map(|guard| PendingSubmit::Real(guard, Instant::now()));
                    outcome
                })
        } else {
            sink.post_paste(canceled).map(|posted| {
                if posted {
                    if intent.is_some_and(|(target, submit)| submit && !target.is_setup()) {
                        report.pending = Some(PendingSubmit::Simulated);
                    }
                    DeliveryOutcome::Pasted
                } else {
                    DeliveryOutcome::CanceledBeforePaste
                }
            })
        };
        report.paste_ms = paste_started.elapsed().as_secs_f64() * 1000.0;
        result
    };
    report.completed_at = Instant::now();
    last_dictation.set(formatted);
    report.outcome = result?;
    Ok(report)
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
    fn copy_error_retains_latest_formatted_result_for_manual_recovery() {
        struct BrokenClipboard;
        impl DeliverySink for BrokenClipboard {
            fn copy_to_clipboard(&self, _: &str) -> Result<()> {
                bail!("unavailable")
            }
            fn can_paste(&self) -> bool {
                panic!("copy failed")
            }
            fn post_paste(&self, _: &AtomicBool) -> Result<bool> {
                panic!("copy failed")
            }
        }
        let last = LastDictation::default();
        last.set("earlier");
        let canceled = AtomicBool::new(false);
        let err = deliver_transcript(" latest. ", true, true, &canceled, &BrokenClipboard, &last)
            .unwrap_err();
        assert!(err.to_string().contains("Copy Last Dictation"));
        assert!(!err.to_string().contains("latest"));
        let sink = DryRunDeliverySink::new(true);
        assert!(copy_last_dictation(&last, &sink).unwrap());
        assert_eq!(sink.copied(), ["latest"]);
        assert!(sink.pasted().is_empty());
    }

    #[test]
    fn setup_uses_its_own_recovery_and_can_never_submit_or_paste_after_focus_loss() {
        let sink = DryRunDeliverySink::new(true);
        let canceled = AtomicBool::new(false);
        let focused = Arc::new(AtomicBool::new(true));
        let target = DeliveryTarget::setup(Arc::clone(&focused));
        let expected = LastDictation::default();
        for (focus, outcome) in [
            (true, DeliveryOutcome::Pasted),
            (false, DeliveryOutcome::CanceledBeforeCopy),
        ] {
            focused.store(focus, Ordering::Release);
            let mut report = deliver_transcript_to(
                "Test.", true, true, &canceled, &sink, &expected, &target, true,
            )
            .unwrap();
            assert_eq!(report.outcome, outcome);
            assert_eq!(
                report.submit_if_confirmed(&sink, &canceled),
                SubmitOutcome::Unconfirmed
            );
        }
        assert_eq!(expected.get().as_deref(), Some("Test"));
        assert_eq!(sink.copied(), ["Test"]);
        assert_eq!(sink.pasted(), ["Test"]);
        assert!(sink.submitted().is_empty());
    }

    #[test]
    fn submit_is_opt_in_and_single_use_after_paste_only() {
        let sink = DryRunDeliverySink::new(true);
        let last = LastDictation::default();
        let target = DeliveryTarget::default();
        for (paste, submit, cancel, outcome) in [
            (false, true, false, SubmitOutcome::Unconfirmed),
            (true, false, false, SubmitOutcome::Unconfirmed),
            (true, true, true, SubmitOutcome::Canceled),
            (true, true, false, SubmitOutcome::Submitted),
        ] {
            let canceled = AtomicBool::new(false);
            let mut report = deliver_transcript_to(
                "Send this.",
                true,
                paste,
                &canceled,
                &sink,
                &last,
                &target,
                submit,
            )
            .unwrap();
            canceled.store(cancel, Ordering::Release);
            assert_eq!(report.submit_if_confirmed(&sink, &canceled), outcome);
            assert_eq!(
                report.submit_if_confirmed(&sink, &canceled),
                SubmitOutcome::Unconfirmed
            );
            assert!(!format!("{report:?}").contains("Send this"));
        }
        assert_eq!(sink.submitted(), ["Send this"]);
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
