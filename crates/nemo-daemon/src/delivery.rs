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
//! - An automatic `Cmd+V` into an editor borrows the clipboard only briefly. The previous
//!   contents are snapshotted off the Stop path and restored ~150 ms after the paste,
//!   but only if nothing else has written to the clipboard in the meantime.
//! - Cursor-aware spacing and casing use a content-free `CursorContext`. Neither the
//!   surrounding text nor the clipboard contents are ever logged or persisted.

mod clips;
mod destination;
pub use destination::DeliveryTarget;

use crate::{
    audio_clip::AudioClip,
    format::{format_transcript, format_transcript_with_context},
    session::{Output, Session},
};
use anyhow::{Context, Result, bail, ensure};
use dispatch2::{DispatchQoS, DispatchQueue, DispatchTime, GlobalQueueIdentifier};
use objc2::{
    msg_send,
    rc::Retained,
    runtime::{AnyClass, AnyObject},
};
use objc2_app_kit::{NSPasteboard, NSPasteboardTypeFileURL, NSPasteboardTypeString};
use objc2_foundation::{NSArray, NSData, NSString, NSURL, ns_string};
use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::{Duration, Instant},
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
#[derive(Clone, Copy, Debug)]
pub struct ClipboardWrite(Option<isize>);

/// Larger clipboards are never snapshotted, so a huge media copy cannot stall delivery.
pub const SNAPSHOT_LIMIT_BYTES: usize = 16 * 1024 * 1024;
/// Time for the receiving app to read the dictation before the previous clipboard returns.
const RESTORE_DELAY: Duration = Duration::from_millis(150);

fn concealed_type() -> &'static NSString {
    ns_string!("org.nspasteboard.ConcealedType")
}

/// Every item and type the user had on the clipboard before an automatic paste.
///
/// Held in memory only, for a few hundred milliseconds. It is never logged,
/// persisted or sent anywhere, and `Debug` reveals only counts.
#[derive(Clone, PartialEq, Eq)]
pub struct ClipboardSnapshot {
    change_count: isize,
    items: Vec<Vec<(String, Vec<u8>)>>,
}

impl fmt::Debug for ClipboardSnapshot {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("ClipboardSnapshot")
            .field("items", &self.items.len())
            .finish_non_exhaustive()
    }
}

impl ClipboardSnapshot {
    /// Copy every item. Runs on a background queue at Stop, never on the paste path.
    ///
    /// Returns `None` when the contents are too large, were changing while read,
    /// or are marked concealed or transient. Concealed items (password managers)
    /// are never copied, because restoring one would stop the manager from
    /// clearing it on schedule.
    pub(crate) fn capture(board: &NSPasteboard) -> Option<Self> {
        Self::capture_with_limit(board, SNAPSHOT_LIMIT_BYTES)
    }

    fn capture_with_limit(board: &NSPasteboard, limit: usize) -> Option<Self> {
        objc2::rc::autoreleasepool(|_| {
            let change_count = board.changeCount();
            // The typed `NSPasteboardItem` bindings are behind a Cargo feature this crate
            // does not enable, so talk to the items through plain Objective-C messages.
            // SAFETY: `pasteboardItems` returns an optional array of pasteboard items.
            let items: Option<Retained<NSArray<AnyObject>>> =
                unsafe { msg_send![board, pasteboardItems] };
            let items = items?;
            let mut total = 0usize;
            let mut captured = Vec::with_capacity(items.len());
            for item in items.iter() {
                let mut entries = Vec::new();
                // SAFETY: `types` returns an array of type identifier strings.
                let kinds: Option<Retained<NSArray<NSString>>> =
                    unsafe { msg_send![&*item, types] };
                let Some(kinds) = kinds else {
                    continue;
                };
                for kind in kinds.iter() {
                    if *kind == *concealed_type() || *kind == *transient_type() {
                        return None;
                    }
                    // SAFETY: `dataForType:` takes a type string and returns optional data.
                    let data: Option<Retained<NSData>> =
                        unsafe { msg_send![&*item, dataForType: &*kind] };
                    let Some(data) = data else {
                        continue;
                    };
                    total = total.checked_add(data.length())?;
                    if total > limit {
                        return None;
                    }
                    entries.push((kind.to_string(), data.to_vec()));
                }
                if !entries.is_empty() {
                    captured.push(entries);
                }
            }
            // Contents that changed while we read them are not a coherent snapshot.
            (board.changeCount() == change_count).then_some(Self {
                change_count,
                items: captured,
            })
        })
    }

    /// Our own write bumps the generation by exactly one. Anything else means
    /// another writer got in between, and the snapshot is stale.
    fn precedes(&self, generation: isize) -> bool {
        self.change_count.checked_add(1) == Some(generation)
    }

    /// Put the items back, but only if `generation` (our dictation write) is still
    /// the newest thing on the clipboard.
    fn restore(&self, board: &NSPasteboard, generation: isize) -> Restored {
        objc2::rc::autoreleasepool(|_| {
            let Some(class) = AnyClass::get(c"NSPasteboardItem") else {
                return Restored::Failed;
            };
            let items: Vec<Retained<AnyObject>> = self
                .items
                .iter()
                .map(|entries| {
                    // SAFETY: `new` returns an owned, empty NSPasteboardItem. Each
                    // `setData:forType:` takes data and a type string.
                    let item: Retained<AnyObject> = unsafe { msg_send![class, new] };
                    for (kind, bytes) in entries {
                        let _: bool = unsafe {
                            msg_send![
                                &*item,
                                setData: &*NSData::with_bytes(bytes),
                                forType: &*NSString::from_str(kind)
                            ]
                        };
                    }
                    item
                })
                .collect();
            // Check last, after the slow object construction, to keep the window small.
            if board.changeCount() != generation {
                return Restored::Superseded;
            }
            board.clearContents();
            let array = NSArray::from_retained_slice(&items);
            // SAFETY: NSPasteboardItem implements NSPasteboardWriting.
            let written: bool = unsafe { msg_send![board, writeObjects: &*array] };
            if items.is_empty() || written {
                Restored::Done
            } else {
                Restored::Failed
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Restored {
    Done,
    /// Something else wrote to the clipboard first. Leave it alone.
    Superseded,
    Failed,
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
    fn write_for_delivery(&self, text: &str, _automatic: bool) -> Result<ClipboardWrite> {
        self.copy_to_clipboard(text)?;
        Ok(ClipboardWrite(None))
    }
    /// After an automatic paste was dispatched, bring back the clipboard captured before
    /// it, provided the clipboard still holds the dictation (`generation`). Must not block.
    fn restore_clipboard(&self, _snapshot: ClipboardSnapshot, _generation: isize) {}
    fn can_paste(&self) -> bool;
    /// Post `Cmd+V` only if `!canceled.load(Ordering::Acquire)` right before commit.
    /// Returns `Ok(true)` if dispatched, `Ok(false)` if vetoed by `canceled`.
    fn post_paste(&self, canceled: &AtomicBool) -> Result<bool>;
    fn write_clip(
        &self,
        _clip: &AudioClip,
        _canceled: &AtomicBool,
    ) -> Result<Option<ClipboardWrite>> {
        bail!("This destination cannot copy audio")
    }
}

/// Real macOS delivery sink writing NSPasteboard and posting Cmd+V.
#[derive(Default)]
pub struct MacOsDeliverySink {
    data_override: Option<PathBuf>,
}

impl MacOsDeliverySink {
    pub fn new(data_override: Option<&Path>) -> Self {
        Self {
            data_override: data_override.map(Path::to_owned),
        }
    }

    fn copy_clip(
        &self,
        clip: &AudioClip,
        canceled: &AtomicBool,
        board: &NSPasteboard,
    ) -> Result<Option<ClipboardWrite>> {
        let dir = clips::prepare(self.data_override.as_deref())?;
        let Some(mut file) = clip.encode(&dir, canceled)? else {
            return Ok(None);
        };
        let url = NSURL::from_file_path(&file).context("Invalid clip path")?;
        let string = url.absoluteString().context("Invalid clip URL")?;
        // Arrange expiry before publication. Until the write succeeds,
        // TempPath still rolls back any failure or cancellation.
        clips::schedule(&file)?;
        if canceled.load(Ordering::Acquire) {
            return Ok(None);
        }
        // Offer only a file URL, so the receiving app sees an attachment.
        let receipt = write_type(board, &string, unsafe { NSPasteboardTypeFileURL }, None)?;
        // A pasted URL may be opened after this process has exited.
        file.disable_cleanup(true);
        Ok(Some(receipt))
    }
}

fn transient_type() -> &'static NSString {
    ns_string!("org.nspasteboard.TransientType")
}

fn mark_transient(board: &NSPasteboard) -> bool {
    board.setData_forType(Some(&NSData::new()), transient_type())
}

fn write_string(
    pasteboard: &NSPasteboard,
    text: &NSString,
    automatic: bool,
) -> Result<ClipboardWrite> {
    write_type(
        pasteboard,
        text,
        unsafe { NSPasteboardTypeString },
        automatic.then_some(mark_transient),
    )
}

fn write_type(
    pasteboard: &NSPasteboard,
    text: &NSString,
    kind: &NSString,
    marker: Option<fn(&NSPasteboard) -> bool>,
) -> Result<ClipboardWrite> {
    // Claim all types together so the returned generation belongs to this
    // write even if another process replaces the clipboard before we can query
    // changeCount. This write never reads the clipboard. The optional snapshot is
    // taken earlier, off the paste path.
    let types = if marker.is_some() {
        NSArray::from_slice(&[kind, transient_type()])
    } else {
        NSArray::from_slice(&[kind])
    };
    // SAFETY: nil owner is valid when we provide the data immediately.
    let generation = unsafe { pasteboard.declareTypes_owner(&types, None) };
    ensure!(
        pasteboard.setString_forType(text, kind),
        "NSPasteboard setString_forType failed"
    );
    // Clipboard managers can ignore this advisory marker. Never reclaim the
    // board on marker failure: the text may still be usable for manual paste.
    if let Some(mark) = marker
        && pasteboard.changeCount() == generation
    {
        let _ = mark(pasteboard);
    }
    Ok(ClipboardWrite(Some(generation)))
}

impl DeliverySink for MacOsDeliverySink {
    fn warm(&self) {
        clips::resume(self.data_override.as_deref());
        objc2::rc::autoreleasepool(|_| {
            // 1. Touch `generalPasteboard().changeCount()` read-only to establish the `pboard`
            //    XPC connection without ever reading or mutating clipboard contents.
            let _ = NSPasteboard::generalPasteboard().changeCount();
            // 2. Warm AppKit's pasteboard writer + UTType cache on an isolated throwaway
            //    private pasteboard so Dictation #1 avoids the ~1.5 ms first-write cold penalty.
            let scratch = NSPasteboard::pasteboardWithUniqueName();
            let _ = write_string(&scratch, &NSString::from_str(""), true);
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
        self.write_for_delivery(text, false).map(|_| ())
    }

    fn write_for_delivery(&self, text: &str, automatic: bool) -> Result<ClipboardWrite> {
        objc2::rc::autoreleasepool(|_| {
            write_string(
                &NSPasteboard::generalPasteboard(),
                &NSString::from_str(text),
                automatic,
            )
        })
    }

    fn write_clip(
        &self,
        clip: &AudioClip,
        canceled: &AtomicBool,
    ) -> Result<Option<ClipboardWrite>> {
        objc2::rc::autoreleasepool(|_| {
            self.copy_clip(clip, canceled, &NSPasteboard::generalPasteboard())
        })
    }

    fn restore_clipboard(&self, snapshot: ClipboardSnapshot, generation: isize) {
        // A timer on a background queue. No thread is spawned or kept waiting, and
        // nothing here delays the report for the paste that was just dispatched.
        let Ok(when) = DispatchTime::try_from(RESTORE_DELAY) else {
            return;
        };
        let _ = DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
            DispatchQoS::Utility,
        ))
        .after(when, move || {
            objc2::rc::autoreleasepool(|_| {
                let _ = snapshot.restore(&NSPasteboard::generalPasteboard(), generation);
            });
        });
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
        post_command_v(pid, canceled, || destination::frontmost_pid() == Some(pid))
    }
}

fn post_command_v(
    pid: i32,
    canceled: &AtomicBool,
    still_valid: impl FnOnce() -> bool,
) -> Result<bool> {
    // SAFETY: the two +1 CGEvent objects are released on every path. Targeting
    // the PID also prevents the key-up leaking to another app during a switch.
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
            bail!("macOS could not create a keyboard event");
        }
        CGEventSetFlags(down, CG_EVENT_FLAG_COMMAND);
        CGEventSetFlags(up, CG_EVENT_FLAG_COMMAND);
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
    pub clips: Mutex<Vec<(u32, usize)>>,
}

impl DryRunDeliverySink {
    pub fn new(accessibility_trusted: bool) -> Self {
        Self {
            accessibility_trusted: AtomicBool::new(accessibility_trusted),
            clipboard_history: Mutex::new(Vec::new()),
            pasted_history: Mutex::new(Vec::new()),
            clips: Mutex::new(Vec::new()),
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

    fn write_clip(
        &self,
        clip: &AudioClip,
        canceled: &AtomicBool,
    ) -> Result<Option<ClipboardWrite>> {
        if canceled.load(Ordering::Acquire) {
            return Ok(None);
        }
        self.clips
            .lock()
            .unwrap()
            .push((clip.sample_rate(), clip.frames()));
        self.copy_to_clipboard("[audio.m4a]")?;
        Ok(Some(ClipboardWrite(None)))
    }
}

pub struct DeliveryReport {
    pub outcome: DeliveryOutcome,
    pub clipboard_ms: f64,
    pub paste_ms: f64,
    pub(crate) formatted_at: Instant,
    pub(crate) completed_at: Instant,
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

pub fn deliver_transcript_to(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
    target: &DeliveryTarget,
) -> Result<DeliveryReport> {
    deliver(
        raw_text,
        remove_trailing_period,
        paste,
        canceled,
        sink,
        last_dictation,
        Some(target),
    )
}

fn deliver(
    raw_text: &str,
    remove_trailing_period: bool,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    last_dictation: &LastDictation,
    intent: Option<&DeliveryTarget>,
) -> Result<DeliveryReport> {
    // `Copy Last Dictation` always remembers the plain transcript, never the
    // spacing and casing adapted to one particular insertion point.
    let plain = format_transcript(raw_text.trim(), remove_trailing_period);
    if plain.trim().is_empty() {
        return Ok(DeliveryReport::new(DeliveryOutcome::Empty));
    }
    if canceled.load(Ordering::Acquire) || intent.is_some_and(|target| !target.valid()) {
        return Ok(DeliveryReport::new(DeliveryOutcome::CanceledBeforeCopy));
    }

    // Both come from a snapshot taken at Stop on a background queue. Neither
    // waits, so an unfinished snapshot simply means the old behavior.
    let (formatted, previous_clipboard) = match intent {
        Some(target) if paste => (
            format_transcript_with_context(
                raw_text.trim(),
                remove_trailing_period,
                target.cursor_context(),
            ),
            target.take_clipboard_snapshot(),
        ),
        _ => (std::borrow::Cow::Borrowed(plain), None),
    };

    let mut report = DeliveryReport::new(DeliveryOutcome::CopiedOnly);
    let copy_started = report.formatted_at;
    let receipt = match sink.write_for_delivery(&formatted, paste) {
        Ok(receipt) => receipt,
        Err(error) => {
            last_dictation.set(plain);
            return Err(error).context("Couldn’t copy. Try Copy Last Dictation.");
        }
    };
    report.clipboard_ms = copy_started.elapsed().as_secs_f64() * 1000.0;
    // Only a snapshot taken immediately before our write is still the user's clipboard.
    let previous_clipboard = previous_clipboard
        .filter(|snapshot| matches!(receipt, ClipboardWrite(Some(generation)) if snapshot.precedes(generation)));
    // Store recovery after dispatch so its allocation and lock stay off the
    // hot path. Do this even if the OS refuses to construct the event.
    let result = dispatch(
        &mut report,
        receipt,
        paste,
        canceled,
        sink,
        intent,
        previous_clipboard,
    );
    last_dictation.set(plain);
    result?;
    Ok(report)
}

pub(crate) fn deliver_audio(
    clip: &AudioClip,
    session: &Session,
    paste_enabled: bool,
    sink: &dyn DeliverySink,
) -> Result<DeliveryReport> {
    let stop = session.stopped.get().context("No audio Stop requested")?;
    ensure!(
        stop.output == Output::Audio && session.test.is_none(),
        "Unexpected audio delivery"
    );
    if session.canceled.load(Ordering::Acquire) {
        return Ok(DeliveryReport::new(DeliveryOutcome::CanceledBeforeCopy));
    }
    let mut report = DeliveryReport::new(DeliveryOutcome::CopiedOnly);
    let Some(receipt) = sink.write_clip(clip, &session.canceled)? else {
        return Ok(DeliveryReport::new(DeliveryOutcome::CanceledBeforeCopy));
    };
    report.clipboard_ms = report.formatted_at.elapsed().as_secs_f64() * 1000.0;
    dispatch(
        &mut report,
        receipt,
        paste_enabled && session.paste_allowed(),
        &session.canceled,
        sink,
        Some(&stop.target),
        None,
    )?;
    Ok(report)
}

fn dispatch(
    report: &mut DeliveryReport,
    receipt: ClipboardWrite,
    paste: bool,
    canceled: &AtomicBool,
    sink: &dyn DeliverySink,
    intent: Option<&DeliveryTarget>,
    previous_clipboard: Option<ClipboardSnapshot>,
) -> Result<()> {
    let result = if !paste {
        Ok(DeliveryOutcome::CopiedOnly)
    } else if canceled.load(Ordering::Acquire) {
        Ok(DeliveryOutcome::CanceledBeforePaste)
    } else {
        let paste_started = Instant::now();
        let result = if !sink.can_paste() {
            Ok(DeliveryOutcome::CopiedAccessibilityMissing)
        } else if intent.is_some_and(|target| !target.valid()) {
            Ok(DeliveryOutcome::CopiedTargetChanged)
        } else if let ClipboardWrite(Some(generation)) = receipt {
            let immediate;
            let target = match intent {
                Some(target) => target,
                None => {
                    immediate = DeliveryTarget::capture();
                    &immediate
                }
            };
            target.paste(canceled, generation)
        } else {
            sink.post_paste(canceled).map(|posted| {
                if posted {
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
    report.outcome = result?;
    // After the dispatch is timestamped. Only a dispatched paste has consumed the
    // dictation. In every other outcome it stays on the clipboard for manual recovery.
    if report.outcome == DeliveryOutcome::Pasted
        && let (Some(snapshot), ClipboardWrite(Some(generation))) = (previous_clipboard, receipt)
    {
        sink.restore_clipboard(snapshot, generation);
    }
    Ok(())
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
    use crate::format::CursorContext;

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
    fn setup_uses_its_own_recovery_and_cannot_paste_after_focus_loss() {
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
            let report =
                deliver_transcript_to("Test.", true, true, &canceled, &sink, &expected, &target)
                    .unwrap();
            assert_eq!(report.outcome, outcome);
        }
        assert_eq!(expected.get().as_deref(), Some("Test"));
        assert_eq!(sink.copied(), ["Test"]);
        assert_eq!(sink.pasted(), ["Test"]);
    }

    #[test]
    fn clip_delivery_obeys_cancellation_copy_only_and_missing_accessibility() {
        for (paste, enabled, trusted, canceled, expected) in [
            (true, true, true, true, DeliveryOutcome::CanceledBeforeCopy),
            (false, true, true, false, DeliveryOutcome::CopiedOnly),
            (true, false, true, false, DeliveryOutcome::CopiedOnly),
            (
                true,
                true,
                false,
                false,
                DeliveryOutcome::CopiedAccessibilityMissing,
            ),
            (true, true, true, false, DeliveryOutcome::Pasted),
        ] {
            let sink = DryRunDeliverySink::new(trusted);
            let now = Instant::now();
            let session = Session::new(
                1,
                Arc::default(),
                crate::session::Origin::Shortcut,
                now,
                true,
                paste,
            );
            session.stop(now, Output::Audio);
            session.canceled.store(canceled, Ordering::Release);
            let mut clip = AudioClip::new(48_000);
            clip.append(&[0.5; 100]);
            let report = deliver_audio(&clip, &session, enabled, &sink).unwrap();
            assert_eq!(report.outcome, expected);
            assert_eq!(sink.copied().len(), usize::from(!canceled));
            assert_eq!(
                sink.pasted().len(),
                usize::from(expected == DeliveryOutcome::Pasted)
            );
        }
    }

    #[test]
    fn only_automatic_text_is_transient_and_a_new_copy_supersedes_it() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            let kind = unsafe { NSPasteboardTypeString };
            let marker = ns_string!("org.nspasteboard.TransientType");
            let text = ns_string!("Manual paste still works.");
            let automatic = write_string(&board, text, true).unwrap();
            assert_eq!(automatic.0, Some(board.changeCount()));
            let types = board.types().unwrap();
            assert!(types.containsObject(kind));
            assert!(types.containsObject(marker));
            assert_eq!(board.dataForType(marker).unwrap().length(), 0);
            assert_eq!(board.stringForType(kind).as_deref(), Some(text));

            let copy = ns_string!("Explicit copy");
            let ordinary = write_string(&board, copy, false).unwrap();
            assert_ne!(automatic.0, ordinary.0);
            assert_eq!(ordinary.0, Some(board.changeCount()));
            assert!(!board.types().unwrap().containsObject(marker));
            assert_eq!(board.stringForType(kind).as_deref(), Some(copy));
            unsafe {
                let _: () = objc2::msg_send![&*board, releaseGlobally];
            }
        });
    }

    #[test]
    fn failed_marker_never_reclaims_the_pasteboard() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            let kind = unsafe { NSPasteboardTypeString };
            let text = ns_string!("Dictation");
            let first = write_type(&board, text, kind, Some(|_| false)).unwrap();
            assert_eq!(first.0, Some(board.changeCount()));
            assert_eq!(board.stringForType(kind).as_deref(), Some(text));

            fn competing_writer(board: &NSPasteboard) -> bool {
                write_string(board, ns_string!("Newer copy"), false).unwrap();
                false
            }
            let receipt = write_type(&board, text, kind, Some(competing_writer)).unwrap();
            assert_ne!(receipt.0, Some(board.changeCount()));
            assert_eq!(
                board.stringForType(kind).as_deref(),
                Some(ns_string!("Newer copy"))
            );
            unsafe {
                let _: () = objc2::msg_send![&*board, releaseGlobally];
            }
        });
    }

    #[test]
    fn isolated_pasteboard_urls_survive_delivery_worker_shutdown() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            let data = tempfile::tempdir().unwrap();
            let sink = MacOsDeliverySink::new(Some(data.path()));
            let mut clip = AudioClip::new(48_000);
            clip.append(&[0.25; 4096]);
            let publish = || {
                let receipt = sink
                    .copy_clip(&clip, &AtomicBool::new(false), &board)
                    .unwrap()
                    .unwrap();
                assert_eq!(receipt.0, Some(board.changeCount()));
                assert!(!board.types().unwrap().containsObject(transient_type()));
                assert!(
                    board
                        .stringForType(unsafe { NSPasteboardTypeString })
                        .is_none()
                );
                let url = board
                    .stringForType(unsafe { NSPasteboardTypeFileURL })
                    .unwrap();
                let path = NSURL::URLWithString(&url).unwrap().to_file_path().unwrap();
                assert_eq!(path.extension().unwrap(), "m4a");
                assert!(path.is_file());
                path
            };
            let first = publish();
            let generation = board.changeCount();
            assert!(
                sink.copy_clip(&clip, &AtomicBool::new(true), &board)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(board.changeCount(), generation);
            let second = publish();
            assert_ne!(first, second);
            assert!(first.exists(), "previous attachment may still be uploading");
            drop(sink);
            clips::resume(Some(data.path()));
            assert!(
                first.exists() && second.exists(),
                "quit broke a published attachment"
            );
            assert_eq!(first.parent().unwrap().read_dir().unwrap().count(), 2);
            unsafe {
                let _: () = objc2::msg_send![&*board, releaseGlobally];
            }
        });
    }

    #[test]
    fn delayed_reader_can_open_the_pasted_url_after_process_exit() {
        use std::{env, process::Command};

        const CHILD: &str = "NEMO_TEST_CLIP_PUBLISHER";
        if let Some(data) = env::var_os(CHILD) {
            objc2::rc::autoreleasepool(|_| {
                let board = NSPasteboard::pasteboardWithUniqueName();
                let sink = MacOsDeliverySink::new(Some(Path::new(&data)));
                let mut clip = AudioClip::new(48_000);
                clip.append(&[0.25; 4096]);
                sink.copy_clip(&clip, &AtomicBool::new(false), &board)
                    .unwrap()
                    .unwrap();
                println!("\nboard={}", board.name());
            });
            return;
        }
        let data = tempfile::tempdir().unwrap();
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "delivery::tests::delayed_reader_can_open_the_pasted_url_after_process_exit",
                "--nocapture",
            ])
            .env(CHILD, data.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        let name = stdout
            .lines()
            .find_map(|s| s.strip_prefix("board="))
            .unwrap();
        clips::resume(Some(data.path()));
        let path = objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithName(&NSString::from_str(name));
            let url = board.stringForType(unsafe { NSPasteboardTypeFileURL });
            unsafe {
                let _: () = objc2::msg_send![&*board, releaseGlobally];
            }
            NSURL::URLWithString(&url.unwrap())
                .unwrap()
                .to_file_path()
                .unwrap()
        });
        let info = Command::new("/usr/bin/afinfo").arg(path).output().unwrap();
        assert!(
            info.status.success()
                && String::from_utf8_lossy(&info.stdout).contains("4096 valid frames"),
            "{info:?}"
        );
    }

    /// Seed an isolated board with items, bypassing the code under test.
    fn seed(board: &NSPasteboard, items: &[&[(&str, &[u8])]]) {
        let class = AnyClass::get(c"NSPasteboardItem").unwrap();
        let objects: Vec<Retained<AnyObject>> = items
            .iter()
            .map(|entries| {
                let item: Retained<AnyObject> = unsafe { msg_send![class, new] };
                for (kind, bytes) in *entries {
                    let ok: bool = unsafe {
                        msg_send![
                            &*item,
                            setData: &*NSData::with_bytes(bytes),
                            forType: &*NSString::from_str(kind)
                        ]
                    };
                    assert!(ok);
                }
                item
            })
            .collect();
        board.clearContents();
        let array = NSArray::from_retained_slice(&objects);
        let ok: bool = unsafe { msg_send![board, writeObjects: &*array] };
        assert!(ok);
    }

    fn item_count(board: &NSPasteboard) -> usize {
        let items: Option<Retained<NSArray<AnyObject>>> =
            unsafe { msg_send![board, pasteboardItems] };
        items.map_or(0, |items| items.len())
    }

    fn release(board: &NSPasteboard) {
        unsafe {
            let _: () = msg_send![board, releaseGlobally];
        }
    }

    const URL: &str = "https://example.com/a?b=c";

    #[test]
    fn snapshot_restores_every_item_and_type_byte_for_byte() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            let binary: Vec<u8> = (0..=255).collect();
            seed(
                &board,
                &[
                    &[
                        ("public.utf8-plain-text", URL.as_bytes()),
                        ("public.url", URL.as_bytes()),
                        ("com.example.blob", &binary),
                    ],
                    &[("public.utf8-plain-text", b"second item")],
                ],
            );
            let snapshot = ClipboardSnapshot::capture(&board).unwrap();
            assert_eq!(snapshot.items.len(), 2);

            let dictation = write_string(&board, ns_string!("Dictated text"), true).unwrap();
            let generation = dictation.0.unwrap();
            assert!(snapshot.precedes(generation));
            assert_eq!(item_count(&board), 1);

            assert_eq!(snapshot.restore(&board, generation), Restored::Done);
            assert_eq!(item_count(&board), 2);
            let restored = ClipboardSnapshot::capture(&board).unwrap();
            assert_eq!(restored.items, snapshot.items);
            assert!(!board.types().unwrap().containsObject(transient_type()));
            assert_eq!(
                board
                    .dataForType(ns_string!("com.example.blob"))
                    .unwrap()
                    .to_vec(),
                binary
            );
            release(&board);
        });
    }

    #[test]
    fn restore_never_clobbers_a_copy_made_after_the_dictation_write() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            seed(&board, &[&[("public.utf8-plain-text", URL.as_bytes())]]);
            let snapshot = ClipboardSnapshot::capture(&board).unwrap();
            let generation = write_string(&board, ns_string!("Dictated"), true)
                .unwrap()
                .0
                .unwrap();
            // The user copies something new before the restore timer fires.
            let newer = ns_string!("Newer copy");
            write_string(&board, newer, false).unwrap();
            let after = board.changeCount();

            assert_eq!(snapshot.restore(&board, generation), Restored::Superseded);
            assert_eq!(
                board.changeCount(),
                after,
                "restore must not touch the board"
            );
            assert_eq!(
                board
                    .stringForType(unsafe { NSPasteboardTypeString })
                    .as_deref(),
                Some(newer)
            );
            release(&board);
        });
    }

    #[test]
    fn an_empty_clipboard_is_restored_as_empty_and_stale_snapshots_are_rejected() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            board.clearContents();
            let snapshot = ClipboardSnapshot::capture(&board).unwrap();
            assert!(snapshot.items.is_empty());
            let generation = write_string(&board, ns_string!("Dictated"), true)
                .unwrap()
                .0
                .unwrap();
            assert_eq!(snapshot.restore(&board, generation), Restored::Done);
            assert_eq!(item_count(&board), 0);

            // Another process wrote between our snapshot and our dictation write.
            assert!(snapshot.precedes(snapshot.change_count + 1));
            assert!(!snapshot.precedes(snapshot.change_count + 2));
            assert!(!snapshot.precedes(snapshot.change_count));
            release(&board);
        });
    }

    #[test]
    fn clipboards_over_sixteen_mebibytes_are_never_snapshotted() {
        assert_eq!(SNAPSHOT_LIMIT_BYTES, 16 * 1024 * 1024);
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            let exact = vec![7u8; SNAPSHOT_LIMIT_BYTES];
            seed(&board, &[&[("com.example.blob", &exact)]]);
            let at_limit = ClipboardSnapshot::capture(&board).unwrap();
            assert_eq!(at_limit.items[0][0].1.len(), SNAPSHOT_LIMIT_BYTES);

            let over = vec![7u8; SNAPSHOT_LIMIT_BYTES + 1];
            seed(&board, &[&[("com.example.blob", &over)]]);
            assert!(ClipboardSnapshot::capture(&board).is_none());

            // The total across items and types counts, not each payload alone.
            let half = vec![1u8; SNAPSHOT_LIMIT_BYTES / 2 + 1];
            seed(
                &board,
                &[&[("com.example.a", &half)], &[("com.example.b", &half)]],
            );
            assert!(ClipboardSnapshot::capture(&board).is_none());
            seed(
                &board,
                &[&[("com.example.a", b"abc"), ("com.example.b", b"de")]],
            );
            assert!(ClipboardSnapshot::capture_with_limit(&board, 4).is_none());
            assert!(ClipboardSnapshot::capture_with_limit(&board, 5).is_some());
            release(&board);
        });
    }

    #[test]
    fn concealed_and_transient_contents_are_never_copied() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            for marker in [
                "org.nspasteboard.ConcealedType",
                "org.nspasteboard.TransientType",
            ] {
                seed(
                    &board,
                    &[&[("public.utf8-plain-text", b"hunter2"), (marker, b"")]],
                );
                assert!(ClipboardSnapshot::capture(&board).is_none(), "{marker}");
            }
            release(&board);
        });
    }

    #[test]
    fn snapshot_debug_output_reveals_no_contents() {
        let snapshot = ClipboardSnapshot {
            change_count: 1,
            items: vec![vec![("public.utf8-plain-text".into(), b"hunter2".to_vec())]],
        };
        let printed = format!("{snapshot:?}");
        assert!(!printed.contains("hunter2") && !printed.contains("utf8"));
    }

    /// Records writes and restore requests without touching the system clipboard.
    struct RestoreSink {
        generation: isize,
        written: Mutex<Vec<String>>,
        restores: Mutex<Vec<(usize, isize)>>,
        cancel_after_write: Option<Arc<AtomicBool>>,
    }

    impl RestoreSink {
        fn new(generation: isize) -> Self {
            Self {
                generation,
                written: Mutex::default(),
                restores: Mutex::default(),
                cancel_after_write: None,
            }
        }
    }

    impl DeliverySink for RestoreSink {
        fn copy_to_clipboard(&self, text: &str) -> Result<()> {
            self.written.lock().unwrap().push(text.to_owned());
            Ok(())
        }
        fn write_for_delivery(&self, text: &str, _automatic: bool) -> Result<ClipboardWrite> {
            self.copy_to_clipboard(text)?;
            if let Some(flag) = &self.cancel_after_write {
                flag.store(true, Ordering::Release);
            }
            Ok(ClipboardWrite(Some(self.generation)))
        }
        fn restore_clipboard(&self, snapshot: ClipboardSnapshot, generation: isize) {
            self.restores
                .lock()
                .unwrap()
                .push((snapshot.items.len(), generation));
        }
        fn can_paste(&self) -> bool {
            true
        }
        fn post_paste(&self, _: &AtomicBool) -> Result<bool> {
            Ok(true)
        }
    }

    fn snapshot_before(generation: isize) -> ClipboardSnapshot {
        ClipboardSnapshot {
            change_count: generation - 1,
            items: vec![vec![(
                "public.utf8-plain-text".into(),
                URL.as_bytes().to_vec(),
            )]],
        }
    }

    const MID: CursorContext = CursorContext::MidSentence {
        needs_leading_space: true,
        has_following_space_or_punct: true,
    };

    #[test]
    fn automatic_editor_paste_adapts_to_the_cursor_and_restores_the_clipboard() {
        let sink = RestoreSink::new(7);
        let last = LastDictation::default();
        let canceled = AtomicBool::new(false);
        let target = DeliveryTarget::fixture(MID, Some(snapshot_before(7)));

        let report = deliver_transcript_to(
            "Whether it works.",
            true,
            true,
            &canceled,
            &sink,
            &last,
            &target,
        )
        .unwrap();
        assert_eq!(report.outcome, DeliveryOutcome::Pasted);
        assert_eq!(*sink.written.lock().unwrap(), [" whether it works"]);
        assert_eq!(*sink.restores.lock().unwrap(), [(1, 7)]);
        // Copy Last Dictation keeps the plain transcript, not this insertion point's form.
        assert_eq!(last.get().as_deref(), Some("Whether it works"));
        // The snapshot is single use.
        assert!(target.take_clipboard_snapshot().is_none());
    }

    #[test]
    fn restore_is_skipped_unless_the_snapshot_precedes_our_write_and_the_paste_happened() {
        let canceled = AtomicBool::new(false);
        let last = LastDictation::default();
        let run = |sink: &RestoreSink, target: &DeliveryTarget, paste: bool, flag: &AtomicBool| {
            deliver_transcript_to("Hello there.", true, paste, flag, sink, &last, target)
                .unwrap()
                .outcome
        };

        // Another writer got in between the snapshot and our write.
        let sink = RestoreSink::new(9);
        let target = DeliveryTarget::fixture(CursorContext::Unknown, Some(snapshot_before(7)));
        assert_eq!(
            run(&sink, &target, true, &canceled),
            DeliveryOutcome::Pasted
        );
        assert!(sink.restores.lock().unwrap().is_empty());

        // Clipboard-only mode never borrows the clipboard.
        let sink = RestoreSink::new(7);
        let target = DeliveryTarget::fixture(MID, Some(snapshot_before(7)));
        assert_eq!(
            run(&sink, &target, false, &canceled),
            DeliveryOutcome::CopiedOnly
        );
        assert!(sink.restores.lock().unwrap().is_empty());
        assert_eq!(*sink.written.lock().unwrap(), ["Hello there"]);
        assert!(target.take_clipboard_snapshot().is_some());

        // Canceled between the write and Cmd+V: the dictation stays for recovery.
        let flag = Arc::new(AtomicBool::new(false));
        let sink = RestoreSink {
            cancel_after_write: Some(Arc::clone(&flag)),
            ..RestoreSink::new(7)
        };
        let target = DeliveryTarget::fixture(MID, Some(snapshot_before(7)));
        assert_eq!(
            run(&sink, &target, true, &flag),
            DeliveryOutcome::CanceledBeforePaste
        );
        assert!(sink.restores.lock().unwrap().is_empty());

        // No snapshot finished in time, or a destination that is not an editor.
        for target in [
            DeliveryTarget::fixture(CursorContext::Unknown, None),
            DeliveryTarget::default(),
        ] {
            let sink = RestoreSink::new(7);
            run(&sink, &target, true, &canceled);
            assert!(sink.restores.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn unknown_context_and_non_editor_targets_write_the_plain_transcript() {
        let canceled = AtomicBool::new(false);
        for target in [
            DeliveryTarget::fixture(CursorContext::Unknown, None),
            DeliveryTarget::default(),
        ] {
            let sink = RestoreSink::new(7);
            deliver_transcript_to(
                "Whether it works.",
                true,
                true,
                &canceled,
                &sink,
                &LastDictation::default(),
                &target,
            )
            .unwrap();
            assert_eq!(*sink.written.lock().unwrap(), ["Whether it works"]);
        }
    }

    #[test]
    fn a_pasted_restore_fires_on_the_real_timer_without_delaying_dispatch() {
        objc2::rc::autoreleasepool(|_| {
            let board = NSPasteboard::pasteboardWithUniqueName();
            seed(&board, &[&[("public.utf8-plain-text", URL.as_bytes())]]);
            let snapshot = ClipboardSnapshot::capture(&board).unwrap();
            let generation = write_string(&board, ns_string!("Dictated"), true)
                .unwrap()
                .0
                .unwrap();
            let started = Instant::now();
            // Same scheduling path as `MacOsDeliverySink::restore_clipboard`, on a private board.
            let (tx, rx) = std::sync::mpsc::channel();
            let name = board.name().to_string();
            let queue = DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
                DispatchQoS::Utility,
            ));
            queue
                .after(DispatchTime::try_from(RESTORE_DELAY).unwrap(), move || {
                    objc2::rc::autoreleasepool(|_| {
                        let board = NSPasteboard::pasteboardWithName(&NSString::from_str(&name));
                        let _ = tx.send(snapshot.restore(&board, generation));
                    });
                })
                .unwrap();
            assert!(started.elapsed() < RESTORE_DELAY / 3, "scheduling blocked");
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Restored::Done
            );
            assert!(started.elapsed() >= RESTORE_DELAY);
            assert_eq!(
                board
                    .stringForType(unsafe { NSPasteboardTypeString })
                    .as_deref(),
                Some(&*NSString::from_str(URL))
            );
            release(&board);
        });
    }
}
