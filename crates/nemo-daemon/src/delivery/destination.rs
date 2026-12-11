//! Per-dictation destination, captured at Stop. No app, window, selection or field
//! value leaves this module. AX calls are bounded and never run on the UI thread.

use super::{
    CG_EVENT_FLAG_COMMAND, DeliveryOutcome, KEYCODE_ANSI_V, KEYCODE_RETURN, SubmitOutcome,
    is_accessibility_trusted, post_key_pair,
};
use anyhow::{Result, ensure};
use dispatch2::{DispatchQoS, DispatchQueue, GlobalQueueIdentifier};
use objc2::rc::{Retained, autoreleasepool};
use objc2_app_kit::{NSPasteboard, NSRunningApplication, NSWorkspace};
use objc2_core_foundation::{
    CFArray, CFBoolean, CFGetTypeID, CFNumber, CFRange, CFRetained, CFString, CFType,
};
use std::{
    fmt,
    ptr::{self, NonNull},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

/// A target is valid for one Stop only. Cloning it does not take another snapshot.
#[derive(Clone, Default)]
pub struct DeliveryTarget(Target);

#[derive(Clone, Default)]
enum Target {
    #[default]
    Simulated,
    Setup(Arc<AtomicBool>),
    Editor(Option<Arc<Editor>>),
}

impl fmt::Debug for DeliveryTarget {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.write_str(match self.0 {
            Target::Simulated => "Simulated",
            Target::Setup(_) => "Setup",
            Target::Editor(_) => "Editor",
        })
    }
}

impl DeliveryTarget {
    /// Capture process identity immediately. Fetch window and element together on
    /// a GCD worker while inference runs. The worker never sees the transcript.
    pub fn capture() -> Self {
        Self(Target::Editor(Editor::capture().map(Arc::new)))
    }

    /// The owning UI clears this session-specific flag permanently on focus loss.
    pub fn setup(focused: Arc<AtomicBool>) -> Self {
        Self(Target::Setup(focused))
    }

    pub fn is_setup(&self) -> bool {
        matches!(self.0, Target::Setup(_))
    }

    pub fn is_simulated(&self) -> bool {
        matches!(self.0, Target::Simulated)
    }

    pub(super) fn valid(&self) -> bool {
        !matches!(&self.0, Target::Setup(focused) if !focused.load(Ordering::Acquire))
    }

    pub(super) fn paste(
        &self,
        canceled: &AtomicBool,
        text: &str,
        submit: bool,
        generation: isize,
    ) -> Result<(DeliveryOutcome, Option<Confirmation>)> {
        let changed = (DeliveryOutcome::CopiedTargetChanged, None);
        let (pid, mut pending) = match &self.0 {
            Target::Editor(Some(editor)) if editor.active() => {
                let Some((focus, exact)) = editor.before_paste() else {
                    return Ok(changed);
                };
                let pending = if submit
                    && exact
                    && editor.input != [0; 5]
                    && editor.input == input_counters()
                {
                    Confirmation::arm(Arc::clone(editor), focus, text, generation)
                } else {
                    None
                };
                (editor.pid, pending)
            }
            Target::Setup(_) => (std::process::id() as i32, None),
            // Missing identity, simulated target with a real sink, or app switch.
            _ => return Ok(changed),
        };
        // Reading selection for the shortcut was another remote call. A
        // detected switch vetoes paste. Missing details only veto Return.
        if let Some(guard) = &pending {
            let now = Focus::read(pid);
            if !guard.focus.permits(&now) {
                return Ok(changed);
            }
            if !guard.focus.matches_field(&now) {
                pending = None;
            }
        }
        let mut current = true;
        let posted = post_key_pair(pid, KEYCODE_ANSI_V, CG_EVENT_FLAG_COMMAND, canceled, || {
            current = clipboard_unchanged(generation);
            current && frontmost_pid() == Some(pid) && self.valid()
        })?;
        ensure!(current, "Clipboard changed. Try Copy Last Dictation.");
        if posted {
            Ok((DeliveryOutcome::Pasted, pending))
        } else if canceled.load(Ordering::Acquire) {
            Ok((DeliveryOutcome::CanceledBeforePaste, None))
        } else {
            Ok(changed)
        }
    }
}

fn frontmost() -> Option<Retained<NSRunningApplication>> {
    autoreleasepool(|_| NSWorkspace::sharedWorkspace().frontmostApplication())
}

fn app_pid(app: &NSRunningApplication) -> Option<i32> {
    // SAFETY: NSRunningApplication.processIdentifier returns pid_t. Some
    // applications have no process and macOS returns -1 in that case.
    let pid: i32 = unsafe { objc2::msg_send![app, processIdentifier] };
    (pid > 0).then_some(pid)
}

pub(super) fn frontmost_pid() -> Option<i32> {
    app_pid(frontmost()?.as_ref())
}

fn clipboard_unchanged(generation: isize) -> bool {
    autoreleasepool(|_| NSPasteboard::generalPasteboard().changeCount() == generation)
}

struct Editor {
    app: Retained<NSRunningApplication>,
    pid: i32,
    input: [u32; 5],
    snapshot: Mutex<Option<mpsc::Receiver<Focus<Element>>>>,
}

impl Editor {
    fn capture() -> Option<Self> {
        let app = frontmost()?;
        let pid = app_pid(&app)?;
        // Only an explicit test may paste into our own preferences window.
        if pid == std::process::id() as i32 {
            return None;
        }
        let input = input_counters();
        let (tx, rx) = mpsc::sync_channel(1);
        DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
            DispatchQoS::UserInitiated,
        ))
        .exec_async(move || {
            if is_accessibility_trusted() {
                let mut focus = Focus::read(pid);
                // Input while the Stop snapshot was being taken makes the
                // original target ambiguous. Never treat that as a match.
                if input != input_counters() {
                    focus.active = Some(false);
                }
                let _ = tx.send(focus);
            }
        });
        Some(Self {
            app,
            pid,
            input,
            snapshot: Mutex::new(Some(rx)),
        })
    }

    fn active(&self) -> bool {
        !self.app.isTerminated() && frontmost().as_deref() == Some(&*self.app)
    }

    fn before_paste(&self) -> Option<(Focus<Element>, bool)> {
        // On very short, already-settled recordings the snapshot may be in
        // flight. Bound any extra wait independently of the remote editor.
        let stop = self
            .snapshot
            .lock()
            .ok()?
            .take()?
            .recv_timeout(AX_TIMEOUT)
            .unwrap_or_default();
        let current = Focus::read(self.pid);
        stop.permits(&current).then(|| {
            let exact = stop.matches_field(&current);
            (current, exact)
        })
    }
}

struct Focus<E> {
    active: Option<bool>,
    window: Option<E>,
    field: Option<E>,
}

impl<E> Default for Focus<E> {
    fn default() -> Self {
        Self {
            active: None,
            window: None,
            field: None,
        }
    }
}

impl<E: Eq> Focus<E> {
    fn permits(&self, current: &Self) -> bool {
        self.active != Some(false)
            && current.active != Some(false)
            && agrees_if_known(&self.window, &current.window)
            && agrees_if_known(&self.field, &current.field)
    }

    fn matches_field(&self, current: &Self) -> bool {
        self.active == Some(true)
            && current.active == Some(true)
            && self.field.is_some()
            && self.field == current.field
            && self.window == current.window
    }
}

fn agrees_if_known<T: Eq>(a: &Option<T>, b: &Option<T>) -> bool {
    !matches!((a, b), (Some(a), Some(b)) if a != b)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Selection {
    start: isize,
    selected: isize,
    count: isize,
}

impl Selection {
    fn after_replacing(self, units: isize) -> Option<Self> {
        // A replacement of equal length could already have exactly this text.
        // Decline ambiguous submissions without reading any of the prior text.
        if !(1..=8192).contains(&units)
            || self.selected == units
            || self.start < 0
            || self.selected < 0
            || self.start.checked_add(self.selected)? > self.count
        {
            return None;
        }
        Some(Self {
            start: self.start.checked_add(units)?,
            selected: 0,
            count: (self.count - self.selected).checked_add(units)?,
        })
    }
}

pub(super) struct Confirmation {
    editor: Arc<Editor>,
    focus: Focus<Element>,
    before: Selection,
    expected: Selection,
    text: String,
    generation: isize,
}

const CONFIRMATION_LIMIT: Duration = Duration::from_millis(250);

impl Confirmation {
    fn arm(
        editor: Arc<Editor>,
        focus: Focus<Element>,
        text: &str,
        generation: isize,
    ) -> Option<Self> {
        let before = focus.field.as_ref()?.selection()?;
        let expected = before.after_replacing(text.encode_utf16().count().try_into().ok()?)?;
        Some(Self {
            editor,
            focus,
            before,
            expected,
            text: text.to_owned(),
            generation,
        })
    }

    fn unchanged(&self) -> bool {
        self.editor.active()
            && self.editor.input == input_counters()
            && clipboard_unchanged(self.generation)
            && is_accessibility_trusted()
    }

    pub(super) fn submit(self, canceled: &AtomicBool, posted_at: Instant) -> SubmitOutcome {
        let deadline = posted_at + CONFIRMATION_LIMIT;
        let Some(field) = self.focus.field.as_ref() else {
            return SubmitOutcome::Unconfirmed;
        };
        let verdict = wait_for_insertion(canceled, deadline, || {
            if !self.unchanged() || !self.focus.matches_field(&Focus::read(self.editor.pid)) {
                return Observation::Changed;
            }
            observe_selection(self.before, self.expected, field.selection(), || {
                field.matches(self.before.start, &self.text)
            })
        });
        if let Err(reason) = verdict {
            return reason;
        }
        // A remote AX call can yield to a focus/selection change. Check again
        // immediately before the one and only Return commit.
        let posted = post_key_pair(self.editor.pid, KEYCODE_RETURN, 0, canceled, || {
            field.selection() == Some(self.expected)
                && self.focus.matches_field(&Focus::read(self.editor.pid))
                && self.unchanged()
                && Instant::now() < deadline
        });
        match posted {
            Ok(true) => SubmitOutcome::Submitted,
            Ok(false) if canceled.load(Ordering::Acquire) => SubmitOutcome::Canceled,
            Ok(false) if Instant::now() >= deadline => SubmitOutcome::TimedOut,
            Ok(false) => SubmitOutcome::Changed,
            Err(_) => SubmitOutcome::Failed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Observation {
    Waiting,
    Changed,
    Inserted,
    Ambiguous,
}

/// Read a substring only when both the character count and insertion point
/// changed in precisely the way the formatted text predicts.
fn observe_selection(
    before: Selection,
    expected: Selection,
    current: Option<Selection>,
    matches_text: impl FnOnce() -> bool,
) -> Observation {
    match current {
        Some(state) if state == before => Observation::Waiting,
        Some(state) if state == expected && matches_text() => Observation::Inserted,
        _ => Observation::Ambiguous,
    }
}

fn wait_for_insertion(
    canceled: &AtomicBool,
    deadline: Instant,
    mut observe: impl FnMut() -> Observation,
) -> Result<(), SubmitOutcome> {
    loop {
        if canceled.load(Ordering::Acquire) {
            return Err(SubmitOutcome::Canceled);
        }
        if Instant::now() >= deadline {
            return Err(SubmitOutcome::TimedOut);
        }
        let observed = observe();
        if canceled.load(Ordering::Acquire) {
            return Err(SubmitOutcome::Canceled);
        }
        if Instant::now() >= deadline {
            return Err(SubmitOutcome::TimedOut);
        }
        match observed {
            Observation::Changed => return Err(SubmitOutcome::Changed),
            Observation::Ambiguous => return Err(SubmitOutcome::Unconfirmed),
            Observation::Inserted => return Ok(()),
            Observation::Waiting => std::thread::sleep(
                Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now())),
            ),
        }
    }
}

// AX calls are local IPC to potentially busy applications. Apply the timeout
// independently to each object, never globally to Nemo or other AX clients.
const AX_TIMEOUT: Duration = Duration::from_millis(4);
const AX_RANGE: u32 = 4; // kAXValueTypeCFRange

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXUIElementCreateApplication(pid: i32) -> *mut CFType;
    fn AXUIElementSetMessagingTimeout(element: &CFType, seconds: f32) -> i32;
    fn AXUIElementGetTypeID() -> usize;
    fn AXUIElementCopyMultipleAttributeValues(
        element: &CFType,
        attributes: &CFArray<CFString>,
        options: u32,
        result: *mut *mut CFArray<CFType>,
    ) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(
        element: &CFType,
        attribute: &CFString,
        parameter: &CFType,
        result: *mut *mut CFType,
    ) -> i32;
    fn AXValueGetTypeID() -> usize;
    fn AXValueGetValue(value: &CFType, kind: u32, range: *mut CFRange) -> bool;
    fn AXValueCreate(kind: u32, range: &CFRange) -> *mut CFType;
    fn CGEventSourceCounterForEventType(source: i32, event: u32) -> u32;
}

fn input_counters() -> [u32; 5] {
    // HID only. No logging or global event monitors. Ignore the modifier
    // releases belonging to the shortcut itself. Key down, left, right and
    // other mouse down, scroll. Send synthetic events directly to the PID.
    [10, 1, 3, 25, 22].map(|event| unsafe { CGEventSourceCounterForEventType(1, event) })
}

#[derive(Eq, PartialEq)]
struct Element(CFRetained<CFType>);

// SAFETY: only a type-checked AXUIElementRef can enter this wrapper. It is an
// immutable retained CF identity. Its messaging timeout is set before moving
// ownership through the channel, and no references are shared across threads.
unsafe impl Send for Element {}

impl Focus<Element> {
    fn read(pid: i32) -> Self {
        // SAFETY: Create returns an owned AXUIElementRef, or null on failure.
        let Some(app) = NonNull::new(unsafe { AXUIElementCreateApplication(pid) }) else {
            return Self::default();
        };
        let Some(app) = Element::new(unsafe { CFRetained::from_raw(app) }) else {
            return Self::default();
        };
        let Some(attrs) = app.attributes(["AXFrontmost", "AXFocusedWindow", "AXFocusedUIElement"])
        else {
            return Self::default();
        };
        Self {
            active: attrs
                .get(0)
                .and_then(|value| value.downcast_ref::<CFBoolean>().map(CFBoolean::as_bool)),
            window: attrs.get(1).and_then(Element::new),
            field: attrs.get(2).and_then(Element::new),
        }
    }
}

impl Element {
    fn new(value: CFRetained<CFType>) -> Option<Self> {
        // SAFETY: AX may return CFNull/AXError for an unsupported attribute.
        // Type check before treating any result as an element.
        if CFGetTypeID(Some(&value)) == unsafe { AXUIElementGetTypeID() }
            && unsafe { AXUIElementSetMessagingTimeout(&value, AX_TIMEOUT.as_secs_f32()) } == 0
        {
            Some(Self(value))
        } else {
            None
        }
    }

    fn attributes<const N: usize>(
        &self,
        names: [&'static str; N],
    ) -> Option<CFRetained<CFArray<CFType>>> {
        let names = CFArray::from_retained_objects(&names.map(CFString::from_static_str));
        let mut result = ptr::null_mut();
        // SAFETY: self is an AXUIElement, names are CFStrings, and Copy returns
        // a retained array of CF objects following the order of the request.
        unsafe {
            if AXUIElementCopyMultipleAttributeValues(&self.0, &names, 0, &mut result) != 0 {
                return None;
            }
            Some(CFRetained::from_raw(NonNull::new(result)?))
        }
    }

    fn selection(&self) -> Option<Selection> {
        let attrs = self.attributes([
            "AXRole",
            "AXSubrole",
            "AXSelectedTextRange",
            "AXNumberOfCharacters",
            "AXContainsProtectedContent",
        ])?;
        let role = attrs.get(0)?.downcast_ref::<CFString>()?.to_string();
        if !matches!(role.as_str(), "AXTextField" | "AXTextArea")
            || attrs
                .get(1)?
                .downcast_ref::<CFString>()
                .is_some_and(|s| s.to_string() == "AXSecureTextField")
            || attrs
                .get(4)?
                .downcast_ref::<CFBoolean>()
                .is_some_and(CFBoolean::as_bool)
        {
            return None;
        }
        let value = attrs.get(2)?;
        let mut range = CFRange::new(0, 0);
        // SAFETY: AXValueGetValue checks that the encoded type is a CFRange.
        if CFGetTypeID(Some(&value)) != unsafe { AXValueGetTypeID() }
            || !unsafe { AXValueGetValue(&value, AX_RANGE, &mut range) }
        {
            return None;
        }
        let count = attrs.get(3)?.downcast_ref::<CFNumber>()?.as_isize()?;
        Some(Selection {
            start: range.location,
            selected: range.length,
            count,
        })
    }

    fn matches(&self, start: isize, expected: &str) -> bool {
        // Never request AXValue or surrounding text. Only the range corresponding
        // to the newly inserted UTF-16 units is compared, in memory.
        let range = CFRange::new(start, expected.encode_utf16().count() as isize);
        let mut result = ptr::null_mut();
        // SAFETY: input is a CFRange and both Create and Copy return +1 objects.
        let value = unsafe {
            let Some(raw) = NonNull::new(AXValueCreate(AX_RANGE, &range)) else {
                return false;
            };
            let param = CFRetained::from_raw(raw);
            if AXUIElementCopyParameterizedAttributeValue(
                &self.0,
                &CFString::from_static_str("AXStringForRange"),
                &param,
                &mut result,
            ) != 0
            {
                return false;
            }
            let Some(result) = NonNull::new(result) else {
                return false;
            };
            CFRetained::from_raw(result)
        };
        value
            .downcast_ref::<CFString>()
            .is_some_and(|s| *s == *CFString::from_str(expected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_requires_same_app_and_rejects_known_window_or_field_changes() {
        let focused = |active, window, field| Focus {
            active,
            window,
            field,
        };
        let stop = focused(Some(true), Some(1), Some(7));
        assert!(stop.permits(&stop));
        assert!(stop.matches_field(&stop));
        for moved in [
            focused(Some(false), Some(1), Some(7)),
            focused(Some(true), Some(2), Some(7)),
            focused(Some(true), Some(1), Some(8)),
            focused(Some(true), Some(2), None),
        ] {
            assert!(!stop.permits(&moved));
            assert!(!stop.matches_field(&moved));
        }

        // App-level identity was already verified. Editors may withhold AX
        // details, which is sufficient for paste but cannot authorize Return.
        for hidden in [
            focused(Some(true), Some(1), None),
            focused(None, None, None),
        ] {
            assert!(stop.permits(&hidden));
            assert!(hidden.permits(&stop));
            assert!(!stop.matches_field(&hidden));
            assert!(!hidden.matches_field(&hidden));
        }
    }

    #[test]
    fn missing_app_and_simulated_targets_cannot_authorize_system_dispatch() {
        let canceled = AtomicBool::new(false);
        for target in [
            DeliveryTarget::default(),
            DeliveryTarget(Target::Editor(None)),
        ] {
            let (outcome, confirmation) = target.paste(&canceled, "secret", true, 0).unwrap();
            assert_eq!(outcome, DeliveryOutcome::CopiedTargetChanged);
            assert!(confirmation.is_none());
            assert!(!format!("{target:?}").contains("secret"));
        }
    }

    #[test]
    fn confirmation_requires_exact_text_count_and_caret_in_utf16() {
        let before = Selection {
            start: 2,
            selected: 1,
            count: 9,
        };
        let expected = before
            .after_replacing("a🎙".encode_utf16().count() as isize)
            .unwrap();
        assert_eq!(
            expected,
            Selection {
                start: 5,
                selected: 0,
                count: 11
            }
        );
        let observe =
            |state| observe_selection(before, expected, state, || panic!("unexpected text read"));
        assert_eq!(observe(Some(before)), Observation::Waiting);
        for selection in [
            None,
            Some(Selection {
                start: 4,
                ..expected
            }),
            Some(Selection {
                count: 12,
                ..expected
            }),
            Some(Selection {
                selected: 1,
                ..expected
            }),
        ] {
            assert_eq!(observe(selection), Observation::Ambiguous);
        }
        assert_eq!(
            observe_selection(before, expected, Some(expected), || false),
            Observation::Ambiguous
        );
        assert_eq!(
            observe_selection(before, expected, Some(expected), || true),
            Observation::Inserted
        );
    }

    #[test]
    fn ambiguous_and_invalid_replacements_never_arm_return() {
        let before = Selection {
            start: 2,
            selected: 3,
            count: 5,
        };
        for units in [0, 3, 8193] {
            assert_eq!(before.after_replacing(units), None);
        }
        for invalid in [
            Selection {
                start: -1,
                ..before
            },
            Selection { start: 3, ..before },
            Selection {
                selected: -1,
                ..before
            },
            Selection {
                start: isize::MAX,
                ..before
            },
            Selection {
                count: isize::MAX,
                ..before
            },
        ] {
            assert_eq!(invalid.after_replacing(8), None);
        }
    }

    #[test]
    fn delayed_insertion_can_succeed_but_focus_loss_and_uncertainty_are_terminal() {
        let canceled = AtomicBool::new(false);
        for (observation, result) in [
            (Observation::Inserted, Ok(())),
            (Observation::Changed, Err(SubmitOutcome::Changed)),
            (Observation::Ambiguous, Err(SubmitOutcome::Unconfirmed)),
        ] {
            let mut samples = [Observation::Waiting, observation].into_iter();
            assert_eq!(
                wait_for_insertion(&canceled, Instant::now() + CONFIRMATION_LIMIT, || samples
                    .next()
                    .unwrap()),
                result
            );
            assert!(samples.next().is_none());
        }
    }

    #[test]
    fn escape_during_lookup_and_late_callbacks_never_authorize_return() {
        let canceled = AtomicBool::new(false);
        assert_eq!(
            wait_for_insertion(&canceled, Instant::now(), || panic!("expired")),
            Err(SubmitOutcome::TimedOut)
        );
        let deadline = Instant::now() + CONFIRMATION_LIMIT;
        assert_eq!(
            wait_for_insertion(&canceled, deadline, || {
                canceled.store(true, Ordering::Release);
                Observation::Inserted
            }),
            Err(SubmitOutcome::Canceled)
        );
        assert_eq!(
            wait_for_insertion(&canceled, deadline, || panic!("canceled")),
            Err(SubmitOutcome::Canceled)
        );
    }
}
