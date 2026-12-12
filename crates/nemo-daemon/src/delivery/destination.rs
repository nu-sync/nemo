//! Per-dictation destination, captured at Stop. No app, window, selection or field
//! value leaves this module. AX calls are bounded and never run on the UI thread.

use super::{DeliveryOutcome, is_accessibility_trusted, post_command_v};
use anyhow::{Result, ensure};
use dispatch2::{DispatchQoS, DispatchQueue, GlobalQueueIdentifier};
use objc2::rc::{Retained, autoreleasepool};
use objc2_app_kit::{NSPasteboard, NSRunningApplication, NSWorkspace};
use objc2_core_foundation::{CFArray, CFBoolean, CFGetTypeID, CFRetained, CFString, CFType};
use std::{
    fmt,
    ptr::{self, NonNull},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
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
        generation: isize,
    ) -> Result<DeliveryOutcome> {
        let pid = match &self.0 {
            Target::Editor(Some(editor)) if editor.active() && editor.before_paste() => editor.pid,
            Target::Setup(_) => std::process::id() as i32,
            _ => return Ok(DeliveryOutcome::CopiedTargetChanged),
        };
        let mut current = true;
        let posted = post_command_v(pid, canceled, || {
            current = clipboard_unchanged(generation);
            current && frontmost_pid() == Some(pid) && self.valid()
        })?;
        ensure!(current, "Clipboard changed before paste.");
        if posted {
            Ok(DeliveryOutcome::Pasted)
        } else if canceled.load(Ordering::Acquire) {
            Ok(DeliveryOutcome::CanceledBeforePaste)
        } else {
            Ok(DeliveryOutcome::CopiedTargetChanged)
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
            snapshot: Mutex::new(Some(rx)),
        })
    }

    fn active(&self) -> bool {
        !self.app.isTerminated() && frontmost().as_deref() == Some(&*self.app)
    }

    fn before_paste(&self) -> bool {
        // On very short, already-settled recordings the snapshot may be in
        // flight. Bound any extra wait independently of the remote editor.
        let Some(rx) = self.snapshot.lock().ok().and_then(|mut slot| slot.take()) else {
            return false;
        };
        let stop = rx.recv_timeout(AX_TIMEOUT).unwrap_or_default();
        stop.permits(&Focus::read(self.pid))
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
}

fn agrees_if_known<T: Eq>(a: &Option<T>, b: &Option<T>) -> bool {
    !matches!((a, b), (Some(a), Some(b)) if a != b)
}

// AX calls are local IPC to potentially busy applications. Apply the timeout
// independently to each object, never globally to Nemo or other AX clients.
const AX_TIMEOUT: Duration = Duration::from_millis(4);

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
        for moved in [
            focused(Some(false), Some(1), Some(7)),
            focused(Some(true), Some(2), Some(7)),
            focused(Some(true), Some(1), Some(8)),
            focused(Some(true), Some(2), None),
        ] {
            assert!(!stop.permits(&moved));
        }

        // App-level identity was already verified. Editors may withhold AX
        // details. Known changes still veto paste.
        for hidden in [
            focused(Some(true), Some(1), None),
            focused(None, None, None),
        ] {
            assert!(stop.permits(&hidden));
            assert!(hidden.permits(&stop));
        }
    }

    #[test]
    fn missing_app_and_simulated_targets_cannot_authorize_system_dispatch() {
        let canceled = AtomicBool::new(false);
        for target in [
            DeliveryTarget::default(),
            DeliveryTarget(Target::Editor(None)),
        ] {
            let outcome = target.paste(&canceled, 0).unwrap();
            assert_eq!(outcome, DeliveryOutcome::CopiedTargetChanged);
            assert!(!format!("{target:?}").contains("secret"));
        }
    }
}
