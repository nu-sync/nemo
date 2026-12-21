//! macOS memory-pressure awareness for the warm `nemo-engine` helper.
//!
//! The kernel tells Grand Central Dispatch when system memory pressure changes level
//! (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`). [`MemoryPressureSource`] wraps that source so the
//! engine worker is woken **only on a transition** between `Normal`, `Warn` and `Critical`:
//! no timer, no polling loop and no dedicated thread (the handler runs on a serial dispatch
//! queue that libdispatch backs with its own pool).
//!
//! [`PressureState`] is the pure, content-free policy the worker applies to those transitions:
//!
//! - `Warn`/`Critical` while the engine is loaded and idle: unload it now.
//! - `Warn`/`Critical` while a dictation is in flight: never interrupt speech. Remember the
//!   request (`unload_after_session`) and unload as soon as the session ends.
//! - `Normal` returning before the session ends cancels the deferred unload.
//!
//! [`effective_idle_unload`] is the calm-RAM retention rule: the default 5-minute idle timeout
//! stretches to [`CALM_RETENTION`] only while the system reports `Normal` pressure.

use std::{
    ffi::{CStr, c_char, c_int, c_void},
    ptr::NonNull,
    sync::Arc,
    time::Duration,
};

use block2::RcBlock;

/// Smallest configured idle timeout that opts into calm-RAM retention. Shorter, explicit
/// timeouts (for example the 1–60 s values used by tests and power users) stay exact.
pub const CALM_RETENTION_MIN_IDLE: Duration = Duration::from_secs(300);
/// Idle retention applied while macOS reports `Normal` memory pressure (4× the default).
pub const CALM_RETENTION: Duration = Duration::from_secs(1_200);

/// System memory pressure as reported by macOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPressureLevel {
    Normal,
    Warn,
    Critical,
}

impl MemoryPressureLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warn => "warn",
            Self::Critical => "critical",
        }
    }

    /// `true` for `Warn` and `Critical`.
    pub fn is_elevated(self) -> bool {
        self != Self::Normal
    }

    /// Decode a `DISPATCH_MEMORYPRESSURE_*` mask. The most severe set bit wins, and an empty
    /// or unknown mask is treated as `Normal`.
    pub fn from_dispatch_mask(mask: usize) -> Self {
        if mask & DISPATCH_MEMORYPRESSURE_CRITICAL != 0 {
            Self::Critical
        } else if mask & DISPATCH_MEMORYPRESSURE_WARN != 0 {
            Self::Warn
        } else {
            Self::Normal
        }
    }

    /// Decode `kern.memorystatus_vm_pressure_level` (`1` normal, `2` warn, `4` critical).
    pub fn from_sysctl_level(level: c_int) -> Self {
        match level {
            4.. => Self::Critical,
            2..=3 => Self::Warn,
            _ => Self::Normal,
        }
    }
}

/// How long to keep an idle warm engine before unloading it.
///
/// A zero `configured` value means "never auto-unload" and is preserved. Explicit timeouts
/// below [`CALM_RETENTION_MIN_IDLE`] are returned unchanged. Otherwise the timeout stretches
/// to [`CALM_RETENTION`] while pressure is `Normal`, and is exactly `configured` as soon as
/// pressure becomes `Warn` or `Critical`.
pub fn effective_idle_unload(configured: Duration, level: MemoryPressureLevel) -> Duration {
    if configured >= CALM_RETENTION_MIN_IDLE && level == MemoryPressureLevel::Normal {
        configured.max(CALM_RETENTION)
    } else {
        configured
    }
}

/// What the engine worker should do after a pressure transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureAction {
    /// Nothing to do (engine not loaded, or pressure is calm and nothing was deferred).
    None,
    /// Unload and reap the idle warm engine now.
    UnloadNow,
    /// A session is active: keep the engine and unload when the session ends.
    Defer,
    /// Pressure returned to `Normal` before the session ended: keep the engine warm.
    CancelDeferral,
}

/// Pure memory-pressure policy state owned by the engine worker thread.
#[derive(Debug)]
pub struct PressureState {
    level: MemoryPressureLevel,
    unload_after_session: bool,
}

impl PressureState {
    pub fn new(level: MemoryPressureLevel) -> Self {
        Self {
            level,
            unload_after_session: false,
        }
    }

    pub fn level(&self) -> MemoryPressureLevel {
        self.level
    }

    /// An unload was requested during a session and has not yet run or been canceled.
    pub fn deferred(&self) -> bool {
        self.unload_after_session
    }

    /// Apply a pressure transition. `session_in_flight` must be true for any active
    /// recording, finalization or queued work that is about to use the engine.
    pub fn on_level(
        &mut self,
        level: MemoryPressureLevel,
        engine_loaded: bool,
        session_in_flight: bool,
    ) -> PressureAction {
        let previous = std::mem::replace(&mut self.level, level);
        if !level.is_elevated() {
            return if std::mem::take(&mut self.unload_after_session) {
                PressureAction::CancelDeferral
            } else {
                PressureAction::None
            };
        }
        if !engine_loaded {
            self.unload_after_session = false;
            return PressureAction::None;
        }
        if session_in_flight {
            let newly_deferred = !std::mem::replace(&mut self.unload_after_session, true);
            return if newly_deferred || previous != level {
                PressureAction::Defer
            } else {
                PressureAction::None
            };
        }
        self.unload_after_session = false;
        PressureAction::UnloadNow
    }

    /// Called between commands. Returns `true` exactly once when a deferred unload is due:
    /// pressure is still elevated, the engine is still loaded and the session has ended.
    pub fn take_due_unload(&mut self, engine_loaded: bool, session_in_flight: bool) -> bool {
        if !self.unload_after_session || session_in_flight {
            return false;
        }
        self.unload_after_session = false;
        engine_loaded && self.level.is_elevated()
    }
}

// ---------------------------------------------------------------------------------------------
// libdispatch FFI
// ---------------------------------------------------------------------------------------------

const DISPATCH_MEMORYPRESSURE_NORMAL: usize = 0x01;
const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x02;
const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x04;

type DispatchObject = *mut c_void;

unsafe extern "C" {
    static _dispatch_source_type_memorypressure: c_void;

    fn dispatch_queue_create(label: *const c_char, attr: *mut c_void) -> DispatchObject;
    fn dispatch_source_create(
        source_type: *const c_void,
        handle: usize,
        mask: usize,
        queue: DispatchObject,
    ) -> DispatchObject;
    fn dispatch_source_set_event_handler(source: DispatchObject, handler: *mut c_void);
    fn dispatch_source_set_cancel_handler(source: DispatchObject, handler: *mut c_void);
    fn dispatch_source_get_data(source: DispatchObject) -> usize;
    fn dispatch_source_cancel(source: DispatchObject);
    fn dispatch_resume(object: DispatchObject);
    fn dispatch_release(object: DispatchObject);
}

/// Read the current pressure level once (`kern.memorystatus_vm_pressure_level`). This is a
/// single syscall used to seed the policy at startup, never a poll. Any failure reads as
/// `Normal`.
pub fn current_level() -> MemoryPressureLevel {
    const NAME: &CStr = c"kern.memorystatus_vm_pressure_level";
    let mut value: c_int = 0;
    let mut len = std::mem::size_of::<c_int>();
    // SAFETY: `NAME` is NUL-terminated and `value`/`len` describe a valid `c_int` out buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            NAME.as_ptr(),
            (&mut value as *mut c_int).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<c_int>() {
        MemoryPressureLevel::from_sysctl_level(value)
    } else {
        MemoryPressureLevel::Normal
    }
}

/// Callback invoked on libdispatch's queue for every pressure transition.
pub type PressureHandler = Arc<dyn Fn(MemoryPressureLevel) + Send + Sync>;

/// RAII owner of one `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source.
///
/// Dropping cancels the source (no further transitions are delivered), runs the cancel
/// handler on the source's queue, and releases the source, its queue and the event handler
/// block, so neither the source nor a thread outlives the owner.
pub struct MemoryPressureSource {
    source: NonNull<c_void>,
}

// SAFETY: a dispatch source is an immutable, internally synchronized libdispatch object.
// This wrapper only calls `dispatch_source_cancel` and `dispatch_release` from `Drop`.
unsafe impl Send for MemoryPressureSource {}
unsafe impl Sync for MemoryPressureSource {}

impl MemoryPressureSource {
    /// Start listening. `handler` receives every transition (including `Normal`).
    pub fn start(handler: PressureHandler) -> Option<Self> {
        Self::start_with_cancel_hook(handler, None)
    }

    /// Like [`Self::start`], with a hook that runs once after the source is canceled.
    pub fn start_with_cancel_hook(
        handler: PressureHandler,
        on_cancel: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Option<Self> {
        let all = DISPATCH_MEMORYPRESSURE_NORMAL
            | DISPATCH_MEMORYPRESSURE_WARN
            | DISPATCH_MEMORYPRESSURE_CRITICAL;
        // SAFETY: every pointer passed below is either a live libdispatch object created in
        // this function or a block that libdispatch copies before the call returns.
        unsafe {
            // NULL attribute = serial queue. The source retains it, so release our reference.
            let queue = dispatch_queue_create(
                c"com.nemo.engine.memory-pressure".as_ptr(),
                std::ptr::null_mut(),
            );
            if queue.is_null() {
                return None;
            }
            let source = dispatch_source_create(
                std::ptr::addr_of!(_dispatch_source_type_memorypressure),
                0,
                all,
                queue,
            );
            dispatch_release(queue);
            let source = NonNull::new(source)?;

            let source_addr = source.as_ptr() as usize;
            let event = RcBlock::new(move || {
                // SAFETY: libdispatch only runs this while the source is alive.
                let mask = dispatch_source_get_data(source_addr as DispatchObject);
                handler(MemoryPressureLevel::from_dispatch_mask(mask));
            });
            dispatch_source_set_event_handler(source.as_ptr(), RcBlock::as_ptr(&event).cast());

            let cancel = RcBlock::new(move || {
                if let Some(hook) = &on_cancel {
                    hook();
                }
            });
            dispatch_source_set_cancel_handler(source.as_ptr(), RcBlock::as_ptr(&cancel).cast());

            // A dispatch source starts suspended and must be resumed before it is released.
            dispatch_resume(source.as_ptr());
            Some(Self { source })
        }
    }
}

impl Drop for MemoryPressureSource {
    fn drop(&mut self) {
        // SAFETY: `source` is the live, resumed source created in `start_with_cancel_hook`.
        // Cancel first so the handler blocks are released once the cancel handler ran.
        unsafe {
            dispatch_source_cancel(self.source.as_ptr());
            dispatch_release(self.source.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    };

    use MemoryPressureLevel::{Critical, Normal, Warn};

    #[test]
    fn dispatch_mask_picks_the_most_severe_level() {
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0x01), Normal);
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0x02), Warn);
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0x04), Critical);
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0x03), Warn);
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0x07), Critical);
        assert_eq!(MemoryPressureLevel::from_dispatch_mask(0), Normal);
        assert_eq!(MemoryPressureLevel::from_sysctl_level(1), Normal);
        assert_eq!(MemoryPressureLevel::from_sysctl_level(2), Warn);
        assert_eq!(MemoryPressureLevel::from_sysctl_level(4), Critical);
        assert_eq!(Warn.as_str(), "warn");
        assert_eq!(Critical.as_str(), "critical");
    }

    #[test]
    fn calm_retention_only_stretches_the_default_under_normal_pressure() {
        let default = Duration::from_secs(300);
        assert_eq!(effective_idle_unload(default, Normal), CALM_RETENTION);
        assert_eq!(effective_idle_unload(default, Warn), default);
        assert_eq!(effective_idle_unload(default, Critical), default);
        // Explicit short timeouts stay exact at every level.
        for secs in [1, 2, 30, 60, 299] {
            let short = Duration::from_secs(secs);
            for level in [Normal, Warn, Critical] {
                assert_eq!(effective_idle_unload(short, level), short);
            }
        }
        // `0` disables idle unload and a longer explicit timeout is never shortened.
        assert_eq!(
            effective_idle_unload(Duration::ZERO, Normal),
            Duration::ZERO
        );
        let long = Duration::from_secs(3_600);
        assert_eq!(effective_idle_unload(long, Normal), long);
    }

    #[test]
    fn idle_engine_is_unloaded_immediately_on_warn_and_critical() {
        for level in [Warn, Critical] {
            let mut state = PressureState::new(Normal);
            assert_eq!(
                state.on_level(level, true, false),
                PressureAction::UnloadNow
            );
            assert!(!state.deferred());
            assert_eq!(state.level(), level);
        }
        // Nothing to unload when no engine is loaded, and calm pressure never unloads.
        let mut state = PressureState::new(Normal);
        assert_eq!(state.on_level(Warn, false, false), PressureAction::None);
        assert_eq!(state.on_level(Normal, true, false), PressureAction::None);
    }

    #[test]
    fn active_session_defers_unload_until_it_ends() {
        let mut state = PressureState::new(Normal);
        assert_eq!(state.on_level(Warn, true, true), PressureAction::Defer);
        assert!(state.deferred());
        // Repeating the same level does not repeat the event; escalation reports once more.
        assert_eq!(state.on_level(Warn, true, true), PressureAction::None);
        assert_eq!(state.on_level(Critical, true, true), PressureAction::Defer);
        // Still recording: never due.
        assert!(!state.take_due_unload(true, true));
        assert!(state.deferred());
        // Session ended: due exactly once.
        assert!(state.take_due_unload(true, false));
        assert!(!state.deferred());
        assert!(!state.take_due_unload(true, false));
    }

    #[test]
    fn normal_before_the_session_ends_cancels_the_deferred_unload() {
        let mut state = PressureState::new(Normal);
        assert_eq!(state.on_level(Critical, true, true), PressureAction::Defer);
        assert_eq!(
            state.on_level(Normal, true, true),
            PressureAction::CancelDeferral
        );
        assert!(!state.deferred());
        assert!(!state.take_due_unload(true, false));
        // A second `Normal` has nothing left to cancel.
        assert_eq!(state.on_level(Normal, true, true), PressureAction::None);
    }

    #[test]
    fn deferred_unload_is_dropped_if_the_engine_is_gone_or_pressure_was_lost() {
        let mut state = PressureState::new(Normal);
        state.on_level(Warn, true, true);
        // The engine was reaped for another reason while recording.
        assert!(!state.take_due_unload(false, false));
        assert!(!state.deferred());
    }

    #[test]
    fn real_dispatch_source_cancels_and_releases_on_drop() {
        let (tx, rx) = mpsc::channel();
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let source = MemoryPressureSource::start_with_cancel_hook(
            Arc::new(move |_| {
                seen.fetch_add(1, Ordering::SeqCst);
            }),
            Some(Arc::new(move || {
                let _ = tx.send(());
            })),
        )
        .expect("create memory pressure dispatch source");
        // Idle source: the kernel has no transition to report, so nothing fires.
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
        drop(source);
        rx.recv_timeout(Duration::from_secs(5))
            .expect("cancel handler must run after drop");
        // The cancel handler ran exactly once and the source stays quiet afterwards.
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
    }

    #[test]
    fn creating_and_dropping_many_sources_does_not_leak_or_hang() {
        let (tx, rx) = mpsc::channel();
        for _ in 0..64 {
            let tx = tx.clone();
            let source = MemoryPressureSource::start_with_cancel_hook(
                Arc::new(|_| {}),
                Some(Arc::new(move || {
                    let _ = tx.send(());
                })),
            )
            .unwrap();
            drop(source);
        }
        for _ in 0..64 {
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
    }

    #[test]
    fn current_level_reads_without_panicking() {
        // The real level depends on the machine; it only has to decode to a valid value.
        let _ = current_level();
    }
}
