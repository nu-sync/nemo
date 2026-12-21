//! Zero-idle-wakeup Right Option hotkey state machine and macOS `NSEvent` monitor.
//!
//! Supports hybrid Tap-vs-Hold (Push-to-Talk + Latch Toggle):
//! - Pressing Right Option alone from Idle emits [`HotkeyAction::Prewarm`] (silent engine
//!   warm-up; no recording UI, cue, or mic capture) and arms a single cancelable 220 ms
//!   one-shot GCD timer (`HOLD_THRESHOLD`).
//! - Any other key, modifier, or mouse button before 220 ms cancels the hold timer and
//!   transitions to `PressedInChord` with zero recording action fired.
//! - Releasing Right Option alone before 220 ms emits [`HotkeyAction::StartLatched`]
//!   (hands-free toggle mode; next Right Option tap emits [`HotkeyAction::Stop`],
//!   Right Cmd + Right Option emits [`HotkeyAction::StopWithAudio`], Escape cancels).
//! - Holding Right Option alone for >= 220 ms transitions to `HoldRecording` and emits
//!   [`HotkeyAction::StartHold`]. Releasing Right Option emits [`HotkeyAction::Stop`].
//!   Pressing Right Command while holding upgrades cleanly to [`HotkeyAction::StopWithAudio`].
//!   Pressing Escape while holding emits [`HotkeyAction::Cancel`] and ignores key-up.
//!
//! While idle, ONLY `NSEventMask::FlagsChanged` is installed globally/locally — ZERO
//! global `KeyDown` or mouse-down wakeups and ZERO active timers exist while idle!
//!
//! Dynamic auxiliary monitors:
//! - Chord-cancellation monitor (`KeyDown | Left/Right/OtherMouseDown`) is installed
//!   ONLY for the brief window while Right Option is physically held down, and
//!   removed immediately upon release or chord cancellation.
//! - Escape-cancellation monitor (`KeyDown`) is installed ONLY while a dictation is
//!   actively Recording or Transcribing, and removed immediately on return to Idle.

use crate::delivery::is_accessibility_trusted;
use anyhow::{Context, Result, bail, ensure};
use block2::RcBlock;
use dispatch2::{
    _dispatch_source_type_timer, DispatchObject, DispatchQueue, DispatchRetained, DispatchSource,
    DispatchTime,
};
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_app_kit::{NSEvent, NSEventMask, NSEventType};
use std::{
    cell::RefCell,
    ffi::c_void,
    ptr::NonNull,
    rc::{Rc, Weak},
    sync::Arc,
    time::Duration,
};

pub const RIGHT_OPTION_KEYCODE: u16 = 61;
pub const RIGHT_COMMAND_KEYCODE: u16 = 54;
pub const ESCAPE_KEYCODE: u16 = 53;

/// Hold duration distinguishing a quick latched tap (`< 220 ms`) from Push-to-Talk (`>= 220 ms`).
pub const HOLD_THRESHOLD: Duration = Duration::from_millis(220);

/// Coalesced timer leeway (nanoseconds) for the one-shot 220 ms hold timer.
const HOLD_TIMER_LEEWAY_NS: u64 = 2_000_000;

// Apple IOLLEvent.h device-dependent modifier flags.
pub const RIGHT_OPTION_FLAG: u64 = 0x40;
pub const LEFT_OPTION_FLAG: u64 = 0x20;
pub const RIGHT_COMMAND_FLAG: u64 = 0x10;
pub const LEFT_COMMAND_FLAG: u64 = 0x08;
const COMMAND_MASK: u64 = 1 << 20;
/// Left Option | Shift | Control | Command | Function (excludes Caps Lock 1<<16).
pub const OTHER_MODIFIERS: u64 =
    LEFT_OPTION_FLAG | (1 << 17) | (1 << 18) | COMMAND_MASK | (1 << 23);
/// Non-Right-Command, non-Right-Option modifiers (excludes Caps Lock 1<<16).
const OTHER_MODIFIERS_EXCLUDING_RCMD: u64 =
    LEFT_OPTION_FLAG | LEFT_COMMAND_FLAG | (1 << 17) | (1 << 18) | (1 << 23);

fn has_other_modifiers_excluding_rcmd(flags: u64) -> bool {
    (flags & OTHER_MODIFIERS_EXCLUDING_RCMD) != 0
        || ((flags & COMMAND_MASK) != 0 && (flags & RIGHT_COMMAND_FLAG) == 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    /// Legacy toggle action kept for compatibility with existing callers/specs.
    Toggle,
    /// Silent engine pre-warm hint when Right Option is pressed alone from Idle.
    /// Must NOT open the microphone, flash recording UI, or play sound cues.
    Prewarm,
    /// Quick tap release (`< HOLD_THRESHOLD`) from Idle: start hands-free latched dictation.
    StartLatched,
    /// Held alone (`>= HOLD_THRESHOLD`) from Idle: start Push-to-Talk dictation.
    StartHold,
    /// Stop an active recording (latched second tap release or Push-to-Talk release).
    Stop,
    /// Stop an active recording and paste the recording as a file (`Right Cmd + Right Option`).
    StopWithAudio,
    Cancel,
}

/// Which auxiliary `NSEvent` monitor mask should be installed alongside `FlagsChanged`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxMonitorMode {
    /// Idle & Right Option released: ZERO KeyDown / MouseDown monitors installed!
    None,
    /// Dictation active (Recording/Transcribing), Right Option released: KeyDown for Escape only.
    EscapeOnly,
    /// Idle & Right Option held: temporary KeyDown + MouseDown to detect Option chords.
    ChordOnly,
    /// Dictation active & Right Option held: temporary KeyDown + MouseDown for Escape + chords.
    ChordAndEscape,
}

impl AuxMonitorMode {
    pub fn event_mask(self) -> Option<NSEventMask> {
        match self {
            Self::None => None,
            Self::EscapeOnly => Some(NSEventMask::KeyDown),
            Self::ChordOnly | Self::ChordAndEscape => Some(
                NSEventMask::KeyDown
                    | NSEventMask::LeftMouseDown
                    | NSEventMask::RightMouseDown
                    | NSEventMask::OtherMouseDown,
            ),
        }
    }

    /// Coalesced live WindowServer `NSEventMask` installed for this mode.
    ///
    /// While `None` (idle) installs ZERO monitors (preserving zero idle wakeups),
    /// any active mode (`EscapeOnly`, `ChordOnly`, `ChordAndEscape`) shares a single
    /// `KeyDown | MouseDown` mask so pressing and releasing Right Option to Stop
    /// while recording performs ZERO synchronous WindowServer monitor swaps.
    pub fn live_install_mask(self) -> Option<NSEventMask> {
        match self {
            Self::None => None,
            Self::EscapeOnly | Self::ChordOnly | Self::ChordAndEscape => Some(
                NSEventMask::KeyDown
                    | NSEventMask::LeftMouseDown
                    | NSEventMask::RightMouseDown
                    | NSEventMask::OtherMouseDown,
            ),
        }
    }
}

/// Returns `true` iff transitioning from `current_mask` to `desired` requires
/// removing and/or re-registering global/local `NSEvent` monitors with WindowServer.
pub fn needs_aux_monitor_swap(current_mask: Option<NSEventMask>, desired: AuxMonitorMode) -> bool {
    current_mask != desired.live_install_mask()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TapPhase {
    #[default]
    Released,
    /// Idle & Right Option pressed alone; 220 ms hold timer is armed (chord-cancelable).
    RightOptionPendingHold,
    /// Right Option held `>= 220 ms` from Idle; Push-to-Talk recording started.
    HoldRecording,
    /// Right Command added during `HoldRecording`; releasing either fires `StopWithAudio`.
    HoldAudioPair,
    /// Active (latched/recording/transcribing) & only Right Option is held (candidate for `Stop` or `AudioPair`).
    RightOptionAlone,
    /// Only Right Command is held while active (candidate to upgrade to `AudioPair` if Right Option joins).
    RightCommandAlone,
    /// Both Right Command and Right Option are held together while active (no other key/modifier/mouse).
    AudioPair,
    /// `StopWithAudio` fired on first key release; ignore remaining held modifier until both release.
    AudioConsumed,
    PressedInChord,
}

/// Pure, platform-independent hotkey state machine.
#[derive(Default)]
pub struct HotkeyStateMachine {
    tap: TapPhase,
    cancel_active: bool,
    hold_generation: u64,
}

impl HotkeyStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `Some(generation)` iff a one-shot 220 ms hold timer should be armed right now.
    /// Always `None` while idle with Right Option released, in a chord, or during active dictation.
    pub fn pending_hold_generation(&self) -> Option<u64> {
        (self.tap == TapPhase::RightOptionPendingHold && !self.cancel_active)
            .then_some(self.hold_generation)
    }

    pub fn aux_mode(&self) -> AuxMonitorMode {
        let need_chord = matches!(
            self.tap,
            TapPhase::RightOptionPendingHold
                | TapPhase::HoldRecording
                | TapPhase::HoldAudioPair
                | TapPhase::RightOptionAlone
                | TapPhase::RightCommandAlone
                | TapPhase::AudioPair
        );
        match (need_chord, self.cancel_active) {
            (false, false) => AuxMonitorMode::None,
            (false, true) => AuxMonitorMode::EscapeOnly,
            (true, false) => AuxMonitorMode::ChordOnly,
            (true, true) => AuxMonitorMode::ChordAndEscape,
        }
    }

    pub fn set_cancel_active(&mut self, active: bool) -> AuxMonitorMode {
        let was_active = self.cancel_active;
        self.cancel_active = active;
        if active && self.tap == TapPhase::RightOptionPendingHold {
            // An external Start (e.g. CLI/menu) arrived during the 220 ms hold window.
            self.hold_generation = self.hold_generation.wrapping_add(1);
            self.tap = TapPhase::RightOptionAlone;
        } else if was_active && !active {
            // Dictation finished or canceled while a modifier was still held: ignore its release
            // so it never accidentally starts a new recording or fires a stray Stop.
            self.tap = match self.tap {
                TapPhase::HoldRecording
                | TapPhase::RightOptionAlone
                | TapPhase::RightCommandAlone => TapPhase::PressedInChord,
                TapPhase::HoldAudioPair | TapPhase::AudioPair => TapPhase::AudioConsumed,
                other => other,
            };
        }
        self.aux_mode()
    }

    /// Fire when the 220 ms hold timer elapses for `generation`.
    /// Stale generations or non-pending phases are safe no-ops.
    pub fn on_hold_timeout(&mut self, generation: u64) -> (Option<HotkeyAction>, AuxMonitorMode) {
        if self.tap == TapPhase::RightOptionPendingHold
            && !self.cancel_active
            && self.hold_generation == generation
        {
            self.tap = TapPhase::HoldRecording;
            (Some(HotkeyAction::StartHold), self.aux_mode())
        } else {
            (None, self.aux_mode())
        }
    }

    pub fn on_flags_changed(
        &mut self,
        keycode: u16,
        flags: u64,
    ) -> (Option<HotkeyAction>, AuxMonitorMode) {
        let ropt = (flags & RIGHT_OPTION_FLAG) != 0;
        let rcmd = (flags & RIGHT_COMMAND_FLAG) != 0;
        let other = has_other_modifiers_excluding_rcmd(flags);

        // Once Push-to-Talk has started (`HoldRecording` / `HoldAudioPair`), stray modifiers
        // must never swallow the Right Option release and leave the microphone stuck open.
        match self.tap {
            TapPhase::HoldRecording => {
                if !ropt {
                    self.tap = if rcmd || other {
                        TapPhase::PressedInChord
                    } else {
                        TapPhase::Released
                    };
                    return (Some(HotkeyAction::Stop), self.aux_mode());
                }
                if rcmd && !other {
                    self.tap = TapPhase::HoldAudioPair;
                }
                return (None, self.aux_mode());
            }
            TapPhase::HoldAudioPair => {
                if !ropt && !rcmd {
                    self.tap = if other {
                        TapPhase::PressedInChord
                    } else {
                        TapPhase::Released
                    };
                    return (Some(HotkeyAction::StopWithAudio), self.aux_mode());
                }
                if !ropt || !rcmd {
                    self.tap = TapPhase::AudioConsumed;
                    return (Some(HotkeyAction::StopWithAudio), self.aux_mode());
                }
                return (None, self.aux_mode());
            }
            _ => {}
        }

        if keycode != RIGHT_OPTION_KEYCODE && keycode != RIGHT_COMMAND_KEYCODE {
            self.mark_chord();
            return (None, self.aux_mode());
        }

        if other {
            if self.tap == TapPhase::RightOptionPendingHold {
                self.hold_generation = self.hold_generation.wrapping_add(1);
            }
            self.tap = if ropt || rcmd {
                TapPhase::PressedInChord
            } else {
                TapPhase::Released
            };
            return (None, self.aux_mode());
        }

        // Idle: Right Option starts the 220 ms tap-vs-hold window + silent Prewarm.
        // Right Command never activates aux monitors or starts dictation.
        if !self.cancel_active {
            if keycode == RIGHT_COMMAND_KEYCODE {
                if ropt {
                    if self.tap == TapPhase::RightOptionPendingHold {
                        self.hold_generation = self.hold_generation.wrapping_add(1);
                    }
                    self.tap = TapPhase::PressedInChord;
                } else if !rcmd
                    && matches!(self.tap, TapPhase::PressedInChord | TapPhase::AudioConsumed)
                {
                    self.tap = TapPhase::Released;
                }
                return (None, self.aux_mode());
            }
            // Right Option event while idle.
            if ropt {
                let mut action = None;
                self.tap = match (self.tap, rcmd) {
                    (_, true) | (TapPhase::PressedInChord | TapPhase::AudioConsumed, false) => {
                        if self.tap == TapPhase::RightOptionPendingHold {
                            self.hold_generation = self.hold_generation.wrapping_add(1);
                        }
                        TapPhase::PressedInChord
                    }
                    (TapPhase::Released, false) => {
                        self.hold_generation = self.hold_generation.wrapping_add(1);
                        action = Some(HotkeyAction::Prewarm);
                        TapPhase::RightOptionPendingHold
                    }
                    (TapPhase::RightOptionPendingHold, false) => TapPhase::RightOptionPendingHold,
                    _ => TapPhase::PressedInChord,
                };
                return (action, self.aux_mode());
            } else {
                let start_latched = self.tap == TapPhase::RightOptionPendingHold && !rcmd;
                if self.tap == TapPhase::RightOptionPendingHold {
                    self.hold_generation = self.hold_generation.wrapping_add(1);
                }
                self.tap = if rcmd {
                    TapPhase::PressedInChord
                } else {
                    TapPhase::Released
                };
                let action = start_latched.then_some(HotkeyAction::StartLatched);
                return (action, self.aux_mode());
            }
        }

        // Active (Recording/Transcribing): plain Right Option -> Stop;
        // Right Command + Right Option -> StopWithAudio on first release.
        let action = match (self.tap, ropt, rcmd) {
            (TapPhase::Released, true, false) => {
                self.tap = TapPhase::RightOptionAlone;
                None
            }
            (TapPhase::Released, false, true) => {
                self.tap = TapPhase::RightCommandAlone;
                None
            }
            (TapPhase::Released, true, true) => {
                self.tap = TapPhase::AudioPair;
                None
            }
            (TapPhase::Released, false, false) => None,

            (TapPhase::RightOptionAlone, true, false) => None,
            (TapPhase::RightOptionAlone, true, true) => {
                self.tap = TapPhase::AudioPair;
                None
            }
            (TapPhase::RightOptionAlone, false, false) => {
                self.tap = TapPhase::Released;
                Some(HotkeyAction::Stop)
            }
            (TapPhase::RightOptionAlone, false, true) => {
                // Right Option released in the same event Right Command went down.
                self.tap = TapPhase::PressedInChord;
                None
            }

            (TapPhase::RightCommandAlone, false, true) => None,
            (TapPhase::RightCommandAlone, true, true) => {
                self.tap = TapPhase::AudioPair;
                None
            }
            (TapPhase::RightCommandAlone, false, false) => {
                self.tap = TapPhase::Released;
                None
            }
            (TapPhase::RightCommandAlone, true, false) => {
                self.tap = TapPhase::PressedInChord;
                None
            }

            (TapPhase::AudioPair, true, true) => None,
            (TapPhase::AudioPair, true, false) | (TapPhase::AudioPair, false, true) => {
                self.tap = TapPhase::AudioConsumed;
                Some(HotkeyAction::StopWithAudio)
            }
            (TapPhase::AudioPair, false, false) => {
                self.tap = TapPhase::Released;
                Some(HotkeyAction::StopWithAudio)
            }

            (TapPhase::AudioConsumed, false, false) | (TapPhase::PressedInChord, false, false) => {
                self.tap = TapPhase::Released;
                None
            }
            (TapPhase::AudioConsumed, _, _) | (TapPhase::PressedInChord, _, _) => None,

            // Handled above, unreachable here.
            (TapPhase::RightOptionPendingHold, _, _) => {
                self.hold_generation = self.hold_generation.wrapping_add(1);
                self.tap = if ropt || rcmd {
                    TapPhase::PressedInChord
                } else {
                    TapPhase::Released
                };
                None
            }
            (TapPhase::HoldRecording | TapPhase::HoldAudioPair, _, _) => None,
        };
        (action, self.aux_mode())
    }

    pub fn on_key_down(
        &mut self,
        keycode: u16,
        flags: u64,
    ) -> (Option<HotkeyAction>, AuxMonitorMode) {
        // Escape during Push-to-Talk cancels immediately and ignores subsequent key-up.
        if matches!(self.tap, TapPhase::HoldRecording | TapPhase::HoldAudioPair) {
            if keycode == ESCAPE_KEYCODE && !has_other_modifiers_excluding_rcmd(flags) {
                self.tap = if self.tap == TapPhase::HoldAudioPair {
                    TapPhase::AudioConsumed
                } else {
                    TapPhase::PressedInChord
                };
                return (Some(HotkeyAction::Cancel), self.aux_mode());
            }
            // Ignore non-Escape keys while PTT is active so release still stops recording.
            return (None, self.aux_mode());
        }
        if !matches!(self.tap, TapPhase::Released) {
            self.mark_chord();
            return (None, self.aux_mode());
        }
        let plain_escape = keycode == ESCAPE_KEYCODE
            && self.cancel_active
            && (flags & (RIGHT_OPTION_FLAG | OTHER_MODIFIERS)) == 0;
        let action = plain_escape.then_some(HotkeyAction::Cancel);
        (action, self.aux_mode())
    }

    pub fn on_mouse_down(&mut self) -> (Option<HotkeyAction>, AuxMonitorMode) {
        self.mark_chord();
        (None, self.aux_mode())
    }

    fn mark_chord(&mut self) {
        if self.tap == TapPhase::RightOptionPendingHold {
            self.hold_generation = self.hold_generation.wrapping_add(1);
            self.tap = TapPhase::PressedInChord;
        } else if matches!(
            self.tap,
            TapPhase::RightOptionAlone | TapPhase::RightCommandAlone | TapPhase::AudioPair
        ) {
            self.tap = TapPhase::PressedInChord;
        }
    }
}

struct AuxMonitors {
    mask: NSEventMask,
    global: Retained<AnyObject>,
    local: Retained<AnyObject>,
}

impl Drop for AuxMonitors {
    fn drop(&mut self) {
        unsafe {
            NSEvent::removeMonitor(&self.global);
            NSEvent::removeMonitor(&self.local);
        }
    }
}

struct HoldTimerContext {
    state: Weak<RefCell<SharedMonitorState>>,
    on_action: Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    generation: u64,
}

extern "C" fn hold_timer_event_trampoline(ctx: *mut c_void) {
    // SAFETY: `ctx` stays alive until `hold_timer_cancel_trampoline` runs on `DispatchQueue::main()`
    // strictly after any in-flight event handler returns.
    let timer_ctx = unsafe { &*ctx.cast::<HoldTimerContext>() };
    let Some(state) = timer_ctx.state.upgrade() else {
        return;
    };
    let (action, desired, old_timer) = {
        let mut guard = state.borrow_mut();
        let (action, desired) = guard.sm.on_hold_timeout(timer_ctx.generation);
        let old_timer = if guard.sm.pending_hold_generation().is_none() {
            guard.hold_timer.take()
        } else {
            None
        };
        (action, desired, old_timer)
    };
    if let Some(act) = action {
        (timer_ctx.on_action)(act);
        // `RightOptionPendingHold` and `HoldRecording` share the coalesced live mask, so
        // `schedule_deferred_aux_sync` is a no-op unless state changed externally.
        schedule_deferred_aux_sync(&state, &timer_ctx.on_action, desired);
    } else {
        sync_aux_monitors(&state, &timer_ctx.on_action, desired);
    }
    // Dropping `old_timer` cancels the one-shot source and schedules `hold_timer_cancel_trampoline`.
    drop(old_timer);
}

extern "C" fn hold_timer_cancel_trampoline(ctx: *mut c_void) {
    // SAFETY: Allocated via `Box::into_raw` in `HoldTimer::arm`, freed exactly once here after
    // cancellation completes on `DispatchQueue::main()`.
    unsafe {
        drop(Box::from_raw(ctx.cast::<HoldTimerContext>()));
    }
}

/// Cancelable one-shot GCD timer armed strictly during the <=220 ms hold-detection window.
struct HoldTimer {
    source: DispatchRetained<DispatchSource>,
}

impl HoldTimer {
    fn arm(
        state: &Rc<RefCell<SharedMonitorState>>,
        on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
        generation: u64,
        delay: Duration,
    ) -> Option<Self> {
        let start = DispatchTime::try_from(delay).ok()?;
        let source = unsafe {
            DispatchSource::new(
                (&raw const _dispatch_source_type_timer).cast_mut(),
                0,
                0,
                Some(DispatchQueue::main()),
            )
        };
        source.set_timer(start, DispatchTime::FOREVER.0, HOLD_TIMER_LEEWAY_NS);
        let ctx = Box::into_raw(Box::new(HoldTimerContext {
            state: Rc::downgrade(state),
            on_action: Arc::clone(on_action),
            generation,
        }));
        // SAFETY: `ctx` is read on the main queue and reclaimed once in `hold_timer_cancel_trampoline`.
        unsafe {
            source.set_context(ctx.cast());
        }
        source.set_event_handler_f(hold_timer_event_trampoline);
        source.set_cancel_handler_f(hold_timer_cancel_trampoline);
        source.activate();
        Some(Self { source })
    }
}

impl Drop for HoldTimer {
    fn drop(&mut self) {
        self.source.cancel();
    }
}

fn take_stale_hold_timer(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
) -> Option<(u64, HoldTimer)> {
    let (desired_gen, old_timer) = {
        let mut guard = state.borrow_mut();
        let desired_gen = guard.sm.pending_hold_generation();
        if guard.hold_timer.as_ref().map(|(g, _)| *g) == desired_gen {
            return None;
        }
        (desired_gen, guard.hold_timer.take())
    };
    if let Some(generation) = desired_gen
        && let Some(timer) = HoldTimer::arm(state, on_action, generation, HOLD_THRESHOLD)
    {
        let mut guard = state.borrow_mut();
        if guard.sm.pending_hold_generation() == Some(generation) {
            guard.hold_timer = Some((generation, timer));
        }
        // Else `timer` drops right here and cancels immediately.
    }
    old_timer
}

struct SharedMonitorState {
    sm: HotkeyStateMachine,
    aux: Option<AuxMonitors>,
    hold_timer: Option<(u64, HoldTimer)>,
    sync_pending: bool,
}

/// Live macOS `NSEvent` monitor for Right Option hybrid tap-vs-hold + dynamic chord/Escape monitors.
///
/// Must be created and dropped on the main AppKit thread.
pub struct RightOptionMonitor {
    state: Rc<RefCell<SharedMonitorState>>,
    on_action: Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    flags_global: Retained<AnyObject>,
    flags_local: Retained<AnyObject>,
}

impl RightOptionMonitor {
    pub fn register(on_action: impl Fn(HotkeyAction) + Send + Sync + 'static) -> Result<Self> {
        ensure!(
            is_accessibility_trusted(),
            "Right Option hotkey requires Accessibility permission (System Settings -> Privacy & Security -> Accessibility)"
        );

        let on_action: Arc<dyn Fn(HotkeyAction) + Send + Sync> = Arc::new(on_action);
        let state = Rc::new(RefCell::new(SharedMonitorState {
            sm: HotkeyStateMachine::new(),
            aux: None,
            hold_timer: None,
            sync_pending: false,
        }));

        // Idle mask is STRICTLY `FlagsChanged` ONLY — zero KeyDown or mouse wakeups!
        let idle_mask = NSEventMask::FlagsChanged;

        let g_state = Rc::clone(&state);
        let g_action = Arc::clone(&on_action);
        let global_handler = RcBlock::new(move |event: NonNull<NSEvent>| {
            handle_flags_event(&g_state, &g_action, unsafe { event.as_ref() });
        });
        let flags_global =
            NSEvent::addGlobalMonitorForEventsMatchingMask_handler(idle_mask, &global_handler)
                .context("register global FlagsChanged monitor for Right Option")?;

        let l_state = Rc::clone(&state);
        let l_action = Arc::clone(&on_action);
        let local_handler = RcBlock::new(move |event: NonNull<NSEvent>| {
            handle_flags_event(&l_state, &l_action, unsafe { event.as_ref() });
            event.as_ptr()
        });
        let Some(flags_local) = (unsafe {
            NSEvent::addLocalMonitorForEventsMatchingMask_handler(idle_mask, &local_handler)
        }) else {
            unsafe {
                NSEvent::removeMonitor(&flags_global);
            }
            bail!("register local FlagsChanged monitor for Right Option");
        };

        Ok(Self {
            state,
            on_action,
            flags_global,
            flags_local,
        })
    }

    /// Enable or disable the active-dictation Escape cancel monitor.
    /// When `active == false`, restores pure `FlagsChanged`-only idle monitoring.
    pub fn set_cancel_active(&self, active: bool) {
        let desired = self.state.borrow_mut().sm.set_cancel_active(active);
        let old_timer = take_stale_hold_timer(&self.state, &self.on_action);
        drop(old_timer);
        sync_aux_monitors(&self.state, &self.on_action, desired);
    }
}

impl Drop for RightOptionMonitor {
    fn drop(&mut self) {
        // Cancel any pending hold timer and drop dynamic aux monitors before permanent FlagsChanged.
        let (old_timer, old_aux) = {
            let mut guard = self.state.borrow_mut();
            (guard.hold_timer.take(), guard.aux.take())
        };
        drop(old_timer);
        drop(old_aux);
        unsafe {
            NSEvent::removeMonitor(&self.flags_global);
            NSEvent::removeMonitor(&self.flags_local);
        }
    }
}

fn handle_flags_event(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    event: &NSEvent,
) {
    if event.r#type() != NSEventType::FlagsChanged {
        return;
    }
    let keycode = event.keyCode();
    let flags = event.modifierFlags().bits() as u64;
    let (action, desired) = state.borrow_mut().sm.on_flags_changed(keycode, flags);
    if let Some(act) = action {
        // Dispatch immediately before canceling timers or touching WindowServer IPC so
        // pre-`stopped_at` capture freeze and Start latency stay minimal.
        on_action(act);
        let old_timer = take_stale_hold_timer(state, on_action);
        if act == HotkeyAction::Prewarm {
            // Install chord monitor immediately on press-down so fast Option+key chords cancel.
            sync_aux_monitors(state, on_action, desired);
        } else {
            schedule_deferred_aux_sync(state, on_action, desired);
        }
        drop(old_timer);
    } else {
        let old_timer = take_stale_hold_timer(state, on_action);
        sync_aux_monitors(state, on_action, desired);
        drop(old_timer);
    }
}

fn handle_aux_event(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    event: &NSEvent,
) {
    let (action, desired) = match event.r#type() {
        NSEventType::KeyDown => {
            let keycode = event.keyCode();
            let flags = event.modifierFlags().bits() as u64;
            state.borrow_mut().sm.on_key_down(keycode, flags)
        }
        NSEventType::LeftMouseDown | NSEventType::RightMouseDown | NSEventType::OtherMouseDown => {
            state.borrow_mut().sm.on_mouse_down()
        }
        _ => return,
    };
    if let Some(act) = action {
        on_action(act);
        let old_timer = take_stale_hold_timer(state, on_action);
        schedule_deferred_aux_sync(state, on_action, desired);
        drop(old_timer);
    } else {
        let old_timer = take_stale_hold_timer(state, on_action);
        sync_aux_monitors(state, on_action, desired);
        drop(old_timer);
    }
}

struct DeferredAuxSyncContext {
    state: Weak<RefCell<SharedMonitorState>>,
    on_action: Arc<dyn Fn(HotkeyAction) + Send + Sync>,
}

extern "C" fn deferred_aux_sync_trampoline(ctx: *mut c_void) {
    // SAFETY: `ctx` was allocated via `Box::into_raw` in `schedule_deferred_aux_sync`
    // and is executed on the main AppKit thread via `DispatchQueue::main()`.
    let boxed = unsafe { Box::from_raw(ctx.cast::<DeferredAuxSyncContext>()) };
    let Some(state) = boxed.state.upgrade() else {
        return;
    };
    let desired = {
        let mut guard = state.borrow_mut();
        guard.sync_pending = false;
        guard.sm.aux_mode()
    };
    sync_aux_monitors(&state, &boxed.on_action, desired);
}

fn schedule_deferred_aux_sync(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    desired: AuxMonitorMode,
) {
    {
        let mut guard = state.borrow_mut();
        let current_mask = guard.aux.as_ref().map(|m| m.mask);
        if !needs_aux_monitor_swap(current_mask, desired) || guard.sync_pending {
            return;
        }
        guard.sync_pending = true;
    }
    let ctx = Box::new(DeferredAuxSyncContext {
        state: Rc::downgrade(state),
        on_action: Arc::clone(on_action),
    });
    // SAFETY: `deferred_aux_sync_trampoline` always reclaims `ctx` on the main queue.
    unsafe {
        DispatchQueue::main().exec_async_f(Box::into_raw(ctx).cast(), deferred_aux_sync_trampoline);
    }
}

fn sync_aux_monitors(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    desired: AuxMonitorMode,
) {
    let current_mask = state.borrow().aux.as_ref().map(|m| m.mask);
    if !needs_aux_monitor_swap(current_mask, desired) {
        return;
    }

    // Remove previous auxiliary monitors before installing any new mask.
    state.borrow_mut().aux = None;

    let Some(mask) = desired.live_install_mask() else {
        return;
    };

    let g_state = Rc::clone(state);
    let g_action = Arc::clone(on_action);
    let global_handler = RcBlock::new(move |event: NonNull<NSEvent>| {
        handle_aux_event(&g_state, &g_action, unsafe { event.as_ref() });
    });
    let Some(global) =
        NSEvent::addGlobalMonitorForEventsMatchingMask_handler(mask, &global_handler)
    else {
        return;
    };

    let l_state = Rc::clone(state);
    let l_action = Arc::clone(on_action);
    let local_handler = RcBlock::new(move |event: NonNull<NSEvent>| {
        handle_aux_event(&l_state, &l_action, unsafe { event.as_ref() });
        event.as_ptr()
    });
    let Some(local) =
        (unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &local_handler) })
    else {
        unsafe {
            NSEvent::removeMonitor(&global);
        }
        return;
    };

    state.borrow_mut().aux = Some(AuxMonitors {
        mask,
        global,
        local,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const RIGHT_DOWN: u64 = RIGHT_OPTION_FLAG | (1 << 19);

    #[test]
    fn idle_installs_zero_keydown_or_mouse_monitors() {
        let sm = HotkeyStateMachine::new();
        assert_eq!(sm.aux_mode(), AuxMonitorMode::None);
        assert!(sm.aux_mode().event_mask().is_none());
    }

    #[test]
    fn quick_tap_prewarms_cancels_timer_and_latches_then_second_tap_stops() {
        let mut sm = HotkeyStateMachine::new();

        // Press Right Option -> emits Prewarm, activates chord monitor, arms hold timer.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, Some(HotkeyAction::Prewarm));
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        assert!(mode.event_mask().is_some());
        let generation = sm
            .pending_hold_generation()
            .expect("hold timer should be armed on press-down");

        // Release Right Option alone before 220 ms -> emits StartLatched, cancels hold timer.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::StartLatched));
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);

        // Stale timer callback firing after release must be a complete no-op.
        let (act, mode) = sm.on_hold_timeout(generation);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);

        // Recording starts (latched mode).
        assert_eq!(sm.set_cancel_active(true), AuxMonitorMode::EscapeOnly);

        // Second Right Option tap stops hands-free recording (never arms hold timer or prewarms).
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::ChordAndEscape);
        assert_eq!(sm.pending_hold_generation(), None);
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Stop));
        assert_eq!(mode, AuxMonitorMode::EscapeOnly);

        // Return to idle -> zero aux monitors, zero timers.
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);
    }

    #[test]
    fn hold_threshold_starts_push_to_talk_and_release_stops() {
        let mut sm = HotkeyStateMachine::new();

        // Press Right Option alone from Idle -> Prewarm + hold timer armed.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, Some(HotkeyAction::Prewarm));
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let generation = sm.pending_hold_generation().unwrap();
        let hold_mask = mode.live_install_mask();

        // Hold threshold (220 ms) fires -> StartHold, timer cleared.
        let (act, mode) = sm.on_hold_timeout(generation);
        assert_eq!(act, Some(HotkeyAction::StartHold));
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        assert_eq!(sm.pending_hold_generation(), None);

        // Main loop activates session -> zero WindowServer monitor swap!
        let active_mode = sm.set_cancel_active(true);
        assert_eq!(active_mode, AuxMonitorMode::ChordAndEscape);
        assert!(!needs_aux_monitor_swap(hold_mask, active_mode));

        // Accidental non-Escape key or modifier while holding does NOT swallow release.
        assert_eq!(sm.on_key_down(0, RIGHT_DOWN).0, None);
        assert_eq!(sm.on_mouse_down().0, None);
        assert_eq!(sm.on_flags_changed(56, RIGHT_DOWN | (1 << 17)).0, None);

        // Release Right Option -> Stop immediately!
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Stop));
        assert_eq!(mode, AuxMonitorMode::EscapeOnly);
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
    }

    #[test]
    fn hold_release_before_cancel_active_and_stray_shift_on_release_still_stop() {
        let mut sm = HotkeyStateMachine::new();
        let (_, _) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        let generation = sm.pending_hold_generation().unwrap();
        assert_eq!(
            sm.on_hold_timeout(generation).0,
            Some(HotkeyAction::StartHold)
        );

        // Released before main loop called set_cancel_active(true), while Shift brushed.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 1 << 17);
        assert_eq!(act, Some(HotkeyAction::Stop));
        assert_eq!(mode, AuxMonitorMode::None);
        // Releasing Shift does nothing.
        assert_eq!(sm.on_flags_changed(56, 0).0, None);
    }

    #[test]
    fn hold_plus_right_command_upgrades_to_stop_with_audio_in_either_release_order() {
        const RCMD_DOWN: u64 = RIGHT_COMMAND_FLAG | (1 << 20);
        const BOTH_DOWN: u64 = RIGHT_DOWN | RCMD_DOWN;

        let mut sm = HotkeyStateMachine::new();

        // Order 1: release Right Option first.
        sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        let generation = sm.pending_hold_generation().unwrap();
        assert_eq!(
            sm.on_hold_timeout(generation).0,
            Some(HotkeyAction::StartHold)
        );
        sm.set_cancel_active(true);
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, BOTH_DOWN).0,
            None
        );
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0,
            Some(HotkeyAction::StopWithAudio)
        );
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);

        // Order 2: release Right Command first.
        sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        let generation = sm.pending_hold_generation().unwrap();
        assert_eq!(
            sm.on_hold_timeout(generation).0,
            Some(HotkeyAction::StartHold)
        );
        sm.set_cancel_active(true);
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, BOTH_DOWN).0,
            None
        );
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RIGHT_DOWN).0,
            Some(HotkeyAction::StopWithAudio)
        );
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0).0, None);
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
    }

    #[test]
    fn escape_cancels_while_holding_and_ignores_subsequent_key_up() {
        let mut sm = HotkeyStateMachine::new();
        sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        let generation = sm.pending_hold_generation().unwrap();
        assert_eq!(
            sm.on_hold_timeout(generation).0,
            Some(HotkeyAction::StartHold)
        );
        sm.set_cancel_active(true);

        // Pressing Escape while Right Option is still held emits Cancel immediately.
        let (act, mode) = sm.on_key_down(ESCAPE_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, Some(HotkeyAction::Cancel));
        assert_eq!(mode, AuxMonitorMode::EscapeOnly);

        // Releasing Right Option afterwards emits nothing (no stray Stop or StartLatched).
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::EscapeOnly);
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);

        // Also works if Right Command was pressed during hold (HoldAudioPair).
        const RCMD_DOWN: u64 = RIGHT_COMMAND_FLAG | (1 << 20);
        const BOTH_DOWN: u64 = RIGHT_DOWN | RCMD_DOWN;
        sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        let generation = sm.pending_hold_generation().unwrap();
        assert_eq!(
            sm.on_hold_timeout(generation).0,
            Some(HotkeyAction::StartHold)
        );
        sm.set_cancel_active(true);
        sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, BOTH_DOWN);
        assert_eq!(
            sm.on_key_down(ESCAPE_KEYCODE, BOTH_DOWN).0,
            Some(HotkeyAction::Cancel)
        );
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
    }

    #[test]
    fn chord_key_modifier_or_mouse_before_threshold_cancels_timer_with_zero_start() {
        let mut sm = HotkeyStateMachine::new();
        let (_, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let generation = sm.pending_hold_generation().unwrap();

        // Option + Arrow keystroke before 220 ms -> chord canceled, timer canceled, aux dropped!
        let (act, mode) = sm.on_key_down(123, RIGHT_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);
        assert_eq!(sm.on_hold_timeout(generation).0, None);

        // Releasing Right Option does NOT start dictation.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);

        // Mouse click before 220 ms -> cancels timer and aux monitor.
        let (_, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let generation = sm.pending_hold_generation().unwrap();
        let (act, mode) = sm.on_mouse_down();
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);
        assert_eq!(sm.on_hold_timeout(generation).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0).0, None);

        // Right Command added before 220 ms -> cancels timer with zero Start.
        const RCMD_DOWN: u64 = RIGHT_COMMAND_FLAG | (1 << 20);
        let (_, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let generation = sm.pending_hold_generation().unwrap();
        let (act, mode) = sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RIGHT_DOWN | RCMD_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);
        assert_eq!(sm.on_hold_timeout(generation).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);
    }

    #[test]
    fn rapid_taps_while_transcribing_never_prewarm_or_arm_hold_or_start_on_release() {
        let mut sm = HotkeyStateMachine::new();
        sm.set_cancel_active(true);

        for _ in 0..3 {
            let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
            assert_eq!(act, None);
            assert_eq!(mode, AuxMonitorMode::ChordAndEscape);
            assert_eq!(sm.pending_hold_generation(), None);
            let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
            assert_eq!(act, Some(HotkeyAction::Stop));
            assert_eq!(mode, AuxMonitorMode::EscapeOnly);
        }

        // If Transcribing finishes while Right Option is mid-tap, releasing must NOT start anew.
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN).0,
            None
        );
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0).0, None);
    }

    #[test]
    fn left_option_never_activates_chord_monitor_or_toggles() {
        let mut sm = HotkeyStateMachine::new();
        let (act, mode) = sm.on_flags_changed(58, LEFT_OPTION_FLAG | (1 << 19));
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.pending_hold_generation(), None);
        let (act, mode) = sm.on_flags_changed(58, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
    }

    #[test]
    fn caps_lock_does_not_block_right_option_tap_or_hold() {
        let mut sm = HotkeyStateMachine::new();
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN | (1 << 16));
        assert_eq!(act, Some(HotkeyAction::Prewarm));
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        assert!(sm.pending_hold_generation().is_some());
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 1 << 16);
        assert_eq!(act, Some(HotkeyAction::StartLatched));
        assert_eq!(mode, AuxMonitorMode::None);
    }

    #[test]
    fn escape_cancels_only_while_active_and_without_modifiers() {
        let mut sm = HotkeyStateMachine::new();
        // Idle -> Escape does nothing, no KeyDown monitor requested.
        let (act, mode) = sm.on_key_down(ESCAPE_KEYCODE, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);

        // Enter active dictation -> EscapeOnly monitor requested.
        assert_eq!(sm.set_cancel_active(true), AuxMonitorMode::EscapeOnly);
        assert_eq!(
            AuxMonitorMode::EscapeOnly.event_mask(),
            Some(NSEventMask::KeyDown)
        );

        // Cmd+Escape does not trigger dictation cancel.
        let (act, _) = sm.on_key_down(ESCAPE_KEYCODE, 1 << 20);
        assert_eq!(act, None);

        // Plain Escape cancels.
        let (act, _) = sm.on_key_down(ESCAPE_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Cancel));

        // Return to idle -> restores zero KeyDown monitors!
        assert_eq!(sm.set_cancel_active(false), AuxMonitorMode::None);
    }

    #[test]
    fn active_recording_stop_performs_zero_aux_monitor_swaps() {
        let mut sm = HotkeyStateMachine::new();
        assert_eq!(AuxMonitorMode::None.live_install_mask(), None);

        // Enter active dictation (Recording): installs one coalesced KeyDown|MouseDown mask.
        let active_mode = sm.set_cancel_active(true);
        assert_eq!(active_mode, AuxMonitorMode::EscapeOnly);
        let active_mask = active_mode.live_install_mask();
        assert!(active_mask.is_some());
        assert!(needs_aux_monitor_swap(None, active_mode));

        // Pressing Right Option down while Recording transitions EscapeOnly -> ChordAndEscape
        // with ZERO monitor swaps because both share the coalesced live mask.
        let (act, down_mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, None);
        assert_eq!(down_mode, AuxMonitorMode::ChordAndEscape);
        assert!(!needs_aux_monitor_swap(active_mask, down_mode));

        // Releasing Right Option to Stop transitions ChordAndEscape -> EscapeOnly
        // and emits Stop with ZERO monitor swaps before Stop runs!
        let (act, up_mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Stop));
        assert_eq!(up_mode, AuxMonitorMode::EscapeOnly);
        assert!(!needs_aux_monitor_swap(active_mask, up_mode));

        // Unrelated mouse click while Recording (Right Option released) stays a no-op with zero swaps.
        let (act, click_mode) = sm.on_mouse_down();
        assert_eq!(act, None);
        assert_eq!(click_mode, AuxMonitorMode::EscapeOnly);
        assert!(!needs_aux_monitor_swap(active_mask, click_mode));

        // Returning to Idle after delivery tears down aux monitors cleanly (zero idle wakeups).
        let idle_mode = sm.set_cancel_active(false);
        assert_eq!(idle_mode, AuxMonitorMode::None);
        assert!(needs_aux_monitor_swap(active_mask, idle_mode));
        assert!(!needs_aux_monitor_swap(None, idle_mode));
    }

    #[test]
    fn right_cmd_plus_right_option_chooses_audio_on_stop_in_either_press_and_release_order() {
        const RCMD_DOWN: u64 = RIGHT_COMMAND_FLAG | (1 << 20);
        const BOTH_DOWN: u64 = RIGHT_DOWN | RCMD_DOWN;

        let mut sm = HotkeyStateMachine::new();
        sm.set_cancel_active(true);

        // Order 1: press Right Cmd, then Right Option; release Right Option first, then Right Cmd.
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RCMD_DOWN).0,
            None
        );
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, BOTH_DOWN).0, None);
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0,
            Some(HotkeyAction::StopWithAudio)
        );
        // Second key release is consumed (no stray Toggle).
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);

        // Order 2: press Right Option, then Right Cmd; release Right Cmd first, then Right Option.
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN).0,
            None
        );
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, BOTH_DOWN).0,
            None
        );
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RIGHT_DOWN).0,
            Some(HotkeyAction::StopWithAudio)
        );
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0).0, None);
    }

    #[test]
    fn right_cmd_plus_right_option_rejected_when_idle_or_with_other_key_or_left_cmd() {
        const RCMD_DOWN: u64 = RIGHT_COMMAND_FLAG | (1 << 20);
        const BOTH_DOWN: u64 = RIGHT_DOWN | RCMD_DOWN;
        const LCMD_AND_ROPT: u64 = RIGHT_DOWN | LEFT_COMMAND_FLAG | (1 << 20);

        // While idle, Right Cmd never activates aux monitors and Right Cmd + Right Option does not toggle.
        let mut sm = HotkeyStateMachine::new();
        let (act, mode) = sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RCMD_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, BOTH_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);

        // While active, Cmd+Opt+V (key down while both held) is rejected as a chord.
        sm.set_cancel_active(true);
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RCMD_DOWN).0,
            None
        );
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, BOTH_DOWN).0, None);
        assert_eq!(sm.on_key_down(9, BOTH_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RCMD_DOWN).0, None);
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);

        // While active, Left Cmd + Right Option does NOT trigger StopWithAudio.
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, LCMD_AND_ROPT).0,
            None
        );
        assert_eq!(
            sm.on_flags_changed(RIGHT_OPTION_KEYCODE, LEFT_COMMAND_FLAG | (1 << 20))
                .0,
            None
        );

        // While active, tapping Right Cmd alone does nothing.
        assert_eq!(
            sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, RCMD_DOWN).0,
            None
        );
        assert_eq!(sm.on_flags_changed(RIGHT_COMMAND_KEYCODE, 0).0, None);
    }
}
