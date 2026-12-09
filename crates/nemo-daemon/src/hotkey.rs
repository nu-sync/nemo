//! Zero-idle-wakeup Right Option hotkey state machine and macOS `NSEvent` monitor.
//!
//! While idle, ONLY `NSEventMask::FlagsChanged` is installed globally/locally — ZERO
//! global `KeyDown` or mouse-down wakeups occur while the user types or clicks!
//!
//! Dynamic auxiliary monitors:
//! - Chord-cancellation monitor (`KeyDown | Left/Right/OtherMouseDown`) is installed
//!   ONLY for the brief milliseconds while Right Option is physically held down, and
//!   removed immediately upon release or chord cancellation.
//! - Escape-cancellation monitor (`KeyDown`) is installed ONLY while a dictation is
//!   actively Recording or Transcribing, and removed immediately on return to Idle.

use crate::delivery::is_accessibility_trusted;
use anyhow::{Context, Result, bail, ensure};
use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_app_kit::{NSEvent, NSEventMask, NSEventType};
use std::{
    cell::RefCell,
    ffi::c_void,
    ptr::NonNull,
    rc::{Rc, Weak},
    sync::Arc,
};

pub const RIGHT_OPTION_KEYCODE: u16 = 61;
pub const RIGHT_COMMAND_KEYCODE: u16 = 54;
pub const ESCAPE_KEYCODE: u16 = 53;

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
    Toggle,
    /// Stop an active recording and auto-submit (`Return`) after paste (`Right Cmd + Right Option`).
    StopAndSubmit,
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
    /// Only Right Option is held (candidate for `Toggle`, or upgradeable to `SubmitPair` while active).
    RightOptionAlone,
    /// Only Right Command is held while active (candidate to upgrade to `SubmitPair` if Right Option joins).
    RightCommandAlone,
    /// Both Right Command and Right Option are held together while active (no other key/modifier/mouse).
    SubmitPair,
    /// `StopAndSubmit` fired on first key release; ignore remaining held modifier until both release.
    SubmitConsumed,
    PressedInChord,
}

/// Pure, platform-independent hotkey state machine.
#[derive(Default)]
pub struct HotkeyStateMachine {
    tap: TapPhase,
    cancel_active: bool,
}

impl HotkeyStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn aux_mode(&self) -> AuxMonitorMode {
        let need_chord = matches!(
            self.tap,
            TapPhase::RightOptionAlone | TapPhase::RightCommandAlone | TapPhase::SubmitPair
        );
        match (need_chord, self.cancel_active) {
            (false, false) => AuxMonitorMode::None,
            (false, true) => AuxMonitorMode::EscapeOnly,
            (true, false) => AuxMonitorMode::ChordOnly,
            (true, true) => AuxMonitorMode::ChordAndEscape,
        }
    }

    pub fn set_cancel_active(&mut self, active: bool) -> AuxMonitorMode {
        self.cancel_active = active;
        self.aux_mode()
    }

    pub fn on_flags_changed(
        &mut self,
        keycode: u16,
        flags: u64,
    ) -> (Option<HotkeyAction>, AuxMonitorMode) {
        let ropt = (flags & RIGHT_OPTION_FLAG) != 0;
        let rcmd = (flags & RIGHT_COMMAND_FLAG) != 0;
        let other = has_other_modifiers_excluding_rcmd(flags);

        if keycode != RIGHT_OPTION_KEYCODE && keycode != RIGHT_COMMAND_KEYCODE {
            self.mark_chord();
            return (None, self.aux_mode());
        }

        if other {
            self.tap = if ropt || rcmd {
                TapPhase::PressedInChord
            } else {
                TapPhase::Released
            };
            return (None, self.aux_mode());
        }

        // Idle: only plain Right Option tap is active; Right Command never activates aux monitors.
        if !self.cancel_active {
            if keycode == RIGHT_COMMAND_KEYCODE {
                if ropt {
                    self.tap = TapPhase::PressedInChord;
                } else if !rcmd
                    && matches!(
                        self.tap,
                        TapPhase::PressedInChord | TapPhase::SubmitConsumed
                    )
                {
                    self.tap = TapPhase::Released;
                }
                return (None, self.aux_mode());
            }
            // Right Option event while idle.
            if ropt {
                self.tap = match (self.tap, rcmd) {
                    (_, true) | (TapPhase::PressedInChord | TapPhase::SubmitConsumed, false) => {
                        TapPhase::PressedInChord
                    }
                    (TapPhase::Released | TapPhase::RightOptionAlone, false) => {
                        TapPhase::RightOptionAlone
                    }
                    _ => TapPhase::PressedInChord,
                };
                return (None, self.aux_mode());
            } else {
                let toggle = matches!(self.tap, TapPhase::RightOptionAlone) && !rcmd;
                self.tap = if rcmd {
                    TapPhase::PressedInChord
                } else {
                    TapPhase::Released
                };
                let action = toggle.then_some(HotkeyAction::Toggle);
                return (action, self.aux_mode());
            }
        }

        // Active (Recording/Transcribing): plain Right Option -> Toggle;
        // Right Command + Right Option -> StopAndSubmit on first release.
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
                self.tap = TapPhase::SubmitPair;
                None
            }
            (TapPhase::Released, false, false) => None,

            (TapPhase::RightOptionAlone, true, false) => None,
            (TapPhase::RightOptionAlone, true, true) => {
                self.tap = TapPhase::SubmitPair;
                None
            }
            (TapPhase::RightOptionAlone, false, false) => {
                self.tap = TapPhase::Released;
                Some(HotkeyAction::Toggle)
            }
            (TapPhase::RightOptionAlone, false, true) => {
                // Right Option released in the same event Right Command went down.
                self.tap = TapPhase::PressedInChord;
                None
            }

            (TapPhase::RightCommandAlone, false, true) => None,
            (TapPhase::RightCommandAlone, true, true) => {
                self.tap = TapPhase::SubmitPair;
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

            (TapPhase::SubmitPair, true, true) => None,
            (TapPhase::SubmitPair, true, false) | (TapPhase::SubmitPair, false, true) => {
                self.tap = TapPhase::SubmitConsumed;
                Some(HotkeyAction::StopAndSubmit)
            }
            (TapPhase::SubmitPair, false, false) => {
                self.tap = TapPhase::Released;
                Some(HotkeyAction::StopAndSubmit)
            }

            (TapPhase::SubmitConsumed, false, false) | (TapPhase::PressedInChord, false, false) => {
                self.tap = TapPhase::Released;
                None
            }
            (TapPhase::SubmitConsumed, _, _) | (TapPhase::PressedInChord, _, _) => None,
        };
        (action, self.aux_mode())
    }

    pub fn on_key_down(
        &mut self,
        keycode: u16,
        flags: u64,
    ) -> (Option<HotkeyAction>, AuxMonitorMode) {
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
        if !matches!(self.tap, TapPhase::Released) {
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

struct SharedMonitorState {
    sm: HotkeyStateMachine,
    aux: Option<AuxMonitors>,
    sync_pending: bool,
}

/// Live macOS `NSEvent` monitor for Right Option toggle + dynamic chord/Escape monitors.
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
        sync_aux_monitors(&self.state, &self.on_action, desired);
    }
}

impl Drop for RightOptionMonitor {
    fn drop(&mut self) {
        // Drop any dynamic aux monitors first, then remove permanent FlagsChanged monitors.
        self.state.borrow_mut().aux = None;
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
        // Dispatch Start/Stop/Cancel immediately and defer any aux-monitor teardown
        // to the next main-queue turn so synchronous WindowServer IPC never delays
        // event delivery or pre-`stopped_at` capture freeze.
        on_action(act);
        schedule_deferred_aux_sync(state, on_action, desired);
    } else {
        sync_aux_monitors(state, on_action, desired);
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
        schedule_deferred_aux_sync(state, on_action, desired);
    } else {
        sync_aux_monitors(state, on_action, desired);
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
    fn right_option_press_activates_chord_monitor_and_release_toggles_and_tears_down() {
        let mut sm = HotkeyStateMachine::new();

        // Press Right Option -> temporary chord monitor activates.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        assert!(mode.event_mask().is_some());

        // Release Right Option alone -> emits Toggle and tears down chord monitor immediately.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Toggle));
        assert_eq!(mode, AuxMonitorMode::None);
        assert!(mode.event_mask().is_none());
    }

    #[test]
    fn chord_key_or_mouse_cancels_tap_and_immediately_drops_chord_monitor() {
        let mut sm = HotkeyStateMachine::new();
        let (_, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);

        // User types a key while holding Right Option -> chord canceled, aux monitor dropped early!
        let (act, mode) = sm.on_key_down(0, RIGHT_DOWN);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);

        // Releasing Right Option does NOT toggle.
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);

        // Same for mouse click during Right Option hold.
        let (_, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let (act, mode) = sm.on_mouse_down();
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        let (act, _) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, None);
    }

    #[test]
    fn left_option_never_activates_chord_monitor_or_toggles() {
        let mut sm = HotkeyStateMachine::new();
        let (act, mode) = sm.on_flags_changed(58, LEFT_OPTION_FLAG | (1 << 19));
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
        let (act, mode) = sm.on_flags_changed(58, 0);
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::None);
    }

    #[test]
    fn caps_lock_does_not_block_right_option_toggle() {
        let mut sm = HotkeyStateMachine::new();
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, RIGHT_DOWN | (1 << 16));
        assert_eq!(act, None);
        assert_eq!(mode, AuxMonitorMode::ChordOnly);
        let (act, mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 1 << 16);
        assert_eq!(act, Some(HotkeyAction::Toggle));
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
        // and emits Toggle with ZERO monitor swaps before Stop runs!
        let (act, up_mode) = sm.on_flags_changed(RIGHT_OPTION_KEYCODE, 0);
        assert_eq!(act, Some(HotkeyAction::Toggle));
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
    fn right_cmd_plus_right_option_submits_on_stop_in_either_press_and_release_order() {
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
            Some(HotkeyAction::StopAndSubmit)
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
            Some(HotkeyAction::StopAndSubmit)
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

        // While active, Left Cmd + Right Option does NOT trigger StopAndSubmit.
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
