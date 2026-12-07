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
use objc2::{rc::Retained, runtime::AnyObject};
use objc2_app_kit::{NSEvent, NSEventMask, NSEventType};
use std::{cell::RefCell, ptr::NonNull, rc::Rc, sync::Arc};

pub const RIGHT_OPTION_KEYCODE: u16 = 61;
pub const ESCAPE_KEYCODE: u16 = 53;

// Apple IOLLEvent.h device-dependent Option flags.
pub const RIGHT_OPTION_FLAG: u64 = 0x40;
pub const LEFT_OPTION_FLAG: u64 = 0x20;
/// Left Option | Shift | Control | Command | Function (excludes Caps Lock 1<<16).
pub const OTHER_MODIFIERS: u64 = LEFT_OPTION_FLAG | (1 << 17) | (1 << 18) | (1 << 20) | (1 << 23);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    Toggle,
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
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TapPhase {
    #[default]
    Released,
    PressedAlone,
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
        let need_chord = matches!(self.tap, TapPhase::PressedAlone);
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
        if keycode != RIGHT_OPTION_KEYCODE {
            self.mark_chord();
            return (None, self.aux_mode());
        }
        let other = flags & OTHER_MODIFIERS != 0;
        if flags & RIGHT_OPTION_FLAG != 0 {
            self.tap = match (self.tap, other) {
                (_, true) | (TapPhase::PressedInChord, false) => TapPhase::PressedInChord,
                (TapPhase::Released | TapPhase::PressedAlone, false) => TapPhase::PressedAlone,
            };
            (None, self.aux_mode())
        } else {
            let toggle = matches!(self.tap, TapPhase::PressedAlone) && !other;
            self.tap = TapPhase::Released;
            let action = toggle.then_some(HotkeyAction::Toggle);
            (action, self.aux_mode())
        }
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
    mode: AuxMonitorMode,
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
    // Dispatch Stop/Start/Cancel BEFORE swapping global WindowServer NSEvent monitors so
    // monitor teardown/re-registration IPC never adds invisible pre-`stopped_at` latency.
    if let Some(act) = action {
        on_action(act);
    }
    sync_aux_monitors(state, on_action, desired);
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
    }
    sync_aux_monitors(state, on_action, desired);
}

fn sync_aux_monitors(
    state: &Rc<RefCell<SharedMonitorState>>,
    on_action: &Arc<dyn Fn(HotkeyAction) + Send + Sync>,
    desired: AuxMonitorMode,
) {
    let current = state.borrow().aux.as_ref().map(|m| m.mode);
    if current == Some(desired) || (current.is_none() && desired == AuxMonitorMode::None) {
        return;
    }

    // Remove previous auxiliary monitors before installing any new mask.
    state.borrow_mut().aux = None;

    let Some(mask) = desired.event_mask() else {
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
        mode: desired,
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
}
