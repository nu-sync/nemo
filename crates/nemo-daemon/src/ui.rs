//! Minimal diffed menu bar status item (`Nemo`) and non-activating recording/draft overlay.
//!
//! Zero un-diffed per-event rebuilds and zero idle timers:
//! - `MenuSnapshot` / `MenuDiff` mutates individual menu items ONLY when their value changes.
//! - `OverlaySnapshot` / `OverlayDiff` updates layout and draft content ONLY when phase or
//!   visible draft text or the chosen appearance changes.
//! - The display link drives visible animation independently of capture and delivery.
//!   Meter history is measured in time, independent of the display refresh rate.
//! - The control strip stays pinned to the chosen edge as the draft expands inward. Multi-line
//!   drafts stay complete, widening and fitting the text to the available screen.
//! - The overlay is `NonactivatingPanel` (`canBecomeKeyWindow() == false`) so keyboard focus
//!   stays in the user's editor throughout recording and delivery, and becomes click-through
//!   (`setIgnoresMouseEvents(true)`) on frame 0 of exit dissolve.

pub mod display_link;
mod meter;
mod shapes;
mod tray;
mod waves;
pub(crate) use shapes::ThemeSwatch;

use crate::preview::{Appearance, Edge, Palette, Sensitivity, Shape, Waveform};
pub use crate::preview::{OverlayPhase, OverlaySnapshot};
use objc2_app_kit::NSAffineTransformNSAppKitAdditions;
use objc2_foundation::NSAffineTransform;

use crate::capture::{VoiceBin, VoiceFrame};
use crate::state::Activity;
use anyhow::{Context, Result};
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSBackingStoreType, NSBezierPath, NSBitmapImageFileType, NSBitmapImageRep,
    NSButton, NSButtonType, NSCellImagePosition, NSColor, NSCompositingOperation,
    NSDeviceRGBColorSpace, NSEvent, NSFont, NSFontAttributeName, NSFontWeightMedium,
    NSForegroundColorAttributeName, NSGraphicsContext, NSLineBreakMode, NSLineCapStyle,
    NSMutableParagraphStyle, NSPanel, NSParagraphStyleAttributeName, NSPopUpMenuWindowLevel,
    NSScreen, NSScrollView, NSTextAlignment, NSTextField, NSView, NSVisualEffectBlendingMode,
    NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView, NSWindowCollectionBehavior,
    NSWindowStyleMask, NSWorkspace,
};
use objc2_core_foundation::{CFArray, CFBoolean, CFDictionary, CFRetained, CFString, CFType};
use objc2_foundation::{
    NSDictionary, NSMutableAttributedString, NSObjectProtocol, NSPoint, NSRange, NSRect, NSSize,
    NSString,
};
use std::{
    cell::{Cell, RefCell},
    path::{Path, PathBuf},
    ptr::NonNull,
    time::{Duration, Instant},
};
use tray_icon::{
    Icon, TrayIcon, TrayIconBuilder,
    menu::{CheckMenuItem, Menu, MenuId, MenuItem, PredefinedMenuItem},
};

/// Pure snapshot of the menu bar state for diffed updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuSnapshot {
    pub app_name: String,
    pub activity: Activity,
    pub engine_loaded: bool,
    pub can_copy_last: bool,
    pub paste_enabled: bool,
    pub drafts_enabled: bool,
    pub active_mic_name: Option<String>,
    pub mic_count: usize,
    pub can_relaunch: bool,
    pub needs_relaunch_for_paste: bool,
    pub status_note: Option<String>,
}

impl MenuSnapshot {
    pub fn icon_rgb(&self) -> [u8; 3] {
        match self.activity {
            Activity::Recording => [235, 68, 60], // red: microphone live
            Activity::Transcribing => [242, 169, 44], // amber: finalizing
            Activity::Starting | Activity::Canceling => [130, 155, 235], // soft blue: transitioning
            Activity::Idle if self.engine_loaded => [56, 198, 122], // green: warm & ready
            Activity::Idle => [156, 163, 175],    // slate: idle / unloaded
        }
    }

    fn effective_app_name(&self) -> &str {
        if self.app_name.is_empty() {
            "Nemo"
        } else {
            self.app_name.as_str()
        }
    }

    pub fn status_line(&self) -> String {
        self.status_note
            .clone()
            .unwrap_or_else(|| self.tray_label())
    }

    // Keep detailed errors inside the menu, even while hovering the icon.
    fn tray_label(&self) -> String {
        let name = self.effective_app_name();
        match self.activity {
            Activity::Idle if self.needs_relaunch_for_paste => {
                format!("{name} — Relaunch to Enable Auto-Paste")
            }
            Activity::Idle if self.engine_loaded => format!("{name} — Ready (Warm)"),
            Activity::Idle => format!("{name} — Idle (On Demand)"),
            Activity::Starting => format!("{name} — Opening Microphone…"),
            Activity::Recording => format!("{name} — Recording…"),
            Activity::Transcribing => format!("{name} — Transcribing…"),
            Activity::Canceling => format!("{name} — Canceling…"),
        }
    }

    pub fn relaunch_label(&self) -> String {
        let name = self.effective_app_name();
        if self.needs_relaunch_for_paste {
            format!("Relaunch {name} (Enable Auto-Paste)")
        } else {
            format!("Relaunch {name}")
        }
    }

    pub fn relaunch_enabled(&self) -> bool {
        self.can_relaunch && self.activity == Activity::Idle
    }

    pub fn toggle_label(&self) -> &'static str {
        match self.activity {
            Activity::Starting | Activity::Recording => "Stop Dictation (Right Option)",
            _ => "Start Dictation (Right Option)",
        }
    }

    pub fn toggle_enabled(&self) -> bool {
        matches!(
            self.activity,
            Activity::Idle | Activity::Starting | Activity::Recording
        )
    }

    pub fn cancel_enabled(&self) -> bool {
        !matches!(self.activity, Activity::Idle | Activity::Canceling)
    }

    pub fn mic_line(&self) -> String {
        match &self.active_mic_name {
            Some(name) => format!("Microphone: {name} ({} available)", self.mic_count),
            None => "Microphone: None detected".into(),
        }
    }

    pub fn model_action_label(&self) -> &'static str {
        if self.engine_loaded {
            "Unload Model"
        } else {
            "Warm Model"
        }
    }
}

/// Fine-grained diff between consecutive `MenuSnapshot`s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MenuDiff {
    pub icon: bool,
    pub status_line: bool,
    pub toggle: bool,
    pub cancel: bool,
    pub copy_last: bool,
    pub paste_toggle: bool,
    pub drafts_toggle: bool,
    pub mic_line: bool,
    pub model_action: bool,
    pub relaunch: bool,
}

impl MenuDiff {
    pub fn compute(old: Option<&MenuSnapshot>, new: &MenuSnapshot) -> Self {
        let Some(old) = old else {
            return Self {
                icon: true,
                status_line: true,
                toggle: true,
                cancel: true,
                copy_last: true,
                paste_toggle: true,
                drafts_toggle: true,
                mic_line: true,
                model_action: true,
                relaunch: true,
            };
        };
        Self {
            icon: old.icon_rgb() != new.icon_rgb(),
            status_line: old.status_line() != new.status_line(),
            toggle: old.toggle_label() != new.toggle_label()
                || old.toggle_enabled() != new.toggle_enabled(),
            cancel: old.cancel_enabled() != new.cancel_enabled(),
            copy_last: old.can_copy_last != new.can_copy_last,
            paste_toggle: old.paste_enabled != new.paste_enabled,
            drafts_toggle: old.drafts_enabled != new.drafts_enabled,
            mic_line: old.mic_line() != new.mic_line(),
            model_action: old.engine_loaded != new.engine_loaded || old.activity != new.activity,
            relaunch: old.relaunch_label() != new.relaunch_label()
                || old.relaunch_enabled() != new.relaunch_enabled(),
        }
    }

    pub fn any(self) -> bool {
        self.icon
            || self.status_line
            || self.toggle
            || self.cancel
            || self.copy_last
            || self.paste_toggle
            || self.drafts_toggle
            || self.mic_line
            || self.model_action
            || self.relaunch
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    Toggle,
    Cancel,
    CopyLast,
    TogglePaste,
    ToggleDrafts,
    ToggleModel,
    OpenSettings,
    OpenSetup,
    Relaunch,
    Quit,
}

pub struct TrayController {
    tray: TrayIcon,
    badge: Retained<tray::StatusBadge>,
    status_item: MenuItem,
    toggle_item: MenuItem,
    cancel_item: MenuItem,
    copy_last_item: MenuItem,
    paste_item: CheckMenuItem,
    drafts_item: CheckMenuItem,
    mic_item: MenuItem,
    model_item: MenuItem,
    settings_id: MenuId,
    setup_id: MenuId,
    relaunch_item: MenuItem,
    quit_id: MenuId,
    last: Option<MenuSnapshot>,
}

impl TrayController {
    pub fn new(initial: &MenuSnapshot) -> Result<Self> {
        let menu = Menu::new();
        let app_name = initial.effective_app_name();
        let status_item = MenuItem::new(initial.status_line(), false, None);
        let toggle_item = MenuItem::new(initial.toggle_label(), initial.toggle_enabled(), None);
        let cancel_item = MenuItem::new("Cancel Dictation (Esc)", initial.cancel_enabled(), None);
        let copy_last_item = MenuItem::new("Copy Last Dictation", initial.can_copy_last, None);
        let paste_item =
            CheckMenuItem::new("Auto-Paste (Cmd+V)", true, initial.paste_enabled, None);
        let drafts_item = CheckMenuItem::new("Show Live Draft", true, initial.drafts_enabled, None);
        let mic_item = MenuItem::new(initial.mic_line(), false, None);
        let model_item = MenuItem::new(initial.model_action_label(), true, None);
        let settings_item = MenuItem::new("Settings…", true, None);
        let setup_item = MenuItem::new("Setup & Repair…", true, None);
        let relaunch_item =
            MenuItem::new(initial.relaunch_label(), initial.relaunch_enabled(), None);
        let quit_item = MenuItem::new(format!("Quit {app_name}"), true, None);
        let settings_id = settings_item.id().clone();
        let setup_id = setup_item.id().clone();
        let quit_id = quit_item.id().clone();

        menu.append(&status_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&toggle_item)?;
        menu.append(&cancel_item)?;
        menu.append(&copy_last_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&paste_item)?;
        menu.append(&drafts_item)?;
        menu.append(&mic_item)?;
        menu.append(&model_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&settings_item)?;
        menu.append(&setup_item)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&relaunch_item)?;
        menu.append(&quit_item)?;

        let tray = TrayIconBuilder::new()
            .with_tooltip(initial.tray_label())
            .with_icon_templated(tray::mark()?)
            .with_menu(Box::new(menu))
            .build()?;

        let badge = tray::StatusBadge::attach(&tray, initial)?;
        Ok(Self {
            tray,
            badge,
            status_item,
            toggle_item,
            cancel_item,
            copy_last_item,
            paste_item,
            drafts_item,
            mic_item,
            model_item,
            settings_id,
            setup_id,
            relaunch_item,
            quit_id,
            last: Some(initial.clone()),
        })
    }

    pub fn classify_menu_id(&self, id: &MenuId) -> Option<MenuAction> {
        if id == self.toggle_item.id() {
            Some(MenuAction::Toggle)
        } else if id == self.cancel_item.id() {
            Some(MenuAction::Cancel)
        } else if id == self.copy_last_item.id() {
            Some(MenuAction::CopyLast)
        } else if id == self.paste_item.id() {
            Some(MenuAction::TogglePaste)
        } else if id == self.drafts_item.id() {
            Some(MenuAction::ToggleDrafts)
        } else if id == self.model_item.id() {
            Some(MenuAction::ToggleModel)
        } else if id == &self.settings_id {
            Some(MenuAction::OpenSettings)
        } else if id == &self.setup_id {
            Some(MenuAction::OpenSetup)
        } else if id == self.relaunch_item.id() {
            Some(MenuAction::Relaunch)
        } else if id == &self.quit_id {
            Some(MenuAction::Quit)
        } else {
            None
        }
    }

    /// Apply only the changed properties to the tray icon and menu items.
    pub fn apply(&mut self, next: &MenuSnapshot) -> MenuDiff {
        let diff = MenuDiff::compute(self.last.as_ref(), next);
        if !diff.any() {
            return diff;
        }
        if diff.icon {
            self.badge.update(next);
        }
        if diff.status_line {
            self.status_item.set_text(next.status_line());
        }
        if diff.icon || diff.status_line {
            let _ = self.tray.set_tooltip(Some(next.tray_label()));
        }
        if diff.toggle {
            self.toggle_item.set_text(next.toggle_label());
            self.toggle_item.set_enabled(next.toggle_enabled());
        }
        if diff.cancel {
            self.cancel_item.set_enabled(next.cancel_enabled());
        }
        if diff.copy_last {
            self.copy_last_item.set_enabled(next.can_copy_last);
        }
        if diff.paste_toggle {
            self.paste_item.set_checked(next.paste_enabled);
        }
        if diff.drafts_toggle {
            self.drafts_item.set_checked(next.drafts_enabled);
        }
        if diff.mic_line {
            self.mic_item.set_text(next.mic_line());
        }
        if diff.model_action {
            self.model_item.set_text(next.model_action_label());
            self.model_item
                .set_enabled(matches!(next.activity, Activity::Idle));
        }
        if diff.relaunch {
            self.relaunch_item.set_text(next.relaunch_label());
            self.relaunch_item.set_enabled(next.relaunch_enabled());
        }
        self.last = Some(next.clone());
        diff
    }
}

// Recording panel. The row stays fixed as the draft grows away from its edge.
pub const OVERLAY_WIDTH: f64 = 464.0;
pub const FOOTER_HEIGHT: f64 = 46.0;
const WAVE_BARS: usize = 34;

// Option A (Clean Dissolve) motion cadence & thresholds
const ENTER_DURATION_SECS: f64 = 0.110;
const EXIT_DURATION_SECS: f64 = 0.120;
const ENTER_SLIDE_OFFSET: f64 = -6.0;
const EXIT_SLIDE_OFFSET: f64 = -4.0;
const TRANSCRIBING_LABEL_DELAY_SECS: f64 = crate::session::QUICK_FINISH_MS as f64 / 1_000.;
const HEIGHT_TAU_SECS: f64 = 0.046;
const DRAFT_REVEAL_SECS: f64 = 0.060;
const STOP_ALPHA_TAU_SECS: f64 = 0.036;
const STOP_ALPHA_STARTING: f64 = 0.82;
const STOP_ALPHA_CALM: f64 = 0.35;
/// Cubic ease-out deceleration curve used for entrance glide and Clean Dissolve exit.
pub fn ease_out_cubic(t: f64) -> f64 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Visual rendering mode of the pinned control strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FooterVisualMode {
    Hidden,
    /// CoreAudio is opening. A neutral indicator means speech is not ready.
    Opening,
    /// Active CoreAudio capture: red live mic dot + elapsed timer + scrolling waveform + enabled Stop.
    RecordingLive,
    /// Post-Stop calm hold (< 120 ms) and Clean Dissolve exit: red mic dot strictly OFF + frozen timer + decaying bars.
    CalmHold,
    /// Slow finalization (>= 120 ms): progress dots replace the waveform.
    SlowTranscribing,
}

/// Pure, deterministic motion & transition state machine for the floating overlay.
///
/// Kept free of AppKit calls so every timing invariant (Start glide, opening,
/// smooth inward growth, deferred progress indicator, 120 ms Clean Dissolve, mid-fade
/// interrupt, Reduce Motion, and zero-idle tick cadence) is unit-testable directly.
#[derive(Clone, Debug)]
pub struct OverlayMotion {
    pub phase: OverlayPhase,
    pub exiting: bool,
    exit_progress: f64,
    exit_start_alpha: f64,
    exit_start_y: f64,
    exit_footer_mode: FooterVisualMode,
    enter_progress: f64,
    enter_start_y: f64,
    transcribing_elapsed: f64,
    pub current_height: f64,
    pub target_height: f64,
    pub has_draft_well: bool,
    pub draft_reveal_alpha: f64,
    pub current_stop_alpha: f64,
    pub reduce_motion: bool,
}

impl OverlayMotion {
    pub fn new(reduce_motion: bool) -> Self {
        Self {
            phase: OverlayPhase::Hidden,
            exiting: false,
            exit_progress: 1.0,
            exit_start_alpha: 0.0,
            exit_start_y: 0.0,
            exit_footer_mode: FooterVisualMode::Hidden,
            enter_progress: 1.0,
            enter_start_y: 0.0,
            transcribing_elapsed: 0.0,
            current_height: FOOTER_HEIGHT,
            target_height: FOOTER_HEIGHT,
            has_draft_well: false,
            draft_reveal_alpha: 0.0,
            current_stop_alpha: STOP_ALPHA_STARTING,
            reduce_motion,
        }
    }

    /// True while the panel should remain ordered on screen (either active or dissolving out).
    pub fn is_panel_visible(&self) -> bool {
        self.phase != OverlayPhase::Hidden || self.exiting
    }

    /// Effective visual mode of the pinned control strip.
    pub fn footer_mode(&self) -> FooterVisualMode {
        if self.exiting {
            return self.exit_footer_mode;
        }
        match self.phase {
            OverlayPhase::Hidden => FooterVisualMode::Hidden,
            OverlayPhase::Starting => FooterVisualMode::Opening,
            OverlayPhase::Recording => FooterVisualMode::RecordingLive,
            OverlayPhase::Transcribing => {
                if self.transcribing_elapsed >= TRANSCRIBING_LABEL_DELAY_SECS {
                    FooterVisualMode::SlowTranscribing
                } else {
                    FooterVisualMode::CalmHold
                }
            }
        }
    }

    /// Dictation-spec `RedIndicatorHonesty`: strictly true iff actively recording and not exiting.
    pub fn red_mic_visible(&self) -> bool {
        self.footer_mode() == FooterVisualMode::RecordingLive && self.is_panel_visible()
    }

    /// True when transcription has reached the 120 ms spinner threshold.
    pub fn slow_transcribing_active(&self) -> bool {
        self.footer_mode() == FooterVisualMode::SlowTranscribing
    }

    /// Panel alpha (`0.0..=1.0`) for `NSWindow::setAlphaValue`.
    pub fn panel_alpha(&self) -> f64 {
        if self.exiting {
            let p = ease_out_cubic(self.exit_progress);
            (self.exit_start_alpha * (1.0 - p)).clamp(0.0, 1.0)
        } else if self.phase == OverlayPhase::Hidden {
            0.0
        } else {
            // A view-backed display link can stop while the window is hidden.
            // The recording indicator must be readable before its first tick.
            1.0
        }
    }

    /// Vertical glide offset (`pt`) relative to `anchor.y` (`0.0` when `reduce_motion`).
    pub fn panel_y_offset(&self) -> f64 {
        if self.reduce_motion {
            return 0.0;
        }
        if self.exiting {
            let p = ease_out_cubic(self.exit_progress);
            self.exit_start_y + (EXIT_SLIDE_OFFSET - self.exit_start_y) * p
        } else if self.phase == OverlayPhase::Hidden {
            0.0
        } else {
            let p = ease_out_cubic(self.enter_progress);
            self.enter_start_y * (1.0 - p)
        }
    }

    fn target_stop_alpha(&self) -> f64 {
        match self.footer_mode() {
            FooterVisualMode::RecordingLive => 1.0,
            FooterVisualMode::Opening => STOP_ALPHA_STARTING,
            FooterVisualMode::CalmHold => STOP_ALPHA_CALM,
            FooterVisualMode::SlowTranscribing | FooterVisualMode::Hidden => 0.0,
        }
    }

    /// Transition when entering a visible phase from settled `Hidden` or interrupting an exit fade.
    pub fn begin_visible(
        &mut self,
        next_phase: OverlayPhase,
        switched_display: bool,
        reduce_motion: bool,
    ) {
        let was_exiting = self.exiting;
        let cur_y = self.panel_y_offset();

        self.reduce_motion = reduce_motion;
        self.exiting = false;
        self.exit_progress = 1.0;
        self.phase = next_phase;
        self.transcribing_elapsed = 0.0;
        self.has_draft_well = false;
        self.current_height = FOOTER_HEIGHT;
        self.target_height = FOOTER_HEIGHT;
        self.draft_reveal_alpha = 0.0;
        self.current_stop_alpha = if next_phase == OverlayPhase::Recording {
            1.0
        } else {
            STOP_ALPHA_STARTING
        };

        self.enter_start_y = if reduce_motion {
            0.0
        } else if was_exiting && !switched_display {
            cur_y
        } else {
            ENTER_SLIDE_OFFSET
        };
        self.enter_progress = 0.0;
    }

    /// Transition between already-visible phases (`Starting -> Recording`, `Recording -> Transcribing`, etc.).
    pub fn transition_visible_phase(
        &mut self,
        prev_phase: OverlayPhase,
        next_phase: OverlayPhase,
        reduce_motion: bool,
    ) {
        self.reduce_motion = reduce_motion;
        self.phase = next_phase;
        match next_phase {
            OverlayPhase::Starting => {
                self.transcribing_elapsed = 0.0;
                self.has_draft_well = false;
                self.target_height = FOOTER_HEIGHT;
                self.current_height = FOOTER_HEIGHT;
                self.draft_reveal_alpha = 0.0;
            }
            OverlayPhase::Recording => {
                self.transcribing_elapsed = 0.0;
                if prev_phase == OverlayPhase::Starting && reduce_motion {
                    self.current_stop_alpha = 1.0;
                }
            }
            OverlayPhase::Transcribing => {
                self.transcribing_elapsed = 0.0;
                self.retire_draft();
                if reduce_motion {
                    self.current_stop_alpha = STOP_ALPHA_CALM;
                }
            }
            OverlayPhase::Hidden => {}
        }
    }

    fn retire_draft(&mut self) {
        self.has_draft_well = false;
        self.draft_reveal_alpha = 0.0;
        self.current_height = FOOTER_HEIGHT;
        self.target_height = FOOTER_HEIGHT;
    }

    /// Update draft target height while recording.
    pub fn set_recording_draft(&mut self, has_draft: bool, target_height: f64) {
        if !has_draft {
            self.has_draft_well = false;
            self.target_height = FOOTER_HEIGHT;
            self.draft_reveal_alpha = 0.0;
            if self.reduce_motion {
                self.current_height = FOOTER_HEIGHT;
            }
            return;
        }
        let was_draft = self.has_draft_well;
        self.has_draft_well = true;
        self.target_height = target_height;
        if !was_draft {
            self.draft_reveal_alpha = if self.reduce_motion { 1.0 } else { 0.0 };
        }
        if self.reduce_motion {
            self.current_height = target_height;
        }
    }

    /// Begin the non-blocking 120 ms Clean Dissolve exit from the current visual state.
    /// Returns `true` if exit animation is active, or `false` if already invisible and ready to orderOut immediately.
    pub fn begin_exit(&mut self, reduce_motion: bool) -> bool {
        self.reduce_motion = reduce_motion;
        if !self.is_panel_visible() {
            self.phase = OverlayPhase::Hidden;
            self.exiting = false;
            return false;
        }
        let frozen_mode = match self.footer_mode() {
            // Never keep red mic dot lit during dissolve!
            FooterVisualMode::RecordingLive => FooterVisualMode::CalmHold,
            other => other,
        };
        let cur_alpha = self.panel_alpha();
        let cur_y = self.panel_y_offset();

        self.phase = OverlayPhase::Hidden;
        self.retire_draft();

        if cur_alpha <= 0.02 {
            self.reset_hidden();
            return false;
        }

        self.exiting = true;
        self.exit_progress = 0.0;
        self.exit_start_alpha = cur_alpha;
        self.exit_start_y = if reduce_motion { 0.0 } else { cur_y };
        self.exit_footer_mode = frozen_mode;
        true
    }

    /// Reset to settled `Hidden` state after `orderOut(None)`.
    pub fn reset_hidden(&mut self) {
        self.phase = OverlayPhase::Hidden;
        self.exiting = false;
        self.exit_progress = 1.0;
        self.exit_start_alpha = 0.0;
        self.exit_start_y = 0.0;
        self.exit_footer_mode = FooterVisualMode::Hidden;
        self.enter_progress = 1.0;
        self.enter_start_y = 0.0;
        self.transcribing_elapsed = 0.0;
        self.current_height = FOOTER_HEIGHT;
        self.target_height = FOOTER_HEIGHT;
        self.has_draft_well = false;
        self.draft_reveal_alpha = 0.0;
        self.current_stop_alpha = STOP_ALPHA_STARTING;
    }

    /// Advance continuous motion by `dt_secs`. Returns `true` on the exact tick an exit dissolve completes.
    pub fn advance(&mut self, dt_secs: f64) -> bool {
        let dt = dt_secs.clamp(0.0, 0.10);
        if !self.is_panel_visible() {
            return false;
        }

        if self.exiting {
            self.exit_progress = (self.exit_progress + dt / EXIT_DURATION_SECS).min(1.0);
            if self.exit_progress >= 1.0 {
                self.reset_hidden();
                return true;
            }
            return false;
        }

        if self.enter_progress < 1.0 {
            self.enter_progress = (self.enter_progress + dt / ENTER_DURATION_SECS).min(1.0);
        }

        if self.phase == OverlayPhase::Transcribing {
            self.transcribing_elapsed += dt;
        }

        // Smooth critically-damped height easing
        if self.reduce_motion {
            self.current_height = self.target_height;
        } else if (self.target_height - self.current_height).abs() > 0.25 {
            let factor = 1.0 - (-dt / HEIGHT_TAU_SECS).exp();
            self.current_height += (self.target_height - self.current_height) * factor;
            if (self.target_height - self.current_height).abs() <= 0.35 {
                self.current_height = self.target_height;
            }
        } else {
            self.current_height = self.target_height;
        }

        if self.has_draft_well {
            if self.reduce_motion {
                self.draft_reveal_alpha = 1.0;
            } else if self.draft_reveal_alpha < 1.0 {
                self.draft_reveal_alpha =
                    (self.draft_reveal_alpha + dt / DRAFT_REVEAL_SECS).min(1.0);
            }
        }

        // Smooth Stop-button alpha ramp (dimmed on Starting -> bright coral on Recording -> calm on Stop)
        let target_stop = self.target_stop_alpha();
        if self.reduce_motion || (target_stop - self.current_stop_alpha).abs() <= 0.02 {
            self.current_stop_alpha = target_stop;
        } else {
            let factor = 1.0 - (-dt / STOP_ALPHA_TAU_SECS).exp();
            self.current_stop_alpha += (target_stop - self.current_stop_alpha) * factor;
        }

        false
    }
}

/// Overlay geometry in points, independent of the screen edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLayout {
    pub total_height: f64,
    pub text_height: f64,
}

/// All shapes show the entire draft. The native field is measured again if
/// the usable screen requires a wider column or smaller type.
fn layout_for_shape(shape: Shape, measured_text_height: f64) -> OverlayLayout {
    let text_height = (measured_text_height.ceil() + 2.).max(shape.geometry().line_height);
    let (near, far) = shape.text_padding();
    OverlayLayout {
        total_height: FOOTER_HEIGHT + near + text_height + far,
        text_height,
    }
}

impl Default for OverlayLayout {
    fn default() -> Self {
        Self {
            total_height: FOOTER_HEIGHT,
            text_height: 0.,
        }
    }
}

/// Center `width` horizontally on the same screen axis as `anchor` (computed for `OVERLAY_WIDTH`),
/// preserving the fixed bottom `anchor.y`.
pub fn overlay_panel_origin(anchor: NSPoint, width: f64) -> NSPoint {
    NSPoint::new(anchor.x + (OVERLAY_WIDTH - width) * 0.5, anchor.y)
}

/// Physical `NSPanel` geometry operation required for the next frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelFrameAction {
    /// Geometry unchanged within 0.25 pt; skip all WindowServer calls.
    NoOp,
    /// Only origin moved (e.g. entrance glide or exit dissolve); use lightweight `setFrameOrigin`.
    MoveOriginOnly,
    /// Size changed or initial/forced reposition; use `setFrame:display:NO` + update canvas frame.
    ResizeAndMove,
}

/// Classify whether the physical `NSPanel` frame can be skipped, moved via `setFrameOrigin`
/// (zero backing-store reallocation or child re-layout), or requires a full frame resize.
pub fn classify_panel_frame_update(
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    next_origin: NSPoint,
    next_width: f64,
    next_height: f64,
    force_reposition: bool,
) -> PanelFrameAction {
    if force_reposition {
        return PanelFrameAction::ResizeAndMove;
    }
    let Some(cur) = current_origin else {
        return PanelFrameAction::ResizeAndMove;
    };
    let size_changed =
        (current_width - next_width).abs() >= 0.25 || (current_height - next_height).abs() >= 0.25;
    if size_changed {
        return PanelFrameAction::ResizeAndMove;
    }
    let origin_changed =
        (cur.x - next_origin.x).abs() >= 0.25 || (cur.y - next_origin.y).abs() >= 0.25;
    if origin_changed {
        PanelFrameAction::MoveOriginOnly
    } else {
        PanelFrameAction::NoOp
    }
}

/// Decide whether the physical `NSPanel` frame must be updated.
pub fn needs_panel_frame_update(
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    next_origin: NSPoint,
    next_width: f64,
    next_height: f64,
    force_reposition: bool,
) -> bool {
    classify_panel_frame_update(
        current_origin,
        current_width,
        current_height,
        next_origin,
        next_width,
        next_height,
        force_reposition,
    ) != PanelFrameAction::NoOp
}

fn point_in_rect_half_open(point: NSPoint, rect: NSRect) -> bool {
    point.x >= rect.origin.x
        && point.x < rect.origin.x + rect.size.width
        && point.y >= rect.origin.y
        && point.y < rect.origin.y + rect.size.height
}

fn point_in_rect_inclusive(point: NSPoint, rect: NSRect) -> bool {
    point.x >= rect.origin.x
        && point.x <= rect.origin.x + rect.size.width
        && point.y >= rect.origin.y
        && point.y <= rect.origin.y + rect.size.height
}

/// Choose the visible frame of the display currently containing `cursor`.
///
/// For a background `ActivationPolicy::Accessory` app with no key window, `NSScreen::mainScreen`
/// falls back to `screens[0]` (the primary display). Checking `NSEvent::mouseLocation()` against
/// all connected screens keeps the overlay on the monitor the user is actually working on.
pub fn select_display_visible_frame(
    cursor: NSPoint,
    screens: &[(NSRect, NSRect)],
    main_visible: Option<NSRect>,
) -> Option<NSRect> {
    if let Some((_, visible)) = screens
        .iter()
        .find(|(full, _)| point_in_rect_half_open(cursor, *full))
    {
        return Some(*visible);
    }
    if let Some((_, visible)) = screens
        .iter()
        .find(|(full, _)| point_in_rect_inclusive(cursor, *full))
    {
        return Some(*visible);
    }
    main_visible.or_else(|| screens.first().map(|(_, visible)| *visible))
}

/// Compute the bottom-centered overlay anchor for `OVERLAY_WIDTH` inside a display's `visibleFrame`,
/// clamped horizontally so narrow displays never push the overlay off-screen.
pub fn anchor_for_visible_frame(visible: NSRect) -> NSPoint {
    let max_x = visible.origin.x + (visible.size.width - OVERLAY_WIDTH).max(0.0);
    let centered_x = visible.origin.x + (visible.size.width - OVERLAY_WIDTH) * 0.5;
    let x = centered_x.clamp(visible.origin.x, max_x);
    let y = visible.origin.y + 36.0;
    NSPoint::new(x, y)
}

fn countdown(elapsed: Duration) -> Option<u64> {
    let remaining =
        (crate::capture::MAX_RECORDING_SECONDS as u64).saturating_sub(elapsed.as_secs());
    (remaining <= 10).then_some(remaining)
}

/// The elapsed time with `seconds` of recording left.
fn before_limit(seconds: u64) -> Duration {
    Duration::from_secs(crate::capture::MAX_RECORDING_SECONDS as u64 - seconds)
}

/// Format elapsed recording time compactly with steady tabular cadence.
pub fn format_elapsed(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

/// Map raw microphone RMS (`0.0..=1.0`) onto a responsive perceptual meter bar height (`0.0..=1.0`).
pub fn normalize_rms_level(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 0.002 {
        return 0.0;
    }
    ((rms - 0.002) * 8.5).sqrt().clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlayDiff {
    pub visibility_changed: bool,
    pub content_changed: bool,
}

impl OverlayDiff {
    pub fn compute(old: Option<&OverlaySnapshot>, new: &OverlaySnapshot) -> Self {
        let Some(old) = old else {
            return Self {
                visibility_changed: new.phase != OverlayPhase::Hidden,
                content_changed: new.phase != OverlayPhase::Hidden,
            };
        };
        let was_visible = old.phase != OverlayPhase::Hidden;
        let now_visible = new.phase != OverlayPhase::Hidden;
        Self {
            visibility_changed: was_visible != now_visible,
            content_changed: old != new,
        }
    }

    pub fn needs_repaint(self) -> bool {
        self.visibility_changed || self.content_changed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayAction {
    Stop,
}

fn srgb(r: f64, g: f64, b: f64, a: f64) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, a)
}

/// Build an AppKit-owned premultiplied RGBA `NSBitmapImageRep` from raw pixel bytes.
fn build_rgba_bitmap_rep(
    width: usize,
    height: usize,
    size_pt: NSSize,
    rgba: &[u8],
) -> Option<Retained<NSBitmapImageRep>> {
    debug_assert_eq!(rgba.len(), width * height * 4);
    let bytes_per_row = (width * 4) as isize;
    let rep = unsafe {
        NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
            NSBitmapImageRep::alloc(),
            std::ptr::null_mut(),
            width as isize,
            height as isize,
            8,
            4,
            true,
            false,
            NSDeviceRGBColorSpace,
            bytes_per_row,
            32,
        )
    }?;
    let dst = rep.bitmapData();
    if dst.is_null() {
        return None;
    }
    // SAFETY: AppKit allocated `width * height * 4` contiguous bytes for this rep.
    unsafe {
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), dst, rgba.len());
    }
    rep.setSize(size_pt);
    Some(rep)
}

pub(crate) fn should_reduce_motion() -> bool {
    let ws = NSWorkspace::sharedWorkspace();
    // SAFETY: `accessibilityDisplayShouldReduceMotion` is a standard `NSWorkspace` BOOL getter on macOS 10.12+.
    unsafe { msg_send![&ws, accessibilityDisplayShouldReduceMotion] }
}

fn styled_draft_string(
    text: &str,
    shape: Shape,
    draft: &shapes::ShapeStyle,
    scale: f64,
) -> Retained<NSMutableAttributedString> {
    let value = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(text),
    );
    let style = NSMutableParagraphStyle::new();
    let line_height = shape.geometry().line_height * scale;
    style.setMinimumLineHeight(line_height);
    style.setMaximumLineHeight(line_height);
    // Keep the leading edge still as words arrive or get corrected.
    style.setAlignment(NSTextAlignment::Natural);
    style.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
    let range = NSRange::new(0, value.length());
    let font = if scale == 1. {
        draft.font.clone()
    } else {
        draft.font.fontWithSize(draft.font.pointSize() * scale)
    };
    unsafe {
        value.addAttribute_value_range(NSFontAttributeName, &font, range);
        value.addAttribute_value_range(NSForegroundColorAttributeName, &draft.ink, range);
        value.addAttribute_value_range(NSParagraphStyleAttributeName, &style, range);
    }
    value
}

struct PillButtonIvars {
    light: Cell<bool>,
    on_action: Box<dyn Fn(OverlayAction)>,
}

define_class!(
    #[unsafe(super(NSButton))]
    #[thread_kind = MainThreadOnly]
    #[ivars = PillButtonIvars]
    struct PillButton;

    unsafe impl NSObjectProtocol for PillButton {}

    impl PillButton {
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            false
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            self.draw_icon(self.isHighlighted());
        }

        #[unsafe(method(activate:))]
        fn activate(&self, _sender: &NSButton) {
            (self.ivars().on_action)(OverlayAction::Stop);
        }
    }
);

impl PillButton {
    fn set_light(&self, light: bool) {
        if self.ivars().light.replace(light) != light {
            NSView::setNeedsDisplay(self, true);
        }
    }

    fn draw_icon(&self, highlighted: bool) {
        let centered = |size| {
            let inset = (self.bounds().size.width - size) * 0.5;
            NSRect::new(NSPoint::new(inset, inset), NSSize::new(size, size))
        };
        let ink = if self.ivars().light.get() {
            NSColor::blackColor()
        } else {
            NSColor::whiteColor()
        };
        ink.colorWithAlphaComponent(if highlighted { 0.23 } else { 0.11 })
            .setFill();
        NSBezierPath::bezierPathWithOvalInRect(centered(28.)).fill();
        ink.colorWithAlphaComponent(0.92).setFill();
        NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(centered(10.), 2.5, 2.5).fill();
    }

    fn new(on_action: impl Fn(OverlayAction) + 'static, mtm: MainThreadMarker) -> Retained<Self> {
        let frame = NSRect::new(NSPoint::new(OVERLAY_WIDTH - 43., 6.), NSSize::new(34., 34.));
        let btn = Self::alloc(mtm).set_ivars(PillButtonIvars {
            light: Cell::new(false),
            on_action: Box::new(on_action),
        });
        let btn: Retained<Self> = unsafe { msg_send![super(btn), initWithFrame: frame] };
        btn.setButtonType(NSButtonType::MomentaryPushIn);
        btn.setImagePosition(NSCellImagePosition::NoImage);
        btn.setBordered(false);
        btn.setTitle(&NSString::from_str(""));
        btn.setAccessibilityLabel(Some(&NSString::from_str("Stop and transcribe")));
        btn.setToolTip(Some(&NSString::from_str(
            "Stop and transcribe (Right Option)",
        )));
        unsafe {
            btn.setTarget(Some(&btn));
            btn.setAction(Some(sel!(activate:)));
        }
        btn
    }
}

define_class!(
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    struct OverlayNSPanel;

    unsafe impl NSObjectProtocol for OverlayNSPanel {}

    impl OverlayNSPanel {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            false
        }

        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            false
        }
    }
);

impl OverlayNSPanel {
    fn for_frame(bounds: NSRect, mtm: MainThreadMarker) -> Retained<Self> {
        let panel = OverlayNSPanel::alloc(mtm).set_ivars(());
        let panel: Retained<OverlayNSPanel> = unsafe {
            msg_send![
                super(panel),
                initWithContentRect: bounds,
                styleMask: NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
                backing: NSBackingStoreType::Buffered,
                defer: false
            ]
        };
        // SAFETY: Rust owns the panel through Retained, including across close().
        unsafe { panel.setReleasedWhenClosed(false) };
        panel.setOpaque(false);
        panel.setBackgroundColor(Some(&NSColor::clearColor()));
        panel.setHasShadow(true);
        panel.setFloatingPanel(true);
        panel.setHidesOnDeactivate(false);
        panel.setCanHide(false);
        panel.setIgnoresMouseEvents(false);
        panel.setBecomesKeyOnlyIfNeeded(true);
        // Join the current Space before pinning. Keeping Stationary on a
        // hidden panel can strand the next recording on the previous Space.
        panel.setLevel(NSPopUpMenuWindowLevel);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::CanJoinAllApplications
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );
        panel
    }
}

struct CanvasState {
    style: shapes::ShapeStyle,
    appearance: Appearance,
    footer_mode: FooterVisualMode,
    meter: meter::Meter,
    separate_meter: bool,
    dot_phase: f64,
    show_countdown: bool,
    reduce_motion: bool,
}

impl CanvasState {
    fn new(reduce_motion: bool) -> Self {
        let appearance = Appearance::default();
        Self {
            appearance,
            style: appearance.style(),
            footer_mode: FooterVisualMode::Hidden,
            meter: meter::Meter::default(),
            separate_meter: false,
            dot_phase: 0.,
            show_countdown: false,
            reduce_motion,
        }
    }

    fn reset_meter(&mut self) {
        self.show_countdown = false;
        self.meter = meter::Meter::new(self.appearance.sensitivity);
        self.dot_phase = 0.;
    }
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = RefCell<CanvasState>]
    struct OverlayCanvasView;

    unsafe impl NSObjectProtocol for OverlayCanvasView {}

    impl OverlayCanvasView {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, dirty: NSRect) {
            let bounds = self.bounds();
            let w = bounds.size.width;
            let h = bounds.size.height;
            let state = self.ivars().borrow();
            // Mirror the outline. Waveforms and native text stay upright.
            let edge = state.appearance.edge;
            if edge == Edge::Top {
                let mirror = NSAffineTransform::transform();
                mirror.translateXBy_yBy(0., h);
                mirror.scaleXBy_yBy(1., -1.);
                mirror.concat();
            }
            state.draw_background(w, h);
            if state.footer_mode != FooterVisualMode::Hidden
                && edge.y(h, dirty.origin.y, dirty.size.height) < FOOTER_HEIGHT + 0.5
            {
                if edge == Edge::Top {
                    let upright = NSAffineTransform::transform();
                    upright.translateXBy_yBy(0., FOOTER_HEIGHT);
                    upright.scaleXBy_yBy(1., -1.);
                    upright.concat();
                }
                state.draw_recording_row(w);
            }
        }
    }
);

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGWindowIsOnscreen: &'static CFString;
    fn CGWindowListCopyWindowInfo(
        option: u32,
        relative_to_window: u32,
    ) -> *mut CFArray<CFDictionary<CFString, CFType>>;
}

const WINDOW_LIST_INCLUDING_WINDOW: u32 = 1 << 3;

/// Whether WindowServer is displaying this window on the active Space.
///
/// AppKit's `isVisible` and `isOnActiveSpace` describe what the app asked
/// for. A panel can be ordered in, keep its display link running and still
/// belong to no Space. The answer trails an ordering change by one run loop
/// turn. It needs no Screen Recording access for the caller's own window.
fn window_on_screen(window_number: isize) -> bool {
    // Zero is the null window, which would select an unrelated list.
    let Ok(id @ 1..) = u32::try_from(window_number) else {
        return false;
    };
    // SAFETY: Copy returns an owned array of dictionaries, or null.
    let Some(windows) =
        NonNull::new(unsafe { CGWindowListCopyWindowInfo(WINDOW_LIST_INCLUDING_WINDOW, id) })
    else {
        return false;
    };
    // SAFETY: The +1 array is released when `windows` drops.
    let windows = unsafe { CFRetained::from_raw(windows) };
    // SAFETY: The key is an immortal CoreGraphics constant.
    let key = unsafe { kCGWindowIsOnscreen };
    windows
        .get(0)
        .and_then(|window| window.get(key))
        .and_then(|value| value.downcast_ref::<CFBoolean>().map(CFBoolean::as_bool))
        .unwrap_or(false)
}

/// Check often enough to repair a lost panel within a few display frames.
pub(super) const PRESENCE_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelRepair {
    /// Order the same window front again.
    Reorder,
    /// Move the live view to a new window.
    Replace,
    /// WindowServer shows the panel again.
    Restored,
}

impl PanelRepair {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Reorder => "reorder",
            Self::Replace => "replace",
            Self::Restored => "restored",
        }
    }
}

/// One step of presentation repair, for telemetry. It has no user content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresenceReport {
    pub repair: PanelRepair,
    /// Consecutive checks without the panel on screen.
    pub misses: u32,
    /// What AppKit claimed when WindowServer disagreed.
    pub appkit_visible: bool,
    pub appkit_on_active_space: bool,
}

impl PresenceReport {
    /// A long outage, such as a locked screen, repeats the same reorder.
    pub fn notable(&self) -> bool {
        self.repair != PanelRepair::Reorder || self.misses == 1
    }
}

// The first miss can be a window that only needs ordering. A second means
// this window cannot be shown, whatever AppKit reports, so a fresh one takes
// over. The replacement can be lost as well. Through a long outage, such as
// a locked screen, keep reordering and try another window after one second,
// then four times later each time.
const FIRST_REPLACEMENT: u32 = 2;

fn next_replacement(misses: u32) -> u32 {
    misses.saturating_mul(4).max(20)
}

/// Minimal diffed floating status/draft overlay panel (AppKit main thread only).
pub struct OverlayController {
    appearance: Appearance,
    panel: Retained<OverlayNSPanel>,
    presence_misses: u32,
    replace_at_miss: u32,
    next_presence_check: Option<Instant>,
    /// Native checks answer for WindowServer without showing a window.
    presence_override: Option<bool>,
    /// The motion example ignores this many reorders to force a replacement.
    ignored_presents: u8,
    canvas: Retained<OverlayCanvasView>,
    glass: Option<Retained<NSVisualEffectView>>,
    draft_scroll: Retained<NSScrollView>,
    draft_text: Retained<NSTextField>,
    timer_label: Retained<NSTextField>,
    notice_label: Retained<NSTextField>,
    countdown_label: Retained<NSTextField>,
    stop_button: Retained<PillButton>,
    anchor: NSPoint,
    available: NSSize,
    draft_width: f64,
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    motion: OverlayMotion,
    draft_layout: OverlayLayout,
    cached_reduce_motion: bool,
    last_stop_alpha: f64,
    last_footer_mode: FooterVisualMode,
    notice_until: Option<Instant>,
    countdown: Option<u64>,
    last_second: Option<u64>,
    last: Option<OverlaySnapshot>,
    present_on_screen: bool,
}

impl OverlayController {
    pub fn display_view(&self) -> &NSView {
        &self.canvas
    }

    pub fn new(on_action: impl Fn(OverlayAction) + 'static, mtm: MainThreadMarker) -> Self {
        Self::create(on_action, true, mtm)
    }

    /// Construct an overlay instance that never calls `orderFrontRegardless`, for
    /// deterministic offscreen PNG rendering during visual verification.
    pub fn new_offscreen(mtm: MainThreadMarker) -> Self {
        Self::create(|_| {}, false, mtm)
    }

    fn create(
        on_action: impl Fn(OverlayAction) + 'static,
        present_on_screen: bool,
        mtm: MainThreadMarker,
    ) -> Self {
        let (anchor, available) = screen_anchor(mtm, Edge::Bottom);
        let bounds = NSRect::new(anchor, NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT));
        let panel = OverlayNSPanel::for_frame(bounds, mtm);

        let content_rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT),
        );
        let reduce_motion = should_reduce_motion();
        let canvas =
            OverlayCanvasView::alloc(mtm).set_ivars(RefCell::new(CanvasState::new(reduce_motion)));
        let canvas: Retained<OverlayCanvasView> =
            unsafe { msg_send![super(canvas), initWithFrame: content_rect] };

        // Use the same native accessible text field for every shape.
        let draft_text = NSTextField::wrappingLabelWithString(&NSString::from_str(""), mtm);
        draft_text.setMaximumNumberOfLines(0);
        draft_text.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
        draft_text.setFont(Some(&canvas.ivars().borrow().style.font));
        draft_text.setTextColor(Some(&canvas.ivars().borrow().style.ink));
        draft_text.setAccessibilityLabel(Some(&NSString::from_str("Live dictation draft")));

        let draft_scroll = NSScrollView::new(mtm);
        draft_scroll.setDrawsBackground(false);
        draft_scroll.setHasVerticalScroller(false);
        draft_scroll.setHasHorizontalScroller(false);
        draft_scroll.setDocumentView(Some(&draft_text));
        draft_scroll.setHidden(true);
        canvas.addSubview(&draft_scroll);

        let timer_label = NSTextField::labelWithString(&NSString::from_str("00:00"), mtm);
        timer_label.setFrame(NSRect::new(
            NSPoint::new(34.0, 13.5),
            NSSize::new(50.0, 18.0),
        ));
        timer_label.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(
            13.0,
            unsafe { NSFontWeightMedium },
        )));
        timer_label.setAccessibilityLabel(Some(&NSString::from_str("Recording duration")));
        timer_label.setHidden(true);
        canvas.addSubview(&timer_label);

        let notice_label = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        notice_label.setFrame(NSRect::new(
            NSPoint::new(22., 13.),
            NSSize::new(OVERLAY_WIDTH - 44., 19.),
        ));
        notice_label.setAlignment(NSTextAlignment::Center);
        notice_label.setFont(Some(&NSFont::systemFontOfSize_weight(13., unsafe {
            NSFontWeightMedium
        })));
        notice_label.setTextColor(Some(&NSColor::whiteColor()));
        notice_label.setHidden(true);
        canvas.addSubview(&notice_label);

        let countdown_label = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        countdown_label.setFont(Some(&NSFont::systemFontOfSize_weight(12., unsafe {
            NSFontWeightMedium
        })));
        countdown_label.setAccessibilityLabel(Some(&NSString::from_str("Time remaining")));
        countdown_label.setHidden(true);
        canvas.addSubview(&countdown_label);

        let stop_button = PillButton::new(on_action, mtm);
        canvas.addSubview(&stop_button);
        // Keep the behind-window blur below the canvas. The offscreen
        // renderer retains the same translucent tint over its example scene.
        let glass = if present_on_screen {
            let root = NSView::initWithFrame(NSView::alloc(mtm), content_rect);
            let glass =
                NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), content_rect);
            glass.setMaterial(NSVisualEffectMaterial::HUDWindow);
            glass.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
            glass.setState(NSVisualEffectState::Active);
            glass.setWantsLayer(true);
            if let Some(layer) = glass.layer() {
                layer.setMasksToBounds(true);
            }
            glass.setHidden(true);
            root.addSubview(&glass);
            root.addSubview(&canvas);
            panel.setContentView(Some(&root));
            Some(glass)
        } else {
            panel.setContentView(Some(&canvas));
            None
        };

        Self {
            appearance: Appearance::default(),
            panel,
            presence_misses: 0,
            replace_at_miss: FIRST_REPLACEMENT,
            next_presence_check: None,
            presence_override: None,
            ignored_presents: 0,
            canvas,
            glass,
            draft_scroll,
            draft_text,
            timer_label,
            notice_label,
            countdown_label,
            stop_button,
            anchor,
            available,
            draft_width: OVERLAY_WIDTH,
            current_origin: None,
            current_width: OVERLAY_WIDTH,
            current_height: FOOTER_HEIGHT,
            motion: OverlayMotion::new(reduce_motion),
            draft_layout: OverlayLayout::default(),
            cached_reduce_motion: reduce_motion,
            last_stop_alpha: STOP_ALPHA_STARTING,
            last_footer_mode: FooterVisualMode::Hidden,
            notice_until: None,
            countdown: None,
            last_second: None,
            last: None,
            present_on_screen,
        }
    }

    fn set_appearance(&mut self, appearance: Appearance) {
        if appearance.shape != self.appearance.shape || appearance.color != self.appearance.color {
            let style = appearance.style();
            if let Some(glass) = &self.glass {
                glass.setHidden(appearance.color != Palette::Quartz);
                if let Some(layer) = glass.layer() {
                    // Keep all blur inside the single panel, including cut corners.
                    let radius = if appearance.shape == Shape::Cut {
                        22.
                    } else {
                        appearance.shape.geometry().radius
                    };
                    layer.setCornerRadius(radius);
                }
                glass.setFrame(self.canvas.bounds());
            }
            self.draft_text.setFont(Some(&style.font));
            self.draft_text.setTextColor(Some(&style.ink));
            self.canvas.ivars().borrow_mut().style = style;
        }
        self.appearance = appearance;
        let mut state = self.canvas.ivars().borrow_mut();
        state.appearance = appearance;
        state.meter.sensitivity = appearance.sensitivity;
    }

    // Elevated panels are transient by default, so Mission Control hides
    // them during a swipe. Pin only the active recorder, after ordering it
    // front. Neither a desktop switch nor a fade should steal keyboard focus.
    fn set_stationary(&self, active: bool) {
        let mut behavior = self.panel.collectionBehavior();
        if behavior.contains(NSWindowCollectionBehavior::Stationary) != active {
            behavior.set(NSWindowCollectionBehavior::Stationary, active);
            self.panel.setCollectionBehavior(behavior);
        }
    }

    fn present_active_panel(&mut self) {
        if self.ignored_presents > 0 {
            self.ignored_presents -= 1;
        } else if self.present_on_screen {
            self.set_stationary(false);
            self.panel.setLevel(NSPopUpMenuWindowLevel);
            self.panel.orderFrontRegardless();
        }
        self.set_stationary(true);
    }

    // A stuck panel has been seen in only the Spaces created after it was
    // lost, so ordering it front elsewhere shows nothing. Without
    // CanJoinAllSpaces, WindowServer assigns a window to the active Space.
    // Restoring the behavior then adds the others.
    fn rejoin_active_space(&self) {
        if !self.present_on_screen || self.ignored_presents > 0 {
            return;
        }
        let mut joined = self.panel.collectionBehavior();
        joined.remove(NSWindowCollectionBehavior::Stationary);
        self.panel.setCollectionBehavior(
            NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );
        self.panel.orderFrontRegardless();
        self.panel.setCollectionBehavior(joined);
    }

    fn restart_presence_checks(&mut self) {
        self.presence_misses = 0;
        self.replace_at_miss = FIRST_REPLACEMENT;
        self.next_presence_check = Some(Instant::now() + PRESENCE_INTERVAL);
    }

    /// Confirm with WindowServer that the panel is displayed and repair it
    /// if not. Display callbacks and the frame deadline both arrive here,
    /// because a panel missing from every Space can still receive frames.
    /// Repairs never restart the recording, replace the draft or take focus.
    fn check_presentation(&mut self, now: Instant) -> Option<PresenceReport> {
        if self.motion.exiting || self.next_presence_check.is_some_and(|at| now < at) {
            return None;
        }
        let offscreen = self.present_on_screen && self.panel.screen().is_none();
        let on_screen = match self.presence_override {
            Some(answer) => answer,
            None if !self.present_on_screen => return None,
            None => !offscreen && window_on_screen(self.panel.windowNumber()),
        };
        self.next_presence_check = Some(now + PRESENCE_INTERVAL);
        let appkit_visible = self.panel.isVisible();
        let appkit_on_active_space = self.panel.isOnActiveSpace();
        let report = |repair, misses| PresenceReport {
            repair,
            misses,
            appkit_visible,
            appkit_on_active_space,
        };
        if on_screen {
            let misses = std::mem::take(&mut self.presence_misses);
            self.replace_at_miss = FIRST_REPLACEMENT;
            return (misses > 0).then(|| report(PanelRepair::Restored, misses));
        }
        self.presence_misses += 1;
        if offscreen {
            (self.anchor, self.available) = screen_anchor(self.panel.mtm(), self.appearance.edge);
            self.draft_width = self.appearance.shape.dock_width().min(self.available.width);
            if let Some(snapshot) = self.last.take() {
                self.update_recording_draft_content(&snapshot.draft_text);
                self.last = Some(snapshot);
            }
            self.apply_panel_frame_and_alpha(true);
        }
        let mut replace = self.presence_misses >= self.replace_at_miss;
        if !replace {
            self.rejoin_active_space();
            self.present_active_panel();
            // AppKit can already tell that ordering a detached window failed.
            // Replace it now instead of waiting for the next check.
            replace = self.present_on_screen
                && self.presence_misses == 1
                && !self.panel.isVisible()
                && !self.panel.isOnActiveSpace();
        }
        if replace {
            self.replace_panel();
            self.replace_at_miss = next_replacement(self.presence_misses);
        }
        self.canvas.setNeedsDisplay(true);
        let repair = if replace {
            PanelRepair::Replace
        } else {
            PanelRepair::Reorder
        };
        Some(report(repair, self.presence_misses))
    }

    fn replace_panel(&mut self) {
        // Move the whole root, including the blur and the canvas that owns
        // the meter and drives the existing view-backed display link.
        let Some(root) = self.panel.contentView() else {
            return;
        };
        let fresh = OverlayNSPanel::for_frame(self.panel.frame(), self.panel.mtm());
        fresh.setIgnoresMouseEvents(self.panel.ignoresMouseEvents());
        fresh.setAlphaValue(self.panel.alphaValue());
        self.panel.orderOut(None);
        self.panel.setContentView(None);
        self.panel.close();
        fresh.setContentView(Some(&root));
        self.panel = fresh;
        self.present_active_panel();
    }

    /// A bounded, click-through recovery hint. No timer runs after it expires.
    pub fn notice(&mut self, message: &'static str) {
        self.finish_exit();
        self.set_appearance(Palette::Classic.preset(self.appearance.edge));
        self.notice_until = Some(Instant::now() + Duration::from_secs(3));
        self.restart_presence_checks();
        self.panel.setIgnoresMouseEvents(true);
        self.notice_label
            .setStringValue(&NSString::from_str(message));
        self.notice_label.setHidden(false);
        self.canvas.setNeedsDisplay(true);
        if self.present_on_screen {
            self.panel.setLevel(NSPopUpMenuWindowLevel);
            self.panel.orderFrontRegardless();
        }
    }

    /// Refresh the cached macOS Reduce Motion preference (called on session start and
    /// accessibility notifications so live draft updates never query `NSWorkspace`).
    pub fn refresh_reduce_motion(&mut self) {
        let rm = should_reduce_motion();
        self.cached_reduce_motion = rm;
        self.motion.reduce_motion = rm;
        let mut cs = self.canvas.ivars().borrow_mut();
        cs.reduce_motion = rm;
    }

    /// Apply a new overlay snapshot strictly via diffing. Returns `true` iff a UI
    /// update/repaint was actually performed.
    pub fn apply(&mut self, next: &OverlaySnapshot) -> bool {
        self.apply_with_appearance(next, Appearance::default())
    }

    pub fn apply_with_appearance(
        &mut self,
        next: &OverlaySnapshot,
        appearance: Appearance,
    ) -> bool {
        let diff = OverlayDiff::compute(self.last.as_ref(), next);
        let old = self.appearance;
        let visible = next.phase != OverlayPhase::Hidden;
        let restyle = visible && old != appearance;
        if !diff.needs_repaint() && !restyle {
            return false;
        }

        let prev_phase = self.last.as_ref().map_or(OverlayPhase::Hidden, |s| s.phase);
        if next.phase != OverlayPhase::Recording {
            // Retire both the rendered text and its accessibility value now.
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_scroll.setHidden(true);
        }
        if diff.visibility_changed && visible && self.present_on_screen {
            self.cached_reduce_motion = should_reduce_motion();
        }
        let reduce_motion = self.cached_reduce_motion;

        if !visible {
            // Ignore style edits during a fade. Never re-arm a stale exit or
            // make the panel clickable again until a new recording starts.
            self.set_stationary(false);
            self.panel.setIgnoresMouseEvents(true);
            self.stop_button.setEnabled(false);
            if self.motion.begin_exit(reduce_motion) {
                self.sync_controls_for_mode(true);
                self.sync_draft_subviews();
                self.apply_panel_frame_and_alpha(false);
                self.canvas.setNeedsDisplay(true);
            } else {
                self.finish_exit();
            }
        } else {
            let entered = diff.visibility_changed;
            let geometry = old.shape != appearance.shape || old.edge != appearance.edge;
            if restyle {
                self.set_appearance(appearance);
            }
            if entered {
                self.restart_presence_checks();
                self.notice_until = None;
                let (next_anchor, available) = screen_anchor(self.panel.mtm(), appearance.edge);
                self.available = available;
                self.draft_width = appearance.shape.dock_width().min(available.width);
                let switched_display = (next_anchor.x - self.anchor.x).abs() > 1.0
                    || (next_anchor.y - self.anchor.y).abs() > 1.0;
                self.anchor = next_anchor;
                self.last_second = None;
                self.draft_text.setStringValue(&NSString::from_str(""));
                self.draft_layout = OverlayLayout::default();
                self.panel.setIgnoresMouseEvents(false);
                self.motion
                    .begin_visible(next.phase, switched_display, reduce_motion);
            } else {
                // Settings might be open on another monitor. Keep the display
                // chosen at Start and only change the edge on that display.
                if old.edge != appearance.edge {
                    let distance = self.available.height - FOOTER_HEIGHT;
                    self.anchor.y += if appearance.edge == Edge::Top {
                        distance
                    } else {
                        -distance
                    };
                }
                if prev_phase != next.phase {
                    self.motion
                        .transition_visible_phase(prev_phase, next.phase, reduce_motion);
                }
            }
            self.motion.reduce_motion = reduce_motion;
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                if entered
                    || (next.phase == OverlayPhase::Recording
                        && prev_phase == OverlayPhase::Starting)
                {
                    cs.reset_meter();
                }
                cs.reduce_motion = reduce_motion;
            }
            if self.last_second.is_none() {
                self.timer_label
                    .setStringValue(&NSString::from_str("00:00"));
                self.last_second = Some(0);
            }
            if next.phase == OverlayPhase::Recording
                && (diff.content_changed
                    || old.shape != appearance.shape
                    || old.color != appearance.color)
            {
                self.update_recording_draft_content(&next.draft_text);
                if !entered && old.shape != appearance.shape && self.motion.has_draft_well {
                    // The width, font and line breaks have already switched.
                    // Apply the matching height in the same window transaction.
                    // Subsequent words continue to use the normal expansion.
                    self.motion.current_height = self.motion.target_height;
                }
            }
            if entered || restyle || prev_phase != next.phase {
                self.sync_controls_for_mode(true);
            }
            self.sync_draft_subviews();
            self.apply_panel_frame_and_alpha(entered || geometry);
            self.canvas.setNeedsDisplay(true);

            if entered {
                self.present_active_panel();
            }
        }
        if diff.content_changed {
            self.last = Some(next.clone());
        }
        true
    }

    /// Scalar levels are only used by native snapshots.
    fn tick_with_dt(&mut self, dt_secs: f64, elapsed: Duration, rms: f32) -> bool {
        let mut voice = VoiceFrame::default();
        voice.count = ((dt_secs / 0.005).round() as usize).min(voice.bins.len());
        voice.bins[..voice.count].fill(VoiceBin {
            rms,
            high: rms * 2.,
            low: rms * 2.,
        });
        self.tick_with_voice(dt_secs, elapsed, voice)
    }

    /// Live display frames and the comparison use the same audio clock.
    pub fn tick_with_voice(&mut self, dt_secs: f64, elapsed: Duration, voice: VoiceFrame) -> bool {
        if !self.motion.is_panel_visible() {
            return false;
        }

        let prev_height = self.motion.current_height;
        let prev_y = self.motion.panel_y_offset();
        let prev_reveal = self.motion.draft_reveal_alpha;
        let prev_mode = self.motion.footer_mode();

        let finished_exit = self.motion.advance(dt_secs);
        if finished_exit {
            self.finish_exit();
            return true;
        }

        let mode = self.motion.footer_mode();
        let mode_changed = mode != prev_mode;
        let height_changed = (self.motion.current_height - prev_height).abs() > 0.05;
        // The native window can be transparent even while callbacks continue.
        // Compare with AppKit, not just the previous animation sample.
        let alpha_changed = (self.motion.panel_alpha() - self.panel.alphaValue()).abs() > 0.002;
        let y_changed = (self.motion.panel_y_offset() - prev_y).abs() > 0.05;
        let reveal_changed = (self.motion.draft_reveal_alpha - prev_reveal).abs() > 0.005;

        match mode {
            FooterVisualMode::RecordingLive => {
                let remaining = countdown(elapsed);
                if self.countdown != remaining {
                    let countdown_changed = self.countdown.is_some() != remaining.is_some();
                    self.countdown = remaining;
                    let label = remaining.map_or_else(String::new, |n| format!("−0:{n:02}"));
                    self.countdown_label
                        .setStringValue(&NSString::from_str(&label));
                    self.countdown_label.setHidden(remaining.is_none());
                    if countdown_changed {
                        self.canvas.ivars().borrow_mut().show_countdown = remaining.is_some();
                        self.canvas.setNeedsDisplay(true);
                    }
                }
                if self.last_second != Some(elapsed.as_secs()) {
                    self.timer_label
                        .setStringValue(&NSString::from_str(&format_elapsed(elapsed)));
                    self.last_second = Some(elapsed.as_secs());
                }
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.meter.advance(dt_secs, &voice);
            }
            FooterVisualMode::Opening => {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.dot_phase = (cs.dot_phase + dt_secs * 9.0) % std::f64::consts::TAU;
            }
            FooterVisualMode::CalmHold => {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.meter.decay(dt_secs);
            }
            FooterVisualMode::SlowTranscribing => {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.dot_phase = (cs.dot_phase + dt_secs * 9.0) % std::f64::consts::TAU;
            }
            FooterVisualMode::Hidden => {}
        }

        if mode_changed {
            self.sync_controls_for_mode(false);
        } else {
            self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
        }

        if mode_changed || height_changed || reveal_changed {
            self.sync_draft_subviews();
        }
        if height_changed || y_changed || alpha_changed {
            self.apply_panel_frame_and_alpha(false);
        }

        if mode_changed || height_changed || reveal_changed {
            self.canvas.setNeedsDisplay(true);
        } else {
            if self.motion.reduce_motion
                && matches!(
                    mode,
                    FooterVisualMode::Opening | FooterVisualMode::SlowTranscribing
                )
            {
                return true;
            }
            let mut dirty = self
                .canvas
                .ivars()
                .borrow()
                .meter_bounds(self.current_width);
            dirty.origin.y =
                self.appearance
                    .edge
                    .y(self.current_height, dirty.origin.y, dirty.size.height);
            self.canvas.setNeedsDisplayInRect(dirty);
        }
        true
    }

    fn finish_exit(&mut self) {
        self.set_stationary(false);
        self.notice_until = None;
        self.countdown = None;
        self.motion.reset_hidden();
        self.last_footer_mode = FooterVisualMode::Hidden;
        self.draft_layout = OverlayLayout::default();
        {
            let mut cs = self.canvas.ivars().borrow_mut();
            cs.footer_mode = FooterVisualMode::Hidden;
            cs.reset_meter();
        }
        self.draft_text.setStringValue(&NSString::from_str(""));
        self.draft_scroll.setHidden(true);
        self.timer_label.setHidden(true);
        self.notice_label.setHidden(true);
        self.countdown_label.setHidden(true);
        self.stop_button.setHidden(true);
        self.stop_button.setEnabled(false);
        self.panel.setIgnoresMouseEvents(false);
        self.set_panel_alpha_if_changed(1.0);
        self.resize_panel_to(self.anchor, OVERLAY_WIDTH, FOOTER_HEIGHT, false);
        if self.present_on_screen {
            self.panel.orderOut(None);
        }
    }

    fn set_panel_alpha_if_changed(&self, alpha: f64) {
        if (alpha - self.panel.alphaValue()).abs() > 0.002 {
            self.panel.setAlphaValue(alpha);
        }
    }

    fn set_stop_alpha_if_changed(&mut self, alpha: f64) {
        if (alpha - self.last_stop_alpha).abs() > 0.002 {
            self.stop_button.setAlphaValue(alpha);
            self.last_stop_alpha = alpha;
        }
    }

    fn sync_controls_for_mode(&mut self, force: bool) {
        let mode = self.motion.footer_mode();
        self.canvas.ivars().borrow_mut().footer_mode = mode;
        if force || mode != self.last_footer_mode {
            self.last_footer_mode = mode;
            if mode != FooterVisualMode::RecordingLive {
                self.countdown = None;
                self.canvas.ivars().borrow_mut().show_countdown = false;
            }
            self.countdown_label.setHidden(self.countdown.is_none());
            self.stop_button
                .set_light(self.appearance.color.colors().light);
            self.stop_button
                .setEnabled(self.motion.phase.controls().stop);
            let ink = self.canvas.ivars().borrow().style.ink.clone();
            self.timer_label.setHidden(mode == FooterVisualMode::Hidden);
            self.timer_label.setTextColor(Some(&ink));
            self.countdown_label.setTextColor(Some(&ink));
            self.timer_label
                .setAccessibilityLabel(Some(&NSString::from_str(match mode {
                    FooterVisualMode::Opening => "Opening microphone",
                    FooterVisualMode::RecordingLive => "Listening, recording duration",
                    _ => "Transcribing, recording duration",
                })));
            self.notice_label.setHidden(true);
            self.stop_button.setHidden(matches!(
                mode,
                FooterVisualMode::SlowTranscribing | FooterVisualMode::Hidden
            ));
        }
        self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
    }

    /// Use the entire usable screen before reducing the type. Only run on
    /// changes to words or typography. Measurements and the visible field share the same font,
    /// attributes and line breaking, including explicit breaks and corrections.
    fn fit_draft(&mut self, text: &str) -> OverlayLayout {
        let shape = self.appearance.shape;
        let set_text = |scale| {
            let styled =
                styled_draft_string(text, shape, &self.canvas.ivars().borrow().style, scale);
            self.draft_text.setAttributedStringValue(&styled);
        };
        let measure = |width| {
            layout_for_shape(
                shape,
                measure_wrapping_height(&self.draft_text, shape.draft_column(width).1),
            )
        };
        set_text(1.);
        let mut width = shape.dock_width().min(self.available.width);
        let mut layout = measure(width);
        let limit = self.available.height;
        let (near, far) = shape.text_padding();
        let room = limit - FOOTER_HEIGHT - near - far;
        while layout.total_height > limit && width < self.available.width {
            let ratio = (layout.text_height / room).max(1.10);
            // Widen in steps so a few extra words won't continuously
            // reflow the entire draft or move either end of the control row.
            let steps = ((width * ratio - shape.dock_width()) / 64.).ceil();
            width = (shape.dock_width() + 64. * steps).min(self.available.width);
            layout = measure(width);
        }
        // Several minutes of speech, a very narrow desktop or forced line
        // breaks can still require smaller type.
        let mut scale = 1.;
        while layout.total_height > limit && scale > 0.01 {
            scale *= (room / layout.text_height).sqrt().min(0.92);
            set_text(scale);
            layout = measure(width);
        }
        self.draft_width = width;
        layout
    }

    fn update_recording_draft_content(&mut self, text: &str) {
        if text.is_empty() {
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_layout = OverlayLayout::default();
            self.motion.set_recording_draft(false, FOOTER_HEIGHT);
            return;
        }

        let layout = self.fit_draft(text);
        let (_, col_w) = self.appearance.shape.draft_column(self.draft_width);
        self.draft_layout = layout;
        self.motion.set_recording_draft(true, layout.total_height);
        self.draft_text.setFrame(NSRect::new(
            NSPoint::new(0., 0.),
            NSSize::new(col_w, layout.text_height),
        ));
        self.draft_text.scrollPoint(NSPoint::new(0., 0.));
    }

    fn sync_draft_subviews(&mut self) {
        let h = self.motion.current_height;
        let alpha = self.motion.draft_reveal_alpha.clamp(0., 1.);
        let shape = self.appearance.shape;
        if !self.motion.has_draft_well
            || h < FOOTER_HEIGHT + shape.geometry().line_height
            || alpha <= 0.01
        {
            self.draft_scroll.setHidden(true);
            return;
        }
        let (x, width) = shape.draft_column(self.draft_width);
        let (near, far) = shape.text_padding();
        // Give the glyphs room first and settle the margins as the panel
        // expands. The native clip view has no line cap or scrollbar.
        let height = self.draft_layout.text_height.min(h - FOOTER_HEIGHT);
        let scale = ((h - FOOTER_HEIGHT - height) / (near + far)).min(1.);
        let y = match self.appearance.edge {
            Edge::Bottom => FOOTER_HEIGHT + near * scale,
            Edge::Top => h - FOOTER_HEIGHT - near * scale - height,
        };
        let frame = NSRect::new(NSPoint::new(x, y), NSSize::new(width, height));
        if frame != self.draft_scroll.frame() {
            self.draft_scroll.setFrame(frame);
        }
        self.draft_scroll.setHidden(false);
        self.draft_scroll.setAlphaValue(alpha);
    }

    fn apply_panel_frame_and_alpha(&mut self, force_reposition: bool) {
        let width = if self.motion.has_draft_well {
            self.draft_width
        } else {
            self.appearance.shape.dock_width().min(self.available.width)
        };
        let height = self.motion.current_height;
        let base_origin = overlay_panel_origin(self.anchor, width);
        let dy = self.motion.panel_y_offset();
        let origin = NSPoint::new(
            base_origin.x,
            base_origin.y
                + match self.appearance.edge {
                    Edge::Bottom => dy,
                    Edge::Top => FOOTER_HEIGHT - height - dy,
                },
        );
        self.resize_panel_to(origin, width, height, force_reposition);
        self.set_panel_alpha_if_changed(self.motion.panel_alpha());
        self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
    }

    fn layout_timer(&self) {
        let x = ((self.current_width - self.appearance.shape.dock_width()) * 0.5).max(0.) + 33.;
        let y = self
            .appearance
            .edge
            .y(self.current_height, 0., FOOTER_HEIGHT);
        self.timer_label.setFrame(NSRect::new(
            NSPoint::new(x, y + 13.5),
            NSSize::new(46., 18.),
        ));
        self.countdown_label.setAlignment(NSTextAlignment::Left);
        self.countdown_label.setFrame(NSRect::new(
            NSPoint::new(x + 46., y + 14.),
            NSSize::new(46., 17.),
        ));
    }

    fn resize_panel_to(
        &mut self,
        origin: NSPoint,
        width: f64,
        height: f64,
        force_reposition: bool,
    ) {
        match classify_panel_frame_update(
            self.current_origin,
            self.current_width,
            self.current_height,
            origin,
            width,
            height,
            force_reposition,
        ) {
            PanelFrameAction::NoOp => return,
            PanelFrameAction::MoveOriginOnly => {
                // Lightweight WindowServer origin move during entrance glide & Clean Dissolve:
                // zero backing-store reallocation, zero child re-layout, zero synchronous drawRect!
                self.current_origin = Some(origin);
                self.panel.setFrameOrigin(origin);
                return;
            }
            PanelFrameAction::ResizeAndMove => {}
        }
        self.current_origin = Some(origin);
        self.current_width = width;
        self.current_height = height;
        let frame = NSRect::new(origin, NSSize::new(width, height));
        // Pass `display: false` so AppKit coalesces redraws into one VSync pass instead of
        // forcing a synchronous full-window display flush inside the event loop tick.
        self.panel.setFrame_display(frame, false);
        self.canvas.setFrame(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(width, height),
        ));
        let shape = self.appearance.shape;
        if let Some(glass) = &self.glass
            && self.appearance.color == Palette::Quartz
        {
            glass.setFrame(self.canvas.bounds());
        }
        let dock_y = self.appearance.edge.y(height, 0., FOOTER_HEIGHT);
        if self.motion.is_panel_visible() {
            let inset = ((width - shape.dock_width()) * 0.5).max(0.);
            self.stop_button.setFrame(NSRect::new(
                NSPoint::new(width - inset - 43., dock_y + 6.),
                NSSize::new(34., 34.),
            ));
            self.layout_timer();
        }
    }

    /// Capture the current rendered overlay canvas directly to a PNG file.
    fn bitmap(&self) -> Result<Retained<NSBitmapImageRep>> {
        self.canvas.display();
        let bounds = self.canvas.bounds();
        let bitmap = self
            .canvas
            .bitmapImageRepForCachingDisplayInRect(bounds)
            .context("create overlay bitmap image rep")?;
        self.canvas
            .cacheDisplayInRect_toBitmapImageRep(bounds, &bitmap);
        Ok(bitmap)
    }

    /// Cache the Settings panel without the wave. A separate view can then
    /// animate just the meter without remeasuring text or allocating bitmaps.
    pub(crate) fn example(
        &mut self,
        appearance: Appearance,
        show: bool,
    ) -> Result<(Retained<objc2_app_kit::NSImage>, NSRect)> {
        assert!(!self.present_on_screen);
        self.cached_reduce_motion = true;
        let snapshot = OverlaySnapshot::from_state(
            Activity::Recording,
            show,
            "Let’s take the 8:30 ferry on Thursday and walk up to the lighthouse before lunch",
        );
        self.apply_with_appearance(&snapshot, appearance);
        self.canvas.ivars().borrow_mut().separate_meter = true;
        self.tick_with_dt(0.04, Duration::from_secs(8), 0.);
        let state = self.canvas.ivars().borrow();
        let mut bounds = state.meter_bounds(self.current_width);
        bounds.origin.y =
            appearance
                .edge
                .y(self.current_height, bounds.origin.y, bounds.size.height);
        let bitmap = self.bitmap()?;
        let image = objc2_app_kit::NSImage::initWithSize(
            objc2_app_kit::NSImage::alloc(),
            self.canvas.bounds().size,
        );
        image.addRepresentation(&bitmap);
        Ok((image, bounds))
    }

    /// Capture the opacity normally applied by WindowServer as well as the canvas.
    pub fn snapshot_frame_png(&self, path: &Path) -> Result<()> {
        let bitmap = self.bitmap()?;
        let alpha = self.motion.panel_alpha();
        if alpha < 1. {
            // Draw into an AppKit-owned transparent backing store. This also
            // clears any stale pixels after the panel has been ordered out.
            let size = self.canvas.bounds().size;
            let w = bitmap.pixelsWide() as usize;
            let h = bitmap.pixelsHigh() as usize;
            let target =
                build_rgba_bitmap_rep(w, h, size, &vec![0; w * h * 4]).context("allocate frame")?;
            let context = NSGraphicsContext::graphicsContextWithBitmapImageRep(&target)
                .context("create frame context")?;
            NSGraphicsContext::saveGraphicsState_class();
            NSGraphicsContext::setCurrentContext(Some(&context));
            unsafe {
                bitmap.drawInRect_fromRect_operation_fraction_respectFlipped_hints(
                    self.canvas.bounds(),
                    NSRect::default(),
                    NSCompositingOperation::SourceOver,
                    alpha,
                    true,
                    None,
                );
            }
            NSGraphicsContext::restoreGraphicsState_class();
            return Self::write_png(&target, path);
        }
        Self::write_png(&bitmap, path)
    }

    pub fn snapshot_png(&self, path: &Path) -> Result<()> {
        let bitmap = self.bitmap()?;
        Self::write_png(&bitmap, path)
    }

    fn write_png(bitmap: &NSBitmapImageRep, path: &Path) -> Result<()> {
        let png = unsafe {
            bitmap.representationUsingType_properties(
                NSBitmapImageFileType::PNG,
                &NSDictionary::new(),
            )
        }
        .context("encode overlay PNG")?;
        std::fs::write(path, png.to_vec())?;
        Ok(())
    }
}

/// Render an offscreen visual verification suite covering all panel shapes and states
/// without touching any live daemon or screen.
pub fn render_overlay_preview_suite(
    output_dir: &Path,
    mtm: MainThreadMarker,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(output_dir)?;
    display_link::verify_display_link(mtm)?;
    let mut overlay = OverlayController::new_offscreen(mtm);
    if std::env::var("NEMO_PREVIEW_REDUCE_MOTION").as_deref() == Ok("1") {
        overlay.cached_reduce_motion = true;
    }
    let mut outputs = Vec::new();

    // Helper to prime a realistic speech waveform envelope and let height interpolation settle.
    let feed_wave =
        |overlay: &mut OverlayController, elapsed: Duration, seed: usize, ticks: usize| {
            for i in 0..ticks {
                let t = (i + seed) as f32 * 0.27;
                let burst = (t.sin().abs() * 0.65 + (t * 0.43).cos().abs() * 0.35).powf(1.4);
                let rms = 0.004 + burst * 0.075;
                let _ = overlay.tick_with_dt(0.033, elapsed, rms);
            }
        };

    // Opening shows a neutral ring and allows an early Stop.
    overlay.apply(&OverlaySnapshot::from_state(Activity::Starting, true, ""));
    for _ in 0..4 {
        let _ = overlay.tick_with_dt(0.025, Duration::ZERO, 0.0);
    }
    let p0 = output_dir.join("00-starting.png");
    overlay.snapshot_png(&p0)?;
    outputs.push(p0);

    // A slow mic retains the neutral opening indicator.
    overlay.apply(&OverlaySnapshot::from_state(Activity::Starting, true, ""));
    for _ in 0..8 {
        let _ = overlay.tick_with_dt(0.030, Duration::ZERO, 0.0);
    }
    let p0b = output_dir.join("01-starting-slow-mic.png");
    overlay.snapshot_png(&p0b)?;
    outputs.push(p0b);

    // 1. Fresh recording (live red mic dot + waveform, 0 pt jump)
    overlay.apply(&OverlaySnapshot::from_state(Activity::Recording, true, ""));
    feed_wave(&mut overlay, Duration::from_millis(1400), 2, WAVE_BARS);
    let p1 = output_dir.join("02-recording-listening.png");
    overlay.snapshot_png(&p1)?;
    outputs.push(p1);

    // 2. Single-line draft expanding smoothly upwards
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Move the design review to Tuesday morning.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(3200), 9, 10);
    let p2 = output_dir.join("03-draft-single-line.png");
    overlay.snapshot_png(&p2)?;
    outputs.push(p2);

    // 3. Multi-line draft wrapping upwards
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Right off the bat, I can see that the preview panel is wrapping cleanly and expanding upwards instead of hiding words off the right edge.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(7800), 17, 12);
    let p3 = output_dir.join("04-draft-multiline.png");
    overlay.snapshot_png(&p3)?;
    outputs.push(p3);

    // 4. A full paragraph without a line limit.
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "On Friday we can take the first ferry to the island, walk up to the lighthouse, and have lunch on the beach. If the fog is still thick, the little museum by the harbor opens at ten. Remember to bring the old photographs so we can compare the view. The last ferry back leaves at six, which gives us plenty of time to walk around the point and visit the bookshop before we head home.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(14600), 29, 45);
    let p4 = output_dir.join("05-draft-long.png");
    overlay.snapshot_png(&p4)?;
    outputs.push(p4);

    feed_wave(&mut overlay, before_limit(8), 1, 3);
    let countdown_path = output_dir.join("05a-countdown.png");
    overlay.snapshot_png(&countdown_path)?;
    outputs.push(countdown_path);

    // 5a. Stop immediately retires the draft and red dot.
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Transcribing,
        true,
        "ignored while transcribing",
    ));
    let _ = overlay.tick_with_dt(0.025, Duration::from_millis(14600), 0.0);
    let p5a = output_dir.join("06-stop-calm-hold.png");
    overlay.snapshot_png(&p5a)?;
    outputs.push(p5a);

    // 5b. Slow transcribing replaces the trace with progress dots.
    for _ in 0..16 {
        let _ = overlay.tick_with_dt(0.030, Duration::from_millis(14600), 0.0);
    }
    let p5b = output_dir.join("07-transcribing-slow.png");
    overlay.snapshot_png(&p5b)?;
    outputs.push(p5b);
    overlay.apply(&OverlaySnapshot::from_state(Activity::Idle, true, ""));
    overlay.notice("Copied. Press ⌘V to paste.");
    let feedback = output_dir.join("08-recovery.png");
    overlay.snapshot_png(&feedback)?;
    outputs.push(feedback);

    // Exercise the native contract, including hit targets and accessibility
    // values, on the actual NSViews without ever presenting the NSPanel.
    // Reuse the NSPanel just as the daemon does when preferences change.
    let mut sample = OverlayController::new_offscreen(mtm);
    sample.cached_reduce_motion = overlay.cached_reduce_motion;
    let at_tail = |sample: &OverlayController| {
        let visible = sample.draft_scroll.documentVisibleRect();
        if sample.draft_text.isFlipped() {
            visible.origin.y + visible.size.height >= sample.draft_text.frame().size.height - 2.
        } else {
            visible.origin.y <= 2.
        }
    };
    for &color in Palette::ALL {
        for edge in Edge::ALL {
            let appearance = color.preset(edge);
            let update = |sample: &mut OverlayController, activity, show, words: &str| {
                sample.apply_with_appearance(
                    &OverlaySnapshot::from_state(activity, show, words),
                    appearance,
                );
            };
            // Interrupt the previous appearance's fade and queue Stop before first input.
            update(&mut sample, Activity::Starting, true, "");
            anyhow::ensure!(
                sample.appearance == appearance
                    && !sample.panel.canBecomeKeyWindow()
                    && !sample.panel.ignoresMouseEvents()
                    && sample.draft_text.stringValue().is_empty()
                    && sample.draft_scroll.isHidden()
                    && sample.countdown_label.isHidden()
                    && !sample.motion.red_mic_visible()
                    && sample.stop_button.isEnabled()
                    && sample.motion.phase.controls().cancel,
                "{appearance:?} did not open cleanly"
            );
            update(&mut sample, Activity::Transcribing, true, "late draft");
            feed_wave(&mut sample, Duration::ZERO, 0, 6);
            anyhow::ensure!(
                sample.notice_label.isHidden()
                    && sample.motion.slow_transcribing_active()
                    && sample.draft_text.stringValue().is_empty()
                    && !sample.stop_button.isEnabled()
                    && sample.motion.phase.controls().cancel,
                "{appearance:?} could not finish an early Stop"
            );
            update(&mut sample, Activity::Canceling, true, "");
            feed_wave(&mut sample, Duration::ZERO, 0, 8);
            anyhow::ensure!(
                !sample.motion.is_panel_visible(),
                "Hidden preview still ticking"
            );

            update(&mut sample, Activity::Starting, true, "");
            feed_wave(&mut sample, Duration::ZERO, 0, 10);
            let targets = |sample: &OverlayController| {
                let pos = sample.panel.frame().origin;
                [sample.stop_button.frame(), sample.timer_label.frame()].map(|frame| {
                    let p = frame.origin;
                    NSPoint::new(pos.x + p.x, pos.y + p.y)
                })
            };
            let start = targets(&sample);
            let long = "When the draft wraps, the controls must stay put. ".repeat(18);
            update(&mut sample, Activity::Recording, true, "A short draft");
            feed_wave(&mut sample, Duration::from_secs(2), 0, 10);
            anyhow::ensure!(
                sample.countdown_label.isHidden()
                    && sample.notice_label.isHidden()
                    && !sample.timer_label.isHidden()
                    && !sample.stop_button.isHidden()
                    && sample.motion.red_mic_visible(),
                "{appearance:?} lost the recording state"
            );
            let path = output_dir.join(format!("{}-{edge:?}.png", color.label()));
            sample.snapshot_png(&path)?;
            outputs.push(path);
            update(&mut sample, Activity::Recording, true, &long);
            feed_wave(&mut sample, Duration::from_secs(18), 4, 28);
            for (before, after) in start.into_iter().zip(targets(&sample)) {
                anyhow::ensure!(
                    (before.x - after.x).abs() < 1. && (before.y - after.y).abs() < 1.,
                    "{appearance:?} moved a control: {before:?} -> {after:?}"
                );
            }
            feed_wave(&mut sample, before_limit(5), 4, 1);
            anyhow::ensure!(
                at_tail(&sample)
                    && !sample.draft_scroll.hasVerticalScroller()
                    && !sample.draft_scroll.isHidden()
                    && !sample.timer_label.isHidden()
                    && !sample.countdown_label.isHidden()
                    && sample.countdown_label.stringValue().to_string() == "−0:05",
                "{appearance:?} missing newest words or countdown"
            );
            {
                let meter = sample
                    .canvas
                    .ivars()
                    .borrow()
                    .meter_bounds(sample.current_width);
                let timer_end = sample.countdown_label.frame().max().x;
                anyhow::ensure!(
                    timer_end <= meter.min().x
                        && (sample.timer_label.frame().origin.y
                            - sample.countdown_label.frame().origin.y)
                            .abs()
                            < 1.
                        && meter.max().x <= sample.stop_button.frame().min().x
                        && sample.draft_scroll.documentVisibleRect().size.height + 1.
                            >= sample.draft_text.frame().size.height
                        && match edge {
                            Edge::Bottom => sample.draft_scroll.frame().min().y >= FOOTER_HEIGHT,
                            Edge::Top =>
                                sample.draft_scroll.frame().max().y
                                    <= sample.current_height - FOOTER_HEIGHT + 0.5,
                        },
                    "{appearance:?} obscured the recording row or a line of the draft"
                );
            }
            anyhow::ensure!(
                (sample.draft_scroll.contentSize().width - sample.draft_text.frame().size.width)
                    .abs()
                    < 1.,
                "Text column retained the previous shape's width"
            );
            let path = output_dir.join(format!("{}-{:?}-long.png", color.label(), edge));
            sample.snapshot_png(&path)?;
            outputs.push(path);

            let revised = format!("Correction. {long}New words after the original draft. {long}");
            // A small desktop forces expansion and finally smaller type.
            sample.available = NSSize::new(640., 375.);
            update(&mut sample, Activity::Recording, true, &revised);
            feed_wave(&mut sample, before_limit(5), 4, 28);
            anyhow::ensure!(
                sample.draft_text.stringValue().to_string() == revised.trim() && at_tail(&sample),
                "{appearance:?} lost a correction or stopped following the newest words"
            );
            anyhow::ensure!(
                sample.current_width <= sample.available.width
                    && sample.current_height <= sample.available.height + 0.5
                    && !sample.draft_scroll.hasVerticalScroller()
                    && sample.draft_scroll.documentVisibleRect().size.height + 1.
                        >= sample.draft_text.frame().size.height,
                "{appearance:?} failed to fit an entire draft within a small desktop"
            );
            let extended = format!("{revised}A final sentence while reading earlier words.");
            update(&mut sample, Activity::Recording, true, &extended);
            update(&mut sample, Activity::Recording, false, &extended);
            anyhow::ensure!(
                sample.draft_text.stringValue().is_empty() && sample.draft_scroll.isHidden(),
                "Draft leaked after hiding"
            );
            update(&mut sample, Activity::Recording, true, &extended);
            feed_wave(&mut sample, before_limit(4), 0, 28);
            anyhow::ensure!(
                !sample.draft_scroll.isHidden() && at_tail(&sample),
                "{appearance:?} retained a stale scroll position after Meter only"
            );
            update(&mut sample, Activity::Transcribing, true, "late draft");
            anyhow::ensure!(
                sample.draft_text.stringValue().is_empty()
                    && sample.draft_scroll.isHidden()
                    && !sample.stop_button.isEnabled()
                    && sample.motion.phase.controls().cancel,
                "Stop must remove words and preserve Cancel"
            );
            update(&mut sample, Activity::Canceling, true, "late draft");
            anyhow::ensure!(
                sample.panel.ignoresMouseEvents() && !sample.stop_button.isEnabled(),
                "Exit intercepted an action"
            );
            // Leave the dissolve in progress for the next edge or shape.
            feed_wave(&mut sample, Duration::ZERO, 0, 1);
        }
    }

    verify_restyling(&mut sample)?;
    Ok(outputs)
}

/// All edits here happen without a new phase, clock tick or draft event.
/// Check the native controls and rendered state, not just saved preferences.
fn verify_restyling(panel: &mut OverlayController) -> Result<()> {
    use crate::preview::Edit;
    use anyhow::ensure;
    let text = "Keep these words while I compare the effects.";
    let draft = OverlaySnapshot::from_state(Activity::Recording, true, text);
    let mut look = Palette::Aurora.preset(Edge::Bottom);
    panel.apply_with_appearance(&draft, look);
    for tick in 0..30 {
        // Syllables with gaps. One unbroken level would be taken for a fan.
        let rms = if tick % 10 < 6 { 0.08 } else { 0.004 };
        panel.tick_with_dt(0.025, before_limit(5), rms);
    }
    let anchor = panel.anchor;
    let level = panel.canvas.ivars().borrow().meter.at(0.2);
    ensure!(level > 0.1);
    let edits = Palette::ALL
        .iter()
        .copied()
        .map(Edit::Preset)
        .chain(Shape::ALL.iter().copied().map(Edit::Shape))
        .chain(Palette::ALL.iter().copied().map(Edit::Color))
        .chain(Waveform::ALL.iter().copied().map(Edit::Waveform))
        .chain([Edit::Edge(Edge::Top), Edit::Edge(Edge::Bottom)])
        .chain(Sensitivity::ALL.map(Edit::Sensitivity));
    for edit in edits {
        let next = edit.apply(look);
        ensure!(panel.apply_with_appearance(&draft, next) == (next != look));
        look = next;
        let state = panel.canvas.ivars().borrow();
        ensure!(
            state.appearance == look
                && state.meter.sensitivity == look.sensitivity
                && panel.appearance == look
                && state.meter.at(0.2) == level
                && state.show_countdown
                && panel.motion.panel_alpha() == 1.
                && panel.motion.red_mic_visible()
                && !panel.panel.canBecomeKeyWindow()
                && !panel.panel.ignoresMouseEvents()
                && panel.stop_button.isEnabled()
                && !panel.draft_scroll.isHidden()
                && panel.timer_label.stringValue().to_string() == format_elapsed(before_limit(5))
                && panel.countdown_label.stringValue().to_string() == "−0:05"
                && panel.draft_text.stringValue().to_string() == text
                && panel.stop_button.frame().origin.y
                    == look.edge.y(panel.current_height, 0., FOOTER_HEIGHT) + 6.,
            "{edit:?} changed recording state or failed to render immediately"
        );
    }
    ensure!(
        panel.anchor == anchor,
        "Changing edges moved to a different display"
    );
    let private = OverlaySnapshot::from_state(Activity::Recording, false, text);
    panel.apply_with_appearance(&private, look);
    for phase in [
        Activity::Recording,
        Activity::Transcribing,
        Activity::Canceling,
    ] {
        let snapshot = OverlaySnapshot::from_state(phase, false, text);
        let before_exit = panel.appearance;
        for &color in Palette::ALL {
            let next = color.preset(Edge::Top);
            panel.apply_with_appearance(&snapshot, next);
            ensure!(panel.draft_text.stringValue().is_empty() && panel.draft_scroll.isHidden());
            ensure!(panel.stop_button.isEnabled() == snapshot.phase.controls().stop);
            if snapshot.phase == OverlayPhase::Hidden {
                ensure!(panel.panel.ignoresMouseEvents() && panel.motion.exiting);
                ensure!(panel.appearance == before_exit);
            } else {
                ensure!(panel.appearance == next);
            }
        }
    }
    for _ in 0..8 {
        panel.tick_with_dt(0.025, Duration::ZERO, 0.);
    }
    ensure!(!panel.motion.is_panel_visible());
    Ok(())
}

fn measure_wrapping_height(field: &NSTextField, width: f64) -> f64 {
    field
        .cell()
        .map(|cell| {
            cell.cellSizeForBounds(NSRect::new(
                NSPoint::new(0.0, 0.0),
                NSSize::new(width, 1_000_000.0),
            ))
            .height
        })
        .unwrap_or_default()
}

fn screen_anchor(mtm: MainThreadMarker, edge: Edge) -> (NSPoint, NSSize) {
    let cursor = NSEvent::mouseLocation();
    let screens: Vec<(NSRect, NSRect)> = NSScreen::screens(mtm)
        .iter()
        .map(|s| (s.frame(), s.visibleFrame()))
        .collect();
    let main_visible = NSScreen::mainScreen(mtm).map(|s| s.visibleFrame());
    if let Some(vf) = select_display_visible_frame(cursor, &screens, main_visible) {
        let mut point = anchor_for_visible_frame(vf);
        point.y = vf.origin.y + edge.y(vf.size.height, 36., FOOTER_HEIGHT);
        (
            point,
            NSSize::new(
                (vf.size.width - 48.).max(240.),
                (vf.size.height - 72.).max(120.),
            ),
        )
    } else {
        (NSPoint::new(200.0, 80.0), NSSize::new(960., 680.))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_outage_allocates_few_replacement_windows() {
        // Two minutes of checks, the longest recording, at either cadence.
        let mut replace_at = FIRST_REPLACEMENT;
        let mut replaced = Vec::new();
        for misses in 1..=2400 {
            if misses >= replace_at {
                replaced.push(misses);
                replace_at = next_replacement(misses);
            }
        }
        assert_eq!(replaced, [2, 20, 80, 320, 1280]);
        assert_eq!(PRESENCE_INTERVAL * 20, Duration::from_secs(1));
    }

    #[test]
    fn telemetry_skips_repeated_reorders() {
        let report = |repair, misses| PresenceReport {
            repair,
            misses,
            appkit_visible: true,
            appkit_on_active_space: true,
        };
        assert!(report(PanelRepair::Reorder, 1).notable());
        assert!(report(PanelRepair::Replace, 2).notable());
        assert!(!report(PanelRepair::Reorder, 3).notable());
        assert!(report(PanelRepair::Replace, 20).notable());
        assert!(report(PanelRepair::Restored, 7).notable());
    }

    #[test]
    fn a_window_that_was_never_ordered_in_is_not_on_screen() {
        assert!(!window_on_screen(-1));
        assert!(!window_on_screen(0));
    }

    fn base_menu() -> MenuSnapshot {
        MenuSnapshot {
            app_name: "Nemo".into(),
            activity: Activity::Idle,
            engine_loaded: false,
            can_copy_last: false,
            paste_enabled: true,
            drafts_enabled: true,
            active_mic_name: Some("MacBook Pro Microphone".into()),
            mic_count: 1,
            can_relaunch: true,
            needs_relaunch_for_paste: false,
            status_note: None,
        }
    }

    #[test]
    fn menu_diff_is_empty_when_snapshot_is_unchanged() {
        let s = base_menu();
        let diff = MenuDiff::compute(Some(&s), &s);
        assert!(!diff.any());
    }

    #[test]
    fn menu_diff_only_marks_changed_fields() {
        let old = base_menu();
        let mut next = old.clone();
        next.can_copy_last = true;
        let diff = MenuDiff::compute(Some(&old), &next);
        assert!(diff.copy_last);
        assert!(!diff.icon);
        assert!(!diff.status_line);
        assert!(!diff.toggle);
        assert!(!diff.mic_line);
        assert!(!diff.relaunch);

        let mut relaunch_needed = old.clone();
        relaunch_needed.needs_relaunch_for_paste = true;
        let diff = MenuDiff::compute(Some(&old), &relaunch_needed);
        assert!(diff.status_line);
        assert!(diff.relaunch);
        assert!(relaunch_needed.status_line().contains("Relaunch"));
        assert!(
            relaunch_needed
                .relaunch_label()
                .contains("Enable Auto-Paste")
        );
        assert!(relaunch_needed.relaunch_enabled());

        relaunch_needed.activity = Activity::Recording;
        assert!(!relaunch_needed.relaunch_enabled());
    }

    #[test]
    fn overlay_diff_repaints_only_on_state_or_draft_change() {
        let hidden = OverlaySnapshot::from_state(Activity::Idle, true, "");
        assert!(!OverlayDiff::compute(None, &hidden).needs_repaint());

        let starting = OverlaySnapshot::from_state(Activity::Starting, true, "");
        assert_eq!(starting.phase, OverlayPhase::Starting);
        assert_eq!(starting.status_label, "Opening mic…");
        assert_eq!(starting.draft_text, "");
        let d0 = OverlayDiff::compute(Some(&hidden), &starting);
        assert!(d0.visibility_changed);
        assert!(d0.needs_repaint());

        let rec1 = OverlaySnapshot::from_state(Activity::Recording, true, "");
        let d1 = OverlayDiff::compute(Some(&hidden), &rec1);
        assert!(d1.visibility_changed);
        assert!(d1.needs_repaint());

        // Starting -> Recording keeps visibility true while updating content.
        let d_start_to_rec = OverlayDiff::compute(Some(&starting), &rec1);
        assert!(!d_start_to_rec.visibility_changed);
        assert!(d_start_to_rec.content_changed);
        assert!(d_start_to_rec.needs_repaint());

        // Identical recording state -> ZERO repaint.
        assert!(!OverlayDiff::compute(Some(&rec1), &rec1).needs_repaint());

        // New draft text -> repaints content without visibility toggle.
        let rec2 = OverlaySnapshot::from_state(Activity::Recording, true, "Move the review");
        let d2 = OverlayDiff::compute(Some(&rec1), &rec2);
        assert!(!d2.visibility_changed);
        assert!(d2.content_changed);
        assert!(d2.needs_repaint());

        // Hidden drafts -> draft text never causes repaint.
        let rec_no_draft = OverlaySnapshot::from_state(Activity::Recording, false, "Hidden draft");
        assert_eq!(rec_no_draft.draft_text, "");

        // Transcribing always clears draft per dictation-spec.md.
        let trans = OverlaySnapshot::from_state(Activity::Transcribing, true, "Move the review");
        assert_eq!(trans.draft_text, "");
        assert_eq!(trans.phase, OverlayPhase::Transcribing);
    }

    #[test]
    fn geometry_keeps_text_on_screen_and_actions_pinned() {
        for &shape in Shape::ALL {
            let g = shape.geometry();
            let (left, width) = shape.draft_column(g.width);
            assert!(left >= g.inset && left + width <= g.width - g.inset && width >= 220.);
            for height in [0., 1., 21., 42., 143., 309., 10000.] {
                let layout = layout_for_shape(shape, height);
                assert!(layout.text_height >= height.ceil());
                let (near, far) = shape.text_padding();
                assert!(layout.total_height >= FOOTER_HEIGHT + near + far + layout.text_height);
                assert!(layout.total_height >= FOOTER_HEIGHT);
                for edge in Edge::ALL {
                    let origin = edge.y(900., 36., layout.total_height);
                    let offset = edge.y(layout.total_height, 0., FOOTER_HEIGHT);
                    assert_eq!(origin + offset, edge.y(900., 36., FOOTER_HEIGHT));
                }
            }
        }
    }

    #[test]
    fn no_shape_caps_the_number_of_lines() {
        assert_eq!(OverlayLayout::default().total_height, FOOTER_HEIGHT);
        for &shape in Shape::ALL {
            let mut previous = FOOTER_HEIGHT;
            for h in [19., 62., 340., 820.] {
                let layout = layout_for_shape(shape, h);
                assert!(layout.total_height > previous);
                assert!(layout.text_height >= h);
                previous = layout.total_height;
            }
        }
    }

    #[test]
    fn controls_stay_centered_even_when_the_draft_is_wider() {
        let anchor = NSPoint::new(300., 36.);
        for &shape in Shape::ALL {
            let dock = shape.dock_width();
            let start = overlay_panel_origin(anchor, dock);
            let words = overlay_panel_origin(anchor, 980.);
            assert_eq!(start.x, words.x + (980. - dock) * 0.5);
            assert_eq!(start.y, words.y);
        }
    }

    #[test]
    fn frame_update_never_skips_reposition_when_anchor_or_visibility_changes() {
        let primary = NSPoint::new(500.0, 36.0);
        let secondary = NSPoint::new(2200.0, 36.0);

        // Initial show (no applied origin yet) must always apply frame.
        assert!(needs_panel_frame_update(
            None,
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            primary,
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            false
        ));

        // Same width & height, but cursor moved to another monitor -> MUST reposition!
        assert!(needs_panel_frame_update(
            Some(primary),
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            secondary,
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            false
        ));

        // Same origin & same size, but Hidden -> Visible transition -> MUST force reposition.
        assert!(needs_panel_frame_update(
            Some(primary),
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            primary,
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            true
        ));

        // Identical applied origin & size during steady visible state -> skip redundant setFrame.
        assert!(!needs_panel_frame_update(
            Some(primary),
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            primary,
            OVERLAY_WIDTH,
            FOOTER_HEIGHT,
            false
        ));
    }

    #[test]
    fn active_panel_is_readable_even_without_a_first_display_frame() {
        for reduce_motion in [false, true] {
            let mut motion = OverlayMotion::new(reduce_motion);
            for switched_display in [false, false, true] {
                motion.begin_visible(OverlayPhase::Starting, switched_display, reduce_motion);
                assert_eq!(motion.panel_alpha(), 1.);
                assert!(!motion.red_mic_visible());
                motion.transition_visible_phase(
                    OverlayPhase::Starting,
                    OverlayPhase::Recording,
                    reduce_motion,
                );
                assert!(motion.red_mic_visible());
                assert_eq!(motion.panel_alpha(), 1.);
                assert!(motion.begin_exit(reduce_motion));
                motion.advance(EXIT_DURATION_SECS * 0.8);
                assert!(motion.panel_alpha() < 0.01);
            }
        }
    }

    #[test]
    fn overlay_motion_clean_dissolve_fast_dictation_lifecycle() {
        let mut m = OverlayMotion::new(false);
        assert!(!m.is_panel_visible());
        assert!(!m.red_mic_visible());

        // Start: visible immediately, glides up from -6 pt over 110 ms, red dot OFF.
        m.begin_visible(OverlayPhase::Starting, false, false);
        assert!(m.is_panel_visible());
        assert_eq!(m.footer_mode(), FooterVisualMode::Opening);
        assert!(!m.red_mic_visible());
        assert_eq!(m.panel_alpha(), 1.0);
        assert_eq!(m.panel_y_offset(), ENTER_SLIDE_OFFSET);

        // Advance 120 ms (typical mic open time): entrance complete, still opening.
        for _ in 0..6 {
            assert!(!m.advance(0.020));
        }
        assert_eq!(m.footer_mode(), FooterVisualMode::Opening);
        assert!(!m.red_mic_visible());
        assert!((m.panel_alpha() - 1.0).abs() < 1e-6);
        assert!(m.panel_y_offset().abs() < 1e-6);

        // Mic opens -> Recording: red dot turns ON immediately with zero geometry jump.
        m.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, false);
        assert_eq!(m.footer_mode(), FooterVisualMode::RecordingLive);
        assert!(m.red_mic_visible());

        // Draft arrives -> height eases smoothly upward instead of snapping in 1 frame.
        m.set_recording_draft(true, 115.0);
        assert_eq!(m.current_height, FOOTER_HEIGHT);
        assert_eq!(m.target_height, 115.0);
        assert!(!m.advance(0.020));
        assert!(m.current_height > FOOTER_HEIGHT + 10.0);
        assert!(m.current_height < 115.0);
        for _ in 0..20 {
            assert!(!m.advance(0.020));
        }
        assert_eq!(m.current_height, 115.0);
        assert!((m.draft_reveal_alpha - 1.0).abs() < 1e-6);

        // Stop -> fast 25 ms Transcribing: red dot OFF immediately, draft clears (no Transcribing flash).
        m.transition_visible_phase(OverlayPhase::Recording, OverlayPhase::Transcribing, false);
        assert!(!m.red_mic_visible());
        assert!(!m.has_draft_well);
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        assert_eq!(m.target_height, FOOTER_HEIGHT);
        assert!(!m.advance(0.025));
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        assert_eq!(m.current_height, FOOTER_HEIGHT);

        // Paste dispatched at +25 ms -> Hidden triggers 120 ms Clean Dissolve (alpha 1->0, -4 pt settle).
        assert!(m.begin_exit(false));
        assert!(m.exiting);
        assert!(m.is_panel_visible());
        assert!(!m.red_mic_visible());

        // Halfway through dissolve (60 ms): fading & gently settling downward.
        assert!(!m.advance(0.060));
        assert!(m.panel_alpha() > 0.05 && m.panel_alpha() < 0.35);
        assert!(m.panel_y_offset() < -2.0 && m.panel_y_offset() > EXIT_SLIDE_OFFSET);

        // Remaining 60 ms completes exit and returns to 0% idle CPU.
        assert!(m.advance(0.060));
        assert!(!m.exiting);
        assert!(!m.is_panel_visible());
        assert_eq!(m.current_height, FOOTER_HEIGHT);
    }

    #[test]
    fn overlay_motion_slow_mic_and_slow_transcribing_show_in_place_labels() {
        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Starting, false, false);
        for _ in 0..10 {
            assert!(!m.advance(0.030));
        }
        assert_eq!(m.footer_mode(), FooterVisualMode::Opening);
        assert!(!m.red_mic_visible());

        // Move to Recording with draft, settle height, then Stop and wait >= 120 ms.
        m.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, false);
        m.set_recording_draft(true, 115.0);
        for _ in 0..20 {
            assert!(!m.advance(0.025));
        }
        assert_eq!(m.current_height, 115.0);

        m.transition_visible_phase(OverlayPhase::Recording, OverlayPhase::Transcribing, false);
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        for _ in 0..5 {
            assert!(!m.advance(0.030));
        }
        // Past 120 ms: show progress with the draft already retired.
        assert_eq!(m.footer_mode(), FooterVisualMode::SlowTranscribing);
        assert_eq!(m.target_height, FOOTER_HEIGHT);
        for _ in 0..20 {
            assert!(!m.advance(0.025));
        }
        assert_eq!(m.current_height, FOOTER_HEIGHT);
        assert!(!m.has_draft_well);
    }

    #[test]
    fn overlay_motion_mid_fade_interrupt_and_reduce_motion() {
        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Starting, false, false);
        for _ in 0..6 {
            m.advance(0.020);
        }
        m.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, false);
        m.set_recording_draft(true, 115.0);
        for _ in 0..20 {
            m.advance(0.020);
        }
        assert!(m.begin_exit(false));
        assert!(!m.advance(0.050));
        let mid_alpha = m.panel_alpha();
        assert!(mid_alpha > 0.05 && mid_alpha < 0.9);

        // User presses Right Option mid-dissolve on same display: cancels fade on frame 0!
        m.begin_visible(OverlayPhase::Starting, false, false);
        assert!(!m.exiting);
        assert_eq!(m.phase, OverlayPhase::Starting);
        assert_eq!(m.current_height, FOOTER_HEIGHT);
        assert!(!m.has_draft_well);
        assert_eq!(m.panel_alpha(), 1.0);

        // Reduce Motion: zero vertical glide, snapped height, clean opacity fade only.
        let mut rm = OverlayMotion::new(true);
        rm.begin_visible(OverlayPhase::Starting, false, true);
        assert_eq!(rm.panel_y_offset(), 0.0);
        assert_eq!(rm.panel_alpha(), 1.0);
        rm.advance(0.055);
        assert_eq!(rm.panel_y_offset(), 0.0);
        assert!(rm.panel_alpha() > 0.5);
        rm.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, true);
        rm.set_recording_draft(true, 115.0);
        assert_eq!(rm.current_height, 115.0);
        assert!(rm.begin_exit(true));
        rm.advance(0.060);
        assert_eq!(rm.panel_y_offset(), 0.0);
        assert!(rm.panel_alpha() < 0.5);
    }

    #[test]
    fn display_selection_tracks_cursor_across_monitors() {
        let primary_full = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(1512.0, 982.0));
        let primary_vis = NSRect::new(NSPoint::new(0.0, 62.0), NSSize::new(1512.0, 882.0));
        let right_full = NSRect::new(NSPoint::new(1512.0, 0.0), NSSize::new(2560.0, 1440.0));
        let right_vis = NSRect::new(NSPoint::new(1512.0, 0.0), NSSize::new(2560.0, 1415.0));
        let left_full = NSRect::new(NSPoint::new(-1920.0, 0.0), NSSize::new(1920.0, 1080.0));
        let left_vis = NSRect::new(NSPoint::new(-1920.0, 0.0), NSSize::new(1920.0, 1055.0));
        let screens = [
            (primary_full, primary_vis),
            (right_full, right_vis),
            (left_full, left_vis),
        ];

        // Cursor on right external monitor -> picks right_vis, NOT mainScreen primary_vis.
        let picked =
            select_display_visible_frame(NSPoint::new(2400.0, 700.0), &screens, Some(primary_vis));
        assert_eq!(picked, Some(right_vis));
        let anchor = anchor_for_visible_frame(picked.unwrap());
        assert_eq!(anchor.x, 1512.0 + (2560.0 - OVERLAY_WIDTH) * 0.5);
        assert_eq!(anchor.y, 36.0);

        // Cursor on negative-X left monitor -> picks left_vis.
        let picked_left =
            select_display_visible_frame(NSPoint::new(-400.0, 500.0), &screens, Some(primary_vis));
        assert_eq!(picked_left, Some(left_vis));

        // Cursor parked on inclusive far-right pixel edge -> still resolves right_vis.
        let picked_edge = select_display_visible_frame(
            NSPoint::new(1512.0 + 2560.0, 100.0),
            &screens,
            Some(primary_vis),
        );
        assert_eq!(picked_edge, Some(right_vis));

        // Out-of-bounds cursor -> falls back to main_visible.
        let fallback =
            select_display_visible_frame(NSPoint::new(9999.0, 9999.0), &screens, Some(primary_vis));
        assert_eq!(fallback, Some(primary_vis));
    }

    #[test]
    fn elapsed_formatting_and_rms_normalization_are_well_behaved() {
        let millisecond = Duration::from_millis(1);
        assert_eq!(countdown(before_limit(10) - millisecond), None);
        assert_eq!(countdown(before_limit(10)), Some(10));
        assert_eq!(countdown(before_limit(0) - millisecond), Some(1));
        assert_eq!(format_elapsed(Duration::from_millis(0)), "00:00");
        assert_eq!(format_elapsed(Duration::from_millis(7840)), "00:07");
        assert_eq!(format_elapsed(Duration::from_secs(64)), "01:04");

        assert_eq!(normalize_rms_level(0.0), 0.0);
        assert_eq!(normalize_rms_level(0.001), 0.0);
        assert!(normalize_rms_level(0.03) > 0.35);
        assert_eq!(normalize_rms_level(1.0), 1.0);
        assert_eq!(normalize_rms_level(f32::NAN), 0.0);
    }

    #[test]
    fn tray_keeps_the_microphone_color_exclusive_to_recording() {
        let mut menu = base_menu();
        menu.status_note = Some("Detailed diagnostic".into());
        let idle = menu.clone();
        menu.engine_loaded = true;
        assert_eq!(menu.status_line(), "Detailed diagnostic");
        assert_eq!(menu.tray_label(), "Nemo — Ready (Warm)");
        assert!(MenuDiff::compute(Some(&idle), &menu).icon);
        for activity in [
            Activity::Idle,
            Activity::Starting,
            Activity::Recording,
            Activity::Transcribing,
            Activity::Canceling,
        ] {
            menu.activity = activity;
            for warm in [true, false] {
                menu.engine_loaded = warm;
                assert_eq!(
                    menu.icon_rgb() == [235, 68, 60],
                    activity == Activity::Recording
                );
            }
        }
    }

    #[test]
    fn panel_frame_classifier_uses_origin_only_for_glides_and_resize_for_height_changes() {
        let base = NSPoint::new(500.0, 36.0);
        let glided = NSPoint::new(500.0, 32.0);
        assert_eq!(
            classify_panel_frame_update(
                Some(base),
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                base,
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                false,
            ),
            PanelFrameAction::NoOp
        );
        // Entrance / Clean Dissolve Y-only glide uses MoveOriginOnly (no setFrame_display).
        assert_eq!(
            classify_panel_frame_update(
                Some(base),
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                glided,
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                false,
            ),
            PanelFrameAction::MoveOriginOnly
        );
        // Height ease requires ResizeAndMove.
        assert_eq!(
            classify_panel_frame_update(
                Some(base),
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                base,
                OVERLAY_WIDTH,
                115.0,
                false,
            ),
            PanelFrameAction::ResizeAndMove
        );
        // Forced Hidden -> Visible reposition requires ResizeAndMove.
        assert_eq!(
            classify_panel_frame_update(
                Some(base),
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                base,
                OVERLAY_WIDTH,
                FOOTER_HEIGHT,
                true,
            ),
            PanelFrameAction::ResizeAndMove
        );
    }

    #[test]
    fn hidden_draft_updates_do_not_repaint_the_listening_indicator() {
        let listening = OverlaySnapshot::from_state(Activity::Recording, false, "");
        let hidden = OverlaySnapshot::from_state(Activity::Recording, false, "Draft");
        assert_eq!(listening.display_text(), "Listening");
        assert_eq!(hidden.draft_text, "");
        assert!(!OverlayDiff::compute(Some(&listening), &hidden).needs_repaint());
    }

    #[test]
    fn draft_reveal_completes_in_60ms_and_snaps_under_reduce_motion() {
        assert!((DRAFT_REVEAL_SECS - 0.060).abs() < 1e-9);

        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Recording, false, false);
        for _ in 0..8 {
            m.advance(0.020);
        }
        m.set_recording_draft(true, 115.0);
        assert_eq!(m.draft_reveal_alpha, 0.0);

        // Halfway (30 ms): smoothly fading in at 0.5.
        m.advance(0.030);
        assert!((m.draft_reveal_alpha - 0.5).abs() < 1e-6);

        // Full 60 ms: crisply revealed at 1.0.
        m.advance(0.030);
        assert!((m.draft_reveal_alpha - 1.0).abs() < 1e-6);

        // Reduce Motion snaps immediately to 1.0 on frame 0.
        let mut rm = OverlayMotion::new(true);
        rm.begin_visible(OverlayPhase::Recording, false, true);
        rm.set_recording_draft(true, 115.0);
        assert_eq!(rm.draft_reveal_alpha, 1.0);
    }
}
