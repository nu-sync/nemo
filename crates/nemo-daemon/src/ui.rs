//! Minimal diffed menu bar status item (`Nemo`) and non-activating recording/draft overlay.
//!
//! Zero un-diffed per-event rebuilds and zero idle timers:
//! - `MenuSnapshot` / `MenuDiff` mutates individual menu items ONLY when their value changes.
//! - `OverlaySnapshot` / `OverlayDiff` updates layout and draft content ONLY when phase or
//!   visible draft text actually changes.
//! - One continuous `464 pt` bottom-anchored dock across `Starting`, `Recording`, `Transcribing`,
//!   and the non-blocking `120 ms` Clean Dissolve exit (zero `210 ↔ 464 pt` width snaps).
//! - `OverlayController::tick` runs at 60 fps (`16 ms`) only while transitions (entrance glide,
//!   upward height easing, Stop decay, or exit dissolve) are in flight, drops to 30 fps (`33 ms`)
//!   during steady active capture, and returns `tick_interval() == None` once ordered out so the
//!   event loop sleeps indefinitely in `ControlFlow::Wait` (zero idle wakeups).
//! - The overlay is bottom-anchored (`anchor_y` fixed) and grows smoothly upwards as multi-line
//!   drafts wrap, capping height and auto-scrolling to the newest words when a long utterance
//!   exceeds the maximum sheet height.
//! - The overlay is `NonactivatingPanel` (`canBecomeKeyWindow() == false`) so keyboard focus
//!   stays in the user's editor throughout recording and delivery, and becomes click-through
//!   (`setIgnoresMouseEvents(true)`) on frame 0 of exit dissolve.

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
    NSFontWeightSemibold, NSForegroundColorAttributeName, NSGraphicsContext, NSLineBreakMode,
    NSLineCapStyle, NSMutableParagraphStyle, NSPanel, NSParagraphStyleAttributeName,
    NSPopUpMenuWindowLevel, NSScreen, NSScrollView, NSTextAlignment, NSTextField, NSView,
    NSWindowCollectionBehavior, NSWindowStyleMask, NSWorkspace,
};
use objc2_foundation::{
    NSDictionary, NSMutableAttributedString, NSObjectProtocol, NSPoint, NSRange, NSRect, NSSize,
    NSString,
};
use std::{
    cell::RefCell,
    collections::VecDeque,
    path::{Path, PathBuf},
    rc::Rc,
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
        if let Some(note) = &self.status_note {
            return note.clone();
        }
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
            Activity::Recording => "Stop Dictation (Right Option)",
            _ => "Start Dictation (Right Option)",
        }
    }

    pub fn toggle_enabled(&self) -> bool {
        matches!(self.activity, Activity::Idle | Activity::Recording)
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

/// Bounded cache for the 5 fixed menu-bar status dot colors so state transitions
/// reuse pre-built `Icon`s instead of allocating and rasterizing 22×22 RGBA buffers.
struct TrayIconCache {
    entries: Vec<([u8; 3], Icon)>,
    builds: usize,
}

impl TrayIconCache {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(5),
            builds: 0,
        }
    }

    fn get_or_build(&mut self, color: [u8; 3]) -> Icon {
        if let Some((_, icon)) = self.entries.iter().find(|(c, _)| *c == color) {
            return icon.clone();
        }
        let icon = build_dot_icon(color);
        self.builds += 1;
        self.entries.push((color, icon.clone()));
        icon
    }
}

pub struct TrayController {
    tray: TrayIcon,
    icon_cache: TrayIconCache,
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

        let mut icon_cache = TrayIconCache::new();
        let tray = TrayIconBuilder::new()
            .with_tooltip(app_name)
            .with_icon(icon_cache.get_or_build(initial.icon_rgb()))
            .with_menu(Box::new(menu))
            .build()?;

        Ok(Self {
            tray,
            icon_cache,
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
            let icon = self.icon_cache.get_or_build(next.icon_rgb());
            let _ = self.tray.set_icon(Some(icon));
        }
        if diff.status_line {
            self.status_item.set_text(next.status_line());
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

fn build_dot_icon(color: [u8; 3]) -> Icon {
    let mut rgba = vec![0u8; 22 * 22 * 4];
    for y in 0_i32..22 {
        for x in 0_i32..22 {
            if (x - 11).pow(2) + (y - 11).pow(2) < 64 {
                let idx = ((y * 22 + x) * 4) as usize;
                rgba[idx..idx + 3].copy_from_slice(&color);
                rgba[idx + 3] = 255;
            }
        }
    }
    Icon::from_rgba(rgba, 22, 22).expect("valid 22x22 icon")
}

// ---- Antigravity Obsidian Floating Recording / Transcribing / Live Draft Overlay ----

pub const OVERLAY_WIDTH: f64 = 464.0;
pub const FOOTER_HEIGHT: f64 = 46.0;
const CORNER_RADIUS_CARD: f64 = 18.0;
const CORNER_RADIUS_PILL: f64 = FOOTER_HEIGHT * 0.5;
const WELL_INSET: f64 = 6.0;
const WELL_CORNER_RADIUS: f64 = 12.0; // concentric with 18 pt outer shell
const WELL_PAD_X: f64 = 14.0;
const WELL_TOP_PAD: f64 = 10.0;
const DRAFT_HEADER_HEIGHT: f64 = 15.0;
const DRAFT_HEADER_GAP: f64 = 4.0;
const WELL_BOTTOM_PAD: f64 = 12.0;
const DRAFT_CHROME_HEIGHT: f64 =
    WELL_INSET + WELL_TOP_PAD + DRAFT_HEADER_HEIGHT + DRAFT_HEADER_GAP + WELL_BOTTOM_PAD;
const DRAFT_LINE_HEIGHT: f64 = 21.0;
const MIN_DRAFT_TEXT_HEIGHT: f64 = DRAFT_LINE_HEIGHT;
const MAX_DRAFT_TEXT_HEIGHT: f64 = DRAFT_LINE_HEIGHT * 9.0;
const TOP_FADE_HEIGHT: f64 = 24.0;
const WAVE_BARS: usize = 34;
const SLOW_MIC_WAVE_BARS: usize = 24;
const WARMUP_WAVE_BARS: usize = 21;
const WARMUP_SLOW_MIC_WAVE_BARS: usize = 13;
const WARMUP_WAVE_RIGHT: f64 = 232.0;
const STATUS_UPDATING_LABEL_WIDTH: f64 = 56.0;
const STATUS_LISTENING_LABEL_WIDTH: f64 = 126.0;

// Option A (Clean Dissolve) motion cadence & thresholds
const ENTER_DURATION_SECS: f64 = 0.110;
const EXIT_DURATION_SECS: f64 = 0.120;
const ENTER_SLIDE_OFFSET: f64 = -6.0;
const EXIT_SLIDE_OFFSET: f64 = -4.0;
const SLOW_MIC_LABEL_DELAY_SECS: f64 = 0.250;
const TRANSCRIBING_LABEL_DELAY_SECS: f64 = 0.120;
const HEIGHT_TAU_SECS: f64 = 0.046;
const DRAFT_REVEAL_SECS: f64 = 0.060;
const STOP_ALPHA_TAU_SECS: f64 = 0.036;
const UPDATING_HOLD_SECS: f64 = 1.10;
const STOP_ALPHA_STARTING: f64 = 0.42;
const STOP_ALPHA_CALM: f64 = 0.35;
const TICK_TRANSITION_MS: u64 = 16;
const TICK_STEADY_MS: u64 = 40;

/// Cubic ease-out deceleration curve used for entrance glide and Clean Dissolve exit.
pub fn ease_out_cubic(t: f64) -> f64 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Visual rendering mode of the 464 pt bottom control strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FooterVisualMode {
    Hidden,
    /// Unified 464 pt dock while CoreAudio opens (< 250 ms): non-red cobalt dot-matrix + muted timer + shimmer.
    StartingShimmer,
    /// Unified 464 pt dock if mic opening takes >= 250 ms: non-red cobalt dot-matrix + "Opening mic…" in place.
    StartingSlowLabel,
    /// Active CoreAudio capture: red live mic dot + elapsed timer + scrolling waveform + enabled coral Stop.
    RecordingLive,
    /// Post-Stop calm hold (< 120 ms) and Clean Dissolve exit: red mic dot strictly OFF + frozen timer + decaying bars.
    CalmHold,
    /// Slow finalization (>= 120 ms): non-red cobalt dot-matrix + "Transcribing…" in place + Cancel.
    SlowTranscribing,
}

/// Pure, deterministic motion & transition state machine for the floating overlay.
///
/// Kept free of AppKit calls so every timing invariant (Start glide, slow-mic delay,
/// smooth upward growth, deferred Transcribing label, 120 ms Clean Dissolve, mid-fade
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
    enter_start_alpha: f64,
    enter_start_y: f64,
    starting_elapsed: f64,
    transcribing_elapsed: f64,
    transcribing_from_starting: bool,
    pub current_height: f64,
    pub target_height: f64,
    pub has_draft_well: bool,
    pub draft_reveal_alpha: f64,
    pub updating_remaining: f64,
    pub current_stop_alpha: f64,
    pub shimmer_pos: f64,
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
            enter_start_alpha: 1.0,
            enter_start_y: 0.0,
            starting_elapsed: 0.0,
            transcribing_elapsed: 0.0,
            transcribing_from_starting: false,
            current_height: FOOTER_HEIGHT,
            target_height: FOOTER_HEIGHT,
            has_draft_well: false,
            draft_reveal_alpha: 0.0,
            updating_remaining: 0.0,
            current_stop_alpha: STOP_ALPHA_STARTING,
            shimmer_pos: 0.08,
            reduce_motion,
        }
    }

    /// True while the panel should remain ordered on screen (either active or dissolving out).
    pub fn is_panel_visible(&self) -> bool {
        self.phase != OverlayPhase::Hidden || self.exiting
    }

    /// Effective visual mode of the 464 pt footer strip.
    pub fn footer_mode(&self) -> FooterVisualMode {
        if self.exiting {
            return self.exit_footer_mode;
        }
        match self.phase {
            OverlayPhase::Hidden => FooterVisualMode::Hidden,
            OverlayPhase::Starting => {
                if self.starting_elapsed >= SLOW_MIC_LABEL_DELAY_SECS {
                    FooterVisualMode::StartingSlowLabel
                } else {
                    FooterVisualMode::StartingShimmer
                }
            }
            OverlayPhase::Recording => FooterVisualMode::RecordingLive,
            OverlayPhase::Transcribing => {
                if self.transcribing_elapsed >= TRANSCRIBING_LABEL_DELAY_SECS {
                    FooterVisualMode::SlowTranscribing
                } else if self.transcribing_from_starting {
                    if self.starting_elapsed >= SLOW_MIC_LABEL_DELAY_SECS {
                        FooterVisualMode::StartingSlowLabel
                    } else {
                        FooterVisualMode::StartingShimmer
                    }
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

    /// True when the slow-transcription threshold (>= 120 ms) has elapsed and draft well should clear.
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
            let p = ease_out_cubic(self.enter_progress);
            (self.enter_start_alpha + (1.0 - self.enter_start_alpha) * p).clamp(0.0, 1.0)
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
            FooterVisualMode::StartingShimmer | FooterVisualMode::StartingSlowLabel => {
                STOP_ALPHA_STARTING
            }
            FooterVisualMode::CalmHold => STOP_ALPHA_CALM,
            FooterVisualMode::SlowTranscribing | FooterVisualMode::Hidden => 0.0,
        }
    }

    /// Adaptive tick cadence: 60 fps (`16 ms`) during active transitions, 30 fps (`33 ms`)
    /// during steady active states, and `None` (0% CPU) once fully hidden.
    pub fn tick_interval(&self) -> Option<Duration> {
        if !self.is_panel_visible() {
            return None;
        }
        let transitioning = self.exiting
            || self.enter_progress < 1.0
            || (self.target_height - self.current_height).abs() > 0.25
            || (self.has_draft_well && self.draft_reveal_alpha < 0.99)
            || (self.target_stop_alpha() - self.current_stop_alpha).abs() > 0.02
            || (self.phase == OverlayPhase::Transcribing
                && self.transcribing_elapsed < TRANSCRIBING_LABEL_DELAY_SECS);
        if transitioning {
            Some(Duration::from_millis(TICK_TRANSITION_MS))
        } else {
            Some(Duration::from_millis(TICK_STEADY_MS))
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
        let cur_alpha = self.panel_alpha();
        let cur_y = self.panel_y_offset();

        self.reduce_motion = reduce_motion;
        self.exiting = false;
        self.exit_progress = 1.0;
        self.phase = next_phase;
        self.starting_elapsed = 0.0;
        self.transcribing_elapsed = 0.0;
        self.transcribing_from_starting = false;
        self.has_draft_well = false;
        self.current_height = FOOTER_HEIGHT;
        self.target_height = FOOTER_HEIGHT;
        self.draft_reveal_alpha = 0.0;
        self.updating_remaining = 0.0;
        self.shimmer_pos = 0.08;
        self.current_stop_alpha = if next_phase == OverlayPhase::Recording {
            1.0
        } else {
            STOP_ALPHA_STARTING
        };

        if was_exiting && !switched_display {
            // Smoothly interrupt mid-dissolve right back up to 1.0 with zero flash or cooldown.
            self.enter_start_alpha = cur_alpha;
            self.enter_start_y = if reduce_motion { 0.0 } else { cur_y };
        } else {
            self.enter_start_alpha = 0.0;
            self.enter_start_y = if reduce_motion {
                0.0
            } else {
                ENTER_SLIDE_OFFSET
            };
        }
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
                self.starting_elapsed = 0.0;
                self.transcribing_elapsed = 0.0;
                self.transcribing_from_starting = false;
                self.updating_remaining = 0.0;
                self.has_draft_well = false;
                self.target_height = FOOTER_HEIGHT;
                self.current_height = FOOTER_HEIGHT;
                self.draft_reveal_alpha = 0.0;
            }
            OverlayPhase::Recording => {
                self.transcribing_elapsed = 0.0;
                self.transcribing_from_starting = false;
                if prev_phase == OverlayPhase::Starting && reduce_motion {
                    self.current_stop_alpha = 1.0;
                }
            }
            OverlayPhase::Transcribing => {
                self.transcribing_elapsed = 0.0;
                self.transcribing_from_starting = prev_phase == OverlayPhase::Starting;
                // Immediately clear "Updating" / "Listening" so the card never lies after Stop.
                self.updating_remaining = 0.0;
                // Lock current draft card height calmly during the first 120 ms (zero collapse flash).
                self.target_height = self.current_height;
                if reduce_motion {
                    self.current_stop_alpha = STOP_ALPHA_CALM;
                }
            }
            OverlayPhase::Hidden => {}
        }
    }

    /// Update draft target height while `Recording`.
    pub fn set_recording_draft(
        &mut self,
        has_draft: bool,
        target_height: f64,
        draft_changed: bool,
    ) {
        if !has_draft {
            self.has_draft_well = false;
            self.target_height = FOOTER_HEIGHT;
            self.updating_remaining = 0.0;
            self.draft_reveal_alpha = 0.0;
            if self.reduce_motion {
                self.current_height = FOOTER_HEIGHT;
            }
            return;
        }
        let was_draft = self.has_draft_well;
        self.has_draft_well = true;
        self.target_height = target_height;
        if draft_changed {
            self.updating_remaining = UPDATING_HOLD_SECS;
        }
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
        self.updating_remaining = 0.0;
        self.target_height = self.current_height;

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
        self.enter_start_alpha = 1.0;
        self.enter_start_y = 0.0;
        self.starting_elapsed = 0.0;
        self.transcribing_elapsed = 0.0;
        self.transcribing_from_starting = false;
        self.current_height = FOOTER_HEIGHT;
        self.target_height = FOOTER_HEIGHT;
        self.has_draft_well = false;
        self.draft_reveal_alpha = 0.0;
        self.updating_remaining = 0.0;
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

        match self.phase {
            OverlayPhase::Starting => {
                self.starting_elapsed += dt;
                if !self.reduce_motion {
                    self.shimmer_pos = (self.shimmer_pos + dt * 1.15) % 1.0;
                }
            }
            OverlayPhase::Recording => {
                if self.updating_remaining > 0.0 {
                    self.updating_remaining = (self.updating_remaining - dt).max(0.0);
                }
            }
            OverlayPhase::Transcribing => {
                let was_slow = self.transcribing_elapsed >= TRANSCRIBING_LABEL_DELAY_SECS;
                self.transcribing_elapsed += dt;
                let now_slow = self.transcribing_elapsed >= TRANSCRIBING_LABEL_DELAY_SECS;
                if !was_slow && now_slow {
                    // Work genuinely remains past 120 ms: smoothly collapse draft well & show "Transcribing…".
                    self.target_height = FOOTER_HEIGHT;
                    if self.reduce_motion {
                        self.current_height = FOOTER_HEIGHT;
                        self.has_draft_well = false;
                        self.draft_reveal_alpha = 0.0;
                    }
                }
                if !now_slow && self.transcribing_from_starting && !self.reduce_motion {
                    self.shimmer_pos = (self.shimmer_pos + dt * 1.15) % 1.0;
                }
            }
            OverlayPhase::Hidden => {}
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

        // Once slow-transcribing collapse reaches FOOTER_HEIGHT, retire draft well cleanly
        if self.slow_transcribing_active()
            && self.has_draft_well
            && (self.current_height - FOOTER_HEIGHT).abs() <= 0.5
        {
            self.has_draft_well = false;
            self.draft_reveal_alpha = 0.0;
        }

        // Smooth draft content fade-in on initial expansion (or fade-out on slow-transcribing collapse)
        if self.has_draft_well {
            if self.slow_transcribing_active() {
                self.draft_reveal_alpha = (self.draft_reveal_alpha - dt / 0.080).max(0.0);
            } else if self.reduce_motion {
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

/// Pure geometry computed for the upward-growing overlay card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLayout {
    pub total_height: f64,
    pub draft_sheet_height: f64,
    pub visible_text_height: f64,
    pub full_text_height: f64,
    pub needs_scroll: bool,
}

/// Compute panel and draft-sheet dimensions while keeping the bottom footer fixed.
pub fn compute_overlay_layout(has_draft: bool, measured_text_height: f64) -> OverlayLayout {
    if !has_draft {
        return OverlayLayout {
            total_height: FOOTER_HEIGHT,
            draft_sheet_height: 0.0,
            visible_text_height: 0.0,
            full_text_height: 0.0,
            needs_scroll: false,
        };
    }
    let full_text_height = (measured_text_height.ceil() + 2.0).max(MIN_DRAFT_TEXT_HEIGHT);
    let visible_text_height = full_text_height.min(MAX_DRAFT_TEXT_HEIGHT);
    let needs_scroll = full_text_height > MAX_DRAFT_TEXT_HEIGHT;
    let draft_sheet_height = DRAFT_CHROME_HEIGHT + visible_text_height;
    OverlayLayout {
        total_height: FOOTER_HEIGHT + draft_sheet_height,
        draft_sheet_height,
        visible_text_height,
        full_text_height,
        needs_scroll,
    }
}

/// Target floating panel width for a given overlay phase.
///
/// Unified at `OVERLAY_WIDTH` (464 pt) across all phases so Start, Recording,
/// Transcribing, and Clean Dissolve share one continuous dock with zero width snaps.
pub fn overlay_panel_width(_phase: OverlayPhase) -> f64 {
    OVERLAY_WIDTH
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

/// Format elapsed recording time compactly with steady tabular cadence.
pub fn format_elapsed(elapsed: Duration) -> String {
    let total_tenths = elapsed.as_millis() / 100;
    let secs = total_tenths / 10;
    if secs < 60 {
        format!("{secs}.{}s", total_tenths % 10)
    } else {
        format!("{}:{:02}", secs / 60, secs % 60)
    }
}

/// Map raw microphone RMS (`0.0..=1.0`) onto a responsive perceptual meter bar height (`0.0..=1.0`).
pub fn normalize_rms_level(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 0.002 {
        return 0.0;
    }
    ((rms - 0.002) * 8.5).sqrt().clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayPhase {
    Hidden,
    Starting,
    Recording,
    Transcribing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlaySnapshot {
    pub phase: OverlayPhase,
    pub status_label: &'static str,
    pub draft_text: String,
    pub warming_up: bool,
}

impl OverlaySnapshot {
    pub fn from_state(activity: Activity, drafts_enabled: bool, latest_draft: &str) -> Self {
        Self::from_state_with_warmup(activity, drafts_enabled, latest_draft, false)
    }

    pub fn from_state_with_warmup(
        activity: Activity,
        drafts_enabled: bool,
        latest_draft: &str,
        engine_warming_up: bool,
    ) -> Self {
        match activity {
            // Show compact non-red capsule immediately while CoreAudio opens the mic (180-337 ms)
            // so short dictations and quick stops never appear invisible. Per dictation-spec.md,
            // the red live-recording indicator stays off until `Activity::Recording` begins.
            Activity::Starting => Self {
                phase: OverlayPhase::Starting,
                status_label: "Opening mic…",
                draft_text: String::new(),
                warming_up: engine_warming_up,
            },
            Activity::Recording => {
                let trimmed = latest_draft.trim();
                let warming_up = engine_warming_up && trimmed.is_empty();
                Self {
                    phase: OverlayPhase::Recording,
                    status_label: if warming_up {
                        "Warming up…"
                    } else {
                        "Recording"
                    },
                    draft_text: if drafts_enabled {
                        trimmed.to_owned()
                    } else {
                        String::new()
                    },
                    warming_up,
                }
            }
            // Per dictation-spec.md: clear draft and show Transcribing while work remains.
            Activity::Transcribing => Self {
                phase: OverlayPhase::Transcribing,
                status_label: "Transcribing…",
                draft_text: String::new(),
                warming_up: false,
            },
            Activity::Idle | Activity::Canceling => Self {
                phase: OverlayPhase::Hidden,
                status_label: "",
                draft_text: String::new(),
                warming_up: false,
            },
        }
    }

    pub fn display_text(&self) -> &str {
        if !self.draft_text.is_empty() {
            &self.draft_text
        } else {
            self.status_label
        }
    }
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
    Cancel,
}

fn srgb(r: f64, g: f64, b: f64, a: f64) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, a)
}

const ALPHA_LUT_LEN: usize = 32;

#[inline]
fn alpha_bucket(alpha: f64) -> usize {
    ((alpha.clamp(0.0, 1.0) * (ALPHA_LUT_LEN - 1) as f64).round() as usize).min(ALPHA_LUT_LEN - 1)
}

fn build_alpha_lut(r: f64, g: f64, b: f64) -> [Retained<NSColor>; ALPHA_LUT_LEN] {
    std::array::from_fn(|i| {
        let a = i as f64 / (ALPHA_LUT_LEN - 1) as f64;
        srgb(r, g, b, a)
    })
}

/// Pre-allocated AppKit `NSColor` palette for the overlay, eliminating ~40–60
/// Objective-C color allocations on every 25–60 fps `drawRect` frame.
struct CachedPalette {
    outer_frame: Retained<NSColor>,
    outer_border: Retained<NSColor>,
    divider: Retained<NSColor>,
    ink_primary: Retained<NSColor>,
    ink_secondary: Retained<NSColor>,
    ink_muted: Retained<NSColor>,
    stop_coral_normal: Retained<NSColor>,
    stop_coral_hi: Retained<NSColor>,
    cancel_bg_normal: Retained<NSColor>,
    cancel_bg_hi: Retained<NSColor>,
    cancel_border: Retained<NSColor>,
    draft_well: [Retained<NSColor>; ALPHA_LUT_LEN],
    well_border: [Retained<NSColor>; ALPHA_LUT_LEN],
    cobalt: [Retained<NSColor>; ALPHA_LUT_LEN],
    cobalt_soft: [Retained<NSColor>; ALPHA_LUT_LEN],
    wave_quiet: [Retained<NSColor>; ALPHA_LUT_LEN],
    mic_red: [Retained<NSColor>; ALPHA_LUT_LEN],
}

impl CachedPalette {
    fn new() -> Self {
        Self {
            outer_frame: srgb(0.067, 0.067, 0.078, 1.0),   // #111114
            outer_border: srgb(0.141, 0.141, 0.165, 1.0),  // #24242A
            divider: srgb(0.133, 0.133, 0.149, 1.0),       // #222226
            ink_primary: srgb(1.0, 1.0, 1.0, 1.0),         // #FFFFFF
            ink_secondary: srgb(0.737, 0.741, 0.773, 1.0), // #BCBDC5
            ink_muted: srgb(0.529, 0.533, 0.561, 1.0),     // #87888F
            stop_coral_normal: srgb(0.851, 0.231, 0.231, 1.0), // #D93B3B
            stop_coral_hi: srgb(0.720, 0.188, 0.188, 1.0),
            cancel_bg_normal: srgb(0.122, 0.122, 0.141, 1.0), // #1F1F24
            cancel_bg_hi: srgb(0.173, 0.173, 0.200, 1.0),     // #2C2C33
            cancel_border: srgb(0.173, 0.173, 0.196, 1.0),    // #2C2C32
            draft_well: build_alpha_lut(0.027, 0.027, 0.031), // #070708
            well_border: build_alpha_lut(0.114, 0.114, 0.118), // #1D1D1E
            cobalt: build_alpha_lut(0.255, 0.439, 0.863),     // #4170DC
            cobalt_soft: build_alpha_lut(0.463, 0.620, 0.780), // #769EC7
            wave_quiet: build_alpha_lut(0.196, 0.208, 0.243), // #32353E
            mic_red: build_alpha_lut(0.937, 0.267, 0.267),    // #EF4444
        }
    }

    #[inline]
    fn draft_well(&self, alpha: f64) -> &NSColor {
        &self.draft_well[alpha_bucket(alpha)]
    }

    #[inline]
    fn well_border(&self, alpha: f64) -> &NSColor {
        &self.well_border[alpha_bucket(alpha)]
    }

    #[inline]
    fn cobalt(&self, alpha: f64) -> &NSColor {
        &self.cobalt[alpha_bucket(alpha)]
    }

    #[inline]
    fn wave_quiet(&self, alpha: f64) -> &NSColor {
        &self.wave_quiet[alpha_bucket(alpha)]
    }

    #[inline]
    fn mic_red(&self, alpha: f64) -> &NSColor {
        &self.mic_red[alpha_bucket(alpha)]
    }

    #[inline]
    fn stop_coral(&self, highlighted: bool) -> &NSColor {
        if highlighted {
            &self.stop_coral_hi
        } else {
            &self.stop_coral_normal
        }
    }

    #[inline]
    fn cancel_bg(&self, highlighted: bool) -> &NSColor {
        if highlighted {
            &self.cancel_bg_hi
        } else {
            &self.cancel_bg_normal
        }
    }
}

/// Pre-render the 10-layer radial cobalt horizon glow at `intensity = 1.0` into a
/// premultiplied RGBA buffer (top-down row order matching `NSBitmapImageRep`).
fn render_horizon_glow_rgba(width: usize, height: usize) -> Vec<u8> {
    let mut rgba = vec![0u8; width * height * 4];
    let w = width as f64;
    let h = height as f64;
    let center_x = w * 0.44;
    let center_y = -10.0;
    const LAYERS: usize = 10;
    let mut inv_rx2 = [0.0f64; LAYERS];
    let mut inv_ry2 = [0.0f64; LAYERS];
    let mut layer_a = [0.0f64; LAYERS];
    for i in 0..LAYERS {
        let frac = 1.0 - (i as f64 / LAYERS as f64);
        let rx = w * (0.14 + 0.30 * frac);
        let ry = 14.0 + 30.0 * frac;
        inv_rx2[i] = 1.0 / (rx * rx);
        inv_ry2[i] = 1.0 / (ry * ry);
        layer_a[i] = 0.012 + 0.010 * (1.0 - frac);
    }

    for row in 0..height {
        // Row 0 in NSBitmapImageRep is top of image (AppKit y = h - 0.5).
        let py = h - (row as f64 + 0.5);
        let dy = py - center_y;
        let dy2 = dy * dy;
        for col in 0..width {
            let px = col as f64 + 0.5;
            let dx = px - center_x;
            let dx2 = dx * dx;
            let mut alpha = 0.0f64;
            for i in 0..LAYERS {
                if dx2 * inv_rx2[i] + dy2 * inv_ry2[i] <= 1.0 {
                    alpha += layer_a[i] * (1.0 - alpha);
                }
            }
            if alpha > 0.0 {
                let idx = (row * width + col) * 4;
                let a = alpha.clamp(0.0, 1.0);
                // Premultiplied sRGB cobalt (#4170DC = 0.255, 0.439, 0.863)
                rgba[idx] = (0.255 * a * 255.0).round() as u8;
                rgba[idx + 1] = (0.439 * a * 255.0).round() as u8;
                rgba[idx + 2] = (0.863 * a * 255.0).round() as u8;
                rgba[idx + 3] = (a * 255.0).round() as u8;
            }
        }
    }
    rgba
}

/// Pre-render the top-edge recessed-well fade scrim (`#070708`, alpha 1 -> 0) into a
/// `1 × steps` premultiplied RGBA strip (top-down row order matching `NSBitmapImageRep`).
fn render_top_fade_rgba(steps: usize) -> Vec<u8> {
    let steps = steps.max(1);
    let mut rgba = vec![0u8; steps * 4];
    for i in 0..steps {
        let frac_from_top = i as f64 / steps as f64;
        let a = (1.0 - frac_from_top).powf(1.85).clamp(0.0, 1.0);
        let idx = i * 4;
        rgba[idx] = (0.027 * a * 255.0).round() as u8;
        rgba[idx + 1] = (0.027 * a * 255.0).round() as u8;
        rgba[idx + 2] = (0.031 * a * 255.0).round() as u8;
        rgba[idx + 3] = (a * 255.0).round() as u8;
    }
    rgba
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

/// Determine which vertical regions of `OverlayCanvasView` intersect `dirty`.
///
/// Skipping draft-well painting on footer-only waveform ticks (95%+ of steady
/// recording frames) avoids redundant rounded-rect path fills/strokes above the dock.
pub fn classify_canvas_dirty_regions(dirty: NSRect, total_height: f64) -> (bool, bool) {
    let has_well_space = total_height > FOOTER_HEIGHT + WELL_INSET + 2.0;
    if dirty.size.width <= 0.0 || dirty.size.height <= 0.0 {
        return (true, has_well_space);
    }
    let dirty_max_y = dirty.origin.y + dirty.size.height;
    let draw_footer = dirty.origin.y < FOOTER_HEIGHT + 0.5;
    let draw_well = has_well_space && dirty_max_y > FOOTER_HEIGHT + 0.5;
    (draw_footer, draw_well)
}

fn should_reduce_motion() -> bool {
    let ws = NSWorkspace::sharedWorkspace();
    // SAFETY: `accessibilityDisplayShouldReduceMotion` is a standard `NSWorkspace` BOOL getter on macOS 10.12+.
    unsafe { msg_send![&ws, accessibilityDisplayShouldReduceMotion] }
}

fn styled_button_string(
    text: &str,
    font: &NSFont,
    ink: &NSColor,
    left_indent: f64,
) -> Retained<NSMutableAttributedString> {
    let value = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(text),
    );
    let style = NSMutableParagraphStyle::new();
    style.setAlignment(NSTextAlignment::Left);
    style.setFirstLineHeadIndent(left_indent);
    let range = NSRange::new(0, value.length());
    unsafe {
        value.addAttribute_value_range(NSFontAttributeName, font, range);
        value.addAttribute_value_range(NSForegroundColorAttributeName, ink, range);
        value.addAttribute_value_range(NSParagraphStyleAttributeName, &style, range);
    }
    value
}

fn styled_draft_string(
    text: &str,
    font: &NSFont,
    ink: &NSColor,
) -> Retained<NSMutableAttributedString> {
    let value = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(text),
    );
    let style = NSMutableParagraphStyle::new();
    style.setMinimumLineHeight(DRAFT_LINE_HEIGHT);
    style.setMaximumLineHeight(DRAFT_LINE_HEIGHT);
    style.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
    let range = NSRange::new(0, value.length());
    unsafe {
        value.addAttribute_value_range(NSFontAttributeName, font, range);
        value.addAttribute_value_range(NSForegroundColorAttributeName, ink, range);
        value.addAttribute_value_range(NSParagraphStyleAttributeName, &style, range);
    }
    value
}

/// Draw Antigravity's compact 3×2 animated cobalt dot-matrix activity indicator.
fn draw_dot_matrix(
    palette: &CachedPalette,
    origin_x: f64,
    center_y: f64,
    phase: f64,
    reduce_motion: bool,
) {
    const COLS: usize = 3;
    const ROWS: usize = 2;
    const DIAMETER: f64 = 2.4;
    const PITCH: f64 = 4.4;
    let base_y = center_y - PITCH * 0.5;
    if reduce_motion {
        let path = NSBezierPath::bezierPath();
        for row in 0..ROWS {
            for col in 0..COLS {
                let cx = origin_x + col as f64 * PITCH;
                let cy = base_y + (1 - row) as f64 * PITCH;
                path.appendBezierPathWithOvalInRect(NSRect::new(
                    NSPoint::new(cx - DIAMETER * 0.5, cy - DIAMETER * 0.5),
                    NSSize::new(DIAMETER, DIAMETER),
                ));
            }
        }
        palette.cobalt(0.82).setFill();
        path.fill();
        return;
    }
    for row in 0..ROWS {
        for col in 0..COLS {
            let idx = (row * COLS + col) as f64;
            let wave = ((phase - idx * 0.65).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            let alpha = 0.24 + 0.76 * wave;
            let cx = origin_x + col as f64 * PITCH;
            let cy = base_y + (1 - row) as f64 * PITCH;
            palette.cobalt(alpha).setFill();
            NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                NSPoint::new(cx - DIAMETER * 0.5, cy - DIAMETER * 0.5),
                NSSize::new(DIAMETER, DIAMETER),
            ))
            .fill();
        }
    }
}

/// Blit the pre-rendered bottom radial cobalt horizon sheen inside the footer dock
/// in a single CoreGraphics image operation (replacing 10 per-frame oval allocations).
fn draw_horizon_glow(
    glow_rep: &Option<Retained<NSBitmapImageRep>>,
    w: f64,
    smoothed_rms: f64,
    reduce_motion: bool,
) {
    if reduce_motion {
        return;
    }
    let Some(rep) = glow_rep.as_ref() else {
        return;
    };
    let intensity = 0.55 + 0.45 * smoothed_rms.clamp(0.0, 1.0);
    let dst = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(w, FOOTER_HEIGHT));
    let src = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(0.0, 0.0));
    unsafe {
        let _ = rep.drawInRect_fromRect_operation_fraction_respectFlipped_hints(
            dst,
            src,
            NSCompositingOperation::SourceOver,
            intensity,
            true,
            None,
        );
    }
}

struct PillButtonIvars {
    action: OverlayAction,
    palette: Rc<CachedPalette>,
    on_action: Rc<dyn Fn(OverlayAction)>,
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
            let bounds = self.bounds();
            let highlighted = self.isHighlighted();
            let radius = bounds.size.height * 0.5;
            let palette = &self.ivars().palette;
            match self.ivars().action {
                OverlayAction::Stop => {
                    let pill = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        NSRect::new(
                            NSPoint::new(0.0, 0.0),
                            NSSize::new(bounds.size.width, bounds.size.height),
                        ),
                        radius,
                        radius,
                    );
                    palette.stop_coral(highlighted).setFill();
                    pill.fill();

                    // Crisp pixel-aligned white stop square glyph
                    let sq = 7.0;
                    let glyph = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        NSRect::new(
                            NSPoint::new(12.0, (bounds.size.height - sq) * 0.5 + 0.5),
                            NSSize::new(sq, sq),
                        ),
                        1.8,
                        1.8,
                    );
                    palette.ink_primary.setFill();
                    glyph.fill();

                    // Draw attributed title directly so NSButtonCell doesn't double-dim text
                    // when `setEnabled(false)` is combined with `setAlphaValue(...)`.
                    let title = self.attributedTitle();
                    let sz: NSSize = unsafe { msg_send![&title, size] };
                    let text_rect = NSRect::new(
                        NSPoint::new(0.0, (bounds.size.height - sz.height) * 0.5 + 0.5),
                        NSSize::new(bounds.size.width, sz.height),
                    );
                    unsafe {
                        let _: () = msg_send![&title, drawInRect: text_rect];
                    }
                }
                OverlayAction::Cancel => {
                    let circle = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        NSRect::new(
                            NSPoint::new(0.5, 0.5),
                            NSSize::new(bounds.size.width - 1.0, bounds.size.height - 1.0),
                        ),
                        radius - 0.5,
                        radius - 0.5,
                    );
                    palette.cancel_bg(highlighted).setFill();
                    circle.fill();
                    palette.cancel_border.setStroke();
                    circle.setLineWidth(1.0);
                    circle.stroke();

                    let cx = bounds.size.width * 0.5;
                    let cy = bounds.size.height * 0.5;
                    let d = 4.0;
                    let x = NSBezierPath::bezierPath();
                    x.setLineCapStyle(NSLineCapStyle::Round);
                    x.moveToPoint(NSPoint::new(cx - d, cy - d));
                    x.lineToPoint(NSPoint::new(cx + d, cy + d));
                    x.moveToPoint(NSPoint::new(cx - d, cy + d));
                    x.lineToPoint(NSPoint::new(cx + d, cy - d));
                    x.setLineWidth(1.6);
                    let ink = if highlighted {
                        &palette.ink_primary
                    } else {
                        &palette.ink_secondary
                    };
                    ink.setStroke();
                    x.stroke();
                }
            }
        }

        #[unsafe(method(activate:))]
        fn activate(&self, _sender: &NSButton) {
            (self.ivars().on_action)(self.ivars().action);
        }
    }
);

impl PillButton {
    fn new(
        action: OverlayAction,
        frame: NSRect,
        palette: Rc<CachedPalette>,
        on_action: Rc<dyn Fn(OverlayAction)>,
        mtm: MainThreadMarker,
    ) -> Retained<Self> {
        let btn = Self::alloc(mtm).set_ivars(PillButtonIvars {
            action,
            palette: Rc::clone(&palette),
            on_action,
        });
        let btn: Retained<Self> = unsafe { msg_send![super(btn), initWithFrame: frame] };
        btn.setButtonType(NSButtonType::MomentaryPushIn);
        btn.setImagePosition(NSCellImagePosition::NoImage);
        btn.setBordered(false);
        match action {
            OverlayAction::Stop => {
                let font = NSFont::systemFontOfSize_weight(12.5, unsafe { NSFontWeightSemibold });
                btn.setAttributedTitle(&styled_button_string(
                    "Stop",
                    &font,
                    &palette.ink_primary,
                    24.0,
                ));
                btn.setAccessibilityLabel(Some(&NSString::from_str("Stop and transcribe")));
                btn.setToolTip(Some(&NSString::from_str(
                    "Stop and transcribe (Right Option)",
                )));
            }
            OverlayAction::Cancel => {
                btn.setTitle(&NSString::from_str(""));
                btn.setAccessibilityLabel(Some(&NSString::from_str("Cancel dictation")));
                btn.setToolTip(Some(&NSString::from_str("Cancel (Esc)")));
            }
        }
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

struct CanvasState {
    palette: Rc<CachedPalette>,
    glow_rep: Option<Retained<NSBitmapImageRep>>,
    footer_mode: FooterVisualMode,
    warming_up: bool,
    levels: VecDeque<f32>,
    smoothed_rms: f64,
    pulse_phase: f64,
    dot_phase: f64,
    shimmer_pos: f64,
    has_draft: bool,
    draft_reveal_alpha: f64,
    draft_updating: bool,
    well_header_center_y: f64,
    reduce_motion: bool,
}

impl CanvasState {
    fn new(palette: Rc<CachedPalette>, reduce_motion: bool) -> Self {
        let glow_rep = (!reduce_motion)
            .then(|| {
                let w = OVERLAY_WIDTH as usize;
                let h = FOOTER_HEIGHT as usize;
                let rgba = render_horizon_glow_rgba(w, h);
                build_rgba_bitmap_rep(w, h, NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT), &rgba)
            })
            .flatten();
        Self {
            palette,
            glow_rep,
            footer_mode: FooterVisualMode::Hidden,
            warming_up: false,
            levels: VecDeque::from(vec![0.0; WAVE_BARS]),
            smoothed_rms: 0.0,
            pulse_phase: 0.0,
            dot_phase: 0.0,
            shimmer_pos: 0.08,
            has_draft: false,
            draft_reveal_alpha: 0.0,
            draft_updating: false,
            well_header_center_y: 0.0,
            reduce_motion,
        }
    }

    fn ensure_glow_rep(&mut self) {
        if !self.reduce_motion && self.glow_rep.is_none() {
            let w = OVERLAY_WIDTH as usize;
            let h = FOOTER_HEIGHT as usize;
            let rgba = render_horizon_glow_rgba(w, h);
            self.glow_rep =
                build_rgba_bitmap_rep(w, h, NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT), &rgba);
        }
    }

    fn reset_meter(&mut self) {
        for v in &mut self.levels {
            *v = 0.0;
        }
        self.smoothed_rms = 0.0;
        self.pulse_phase = 0.0;
        self.dot_phase = 0.0;
        self.shimmer_pos = 0.08;
    }

    fn push_level(&mut self, level: f32) {
        if self.levels.len() >= WAVE_BARS {
            self.levels.pop_front();
        }
        let prev = self.levels.back().copied().unwrap_or(0.0);
        let smoothed = if level > prev {
            prev * 0.25 + level * 0.75
        } else {
            prev * 0.45 + level * 0.55
        };
        self.levels.push_back(smoothed);
        self.smoothed_rms = self.smoothed_rms * 0.80 + f64::from(smoothed) * 0.20;
    }

    fn decay_meter(&mut self, dt_secs: f64) {
        let factor = (-dt_secs / 0.024).exp() as f32;
        for v in &mut self.levels {
            *v *= factor;
            if *v < 0.01 {
                *v = 0.0;
            }
        }
        self.smoothed_rms *= f64::from(factor);
        if self.smoothed_rms < 0.005 {
            self.smoothed_rms = 0.0;
        }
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
            let palette = &state.palette;
            let (draw_footer, draw_well) = classify_canvas_dirty_regions(dirty, h);

            // Smooth corner radius morph (23 pt pill -> 18 pt card) as height eases upward
            let card_t = ((h - FOOTER_HEIGHT) / 24.0).clamp(0.0, 1.0);
            let outer_radius =
                CORNER_RADIUS_PILL - (CORNER_RADIUS_PILL - CORNER_RADIUS_CARD) * card_t;

            let outline = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                NSRect::new(
                    NSPoint::new(0.5, 0.5),
                    NSSize::new((w - 1.0).max(0.0), (h - 1.0).max(0.0)),
                ),
                outer_radius,
                outer_radius,
            );

            NSGraphicsContext::saveGraphicsState_class();
            outline.addClip();

            // Continuous Antigravity outer chrome shell (#111114)
            palette.outer_frame.setFill();
            outline.fill();

            if draw_footer {
                // Whisper-subtle bottom cobalt horizon sheen across the stationary dock (1 cached blit)
                let glow_energy = match state.footer_mode {
                    FooterVisualMode::RecordingLive => state.smoothed_rms,
                    FooterVisualMode::StartingShimmer | FooterVisualMode::StartingSlowLabel => 0.28,
                    FooterVisualMode::CalmHold => state.smoothed_rms * 0.5,
                    FooterVisualMode::SlowTranscribing => 0.45,
                    FooterVisualMode::Hidden => 0.0,
                };
                draw_horizon_glow(&state.glow_rep, w, glow_energy, state.reduce_motion);
            }

            // Recessed near-black draft well (#070708) inset inside the outer shell —
            // skipped completely on footer-only waveform ticks!
            let well_h = h - FOOTER_HEIGHT - WELL_INSET - 1.0;
            if draw_well && state.has_draft && well_h > 2.0 && state.draft_reveal_alpha > 0.01 {
                let well_rect = NSRect::new(
                    NSPoint::new(WELL_INSET + 0.5, FOOTER_HEIGHT + 0.5),
                    NSSize::new((w - WELL_INSET * 2.0 - 1.0).max(0.0), well_h.max(0.0)),
                );
                let well_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    well_rect,
                    WELL_CORNER_RADIUS,
                    WELL_CORNER_RADIUS,
                );
                let da = state.draft_reveal_alpha.clamp(0.0, 1.0);
                palette.draft_well(da).setFill();
                well_path.fill();
                palette.well_border(da).setStroke();
                well_path.setLineWidth(1.0);
                well_path.stroke();

                // Animated 3×2 cobalt dot-matrix next to "Updating" in the well header
                if state.draft_updating && state.well_header_center_y > FOOTER_HEIGHT + 4.0 {
                    let dots_x = w - WELL_INSET - WELL_PAD_X - STATUS_UPDATING_LABEL_WIDTH - 15.0;
                    draw_dot_matrix(
                        palette,
                        dots_x,
                        state.well_header_center_y,
                        state.dot_phase,
                        state.reduce_motion,
                    );
                }
            }
            NSGraphicsContext::restoreGraphicsState_class();

            // Crisp outer hairline rim (#24242A)
            palette.outer_border.setStroke();
            outline.setLineWidth(1.0);
            outline.stroke();

            if !draw_footer {
                return;
            }

            let mid_y = FOOTER_HEIGHT * 0.5;
            match state.footer_mode {
                FooterVisualMode::StartingShimmer | FooterVisualMode::StartingSlowLabel => {
                    // Non-red cobalt dot-matrix while CoreAudio opens (red dot strictly OFF)
                    draw_dot_matrix(palette, 15.5, mid_y, state.dot_phase, state.reduce_motion);

                    let slow = state.footer_mode == FooterVisualMode::StartingSlowLabel;
                    let left = if slow { 142.0 } else { 92.0 };
                    let right = if state.warming_up {
                        WARMUP_WAVE_RIGHT
                    } else {
                        w - 142.0
                    };
                    let count = match (slow, state.warming_up) {
                        (false, false) => WAVE_BARS,
                        (true, false) => SLOW_MIC_WAVE_BARS,
                        (false, true) => WARMUP_WAVE_BARS,
                        (true, true) => WARMUP_SLOW_MIC_WAVE_BARS,
                    };
                    let step = (right - left) / (count - 1) as f64;
                    let bar_w = 2.4;
                    let quiet_path = NSBezierPath::bezierPath();
                    let mut has_quiet = false;
                    for i in 0..count {
                        let frac = i as f64 / (count - 1) as f64;
                        let glow = if state.reduce_motion {
                            0.0
                        } else {
                            let dist = (frac - state.shimmer_pos).abs();
                            (1.0 - dist * 4.5).max(0.0)
                        };
                        let bar_h = 2.8 + glow * 3.4;
                        let x = left + i as f64 * step;
                        let rect = NSRect::new(
                            NSPoint::new(x - bar_w * 0.5, mid_y - bar_h * 0.5),
                            NSSize::new(bar_w, bar_h),
                        );
                        if glow > 0.12 {
                            palette.cobalt(0.34 + 0.58 * glow).setFill();
                            NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                                rect,
                                bar_w * 0.5,
                                bar_w * 0.5,
                            )
                            .fill();
                        } else {
                            quiet_path.appendBezierPathWithRoundedRect_xRadius_yRadius(
                                rect,
                                bar_w * 0.5,
                                bar_w * 0.5,
                            );
                            has_quiet = true;
                        }
                    }
                    if has_quiet {
                        palette.wave_quiet(0.76).setFill();
                        quiet_path.fill();
                    }

                    palette.divider.setFill();
                    NSBezierPath::fillRect(NSRect::new(
                        NSPoint::new(w - 122.0, mid_y - 9.0),
                        NSSize::new(1.0, 18.0),
                    ));
                }
                FooterVisualMode::RecordingLive | FooterVisualMode::CalmHold => {
                    if state.footer_mode == FooterVisualMode::RecordingLive {
                        // Glowing live-microphone indicator dot (#EF4444)
                        let pulse = if state.reduce_motion {
                            0.4
                        } else {
                            (state.pulse_phase.sin() * 0.5 + 0.5).clamp(0.0, 1.0)
                        };
                        let halo_r = 6.2 + 1.0 * pulse;
                        palette.mic_red(0.18 + 0.10 * pulse).setFill();
                        NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                            NSPoint::new(20.0 - halo_r, mid_y - halo_r),
                            NSSize::new(halo_r * 2.0, halo_r * 2.0),
                        ))
                        .fill();

                        let core_r = 3.6;
                        palette.mic_red(1.0).setFill();
                        NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                            NSPoint::new(20.0 - core_r, mid_y - core_r),
                            NSSize::new(core_r * 2.0, core_r * 2.0),
                        ))
                        .fill();
                    } else {
                        // Red mic dot strictly OFF on Stop frame 0 & during Clean Dissolve
                        let core_r = 3.4;
                        palette.wave_quiet(1.0).setFill();
                        NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                            NSPoint::new(20.0 - core_r, mid_y - core_r),
                            NSSize::new(core_r * 2.0, core_r * 2.0),
                        ))
                        .fill();
                    }

                    // Quiet slate-to-cobalt scrolling live waveform (x = 92..322, or 92..232 while warming up),
                    // batching adjacent bars that share the same cached color bucket.
                    let show_warmup =
                        state.warming_up && state.footer_mode == FooterVisualMode::RecordingLive;
                    let left = 92.0;
                    let right = if show_warmup {
                        WARMUP_WAVE_RIGHT
                    } else {
                        w - 142.0
                    };
                    let visible_bars = if show_warmup {
                        WARMUP_WAVE_BARS.min(state.levels.len())
                    } else {
                        state.levels.len()
                    };
                    let skip = state.levels.len().saturating_sub(visible_bars);
                    let count = visible_bars.max(2);
                    let step = (right - left) / (count - 1) as f64;
                    let bar_w = 2.4;
                    let mut batch_key: Option<(u8, usize)> = None;
                    let mut batch_path: Option<Retained<NSBezierPath>> = None;
                    let flush_batch = |key: Option<(u8, usize)>, path: Option<Retained<NSBezierPath>>| {
                        if let (Some((kind, bucket)), Some(p)) = (key, path) {
                            let color = match kind {
                                0 => &palette.cobalt[bucket],
                                1 => &palette.cobalt_soft[bucket],
                                _ => &palette.wave_quiet[bucket],
                            };
                            color.setFill();
                            p.fill();
                        }
                    };
                    for (i, &level) in state.levels.iter().skip(skip).enumerate() {
                        let age = i as f64 / (count - 1) as f64;
                        let lv = f64::from(level);
                        let x = left + i as f64 * step;
                        let bar_h = 2.8 + 18.0 * lv;
                        let key = if lv > 0.40 && age > 0.22 {
                            (0u8, alpha_bucket((0.72 + 0.28 * age).min(1.0)))
                        } else if lv > 0.18 && age > 0.58 {
                            (1u8, alpha_bucket((0.58 + 0.36 * age).min(1.0)))
                        } else {
                            (2u8, alpha_bucket((0.68 + 0.32 * age).min(1.0)))
                        };
                        if batch_key != Some(key) {
                            flush_batch(batch_key, batch_path.take());
                            batch_key = Some(key);
                            batch_path = Some(NSBezierPath::bezierPath());
                        }
                        let rect = NSRect::new(
                            NSPoint::new(x - bar_w * 0.5, mid_y - bar_h * 0.5),
                            NSSize::new(bar_w, bar_h),
                        );
                        if let Some(p) = batch_path.as_ref() {
                            p.appendBezierPathWithRoundedRect_xRadius_yRadius(
                                rect,
                                bar_w * 0.5,
                                bar_w * 0.5,
                            );
                        }
                    }
                    flush_batch(batch_key, batch_path);

                    // Hairline vertical separator between waveform and Stop/Cancel cluster
                    palette.divider.setFill();
                    NSBezierPath::fillRect(NSRect::new(
                        NSPoint::new(w - 122.0, mid_y - 9.0),
                        NSSize::new(1.0, 18.0),
                    ));
                }
                FooterVisualMode::SlowTranscribing => {
                    // Antigravity 3×2 animated cobalt dot-matrix inside unified 464 pt dock
                    draw_dot_matrix(palette, 20.0, mid_y, state.dot_phase, state.reduce_motion);
                }
                FooterVisualMode::Hidden => {}
            }
        }
    }
);

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Option<Retained<NSBitmapImageRep>>]
    struct DraftTopFadeView;

    unsafe impl NSObjectProtocol for DraftTopFadeView {}

    impl DraftTopFadeView {
        #[unsafe(method(hitTest:))]
        fn hit_test(&self, _point: NSPoint) -> *mut NSView {
            std::ptr::null_mut()
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            let bounds = self.bounds();
            if bounds.size.height <= 0.0 || bounds.size.width <= 0.0 {
                return;
            }
            if let Some(rep) = self.ivars().as_ref() {
                let src = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(0.0, 0.0));
                unsafe {
                    let _ = rep.drawInRect_fromRect_operation_fraction_respectFlipped_hints(
                        bounds,
                        src,
                        NSCompositingOperation::SourceOver,
                        1.0,
                        true,
                        None,
                    );
                }
            }
        }
    }
);

/// Minimal diffed floating status/draft overlay panel (AppKit main thread only).
pub struct OverlayController {
    panel: Retained<OverlayNSPanel>,
    canvas: Retained<OverlayCanvasView>,
    palette: Rc<CachedPalette>,
    draft_tag: Retained<NSTextField>,
    draft_status: Retained<NSTextField>,
    draft_scroll: Retained<NSScrollView>,
    draft_text: Retained<NSTextField>,
    draft_font: Retained<NSFont>,
    draft_top_fade: Retained<DraftTopFadeView>,
    timer_label: Retained<NSTextField>,
    compact_status_label: Retained<NSTextField>,
    warmup_label: Retained<NSTextField>,
    stop_button: Retained<PillButton>,
    cancel_button: Retained<PillButton>,
    anchor: NSPoint,
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    motion: OverlayMotion,
    draft_layout: OverlayLayout,
    cached_reduce_motion: bool,
    warming_up: bool,
    last_warming_up: bool,
    last_panel_alpha: f64,
    last_stop_alpha: f64,
    last_tick_at: Option<Instant>,
    last_footer_mode: FooterVisualMode,
    last_draft_updating: Option<bool>,
    last_elapsed_text: String,
    last: Option<OverlaySnapshot>,
    present_on_screen: bool,
}

impl OverlayController {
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
        let anchor = centered_bottom_origin(mtm);
        let bounds = NSRect::new(anchor, NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT));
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
        panel.setOpaque(false);
        panel.setBackgroundColor(Some(&NSColor::clearColor()));
        panel.setHasShadow(true);
        panel.setFloatingPanel(true);
        panel.setHidesOnDeactivate(false);
        panel.setIgnoresMouseEvents(false);
        panel.setBecomesKeyOnlyIfNeeded(true);
        // PopUpMenu level (101) floats reliably above full-screen apps and Spaces.
        // Omit `Stationary` so ordering out and back across Space switches never strands the panel.
        panel.setLevel(NSPopUpMenuWindowLevel);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );

        let content_rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT),
        );
        let reduce_motion = should_reduce_motion();
        let palette = Rc::new(CachedPalette::new());
        let canvas = OverlayCanvasView::alloc(mtm).set_ivars(RefCell::new(CanvasState::new(
            Rc::clone(&palette),
            reduce_motion,
        )));
        let canvas: Retained<OverlayCanvasView> =
            unsafe { msg_send![super(canvas), initWithFrame: content_rect] };

        let meta_font = NSFont::systemFontOfSize_weight(11.5, unsafe { NSFontWeightMedium });

        // Quiet left micro-header inside the recessed draft well ("Live draft")
        let draft_tag = NSTextField::labelWithString(&NSString::from_str("Live draft"), mtm);
        draft_tag.setFont(Some(&meta_font));
        draft_tag.setTextColor(Some(&palette.ink_muted));
        draft_tag.setHidden(true);
        canvas.addSubview(&draft_tag);

        // Right-aligned activity micro-status ("Updating" or "Listening · Right ⌥")
        let draft_status = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        draft_status.setFont(Some(&meta_font));
        draft_status.setTextColor(Some(&palette.ink_muted));
        draft_status.setAlignment(NSTextAlignment::Right);
        draft_status.setHidden(true);
        canvas.addSubview(&draft_status);

        // Editorial 14 pt / 21 pt leading draft text inside transparent auto-scrolling NSScrollView
        let draft_font = NSFont::systemFontOfSize(14.0);
        let draft_text = NSTextField::wrappingLabelWithString(&NSString::from_str(""), mtm);
        draft_text.setMaximumNumberOfLines(0);
        draft_text.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
        draft_text.setFont(Some(&draft_font));
        draft_text.setTextColor(Some(&palette.ink_primary));
        draft_text.setAccessibilityLabel(Some(&NSString::from_str("Live dictation draft")));

        let draft_scroll = NSScrollView::new(mtm);
        draft_scroll.setDrawsBackground(false);
        draft_scroll.setHasVerticalScroller(false);
        draft_scroll.setHasHorizontalScroller(false);
        draft_scroll.setDocumentView(Some(&draft_text));
        draft_scroll.setHidden(true);
        canvas.addSubview(&draft_scroll);

        // Seamless #070708 top-edge gradient scrim shown only when long drafts scroll upward
        // (pre-rendered once into a 1×48 bitmap rep for single-blit painting).
        let fade_steps = (TOP_FADE_HEIGHT as usize) * 2;
        let fade_rgba = render_top_fade_rgba(fade_steps);
        let fade_rep =
            build_rgba_bitmap_rep(1, fade_steps, NSSize::new(1.0, TOP_FADE_HEIGHT), &fade_rgba);
        let draft_top_fade = DraftTopFadeView::alloc(mtm).set_ivars(fade_rep);
        let draft_top_fade: Retained<DraftTopFadeView> = unsafe {
            msg_send![
                super(draft_top_fade),
                initWithFrame: NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(OVERLAY_WIDTH, TOP_FADE_HEIGHT))
            ]
        };
        draft_top_fade.setHidden(true);
        canvas.addSubview(&draft_top_fade);

        // Stationary footer labels
        let timer_label = NSTextField::labelWithString(&NSString::from_str("0.0s"), mtm);
        timer_label.setFrame(NSRect::new(
            NSPoint::new(34.0, 13.5),
            NSSize::new(50.0, 18.0),
        ));
        timer_label.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(
            13.0,
            unsafe { NSFontWeightMedium },
        )));
        timer_label.setTextColor(Some(&palette.ink_secondary));
        timer_label.setAccessibilityLabel(Some(&NSString::from_str("Recording duration")));
        timer_label.setHidden(true);
        canvas.addSubview(&timer_label);

        let compact_status_label =
            NSTextField::labelWithString(&NSString::from_str("Transcribing…"), mtm);
        compact_status_label.setFrame(NSRect::new(
            NSPoint::new(40.0, 13.0),
            NSSize::new(126.0, 19.0),
        ));
        compact_status_label.setFont(Some(&NSFont::systemFontOfSize_weight(13.0, unsafe {
            NSFontWeightMedium
        })));
        compact_status_label.setTextColor(Some(&palette.ink_primary));
        compact_status_label.setHidden(true);
        canvas.addSubview(&compact_status_label);

        let warmup_label = NSTextField::labelWithString(&NSString::from_str("Warming up…"), mtm);
        warmup_label.setFrame(NSRect::new(
            NSPoint::new(236.0, 14.0),
            NSSize::new(94.0, 17.0),
        ));
        warmup_label.setFont(Some(&NSFont::systemFontOfSize_weight(12.0, unsafe {
            NSFontWeightMedium
        })));
        warmup_label.setTextColor(Some(&palette.ink_muted));
        warmup_label.setAlignment(NSTextAlignment::Right);
        warmup_label.setAccessibilityLabel(Some(&NSString::from_str("Speech engine warming up")));
        warmup_label.setHidden(true);
        canvas.addSubview(&warmup_label);

        // Stationary bottom-right controls (Voice Coral full-pill Stop + circular Cancel)
        let shared_cb: Rc<dyn Fn(OverlayAction)> = Rc::new(on_action);
        let stop_button = PillButton::new(
            OverlayAction::Stop,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 110.0, 9.0),
                NSSize::new(68.0, 28.0),
            ),
            Rc::clone(&palette),
            Rc::clone(&shared_cb),
            mtm,
        );
        let cancel_button = PillButton::new(
            OverlayAction::Cancel,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 36.0, 9.0),
                NSSize::new(28.0, 28.0),
            ),
            Rc::clone(&palette),
            shared_cb,
            mtm,
        );
        canvas.addSubview(&stop_button);
        canvas.addSubview(&cancel_button);
        panel.setContentView(Some(&canvas));

        Self {
            panel,
            canvas,
            palette,
            draft_tag,
            draft_status,
            draft_scroll,
            draft_text,
            draft_font,
            draft_top_fade,
            timer_label,
            compact_status_label,
            warmup_label,
            stop_button,
            cancel_button,
            anchor,
            current_origin: None,
            current_width: OVERLAY_WIDTH,
            current_height: FOOTER_HEIGHT,
            motion: OverlayMotion::new(reduce_motion),
            draft_layout: compute_overlay_layout(false, 0.0),
            cached_reduce_motion: reduce_motion,
            warming_up: false,
            last_warming_up: false,
            last_panel_alpha: 1.0,
            last_stop_alpha: STOP_ALPHA_STARTING,
            last_tick_at: None,
            last_footer_mode: FooterVisualMode::Hidden,
            last_draft_updating: None,
            last_elapsed_text: String::from("0.0s"),
            last: None,
            present_on_screen,
        }
    }

    /// Adaptive tick cadence for the daemon event loop:
    /// - `Some(16 ms)` (60 fps) during smooth transitions (entrance, height ease, Stop decay, Clean Dissolve)
    /// - `Some(40 ms)` (25 fps) during steady active capture
    /// - `None` (0% idle CPU) once completely ordered out
    pub fn tick_interval(&self) -> Option<Duration> {
        self.motion.tick_interval()
    }

    /// Refresh the cached macOS Reduce Motion preference (called on session start and
    /// accessibility notifications so live draft updates never query `NSWorkspace`).
    pub fn refresh_reduce_motion(&mut self) {
        let rm = should_reduce_motion();
        self.cached_reduce_motion = rm;
        self.motion.reduce_motion = rm;
        let mut cs = self.canvas.ivars().borrow_mut();
        cs.reduce_motion = rm;
        cs.ensure_glow_rep();
    }

    /// Apply a new overlay snapshot strictly via diffing. Returns `true` iff a UI
    /// update/repaint was actually performed.
    pub fn apply(&mut self, next: &OverlaySnapshot) -> bool {
        let diff = OverlayDiff::compute(self.last.as_ref(), next);
        if !diff.needs_repaint() {
            return false;
        }

        let prev_phase = self
            .last
            .as_ref()
            .map(|s| s.phase)
            .unwrap_or(OverlayPhase::Hidden);
        let prev_draft = self
            .last
            .as_ref()
            .map(|s| s.draft_text.as_str())
            .unwrap_or("");
        if diff.visibility_changed && next.phase != OverlayPhase::Hidden {
            self.cached_reduce_motion = should_reduce_motion();
        }
        let reduce_motion = self.cached_reduce_motion;

        if next.phase == OverlayPhase::Hidden {
            self.warming_up = false;
            // Immediately become click-through on frame 0 so the user can click through the dissolve.
            self.panel.setIgnoresMouseEvents(true);
            self.stop_button.setEnabled(false);
            self.cancel_button.setEnabled(false);

            if self.motion.begin_exit(reduce_motion) {
                self.last_tick_at = Some(Instant::now());
                self.sync_controls_for_mode(true);
                self.sync_draft_subviews();
                self.apply_panel_frame_and_alpha(false);
                self.canvas.setNeedsDisplay(true);
            } else {
                self.finish_exit();
            }
        } else {
            let became_visible = diff.visibility_changed;
            let mut force_reposition = became_visible;

            if became_visible {
                let next_anchor = centered_bottom_origin(self.panel.mtm());
                let switched_display = (next_anchor.x - self.anchor.x).abs() > 1.0
                    || (next_anchor.y - self.anchor.y).abs() > 1.0;
                self.anchor = next_anchor;
                self.last_elapsed_text.clear();
                self.draft_text.setStringValue(&NSString::from_str(""));
                self.draft_layout = compute_overlay_layout(false, 0.0);
                self.panel.setIgnoresMouseEvents(false);
                self.motion
                    .begin_visible(next.phase, switched_display, reduce_motion);
                self.last_tick_at = Some(Instant::now());
                {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    cs.reset_meter();
                    cs.reduce_motion = reduce_motion;
                    cs.ensure_glow_rep();
                }
                force_reposition = true;
            } else if prev_phase != next.phase {
                self.motion
                    .transition_visible_phase(prev_phase, next.phase, reduce_motion);
                self.last_tick_at.get_or_insert_with(Instant::now);
                {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    if next.phase == OverlayPhase::Recording && prev_phase == OverlayPhase::Starting
                    {
                        cs.reset_meter();
                    }
                    cs.reduce_motion = reduce_motion;
                }
            } else {
                self.motion.reduce_motion = reduce_motion;
                self.canvas.ivars().borrow_mut().reduce_motion = reduce_motion;
            }

            if next.phase == OverlayPhase::Recording {
                if self.last_elapsed_text.is_empty() {
                    self.timer_label.setStringValue(&NSString::from_str("0.0s"));
                    self.last_elapsed_text = String::from("0.0s");
                }
                self.update_recording_draft_content(
                    &next.draft_text,
                    next.draft_text != prev_draft,
                );
            } else if next.phase == OverlayPhase::Starting {
                self.timer_label.setStringValue(&NSString::from_str("0.0s"));
                self.last_elapsed_text = String::from("0.0s");
            }

            self.warming_up = next.warming_up;
            self.sync_controls_for_mode(true);
            self.sync_draft_subviews();
            self.apply_panel_frame_and_alpha(force_reposition);
            self.canvas.setNeedsDisplay(true);

            if became_visible && self.present_on_screen {
                self.panel.setLevel(NSPopUpMenuWindowLevel);
                self.panel.orderFrontRegardless();
            }
        }
        self.last = Some(next.clone());
        true
    }

    /// Advance active or dissolving animation using wall-clock delta since the previous tick.
    /// Never called while settled in `Hidden`.
    pub fn tick(&mut self, elapsed: Duration, rms: f32) -> bool {
        let now = Instant::now();
        let dt_secs = self
            .last_tick_at
            .map(|prev| now.saturating_duration_since(prev).as_secs_f64())
            .unwrap_or(TICK_TRANSITION_MS as f64 / 1000.0)
            .clamp(0.001, 0.050);
        self.last_tick_at = Some(now);
        self.tick_with_dt(dt_secs, elapsed, rms)
    }

    /// Deterministic animation step used both by `tick` and by offscreen preview rendering / tests.
    pub fn tick_with_dt(&mut self, dt_secs: f64, elapsed: Duration, rms: f32) -> bool {
        if !self.motion.is_panel_visible() {
            return false;
        }

        let prev_height = self.motion.current_height;
        let prev_alpha = self.motion.panel_alpha();
        let prev_y = self.motion.panel_y_offset();
        let prev_reveal = self.motion.draft_reveal_alpha;
        let prev_mode = self.motion.footer_mode();
        let prev_updating = self.motion.updating_remaining > 0.0;

        let finished_exit = self.motion.advance(dt_secs);
        if finished_exit {
            self.finish_exit();
            return true;
        }

        let mode = self.motion.footer_mode();
        let mode_changed = mode != prev_mode;
        let height_changed = (self.motion.current_height - prev_height).abs() > 0.05;
        let alpha_changed = (self.motion.panel_alpha() - prev_alpha).abs() > 0.002;
        let y_changed = (self.motion.panel_y_offset() - prev_y).abs() > 0.05;
        let reveal_changed = (self.motion.draft_reveal_alpha - prev_reveal).abs() > 0.005;

        match mode {
            FooterVisualMode::RecordingLive => {
                let text = format_elapsed(elapsed);
                if text != self.last_elapsed_text {
                    self.timer_label.setStringValue(&NSString::from_str(&text));
                    self.last_elapsed_text = text;
                }
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.pulse_phase = (cs.pulse_phase + dt_secs * 6.6) % std::f64::consts::TAU;
                cs.dot_phase = (cs.dot_phase + dt_secs * 8.4) % std::f64::consts::TAU;
                cs.push_level(normalize_rms_level(rms));
            }
            FooterVisualMode::StartingShimmer | FooterVisualMode::StartingSlowLabel => {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.dot_phase = (cs.dot_phase + dt_secs * 9.0) % std::f64::consts::TAU;
                cs.shimmer_pos = self.motion.shimmer_pos;
            }
            FooterVisualMode::CalmHold => {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.footer_mode = mode;
                cs.decay_meter(dt_secs);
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

        let now_updating = self.motion.updating_remaining > 0.0;
        let updating_changed = prev_updating != now_updating;
        if mode_changed || height_changed || reveal_changed || updating_changed {
            self.sync_draft_subviews();
        }
        if height_changed || y_changed || alpha_changed {
            self.apply_panel_frame_and_alpha(false);
        }

        if mode_changed || height_changed || reveal_changed {
            self.canvas.setNeedsDisplay(true);
        } else {
            self.canvas.setNeedsDisplayInRect(NSRect::new(
                NSPoint::new(0.0, 0.0),
                NSSize::new(self.current_width, FOOTER_HEIGHT),
            ));
            let header_dirty = self.motion.has_draft_well
                && self.motion.phase == OverlayPhase::Recording
                && !self.motion.exiting
                && (prev_updating || now_updating);
            if header_dirty {
                let header_y =
                    self.current_height - WELL_INSET - WELL_TOP_PAD - DRAFT_HEADER_HEIGHT - 2.0;
                self.canvas.setNeedsDisplayInRect(NSRect::new(
                    NSPoint::new(WELL_INSET, header_y.max(FOOTER_HEIGHT)),
                    NSSize::new(
                        self.current_width - WELL_INSET * 2.0,
                        DRAFT_HEADER_HEIGHT + 4.0,
                    ),
                ));
            }
        }
        true
    }

    fn finish_exit(&mut self) {
        self.motion.reset_hidden();
        self.last_tick_at = None;
        self.last_footer_mode = FooterVisualMode::Hidden;
        self.warming_up = false;
        self.last_warming_up = false;
        self.last_draft_updating = None;
        self.draft_layout = compute_overlay_layout(false, 0.0);
        {
            let mut cs = self.canvas.ivars().borrow_mut();
            cs.footer_mode = FooterVisualMode::Hidden;
            cs.warming_up = false;
            cs.has_draft = false;
            cs.draft_reveal_alpha = 0.0;
            cs.draft_updating = false;
            cs.well_header_center_y = 0.0;
            cs.reset_meter();
        }
        self.draft_text.setStringValue(&NSString::from_str(""));
        self.draft_tag.setHidden(true);
        self.draft_status.setHidden(true);
        self.draft_scroll.setHidden(true);
        self.draft_scroll.setHasVerticalScroller(false);
        self.draft_top_fade.setHidden(true);
        self.timer_label.setHidden(true);
        self.compact_status_label.setHidden(true);
        self.warmup_label.setHidden(true);
        self.stop_button.setHidden(true);
        self.stop_button.setEnabled(false);
        self.cancel_button.setHidden(true);
        self.cancel_button.setEnabled(false);
        self.panel.setIgnoresMouseEvents(false);
        self.set_panel_alpha_if_changed(1.0);
        self.resize_panel_to(self.anchor, OVERLAY_WIDTH, FOOTER_HEIGHT, false);
        if self.present_on_screen {
            self.panel.orderOut(None);
        }
    }

    fn set_panel_alpha_if_changed(&mut self, alpha: f64) {
        if (alpha - self.last_panel_alpha).abs() > 0.002 {
            self.panel.setAlphaValue(alpha);
            self.last_panel_alpha = alpha;
        }
    }

    fn set_stop_alpha_if_changed(&mut self, alpha: f64) {
        if (alpha - self.last_stop_alpha).abs() > 0.002 {
            self.stop_button.setAlphaValue(alpha);
            self.last_stop_alpha = alpha;
        }
    }

    fn show_warmup_for_mode(&self, mode: FooterVisualMode) -> bool {
        self.warming_up
            && !self.motion.exiting
            && matches!(
                mode,
                FooterVisualMode::StartingShimmer
                    | FooterVisualMode::StartingSlowLabel
                    | FooterVisualMode::RecordingLive
            )
    }

    fn sync_controls_for_mode(&mut self, force: bool) {
        let mode = self.motion.footer_mode();
        let show_warmup = self.show_warmup_for_mode(mode);
        {
            let mut cs = self.canvas.ivars().borrow_mut();
            cs.footer_mode = mode;
            cs.warming_up = show_warmup;
            cs.shimmer_pos = self.motion.shimmer_pos;
        }
        if !force && mode == self.last_footer_mode && show_warmup == self.last_warming_up {
            self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
            return;
        }
        self.last_footer_mode = mode;
        self.last_warming_up = show_warmup;
        self.warmup_label.setHidden(!show_warmup);
        let interactive = !self.motion.exiting;

        match mode {
            FooterVisualMode::StartingShimmer => {
                self.timer_label.setHidden(false);
                self.timer_label.setTextColor(Some(&self.palette.ink_muted));
                self.compact_status_label.setHidden(true);
                self.stop_button.setHidden(false);
                self.stop_button.setEnabled(false);
                self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
                self.cancel_button.setHidden(false);
                self.cancel_button.setEnabled(interactive);
            }
            FooterVisualMode::StartingSlowLabel => {
                self.timer_label.setHidden(true);
                self.compact_status_label.setHidden(false);
                self.compact_status_label.setFrame(NSRect::new(
                    NSPoint::new(34.0, 13.0),
                    NSSize::new(106.0, 19.0),
                ));
                self.compact_status_label
                    .setStringValue(&NSString::from_str("Opening mic…"));
                self.compact_status_label
                    .setTextColor(Some(&self.palette.ink_secondary));
                self.stop_button.setHidden(false);
                self.stop_button.setEnabled(false);
                self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
                self.cancel_button.setHidden(false);
                self.cancel_button.setEnabled(interactive);
            }
            FooterVisualMode::RecordingLive => {
                self.timer_label.setHidden(false);
                self.timer_label
                    .setTextColor(Some(&self.palette.ink_secondary));
                self.compact_status_label.setHidden(true);
                self.stop_button.setHidden(false);
                self.stop_button.setEnabled(interactive);
                self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
                self.cancel_button.setHidden(false);
                self.cancel_button.setEnabled(interactive);
            }
            FooterVisualMode::CalmHold => {
                self.timer_label.setHidden(false);
                self.timer_label.setTextColor(Some(&self.palette.ink_muted));
                self.compact_status_label.setHidden(true);
                self.stop_button.setHidden(false);
                self.stop_button.setEnabled(false);
                self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
                self.cancel_button.setHidden(false);
                self.cancel_button.setEnabled(interactive);
            }
            FooterVisualMode::SlowTranscribing => {
                self.timer_label.setHidden(true);
                self.compact_status_label.setHidden(false);
                self.compact_status_label.setFrame(NSRect::new(
                    NSPoint::new(40.0, 13.0),
                    NSSize::new(126.0, 19.0),
                ));
                self.compact_status_label
                    .setStringValue(&NSString::from_str("Transcribing…"));
                self.compact_status_label
                    .setTextColor(Some(&self.palette.ink_primary));
                self.stop_button.setHidden(true);
                self.stop_button.setEnabled(false);
                self.cancel_button.setHidden(false);
                self.cancel_button.setEnabled(interactive);
            }
            FooterVisualMode::Hidden => {
                self.timer_label.setHidden(true);
                self.compact_status_label.setHidden(true);
                self.stop_button.setHidden(true);
                self.stop_button.setEnabled(false);
                self.cancel_button.setHidden(true);
                self.cancel_button.setEnabled(false);
            }
        }
    }

    fn update_recording_draft_content(&mut self, text: &str, draft_changed: bool) {
        if text.is_empty() {
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_layout = compute_overlay_layout(false, 0.0);
            self.motion
                .set_recording_draft(false, FOOTER_HEIGHT, draft_changed);
            return;
        }

        let shown = self.draft_text.visibleRect();
        let follow = !self.draft_scroll.hasVerticalScroller()
            || if self.draft_text.isFlipped() {
                shown.origin.y + shown.size.height >= self.draft_text.frame().size.height - 2.0
            } else {
                shown.origin.y <= 2.0
            };

        let styled = styled_draft_string(text, &self.draft_font, &self.palette.ink_primary);
        self.draft_text.setAttributedStringValue(&styled);

        let text_x = WELL_INSET + WELL_PAD_X;
        let col_w = OVERLAY_WIDTH - text_x * 2.0;
        let measured_h = measure_wrapping_height(&self.draft_text, col_w);
        let layout = compute_overlay_layout(true, measured_h);
        self.draft_layout = layout;
        self.motion
            .set_recording_draft(true, layout.total_height, draft_changed);

        self.draft_scroll
            .setHasVerticalScroller(layout.needs_scroll);
        let content = self.draft_scroll.contentSize();
        let content_w = if content.width > 1.0 {
            content.width
        } else {
            col_w
        };
        let doc_h = if layout.needs_scroll && (content_w - col_w).abs() > 0.5 {
            (measure_wrapping_height(&self.draft_text, content_w).ceil() + 2.0)
                .max(layout.visible_text_height)
        } else {
            layout.full_text_height.max(layout.visible_text_height)
        };
        self.draft_text.setFrame(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(content_w, doc_h),
        ));

        if follow || !layout.needs_scroll {
            let target_y = if self.draft_text.isFlipped() {
                (doc_h - content.height).max(0.0)
            } else {
                0.0
            };
            self.draft_text.scrollPoint(NSPoint::new(0.0, target_y));
        }
    }

    fn sync_draft_subviews(&mut self) {
        let h = self.motion.current_height;
        let da = self.motion.draft_reveal_alpha.clamp(0.0, 1.0);
        if !self.motion.has_draft_well || h <= FOOTER_HEIGHT + WELL_INSET + 2.0 || da <= 0.01 {
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.has_draft = false;
                cs.draft_reveal_alpha = 0.0;
                cs.draft_updating = false;
                cs.well_header_center_y = 0.0;
            }
            self.draft_tag.setHidden(true);
            self.draft_status.setHidden(true);
            self.draft_scroll.setHidden(true);
            self.draft_top_fade.setHidden(true);
            self.last_draft_updating = None;
            return;
        }

        let text_x = WELL_INSET + WELL_PAD_X;
        let col_w = OVERLAY_WIDTH - text_x * 2.0;
        let header_y = h - WELL_INSET - WELL_TOP_PAD - DRAFT_HEADER_HEIGHT;
        let show_header = header_y >= FOOTER_HEIGHT + 4.0;
        let show_live_status =
            show_header && self.motion.phase == OverlayPhase::Recording && !self.motion.exiting;
        let updating = show_live_status && self.motion.updating_remaining > 0.0;

        {
            let mut cs = self.canvas.ivars().borrow_mut();
            cs.has_draft = true;
            cs.draft_reveal_alpha = da;
            cs.draft_updating = updating;
            cs.well_header_center_y = if show_header {
                header_y + DRAFT_HEADER_HEIGHT * 0.5 + 0.5
            } else {
                0.0
            };
        }

        self.draft_tag.setHidden(!show_header);
        if show_header {
            self.draft_tag.setAlphaValue(da);
            self.draft_tag.setFrame(NSRect::new(
                NSPoint::new(text_x, header_y),
                NSSize::new(110.0, DRAFT_HEADER_HEIGHT),
            ));
        }

        self.draft_status.setHidden(!show_live_status);
        if show_live_status {
            self.draft_status.setAlphaValue(da);
            let label_w = if updating {
                STATUS_UPDATING_LABEL_WIDTH
            } else {
                STATUS_LISTENING_LABEL_WIDTH
            };
            if self.last_draft_updating != Some(updating) {
                let label = if updating {
                    "Updating"
                } else {
                    "Listening · Right ⌥"
                };
                self.draft_status.setStringValue(&NSString::from_str(label));
                self.last_draft_updating = Some(updating);
            }
            self.draft_status.setFrame(NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - WELL_INSET - WELL_PAD_X - label_w, header_y),
                NSSize::new(label_w, DRAFT_HEADER_HEIGHT),
            ));
        } else {
            self.last_draft_updating = None;
        }

        let scroll_bottom = FOOTER_HEIGHT + WELL_BOTTOM_PAD;
        let avail_h = (header_y - DRAFT_HEADER_GAP - scroll_bottom)
            .max(0.0)
            .min(self.draft_layout.visible_text_height);
        if avail_h >= 6.0 {
            self.draft_scroll.setHidden(false);
            self.draft_scroll.setAlphaValue(da);
            self.draft_scroll.setFrame(NSRect::new(
                NSPoint::new(text_x, scroll_bottom),
                NSSize::new(col_w, avail_h),
            ));
            let show_fade = self.draft_layout.needs_scroll && avail_h >= TOP_FADE_HEIGHT + 4.0;
            self.draft_top_fade.setHidden(!show_fade);
            if show_fade {
                self.draft_top_fade.setAlphaValue(da);
                self.draft_top_fade.setFrame(NSRect::new(
                    NSPoint::new(text_x, scroll_bottom + avail_h - TOP_FADE_HEIGHT),
                    NSSize::new(col_w, TOP_FADE_HEIGHT),
                ));
                self.draft_top_fade.setNeedsDisplay(true);
            }
        } else {
            self.draft_scroll.setHidden(true);
            self.draft_top_fade.setHidden(true);
        }
    }

    fn apply_panel_frame_and_alpha(&mut self, force_reposition: bool) {
        let width = OVERLAY_WIDTH;
        let height = self.motion.current_height;
        let base_origin = overlay_panel_origin(self.anchor, width);
        let origin = NSPoint::new(base_origin.x, base_origin.y + self.motion.panel_y_offset());
        self.resize_panel_to(origin, width, height, force_reposition);
        self.set_panel_alpha_if_changed(self.motion.panel_alpha());
        self.set_stop_alpha_if_changed(self.motion.current_stop_alpha);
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
        self.stop_button.setFrame(NSRect::new(
            NSPoint::new(width - 110.0, 9.0),
            NSSize::new(68.0, 28.0),
        ));
        self.cancel_button.setFrame(NSRect::new(
            NSPoint::new(width - 36.0, 9.0),
            NSSize::new(28.0, 28.0),
        ));
    }

    /// Capture the current rendered overlay canvas directly to a PNG file.
    pub fn snapshot_png(&self, path: &Path) -> Result<()> {
        self.canvas.display();
        let bounds = self.canvas.bounds();
        let bitmap = self
            .canvas
            .bitmapImageRepForCachingDisplayInRect(bounds)
            .context("create overlay bitmap image rep")?;
        self.canvas
            .cacheDisplayInRect_toBitmapImageRep(bounds, &bitmap);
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

/// Render an offscreen visual verification suite covering every unified 464 pt overlay state
/// without touching any live daemon or screen.
pub fn render_overlay_preview_suite(
    output_dir: &Path,
    mtm: MainThreadMarker,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(output_dir)?;
    let mut overlay = OverlayController::new_offscreen(mtm);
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

    // 0a. Starting (< 250 ms): unified 464 pt dock with non-red cobalt shimmer & dimmed Stop
    overlay.apply(&OverlaySnapshot::from_state(Activity::Starting, true, ""));
    for _ in 0..4 {
        let _ = overlay.tick_with_dt(0.025, Duration::ZERO, 0.0);
    }
    let p0 = output_dir.join("00-starting-shimmer.png");
    overlay.snapshot_png(&p0)?;
    outputs.push(p0);

    // 0a-cold. Starting while cold engine is loading: calm muted "Warming up…" cue
    overlay.apply(&OverlaySnapshot::from_state_with_warmup(
        Activity::Starting,
        true,
        "",
        true,
    ));
    let p0_warm = output_dir.join("00a-starting-warming-up.png");
    overlay.snapshot_png(&p0_warm)?;
    outputs.push(p0_warm);

    // 0b. Slow mic (> 250 ms): in-place "Opening mic…" label inside the exact same 464 pt dock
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

    // 1b. Fresh recording while cold engine is still warming up (live red mic dot + waveform + "Warming up…")
    overlay.apply(&OverlaySnapshot::from_state_with_warmup(
        Activity::Recording,
        true,
        "",
        true,
    ));
    let _ = overlay.tick_with_dt(0.033, Duration::from_millis(1400), 0.042);
    let p1_warm = output_dir.join("02a-recording-warming-up.png");
    overlay.snapshot_png(&p1_warm)?;
    outputs.push(p1_warm);

    // 2. Single-line draft expanding smoothly upwards (active "Updating" dot-matrix)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Move the design review to Tuesday morning.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(3200), 9, 10);
    let p2 = output_dir.join("03-draft-single-line.png");
    overlay.snapshot_png(&p2)?;
    outputs.push(p2);

    // 3. Multi-line draft wrapping upwards (active "Updating" dot-matrix)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Right off the bat, I can see that the preview panel is wrapping cleanly and expanding upwards instead of hiding words off the right edge.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(7800), 17, 12);
    let p3 = output_dir.join("04-draft-multiline.png");
    overlay.snapshot_png(&p3)?;
    outputs.push(p3);

    // 4. Long utterance exceeding max sheet height (settled "Listening · Right ⌥" + top fade scrim)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "When someone dictates a longer paragraph across ten or twelve seconds, the live draft sheet should grow smoothly upwards from the bottom controls without ever jumping around or stealing keyboard focus from the editor underneath. Once the transcript reaches the maximum comfortable height on screen, the draft pane stays capped, enables a vertical scrollbar so earlier phrases remain reachable, and automatically follows the stream so the newest spoken words always stay clearly visible right at the bottom. Even after another full sentence of technical notes about CoreAudio ring buffers, Metal kernel fusions, and twenty-millisecond paste delivery, the tail stays anchored here at the very end.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(14600), 29, 45);
    let p4 = output_dir.join("05-draft-long-scrolled.png");
    overlay.snapshot_png(&p4)?;
    outputs.push(p4);

    // 5a. Stop calm hold (< 120 ms): red dot & "Listening" off immediately, card holds steady
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Transcribing,
        true,
        "ignored while transcribing",
    ));
    let _ = overlay.tick_with_dt(0.025, Duration::from_millis(14600), 0.0);
    let p5a = output_dir.join("06-stop-calm-hold.png");
    overlay.snapshot_png(&p5a)?;
    outputs.push(p5a);

    // 5b. Slow transcribing (>= 120 ms): in-place "Transcribing…" inside unified 464 pt dock
    for _ in 0..16 {
        let _ = overlay.tick_with_dt(0.030, Duration::from_millis(14600), 0.0);
    }
    let p5b = output_dir.join("07-transcribing-slow.png");
    overlay.snapshot_png(&p5b)?;
    outputs.push(p5b);

    Ok(outputs)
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
        .unwrap_or(MIN_DRAFT_TEXT_HEIGHT)
}

fn centered_bottom_origin(mtm: MainThreadMarker) -> NSPoint {
    let cursor = NSEvent::mouseLocation();
    let screens: Vec<(NSRect, NSRect)> = NSScreen::screens(mtm)
        .iter()
        .map(|s| (s.frame(), s.visibleFrame()))
        .collect();
    let main_visible = NSScreen::mainScreen(mtm).map(|s| s.visibleFrame());
    if let Some(vf) = select_display_visible_frame(cursor, &screens, main_visible) {
        anchor_for_visible_frame(vf)
    } else {
        NSPoint::new(200.0, 80.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn overlay_layout_grows_upwards_and_clamps_long_drafts() {
        let empty = compute_overlay_layout(false, 0.0);
        assert_eq!(empty.total_height, FOOTER_HEIGHT);
        assert!(!empty.needs_scroll);

        let single = compute_overlay_layout(true, 19.0);
        assert!(single.total_height > FOOTER_HEIGHT);
        assert!(!single.needs_scroll);

        let multi = compute_overlay_layout(true, 62.0);
        assert!(multi.total_height > single.total_height);
        assert!(!multi.needs_scroll);

        let long = compute_overlay_layout(true, 340.0);
        assert!(long.needs_scroll);
        assert_eq!(long.visible_text_height, MAX_DRAFT_TEXT_HEIGHT);
        assert_eq!(
            long.total_height,
            FOOTER_HEIGHT + DRAFT_CHROME_HEIGHT + MAX_DRAFT_TEXT_HEIGHT
        );
        assert!(long.full_text_height > MAX_DRAFT_TEXT_HEIGHT);
    }

    #[test]
    fn overlay_width_is_unified_across_all_phases() {
        assert_eq!(overlay_panel_width(OverlayPhase::Starting), OVERLAY_WIDTH);
        assert_eq!(overlay_panel_width(OverlayPhase::Recording), OVERLAY_WIDTH);
        assert_eq!(
            overlay_panel_width(OverlayPhase::Transcribing),
            OVERLAY_WIDTH
        );
        assert_eq!(overlay_panel_width(OverlayPhase::Hidden), OVERLAY_WIDTH);

        let anchor = NSPoint::new(300.0, 36.0);
        let origin = overlay_panel_origin(anchor, OVERLAY_WIDTH);
        assert_eq!(origin, anchor);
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
    fn overlay_motion_clean_dissolve_fast_dictation_lifecycle() {
        let mut m = OverlayMotion::new(false);
        assert!(!m.is_panel_visible());
        assert_eq!(m.tick_interval(), None);
        assert!(!m.red_mic_visible());

        // Start: opens at 464 pt, glides up from -6 pt with alpha 0 -> 1 over 110 ms, red dot OFF.
        m.begin_visible(OverlayPhase::Starting, false, false);
        assert!(m.is_panel_visible());
        assert_eq!(m.footer_mode(), FooterVisualMode::StartingShimmer);
        assert!(!m.red_mic_visible());
        assert_eq!(m.panel_alpha(), 0.0);
        assert_eq!(m.panel_y_offset(), ENTER_SLIDE_OFFSET);
        assert_eq!(
            m.tick_interval(),
            Some(Duration::from_millis(TICK_TRANSITION_MS))
        );

        // Advance 120 ms (typical mic open time): entrance complete, still < 250 ms slow-mic label.
        for _ in 0..6 {
            assert!(!m.advance(0.020));
        }
        assert_eq!(m.footer_mode(), FooterVisualMode::StartingShimmer);
        assert!(!m.red_mic_visible());
        assert!((m.panel_alpha() - 1.0).abs() < 1e-6);
        assert!(m.panel_y_offset().abs() < 1e-6);

        // Mic opens -> Recording: red dot turns ON immediately with zero geometry jump.
        m.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, false);
        assert_eq!(m.footer_mode(), FooterVisualMode::RecordingLive);
        assert!(m.red_mic_visible());

        // Draft arrives -> height eases smoothly upward instead of snapping in 1 frame.
        m.set_recording_draft(true, 115.0, true);
        assert_eq!(m.current_height, FOOTER_HEIGHT);
        assert_eq!(m.target_height, 115.0);
        assert!(m.updating_remaining > 1.0);
        assert!(!m.advance(0.020));
        assert!(m.current_height > FOOTER_HEIGHT + 10.0);
        assert!(m.current_height < 115.0);
        for _ in 0..20 {
            assert!(!m.advance(0.020));
        }
        assert_eq!(m.current_height, 115.0);
        assert!((m.draft_reveal_alpha - 1.0).abs() < 1e-6);

        // Stop -> fast 25 ms Transcribing: red dot OFF immediately, card holds calm (no Transcribing flash).
        m.transition_visible_phase(OverlayPhase::Recording, OverlayPhase::Transcribing, false);
        assert!(!m.red_mic_visible());
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        assert_eq!(m.updating_remaining, 0.0);
        assert_eq!(m.target_height, 115.0);
        assert!(!m.advance(0.025));
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        assert_eq!(m.current_height, 115.0);

        // Paste dispatched at +25 ms -> Hidden triggers 120 ms Clean Dissolve (alpha 1->0, -4 pt settle).
        assert!(m.begin_exit(false));
        assert!(m.exiting);
        assert!(m.is_panel_visible());
        assert!(!m.red_mic_visible());
        assert_eq!(
            m.tick_interval(),
            Some(Duration::from_millis(TICK_TRANSITION_MS))
        );

        // Halfway through dissolve (60 ms): fading & gently settling downward.
        assert!(!m.advance(0.060));
        assert!(m.panel_alpha() > 0.05 && m.panel_alpha() < 0.35);
        assert!(m.panel_y_offset() < -2.0 && m.panel_y_offset() > EXIT_SLIDE_OFFSET);

        // Remaining 60 ms completes exit and returns to 0% idle CPU.
        assert!(m.advance(0.060));
        assert!(!m.exiting);
        assert!(!m.is_panel_visible());
        assert_eq!(m.tick_interval(), None);
        assert_eq!(m.current_height, FOOTER_HEIGHT);
    }

    #[test]
    fn overlay_motion_slow_mic_and_slow_transcribing_show_in_place_labels() {
        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Starting, false, false);
        for _ in 0..10 {
            assert!(!m.advance(0.030));
        }
        assert_eq!(m.footer_mode(), FooterVisualMode::StartingSlowLabel);
        assert!(!m.red_mic_visible());

        // Move to Recording with draft, settle height, then Stop and wait >= 120 ms.
        m.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, false);
        m.set_recording_draft(true, 115.0, true);
        for _ in 0..20 {
            assert!(!m.advance(0.025));
        }
        assert_eq!(m.current_height, 115.0);

        m.transition_visible_phase(OverlayPhase::Recording, OverlayPhase::Transcribing, false);
        assert_eq!(m.footer_mode(), FooterVisualMode::CalmHold);
        for _ in 0..5 {
            assert!(!m.advance(0.030));
        }
        // Past 120 ms: switches to SlowTranscribing and smoothly collapses draft back to FOOTER_HEIGHT.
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
        m.set_recording_draft(true, 115.0, true);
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
        assert!((m.panel_alpha() - mid_alpha).abs() < 1e-6);

        // Reduce Motion: zero vertical glide, snapped height, clean opacity fade only.
        let mut rm = OverlayMotion::new(true);
        rm.begin_visible(OverlayPhase::Starting, false, true);
        assert_eq!(rm.panel_y_offset(), 0.0);
        assert_eq!(rm.panel_alpha(), 0.0);
        rm.advance(0.055);
        assert_eq!(rm.panel_y_offset(), 0.0);
        assert!(rm.panel_alpha() > 0.5);
        rm.transition_visible_phase(OverlayPhase::Starting, OverlayPhase::Recording, true);
        rm.set_recording_draft(true, 115.0, true);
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
        assert_eq!(format_elapsed(Duration::from_millis(0)), "0.0s");
        assert_eq!(format_elapsed(Duration::from_millis(7840)), "7.8s");
        assert_eq!(format_elapsed(Duration::from_secs(64)), "1:04");

        assert_eq!(normalize_rms_level(0.0), 0.0);
        assert_eq!(normalize_rms_level(0.001), 0.0);
        assert!(normalize_rms_level(0.03) > 0.35);
        assert_eq!(normalize_rms_level(1.0), 1.0);
        assert_eq!(normalize_rms_level(f32::NAN), 0.0);
    }

    #[test]
    fn tray_icon_cache_reuses_fixed_status_icons_across_transitions() {
        let mut cache = TrayIconCache::new();
        let colors = [
            [156, 163, 175], // idle
            [130, 155, 235], // starting
            [235, 68, 60],   // recording
            [242, 169, 44],  // transcribing
            [56, 198, 122],  // warm
        ];
        // Simulate 10 full dictation cycles across all 5 status colors.
        for _ in 0..10 {
            for color in colors {
                let _ = cache.get_or_build(color);
            }
        }
        assert_eq!(cache.builds, 5, "must build each fixed dot icon only once");
        assert_eq!(cache.entries.len(), 5);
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
    fn canvas_dirty_region_classifier_skips_draft_well_on_footer_only_ticks() {
        let tall = 140.0;
        let footer_dirty = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT),
        );
        assert_eq!(
            classify_canvas_dirty_regions(footer_dirty, tall),
            (true, false)
        );

        let header_dirty = NSRect::new(
            NSPoint::new(WELL_INSET, 110.0),
            NSSize::new(OVERLAY_WIDTH - WELL_INSET * 2.0, 19.0),
        );
        assert_eq!(
            classify_canvas_dirty_regions(header_dirty, tall),
            (false, true)
        );

        let full_dirty = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(OVERLAY_WIDTH, tall));
        assert_eq!(
            classify_canvas_dirty_regions(full_dirty, tall),
            (true, true)
        );
    }

    #[test]
    fn prerendered_glow_and_top_fade_sprites_preserve_expected_alpha_profiles() {
        let w = OVERLAY_WIDTH as usize;
        let h = FOOTER_HEIGHT as usize;
        let glow = render_horizon_glow_rgba(w, h);
        assert_eq!(glow.len(), w * h * 4);
        // Bottom row near center_x (0.44 * w) is brightest; top-right corner is transparent.
        let bottom_center_a = glow[((h - 1) * w + (w * 44 / 100)) * 4 + 3];
        let top_corner_a = glow[(w - 1) * 4 + 3];
        assert!(
            bottom_center_a > 20,
            "expected visible bottom glow, got {bottom_center_a}"
        );
        assert_eq!(top_corner_a, 0);

        let fade = render_top_fade_rgba(48);
        assert_eq!(fade.len(), 48 * 4);
        let top_a = fade[3];
        let mid_a = fade[24 * 4 + 3];
        let bot_a = fade[47 * 4 + 3];
        assert_eq!(top_a, 255);
        assert!(top_a > mid_a && mid_a > bot_a);
        assert!(bot_a < 10);
    }

    #[test]
    fn steady_recording_tick_cadence_is_capped_to_25_fps() {
        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Recording, false, false);
        // Settle entrance glide.
        for _ in 0..10 {
            m.advance(0.020);
        }
        assert_eq!(m.tick_interval(), Some(Duration::from_millis(40)));
    }

    #[test]
    fn overlay_snapshot_warming_up_clears_on_model_loaded_or_first_draft() {
        // Cold engine in Starting & Recording shows warming_up cue.
        let cold_start =
            OverlaySnapshot::from_state_with_warmup(Activity::Starting, true, "", true);
        assert!(cold_start.warming_up);
        assert_eq!(cold_start.phase, OverlayPhase::Starting);

        let cold_rec = OverlaySnapshot::from_state_with_warmup(Activity::Recording, true, "", true);
        assert!(cold_rec.warming_up);
        assert_eq!(cold_rec.status_label, "Warming up…");
        assert_eq!(cold_rec.display_text(), "Warming up…");

        // ModelLoaded arrives while still recording with no draft -> clears warming_up with repaint.
        let warm_rec =
            OverlaySnapshot::from_state_with_warmup(Activity::Recording, true, "", false);
        assert!(!warm_rec.warming_up);
        assert_eq!(warm_rec.status_label, "Recording");
        let diff_loaded = OverlayDiff::compute(Some(&cold_rec), &warm_rec);
        assert!(!diff_loaded.visibility_changed);
        assert!(diff_loaded.content_changed);
        assert!(diff_loaded.needs_repaint());

        // First non-empty draft clears warming_up immediately even if engine flag hasn't flipped yet.
        let first_draft =
            OverlaySnapshot::from_state_with_warmup(Activity::Recording, true, "Hello world", true);
        assert!(!first_draft.warming_up);
        assert_eq!(first_draft.draft_text, "Hello world");
        assert_eq!(first_draft.status_label, "Recording");
        assert!(OverlayDiff::compute(Some(&cold_rec), &first_draft).content_changed);

        // Even with drafts hidden, a non-empty draft clears warming_up.
        let hidden_draft = OverlaySnapshot::from_state_with_warmup(
            Activity::Recording,
            false,
            "Hello world",
            true,
        );
        assert!(!hidden_draft.warming_up);
        assert_eq!(hidden_draft.draft_text, "");

        // Transcribing and Idle never show warming_up.
        assert!(
            !OverlaySnapshot::from_state_with_warmup(Activity::Transcribing, true, "", true)
                .warming_up
        );
        assert!(
            !OverlaySnapshot::from_state_with_warmup(Activity::Idle, true, "", true).warming_up
        );
    }

    #[test]
    fn draft_reveal_completes_in_60ms_and_snaps_under_reduce_motion() {
        assert!((DRAFT_REVEAL_SECS - 0.060).abs() < 1e-9);

        let mut m = OverlayMotion::new(false);
        m.begin_visible(OverlayPhase::Recording, false, false);
        for _ in 0..8 {
            m.advance(0.020);
        }
        m.set_recording_draft(true, 115.0, true);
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
        rm.set_recording_draft(true, 115.0, true);
        assert_eq!(rm.draft_reveal_alpha, 1.0);
    }
}
