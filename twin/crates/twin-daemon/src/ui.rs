//! Minimal diffed menu bar status item (`Nemo Twin`) and non-activating recording/draft overlay.
//!
//! Zero un-diffed per-event rebuilds and zero idle timers:
//! - `MenuSnapshot` / `MenuDiff` mutates individual menu items ONLY when their value changes.
//! - `OverlaySnapshot` / `OverlayDiff` updates layout and draft content ONLY when phase or
//!   visible draft text actually changes.
//! - `OverlayController::tick` animates the live waveform, elapsed timer, and transcribing
//!   spinner ONLY while active (`Recording` / `Transcribing`); when `Idle`, the event loop
//!   sleeps indefinitely in `ControlFlow::Wait` (zero wakeups).
//! - The overlay is bottom-anchored (`anchor_y` fixed) and grows strictly upwards as multi-line
//!   drafts wrap, capping height and auto-scrolling to the newest words when a long utterance
//!   exceeds the maximum sheet height.
//! - The overlay is `NonactivatingPanel` (`canBecomeKeyWindow() == false`) so keyboard focus
//!   stays in the user's editor throughout recording and delivery.

use crate::state::Activity;
use anyhow::{Context, Result};
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSBackingStoreType, NSBezierPath, NSBitmapImageFileType, NSButton,
    NSButtonType, NSCellImagePosition, NSColor, NSEvent, NSFont, NSFontAttributeName,
    NSFontWeightMedium, NSFontWeightSemibold, NSForegroundColorAttributeName, NSGraphicsContext,
    NSLineBreakMode, NSLineCapStyle, NSMutableParagraphStyle, NSPanel,
    NSParagraphStyleAttributeName, NSPopUpMenuWindowLevel, NSScreen, NSScrollView, NSTextAlignment,
    NSTextField, NSView, NSWindowCollectionBehavior, NSWindowStyleMask, NSWorkspace,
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
    time::Duration,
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
            "Nemo Twin"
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

pub struct TrayController {
    tray: TrayIcon,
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
            .with_tooltip(app_name)
            .with_icon(build_dot_icon(initial.icon_rgb()))
            .with_menu(Box::new(menu))
            .build()?;

        Ok(Self {
            tray,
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
            let _ = self.tray.set_icon(Some(build_dot_icon(next.icon_rgb())));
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
pub const TRANSCRIBING_WIDTH: f64 = 210.0;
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
const UPDATING_HOLD_TICKS: u8 = 20; // ~660 ms at 30 fps before settling to "Listening"
const STATUS_UPDATING_LABEL_WIDTH: f64 = 56.0;
const STATUS_LISTENING_LABEL_WIDTH: f64 = 126.0;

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
pub fn overlay_panel_width(phase: OverlayPhase) -> f64 {
    match phase {
        OverlayPhase::Starting | OverlayPhase::Transcribing => TRANSCRIBING_WIDTH,
        OverlayPhase::Hidden | OverlayPhase::Recording => OVERLAY_WIDTH,
    }
}

/// Center `width` horizontally on the same screen axis as `anchor` (computed for `OVERLAY_WIDTH`),
/// preserving the fixed bottom `anchor.y`.
pub fn overlay_panel_origin(anchor: NSPoint, width: f64) -> NSPoint {
    NSPoint::new(anchor.x + (OVERLAY_WIDTH - width) * 0.5, anchor.y)
}

/// Decide whether the physical `NSPanel` frame must be updated via `setFrame_display`.
///
/// Always returns `true` when `force_reposition` is set (every `Hidden -> Visible` transition),
/// when no physical frame has been applied yet (`current_origin.is_none()`), or when either
/// the target origin or size differs from the last applied frame.
pub fn needs_panel_frame_update(
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    next_origin: NSPoint,
    next_width: f64,
    next_height: f64,
    force_reposition: bool,
) -> bool {
    if force_reposition {
        return true;
    }
    let Some(cur) = current_origin else {
        return true;
    };
    (cur.x - next_origin.x).abs() >= 0.5
        || (cur.y - next_origin.y).abs() >= 0.5
        || (current_width - next_width).abs() >= 0.5
        || (current_height - next_height).abs() >= 0.5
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
}

impl OverlaySnapshot {
    pub fn from_state(activity: Activity, drafts_enabled: bool, latest_draft: &str) -> Self {
        match activity {
            // Show compact non-red capsule immediately while CoreAudio opens the mic (180-337 ms)
            // so short dictations and quick stops never appear invisible. Per dictation-spec.md,
            // the red live-recording indicator stays off until `Activity::Recording` begins.
            Activity::Starting => Self {
                phase: OverlayPhase::Starting,
                status_label: "Opening mic…",
                draft_text: String::new(),
            },
            Activity::Recording => Self {
                phase: OverlayPhase::Recording,
                status_label: "Recording",
                draft_text: if drafts_enabled {
                    latest_draft.trim().to_owned()
                } else {
                    String::new()
                },
            },
            // Per dictation-spec.md: clear draft and show Transcribing while work remains.
            Activity::Transcribing => Self {
                phase: OverlayPhase::Transcribing,
                status_label: "Transcribing…",
                draft_text: String::new(),
            },
            Activity::Idle | Activity::Canceling => Self {
                phase: OverlayPhase::Hidden,
                status_label: "",
                draft_text: String::new(),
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

/// Fixed Antigravity cool-obsidian palette tokens for Nemo's live draft overlay.
mod palette {
    use super::srgb;
    use objc2::rc::Retained;
    use objc2_app_kit::NSColor;

    pub fn outer_frame() -> Retained<NSColor> {
        srgb(0.067, 0.067, 0.078, 1.0) // #111114
    }
    pub fn outer_border() -> Retained<NSColor> {
        srgb(0.141, 0.141, 0.165, 1.0) // #24242A
    }
    pub fn draft_well(alpha: f64) -> Retained<NSColor> {
        srgb(0.027, 0.027, 0.031, alpha) // #070708
    }
    pub fn well_border() -> Retained<NSColor> {
        srgb(0.114, 0.114, 0.118, 1.0) // #1D1D1E
    }
    pub fn divider() -> Retained<NSColor> {
        srgb(0.133, 0.133, 0.149, 1.0) // #222226
    }
    pub fn ink_primary() -> Retained<NSColor> {
        srgb(1.0, 1.0, 1.0, 1.0) // #FFFFFF
    }
    pub fn ink_secondary() -> Retained<NSColor> {
        srgb(0.737, 0.741, 0.773, 1.0) // #BCBDC5
    }
    pub fn ink_muted() -> Retained<NSColor> {
        srgb(0.529, 0.533, 0.561, 1.0) // #87888F
    }
    pub fn cobalt(alpha: f64) -> Retained<NSColor> {
        srgb(0.255, 0.439, 0.863, alpha) // #4170DC
    }
    pub fn cobalt_soft(alpha: f64) -> Retained<NSColor> {
        srgb(0.463, 0.620, 0.780, alpha) // #769EC7
    }
    pub fn wave_quiet(alpha: f64) -> Retained<NSColor> {
        srgb(0.196, 0.208, 0.243, alpha) // #32353E
    }
    pub fn stop_coral(highlighted: bool) -> Retained<NSColor> {
        if highlighted {
            srgb(0.720, 0.188, 0.188, 1.0)
        } else {
            srgb(0.851, 0.231, 0.231, 1.0) // #D93B3B
        }
    }
    pub fn cancel_bg(highlighted: bool) -> Retained<NSColor> {
        if highlighted {
            srgb(0.173, 0.173, 0.200, 1.0) // #2C2C33
        } else {
            srgb(0.122, 0.122, 0.141, 1.0) // #1F1F24
        }
    }
    pub fn cancel_border() -> Retained<NSColor> {
        srgb(0.173, 0.173, 0.196, 1.0) // #2C2C32
    }
    pub fn mic_red(alpha: f64) -> Retained<NSColor> {
        srgb(0.937, 0.267, 0.267, alpha) // #EF4444
    }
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
fn draw_dot_matrix(origin_x: f64, center_y: f64, phase: f64, reduce_motion: bool) {
    const COLS: usize = 3;
    const ROWS: usize = 2;
    const DIAMETER: f64 = 2.4;
    const PITCH: f64 = 4.4;
    let base_y = center_y - PITCH * 0.5;
    for row in 0..ROWS {
        for col in 0..COLS {
            let idx = (row * COLS + col) as f64;
            let alpha = if reduce_motion {
                0.82
            } else {
                let wave = ((phase - idx * 0.65).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                0.24 + 0.76 * wave
            };
            let cx = origin_x + col as f64 * PITCH;
            let cy = base_y + (1 - row) as f64 * PITCH;
            palette::cobalt(alpha).setFill();
            NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                NSPoint::new(cx - DIAMETER * 0.5, cy - DIAMETER * 0.5),
                NSSize::new(DIAMETER, DIAMETER),
            ))
            .fill();
        }
    }
}

/// Draw the whisper-subtle bottom radial cobalt horizon sheen inside the footer dock.
fn draw_horizon_glow(w: f64, smoothed_rms: f64, reduce_motion: bool) {
    if reduce_motion {
        return;
    }
    let intensity = 0.55 + 0.45 * smoothed_rms.clamp(0.0, 1.0);
    let center_x = w * 0.44;
    let center_y = -10.0;
    const LAYERS: usize = 10;
    for i in 0..LAYERS {
        let frac = 1.0 - (i as f64 / LAYERS as f64);
        let rx = w * (0.14 + 0.30 * frac);
        let ry = 14.0 + 30.0 * frac;
        let alpha = (0.012 + 0.010 * (1.0 - frac)) * intensity;
        palette::cobalt(alpha).setFill();
        NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
            NSPoint::new(center_x - rx, center_y - ry),
            NSSize::new(rx * 2.0, ry * 2.0),
        ))
        .fill();
    }
}

struct PillButtonIvars {
    action: OverlayAction,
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
                    palette::stop_coral(highlighted).setFill();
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
                    palette::ink_primary().setFill();
                    glyph.fill();

                    unsafe {
                        let _: () = msg_send![super(self), drawRect: bounds];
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
                    palette::cancel_bg(highlighted).setFill();
                    circle.fill();
                    palette::cancel_border().setStroke();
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
                        palette::ink_primary()
                    } else {
                        palette::ink_secondary()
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
        on_action: Rc<dyn Fn(OverlayAction)>,
        mtm: MainThreadMarker,
    ) -> Retained<Self> {
        let btn = Self::alloc(mtm).set_ivars(PillButtonIvars { action, on_action });
        let btn: Retained<Self> = unsafe { msg_send![super(btn), initWithFrame: frame] };
        btn.setButtonType(NSButtonType::MomentaryPushIn);
        btn.setImagePosition(NSCellImagePosition::NoImage);
        btn.setBordered(false);
        match action {
            OverlayAction::Stop => {
                let font = NSFont::systemFontOfSize_weight(12.5, unsafe { NSFontWeightSemibold });
                let ink = palette::ink_primary();
                btn.setAttributedTitle(&styled_button_string("Stop", &font, &ink, 24.0));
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
    phase: OverlayPhase,
    levels: VecDeque<f32>,
    smoothed_rms: f64,
    pulse_phase: f64,
    dot_phase: f64,
    has_draft: bool,
    draft_updating: bool,
    well_header_center_y: f64,
    reduce_motion: bool,
}

impl CanvasState {
    fn new(reduce_motion: bool) -> Self {
        Self {
            phase: OverlayPhase::Hidden,
            levels: VecDeque::from(vec![0.0; WAVE_BARS]),
            smoothed_rms: 0.0,
            pulse_phase: 0.0,
            dot_phase: 0.0,
            has_draft: false,
            draft_updating: false,
            well_header_center_y: 0.0,
            reduce_motion,
        }
    }

    fn reset_meter(&mut self) {
        for v in &mut self.levels {
            *v = 0.0;
        }
        self.smoothed_rms = 0.0;
        self.pulse_phase = 0.0;
        self.dot_phase = 0.0;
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
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = RefCell<CanvasState>]
    struct OverlayCanvasView;

    unsafe impl NSObjectProtocol for OverlayCanvasView {}

    impl OverlayCanvasView {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            let bounds = self.bounds();
            let w = bounds.size.width;
            let h = bounds.size.height;
            let state = self.ivars().borrow();

            let is_card = state.has_draft && h > FOOTER_HEIGHT + 1.0;
            let outer_radius = if is_card {
                CORNER_RADIUS_CARD
            } else {
                CORNER_RADIUS_PILL
            };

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
            palette::outer_frame().setFill();
            outline.fill();

            // Whisper-subtle bottom cobalt horizon sheen across the stationary dock
            let glow_energy = match state.phase {
                OverlayPhase::Recording => state.smoothed_rms,
                OverlayPhase::Starting => 0.30,
                OverlayPhase::Transcribing => 0.45,
                OverlayPhase::Hidden => 0.0,
            };
            draw_horizon_glow(w, glow_energy, state.reduce_motion);

            // Recessed near-black draft well (#070708) inset inside the outer shell
            if is_card {
                let well_rect = NSRect::new(
                    NSPoint::new(WELL_INSET + 0.5, FOOTER_HEIGHT + 0.5),
                    NSSize::new(
                        (w - WELL_INSET * 2.0 - 1.0).max(0.0),
                        (h - FOOTER_HEIGHT - WELL_INSET - 1.0).max(0.0),
                    ),
                );
                let well_path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                    well_rect,
                    WELL_CORNER_RADIUS,
                    WELL_CORNER_RADIUS,
                );
                palette::draft_well(1.0).setFill();
                well_path.fill();
                palette::well_border().setStroke();
                well_path.setLineWidth(1.0);
                well_path.stroke();

                // Animated 3×2 cobalt dot-matrix next to "Updating" in the well header
                if state.draft_updating && state.well_header_center_y > FOOTER_HEIGHT {
                    let dots_x = w - WELL_INSET - WELL_PAD_X - STATUS_UPDATING_LABEL_WIDTH - 15.0;
                    draw_dot_matrix(
                        dots_x,
                        state.well_header_center_y,
                        state.dot_phase,
                        state.reduce_motion,
                    );
                }
            }
            NSGraphicsContext::restoreGraphicsState_class();

            // Crisp outer hairline rim (#24242A)
            palette::outer_border().setStroke();
            outline.setLineWidth(1.0);
            outline.stroke();

            let mid_y = FOOTER_HEIGHT * 0.5;
            match state.phase {
                OverlayPhase::Recording => {
                    // Glowing live-microphone indicator dot (#EF4444)
                    let pulse = if state.reduce_motion {
                        0.4
                    } else {
                        (state.pulse_phase.sin() * 0.5 + 0.5).clamp(0.0, 1.0)
                    };
                    let halo_r = 6.2 + 1.0 * pulse;
                    palette::mic_red(0.18 + 0.10 * pulse).setFill();
                    NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                        NSPoint::new(20.0 - halo_r, mid_y - halo_r),
                        NSSize::new(halo_r * 2.0, halo_r * 2.0),
                    ))
                    .fill();

                    let core_r = 3.6;
                    palette::mic_red(1.0).setFill();
                    NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                        NSPoint::new(20.0 - core_r, mid_y - core_r),
                        NSSize::new(core_r * 2.0, core_r * 2.0),
                    ))
                    .fill();

                    // Quiet slate-to-cobalt scrolling live waveform (x = 92..322)
                    let left = 92.0;
                    let right = w - 142.0;
                    let count = state.levels.len().max(2);
                    let step = (right - left) / (count - 1) as f64;
                    let bar_w = 2.4;
                    for (i, &level) in state.levels.iter().enumerate() {
                        let age = i as f64 / (count - 1) as f64;
                        let lv = f64::from(level);
                        let x = left + i as f64 * step;
                        let bar_h = 2.8 + 18.0 * lv;
                        let fill = if lv > 0.40 && age > 0.22 {
                            palette::cobalt((0.72 + 0.28 * age).min(1.0))
                        } else if lv > 0.18 && age > 0.58 {
                            palette::cobalt_soft((0.58 + 0.36 * age).min(1.0))
                        } else {
                            palette::wave_quiet((0.68 + 0.32 * age).min(1.0))
                        };
                        fill.setFill();
                        let rect = NSRect::new(
                            NSPoint::new(x - bar_w * 0.5, mid_y - bar_h * 0.5),
                            NSSize::new(bar_w, bar_h),
                        );
                        NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                            rect,
                            bar_w * 0.5,
                            bar_w * 0.5,
                        )
                        .fill();
                    }

                    // Hairline vertical separator between waveform and Stop/Cancel cluster
                    palette::divider().setFill();
                    NSBezierPath::fillRect(NSRect::new(
                        NSPoint::new(w - 122.0, mid_y - 9.0),
                        NSSize::new(1.0, 18.0),
                    ));
                }
                OverlayPhase::Starting | OverlayPhase::Transcribing => {
                    // Antigravity 3×2 animated cobalt dot-matrix (red mic dot stays strictly off)
                    draw_dot_matrix(20.0, mid_y, state.dot_phase, state.reduce_motion);
                }
                OverlayPhase::Hidden => {}
            }
        }
    }
);

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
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
            let w = bounds.size.width;
            let h = bounds.size.height;
            if h <= 0.0 || w <= 0.0 {
                return;
            }
            // Non-flipped AppKit coordinates: y = h is top edge (exact #070708 recessed well),
            // y = 0 is bottom edge (transparent into scrolling draft text).
            let steps = h.ceil().max(1.0) as usize;
            let slice_h = h / steps as f64;
            for i in 0..steps {
                let frac_from_top = i as f64 / steps as f64;
                let alpha = (1.0 - frac_from_top).powf(1.85);
                palette::draft_well(alpha).setFill();
                let y = h - (i as f64 + 1.0) * slice_h;
                NSBezierPath::fillRect(NSRect::new(
                    NSPoint::new(0.0, y),
                    NSSize::new(w, slice_h),
                ));
            }
        }
    }
);

/// Minimal diffed floating status/draft overlay panel (AppKit main thread only).
pub struct OverlayController {
    panel: Retained<OverlayNSPanel>,
    canvas: Retained<OverlayCanvasView>,
    draft_tag: Retained<NSTextField>,
    draft_status: Retained<NSTextField>,
    draft_scroll: Retained<NSScrollView>,
    draft_text: Retained<NSTextField>,
    draft_font: Retained<NSFont>,
    draft_top_fade: Retained<DraftTopFadeView>,
    timer_label: Retained<NSTextField>,
    compact_status_label: Retained<NSTextField>,
    stop_button: Retained<PillButton>,
    cancel_button: Retained<PillButton>,
    anchor: NSPoint,
    current_origin: Option<NSPoint>,
    current_width: f64,
    current_height: f64,
    updating_ticks: u8,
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
        let canvas =
            OverlayCanvasView::alloc(mtm).set_ivars(RefCell::new(CanvasState::new(reduce_motion)));
        let canvas: Retained<OverlayCanvasView> =
            unsafe { msg_send![super(canvas), initWithFrame: content_rect] };

        let meta_font = NSFont::systemFontOfSize_weight(11.5, unsafe { NSFontWeightMedium });
        let muted_ink = palette::ink_muted();

        // Quiet left micro-header inside the recessed draft well ("Live draft")
        let draft_tag = NSTextField::labelWithString(&NSString::from_str("Live draft"), mtm);
        draft_tag.setFont(Some(&meta_font));
        draft_tag.setTextColor(Some(&muted_ink));
        draft_tag.setHidden(true);
        canvas.addSubview(&draft_tag);

        // Right-aligned activity micro-status ("Updating" or "Listening · Right ⌥")
        let draft_status = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        draft_status.setFont(Some(&meta_font));
        draft_status.setTextColor(Some(&muted_ink));
        draft_status.setAlignment(NSTextAlignment::Right);
        draft_status.setHidden(true);
        canvas.addSubview(&draft_status);

        // Editorial 14 pt / 21 pt leading draft text inside transparent auto-scrolling NSScrollView
        let draft_font = NSFont::systemFontOfSize(14.0);
        let draft_text = NSTextField::wrappingLabelWithString(&NSString::from_str(""), mtm);
        draft_text.setMaximumNumberOfLines(0);
        draft_text.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
        draft_text.setFont(Some(&draft_font));
        draft_text.setTextColor(Some(&palette::ink_primary()));
        draft_text.setAccessibilityLabel(Some(&NSString::from_str("Live dictation draft")));

        let draft_scroll = NSScrollView::new(mtm);
        draft_scroll.setDrawsBackground(false);
        draft_scroll.setHasVerticalScroller(false);
        draft_scroll.setHasHorizontalScroller(false);
        draft_scroll.setDocumentView(Some(&draft_text));
        draft_scroll.setHidden(true);
        canvas.addSubview(&draft_scroll);

        // Seamless #070708 top-edge gradient scrim shown only when long drafts scroll upward
        let draft_top_fade = DraftTopFadeView::alloc(mtm).set_ivars(());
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
        timer_label.setTextColor(Some(&palette::ink_secondary()));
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
        compact_status_label.setTextColor(Some(&palette::ink_primary()));
        compact_status_label.setHidden(true);
        canvas.addSubview(&compact_status_label);

        // Stationary bottom-right controls (Voice Coral full-pill Stop + circular Cancel)
        let shared_cb: Rc<dyn Fn(OverlayAction)> = Rc::new(on_action);
        let stop_button = PillButton::new(
            OverlayAction::Stop,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 110.0, 9.0),
                NSSize::new(68.0, 28.0),
            ),
            Rc::clone(&shared_cb),
            mtm,
        );
        let cancel_button = PillButton::new(
            OverlayAction::Cancel,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 36.0, 9.0),
                NSSize::new(28.0, 28.0),
            ),
            shared_cb,
            mtm,
        );
        canvas.addSubview(&stop_button);
        canvas.addSubview(&cancel_button);
        panel.setContentView(Some(&canvas));

        Self {
            panel,
            canvas,
            draft_tag,
            draft_status,
            draft_scroll,
            draft_text,
            draft_font,
            draft_top_fade,
            timer_label,
            compact_status_label,
            stop_button,
            cancel_button,
            anchor,
            current_origin: None,
            current_width: OVERLAY_WIDTH,
            current_height: FOOTER_HEIGHT,
            updating_ticks: 0,
            last_elapsed_text: String::from("0.0s"),
            last: None,
            present_on_screen,
        }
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

        if next.phase == OverlayPhase::Hidden {
            self.updating_ticks = 0;
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.phase = OverlayPhase::Hidden;
                cs.has_draft = false;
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
            self.resize_panel(TRANSCRIBING_WIDTH, FOOTER_HEIGHT, false);
            if self.present_on_screen {
                self.panel.orderOut(None);
            }
        } else {
            let became_visible = diff.visibility_changed;
            if became_visible {
                self.anchor = centered_bottom_origin(self.panel.mtm());
                self.last_elapsed_text.clear();
            }
            let is_recording = next.phase == OverlayPhase::Recording;
            if is_recording && !next.draft_text.is_empty() && next.draft_text != prev_draft {
                self.updating_ticks = UPDATING_HOLD_TICKS;
            } else if !is_recording || next.draft_text.is_empty() {
                self.updating_ticks = 0;
            }
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                if prev_phase != next.phase {
                    cs.reset_meter();
                }
                cs.phase = next.phase;
                cs.reduce_motion = should_reduce_motion();
            }

            self.timer_label.setHidden(!is_recording);
            self.compact_status_label.setHidden(is_recording);
            self.stop_button.setHidden(!is_recording);
            self.stop_button.setEnabled(is_recording);

            if !is_recording {
                self.compact_status_label
                    .setStringValue(&NSString::from_str(next.status_label));
                let status_ink = match next.phase {
                    OverlayPhase::Starting => palette::ink_secondary(),
                    _ => palette::ink_primary(),
                };
                self.compact_status_label.setTextColor(Some(&status_ink));
            }

            if is_recording && self.last_elapsed_text.is_empty() {
                self.timer_label.setStringValue(&NSString::from_str("0.0s"));
                self.last_elapsed_text = String::from("0.0s");
            }

            let target_width = overlay_panel_width(next.phase);
            self.layout_draft(
                target_width,
                if is_recording { &next.draft_text } else { "" },
                became_visible,
            );
            self.canvas.setNeedsDisplay(true);

            if became_visible && self.present_on_screen {
                self.panel.setLevel(NSPopUpMenuWindowLevel);
                self.panel.orderFrontRegardless();
            }
        }
        self.last = Some(next.clone());
        true
    }

    /// Advance active-only animation (live waveform, cobalt horizon sheen, elapsed timer,
    /// and 3×2 dot-matrix while Recording/Transcribing). Never called while Idle.
    pub fn tick(&mut self, elapsed: Duration, rms: f32) -> bool {
        let phase = self.canvas.ivars().borrow().phase;
        match phase {
            OverlayPhase::Hidden => false,
            OverlayPhase::Recording => {
                let text = format_elapsed(elapsed);
                if text != self.last_elapsed_text {
                    self.timer_label.setStringValue(&NSString::from_str(&text));
                    self.last_elapsed_text = text;
                }
                let was_updating = self.updating_ticks > 0;
                if self.updating_ticks > 0 {
                    self.updating_ticks -= 1;
                }
                let still_updating = self.updating_ticks > 0;
                let header_dirty = {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    cs.pulse_phase = (cs.pulse_phase + 0.22) % (std::f64::consts::TAU);
                    cs.dot_phase = (cs.dot_phase + 0.28) % (std::f64::consts::TAU);
                    cs.push_level(normalize_rms_level(rms));
                    cs.draft_updating = cs.has_draft && still_updating;
                    cs.has_draft && (was_updating || still_updating)
                };
                if was_updating && !still_updating {
                    self.sync_draft_status_label(false);
                }
                self.canvas.setNeedsDisplayInRect(NSRect::new(
                    NSPoint::new(0.0, 0.0),
                    NSSize::new(self.current_width, FOOTER_HEIGHT),
                ));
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
                true
            }
            OverlayPhase::Starting | OverlayPhase::Transcribing => {
                {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    cs.dot_phase = (cs.dot_phase + 0.30) % (std::f64::consts::TAU);
                }
                self.canvas.setNeedsDisplayInRect(NSRect::new(
                    NSPoint::new(0.0, 0.0),
                    NSSize::new(42.0, FOOTER_HEIGHT),
                ));
                true
            }
        }
    }

    fn sync_draft_status_label(&self, updating: bool) {
        let label_w = if updating {
            STATUS_UPDATING_LABEL_WIDTH
        } else {
            STATUS_LISTENING_LABEL_WIDTH
        };
        let label = if updating {
            "Updating"
        } else {
            "Listening · Right ⌥"
        };
        let header_y = self.current_height - WELL_INSET - WELL_TOP_PAD - DRAFT_HEADER_HEIGHT;
        self.draft_status.setStringValue(&NSString::from_str(label));
        self.draft_status.setFrame(NSRect::new(
            NSPoint::new(
                self.current_width - WELL_INSET - WELL_PAD_X - label_w,
                header_y,
            ),
            NSSize::new(label_w, DRAFT_HEADER_HEIGHT),
        ));
    }

    fn layout_draft(&mut self, panel_width: f64, text: &str, force_reposition: bool) {
        if text.is_empty() {
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.has_draft = false;
                cs.draft_updating = false;
                cs.well_header_center_y = 0.0;
            }
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_tag.setHidden(true);
            self.draft_status.setHidden(true);
            self.draft_scroll.setHidden(true);
            self.draft_scroll.setHasVerticalScroller(false);
            self.draft_top_fade.setHidden(true);
            self.resize_panel(panel_width, FOOTER_HEIGHT, force_reposition);
            return;
        }

        let shown = self.draft_text.visibleRect();
        let follow = !self.draft_scroll.hasVerticalScroller()
            || if self.draft_text.isFlipped() {
                shown.origin.y + shown.size.height >= self.draft_text.frame().size.height - 2.0
            } else {
                shown.origin.y <= 2.0
            };

        let styled = styled_draft_string(text, &self.draft_font, &palette::ink_primary());
        self.draft_text.setAttributedStringValue(&styled);

        let text_x = WELL_INSET + WELL_PAD_X;
        let col_w = panel_width - text_x * 2.0;
        let measured_h = measure_wrapping_height(&self.draft_text, col_w);
        let layout = compute_overlay_layout(true, measured_h);

        self.resize_panel(panel_width, layout.total_height, force_reposition);

        let header_y = layout.total_height - WELL_INSET - WELL_TOP_PAD - DRAFT_HEADER_HEIGHT;
        let updating = self.updating_ticks > 0;
        {
            let mut cs = self.canvas.ivars().borrow_mut();
            cs.has_draft = true;
            cs.draft_updating = updating;
            cs.well_header_center_y = header_y + DRAFT_HEADER_HEIGHT * 0.5 + 0.5;
        }

        self.draft_tag.setHidden(false);
        self.draft_tag.setFrame(NSRect::new(
            NSPoint::new(text_x, header_y),
            NSSize::new(110.0, DRAFT_HEADER_HEIGHT),
        ));

        self.draft_status.setHidden(false);
        self.sync_draft_status_label(updating);

        self.draft_scroll.setHidden(false);
        self.draft_scroll
            .setHasVerticalScroller(layout.needs_scroll);
        let scroll_bottom = FOOTER_HEIGHT + WELL_BOTTOM_PAD;
        let scroll_top = scroll_bottom + layout.visible_text_height;
        self.draft_scroll.setFrame(NSRect::new(
            NSPoint::new(text_x, scroll_bottom),
            NSSize::new(col_w, layout.visible_text_height),
        ));
        self.draft_top_fade.setHidden(!layout.needs_scroll);
        if layout.needs_scroll {
            self.draft_top_fade.setFrame(NSRect::new(
                NSPoint::new(text_x, scroll_top - TOP_FADE_HEIGHT),
                NSSize::new(col_w, TOP_FADE_HEIGHT),
            ));
            self.draft_top_fade.setNeedsDisplay(true);
        }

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

    fn resize_panel(&mut self, width: f64, height: f64, force_reposition: bool) {
        let origin = overlay_panel_origin(self.anchor, width);
        if !needs_panel_frame_update(
            self.current_origin,
            self.current_width,
            self.current_height,
            origin,
            width,
            height,
            force_reposition,
        ) {
            return;
        }
        self.current_origin = Some(origin);
        self.current_width = width;
        self.current_height = height;
        let frame = NSRect::new(origin, NSSize::new(width, height));
        self.panel.setFrame_display(frame, true);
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

/// Render a 5-state offscreen visual verification suite without touching any live daemon or screen.
pub fn render_overlay_preview_suite(
    output_dir: &Path,
    mtm: MainThreadMarker,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(output_dir)?;
    let mut overlay = OverlayController::new_offscreen(mtm);
    let mut outputs = Vec::new();

    // Helper to prime a realistic speech waveform envelope.
    let feed_wave =
        |overlay: &mut OverlayController, elapsed: Duration, seed: usize, ticks: usize| {
            for i in 0..ticks {
                let t = (i + seed) as f32 * 0.27;
                let burst = (t.sin().abs() * 0.65 + (t * 0.43).cos().abs() * 0.35).powf(1.4);
                let rms = 0.004 + burst * 0.075;
                let _ = overlay.tick(elapsed, rms);
            }
        };

    // 0. Starting (compact 210 pt capsule while CoreAudio opens the microphone — no red dot yet)
    overlay.apply(&OverlaySnapshot::from_state(Activity::Starting, true, ""));
    for _ in 0..4 {
        let _ = overlay.tick(Duration::from_millis(120), 0.0);
    }
    let p0 = output_dir.join("00-starting-opening-mic.png");
    overlay.snapshot_png(&p0)?;
    outputs.push(p0);

    // 1. Fresh recording (listening capsule, no draft yet)
    overlay.apply(&OverlaySnapshot::from_state(Activity::Recording, true, ""));
    feed_wave(&mut overlay, Duration::from_millis(1400), 2, WAVE_BARS);
    let p1 = output_dir.join("01-recording-listening.png");
    overlay.snapshot_png(&p1)?;
    outputs.push(p1);

    // 2. Single-line draft expanding cleanly upwards (active "Updating" dot-matrix)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Move the design review to Tuesday morning.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(3200), 9, 8);
    let p2 = output_dir.join("02-draft-single-line.png");
    overlay.snapshot_png(&p2)?;
    outputs.push(p2);

    // 3. Multi-line draft wrapping upwards (active "Updating" dot-matrix)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Right off the bat, I can see that the preview panel is wrapping cleanly and expanding upwards instead of hiding words off the right edge.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(7800), 17, 10);
    let p3 = output_dir.join("03-draft-multiline.png");
    overlay.snapshot_png(&p3)?;
    outputs.push(p3);

    // 4. Long utterance exceeding max sheet height (settled "Listening · Right ⌥" + top fade scrim)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "When someone dictates a longer paragraph across ten or twelve seconds, the live draft sheet should grow smoothly upwards from the bottom controls without ever jumping around or stealing keyboard focus from the editor underneath. Once the transcript reaches the maximum comfortable height on screen, the draft pane stays capped, enables a vertical scrollbar so earlier phrases remain reachable, and automatically follows the stream so the newest spoken words always stay clearly visible right at the bottom. Even after another full sentence of technical notes about CoreAudio ring buffers, Metal kernel fusions, and twenty-millisecond paste delivery, the tail stays anchored here at the very end.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(14600), 29, WAVE_BARS);
    let p4 = output_dir.join("04-draft-long-scrolled.png");
    overlay.snapshot_png(&p4)?;
    outputs.push(p4);

    // 5. Transcribing (draft cleared, panel collapsed to compact centered 236 pt cobalt dot-matrix capsule)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Transcribing,
        true,
        "ignored while transcribing",
    ));
    for _ in 0..5 {
        let _ = overlay.tick(Duration::from_millis(160), 0.0);
    }
    let p5 = output_dir.join("05-transcribing.png");
    overlay.snapshot_png(&p5)?;
    outputs.push(p5);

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
            app_name: "Nemo Twin".into(),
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
    fn overlay_width_and_origin_center_compact_capsules() {
        let start_w = overlay_panel_width(OverlayPhase::Starting);
        let rec_w = overlay_panel_width(OverlayPhase::Recording);
        let tx_w = overlay_panel_width(OverlayPhase::Transcribing);
        assert_eq!(start_w, TRANSCRIBING_WIDTH);
        assert_eq!(rec_w, OVERLAY_WIDTH);
        assert_eq!(tx_w, TRANSCRIBING_WIDTH);
        assert!(tx_w < rec_w);

        let anchor = NSPoint::new(300.0, 36.0);
        let rec_origin = overlay_panel_origin(anchor, OVERLAY_WIDTH);
        assert_eq!(rec_origin, anchor);

        let tx_origin = overlay_panel_origin(anchor, TRANSCRIBING_WIDTH);
        assert_eq!(tx_origin.y, anchor.y);
        assert!(
            ((tx_origin.x + TRANSCRIBING_WIDTH * 0.5) - (anchor.x + OVERLAY_WIDTH * 0.5)).abs()
                < 1e-6
        );
    }

    #[test]
    fn frame_update_never_skips_reposition_when_anchor_or_visibility_changes() {
        let primary = NSPoint::new(500.0, 36.0);
        let secondary = NSPoint::new(2200.0, 36.0);

        // Initial show (no applied origin yet) must always apply frame.
        assert!(needs_panel_frame_update(
            None,
            TRANSCRIBING_WIDTH,
            FOOTER_HEIGHT,
            primary,
            TRANSCRIBING_WIDTH,
            FOOTER_HEIGHT,
            false
        ));

        // Same width & height, but cursor moved to another monitor -> MUST reposition!
        assert!(needs_panel_frame_update(
            Some(primary),
            TRANSCRIBING_WIDTH,
            FOOTER_HEIGHT,
            secondary,
            TRANSCRIBING_WIDTH,
            FOOTER_HEIGHT,
            false
        ));

        // Same origin & same size, but Hidden -> Visible transition -> MUST force reposition.
        assert!(needs_panel_frame_update(
            Some(primary),
            TRANSCRIBING_WIDTH,
            FOOTER_HEIGHT,
            primary,
            TRANSCRIBING_WIDTH,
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
}
