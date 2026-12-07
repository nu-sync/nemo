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
    NSLineBreakMode, NSPanel, NSScreen, NSScrollView, NSStatusWindowLevel, NSTextField, NSView,
    NSWindowCollectionBehavior, NSWindowStyleMask,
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

// ---- Diffed Non-Activating Recording / Transcribing / Upward-Growing Draft Overlay ----

pub const OVERLAY_WIDTH: f64 = 480.0;
pub const FOOTER_HEIGHT: f64 = 46.0;
const CORNER_RADIUS: f64 = 16.0;
const DRAFT_PAD_X: f64 = 16.0;
const DRAFT_TOP_PAD: f64 = 11.0;
const DRAFT_TAG_HEIGHT: f64 = 15.0;
const DRAFT_TAG_GAP: f64 = 6.0;
const DRAFT_BOTTOM_PAD: f64 = 12.0;
const DRAFT_CHROME_HEIGHT: f64 =
    DRAFT_TOP_PAD + DRAFT_TAG_HEIGHT + DRAFT_TAG_GAP + DRAFT_BOTTOM_PAD;
const MIN_DRAFT_TEXT_HEIGHT: f64 = 20.0;
const MAX_DRAFT_TEXT_HEIGHT: f64 = 196.0;
const TOP_FADE_HEIGHT: f64 = 22.0;
const WAVE_BARS: usize = 44;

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
            Activity::Idle | Activity::Starting | Activity::Canceling => Self {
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

fn styled_string(text: &str, font: &NSFont, ink: &NSColor) -> Retained<NSMutableAttributedString> {
    let value = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(text),
    );
    let range = NSRange::new(0, value.length());
    unsafe {
        value.addAttribute_value_range(NSFontAttributeName, font, range);
        value.addAttribute_value_range(NSForegroundColorAttributeName, ink, range);
    }
    value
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
            let alpha = if self.isHighlighted() { 0.68 } else { 1.0 };
            match self.ivars().action {
                OverlayAction::Stop => {
                    let pill = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        NSRect::new(
                            NSPoint::new(0.5, 0.5),
                            NSSize::new(bounds.size.width - 1.0, bounds.size.height - 1.0),
                        ),
                        8.5,
                        8.5,
                    );
                    srgb(0.245, 0.112, 0.145, 0.96 * alpha).setFill();
                    pill.fill();
                    srgb(1.0, 0.54, 0.58, 0.30 * alpha).setStroke();
                    pill.setLineWidth(1.0);
                    pill.stroke();
                    unsafe {
                        let _: () = msg_send![super(self), drawRect: bounds];
                    }
                }
                OverlayAction::Cancel => {
                    let bg_alpha = if self.isHighlighted() { 0.16 } else { 0.06 };
                    let pill = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                        NSRect::new(
                            NSPoint::new(1.0, 1.0),
                            NSSize::new(bounds.size.width - 2.0, bounds.size.height - 2.0),
                        ),
                        8.0,
                        8.0,
                    );
                    srgb(1.0, 1.0, 1.0, bg_alpha).setFill();
                    pill.fill();

                    let cx = bounds.size.width * 0.5;
                    let cy = bounds.size.height * 0.5;
                    let d = 4.5;
                    let x = NSBezierPath::bezierPath();
                    x.moveToPoint(NSPoint::new(cx - d, cy - d));
                    x.lineToPoint(NSPoint::new(cx + d, cy + d));
                    x.moveToPoint(NSPoint::new(cx - d, cy + d));
                    x.lineToPoint(NSPoint::new(cx + d, cy - d));
                    x.setLineWidth(1.75);
                    srgb(0.64, 0.69, 0.77, 0.92 * alpha).setStroke();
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
                let font = NSFont::systemFontOfSize_weight(12.5, unsafe { NSFontWeightMedium });
                let ink = srgb(1.0, 0.57, 0.61, 1.0);
                btn.setAttributedTitle(&styled_string("■  Stop", &font, &ink));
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
    pulse_phase: f64,
    spinner_angle: f64,
}

impl CanvasState {
    fn new() -> Self {
        Self {
            phase: OverlayPhase::Hidden,
            levels: VecDeque::from(vec![0.0; WAVE_BARS]),
            pulse_phase: 0.0,
            spinner_angle: 0.0,
        }
    }

    fn reset_meter(&mut self) {
        for v in &mut self.levels {
            *v = 0.0;
        }
        self.pulse_phase = 0.0;
        self.spinner_angle = 0.0;
    }

    fn push_level(&mut self, level: f32) {
        if self.levels.len() >= WAVE_BARS {
            self.levels.pop_front();
        }
        // Blend slightly with prior bar so quick silence/voice transitions stay organic.
        let prev = self.levels.back().copied().unwrap_or(0.0);
        let smoothed = if level > prev {
            prev * 0.25 + level * 0.75
        } else {
            prev * 0.45 + level * 0.55
        };
        self.levels.push_back(smoothed);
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

            let outline = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
                NSRect::new(
                    NSPoint::new(0.5, 0.5),
                    NSSize::new((w - 1.0).max(0.0), (h - 1.0).max(0.0)),
                ),
                CORNER_RADIUS,
                CORNER_RADIUS,
            );

            NSGraphicsContext::saveGraphicsState_class();
            outline.addClip();
            // Upper draft sheet surface
            srgb(0.114, 0.125, 0.157, 1.0).setFill();
            outline.fill();

            // Stationary bottom control strip (y = 0..FOOTER_HEIGHT)
            srgb(0.078, 0.090, 0.114, 1.0).setFill();
            NSBezierPath::fillRect(NSRect::new(
                NSPoint::new(0.0, 0.0),
                NSSize::new(w, FOOTER_HEIGHT),
            ));

            // Hairline divider separating draft sheet from bottom controls
            if h > FOOTER_HEIGHT + 0.5 {
                srgb(1.0, 1.0, 1.0, 0.10).setFill();
                NSBezierPath::fillRect(NSRect::new(
                    NSPoint::new(0.0, FOOTER_HEIGHT),
                    NSSize::new(w, 1.0),
                ));
            }
            NSGraphicsContext::restoreGraphicsState_class();

            // Outer translucent rim
            srgb(1.0, 1.0, 1.0, 0.16).setStroke();
            outline.setLineWidth(1.0);
            outline.stroke();

            let mid_y = FOOTER_HEIGHT * 0.5;
            match state.phase {
                OverlayPhase::Recording => {
                    // Glowing recording indicator dot
                    let pulse = (state.pulse_phase.sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                    let halo_r = 6.8 + 1.2 * pulse;
                    srgb(0.95, 0.27, 0.24, 0.18 + 0.10 * pulse).setFill();
                    NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                        NSPoint::new(22.0 - halo_r, mid_y - halo_r),
                        NSSize::new(halo_r * 2.0, halo_r * 2.0),
                    ))
                    .fill();

                    let core_r = 4.0;
                    srgb(0.95, 0.27, 0.24, 1.0).setFill();
                    NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                        NSPoint::new(22.0 - core_r, mid_y - core_r),
                        NSSize::new(core_r * 2.0, core_r * 2.0),
                    ))
                    .fill();

                    // Symmetric scrolling live waveform meter (x = 96..346)
                    let left = 96.0;
                    let right = 346.0;
                    let count = state.levels.len().max(2);
                    let step = (right - left) / (count - 1) as f64;
                    let bar_w = 2.5;
                    for (i, &level) in state.levels.iter().enumerate() {
                        let age = i as f64 / (count - 1) as f64;
                        let x = left + i as f64 * step;
                        let bar_h = 2.6 + 20.0 * f64::from(level);
                        let alpha = (0.34 + 0.64 * age) * (0.58 + 0.42 * f64::from(level));
                        srgb(0.47, 0.71, 1.0, alpha.min(1.0)).setFill();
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
                }
                OverlayPhase::Transcribing => {
                    srgb(0.96, 0.65, 0.14, 1.0).setStroke();
                    let arc = NSBezierPath::bezierPath();
                    arc.setLineWidth(2.0);
                    arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle(
                        NSPoint::new(22.0, mid_y),
                        5.5,
                        40.0 - state.spinner_angle,
                        300.0 - state.spinner_angle,
                    );
                    arc.stroke();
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
            // Non-flipped AppKit coordinates: y = h is top edge (exact card surface color),
            // y = 0 is bottom edge (transparent into scrolling text).
            // Because the card surface is opaque (alpha 1.0), exact non-overlapping 1 pt
            // strips fade text seamlessly with zero background banding on any wallpaper.
            let steps = h.ceil().max(1.0) as usize;
            let slice_h = h / steps as f64;
            for i in 0..steps {
                let frac_from_top = i as f64 / steps as f64;
                let alpha = (1.0 - frac_from_top).powf(1.8);
                srgb(0.114, 0.125, 0.157, alpha).setFill();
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
    draft_scroll: Retained<NSScrollView>,
    draft_text: Retained<NSTextField>,
    draft_top_fade: Retained<DraftTopFadeView>,
    timer_label: Retained<NSTextField>,
    transcribing_label: Retained<NSTextField>,
    stop_button: Retained<PillButton>,
    anchor: NSPoint,
    current_height: f64,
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
        panel.setLevel(NSStatusWindowLevel);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );

        let content_rect = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT),
        );
        let canvas = OverlayCanvasView::alloc(mtm).set_ivars(RefCell::new(CanvasState::new()));
        let canvas: Retained<OverlayCanvasView> =
            unsafe { msg_send![super(canvas), initWithFrame: content_rect] };

        // Upper draft micro-header ("DRAFT")
        let draft_tag = NSTextField::labelWithString(&NSString::from_str("DRAFT"), mtm);
        draft_tag.setFont(Some(&NSFont::systemFontOfSize_weight(10.5, unsafe {
            NSFontWeightSemibold
        })));
        draft_tag.setTextColor(Some(&srgb(0.48, 0.70, 1.0, 0.90)));
        draft_tag.setHidden(true);
        canvas.addSubview(&draft_tag);

        // Multi-line wrapping draft label inside transparent auto-scrolling NSScrollView
        let draft_text = NSTextField::wrappingLabelWithString(&NSString::from_str(""), mtm);
        draft_text.setMaximumNumberOfLines(0);
        draft_text.setLineBreakMode(NSLineBreakMode::ByWordWrapping);
        draft_text.setFont(Some(&NSFont::systemFontOfSize(15.0)));
        draft_text.setTextColor(Some(&srgb(0.95, 0.96, 0.98, 1.0)));
        draft_text.setAccessibilityLabel(Some(&NSString::from_str("Live dictation draft")));

        let draft_scroll = NSScrollView::new(mtm);
        draft_scroll.setDrawsBackground(false);
        draft_scroll.setHasVerticalScroller(false);
        draft_scroll.setHasHorizontalScroller(false);
        draft_scroll.setDocumentView(Some(&draft_text));
        draft_scroll.setHidden(true);
        canvas.addSubview(&draft_scroll);

        // Soft top-edge gradient scrim shown only when long drafts scroll upward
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
            NSPoint::new(36.0, 13.5),
            NSSize::new(54.0, 18.0),
        ));
        timer_label.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(
            13.0,
            unsafe { NSFontWeightMedium },
        )));
        timer_label.setTextColor(Some(&srgb(0.86, 0.89, 0.94, 0.95)));
        timer_label.setAccessibilityLabel(Some(&NSString::from_str("Recording duration")));
        timer_label.setHidden(true);
        canvas.addSubview(&timer_label);

        let transcribing_label =
            NSTextField::labelWithString(&NSString::from_str("Transcribing…"), mtm);
        transcribing_label.setFrame(NSRect::new(
            NSPoint::new(38.0, 13.0),
            NSSize::new(300.0, 19.0),
        ));
        transcribing_label.setFont(Some(&NSFont::systemFontOfSize_weight(13.5, unsafe {
            NSFontWeightMedium
        })));
        transcribing_label.setTextColor(Some(&srgb(0.95, 0.96, 0.98, 0.96)));
        transcribing_label.setHidden(true);
        canvas.addSubview(&transcribing_label);

        // Stationary bottom-right controls
        let shared_cb: Rc<dyn Fn(OverlayAction)> = Rc::new(on_action);
        let stop_button = PillButton::new(
            OverlayAction::Stop,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 120.0, 8.0),
                NSSize::new(72.0, 30.0),
            ),
            Rc::clone(&shared_cb),
            mtm,
        );
        let cancel_button = PillButton::new(
            OverlayAction::Cancel,
            NSRect::new(
                NSPoint::new(OVERLAY_WIDTH - 42.0, 8.0),
                NSSize::new(30.0, 30.0),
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
            draft_scroll,
            draft_text,
            draft_top_fade,
            timer_label,
            transcribing_label,
            stop_button,
            anchor,
            current_height: FOOTER_HEIGHT,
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

        if next.phase == OverlayPhase::Hidden {
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                cs.phase = OverlayPhase::Hidden;
                cs.reset_meter();
            }
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_tag.setHidden(true);
            self.draft_scroll.setHidden(true);
            self.draft_scroll.setHasVerticalScroller(false);
            self.draft_top_fade.setHidden(true);
            self.timer_label.setHidden(true);
            self.transcribing_label.setHidden(true);
            self.resize_upwards(FOOTER_HEIGHT);
            if self.present_on_screen {
                self.panel.orderOut(None);
            }
        } else {
            if diff.visibility_changed {
                self.anchor = centered_bottom_origin(self.panel.mtm());
                self.last_elapsed_text.clear();
            }
            {
                let mut cs = self.canvas.ivars().borrow_mut();
                if prev_phase != next.phase {
                    cs.reset_meter();
                }
                cs.phase = next.phase;
            }

            let is_recording = next.phase == OverlayPhase::Recording;
            self.timer_label.setHidden(!is_recording);
            self.transcribing_label.setHidden(is_recording);
            self.stop_button.setHidden(!is_recording);
            self.stop_button.setEnabled(is_recording);

            if is_recording && self.last_elapsed_text.is_empty() {
                self.timer_label.setStringValue(&NSString::from_str("0.0s"));
                self.last_elapsed_text = String::from("0.0s");
            }

            self.layout_draft(if is_recording { &next.draft_text } else { "" });
            self.canvas.setNeedsDisplay(true);

            if diff.visibility_changed && self.present_on_screen {
                self.panel.orderFrontRegardless();
            }
        }
        self.last = Some(next.clone());
        true
    }

    /// Advance active-only footer animation (live waveform + elapsed timer while Recording;
    /// amber spinner while Transcribing). Never called while Idle.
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
                {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    cs.pulse_phase = (cs.pulse_phase + 0.22) % (std::f64::consts::TAU);
                    cs.push_level(normalize_rms_level(rms));
                }
                self.canvas.setNeedsDisplayInRect(NSRect::new(
                    NSPoint::new(0.0, 0.0),
                    NSSize::new(OVERLAY_WIDTH, FOOTER_HEIGHT),
                ));
                true
            }
            OverlayPhase::Transcribing => {
                {
                    let mut cs = self.canvas.ivars().borrow_mut();
                    cs.spinner_angle = (cs.spinner_angle + 14.0) % 360.0;
                }
                self.canvas.setNeedsDisplayInRect(NSRect::new(
                    NSPoint::new(0.0, 0.0),
                    NSSize::new(46.0, FOOTER_HEIGHT),
                ));
                true
            }
        }
    }

    fn layout_draft(&mut self, text: &str) {
        if text.is_empty() {
            self.draft_text.setStringValue(&NSString::from_str(""));
            self.draft_tag.setHidden(true);
            self.draft_scroll.setHidden(true);
            self.draft_scroll.setHasVerticalScroller(false);
            self.draft_top_fade.setHidden(true);
            self.resize_upwards(FOOTER_HEIGHT);
            return;
        }

        let shown = self.draft_text.visibleRect();
        let follow = !self.draft_scroll.hasVerticalScroller()
            || if self.draft_text.isFlipped() {
                shown.origin.y + shown.size.height >= self.draft_text.frame().size.height - 2.0
            } else {
                shown.origin.y <= 2.0
            };

        self.draft_text.setStringValue(&NSString::from_str(text));

        let col_w = OVERLAY_WIDTH - DRAFT_PAD_X * 2.0;
        let measured_h = measure_wrapping_height(&self.draft_text, col_w);
        let layout = compute_overlay_layout(true, measured_h);

        self.resize_upwards(layout.total_height);

        self.draft_tag.setHidden(false);
        self.draft_tag.setFrame(NSRect::new(
            NSPoint::new(
                DRAFT_PAD_X,
                layout.total_height - DRAFT_TOP_PAD - DRAFT_TAG_HEIGHT,
            ),
            NSSize::new(80.0, DRAFT_TAG_HEIGHT),
        ));

        self.draft_scroll.setHidden(false);
        self.draft_scroll
            .setHasVerticalScroller(layout.needs_scroll);
        let scroll_top = FOOTER_HEIGHT + DRAFT_BOTTOM_PAD + layout.visible_text_height;
        self.draft_scroll.setFrame(NSRect::new(
            NSPoint::new(DRAFT_PAD_X, FOOTER_HEIGHT + DRAFT_BOTTOM_PAD),
            NSSize::new(col_w, layout.visible_text_height),
        ));
        self.draft_top_fade.setHidden(!layout.needs_scroll);
        if layout.needs_scroll {
            self.draft_top_fade.setFrame(NSRect::new(
                NSPoint::new(DRAFT_PAD_X, scroll_top - TOP_FADE_HEIGHT),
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

    fn resize_upwards(&mut self, height: f64) {
        if (self.current_height - height).abs() < 0.5 {
            return;
        }
        self.current_height = height;
        let frame = NSRect::new(self.anchor, NSSize::new(OVERLAY_WIDTH, height));
        self.panel.setFrame_display(frame, true);
        self.canvas.setFrame(NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(OVERLAY_WIDTH, height),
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
    let feed_wave = |overlay: &mut OverlayController, elapsed: Duration, seed: usize| {
        for i in 0..WAVE_BARS {
            let t = (i + seed) as f32 * 0.27;
            let burst = (t.sin().abs() * 0.65 + (t * 0.43).cos().abs() * 0.35).powf(1.4);
            let rms = 0.004 + burst * 0.075;
            let _ = overlay.tick(elapsed, rms);
        }
    };

    // 1. Fresh recording (listening, no draft yet)
    overlay.apply(&OverlaySnapshot::from_state(Activity::Recording, true, ""));
    feed_wave(&mut overlay, Duration::from_millis(1400), 2);
    let p1 = output_dir.join("01-recording-listening.png");
    overlay.snapshot_png(&p1)?;
    outputs.push(p1);

    // 2. Single-line draft expanding cleanly upwards
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Move the design review to Tuesday morning.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(3200), 9);
    let p2 = output_dir.join("02-draft-single-line.png");
    overlay.snapshot_png(&p2)?;
    outputs.push(p2);

    // 3. Multi-line draft wrapping upwards (directly verifying the previously clipped scenario)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "Right off the bat, I can see that the preview panel is wrapping cleanly and expanding upwards instead of hiding words off the right edge.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(7800), 17);
    let p3 = output_dir.join("03-draft-multiline.png");
    overlay.snapshot_png(&p3)?;
    outputs.push(p3);

    // 4. Long utterance exceeding max sheet height (verifying scroll + newest words anchored at bottom)
    overlay.apply(&OverlaySnapshot::from_state(
        Activity::Recording,
        true,
        "When someone dictates a longer paragraph across ten or twelve seconds, the live draft sheet should grow smoothly upwards from the bottom controls without ever jumping around or stealing keyboard focus from the editor underneath. Once the transcript reaches the maximum comfortable height on screen, the draft pane stays capped, enables a vertical scrollbar so earlier phrases remain reachable, and automatically follows the stream so the newest spoken words always stay clearly visible right at the bottom. Even after another full sentence of technical notes about CoreAudio ring buffers, Metal kernel fusions, and twenty-millisecond paste delivery, the tail stays anchored here at the very end.",
    ));
    feed_wave(&mut overlay, Duration::from_millis(14600), 29);
    let p4 = output_dir.join("04-draft-long-scrolled.png");
    overlay.snapshot_png(&p4)?;
    outputs.push(p4);

    // 5. Transcribing (draft cleared, panel collapsed to compact footer, amber spinner active)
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
    if let Some(screen) = NSScreen::mainScreen(mtm) {
        let vf = screen.visibleFrame();
        let x = vf.origin.x + (vf.size.width - OVERLAY_WIDTH) * 0.5;
        let y = vf.origin.y + 36.0;
        NSPoint::new(x, y)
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

        let rec1 = OverlaySnapshot::from_state(Activity::Recording, true, "");
        let d1 = OverlayDiff::compute(Some(&hidden), &rec1);
        assert!(d1.visibility_changed);
        assert!(d1.needs_repaint());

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
