//! Native AppKit Preferences window hosting **Settings** and **Setup & Repair** panes
//! inside a centered, top-aligned 520 pt column below a shared `NSSegmentedControl`.
//!
//! Strictly follows `.agents/skills/nemo-design-system/SKILL.md` and decouples UI state
//! through pure `SetupSnapshot`, `SettingsSnapshot`, and `PreferencesAction` types with
//! snapshot diffing so idle refreshes never churn AppKit views.

use crate::{
    audio_devices::{Inputs, Microphone},
    model_store::{MODEL_LABEL, MODEL_STATUS_LABEL},
    settings::SoundPack,
    window_style::{
        CONTENT, Font, GUTTER, PANEL_TEXT_X, ROW_TEXT_X, Topic, WIDTH, background, card, frame,
        image, label, page_heading, panel_heading, row_detail, row_heading,
    },
};
use anyhow::{Context, Result};
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions as Resize, NSBitmapImageFileType, NSBox, NSBoxType,
    NSButton, NSColor, NSImage, NSImageView, NSPopUpButton, NSProgressIndicator,
    NSProgressIndicatorStyle, NSSegmentDistribution, NSSegmentStyle, NSSegmentSwitchTracking,
    NSSegmentedControl, NSTextField, NSView, NSWindowCollectionBehavior,
};
use objc2_foundation::{NSArray, NSDictionary, NSObject, NSObjectProtocol, NSString};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    path::{Path, PathBuf},
    rc::Rc,
};
use tao::{
    dpi::LogicalSize,
    event_loop::EventLoopWindowTarget,
    platform::macos::WindowExtMacOS,
    window::{Window, WindowBuilder, WindowId},
};

const PANE_HEIGHT: f64 = 720.0;
const SETUP_Y_SHIFT: f64 = PANE_HEIGHT - 680.0;
const CHROME_HEIGHT: f64 = 51.0;
const PICKER_X: f64 = 222.0;
const PICKER_WIDTH: f64 = WIDTH - GUTTER - PICKER_X;
const PANEL_CONTROL_WIDTH: f64 = WIDTH - GUTTER - 18.0 - PANEL_TEXT_X;

/// Idle auto-unload options presented in the Settings pane picker.
pub const IDLE_UNLOAD_OPTIONS: &[(u64, &str)] =
    &[(0, "Off"), (60, "1 min"), (300, "5 min"), (900, "15 min")];

/// Map a configured idle-unload duration in seconds to its closest picker index.
pub fn idle_unload_index(secs: u64) -> usize {
    if let Some(exact) = IDLE_UNLOAD_OPTIONS.iter().position(|(s, _)| *s == secs) {
        return exact;
    }
    if secs == 0 {
        return 0;
    }
    IDLE_UNLOAD_OPTIONS
        .iter()
        .enumerate()
        .skip(1)
        .min_by_key(|(_, (opt, _))| opt.abs_diff(secs))
        .map_or(0, |(idx, _)| idx)
}

/// Map a picker index back to the idle-unload duration in seconds.
pub fn idle_unload_secs_for_index(index: usize) -> Option<u64> {
    IDLE_UNLOAD_OPTIONS.get(index).map(|(secs, _)| *secs)
}

/// Top-level sections inside the shared Preferences window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    Settings,
    Setup,
}

impl Pane {
    const ALL: [Self; 2] = [Self::Settings, Self::Setup];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Settings => "Settings",
            Self::Setup => "Setup & Repair",
        }
    }
}

/// Primary next repair step surfaced in the Setup & Repair pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairAction {
    RequestMicrophone,
    OpenMicrophoneSettings,
    OpenAccessibilitySettings,
    ResetAndOpenAccessibility,
    RelaunchApp,
    DownloadModel,
    CancelDownload,
}

impl RepairAction {
    pub const fn to_preferences_action(self) -> PreferencesAction {
        match self {
            Self::RequestMicrophone => PreferencesAction::RequestMicrophone,
            Self::OpenMicrophoneSettings => PreferencesAction::OpenMicrophoneSettings,
            Self::OpenAccessibilitySettings => PreferencesAction::OpenAccessibilitySettings,
            Self::ResetAndOpenAccessibility => PreferencesAction::ResetAccessibility,
            Self::RelaunchApp => PreferencesAction::RelaunchApp,
            Self::DownloadModel => PreferencesAction::DownloadModel,
            Self::CancelDownload => PreferencesAction::CancelDownload,
        }
    }

    pub const fn button_title(self) -> &'static str {
        match self {
            Self::RequestMicrophone => "Continue",
            Self::OpenMicrophoneSettings => "Open Microphone Settings",
            Self::OpenAccessibilitySettings => "Open Accessibility Settings",
            Self::ResetAndOpenAccessibility => "Reset & Open Accessibility…",
            Self::RelaunchApp => "Finish & Relaunch Nemo",
            Self::DownloadModel => "Prepare Model",
            Self::CancelDownload => "Cancel Download",
        }
    }

    pub const fn is_primary(self) -> bool {
        !matches!(self, Self::CancelDownload)
    }
}

/// Decoupled read-only snapshot rendered by the **Setup & Repair** pane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupSnapshot {
    pub microphone_authorized: bool,
    pub microphone_status_text: String,
    pub microphone_can_request: bool,
    pub accessibility_trusted: bool,
    pub post_events_allowed: bool,
    pub can_relaunch: bool,
    pub adhoc_signed: bool,
    pub accessibility_status_text: String,
    pub model_ready: bool,
    pub model_downloading: bool,
    pub model_progress_fraction: Option<u8>,
    pub model_status_text: String,
    pub engine_status_text: String,
    pub test_recording: bool,
    pub test_opening: bool,
    pub test_message: String,
    pub busy: bool,
    pub paste_enabled: bool,
    pub app_path_display: String,
}

impl SetupSnapshot {
    /// True iff both Accessibility trust and WindowServer `PostEvent` access are active.
    pub fn shortcut_and_paste_ready(&self) -> bool {
        self.accessibility_trusted && self.post_events_allowed
    }

    /// Count of completed required checks (Microphone, Shortcut & paste, Speech model).
    /// Optional dictation test state never contributes to setup progress.
    pub fn ready_count(&self) -> usize {
        usize::from(self.microphone_authorized)
            + usize::from(self.shortcut_and_paste_ready())
            + usize::from(self.model_ready && !self.model_downloading)
    }

    /// True iff all three required setup checks are satisfied.
    pub fn all_ready(&self) -> bool {
        self.ready_count() == 3
    }

    /// Next primary repair action to offer, or `None` when all required checks are ready.
    pub fn next_repair_action(&self) -> Option<RepairAction> {
        if self.model_downloading {
            return Some(RepairAction::CancelDownload);
        }
        if !self.microphone_authorized {
            return Some(if self.microphone_can_request {
                RepairAction::RequestMicrophone
            } else {
                RepairAction::OpenMicrophoneSettings
            });
        }
        if !self.accessibility_trusted {
            return Some(if self.adhoc_signed && self.can_relaunch {
                RepairAction::ResetAndOpenAccessibility
            } else {
                RepairAction::OpenAccessibilitySettings
            });
        }
        if !self.post_events_allowed && self.can_relaunch {
            return Some(RepairAction::RelaunchApp);
        }
        if !self.model_ready {
            return Some(RepairAction::DownloadModel);
        }
        None
    }

    fn active_step_index(&self) -> Option<usize> {
        if self.model_downloading {
            Some(2)
        } else if !self.microphone_authorized {
            Some(0)
        } else if !self.shortcut_and_paste_ready() {
            Some(1)
        } else if !self.model_ready {
            Some(2)
        } else {
            None
        }
    }
}

/// Decoupled read-only snapshot rendered by the **Settings** pane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsSnapshot {
    pub engine_label: String,
    pub inputs: Inputs,
    pub selected_microphone: Option<Microphone>,
    pub paste_enabled: bool,
    pub remove_trailing_period: bool,
    pub show_live_draft: bool,
    pub clean_transcript: bool,
    pub sound_pack_index: usize,
    pub sound_pack_labels: Vec<String>,
    pub idle_unload_secs: u64,
    pub launch_on_startup: bool,
    pub launch_on_startup_available: bool,
    pub compact_finish_cue: bool,
    pub status_message: String,
}

/// User actions emitted by controls in either Preferences pane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreferencesAction {
    SelectPane(Pane),
    SelectMicrophone(Option<Microphone>),
    TogglePaste(bool),
    ToggleRemoveTrailingPeriod(bool),
    ToggleShowLiveDraft(bool),
    ToggleCleanTranscript(bool),
    SelectSoundPack(usize),
    /// `0` = start cue, `1` = stop cue, `2` = complete cue.
    PreviewSound(u8),
    SelectIdleUnloadSecs(u64),
    ToggleLaunchOnStartup(bool),
    ToggleCompactFinishCue(bool),
    RequestMicrophone,
    OpenMicrophoneSettings,
    OpenAccessibilitySettings,
    RelaunchApp,
    ResetAccessibility,
    RevealApp,
    CopyAppPath,
    DownloadModel,
    CancelDownload,
    ToggleDetails,
    StartTest,
    StopTest,
}

/// Entries presented in the Settings microphone picker, preserving disconnected selections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MicrophoneChoice {
    SystemDefault,
    Connected(Microphone),
    Disconnected(Microphone),
}

impl MicrophoneChoice {
    pub fn list(inputs: &Inputs, preferred: Option<&Microphone>) -> Vec<Self> {
        let mut choices = vec![Self::SystemDefault];
        choices.extend(inputs.devices.iter().cloned().map(Self::Connected));
        if let Some(preferred) = preferred
            && !inputs
                .devices
                .iter()
                .any(|device| device.id == preferred.id)
        {
            choices.push(Self::Disconnected(preferred.clone()));
        }
        choices
    }

    pub fn microphone(&self) -> Option<&Microphone> {
        match self {
            Self::SystemDefault => None,
            Self::Connected(device) | Self::Disconnected(device) => Some(device),
        }
    }

    pub fn title(&self) -> String {
        match self {
            Self::SystemDefault => "System default".into(),
            Self::Connected(device) => device.name.clone(),
            Self::Disconnected(device) => format!("{} (disconnected)", device.name),
        }
    }

    /// Generate disambiguated menu titles matching AppKit's unique `NSPopUpButton` item titles.
    pub fn unique_titles(choices: &[Self]) -> Vec<String> {
        let mut seen = HashSet::with_capacity(choices.len());
        let mut out = Vec::with_capacity(choices.len());
        for choice in choices {
            let base = choice.title();
            let mut unique = base.clone();
            let mut suffix = 2usize;
            while !seen.insert(unique.clone()) {
                unique = format!("{base} ({suffix})");
                suffix += 1;
            }
            out.push(unique);
        }
        out
    }
}

struct TargetIvars {
    on_action: Box<dyn Fn(PreferencesAction)>,
    selected: Rc<Cell<Pane>>,
    panes: RefCell<Option<[Retained<NSView>; 2]>>,
    microphones: RefCell<Vec<MicrophoneChoice>>,
    repair_action: Cell<Option<RepairAction>>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = TargetIvars]
    struct PreferencesTarget;

    unsafe impl NSObjectProtocol for PreferencesTarget {}

    impl PreferencesTarget {
        #[unsafe(method(selectPane:))]
        fn select_pane(&self, sender: &NSSegmentedControl) {
            if let Some(&pane) = Pane::ALL.get(sender.selectedSegment() as usize) {
                let previous = self.ivars().selected.replace(pane);
                if previous != pane
                    && let Some(panes) = self.ivars().panes.borrow().as_ref()
                {
                    let previous_view = &panes[previous as usize];
                    if let Some(window) = previous_view.window() {
                        window.makeFirstResponder(Some(sender));
                    }
                    previous_view.setHidden(true);
                    panes[pane as usize].setHidden(false);
                }
                (self.ivars().on_action)(PreferencesAction::SelectPane(pane));
            }
        }

        #[unsafe(method(selectMicrophone:))]
        fn select_microphone(&self, sender: &NSPopUpButton) {
            let idx = sender.indexOfSelectedItem();
            if idx >= 0
                && let Some(choice) = self.ivars().microphones.borrow().get(idx as usize)
            {
                (self.ivars().on_action)(PreferencesAction::SelectMicrophone(
                    choice.microphone().cloned(),
                ));
            }
        }

        #[unsafe(method(togglePaste:))]
        fn toggle_paste(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::TogglePaste(sender.state() == 1));
        }

        #[unsafe(method(togglePeriod:))]
        fn toggle_period(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleRemoveTrailingPeriod(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(toggleLiveDraft:))]
        fn toggle_live_draft(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleShowLiveDraft(sender.state() == 1));
        }

        #[unsafe(method(toggleCleanTranscript:))]
        fn toggle_clean_transcript(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleCleanTranscript(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(selectSoundPack:))]
        fn select_sound_pack(&self, sender: &NSPopUpButton) {
            let idx = sender.indexOfSelectedItem();
            if idx >= 0 {
                (self.ivars().on_action)(PreferencesAction::SelectSoundPack(idx as usize));
            }
        }

        #[unsafe(method(previewStart:))]
        fn preview_start(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::PreviewSound(0));
        }

        #[unsafe(method(previewStop:))]
        fn preview_stop(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::PreviewSound(1));
        }

        #[unsafe(method(previewComplete:))]
        fn preview_complete(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::PreviewSound(2));
        }

        #[unsafe(method(selectIdleUnload:))]
        fn select_idle_unload(&self, sender: &NSPopUpButton) {
            let idx = sender.indexOfSelectedItem();
            if idx >= 0
                && let Some(secs) = idle_unload_secs_for_index(idx as usize)
            {
                (self.ivars().on_action)(PreferencesAction::SelectIdleUnloadSecs(secs));
            }
        }

        #[unsafe(method(toggleStartup:))]
        fn toggle_startup(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleLaunchOnStartup(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(toggleCompactFinishCue:))]
        fn toggle_compact_finish_cue(&self, sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleCompactFinishCue(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(performRepair:))]
        fn perform_repair(&self, _sender: &NSButton) {
            if let Some(repair) = self.ivars().repair_action.get() {
                (self.ivars().on_action)(repair.to_preferences_action());
            }
        }

        #[unsafe(method(revealApp:))]
        fn reveal_app(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::RevealApp);
        }

        #[unsafe(method(copyAppPath:))]
        fn copy_app_path(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::CopyAppPath);
        }

        #[unsafe(method(resetAccessibility:))]
        fn reset_accessibility(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ResetAccessibility);
        }

        #[unsafe(method(toggleDetails:))]
        fn toggle_details(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::ToggleDetails);
        }

        #[unsafe(method(startTest:))]
        fn start_test(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::StartTest);
        }

        #[unsafe(method(stopTest:))]
        fn stop_test(&self, _sender: &NSButton) {
            (self.ivars().on_action)(PreferencesAction::StopTest);
        }
    }
);

struct StepRow {
    detail: Retained<NSTextField>,
    status: Retained<NSImageView>,
}

impl StepRow {
    fn new(view: &NSView, mtm: MainThreadMarker, y: f64, title: &str, topic: Topic) -> Self {
        row_heading(view, y, title, topic, CONTENT - 90.0);
        let detail = row_detail(view, frame(ROW_TEXT_X, y - 4.0, CONTENT - 90.0, 18.0), "");
        let status = image(
            view,
            mtm,
            "circle",
            frame(WIDTH - GUTTER - 24.0, y + 8.0, 18.0, 18.0),
        );
        Self { detail, status }
    }

    fn render(&self, detail: &str, complete: bool, active: bool) {
        let detail_ns = NSString::from_str(detail);
        self.detail.setStringValue(&detail_ns);
        self.detail.setToolTip(Some(&detail_ns));
        let (symbol, color) = if complete {
            ("checkmark.circle.fill", NSColor::systemGreenColor())
        } else if active {
            ("arrow.right.circle.fill", NSColor::controlAccentColor())
        } else {
            ("circle", NSColor::tertiaryLabelColor())
        };
        self.status.setImage(
            NSImage::imageWithSystemSymbolName_accessibilityDescription(
                &NSString::from_str(symbol),
                None,
            )
            .as_deref(),
        );
        self.status.setContentTintColor(Some(&color));
    }
}

struct SettingsViews {
    engine_value: Retained<NSTextField>,
    microphone: Retained<NSPopUpButton>,
    input_status: Retained<NSTextField>,
    paste: Retained<NSButton>,
    remove_trailing_period: Retained<NSButton>,
    show_live_draft: Retained<NSButton>,
    clean_transcript: Retained<NSButton>,
    sound_pack: Retained<NSPopUpButton>,
    sound_pack_labels: RefCell<Vec<String>>,
    idle_unload: Retained<NSPopUpButton>,
    launch_on_startup: Retained<NSButton>,
    compact_finish_cue: Retained<NSButton>,
    status_message: Retained<NSTextField>,
}

impl SettingsViews {
    fn build(view: &NSView, target: &PreferencesTarget) -> Self {
        let mtm = view.mtm();
        page_heading(view, "Dictation settings");

        // Speech engine row (single Cohere Transcribe 2 (2B) engine)
        row_heading(
            view,
            602.0,
            "Speech engine",
            Topic::Engine,
            PICKER_X - ROW_TEXT_X,
        );
        let engine_value = label(
            view,
            mtm,
            "",
            frame(PICKER_X, 616.0, PICKER_WIDTH, 22.0),
            12.0,
            Font::Medium,
        );
        engine_value.setTextColor(Some(&NSColor::secondaryLabelColor()));

        // Microphone row
        row_heading(
            view,
            548.0,
            "Microphone",
            Topic::Microphone,
            PICKER_X - ROW_TEXT_X,
        );
        let microphone = NSPopUpButton::new(mtm);
        microphone.setFrame(frame(PICKER_X, 559.0, PICKER_WIDTH, 30.0));
        microphone.setAccessibilityLabel(Some(&NSString::from_str("Preferred microphone")));
        unsafe {
            microphone.setTarget(Some(target));
            microphone.setAction(Some(sel!(selectMicrophone:)));
        }
        view.addSubview(&microphone);
        let input_status = row_detail(
            view,
            frame(ROW_TEXT_X, 528.0, CONTENT - 46.0, 20.0),
            "Checking microphones…",
        );

        // Delivery & formatting inset card
        card(view, mtm, frame(GUTTER, 336.0, CONTENT, 182.0));
        panel_heading(view, 484.0, "Delivery & formatting", Topic::Delivery);
        let paste = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Auto-paste into active app"),
                Some(target),
                Some(sel!(togglePaste:)),
                mtm,
            )
        };
        paste.setFrame(frame(PANEL_TEXT_X, 452.0, PANEL_CONTROL_WIDTH, 24.0));
        view.addSubview(&paste);

        let remove_trailing_period = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Remove trailing period"),
                Some(target),
                Some(sel!(togglePeriod:)),
                mtm,
            )
        };
        remove_trailing_period.setFrame(frame(PANEL_TEXT_X, 424.0, PANEL_CONTROL_WIDTH, 24.0));
        view.addSubview(&remove_trailing_period);

        let show_live_draft = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Show live draft while speaking"),
                Some(target),
                Some(sel!(toggleLiveDraft:)),
                mtm,
            )
        };
        show_live_draft.setFrame(frame(PANEL_TEXT_X, 396.0, PANEL_CONTROL_WIDTH, 24.0));
        view.addSubview(&show_live_draft);

        let clean_transcript = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Clean transcript"),
                Some(target),
                Some(sel!(toggleCleanTranscript:)),
                mtm,
            )
        };
        clean_transcript.setFrame(frame(PANEL_TEXT_X, 368.0, PANEL_CONTROL_WIDTH, 24.0));
        clean_transcript.setAccessibilityLabel(Some(&NSString::from_str("Clean transcript")));
        view.addSubview(&clean_transcript);
        row_detail(
            view,
            frame(PANEL_TEXT_X, 344.0, PANEL_CONTROL_WIDTH, 24.0),
            "Removes \"uh\"/\"um\" fillers and repetitions automatically.",
        );

        // Sounds inset card
        card(view, mtm, frame(GUTTER, 164.0, CONTENT, 160.0));
        panel_heading(view, 290.0, "Sounds", Topic::Sounds);
        let sound_pack = NSPopUpButton::new(mtm);
        sound_pack.setFrame(frame(PANEL_TEXT_X, 248.0, PANEL_CONTROL_WIDTH, 30.0));
        sound_pack.setAccessibilityLabel(Some(&NSString::from_str("Sound pack")));
        unsafe {
            sound_pack.setTarget(Some(target));
            sound_pack.setAction(Some(sel!(selectSoundPack:)));
        }
        view.addSubview(&sound_pack);

        let preview_width = (PANEL_CONTROL_WIDTH - 16.0) / 3.0;
        for (index, (title, selector)) in [
            ("Play start", sel!(previewStart:)),
            ("Play stop", sel!(previewStop:)),
            ("Play finish", sel!(previewComplete:)),
        ]
        .into_iter()
        .enumerate()
        {
            let button = unsafe {
                NSButton::buttonWithTitle_target_action(
                    &NSString::from_str(title),
                    Some(target),
                    Some(selector),
                    mtm,
                )
            };
            let x = PANEL_TEXT_X + index as f64 * (preview_width + 8.0);
            button.setFrame(frame(x, 206.0, preview_width, 30.0));
            view.addSubview(&button);
        }

        let compact_finish_cue = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Skip the finish sound for quick pastes"),
                Some(target),
                Some(sel!(toggleCompactFinishCue:)),
                mtm,
            )
        };
        compact_finish_cue.setFrame(frame(PANEL_TEXT_X, 174.0, PANEL_CONTROL_WIDTH, 24.0));
        view.addSubview(&compact_finish_cue);

        // Idle unload row
        row_heading(
            view,
            106.0,
            "Idle unload",
            Topic::Engine,
            PICKER_X - ROW_TEXT_X,
        );
        let idle_unload = NSPopUpButton::new(mtm);
        idle_unload.setFrame(frame(PICKER_X, 117.0, PICKER_WIDTH, 30.0));
        idle_unload.setAccessibilityLabel(Some(&NSString::from_str("Idle model unload timeout")));
        for &(_, title) in IDLE_UNLOAD_OPTIONS {
            idle_unload.addItemWithTitle(&NSString::from_str(title));
        }
        unsafe {
            idle_unload.setTarget(Some(target));
            idle_unload.setAction(Some(sel!(selectIdleUnload:)));
        }
        view.addSubview(&idle_unload);
        row_detail(
            view,
            frame(ROW_TEXT_X, 90.0, CONTENT - 46.0, 18.0),
            "Unload the speech model after inactivity to release memory.",
        );

        // General rows
        row_heading(view, 46.0, "General", Topic::General, CONTENT - 46.0);
        let launch_on_startup = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Launch on startup"),
                Some(target),
                Some(sel!(toggleStartup:)),
                mtm,
            )
        };
        launch_on_startup.setFrame(frame(ROW_TEXT_X, 34.0, CONTENT - 46.0, 24.0));
        view.addSubview(&launch_on_startup);

        let status_message = label(
            view,
            mtm,
            "",
            frame(GUTTER, 8.0, CONTENT, 20.0),
            11.0,
            Font::Body,
        );
        status_message.setTextColor(Some(&NSColor::systemOrangeColor()));

        Self {
            engine_value,
            microphone,
            input_status,
            paste,
            remove_trailing_period,
            show_live_draft,
            clean_transcript,
            sound_pack,
            sound_pack_labels: RefCell::new(Vec::new()),
            idle_unload,
            launch_on_startup,
            compact_finish_cue,
            status_message,
        }
    }

    fn render(&self, snapshot: &SettingsSnapshot, target: &PreferencesTarget) {
        let engine_ns = NSString::from_str(&snapshot.engine_label);
        self.engine_value.setStringValue(&engine_ns);
        self.engine_value.setToolTip(Some(&engine_ns));

        // Update microphone picker only when device list or disconnected entry changes.
        let choices =
            MicrophoneChoice::list(&snapshot.inputs, snapshot.selected_microphone.as_ref());
        if *target.ivars().microphones.borrow() != choices {
            self.microphone.removeAllItems();
            for title in MicrophoneChoice::unique_titles(&choices) {
                self.microphone
                    .addItemWithTitle(&NSString::from_str(&title));
            }
            *target.ivars().microphones.borrow_mut() = choices;
        }
        let mic_idx = target
            .ivars()
            .microphones
            .borrow()
            .iter()
            .position(|choice| {
                choice.microphone().map(|d| &d.id)
                    == snapshot.selected_microphone.as_ref().map(|d| &d.id)
            })
            .unwrap_or(0);
        self.microphone.selectItemAtIndex(mic_idx as isize);

        let input_msg = match snapshot
            .inputs
            .resolve(snapshot.selected_microphone.as_ref())
        {
            Some(device) => format!("Input: {}", device.name),
            None => "No microphone available. Connect one or choose an input above.".into(),
        };
        let input_ns = NSString::from_str(&input_msg);
        self.input_status.setStringValue(&input_ns);
        self.input_status.setToolTip(Some(&input_ns));

        self.paste.setState(isize::from(snapshot.paste_enabled));
        self.remove_trailing_period
            .setState(isize::from(snapshot.remove_trailing_period));
        self.show_live_draft
            .setState(isize::from(snapshot.show_live_draft));
        self.clean_transcript
            .setState(isize::from(snapshot.clean_transcript));

        // Update sound pack list only when labels change.
        if *self.sound_pack_labels.borrow() != snapshot.sound_pack_labels {
            self.sound_pack.removeAllItems();
            for label_text in &snapshot.sound_pack_labels {
                self.sound_pack
                    .addItemWithTitle(&NSString::from_str(label_text));
            }
            *self.sound_pack_labels.borrow_mut() = snapshot.sound_pack_labels.clone();
        }
        if !snapshot.sound_pack_labels.is_empty() {
            let idx = snapshot
                .sound_pack_index
                .min(snapshot.sound_pack_labels.len() - 1);
            self.sound_pack.selectItemAtIndex(idx as isize);
        }

        self.idle_unload
            .selectItemAtIndex(idle_unload_index(snapshot.idle_unload_secs) as isize);

        self.launch_on_startup
            .setState(isize::from(snapshot.launch_on_startup));
        self.launch_on_startup
            .setEnabled(snapshot.launch_on_startup_available);
        if snapshot.launch_on_startup_available {
            self.launch_on_startup.setToolTip(None);
        } else {
            self.launch_on_startup.setToolTip(Some(&NSString::from_str(
                "Open Nemo.app to change launch on startup.",
            )));
        }

        self.compact_finish_cue
            .setState(isize::from(snapshot.compact_finish_cue));

        let status_ns = NSString::from_str(&snapshot.status_message);
        self.status_message.setStringValue(&status_ns);
        self.status_message.setToolTip(Some(&status_ns));
    }
}

struct SetupViews {
    checks: Retained<NSView>,
    helpers: Retained<NSView>,
    test_panel: Retained<NSView>,
    disclosure: Retained<NSButton>,
    shortcut_hint: Retained<NSTextField>,
    details_open: Cell<bool>,
    summary: Retained<NSTextField>,
    setup_progress: Retained<NSProgressIndicator>,
    steps: [StepRow; 3],
    engine_status: Retained<NSTextField>,
    repair_title: Retained<NSTextField>,
    repair_guidance: Retained<NSTextField>,
    download_progress: Retained<NSProgressIndicator>,
    repair_button: Retained<NSButton>,
    reset_button: Retained<NSButton>,
    app_path_label: Retained<NSTextField>,
    test_guidance: Retained<NSTextField>,
    start_fill: Retained<NSBox>,
    start_button: Retained<NSButton>,
    stop_fill: Retained<NSBox>,
    stop_button: Retained<NSButton>,
    test_transcript: Retained<NSTextField>,
}

impl SetupViews {
    fn build(view: &NSView, target: &PreferencesTarget) -> Self {
        let mtm = view.mtm();
        page_heading(view, "Setup & Repair");

        let summary = label(
            view,
            mtm,
            "0 of 3 required steps complete",
            frame(PANEL_TEXT_X, 608.0 + SETUP_Y_SHIFT, CONTENT - 52.0, 20.0),
            13.0,
            Font::Medium,
        );
        summary.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let setup_progress = progress_bar(
            view,
            mtm,
            frame(GUTTER, 588.0 + SETUP_Y_SHIFT, CONTENT, 10.0),
            "Setup progress",
        );

        // Keep tab order and geometry local to each group when the ready
        // state moves the test to the top of the pane.
        let group = |height| {
            let panel = NSView::initWithFrame(NSView::alloc(mtm), frame(0., 0., WIDTH, height));
            view.addSubview(&panel);
            panel
        };
        let checks = group(182.);
        let helpers = group(168.);
        let test_panel = group(188.);
        let disclosure = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Show details and repair tools"),
                Some(target),
                Some(sel!(toggleDetails:)),
                mtm,
            )
        };
        disclosure.setFrame(frame(GUTTER, 192., 246., 28.));
        view.addSubview(&disclosure);
        let shortcut_hint = label(
            view,
            mtm,
            "In other apps, stop with Right Command + Right Option to paste and press Return. Nemo skips Return if it can’t confirm insertion.",
            frame(GUTTER, 119., CONTENT, 54.),
            12.,
            Font::Body,
        );
        shortcut_hint.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let steps = [
            StepRow::new(&checks, mtm, 128.0, "Microphone", Topic::Microphone),
            StepRow::new(&checks, mtm, 78.0, "Shortcut & paste", Topic::Shortcut),
            StepRow::new(&checks, mtm, 28.0, "Speech model", Topic::Engine),
        ];

        let engine_status = row_detail(&checks, frame(ROW_TEXT_X, 2.0, CONTENT - 46.0, 18.0), "");

        // Repair & App Helpers inset card
        card(&helpers, mtm, frame(GUTTER, 0.0, CONTENT, 168.0));
        let repair_title = label(
            &helpers,
            mtm,
            "Checking setup…",
            frame(GUTTER + 18.0, 134.0, CONTENT - 36.0, 22.0),
            15.0,
            Font::Heading,
        );
        let repair_guidance = label(
            &helpers,
            mtm,
            "",
            frame(GUTTER + 18.0, 86.0, CONTENT - 36.0, 44.0),
            12.0,
            Font::Body,
        );
        repair_guidance.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let download_progress = progress_bar(
            &helpers,
            mtm,
            frame(GUTTER + 18.0, 80.0, CONTENT - 36.0, 12.0),
            "Model download progress",
        );
        download_progress.setHidden(true);

        let app_path_label = row_detail(&helpers, frame(GUTTER + 18.0, 50.0, 196.0, 22.0), "");

        let repair_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Continue"),
                Some(target),
                Some(sel!(performRepair:)),
                mtm,
            )
        };
        repair_button.setFrame(frame(WIDTH - GUTTER - 18.0 - 220.0, 46.0, 220.0, 30.0));
        helpers.addSubview(&repair_button);

        let reveal_btn = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Reveal App"),
                Some(target),
                Some(sel!(revealApp:)),
                mtm,
            )
        };
        reveal_btn.setFrame(frame(46.0, 12.0, 100.0, 26.0));
        helpers.addSubview(&reveal_btn);

        let copy_path_btn = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Copy App Path"),
                Some(target),
                Some(sel!(copyAppPath:)),
                mtm,
            )
        };
        copy_path_btn.setFrame(frame(154.0, 12.0, 114.0, 26.0));
        helpers.addSubview(&copy_path_btn);

        let reset_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Reset & Open Accessibility…"),
                Some(target),
                Some(sel!(resetAccessibility:)),
                mtm,
            )
        };
        reset_button.setFrame(frame(276.0, 12.0, 198.0, 26.0));
        helpers.addSubview(&reset_button);

        // Optional Dictation Test inset card
        card(&test_panel, mtm, frame(GUTTER, 0.0, CONTENT, 188.0));
        panel_heading(&test_panel, 154.0, "Test dictation", Topic::Test);
        let optional = label(
            &test_panel,
            mtm,
            "Optional",
            frame(WIDTH - GUTTER - 18.0 - 60.0, 154.0, 60.0, 20.0),
            12.0,
            Font::Medium,
        );
        optional.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let test_guidance = label(
            &test_panel,
            mtm,
            "Available when all required steps are complete.",
            frame(GUTTER + 18.0, 116.0, CONTENT - 36.0, 32.0),
            12.0,
            Font::Body,
        );
        test_guidance.setTextColor(Some(&NSColor::secondaryLabelColor()));

        // Labeled green Start and red Stop buttons per nemo-design-system conventions.
        let start_fill = colored_button_fill(&test_panel, mtm, frame(46.0, 78.0, 110.0, 28.0));
        let start_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Start"),
                Some(target),
                Some(sel!(startTest:)),
                mtm,
            )
        };
        start_button.setFrame(frame(46.0, 78.0, 110.0, 28.0));
        start_button.setBordered(false);
        start_button.setContentTintColor(Some(&NSColor::whiteColor()));
        start_button.setAccessibilityLabel(Some(&NSString::from_str("Start dictation test")));
        test_panel.addSubview(&start_button);

        let stop_fill = colored_button_fill(&test_panel, mtm, frame(166.0, 78.0, 110.0, 28.0));
        let stop_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Stop"),
                Some(target),
                Some(sel!(stopTest:)),
                mtm,
            )
        };
        stop_button.setFrame(frame(166.0, 78.0, 110.0, 28.0));
        stop_button.setBordered(false);
        stop_button.setContentTintColor(Some(&NSColor::whiteColor()));
        stop_button.setAccessibilityLabel(Some(&NSString::from_str("Stop dictation test")));
        test_panel.addSubview(&stop_button);

        let test_transcript = NSTextField::new(mtm);
        test_transcript.setFrame(frame(46.0, 14.0, CONTENT - 36.0, 52.0));
        test_transcript.setEditable(true);
        test_transcript.setBezeled(true);
        test_transcript.setDrawsBackground(true);
        test_transcript.setAccessibilityLabel(Some(&NSString::from_str("Dictation test field")));
        test_transcript
            .setPlaceholderString(Some(&NSString::from_str("Try speaking a short sentence")));
        test_panel.addSubview(&test_transcript);

        Self {
            checks,
            helpers,
            test_panel,
            disclosure,
            shortcut_hint,
            details_open: Cell::new(false),
            summary,
            setup_progress,
            steps,
            engine_status,
            repair_title,
            repair_guidance,
            download_progress,
            repair_button,
            reset_button,
            app_path_label,
            test_guidance,
            start_fill,
            start_button,
            stop_fill,
            stop_button,
            test_transcript,
        }
    }

    fn render(&self, snapshot: &SetupSnapshot, target: &PreferencesTarget) {
        let ready = snapshot.ready_count();
        self.setup_progress.setDoubleValue(ready as f64 / 3.0);
        let ready_for_test = snapshot.all_ready();
        let expanded = self.details_open.get();
        let show_helpers = !ready_for_test || expanded;
        self.checks.setFrameOrigin(objc2_foundation::NSPoint::new(
            0.,
            if ready_for_test { 220. } else { 440. },
        ));
        self.test_panel
            .setFrameOrigin(objc2_foundation::NSPoint::new(
                0.,
                if ready_for_test { 418. } else { 60. },
            ));
        self.helpers.setFrameOrigin(objc2_foundation::NSPoint::new(
            0.,
            if ready_for_test { 16. } else { 264. },
        ));
        self.helpers.setHidden(!show_helpers);
        self.shortcut_hint
            .setHidden(show_helpers || !snapshot.paste_enabled);
        self.engine_status.setHidden(!show_helpers);
        self.disclosure.setHidden(!ready_for_test);
        self.disclosure.setTitle(&NSString::from_str(if expanded {
            "Hide details and repair tools"
        } else {
            "Show details and repair tools"
        }));
        let summary = if ready_for_test {
            "Tap Right Option, say a sentence, then tap it again.".to_owned()
        } else {
            format!("{ready} of 3 required steps complete")
        };
        self.summary.setStringValue(&NSString::from_str(&summary));

        let active = snapshot.active_step_index();
        let model_complete = snapshot.model_ready && !snapshot.model_downloading;
        self.steps[0].render(
            &snapshot.microphone_status_text,
            snapshot.microphone_authorized,
            active == Some(0),
        );
        self.steps[1].render(
            if snapshot.shortcut_and_paste_ready() && !snapshot.paste_enabled {
                "Right Option active · Clipboard only"
            } else if snapshot.shortcut_and_paste_ready() {
                "Right Option active · Automatic paste on"
            } else {
                &snapshot.accessibility_status_text
            },
            snapshot.shortcut_and_paste_ready(),
            active == Some(1),
        );
        self.steps[2].render(
            if ready_for_test && !expanded {
                "Ready for offline dictation"
            } else {
                &snapshot.model_status_text
            },
            model_complete,
            active == Some(2),
        );

        let engine_ns = NSString::from_str(&snapshot.engine_status_text);
        self.engine_status.setStringValue(&engine_ns);
        self.engine_status.setToolTip(Some(&engine_ns));

        let app_ns = NSString::from_str(&snapshot.app_path_display);
        self.app_path_label.setStringValue(&app_ns);
        self.app_path_label.setToolTip(Some(&app_ns));

        let next_repair = snapshot.next_repair_action();
        target.ivars().repair_action.set(next_repair);

        let (card_title, guidance) = match next_repair {
            Some(RepairAction::RequestMicrophone) => (
                "Set up your microphone",
                "Nemo needs microphone access to record your voice. Continue to open the macOS prompt."
                    .to_owned(),
            ),
            Some(RepairAction::OpenMicrophoneSettings) => (
                "Set up your microphone",
                "Enable Nemo under Privacy & Security -> Microphone in System Settings."
                    .to_owned(),
            ),
            Some(RepairAction::OpenAccessibilitySettings) => (
                "Grant Accessibility access",
                "Enable Nemo under Privacy & Security -> Accessibility for Right Option and Auto-Paste."
                    .to_owned(),
            ),
            Some(RepairAction::ResetAndOpenAccessibility) => (
                "Refresh Accessibility for this build",
                "macOS may remember an older copy of Nemo. Reset removes its permission. Turn on this copy in Accessibility."
                    .to_owned(),
            ),
            Some(RepairAction::RelaunchApp) => (
                "Relaunch to finish Accessibility setup",
                "Accessibility is enabled and Right Option works now. macOS requires a quick relaunch to activate auto-paste."
                    .to_owned(),
            ),
            Some(RepairAction::DownloadModel) => (
                "Prepare the speech model",
                format!(
                    "Download and verify the pinned {MODEL_LABEL} speech weights before dictating."
                ),
            ),
            Some(RepairAction::CancelDownload) => {
                let msg = match snapshot.model_progress_fraction {
                    Some(pct) => format!(
                        "Downloading {MODEL_LABEL} weights ({pct}%)… Partial downloads are kept."
                    ),
                    None => {
                        format!("Downloading {MODEL_LABEL} weights… Partial downloads are kept.")
                    }
                };
                ("Preparing the speech model", msg)
            }
            None if !snapshot.shortcut_and_paste_ready() => (
                "Restart to finish Accessibility setup",
                "Accessibility is enabled and Right Option works now. Quit and reopen Nemo to activate auto-paste."
                    .to_owned(),
            ),
            None => (
                "Repair tools",
                "Reset removes Nemo’s Accessibility permission. Turn it on again in System Settings to restore shortcuts and paste."
                    .to_owned(),
            ),
        };
        self.repair_title
            .setStringValue(&NSString::from_str(card_title));
        let guidance_ns = NSString::from_str(&guidance);
        self.repair_guidance.setStringValue(&guidance_ns);
        self.repair_guidance.setToolTip(Some(&guidance_ns));

        self.download_progress
            .setHidden(!snapshot.model_downloading);
        if snapshot.model_downloading {
            let fraction =
                f64::from(snapshot.model_progress_fraction.unwrap_or(0).min(100)) / 100.0;
            self.download_progress.setDoubleValue(fraction);
        }

        self.repair_button.setHidden(next_repair.is_none());
        self.reset_button
            .setHidden(next_repair == Some(RepairAction::ResetAndOpenAccessibility));
        if let Some(repair) = next_repair {
            let primary = repair.is_primary();
            self.repair_button
                .setTitle(&NSString::from_str(repair.button_title()));
            self.repair_button
                .setBezelColor(primary.then(NSColor::controlAccentColor).as_deref());
            self.repair_button
                .setKeyEquivalent(&NSString::from_str(if primary { "\r" } else { "" }));
            self.repair_button.setEnabled(true);
        }

        // Dictation Test card
        let all_ready = snapshot.all_ready();
        let start_enabled = all_ready && !snapshot.busy && !snapshot.test_recording;
        let stop_enabled = snapshot.test_recording || snapshot.test_opening;

        let test_msg = if !all_ready {
            "Available when all required steps are complete."
        } else if snapshot.test_opening {
            "Opening mic… Wait for Listening before speaking."
        } else if snapshot.test_recording {
            "Listening… Click Stop when you finish speaking."
        } else if !snapshot.test_message.is_empty() {
            &snapshot.test_message
        } else if snapshot.busy {
            "Waiting for Nemo to finish…"
        } else if !snapshot.paste_enabled {
            "Clipboard only. Turn on automatic paste in Settings to test insertion."
        } else {
            "Click Start or focus the field and use Right Option. Wait for Listening before speaking."
        };
        self.test_guidance
            .setStringValue(&NSString::from_str(test_msg));

        self.start_fill
            .setFillColor(&NSColor::colorWithSRGBRed_green_blue_alpha(
                0.08,
                0.42,
                0.22,
                if start_enabled { 1.0 } else { 0.35 },
            ));
        self.start_button.setEnabled(start_enabled);

        self.stop_fill
            .setFillColor(&NSColor::colorWithSRGBRed_green_blue_alpha(
                0.67,
                0.15,
                0.21,
                if stop_enabled { 1.0 } else { 0.35 },
            ));
        self.stop_button.setEnabled(stop_enabled);

        self.test_transcript.setEnabled(all_ready);
    }
}

fn progress_bar(
    view: &NSView,
    mtm: MainThreadMarker,
    bounds: objc2_foundation::NSRect,
    accessibility_name: &str,
) -> Retained<NSProgressIndicator> {
    let progress = NSProgressIndicator::new(mtm);
    progress.setStyle(NSProgressIndicatorStyle::Bar);
    progress.setFrame(bounds);
    progress.setIndeterminate(false);
    progress.setMinValue(0.0);
    progress.setMaxValue(1.0);
    progress.setAccessibilityLabel(Some(&NSString::from_str(accessibility_name)));
    view.addSubview(&progress);
    progress
}

fn colored_button_fill(
    view: &NSView,
    mtm: MainThreadMarker,
    bounds: objc2_foundation::NSRect,
) -> Retained<NSBox> {
    let fill = NSBox::new(mtm);
    fill.setBoxType(NSBoxType::Custom);
    fill.setFrame(bounds);
    fill.setBorderWidth(0.0);
    fill.setCornerRadius(6.0);
    view.addSubview(&fill);
    fill
}

/// Shared native macOS Preferences window hosting **Settings** and **Setup & Repair**.
pub struct PreferencesWindow {
    pub window: Window,
    panes: [Retained<NSView>; 2],
    selected: Rc<Cell<Pane>>,
    navigation: Retained<NSSegmentedControl>,
    settings: SettingsViews,
    setup: SetupViews,
    target: Retained<PreferencesTarget>,
    last_setup: RefCell<Option<SetupSnapshot>>,
    last_settings: RefCell<Option<SettingsSnapshot>>,
}

impl PreferencesWindow {
    /// Construct the hidden Preferences window on the macOS main thread.
    pub fn new<T>(
        event_loop: &EventLoopWindowTarget<T>,
        on_action: impl Fn(PreferencesAction) + 'static,
    ) -> Result<Self> {
        let size = LogicalSize::new(WIDTH, PANE_HEIGHT + CHROME_HEIGHT);
        let window = WindowBuilder::new()
            .with_title("Nemo")
            .with_inner_size(size)
            .with_min_inner_size(size)
            .with_visible(false)
            .with_focused(false)
            .build(event_loop)?;
        let mtm =
            MainThreadMarker::new().expect("PreferencesWindow must be created on main thread");
        let view = unsafe { &*window.ns_view().cast::<NSView>() };
        if let Some(native) = view.window() {
            native.setCollectionBehavior(
                native.collectionBehavior() | NSWindowCollectionBehavior::FullScreenPrimary,
            );
        }
        background(view, mtm);

        // Centered, top-aligned 520 pt column supporting native resize and full-screen spaces.
        let column = NSView::initWithFrame(NSView::alloc(mtm), view.bounds());
        column.setAutoresizingMask(
            Resize::ViewMinXMargin | Resize::ViewMaxXMargin | Resize::ViewMinYMargin,
        );
        view.addSubview(&column);

        let selected = Rc::new(Cell::new(Pane::Settings));
        let target = PreferencesTarget::alloc(mtm).set_ivars(TargetIvars {
            on_action: Box::new(on_action),
            selected: Rc::clone(&selected),
            panes: RefCell::new(None),
            microphones: RefCell::new(Vec::new()),
            repair_action: Cell::new(None),
        });
        let target: Retained<PreferencesTarget> = unsafe { msg_send![super(target), init] };

        let titles = Pane::ALL.map(|pane| NSString::from_str(pane.title()));
        let navigation = unsafe {
            NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
                &NSArray::from_slice(&titles.each_ref().map(|t| &**t)),
                NSSegmentSwitchTracking::SelectOne,
                Some(&target),
                Some(sel!(selectPane:)),
                mtm,
            )
        };
        navigation.setFrame(frame(GUTTER, PANE_HEIGHT + 9.0, CONTENT, 29.0));
        navigation.setSegmentStyle(NSSegmentStyle::Rounded);
        navigation.setSegmentDistribution(NSSegmentDistribution::FillEqually);
        navigation.setAccessibilityLabel(Some(&NSString::from_str("Nemo sections")));
        navigation.setSelectedSegment(Pane::Settings as isize);
        column.addSubview(&navigation);

        let panes = Pane::ALL.map(|pane| {
            let page =
                NSView::initWithFrame(NSView::alloc(mtm), frame(0.0, 0.0, WIDTH, PANE_HEIGHT));
            page.setHidden(pane != Pane::Settings);
            column.addSubview(&page);
            page
        });
        *target.ivars().panes.borrow_mut() = Some([panes[0].clone(), panes[1].clone()]);

        let settings = SettingsViews::build(&panes[Pane::Settings as usize], &target);
        let setup = SetupViews::build(&panes[Pane::Setup as usize], &target);

        Ok(Self {
            window,
            panes,
            selected,
            navigation,
            settings,
            setup,
            target,
            last_setup: RefCell::new(None),
            last_settings: RefCell::new(None),
        })
    }

    pub fn window_id(&self) -> WindowId {
        self.window.id()
    }

    pub fn selected(&self) -> Pane {
        self.selected.get()
    }

    /// True iff the window is visible, not minimized, and currently displaying `pane`.
    pub fn is_visible(&self, pane: Pane) -> bool {
        self.window.is_visible() && !self.window.is_minimized() && self.selected() == pane
    }

    /// Switch the displayed pane programmatically without firing a redundant callback.
    pub fn select(&self, pane: Pane) {
        let previous = self.selected.replace(pane);
        if previous != pane {
            if previous == Pane::Setup {
                self.clear_test();
            }
            let previous_view = &self.panes[previous as usize];
            if let Some(window) = previous_view.window() {
                window.makeFirstResponder(Some(&self.navigation));
            }
            previous_view.setHidden(true);
            self.panes[pane as usize].setHidden(false);
            self.navigation.setSelectedSegment(pane as isize);
        }
    }

    /// Show, un-minimize, and focus the Preferences window on `pane`.
    pub fn show(&self, pane: Pane) {
        self.select(pane);
        if self.window.is_minimized() {
            self.window.set_minimized(false);
        }
        self.window.set_visible(true);
        self.window.set_focus();
    }

    pub fn toggle_details(&self) {
        self.setup.details_open.set(!self.setup.details_open.get());
        self.last_setup.borrow_mut().take();
    }

    /// The only write we perform on the test field is clearing it. Its
    /// contents must come from AppKit processing the actual paste.
    pub fn clear_test(&self) {
        let field = &self.setup.test_transcript;
        let empty = NSString::from_str("");
        if let Some(editor) = field.currentEditor() {
            editor.setString(&empty);
        }
        field.abortEditing();
        field.setStringValue(&empty);
    }

    pub fn begin_test(&self) -> bool {
        let field = &self.setup.test_transcript;
        if !self.is_visible(Pane::Setup) || !field.isEnabled() {
            return false;
        }
        self.clear_test();
        field
            .window()
            .is_some_and(|w| w.isKeyWindow() && w.makeFirstResponder(Some(field)))
            && self.test_focused()
    }

    pub fn test_focused(&self) -> bool {
        let field = &self.setup.test_transcript;
        self.is_visible(Pane::Setup)
            && field.window().is_some_and(|w| w.isKeyWindow())
            && field.currentEditor().is_some()
    }

    pub fn test_text(&self) -> String {
        self.setup
            .test_transcript
            .currentEditor()
            .map(|editor| editor.string().to_string())
            .unwrap_or_default()
    }

    /// Hide the Preferences window while keeping it alive for instant reopening.
    pub fn hide(&self) {
        self.window.set_visible(false);
    }

    /// Apply a new Setup & Repair snapshot, skipping AppKit mutations when unchanged.
    /// Returns `true` iff the UI was updated.
    pub fn apply_setup(&self, snapshot: &SetupSnapshot) -> bool {
        if self.last_setup.borrow().as_ref() == Some(snapshot) {
            return false;
        }
        self.setup.render(snapshot, &self.target);
        *self.last_setup.borrow_mut() = Some(snapshot.clone());
        true
    }

    /// Apply a new Settings snapshot, skipping AppKit mutations when unchanged.
    /// Returns `true` iff the UI was updated.
    pub fn apply_settings(&self, snapshot: &SettingsSnapshot) -> bool {
        if self.last_settings.borrow().as_ref() == Some(snapshot) {
            return false;
        }
        self.settings.render(snapshot, &self.target);
        *self.last_settings.borrow_mut() = Some(snapshot.clone());
        true
    }

    /// Capture the rendered Preferences window content view directly to an opaque PNG file.
    pub fn snapshot_png(&self, path: &Path) -> Result<()> {
        let view = unsafe { &*self.window.ns_view().cast::<NSView>() };
        if let Some(native) = view.window() {
            native.setOpaque(true);
            native.setBackgroundColor(Some(&NSColor::windowBackgroundColor()));
        }
        view.layoutSubtreeIfNeeded();
        view.display();
        let bounds = view.bounds();
        let bitmap = view
            .bitmapImageRepForCachingDisplayInRect(bounds)
            .context("create preferences bitmap image rep")?;
        view.cacheDisplayInRect_toBitmapImageRep(bounds, &bitmap);
        let png = unsafe {
            bitmap.representationUsingType_properties(
                NSBitmapImageFileType::PNG,
                &NSDictionary::new(),
            )
        }
        .context("encode preferences PNG")?;
        std::fs::write(path, png.to_vec())?;
        Ok(())
    }
}

/// Render offscreen PNG snapshots of the native **Settings** and **Setup & Repair** panes
/// configured for Cohere Transcribe 2 (2B) without touching any live daemon or requiring
/// Screen Recording permission.
pub fn render_preferences_preview_suite<T>(
    event_loop: &EventLoopWindowTarget<T>,
    output_dir: &Path,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(output_dir)?;
    let prefs = PreferencesWindow::new(event_loop, |_| {})?;
    // Set appearance on the hidden preview window only. Leave system and
    // application preferences untouched.
    if let Ok(theme) = std::env::var("NEMO_PREVIEW_APPEARANCE") {
        use objc2_app_kit::{
            NSAppearance, NSAppearanceCustomization, NSAppearanceNameAqua, NSAppearanceNameDarkAqua,
        };
        let name = match theme.as_str() {
            "light" => unsafe { NSAppearanceNameAqua },
            "dark" => unsafe { NSAppearanceNameDarkAqua },
            _ => anyhow::bail!("Expected light or dark preview appearance"),
        };
        if let Some(window) = prefs.panes[0].window() {
            window.setAppearance(NSAppearance::appearanceNamed(name).as_deref());
        }
    }

    let builtin_mic = Microphone {
        id: "coreaudio:BuiltInMicrophoneDevice".into(),
        name: "MacBook Pro Microphone".into(),
    };
    let inputs = Inputs {
        devices: vec![builtin_mic.clone()],
        default: Some(builtin_mic),
    };
    let settings_snap = SettingsSnapshot {
        engine_label: MODEL_LABEL.into(),
        inputs,
        selected_microphone: None,
        paste_enabled: true,
        remove_trailing_period: true,
        show_live_draft: true,
        clean_transcript: true,
        sound_pack_index: 0,
        sound_pack_labels: SoundPack::ALL
            .iter()
            .map(|p| p.label().to_owned())
            .collect(),
        idle_unload_secs: 300,
        launch_on_startup: true,
        launch_on_startup_available: true,
        compact_finish_cue: false,
        status_message: String::new(),
    };
    let setup_snap = SetupSnapshot {
        microphone_authorized: true,
        microphone_status_text: "Authorized".into(),
        microphone_can_request: false,
        accessibility_trusted: true,
        post_events_allowed: true,
        can_relaunch: true,
        adhoc_signed: false,
        accessibility_status_text: "Authorized (Right Option hotkey & auto-paste enabled)".into(),
        model_ready: true,
        model_downloading: false,
        model_progress_fraction: None,
        model_status_text: format!("Ready — {MODEL_STATUS_LABEL}"),
        engine_status_text: format!("Warm — {MODEL_LABEL} resident in Seatbelt sandbox"),
        test_recording: false,
        test_opening: false,
        test_message: String::new(),
        busy: false,
        paste_enabled: true,
        app_path_display: "~/Applications/Nemo.app".into(),
    };
    let clipboard_snap = SetupSnapshot {
        paste_enabled: false,
        test_message: "Copied only. Paste was not tested.".into(),
        ..setup_snap.clone()
    };
    let relaunch_snap = SetupSnapshot {
        post_events_allowed: false,
        accessibility_status_text: "Right Option active — relaunch Nemo to enable auto-paste"
            .into(),
        ..setup_snap.clone()
    };

    let adhoc_ax_snap = SetupSnapshot {
        accessibility_trusted: false,
        post_events_allowed: false,
        adhoc_signed: true,
        accessibility_status_text: "Turn on this copy of Nemo in Accessibility.".into(),
        ..setup_snap.clone()
    };

    let mut outputs = Vec::with_capacity(4);

    prefs.select(Pane::Settings);
    prefs.apply_settings(&settings_snap);
    let settings_path = output_dir.join("settings-cohere-2b.png");
    prefs.snapshot_png(&settings_path)?;
    outputs.push(settings_path);

    prefs.select(Pane::Setup);
    prefs.apply_setup(&setup_snap);
    let setup_path = output_dir.join("setup-cohere-2b.png");
    prefs.snapshot_png(&setup_path)?;
    outputs.push(setup_path);

    prefs.toggle_details();
    prefs.apply_setup(&setup_snap);
    let details = output_dir.join("setup-details.png");
    prefs.snapshot_png(&details)?;
    outputs.push(details);
    prefs.toggle_details();
    prefs.apply_setup(&clipboard_snap);
    let clipboard = output_dir.join("setup-clipboard.png");
    prefs.snapshot_png(&clipboard)?;
    outputs.push(clipboard);
    prefs.apply_setup(&relaunch_snap);
    let relaunch_path = output_dir.join("setup-relaunch-paste.png");
    prefs.snapshot_png(&relaunch_path)?;
    outputs.push(relaunch_path);

    prefs.apply_setup(&adhoc_ax_snap);
    let adhoc_path = output_dir.join("setup-adhoc-accessibility.png");
    prefs.snapshot_png(&adhoc_path)?;
    outputs.push(adhoc_path);

    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready_setup() -> SetupSnapshot {
        SetupSnapshot {
            microphone_authorized: true,
            microphone_status_text: "Ready".into(),
            microphone_can_request: false,
            accessibility_trusted: true,
            post_events_allowed: true,
            can_relaunch: true,
            adhoc_signed: false,
            accessibility_status_text: "Right Option · Automatic paste".into(),
            model_ready: true,
            model_downloading: false,
            model_progress_fraction: None,
            model_status_text: "Ready".into(),
            engine_status_text: MODEL_STATUS_LABEL.into(),
            test_recording: false,
            test_opening: false,
            test_message: String::new(),
            busy: false,
            paste_enabled: true,
            app_path_display: "/Applications/Nemo.app".into(),
        }
    }

    #[test]
    fn setup_snapshot_ready_count_only_tracks_three_required_checks() {
        let mut snap = ready_setup();
        assert_eq!(snap.ready_count(), 3);
        assert!(snap.all_ready());
        assert_eq!(snap.next_repair_action(), None);

        // Optional dictation test state must not change required step progress.
        snap.test_recording = true;
        snap.test_message = "hello".into();
        assert_eq!(snap.ready_count(), 3);
        assert!(snap.all_ready());

        // Active model download counts model as not ready and surfaces CancelDownload.
        snap.model_downloading = true;
        snap.model_progress_fraction = Some(42);
        assert_eq!(snap.ready_count(), 2);
        assert!(!snap.all_ready());
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::CancelDownload)
        );
        assert!(!RepairAction::CancelDownload.is_primary());
    }

    #[test]
    fn setup_snapshot_next_repair_action_follows_priority_order() {
        let mut snap = SetupSnapshot {
            microphone_authorized: false,
            microphone_status_text: "Permission needed".into(),
            microphone_can_request: true,
            accessibility_trusted: false,
            post_events_allowed: false,
            can_relaunch: true,
            adhoc_signed: false,
            accessibility_status_text: "Accessibility needed".into(),
            model_ready: false,
            model_downloading: false,
            model_progress_fraction: None,
            model_status_text: "Not downloaded".into(),
            engine_status_text: "Idle".into(),
            test_recording: false,
            test_opening: false,
            test_message: String::new(),
            busy: false,
            paste_enabled: true,
            app_path_display: "/Applications/Nemo.app".into(),
        };

        assert_eq!(snap.ready_count(), 0);
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::RequestMicrophone)
        );
        assert_eq!(
            RepairAction::RequestMicrophone.to_preferences_action(),
            PreferencesAction::RequestMicrophone
        );

        // Denied / non-requestable microphone opens System Settings.
        snap.microphone_can_request = false;
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::OpenMicrophoneSettings)
        );

        // Once mic is granted, Accessibility is next.
        snap.microphone_authorized = true;
        assert_eq!(snap.ready_count(), 1);
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::OpenAccessibilitySettings)
        );

        // Ad-hoc signed bundled builds promote the 1-click Reset & Open Accessibility action.
        snap.adhoc_signed = true;
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::ResetAndOpenAccessibility)
        );
        assert_eq!(
            RepairAction::ResetAndOpenAccessibility.to_preferences_action(),
            PreferencesAction::ResetAccessibility
        );
        assert_eq!(
            RepairAction::ResetAndOpenAccessibility.button_title(),
            "Reset & Open Accessibility…"
        );
        assert!(RepairAction::ResetAndOpenAccessibility.is_primary());
        snap.adhoc_signed = false;

        // Accessibility flipped live while macOS WindowServer PostEvent cache is still false -> RelaunchApp.
        snap.accessibility_trusted = true;
        assert_eq!(snap.ready_count(), 1);
        assert!(!snap.shortcut_and_paste_ready());
        assert_eq!(snap.active_step_index(), Some(1));
        assert_eq!(snap.next_repair_action(), Some(RepairAction::RelaunchApp));
        assert_eq!(
            RepairAction::RelaunchApp.button_title(),
            "Finish & Relaunch Nemo"
        );
        assert_eq!(
            RepairAction::RelaunchApp.to_preferences_action(),
            PreferencesAction::RelaunchApp
        );
        assert!(RepairAction::RelaunchApp.is_primary());

        // Without bundle relaunch capability, model download remains actionable.
        snap.can_relaunch = false;
        assert_eq!(snap.next_repair_action(), Some(RepairAction::DownloadModel));
        snap.can_relaunch = true;

        // Active download takes precedence over relaunch so we never interrupt a 4.3 GB transfer.
        snap.model_downloading = true;
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::CancelDownload)
        );
        snap.model_downloading = false;

        // Once PostEvent is active after relaunch, model download is next.
        snap.post_events_allowed = true;
        assert_eq!(snap.ready_count(), 2);
        assert!(snap.shortcut_and_paste_ready());
        assert_eq!(snap.next_repair_action(), Some(RepairAction::DownloadModel));
        assert!(RepairAction::DownloadModel.is_primary());

        // Once model is ready, no repair action remains.
        snap.model_ready = true;
        assert_eq!(snap.ready_count(), 3);
        assert!(snap.all_ready());
        assert_eq!(snap.next_repair_action(), None);
    }

    #[test]
    fn microphone_choice_handles_connected_disconnected_and_duplicate_names() {
        let usb = Microphone {
            id: "coreaudio:usb-1".into(),
            name: "USB Mic".into(),
        };
        let usb2 = Microphone {
            id: "coreaudio:usb-2".into(),
            name: "USB Mic".into(),
        };
        let missing = Microphone {
            id: "coreaudio:bt-old".into(),
            name: "Studio Headset".into(),
        };

        let mut inputs = Inputs {
            devices: vec![usb.clone(), usb2.clone()],
            default: Some(usb.clone()),
        };

        let choices = MicrophoneChoice::list(&inputs, Some(&missing));
        assert_eq!(
            choices,
            vec![
                MicrophoneChoice::SystemDefault,
                MicrophoneChoice::Connected(usb.clone()),
                MicrophoneChoice::Connected(usb2.clone()),
                MicrophoneChoice::Disconnected(missing.clone()),
            ]
        );
        assert_eq!(choices[0].microphone(), None);
        assert_eq!(choices[1].microphone(), Some(&usb));
        assert_eq!(choices[3].microphone(), Some(&missing));
        assert_eq!(choices[3].title(), "Studio Headset (disconnected)");

        let titles = MicrophoneChoice::unique_titles(&choices);
        assert_eq!(
            titles,
            vec![
                "System default",
                "USB Mic",
                "USB Mic (2)",
                "Studio Headset (disconnected)",
            ]
        );

        // Reconnecting the missing device turns it back into Connected without duplicating.
        inputs.devices.push(missing.clone());
        let reconnected = MicrophoneChoice::list(&inputs, Some(&missing));
        assert_eq!(reconnected.len(), 4);
        assert_eq!(reconnected[3], MicrophoneChoice::Connected(missing));
    }

    #[test]
    fn idle_unload_options_roundtrip_and_map_custom_values() {
        assert_eq!(
            IDLE_UNLOAD_OPTIONS,
            &[(0, "Off"), (60, "1 min"), (300, "5 min"), (900, "15 min")]
        );
        for (idx, &(secs, _)) in IDLE_UNLOAD_OPTIONS.iter().enumerate() {
            assert_eq!(idle_unload_index(secs), idx);
            assert_eq!(idle_unload_secs_for_index(idx), Some(secs));
        }
        assert_eq!(idle_unload_secs_for_index(99), None);
        // Nearest non-zero fallback for custom CLI timeouts.
        assert_eq!(idle_unload_index(45), 1); // 60 s ("1 min")
        assert_eq!(idle_unload_index(250), 2); // 300 s ("5 min")
        assert_eq!(idle_unload_index(1200), 3); // 900 s ("15 min")
    }

    #[test]
    fn settings_snapshot_tracks_cohere_engine_and_clean_mode() {
        let snap = SettingsSnapshot {
            engine_label: MODEL_LABEL.into(),
            inputs: Inputs::default(),
            selected_microphone: None,
            paste_enabled: true,
            remove_trailing_period: true,
            show_live_draft: true,
            clean_transcript: true,
            sound_pack_index: 0,
            sound_pack_labels: vec!["Handy Marimba".into()],
            idle_unload_secs: 300,
            launch_on_startup: false,
            launch_on_startup_available: false,
            compact_finish_cue: false,
            status_message: String::new(),
        };
        assert_eq!(snap.engine_label, "Cohere Transcribe 2 (2B)");
        assert!(snap.clean_transcript);
        assert_eq!(
            PreferencesAction::ToggleCleanTranscript(true),
            PreferencesAction::ToggleCleanTranscript(snap.clean_transcript)
        );
    }
}
