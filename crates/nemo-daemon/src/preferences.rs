//! Native, lazily built Settings. Pane controls emit typed actions and consume
//! diffed daemon snapshots. The synthetic preview never borrows real dictation text.
mod pages;
use crate::preview::{Appearance, Edge, Edit, Palette, Sensitivity, Shape, Waveform};
use crate::window_style::SIDEBAR;
use pages::{Navigation, SettingsViews};

use crate::{
    audio_devices::{Inputs, Microphone},
    engine_runtime::{EngineRuntime, RuntimeProblem},
    model_store::{MODEL_LABEL, MODEL_STATUS_LABEL},
    settings::{SoundPack, VoiceCleanup},
    window_style::{
        CONTENT, Font, GUTTER, ROW_TEXT_X, Topic, WIDTH, background, card, frame, image, label,
        page_heading, panel_heading, row_detail, row_heading,
    },
};
use anyhow::{Context, Result};
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions as Resize, NSBitmapImageFileType, NSBox, NSBoxType,
    NSButton, NSColor, NSImage, NSImageView, NSPopUpButton, NSProgressIndicator,
    NSProgressIndicatorStyle, NSScrollView, NSSegmentDistribution, NSSegmentStyle,
    NSSegmentSwitchTracking, NSSegmentedControl, NSSwitch, NSTextField, NSView,
    NSWindowCollectionBehavior,
};
use objc2_foundation::{NSArray, NSDictionary, NSObject, NSObjectProtocol, NSString};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    path::{Path, PathBuf},
};
use tao::{
    dpi::LogicalSize,
    event_loop::EventLoopWindowTarget,
    platform::macos::WindowExtMacOS,
    window::{Window, WindowBuilder, WindowId},
};

const PANE_HEIGHT: f64 = 696.;
const SETUP_Y_SHIFT: f64 = PANE_HEIGHT - 680.;
const PANE_COUNT: usize = 6;

/// Idle auto-unload options presented in the Settings pane picker.
pub const IDLE_UNLOAD_OPTIONS: [(u64, &str); 4] = [
    (0, "Never"),
    (60, "After 1 minute"),
    (300, "After 5 minutes"),
    (900, "After 15 minutes"),
];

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
    Dictation,
    TextAndPaste,
    Sounds,
    General,
    Customization,
    Setup,
}

impl Pane {
    const ALL: [Self; PANE_COUNT] = [
        Self::Dictation,
        Self::TextAndPaste,
        Self::Sounds,
        Self::General,
        Self::Customization,
        Self::Setup,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Dictation => "Dictation",
            Self::TextAndPaste => "Text & paste",
            Self::Sounds => "Sounds",
            Self::General => "General",
            Self::Customization => "Customization",
            Self::Setup => "Setup & repair",
        }
    }
}

/// Primary next repair step surfaced in the Setup & Repair pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairAction {
    RequestMicrophone,
    OpenMicrophoneSettings,
    ChooseInput,
    OpenAccessibilitySettings,
    ResetAndOpenAccessibility,
    RelaunchApp,
    DownloadModel,
    CancelDownload,
    /// Look again after the person installed what was missing.
    CheckEngine,
    /// Load the engine now, because only that shows whether it starts.
    StartEngine,
}

impl RepairAction {
    pub const fn to_preferences_action(self) -> PreferencesAction {
        match self {
            Self::RequestMicrophone => PreferencesAction::RequestMicrophone,
            Self::OpenMicrophoneSettings => PreferencesAction::OpenMicrophoneSettings,
            Self::ChooseInput => PreferencesAction::SelectPane(Pane::Dictation),
            Self::OpenAccessibilitySettings => PreferencesAction::OpenAccessibilitySettings,
            Self::ResetAndOpenAccessibility => PreferencesAction::ResetAccessibility,
            Self::RelaunchApp => PreferencesAction::RelaunchApp,
            Self::DownloadModel => PreferencesAction::DownloadModel,
            Self::CancelDownload => PreferencesAction::CancelDownload,
            Self::CheckEngine => PreferencesAction::CheckEngine,
            Self::StartEngine => PreferencesAction::StartEngine,
        }
    }

    pub const fn button_title(self) -> &'static str {
        match self {
            Self::RequestMicrophone => "Continue",
            Self::OpenMicrophoneSettings => "Open Microphone Settings",
            Self::ChooseInput => "Show Microphone Options",
            Self::OpenAccessibilitySettings => "Open Accessibility Settings",
            Self::ResetAndOpenAccessibility => "Reset & Open Accessibility…",
            Self::RelaunchApp => "Finish & Relaunch Nemo",
            Self::DownloadModel => "Prepare Model",
            Self::CancelDownload => "Cancel Download",
            Self::CheckEngine => "Check Again",
            Self::StartEngine => "Try Again",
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
    pub input_available: bool,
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
    pub engine: EngineRuntime,
    pub engine_status_text: String,
    pub test_recording: bool,
    pub test_opening: bool,
    pub test_message: String,
    pub busy: bool,
    pub paste_enabled: bool,
    pub app_path_display: String,
}

impl SetupSnapshot {
    fn microphone_ready(&self) -> bool {
        self.microphone_authorized && self.input_available
    }

    /// True iff both Accessibility trust and WindowServer `PostEvent` access are active.
    pub fn shortcut_and_paste_ready(&self) -> bool {
        self.accessibility_trusted && self.post_events_allowed
    }

    /// The weights are here and the engine that runs them can start.
    fn speech_ready(&self) -> bool {
        self.model_ready && !self.model_downloading && self.engine == EngineRuntime::Ready
    }

    /// Count of completed required checks (Microphone, Shortcut & paste, Speech model).
    /// Optional dictation test state never contributes to setup progress.
    pub fn ready_count(&self) -> usize {
        usize::from(self.microphone_ready())
            + usize::from(self.shortcut_and_paste_ready())
            + usize::from(self.speech_ready())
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
        if !self.input_available {
            return Some(RepairAction::ChooseInput);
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
        // Ask for a 4.3 GB download only once the engine could use it.
        match self.engine {
            EngineRuntime::Unavailable(RuntimeProblem::StartFailed) => {
                return Some(RepairAction::StartEngine);
            }
            EngineRuntime::Unavailable(_) => return Some(RepairAction::CheckEngine),
            EngineRuntime::Checking | EngineRuntime::Ready => {}
        }
        if !self.model_ready {
            return Some(RepairAction::DownloadModel);
        }
        None
    }

    fn active_step_index(&self) -> Option<usize> {
        if self.model_downloading {
            Some(2)
        } else if !self.microphone_ready() {
            Some(0)
        } else if !self.shortcut_and_paste_ready() {
            Some(1)
        } else if !self.speech_ready() {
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
    pub voice_cleanup: VoiceCleanup,
    pub cleanup_available: bool,
    pub paste_enabled: bool,
    pub remove_trailing_period: bool,
    pub show_live_draft: bool,
    pub preview: Appearance,
    pub clean_transcript: bool,
    pub sound_pack_index: usize,
    pub sound_pack_labels: Vec<String>,
    pub idle_unload_secs: u64,
    pub launch_on_startup: bool,
    pub launch_on_startup_available: bool,
    pub compact_finish_cue: bool,
    pub status_message: String,
}

/// User actions emitted by controls in the Settings window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreferencesAction {
    SelectPane(Pane),
    SelectMicrophone(Option<Microphone>),
    SelectVoiceCleanup(VoiceCleanup),
    TogglePaste(bool),
    ToggleRemoveTrailingPeriod(bool),
    ToggleShowLiveDraft(bool),
    EditPreview(Edit),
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
    CheckEngine,
    StartEngine,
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

    picker: std::cell::OnceCell<pages::Picker>,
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
        fn select_pane(&self, sender: &NSButton) {
            if let Some(&pane) = Pane::ALL.get(sender.tag() as usize) {
                (self.ivars().on_action)(PreferencesAction::SelectPane(pane));
            }
        }

        #[unsafe(method(showChoices:))]
        fn show_choices(&self, sender: &NSSegmentedControl) {
            self.picker().show(sender.selectedSegment() as usize);
        }

        #[unsafe(method(showFamily:))]
        fn show_family(&self, sender: &NSSegmentedControl) {
            self.picker().browse(sender.selectedSegment() as usize);
        }

        #[unsafe(method(choosePreview:))]
        fn choose_preview(&self, sender: &NSButton) {
            if let Some(edit) = self.picker().choice(sender.tag() as usize) {
                (self.ivars().on_action)(PreferencesAction::EditPreview(edit));
            }
        }

        #[unsafe(method(selectEdge:))]
        fn select_edge(&self, sender: &NSSegmentedControl) {
            if let Some(&edge) = Edge::ALL.get(sender.selectedSegment() as usize) {
                (self.ivars().on_action)(PreferencesAction::EditPreview(Edit::Edge(edge)));
            }
        }

        #[unsafe(method(selectSensitivity:))]
        fn select_sensitivity(&self, sender: &NSPopUpButton) {
            if let Some(&sensitivity) = Sensitivity::ALL.get(sender.indexOfSelectedItem() as usize) {
                (self.ivars().on_action)(PreferencesAction::EditPreview(Edit::Sensitivity(
                    sensitivity,
                )));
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

        #[unsafe(method(selectVoiceCleanup:))]
        fn select_voice_cleanup(&self, sender: &NSPopUpButton) {
            if let Some(&mode) = VoiceCleanup::ALL.get(sender.indexOfSelectedItem() as usize) {
                (self.ivars().on_action)(PreferencesAction::SelectVoiceCleanup(mode));
            }
        }

        #[unsafe(method(togglePaste:))]
        fn toggle_paste(&self, sender: &NSSegmentedControl) {
            (self.ivars().on_action)(PreferencesAction::TogglePaste(sender.selectedSegment() == 0));
        }

        #[unsafe(method(togglePeriod:))]
        fn toggle_period(&self, sender: &NSSwitch) {
            (self.ivars().on_action)(PreferencesAction::ToggleRemoveTrailingPeriod(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(toggleLiveDraft:))]
        fn toggle_live_draft(&self, sender: &NSSegmentedControl) {
            (self.ivars().on_action)(PreferencesAction::ToggleShowLiveDraft(sender.selectedSegment() == 0));
        }

        #[unsafe(method(toggleCleanTranscript:))]
        fn toggle_clean_transcript(&self, sender: &NSSwitch) {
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
        fn toggle_startup(&self, sender: &NSSwitch) {
            (self.ivars().on_action)(PreferencesAction::ToggleLaunchOnStartup(
                sender.state() == 1,
            ));
        }

        #[unsafe(method(toggleCompactFinishCue:))]
        fn toggle_compact_finish_cue(&self, sender: &NSSwitch) {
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
            frame(WIDTH - GUTTER - 34.0, y + 8.0, 18.0, 18.0),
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
        page_heading(view, Pane::Setup.title());

        let summary = label(
            view,
            mtm,
            "0 of 3 required steps complete",
            frame(GUTTER, 600.0 + SETUP_Y_SHIFT, CONTENT, 20.0),
            13.0,
            Font::Medium,
        );
        summary.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let setup_progress = progress_bar(
            view,
            mtm,
            frame(GUTTER, 585.0 + SETUP_Y_SHIFT, CONTENT, 10.0),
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
        card(&checks, mtm, frame(GUTTER, 0., CONTENT, 182.));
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
        disclosure.setFrame(frame(GUTTER, 181., 246., 28.));
        view.addSubview(&disclosure);
        let shortcut_hint = label(
            view,
            mtm,
            "In other apps, stop with Right Command + Right Option to paste an M4A recording. Review the attachment before sending.",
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

        let engine_status = row_detail(&checks, frame(ROW_TEXT_X, 5.0, CONTENT - 68.0, 18.0), "");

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
        let start_fill = colored_button_fill(&test_panel, mtm, frame(50.0, 78.0, 110.0, 28.0));
        let start_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Start"),
                Some(target),
                Some(sel!(startTest:)),
                mtm,
            )
        };
        start_button.setFrame(frame(50.0, 78.0, 110.0, 28.0));
        start_button.setBordered(false);
        start_button.setContentTintColor(Some(&NSColor::whiteColor()));
        start_button.setAccessibilityLabel(Some(&NSString::from_str("Start dictation test")));
        test_panel.addSubview(&start_button);

        let stop_fill = colored_button_fill(&test_panel, mtm, frame(170.0, 78.0, 110.0, 28.0));
        let stop_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Stop"),
                Some(target),
                Some(sel!(stopTest:)),
                mtm,
            )
        };
        stop_button.setFrame(frame(170.0, 78.0, 110.0, 28.0));
        stop_button.setBordered(false);
        stop_button.setContentTintColor(Some(&NSColor::whiteColor()));
        stop_button.setAccessibilityLabel(Some(&NSString::from_str("Stop dictation test")));
        test_panel.addSubview(&stop_button);

        let test_transcript = NSTextField::new(mtm);
        test_transcript.setFrame(frame(GUTTER + 18., 14.0, CONTENT - 36.0, 52.0));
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
        self.setup_progress.setHidden(ready_for_test);
        let expanded = self.details_open.get();
        let show_helpers = !ready_for_test || expanded;
        self.checks.setFrameOrigin(objc2_foundation::NSPoint::new(
            0.,
            if ready_for_test { 213. } else { 221. },
        ));
        self.test_panel
            .setFrameOrigin(objc2_foundation::NSPoint::new(
                0.,
                if ready_for_test { 406. } else { 20. },
            ));
        self.helpers.setFrameOrigin(objc2_foundation::NSPoint::new(
            0.,
            if ready_for_test { 12. } else { 414. },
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
        self.steps[0].render(
            if snapshot.microphone_authorized && !snapshot.input_available {
                "No input. Connect a microphone."
            } else {
                &snapshot.microphone_status_text
            },
            snapshot.microphone_ready(),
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
            snapshot.speech_ready(),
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
            Some(RepairAction::ChooseInput) => (
                "Connect a microphone",
                "Nemo has permission, but there’s no audio input. Connect a microphone, then check the selected input in Dictation.".to_owned(),
            ),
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
            Some(RepairAction::CheckEngine | RepairAction::StartEngine) => {
                let problem = snapshot.engine.problem().unwrap_or(RuntimeProblem::StartFailed);
                // Never break a command across two lines.
                let guidance = problem
                    .guidance()
                    .replace("cargo xtask setup", "cargo\u{a0}xtask\u{a0}setup")
                    .replace("brew install uv", "brew\u{a0}install\u{a0}uv")
                    .replace("uv cache clean", "uv\u{a0}cache\u{a0}clean");
                (problem.title(), guidance)
            }
            None if !snapshot.shortcut_and_paste_ready() => (
                "Restart to finish Accessibility setup",
                "Accessibility is enabled and Right Option works now. Quit and reopen Nemo to activate auto-paste."
                    .to_owned(),
            ),
            None if snapshot.engine == EngineRuntime::Checking => (
                "Checking the speech engine",
                "Nemo is making sure its speech engine can start on this Mac. This usually takes a moment, or up to a minute if Nemo has to repair it."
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

impl PreferencesTarget {
    fn picker(&self) -> &pages::Picker {
        self.ivars()
            .picker
            .get()
            .expect("Picker installed with Settings controls")
    }
}

/// Shared native macOS Preferences window hosting **Settings** and **Setup & Repair**.
pub struct PreferencesWindow {
    pub window: Window,
    panes: [Retained<NSView>; PANE_COUNT],
    selected: Cell<Pane>,
    navigation: Navigation,
    settings: SettingsViews,
    setup: SetupViews,
    target: Retained<PreferencesTarget>,
    last_setup: RefCell<Option<SetupSnapshot>>,
    last_settings: RefCell<Option<SettingsSnapshot>>,
}

// Keep the page anchored to its top edge as the window shrinks or grows.
// The inner page retains standard bottom-left AppKit coordinates.
define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    struct PageDocument;
    unsafe impl NSObjectProtocol for PageDocument {}
    impl PageDocument {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool { true }
    }
);

impl PreferencesWindow {
    /// Construct the hidden Preferences window on the macOS main thread.
    pub fn new<T>(
        event_loop: &EventLoopWindowTarget<T>,
        on_action: impl Fn(PreferencesAction) + 'static,
    ) -> Result<Self> {
        let size = LogicalSize::new(WIDTH + SIDEBAR, PANE_HEIGHT);
        let window = WindowBuilder::new()
            .with_title("Nemo")
            .with_inner_size(size)
            .with_min_inner_size(LogicalSize::new(WIDTH + SIDEBAR, 500.))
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

        let selected = Cell::new(Pane::Dictation);
        let target = PreferencesTarget::alloc(mtm).set_ivars(TargetIvars {
            on_action: Box::new(on_action),
            picker: std::cell::OnceCell::new(),
            microphones: RefCell::new(Vec::new()),
            repair_action: Cell::new(None),
        });
        let target: Retained<PreferencesTarget> = unsafe { msg_send![super(target), init] };
        let navigation = Navigation::new(view, &target);
        // Flexible margins split space in proportion to their initial sizes.
        // Start both at zero inside the detail area, excluding the sidebar.
        let detail =
            NSView::initWithFrame(NSView::alloc(mtm), frame(SIDEBAR, 0., WIDTH, PANE_HEIGHT));
        detail.setAutoresizingMask(Resize::ViewWidthSizable | Resize::ViewHeightSizable);
        view.addSubview(&detail);
        let panes = Pane::ALL.map(|pane| {
            let page = NSView::initWithFrame(NSView::alloc(mtm), frame(0., 0., WIDTH, PANE_HEIGHT));
            let scroll = NSScrollView::initWithFrame(
                NSScrollView::alloc(mtm),
                frame(0., 0., WIDTH, PANE_HEIGHT),
            );
            scroll.setDrawsBackground(false);
            scroll.setHasVerticalScroller(true);
            scroll.setAutohidesScrollers(true);
            scroll.setAutoresizingMask(
                Resize::ViewMinXMargin | Resize::ViewMaxXMargin | Resize::ViewHeightSizable,
            );
            let doc: Retained<PageDocument> = unsafe {
                msg_send![super(PageDocument::alloc(mtm).set_ivars(())), initWithFrame: page.frame()]
            };
            doc.addSubview(&page);
            scroll.setDocumentView(Some(&doc));
            scroll.setHidden(pane != Pane::Dictation);
            detail.addSubview(&scroll);
            (page, scroll)
        });
        let settings = SettingsViews::build(&panes, &target);
        let setup = SetupViews::build(&panes[Pane::Setup as usize].0, &target);
        let panes = panes.map(|(_, scroll)| Retained::into_super(scroll));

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

    pub fn visible(&self) -> bool {
        self.window.is_visible() && !self.window.is_minimized()
    }

    /// True iff the window is visible, not minimized, and currently displaying `pane`.
    pub fn is_visible(&self, pane: Pane) -> bool {
        self.visible() && self.selected() == pane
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
                window.makeFirstResponder(Some(&self.navigation.buttons[pane as usize]));
            }
            previous_view.setHidden(true);
            self.panes[pane as usize].setHidden(false);
            self.navigation.select(pane);
            self.refresh_preview_motion();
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
        self.refresh_preview_motion();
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
        self.settings.set_preview_active(false);
        self.window.set_visible(false);
    }

    pub fn refresh_preview_motion(&self) {
        self.settings
            .set_preview_active(self.is_visible(Pane::Customization));
    }

    /// Apply a new Setup & Repair snapshot, skipping AppKit mutations when unchanged.
    /// Returns `true` iff the UI was updated.
    pub fn apply_setup(&self, snapshot: &SetupSnapshot) -> bool {
        if self.last_setup.borrow().as_ref() == Some(snapshot) {
            return false;
        }
        self.navigation.ready(snapshot.all_ready());
        self.setup.render(snapshot, &self.target);
        *self.last_setup.borrow_mut() = Some(snapshot.clone());
        true
    }

    /// The isolated playback fixture uses the production picker without
    /// enabling unrelated setup actions, input devices or delivery.
    pub fn show_preview_example(&self, look: Appearance, show: bool) {
        self.window.set_title("Nemo — Silent preview");
        self.navigation.preview_only();
        self.apply_preview(look, show);
        self.show(Pane::Customization);
    }

    /// A live style edit does not invalidate microphone or startup settings.
    pub fn apply_preview(&self, look: Appearance, show: bool) {
        self.settings.render_preview(look, show, &self.target);
        if let Some(last) = self.last_settings.borrow_mut().as_mut() {
            last.preview = look;
            last.show_live_draft = show;
        }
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
    let actions = std::rc::Rc::new(RefCell::new(Vec::new()));
    let sink = actions.clone();
    let prefs = PreferencesWindow::new(event_loop, move |action| sink.borrow_mut().push(action))?;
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
        voice_cleanup: VoiceCleanup::Off,
        cleanup_available: true,
        paste_enabled: true,
        remove_trailing_period: true,
        show_live_draft: true,
        preview: Appearance::default(),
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
        input_available: true,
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
        engine: EngineRuntime::Ready,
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

    let mut outputs = Vec::new();
    prefs.apply_setup(&setup_snap);

    prefs.select(Pane::Dictation);
    prefs.apply_settings(&settings_snap);
    let settings_path = output_dir.join("settings-cohere-2b.png");
    prefs.snapshot_png(&settings_path)?;
    outputs.push(settings_path);
    let enabled = SettingsSnapshot {
        voice_cleanup: VoiceCleanup::Both,
        ..settings_snap.clone()
    };
    prefs.apply_settings(&enabled);
    let cleanup_path = output_dir.join("settings-voice-cleanup.png");
    prefs.snapshot_png(&cleanup_path)?;
    outputs.push(cleanup_path);
    prefs.apply_settings(&settings_snap);
    for (pane, name) in [
        (Pane::TextAndPaste, "text"),
        (Pane::Sounds, "sounds"),
        (Pane::General, "general"),
        (Pane::Customization, "customization"),
    ] {
        prefs.select(pane);
        let path = output_dir.join(format!("settings-{name}.png"));
        prefs.snapshot_png(&path)?;
        outputs.push(path);
    }
    prefs.select(Pane::Customization);
    let mut alternate = settings_snap.clone();
    // Check every combination. Save each color once and each shape in every layout.
    let mut shapes = Vec::new();
    for &color in Palette::ALL {
        let new_shape = !shapes.contains(&color.preset(Edge::Top).shape);
        shapes.push(color.preset(Edge::Top).shape);
        for edge in Edge::ALL {
            alternate.preview = color.preset(edge);
            for (show, mode) in [(true, "draft"), (false, "meter")] {
                alternate.show_live_draft = show;
                prefs.apply_settings(&alternate);
                prefs.settings.verify_preview(alternate.preview, show)?;
                prefs.target.picker().verify(alternate.preview)?;
                if new_shape || (edge == Edge::Top && show) {
                    let path = output_dir.join(format!("settings-{color:?}-{edge:?}-{mode}.png"));
                    prefs.snapshot_png(&path)?;
                    outputs.push(path);
                }
            }
        }
    }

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

    // A first launch, then every reason the engine cannot start.
    let engine_snap = |engine: EngineRuntime, status: &str| SetupSnapshot {
        model_status_text: format!("Downloaded — {MODEL_STATUS_LABEL}"),
        engine,
        engine_status_text: status.into(),
        ..setup_snap.clone()
    };
    let first_launch = SetupSnapshot {
        microphone_authorized: false,
        microphone_can_request: true,
        microphone_status_text: "Permission not requested yet".into(),
        accessibility_trusted: false,
        post_events_allowed: false,
        accessibility_status_text: "Enable in Privacy & Security → Accessibility".into(),
        model_ready: false,
        model_status_text: "Not downloaded yet (4.3 GB)".into(),
        engine_status_text: "Loads on demand in a local sandbox".into(),
        ..setup_snap.clone()
    };
    let mut states = vec![
        ("first-launch".to_owned(), first_launch),
        (
            "engine-checking".to_owned(),
            engine_snap(
                EngineRuntime::Checking,
                "Checking whether the speech engine can start…",
            ),
        ),
    ];
    for problem in [
        RuntimeProblem::AppIncomplete,
        RuntimeProblem::UvMissing,
        RuntimeProblem::PackagesMissing,
        RuntimeProblem::PackagesBroken,
        RuntimeProblem::StartFailed,
    ] {
        states.push((
            format!("engine-{}", problem.code().replace('_', "-")),
            engine_snap(EngineRuntime::Unavailable(problem), problem.summary()),
        ));
    }
    for (name, snapshot) in states {
        prefs.apply_setup(&snapshot);
        anyhow::ensure!(
            !prefs.setup.start_button.isEnabled(),
            "Test dictation must be disabled for {name}"
        );
        anyhow::ensure!(
            prefs.setup.repair_button.isHidden() == (snapshot.engine == EngineRuntime::Checking),
            "Unexpected repair button for {name}"
        );
        let path = output_dir.join(format!("setup-{name}.png"));
        prefs.snapshot_png(&path)?;
        outputs.push(path);
    }

    prefs.select(Pane::Dictation);
    prefs.apply_setup(&SetupSnapshot {
        input_available: false,
        ..setup_snap.clone()
    });
    alternate = settings_snap.clone();
    alternate.inputs = Inputs {
        devices: vec![],
        default: None,
    };
    alternate.paste_enabled = false;
    alternate.cleanup_available = false;
    alternate.voice_cleanup = VoiceCleanup::Both;
    prefs.apply_settings(&alternate);
    prefs.settings.verify_cleanup_recovery()?;
    alternate.voice_cleanup = VoiceCleanup::Off;
    alternate.sound_pack_index = SoundPack::ALL
        .iter()
        .position(|s| *s == SoundPack::Off)
        .unwrap();
    alternate.launch_on_startup_available = false;
    prefs.apply_settings(&alternate);
    prefs.settings.verify_unavailable()?;
    anyhow::ensure!(
        !prefs.setup.start_button.isEnabled(),
        "Test dictation must be disabled without an input"
    );
    let path = output_dir.join("settings-disconnected.png");
    prefs.snapshot_png(&path)?;
    outputs.push(path);
    // Send only to the private target above. Never invoke daemon services.
    prefs.apply_setup(&setup_snap);
    prefs.apply_settings(&settings_snap);
    prefs.settings.verify_controls(&actions, &prefs.target)?;
    for (i, btn) in prefs.navigation.buttons.iter().enumerate() {
        unsafe {
            btn.sendAction_to(btn.action(), btn.target().as_deref());
        }
        anyhow::ensure!(
            actions.borrow_mut().pop() == Some(PreferencesAction::SelectPane(Pane::ALL[i])),
            "Navigation action mismatch"
        );
    }
    anyhow::ensure!(actions.borrow().is_empty(), "Duplicate settings action");
    // Discard the simulated edits before inspecting the short layout.
    prefs.settings.render(&settings_snap, &prefs.target);
    if let Some(window) = prefs.panes[0].window() {
        let mut mix = settings_snap.clone();
        mix.preview = Palette::Aurora.preset(Edge::Top);
        prefs.apply_settings(&mix);
        prefs.select(Pane::Customization);
        let picker = prefs.target.picker();
        for (tab, name) in ["presets", "color", "shape", "waveform"].iter().enumerate() {
            picker.show(tab);
            picker.verify(mix.preview)?;
            let path = output_dir.join(format!("picker-{name}.png"));
            prefs.snapshot_png(&path)?;
            outputs.push(path);
            for (i, family) in picker.family_names().into_iter().enumerate() {
                picker.browse(i);
                picker.verify(mix.preview)?;
                let family = family.to_lowercase().replace(" & ", "-");
                let path = output_dir.join(format!("picker-{name}-{family}.png"));
                prefs.snapshot_png(&path)?;
                outputs.push(path);
            }
        }
        mix.preview.shape = Shape::Cut;
        mix.preview.waveform = Waveform::Silk;
        prefs.apply_settings(&mix);
        picker.verify(mix.preview)?;
        // The longest names have to fit beside the sensitivity menu.
        mix.preview = Appearance {
            color: Palette::Hydrangea,
            shape: Shape::Panorama,
            waveform: Waveform::Honeycomb,
            sensitivity: Sensitivity::High,
            ..mix.preview
        };
        prefs.apply_settings(&mix);
        picker.verify(mix.preview)?;
        let path = output_dir.join("picker-custom.png");
        prefs.snapshot_png(&path)?;
        outputs.push(path);
        // The longest names still fit on one line.
        mix.preview.color = Palette::Hydrangea;
        mix.preview.shape = Shape::Panorama;
        mix.preview.waveform = Waveform::Honeycomb;
        prefs.apply_settings(&mix);
        picker.verify(mix.preview)?;
        mix.preview = Palette::Aurora.preset(Edge::Top);
        prefs.apply_settings(&mix);
        picker.show(0);
        for (width, height) in [(1312., 822.), (1121., 700.), (SIDEBAR + WIDTH, 500.)] {
            window.setContentSize(objc2_foundation::NSSize::new(width, height));
            let root = unsafe { &*prefs.window.ns_view().cast::<NSView>() };
            root.layoutSubtreeIfNeeded();
            for pane in &prefs.panes {
                let detail = unsafe { pane.superview() }.context("Settings detail area")?;
                let left = detail.frame().origin.x + pane.frame().min().x - SIDEBAR;
                let right =
                    root.bounds().size.width - detail.frame().origin.x - pane.frame().max().x;
                anyhow::ensure!(
                    left >= -0.5 && (left - right).abs() <= 1.,
                    "Off-center settings pane at {width} pt: margins {left}, {right}"
                );
            }
            if width == 1312. {
                let path = output_dir.join("settings-fullscreen.png");
                prefs.snapshot_png(&path)?;
                outputs.push(path);
            }
        }
        prefs.select(Pane::Dictation);
        let path = output_dir.join("settings-short.png");
        prefs.snapshot_png(&path)?;
        outputs.push(path);
        prefs.select(Pane::Customization);
        let path = output_dir.join("settings-customization-short.png");
        prefs.snapshot_png(&path)?;
        outputs.push(path);
        for pane in &prefs.panes {
            let scroll = pane
                .downcast_ref::<NSScrollView>()
                .context("Settings scroll view")?;
            let visible = scroll.documentVisibleRect();
            anyhow::ensure!(
                visible.size.height <= 500. && visible.origin.y.abs() < 1.,
                "Short window opened off the top of the page: {visible:?}"
            );
        }
    }

    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready_setup() -> SetupSnapshot {
        SetupSnapshot {
            microphone_authorized: true,
            input_available: true,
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
            engine: EngineRuntime::Ready,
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
    fn microphone_permission_without_a_device_is_not_ready() {
        let mut snap = ready_setup();
        snap.input_available = false;
        assert_eq!(snap.ready_count(), 2);
        assert_eq!(snap.next_repair_action(), Some(RepairAction::ChooseInput));
        assert_eq!(snap.active_step_index(), Some(0));
        snap.input_available = true;
        assert!(snap.all_ready());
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
    fn speech_is_not_ready_while_the_engine_cannot_start() {
        let mut snap = ready_setup();
        for engine in [
            EngineRuntime::Checking,
            EngineRuntime::Unavailable(RuntimeProblem::UvMissing),
            EngineRuntime::Unavailable(RuntimeProblem::StartFailed),
        ] {
            snap.engine = engine;
            assert_eq!(snap.ready_count(), 2, "{engine:?}");
            assert_eq!(snap.active_step_index(), Some(2), "{engine:?}");
        }
        snap.engine = EngineRuntime::Checking;
        assert_eq!(snap.next_repair_action(), None);

        // Fix the engine before asking for a 4.3 GB download.
        snap.engine = EngineRuntime::Unavailable(RuntimeProblem::UvMissing);
        snap.model_ready = false;
        assert_eq!(snap.next_repair_action(), Some(RepairAction::CheckEngine));
        assert_eq!(
            RepairAction::CheckEngine.to_preferences_action(),
            PreferencesAction::CheckEngine
        );
        snap.engine = EngineRuntime::Unavailable(RuntimeProblem::StartFailed);
        assert_eq!(snap.next_repair_action(), Some(RepairAction::StartEngine));
        assert_eq!(
            RepairAction::StartEngine.to_preferences_action(),
            PreferencesAction::StartEngine
        );
        // Permissions still come first, and never interrupt a running download.
        snap.model_downloading = true;
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::CancelDownload)
        );
        snap.model_downloading = false;
        snap.accessibility_trusted = false;
        assert_eq!(
            snap.next_repair_action(),
            Some(RepairAction::OpenAccessibilitySettings)
        );
    }

    #[test]
    fn setup_snapshot_next_repair_action_follows_priority_order() {
        let mut snap = SetupSnapshot {
            microphone_authorized: false,
            input_available: true,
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
            engine: EngineRuntime::Ready,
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
            [
                (0, "Never"),
                (60, "After 1 minute"),
                (300, "After 5 minutes"),
                (900, "After 15 minutes")
            ]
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
            voice_cleanup: VoiceCleanup::Off,
            cleanup_available: true,
            paste_enabled: true,
            remove_trailing_period: true,
            show_live_draft: true,
            preview: Appearance::default(),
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
