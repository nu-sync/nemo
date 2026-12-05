use crate::{
    config::Config,
    permissions::{Microphone, MicrophonePrompt, Snapshot},
    readiness::{Activity, Blocker, Readiness},
    window_style::{
        CONTENT, Font, GUTTER, ROW_TEXT_X, Topic, WIDTH, card, frame, image, label, page_heading,
        panel_heading, row_detail, row_heading,
    },
};
use anyhow::Result;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained, runtime::ProtocolObject, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSAlert, NSAlertSecondButtonReturn, NSApplication, NSBox, NSBoxType, NSButton,
    NSColor, NSDragOperation, NSDraggingContext, NSDraggingItem, NSDraggingSession,
    NSDraggingSource, NSEvent, NSImage, NSImageView, NSModalResponseOK, NSOpenPanel,
    NSProgressIndicator, NSProgressIndicatorStyle, NSRunningApplication, NSTextField, NSView,
    NSWorkspace,
};
use objc2_foundation::{
    NSArray, NSBundle, NSObject, NSObjectProtocol, NSPoint, NSRect, NSString, NSURL,
};
use std::{cell::Cell, path::PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    RequestMicrophone,
    MicrophoneSettings,
    AccessibilitySettings,
    ResetAccessibility,
    RevealApp,
    CopyAppPath,
    InputSettings,
    Download,
    CancelDownload,
    PrepareRuntime,
    ChooseUpdate,
    StartTest,
    StopTest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryTarget {
    Clipboard,
    Field,
    FrontmostApp,
}

impl DeliveryTarget {
    pub fn for_recording(paste: bool, started_in_setup: bool, field_focused: bool) -> Self {
        match (paste, started_in_setup, field_focused) {
            (false, _, _) | (true, true, false) => Self::Clipboard,
            (true, true, true) => Self::Field,
            (true, false, _) => Self::FrontmostApp,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RuntimePreparation {
    Unchecked,
    Checking,
    NeedsSetup,
    Ready,
}

impl RuntimePreparation {
    pub fn for_config(config: &Config) -> Self {
        if config.uses_bundled_fast()
            || (config.backend == crate::config::Backend::MlxAudio
                && !config.nemo_fast
                && config.mlx_runtime.is_none())
        {
            Self::Unchecked
        } else {
            Self::Ready
        }
    }
}

struct Actions {
    on_action: Box<dyn Fn(Action)>,
    repair: Cell<Option<Action>>,
    test: Cell<Action>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Actions]
    struct SetupTarget;

    unsafe impl NSObjectProtocol for SetupTarget {}

    impl SetupTarget {
        #[unsafe(method(chooseUpdate:))]
        fn choose_update(&self, _sender: &NSButton) {
            (self.ivars().on_action)(Action::ChooseUpdate);
        }

        #[unsafe(method(resetAccessibility:))]
        fn reset_accessibility(&self, _sender: &NSButton) {
            (self.ivars().on_action)(Action::ResetAccessibility);
        }

        #[unsafe(method(revealApp:))]
        fn reveal_app(&self, _sender: &NSButton) {
            (self.ivars().on_action)(Action::RevealApp);
        }

        #[unsafe(method(copyAppPath:))]
        fn copy_app_path(&self, _sender: &NSButton) {
            (self.ivars().on_action)(Action::CopyAppPath);
        }

        #[unsafe(method(performRepair:))]
        fn perform_repair(&self, _sender: &NSButton) {
            if let Some(action) = self.ivars().repair.get() {
                (self.ivars().on_action)(action);
            }
        }

        #[unsafe(method(performTest:))]
        fn perform_test(&self, _sender: &NSButton) {
            (self.ivars().on_action)(self.ivars().test.get());
        }
    }
);

define_class!(
    #[unsafe(super(NSImageView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Retained<NSURL>]
    struct AppBundleDrag;

    unsafe impl NSObjectProtocol for AppBundleDrag {}

    unsafe impl NSDraggingSource for AppBundleDrag {
        #[unsafe(method(draggingSession:sourceOperationMaskForDraggingContext:))]
        fn dragging_session_source_operation_mask(
            &self,
            _session: &NSDraggingSession,
            _context: NSDraggingContext,
        ) -> NSDragOperation {
            NSDragOperation::Copy
        }
        #[unsafe(method(draggingSession:willBeginAtPoint:))]
        fn dragging_session_will_begin(&self, _session: &NSDraggingSession, _point: NSPoint) {
            if let Some(window) = self.window() {
                window.orderBack(None);
            }
        }
    }

    impl AppBundleDrag {
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(shouldDelayWindowOrderingForEvent:))]
        fn delay_window_ordering(&self, _event: &NSEvent) -> bool {
            true
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, _event: &NSEvent) {
            NSApplication::sharedApplication(self.mtm()).preventWindowOrdering();
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            let item = NSDraggingItem::initWithPasteboardWriter(
                NSDraggingItem::alloc(),
                ProtocolObject::from_ref(&**self.ivars()),
            );
            let image = self.image();
            // AppKit accepts an image as the drag preview. The payload is the bundle URL.
            unsafe { item.setDraggingFrame_contents(self.bounds(), image.as_deref().map(|image| &***image)) };
            self.beginDraggingSessionWithItems_event_source(
                &NSArray::from_retained_slice(&[item]),
                event,
                ProtocolObject::from_ref(self),
            );
        }
    }
);

struct AccessibilityHelp {
    app: Retained<AppBundleDrag>,
    hint: Retained<NSTextField>,
    reveal: Retained<NSButton>,
    copy_path: Retained<NSButton>,
    reset: Retained<NSButton>,
    requested: Cell<bool>,
    name: String,
}

impl AccessibilityHelp {
    fn new(view: &NSView, mtm: MainThreadMarker, target: &SetupTarget) -> Option<Self> {
        if !crate::bootstrap::bundled() {
            return None;
        }
        let bundle = NSBundle::mainBundle().bundleURL();
        let path = bundle.path()?;
        let icon = NSWorkspace::sharedWorkspace().iconForFile(&path);
        let name = NSRunningApplication::currentApplication()
            .localizedName()
            .map_or_else(|| "Nemo".into(), |name| name.to_string());
        let app = AppBundleDrag::alloc(mtm).set_ivars(bundle);
        let app: Retained<AppBundleDrag> =
            unsafe { msg_send![super(app), initWithFrame: frame(46.0, 123.0, 30.0, 30.0)] };
        app.setImage(Some(&icon));
        app.setAccessibilityLabel(Some(&NSString::from_str(
            "Drag the running Nemo app into Accessibility",
        )));
        app.setToolTip(Some(&NSString::from_str(
            "Drag this app into the Accessibility list",
        )));
        view.addSubview(&app);
        let hint = label(
            view,
            mtm,
            "Drag into the Accessibility list",
            frame(82.0, 129.0, 176.0, 17.0),
            11.0,
            Font::Medium,
        );
        let reveal = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Show in Finder"),
                Some(target),
                Some(sel!(revealApp:)),
                mtm,
            )
        };
        reveal.setFrame(frame(46.0, 95.0, 105.0, 24.0));
        view.addSubview(&reveal);
        let copy_path = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Copy App Path"),
                Some(target),
                Some(sel!(copyAppPath:)),
                mtm,
            )
        };
        copy_path.setFrame(frame(155.0, 95.0, 106.0, 24.0));
        view.addSubview(&copy_path);
        let reset = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Reset Accessibility…"),
                Some(target),
                Some(sel!(resetAccessibility:)),
                mtm,
            )
        };
        reset.setFrame(frame(265.0, 93.0, 209.0, 28.0));
        view.addSubview(&reset);
        let help = Self {
            reset,
            app,
            hint,
            reveal,
            copy_path,
            requested: Cell::new(false),
            name,
        };
        help.set_visible(false);
        Some(help)
    }

    fn set_visible(&self, visible: bool) {
        self.reset.setHidden(!visible);
        self.app.setHidden(!visible);
        self.hint.setHidden(!visible);
        self.reveal.setHidden(!visible);
        self.copy_path.setHidden(!visible);
        if !visible {
            self.copy_path
                .setTitle(&NSString::from_str("Copy App Path"));
        }
    }
}

pub struct Setup {
    view: Retained<NSView>,
    steps: [StepRow; 3],
    summary: Retained<NSTextField>,
    setup_progress: Retained<NSProgressIndicator>,
    repair_panel: Retained<NSView>,
    card_title: Retained<NSTextField>,
    guidance: Retained<NSTextField>,
    download_progress: Retained<NSProgressIndicator>,
    repair_result: Retained<NSTextField>,
    repair_button: Retained<NSButton>,
    test_panel: Retained<NSView>,
    unavailable_test: Retained<NSView>,
    test_guidance: Retained<NSTextField>,
    test: Retained<NSTextField>,
    test_result: Retained<NSTextField>,
    test_button_fill: Retained<NSBox>,
    test_button: Retained<NSButton>,
    update: Retained<NSButton>,
    update_status: Retained<NSTextField>,
    target: Retained<SetupTarget>,
    test_passed: Cell<bool>,
    microphone_prompt: Cell<MicrophonePrompt>,
    accessibility_help: Option<AccessibilityHelp>,
}

pub(crate) const HEIGHT: f64 = 560.0;

pub struct Status<'a> {
    pub runtime: RuntimePreparation,
    pub operation: &'a str,
    pub download: Option<(u64, u64)>,
    pub testing_dictation: bool,
}

struct StepRow {
    detail: Retained<NSTextField>,
    status: Retained<NSImageView>,
}

impl StepRow {
    fn new(view: &NSView, mtm: MainThreadMarker, y: f64, title: &str, topic: Topic) -> Self {
        row_heading(view, y, title, topic, CONTENT - 90.0);
        let detail = row_detail(view, frame(ROW_TEXT_X, y - 1.0, CONTENT - 90.0, 18.0), "");
        let status = image(
            view,
            mtm,
            "circle",
            frame(WIDTH - GUTTER - 28.0, y + 8.0, 18.0, 18.0),
        );
        Self { detail, status }
    }

    fn render(&self, detail: &str, complete: bool, active: bool) {
        self.detail.setStringValue(&NSString::from_str(detail));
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

struct PasteTest {
    text: String,
    before: String,
    dispatched: bool,
}

impl PasteTest {
    fn inserted(&self, field: &str) -> bool {
        self.dispatched && field != self.before && field.contains(&self.text)
    }
}

impl Setup {
    pub fn new(content: Retained<NSView>, on_action: impl Fn(Action) + 'static) -> Self {
        let mtm = content.mtm();
        let target = SetupTarget::alloc(mtm).set_ivars(Actions {
            on_action: Box::new(on_action),
            repair: Cell::new(None),
            test: Cell::new(Action::StartTest),
        });
        let target: Retained<SetupTarget> = unsafe { msg_send![super(target), init] };
        let view = &*content;
        page_heading(view, "Set up dictation");
        let summary = label(
            view,
            mtm,
            "",
            frame(80.0, 487.0, 408.0, 21.0),
            13.0,
            Font::Medium,
        );
        summary.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let setup_progress = progress_bar(
            view,
            mtm,
            frame(GUTTER, 465.0, CONTENT, 10.0),
            "Setup progress",
        );

        let steps = [
            StepRow::new(view, mtm, 411.0, "Microphone", Topic::Microphone),
            StepRow::new(view, mtm, 365.0, "Shortcut & paste", Topic::Shortcut),
            StepRow::new(view, mtm, 319.0, "Speech model", Topic::Engine),
        ];
        let repair_panel =
            NSView::initWithFrame(NSView::alloc(mtm), frame(0.0, 58.0, WIDTH, 251.0));
        view.addSubview(&repair_panel);
        card(&repair_panel, mtm, frame(GUTTER, 88.0, CONTENT, 163.0));

        let card_title = label(
            &repair_panel,
            mtm,
            "",
            frame(46.0, 214.0, 422.0, 22.0),
            15.0,
            Font::Heading,
        );
        let guidance = label(
            &repair_panel,
            mtm,
            "",
            frame(46.0, 158.0, 428.0, 49.0),
            12.0,
            Font::Body,
        );
        guidance.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let download_progress = progress_bar(
            &repair_panel,
            mtm,
            frame(46.0, 149.0, 428.0, 12.0),
            "Model download progress",
        );
        let repair_result = label(
            &repair_panel,
            mtm,
            "",
            frame(46.0, 96.0, 428.0, 30.0),
            11.0,
            Font::Body,
        );
        repair_result.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let repair_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Continue"),
                Some(&target),
                Some(sel!(performRepair:)),
                mtm,
            )
        };
        repair_button.setFrame(frame(265.0, 108.0, 209.0, 32.0));
        repair_panel.addSubview(&repair_button);
        let accessibility_help = AccessibilityHelp::new(&repair_panel, mtm, &target);

        let unavailable_test = test_card(view, mtm, 78.0, 57.0);
        let unavailable_message = label(
            &unavailable_test,
            mtm,
            "Available when setup is complete.",
            frame(80.0, 7.0, 394.0, 18.0),
            11.0,
            Font::Body,
        );
        unavailable_message.setTextColor(Some(&NSColor::secondaryLabelColor()));

        let test_panel = test_card(view, mtm, 105.0, 193.0);
        let test_guidance = label(
            &test_panel,
            mtm,
            "",
            frame(46.0, 104.0, 428.0, 42.0),
            12.0,
            Font::Body,
        );
        test_guidance.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let update_status = label(
            view,
            mtm,
            "",
            frame(GUTTER, 21.0, 273.0, 46.0),
            11.0,
            Font::Body,
        );
        update_status.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let test = NSTextField::new(mtm);
        test.setFrame(frame(46.0, 65.0, 317.0, 25.0));
        test.setEditable(true);
        test.setBezeled(true);
        test.setDrawsBackground(true);
        test.setAccessibilityLabel(Some(&NSString::from_str("Dictation test field")));
        test.setPlaceholderString(Some(&NSString::from_str("Try speaking a short sentence")));
        test_panel.addSubview(&test);
        let test_button_fill = NSBox::new(mtm);
        test_button_fill.setBoxType(NSBoxType::Custom);
        test_button_fill.setFrame(frame(373.0, 65.0, 101.0, 25.0));
        test_button_fill.setBorderWidth(0.0);
        test_button_fill.setCornerRadius(6.0);
        test_button_fill.setHidden(true);
        test_panel.addSubview(&test_button_fill);
        let test_button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Start"),
                Some(&target),
                Some(sel!(performTest:)),
                mtm,
            )
        };
        test_button.setFrame(frame(373.0, 62.0, 101.0, 32.0));
        test_panel.addSubview(&test_button);
        let test_result = label(
            &test_panel,
            mtm,
            "",
            frame(46.0, 19.0, 428.0, 36.0),
            11.0,
            Font::Body,
        );
        test_result.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let update = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Install from File…"),
                Some(&target),
                Some(sel!(chooseUpdate:)),
                mtm,
            )
        };
        update.setFrame(frame(316.0, 29.0, 176.0, 30.0));
        view.addSubview(&update);
        Self {
            view: content,
            steps,
            summary,
            setup_progress,
            repair_panel,
            card_title,
            guidance,
            download_progress,
            repair_result,
            repair_button,
            test_panel,
            unavailable_test,
            test_guidance,
            test,
            test_result,
            test_button_fill,
            test_button,
            update,
            update_status,
            target,
            test_passed: Cell::new(false),
            microphone_prompt: Cell::default(),
            accessibility_help,
        }
    }

    pub fn begin_accessibility_prompt(&self) -> bool {
        self.accessibility_help
            .as_ref()
            .is_some_and(|help| !help.requested.replace(true))
    }

    pub fn reset_accessibility(&self) {
        let Some(help) = &self.accessibility_help else {
            return;
        };
        let launched = launch_repair().is_ok();
        help.requested.set(true);
        if !launched {
            reset_failure(self.view.mtm(), "Couldn’t open the confirmation window.");
        }
    }

    pub fn reveal_running_app(&self) {
        if let Some(help) = &self.accessibility_help {
            NSWorkspace::sharedWorkspace()
                .activateFileViewerSelectingURLs(&NSArray::from_slice(&[&**help.app.ivars()]));
        }
    }

    pub fn copy_running_app_path(&self) {
        if let Some(help) = &self.accessibility_help
            && let Some(path) = help.app.ivars().path()
        {
            let title = match crate::output::copy_text(&path) {
                Ok(()) => "Path Copied",
                Err(error) => {
                    eprintln!("Could not copy the running app path: {error:#}");
                    "Copy Failed"
                }
            };
            help.copy_path.setTitle(&NSString::from_str(title));
        }
    }

    pub fn begin_microphone_prompt(&self, microphone: Microphone) -> bool {
        let mut prompt = self.microphone_prompt.get();
        let began = prompt.begin(microphone);
        self.microphone_prompt.set(prompt);
        began
    }

    pub fn finish_microphone_prompt(&self) {
        let mut prompt = self.microphone_prompt.get();
        prompt.finish();
        self.microphone_prompt.set(prompt);
    }

    pub fn set_update_state(&self, enabled: bool, message: &str) {
        self.update.setEnabled(enabled);
        let text = if message.is_empty() {
            "Install, update, or reinstall from a signed Nemo app."
        } else {
            message
        };
        self.update_status.setStringValue(&NSString::from_str(text));
        self.update_status
            .setToolTip(Some(&NSString::from_str(text)));
    }

    pub fn choose_update(&self) -> Option<PathBuf> {
        let mtm = MainThreadMarker::new().expect("The chooser runs on the main thread");
        let panel = NSOpenPanel::openPanel(mtm);
        panel.setTitle(Some(&NSString::from_str("Choose a signed Nemo.app")));
        panel.setPrompt(Some(&NSString::from_str("Install")));
        panel.setCanChooseDirectories(false);
        panel.setAllowsMultipleSelection(false);
        if panel.runModal() != NSModalResponseOK {
            return None;
        }
        panel
            .URL()?
            .path()
            .map(|path| PathBuf::from(path.to_string()))
    }

    pub fn confirm_identity_change(&self) -> bool {
        let mtm = MainThreadMarker::new().expect("The alert runs on the main thread");
        let alert = NSAlert::new(mtm);
        alert.setMessageText(&NSString::from_str(
            "This build may require new permissions",
        ));
        alert.setInformativeText(&NSString::from_str(
            "The selected app has a different signing identity. Install it only if you trust its source. macOS may ask you to grant Microphone and Accessibility access again."
        ));
        alert.addButtonWithTitle(&NSString::from_str("Cancel"));
        alert.addButtonWithTitle(&NSString::from_str("Install Anyway"));
        alert.runModal() == NSAlertSecondButtonReturn
    }

    pub fn expects_paste(&self) -> bool {
        // The field editor is the first responder during text entry.
        !self.test.isHiddenOrHasHiddenAncestor()
            && NSApplication::sharedApplication(self.view.mtm()).isActive()
            && self
                .view
                .window()
                .is_some_and(|window| window.isKeyWindow())
            && self.test.currentEditor().is_some()
    }

    pub fn focus_test(&self) {
        if !self.test.isHiddenOrHasHiddenAncestor()
            && self.test.currentEditor().is_none()
            && let Some(window) = self.view.window().filter(|window| window.isVisible())
        {
            window.makeFirstResponder(Some(&self.test));
        }
    }

    pub fn paste_transcript(&self, text: &str) -> Result<()> {
        let editor = self
            .test
            .currentEditor()
            .filter(|_| self.expects_paste())
            .ok_or_else(|| {
                anyhow::anyhow!("Transcript copied. Focus the test field and press Command-V.")
            })?;
        let before = editor.string().to_string();
        // AppKit's field editor is the paste target. Sending a global Command-V back
        // into this menu-bar app doesn't reliably reach that responder.
        unsafe { editor.paste(None) };
        let test = PasteTest {
            text: text.to_owned(),
            before,
            dispatched: true,
        };
        anyhow::ensure!(
            test.inserted(&editor.string().to_string()),
            "Transcript copied, but the test field did not receive it."
        );
        self.test_passed.set(true);
        Ok(())
    }

    pub fn confirm_clipboard_test(&self) {
        self.test_passed.set(true);
    }

    pub fn clear_test(&self) {
        self.test_passed.set(false);
    }

    pub fn render(
        &self,
        snapshot: &Readiness,
        permissions: Snapshot,
        config: &Config,
        download_size: Option<&str>,
        status: Status<'_>,
    ) {
        let has = |blocker| snapshot.blockers.contains(&blocker);
        let microphone_ready = permissions.microphone == Microphone::Authorized
            && !has(Blocker::MicrophoneUnavailable)
            && !snapshot
                .blockers
                .iter()
                .any(|blocker| matches!(blocker, Blocker::MicrophoneScanFailed(_)))
            && !has(Blocker::CheckingMicrophones);
        let shortcut_ready = !has(Blocker::Accessibility)
            && !has(Blocker::ShortcutUnavailable)
            && (!config.paste || permissions.accessibility);
        let downloading = snapshot.activity == Activity::DownloadingModel;
        let model_ready = !downloading
            && !has(Blocker::RuntimeMissing)
            && !has(Blocker::ModelMissing)
            && status.runtime == RuntimePreparation::Ready;
        let complete = [microphone_ready, shortcut_ready, model_ready];
        let active = if downloading {
            Some(2)
        } else {
            complete.iter().position(|done| !done)
        };
        let count = complete.iter().filter(|done| **done).count();
        self.setup_progress
            .setDoubleValue(count as f64 / complete.len() as f64);
        let summary = format!("{count} of {} required steps complete", complete.len());
        self.summary.setStringValue(&NSString::from_str(&summary));

        let microphone = match permissions.microphone {
            Microphone::Authorized if microphone_ready => "Ready",
            Microphone::Authorized if has(Blocker::CheckingMicrophones) => "Checking input…",
            Microphone::Authorized => "Check input device",
            Microphone::NotDetermined
                if self.microphone_prompt.get() == MicrophonePrompt::Pending =>
            {
                "Waiting for macOS…"
            }
            Microphone::NotDetermined => "Permission needed",
            Microphone::Denied => "Access denied",
            Microphone::Restricted => "Access restricted",
        };
        let shortcut = if shortcut_ready {
            format!(
                "{} · {}",
                snapshot.shortcut,
                if config.paste {
                    "Automatic paste"
                } else {
                    "Clipboard"
                }
            )
        } else if has(Blocker::ShortcutUnavailable) {
            format!("{} · Registration pending", snapshot.shortcut)
        } else {
            "Accessibility permission needed".into()
        };
        let model = if downloading {
            "Downloading…"
        } else if !has(Blocker::ModelMissing) && has(Blocker::RuntimeMissing) {
            "Weights found · runtime missing"
        } else if !has(Blocker::ModelMissing) && status.runtime == RuntimePreparation::NeedsSetup {
            "Weights found · runtime setup needed"
        } else if !has(Blocker::ModelMissing) && status.runtime != RuntimePreparation::Ready {
            "Weights found · checking runtime…"
        } else if has(Blocker::RuntimeMissing) || status.runtime == RuntimePreparation::NeedsSetup {
            "Runtime setup needed"
        } else if status.runtime != RuntimePreparation::Ready {
            "Checking runtime…"
        } else if model_ready {
            "Ready"
        } else {
            "Check model files"
        };
        let engine = config.speech_profile().settings_title();
        let model = format!("{engine} · {model}");
        for (index, detail) in [microphone, &shortcut, &model].into_iter().enumerate() {
            self.steps[index].render(detail, complete[index], active == Some(index));
        }

        self.repair_panel.setHidden(active.is_none());
        self.unavailable_test.setHidden(active.is_none());
        self.test_panel.setHidden(active.is_some());
        if let Some(active) = active {
            self.render_repair(
                snapshot,
                permissions,
                config,
                download_size,
                &status,
                active,
            );
        } else {
            self.render_test(snapshot, config.paste, &status);
        }
    }

    fn render_repair(
        &self,
        snapshot: &Readiness,
        permissions: Snapshot,
        config: &Config,
        download_size: Option<&str>,
        status: &Status<'_>,
        active: usize,
    ) {
        let downloading = snapshot.activity == Activity::DownloadingModel;
        let title = match active {
            _ if downloading => "Preparing the speech model",
            0 => "Set up your microphone",
            1 => "Set up your shortcut",
            _ if !snapshot.blockers.contains(&Blocker::ModelMissing) => "Set up the speech engine",
            _ => "Prepare the speech model",
        };
        self.card_title.setStringValue(&NSString::from_str(title));

        let step = match (self.microphone_prompt.get(), permissions.microphone) {
            (MicrophonePrompt::Pending, _) => ("Waiting for macOS to finish the microphone request…".into(), None),
            (MicrophonePrompt::Finished, Microphone::NotDetermined) => (
                "Nemo still needs microphone access. Check its Microphone entry in System Settings.".into(),
                Some((Action::MicrophoneSettings, "Open Microphone Settings")),
            ),
            _ => next_step(snapshot, permissions, config.paste, download_size, status.runtime),
        };
        let step =
            if matches!(step.1, Some((Action::PrepareRuntime, _))) && config.uses_bundled_fast() {
                (
                    "Run nemo backend setup nemo-fast in Terminal, then retry here.".into(),
                    step.1,
                )
            } else {
                step
            };
        let in_progress = !matches!(snapshot.activity, Activity::Checking | Activity::Idle);
        let (mut guidance, mut action) = if downloading {
            let (received, total) = status.download.unwrap_or_default();
            let gb = |bytes| bytes as f64 / 1_000_000_000.0;
            let fraction = if total > 0 {
                received.min(total) as f64 / total as f64
            } else {
                0.0
            };
            self.download_progress.setDoubleValue(fraction);
            let bytes = if total > 0 && received >= total {
                "Checking existing files…".into()
            } else if total > 0 {
                format!(
                    "{:.1} of {:.1} GB · {:.0}%",
                    gb(received),
                    gb(total),
                    100.0 * fraction
                )
            } else {
                "Starting download…".into()
            };
            (bytes, Some((Action::CancelDownload, "Cancel Download")))
        } else if in_progress {
            (snapshot.activity.label().into(), None)
        } else {
            step
        };
        let accessibility_step = matches!(action, Some((Action::AccessibilitySettings, _)));
        let mut showing_accessibility_help = false;
        if let Some(help) = &self.accessibility_help {
            let requested = help.requested.get();
            showing_accessibility_help = accessibility_step;
            help.set_visible(showing_accessibility_help);
            if accessibility_step {
                let (message, title) = accessibility_prompt_step(&help.name, requested);
                help.reset.setEnabled(snapshot.activity == Activity::Idle);
                guidance = message;
                action = Some((Action::AccessibilitySettings, title));
            }
        }
        self.guidance.setStringValue(&NSString::from_str(&guidance));
        self.guidance
            .setToolTip(Some(&NSString::from_str(&guidance)));
        self.target
            .ivars()
            .repair
            .set(action.map(|(action, _)| action));
        let button_y = if showing_accessibility_help {
            122.0
        } else {
            108.0
        };
        self.repair_button
            .setFrame(frame(265.0, button_y, 209.0, 32.0));
        self.repair_button.setHidden(action.is_none());
        if let Some((action, title)) = action {
            let primary = action != Action::CancelDownload;
            self.repair_button.setTitle(&NSString::from_str(title));
            self.repair_button
                .setBezelColor(primary.then(NSColor::controlAccentColor).as_deref());
            self.repair_button
                .setKeyEquivalent(&NSString::from_str(if primary { "\r" } else { "" }));
            self.repair_button
                .setEnabled(!primary || snapshot.activity == Activity::Idle);
        }
        self.download_progress.setHidden(!downloading);
        let feedback = if downloading {
            "Partial downloads are kept."
        } else if !showing_accessibility_help && snapshot.activity == Activity::Idle {
            operation_feedback(status.operation)
        } else {
            ""
        };
        self.repair_result.setFrame(frame(
            46.0,
            96.0,
            if downloading { 202.0 } else { 428.0 },
            30.0,
        ));
        self.repair_result
            .setStringValue(&NSString::from_str(feedback));
        self.repair_result
            .setToolTip(Some(&NSString::from_str(feedback)));
    }

    fn render_test(&self, snapshot: &Readiness, paste: bool, status: &Status<'_>) {
        let idle = snapshot.activity == Activity::Idle;
        let recording = status.testing_dictation && snapshot.activity == Activity::Recording;
        let guidance = if idle {
            format!(
                "Click Start, speak, then click Stop. You can also focus the field and use {}.",
                snapshot.shortcut
            )
        } else {
            snapshot.activity.label().into()
        };
        self.test_guidance
            .setStringValue(&NSString::from_str(&guidance));

        let (action, title, fill) = if recording {
            (
                Action::StopTest,
                "Stop",
                Some(NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.67, 0.15, 0.21, 1.0,
                )),
            )
        } else {
            (
                Action::StartTest,
                "Start",
                idle.then(|| NSColor::colorWithSRGBRed_green_blue_alpha(0.08, 0.42, 0.22, 1.0)),
            )
        };
        self.target.ivars().test.set(action);
        self.test_button.setTitle(&NSString::from_str(title));
        self.test_button_fill.setHidden(fill.is_none());
        if let Some(fill) = &fill {
            self.test_button_fill.setFillColor(fill);
        }
        self.test_button.setBordered(fill.is_none());
        self.test_button
            .setContentTintColor(fill.is_some().then(NSColor::whiteColor).as_deref());
        self.test_button.setEnabled(idle || recording);

        let operation = operation_feedback(status.operation);
        let feedback = if idle && !operation.is_empty() {
            operation
        } else if self.test_passed.get() && paste {
            "Test passed. Nemo pasted your transcript into the field."
        } else if self.test_passed.get() {
            "Test passed. Press Command-V to paste the copied transcript."
        } else if paste {
            "If paste is unavailable, press Command-V to recover the transcript."
        } else {
            "Nemo copies the transcript. Press Command-V to paste it."
        };
        self.test_result
            .setStringValue(&NSString::from_str(feedback));
        self.test_result
            .setToolTip(Some(&NSString::from_str(feedback)));
    }
}

fn operation_feedback(operation: &str) -> &str {
    match operation {
        "Idle"
        | "Model downloaded"
        | "Model unloaded"
        | "Model loaded"
        | "Transcript delivered" => "",
        other => other,
    }
}

fn test_card(view: &NSView, mtm: MainThreadMarker, y: f64, height: f64) -> Retained<NSView> {
    let panel = NSView::initWithFrame(NSView::alloc(mtm), frame(0.0, y, WIDTH, height));
    view.addSubview(&panel);
    card(&panel, mtm, frame(GUTTER, 0.0, CONTENT, height));
    panel_heading(&panel, height - 36.0, "Test dictation", Topic::Test);
    label(
        &panel,
        mtm,
        "Optional",
        frame(414.0, height - 36.0, 60.0, 21.0),
        12.0,
        Font::Medium,
    )
    .setTextColor(Some(&NSColor::secondaryLabelColor()));
    panel
}

fn progress_bar(
    view: &NSView,
    mtm: MainThreadMarker,
    bounds: NSRect,
    name: &str,
) -> Retained<NSProgressIndicator> {
    let progress = NSProgressIndicator::new(mtm);
    progress.setStyle(NSProgressIndicatorStyle::Bar);
    progress.setFrame(bounds);
    progress.setIndeterminate(false);
    progress.setMinValue(0.0);
    progress.setMaxValue(1.0);
    progress.setAccessibilityLabel(Some(&NSString::from_str(name)));
    view.addSubview(&progress);
    progress
}

fn next_step(
    snapshot: &Readiness,
    permissions: Snapshot,
    paste: bool,
    size: Option<&str>,
    runtime: RuntimePreparation,
) -> (String, Option<(Action, &'static str)>) {
    use Action::*;
    let priority = |blocker: &Blocker| match blocker {
        Blocker::MicrophoneNotDetermined | Blocker::MicrophonePermission => 0,
        Blocker::CheckingMicrophones
        | Blocker::MicrophoneUnavailable
        | Blocker::MicrophoneScanFailed(_) => 1,
        Blocker::Accessibility | Blocker::ShortcutUnavailable => 2,
        Blocker::RuntimeMissing => 3,
        Blocker::ModelMissing => 4,
    };
    let next = snapshot
        .blockers
        .iter()
        .min_by_key(|blocker| priority(blocker));
    if paste && !permissions.accessibility && next.is_none_or(|blocker| priority(blocker) > 2) {
        let (message, action) = accessibility_step();
        return (message.into(), action);
    }
    let step = match next {
        Some(Blocker::MicrophoneNotDetermined) => (
            "Nemo needs microphone access to record your voice. Continue to open the macOS prompt.",
            Some((RequestMicrophone, "Continue")),
        ),
        Some(Blocker::MicrophonePermission) if permissions.microphone == Microphone::Restricted => {
            (
                "macOS restricts microphone access. If your Mac is managed, contact your administrator.",
                Some((MicrophoneSettings, "Open Microphone Settings")),
            )
        }
        Some(Blocker::MicrophonePermission) => (
            "Enable Nemo under Microphone in System Settings.",
            Some((MicrophoneSettings, "Open Microphone Settings")),
        ),
        Some(Blocker::Accessibility) => accessibility_step(),
        Some(Blocker::MicrophoneUnavailable | Blocker::MicrophoneScanFailed(_)) => (
            "Connect a microphone or select another input in Nemo Settings.",
            Some((InputSettings, "Open Nemo Settings")),
        ),
        Some(Blocker::ModelMissing) | None if runtime == RuntimePreparation::NeedsSetup => (
            "MLX needs its locked dependencies. Run nemo backend setup mlx-audio once, then retry.",
            Some((PrepareRuntime, "Retry Runtime Setup")),
        ),
        Some(Blocker::ModelMissing) | None if runtime != RuntimePreparation::Ready => {
            ("Checking the MLX runtime…", None)
        }
        Some(Blocker::ModelMissing) => {
            return if let Some(size) = size {
                (
                    format!(
                        "Nemo checks existing files first and downloads only what it needs (up to {size}). Partial downloads can resume."
                    ),
                    Some((Download, "Prepare Model")),
                )
            } else {
                ("Restore the configured model or select the managed Nemo model in configuration.".into(), None)
            };
        }
        Some(blocker) => (blocker.remedy(), None),
        None => ("Checking setup…", None),
    };
    (step.0.into(), step.1)
}

fn accessibility_step() -> (&'static str, Option<(Action, &'static str)>) {
    (
        "Turn on Nemo in Accessibility. If it already looks enabled, remove its entry with −, then add the running app again and turn it on.",
        Some((Action::AccessibilitySettings, "Open Accessibility Settings")),
    )
}

// tccutil refuses sandboxed callers. Launch Services can start a fresh
// instance but strips arguments supplied by the sandboxed daemon. An empty,
// short-lived directory requests only a confirmation dialog. It carries no
// command, target, or consent. Scope it to this user's exact executable.
fn repair_request() -> Result<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    let exe = std::env::current_exe()?.metadata()?;
    Ok(
        PathBuf::from(objc2_foundation::NSTemporaryDirectory().to_string()).join(format!(
            "nemo-repair-{}-{}",
            exe.dev(),
            exe.ino()
        )),
    )
}

fn consume_request(path: &std::path::Path) -> bool {
    let age = path
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
    std::fs::remove_dir(path).is_ok() && age.is_some_and(|age| age.as_secs() < 30)
}

pub fn take_repair_request() -> bool {
    repair_request().is_ok_and(|path| consume_request(&path))
}

fn launch_repair() -> Result<()> {
    let path = NSBundle::mainBundle()
        .bundleURL()
        .path()
        .ok_or_else(|| anyhow::anyhow!("Missing app path"))?;
    let request = repair_request()?;
    if request.exists() {
        let age = request.metadata()?.modified()?.elapsed()?;
        if age.as_secs() < 30 {
            return Ok(());
        }
        std::fs::remove_dir(&request)?;
    }
    std::fs::create_dir(&request)?;
    let result = std::process::Command::new("/usr/bin/open")
        .arg("-n")
        .arg(path.to_string())
        .status();
    if !result.is_ok_and(|status| status.success()) {
        let _ = std::fs::remove_dir(request);
        anyhow::bail!("Could not launch Accessibility repair");
    }
    Ok(())
}

fn reset_failure(mtm: MainThreadMarker, reason: &str) {
    let alert = NSAlert::new(mtm);
    alert.setMessageText(&NSString::from_str("Accessibility was not reset"));
    alert.setInformativeText(&NSString::from_str(&format!("{reason}\n\nSelect the old entry and click −. Drag the running app from Setup & Repair into Accessibility and turn it on. If settings are locked, contact your administrator.")));
    alert.runModal();
}

// This entry point accepts no target, command, or confirmation flag. It never
// starts dictation, reads configuration, or opens the daemon control socket.
pub fn confirm_accessibility_reset() -> Result<()> {
    anyhow::ensure!(
        crate::bootstrap::bundled(),
        "Open repair from the installed app"
    );
    let mtm = MainThreadMarker::new().expect("Repair runs on the main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.finishLaunching();
    app.activate();
    let id = NSBundle::mainBundle()
        .bundleIdentifier()
        .map(|id| id.to_string());
    let Some(mut command) = reset_command(id.as_deref()) else {
        reset_failure(mtm, "The app has no bundle identifier.");
        return Ok(());
    };
    let name = NSRunningApplication::currentApplication()
        .localizedName()
        .map_or_else(|| "Nemo".into(), |name| name.to_string());
    let alert = NSAlert::new(mtm);
    alert.setMessageText(&NSString::from_str(&format!(
        "Reset Accessibility for {name}?"
    )));
    alert.setInformativeText(&NSString::from_str("This clears Accessibility for copies with the same bundle ID. Microphone access is unchanged. When Settings opens, drag the app from Setup & Repair into the list and turn it on."));
    alert.addButtonWithTitle(&NSString::from_str("Cancel"));
    alert.addButtonWithTitle(&NSString::from_str("Reset Accessibility"));
    if alert.runModal() != NSAlertSecondButtonReturn || crate::output::trusted() {
        return Ok(());
    }
    match command.output() {
        Ok(out) if out.status.success() => (),
        Ok(out) => reset_failure(mtm, String::from_utf8_lossy(&out.stderr).trim()),
        Err(error) => reset_failure(mtm, &error.to_string()),
    }
    std::process::Command::new("/usr/bin/open")
        .arg(crate::readiness::ACCESSIBILITY_URL)
        .status()?;
    Ok(())
}

fn reset_command(id: Option<&str>) -> Option<std::process::Command> {
    let id = id.filter(|id| !id.trim().is_empty())?;
    let mut command = std::process::Command::new("/usr/bin/tccutil");
    command.args(["reset", "Accessibility", id]);
    Some(command)
}

fn accessibility_prompt_step(name: &str, requested: bool) -> (String, &'static str) {
    let button = if requested {
        "Open Accessibility Settings"
    } else {
        "Enable Accessibility"
    };
    let message = format!(
        "Turn on {name} in Accessibility. Already on? Click Reset Accessibility below or use − to remove the old entry. Drag the app below into the list and turn it on. Nemo checks automatically."
    );
    (message, button)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_requests_are_single_use_and_expire() {
        let root = tempfile::tempdir().unwrap();
        let request = root.path().join("request");
        assert!(!consume_request(&request));
        std::fs::create_dir(&request).unwrap();
        assert!(consume_request(&request));
        assert!(!consume_request(&request));
        std::fs::create_dir(&request).unwrap();
        std::fs::File::open(&request)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert!(!consume_request(&request));
    }

    #[test]
    fn accessibility_reset_never_targets_all_apps_or_other_permissions() {
        for id in [None, Some(""), Some(" ")] {
            assert!(reset_command(id).is_none());
        }
        let command = reset_command(Some("computer.nemo.review")).unwrap();
        assert_eq!(command.get_program(), "/usr/bin/tccutil");
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            ["reset", "Accessibility", "computer.nemo.review"]
        );
    }

    #[test]
    fn accessibility_guidance_advances_from_prompt_to_the_named_bundle() {
        let (first, button) = accessibility_prompt_step("Nemo Review", false);
        assert_eq!(button, "Enable Accessibility");
        assert!(first.contains("Nemo Review"));
        let (fallback, button) = accessibility_prompt_step("Nemo Review", true);
        assert_eq!(button, "Open Accessibility Settings");
        assert!(fallback.contains("Turn on Nemo Review"));
        for message in [first, fallback] {
            assert!(message.contains("Reset Accessibility"));
            assert!(message.contains("− to remove"));
            assert!(message.contains("Drag the app below"));
            assert!(message.contains("checks automatically"));
        }
    }

    #[test]
    fn setup_explains_the_microphone_prompt_then_accessibility_repair() {
        let mut grants = Snapshot {
            accessibility: false,
            microphone: Microphone::NotDetermined,
        };
        let mut snapshot = Readiness {
            activity: Activity::Idle,
            shortcut: "Right Option".into(),
            blockers: vec![Blocker::Accessibility, Blocker::MicrophoneNotDetermined],
        };
        assert_eq!(
            next_step(&snapshot, grants, true, None, RuntimePreparation::Ready)
                .1
                .unwrap()
                .0,
            Action::RequestMicrophone
        );
        grants.microphone = Microphone::Authorized;
        snapshot.blockers.pop();
        let (guidance, action) =
            next_step(&snapshot, grants, true, None, RuntimePreparation::Ready);
        assert_eq!(action.unwrap().0, Action::AccessibilitySettings);
        assert!(guidance.contains("remove its entry"));
    }

    #[test]
    fn missing_runtime_precedes_weight_preparation() {
        let grants = Snapshot {
            accessibility: true,
            microphone: Microphone::Authorized,
        };
        let mut snapshot = Readiness {
            activity: Activity::Idle,
            shortcut: "Right Option".into(),
            blockers: vec![Blocker::ModelMissing, Blocker::RuntimeMissing],
        };
        assert!(
            next_step(
                &snapshot,
                grants,
                true,
                Some("22 GB"),
                RuntimePreparation::Ready
            )
            .1
            .is_none()
        );
        snapshot.blockers.pop();
        let (guidance, action) = next_step(
            &snapshot,
            grants,
            true,
            Some("22 GB"),
            RuntimePreparation::Ready,
        );
        assert_eq!(action.unwrap().0, Action::Download);
        assert!(guidance.contains("22 GB"));
    }

    #[test]
    fn automatic_paste_permission_comes_before_the_model_step() {
        let grants = Snapshot {
            accessibility: false,
            microphone: Microphone::Authorized,
        };
        let snapshot = Readiness {
            activity: Activity::Idle,
            shortcut: "Control+Shift+Space".into(),
            blockers: vec![Blocker::ModelMissing],
        };
        assert_eq!(
            next_step(
                &snapshot,
                grants,
                true,
                Some("21 GB"),
                RuntimePreparation::Ready
            )
            .1
            .unwrap()
            .0,
            Action::AccessibilitySettings
        );
        assert_eq!(
            next_step(
                &snapshot,
                grants,
                false,
                Some("21 GB"),
                RuntimePreparation::Ready
            )
            .1
            .unwrap()
            .0,
            Action::Download
        );
    }

    #[test]
    fn a_test_dictation_never_pastes_into_another_app_after_focus_changes() {
        use DeliveryTarget::*;
        assert_eq!(serde_json::json!(FrontmostApp), "frontmost_app");
        assert_eq!(serde_json::json!(Field), "field");
        assert_eq!(serde_json::json!(Clipboard), "clipboard");
        assert_eq!(DeliveryTarget::for_recording(true, true, false), Clipboard);
        assert_eq!(DeliveryTarget::for_recording(true, true, true), Field);
        assert_eq!(
            DeliveryTarget::for_recording(true, false, false),
            FrontmostApp
        );
        assert_eq!(DeliveryTarget::for_recording(false, true, true), Clipboard);
    }

    #[test]
    fn a_paste_dispatch_only_passes_when_the_field_changes() {
        let mut test = PasteTest {
            text: "Hello.".into(),
            before: "Existing text. ".into(),
            dispatched: false,
        };
        assert!(!test.inserted("Existing text. Hello."));
        test.dispatched = true;
        assert!(!test.inserted("Existing text. "));
        assert!(test.inserted("Existing text. Hello."));
    }
}
