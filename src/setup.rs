use crate::{
    config::Config,
    permissions::{Microphone, MicrophonePrompt, Snapshot},
    readiness::{Activity, Blocker, Readiness},
};
use anyhow::Result;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained, runtime::ProtocolObject, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSAlert, NSAlertSecondButtonReturn, NSApplication, NSBox, NSBoxType, NSButton,
    NSColor, NSDragOperation, NSDraggingContext, NSDraggingItem, NSDraggingSession,
    NSDraggingSource, NSEvent, NSFont, NSFontWeightMedium, NSFontWeightRegular,
    NSFontWeightSemibold, NSImage, NSImageView, NSModalResponseOK, NSOpenPanel,
    NSProgressIndicator, NSProgressIndicatorStyle, NSRunningApplication, NSTextField, NSView,
    NSWindow, NSWorkspace,
};
use objc2_foundation::{
    NSArray, NSBundle, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize, NSString, NSURL,
};
use std::{cell::Cell, path::PathBuf};
use tao::{
    dpi::LogicalSize,
    event_loop::EventLoopWindowTarget,
    platform::macos::WindowExtMacOS,
    window::{Window, WindowBuilder},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    RequestMicrophone,
    MicrophoneSettings,
    AccessibilitySettings,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        if config.backend == crate::config::Backend::MlxAudio && config.mlx_runtime.is_none() {
            Self::Unchecked
        } else {
            Self::Ready
        }
    }
}

struct Actions {
    on_action: Box<dyn Fn(Action)>,
    current: Cell<Option<Action>>,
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
            if let Some(action) = self.ivars().current.get() {
                (self.ivars().on_action)(action);
            }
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
        let help = Self {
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
    pub window: Window,
    steps: [StepRow; 4],
    summary: Retained<NSTextField>,
    setup_progress: Retained<NSProgressIndicator>,
    card_title: Retained<NSTextField>,
    guidance: Retained<NSTextField>,
    download_progress: Retained<NSProgressIndicator>,
    test: Retained<NSTextField>,
    result: Retained<NSTextField>,
    test_button_fill: Retained<NSBox>,
    button: Retained<NSButton>,
    update: Retained<NSButton>,
    update_status: Retained<NSTextField>,
    target: Retained<SetupTarget>,
    complete: Cell<bool>,
    microphone_prompt: Cell<MicrophonePrompt>,
    accessibility_help: Option<AccessibilityHelp>,
}

const WIDTH: f64 = 520.0;
const HEIGHT: f64 = 560.0;
const GUTTER: f64 = 28.0;
const CONTENT: f64 = WIDTH - 2.0 * GUTTER;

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
    fn new(
        view: &NSView,
        mtm: MainThreadMarker,
        y: f64,
        title: &str,
        icon: &str,
        color: &NSColor,
    ) -> Self {
        let category = image(view, mtm, icon, frame(GUTTER + 8.0, y + 7.0, 23.0, 23.0));
        category.setContentTintColor(Some(color));
        label(
            view,
            mtm,
            title,
            frame(74.0, y + 16.0, CONTENT - 90.0, 20.0),
            13.0,
            Font::Heading,
        );
        let detail = label(
            view,
            mtm,
            "",
            frame(74.0, y - 1.0, CONTENT - 90.0, 18.0),
            11.0,
            Font::Body,
        );
        detail.setTextColor(Some(&NSColor::secondaryLabelColor()));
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
    pub fn new<T>(
        event_loop: &EventLoopWindowTarget<T>,
        on_action: impl Fn(Action) + 'static,
    ) -> Result<Self> {
        let window = WindowBuilder::new()
            .with_title("Nemo Setup & Repair")
            .with_inner_size(LogicalSize::new(WIDTH, HEIGHT))
            .with_resizable(false)
            .with_maximizable(false)
            .with_minimizable(false)
            .with_visible(false)
            .with_focused(false)
            .build(event_loop)?;
        let mtm = MainThreadMarker::new().expect("Setup is created on the main thread");
        let target = SetupTarget::alloc(mtm).set_ivars(Actions {
            on_action: Box::new(on_action),
            current: Cell::new(None),
        });
        let target: Retained<SetupTarget> = unsafe { msg_send![super(target), init] };
        let parent = unsafe { &*window.ns_view().cast::<NSView>() };
        let content = NSView::initWithFrame(NSView::alloc(mtm), frame(0.0, 0.0, WIDTH, HEIGHT));
        parent.addSubview(&content);
        let view = &*content;
        let background = NSBox::new(mtm);
        background.setBoxType(NSBoxType::Custom);
        background.setFrame(view.bounds());
        background.setBorderWidth(0.0);
        background.setFillColor(&NSColor::windowBackgroundColor());
        view.addSubview(&background);
        let hero = image(view, mtm, "waveform", frame(GUTTER, 494.0, 38.0, 38.0));
        hero.setContentTintColor(Some(&NSColor::controlAccentColor()));
        label(
            view,
            mtm,
            "Set up dictation",
            frame(80.0, 512.0, 408.0, 31.0),
            24.0,
            Font::Heading,
        );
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
            StepRow::new(
                view,
                mtm,
                411.0,
                "Microphone",
                "mic.fill",
                &NSColor::systemBlueColor(),
            ),
            StepRow::new(
                view,
                mtm,
                365.0,
                "Shortcut & paste",
                "keyboard",
                &NSColor::systemPurpleColor(),
            ),
            StepRow::new(
                view,
                mtm,
                319.0,
                "Speech model",
                "cpu",
                &NSColor::systemTealColor(),
            ),
            StepRow::new(
                view,
                mtm,
                273.0,
                "Try dictation",
                "text.bubble",
                &NSColor::systemIndigoColor(),
            ),
        ];
        let card = NSBox::new(mtm);
        card.setBoxType(NSBoxType::Custom);
        card.setFrame(frame(GUTTER, 88.0, CONTENT, 163.0));
        card.setCornerRadius(14.0);
        card.setBorderWidth(1.0);
        card.setBorderColor(&NSColor::separatorColor());
        card.setFillColor(&NSColor::quaternaryLabelColor().colorWithAlphaComponent(0.055));
        view.addSubview(&card);

        let card_title = label(
            view,
            mtm,
            "",
            frame(46.0, 214.0, 422.0, 22.0),
            15.0,
            Font::Heading,
        );
        let guidance = label(
            view,
            mtm,
            "",
            frame(46.0, 158.0, 428.0, 49.0),
            12.0,
            Font::Body,
        );
        guidance.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let download_progress = progress_bar(
            view,
            mtm,
            frame(46.0, 149.0, 428.0, 12.0),
            "Model download progress",
        );
        let result = label(
            view,
            mtm,
            "",
            frame(46.0, 96.0, 428.0, 30.0),
            11.0,
            Font::Body,
        );
        result.setTextColor(Some(&NSColor::secondaryLabelColor()));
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
        test.setFrame(frame(46.0, 129.0, 317.0, 25.0));
        test.setEditable(true);
        test.setBezeled(true);
        test.setDrawsBackground(true);
        test.setAccessibilityLabel(Some(&NSString::from_str("Dictation test field")));
        test.setPlaceholderString(Some(&NSString::from_str("Try speaking a short sentence")));
        view.addSubview(&test);
        let test_button_fill = NSBox::new(mtm);
        test_button_fill.setBoxType(NSBoxType::Custom);
        test_button_fill.setFrame(frame(373.0, 129.0, 101.0, 25.0));
        test_button_fill.setBorderWidth(0.0);
        test_button_fill.setCornerRadius(6.0);
        test_button_fill.setHidden(true);
        view.addSubview(&test_button_fill);
        let button = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Continue"),
                Some(&target),
                Some(sel!(performRepair:)),
                mtm,
            )
        };
        button.setFrame(frame(265.0, 108.0, 209.0, 32.0));
        view.addSubview(&button);
        let accessibility_help = AccessibilityHelp::new(view, mtm, &target);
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
        Ok(Self {
            window,
            steps,
            summary,
            setup_progress,
            card_title,
            guidance,
            download_progress,
            test,
            result,
            test_button_fill,
            button,
            update,
            update_status,
            target,
            complete: Cell::new(false),
            microphone_prompt: Cell::default(),
            accessibility_help,
        })
    }

    pub fn show(&self) {
        self.window.set_visible(true);
        self.window.set_focus();
    }

    pub fn begin_accessibility_prompt(&self) -> bool {
        self.accessibility_help
            .as_ref()
            .is_some_and(|help| !help.requested.replace(true))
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

    fn native_window(&self) -> &NSWindow {
        unsafe { &*self.window.ns_window().cast::<NSWindow>() }
    }

    pub fn expects_paste(&self) -> bool {
        // The field editor is the first responder during text entry.
        self.is_active() && self.test.currentEditor().is_some()
    }

    fn is_active(&self) -> bool {
        self.window.is_visible()
            && NSApplication::sharedApplication(
                MainThreadMarker::new().expect("Setup is on the main thread"),
            )
            .isActive()
            && self.native_window().isKeyWindow()
    }

    pub fn focus_test(&self) {
        if self.window.is_visible() && self.test.currentEditor().is_none() {
            self.native_window().makeFirstResponder(Some(&self.test));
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
        self.complete.set(true);
        Ok(())
    }

    pub fn confirm_clipboard_test(&self) {
        self.complete.set(true);
    }

    pub fn clear_test(&self) {
        self.complete.set(false);
    }

    pub fn render(
        &self,
        snapshot: &Readiness,
        permissions: Snapshot,
        config: &Config,
        download_size: Option<&str>,
        status: Status<'_>,
    ) {
        if !self.window.is_visible() {
            return;
        }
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
        let model_ready = !has(Blocker::RuntimeMissing)
            && !has(Blocker::ModelMissing)
            && status.runtime == RuntimePreparation::Ready;
        let can_test = microphone_ready && shortcut_ready && model_ready;
        let downloading = snapshot.activity == Activity::DownloadingModel;
        let complete = [
            microphone_ready,
            shortcut_ready,
            model_ready,
            can_test && self.complete.get(),
        ];
        let active = if downloading {
            Some(2)
        } else {
            complete.iter().position(|done| !done)
        };
        let count = complete.iter().filter(|done| **done).count();
        self.setup_progress
            .setDoubleValue(count as f64 / complete.len() as f64);
        let summary = format!("{count} of {} steps complete", complete.len());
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
        } else if has(Blocker::RuntimeMissing) || status.runtime == RuntimePreparation::NeedsSetup {
            "Runtime setup needed"
        } else if status.runtime != RuntimePreparation::Ready {
            "Checking runtime…"
        } else if model_ready {
            "Ready"
        } else {
            "Weights needed"
        };
        let engine = match config.backend {
            crate::config::Backend::NemoSpeech => "Built-in engine",
            crate::config::Backend::MlxAudio => "MLX Audio",
        };
        let model = format!("{engine} · {model}");
        let test_label = if complete[3] {
            "Test passed"
        } else if can_test {
            "Ready to try"
        } else {
            "Available after setup"
        };
        for (index, detail) in [microphone, &shortcut, &model, test_label]
            .into_iter()
            .enumerate()
        {
            self.steps[index].render(detail, complete[index], active == Some(index));
        }

        let step = match (self.microphone_prompt.get(), permissions.microphone) {
            (MicrophonePrompt::Pending, _) => ("Waiting for macOS to finish the microphone request…".into(), None),
            (MicrophonePrompt::Finished, Microphone::NotDetermined) => (
                "Nemo still needs microphone access. Check its Microphone entry in System Settings.".into(),
                Some((Action::MicrophoneSettings, "Open Microphone Settings")),
            ),
            _ => next_step(snapshot, permissions, config.paste, download_size, status.runtime),
        };
        let title = match active {
            _ if downloading => "Downloading the speech model",
            Some(0) => "Set up your microphone",
            Some(1) => "Set up your shortcut",
            Some(2) => "Prepare the speech model",
            Some(3) => "Say something to test Nemo",
            _ => "Dictation is ready",
        };
        self.card_title.setStringValue(&NSString::from_str(title));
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
            let bytes = if total > 0 {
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
        } else if complete[3] {
            (
                format!("Click Start to dictate again or use {}.", snapshot.shortcut),
                None,
            )
        } else {
            step
        };
        if can_test && !downloading {
            action = Some(
                if status.testing_dictation && snapshot.activity == Activity::Recording {
                    (Action::StopTest, "Stop")
                } else {
                    (Action::StartTest, "Start")
                },
            );
        }
        let accessibility_step = matches!(action, Some((Action::AccessibilitySettings, _)));
        let mut showing_accessibility_help = false;
        if let Some(help) = &self.accessibility_help {
            let requested = help.requested.get();
            showing_accessibility_help = accessibility_step && requested;
            help.set_visible(showing_accessibility_help);
            if accessibility_step {
                let (message, title) = accessibility_prompt_step(&help.name, requested);
                guidance = message;
                action = Some((Action::AccessibilitySettings, title));
            }
        }
        self.guidance.setStringValue(&NSString::from_str(&guidance));
        self.guidance.setToolTip(showing_accessibility_help.then(|| {
            NSString::from_str("If the switch is on but Nemo still reports that it needs access, remove the stale entry and add this running app.")
        }).as_deref());
        self.target
            .ivars()
            .current
            .set(action.map(|(action, _)| action));
        self.button.setHidden(action.is_none());
        self.test_button_fill.setHidden(true);
        if let Some((action, title)) = action {
            self.button.setTitle(&NSString::from_str(title));
            let test_action = matches!(action, Action::StartTest | Action::StopTest);
            let primary = !test_action && action != Action::CancelDownload;
            self.button.setFrame(if test_action {
                frame(373.0, 126.0, 101.0, 32.0)
            } else {
                frame(265.0, 108.0, 209.0, 32.0)
            });
            let enabled = matches!(action, Action::CancelDownload | Action::StopTest)
                || snapshot.activity == Activity::Idle;
            let fill = match action {
                Action::StartTest if enabled => Some(NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.08, 0.42, 0.22, 1.0,
                )),
                Action::StopTest => Some(NSColor::colorWithSRGBRed_green_blue_alpha(
                    0.67, 0.15, 0.21, 1.0,
                )),
                _ => None,
            };
            if let Some(fill) = &fill {
                self.test_button_fill.setFillColor(fill);
                self.test_button_fill.setHidden(false);
            }
            self.button.setBordered(fill.is_none());
            self.button
                .setContentTintColor(fill.is_some().then(NSColor::whiteColor).as_deref());
            self.button
                .setBezelColor(primary.then(NSColor::controlAccentColor).as_deref());
            self.button
                .setKeyEquivalent(&NSString::from_str(if primary { "\r" } else { "" }));
            self.button.setEnabled(enabled);
        }
        self.download_progress.setHidden(!downloading);
        self.test.setHidden(!can_test || downloading);
        let activity = match status.operation {
            "Idle"
            | "Model downloaded"
            | "Model unloaded"
            | "Model loaded"
            | "Transcript delivered" => "",
            other => other,
        };
        let feedback = if downloading {
            "Partial downloads are kept."
        } else if can_test && !activity.is_empty() && !in_progress {
            activity
        } else if complete[3] && config.paste {
            "Nemo pasted your transcript into the field."
        } else if complete[3] {
            "Transcript copied. Press Command-V to paste it."
        } else if can_test && config.paste {
            "If paste is unavailable, press Command-V to recover the transcript."
        } else if can_test {
            "Nemo copies the transcript. Press Command-V to paste it."
        } else if !showing_accessibility_help
            && snapshot.activity == Activity::Idle
            && !activity.is_empty()
        {
            activity
        } else {
            ""
        };
        self.result.setFrame(frame(
            46.0,
            96.0,
            if downloading { 202.0 } else { 428.0 },
            30.0,
        ));
        self.result.setStringValue(&NSString::from_str(feedback));
        self.result.setToolTip(Some(&NSString::from_str(feedback)));
    }
}

#[derive(Clone, Copy)]
enum Font {
    Body,
    Medium,
    Heading,
}

fn label(
    view: &NSView,
    mtm: MainThreadMarker,
    text: &str,
    bounds: NSRect,
    size: f64,
    font: Font,
) -> Retained<NSTextField> {
    let field = NSTextField::wrappingLabelWithString(&NSString::from_str(text), mtm);
    let weight = unsafe {
        match font {
            Font::Body => NSFontWeightRegular,
            Font::Medium => NSFontWeightMedium,
            Font::Heading => NSFontWeightSemibold,
        }
    };
    field.setFont(Some(&NSFont::systemFontOfSize_weight(size, weight)));
    field.setFrame(bounds);
    view.addSubview(&field);
    field
}

fn image(
    view: &NSView,
    mtm: MainThreadMarker,
    name: &str,
    bounds: NSRect,
) -> Retained<NSImageView> {
    let image = NSImageView::new(mtm);
    image.setFrame(bounds);
    image.setImage(
        NSImage::imageWithSystemSymbolName_accessibilityDescription(
            &NSString::from_str(name),
            None,
        )
        .as_deref(),
    );
    image.setAccessibilityElement(false);
    view.addSubview(&image);
    image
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

fn frame(x: f64, y: f64, width: f64, height: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(width, height))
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
                        "Prepare the selected model ({size}). Nemo can resume an interrupted download."
                    ),
                    Some((Download, "Prepare Model")),
                )
            } else {
                ("Restore the configured model or select the managed Nemo model in configuration.".into(), None)
            };
        }
        Some(blocker) => (blocker.remedy(), None),
        None => {
            return (
                format!(
                    "Click Start, speak, then click Stop. You can also focus the field and use {}.",
                    snapshot.shortcut
                ),
                None,
            );
        }
    };
    (step.0.into(), step.1)
}

fn accessibility_step() -> (&'static str, Option<(Action, &'static str)>) {
    (
        "Allow Nemo in System Settings to use your shortcut and paste into other apps.",
        Some((Action::AccessibilitySettings, "Open Accessibility Settings")),
    )
}

fn accessibility_prompt_step(name: &str, requested: bool) -> (String, &'static str) {
    if requested {
        (
            format!(
                "Turn on {name}. If it’s missing, drag it in or click +, press Shift–Command–G, and paste the app path."
            ),
            "Open Accessibility Settings",
        )
    } else {
        (
            format!(
                "Use the macOS prompt to add {name}, then turn on its switch in System Settings."
            ),
            "Enable Accessibility",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessibility_guidance_advances_from_prompt_to_the_named_bundle() {
        let (first, button) = accessibility_prompt_step("Nemo Review", false);
        assert_eq!(button, "Enable Accessibility");
        assert!(first.contains("Nemo Review"));
        let (fallback, button) = accessibility_prompt_step("Nemo Review", true);
        assert_eq!(button, "Open Accessibility Settings");
        assert!(fallback.contains("Turn on Nemo Review"));
        assert!(fallback.contains("drag it in"));
        assert!(fallback.contains("Shift–Command–G"));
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
        assert!(guidance.contains("Allow Nemo in System Settings"));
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
