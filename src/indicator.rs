use anyhow::{Context, Result, ensure};
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSBackingStoreType, NSBezierPath, NSBitmapImageFileType, NSButton,
    NSButtonType, NSCellImagePosition, NSColor, NSEvent, NSFont, NSFontWeightMedium, NSPanel,
    NSScreen, NSStatusWindowLevel, NSTextField, NSView, NSWindowCollectionBehavior,
    NSWindowStyleMask, NSWorkspace,
};
use objc2_foundation::{NSDictionary, NSObjectProtocol, NSPoint, NSRect, NSSize, NSString};
use std::{
    cell::RefCell,
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};
use tao::{
    event::Event,
    event_loop::{ControlFlow, EventLoopBuilder},
    platform::{
        macos::{ActivationPolicy, EventLoopExtMacOS},
        run_return::EventLoopExtRunReturn,
    },
};

mod draft;
mod drawing;
mod sample;
use crate::{
    theme::{BarSize, Position, Style, Theme},
    window_style::frame,
};
pub(crate) use drawing::swatch;
use drawing::{button_width, color};
pub(crate) use sample::Sample;
const WIDTH: f64 = crate::window_style::CONTENT;
const FOOT: f64 = 46.;
const SIZE: NSSize = NSSize::new(WIDTH, FOOT);

fn elapsed_label(elapsed: Duration) -> String {
    let hundredths = elapsed.min(crate::config::FAST_LIMIT).as_millis() / 10;
    format!("{}.{:02}s", hundredths / 100, hundredths % 100)
}
const FRAME_INTERVAL: Duration = Duration::from_millis(33);
const WAVE_BARS: usize = 56;

// Keep the spinner continuous across the worker's usual 250–500 ms cadence.
// Only the display waits. Stop, Cancel and new draft text bypass this delay.
const SETTLE_TIME: Duration = Duration::from_millis(600);

enum DraftActivity {
    Listening,
    Updating,
    Settling(Instant),
}

impl DraftActivity {
    fn observe(&mut self, pending: bool, now: Instant) {
        if pending {
            *self = Self::Updating;
        } else if matches!(self, Self::Updating) {
            // Repeated idle acknowledgements must not restart the countdown.
            *self = Self::Settling(now + SETTLE_TIME);
        }
    }

    fn updating(&self, now: Instant) -> bool {
        match self {
            Self::Listening => false,
            Self::Updating => true,
            Self::Settling(until) => now < *until,
        }
    }
}

// Scale each captured RMS independently. Silence stays silent after a peak.
fn displayed_level(rms: f32) -> f32 {
    (rms / 0.20).clamp(0., 1.).sqrt()
}

struct Frame {
    strip_y: f64,
    style: Style,
    phase: Phase,
    levels: [f32; WAVE_BARS],
    rotation: f64,
    busy: bool,
}

impl Frame {
    fn new(phase: Phase) -> Self {
        Self {
            strip_y: 0.,
            phase,
            style: Theme::default().style(),
            levels: [0.0; WAVE_BARS],
            rotation: 0.0,
            busy: false,
        }
    }

    fn advance(&mut self, level: f32, elapsed: Duration) {
        match self.phase {
            Phase::Recording => {
                self.rotation = (elapsed.as_secs_f64() / 0.8 * 360.0) % 360.0;

                self.levels.rotate_left(1);
                self.levels[WAVE_BARS - 1] = displayed_level(level);
            }
            Phase::Transcribing => self.rotation = (elapsed.as_secs_f64() / 0.8 * 360.0) % 360.0,
            Phase::Hidden => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Hidden,
    Recording,
    Transcribing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Stop,
    Cancel,
}

impl Action {
    pub fn command(self, phase: Phase) -> Option<&'static str> {
        match (self, phase) {
            (Self::Stop, Phase::Recording) => Some("stop"),
            (Self::Cancel, Phase::Recording | Phase::Transcribing) => Some("cancel"),
            _ => None,
        }
    }
}

struct ButtonAction {
    style: std::cell::Cell<Style>,
    action: Action,
    on_action: Rc<dyn Fn(Action)>,
}

define_class!(
    #[unsafe(super(NSButton))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ButtonAction]
    struct IndicatorButton;

    unsafe impl NSObjectProtocol for IndicatorButton {}

    impl IndicatorButton {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) { self.paint(); }

        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool { true }

        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool { false }

        #[unsafe(method(activate:))]
        fn activate(&self, _sender: &NSButton) {
            self.setEnabled(false);
            (self.ivars().on_action)(self.ivars().action);
        }
    }
);

impl IndicatorButton {
    fn new(action: Action, on_action: Rc<dyn Fn(Action)>, mtm: MainThreadMarker) -> Retained<Self> {
        let button = Self::alloc(mtm).set_ivars(ButtonAction {
            action,
            on_action,
            style: std::cell::Cell::new(Theme::default().style()),
        });
        let button: Retained<Self> = unsafe {
            msg_send![super(button), initWithFrame: NSRect::new(NSPoint::new(0., 6.0), NSSize::new(32.0, 32.0))]
        };
        let label = match action {
            Action::Stop => "Stop and transcribe",
            Action::Cancel => "Cancel",
        };
        button.setButtonType(NSButtonType::MomentaryPushIn);
        button.setImagePosition(NSCellImagePosition::NoImage);

        button.setBordered(false);

        button.setAccessibilityLabel(Some(&NSString::from_str(label)));
        button.setToolTip(Some(&NSString::from_str(label)));
        unsafe {
            button.setTarget(Some(&button));
            button.setAction(Some(sel!(activate:)));
        }
        button
    }
}

define_class!(
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    struct IndicatorPanel;

    unsafe impl NSObjectProtocol for IndicatorPanel {}

    impl IndicatorPanel {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool { false }

        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool { false }
    }
);

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = RefCell<Frame>]
    struct IndicatorView;

    unsafe impl NSObjectProtocol for IndicatorView {}

    impl IndicatorView {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            self.ivars().borrow().paint(self.bounds());
        }
    }
);

fn overlay(bounds: NSRect, mtm: MainThreadMarker) -> Retained<IndicatorPanel> {
    let panel = IndicatorPanel::alloc(mtm).set_ivars(());
    let panel: Retained<IndicatorPanel> = unsafe {
        msg_send![super(panel), initWithContentRect: bounds,
                styleMask: NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
                backing: NSBackingStoreType::Buffered, defer: false]
    };
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::clearColor()));
    panel.setHasShadow(true);
    panel.setFloatingPanel(true);
    panel.setHidesOnDeactivate(false);
    panel.setIgnoresMouseEvents(false);
    panel.setBecomesKeyOnlyIfNeeded(true);
    panel.setLevel(NSStatusWindowLevel);
    panel.setCollectionBehavior(fullscreen_collection_behavior());
    panel
}

pub(crate) fn snapshot(view: &NSView, path: &Path) -> Result<()> {
    view.display();
    let bounds = view.bounds();
    let bitmap = view
        .bitmapImageRepForCachingDisplayInRect(bounds)
        .context("Cannot create indicator bitmap")?;
    view.cacheDisplayInRect_toBitmapImageRep(bounds, &bitmap);
    let png = unsafe {
        bitmap.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
    }
    .context("Cannot encode indicator PNG")?;
    std::fs::write(path, png.to_vec())?;
    Ok(())
}

fn medium(size: f64) -> Retained<NSFont> {
    NSFont::systemFontOfSize_weight(size, unsafe { NSFontWeightMedium })
}

fn field(view: &NSView, title: &str, size: f64) -> Retained<NSTextField> {
    let field = NSTextField::labelWithString(&NSString::from_str(title), view.mtm());
    field.setFont(Some(&medium(size)));
    view.addSubview(&field);
    field
}

// Settings embeds the very same views, with sample data and local actions.
pub(crate) struct Overlay {
    container: Retained<NSView>,
    view: Retained<IndicatorView>,
    controls: Retained<NSView>,
    draft: draft::Draft,
    label: Retained<NSTextField>,
    timer: Retained<NSTextField>,
    activity: Retained<NSTextField>,
    stop: Retained<IndicatorButton>,
    cancel: Retained<IndicatorButton>,
    theme: Theme,
}

impl Overlay {
    pub fn new(mtm: MainThreadMarker, on_action: impl Fn(Action) + 'static) -> Self {
        let bounds = NSRect::new(NSPoint::new(0., 0.), SIZE);
        let container = NSView::initWithFrame(NSView::alloc(mtm), bounds);
        let view = IndicatorView::alloc(mtm).set_ivars(RefCell::new(Frame::new(Phase::Hidden)));
        let view: Retained<IndicatorView> = unsafe { msg_send![super(view),initWithFrame:bounds] };
        container.addSubview(&view);
        let controls = NSView::initWithFrame(NSView::alloc(mtm), bounds);
        view.addSubview(&controls);
        let label = field(&controls, "Transcribing", 13.);
        label.setFrame(frame(36., FOOT / 2. - 9., WIDTH - 90., 18.));
        let timer = field(&controls, "", 13.);

        timer.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(
            13.,
            unsafe { NSFontWeightMedium },
        )));
        timer.setAccessibilityLabel(Some(&NSString::from_str("Recording duration in seconds")));
        let activity = field(&controls, "Listening", 12.);
        activity.setAccessibilityLabel(Some(&NSString::from_str("Draft processing")));
        let action: Rc<dyn Fn(Action)> = Rc::new(on_action);
        let stop = IndicatorButton::new(Action::Stop, action.clone(), mtm);
        let cancel = IndicatorButton::new(Action::Cancel, action, mtm);
        cancel.setFrame(frame(WIDTH - 42., FOOT / 2. - 16., 32., 32.));
        controls.addSubview(&stop);
        controls.addSubview(&cancel);
        let draft = draft::Draft::new(&view);
        let mut result = Self {
            container,
            view,
            controls,
            draft,
            label,
            timer,
            activity,
            stop,
            cancel,
            theme: Theme::default(),
        };
        result.configure(Theme::default());
        result.phase(Phase::Hidden);
        result
    }

    pub fn view(&self) -> &NSView {
        &self.container
    }

    pub fn configure(&mut self, theme: Theme) {
        self.theme = theme;
        let style = theme.style();
        let p = style.colors.palette();
        self.view.ivars().borrow_mut().style = style;
        self.label.setTextColor(Some(&color(p.ink)));
        self.timer.setTextColor(Some(&color(p.timer)));
        self.draft.configure(style);
        let row = drawing::footer(style);
        self.timer
            .setFrame(frame(row.dot + 11., FOOT / 2. - 9., 63., 18.));
        let width = button_width(style);
        self.stop
            .setFrame(frame(WIDTH - 47. - width, FOOT / 2. - 16., width, 32.));
        self.stop.configure(style);
        self.cancel.configure(style);
        self.activity
            .setFrame(frame(row.status + 12., FOOT / 2. - 8., 74., 18.));
        self.refresh_status();
    }

    fn phase(&mut self, phase: Phase) {
        let mut state = Frame::new(phase);
        state.style = self.theme.style();
        *self.view.ivars().borrow_mut() = state;
        self.draft.update(Default::default(), Instant::now(), false);
        self.label.setHidden(phase != Phase::Transcribing);
        self.label
            .setStringValue(&NSString::from_str("Transcribing"));
        self.timer.setHidden(phase != Phase::Recording);
        self.activity.setHidden(phase != Phase::Recording);
        self.timer.setStringValue(&NSString::from_str("0.00s"));
        self.stop.setHidden(phase != Phase::Recording);
        self.stop.setEnabled(phase == Phase::Recording);
        self.cancel.setHidden(phase == Phase::Hidden);
        self.cancel.setEnabled(phase != Phase::Hidden);
        self.refresh_status();
    }

    fn refresh_status(&self) {
        let state = self.view.ivars().borrow();
        let p = state.style.colors.palette();
        let text = if state.busy {
            "Updating"
        } else if state.style.layout == crate::theme::Layout::Plain
            && !self.draft.current.is_empty()
        {
            "Live draft"
        } else {
            "Listening"
        };
        self.activity.setStringValue(&NSString::from_str(text));
        self.activity.setTextColor(Some(&color(if state.busy {
            p.accent
        } else {
            p.secondary
        })));
        self.view.setNeedsDisplay(true);
    }

    fn layout(&mut self, limit: f64) -> NSSize {
        let height = self
            .draft
            .layout(WIDTH, FOOT, limit / self.theme.bar_size.scale());
        self.arrange(height)
    }

    fn animate_draft(&mut self, now: Instant) -> Option<NSSize> {
        let size = self.draft.animate(now)?;
        Some(self.arrange(size.height))
    }

    // Keep the buttons against the chosen screen edge throughout a line wrap.
    fn arrange(&self, height: f64) -> NSSize {
        let (strip_y, draft_y) = match self.theme.position {
            Position::Bottom => (0., FOOT),
            Position::Top => (height - FOOT, 0.),
        };
        self.controls.setFrameOrigin(NSPoint::new(0., strip_y));
        self.draft.set_origin(draft_y);
        self.view.ivars().borrow_mut().strip_y = strip_y;
        self.fit(height)
    }

    // Lay out in the original coordinates. AppKit scales native text, drawing,
    // scrolling and hit testing together. Round only the outer window height.
    fn fit(&self, height: f64) -> NSSize {
        let scale = self.theme.bar_size.scale();
        let scaled = height * scale;
        let y = match self.theme.position {
            Position::Bottom => 0.,
            Position::Top => scaled.ceil() - scaled,
        };
        let target = frame(0., y, WIDTH * scale, scaled);
        if self.view.frame() != target {
            self.view.setFrame(target);
            self.view.setBoundsSize(NSSize::new(WIDTH, height));
        }
        self.view.setNeedsDisplay(true);
        NSSize::new(WIDTH * scale, scaled.ceil())
    }

    fn tick(&mut self, elapsed: Duration, level: f32) {
        self.timer
            .setStringValue(&NSString::from_str(&elapsed_label(elapsed)));
        self.view.ivars().borrow_mut().advance(level, elapsed);
        self.view.setNeedsDisplay(true);
    }
}

pub struct Indicator {
    offscreen: bool,
    panel: Retained<IndicatorPanel>,
    overlay: Overlay,
    draft_activity: DraftActivity,
    phase: Phase,
    started: Instant,
    next_frame: Instant,
}

impl Indicator {
    pub fn new(on_action: impl Fn(Action) + 'static) -> Self {
        let mtm = MainThreadMarker::new().expect("Indicator is created on the main thread");
        let panel = overlay(NSRect::new(NSPoint::new(0., 0.), SIZE), mtm);
        let overlay = Overlay::new(mtm, on_action);
        panel.setContentView(Some(overlay.view()));
        Self {
            offscreen: false,
            panel,
            overlay,
            draft_activity: DraftActivity::Listening,
            phase: Phase::Hidden,
            started: Instant::now(),
            next_frame: Instant::now(),
        }
    }

    pub fn set_theme(&mut self, theme: Theme) {
        // Changing transparency alone should leave an in-progress wrap alone.
        if self.overlay.theme.opacity_percent != theme.opacity_percent {
            self.panel.setAlphaValue(theme.alpha());
            self.overlay.theme.opacity_percent = theme.opacity_percent;
        }
        if self.overlay.theme != theme {
            self.overlay.configure(theme);
            self.layout();
        }
    }

    fn layout(&mut self) {
        self.layout_on(self.panel.screen().map(|s| s.visibleFrame()));
    }

    fn layout_on(&mut self, visible: Option<NSRect>) {
        let limit = visible.map_or(700., |r| r.size.height - EDGE_MARGIN - 12.);
        let size = self.overlay.layout(limit);
        let origin = visible.map_or(self.panel.frame().origin, |r| {
            panel_origin(r, size, self.overlay.theme.position)
        });
        self.set_frame(NSRect::new(origin, size));
    }

    fn resize(&self, size: NSSize) {
        let current = self.panel.frame();
        let mut origin = current.origin;
        if self.overlay.theme.position == Position::Top {
            origin.y += current.size.height - size.height;
        }
        self.set_frame(NSRect::new(origin, size));
    }

    fn set_frame(&self, frame: NSRect) {
        if self.panel.frame() != frame {
            self.panel.setFrame_display(frame, false);
            self.panel.invalidateShadow();
        }
    }

    pub fn set_progress_label(&self, text: &str) {
        self.overlay.label.setStringValue(&NSString::from_str(text));
    }

    pub fn set_phase(&mut self, phase: Phase) {
        if self.phase == phase {
            return;
        }
        self.started = Instant::now();
        self.next_frame = self.started;
        self.draft_activity = DraftActivity::Listening;
        if phase == Phase::Hidden {
            self.panel.orderOut(None);
        }
        let screen = if self.phase == Phase::Hidden {
            let mtm = self.panel.mtm();
            let pointer = NSEvent::mouseLocation();
            NSScreen::screens(mtm)
                .iter()
                .find(|s| contains(s.frame(), pointer))
                .or_else(|| NSScreen::mainScreen(mtm))
        } else {
            self.panel.screen()
        };
        self.phase = phase;
        self.overlay.phase(phase);
        self.layout_on(screen.map(|s| s.visibleFrame()));
        if phase != Phase::Hidden && !self.offscreen {
            self.panel.orderFrontRegardless();
        }
    }

    pub fn recording(&mut self, started: Instant, (draft, busy): (std::sync::Arc<str>, bool)) {
        self.started = started;
        self.draft_activity.observe(busy, Instant::now());
        self.set_draft(draft);
    }

    fn refresh_activity(&self, now: Instant) {
        let updating = self.draft_activity.updating(now);
        if self.overlay.view.ivars().borrow().busy != updating {
            self.overlay.view.ivars().borrow_mut().busy = updating;
            self.overlay.refresh_status();
        }
    }

    pub fn set_draft(&mut self, text: std::sync::Arc<str>) {
        if self.phase == Phase::Recording && text != self.overlay.draft.current {
            self.overlay
                .draft
                .update(text, Instant::now(), !self.overlay.theme.instant_text);
            self.overlay.refresh_status();
            self.layout();
        }
    }

    pub fn animate(&mut self, level: impl FnOnce() -> f32) -> Option<Instant> {
        if self.phase == Phase::Hidden {
            return None;
        }
        let now = Instant::now();
        if now >= self.next_frame {
            let elapsed = now.saturating_duration_since(self.started);
            if self.phase == Phase::Recording {
                self.refresh_activity(now);
            }
            if let Some(size) = self.overlay.animate_draft(now) {
                self.resize(size);
            }
            self.overlay.tick(elapsed, level());
            self.next_frame = now + FRAME_INTERVAL;
        }
        Some(self.next_frame)
    }

    fn verify(&self, phase: Phase) -> Result<()> {
        ensure!(
            self.panel.isVisible() == (phase != Phase::Hidden),
            "Indicator visibility disagrees with {phase:?}"
        );
        ensure!(
            !self.panel.isKeyWindow() && !self.panel.isMainWindow(),
            "Indicator took keyboard focus"
        );
        ensure!(
            !self.panel.canBecomeKeyWindow() && !self.panel.canBecomeMainWindow(),
            "Indicator can take keyboard focus"
        );
        ensure!(
            !self.panel.ignoresMouseEvents(),
            "Indicator ignores its controls"
        );
        ensure!(
            self.overlay.stop.isHidden() == (phase != Phase::Recording),
            "Stop visibility disagrees with phase"
        );
        ensure!(
            self.overlay.cancel.isHidden() == (phase == Phase::Hidden),
            "Cancel visibility disagrees with phase"
        );
        ensure!(
            !self.overlay.stop.acceptsFirstResponder()
                && !self.overlay.cancel.acceptsFirstResponder(),
            "Indicator controls accept keyboard focus"
        );
        ensure!(
            self.overlay.stop.acceptsFirstMouse(None)
                && self.overlay.cancel.acceptsFirstMouse(None),
            "Indicator controls require activation before clicking"
        );
        for button in [&self.overlay.stop, &self.overlay.cancel] {
            let button: &NSView = button;
            if !button.isHidden() {
                let center = NSPoint::new(button.bounds().size.width / 2., 16.);
                let point = button.convertPoint_toView(center, None);
                let hit = self.overlay.container.hitTest(point);
                ensure!(
                    hit.as_deref() == Some(button),
                    "Indicator button is covered or outside the panel"
                );
            }
        }
        ensure!(
            self.overlay.timer.isHidden() == (phase != Phase::Recording),
            "Timer visibility disagrees with phase"
        );
        match phase {
            Phase::Recording => ensure!(
                self.overlay.label.isHidden()
                    && self.overlay.view.ivars().borrow().phase == Phase::Recording,
                "Recording waveform missing"
            ),
            Phase::Transcribing => ensure!(
                self.overlay.label.stringValue().to_string() == "Transcribing",
                "Transcribing label missing"
            ),
            Phase::Hidden => {}
        }
        Ok(())
    }

    fn verify_draft(&mut self, output: Option<&Path>) -> Result<()> {
        let origin = self.panel.frame().origin;
        let controls = self.overlay.controls.frame();
        self.set_draft("Meet me on Tuesday".into());
        self.set_draft("Meet me on Thursday afternoon.".into());
        ensure!(
            self.overlay.draft.text.stringValue().to_string() == "Meet me on Thursday afternoon."
                && self.panel.frame().origin == origin,
            "Draft disturbed controls or failed to replace text"
        );
        let short = self.panel.frame();
        let paragraph = "The tomatoes need water before sunset, but the herbs can wait until tomorrow. Leave the blue watering can beside the gate, and remember to close the garden shed.";
        self.set_draft(paragraph.into());
        let now = Instant::now();
        if let Some(output) = output {
            self.snapshot(&output.join("draft-entering.png"))?;
        }
        if let Some(size) = self.overlay.animate_draft(now + Duration::from_millis(60)) {
            self.resize(size);
            ensure!(
                size.height > short.size.height && self.panel.frame().origin == origin,
                "Wrapping text failed to grow upward"
            );
        }
        if let Some(size) = self.overlay.animate_draft(now + Duration::from_secs(1)) {
            self.resize(size);
        }
        ensure!(
            self.panel.frame().origin == origin
                && self.panel.frame().size.height > short.size.height
                && self.overlay.controls.frame() == controls
                && self.overlay.draft.current.as_ref() == paragraph,
            "Draft did not grow above fixed controls"
        );
        if let Some(output) = output {
            self.snapshot(&output.join("draft.png"))?;
        }
        let long = paragraph.repeat(80);
        self.set_draft(long.clone().into());
        ensure!(
            self.overlay.draft.scroll.hasVerticalScroller()
                && self.overlay.draft.current.as_ref() == long,
            "Long draft must remain available for scrolling"
        );
        self.set_draft(paragraph.into());
        ensure!(
            !self.overlay.draft.scroll.hasVerticalScroller(),
            "Shortened draft did not shrink"
        );

        // Exercise a live appearance change without clearing text or moving the panel.
        self.set_theme(Theme {
            preset: crate::theme::Preset::Cloud,
            instant_text: true,
            ..Default::default()
        });
        ensure!(
            self.overlay.draft.current.as_ref() == paragraph && self.panel.frame().origin == origin,
            "Changing the theme lost the draft"
        );
        self.set_draft("Short draft".into());
        self.set_draft(paragraph.into());
        ensure!(
            self.overlay.animate_draft(Instant::now()).is_none(),
            "Instant text animated a line wrap"
        );
        for &bar_size in BarSize::ALL {
            self.set_draft(paragraph.into());
            self.set_theme(Theme {
                bar_size,
                ..Default::default()
            });
            let panel = self.panel.frame();
            ensure!(
                panel.size.width == WIDTH * bar_size.scale()
                    && panel.origin.y == origin.y
                    && panel.origin.x + panel.size.width / 2. == origin.x + short.size.width / 2.,
                "Resizing moved the bottom anchor"
            );
            self.verify(Phase::Recording)?;
            self.verify_top(output, paragraph, &long)?;
        }
        self.set_theme(Theme::default());
        self.set_draft(paragraph.into());
        ensure!(
            self.panel.frame().origin == origin && self.panel.alphaValue() == 1.,
            "Returning to the default did not restore placement and opacity"
        );
        Ok(())
    }

    fn verify_top(&mut self, output: Option<&Path>, paragraph: &str, long: &str) -> Result<()> {
        let bar_size = self.overlay.theme.bar_size;
        self.set_theme(Theme {
            position: Position::Top,
            opacity_percent: 25,
            bar_size,
            ..Default::default()
        });
        let visible = self
            .panel
            .screen()
            .context("Missing indicator screen")?
            .visibleFrame();
        let top = visible.origin.y + visible.size.height - EDGE_MARGIN;
        let check_top = |ui: &Self| -> Result<()> {
            let panel = ui.panel.frame();
            let controls = ui
                .overlay
                .controls
                .convertPoint_toView(NSPoint::new(0., FOOT), None);
            ensure!(
                panel.origin.y + panel.size.height == top
                    && (panel.origin.y + controls.y - top).abs() < 0.01
                    && panel.size.width == WIDTH * bar_size.scale()
                    && panel.origin.y >= visible.origin.y
                    && (ui.panel.alphaValue() - 0.25).abs() < 0.005,
                "Top controls moved, overflowed the display or lost opacity"
            );
            Ok(())
        };
        ensure!(
            self.overlay.draft.current.as_ref() == paragraph,
            "Moving lost the draft"
        );
        check_top(self)?;
        self.verify(Phase::Recording)?;
        if let Some(output) = output
            && bar_size == BarSize::Large
        {
            self.snapshot(&output.join("draft-top.png"))?;
        }
        self.set_draft("Short draft".into());
        let now = Instant::now();
        for ms in [60, 200] {
            if let Some(size) = self.overlay.animate_draft(now + Duration::from_millis(ms)) {
                self.resize(size);
            }
            check_top(self)?;
        }
        self.set_draft(long.into());
        check_top(self)?;
        ensure!(
            self.overlay.draft.scroll.hasVerticalScroller(),
            "Top draft did not scroll"
        );
        let text = &self.overlay.draft.text;
        text.scrollPoint(NSPoint::new(0., 0.));
        let start = text.visibleRect();
        text.scrollPoint(NSPoint::new(0., text.frame().size.height));
        ensure!(
            text.visibleRect().origin.y > start.origin.y,
            "Could not scroll the scaled draft"
        );
        self.set_phase(Phase::Transcribing);
        check_top(self)?;
        self.verify(Phase::Transcribing)?;
        self.set_phase(Phase::Recording);
        Ok(())
    }

    fn snapshot(&self, path: &Path) -> Result<()> {
        snapshot(self.overlay.view(), path)
    }
}

#[cfg(feature = "preview-tools")]
mod demo;
#[cfg(feature = "preview-tools")]
pub use demo::demo;

fn fullscreen_collection_behavior() -> NSWindowCollectionBehavior {
    NSWindowCollectionBehavior::CanJoinAllSpaces
        | NSWindowCollectionBehavior::CanJoinAllApplications
        | NSWindowCollectionBehavior::FullScreenAuxiliary
}

fn contains(frame: NSRect, point: NSPoint) -> bool {
    point.x >= frame.origin.x
        && point.x < frame.origin.x + frame.size.width
        && point.y >= frame.origin.y
        && point.y < frame.origin.y + frame.size.height
}

const EDGE_MARGIN: f64 = 16.;

fn panel_origin(visible: NSRect, size: NSSize, position: Position) -> NSPoint {
    NSPoint::new(
        visible.origin.x + (visible.size.width - size.width) / 2.,
        visible.origin.y
            + match position {
                Position::Bottom => EDGE_MARGIN,
                Position::Top => visible.size.height - EDGE_MARGIN - size.height,
            },
    )
}

pub fn preview(output: Option<&Path>) -> Result<()> {
    let frontmost = || {
        NSWorkspace::sharedWorkspace()
            .frontmostApplication()
            .map(|app| app.processIdentifier())
    };
    let original_app = frontmost().context("No foreground app to verify focus preservation")?;
    if let Some(output) = output {
        std::fs::create_dir_all(output)?;
    }
    let mut event_loop = EventLoopBuilder::<()>::new().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    event_loop.set_activate_ignoring_other_apps(false);
    #[cfg(feature = "preview-tools")]
    if let Some(output) = output {
        crate::themes::verify(&event_loop, output)?;
    }
    let actions = Rc::new(RefCell::new(Vec::new()));
    let observed = actions.clone();
    let mut indicator = Indicator::new(move |action| observed.borrow_mut().push(action));
    indicator.verify(Phase::Hidden)?;
    let mut next = Instant::now();
    let mut frame_step = 0;
    let phases = [Phase::Recording, Phase::Transcribing, Phase::Hidden];
    let mut step = 0;
    let mut result = Ok(());
    event_loop.run_return(|event, _, flow| {
        if matches!(event, Event::LoopDestroyed) {
            return;
        }
        if result.is_err() || step == phases.len() {
            *flow = ControlFlow::Exit;
            return;
        }
        if Instant::now() < next {
            let elapsed = indicator.started.elapsed().as_secs_f32();
            let level = if elapsed < 1.0 {
                (elapsed * 18.0).sin().abs() * 0.06
            } else {
                0.0
            };
            let animation = indicator.animate(|| level);
            if frame_step < 2 && elapsed >= 0.5 + frame_step as f32 * 0.6 {
                if let Some(output) = output {
                    let name = match indicator.phase {
                        Phase::Recording => "recording",
                        Phase::Transcribing => "transcribing",
                        Phase::Hidden => unreachable!(),
                    };
                    if let Err(error) =
                        indicator.snapshot(&output.join(format!("{name}-{}.png", frame_step + 1)))
                    {
                        result = Err(error);
                    }
                }
                frame_step += 1;
            }
            *flow = ControlFlow::WaitUntil(animation.map_or(next, |frame| frame.min(next)));
            return;
        }
        frame_step = 0;
        let phase = phases[step];
        step += 1;
        result = (|| {
            ensure!(
                frontmost() == Some(original_app),
                "Foreground app changed during preview"
            );
            if let Some(output) = output
                && step > 1
            {
                let previous = if phase == Phase::Transcribing {
                    "recording"
                } else {
                    "transcribing"
                };
                ensure!(
                    std::fs::read(output.join(format!("{previous}-1.png")))?
                        != std::fs::read(output.join(format!("{previous}-2.png")))?,
                    "{previous} animation produced identical frames"
                );
            }
            indicator.set_phase(phase);
            indicator.set_phase(phase);
            indicator.verify(phase)?;
            actions.borrow_mut().clear();
            if phase == Phase::Recording {
                ensure!(
                    indicator.overlay.timer.stringValue().to_string() == "0.00s",
                    "Timer did not reset"
                );
                if let Some(output) = output {
                    indicator
                        .overlay
                        .timer
                        .setStringValue(&NSString::from_str(&elapsed_label(Duration::from_secs(
                            1000,
                        ))));
                    indicator.snapshot(&output.join("timer-limit.png"))?;
                    indicator
                        .overlay
                        .timer
                        .setStringValue(&NSString::from_str("0.00s"));
                }
                let fixed = indicator.panel.frame();
                ensure!(
                    indicator.overlay.activity.stringValue().to_string() == "Listening",
                    "Recording inherited a stale spinner"
                );
                indicator.recording(indicator.started, ("Unchanged words".into(), true));
                indicator.refresh_activity(Instant::now());
                ensure!(
                    indicator.overlay.activity.stringValue().to_string() == "Updating",
                    "Missing busy indication"
                );
                if let Some(output) = output {
                    indicator.snapshot(&output.join("updating.png"))?;
                }
                indicator.recording(indicator.started, ("Unchanged words".into(), false));
                let gap = Instant::now();
                indicator.refresh_activity(gap);
                ensure!(
                    indicator.overlay.activity.stringValue().to_string() == "Updating"
                        && indicator.overlay.view.ivars().borrow().busy,
                    "The spinner blinked between draft updates"
                );
                indicator.refresh_activity(gap + SETTLE_TIME);
                ensure!(
                    indicator.overlay.activity.stringValue().to_string() == "Listening"
                        && indicator.panel.frame().origin == fixed.origin,
                    "Settling moved the recording bar or left it busy"
                );
                if let Some(output) = output {
                    indicator.snapshot(&output.join("listening.png"))?;
                }
                indicator.verify_draft(output)?;
                unsafe { indicator.overlay.stop.performClick(None) };
                unsafe { indicator.overlay.stop.performClick(None) };
                unsafe { indicator.overlay.cancel.performClick(None) };
                ensure!(
                    *actions.borrow() == [Action::Stop, Action::Cancel],
                    "Recording buttons dispatched incorrect actions"
                );
                indicator.overlay.stop.setEnabled(true);
                indicator.overlay.cancel.setEnabled(true);
            } else if phase == Phase::Transcribing {
                indicator.set_draft("Late result".into());
                ensure!(
                    indicator.overlay.draft.scroll.isHidden()
                        && indicator.overlay.draft.text.stringValue().is_empty(),
                    "Draft survived Stop"
                );
                unsafe { indicator.overlay.stop.performClick(None) };
                unsafe { indicator.overlay.cancel.performClick(None) };
                ensure!(
                    *actions.borrow() == [Action::Cancel],
                    "Transcribing controls dispatched incorrect actions"
                );
                indicator.overlay.cancel.setEnabled(true);
            } else {
                unsafe { indicator.overlay.stop.performClick(None) };
                unsafe { indicator.overlay.cancel.performClick(None) };
                ensure!(
                    actions.borrow().is_empty(),
                    "Hidden controls dispatched an action"
                );
            }
            ensure!(
                frontmost() == Some(original_app),
                "Indicator control changed the foreground app"
            );
            if let Some(output) = output {
                match phase {
                    Phase::Recording => indicator.snapshot(&output.join("recording.png"))?,
                    Phase::Transcribing => indicator.snapshot(&output.join("transcribing.png"))?,
                    Phase::Hidden => {}
                }
            }
            println!(
                "Verified {phase:?}: window={} frame={:?}",
                indicator.panel.windowNumber(),
                indicator.panel.frame()
            );
            Ok(())
        })();
        if result.is_err() || step == phases.len() {
            *flow = ControlFlow::Exit;
        } else {
            next = Instant::now() + Duration::from_secs(2);
            let frame = indicator.animate(|| 0.0);
            *flow = ControlFlow::WaitUntil(frame.map_or(next, |frame| frame.min(next)));
        }
    });
    indicator.set_phase(Phase::Hidden);
    ensure!(
        indicator.overlay.draft.scroll.isHidden(),
        "Hidden indicator left a draft onscreen"
    );
    ensure!(
        indicator
            .animate(|| panic!("Hidden indicator sampled audio"))
            .is_none(),
        "Hidden indicator scheduled animation"
    );
    ensure!(
        frontmost() == Some(original_app),
        "Foreground app changed after hiding the indicator"
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_stop_cannot_start_a_recording_and_cancel_only_applies_to_visible_work() {
        assert_eq!(Action::Stop.command(Phase::Recording), Some("stop"));
        for phase in [Phase::Hidden, Phase::Transcribing] {
            assert_eq!(Action::Stop.command(phase), None);
        }
        assert_eq!(Action::Cancel.command(Phase::Hidden), None);
        for phase in [Phase::Recording, Phase::Transcribing] {
            assert_eq!(Action::Cancel.command(phase), Some("cancel"));
        }
    }

    #[test]
    fn elapsed_seconds_use_hundredths_and_never_roll_over() {
        for (ms, expected) in [
            (0, "0.00s"),
            (9, "0.00s"),
            (10, "0.01s"),
            (999, "0.99s"),
            (60_039, "60.03s"),
            (999_989, "999.98s"),
            (999_990, "999.99s"),
            (1_000_000, "999.99s"),
        ] {
            assert_eq!(elapsed_label(Duration::from_millis(ms)), expected);
        }
        assert_eq!(elapsed_label(Duration::MAX), "999.99s");
    }

    #[test]
    fn draft_indicator_waits_for_a_continuous_gap_even_if_acknowledgements_stop() {
        let mut activity = DraftActivity::Listening;
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        activity.observe(false, start);
        assert!(!activity.updating(start));
        activity.observe(true, at(10));
        assert!(activity.updating(at(10)));
        assert!(activity.updating(at(2000))); // A long job stays visible.
        activity.observe(false, at(2000));
        activity.observe(false, at(2400));
        assert!(activity.updating(at(2599)));
        assert!(!activity.updating(at(2600)));
    }

    #[test]
    fn successive_draft_jobs_keep_one_continuous_spinner() {
        let mut activity = DraftActivity::Listening;
        let start = Instant::now();
        for ms in [0, 250, 500, 1000, 1500, 2000] {
            let now = start + Duration::from_millis(ms);
            if ms > 0 {
                assert!(activity.updating(now));
            }
            activity.observe(true, now);
            assert!(activity.updating(now));
            activity.observe(false, now + Duration::from_millis(75));
            assert!(activity.updating(now + Duration::from_millis(225)));
        }
        assert!(!activity.updating(start + Duration::from_millis(2675)));
    }

    #[test]
    fn waveform_shows_audio_history_then_settles_to_silence() {
        let mut frame = Frame::new(Phase::Recording);
        frame.advance(0.04, Duration::ZERO);
        let peak = frame.levels[WAVE_BARS - 1];
        assert!((peak - 0.2_f32.sqrt()).abs() < 1e-6);
        frame.advance(0.0, FRAME_INTERVAL);
        assert_eq!(frame.levels[WAVE_BARS - 2], peak);
        assert_eq!(frame.levels[WAVE_BARS - 1], 0.);
        for _ in 0..100 {
            frame.advance(0.0, FRAME_INTERVAL);
        }
        assert!(frame.levels.iter().all(|level| *level < 0.001));
        assert_eq!(Frame::new(Phase::Recording).levels, [0.0; WAVE_BARS]);
    }

    #[test]
    fn spinner_rotates_with_elapsed_time_and_wraps_each_cycle() {
        let mut frame = Frame::new(Phase::Transcribing);
        frame.advance(0.0, Duration::from_millis(200));
        assert_eq!(frame.rotation, 90.0);
        frame.advance(0.0, Duration::from_millis(1000));
        assert_eq!(frame.rotation, 90.0);
    }

    #[test]
    fn overlay_joins_other_applications_full_screen_spaces() {
        let behavior = fullscreen_collection_behavior();
        assert!(behavior.contains(NSWindowCollectionBehavior::CanJoinAllSpaces));
        assert!(behavior.contains(NSWindowCollectionBehavior::CanJoinAllApplications));
        assert!(behavior.contains(NSWindowCollectionBehavior::FullScreenAuxiliary));
        assert!(!behavior.contains(NSWindowCollectionBehavior::Stationary));
    }

    #[test]
    fn indicator_sits_above_the_dock_on_the_visible_screen() {
        assert_eq!(
            panel_origin(
                NSRect::new(NSPoint::new(0.0, 80.0), NSSize::new(1440.0, 798.0)),
                SIZE,
                Position::Bottom
            ),
            NSPoint::new(488.0, 96.0)
        );
    }

    #[test]
    fn indicator_centers_on_a_display_left_of_and_below_the_primary_display() {
        assert_eq!(
            panel_origin(
                NSRect::new(NSPoint::new(-1920.0, -1080.0), NSSize::new(1920.0, 1056.0)),
                SIZE,
                Position::Bottom
            ),
            NSPoint::new(-1192.0, -1064.0)
        );
    }

    #[test]
    fn top_stays_below_the_menu_bar_as_the_panel_grows_on_another_display() {
        let visible = frame(-1920., -1080., 1920., 1056.);
        for height in [FOOT, 152., 1028.] {
            let origin = panel_origin(visible, NSSize::new(WIDTH, height), Position::Top);
            assert_eq!(origin, NSPoint::new(-1192., -40. - height));
        }
    }

    #[test]
    fn display_selection_uses_global_coordinates_and_excludes_shared_edges() {
        let left = NSRect::new(NSPoint::new(-1920.0, -100.0), NSSize::new(1920.0, 1080.0));
        assert!(contains(left, NSPoint::new(-960.0, 400.0)));
        assert!(!contains(left, NSPoint::new(0.0, 400.0)));
        assert!(!contains(left, NSPoint::new(-960.0, -101.0)));
    }
}
