//! AppKit presentation for the settings pages. All frames use points.
use super::*;
use crate::{
    ui::{OverlayController, ThemeSwatch},
    window_style::system_font,
};
use objc2::{AnyThread, runtime::Sel};
use objc2_app_kit::{
    NSAppearanceCustomization, NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSBezierPath,
    NSLineBreakMode, NSTextAlignment,
};
use objc2_foundation::{NSData, NSRect};

fn panel(view: &NSView, bounds: NSRect, radius: f64, color: &NSColor) -> Retained<NSBox> {
    let bg = NSBox::new(view.mtm());
    bg.setBoxType(NSBoxType::Custom);
    bg.setFrame(bounds);
    bg.setBorderWidth(0.);
    bg.setCornerRadius(radius);
    bg.setFillColor(color);
    view.addSubview(&bg);
    bg
}

fn text(
    view: &NSView,
    value: &str,
    bounds: NSRect,
    size: f64,
    font: Font,
) -> Retained<NSTextField> {
    label(view, view.mtm(), value, bounds, size, font)
}

fn button(
    view: &NSView,
    target: &PreferencesTarget,
    action: Sel,
    title: &str,
    bounds: NSRect,
) -> Retained<NSButton> {
    let btn = unsafe {
        NSButton::buttonWithTitle_target_action(
            &NSString::from_str(title),
            Some(target),
            Some(action),
            view.mtm(),
        )
    };
    btn.setFrame(bounds);
    view.addSubview(&btn);
    btn
}

fn link(
    view: &NSView,
    target: &PreferencesTarget,
    pane: Pane,
    title: &str,
    bounds: NSRect,
) -> Retained<NSButton> {
    let btn = button(view, target, sel!(selectPane:), title, bounds);
    btn.setTag(pane as isize);
    btn
}

pub(super) struct Navigation {
    pub(super) buttons: [Retained<NSButton>; PANE_COUNT],
    labels: [Retained<NSTextField>; PANE_COUNT],
    highlight: Retained<NSBox>,
    status: Retained<NSTextField>,
    status_icon: Retained<NSImageView>,
}

impl Navigation {
    pub(super) fn new(root: &NSView, target: &PreferencesTarget) -> Self {
        let mtm = root.mtm();
        panel(
            root,
            root.bounds(),
            0.,
            &NSColor::colorWithSRGBRed_green_blue_alpha(0.39, 0.45, 0.51, 0.046),
        )
        .setAutoresizingMask(Resize::ViewHeightSizable | Resize::ViewWidthSizable);
        let sidebar = NSView::initWithFrame(
            NSView::alloc(mtm),
            frame(0., 0., SIDEBAR, root.bounds().size.height),
        );
        sidebar.setAutoresizingMask(Resize::ViewHeightSizable);
        root.addSubview(&sidebar);
        let view = &*sidebar;
        panel(
            view,
            view.bounds(),
            0.,
            &NSColor::colorWithSRGBRed_green_blue_alpha(0.39, 0.45, 0.51, 0.063),
        )
        .setAutoresizingMask(Resize::ViewHeightSizable);
        panel(
            view,
            frame(SIDEBAR - 1., 0., 1., PANE_HEIGHT),
            0.,
            &NSColor::separatorColor(),
        )
        .setAutoresizingMask(Resize::ViewHeightSizable);
        let mark = panel(
            view,
            frame(23., PANE_HEIGHT - 92., 38., 38.),
            11.,
            &NSColor::colorWithSRGBRed_green_blue_alpha(0.94, 0.34, 0.21, 1.),
        );
        mark.setAutoresizingMask(Resize::ViewMinYMargin);
        let wave = image(
            view,
            mtm,
            "waveform",
            frame(29., PANE_HEIGHT - 86., 26., 26.),
        );
        wave.setContentTintColor(Some(&NSColor::whiteColor()));
        wave.setAutoresizingMask(Resize::ViewMinYMargin);
        text(
            view,
            "Nemo",
            frame(71., PANE_HEIGHT - 88., 130., 30.),
            21.,
            Font::Heading,
        )
        .setAutoresizingMask(Resize::ViewMinYMargin);
        let highlight = panel(
            view,
            frame(14., 0., SIDEBAR - 28., 40.),
            9.,
            &NSColor::systemTealColor().colorWithAlphaComponent(0.17),
        );
        highlight.setAutoresizingMask(Resize::ViewMinYMargin);
        let symbols = [
            "mic",
            "textformat",
            "speaker.wave.2",
            "slider.horizontal.3",
            "paintpalette",
            "wrench.and.screwdriver",
        ];
        let rows = Pane::ALL.map(|pane| {
            let i = pane as usize;
            let y =
                PANE_HEIGHT - 154. - 44. * i as f64 - if pane == Pane::Setup { 18. } else { 0. };
            if pane == Pane::Setup {
                panel(
                    view,
                    frame(23., y + 51., SIDEBAR - 46., 1.),
                    0.,
                    &NSColor::separatorColor(),
                )
                .setAutoresizingMask(Resize::ViewMinYMargin);
            }
            let icon = image(view, mtm, symbols[i], frame(25., y + 10., 20., 20.));
            icon.setContentTintColor(Some(&NSColor::secondaryLabelColor()));
            icon.setAutoresizingMask(Resize::ViewMinYMargin);
            let label = text(
                view,
                pane.title(),
                frame(54., y + 10., 140., 20.),
                14.,
                Font::Body,
            );
            label.setAccessibilityElement(false);
            label.setAutoresizingMask(Resize::ViewMinYMargin);
            // One native button covers the complete row, including the icon.
            let btn = link(view, target, pane, "", frame(14., y, SIDEBAR - 28., 40.));
            btn.setBordered(false);
            btn.setAutoresizingMask(Resize::ViewMinYMargin);
            btn.setAccessibilityLabel(Some(&NSString::from_str(pane.title())));
            (btn, label)
        });
        let labels = rows.each_ref().map(|(_, label)| label.clone());
        let buttons = rows.map(|(button, _)| button);
        let status_icon = image(view, mtm, "checkmark.shield", frame(24., 33., 22., 22.));
        let status = text(
            view,
            "Checking setup…",
            frame(55., 43., 154., 18.),
            13.,
            Font::Medium,
        );
        row_detail(view, frame(55., 24., 150., 18.), "On this Mac");
        let nav = Self {
            buttons,
            labels,
            highlight,
            status,
            status_icon,
        };
        nav.select(Pane::Dictation);
        nav
    }

    pub(super) fn select(&self, pane: Pane) {
        for (index, button) in self.buttons.iter().enumerate() {
            let selected = index == pane as usize;
            button.setAccessibilitySelected(selected);
            self.labels[index].setFont(Some(&system_font(
                14.,
                if selected { Font::Heading } else { Font::Body },
            )));
            if selected {
                self.highlight.setFrame(button.frame());
            }
        }
    }

    pub(super) fn ready(&self, ok: bool) {
        let (text, symbol, color) = if ok {
            (
                "Ready to dictate",
                "checkmark.shield",
                NSColor::systemTealColor(),
            )
        } else {
            (
                "Setup needed",
                "exclamationmark.triangle",
                NSColor::systemOrangeColor(),
            )
        };
        self.status.setStringValue(&NSString::from_str(text));
        self.status_icon.setImage(
            NSImage::imageWithSystemSymbolName_accessibilityDescription(
                &NSString::from_str(symbol),
                None,
            )
            .as_deref(),
        );
        self.status_icon.setContentTintColor(Some(&color));
    }
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = [Retained<NSImage>;2]]
    struct SampleBackground;
    unsafe impl NSObjectProtocol for SampleBackground {}
    impl SampleBackground {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            let is_dark = unsafe {
                let names = NSArray::from_slice(&[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]);
                self.effectiveAppearance()
                    .bestMatchFromAppearancesWithNames(&names)
                    .as_deref() == Some(NSAppearanceNameDarkAqua)
            };
            NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(self.bounds(), 14., 14.).addClip();
            self.ivars()[usize::from(is_dark)].drawInRect(self.bounds());
        }
    }
);

const SAMPLE_HEIGHT: f64 = 196.;
struct Sample {
    image: Retained<NSImageView>,
    last: Cell<Option<(Appearance, bool)>>,
    fallback: Retained<NSTextField>,
}
impl Sample {
    fn new(view: &NSView) -> Self {
        let mtm = view.mtm();
        let bg = frame(GUTTER, 420., CONTENT, SAMPLE_HEIGHT);
        let images = [
            include_bytes!("../../assets/coast.jpg").as_slice(),
            include_bytes!("../../assets/dusk.jpg").as_slice(),
        ]
        .map(|data| {
            NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(data))
                .expect("bundled settings landscape")
        });
        let scene = SampleBackground::alloc(mtm).set_ivars(images);
        let scene: Retained<SampleBackground> = unsafe { msg_send![super(scene),initWithFrame:bg] };
        view.addSubview(&scene);
        let image = NSImageView::new(mtm);
        image.setAccessibilityLabel(Some(&NSString::from_str("Example dictation preview")));
        scene.addSubview(&image);
        let fallback = text(
            &scene,
            "Preview unavailable",
            frame(0., 80., CONTENT, 20.),
            14.,
            Font::Medium,
        );
        fallback.setAlignment(NSTextAlignment::Center);
        fallback.setHidden(true);
        Self {
            image,
            last: Cell::new(None),
            fallback,
        }
    }
    fn update(&self, appearance: Appearance, show: bool, image: Option<&NSImage>) {
        let Some(image) = image else {
            self.image.setImage(None);
            self.fallback.setHidden(false);
            self.last.set(None);
            return;
        };
        self.fallback.setHidden(true);
        let size = image.size();
        let y = appearance.edge.y(SAMPLE_HEIGHT, 14., size.height);
        self.image.setFrame(frame(
            (CONTENT - size.width) * 0.5,
            y,
            size.width,
            size.height,
        ));
        self.image.setImage(Some(image));
        self.last.set(Some((appearance, show)));
    }
}

const LEFT: f64 = GUTTER + 16.;
const RIGHT: f64 = WIDTH - LEFT;

fn rule(view: &NSView, y: f64) {
    panel(
        view,
        frame(LEFT, y, RIGHT - LEFT, 0.6),
        0.,
        &NSColor::separatorColor(),
    );
}

fn heading(view: &NSView, title: &str, y: f64) {
    text(
        view,
        title,
        frame(GUTTER, y, CONTENT, 21.),
        14.,
        Font::Heading,
    );
}

fn row(view: &NSView, name: &str, y: f64) {
    text(view, name, frame(LEFT, y - 10., 265., 20.), 14., Font::Body);
}

fn hint(view: &NSView, value: &str, y: f64) -> Retained<NSTextField> {
    let h = text(
        view,
        value,
        frame(LEFT, y - 11., CONTENT - 88., 20.),
        12.,
        Font::Body,
    );
    h.setTextColor(Some(&NSColor::secondaryLabelColor()));
    h
}

fn picker(
    view: &NSView,
    target: &PreferencesTarget,
    title: &str,
    action: Sel,
    y: f64,
    width: f64,
    values: &[&str],
) -> Retained<NSPopUpButton> {
    let pick = NSPopUpButton::new(view.mtm());
    pick.setFrame(frame(RIGHT - width, y - 15., width, 30.));
    pick.setAccessibilityLabel(Some(&NSString::from_str(title)));
    for name in values {
        pick.addItemWithTitle(&NSString::from_str(name));
    }
    unsafe {
        pick.setTarget(Some(target));
        pick.setAction(Some(action));
    }
    view.addSubview(&pick);
    pick
}

fn pair(
    view: &NSView,
    target: &PreferencesTarget,
    title: &str,
    action: Sel,
    y: f64,
    values: [&str; 2],
) -> Retained<NSSegmentedControl> {
    let labels = values.map(NSString::from_str);
    let control = unsafe {
        NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
            &NSArray::from_slice(&labels.each_ref().map(|t| &**t)),
            NSSegmentSwitchTracking::SelectOne,
            Some(target),
            Some(action),
            view.mtm(),
        )
    };
    control.setFrame(frame(RIGHT - 216., y - 15., 216., 30.));
    control.setSegmentStyle(NSSegmentStyle::Rounded);
    control.setSegmentDistribution(NSSegmentDistribution::FillEqually);
    control.setAccessibilityLabel(Some(&NSString::from_str(title)));
    view.addSubview(&control);
    control
}

fn toggle(
    view: &NSView,
    target: &PreferencesTarget,
    title: &str,
    action: Sel,
    y: f64,
) -> Retained<NSSwitch> {
    let sw = NSSwitch::initWithFrame(
        NSSwitch::alloc(view.mtm()),
        frame(RIGHT - 42., y - 14., 42., 28.),
    );
    sw.setAccessibilityLabel(Some(&NSString::from_str(title)));
    unsafe {
        sw.setTarget(Some(target));
        sw.setAction(Some(action));
    }
    view.addSubview(&sw);
    sw
}

fn shortcuts(view: &NSView) -> Retained<NSTextField> {
    heading(view, "Shortcuts", 191.);
    card(view, view.mtm(), frame(GUTTER, 29., CONTENT, 156.));
    for (name, cy, keys) in [
        ("Start or stop", 162., &["Right ⌥"][..]),
        ("Stop and press Return", 120., &["Right ⌥", "Right ⌘"][..]),
        ("Cancel dictation", 52., &["Esc"][..]),
    ] {
        row(view, name, cy);
        for (i, k) in keys.iter().enumerate() {
            let x = RIGHT - 72. - 78. * i as f64;
            let y = if keys.len() > 1 { cy - 10. } else { cy };
            panel(
                view,
                frame(x, y - 12., 72., 24.),
                6.,
                &NSColor::quaternaryLabelColor(),
            );
            let key = text(view, k, frame(x, y - 9., 72., 18.), 12., Font::Medium);
            key.setAlignment(NSTextAlignment::Center);
        }
    }
    rule(view, 139.);
    rule(view, 76.);
    hint(view, "", 99.)
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ThemeSwatch]
    struct ThemeArtwork;

    unsafe impl NSObjectProtocol for ThemeArtwork {}
    impl ThemeArtwork {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            self.ivars().draw(self.bounds().size);
        }
    }
);

struct ThemeChoice {
    button: Retained<NSButton>,
    outline: Retained<NSBox>,
    check: Retained<NSImageView>,
}

impl ThemeChoice {
    fn grid(view: &NSView, target: &PreferencesTarget) -> [Self; Shape::ALL.len()] {
        let mtm = view.mtm();
        heading(view, "Theme", 310.);
        let note = text(
            view,
            "Changes apply to your next dictation.",
            frame(GUTTER + 135., 310., CONTENT - 135., 20.),
            12.,
            Font::Body,
        );
        note.setTextColor(Some(&NSColor::secondaryLabelColor()));
        note.setAlignment(NSTextAlignment::Right);
        let mut samples = ThemeSwatch::all().into_iter();
        std::array::from_fn(|i| {
            let title = Shape::ALL[i].label();
            let w = (CONTENT - 3. * 12.) / 4.;
            let x = GUTTER + (i % 4) as f64 * (w + 12.);
            let y = 218. - (i / 4) as f64 * 88.;
            let outline = panel(view, frame(x, y + 21., w, 56.), 15., &NSColor::clearColor());
            outline.setBorderWidth(2.5);
            outline.setBorderColor(&NSColor::controlAccentColor());
            let swatch = ThemeArtwork::alloc(mtm).set_ivars(samples.next().unwrap());
            let bounds = frame(x + 5., y + 26., w - 10., 46.);
            // SAFETY: the view is allocated on the main thread with its artwork initialized.
            let swatch: Retained<ThemeArtwork> =
                unsafe { msg_send![super(swatch), initWithFrame: bounds] };
            swatch.setAccessibilityElement(false);
            view.addSubview(&swatch);
            let label = text(view, title, frame(x, y, w, 19.), 13., Font::Medium);
            label.setAlignment(NSTextAlignment::Center);
            label.setAccessibilityElement(false);
            let check = image(
                view,
                mtm,
                "checkmark.circle.fill",
                frame(x + w - 22., y + 2., 15., 15.),
            );
            check.setContentTintColor(Some(&NSColor::controlAccentColor()));
            let button = button(view, target, sel!(selectShape:), "", frame(x, y, w, 77.));
            button.setBordered(false);
            button.setTag(i as isize);
            button.setAccessibilityLabel(Some(&NSString::from_str(&format!("{title} theme"))));
            Self {
                button,
                outline,
                check,
            }
        })
    }

    fn select(&self, selected: bool) {
        self.outline.setHidden(!selected);
        self.check.setHidden(!selected);
        self.button.setAccessibilitySelected(selected);
    }
}

pub(super) struct SettingsViews {
    samples: [Sample; 2],
    customize: Retained<NSButton>,
    current_theme: Retained<NSTextField>,
    themes: [ThemeChoice; Shape::ALL.len()],
    edge: Retained<NSSegmentedControl>,
    return_hint: Retained<NSTextField>,
    engine_value: Retained<NSTextField>,
    microphone: Retained<NSPopUpButton>,
    input_status: Retained<NSTextField>,
    paste: Retained<NSSegmentedControl>,
    remove_trailing_period: Retained<NSSwitch>,
    show_live_draft: Retained<NSSegmentedControl>,
    clean_transcript: Retained<NSSwitch>,
    output: Retained<NSTextField>,
    output_heading: Retained<NSTextField>,
    delivery_note: Retained<NSTextField>,
    sound_pack: Retained<NSPopUpButton>,
    sound_pack_labels: RefCell<Vec<String>>,
    play: [Retained<NSButton>; 3],
    idle_unload: Retained<NSPopUpButton>,
    launch_on_startup: Retained<NSSwitch>,
    compact_finish_cue: Retained<NSSwitch>,
    status: [Retained<NSTextField>; PANE_COUNT - 1],
}

impl SettingsViews {
    pub(super) fn build(
        panes: &[(Retained<NSView>, Retained<NSScrollView>); PANE_COUNT],
        target: &PreferencesTarget,
    ) -> Self {
        let status = std::array::from_fn(|i| {
            let view = &panes[i].0;
            page_heading(view, Pane::ALL[i].title());
            if matches!(Pane::ALL[i], Pane::Dictation | Pane::TextAndPaste) {
                link(
                    view,
                    target,
                    Pane::Setup,
                    "Try dictation…",
                    frame(WIDTH - GUTTER - 132., PANE_HEIGHT - 58., 132., 30.),
                );
            }
            let msg = row_detail(view, frame(GUTTER, 4., CONTENT, 20.), "");
            msg.setTextColor(Some(&NSColor::systemOrangeColor()));
            msg.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
            msg
        });
        let view = &panes[Pane::Dictation as usize].0;
        let mtm = view.mtm();
        let dictation_sample = Sample::new(view);
        card(view, mtm, frame(GUTTER, 226., CONTENT, 178.));
        row(view, "While speaking", 381.);
        let show_live_draft = pair(
            view,
            target,
            "While speaking",
            sel!(toggleLiveDraft:),
            381.,
            ["Live draft", "Meter only"],
        );
        rule(view, 358.);
        row(view, "Recording preview", 336.);
        let current_theme = hint(view, "", 315.);
        let customize = link(
            view,
            target,
            Pane::Customization,
            "Customize…",
            frame(RIGHT - 124., 310., 124., 30.),
        );
        rule(view, 292.);
        row(view, "Microphone", 270.);
        let input_status = hint(view, "", 249.);
        input_status.setFrame(frame(LEFT, 238., 272., 20.));
        input_status.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
        let microphone = picker(
            view,
            target,
            "Microphone",
            sel!(selectMicrophone:),
            259.,
            268.,
            &[],
        );
        let return_hint = shortcuts(view);

        let view = &panes[Pane::Customization as usize].0;
        let samples = [dictation_sample, Sample::new(view)];
        card(view, mtm, frame(GUTTER, 350., CONTENT, 54.));
        row(view, "Preview position", 377.);
        let edge = pair(
            view,
            target,
            "Preview position",
            sel!(selectEdge:),
            377.,
            Edge::ALL.map(Edge::label),
        );
        let themes = ThemeChoice::grid(view, target);

        let view = &panes[Pane::TextAndPaste as usize].0;
        heading(view, "Delivery", 594.);
        card(view, mtm, frame(GUTTER, 522., CONTENT, 61.));
        row(view, "After dictation", 552.);
        let paste = pair(
            view,
            target,
            "After dictation",
            sel!(togglePaste:),
            552.,
            ["Paste", "Copy only"],
        );
        let delivery_note = row_detail(view, frame(GUTTER + 3., 464., CONTENT - 6., 48.), "");
        delivery_note.setFont(Some(&system_font(13., Font::Body)));
        heading(view, "Formatting", 422.);
        card(view, mtm, frame(GUTTER, 271., CONTENT, 140.));
        row(view, "Clean transcript", 388.);
        hint(view, "Reduce fillers and repetitions.", 366.);
        let clean_transcript = toggle(
            view,
            target,
            "Clean transcript",
            sel!(toggleCleanTranscript:),
            376.,
        );
        rule(view, 341.);
        row(view, "Remove trailing period", 317.);
        hint(view, "Keep question marks and exclamation marks.", 295.);
        let remove_trailing_period = toggle(
            view,
            target,
            "Remove trailing period",
            sel!(togglePeriod:),
            306.,
        );
        heading(view, "Example", 222.);
        card(view, mtm, frame(GUTTER, 48., CONTENT, 162.));
        hint(view, "Spoken", 188.);
        text(
            view,
            "Um, meet me at the, the ferry terminal.",
            frame(LEFT, 146., 540., 25.),
            16.,
            Font::Body,
        );
        rule(view, 129.);
        let output_heading = hint(view, "", 106.);
        let output = text(view, "", frame(LEFT, 65., 540., 25.), 16., Font::Body);

        let view = &panes[Pane::Sounds as usize].0;
        card(view, mtm, frame(GUTTER, 553., CONTENT, 62.));
        row(view, "Sound pack", 584.);
        let sound_pack = picker(
            view,
            target,
            "Sound pack",
            sel!(selectSoundPack:),
            584.,
            236.,
            &[],
        );
        heading(view, "Sound cues", 498.);
        card(view, mtm, frame(GUTTER, 261., CONTENT, 225.));
        let play = [
            ("Start", "Audio input begins", sel!(previewStart:), 449.),
            ("Stop", "Recording ends", sel!(previewStop:), 374.),
            (
                "Finish",
                "Text is copied or pasted",
                sel!(previewComplete:),
                299.,
            ),
        ]
        .map(|(name, h, action, y)| {
            row(view, name, y + 11.);
            hint(view, h, y - 11.);
            let b = button(
                view,
                target,
                action,
                "Play",
                frame(RIGHT - 96., y - 15., 96., 30.),
            );
            b.setAccessibilityLabel(Some(&NSString::from_str(&format!(
                "Play {} cue",
                name.to_lowercase()
            ))));
            b
        });
        rule(view, 411.);
        rule(view, 336.);
        heading(view, "Timing", 204.);
        card(view, mtm, frame(GUTTER, 118., CONTENT, 75.));
        row(view, "Compact finish", 167.);
        hint(
            view,
            "Skip the finish sound when delivery takes 120 ms or less.",
            145.,
        );
        let compact_finish_cue = toggle(
            view,
            target,
            "Compact finish",
            sel!(toggleCompactFinishCue:),
            155.,
        );

        let view = &panes[Pane::General as usize].0;
        heading(view, "Startup", 594.);
        card(view, mtm, frame(GUTTER, 522., CONTENT, 61.));
        row(view, "Open Nemo at login", 552.);
        let launch_on_startup = toggle(
            view,
            target,
            "Open Nemo at login",
            sel!(toggleStartup:),
            552.,
        );
        heading(view, "Speech model", 462.);
        card(view, mtm, frame(GUTTER, 316., CONTENT, 134.));
        image(view, mtm, "cpu", frame(LEFT, 396., 28., 28.))
            .setContentTintColor(Some(&NSColor::systemTealColor()));
        let engine_value = text(
            view,
            "",
            frame(LEFT + 44., 398., 488., 22.),
            15.,
            Font::Heading,
        );
        rule(view, 379.);
        row(view, "Free memory when idle", 347.);
        let idle_unload = picker(
            view,
            target,
            "Free memory when idle",
            sel!(selectIdleUnload:),
            347.,
            185.,
            &IDLE_UNLOAD_OPTIONS.map(|(_, title)| title),
        );
        row_detail(view,frame(GUTTER,261.,CONTENT,44.),"When the model loads again, the next dictation may take longer to finish. Speak when the red recording light appears.").setFont(Some(&system_font(13.,Font::Body)));
        heading(view, "Local processing", 210.);
        card(view, mtm, frame(GUTTER, 91., CONTENT, 107.));
        image(view, mtm, "checkmark.shield", frame(LEFT, 137., 26., 26.))
            .setContentTintColor(Some(&NSColor::systemTealColor()));
        text(
            view,
            "Speech is transcribed on your Mac. Drafts stay out of the editor and clipboard. Finished text goes to the clipboard, even when automatic paste is on.",
            frame(LEFT + 44., 105., 489., 73.),
            14.,
            Font::Body,
        );
        Self {
            samples,
            customize,
            current_theme,
            themes,
            edge,
            return_hint,
            engine_value,
            microphone,
            input_status,
            paste,
            remove_trailing_period,
            show_live_draft,
            clean_transcript,
            output,
            output_heading,
            delivery_note,
            sound_pack,
            sound_pack_labels: RefCell::new(Vec::new()),
            play,
            idle_unload,
            launch_on_startup,
            compact_finish_cue,
            status,
        }
    }

    pub(super) fn render(&self, snapshot: &SettingsSnapshot, target: &PreferencesTarget) {
        let appearance = snapshot.preview;
        let show = snapshot.show_live_draft;
        if self.samples[0].last.get() != Some((appearance, show)) {
            // One inert native render feeds both panes, even with the window hidden.
            let sample = OverlayController::example(appearance, show, self.edge.mtm()).ok();
            for scene in &self.samples {
                scene.update(appearance, show, sample.as_deref());
            }
            self.current_theme
                .setStringValue(&NSString::from_str(&format!(
                    "{} · {}",
                    appearance.shape.label(),
                    appearance.edge.label()
                )));
        }
        for (choice, shape) in self.themes.iter().zip(Shape::ALL) {
            choice.select(shape == appearance.shape);
        }
        self.edge.setSelectedSegment(
            Edge::ALL
                .iter()
                .position(|edge| *edge == appearance.edge)
                .unwrap_or(0) as isize,
        );
        self.return_hint
            .setStringValue(&NSString::from_str(if snapshot.paste_enabled {
                "Only after Nemo confirms insertion."
            } else {
                "Unavailable in copy-only mode."
            }));
        self.delivery_note.setStringValue(&NSString::from_str(if snapshot.paste_enabled{
            "Nemo copies the text and pastes it if the destination still matches. If focus changes, press ⌘V in the intended field."
        }else{"Paste with ⌘V when you’re ready. The Return shortcut won’t submit anything."}));
        self.output_heading
            .setStringValue(&NSString::from_str(if snapshot.paste_enabled {
                "Pasted"
            } else {
                "Copied"
            }));
        let example = if snapshot.clean_transcript {
            "Meet me at the ferry terminal."
        } else {
            "Um, meet me at the, the ferry terminal."
        };
        self.output
            .setStringValue(&NSString::from_str(crate::format::format_transcript(
                example,
                snapshot.remove_trailing_period,
            )));
        let audible = SoundPack::ALL.get(snapshot.sound_pack_index) != Some(&SoundPack::Off);
        for control in &self.play {
            control.setEnabled(audible);
        }
        self.compact_finish_cue.setEnabled(audible);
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
            Some(device) => device.name.clone(),
            None => "No input. Connect a microphone.".into(),
        };
        let input_ns = NSString::from_str(&input_msg);
        self.input_status.setStringValue(&input_ns);
        self.input_status.setToolTip(Some(&input_ns));

        self.paste
            .setSelectedSegment(isize::from(!snapshot.paste_enabled));
        self.remove_trailing_period
            .setState(isize::from(snapshot.remove_trailing_period));
        self.show_live_draft
            .setSelectedSegment(isize::from(!snapshot.show_live_draft));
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
        for msg in &self.status {
            msg.setStringValue(&status_ns);
            msg.setToolTip(Some(&status_ns));
        }
    }

    pub(super) fn verify_preview(&self, preview: Appearance, show: bool) -> Result<()> {
        anyhow::ensure!(
            Edge::ALL.get(self.edge.selectedSegment() as usize) == Some(&preview.edge)
                && self.show_live_draft.selectedSegment() == isize::from(!show)
                && self.current_theme.stringValue().to_string()
                    == format!("{} · {}", preview.shape.label(), preview.edge.label()),
            "Settings failed to show {preview:?} with draft enabled={show}"
        );
        for (choice, shape) in self.themes.iter().zip(Shape::ALL) {
            let selected = shape == preview.shape;
            let tile = choice.button.frame();
            anyhow::ensure!(
                tile.min().x >= GUTTER
                    && tile.max().x <= WIDTH - GUTTER
                    && tile.min().y >= 24.
                    && tile.max().y < 310.,
                "{shape:?} does not fit in the theme picker"
            );
            anyhow::ensure!(
                choice.check.isHidden() != selected
                    && choice.outline.isHidden() != selected
                    && choice.button.isAccessibilitySelected() == selected,
                "Wrong selection for {shape:?}"
            );
        }
        for scene in &self.samples {
            let bounds = scene.image.frame();
            anyhow::ensure!(
                scene.last.get() == Some((preview, show))
                    && !bounds.is_empty()
                    && bounds.min().x >= 0.
                    && bounds.min().y >= 0.
                    && bounds.max().x <= CONTENT
                    && bounds.max().y <= SAMPLE_HEIGHT,
                "{preview:?} example does not fit the Settings scene at {bounds:?}"
            );
        }
        Ok(())
    }

    pub(super) fn verify_unavailable(&self) -> Result<()> {
        anyhow::ensure!(
            self.play.iter().all(|b| !b.isEnabled()) && !self.compact_finish_cue.isEnabled(),
            "Muted pack still offers playback"
        );
        anyhow::ensure!(
            !self.launch_on_startup.isEnabled(),
            "Login switch enabled outside the app"
        );
        anyhow::ensure!(
            self.input_status
                .stringValue()
                .to_string()
                .starts_with("No input")
                && self.paste.selectedSegment() == 1
                && self
                    .return_hint
                    .stringValue()
                    .to_string()
                    .contains("copy-only"),
            "Disconnected or copy-only state missing"
        );
        Ok(())
    }

    pub(super) fn verify_controls(&self, actions: &RefCell<Vec<PreferencesAction>>) -> Result<()> {
        let check =
            |control: &objc2_app_kit::NSControl, expected: PreferencesAction| -> Result<()> {
                let target = control.target().context("Missing preferences target")?;
                // Only selectors registered with this window's private target.
                unsafe {
                    control.sendAction_to(control.action(), Some(&target));
                }
                anyhow::ensure!(
                    actions.borrow_mut().pop() == Some(expected),
                    "Wrong value emitted for {control:?}"
                );
                Ok(())
            };
        check(
            &self.customize,
            PreferencesAction::SelectPane(Pane::Customization),
        )?;
        for (choice, shape) in self.themes.iter().zip(Shape::ALL) {
            check(&choice.button, PreferencesAction::SelectShape(shape))?;
        }
        for (i, edge) in Edge::ALL.into_iter().enumerate() {
            self.edge.setSelectedSegment(i as isize);
            check(&self.edge, PreferencesAction::SelectEdge(edge))?;
        }
        self.show_live_draft.setSelectedSegment(1);
        check(
            &self.show_live_draft,
            PreferencesAction::ToggleShowLiveDraft(false),
        )?;
        self.paste.setSelectedSegment(1);
        check(&self.paste, PreferencesAction::TogglePaste(false))?;
        self.clean_transcript.setState(0);
        check(
            &self.clean_transcript,
            PreferencesAction::ToggleCleanTranscript(false),
        )?;
        self.remove_trailing_period.setState(0);
        check(
            &self.remove_trailing_period,
            PreferencesAction::ToggleRemoveTrailingPeriod(false),
        )?;
        self.compact_finish_cue.setState(1);
        check(
            &self.compact_finish_cue,
            PreferencesAction::ToggleCompactFinishCue(true),
        )?;
        self.microphone.selectItemAtIndex(0);
        check(&self.microphone, PreferencesAction::SelectMicrophone(None))?;
        self.launch_on_startup.setState(0);
        check(
            &self.launch_on_startup,
            PreferencesAction::ToggleLaunchOnStartup(false),
        )?;
        self.idle_unload.selectItemAtIndex(3);
        check(
            &self.idle_unload,
            PreferencesAction::SelectIdleUnloadSecs(900),
        )?;
        self.sound_pack.selectItemAtIndex(2);
        check(&self.sound_pack, PreferencesAction::SelectSoundPack(2))?;
        for (i, button) in self.play.iter().enumerate() {
            check(button, PreferencesAction::PreviewSound(i as u8))?;
        }
        Ok(())
    }
}
