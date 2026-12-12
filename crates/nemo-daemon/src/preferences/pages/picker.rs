//! The section is local UI state. Only a tile click changes saved settings.
//! Reuse one set of buttons, with the current look applied to every thumbnail.
use super::*;
use objc2::Message;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    Presets,
    Color,
    Shape,
    Waveform,
}

impl Section {
    const ALL: [Self; 4] = [Self::Presets, Self::Color, Self::Shape, Self::Waveform];

    fn label(self) -> &'static str {
        match self {
            Self::Presets => "Presets",
            Self::Color => "Color",
            Self::Shape => "Shape",
            Self::Waveform => "Waveform",
        }
    }

    fn choice(self, i: usize) -> Option<Edit> {
        match self {
            Self::Presets => Palette::ALL.get(i).copied().map(Edit::Preset),
            Self::Color => Palette::ALL.get(i).copied().map(Edit::Color),
            Self::Shape => Shape::ALL.get(i).copied().map(Edit::Shape),
            Self::Waveform => Waveform::ALL.get(i).copied().map(Edit::Waveform),
        }
    }

    fn details(self, look: Appearance) -> (&'static str, &'static str) {
        match self {
            Self::Presets | Self::Color => (look.color.label(), look.color.description()),
            Self::Shape => (look.shape.label(), look.shape.description()),
            Self::Waveform => (look.waveform.label(), look.waveform.description()),
        }
    }
}

struct Artwork {
    still: RefCell<ThemeSwatch>,
    live: RefCell<Option<Retained<ExampleMeter>>>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Artwork]
    struct ThemeArtwork;

    unsafe impl NSObjectProtocol for ThemeArtwork {}
    impl ThemeArtwork {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            let size = self.bounds().size;
            let art = self.ivars();
            if let Some(meter) = art.live.borrow().as_ref() {
                meter.ivars().borrow().draw(size);
            } else {
                art.still.borrow().draw(size);
            }
        }
    }
);

struct Tile {
    group: Retained<NSView>,
    button: Retained<NSButton>,
    outline: Retained<NSBox>,
    check: Retained<NSImageView>,
    artwork: Retained<ThemeArtwork>,
    label: Retained<NSTextField>,
    type_sample: Retained<NSTextField>,
    width: Retained<NSTextField>,
}

impl Tile {
    fn new(view: &NSView, target: &PreferencesTarget, i: usize) -> Self {
        let mtm = view.mtm();
        let group = NSView::new(mtm);
        view.addSubview(&group);
        let outline = panel(&group, NSRect::default(), 13., &NSColor::clearColor());
        outline.setBorderWidth(2.);
        outline.setBorderColor(&NSColor::controlAccentColor());
        let art = ThemeArtwork::alloc(mtm).set_ivars(Artwork {
            still: RefCell::new(ThemeSwatch::new()),
            live: RefCell::new(None),
        });
        // SAFETY: Init runs on the main thread, with the drawing state installed.
        let artwork: Retained<ThemeArtwork> =
            unsafe { msg_send![super(art), initWithFrame: NSRect::default()] };
        artwork.setWantsLayer(true);
        artwork.setAccessibilityElement(false);
        group.addSubview(&artwork);
        let label = text(&group, "", NSRect::default(), 12., Font::Medium);
        label.setAlignment(NSTextAlignment::Center);
        label.setAccessibilityElement(false);
        let type_sample = text(&artwork, "Aa", NSRect::default(), 22., Font::Body);
        let width = text(&group, "", NSRect::default(), 11., Font::Body);
        width.setTextColor(Some(&NSColor::secondaryLabelColor()));
        for field in [&type_sample, &width] {
            field.setAlignment(NSTextAlignment::Center);
            field.setAccessibilityElement(false);
        }
        let check = image(&group, mtm, "checkmark.circle.fill", NSRect::default());
        check.setContentTintColor(Some(&NSColor::controlAccentColor()));
        let button = button(&group, target, sel!(choosePreview:), "", NSRect::default());
        button.setBordered(false);
        button.setTag(i as isize);
        Self {
            group,
            button,
            outline,
            check,
            artwork,
            label,
            type_sample,
            width,
        }
    }

    fn configure(&self, section: Section, i: usize, look: Appearance) {
        let (columns, pitch, art_height) = match section {
            Section::Presets | Section::Color | Section::Waveform => (6, 62., 34.),
            Section::Shape => (5, 143., 78.),
        };
        let step = (CONTENT + 6.) / columns as f64;
        let x = GUTTER + (i % columns) as f64 * step;
        let w = step - 6.;
        let caption = if section == Section::Shape { 17. } else { 0. };
        let h = art_height + 24. + caption;
        let y = 331. - (i / columns) as f64 * pitch - h;
        self.group.setFrame(frame(x, y, w, h));
        self.button.setFrame(self.group.bounds());
        self.label.setFrame(frame(0., caption, w, 17.));
        self.check.setFrame(frame(w - 15., caption + 2., 13., 13.));
        let art_width = if section == Section::Shape {
            (w - 8.) * look.shape.geometry().width / Shape::Panorama.geometry().width
        } else {
            w - 8.
        };
        self.outline.setFrame(frame(
            (w - art_width) * 0.5 - 4.,
            caption + 16.,
            art_width + 8.,
            art_height + 8.,
        ));
        self.artwork.setFrame(frame(
            (w - art_width) * 0.5,
            caption + 20.,
            art_width,
            art_height,
        ));
        self.type_sample.setHidden(section != Section::Shape);
        self.width.setHidden(section != Section::Shape);
        if section == Section::Shape {
            self.width.setFrame(frame(0., 0., w, 16.));
            self.width.setStringValue(&NSString::from_str(&format!(
                "{} pt",
                look.shape.geometry().width
            )));
        }
        let (title, description) = section.details(look);
        let role = if section == Section::Presets {
            "preset"
        } else {
            section.label()
        };
        self.label.setStringValue(&NSString::from_str(title));
        self.button
            .setAccessibilityLabel(Some(&NSString::from_str(&format!("{title} {role}"))));
        let help = if section == Section::Presets {
            format!(
                "{description} {} with {}.",
                look.shape.label(),
                look.waveform.label()
            )
        } else if section == Section::Shape {
            format!("{description} {} points wide.", look.shape.geometry().width)
        } else {
            description.to_owned()
        };
        let help = NSString::from_str(&help);
        self.button.setToolTip(Some(&help));
        self.button.setAccessibilityHelp(Some(&help));
    }

    fn update(&self, look: Appearance, selected: bool, typography: bool) {
        if self
            .artwork
            .ivars()
            .still
            .borrow_mut()
            .update(look, typography)
        {
            if typography {
                let bounds = self.artwork.bounds();
                let y = look.edge.y(bounds.size.height, 38., 34.);
                self.type_sample
                    .setFrame(frame(0., y, bounds.size.width, 34.));
                self.artwork
                    .ivars()
                    .still
                    .borrow()
                    .style_type_sample(&self.type_sample);
            }
            self.artwork.setNeedsDisplay(true);
        }
        self.outline.setHidden(!selected);
        self.check.setHidden(!selected);
        self.button.setAccessibilitySelected(selected);
        let ink = if selected {
            NSColor::controlAccentColor()
        } else {
            NSColor::labelColor()
        };
        self.label.setTextColor(Some(&ink));
    }
}

pub(crate) struct Picker {
    tabs: Retained<NSSegmentedControl>,
    summary: Retained<NSTextField>,
    description: Retained<NSTextField>,
    section: Cell<Section>,
    last: Cell<Option<Appearance>>,
    tiles: [Tile; Palette::ALL.len()],
    animated: Rc<RefCell<Option<Retained<ThemeArtwork>>>>,
    meter: Retained<ExampleMeter>,
}

impl Picker {
    pub(super) fn new(view: &NSView, target: &PreferencesTarget, meter: &ExampleMeter) -> Self {
        let labels = Section::ALL.map(|s| NSString::from_str(s.label()));
        let tabs = unsafe {
            NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
                &NSArray::from_slice(&labels.each_ref().map(|t| &**t)),
                NSSegmentSwitchTracking::SelectOne,
                Some(target),
                Some(sel!(showChoices:)),
                view.mtm(),
            )
        };
        tabs.setSegmentStyle(NSSegmentStyle::Rounded);
        tabs.setSegmentDistribution(NSSegmentDistribution::FillEqually);
        tabs.setSelectedSegment(0);
        tabs.setFrame(frame(GUTTER, 370., CONTENT, 30.));
        tabs.setAccessibilityLabel(Some(&NSString::from_str("Customize recording preview")));
        view.addSubview(&tabs);
        let summary = text(view, "", frame(GUTTER, 410., 388., 21.), 14., Font::Heading);
        let note = text(
            view,
            "Changes apply immediately.",
            frame(GUTTER + 384., 410., 200., 20.),
            12.,
            Font::Body,
        );
        note.setTextColor(Some(&NSColor::secondaryLabelColor()));
        note.setAlignment(NSTextAlignment::Right);
        let description = text(view, "", frame(GUTTER, 343., CONTENT, 19.), 13., Font::Body);
        description.setTextColor(Some(&NSColor::secondaryLabelColor()));
        Self {
            tabs,
            summary,
            description,
            section: Cell::new(Section::Presets),
            last: Cell::new(None),
            animated: Rc::default(),
            meter: meter.retain(),
            tiles: std::array::from_fn(|i| Tile::new(view, target, i)),
        }
    }

    // Only the selected waveform moves with the large example. Keep the
    // remaining tiles still so the grid stays easy to scan.
    pub(super) fn display_link(&self) -> DisplayLink {
        let meter = self.meter.clone();
        let animated = self.animated.clone();
        let last = Cell::new(None);
        DisplayLink::new(&self.meter, 120, move |target| {
            if let Some(previous) = last.replace(Some(target)) {
                meter.advance(target - previous);
                if let Some(tile) = animated.borrow().as_ref() {
                    tile.setNeedsDisplay(true);
                }
            }
        })
    }

    pub(crate) fn show(&self, index: usize) {
        let Some(&section) = Section::ALL.get(index) else {
            return;
        };
        if self.section.replace(section) != section {
            self.tabs.setSelectedSegment(index as isize);
            if let Some(look) = self.last.take() {
                self.update(look);
            }
        }
    }

    pub(crate) fn choice(&self, i: usize) -> Option<Edit> {
        self.section.get().choice(i)
    }

    pub(crate) fn update(&self, look: Appearance) {
        let previous = self.last.replace(Some(look));
        if previous == Some(look) {
            return;
        }
        let section = self.section.get();
        let custom = look != look.color.preset(look.edge);
        let prefix = if custom { "Custom  ·  " } else { "" };
        self.summary.setStringValue(&NSString::from_str(&format!(
            "{prefix}{}  ·  {}  ·  {}",
            look.color.label(),
            look.shape.label(),
            look.waveform.label()
        )));
        let description = if section == Section::Presets && custom {
            "Choose a preset to replace the color, shape and waveform together."
        } else {
            section.details(look).1
        };
        self.description
            .setStringValue(&NSString::from_str(description));
        if let Some(old) = self.animated.borrow_mut().take() {
            old.ivars().live.take();
            old.setNeedsDisplay(true);
        }
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(edit) = self.choice(i) else {
                tile.group.setHidden(true);
                continue;
            };
            let candidate = edit.apply(look);
            if previous.is_none() {
                tile.group.setHidden(false);
                tile.configure(section, i, candidate);
            }
            tile.update(candidate, candidate == look, section == Section::Shape);
            if section == Section::Waveform && candidate == look {
                tile.artwork.ivars().live.replace(Some(self.meter.clone()));
                self.animated.replace(Some(tile.artwork.clone()));
                tile.artwork.setNeedsDisplay(true);
            }
        }
    }

    pub(crate) fn verify(&self, look: Appearance) -> Result<()> {
        let mut selections = 0;
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(edit) = self.choice(i) else {
                anyhow::ensure!(tile.group.isHidden(), "Stale choice visible");
                continue;
            };
            let selected = edit.apply(look) == look;
            anyhow::ensure!(
                tile.artwork.ivars().live.borrow().is_some()
                    == (selected && self.section.get() == Section::Waveform),
                "Incorrect active waveform tile for {edit:?}"
            );
            let rect = tile.group.frame();
            anyhow::ensure!(
                !tile.group.isHidden()
                    && rect.min().x >= GUTTER
                    && rect.max().x <= WIDTH - GUTTER + 0.1
                    && rect.min().y >= 24.
                    && rect.max().y <= 331.,
                "{edit:?} does not fit in the picker at {rect:?}"
            );
            anyhow::ensure!(
                tile.check.isHidden() != selected
                    && tile.outline.isHidden() != selected
                    && tile.button.isAccessibilitySelected() == selected,
                "Wrong selection for {edit:?}"
            );
            selections += usize::from(selected);
        }
        let custom = self.section.get() == Section::Presets && look != look.color.preset(look.edge);
        anyhow::ensure!(selections == usize::from(!custom), "Ambiguous selection");
        Ok(())
    }

    pub(super) fn verify_actions(
        &self,
        check: impl Fn(&objc2_app_kit::NSControl, PreferencesAction) -> Result<()>,
    ) -> Result<()> {
        for (index, section) in Section::ALL.into_iter().enumerate() {
            self.tabs.setSelectedSegment(index as isize);
            unsafe {
                self.tabs
                    .sendAction_to(self.tabs.action(), self.tabs.target().as_deref());
            }
            anyhow::ensure!(self.section.get() == section, "Category failed to switch");
            self.verify(self.last.get().context("Missing example")?)?;
            for (i, tile) in self.tiles.iter().enumerate() {
                if let Some(edit) = section.choice(i) {
                    check(&tile.button, PreferencesAction::EditPreview(edit))?;
                }
            }
        }
        self.show(0);
        Ok(())
    }
}
