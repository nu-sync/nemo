//! The tab and family are local UI state. Only a tile click changes saved
//! settings. Reuse one set of buttons, with the current look applied to every
//! thumbnail.
use super::*;
use objc2::Message;
use std::rc::Rc;

/// The most choices that fit on one page. Larger sets are split into families.
const TILES: usize = 30;
/// Height of the family row. Shapes fit on one page and reclaim it.
const FAMILY_ROW: f64 = 34.;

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

    /// What VoiceOver calls one choice.
    fn role(self) -> &'static str {
        match self {
            Self::Presets => "preset",
            _ => self.label(),
        }
    }

    fn families(self) -> Vec<&'static str> {
        match self {
            Self::Presets | Self::Color => Palette::FAMILIES.iter().map(|f| f.label).collect(),
            Self::Shape => vec![],
            Self::Waveform => Waveform::FAMILIES.iter().map(|f| f.label).collect(),
        }
    }

    /// Where to find the current choice.
    fn family(self, look: Appearance) -> usize {
        match self {
            Self::Presets | Self::Color => look.color.family(),
            Self::Shape => 0,
            Self::Waveform => look.waveform.family(),
        }
    }

    fn choice(self, family: usize, i: usize) -> Option<Edit> {
        let color = || Palette::FAMILIES.get(family)?.members.get(i).copied();
        let wave = || Waveform::FAMILIES.get(family)?.members.get(i).copied();
        match self {
            Self::Presets => color().map(Edit::Preset),
            Self::Color => color().map(Edit::Color),
            Self::Shape => Shape::ALL.get(i).copied().map(Edit::Shape),
            Self::Waveform => wave().map(Edit::Waveform),
        }
    }

    /// The top of the tiles. The description sits just above.
    fn top(self) -> f64 {
        if self.families().is_empty() {
            331. + FAMILY_ROW
        } else {
            331.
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
        let y = section.top() - (i / columns) as f64 * pitch - h;
        self.group.setFrame(frame(x, y, w, h));
        self.button.setFrame(self.group.bounds());
        self.label.setFrame(frame(0., caption, w, 17.));
        self.check.setFrame(frame(w - 13., caption + 2., 13., 13.));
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
        let role = section.role();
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
        // The name stays centered until it needs to make room for the checkmark.
        let mut name = self.label.frame();
        let end = (name.size.width + text_width(&self.label)) * 0.5;
        name.origin.x = if selected {
            (self.check.frame().min().x - end).min(0.)
        } else {
            0.
        };
        self.label.setFrame(name);
        self.button.setAccessibilitySelected(selected);
        let ink = if selected {
            NSColor::controlAccentColor()
        } else {
            NSColor::labelColor()
        };
        self.label.setTextColor(Some(&ink));
    }
}

fn segments(
    view: &NSView,
    target: &PreferencesTarget,
    action: Sel,
    labels: &[&str],
    bounds: NSRect,
) -> Retained<NSSegmentedControl> {
    let labels: Vec<_> = labels.iter().map(|s| NSString::from_str(s)).collect();
    let control = unsafe {
        NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
            &NSArray::from_retained_slice(&labels),
            NSSegmentSwitchTracking::SelectOne,
            Some(target),
            Some(action),
            view.mtm(),
        )
    };
    control.setSegmentStyle(NSSegmentStyle::Rounded);
    control.setSegmentDistribution(NSSegmentDistribution::FillEqually);
    control.setSelectedSegment(0);
    control.setFrame(bounds);
    view.addSubview(&control);
    control
}

fn text_width(field: &NSTextField) -> f64 {
    field.cell().map_or(0., |cell| cell.cellSize().width)
}

pub(crate) struct Picker {
    tabs: Retained<NSSegmentedControl>,
    families: Retained<NSSegmentedControl>,
    summary: Retained<NSTextField>,
    description: Retained<NSTextField>,
    sensitivity: Retained<NSPopUpButton>,
    section: Cell<Section>,
    family: Cell<usize>,
    last: Cell<Option<Appearance>>,
    tiles: [Tile; TILES],
    animated: Rc<RefCell<Option<Retained<ThemeArtwork>>>>,
    meter: Retained<ExampleMeter>,
}

impl Picker {
    pub(super) fn new(view: &NSView, target: &PreferencesTarget, meter: &ExampleMeter) -> Self {
        let tabs = segments(
            view,
            target,
            sel!(showChoices:),
            &Section::ALL.map(Section::label),
            frame(GUTTER, 404., CONTENT, 30.),
        );
        tabs.setAccessibilityLabel(Some(&NSString::from_str("Customize recording preview")));
        let families = segments(
            view,
            target,
            sel!(showFamily:),
            &Section::Presets.families(),
            frame(GUTTER, 370., CONTENT, 24.),
        );
        let summary = text(view, "", frame(GUTTER, 444., 324., 21.), 14., Font::Heading);
        let name = text(
            view,
            "Sensitivity",
            frame(WIDTH - GUTTER - 258., 445., 70., 18.),
            12.,
            Font::Body,
        );
        name.setTextColor(Some(&NSColor::secondaryLabelColor()));
        name.setAlignment(NSTextAlignment::Right);
        let sensitivity = super::picker(
            view,
            target,
            "Waveform sensitivity",
            sel!(selectSensitivity:),
            455.,
            184.,
            &Sensitivity::ALL.map(Sensitivity::label),
        );
        sensitivity.setFrame(frame(WIDTH - GUTTER - 184., 440., 184., 30.));
        let help = NSString::from_str(
            "How much sound it takes to move the waveform. Low ignores most of the room. High shows softer speech and more background sound. Your recording and transcript stay the same.",
        );
        sensitivity.setToolTip(Some(&help));
        name.setToolTip(Some(&help));
        let description = text(view, "", NSRect::default(), 13., Font::Body);
        description.setTextColor(Some(&NSColor::secondaryLabelColor()));
        Self {
            tabs,
            families,
            summary,
            description,
            sensitivity,
            section: Cell::new(Section::Presets),
            family: Cell::new(0),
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

    /// Open a tab at the current choice. Clicking it again returns there.
    pub(crate) fn show(&self, index: usize) {
        let Some(&section) = Section::ALL.get(index) else {
            return;
        };
        self.section.set(section);
        self.tabs.setSelectedSegment(index as isize);
        if let Some(look) = self.last.get() {
            self.open(section.family(look), look);
        }
    }

    /// Browse related choices without changing the recording.
    pub(crate) fn browse(&self, family: usize) {
        if family < self.section.get().families().len()
            && let Some(look) = self.last.get()
        {
            self.open(family, look);
        }
    }

    pub(crate) fn family_names(&self) -> Vec<&'static str> {
        self.section.get().families()
    }

    pub(crate) fn choice(&self, i: usize) -> Option<Edit> {
        self.section.get().choice(self.family.get(), i)
    }

    pub(crate) fn update(&self, look: Appearance) {
        let previous = self.last.replace(Some(look));
        if previous == Some(look) {
            return;
        }
        // Follow a new choice, but stay put when only the position changes.
        let section = self.section.get();
        let family = section.family(look);
        if previous.is_none_or(|old| section.family(old) != family) {
            self.open(family, look);
        } else {
            self.render(look);
        }
    }

    fn open(&self, family: usize, look: Appearance) {
        let section = self.section.get();
        self.family.set(family);
        let labels = section.families();
        self.families.setHidden(labels.is_empty());
        if !labels.is_empty() {
            self.families.setSegmentCount(labels.len() as isize);
            for (i, label) in labels.into_iter().enumerate() {
                self.families
                    .setLabel_forSegment(&NSString::from_str(label), i as isize);
            }
            self.families.setSelectedSegment(family as isize);
            self.families
                .setAccessibilityLabel(Some(&NSString::from_str(&format!(
                    "{} family",
                    section.role()
                ))));
        }
        self.description
            .setFrame(frame(GUTTER, section.top() + 12., CONTENT, 19.));
        for (i, tile) in self.tiles.iter().enumerate() {
            let choice = self.choice(i);
            tile.group.setHidden(choice.is_none());
            if let Some(edit) = choice {
                tile.configure(section, i, edit.apply(look));
            }
        }
        self.render(look);
    }

    fn render(&self, look: Appearance) {
        let section = self.section.get();
        let home = section.family(look);
        let custom = look.is_custom();
        if let Some(i) = Sensitivity::ALL.iter().position(|&s| s == look.sensitivity) {
            self.sensitivity.selectItemAtIndex(i as isize);
        }
        let prefix = if custom { "Custom · " } else { "" };
        self.summary.setStringValue(&NSString::from_str(&format!(
            "{prefix}{} · {} · {}",
            look.color.label(),
            look.shape.label(),
            look.waveform.label()
        )));
        let (title, description) = section.details(look);
        let description = if section == Section::Presets && custom {
            "Choose a preset to replace the color, shape and waveform together.".into()
        } else if self.family.get() == home {
            description.to_owned()
        } else {
            // No checkmark is in view. Say where to find it.
            format!("Now using {title}, under {}.", section.families()[home])
        };
        self.description
            .setStringValue(&NSString::from_str(&description));
        if let Some(old) = self.animated.borrow_mut().take() {
            old.ivars().live.take();
            old.setNeedsDisplay(true);
        }
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(edit) = self.choice(i) else {
                continue;
            };
            let candidate = edit.apply(look);
            tile.update(candidate, candidate == look, section == Section::Shape);
            if section == Section::Waveform && candidate == look {
                tile.artwork.ivars().live.replace(Some(self.meter.clone()));
                self.animated.replace(Some(tile.artwork.clone()));
                tile.artwork.setNeedsDisplay(true);
            }
        }
    }

    pub(crate) fn verify(&self, look: Appearance) -> Result<()> {
        let section = self.section.get();
        let labels = section.families();
        anyhow::ensure!(
            self.families.isHidden() == labels.is_empty()
                && (labels.is_empty()
                    || self.families.selectedSegment() == self.family.get() as isize),
            "Wrong family marked for {section:?}"
        );
        for field in [&self.summary, &self.description] {
            anyhow::ensure!(
                text_width(field) <= field.frame().size.width,
                "No room for {:?}: {} of {} pt",
                field.stringValue(),
                text_width(field),
                field.frame().size.width
            );
        }
        let mut selections = 0;
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(edit) = self.choice(i) else {
                anyhow::ensure!(tile.group.isHidden(), "Stale choice visible");
                continue;
            };
            let selected = edit.apply(look) == look;
            anyhow::ensure!(
                tile.artwork.ivars().live.borrow().is_some()
                    == (selected && section == Section::Waveform),
                "Incorrect active waveform tile for {edit:?}"
            );
            let rect = tile.group.frame();
            anyhow::ensure!(
                !tile.group.isHidden()
                    && rect.min().x >= GUTTER
                    && rect.max().x <= WIDTH - GUTTER + 0.1
                    && rect.min().y >= 24.
                    && rect.max().y <= self.description.frame().min().y,
                "{edit:?} does not fit in the picker at {rect:?}"
            );
            anyhow::ensure!(
                text_width(&tile.label) + tile.check.frame().size.width <= rect.size.width,
                "The name of {edit:?} leaves no room for its checkmark"
            );
            anyhow::ensure!(
                tile.check.isHidden() != selected
                    && tile.outline.isHidden() != selected
                    && tile.button.isAccessibilitySelected() == selected,
                "Wrong selection for {edit:?}"
            );
            selections += usize::from(selected);
        }
        anyhow::ensure!(
            Sensitivity::ALL.get(self.sensitivity.indexOfSelectedItem() as usize)
                == Some(&look.sensitivity),
            "Wrong sensitivity marked"
        );
        let custom = section == Section::Presets && look.is_custom();
        let here = self.family.get() == section.family(look);
        anyhow::ensure!(
            selections == usize::from(here && !custom),
            "Ambiguous selection"
        );
        Ok(())
    }

    pub(super) fn verify_actions(
        &self,
        check: impl Fn(&objc2_app_kit::NSControl, PreferencesAction) -> Result<()>,
    ) -> Result<()> {
        let click = |control: &NSSegmentedControl, i: usize| {
            control.setSelectedSegment(i as isize);
            // SAFETY: Both controls send to this window's private target.
            unsafe { control.sendAction_to(control.action(), control.target().as_deref()) };
        };
        let look = self.last.get().context("Missing example")?;
        for (i, sensitivity) in Sensitivity::ALL.into_iter().enumerate() {
            self.sensitivity.selectItemAtIndex(i as isize);
            check(
                &self.sensitivity,
                PreferencesAction::EditPreview(Edit::Sensitivity(sensitivity)),
            )?;
        }
        self.render(look);
        for (index, section) in Section::ALL.into_iter().enumerate() {
            click(&self.tabs, index);
            anyhow::ensure!(self.section.get() == section, "Category failed to switch");
            anyhow::ensure!(
                self.family.get() == section.family(look),
                "{section:?} opened away from the current choice"
            );
            for family in 0..section.families().len().max(1) {
                if !self.families.isHidden() {
                    click(&self.families, family);
                }
                anyhow::ensure!(self.family.get() == family, "Family failed to switch");
                self.verify(look)?;
                for (i, tile) in self.tiles.iter().enumerate() {
                    if let Some(edit) = self.choice(i) {
                        check(&tile.button, PreferencesAction::EditPreview(edit))?;
                    }
                }
            }
            click(&self.tabs, index);
            anyhow::ensure!(
                self.family.get() == section.family(look),
                "Clicking {section:?} again did not return to the current choice"
            );
        }
        self.show(0);
        Ok(())
    }
}
