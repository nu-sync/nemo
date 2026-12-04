use objc2::{MainThreadMarker, MainThreadOnly, rc::Retained};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions as Resize, NSBox, NSBoxType, NSColor, NSFont,
    NSFontWeightMedium, NSFontWeightRegular, NSFontWeightSemibold, NSImage, NSImageView,
    NSTextField, NSView,
};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

pub(crate) const WIDTH: f64 = 520.0;
pub(crate) const GUTTER: f64 = 28.0;
pub(crate) const CONTENT: f64 = WIDTH - 2.0 * GUTTER;

#[derive(Clone, Copy)]
pub(crate) enum Font {
    Body,
    Medium,
    Heading,
}

pub(crate) fn frame(x: f64, y: f64, width: f64, height: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(width, height))
}

pub(crate) fn background(view: &NSView, mtm: MainThreadMarker) {
    let background = NSBox::new(mtm);
    background.setBoxType(NSBoxType::Custom);
    background.setFrame(view.bounds());
    background.setAutoresizingMask(Resize::ViewWidthSizable | Resize::ViewHeightSizable);
    background.setBorderWidth(0.0);
    background.setFillColor(&NSColor::windowBackgroundColor());
    view.addSubview(&background);
}

pub(crate) fn card(view: &NSView, mtm: MainThreadMarker, bounds: NSRect) {
    let card = NSBox::new(mtm);
    card.setBoxType(NSBoxType::Custom);
    card.setFrame(bounds);
    card.setCornerRadius(14.0);
    card.setBorderWidth(1.0);
    card.setBorderColor(&NSColor::separatorColor());
    card.setFillColor(&NSColor::quaternaryLabelColor().colorWithAlphaComponent(0.055));
    view.addSubview(&card);
}

pub(crate) fn label(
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

pub(crate) fn image(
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

pub(crate) const ROW_TEXT_X: f64 = GUTTER + 46.0;
pub(crate) const PANEL_TEXT_X: f64 = GUTTER + 52.0;

#[derive(Clone, Copy)]
pub(crate) enum Topic {
    Engine,
    Microphone,
    Shortcut,
    Sounds,
    General,
    Theme,
    Test,
}

impl Topic {
    fn icon(self) -> (&'static str, Retained<NSColor>) {
        match self {
            Self::Engine => ("cpu", NSColor::systemTealColor()),
            Self::Microphone => ("mic.fill", NSColor::systemBlueColor()),
            Self::Shortcut => ("keyboard", NSColor::systemPurpleColor()),
            Self::Sounds => ("speaker.wave.2.fill", NSColor::systemIndigoColor()),
            Self::Theme => ("paintpalette", NSColor::systemIndigoColor()),
            Self::General => ("gearshape", NSColor::secondaryLabelColor()),
            Self::Test => ("text.bubble", NSColor::systemIndigoColor()),
        }
    }
}

pub(crate) fn page_heading(view: &NSView, title: &str) {
    let mtm = view.mtm();
    let top = view.bounds().size.height;
    image(view, mtm, "waveform", frame(GUTTER, top - 64.0, 38.0, 38.0))
        .setContentTintColor(Some(&NSColor::controlAccentColor()));
    label(
        view,
        mtm,
        title,
        frame(PANEL_TEXT_X, top - 48.0, CONTENT - 52.0, 31.0),
        24.0,
        Font::Heading,
    );
}

pub(crate) fn row_heading(view: &NSView, y: f64, title: &str, topic: Topic, width: f64) {
    let mtm = view.mtm();
    let (icon, color) = topic.icon();
    image(view, mtm, icon, frame(GUTTER + 8.0, y + 7.0, 23.0, 23.0))
        .setContentTintColor(Some(&color));
    label(
        view,
        mtm,
        title,
        frame(ROW_TEXT_X, y + 16.0, width, 20.0),
        13.0,
        Font::Heading,
    );
}

pub(crate) fn panel_heading(view: &NSView, y: f64, title: &str, topic: Topic) {
    let mtm = view.mtm();
    let (icon, color) = topic.icon();
    image(view, mtm, icon, frame(GUTTER + 18.0, y, 22.0, 22.0)).setContentTintColor(Some(&color));
    label(
        view,
        mtm,
        title,
        frame(PANEL_TEXT_X, y, 310.0, 22.0),
        15.0,
        Font::Heading,
    );
}

pub(crate) fn row_detail(view: &NSView, bounds: NSRect, text: &str) -> Retained<NSTextField> {
    let detail = label(view, view.mtm(), text, bounds, 11.0, Font::Body);
    detail.setTextColor(Some(&NSColor::secondaryLabelColor()));
    detail
}
