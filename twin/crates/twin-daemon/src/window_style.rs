//! Shared AppKit layout geometry, typography, SF Symbol topics, and surface helpers
//! for Nemo's native Settings and Setup & Repair panes (`.agents/skills/nemo-design-system`).

use objc2::{ClassType, MainThreadMarker, MainThreadOnly, msg_send, rc::Retained};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions as Resize, NSBox, NSBoxType, NSColor, NSFont,
    NSImage, NSImageView, NSTextField, NSView,
};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

pub const WIDTH: f64 = 520.0;
pub const GUTTER: f64 = 28.0;
pub const CONTENT: f64 = WIDTH - 2.0 * GUTTER;
pub const ROW_TEXT_X: f64 = GUTTER + 46.0;
pub const PANEL_TEXT_X: f64 = GUTTER + 52.0;

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {
    static NSFontWeightRegular: f64;
    static NSFontWeightMedium: f64;
    static NSFontWeightSemibold: f64;
}

/// System font weight tiers used across Settings and Setup & Repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Font {
    Body,
    Medium,
    Heading,
}

/// Subject categories pairing a stable SF Symbol with a state-independent tint color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topic {
    Engine,
    Microphone,
    Shortcut,
    Delivery,
    Sounds,
    General,
    Theme,
    Test,
}

impl Topic {
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::Engine => "cpu",
            Self::Microphone => "mic.fill",
            Self::Shortcut => "keyboard",
            Self::Delivery => "doc.on.clipboard",
            Self::Sounds => "speaker.wave.2.fill",
            Self::General => "gearshape",
            Self::Theme => "paintpalette",
            Self::Test => "text.bubble",
        }
    }

    fn icon(self) -> (&'static str, Retained<NSColor>) {
        let color = match self {
            Self::Engine => NSColor::systemTealColor(),
            Self::Microphone => NSColor::systemBlueColor(),
            Self::Shortcut | Self::Delivery => NSColor::systemPurpleColor(),
            Self::Sounds | Self::Theme | Self::Test => NSColor::systemIndigoColor(),
            Self::General => NSColor::secondaryLabelColor(),
        };
        (self.symbol_name(), color)
    }
}

/// Construct an AppKit `NSRect` in points from the bottom-left origin.
pub fn frame(x: f64, y: f64, width: f64, height: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(width, height))
}

/// Resolve the native system font at `size` and semantic weight `font`.
pub fn system_font(size: f64, font: Font) -> Retained<NSFont> {
    let weight = unsafe {
        match font {
            Font::Body => NSFontWeightRegular,
            Font::Medium => NSFontWeightMedium,
            Font::Heading => NSFontWeightSemibold,
        }
    };
    // SAFETY: `+[NSFont systemFontOfSize:weight:]` is a standard AppKit class method
    // returning a non-null autoreleased `NSFont*` retained into `Retained<NSFont>`.
    unsafe { msg_send![NSFont::class(), systemFontOfSize: size, weight: weight] }
}

/// Fill `view` with the dynamic native macOS window background color.
pub fn background(view: &NSView, mtm: MainThreadMarker) {
    let background = NSBox::new(mtm);
    background.setBoxType(NSBoxType::Custom);
    background.setFrame(view.bounds());
    background.setAutoresizingMask(Resize::ViewWidthSizable | Resize::ViewHeightSizable);
    background.setBorderWidth(0.0);
    background.setFillColor(&NSColor::windowBackgroundColor());
    view.addSubview(&background);
}

/// Add a rounded inset surface card for grouped actions (e.g. Sounds, Delivery, Dictation Test).
pub fn card(view: &NSView, mtm: MainThreadMarker, bounds: NSRect) {
    let card = NSBox::new(mtm);
    card.setBoxType(NSBoxType::Custom);
    card.setFrame(bounds);
    card.setCornerRadius(14.0);
    card.setBorderWidth(1.0);
    card.setBorderColor(&NSColor::separatorColor());
    card.setFillColor(&NSColor::quaternaryLabelColor().colorWithAlphaComponent(0.055));
    view.addSubview(&card);
}

/// Add a wrapping native `NSTextField` label using the system font and semantic weight.
pub fn label(
    view: &NSView,
    mtm: MainThreadMarker,
    text: &str,
    bounds: NSRect,
    size: f64,
    font: Font,
) -> Retained<NSTextField> {
    let field = NSTextField::wrappingLabelWithString(&NSString::from_str(text), mtm);
    field.setFont(Some(&system_font(size, font)));
    field.setFrame(bounds);
    view.addSubview(&field);
    field
}

/// Add a decorative SF Symbol `NSImageView` (excluded from accessibility tree).
pub fn image(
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

/// Add the accent-tinted waveform mark and 24 pt page title at the top of a pane.
pub fn page_heading(view: &NSView, title: &str) {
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

/// Add an ordinary row heading with a subject SF Symbol and title aligned to `ROW_TEXT_X`.
pub fn row_heading(view: &NSView, y: f64, title: &str, topic: Topic, width: f64) {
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

/// Add a titled inset panel heading aligned to `PANEL_TEXT_X`.
pub fn panel_heading(view: &NSView, y: f64, title: &str, topic: Topic) {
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

/// Add a secondary-colored 11 pt detail label below a row heading or control.
pub fn row_detail(view: &NSView, bounds: NSRect, text: &str) -> Retained<NSTextField> {
    let detail = label(view, view.mtm(), text, bounds, 11.0, Font::Body);
    detail.setTextColor(Some(&NSColor::secondaryLabelColor()));
    detail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_constants_match_design_system() {
        assert_eq!(WIDTH, 520.0);
        assert_eq!(GUTTER, 28.0);
        assert_eq!(CONTENT, 464.0);
        assert_eq!(ROW_TEXT_X, 74.0);
        assert_eq!(PANEL_TEXT_X, 80.0);
    }

    #[test]
    fn topic_symbols_are_stable_across_panes() {
        assert_eq!(Topic::Engine.symbol_name(), "cpu");
        assert_eq!(Topic::Microphone.symbol_name(), "mic.fill");
        assert_eq!(Topic::Shortcut.symbol_name(), "keyboard");
        assert_eq!(Topic::Sounds.symbol_name(), "speaker.wave.2.fill");
        assert_eq!(Topic::General.symbol_name(), "gearshape");
        assert_eq!(Topic::Test.symbol_name(), "text.bubble");
    }

    #[test]
    fn frame_constructs_bottom_left_rect() {
        let r = frame(10.0, 20.0, 300.0, 40.0);
        assert_eq!(r.origin.x, 10.0);
        assert_eq!(r.origin.y, 20.0);
        assert_eq!(r.size.width, 300.0);
        assert_eq!(r.size.height, 40.0);
    }
}
