use super::*;
use crate::theme::{Layout, Size, Typeface};
use objc2::AnyThread;
use objc2_app_kit::{NSFontAttributeName, NSForegroundColorAttributeName, NSScrollView};
use objc2_foundation::{NSMutableAttributedString, NSRange};
use std::{ops::Range, sync::Arc};

const FADE: Duration = Duration::from_millis(220);

#[derive(Clone, Debug)]
struct Reveal {
    // AppKit indexes attributed strings in UTF-16 code units.
    range: Range<usize>,
    start: Instant,
}

impl Reveal {
    fn opacity(&self, now: Instant) -> f64 {
        let t =
            (now.saturating_duration_since(self.start).as_secs_f64() / FADE.as_secs_f64()).min(1.);
        1. - 0.68 * (1. - t).powi(2)
    }
}

// Keep the unchanged ends at their existing opacity, including words still
// fading when the recognizer revises the middle of a hypothesis.
fn revise(active: &mut Vec<Reveal>, old: &str, new: &str, now: Instant) {
    let prefix = old
        .chars()
        .zip(new.chars())
        .take_while(|(a, b)| a == b)
        .map(|(c, _)| c.len_utf8())
        .sum::<usize>();
    // On a correction, reveal the whole changed word (Tuesday → Thursday).
    // A straight append keeps even an unfinished word at its current opacity.
    let letter = |c: char| c.is_ascii_alphanumeric();
    let prefix = if old[prefix..].starts_with(letter) && new[prefix..].starts_with(letter) {
        new[..prefix].trim_end_matches(letter).len()
    } else {
        prefix
    };
    let suffix = old[prefix..]
        .chars()
        .rev()
        .zip(new[prefix..].chars().rev())
        .take_while(|(a, b)| a == b)
        .map(|(c, _)| c.len_utf8())
        .sum::<usize>();
    let tail = &new[new.len() - suffix..];
    let suffix = if old[..old.len() - suffix].ends_with(letter)
        && new[..new.len() - suffix].ends_with(letter)
    {
        tail.trim_start_matches(letter)
    } else {
        tail
    };
    let suffix = suffix.encode_utf16().count();
    let start = new[..prefix].encode_utf16().count();
    let old_end = old.encode_utf16().count() - suffix;
    let end = new.encode_utf16().count() - suffix;
    for r in std::mem::take(active) {
        let left = r.range.start..r.range.end.min(start);
        if !left.is_empty() {
            active.push(Reveal {
                range: left,
                start: r.start,
            });
        }
        if r.range.end > old_end {
            let right = end + (r.range.start.max(old_end) - old_end)..end + (r.range.end - old_end);
            active.push(Reveal {
                range: right,
                start: r.start,
            });
        }
    }
    if start < end {
        active.push(Reveal {
            range: start..end,
            start: now,
        });
    }
}

pub(super) fn styled(
    text: &str,
    font: &NSFont,
    ink: &NSColor,
) -> Retained<NSMutableAttributedString> {
    let value = NSMutableAttributedString::initWithString(
        NSMutableAttributedString::alloc(),
        &NSString::from_str(text),
    );
    style(&value, NSRange::new(0, value.length()), font, ink);
    value
}

fn style(value: &NSMutableAttributedString, range: NSRange, font: &NSFont, ink: &NSColor) {
    unsafe {
        value.addAttribute_value_range(NSFontAttributeName, font, range);
        value.addAttribute_value_range(NSForegroundColorAttributeName, ink, range);
    }
}

struct Resize {
    start: Instant,
    from: f64,
    to: f64,
}

pub(super) struct Draft {
    clip: Retained<NSView>,
    resize: Option<Resize>,
    pub text: Retained<NSTextField>,
    pub scroll: Retained<NSScrollView>,
    pub tag: Retained<NSTextField>,
    pub current: Arc<str>,
    active: Vec<Reveal>,
    font: Retained<NSFont>,
    style: Style,
}

impl Draft {
    pub fn new(view: &NSView) -> Self {
        let mtm = view.mtm();
        let clip = NSView::new(mtm);
        clip.setClipsToBounds(true);
        view.addSubview(&clip);
        let tag = field(&clip, "Draft", 12.);
        let text = NSTextField::wrappingLabelWithString(&NSString::from_str(""), mtm);
        text.setMaximumNumberOfLines(0);
        text.setLineBreakMode(objc2_app_kit::NSLineBreakMode::ByWordWrapping);
        text.setAccessibilityLabel(Some(&NSString::from_str("Live dictation draft")));
        let scroll = NSScrollView::new(mtm);
        scroll.setDrawsBackground(false);
        scroll.setDocumentView(Some(&text));
        clip.addSubview(&scroll);
        Self {
            clip,
            resize: None,
            text,
            scroll,
            tag,
            current: Default::default(),
            active: vec![],
            font: NSFont::systemFontOfSize(16.),
            style: Theme::default().style(),
        }
    }

    pub fn configure(&mut self, style: Style) {
        self.style = style;
        let size = match style.size {
            Size::Small => 15.,
            Size::Regular => 16.5,
            Size::Large => 19.,
        };
        let name = match style.font {
            Typeface::System => None,
            Typeface::Georgia => Some("Georgia"),
            Typeface::Menlo => Some("Menlo"),
            Typeface::Avenir => Some("AvenirNext-Regular"),
        };
        self.font = name
            .and_then(|n| NSFont::fontWithName_size(&NSString::from_str(n), size))
            .unwrap_or_else(|| NSFont::systemFontOfSize(size));
        self.tag
            .setTextColor(Some(&color(style.colors.palette().accent)));
        self.active.clear();
        self.paint(Instant::now());
    }

    pub fn update(&mut self, text: Arc<str>, now: Instant, fade: bool) {
        if fade
            && !text.is_empty()
            && !NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion()
        {
            revise(&mut self.active, &self.current, &text, now);
        } else {
            self.active.clear();
        }
        self.current = text;
        self.paint(now);
    }

    pub fn animate(&mut self, now: Instant) -> Option<NSSize> {
        if !self.active.is_empty() {
            self.active
                .retain(|r| now.saturating_duration_since(r.start) < FADE);
            self.paint(now);
        }
        let resize = self.resize.as_ref()?;
        let t = (now.saturating_duration_since(resize.start).as_secs_f64() / 0.16).min(1.);
        let height = (resize.to + (resize.from - resize.to) * (1. - t).powi(3)).round();
        let size = self.reveal_height(height, resize.to);
        if t >= 1. {
            self.resize = None;
        }
        Some(size)
    }

    pub fn set_origin(&self, y: f64) {
        self.clip.setFrameOrigin(NSPoint::new(0., y));
    }

    // Reveal a wrapping line from the top, keeping the controls stationary.
    // Text is measured only when it changes, never on animation ticks.
    fn reveal_height(&self, height: f64, target: f64) -> NSSize {
        self.clip.setFrame(frame(0., FOOT, WIDTH, height));
        self.clip.setBoundsOrigin(NSPoint::new(0., target - height));
        NSSize::new(WIDTH, FOOT + height)
    }

    fn paint(&self, now: Instant) {
        if self.current.is_empty() {
            self.text.setStringValue(&NSString::from_str(""));
            return;
        }
        let palette = self.style.colors.palette();
        let ink = color(palette.ink);
        let prefix = if self.style.layout == Layout::Inline {
            "Draft   "
        } else {
            ""
        };
        let value = styled(&format!("{prefix}{}", self.current), &self.font, &ink);
        if !prefix.is_empty() {
            style(
                &value,
                NSRange::new(0, prefix.len()),
                &medium(12.),
                &color(palette.accent),
            );
        }
        for r in &self.active {
            let range = NSRange::new(prefix.len() + r.range.start, r.range.len());
            unsafe {
                value.addAttribute_value_range(
                    NSForegroundColorAttributeName,
                    &ink.colorWithAlphaComponent(r.opacity(now)),
                    range,
                );
            }
        }
        self.text.setAttributedStringValue(&value);
    }

    // Reserve the footer first. Once the display fills, follow new words
    // only if the reader was already at the bottom.
    pub fn layout(&mut self, width: f64, bottom: f64, limit: f64) -> f64 {
        let previous = self.clip.frame().size.height;
        self.resize = None;
        let empty = self.current.is_empty();
        self.scroll.setHidden(empty);
        self.tag
            .setHidden(empty || !matches!(self.style.layout, Layout::Heading | Layout::Column));
        if empty {
            self.scroll.setHasVerticalScroller(false);
            self.clip.setFrame(frame(0., bottom, width, 0.));
            return bottom;
        }
        let shown = self.text.visibleRect();
        let follow = !self.scroll.hasVerticalScroller()
            || if self.text.isFlipped() {
                shown.origin.y + shown.size.height >= self.text.frame().size.height - 2.
            } else {
                shown.origin.y <= 2.
            };
        let heading = self.style.layout == Layout::Heading;
        let x = if self.style.layout == Layout::Column {
            62.
        } else {
            16.
        };
        let column = width - x - 16.;
        let padding = if heading { 46. } else { 26. };
        let measure = |w| {
            self.text
                .cell()
                .expect("Wrapping label has a cell")
                .cellSizeForBounds(frame(0., 0., w, 1_000_000.))
                .height
                .ceil()
                .max(22.)
        };
        let full = measure(column);
        let visible = full.min((limit - bottom - padding).max(22.));
        let height = padding + visible;
        self.tag.setFrame(frame(
            16.,
            height - if heading { 29. } else { 33. },
            42.,
            18.,
        ));
        self.scroll.setHasVerticalScroller(full > visible);
        self.scroll.setFrame(frame(x, 13., column, visible));
        let content = self.scroll.contentSize();
        let lines = if full > visible {
            measure(content.width)
        } else {
            full
        };
        self.text.setFrame(frame(0., 0., content.width, lines));
        if follow || full <= visible {
            let y = if self.text.isFlipped() {
                (lines - content.height).max(0.)
            } else {
                0.
            };
            self.text.scrollPoint(NSPoint::new(0., y));
        }
        if bottom == FOOT
            && previous > 0.
            && previous != height
            && full <= visible
            && (previous - height).abs() < 80.
            && !self.active.is_empty()
        {
            self.resize = Some(Resize {
                start: Instant::now(),
                from: previous,
                to: height,
            });
            self.reveal_height(previous, height);
            return bottom + previous;
        }
        self.clip.setFrame(frame(0., bottom, width, height));
        self.clip.setBoundsOrigin(NSPoint::new(0., 0.));
        bottom + height
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_and_new_words_do_not_dim_the_previous_word() {
        let now = Instant::now();
        let mut active = vec![];
        revise(&mut active, "The garden.", "The garden gate.", now);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].range, 10..15);
        revise(&mut active, "The garden gate.", "The garden.", now);
        assert!(active.is_empty());
        revise(&mut active, "你好", "你好🌷", now);
        assert_eq!(active[0].range, 2..4);
        revise(&mut active, "你好🌷", "", now);
        assert!(active.is_empty());
    }

    #[test]
    fn revisions_preserve_visible_ends_and_use_native_unicode_offsets() {
        let now = Instant::now();
        let mut active = vec![];
        revise(&mut active, "🎙 Tuesday at noon", "🎙 Thursday at noon", now);
        assert_eq!(active[0].range, 3..11);
        assert!(active[0].opacity(now) > 0.);
        assert!(active[0].opacity(now + FADE / 2) > active[0].opacity(now));
        assert_eq!(active[0].opacity(now + FADE), 1.);
        revise(
            &mut active,
            "🎙 Thursday at noon",
            "🎙 Thursday at noon 🌻",
            now + FADE / 2,
        );
        assert_eq!(active[0].start, now);
        assert_eq!(active[1].range, 19..22);
        revise(
            &mut active,
            "🎙 Thursday at noon 🌻",
            "🎙 at noon 🌻",
            now + FADE / 2,
        );
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].range, 10..13);
    }
}
