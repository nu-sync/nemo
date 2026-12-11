//! The panel is laid out from the pinned edge. Only the background and
//! waveform are mirrored. Native controls and words always stay upright.
use super::*;

fn rect(x: f64, y: f64, w: f64, h: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(w, h))
}

fn rounded(bounds: NSRect, radius: f64) -> Retained<NSBezierPath> {
    NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(bounds, radius, radius)
}

use objc2_app_kit::{NSFontDescriptorSystemDesignRounded, NSGradient};

fn color(hex: u32, alpha: f64) -> Retained<NSColor> {
    let channel = |n: u32| f64::from((hex >> n) & 255) / 255.;
    srgb(channel(16), channel(8), channel(0), alpha)
}

pub(super) struct ShapeStyle {
    pub(super) font: Retained<NSFont>,
    pub(super) ink: Retained<NSColor>,
    pub(super) wave: Retained<NSColor>,
    pub(super) echo: Retained<NSColor>,
    pub(super) tint: Retained<NSColor>,
    dock: Retained<NSColor>,
    rim: Retained<NSColor>,
    gradient: Option<Retained<NSGradient>>,
}

impl Shape {
    pub(super) fn compact(self) -> bool {
        self.geometry().line_limit.is_none()
    }

    pub(super) fn is_light(self) -> bool {
        matches!(self, Self::Linen | Self::Iris | Self::Quartz | Self::Ink)
    }

    fn draft_font(self) -> Retained<NSFont> {
        let medium = |size| NSFont::systemFontOfSize_weight(size, unsafe { NSFontWeightMedium });
        let named = |name: &str, size| {
            NSFont::fontWithName_size(&NSString::from_str(name), size)
                .unwrap_or_else(|| NSFont::systemFontOfSize(size))
        };
        match self {
            Self::Classic | Self::Split => NSFont::systemFontOfSize(14.),
            Self::Slate => medium(15.5),
            Self::Linen => named("Georgia", 17.5),
            Self::Tide => NSFont::systemFontOfSize(16.5),
            Self::Ember => named("AvenirNext-Medium", 16.),
            Self::Iris => medium(16.5),
            Self::Fern => named("AvenirNext-Regular", 16.),
            Self::Quartz => NSFont::systemFontOfSize(17.),
            Self::Ink => NSFont::monospacedSystemFontOfSize_weight(14.5, 0.),
            Self::Halo => {
                let f = medium(16.);
                f.fontDescriptor()
                    .fontDescriptorWithDesign(unsafe { NSFontDescriptorSystemDesignRounded })
                    .and_then(|d| NSFont::fontWithDescriptor_size(&d, 16.))
                    .unwrap_or(f)
            }
            Self::Aurora => medium(16.),
        }
    }

    pub(super) fn style(self) -> ShapeStyle {
        // The two surface colors match on solid designs. Build all the native
        // colors and gradients once per change of appearance.
        let (base, end, ink, wave, echo) = match self {
            Self::Classic | Self::Split => (0x111114, 0x111114, 0xffffff, 0xffffff, 0xffffff),
            Self::Slate => (0x191a1e, 0x191a1e, 0xfafafa, 0xffffff, 0x848995),
            Self::Linen => (0xfff7e9, 0xfff7e9, 0x392d24, 0x835039, 0xab734f),
            Self::Tide => (0x092532, 0x103b41, 0xf3fffe, 0x83fff0, 0x3ccae0),
            Self::Ember => (0x2a1924, 0x42232a, 0xfff1e6, 0xff7666, 0xffbd7d),
            Self::Iris => (0xf8f5ff, 0xe6deff, 0x302444, 0x7440cb, 0x9775e4),
            Self::Fern => (0x112d25, 0x112d25, 0xf4f8e9, 0xb7ef85, 0xe1ffac),
            Self::Quartz => (0xf5faff, 0xf5faff, 0x112738, 0x1465b5, 0x6fbafe),
            Self::Ink => (0xf4f5f6, 0xf4f5f6, 0x181b21, 0x16191d, 0x575d67),
            Self::Halo => (0x23212a, 0x23212a, 0xfffaff, 0xd8bcff, 0xb599ff),
            Self::Aurora => (0x15162e, 0x2f2550, 0xf7f5ff, 0x87f3ff, 0xee91ff),
        };
        let dock = color(base, if self == Self::Quartz { 0.78 } else { 1. });
        let rim = match self {
            Self::Classic | Self::Split => color(0x24242a, 1.),
            Self::Quartz => color(0xffffff, 0.96),
            _ if self.is_light() => color(ink, 0.21),
            _ => color(0xffffff, 0.2),
        };
        let gradient = if base != end {
            NSGradient::initWithStartingColor_endingColor(
                NSGradient::alloc(),
                &dock,
                &color(end, 1.),
            )
        } else {
            None
        };
        ShapeStyle {
            font: self.draft_font(),
            ink: color(ink, 1.),
            wave: color(wave, 1.),
            echo: color(echo, 1.),
            tint: color(echo, 0.34),
            dock,
            rim,
            gradient,
        }
    }

    pub(super) fn dock_width(self) -> f64 {
        self.geometry().width
    }

    pub(super) fn draft_column(self, width: f64) -> (f64, f64) {
        let x = self.geometry().inset + if self.compact() { 0. } else { WELL_PAD_X };
        (x, width - 2. * x)
    }

    /// Distance between the near/far edges of the draft surface and the words.
    pub(super) fn text_padding(self) -> (f64, f64) {
        match self {
            Self::Classic | Self::Split => (
                WELL_BOTTOM_PAD,
                WELL_INSET + WELL_TOP_PAD + DRAFT_HEADER_HEIGHT + DRAFT_HEADER_GAP,
            ),
            Self::Ink | Self::Slate => (1., 13.),
            Self::Linen | Self::Quartz => (3., 17.),
            _ => (2., 15.),
        }
    }

    pub(super) fn draft_start(self) -> f64 {
        FOOTER_HEIGHT + self.geometry().gap
    }

    fn outline(self, w: f64, h: f64, show: bool) -> Retained<NSBezierPath> {
        let g = self.geometry();
        let bounds = rect(0.5, 0.5, w - 1., h - 1.);
        match self {
            Self::Classic => {
                let t = ((h - FOOTER_HEIGHT) / 24.).clamp(0., 1.);
                rounded(
                    bounds,
                    CORNER_RADIUS_PILL - (CORNER_RADIUS_PILL - CORNER_RADIUS_CARD) * t,
                )
            }
            Self::Split => {
                let width = self.dock_width();
                let path = rounded(
                    rect((w - width) * 0.5 + 0.5, 0.5, width - 1., FOOTER_HEIGHT - 1.),
                    CORNER_RADIUS_PILL,
                );
                let y = self.draft_start();
                let margin = g.inset;
                let height = h - y - WELL_INSET;
                if show && height > 2. {
                    path.appendBezierPathWithRoundedRect_xRadius_yRadius(
                        rect(margin, y, w - 2. * margin, height),
                        g.radius,
                        g.radius,
                    );
                }
                path
            }
            Self::Ember | Self::Fern => {
                // Alternate generous and tight corners on a single continuous edge.
                let path = NSBezierPath::bezierPath();
                let p = NSPoint::new;
                let (a, b) = if self == Self::Ember {
                    (8., 22.)
                } else {
                    (22., 9.)
                };
                path.moveToPoint(p(w * 0.5, 0.5));
                path.appendBezierPathWithArcFromPoint_toPoint_radius(
                    p(w - 0.5, 0.5),
                    p(w - 0.5, h - 0.5),
                    a,
                );
                path.appendBezierPathWithArcFromPoint_toPoint_radius(
                    p(w - 0.5, h - 0.5),
                    p(0.5, h - 0.5),
                    b,
                );
                path.appendBezierPathWithArcFromPoint_toPoint_radius(
                    p(0.5, h - 0.5),
                    p(0.5, 0.5),
                    a,
                );
                path.appendBezierPathWithArcFromPoint_toPoint_radius(
                    p(0.5, 0.5),
                    p(w - 0.5, 0.5),
                    b,
                );
                path.closePath();
                path
            }
            _ => rounded(bounds, g.radius),
        }
    }
}

impl CanvasState {
    pub(super) fn draw_background(&self, w: f64, h: f64, draw_footer: bool, draw_well: bool) {
        let shape = self.appearance.shape;
        let g = shape.geometry();
        let show = self.has_draft && draw_well && self.draft_reveal_alpha > 0.01;
        let outline = shape.outline(w, h, show);
        let style = &self.style;
        if shape.compact() {
            if let Some(gradient) = &style.gradient {
                gradient.drawInBezierPath_angle(&outline, 22.);
            } else {
                style.dock.setFill();
                outline.fill();
            }
            style.rim.setStroke();
            outline.setLineWidth(0.8);
            outline.stroke();
            return;
        }
        NSGraphicsContext::saveGraphicsState_class();
        outline.addClip();
        style.dock.setFill();
        outline.fill();
        if draw_footer {
            let energy = match self.footer_mode {
                FooterVisualMode::RecordingLive => self.meter.at(0.04),
                FooterVisualMode::Opening => 0.28,
                FooterVisualMode::CalmHold => self.meter.at(0.04) * 0.5,
                FooterVisualMode::SlowTranscribing => 0.45,
                FooterVisualMode::Hidden => 0.0,
            };
            draw_horizon_glow(&self.glow_rep, w, energy, self.reduce_motion);
        }
        let y = shape.draft_start();
        let height = h - y - WELL_INSET;
        if show && height > 3. {
            let path = rounded(
                rect(g.inset + 0.5, y + 0.5, w - 2. * g.inset - 1., height - 1.),
                g.radius,
            );
            self.palette.draft_well(self.draft_reveal_alpha).setFill();
            path.fill();
            self.palette
                .well_border(self.draft_reveal_alpha)
                .setStroke();
            path.setLineWidth(1.);
            path.stroke();
        }
        NSGraphicsContext::restoreGraphicsState_class();
        style.rim.setStroke();
        outline.setLineWidth(1.);
        outline.stroke();
    }

    /// Widen the text area independently of the centered recording row.
    pub(super) fn meter_bounds(&self, width: f64) -> NSRect {
        let lane = self.appearance.shape.dock_width().min(width);
        let countdown = if self.show_countdown { 46. } else { 0. };
        rect(
            (width - lane) * 0.5 + 89. + countdown,
            FOOTER_HEIGHT * 0.5 - 15.,
            lane - 149. - countdown,
            30.,
        )
    }

    pub(super) fn draw_recording_row(&self, width: f64) {
        let mid = FOOTER_HEIGHT * 0.5;
        let left = ((width - self.appearance.shape.dock_width()) * 0.5).max(0.) + 21.;
        let dot = |radius| {
            NSBezierPath::bezierPathWithOvalInRect(rect(
                left - radius,
                mid - radius,
                radius * 2.,
                radius * 2.,
            ))
        };
        if self.footer_mode == FooterVisualMode::RecordingLive {
            self.palette.record.colorWithAlphaComponent(0.16).setFill();
            dot(8.).fill();
            self.palette.record.setFill();
            dot(5.25).fill();
        } else {
            self.style.tint.setStroke();
            let ring = dot(5.);
            ring.setLineWidth(2.);
            ring.stroke();
        }
        if matches!(
            self.footer_mode,
            FooterVisualMode::Opening | FooterVisualMode::SlowTranscribing
        ) {
            let bounds = self.meter_bounds(width);
            let center = bounds.origin.x + bounds.size.width * 0.5;
            self.style.wave.setFill();
            for i in -1..=1 {
                let x = center + f64::from(i) * 9.;
                let radius = if self.reduce_motion {
                    2.
                } else {
                    2.1 + 0.85 * (self.dot_phase - f64::from(i)).cos()
                };
                NSBezierPath::bezierPathWithOvalInRect(rect(
                    x - radius,
                    mid - radius,
                    2. * radius,
                    2. * radius,
                ))
                .fill();
            }
        } else {
            self.draw_compact_meter(width);
        }
    }

    pub(super) fn draw_levels(&self, w: f64, mid_y: f64) {
        let live = self.footer_mode == FooterVisualMode::RecordingLive;
        let count = if live { LIVE_WAVE_BARS } else { WAVE_BARS };
        let right = if live { LIVE_WAVE_RIGHT } else { w - 142. };
        self.draw_bars(92., right, count, mid_y);
    }

    fn draw_bars(&self, left: f64, right: f64, count: usize, mid_y: f64) {
        let step = (right - left) / (count - 1) as f64;
        let samples = (0..count).map(|i| {
            (
                left + i as f64 * step,
                self.meter.at((count - 1 - i) as f64 * 0.04),
            )
        });
        let path = NSBezierPath::bezierPath();
        let palette = &self.palette;
        let bar_w = 2.4;
        let mut batch_key: Option<(u8, usize)> = None;
        let flush = |(kind, bucket): (u8, usize)| {
            let color = match kind {
                0 => &palette.cobalt[bucket],
                1 => &palette.cobalt_soft[bucket],
                _ => &palette.wave_quiet[bucket],
            };
            color.setFill();
            path.fill();
            path.removeAllPoints();
        };
        for (i, (x, lv)) in samples.enumerate() {
            let age = i as f64 / (count - 1) as f64;
            let bar_h = 2.8 + 18.0 * lv;
            let key = if lv > 0.40 && age > 0.22 {
                (0u8, alpha_bucket((0.72 + 0.28 * age).min(1.0)))
            } else if lv > 0.18 && age > 0.58 {
                (1u8, alpha_bucket((0.58 + 0.36 * age).min(1.0)))
            } else {
                (2u8, alpha_bucket((0.68 + 0.32 * age).min(1.0)))
            };
            if let Some(previous) = batch_key.replace(key)
                && previous != key
            {
                flush(previous);
            }
            path.appendBezierPathWithRoundedRect_xRadius_yRadius(
                rect(x - bar_w * 0.5, mid_y - bar_h * 0.5, bar_w, bar_h),
                bar_w * 0.5,
                bar_w * 0.5,
            );
        }
        if let Some(key) = batch_key {
            flush(key);
        }
    }
}

/// Static Settings artwork uses the recording panel's own paints and paths.
/// There are no preview windows, display links or capture sessions per tile.
pub(crate) struct ThemeSwatch(CanvasState);

impl ThemeSwatch {
    pub(crate) fn all() -> [Self; Shape::ALL.len()] {
        let palette = Rc::new(CachedPalette::new());
        Shape::ALL.map(|shape| {
            let mut state = CanvasState::new(palette.clone(), true);
            state.appearance.shape = shape;
            state.style = shape.style();
            state.footer_mode = FooterVisualMode::RecordingLive;
            let mut voice = VoiceFrame {
                count: 1,
                ..Default::default()
            };
            for i in 0..180 {
                let t = i as f32 * 0.005;
                let rms = 0.003 + 0.086 * (t * 13.).sin().powi(4) * (t * 4. - 0.6).cos().abs();
                voice.bins[0] = VoiceBin {
                    rms,
                    high: rms * (1.8 + 0.5 * (t * 73.).sin()),
                    low: rms * (1.8 + 0.6 * (t * 61.).cos()),
                };
                state.meter.advance(0.005, &voice);
            }
            Self(state)
        })
    }

    pub(crate) fn draw(&self, size: NSSize) {
        let (w, h) = (size.width, size.height);
        let state = &self.0;
        let shape = state.appearance.shape;
        if shape.compact() {
            state.draw_background(w, h, true, false);
            state.draw_waveform(rect(9., 0., w - 18., h));
        } else {
            state.style.dock.setFill();
            if shape == Shape::Split {
                rounded(rect(6., h - 14., w - 12., 14.), 7.).fill();
                rounded(rect(0., 0., w, h - 17.), 14.).fill();
                state.draw_bars(17., w - 17., LIVE_WAVE_BARS, (h - 17.) * 0.5);
            } else {
                rounded(rect(0., 0., w, h), 12.).fill();
                state.draw_bars(17., w - 17., LIVE_WAVE_BARS, h * 0.5);
            }
        }
    }
}
