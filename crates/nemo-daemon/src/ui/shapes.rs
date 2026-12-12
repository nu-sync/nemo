//! The panel is laid out from the pinned edge. Only the background and
//! silhouette are mirrored. Controls, waveforms and words stay upright.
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
    record: Retained<NSColor>,
    dock: Retained<NSColor>,
    rim: Retained<NSColor>,
    gradient: Option<Retained<NSGradient>>,
}

impl Appearance {
    pub(super) fn style(self) -> ShapeStyle {
        let colors = self.color.colors();
        let dock = color(colors.start, self.color.opacity());
        let rim = if self.color == Palette::Quartz {
            color(0xffffff, 0.96)
        } else {
            color(colors.ink, 0.21)
        };
        let gradient = if colors.start != colors.end {
            NSGradient::initWithStartingColor_endingColor(
                NSGradient::alloc(),
                &dock,
                &color(colors.end, 1.),
            )
        } else {
            None
        };
        ShapeStyle {
            font: self.shape.draft_font(),
            ink: color(colors.ink, 1.),
            wave: color(colors.wave, 1.),
            echo: color(colors.echo, 1.),
            tint: color(colors.echo, 0.34),
            record: color(colors.recording_red(), 1.),
            dock,
            rim,
            gradient,
        }
    }
}

impl Shape {
    fn draft_font(self) -> Retained<NSFont> {
        let medium = |size| NSFont::systemFontOfSize_weight(size, unsafe { NSFontWeightMedium });
        let named = |name: &str, size| {
            NSFont::fontWithName_size(&NSString::from_str(name), size)
                .unwrap_or_else(|| NSFont::systemFontOfSize(size))
        };
        match self {
            Self::Card => NSFont::systemFontOfSize(16.),
            Self::Capsule => medium(16.),
            Self::Slim => medium(15.5),
            Self::Book => named("Georgia", 17.5),
            Self::Cove => NSFont::systemFontOfSize(16.5),
            Self::Leaf => named("AvenirNext-Medium", 16.),
            Self::Cut => named("AvenirNext-Regular", 16.),
            Self::Panorama => NSFont::systemFontOfSize(17.),
            Self::Console => NSFont::monospacedSystemFontOfSize_weight(14.5, 0.),
            Self::Round => {
                let f = medium(16.5);
                f.fontDescriptor()
                    .fontDescriptorWithDesign(unsafe { NSFontDescriptorSystemDesignRounded })
                    .and_then(|d| NSFont::fontWithDescriptor_size(&d, 16.5))
                    .unwrap_or(f)
            }
        }
    }

    pub(super) fn dock_width(self) -> f64 {
        self.geometry().width
    }

    pub(super) fn draft_column(self, width: f64) -> (f64, f64) {
        let x = self.geometry().inset;
        (x, width - 2. * x)
    }

    /// Padding near the recording row and at the far end of the text.
    pub(super) fn text_padding(self) -> (f64, f64) {
        match self {
            Self::Console | Self::Slim => (1., 13.),
            Self::Book | Self::Panorama => (3., 17.),
            _ => (2., 15.),
        }
    }

    fn outline(self, w: f64, h: f64) -> Retained<NSBezierPath> {
        let bounds = rect(0.5, 0.5, w - 1., h - 1.);
        let r = self.geometry().radius.min((h - 1.) * 0.5);
        let small = (r * 0.32).max(1.);
        let radii = match self {
            Self::Leaf => [small, r, small, r],
            Self::Cove => [r, small, small, r],
            Self::Cut => {
                let path = NSBezierPath::bezierPath();
                let (l, b, t, right) = (0.5, 0.5, h - 0.5, w - 0.5);
                path.moveToPoint(NSPoint::new(l + r, b));
                for (x, y) in [
                    (right - r, b),
                    (right, b + r),
                    (right, t - r),
                    (right - r, t),
                    (l + r, t),
                    (l, t - r),
                    (l, b + r),
                ] {
                    path.lineToPoint(NSPoint::new(x, y));
                }
                path.closePath();
                return path;
            }
            _ => return rounded(bounds, r),
        };
        let path = NSBezierPath::bezierPath();
        path.moveToPoint(NSPoint::new(w * 0.5, 0.5));
        let corners = [
            NSPoint::new(w - 0.5, 0.5),
            NSPoint::new(w - 0.5, h - 0.5),
            NSPoint::new(0.5, h - 0.5),
            NSPoint::new(0.5, 0.5),
        ];
        for i in 0..4 {
            path.appendBezierPathWithArcFromPoint_toPoint_radius(
                corners[i],
                corners[(i + 1) % 4],
                radii[i],
            );
        }
        path.closePath();
        path
    }
}

impl CanvasState {
    pub(super) fn draw_background(&self, w: f64, h: f64) {
        let outline = self.appearance.shape.outline(w, h);
        let style = &self.style;
        if let Some(gradient) = &style.gradient {
            gradient.drawInBezierPath_angle(&outline, 22.);
        } else {
            style.dock.setFill();
            outline.fill();
        }
        style.rim.setStroke();
        outline.setLineWidth(0.8);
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
            self.style.record.colorWithAlphaComponent(0.16).setFill();
            dot(8.).fill();
            self.style.record.setFill();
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
            self.draw_waveform(self.meter_bounds(width));
        }
    }
}

/// Settings shares the real paths and a stationary, synthetic voice sample.
/// No window, display link or input device is created for any picker tile.
pub(crate) struct ThemeSwatch {
    state: CanvasState,
    typography: bool,
}

impl ThemeSwatch {
    pub(crate) fn new() -> Self {
        let mut state = CanvasState::new(true);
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
        Self {
            state,
            typography: false,
        }
    }

    pub(crate) fn update(&mut self, look: Appearance, typography: bool) -> bool {
        let current = self.state.appearance;
        if current == look && typography == self.typography {
            return false;
        }
        self.typography = typography;
        if current.color != look.color || current.shape != look.shape {
            self.state.style = look.style();
        }
        self.state.appearance = look;
        true
    }

    pub(crate) fn style_type_sample(&self, label: &NSTextField) {
        let style = &self.state.style;
        label.setFont(Some(&style.font.fontWithSize(style.font.pointSize() * 1.5)));
        label.setTextColor(Some(&style.ink));
    }

    pub(crate) fn draw(&self, size: NSSize) {
        let (w, h) = (size.width, size.height);
        let state = &self.state;
        if state.appearance.edge == Edge::Top {
            let mirror = NSAffineTransform::transform();
            mirror.translateXBy_yBy(0., h);
            mirror.scaleXBy_yBy(1., -1.);
            mirror.concat();
        }
        state.draw_background(w, h);
        let h = if self.typography { 42. } else { h };
        if state.appearance.edge == Edge::Top {
            let upright = NSAffineTransform::transform();
            upright.translateXBy_yBy(0., h);
            upright.scaleXBy_yBy(1., -1.);
            upright.concat();
        }
        state.draw_waveform(rect(8., 0., w - 16., h));
    }
}
