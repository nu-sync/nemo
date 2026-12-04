use super::*;
use crate::theme::{Button, Meter, Shape};
use objc2_app_kit::NSGraphicsContext;

pub(super) fn color(rgb: u32) -> Retained<NSColor> {
    let channel = |shift: u32| f64::from((rgb >> shift) & 255) / 255.;
    NSColor::colorWithSRGBRed_green_blue_alpha(channel(16), channel(8), channel(0), 1.)
}

fn rounded(rect: NSRect, r: f64) -> Retained<NSBezierPath> {
    NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(rect, r, r)
}

impl IndicatorButton {
    pub(super) fn configure(&self, style: Style) {
        self.ivars().style.set(style);
        let title = if self.ivars().action == Action::Stop
            && matches!(style.stop, Button::Label | Button::SolidLabel)
        {
            "■  Stop"
        } else {
            ""
        };
        let (ink, _) = button_colors(style);
        self.setAttributedTitle(&draft::styled(title, &medium(12.), &color(ink)));
        NSView::setNeedsDisplay(self, true);
    }

    pub(super) fn paint(&self) {
        let style = self.ivars().style.get();
        let mid = self.bounds().size.width / 2.;
        let alpha = if self.isHighlighted() { 0.65 } else { 1. };
        if self.ivars().action == Action::Cancel {
            color(style.colors.palette().secondary)
                .colorWithAlphaComponent(alpha)
                .setStroke();
            let x = NSBezierPath::bezierPath();
            for d in [-5., 5.] {
                x.moveToPoint(NSPoint::new(mid - 5., 16. - d));
                x.lineToPoint(NSPoint::new(mid + 5., 16. + d));
            }
            x.setLineWidth(1.9);
            x.stroke();
            return;
        }
        let (ink, bg) = button_colors(style);
        let radius = if matches!(style.stop, Button::Circle | Button::SolidCircle) {
            15.
        } else {
            8.
        };
        color(bg).colorWithAlphaComponent(alpha).setFill();
        rounded(frame(1., 1., mid * 2. - 2., 30.), radius).fill();
        if matches!(style.stop, Button::Label | Button::SolidLabel) {
            unsafe {
                let _: () = msg_send![super(self), drawRect:self.bounds()];
            }
        } else {
            color(ink).colorWithAlphaComponent(alpha).setFill();
            rounded(frame(mid - 5.5, 10.5, 11., 11.), 2.).fill();
        }
    }
}

fn button_colors(style: Style) -> (u32, u32) {
    let filled = matches!(
        style.stop,
        Button::SolidCircle | Button::SolidTile | Button::SolidLabel
    );
    match (style.colors.palette().light, filled) {
        (true, true) => (0xfff7f8, 0xae3949),
        (true, false) => (0xa12b3d, 0xfbe0e3),
        (false, true) => (0x38161e, 0xff9299),
        (false, false) => (0xff858e, 0x3b1d25),
    }
}

pub(super) fn button_width(style: Style) -> f64 {
    if matches!(style.stop, Button::Label | Button::SolidLabel) {
        66.
    } else {
        32.
    }
}

// The editable groups share one geometry for drawing and native text fields.
pub(super) struct Footer {
    pub dot: f64,
    pub status: f64,
    wave: std::ops::Range<f64>,
}

pub(super) fn footer(style: Style) -> Footer {
    use crate::theme::Order;
    let end = WIDTH - 47. - button_width(style);
    match style.order {
        Order::Timer => Footer {
            dot: 21.,
            status: end - 87.,
            wave: 96.0..end - 105.,
        },
        Order::Meter => Footer {
            dot: end - 172.,
            status: end - 87.,
            wave: 18.0..end - 192.,
        },
        Order::Status => Footer {
            dot: end - 78.,
            status: 21.,
            wave: 110.0..end - 98.,
        },
    }
}

impl Frame {
    pub(super) fn paint(&self, bounds: NSRect) {
        let p = self.style.colors.palette();
        let w = bounds.size.width;
        let h = bounds.size.height;
        let radius = match self.style.shape {
            Shape::Soft => 17.,
            Shape::Round => 22.,
            Shape::Square => 10.,
        };
        let outline = rounded(frame(0.5, 0.5, w - 1., h - 1.), radius);
        NSGraphicsContext::saveGraphicsState_class();
        outline.addClip();
        color(p.surface).setFill();
        outline.fill();
        if self.phase != Phase::Hidden {
            color(p.strip).setFill();
            NSBezierPath::fillRect(frame(0., self.strip_y, w, FOOT));
            if h > FOOT {
                color(p.secondary).colorWithAlphaComponent(0.19).setFill();
                let divider = if self.strip_y == 0. {
                    FOOT
                } else {
                    self.strip_y - 1.
                };
                NSBezierPath::fillRect(frame(0., divider, w, 1.));
            }
        }
        NSGraphicsContext::restoreGraphicsState_class();
        color(p.secondary).colorWithAlphaComponent(0.36).setStroke();
        outline.setLineWidth(1.);
        outline.stroke();
        let y = self.strip_y + FOOT / 2.;
        let row = footer(self.style);
        if self.phase == Phase::Recording {
            color(p.dot).colorWithAlphaComponent(0.16).setFill();
            rounded(frame(row.dot - 7., y - 7., 14., 14.), 7.).fill();
            color(p.dot).setFill();
            rounded(frame(row.dot - 4., y - 4., 8., 8.), 4.).fill();
            self.wave(row.wave.start, row.wave.end, y);
        }
        if self.phase == Phase::Transcribing || (self.phase == Phase::Recording && self.busy) {
            let x = if self.phase == Phase::Recording {
                row.status
            } else {
                22.
            };
            color(p.accent).setStroke();
            let arc = NSBezierPath::bezierPath();
            arc.setLineWidth(2.);
            arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle(
                NSPoint::new(x, y),
                5.,
                40. - self.rotation,
                310. - self.rotation,
            );
            arc.stroke();
        }
    }

    fn wave(&self, left: f64, right: f64, mid: f64) {
        let meter = self.style.meter;
        let ink = color(self.style.colors.palette().wave);
        let dx = (right - left) / (WAVE_BARS - 1) as f64;
        let base = mid - 9.;
        let curve = NSBezierPath::bezierPath();
        let mut previous = base;
        for (i, level) in self.levels.iter().enumerate() {
            let x = left + i as f64 * dx;
            let height = 1.4 + 20. * f64::from(*level);
            let y = base + height;
            if matches!(meter, Meter::Porcelain | Meter::Paper) {
                let (bottom, width) = if meter == Meter::Paper {
                    (mid - height / 2., 1.5)
                } else {
                    (base, 2.7)
                };
                ink.colorWithAlphaComponent(0.55 + 0.45 * i as f64 / (WAVE_BARS - 1) as f64)
                    .setFill();
                rounded(frame(x - width / 2., bottom, width, height), width / 2.).fill();
            } else if i == 0 {
                curve.moveToPoint(NSPoint::new(x, y));
            } else {
                let half = x - dx / 2.;
                let a = NSPoint::new(half, previous);
                let b = NSPoint::new(half, y);
                let end = NSPoint::new(x, y);
                if meter == Meter::Cloud {
                    // Horizontal tangents cannot overshoot either measured level.
                    curve.curveToPoint_controlPoint1_controlPoint2(end, a, b);
                } else {
                    curve.lineToPoint(a);
                    curve.lineToPoint(b);
                    curve.lineToPoint(end);
                }
            }
            previous = y;
        }
        if matches!(meter, Meter::Cloud | Meter::Graphite) {
            curve.lineToPoint(NSPoint::new(right, base));
            curve.lineToPoint(NSPoint::new(left, base));
            curve.closePath();
            ink.setFill();
            curve.fill();
        }
    }
}

pub(crate) fn swatch(p: crate::theme::Palette) -> Retained<objc2_app_kit::NSImage> {
    let draw = block2::RcBlock::new(move |_: NSRect| {
        let chip = rounded(frame(0.5, 1.5, 27., 15.), 4.);
        color(p.surface).setFill();
        chip.fill();
        color(p.secondary).colorWithAlphaComponent(0.48).setStroke();
        chip.stroke();
        for (x, ink) in [(6., p.dot), (12., p.timer), (18., p.wave)] {
            color(ink).setFill();
            rounded(frame(x, 7., 4., 4.), 2.).fill();
        }
        objc2::runtime::Bool::YES
    });
    objc2_app_kit::NSImage::imageWithSize_flipped_drawingHandler(
        NSSize::new(28., 18.),
        false,
        &draw,
    )
}
