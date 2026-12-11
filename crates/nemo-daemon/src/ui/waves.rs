//! The visualizers share the same audio history. A new level enters from
//! the right, or from the center for the two symmetrical designs.
use super::*;
use objc2_app_kit::NSLineJoinStyle;
use std::f64::consts::PI;

fn dot(path: &NSBezierPath, x: f64, y: f64, radius: f64) {
    path.appendBezierPathWithOvalInRect(NSRect::new(
        NSPoint::new(x - radius, y - radius),
        NSSize::new(2. * radius, 2. * radius),
    ));
}

impl CanvasState {
    pub(super) fn draw_compact_meter(&self, w: f64) {
        if !matches!(
            self.footer_mode,
            FooterVisualMode::RecordingLive | FooterVisualMode::CalmHold
        ) {
            return;
        }
        self.draw_waveform(self.meter_bounds(w));
    }

    pub(super) fn draw_waveform(&self, bounds: NSRect) {
        let mid = bounds.origin.y + bounds.size.height * 0.5;
        let left = bounds.origin.x + 4.;
        let width = bounds.size.width - 8.;
        let path = NSBezierPath::bezierPath();
        path.setLineCapStyle(NSLineCapStyle::Round);
        let shape = self.appearance.shape;
        let style = &self.style;

        match shape {
            Shape::Linen | Shape::Ember | Shape::Quartz => {
                // Round line caps give each bar two soft ends. Draw all
                // bars in one stroke, with a second pass for Ember's tips.
                let (spacing, weight, rise) = match shape {
                    Shape::Linen => (8.5, 3.8, 9.5),
                    Shape::Ember => (6.2, 3.8, 11.2),
                    _ => (4.2, 1.8, 12.),
                };
                let steps = 2 * (width / (2. * spacing)).round() as usize;
                for tips in [false, true] {
                    if tips && shape != Shape::Ember {
                        break;
                    }
                    for i in 0..=steps {
                        let t = i as f64 / steps as f64;
                        let age = if shape == Shape::Ember {
                            (t - 0.5).abs() * 1.1
                        } else {
                            (1. - t) * 0.78
                        };
                        let x = left + t * width;
                        let h = rise * self.meter.at(age) * (0.53 + 0.47 * (PI * t).sin());
                        if tips {
                            if h < 0.2 {
                                continue;
                            }
                            let r = (h * 0.48).min(weight * 0.5);
                            path.appendBezierPathWithRoundedRect_xRadius_yRadius(
                                NSRect::new(
                                    NSPoint::new(x - r, mid + h * 0.54 - r),
                                    NSSize::new(2. * r, h * 0.46 + 2. * r),
                                ),
                                r,
                                r,
                            );
                        } else {
                            path.moveToPoint(NSPoint::new(x, mid - h - 0.05));
                            path.lineToPoint(NSPoint::new(x, mid + h + 0.05));
                        }
                    }
                    if tips {
                        style.echo.setFill();
                        path.fill();
                    } else {
                        style.wave.setStroke();
                        path.setLineWidth(weight);
                        path.stroke();
                    }
                    path.removeAllPoints();
                }
            }
            Shape::Fern => {
                let steps = (width / 5.).round() as usize;
                for i in 0..=steps {
                    let t = i as f64 / steps as f64;
                    let x = left + width * t;
                    let level = self.meter.at((1. - t) * 0.86);
                    dot(&path, x, mid, 0.95 + level * 0.63);
                    // Let partial rows grow from a point to avoid hard
                    // on/off transitions between neighboring columns.
                    for row in 1..=3 {
                        let row = f64::from(row);
                        let r = (3.6 * level + 1. - row).clamp(0., 1.) * 1.43;
                        if r > 0.1 {
                            dot(&path, x, mid + 4. * row, r);
                            dot(&path, x, mid - 4. * row, r);
                        }
                    }
                }
                style.wave.setFill();
                path.fill();
            }
            Shape::Halo => {
                let steps = 2 * (width / 21.).round() as usize;
                for i in 0..=steps {
                    let t = i as f64 / steps as f64;
                    let radial = (t - 0.5).abs();
                    let level = self.meter.at(radial * 1.24) * (1. - radial * 1.5);
                    let y = mid + self.meter.trace(radial * 1.24, 0.035) * (1. - radial * 1.5) * 7.;
                    dot(&path, left + t * width, y, 1.2 + level * 3.35);
                }
                style.wave.setFill();
                path.fill();
            }
            Shape::Classic | Shape::Split => {}
            Shape::Slate | Shape::Tide | Shape::Iris | Shape::Ink | Shape::Aurora => {
                // Resample the moving history into points along this trace.
                // Filter in screen space to soften peaks without slowing attacks.
                const N: usize = 193;
                let mut front = [0.; N];
                let mut back = [0.; N];
                for i in 0..N {
                    let t = i as f64 / (N - 1) as f64;
                    let taper = ((t.min(1. - t) * 7.).min(1.) * PI * 0.5).sin();
                    let age = (1. - t) * 0.72;
                    let (a, b) = match shape {
                        Shape::Slate => (
                            self.meter.trace(age, 0.030),
                            self.meter.trace(age + 0.026, 0.048) * 0.72,
                        ),
                        Shape::Tide => (
                            self.meter.trace(age, 0.055),
                            self.meter.trace(age + 0.028, 0.055) * 0.87,
                        ),
                        Shape::Iris => {
                            let (hi, lo) = self.meter.peaks(age);
                            (hi, -lo)
                        }
                        Shape::Ink => (self.meter.trace(age, 0.008), 0.),
                        Shape::Aurora => (
                            self.meter.trace(age, 0.044),
                            -self.meter.trace(age + 0.038, 0.034) * 0.78,
                        ),
                        _ => unreachable!(),
                    };
                    front[i] = a * taper;
                    back[i] = b * taper;
                }
                let smoothing = match shape {
                    Shape::Ink => 0,
                    Shape::Iris => 2,
                    Shape::Slate => 4,
                    _ => 9,
                };
                for line in [&mut front, &mut back] {
                    for _ in 0..smoothing {
                        let mut prev = line[0];
                        for i in 1..N - 1 {
                            let value = line[i];
                            line[i] = (prev + 2. * value + line[i + 1]) * 0.25;
                            prev = value;
                        }
                    }
                }
                let contour = |values: &[f64; N], reverse: bool| {
                    let mut points: [NSPoint; N] = std::array::from_fn(|i| {
                        let j = if reverse { N - 1 - i } else { i };
                        let t = j as f64 / (N - 1) as f64;
                        NSPoint::new(left + width * t, mid + 13. * values[j])
                    });
                    // SAFETY: All points remain initialized for the synchronous append.
                    unsafe {
                        path.appendBezierPathWithPoints_count(points.as_mut_ptr(), N as isize);
                    }
                };
                path.setLineJoinStyle(NSLineJoinStyle::Round);
                let line = |values: &[f64; N], color: &NSColor, weight| {
                    contour(values, false);
                    color.setStroke();
                    path.setLineWidth(weight);
                    path.stroke();
                    path.removeAllPoints();
                };
                if matches!(shape, Shape::Iris | Shape::Aurora) {
                    contour(&front, false);
                    contour(&back, true);
                    path.closePath();
                    if shape == Shape::Iris {
                        style.wave.setFill()
                    } else {
                        style.tint.setFill()
                    }
                    path.fill();
                    path.removeAllPoints();
                }
                match shape {
                    Shape::Slate => {
                        line(&back, &style.echo, 1.3);
                        line(&front, &style.wave, 1.95);
                    }
                    Shape::Tide => {
                        let middle = std::array::from_fn(|i| (front[i] + back[i]) * 0.58);
                        line(&back, &style.tint, 1.45);
                        line(&middle, &style.echo, 1.2);
                        line(&front, &style.wave, 1.6);
                    }
                    Shape::Aurora => {
                        line(&back, &style.echo, 1.85);
                        line(&front, &style.wave, 1.85);
                    }
                    Shape::Iris => line(&[0.; N], &style.wave, 1.25),
                    Shape::Ink => line(&front, &style.wave, 1.35),
                    _ => unreachable!(),
                }
            }
        }
    }
}
