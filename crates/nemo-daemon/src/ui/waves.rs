//! Every waveform reads the same rolling, time-domain voice measurements.
//! Style changes only change how those samples are drawn. No oscillator,
//! animation clock, captured audio or Fourier transform is needed here.
use super::*;
use objc2_app_kit::NSLineJoinStyle;
use std::f64::consts::PI;

const N: usize = 193;
type Trace = [f64; N];

/// A point in the last 720 ms. The taper returns both ends to the baseline.
fn traces(meter: &meter::Meter, wave: Waveform) -> (Trace, Trace) {
    let mut front = [0.; N];
    let mut back = [0.; N];
    for i in 0..N {
        let t = i as f64 / (N - 1) as f64;
        let taper = ((t.min(1. - t) * 7.).min(1.) * PI * 0.5).sin();
        let age = (1. - t) * 0.72;
        let (a, b) = match wave {
            Waveform::Veil => (
                meter.trace(age, 0.075),
                meter.trace(age + 0.083, 0.068) * 0.8,
            ),
            Waveform::Braid => {
                let center = meter.trace(age, 0.065) * 0.42;
                let twist = meter.trace(age, 0.023) * 0.65;
                (center + twist, center - twist)
            }
            Waveform::Canyon => {
                let center = meter.trace(age, 0.045) * 0.32;
                let gap = 0.55 * meter.at(age);
                (center + gap, center - gap)
            }
            Waveform::Swell => {
                let v = meter.trace((t - 0.5).abs() * 1.2, 0.07);
                (v, -v * 0.55)
            }
            Waveform::Delta => {
                let age = (age / 0.045).floor() * 0.045;
                let (hi, lo) = meter.peaks(age);
                (hi.max(lo) * 1.4, 0.)
            }
            Waveform::Echo => (
                meter.trace(age, 0.030),
                meter.trace(age + 0.026, 0.048) * 0.72,
            ),
            Waveform::Current => (
                meter.trace(age, 0.055),
                meter.trace(age + 0.028, 0.055) * 0.87,
            ),
            Waveform::Scope => (meter.trace(age, 0.008), 0.),
            Waveform::Flow => (
                meter.trace(age, 0.044),
                -meter.trace(age + 0.038, 0.034) * 0.78,
            ),
            Waveform::Silk | Waveform::Outline => {
                let (hi, lo) = meter.peaks(age);
                (hi, -lo)
            }
            Waveform::Facets => {
                // Straight lines between audio samples, on a fixed horizontal grid.
                let step = 0.03;
                let offset = age / step;
                let start = offset.floor() * step;
                let (a, b) = meter.peaks(start);
                let (c, d) = meter.peaks(start + step);
                (a + (c - a) * offset.fract(), -b + (b - d) * offset.fract())
            }
            Waveform::Ridge => {
                let (hi, lo) = meter.peaks(age);
                (1.5 * (0.38 * meter.at(age) + 0.62 * hi.max(lo)), 0.)
            }
            Waveform::Plume => {
                let age = (t - 0.5).abs() * 1.18;
                (meter.at(age), -meter.at(age + 0.034) * 0.86)
            }
            Waveform::Strings => (meter.trace(age, 0.06), -meter.trace(age + 0.042, 0.060)),
            Waveform::Fold => {
                let level = meter.at(age);
                (level, meter.trace(age, 0.012) * level)
            }
            Waveform::Brush => {
                let center = meter.trace(age, 0.050) * 0.64;
                let pressure = 0.055 + 0.3 * meter.at(age);
                (center + pressure, center - pressure)
            }
            Waveform::Cascade => (meter.at(age) * 0.98, meter.at(age + 0.048) * 0.94),
            _ => unreachable!("Column meters are drawn directly"),
        };
        front[i] = a * taper;
        back[i] = b * taper;
    }
    // Screen-space filtering softens peaks without slowing temporal attacks.
    let smoothing = match wave {
        Waveform::Scope | Waveform::Facets | Waveform::Delta => 0,
        Waveform::Silk | Waveform::Fold => 2,
        Waveform::Echo | Waveform::Ridge => 4,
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
    (front, back)
}

fn columns(wave: Waveform) -> Option<(f64, f64)> {
    match wave {
        Waveform::Prism => Some((10., 1.)),
        Waveform::Harp => Some((3.4, 1.3)),
        Waveform::Radar => Some((6., 2.7)),
        Waveform::Rails => Some((7.5, 2.3)),
        Waveform::Bloom => Some((14., 1.)),
        Waveform::Bars => Some((8.5, 3.8)),
        Waveform::Flare => Some((6.2, 3.8)),
        Waveform::Fine => Some((4.2, 1.8)),
        Waveform::Levels => Some((6.2, 2.8)),
        Waveform::Steps => Some((6.4, 4.2)),
        Waveform::Peaks => Some((3.2, 1.8)),
        Waveform::Fins => Some((8.3, 3.2)),
        _ => None,
    }
}

impl CanvasState {
    pub(super) fn draw_waveform(&self, bounds: NSRect) {
        let mid = bounds.origin.y + bounds.size.height * 0.5;
        let left = bounds.origin.x + 4.;
        let width = bounds.size.width - 8.;
        if width < 1. {
            return;
        }
        let wave = self.appearance.waveform;
        // Pitch and stroke weight in points. One path per color, independent
        // of the number of columns and of the display refresh rate.
        if let Some((pitch, weight)) = columns(wave) {
            self.draw_columns(left, width, mid, pitch, weight);
        } else {
            self.draw_traces(left, width, mid);
        }
    }

    fn draw_columns(&self, left: f64, width: f64, mid: f64, pitch: f64, weight: f64) {
        let waveform = self.appearance.waveform;
        let steps = 2 * ((width / (2. * pitch)).round() as usize).max(1);
        let main = NSBezierPath::bezierPath();
        let accent = NSBezierPath::bezierPath();
        let segment = |path: &NSBezierPath, a, b| {
            path.moveToPoint(a);
            path.lineToPoint(b);
        };
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let age = if matches!(
                waveform,
                Waveform::Flare | Waveform::Radar | Waveform::Bloom
            ) {
                (t - 0.5).abs() * 1.1
            } else {
                (1. - t) * 0.78
            };
            let x = left + t * width;
            let at = |y| NSPoint::new(x, mid + y);
            let level = self.meter.at(age);
            let taper = 0.53 + 0.47 * (PI * t).sin();
            let h = 0.9 + 10.6 * level * taper;
            match waveform {
                Waveform::Prism => {
                    let (hi, lo) = self.meter.peaks(age);
                    for (path, peak, sign) in [(&main, hi, 1.), (&accent, lo, -1.)] {
                        path.moveToPoint(NSPoint::new(x - 3.5, mid));
                        path.lineToPoint(at(sign * (1.1 + 12. * peak * taper)));
                        path.lineToPoint(NSPoint::new(x + 3.5, mid));
                        path.closePath();
                    }
                }
                Waveform::Bloom => {
                    // Pairs of curved leaves share a spine. The previous
                    // syllable opens the lower half slightly later.
                    if i == steps {
                        continue;
                    }
                    let dx = width / steps as f64;
                    let tip = NSPoint::new(x + dx, mid);
                    let lower = 1. + 12. * taper * self.meter.at(age + 0.045);
                    for (path, y) in [(&main, mid + h * 1.3), (&accent, mid - lower)] {
                        path.moveToPoint(at(0.));
                        let bend = if t < 0.5 { 0.12 } else { 0.88 };
                        path.curveToPoint_controlPoint1_controlPoint2(
                            tip,
                            NSPoint::new(x + dx * bend, y),
                            NSPoint::new(x + dx * 0.5, y),
                        );
                        path.closePath();
                    }
                }
                Waveform::Harp => {
                    let y = 6. * self.meter.trace(age, 0.05);
                    let span = 0.8 + 6. * level;
                    segment(&main, at(y), at(y + span));
                    segment(&accent, at(y - span), at(y));
                }
                Waveform::Radar => {
                    segment(&main, at(1.7), at(1.7 + h));
                    segment(
                        &accent,
                        at(-1.7),
                        at(-1.7 - 11. * taper * self.meter.at(age + 0.05)),
                    );
                }
                Waveform::Rails => {
                    for (path, y) in [(&main, h), (&accent, -h)] {
                        segment(
                            path,
                            NSPoint::new(x - 2., mid + y),
                            NSPoint::new(x + 2., mid + y),
                        );
                    }
                }
                Waveform::Steps => {
                    let extent = 1.3 + 12. * level;
                    for step in -3i32..=3 {
                        let y = f64::from(step) * 4.;
                        let half = (extent + 1.5 - y.abs()).clamp(0., 1.35);
                        if half > 0. {
                            let path = if step.abs() == 3 { &accent } else { &main };
                            segment(path, at(y - half), at(y + half));
                        }
                    }
                }
                Waveform::Peaks => {
                    let (hi, lo) = self.meter.peaks(age);
                    segment(&main, at(0.), at(1. + hi * 12.));
                    segment(&accent, at(0.), at(-1. - lo * 12.));
                }
                Waveform::Fins => {
                    let bottom = mid - 6.;
                    let y = 1.8 + level * 16.;
                    let start = NSPoint::new(x - 2., bottom);
                    let tip = NSPoint::new(x - 2. + y * 0.28, bottom + y);
                    segment(&main, start, tip);
                    let cap = 3. * level;
                    segment(&accent, NSPoint::new(tip.x - cap * 0.28, tip.y - cap), tip);
                }
                Waveform::Flare => {
                    segment(&main, at(-h), at(h));
                    if h > 1. {
                        segment(&accent, at(h * 0.54), at(h));
                    }
                }
                Waveform::Levels => {
                    let h = 1. + 11. * level;
                    segment(&main, at(-h), at(h));
                    if h > 5. {
                        segment(&accent, at(5.), at(h));
                    }
                }
                Waveform::Bars | Waveform::Fine => segment(&main, at(-h), at(h)),
                _ => unreachable!("Curves use the shared trace renderer"),
            }
        }
        for (path, color) in [(main, &self.style.wave), (accent, &self.style.echo)] {
            if path.isEmpty() {
                continue;
            }
            if matches!(waveform, Waveform::Prism | Waveform::Bloom) {
                color.setFill();
                path.fill();
                continue;
            }
            if matches!(
                waveform,
                Waveform::Bars
                    | Waveform::Flare
                    | Waveform::Fine
                    | Waveform::Radar
                    | Waveform::Rails
            ) {
                path.setLineCapStyle(NSLineCapStyle::Round);
            }
            color.setStroke();
            path.setLineWidth(weight);
            path.stroke();
        }
    }

    fn draw_traces(&self, left: f64, width: f64, mid: f64) {
        let wave = self.appearance.waveform;
        let style = &self.style;
        let (front, back) = traces(&self.meter, wave);
        let path = NSBezierPath::bezierPath();
        path.setLineCapStyle(NSLineCapStyle::Round);
        path.setLineJoinStyle(NSLineJoinStyle::Round);
        let baseline = if matches!(wave, Waveform::Ridge | Waveform::Delta) {
            mid - 7.
        } else {
            mid
        };
        let contour = |values: &Trace, reverse: bool| {
            let mut points: [NSPoint; N] = std::array::from_fn(|i| {
                let j = if reverse { N - 1 - i } else { i };
                let t = j as f64 / (N - 1) as f64;
                NSPoint::new(left + width * t, baseline + 13. * values[j])
            });
            // SAFETY: The points stay initialized for the synchronous append.
            unsafe {
                path.appendBezierPathWithPoints_count(points.as_mut_ptr(), N as isize);
            }
        };
        let line = |values: &Trace, color: &NSColor, weight| {
            contour(values, false);
            color.setStroke();
            path.setLineWidth(weight);
            path.stroke();
            path.removeAllPoints();
        };
        let fill = |a: &Trace, b: &Trace, color: &NSColor| {
            contour(a, false);
            contour(b, true);
            path.closePath();
            color.setFill();
            path.fill();
            path.removeAllPoints();
        };
        let axis = [0.; N];
        match wave {
            Waveform::Veil => {
                for (values, ink) in [(&back, &style.echo), (&front, &style.wave)] {
                    fill(values, &axis, &ink.colorWithAlphaComponent(0.32));
                    line(values, ink, 1.4);
                }
            }
            Waveform::Braid => {
                let center = std::array::from_fn(|i| (front[i] + back[i]) * 0.5);
                line(&center, &style.ink, 0.8);
                line(&back, &style.echo, 2.6);
                line(&front, &style.wave, 2.6);
            }
            Waveform::Canyon => {
                let rim = std::array::from_fn(|i| (PI * i as f64 / (N - 1) as f64).sin());
                fill(&rim, &front, &style.tint);
                fill(&back, &rim.map(|v| -v), &style.tint);
                line(&front, &style.wave, 1.5);
                line(&back, &style.echo, 1.5);
            }
            Waveform::Swell => {
                fill(&front, &back, &style.tint);
                line(&back, &style.echo, 1.);
                line(&front, &style.wave, 2.4);
            }
            Waveform::Delta => {
                fill(&front, &axis, &style.tint);
                line(&front, &style.wave, 1.9);
            }
            Waveform::Echo => {
                line(&back, &style.echo, 1.3);
                line(&front, &style.wave, 1.95);
            }
            Waveform::Current => {
                let middle = std::array::from_fn(|i| (front[i] + back[i]) * 0.58);
                line(&back, &style.tint, 1.45);
                line(&middle, &style.echo, 1.2);
                line(&front, &style.wave, 1.6);
            }
            Waveform::Flow => {
                fill(&front, &back, &style.tint);
                line(&back, &style.echo, 1.85);
                line(&front, &style.wave, 1.85);
            }
            Waveform::Silk => {
                fill(&front, &back, &style.wave);
                line(&axis, &style.wave, 1.25);
            }
            Waveform::Scope => line(&front, &style.wave, 1.35),
            Waveform::Outline => {
                line(&front, &style.wave, 1.7);
                line(&back, &style.echo, 1.7);
            }
            Waveform::Ridge => {
                fill(&front, &axis, &style.tint);
                line(&front, &style.wave, 1.8);
                line(&axis, &style.echo, 1.);
            }
            Waveform::Plume | Waveform::Facets => {
                fill(&front, &axis, &style.wave);
                fill(&back, &axis, &style.echo);
                line(&axis, &style.wave, 1.);
                if wave == Waveform::Plume {
                    line(&std::array::from_fn(|i| front[i] * 0.66), &style.ink, 0.8);
                }
            }
            Waveform::Strings => {
                for k in 0..5 {
                    let t = f64::from(k) / 4.;
                    let strand = std::array::from_fn(|i| front[i] * t + back[i] * (1. - t));
                    line(
                        &strand,
                        if k <= 1 { &style.echo } else { &style.wave },
                        0.95,
                    );
                }
            }
            Waveform::Fold => {
                fill(&front, &front.map(|v| -v), &style.tint);
                line(&back, &style.wave, 1.6);
            }
            Waveform::Brush => {
                fill(&front, &back, &style.wave);
                line(&front, &style.echo, 1.15);
            }
            Waveform::Cascade => {
                let distant = std::array::from_fn(|i| back[i] - 0.09);
                let middle = std::array::from_fn(|i| (front[i] + back[i]) * 0.47 - 0.47);
                let near = front.map(|v| v - 0.86);
                line(&distant, &style.tint, 1.6);
                line(&middle, &style.echo, 1.4);
                line(&near, &style.wave, 1.9);
            }
            _ => unreachable!("Column meters are drawn directly"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::VoiceBin;

    #[test]
    fn continuous_traces_respond_to_speech_and_settle_during_silence() {
        let mut meter = meter::Meter::default();
        let mut voice = VoiceFrame {
            count: 2,
            ..VoiceFrame::default()
        };
        voice.bins[0] = VoiceBin {
            rms: 0.08,
            high: 0.14,
            low: 0.09,
        };
        for _ in 0..12 {
            meter.advance(0.01, &voice);
        }
        let quiet = VoiceFrame {
            count: 2,
            ..VoiceFrame::default()
        };
        for _ in 0..18 {
            meter.advance(0.01, &quiet);
        }
        for &wave in Waveform::ALL {
            if columns(wave).is_some() {
                continue;
            }
            let baseline = traces(&meter::Meter::default(), wave);
            let (front, back) = traces(&meter, wave);
            assert_ne!((front, back), baseline, "{wave:?} ignored speech");
            for trace in [front, back] {
                assert_eq!(trace[0], 0.);
                assert_eq!(trace[N - 1], 0.);
                assert!(trace.iter().all(|y| y.is_finite() && y.abs() <= 1.5));
            }
        }
        for _ in 0..300 {
            meter.advance(0.01, &quiet);
        }
        for &wave in Waveform::ALL {
            if columns(wave).is_some() {
                continue;
            }
            let (front, back) = traces(&meter, wave);
            let (a, b) = traces(&meter::Meter::default(), wave);
            assert!(
                front
                    .iter()
                    .chain(&back)
                    .zip(a.iter().chain(&b))
                    .all(|(v, base)| (v - base).abs() < 0.001),
                "{wave:?} did not settle"
            );
        }
    }
}
