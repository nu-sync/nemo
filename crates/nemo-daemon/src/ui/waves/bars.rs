//! Columns that rise, hang, split or lean with loudness.
use super::{pen::*, *};

const FLOOR: f64 = -12.5;

pub(super) fn draw(p: &mut Pen, wave: Waveform) {
    let h = |m: Mark| 0.9 + 10.6 * m.level;
    match wave {
        Waveform::Fine => p.columns(Scroll, 4.2, &|p, m| {
            p.line(WAVE, 1.8, &[(m.x, -h(m)), (m.x, h(m))]);
        }),
        Waveform::Bars => p.columns(Scroll, 8.5, &|p, m| {
            p.line(WAVE, 3.8, &[(m.x, -h(m)), (m.x, h(m))]);
        }),
        Waveform::Flare => p.columns(Center, 6.2, &|p, m| {
            let h = h(m);
            p.line(WAVE, 3.8, &[(m.x, -h), (m.x, h)]);
            if h > 1. {
                p.line(ECHO, 3.8, &[(m.x, h * 0.54), (m.x, h)]);
            }
        }),
        Waveform::Peaks => p.columns(Scroll, 3.2, &|p, m| {
            let (high, low) = p.meter.peaks(m.age);
            p.corners(WAVE, 1.8, &[(m.x, 0.), (m.x, 1. + high * 12.)]);
            p.corners(ECHO, 1.8, &[(m.x, 0.), (m.x, -1. - low * 12.)]);
        }),
        Waveform::Fins => p.columns(Scroll, 8.3, &|p, m| {
            let level = p.meter.at(m.age);
            // The last blade leans past the end of the lane, but only so far.
            let (height, cap) = ((1.8 + level * 16.).min(15.7), 3. * level);
            let blade = |y: f64| (m.x - 2. + y * 0.28, y - 6.);
            p.corners(WAVE, 3.2, &[blade(0.), blade(height)]);
            p.corners(ECHO, 3.2, &[blade(height - cap), blade(height)]);
        }),
        Waveform::Harp => p.columns(Scroll, 3.4, &|p, m| {
            let y = 6. * p.meter.trace(m.age, 0.05);
            let span = 0.8 + 6. * p.meter.at(m.age);
            p.corners(WAVE, 1.3, &[(m.x, y), (m.x, y + span)]);
            p.corners(ECHO, 1.3, &[(m.x, y - span), (m.x, y)]);
        }),
        Waveform::Radar => p.columns(Center, 6., &|p, m| {
            let late = 11. * m.ease * p.meter.at(m.age + 0.05);
            p.line(WAVE, 2.7, &[(m.x, 1.7), (m.x, 1.7 + h(m))]);
            p.line(ECHO, 2.7, &[(m.x, -1.7), (m.x, -1.7 - late)]);
        }),
        Waveform::Equalizer => p.cells(Scroll, 8., &|p, m| {
            // Neighbors hear different moments, so bars jump in place.
            let age = 0.2 * m.scatter(0);
            let shape = 0.5 + 0.5 * m.scatter(1);
            let h = |age: f64| FLOOR + 1.6 + 23. * shape * p.meter.at(age);
            let peak = (0..8).map(|k| h(age + 0.03 * f64::from(k)) - 0.5 * f64::from(k));
            let peak = peak.fold(FLOOR + 3., f64::max);
            p.block(WAVE, m.x, FLOOR, h(age), m.w - 1.8);
            p.block(ECHO, m.x, peak + 0.6, peak + 2.2, m.w - 1.8);
        }),
        Waveform::Icicles => p.cells(Scroll, 6.6, &|p, m| {
            let top = 12.6;
            let length = 2.4 + 22.6 * m.level * (0.5 + 0.5 * m.scatter(0));
            let half = m.w * (0.36 + 0.14 * m.scatter(1));
            let spike = [(m.x - half, top), (m.x + half, top), (m.x, top - length)];
            p.poly(either(m.i % 3 != 1), &spike);
        }),
        Waveform::Piano => {
            p.cells(Scroll, 8.4, &|p, m| {
                let h = 13. + 11.6 * m.level;
                p.tile(WAVE, m.x, 12.5 - h * 0.5, (m.w - 1.2, h), 1.6);
            });
            p.cells(Scroll, 8.4, &|p, m| {
                // Black keys sit between white keys in groups of two and three.
                if !matches!(m.i % 7, 2 | 6) && m.t + m.w / p.width < 1. {
                    let h = 7. + 7.4 * m.level;
                    p.tile(ECHO, m.x + m.w * 0.5, 12.5 - h * 0.5, (4.6, h), 1.);
                }
            });
        }
        Waveform::Triad => p.cells(Scroll, 13.5, &|p, m| {
            let h = 1.2 + 11.8 * m.level;
            p.bar(WAVE, m.x, -h, h, 2.8);
            for side in [-3.8, 3.8] {
                p.bar(ECHO, m.x + side, -h * 0.5, h * 0.5, 2.8);
            }
        }),
        Waveform::Barcode => p.cells(Scroll, 4.6, &|p, m| {
            let w = 0.9 + 2.9 * m.scatter(0).powi(2);
            let h = 2. + 10.8 * m.level.sqrt();
            p.block(either(m.i % 4 != 2), m.x, -h, h, w);
        }),
        Waveform::Slats => p.cells(Scroll, 7.4, &|p, m| {
            p.block(WAVE, m.x, -11.5, 11.5, 0.9 + (m.w - 1.9) * m.level);
        }),
        Waveform::Stack => p.cells(Scroll, 9., &|p, m| {
            let w = m.w - 2.6;
            let mut y = FLOOR;
            for (ink, share) in [(WAVE, 11.4), (ECHO, 7.4), (TEXT.fade(0.8), 4.6)] {
                let h = 0.6 + share * m.level;
                p.block(ink, m.x, y, y + h, w);
                y += h + 0.9;
            }
        }),
        Waveform::Hollow => p.cells(Scroll, 9.6, &|p, m| {
            let half = 2.2 + 10.4 * m.level;
            p.tube(either(m.even()), 1.6, m.x, half, m.w - 3.8);
        }),
        Waveform::Tubes => p.cells(Scroll, 9., &|p, m| {
            let w = m.w - 3.;
            p.bar(ECHO.fade(0.26), m.x, -12.5, 12.5, w);
            p.bar(WAVE, m.x, -12.5, -12.5 + w + (25. - w) * m.level, w);
        }),
        Waveform::Candles => p.cells(Scroll, 8.4, &|p, m| {
            let price = |age: f64| -9. + 19.5 * p.meter.at(age);
            let (open, close) = (price(m.age + 0.05), price(m.age));
            let (high, low) = p.meter.peaks(m.age);
            let (bottom, top) = (open.min(close), open.max(close));
            let ink = either(close >= open);
            let wick = [
                (m.x, (bottom - 1. - 3. * low).max(FLOOR)),
                (m.x, (top + 1. + 3. * high).min(-FLOOR)),
            ];
            p.line(ink, 1.1, &wick);
            p.tile(
                ink,
                m.x,
                (bottom + top) * 0.5,
                (4.8, (top - bottom).max(1.8)),
                0.8,
            );
        }),
        Waveform::Gauge => {
            let center = p.left + p.width * 0.5;
            for (ink, y, age) in [(ECHO, 8.4, 0.09), (WAVE, 0., 0.), (ECHO, -8.4, 0.09)] {
                let level = p.meter.at(age) * if y == 0. { 1. } else { 0.78 };
                p.bar(TINT, center, y - 2.6, y + 2.6, p.width);
                p.bar(ink, center, y - 2.6, y + 2.6, 5.2 + (p.width - 5.2) * level);
            }
        }
        Waveform::Barbell => p.cells(Scroll, 8.6, &|p, m| {
            let h = 1.4 + 9.6 * m.level;
            p.line(ECHO, 1.5, &[(m.x, -h), (m.x, h)]);
            let r = 1.5 + 1.1 * m.level;
            p.dot(WAVE, m.x, h, r);
            p.dot(WAVE, m.x, -h, r);
        }),
        Waveform::Pins => p.cells(Scroll, 8.6, &|p, m| {
            let y = FLOOR + 3. + 19.6 * m.level;
            p.line(ECHO, 1.5, &[(m.x, FLOOR), (m.x, y)]);
            p.dot(WAVE, m.x, y, 2.2 + 0.8 * m.level);
        }),
        Waveform::Fade => p.cells(Scroll, 6.2, &|p, m| {
            // Eight steps of opacity keep the number of fills small.
            let step = (m.t * 8.).floor() / 7.;
            let h = 1.4 + 11.6 * m.level;
            p.bar(WAVE.fade(0.16 + 0.84 * step * step), m.x, -h, h, m.w - 2.2);
        }),
        Waveform::Seesaw => {
            p.line(TINT, 1., &[(p.left, 0.), (p.left + p.width, 0.)]);
            p.cells(Scroll, 6., &|p, m| {
                let h = 2. + 11. * m.level;
                let (ink, side) = if m.even() { (WAVE, 1.) } else { (ECHO, -1.) };
                p.bar(ink, m.x, side * 0.6, side * h, m.w - 1.8);
            });
        }
        Waveform::Reeds => p.cells(Scroll, 4.6, &|p, m| {
            let h = 3. + 20.6 * m.level * (0.68 + 0.32 * m.scatter(0));
            let sway = 3.6 * p.meter.trace(m.age, 0.09) * (m.level * 2.).min(1.);
            let reed = [
                (m.x, FLOOR),
                (m.x, FLOOR + h * 0.4),
                (m.x + sway * 0.4, FLOOR + h * 0.7),
                (m.x + sway, FLOOR + h),
            ];
            p.bend(either(m.i % 3 != 1), 1.7, reed);
        }),
        Waveform::Skyline => p.cells(Scroll, 10., &|p, m| {
            let w = m.w * (0.72 + 0.28 * m.scatter(1));
            let top = FLOOR + 3. + 21.4 * m.level * (0.6 + 0.4 * m.scatter(0));
            p.block(ECHO, m.x, FLOOR, top, w);
            let mut y = FLOOR + 3.;
            while y < top - 2. {
                for side in [-1.9, 1.9] {
                    p.block(WAVE, m.x + side, y - 0.8, y + 0.8, 1.7);
                }
                y += 3.8;
            }
        }),
        Waveform::Pivot => p.cells(Scroll, 8.4, &|p, m| {
            let (sin, cos) = (PI * 0.5 * (1.25 * m.level).min(1.)).sin_cos();
            let length = 2.8 + 8.4 * m.level;
            let (dx, dy) = (length * cos, length * sin);
            p.line(either(m.even()), 2.3, &[(m.x - dx, -dy), (m.x + dx, dy)]);
        }),
        Waveform::Faders => p.cells(Scroll, 10.5, &|p, m| {
            let y = -9.6 + 19.6 * m.level;
            p.bar(ECHO.fade(0.3), m.x, -12.5, 12.5, 2.);
            p.bar(ECHO, m.x, -12.5, y, 2.);
            p.tile(WAVE, m.x, y, (7.4, 4.6), 1.6);
        }),
        Waveform::Heat => p.cells(Scroll, 4.6, &|p, m| {
            // Ten steps of warmth keep the number of fills small.
            let warmth = (m.level * 12.).round().min(10.) / 10.;
            let ink = either(warmth > 0.45).fade(0.14 + 0.86 * warmth);
            p.tile(ink, m.x, 0., (m.w - 0.8, 22.), 1.2);
        }),
        Waveform::Wedge => {
            let level = 0.03 + p.meter.at(0.);
            let trail = 0.03 + p.meter.at(0.12);
            p.cells(Scroll, 6.6, &|p, m| {
                let ink = match m.t {
                    t if t < level => WAVE,
                    t if t < trail => ECHO,
                    _ => ECHO.fade(0.24),
                };
                p.bar(ink, m.x, FLOOR, FLOOR + 4. + 21. * m.t, m.w - 2.4);
            });
        }
        Waveform::Tally => p.cells(Scroll, 21., &|p, m| {
            let h = 1.6 + 10. * m.level;
            for k in 0..4 {
                let x = m.x + (f64::from(k) - 1.5) * 4.2;
                p.line(WAVE, 1.8, &[(x, -h), (x, h)]);
            }
            p.line(ECHO, 1.8, &[(m.x - 8.6, -h * 0.62), (m.x + 8.6, h * 0.62)]);
        }),
        Waveform::Levels => p.columns(Scroll, 6.2, &|p, m| {
            let h = 1. + 11. * p.meter.at(m.age);
            p.corners(WAVE, 2.8, &[(m.x, -h), (m.x, h)]);
            if h > 5. {
                p.corners(ECHO, 2.8, &[(m.x, 5.), (m.x, h)]);
            }
        }),
        _ => unreachable!("{wave:?} is not made of bars"),
    }
}
