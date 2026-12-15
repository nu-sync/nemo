//! Filled shapes that widen, stack and fold with loudness.
use super::{pen::*, *};

const FLOOR: f64 = -12.5;

pub(super) fn draw(p: &mut Pen, wave: Waveform) {
    let axis = [0.; N];
    match wave {
        Waveform::Silk => {
            let high = p.sample(Scroll, 2, &|m, age| m.peaks(age).0);
            let low = p.sample(Scroll, 2, &|m, age| -m.peaks(age).1);
            p.fill(WAVE, &high, &low);
            p.curve(WAVE, 1.25, &axis);
        }
        Waveform::Ridge => {
            let y = p.sample(Scroll, 4, &|m, age| {
                let (high, low) = m.peaks(age);
                1.5 * (0.38 * m.at(age) + 0.62 * high.max(low))
            });
            let (y, ground) = (y.map(|y| y - 7.), [-7.; N]);
            p.fill(TINT, &y, &ground);
            p.curve(WAVE, 1.8, &y);
            p.curve(ECHO, 1., &ground);
        }
        Waveform::Plume => {
            const PACE: f64 = 1.18 / 1.2;
            let top = p.sample(Center, 9, &|m, age| m.at(age * PACE));
            let bottom = p.sample(Center, 9, &|m, age| -0.86 * m.at(age * PACE + 0.034));
            p.fill(WAVE, &top, &axis);
            p.fill(ECHO, &bottom, &axis);
            p.curve(WAVE, 1., &axis);
            p.curve(TEXT, 0.8, &top.map(|y| y * 0.66));
        }
        Waveform::Fold => {
            let edge = p.loudness(0., 2);
            let crease = p.sample(Scroll, 2, &|m, age| m.trace(age, 0.012) * m.at(age));
            p.fill(TINT, &edge, &edge.map(|y| -y));
            p.curve(WAVE, 1.6, &crease);
        }
        Waveform::Facets => {
            // Straight lines between audio samples, on a fixed horizontal grid.
            let facet = |side: fn((f64, f64)) -> f64| {
                p.sample(Scroll, 0, &|m, age| {
                    let step = age / 0.03;
                    let start = step.floor() * 0.03;
                    let (a, b) = (side(m.peaks(start)), side(m.peaks(start + 0.03)));
                    a + (b - a) * step.fract()
                })
            };
            let (high, low) = (facet(|peaks| peaks.0), facet(|peaks| -peaks.1));
            p.fill(WAVE, &high, &axis);
            p.fill(ECHO, &low, &axis);
            p.curve(WAVE, 1., &axis);
        }
        Waveform::Brush => {
            let edge = |side: f64| {
                p.sample(Scroll, 9, &|m, age| {
                    m.trace(age, 0.05) * 0.64 + side * (0.055 + 0.3 * m.at(age))
                })
            };
            let (top, bottom) = (edge(1.), edge(-1.));
            p.fill(WAVE, &top, &bottom);
            p.curve(ECHO, 1.15, &top);
        }
        Waveform::Veil => {
            let back = p.voice(0.083, 0.068, 9).map(|y| y * 0.8);
            let front = p.voice(0., 0.075, 9);
            for (ink, y) in [(ECHO, &back), (WAVE, &front)] {
                p.fill(ink.fade(0.32), y, &axis);
                p.curve(ink, 1.4, y);
            }
        }
        Waveform::Canyon => {
            let wall = |side: f64| {
                p.sample(Scroll, 9, &|m, age| {
                    m.trace(age, 0.045) * 0.32 + side * 0.55 * m.at(age)
                })
            };
            let (top, bottom) = (wall(1.), wall(-1.));
            let rim: Trace =
                std::array::from_fn(|i| REACH * (PI * i as f64 / (N - 1) as f64).sin());
            p.fill(TINT, &rim, &top);
            p.fill(TINT, &bottom, &rim.map(|y| -y));
            p.curve(WAVE, 1.5, &top);
            p.curve(ECHO, 1.5, &bottom);
        }
        Waveform::Swell => {
            let front = p.sample(Center, 9, &|m, age| m.trace(age, 0.07));
            let back = front.map(|y| -y * 0.55);
            p.fill(TINT, &front, &back);
            p.curve(ECHO, 1., &back);
            p.curve(WAVE, 2.4, &front);
        }
        Waveform::Delta => {
            let y = p.sample(Scroll, 0, &|m, age| {
                let (high, low) = m.peaks((age / 0.045).floor() * 0.045);
                1.4 * high.max(low)
            });
            let y = y.map(|y| y - 7.);
            p.fill(TINT, &y, &[-7.; N]);
            p.curve(WAVE, 1.9, &y);
        }
        Waveform::Dunes => {
            let floor = [FLOOR; N];
            for (ink, delay, lift, gain) in [
                (ECHO.fade(0.3), 0.12, 7., 1.25),
                (ECHO.fade(0.68), 0.06, 3.5, 1.05),
                (WAVE, 0., 1.2, 0.8),
            ] {
                let y = p.loudness(delay, 12);
                let y = std::array::from_fn(|i| {
                    let t = i as f64 / (N - 1) as f64;
                    FLOOR + lift * taper(t) + y[i] * gain
                });
                p.fill(ink, &y, &floor);
            }
        }
        Waveform::Lantern => {
            let glow = p.sample(Center, 14, &|m, age| m.at(age * 0.8 + 0.05));
            let y = p.sample(Center, 5, &|m, age| m.at(age));
            for (ink, y, scale) in [(TINT, &glow, 1.), (WAVE, &y, 0.66), (TEXT, &y, 0.2)] {
                let y = y.map(|y| 0.7 + y * scale);
                p.fill(ink, &y, &y.map(|y| -y));
            }
        }
        Waveform::Ocean => {
            let floor = [FLOOR; N];
            let back = p.voice(0.05, 0.09, 16).map(|y| 1.5 + y * 0.7);
            let front = p.voice(0., 0.07, 12).map(|y| -3. + y * 0.72);
            p.fill(TINT, &back, &floor);
            p.fill(WAVE.fade(0.5), &front, &floor);
            p.curve(WAVE, 1.7, &front);
        }
        Waveform::Drape => {
            let top = [12.6; N];
            let y = p.loudness(0., 9).map(|y| 9.6 - y * 1.7);
            p.fill(TINT, &top, &y);
            p.curve(WAVE, 2., &y);
            p.curve(ECHO, 1.4, &top);
        }
        Waveform::Shadow => {
            // A small delay slides the shadow to the right.
            let back = p.loudness(0.0085, 4).map(|y| y * 0.8);
            let front = p.loudness(0., 4).map(|y| 0.5 + y * 0.8);
            p.fill(
                ECHO.fade(0.6),
                &back.map(|y| y - 3.),
                &back.map(|y| -y - 3.),
            );
            p.fill(WAVE, &front.map(|y| y + 1.2), &front.map(|y| 1.2 - y));
        }
        Waveform::Agate => {
            // Uneven layers of stone part with loudness and bend with the voice.
            let loud = p.loudness(0., 12);
            let bend = p.voice(0., 0.08, 16);
            let seam = |y: f64| -> Trace {
                std::array::from_fn(|i| y * (0.42 + 0.052 * loud[i]) + bend[i] * 0.2)
            };
            for (ink, from, to) in [
                (TINT, -10.5, -6.5),
                (ECHO, -6.5, -3.),
                (WAVE, -3., 2.6),
                (TEXT.fade(0.85), 2.6, 4.6),
                (ECHO.fade(0.6), 4.6, 10.5),
            ] {
                p.fill(ink, &seam(from), &seam(to));
            }
        }
        Waveform::Terrace => p.cells(Scroll, 15., &|p, m| {
            let h = 0.7 + 12.5 * m.level;
            p.block(TINT, m.x, -h, h, m.w + 0.4);
            p.block(WAVE, m.x, -h * 0.56, h * 0.56, m.w + 0.4);
        }),
        Waveform::Twist => {
            let half = 20.;
            let turns = (p.width / half).round().max(1.);
            let y = p.loudness(0., 7).map(|y| 1. + y * 0.95);
            let y = p.swing(&y, 2. * p.width / turns, 0.);
            let back = y.map(|y| -y);
            p.cells(Scroll, half, &|p, m| {
                p.slice(either(m.even()), &y, &back, m)
            });
        }
        Waveform::Vapor => {
            for k in (0..4).rev() {
                // Older layers take the second color. Overlaps deepen both.
                let age = f64::from(k);
                let y = p
                    .loudness(0.045 * age, 8)
                    .map(|y| 0.5 + y * (1. - 0.07 * age));
                p.fill(either(k < 2).fade(0.34), &y, &y.map(|y| -y));
            }
        }
        Waveform::Lens => {
            for (ink, age, reach) in [(TINT, 0.12, 1.), (ECHO, 0.06, 0.72), (WAVE, 0., 0.42)] {
                let h = 1. + 12. * p.meter.at(age);
                let y: Trace = std::array::from_fn(|i| {
                    let t = (i as f64 / (N - 1) as f64 - 0.5) / reach + 0.5;
                    h * (PI * t.clamp(0., 1.)).sin().powf(1.3)
                });
                p.fill(ink, &y, &y.map(|y| -y));
            }
        }
        Waveform::Summit => {
            let floor = [FLOOR; N];
            let y = p.sample(Center, 4, &|m, age| m.at(age));
            let y = y.map(|y| FLOOR + 1. + y * 1.8);
            p.fill(ECHO, &y, &floor);
            let snow = y.map(|y| y.min(1.5));
            p.fill(WAVE, &snow, &floor);
        }
        Waveform::Flame => {
            let y = p.loudness(0., 3);
            for (ink, gain, gap) in [(TINT, 1.9, 17.), (ECHO, 1.42, 12.4), (WAVE, 0.92, 9.2)] {
                // Still tongues of flame that only speech can raise.
                let tongues = std::array::from_fn(|i| {
                    let x = (p.width * i as f64 / (N - 1) as f64 / gap).fract();
                    let tip = (1. - (2. * x - 1.).abs()).powf(1.5);
                    FLOOR + 0.8 + y[i] * gain * (0.4 + 0.6 * tip)
                });
                p.fill(ink, &tongues, &[FLOOR; N]);
            }
        }
        Waveform::Pleat => {
            let y = p.loudness(0., 5).map(|y| 0.8 + y * 0.95);
            let back = y.map(|y| -y);
            p.fill(WAVE, &y, &back);
            p.cells(Scroll, 8., &|p, m| {
                if !m.even() {
                    p.slice(ECHO, &y, &back, m);
                }
            });
        }
        Waveform::Louver => {
            let y = p.loudness(0., 5).map(|y| 1. + y);
            for k in -3..=3 {
                let slat = f64::from(k) * 4.;
                let ink = either(k % 2 == 0);
                let mut start = None;
                for (i, &h) in y.iter().enumerate() {
                    let x = p.left + p.width * i as f64 / (N - 1) as f64;
                    if h > slat.abs() && i < N - 1 {
                        start.get_or_insert(x);
                    } else if let Some(from) = start.take() {
                        p.line(ink, 2.1, &[(from, slat), (x, slat)]);
                    }
                }
            }
        }
        Waveform::Hatch => {
            let y = p.loudness(0., 6).map(|y| 0.5 + y * 0.94);
            p.columns(Scroll, 4.4, &|p, m| {
                let lean = at(&y, m.t) * 0.5 / p.width;
                let end = |side: f64| {
                    let t = (m.t + side * lean).clamp(0., 1.);
                    (p.left + p.width * t, side * at(&y, t))
                };
                p.line(ECHO, 1.2, &[end(-1.), end(1.)]);
            });
            p.curve(WAVE, 1.6, &y);
            p.curve(WAVE, 1.6, &y.map(|y| -y));
        }
        Waveform::Ombre => {
            let y = p.loudness(0., 4).map(|y| 0.7 + y * 0.98);
            p.blend(ECHO, WAVE, &y, &y.map(|y| -y));
        }
        Waveform::Mirror => {
            let y = p.loudness(0., 4);
            let top = y.map(|y| 0.9 + y * 0.98);
            p.fill(TINT, &[-1.6; N], &y.map(|y| -2.2 - y * 0.82));
            p.fill(WAVE, &top, &[0.; N]);
        }
        Waveform::Cloud => {
            p.cells(Scroll, 9., &|p, m| {
                let r = 2.4 + 7.4 * m.level * (0.7 + 0.3 * m.scatter(1));
                p.puff(TINT, m.x, -7. + r * 0.7, r + 1.4);
            });
            p.cells(Scroll, 8., &|p, m| {
                let r = 2.2 + 7.8 * m.level * (0.6 + 0.4 * m.scatter(0));
                p.dot(WAVE, m.x, -8.6 + r * 0.7, r);
            });
        }
        Waveform::Banner => {
            let y = p.voice(0., 0.07, 14).map(|y| y * 0.56);
            let (top, bottom) = (y.map(|y| y + 5.6), y.map(|y| y - 5.6));
            p.fill(WAVE, &top, &bottom);
            p.cells(Scroll, 11., &|p, m| {
                if !m.even() {
                    p.slice(ECHO, &top, &bottom, m);
                }
            });
        }
        Waveform::Geode => {
            let nodes = p.points(17., &|m| 0.8 + 12.8 * m.level);
            let inks = [WAVE, TINT, ECHO, WAVE.fade(0.62)];
            for (k, pair) in nodes.windows(2).enumerate() {
                let [(x0, a), (x1, b)] = [pair[0], pair[1]];
                for (j, sign) in [(0, 1.), (2, -1.)] {
                    p.poly(inks[(k + j) % 4], &[(x0, 0.), (x0, a * sign), (x1, 0.)]);
                    let outer = [(x0, a * sign), (x1, b * sign), (x1, 0.)];
                    p.poly(inks[(k + j + 1) % 4], &outer);
                }
            }
        }
        _ => unreachable!("{wave:?} is not a ribbon"),
    }
}
