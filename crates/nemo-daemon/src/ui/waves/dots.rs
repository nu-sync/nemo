//! Small repeated marks that grow, light up or scatter with loudness.
use super::{pen::*, *};

const FLOOR: f64 = -12.5;

pub(super) fn draw(p: &mut Pen, wave: Waveform) {
    match wave {
        Waveform::Steps => p.columns(Scroll, 6.4, &|p, m| {
            let extent = 1.3 + 12. * p.meter.at(m.age);
            for step in -3i32..=3 {
                let y = f64::from(step) * 4.;
                let half = (extent + 1.5 - y.abs()).clamp(0., 1.35);
                if half > 0. {
                    p.block(either(step.abs() != 3), m.x, y - half, y + half, 4.2);
                }
            }
        }),
        Waveform::Rails => p.columns(Scroll, 7.5, &|p, m| {
            let h = 0.9 + 10.6 * m.level;
            p.line(WAVE, 2.3, &[(m.x - 2., h), (m.x + 2., h)]);
            p.line(ECHO, 2.3, &[(m.x - 2., -h), (m.x + 2., -h)]);
        }),
        Waveform::Beads => {
            p.line(ECHO, 1.1, &[(p.left, 0.), (p.left + p.width, 0.)]);
            p.cells(Scroll, 12., &|p, m| {
                p.dot(WAVE, m.x, 0., 1.7 + 4.5 * m.level);
            });
        }
        Waveform::Buoys => {
            let y = p.voice(0., 0.06, 9).map(|y| y * 0.72);
            p.fill(TINT, &y, &[FLOOR; N]);
            p.cells(Scroll, 12., &|p, m| {
                p.dot(WAVE, m.x, at(&y, m.t) + 1.6, 3.1);
            });
        }
        Waveform::Halftone => p.cells(Scroll, 5., &|p, m| {
            for row in -2i32..=2 {
                let fade = 0.2 * f64::from(row.abs());
                let r = 0.5 + 2.1 * (1.35 * m.level - fade).clamp(0., 1.);
                p.dot(either(row.abs() < 2), m.x, f64::from(row) * 5.2, r);
            }
        }),
        Waveform::Matrix => p.cells(Scroll, 5.4, &|p, m| {
            let lit = 0.4 + 5.2 * m.level;
            for row in 0..5 {
                let ink = match f64::from(row) < lit {
                    true if row < 3 => WAVE,
                    true => ECHO,
                    false => ECHO.fade(0.22),
                };
                p.dot(ink, m.x, f64::from(row) * 5.4 - 10.8, 1.9);
            }
        }),
        Waveform::Checkers => p.cells(Scroll, 5.2, &|p, m| {
            let extent = 0.5 + 2.6 * m.level;
            for row in -2i32..=2 {
                let side = m.w * (extent - f64::from(row.abs())).clamp(0., 1.);
                let first = (m.i as i32 + row).rem_euclid(2) == 0;
                let y = f64::from(row) * m.w;
                if side > 0.2 {
                    let ink = if first { WAVE } else { TINT };
                    p.block(ink, m.x, y - side * 0.5, y + side * 0.5, side);
                }
            }
        }),
        Waveform::Confetti => p.cells(Scroll, 4., &|p, m| {
            const PAPER: [[f64; 2]; 4] = [[-1., -0.6], [1., -0.6], [1., 0.6], [-1., 0.6]];
            let y = (m.scatter(0) * 2. - 1.) * (1.6 + 10.6 * m.level);
            let size = 1.4 + 1.1 * m.scatter(1);
            let turn = 6.3 * m.scatter(2) + 3. * m.level;
            p.shard(either(m.i % 5 < 3), &PAPER, (m.x, y), (size, size), turn);
        }),
        Waveform::Bubbles => p.cells(Scroll, 7., &|p, m| {
            let r = 0.9 + 4.4 * m.level * (0.4 + 0.6 * m.scatter(1));
            let y = (m.scatter(0) * 2. - 1.) * (1.5 + 8. * m.level);
            p.ring(either(m.i % 3 != 0), 1.3, m.x, y, r, r);
        }),
        Waveform::Morse => p.cells(Scroll, 13., &|p, m| {
            let h = 3.4 + 5. * m.level;
            let w = h + (m.w - 1.6 - h) * (1.3 * m.level).min(1.);
            p.bar(either(m.i % 3 != 2), m.x, -h * 0.5, h * 0.5, w);
        }),
        Waveform::Discs => p.cells(Scroll, 8., &|p, m| {
            p.puff(either(m.even()).fade(0.6), m.x, 0., 1.4 + 9.6 * m.level);
        }),
        Waveform::Rings => p.cells(Scroll, 8.5, &|p, m| {
            let r = 1.2 + 10. * m.level;
            p.ring(either(m.even()), 1.4, m.x, 0., r, r);
        }),
        Waveform::Chain => p.cells(Scroll, 8., &|p, m| {
            if m.even() {
                p.ring(WAVE, 2., m.x, 0., m.w * 0.78, 2.4 + 6.4 * m.level);
            } else {
                p.line(ECHO, 2.6, &[(m.x - m.w * 0.5, 0.), (m.x + m.w * 0.5, 0.)]);
            }
        }),
        Waveform::Abacus => p.cells(Scroll, 10.5, &|p, m| {
            p.line(TINT, 1., &[(m.x, FLOOR), (m.x, -FLOOR)]);
            // Beads leave the floor one at a time and gather at the top.
            for k in 0..4 {
                let k = f64::from(k);
                let lift = (4.6 * m.level - (3. - k)).clamp(0., 1.);
                let y = -11. + 4.4 * k + 8.8 * lift;
                p.oval(either(k < 2.), m.x, y, 3.8, 2.);
            }
        }),
        Waveform::Braille => p.cells(Scroll, 13., &|p, m| {
            let raised = 0.4 + 6. * m.level;
            for k in 0..6 {
                // Each cell raises its six dots in a different order.
                let order = (k * 5 + m.i * 2) % 6;
                let up = (order as f64) < raised;
                let (column, row) = (k % 2, k / 2);
                let (x, y) = (column as f64 * 5.4 - 2.7, row as f64 * 6.6 - 6.6);
                let (ink, r) = if up { (WAVE, 2.2) } else { (TINT, 1.3) };
                p.dot(ink, m.x + x, y, r);
            }
        }),
        Waveform::Stipple => p.cells(Scroll, 3., &|p, m| {
            for k in 0..3 {
                let y = (m.scatter(k) * 2. - 1.) * (0.8 + 12. * m.level);
                p.dot(either(k < 2), m.x, y, 0.85);
            }
        }),
        Waveform::Runway => {
            let reach = 0.06 + 0.98 * p.meter.at(0.);
            let trail = 0.06 + 0.98 * p.meter.at(0.11);
            p.cells(Center, 7.4, &|p, m| {
                let d = (m.t - 0.5).abs() * 2.;
                let ink = match d {
                    d if d < reach => WAVE,
                    d if d < trail => ECHO,
                    _ => TINT,
                };
                p.bar(ink, m.x, -5.5, 5.5, 3.6);
            });
        }
        Waveform::Stereo => {
            // The loudest recent peak falls back over about 80 ms.
            let peak = |side: fn((f64, f64)) -> f64| {
                (0..8)
                    .map(f64::from)
                    .map(|k| side(p.meter.peaks(k * 0.01)) * (1. - 0.05 * k))
                    .fold(0.04, f64::max)
            };
            let (high, low) = (peak(|peaks| peaks.0), peak(|peaks| peaks.1));
            p.cells(Scroll, 5.4, &|p, m| {
                for (value, y) in [(high, 4.6), (low, -4.6)] {
                    let ink = match m.t < value {
                        true if m.t < 0.72 => WAVE,
                        true => ECHO,
                        false => ECHO.fade(0.22),
                    };
                    p.tile(ink, m.x, y, (3.6, 7.2), 1.);
                }
            });
        }
        Waveform::Necklace => {
            let sag: Trace = std::array::from_fn(|i| {
                10.5 - 15.5 * (PI * i as f64 / (N - 1) as f64).sin().powf(0.7)
            });
            p.curve(ECHO, 1.1, &sag);
            p.cells(Scroll, 11., &|p, m| {
                p.dot(WAVE, m.x, at(&sag, m.t), 1.5 + 4. * m.level);
            });
        }
        Waveform::Pebbles => p.cells(Scroll, 8.5, &|p, m| {
            let (rx, ry) = (0.36 + 0.14 * m.scatter(0), 0.62 + 0.38 * m.scatter(1));
            let y = 1.8 * (m.scatter(2) - 0.5);
            p.oval(
                either(m.i % 3 != 1),
                m.x,
                y,
                m.w * rx,
                1.6 + 9.6 * m.level * ry,
            );
        }),
        Waveform::Pianola => p.cells(Scroll, 7., &|p, m| {
            let key = (m.level * (0.6 + 0.5 * m.scatter(0)) * 7.).round().min(6.);
            let w = m.w * (0.8 + 0.9 * m.scatter(1));
            p.bar(
                either(m.i % 3 != 0),
                m.x,
                key * 4. - 13.4,
                key * 4. - 10.6,
                w,
            );
        }),
        Waveform::Zodiac => {
            let stars = p.points(13., &|m| (m.scatter(0) * 2. - 1.) * (2.4 + 9.6 * m.level));
            p.line(ECHO.fade(0.6), 1., &stars);
            for (i, &(x, y)) in stars.iter().enumerate() {
                p.dot(WAVE, x, y, if i % 3 == 0 { 2.9 } else { 1.8 });
            }
        }
        Waveform::Polka => p.cells(Scroll, 5.6, &|p, m| {
            let r = 0.9 + 2.9 * m.level;
            if m.even() {
                p.dot(WAVE, m.x, 0., r);
            } else {
                p.dot(ECHO, m.x, 8.4, r);
                p.dot(ECHO, m.x, -8.4, r);
            }
        }),
        Waveform::Fizz => p.cells(Scroll, 4.2, &|p, m| {
            for k in 0..2 {
                let rise = m.scatter(k);
                let y = -11.4 + 23.6 * m.level * rise;
                p.dot(either(k == 0), m.x, y, 2. - 1.15 * rise * m.level.sqrt());
            }
        }),
        Waveform::Meteors => p.cells(Scroll, 9., &|p, m| {
            let length = 1. + 5.4 * m.level;
            let y = (m.scatter(0) * 2. - 1.) * (2. + 7. * m.level);
            let (dx, dy) = (length * 0.82, length * 0.57);
            p.line(ECHO, 1.3, &[(m.x - dx, y + dy), (m.x + dx, y - dy)]);
            p.dot(WAVE, m.x + dx, y - dy, 1.4 + 0.9 * m.level);
        }),
        Waveform::Dice => p.cells(Scroll, 19., &|p, m| {
            let side = (m.w - 2.).min(17.);
            p.tile(TINT, m.x, 0., (side, side), 4.);
            let face = (1. + 6.2 * m.level).min(6.) as u8;
            let gap = side * 0.27;
            let pips: &[(f64, f64)] = match face {
                1 => &[(0., 0.)],
                2 => &[(-1., 1.), (1., -1.)],
                3 => &[(-1., 1.), (0., 0.), (1., -1.)],
                4 => &[(-1., 1.), (1., -1.), (1., 1.), (-1., -1.)],
                5 => &[(-1., 1.), (1., -1.), (0., 0.), (1., 1.), (-1., -1.)],
                _ => &[
                    (-1., 1.),
                    (1., -1.),
                    (1., 1.),
                    (-1., -1.),
                    (-1., 0.),
                    (1., 0.),
                ],
            };
            for (x, y) in pips {
                p.dot(WAVE, m.x + x * gap, y * gap, 1.9);
            }
        }),
        Waveform::Punch => {
            let mut holes = Vec::new();
            let count = (p.width / 13.).round().max(1.);
            for i in 0..count as usize {
                let t = (i as f64 + 0.5) / count;
                let level = p.meter.at((1. - t) * 0.74);
                holes.push((p.left + p.width * t, 0.9 + 4.6 * level));
            }
            p.tape(WAVE, 8., &holes);
        }
        Waveform::Pixels => {
            let y = p.voice(0., 0.05, 9).map(|y| y * 0.8);
            p.cells(Scroll, 3.4, &|p, m| {
                let snap = |t: f64| (at(&y, t) / m.w).round() * m.w;
                let (y, next) = (snap(m.t), snap(m.t + m.w / p.width));
                let (low, high) = (y.min(next), y.max(next));
                p.block(ECHO, m.x, low - m.w, low, m.w);
                p.block(WAVE, m.x, low, high + m.w, m.w);
            });
        }
        Waveform::Sequins => p.cells(Scroll, 5., &|p, m| {
            let rows: &[f64] = if m.even() {
                &[-5., 5.]
            } else {
                &[-10., 0., 10.]
            };
            // Discs rest small and flip early, so speech always looks brighter
            // than silence.
            let turn = (1. - 4. * m.level).clamp(-1., 1.);
            let ry = 2.4 + 1.9 * (2. * m.level).min(1.);
            let rx = (ry * turn.abs()).max(0.7);
            for &y in rows {
                p.oval(if turn > 0. { TINT } else { WAVE }, m.x, y, rx, ry);
            }
        }),
        Waveform::Cairn => p.cells(Scroll, 12.5, &|p, m| {
            let mut y = FLOOR;
            for i in 0..5_usize {
                let k = i as f64;
                let grown = (0.9 + 5. * m.level - k).clamp(0., 1.);
                let half = (2.9 - 0.32 * k) * grown;
                if half > 0.3 {
                    let lean = 1.4 * ((m.scatter(0) + k * 0.4).fract() - 0.5);
                    let rx = (m.w * 0.46 - 0.85 * k) * (0.5 + 0.5 * grown);
                    p.oval(either(i.is_multiple_of(2)), m.x + lean, y + half, rx, half);
                    y += 2. * half;
                }
            }
        }),
        _ => unreachable!("{wave:?} is not made of dots"),
    }
}
