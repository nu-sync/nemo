//! Strokes that bend, loop and split with the contour of speech.
use super::{pen::*, *};
use std::f64::consts::TAU;

pub(super) fn draw(p: &mut Pen, wave: Waveform) {
    match wave {
        Waveform::Flow => {
            let front = p.voice(0., 0.044, 9);
            let back = p.voice(0.038, 0.034, 9).map(|y| -y * 0.78);
            p.fill(TINT, &front, &back);
            p.curve(ECHO, 1.85, &back);
            p.curve(WAVE, 1.85, &front);
        }
        Waveform::Current => {
            let front = p.voice(0., 0.055, 9);
            let back = p.voice(0.028, 0.055, 9).map(|y| y * 0.87);
            p.curve(TINT, 1.45, &back);
            p.curve(ECHO, 1.2, &mix(&front, &back, 0.58, 0.58));
            p.curve(WAVE, 1.6, &front);
        }
        Waveform::Echo => {
            let back = p.voice(0.026, 0.048, 4).map(|y| y * 0.72);
            p.curve(ECHO, 1.3, &back);
            let front = p.voice(0., 0.03, 4);
            p.curve(WAVE, 1.95, &front);
        }
        Waveform::Scope => {
            let y = p.voice(0., 0.008, 0);
            p.curve(WAVE, 1.35, &y);
        }
        Waveform::Outline => {
            let high = p.sample(Scroll, 9, &|m, age| m.peaks(age).0);
            let low = p.sample(Scroll, 9, &|m, age| -m.peaks(age).1);
            p.curve(WAVE, 1.7, &high);
            p.curve(ECHO, 1.7, &low);
        }
        Waveform::Strings => {
            let front = p.voice(0., 0.06, 9);
            let back = p.voice(0.042, 0.06, 9).map(|y| -y);
            for k in 0..5 {
                let t = f64::from(k) / 4.;
                p.curve(either(k > 1), 0.95, &mix(&front, &back, t, 1. - t));
            }
        }
        Waveform::Braid => {
            let center = p.voice(0., 0.065, 9).map(|y| y * 0.42);
            let twist = p.voice(0., 0.023, 9);
            p.curve(TEXT, 0.8, &center);
            p.curve(ECHO, 2.6, &mix(&center, &twist, 1., -0.65));
            p.curve(WAVE, 2.6, &mix(&center, &twist, 1., 0.65));
        }
        Waveform::Cascade => {
            let front = p.loudness(0., 9).map(|y| y * 0.98);
            let back = p.loudness(0.048, 9).map(|y| y * 0.94);
            p.curve(TINT, 1.6, &back.map(|y| y - 1.17));
            p.curve(ECHO, 1.4, &mix(&front, &back, 0.47, 0.47).map(|y| y - 6.11));
            p.curve(WAVE, 1.9, &front.map(|y| y - 11.18));
        }
        Waveform::Glow => {
            let y = p.voice(0., 0.05, 9).map(|y| y * 0.84);
            p.curve(WAVE.fade(0.16), 7.5, &y);
            p.curve(WAVE.fade(0.34), 4., &y);
            p.curve(TEXT, 1.4, &y);
        }
        Waveform::Twin => {
            let y = p.voice(0., 0.055, 9).map(|y| y * 0.72);
            p.curve(ECHO, 1.7, &y.map(|y| y - 3.4));
            p.curve(WAVE, 1.7, &y.map(|y| y + 3.4));
        }
        Waveform::Stitch => {
            let y = p.voice(0., 0.05, 9);
            p.cells(Scroll, 8.5, &|p, m| {
                let y = at(&y, m.t) * 0.85;
                for (ink, s) in [(ECHO, -2.4), (WAVE, 2.4)] {
                    p.line(ink, 1.6, &[(m.x - 2.4, y - s), (m.x + 2.4, y + s)]);
                }
            });
        }
        Waveform::Contour => {
            let y = p.loudness(0., 6);
            for (ink, scale) in [(TINT, 0.3), (ECHO, 0.64), (WAVE, 1.)] {
                p.curve(ink, 1.4, &y.map(|y| y * scale));
                p.curve(ink, 1.4, &y.map(|y| -y * scale));
            }
        }
        Waveform::Ripple => {
            let y = p.sample(Center, 5, &|m, age| m.at(age));
            let ring = |i: usize| {
                let x = (i as f64 / (N - 1) as f64 - 0.5).abs() * p.width;
                (TAU * x / 25.).cos()
            };
            let front = std::array::from_fn(|i| y[i] * ring(i));
            p.curve(ECHO.fade(0.55), 1.3, &front.map(|y| -y * 0.7));
            p.curve(WAVE, 2., &front);
        }
        Waveform::Zigzag => {
            let points = p.points(6.5, &|m| {
                let h = 0.3 + 13. * m.level;
                if m.even() { h } else { -h }
            });
            p.line(WAVE, 1.8, &points);
        }
        Waveform::Helix => {
            let y = p.loudness(0., 6).map(|y| 1.3 + y * 0.86);
            let a = p.swing(&y, 42., 0.);
            p.columns(Scroll, 5.2, &|p, m| {
                let y = at(&a, m.t);
                p.line(TINT, 1.2, &[(m.x, -y), (m.x, y)]);
            });
            p.curve(ECHO, 1.9, &a.map(|y| -y));
            p.curve(WAVE, 1.9, &a);
        }
        Waveform::Coil => {
            let y = p.loudness(0., 8);
            let turns = (p.width / 15.).round();
            let steps = turns as usize * 18;
            let points: Vec<_> = (0..=steps)
                .map(|i| {
                    let t = i as f64 / steps as f64;
                    let (sin, cos) = (TAU * turns * t).sin_cos();
                    let y = at(&y, t);
                    (p.left + p.width * t - 0.46 * y * sin, -0.92 * y * cos)
                })
                .collect();
            p.line(WAVE, 1.6, &points);
        }
        Waveform::Chorus => {
            let y = p.loudness(0., 8);
            for (ink, weight, scale, length, phase) in [
                (TINT, 2.2, 0.75, 96., 0.6),
                (ECHO, 1.5, 0.86, 57., 2.1),
                (WAVE, 1.7, 1., 33., 0.),
            ] {
                let y = p.swing(&y.map(|y| y * scale), length, phase);
                p.curve(ink, weight, &y);
            }
        }
        Waveform::Mirage => {
            let y = p.loudness(0., 5);
            let reflection = y.map(|y| -4.6 - y * 0.6);
            p.cells(Scroll, 7., &|p, m| p.dash(ECHO, 1.4, &reflection, m, 3.));
            p.curve(TINT, 1., &[-2.4; N]);
            p.curve(WAVE, 2., &y.map(|y| y * 1.02 - 0.2));
        }
        Waveform::Circuit => {
            let nodes = p.points(10.5, &|m| {
                let h = 0.2 + 11.6 * m.level;
                if m.even() { h } else { -h }
            });
            let half = p.width / (nodes.len() - 1) as f64 * 0.5;
            let mut points = vec![(p.left, 0.)];
            for pair in nodes.windows(2) {
                let x = pair[0].0 + half;
                points.extend([(x, pair[0].1), (x, pair[1].1)]);
            }
            points[0].1 = nodes[0].1;
            points.push((p.left + p.width, nodes[nodes.len() - 1].1));
            p.corners(WAVE, 1.7, &points);
            for (x, y) in nodes.iter().skip(1).step_by(3) {
                p.dot(ECHO, *x, *y, 2.2);
            }
        }
        Waveform::Wake => {
            for k in (1..5).rev() {
                let y = p.voice(0.021 * f64::from(k), 0.05, 9);
                p.curve(ECHO.fade(0.92 - 0.2 * f64::from(k)), 1.5, &y);
            }
            let y = p.voice(0., 0.05, 9);
            p.curve(WAVE, 2.1, &y);
        }
        Waveform::Staff => {
            for k in -2..=2 {
                let k = f64::from(k);
                let y = p.voice(0.013 * (k + 2.), 0.07, 12);
                let y = y.map(|y| y * 0.31 + k * 5.);
                let ink = if k == 0. { WAVE } else { ECHO };
                p.curve(ink, if k == 0. { 1.8 } else { 1. }, &y);
            }
        }
        Waveform::Cord => {
            let y = p.voice(0., 0.055, 9).map(|y| y * 0.8);
            p.curve(ECHO, 4.6, &y);
            p.cells(Scroll, 5., &|p, m| {
                if m.even() {
                    p.stripe(WAVE, 4.6, &y, m);
                }
            });
        }
        Waveform::Lane => {
            let y = p.voice(0., 0.07, 14).map(|y| y * 0.64);
            p.curve(TINT, 8., &y);
            p.cells(Scroll, 12., &|p, m| p.dash(WAVE, 1.7, &y, m, 5.5));
        }
        Waveform::Comet => {
            let y = p.voice(0., 0.06, 9).map(|y| y * 0.72);
            let head = 2.6 + 2.6 * p.meter.at(0.);
            let edge = |width: f64| {
                std::array::from_fn(|i| y[i] + width * (i as f64 / (N - 1) as f64).powi(2))
            };
            p.fill(ECHO, &edge(head * 0.84), &edge(-head * 0.84));
            p.curve(WAVE, 1.5, &y);
            p.dot(WAVE, p.left + p.width - 1.4, y[N - 1], head);
        }
        Waveform::Tremor => {
            let points = p.points(2.1, &|m| {
                let (high, low) = p.meter.peaks(m.age);
                let edge = (m.t.min(1. - m.t) * 14.).min(1.);
                13. * edge * if m.even() { high } else { -low }
            });
            p.line(WAVE, 1.1, &points);
        }
        Waveform::Bounce => {
            let ground = -11.5;
            p.curve(TINT, 1., &[ground; N]);
            p.cells(Scroll, 19., &|p, m| {
                let (x, third) = (m.w * 0.5 - 0.6, m.w / 6.);
                let top = ground + 1.2 + 29. * m.level;
                p.bend(
                    WAVE,
                    1.9,
                    [
                        (m.x - x, ground),
                        (m.x - third, top),
                        (m.x + third, top),
                        (m.x + x, ground),
                    ],
                );
                p.dot(ECHO, m.x - x, ground, 1.9);
            });
        }
        Waveform::Pluck => {
            // The first five modes of a string fixed at both ends.
            let modes: [f64; 5] = std::array::from_fn(|k| {
                let age = 0.02 + 0.05 * k as f64;
                let sign = if k % 2 == 0 { 1. } else { -1. };
                sign * p.meter.at(age) * [0.5, 0.42, 0.36, 0.26, 0.2][k]
            });
            let y: Trace = std::array::from_fn(|i| {
                let t = PI * i as f64 / (N - 1) as f64;
                let sum: f64 = (0..5).map(|k| modes[k] * ((k + 1) as f64 * t).sin()).sum();
                sum * REACH * 0.75
            });
            let mirror = y.map(|y| -y);
            p.fill(TINT, &y, &mirror);
            p.curve(ECHO, 1.2, &mirror);
            p.curve(WAVE, 2., &y);
        }
        Waveform::Drift => {
            let slow = p.voice(0.03, 0.15, 30).map(|y| y * 0.85);
            p.curve(TINT, 6., &slow);
            let medium = p.voice(0.012, 0.08, 12);
            p.curve(ECHO, 1.9, &medium);
            let fast = p.voice(0., 0.018, 1);
            p.curve(WAVE, 1.1, &fast);
        }
        Waveform::Plait => {
            let y = p.loudness(0., 8).map(|y| 1.2 + y * 0.82);
            for (k, ink) in [(0., TEXT.fade(0.8)), (1., ECHO), (2., WAVE)] {
                let y = p.swing(&y, 44., TAU * k / 3.);
                p.curve(ink, 2.2, &y);
            }
        }
        Waveform::Saw => {
            let nodes = p.points(12., &|m| 0.2 + 12.5 * m.level);
            let mut points = Vec::with_capacity(nodes.len() * 2);
            for pair in nodes.windows(2) {
                points.extend([(pair[0].0, -pair[1].1), (pair[1].0, pair[1].1)]);
            }
            p.line(WAVE, 1.8, &points);
            p.curve(TINT, 1., &[0.; N]);
        }
        _ => unreachable!("{wave:?} is not a line"),
    }
}
