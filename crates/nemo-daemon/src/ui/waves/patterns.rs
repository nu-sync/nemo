//! Rows of small drawings that grow, open or turn with loudness.
use super::{pen::*, *};
use std::f64::consts::TAU;

const FLOOR: f64 = -12.5;

// Outlines on a unit grid. Each starts at one point and returns to it.
const HEART: Outline = (
    [0., -1.],
    &[
        [-0.35, -0.6, -1., -0.2, -1., 0.35],
        [-1., 0.78, -0.75, 1., -0.48, 1.],
        [-0.22, 1., -0.05, 0.84, 0., 0.58],
        [0.05, 0.84, 0.22, 1., 0.48, 1.],
        [0.75, 1., 1., 0.78, 1., 0.35],
        [1., -0.2, 0.35, -0.6, 0., -1.],
    ],
);
const DROP: Outline = (
    [0., 1.],
    &[
        [0.14, 0.52, 0.78, 0.1, 0.78, -0.32],
        [0.78, -0.74, 0.42, -1., 0., -1.],
        [-0.42, -1., -0.78, -0.74, -0.78, -0.32],
        [-0.78, 0.1, -0.14, 0.52, 0., 1.],
    ],
);
const STAR: Outline = (
    [0., 1.],
    &[
        [0.13, 0.34, 0.34, 0.13, 1., 0.],
        [0.34, -0.13, 0.13, -0.34, 0., -1.],
        [-0.13, -0.34, -0.34, -0.13, -1., 0.],
        [-0.34, 0.13, -0.13, 0.34, 0., 1.],
    ],
);
const FISH: Outline = (
    [-1., 0.],
    &[
        [-0.62, 0.78, 0.12, 0.78, 0.52, 0.1],
        [0.66, 0.34, 0.84, 0.56, 1., 0.66],
        [0.88, 0.22, 0.88, -0.22, 1., -0.66],
        [0.84, -0.56, 0.66, -0.34, 0.52, -0.1],
        [0.12, -0.78, -0.62, -0.78, -1., 0.],
    ],
);
/// Starts at the stem and ends in a point at (1, 0).
const LEAF: Outline = (
    [0., 0.],
    &[
        [0.2, 0.5, 0.66, 0.52, 1., 0.],
        [0.66, -0.4, 0.22, -0.4, 0., 0.],
    ],
);
const PETAL: Outline = (
    [0., 0.],
    &[
        [0.3, 0.5, 1.08, 0.62, 1., 0.],
        [1.08, -0.62, 0.3, -0.5, 0., 0.],
    ],
);
const TULIP: Outline = (
    [0., -1.],
    &[
        [-0.72, -1., -1., -0.3, -0.86, 0.95],
        [-0.64, 0.72, -0.5, 0.5, -0.4, 0.34],
        [-0.28, 0.6, -0.12, 0.85, 0., 1.],
        [0.12, 0.85, 0.28, 0.6, 0.4, 0.34],
        [0.5, 0.5, 0.64, 0.72, 0.86, 0.95],
        [1., -0.3, 0.72, -1., 0., -1.],
    ],
);
const UPPER_WING: Outline = (
    [0., -0.1],
    &[[0.1, 0.6, 0.6, 1.1, 1., 0.9], [1.1, 0.4, 0.6, 0., 0., -0.1]],
);
const LOWER_WING: Outline = (
    [0., 0.],
    &[
        [0.4, 0.05, 0.86, -0.2, 0.74, -0.7],
        [0.5, -1., 0.16, -0.6, 0., 0.],
    ],
);
const BOLT: [[f64; 2]; 6] = [
    [0.3, 1.],
    [-0.66, -0.12],
    [-0.04, -0.12],
    [-0.3, -1.],
    [0.66, 0.2],
    [0.04, 0.2],
];
const PINE: [[f64; 2]; 11] = [
    [0., 1.],
    [0.46, 0.42],
    [0.24, 0.42],
    [0.74, -0.22],
    [0.4, -0.22],
    [1., -1.],
    [-1., -1.],
    [-0.4, -0.22],
    [-0.74, -0.22],
    [-0.24, 0.42],
    [-0.46, 0.42],
];
const HEXAGON: [[f64; 2]; 6] = [
    [0., 1.],
    [0.866, 0.5],
    [0.866, -0.5],
    [0., -1.],
    [-0.866, -0.5],
    [-0.866, 0.5],
];

// Petals share a spine and lean away from the center.
const PETAL_LEFT: Outline = ([0., 0.], &[[0.12, 1., 0.5, 1., 1., 0.]]);
const PETAL_RIGHT: Outline = ([0., 0.], &[[0.88, 1., 0.5, 1., 1., 0.]]);

pub(super) fn draw(p: &mut Pen, wave: Waveform) {
    match wave {
        Waveform::Prism => p.columns(Scroll, 10., &|p, m| {
            let (high, low) = p.meter.peaks(m.age);
            for (ink, peak, side) in [(WAVE, high, 1.), (ECHO, low, -1.)] {
                let tip = side * (1.1 + 12. * peak * m.ease);
                p.poly(ink, &[(m.x - 3.5, 0.), (m.x, tip), (m.x + 3.5, 0.)]);
            }
        }),
        Waveform::Bloom => p.columns(Center, 14., &|p, m| {
            if m.t == 1. {
                return;
            }
            let petal = if m.t < 0.5 { &PETAL_LEFT } else { &PETAL_RIGHT };
            let upper = (0.9 + 10.6 * m.level) * 1.3;
            // The previous syllable opens the lower half slightly later.
            let lower = 1. + 12. * m.ease * p.meter.at(m.age + 0.045);
            p.stamp(WAVE, petal, (m.x, 0.), (m.w, upper), 0.);
            p.stamp(ECHO, petal, (m.x, 0.), (m.w, -lower), 0.);
        }),
        Waveform::Chevron => p.cells(Scroll, 8., &|p, m| {
            let h = 1.2 + 11.4 * m.level;
            let tip = 1.2 + 2.2 * m.level;
            let points = [(m.x - tip, h), (m.x + tip, 0.), (m.x - tip, -h)];
            p.line(either(m.even()), 2.2, &points);
        }),
        Waveform::Twinkle => p.cells(Scroll, 10., &|p, m| {
            let size = if m.even() { 11.6 } else { 6.4 };
            let r = 1.8 + size * m.level;
            let y = if m.even() {
                0.
            } else {
                5. * (m.scatter(0) - 0.5)
            };
            p.stamp(either(m.even()), &STAR, (m.x, y), (r * 0.72, r), 0.);
        }),
        Waveform::Hearts => p.cells(Scroll, 14., &|p, m| {
            let r = 1.9 + 5.4 * m.level;
            p.stamp(either(m.even()), &HEART, (m.x, 0.), (r, r * 1.04), 0.);
        }),
        Waveform::Plus => p.cells(Scroll, 10.5, &|p, m| {
            let r = 1.4 + 5. * m.level;
            let y = if m.even() { 5.4 } else { -5.4 };
            let ink = either(m.even());
            p.line(ink, 2.4, &[(m.x - r * 0.8, y), (m.x + r * 0.8, y)]);
            p.line(ink, 2.4, &[(m.x, y - r), (m.x, y + r)]);
        }),
        Waveform::Daisy => p.cells(Scroll, 18., &|p, m| {
            let r = 2.4 + 8.4 * m.level;
            for k in 0..6 {
                let turn = TAU * (f64::from(k) + 0.5) / 6.;
                p.stamp(WAVE, &PETAL, (m.x, 0.), (r, r * 0.72), turn);
            }
            p.dot(ECHO, m.x, 0., 1.1 + 2. * m.level);
        }),
        Waveform::Vine => {
            let y = p.voice(0., 0.07, 14).map(|y| y * 0.42);
            p.curve(ECHO, 1.5, &y);
            p.cells(Scroll, 9.5, &|p, m| {
                let length = 2.8 + 7.4 * m.level;
                let side = if m.even() { 1. } else { -1. };
                let turn = side * (0.75 + 0.35 * m.level);
                let stem = (m.x - m.w * 0.35, at(&y, m.t - 0.35 * m.w / p.width));
                p.stamp(WAVE, &LEAF, stem, (length, length * 0.72 * side), turn);
            });
        }
        Waveform::Bunting => {
            p.line(ECHO, 1.2, &[(p.left, 11.6), (p.left + p.width, 11.6)]);
            p.cells(Scroll, 11., &|p, m| {
                let (half, tip) = (m.w * 0.44, 7.4 - 19.6 * m.level);
                let notch = tip + (11.6 - tip) * 0.3;
                let flag = [
                    (m.x - half, 11.6),
                    (m.x + half, 11.6),
                    (m.x + half, tip),
                    (m.x, notch),
                    (m.x - half, tip),
                ];
                p.poly(either(m.even()), &flag);
            });
        }
        Waveform::Sails => p.cells(Scroll, 17.5, &|p, m| {
            let deck = -7.6;
            let top = deck + 2.4 + 18. * m.level;
            let x = m.x - 0.6;
            p.poly(WAVE, &[(x + 0.7, deck), (x + 0.7, top), (x + 7.6, deck)]);
            let jib = deck + (top - deck) * 0.76;
            p.poly(ECHO, &[(x - 0.7, deck), (x - 0.7, jib), (x - 5.8, deck)]);
            let hull = [
                (x - 6.8, deck - 1.4),
                (x + 8., deck - 1.4),
                (x + 5.2, FLOOR + 0.5),
                (x - 4.6, FLOOR + 0.5),
            ];
            p.poly(WAVE, &hull);
        }),
        Waveform::Honeycomb => p.cells(Scroll, 4.9, &|p, m| {
            let rows: &[f64] = if m.even() { &[0.] } else { &[-8.5, 8.5] };
            for &y in rows {
                let filled = (1.45 * m.level - 0.028 * y.abs()).clamp(0., 1.);
                p.shard(TINT, &HEXAGON, (m.x, y), (5.1, 5.1), 0.);
                let r = 5.1 * filled;
                if r > 0.4 {
                    p.shard(WAVE, &HEXAGON, (m.x, y), (r, r), 0.);
                }
            }
        }),
        Waveform::Drops => p.cells(Scroll, 10., &|p, m| {
            let r = 1.8 + 9. * m.level;
            let y = if m.even() { 1.4 } else { -1.4 };
            p.stamp(either(m.even()), &DROP, (m.x, y), (r * 0.6, r), 0.);
        }),
        Waveform::Sonar => {
            let center = p.left + p.width * 0.5;
            p.dot(WAVE, center, 0., 2. + 2.2 * p.meter.at(0.));
            let count = (p.width * 0.5 / 9.5) as usize;
            for k in 1..=count {
                let radius = 9.5 * k as f64;
                let level = p.meter.at(radius / p.width * 1.14);
                let height = (1. + 12. * level).min(radius * 0.86);
                let angle = (height / radius).asin().to_degrees();
                let ink = either(k % 2 == 0);
                p.arc(ink, 1.9, center, 0., radius, [-angle, angle]);
                p.arc(ink, 1.9, center, 0., radius, [180. - angle, 180. + angle]);
            }
        }
        Waveform::Hourglass => p.cells(Scroll, 11., &|p, m| {
            let (h, half) = (1.2 + 11.6 * m.level, m.w * 0.42);
            for (ink, h) in [(WAVE, h), (ECHO, -h)] {
                p.poly(ink, &[(m.x - half, h), (m.x + half, h), (m.x, -h * 0.04)]);
            }
        }),
        Waveform::Bolt => p.cells(Scroll, 12., &|p, m| {
            let r = 2.4 + 10.8 * m.level;
            let width = (r * 0.62).min(m.w * 0.72);
            p.shard(either(m.even()), &BOLT, (m.x, 0.), (width, r), 0.);
        }),
        Waveform::Shoal => p.cells(Scroll, 13., &|p, m| {
            let r = 2.4 + 5.6 * m.level * (0.7 + 0.3 * m.scatter(1));
            let side = if m.even() { 1. } else { -1. };
            let y = side * (1.5 + 4.6 * m.level);
            p.stamp(either(m.i % 3 != 1), &FISH, (m.x, y), (r, r * 0.82), 0.);
        }),
        Waveform::Pines => p.cells(Scroll, 10.5, &|p, m| {
            let half = (2. + 10.8 * m.level * (0.72 + 0.28 * m.scatter(0))).min(12.);
            let base = FLOOR + 2.4;
            p.block(ECHO, m.x, FLOOR, base, 1.8);
            let width = m.w * (0.32 + 0.2 * m.level);
            p.shard(WAVE, &PINE, (m.x, base + half - 0.1), (width, half), 0.);
        }),
        Waveform::Lunar => p.cells(Scroll, 17., &|p, m| {
            let r = (m.w * 0.5 - 1.2).min(7.4);
            p.dot(TINT, m.x, 0., r);
            // The lit edge is a half ellipse that crosses the disc.
            let edge = 0.8 - 1.8 * (1.2 * m.level).min(1.);
            let limb = |k: i32| (PI * f64::from(k) / 16. - PI * 0.5).sin_cos();
            let points: Vec<_> = (0..=16)
                .map(limb)
                .map(|(y, x)| (m.x + r * x, r * y))
                .chain(
                    (1..16)
                        .rev()
                        .map(limb)
                        .map(|(y, x)| (m.x + r * x * edge, r * y)),
                )
                .collect();
            p.poly(WAVE, &points);
        }),
        Waveform::Sparks => p.cells(Scroll, 18., &|p, m| {
            for k in 0..8 {
                let (sin, cos) = (TAU * f64::from(k) / 8.).sin_cos();
                let (ink, reach) = if k % 2 == 0 { (WAVE, 7.6) } else { (ECHO, 5.4) };
                let (inner, outer) = (1.2 + 2. * m.level, 2. + reach * m.level);
                let ray = [inner, outer].map(|r| (m.x + r * cos, r * sin));
                p.line(ink, 1.6, &ray);
            }
        }),
        Waveform::Brackets => p.cells(Scroll, 16., &|p, m| {
            let (gap, h) = (2.4 + 4.2 * m.level, 2. + 10.4 * m.level);
            for (ink, side) in [(WAVE, -1.), (ECHO, 1.)] {
                let (edge, lip) = (m.x + side * gap, m.x + side * (gap - 2.6));
                p.corners(ink, 1.9, &[(lip, h), (edge, h), (edge, -h), (lip, -h)]);
            }
        }),
        Waveform::Melody => p.cells(Scroll, 13.5, &|p, m| {
            let y = -10.4 + 14.2 * m.level * (0.62 + 0.38 * m.scatter(0));
            let ink = either(m.i % 3 != 1);
            let (stem, top) = (m.x + 1.6, y + 9.6);
            p.oval(ink, m.x - 1., y, 3., 2.3);
            p.line(ink, 1.3, &[(stem, y + 0.4), (stem, top)]);
            let flag = [
                (stem, top),
                (stem + 0.8, top - 2.6),
                (stem + 4.4, top - 2.8),
                (stem + 2.8, top - 6.2),
            ];
            p.bend(ink, 1.3, flag);
        }),
        Waveform::Dials => p.cells(Scroll, 18., &|p, m| {
            let r = (m.w * 0.5 - 1.6).min(7.8);
            p.arc(TINT, 2.2, m.x, -1.6, r, [-40., 220.]);
            let end = 220. - 260. * m.level.min(1.);
            p.arc(ECHO, 2.2, m.x, -1.6, r, [end, 220.]);
            let (sin, cos) = end.to_radians().sin_cos();
            let tip = (m.x + 0.62 * r * cos, -1.6 + 0.62 * r * sin);
            p.line(WAVE, 1.7, &[(m.x, -1.6), tip]);
            p.dot(WAVE, m.x, -1.6, 1.7);
        }),
        Waveform::Rainbow => p.cells(Scroll, 23., &|p, m| {
            let base = -7.8;
            let outer = 3.6 + (m.w * 0.5 - 4.6) * m.level;
            for (k, ink) in [WAVE, ECHO, TEXT.fade(0.75)].into_iter().enumerate() {
                let r = outer - 2.9 * k as f64;
                if r > 0.4 {
                    let h = r + 7. * m.level;
                    let arch = [
                        (m.x - r, base),
                        (m.x - r, base + h * 1.32),
                        (m.x + r, base + h * 1.32),
                        (m.x + r, base),
                    ];
                    p.bend(ink, 2.1, arch);
                }
            }
        }),
        Waveform::Feather => {
            let y = p.voice(0.01, 0.09, 18).map(|y| y * 0.28);
            p.columns(Scroll, 3.4, &|p, m| {
                let (root, h) = (at(&y, m.t), 0.8 + 9.8 * m.level);
                let back = (m.x - 1.5 - 2.2 * m.level).max(p.left - 2.);
                p.line(WAVE, 1.3, &[(m.x, root), (back, root + h)]);
                p.line(ECHO, 1.3, &[(m.x, root), (back, root - h)]);
            });
            p.curve(TEXT.fade(0.85), 1.1, &y);
        }
        Waveform::Zipper => {
            let y = p.loudness(0., 10).map(|y| y * 0.58);
            p.cells(Scroll, 4.4, &|p, m| {
                let gap = at(&y, m.t);
                let (ink, side) = if m.even() { (WAVE, 1.) } else { (ECHO, -1.) };
                p.tile(ink, m.x, side * (gap + 1.4), (m.w * 0.74, 7.2), 1.);
            });
            p.curve(WAVE, 1.6, &y.map(|y| y + 5.6));
            p.curve(ECHO, 1.6, &y.map(|y| -y - 5.6));
        }
        Waveform::Trellis => {
            for (ink, scale, shift) in [(ECHO, 0.5, 1), (WAVE, 1., 0)] {
                let nodes = p.points(7., &|m| {
                    let h = (0.6 + 12.4 * m.level) * scale;
                    if (m.i + shift).is_multiple_of(2) {
                        h
                    } else {
                        -h
                    }
                });
                let mirror: Vec<_> = nodes.iter().map(|&(x, y)| (x, -y)).collect();
                p.line(ink, 1.4, &nodes);
                p.line(ink, 1.4, &mirror);
            }
        }
        Waveform::Tulips => p.cells(Scroll, 13., &|p, m| {
            let top = -7.8 + 13.2 * m.level * (0.72 + 0.28 * m.scatter(0));
            let r = 2.5 + 1.9 * m.level;
            p.line(ECHO, 1.4, &[(m.x, FLOOR), (m.x, top)]);
            let leaf = 3. + 4.6 * m.level;
            let root = (m.x, FLOOR + 0.6);
            p.stamp(ECHO, &LEAF, root, (leaf, leaf * 0.5), 0.95);
            p.stamp(ECHO, &LEAF, root, (leaf, -leaf * 0.5), PI - 0.95);
            p.stamp(WAVE, &TULIP, (m.x, top + r), (r, r * 1.1), 0.);
        }),
        Waveform::Curls => p.cells(Scroll, 17., &|p, m| {
            let turns = 1. + 1.4 * m.level;
            let r = 2.2 + (m.w * 0.5 - 3.) * m.level.sqrt();
            let steps = (turns * 14.).ceil() as i32;
            let points: Vec<_> = (0..=steps)
                .map(|k| {
                    let s = f64::from(k) / f64::from(steps);
                    let (sin, cos) = (TAU * turns * s + 0.8).sin_cos();
                    (m.x + r * s * cos, r * s * sin * 1.3)
                })
                .collect();
            p.line(either(m.even()), 1.6, &points);
        }),
        Waveform::Flutter => p.cells(Scroll, 18., &|p, m| {
            let r = 3.4 + 4.8 * m.level;
            let open = 0.34 + 0.66 * m.level;
            let y = (m.scatter(0) * 2. - 1.) * 3.6 * m.level;
            for side in [-1., 1.] {
                let wing = (side * r * open, r);
                p.stamp(WAVE, &UPPER_WING, (m.x, y), wing, 0.);
                p.stamp(ECHO, &LOWER_WING, (m.x, y), wing, 0.);
            }
            p.line(TEXT, 1.1, &[(m.x, y - r * 0.5), (m.x, y + r * 0.5)]);
        }),
        Waveform::Weave => p.cells(Scroll, 6.4, &|p, m| {
            let extent = 1. + 13. * m.level;
            for row in 0..4 {
                let y = f64::from(row) * 6.4 - 9.6;
                let lit = extent > y.abs() - 1.6;
                let across = (m.i + row as usize).is_multiple_of(2);
                let ink = match (lit, across) {
                    (false, _) => ECHO.fade(0.22),
                    (true, across) => either(across),
                };
                for side in [-1.6, 1.6] {
                    if across {
                        p.line(ink, 2., &[(m.x - 1.9, y + side), (m.x + 1.9, y + side)]);
                    } else {
                        p.line(ink, 2., &[(m.x + side, y - 1.9), (m.x + side, y + 1.9)]);
                    }
                }
            }
        }),
        _ => unreachable!("{wave:?} is not a pattern"),
    }
}
