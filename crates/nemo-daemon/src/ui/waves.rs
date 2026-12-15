//! Every waveform reads the same rolling, time-domain voice measurements.
//! Style changes only change how those samples are drawn. No oscillator,
//! animation clock, captured audio or Fourier transform is needed here.
use super::*;
use objc2_app_kit::{NSGradient, NSLineJoinStyle, NSWindingRule};
use pen::Pen;
use std::f64::consts::PI;

mod bars;
mod dots;
mod lines;
mod patterns;
mod pen;
mod ribbons;

const N: usize = 193;
type Trace = [f64; N];

/// Each family draws its designs in a file of its own, in catalog order.
const FAMILIES: [fn(&mut Pen, Waveform); Waveform::FAMILIES.len()] = [
    lines::draw,
    ribbons::draw,
    dots::draw,
    patterns::draw,
    bars::draw,
];

/// Ease both ends of a contour to the center line.
fn taper(t: f64) -> f64 {
    ((t.min(1. - t) * 7.).min(1.) * PI * 0.5).sin()
}

/// Screen-space filtering softens peaks without slowing temporal attacks.
fn smooth(line: &mut Trace, passes: usize) {
    for _ in 0..passes {
        let mut prev = line[0];
        for i in 1..N - 1 {
            let value = line[i];
            line[i] = (prev + 2. * value + line[i + 1]) * 0.25;
            prev = value;
        }
    }
}

impl CanvasState {
    pub(super) fn draw_waveform(&self, bounds: NSRect) {
        let width = bounds.size.width - 8.;
        if width < 1. {
            return;
        }
        let left = bounds.origin.x + 4.;
        let mid = bounds.origin.y + bounds.size.height * 0.5;
        let wave = self.appearance.waveform;
        let mut pen = Pen::new(&self.meter, left, width, mid);
        FAMILIES[wave.family()](&mut pen, wave);
        pen.paint(&self.style);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::VoiceBin;

    /// A picker thumbnail, the narrowest panel while it counts down, the
    /// default panel and the widest one.
    const LANES: [f64; 4] = [68., 180., 315., 389.];
    const HEIGHT: f64 = 30.;
    const VOICE: VoiceBin = VoiceBin {
        rms: 0.08,
        high: 0.14,
        low: 0.09,
    };

    fn draw(meter: &meter::Meter, wave: Waveform, lane: f64) -> Pen<'_> {
        let mut pen = Pen::new(meter, 4., lane - 8., HEIGHT * 0.5);
        FAMILIES[wave.family()](&mut pen, wave);
        pen
    }

    fn hear(meter: &mut meter::Meter, seconds: f64, bin: VoiceBin) {
        let mut voice = VoiceFrame {
            count: 1,
            ..VoiceFrame::default()
        };
        voice.bins[0] = bin;
        for _ in 0..(seconds * 200.).round() as usize {
            meter.advance(0.005, &voice);
        }
    }

    #[test]
    fn every_waveform_follows_speech_and_returns_to_rest() {
        let silence = meter::Meter::default();
        let mut meter = meter::Meter::default();
        // Every panel reacts within 120 ms. A thumbnail has room for only a
        // few marks, so sound takes longer to reach the first one.
        for (seconds, lanes) in [(0.12, &LANES[1..]), (0.2, &LANES[..1])] {
            hear(&mut meter, seconds, VOICE);
            for &wave in Waveform::ALL {
                for &lane in lanes {
                    let rest = draw(&silence, wave, lane).numbers();
                    assert!(!rest.is_empty(), "{wave:?} disappears in silence");
                    let speech = draw(&meter, wave, lane).numbers();
                    assert!(speech.iter().all(|v| v.is_finite()), "{wave:?}");
                    let moved = rest.len() != speech.len()
                        || rest.iter().zip(&speech).any(|(a, b)| (a - b).abs() > 0.3);
                    assert!(moved, "{wave:?} ignored speech at {lane} pt");
                }
            }
        }
        hear(&mut meter, 3., VoiceBin::default());
        for &wave in Waveform::ALL {
            for lane in LANES {
                let rest = draw(&silence, wave, lane).numbers();
                let settled = draw(&meter, wave, lane).numbers();
                assert_eq!(rest.len(), settled.len(), "{wave:?} kept moving");
                for (a, b) in rest.iter().zip(&settled) {
                    assert!((a - b).abs() < 0.01, "{wave:?} did not settle: {a} vs {b}");
                }
            }
        }
    }

    /// Only the lane redraws between frames, so anything outside it would
    /// leave a trail.
    #[test]
    fn every_waveform_stays_in_its_lane_at_full_volume() {
        // One-sided peaks swing the contours while every mark stays at its
        // largest.
        let mut meter = meter::Meter::default();
        for step in 0..28 {
            let (high, low) = if step % 4 < 2 { (1., 0.) } else { (0., 1.) };
            let shout = VoiceBin { rms: 1., high, low };
            hear(&mut meter, 0.035, shout);
            if step < 24 {
                continue;
            }
            assert!(meter.at(0.) > 0.95 && meter.at(0.7) > 0.95);
            for &wave in Waveform::ALL {
                for lane in LANES {
                    let (low, high) = draw(&meter, wave, lane).extent();
                    let outside = (-low.x).max(-low.y).max(high.x - lane).max(high.y - HEIGHT);
                    assert!(
                        outside < 1e-6,
                        "{wave:?} leaves its {lane} pt lane by {outside:.2} pt"
                    );
                }
            }
        }
    }

    #[test]
    fn no_two_waveforms_look_the_same() {
        let mut meter = meter::Meter::default();
        for _ in 0..2 {
            hear(&mut meter, 0.12, VOICE);
            hear(&mut meter, 0.18, VoiceBin::default());
        }
        let drawings: Vec<_> = Waveform::ALL
            .iter()
            .map(|&wave| draw(&meter, wave, 315.).numbers())
            .collect();
        for (i, drawing) in drawings.iter().enumerate() {
            let twin = drawings[..i].iter().position(|other| other == drawing);
            assert_eq!(twin, None, "{:?} has a twin", Waveform::ALL[i]);
        }
    }
}
