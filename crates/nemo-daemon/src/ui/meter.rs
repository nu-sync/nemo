//! One history entry per 5 ms of audio. A display frame only moves the
//! read position, so 60 Hz and 120 Hz see the same consonants and pauses.
use super::{WAVE_BARS, normalize_rms_level};
use crate::capture::{VoiceBin, VoiceFrame};

const PERIOD: f64 = 0.005;
const SAMPLES: usize = WAVE_BARS * 8 + 8;
const HEADROOM: f64 = 0.010;

#[derive(Clone, Copy, Default)]
struct Point {
    level: f32,
    high: f32,
    low: f32,
}

pub(super) struct Meter {
    history: [Point; SAMPLES],
    cursor: usize,
    lag: f64,
    silence: f64,
}

impl Default for Meter {
    fn default() -> Self {
        Self {
            history: [Point::default(); SAMPLES],
            cursor: 0,
            lag: HEADROOM,
            silence: 0.,
        }
    }
}

impl Meter {
    fn push(&mut self, bin: VoiceBin) {
        let previous = self.history[self.cursor];
        let level = normalize_rms_level(bin.rms);
        // Fast onsets and a longer release between syllables. One fixed
        // 5 ms step gives time constants of about 8 ms and 54 ms.
        let factor = if level > previous.level { 0.47 } else { 0.088 };
        self.cursor = (self.cursor + 1) % SAMPLES;
        self.history[self.cursor] = Point {
            level: previous.level + factor * (level - previous.level),
            high: normalize_rms_level(bin.high * 0.5),
            low: normalize_rms_level(bin.low * 0.5),
        };
    }

    pub(super) fn advance(&mut self, dt: f64, frame: &VoiceFrame) {
        let count = frame.count.min(frame.bins.len());
        for bin in &frame.bins[..count] {
            self.push(*bin);
        }
        // Hardware buffers arrive in bursts. Interpolate across the last
        // two bins, absorbing normal timing jitter without a timer or wait.
        self.lag = (self.lag + count as f64 * PERIOD - dt).clamp(0., 0.030);
        self.lag += (HEADROOM - self.lag) * (dt * 4.).min(1.);
        if count > 0 {
            if self.silence >= 0.05 {
                self.lag = HEADROOM;
            }
            self.silence = 0.;
        } else {
            self.silence += dt;
            // Real pauses arrive as low-energy bins. A missing publication
            // is a stall. Fade the old trace without inserting extra time
            // into the history when the delayed audio arrives.
            if self.silence >= 0.05 {
                self.decay(dt);
            }
        }
    }

    fn point(&self, age: f64) -> Point {
        let offset = ((age + self.lag) / PERIOD).clamp(0., (SAMPLES - 2) as f64);
        let i = (self.cursor + SAMPLES - offset as usize) % SAMPLES;
        let a = self.history[i];
        let b = self.history[(i + SAMPLES - 1) % SAMPLES];
        let t = offset.fract() as f32;
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Point {
            level: mix(a.level, b.level),
            high: mix(a.high, b.high),
            low: mix(a.low, b.low),
        }
    }

    pub(super) fn at(&self, age: f64) -> f64 {
        f64::from(self.point(age).level)
    }

    /// Positive and negative peak magnitudes for the filled voice trace.
    pub(super) fn peaks(&self, age: f64) -> (f64, f64) {
        let p = self.point(age);
        (f64::from(p.high), f64::from(p.low))
    }

    /// A signed contour of changes in energy and peak asymmetry, without
    /// a synthetic oscillator. A stationary symmetric signal settles flat.
    pub(super) fn trace(&self, age: f64, span: f64) -> f64 {
        let a = self.point(age);
        let b = self.point(age + span);
        let energy = 1.55 * (a.level - b.level);
        let detail = 0.45 * (a.high + a.low - b.high - b.low) + (a.high - a.low);
        f64::from((energy + detail).clamp(-1., 1.))
    }

    pub(super) fn decay(&mut self, dt: f64) {
        let factor = (-dt / 0.024).exp() as f32;
        for s in &mut self.history {
            s.level *= factor;
            s.high *= factor;
            s.low *= factor;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_peak_and_pause_at_both_refresh_rates() {
        let run = |fps: usize| {
            let mut meter = Meter::default();
            for i in 0..fps {
                let mut frame = VoiceFrame::default();
                for bin in i * 200 / fps..(i + 1) * 200 / fps {
                    if bin == 105 || (115..140).contains(&bin) {
                        frame.bins[frame.count] = VoiceBin {
                            rms: 0.1,
                            high: 0.23,
                            low: 0.09,
                        };
                    }
                    frame.count += 1;
                }
                meter.advance(1. / fps as f64, &frame);
            }
            meter
        };
        let a = run(60);
        let b = run(120);
        assert!(a.at(0.46) > 0.25 && a.at(0.) < 0.01);
        assert!(a.peaks(0.46).0 > a.peaks(0.46).1);
        for ms in 0..900 {
            let t = f64::from(ms) * 0.001;
            assert!((a.at(t) - b.at(t)).abs() < 0.01);
        }
    }

    #[test]
    fn late_bursts_never_add_artificial_silence_to_the_audio_timeline() {
        for hz in [60, 120] {
            for burst in [2, 4, 20] {
                let mut meter = Meter::default();
                let mut delivered = 0;
                for tick in 1..=hz {
                    let mut frame = VoiceFrame::default();
                    let end = (tick * 200 / hz) / burst * burst;
                    for bin in delivered..end {
                        if bin == 190 {
                            frame.bins[frame.count].high = 0.2;
                        }
                        frame.count += 1;
                    }
                    delivered = end;
                    meter.advance(1. / hz as f64, &frame);
                    assert_eq!(meter.cursor, end);
                }
                assert!(meter.peaks(0.045 - meter.lag).0 > 0.9);
            }
        }
    }

    #[test]
    fn speech_changes_the_trace_and_silence_retires_it() {
        let mut m = Meter::default();
        let mut frame = VoiceFrame {
            count: 2,
            ..Default::default()
        };
        frame.bins[0] = VoiceBin {
            rms: 0.09,
            high: 0.21,
            low: 0.13,
        };
        m.advance(0.01, &frame);
        m.advance(0.01, &VoiceFrame::default());
        assert!(m.trace(0., 0.03) > 0.5);
        for _ in 0..200 {
            m.advance(0.01, &VoiceFrame::default());
        }
        assert!(m.trace(0., 0.03).abs() < 1e-6);
        assert!(m.at(0.) < 1e-6);
    }
}
