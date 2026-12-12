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

/// A soft downward expander for drawing only. Its clock is the incoming audio,
/// never the display link. No lookahead or warmup delays the first syllable.
#[derive(Default)]
struct Ambient {
    // RMS for up to 960 ms in 30 ms blocks. Only these scalar levels are
    // needed to estimate the room, even for the signed and filled traces.
    recent: [f32; 32],
    bins: usize,
    power: f32,
    floor: f32,
    envelope: f32,
    gain: f32,
}

impl Ambient {
    fn observe(&mut self, rms: f32) {
        const BLOCK: usize = 6; // 6 × 5 ms
        const QUIET: f32 = 0.024; // Exclude ordinary sustained speech.
        self.power += rms * rms;
        self.bins += 1;
        if !self.bins.is_multiple_of(BLOCK) {
            return;
        }
        let block = (self.power / BLOCK as f32).sqrt();
        self.power = 0.;
        let count = self.bins / BLOCK;
        self.recent[(count - 1) % self.recent.len()] = block;

        // Sort a small stack copy, preserving time order in the ring. Use
        // the median of a steady room, ignoring the outer 10% at either end.
        // During speech learn only from a cluster of eight quiet blocks
        // (240 ms total) so a word or a click can't push the floor up.
        let mut sorted = self.recent;
        sorted[..count.min(self.recent.len())].sort_unstable_by(f32::total_cmp);
        let estimate =
            if count >= sorted.len() && sorted[28] < QUIET && sorted[28] < 2.5 * sorted[3] {
                sorted[16]
            } else if count >= 8 && sorted[7] < QUIET && sorted[7] <= 1.5 * sorted[0] {
                sorted[3]
            } else if block < 0.4 * self.floor {
                // A quieter room must not hide the next soft word.
                block
            } else {
                return;
            };
        self.floor = estimate.min(0.015);
    }

    fn gain(&mut self, rms: f32) -> f32 {
        if !rms.is_finite() {
            return 0.;
        }
        self.observe(rms);
        let ratio = rms / self.floor.max(0.0005);
        // A shout must not hold the gate open longer than ordinary speech.
        self.envelope += 0.2 * (ratio.min(3.) - self.envelope);
        // Smoothly open from 1.5× to 2× the floor. A strong onset (3×)
        // bypasses the envelope in the very first 5 ms bin. Let gain fall
        // over about 50 ms so small gaps don't break syllables apart.
        let signal = self.envelope.max(ratio * (2. / 3.));
        let t = (2. * (signal - 1.5)).clamp(0., 1.);
        self.gain = (t * t * (3. - 2. * t)).max(self.gain * 0.9);
        self.gain
    }
}

pub(super) struct Meter {
    ambient: Ambient,
    history: [Point; SAMPLES],
    cursor: usize,
    lag: f64,
    silence: f64,
}

impl Default for Meter {
    fn default() -> Self {
        Self {
            ambient: Ambient::default(),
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
        let gain = self.ambient.gain(bin.rms);
        let level = gain * normalize_rms_level(bin.rms);
        // Fast onsets and a longer release between syllables. One fixed
        // 5 ms step gives time constants of about 8 ms and 54 ms.
        let factor = if level > previous.level { 0.47 } else { 0.088 };
        self.cursor = (self.cursor + 1) % SAMPLES;
        self.history[self.cursor] = Point {
            level: previous.level + factor * (level - previous.level),
            high: gain * normalize_rms_level(bin.high * 0.5),
            low: gain * normalize_rms_level(bin.low * 0.5),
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
    fn a_fan_with_hum_and_hiss_settles_on_bars_fills_and_traces() {
        // Generate samples, including unequal signed peaks, through the same
        // 80-sample aggregation as the audio worker. Step up the fan halfway.
        use std::f32::consts::TAU;
        let mut meter = Meter::default();
        let mut seed = 98_u32;
        let mut filtered = 0.;
        for i in 0..800 {
            let amplitude = if i < 400 { 0.004 } else { 0.012 };
            let samples: [f32; 80] = std::array::from_fn(|j| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let hiss = (seed >> 8) as f32 / 8388608. - 1.;
                filtered += 0.08 * (hiss - filtered);
                let t = (i * 80 + j) as f32 / 16000.;
                amplitude * (0.7 * (TAU * 60. * t).sin() + 0.5 * hiss + 2. * filtered)
            });
            let bin = VoiceBin::from_samples(&samples);
            meter.push(bin);
            if i % 400 >= 260 {
                let (high, low) = meter.peaks(0.);
                assert!(meter.at(0.) < 0.035, "bar still active at {i}");
                assert!(high.max(low) < 0.045, "peak still active at {i}");
                assert!(
                    meter.trace(0., 0.044).abs() < 0.08,
                    "trace still active at {i}"
                );
            }
        }
    }

    #[test]
    fn speech_opens_immediately_and_small_gaps_do_not_chop_syllables() {
        let mut room = Ambient::default();
        assert_eq!(room.gain(0.003), 1., "first quiet word");
        for _ in 0..300 {
            room.gain(0.004);
        }
        assert!(room.gain(0.004) < 0.001);
        assert_eq!(room.gain(0.013), 1., "first consonant after a pause");
        assert!(room.gain(0.004) >= 0.9);
        // Even long, unchanging voiced levels must not become the floor.
        for _ in 0..500 {
            assert_eq!(room.gain(0.035), 1.);
        }
        for _ in 0..120 {
            room.gain(0.004);
        }
        assert!(room.gain(0.004) < 0.001);
        for _ in 0..12 {
            room.gain(0.0005);
        }
        assert_eq!(room.gain(0.003), 1., "soft word in a quieter room");
        assert_eq!(room.gain(f32::NAN), 0.);
        assert_eq!(room.gain(0.03), 1.);
    }

    #[test]
    fn a_click_cannot_raise_the_floor_or_leak_into_the_next_recording() {
        let mut meter = Meter::default();
        let mut frame = VoiceFrame {
            count: 6,
            ..VoiceFrame::default()
        };
        frame.bins[..6].fill(VoiceBin {
            rms: 0.009,
            high: 0.032,
            low: 0.018,
        });
        for _ in 0..40 {
            meter.advance(0.03, &frame);
        }
        let floor = meter.ambient.floor;
        assert!((floor - 0.009).abs() < 1e-6);
        frame.bins[2] = VoiceBin {
            rms: 0.09,
            high: 0.28,
            low: 0.12,
        };
        meter.advance(0.03, &frame);
        assert_eq!(meter.ambient.floor, floor);
        assert!(meter.peaks(0.005).0 > 0.99);
        let bins = meter.ambient.bins;
        for _ in 0..20 {
            meter.advance(1. / 120., &VoiceFrame::default());
        }
        assert_eq!(
            meter.ambient.bins, bins,
            "a missing sample is not room noise"
        );
        assert_eq!(meter.ambient.floor, floor);

        let mut fresh = Meter::default();
        fresh.push(VoiceBin {
            rms: 0.005,
            high: 0.010,
            low: 0.006,
        });
        assert!(fresh.history[fresh.cursor].level > 0.06);
    }

    #[test]
    fn same_peak_and_pause_at_both_refresh_rates() {
        let run = |fps: usize| {
            let mut meter = Meter::default();
            for i in 0..fps {
                let mut frame = VoiceFrame::default();
                for bin in i * 200 / fps..(i + 1) * 200 / fps {
                    frame.bins[frame.count] = VoiceBin {
                        rms: 0.006,
                        high: 0.015,
                        low: 0.011,
                    };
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
        assert_eq!(a.ambient.floor, b.ambient.floor);
        assert_eq!(a.ambient.gain, b.ambient.gain);
        assert!(a.at(0.46) > 0.25, "peak {}", a.at(0.46));
        assert!(a.at(0.) < 0.01, "pause {}", a.at(0.));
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
                            // One impulse in the 80-sample bin.
                            frame.bins[frame.count] = VoiceBin {
                                rms: 0.2 / 80_f32.sqrt(),
                                high: 0.2,
                                low: 0.,
                            };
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
