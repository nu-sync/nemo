//! One history entry per 5 ms of audio. A display frame only moves the
//! read position, so 60 Hz and 120 Hz see the same consonants and pauses.
use super::{WAVE_BARS, normalize_rms_level};
use crate::{
    capture::{VoiceBin, VoiceFrame},
    preview::Sensitivity,
};

const PERIOD: f64 = 0.005;
const SAMPLES: usize = WAVE_BARS * 8 + 8;
const HEADROOM: f64 = 0.010;

#[derive(Clone, Copy, Default)]
struct Point {
    level: f32,
    high: f32,
    low: f32,
}

/// Separates speech from the room, for drawing only. Its clock is the incoming
/// audio, never the display link. No lookahead delays the first syllable.
///
/// Speech leaves short gaps, so a low order statistic of the last five seconds
/// follows the room even while someone talks. A sound moves the waveform once
/// its power rises far enough above that floor. The sensitivity sets how far.
/// docs/waveform-sensitivity.md has the sources, tuning and measurements.
struct Room {
    /// Mean power in 30 ms blocks. Only these scalars are kept.
    blocks: [f32; WINDOW],
    bins: usize,
    power: f32,
    floor: f32,
    envelope: f32,
    gain: f32,
}

const BLOCK: usize = 6; // 6 × 5 ms
const WINDOW: usize = 166; // 5 s of blocks
const RECENT: usize = 32; // 1 s of blocks
const EARLY: usize = 12; // 0.36 s of blocks

impl Default for Room {
    fn default() -> Self {
        Self {
            blocks: [0.; WINDOW],
            bins: 0,
            power: 0.,
            floor: 1e-5, // A quiet room, −50 dBFS, until the first block.
            envelope: 0.,
            gain: 0.,
        }
    }
}

impl Room {
    fn observe(&mut self, power: f32) {
        self.power += power;
        self.bins += 1;
        if !self.bins.is_multiple_of(BLOCK) {
            return;
        }
        let count = self.bins / BLOCK;
        self.blocks[(count - 1) % WINDOW] = self.power / BLOCK as f32;
        self.power = 0.;

        // The 15th percentile sits below the average of a steady room, so
        // scale it back up. Sort a small stack copy to keep the ring in order.
        let heard = count.min(WINDOW);
        let mut sorted = self.blocks;
        let (_, low, _) =
            sorted[..heard].select_nth_unstable_by((heard - 1) * 15 / 100, f32::total_cmp);
        let mut floor = 1.4 * *low;
        if count < RECENT {
            // Someone may already be talking. Do not mistake that for the room.
            floor = floor.min(3.6e-5);
            // A fan that is already loud stays within 2 dB. Words do not.
            if count >= EARLY {
                let early = &self.blocks[count - EARLY..count];
                let quietest = early.iter().copied().fold(f32::MAX, f32::min);
                let loudest = early.iter().copied().fold(0., f32::max);
                if loudest < 1.585 * quietest {
                    floor = floor.max(early.iter().sum::<f32>() / EARLY as f32);
                }
            }
        } else {
            // Catch up within a second when a fan starts. Speech varies too
            // much to look steady, and a loud held vowel is above the limit.
            // A fan above it takes about four seconds, through the percentile.
            let mut recent: [f32; RECENT] =
                std::array::from_fn(|age| self.blocks[(count - 1 - age) % WINDOW]);
            recent.sort_unstable_by(f32::total_cmp);
            if recent[28] < 5.8e-4 && recent[28] < 6.25 * recent[3] {
                floor = floor.max(recent[16]);
            }
        }
        // No fan drowns out speech at −20 dBFS, so anything louder shows.
        self.floor = floor.clamp(1e-7, 1e-2);
    }

    fn gain(&mut self, power: f32, sensitivity: Sensitivity) -> f32 {
        // Decibels above the floor where the waveform starts to move. It is
        // fully open 6 dB later.
        const WIDTH: f32 = 6.;
        let threshold = match sensitivity {
            Sensitivity::Low => 9.,
            // The least room noise shown plus speech hidden, when tuned.
            Sensitivity::Medium => 3.5,
            Sensitivity::High => -1.,
        };
        self.observe(power);
        let ratio = power / self.floor;
        // A shout must not hold the gate open longer than ordinary speech.
        let cap = 10_f32.powf((threshold + WIDTH + 3.) / 10.);
        self.envelope += 0.2 * (ratio.min(cap) - self.envelope);
        // A strong onset skips the envelope in the very first 5 ms bin.
        let signal = 10. * self.envelope.max(0.5 * ratio).max(1e-9).log10();
        let t = ((signal - threshold) / WIDTH).clamp(0., 1.);
        // Let gain fall over about 50 ms so small gaps don't break syllables.
        self.gain = (t * t * (3. - 2. * t)).max(self.gain * 0.9);
        self.gain
    }
}

pub(super) struct Meter {
    /// Applies from the next audio on. History keeps what was already drawn.
    pub(super) sensitivity: Sensitivity,
    room: Room,
    history: [Point; SAMPLES],
    cursor: usize,
    lag: f64,
    silence: f64,
}

impl Default for Meter {
    fn default() -> Self {
        Self::new(Sensitivity::default())
    }
}

impl Meter {
    pub(super) fn new(sensitivity: Sensitivity) -> Self {
        Self {
            sensitivity,
            room: Room::default(),
            history: [Point::default(); SAMPLES],
            cursor: 0,
            lag: HEADROOM,
            silence: 0.,
        }
    }

    fn push(&mut self, bin: VoiceBin) {
        let previous = self.history[self.cursor];
        let power = bin.rms * bin.rms;
        let (gain, voice) = if power.is_finite() {
            let gain = self.room.gain(power, self.sensitivity);
            // Draw only what the sound adds to the room. The high-pass also
            // takes some of a low voice, so restore its usual height.
            let added = (1. - self.room.floor / power.max(1e-12)).max(0.);
            (gain, 1.25 * added.sqrt())
        } else {
            (0., 0.)
        };
        let level = gain * normalize_rms_level(voice * bin.rms);
        // Fast onsets and a longer release between syllables. One fixed
        // 5 ms step gives time constants of about 8 ms and 54 ms.
        let factor = if level > previous.level { 0.47 } else { 0.088 };
        self.cursor = (self.cursor + 1) % SAMPLES;
        self.history[self.cursor] = Point {
            level: previous.level + factor * (level - previous.level),
            high: gain * normalize_rms_level(voice * bin.high * 0.5),
            low: gain * normalize_rms_level(voice * bin.low * 0.5),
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
    use crate::capture::voice_bins;

    /// Hum, hiss and rumble through the same path as the audio worker.
    fn room_noise(seconds: usize, amplitude: impl Fn(f32) -> f32) -> Vec<f32> {
        use std::f32::consts::TAU;
        let mut seed = 98_u32;
        let mut filtered = 0.;
        (0..seconds * 16_000)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let hiss = (seed >> 8) as f32 / 8388608. - 1.;
                filtered += 0.08 * (hiss - filtered);
                let t = i as f32 / 16_000.;
                amplitude(t) * (0.7 * (TAU * 60. * t).sin() + 0.5 * hiss + 2. * filtered)
            })
            .collect()
    }

    #[test]
    fn a_fan_with_hum_and_hiss_settles_on_bars_fills_and_traces() {
        // Step up the fan halfway.
        let audio = room_noise(4, |t| if t < 2. { 0.004 } else { 0.012 });
        let mut meter = Meter::default();
        for (i, bin) in voice_bins(&audio, 0).enumerate() {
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

    /// A laptop fan: the room noise above plus blade whine, which the voice
    /// band keeps. An amplitude of 0.07 is about −26 dBFS after the filter.
    fn fan_noise(seconds: usize, amplitude: impl Fn(f32) -> f32) -> Vec<f32> {
        let whine = std::f32::consts::TAU * 1900.;
        let mut audio = room_noise(seconds, &amplitude);
        for (i, sample) in audio.iter_mut().enumerate() {
            let t = i as f32 / 16_000.;
            *sample += 0.3 * amplitude(t) * (whine * t).sin();
        }
        audio
    }

    #[test]
    fn a_loud_fan_rests_from_the_first_half_second() {
        for amplitude in [0.02, 0.07, 0.12] {
            let mut meter = Meter::default();
            for (i, bin) in voice_bins(&fan_noise(8, |_| amplitude), 0).enumerate() {
                meter.push(bin);
                if i >= 130 {
                    let level = meter.at(-HEADROOM);
                    assert!(level < 0.05, "{amplitude} at {i}: {level}");
                }
            }
        }
    }

    /// The fan speeds up to a loud −29 dBFS while someone keeps talking.
    #[test]
    fn a_fan_that_speeds_up_mid_sentence_settles_and_speech_still_shows() {
        let mut audio = fan_noise(18, |t| 0.002 * 25_f32.powf(((t - 2.) / 6.).clamp(0., 1.)));
        // Syllables of 0.3 s, with a 0.2 s gap after each.
        for (i, sample) in audio.iter_mut().enumerate() {
            let t = i as f32 / 16_000.;
            if t % 0.5 < 0.3 {
                *sample += 0.25 * (std::f32::consts::TAU * 220. * t).sin();
            }
        }
        let mut meter = Meter::default();
        for (i, bin) in voice_bins(&audio, 0).enumerate() {
            meter.push(bin);
            let level = meter.at(-HEADROOM);
            match i % 100 {
                40 => assert!(level > 0.5, "speech hidden at {i}: {level}"),
                // Five seconds after the fan reaches full speed.
                99 if i >= 2600 => assert!(level < 0.05, "fan shows at {i}: {level}"),
                _ => {}
            }
        }
    }

    /// Chatter in the next room rises and falls, unlike a fan. Each step up in
    /// sensitivity may show more of it. None may hide clear speech.
    #[test]
    fn sensitivity_decides_how_much_of_an_uneven_room_shows() {
        let audio = room_noise(12, |t| {
            0.006 * (1. + 0.8 * (t * 9.).sin() * (t * 2.3).cos())
        });
        let run = |sensitivity| {
            let mut meter = Meter::new(sensitivity);
            let mut room = 0.;
            for (i, bin) in voice_bins(&audio, 0).enumerate() {
                meter.push(bin);
                if i >= 400 {
                    room += meter.at(-HEADROOM) / 2000.;
                }
            }
            let mut heard = VoiceFrame {
                count: 1,
                ..VoiceFrame::default()
            };
            heard.bins[0] = VoiceBin {
                rms: 0.05,
                high: 0.12,
                low: 0.1,
            };
            for _ in 0..12 {
                meter.advance(PERIOD, &heard);
            }
            assert!(meter.at(0.) > 0.5, "{sensitivity:?} hid speech");
            room
        };
        let [low, medium, high] = Sensitivity::ALL.map(run);
        assert!(low <= medium && medium < 0.05, "{low} {medium}");
        assert!(high > 1.5 * medium, "{high} {medium}");
    }

    #[test]
    fn speech_opens_immediately_and_small_gaps_do_not_chop_syllables() {
        let mut room = Room::default();
        let mut gain = |rms: f32| room.gain(rms * rms, Sensitivity::Medium);
        assert_eq!(gain(0.02), 1., "first word");
        for _ in 0..300 {
            gain(0.004);
        }
        assert!(gain(0.004) < 0.001);
        assert!(gain(0.02) > 0.9, "first consonant after a pause");
        assert!(gain(0.004) > 0.8);
        // Even long, unchanging voiced levels must not become the floor.
        for _ in 0..500 {
            assert_eq!(gain(0.035), 1.);
        }
        for _ in 0..120 {
            gain(0.004);
        }
        assert!(gain(0.004) < 0.001);
        for _ in 0..200 {
            gain(0.001);
        }
        assert_eq!(gain(0.005), 1., "soft word in a quieter room");
    }

    #[test]
    fn talking_from_the_first_sample_does_not_become_the_room() {
        let mut meter = Meter::default();
        for i in 0..400 {
            // Steady syllables with gaps, loud enough to fill the first second.
            let rms = if i % 50 < 30 { 0.04 } else { 0.006 };
            meter.push(VoiceBin {
                rms,
                high: 2. * rms,
                low: 2. * rms,
            });
            if i % 50 == 20 {
                assert!(meter.history[meter.cursor].level > 0.5, "hidden at {i}");
            }
        }
    }

    #[test]
    fn a_broken_sample_leaves_the_meter_working() {
        let bin = |rms| VoiceBin {
            rms,
            high: rms,
            low: rms,
        };
        let mut meter = Meter::default();
        meter.push(bin(f32::NAN));
        assert_eq!(meter.history[meter.cursor].level, 0.);
        meter.push(bin(0.05));
        assert!(meter.history[meter.cursor].level > 0.2);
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
        let floor = meter.room.floor;
        assert!((floor - 1.4 * 0.009 * 0.009).abs() < 1e-6);
        frame.bins[2] = VoiceBin {
            rms: 0.09,
            high: 0.28,
            low: 0.12,
        };
        meter.advance(0.03, &frame);
        assert_eq!(meter.room.floor, floor);
        assert!(meter.peaks(0.005).0 > 0.99);
        let bins = meter.room.bins;
        for _ in 0..20 {
            meter.advance(1. / 120., &VoiceFrame::default());
        }
        assert_eq!(meter.room.bins, bins, "a missing sample is not room noise");
        assert_eq!(meter.room.floor, floor);

        let mut fresh = Meter::default();
        fresh.push(VoiceBin {
            rms: 0.02,
            high: 0.04,
            low: 0.03,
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
        assert_eq!(a.room.floor, b.room.floor);
        assert_eq!(a.room.gain, b.room.gain);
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
