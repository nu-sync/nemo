//! A bounded, single-writer mailbox for the recording meter. Only aggregate
//! levels cross to AppKit. Both sides can proceed without waiting for the other.
use std::{
    cell::Cell,
    sync::atomic::{AtomicU64, Ordering},
};

const SAMPLES: usize = 80; // 5 ms at 16 kHz
const CAPACITY: usize = 32;
/// Audio replayed ahead of the first bin so the filter has settled (10 ms).
const SETTLE: usize = 2 * SAMPLES;

/// A second-order Butterworth high-pass at 150 Hz for 16 kHz audio. Mains hum
/// and handling rumble sit below it. A 5 ms bin holds only part of a cycle of
/// hum, so an unfiltered meter flickers even when the room is steady.
/// The filter only feeds the meter, never the recording.
struct VoiceBand {
    s1: f32,
    s2: f32,
}

impl VoiceBand {
    const B0: f32 = 0.959_203_1;
    const A1: f32 = -1.916_741_2;
    const A2: f32 = 0.920_071_4;

    /// Start as if the first sample had always been there.
    fn settled_at(x: f32) -> Self {
        Self {
            s1: -Self::B0 * x,
            s2: Self::B0 * x,
        }
    }

    fn next(&mut self, x: f32) -> f32 {
        let y = Self::B0 * x + self.s1;
        self.s1 = -2. * Self::B0 * x - Self::A1 * y + self.s2;
        self.s2 = Self::B0 * x - Self::A2 * y;
        y
    }
}

/// Measure complete 5 ms bins from `first` on. The filter replays a little
/// earlier audio instead of keeping state, so a skipped bin cannot upset it.
pub fn voice_bins(samples: &[f32], first: usize) -> impl Iterator<Item = VoiceBin> + '_ {
    let start = (first * SAMPLES).min(samples.len());
    let lead = start.saturating_sub(SETTLE);
    let mut band = VoiceBand::settled_at(samples.get(lead).copied().unwrap_or(0.));
    for &x in &samples[lead..start] {
        band.next(x);
    }
    samples[start..]
        .chunks_exact(SAMPLES)
        .map(move |chunk| VoiceBin::from_samples(chunk.iter().map(|&x| band.next(x))))
}

#[derive(Default, Copy, Clone, Debug)]
pub struct VoiceBin {
    pub rms: f32,
    /// Positive peak and magnitude of the negative peak, respectively.
    pub high: f32,
    pub low: f32,
}

impl VoiceBin {
    fn from_samples(samples: impl ExactSizeIterator<Item = f32>) -> Self {
        let mut bin = Self::default();
        let mut power = 0.;
        let count = samples.len().max(1);
        for v in samples {
            power += v * v;
            bin.high = bin.high.max(v);
            bin.low = bin.low.max(-v);
        }
        bin.rms = (power / count as f32).sqrt();
        bin
    }

    // Linear 16-bit magnitudes retain detail well below the meter noise floor.
    fn pack(self) -> u64 {
        let q = |x: f32| (x.clamp(0., 1.) * 65535.).round() as u64;
        q(self.rms) | (q(self.high) << 16) | (q(self.low) << 32)
    }

    fn unpack(word: u64) -> Self {
        let q = |x: u64| f32::from(x as u16) / 65535.;
        Self {
            rms: q(word),
            high: q(word >> 16),
            low: q(word >> 32),
        }
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct VoiceFrame {
    /// Only the prefix through `count` contains new 5 ms bins, oldest first.
    pub bins: [VoiceBin; CAPACITY],
    pub count: usize,
}

// A new session starts at a fresh 2^32 boundary. The low word counts
// completed bins (at most 24,000 per recording).
const SESSION: u64 = 1 << 32;
const WRITING: u64 = u64::MAX;

#[derive(Default)]
pub(super) struct MeterLevel {
    head: AtomicU64,
    bins: [AtomicU64; CAPACITY],
}

impl MeterLevel {
    pub(super) fn reset(&self) {
        let session = self.head.load(Ordering::Relaxed) / SESSION;
        self.head.store((session + 1) << 32, Ordering::Release);
    }

    pub(super) fn publish(&self, samples: &[f32], previous_len: usize) {
        // An unfinished bin stays in the worker's existing recording buffer.
        // Even after a long stall, do at most one mailbox's worth of work.
        let end = samples.len() / SAMPLES;
        let start = (previous_len / SAMPLES).max(end.saturating_sub(CAPACITY));
        if start == end {
            return;
        }
        let session = self.head.load(Ordering::Relaxed) & !(SESSION - 1);
        self.head.store(WRITING, Ordering::Relaxed);
        for (i, bin) in (start..end).zip(voice_bins(samples, start)) {
            self.bins[i % CAPACITY].store(bin.pack(), Ordering::Release);
        }
        self.head.store(session | end as u64, Ordering::Release);
    }

    pub(super) fn read(&self, cursor: &Cell<u64>) -> VoiceFrame {
        let mut frame = VoiceFrame::default();
        let head = self.head.load(Ordering::Acquire);
        if head == WRITING || head == cursor.get() {
            return frame;
        }
        let session = head & !(SESSION - 1);
        let start = cursor
            .get()
            .max(session)
            .max(head.saturating_sub(CAPACITY as u64));
        for i in start..head {
            let word = self.bins[i as usize % CAPACITY].load(Ordering::Acquire);
            frame.bins[frame.count] = VoiceBin::unpack(word);
            frame.count += 1;
        }
        // A concurrent drain or reset can replace a slot during the copy.
        // Leave the cursor untouched and collect on the next display frame.
        if self.head.load(Ordering::Acquire) != head {
            return VoiceFrame::default();
        }
        cursor.set(head);
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The highest pitch at 16 kHz, which passes the filter unchanged.
    fn tone(samples: &mut [f32], level: f32) {
        for (i, v) in samples.iter_mut().enumerate() {
            *v = if i % 2 == 0 { level } else { -level };
        }
    }

    #[test]
    fn hum_fades_while_voices_keep_their_level_however_audio_arrives() {
        let wave = |hz: f32| -> Vec<f32> {
            (0..16_000)
                .map(|i| 0.1 * (std::f32::consts::TAU * hz * i as f32 / 16_000.).sin())
                .collect()
        };
        let level = |hz| {
            let bins: Vec<_> = voice_bins(&wave(hz), 0).skip(20).collect();
            assert_eq!(bins.len(), 180);
            let power: f32 = bins.iter().map(|b| b.rms * b.rms).sum();
            (power / 180.).sqrt() / (0.1 / 2_f32.sqrt())
        };
        assert!(level(60.) < 0.17, "hum passed at {}", level(60.));
        assert!(level(30.) < 0.05);
        for hz in [300., 1000., 4000.] {
            assert!((level(hz) - 1.).abs() < 0.04, "{hz} Hz at {}", level(hz));
        }
        // A late drain replays 10 ms of audio instead of carrying state.
        let mut audio = wave(60.);
        for (a, b) in audio.iter_mut().zip(wave(700.)) {
            *a += 0.2 * b + 0.05;
        }
        let whole: Vec<_> = voice_bins(&audio, 0).collect();
        for first in [1, 7, 50, 199] {
            let bin = voice_bins(&audio, first).next().unwrap();
            assert!((bin.rms - whole[first].rms).abs() < 0.0005, "bin {first}");
        }
        assert_eq!(voice_bins(&audio, 200).count(), 0);
        assert_eq!(voice_bins(&[], 3).count(), 0);
    }

    #[test]
    fn bins_follow_audio_time_across_drains_and_retain_both_peaks() {
        let meter = MeterLevel::default();
        let cursor = Cell::new(0);
        let mut samples = [0.; 2 * SAMPLES];
        samples[3] = 0.9;
        samples[35] = -0.4;
        meter.publish(&samples[..37], 0);
        assert_eq!(meter.read(&cursor).count, 0);
        meter.publish(&samples, 37);
        let frame = meter.read(&cursor);
        assert_eq!(frame.count, 2);
        let bin = frame.bins[0];
        // The high-pass keeps 96% of an impulse and rings faintly after it.
        assert!((bin.rms - 0.96 * (0.97f32 / 80.).sqrt()).abs() < 0.005);
        assert!((bin.high - 0.96 * 0.9).abs() < 0.001);
        assert!((bin.low - 0.96 * 0.4).abs() < 0.05);
        assert!(frame.bins[1].rms < 0.01);
        assert_eq!(meter.read(&cursor).count, 0);
    }

    #[test]
    fn a_stalled_reader_gets_only_recent_bins_in_order_and_reset_isolates_sessions() {
        let meter = MeterLevel::default();
        let cursor = Cell::new(0);
        let mut samples = [0.; SAMPLES * 40];
        for (i, bin) in samples.chunks_mut(SAMPLES).enumerate() {
            tone(bin, i as f32 / 40.);
        }
        meter.publish(&samples[..8 * SAMPLES], 0);
        meter.publish(&samples, 8 * SAMPLES);
        let frame = meter.read(&cursor);
        assert_eq!(frame.count, CAPACITY);
        for (i, bin) in frame.bins.iter().enumerate() {
            assert!((bin.rms - (i + 8) as f32 / 40.).abs() < 0.005);
        }
        meter.reset();
        let mut next = [0.; SAMPLES];
        tone(&mut next, 0.75);
        meter.publish(&next, 0);
        let frame = meter.read(&cursor);
        assert_eq!(frame.count, 1);
        assert!((frame.bins[0].rms - 0.75).abs() < 0.05);
        meter.reset();
        assert_eq!(meter.read(&Cell::new(0)).count, 0);
    }
}
