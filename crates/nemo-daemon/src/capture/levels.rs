//! A bounded, single-writer mailbox for the recording meter. Only aggregate
//! levels cross to AppKit. Both sides can proceed without waiting for the other.
use std::{
    cell::Cell,
    sync::atomic::{AtomicU64, Ordering},
};

const SAMPLES: usize = 80; // 5 ms at 16 kHz
const CAPACITY: usize = 32;

#[derive(Default, Copy, Clone, Debug)]
pub struct VoiceBin {
    pub rms: f32,
    /// Positive peak and magnitude of the negative peak, respectively.
    pub high: f32,
    pub low: f32,
}

impl VoiceBin {
    pub fn from_samples(samples: &[f32]) -> Self {
        let mut bin = Self::default();
        let mut power = 0.;
        for &v in samples {
            power += v * v;
            bin.high = bin.high.max(v);
            bin.low = bin.low.max(-v);
        }
        bin.rms = (power / samples.len().max(1) as f32).sqrt();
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
        for i in start..end {
            let bin = VoiceBin::from_samples(&samples[i * SAMPLES..(i + 1) * SAMPLES]);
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
        assert!((bin.rms - (0.97f32 / 80.).sqrt()).abs() < 0.00002);
        assert!((bin.high - 0.9).abs() < 0.00002);
        assert!((bin.low - 0.4).abs() < 0.00002);
        assert_eq!(frame.bins[1].rms, 0.);
        assert_eq!(meter.read(&cursor).count, 0);
    }

    #[test]
    fn a_stalled_reader_gets_only_recent_bins_in_order_and_reset_isolates_sessions() {
        let meter = MeterLevel::default();
        let cursor = Cell::new(0);
        let mut samples = [0.; SAMPLES * 40];
        for (i, bin) in samples.chunks_mut(SAMPLES).enumerate() {
            bin.fill(i as f32 / 40.);
        }
        meter.publish(&samples[..8 * SAMPLES], 0);
        meter.publish(&samples, 8 * SAMPLES);
        let frame = meter.read(&cursor);
        assert_eq!(frame.count, CAPACITY);
        for (i, bin) in frame.bins.iter().enumerate() {
            assert!((bin.rms - (i + 8) as f32 / 40.).abs() < 0.00002);
        }
        meter.reset();
        meter.publish(&[0.75; SAMPLES], 0);
        let frame = meter.read(&cursor);
        assert_eq!(frame.count, 1);
        assert!((frame.bins[0].rms - 0.75).abs() < 0.00002);
        meter.reset();
        assert_eq!(meter.read(&Cell::new(0)).count, 0);
    }
}
