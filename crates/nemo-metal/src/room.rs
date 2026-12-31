//! 8-band room-noise and pause detector ported from `engine/nemo_engine/room.py`.
//!
//! Measures 8 pitch bands every 10 ms (`HOP = 160`, `WINDOW = 320`) and tracks the
//! quietest 200 ms of the last 10 s as the room floor, enabling `Decision.SPEAKER`
//! (<1 ms fast-accept on settled pauses) and sentence-prefix freezing.

pub const SAMPLE_RATE: usize = 16_000;
pub const HOP: usize = 160; // 10 ms
pub const WINDOW: usize = 320; // 20 ms
pub const BANDS: usize = 8;

const BAND_EDGES_HZ: [f32; 9] = [
    100.0, 300.0, 600.0, 1000.0, 1600.0, 2500.0, 3800.0, 5500.0, 7900.0,
];
const OVER_ROOM_DB: [f32; BANDS] = [10.5, 9.5, 8.5, 7.5, 6.5, 5.5, 5.0, 4.5];
const OVER_ROOM_60MS_DB: [f32; BANDS] = [6.5, 5.5, 5.0, 4.5, 4.0, 4.0, 4.0, 4.0];
const LONG_HOPS: usize = 5;
const ROOM_HOPS: usize = 20;
const ROOM_MEMORY_HOPS: usize = 1000;
const VOICE_HOPS: usize = 5;
const VOICE_MEMORY_HOPS: usize = 3000;
const QUIET_SEARCH_HOPS: usize = 100;

#[inline]
fn db_to_power(db: f32) -> f32 {
    10.0f32.powf(db / 10.0)
}

#[repr(C)]
struct DSPSplitComplex {
    realp: *mut f32,
    imagp: *mut f32,
}

type FFTSetup = *mut std::ffi::c_void;

unsafe extern "C" {
    fn vDSP_create_fftsetup(log2n: usize, radix: i32) -> FFTSetup;
    fn vDSP_destroy_fftsetup(setup: FFTSetup);
    fn vDSP_ctoz(c: *const f32, ic: isize, z: *const DSPSplitComplex, iz: isize, n: usize);
    fn vDSP_fft_zrip(
        setup: FFTSetup,
        z: *const DSPSplitComplex,
        iz: isize,
        log2n: usize,
        direction: i32,
    );
}

const FFT_N: usize = 512;
const LOG2_FFT_N: usize = 9;

pub struct Room {
    samples: usize,
    hops: usize,
    power: Vec<[f32; BANDS]>,
    average: Vec<[f32; BANDS]>,
    level: Vec<f32>,
    held: Vec<f32>,
    started: Option<usize>,
    since: usize,
    floor: [f32; BANDS],
    voice: f32,

    hann: [f32; WINDOW],
    bin_band: [i8; FFT_N / 2 + 1],
    bin_scale: f32,
    over_room: [f32; BANDS],
    over_room_60ms: [f32; BANDS],
    wake_below_voice: f32,
    refuse_below_voice: f32,
    room_margin: f32,
    digital_silence: f32,
    voice_fade: Vec<f32>,
    fft_setup: FFTSetup,
}

unsafe impl Send for Room {}
unsafe impl Sync for Room {}

impl Drop for Room {
    fn drop(&mut self) {
        if !self.fft_setup.is_null() {
            unsafe { vDSP_destroy_fftsetup(self.fft_setup) };
        }
    }
}

impl Default for Room {
    fn default() -> Self {
        Self::new()
    }
}

impl Room {
    pub fn new() -> Self {
        let mut hann = [0.0f32; WINDOW];
        let mut hann_sq_sum = 0.0f64;
        for (n, dst) in hann.iter_mut().enumerate() {
            let v = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n as f64 / WINDOW as f64).cos());
            *dst = v as f32;
            hann_sq_sum += v * v;
        }
        // Normalize so a full-scale sine has band power ~0.5 (accounting for vDSP 2x FFT scale -> 0.25 power)
        let bin_scale = (2.0 / (WINDOW as f64 * hann_sq_sum)) as f32 * 0.25;

        let mut bin_band = [-1i8; FFT_N / 2 + 1];
        for (k, slot) in bin_band.iter_mut().enumerate() {
            let freq = (k as f32) * (SAMPLE_RATE as f32) / (FFT_N as f32);
            for b in 0..BANDS {
                if freq >= BAND_EDGES_HZ[b] && freq < BAND_EDGES_HZ[b + 1] {
                    *slot = b as i8;
                    break;
                }
            }
        }

        let mut over_room = [0.0f32; BANDS];
        let mut over_room_60ms = [0.0f32; BANDS];
        for b in 0..BANDS {
            over_room[b] = db_to_power(OVER_ROOM_DB[b]);
            over_room_60ms[b] = db_to_power(OVER_ROOM_60MS_DB[b]);
        }

        let voice_fade: Vec<f32> = (0..VOICE_MEMORY_HOPS)
            .map(|i| db_to_power(-0.05 * i as f32))
            .collect();
        let fft_setup = unsafe { vDSP_create_fftsetup(LOG2_FFT_N, 0) };

        Self {
            samples: 0,
            hops: 0,
            power: Vec::with_capacity(1024),
            average: Vec::with_capacity(1024),
            level: Vec::with_capacity(1024),
            held: Vec::with_capacity(1024),
            started: None,
            since: 0,
            floor: [f32::INFINITY; BANDS],
            voice: 0.0,
            hann,
            bin_band,
            bin_scale,
            over_room,
            over_room_60ms,
            wake_below_voice: db_to_power(-53.0),
            refuse_below_voice: db_to_power(-43.0),
            room_margin: db_to_power(10.0),
            digital_silence: db_to_power(-130.0),
            voice_fade,
            fft_setup,
        }
    }

    pub fn reset(&mut self) {
        self.samples = 0;
        self.hops = 0;
        self.power.clear();
        self.average.clear();
        self.level.clear();
        self.held.clear();
        self.started = None;
        self.since = 0;
        self.floor = [f32::INFINITY; BANDS];
        self.voice = 0.0;
    }

    fn band_power_window(&self, win: &[f32]) -> [f32; BANDS] {
        let mut buf = [0.0f32; FFT_N];
        for i in 0..WINDOW {
            buf[i] = win[i] * self.hann[i];
        }
        let mut realp = [0.0f32; FFT_N / 2];
        let mut imagp = [0.0f32; FFT_N / 2];
        let split = DSPSplitComplex {
            realp: realp.as_mut_ptr(),
            imagp: imagp.as_mut_ptr(),
        };
        unsafe {
            vDSP_ctoz(buf.as_ptr(), 2, &split, 1, FFT_N / 2);
            vDSP_fft_zrip(self.fft_setup, &split, 1, LOG2_FFT_N, 1);
        }
        let mut bands = [0.0f32; BANDS];
        for k in 1..(FFT_N / 2) {
            let b = self.bin_band[k];
            if b >= 0 {
                let p = (realp[k] * realp[k] + imagp[k] * imagp[k]) * self.bin_scale;
                bands[b as usize] += p;
            }
        }
        bands
    }

    pub fn push(&mut self, audio: &[f32]) {
        self.samples = audio.len();
        let new_hops = if audio.len() >= WINDOW {
            (audio.len() - WINDOW) / HOP + 1
        } else {
            0
        };
        let old = self.hops;
        if new_hops <= old {
            return;
        }
        self.hops = new_hops;

        for h in old..new_hops {
            let start = h * HOP;
            let bp = self.band_power_window(&audio[start..start + WINDOW]);
            let lvl: f32 = bp.iter().sum();
            self.power.push(bp);
            self.average.push([f32::INFINITY; BANDS]);
            self.level.push(lvl);
            self.held.push(0.0);

            if h + 1 >= VOICE_HOPS {
                let mut mn = f32::INFINITY;
                for &v in &self.level[h + 1 - VOICE_HOPS..=h] {
                    if v < mn {
                        mn = v;
                    }
                }
                self.held[h] = mn;
            }
            if self.started.is_none() && lvl > self.digital_silence {
                self.started = Some(h + 1);
            }
            if let Some(st) = self.started
                && h + 1 >= st + ROOM_HOPS
            {
                let mut avg = [0.0f32; BANDS];
                for p in &self.power[h + 1 - ROOM_HOPS..=h] {
                    for b in 0..BANDS {
                        avg[b] += p[b];
                    }
                }
                for a in &mut avg {
                    *a /= ROOM_HOPS as f32;
                }
                self.average[h] = avg;
            }
        }
        if self.started.is_some() {
            self.compare();
        }
    }

    fn compare(&mut self) {
        if self.hops == 0 {
            return;
        }
        let first_r = self
            .since
            .max(self.hops.saturating_sub(ROOM_MEMORY_HOPS))
            .min(self.hops - 1);
        let mut fl = [f32::INFINITY; BANDS];
        for avg in &self.average[first_r..self.hops] {
            for b in 0..BANDS {
                if avg[b] < fl[b] {
                    fl[b] = avg[b];
                }
            }
        }
        self.floor = fl;

        let floor_sum: f32 = self.floor.iter().sum();
        let first_v = self.hops.saturating_sub(VOICE_MEMORY_HOPS);
        let thresh = floor_sum * self.room_margin;
        let mut sounds_after = 0usize;
        let mut best_voice = 0.0f32;
        for h in (first_v..self.hops).rev() {
            let fade = self.voice_fade[sounds_after.min(VOICE_MEMORY_HOPS - 1)];
            let v = self.held[h] * fade;
            if v > best_voice {
                best_voice = v;
            }
            if self.level[h] > thresh {
                sounds_after += 1;
            }
        }
        self.voice = best_voice;
    }

    pub fn known(&self) -> bool {
        let floor_sum: f32 = self.floor.iter().sum();
        floor_sum.is_finite() && floor_sum * self.room_margin <= self.voice
    }

    fn hop_after(sample: usize) -> usize {
        if sample <= HOP {
            0
        } else {
            (sample - HOP).div_ceil(HOP)
        }
    }

    fn limits(&self, below_voice: f32) -> ([f32; BANDS], [f32; BANDS]) {
        let least = self.voice * below_voice;
        let mut lim = [0.0f32; BANDS];
        let mut long_lim = [0.0f32; BANDS];
        for b in 0..BANDS {
            lim[b] = (self.floor[b] * self.over_room[b]).max(least);
            long_lim[b] = (self.floor[b] * self.over_room_60ms[b]).max(least) * (LONG_HOPS as f32);
        }
        (lim, long_lim)
    }

    fn is_sound_hop(&self, h: usize, lim: &[f32; BANDS], long_lim: &[f32; BANDS]) -> bool {
        let p = &self.power[h];
        for b in 0..BANDS {
            if p[b] > lim[b] {
                return true;
            }
        }
        if h + 1 >= LONG_HOPS {
            let mut acc = [0.0f32; BANDS];
            for row in &self.power[h + 1 - LONG_HOPS..=h] {
                for b in 0..BANDS {
                    acc[b] += row[b];
                }
            }
            for b in 0..BANDS {
                if acc[b] > long_lim[b] {
                    return true;
                }
            }
        }
        false
    }

    pub fn quiet_ms(&self) -> f32 {
        if !self.known() || self.hops == 0 {
            return 0.0;
        }
        let (lim, long_lim) = self.limits(self.refuse_below_voice);
        let first = self.hops.saturating_sub(QUIET_SEARCH_HOPS);
        let mut last_sound = None;
        for h in (first..self.hops).rev() {
            if self.is_sound_hop(h, &lim, &long_lim) {
                last_sound = Some(h);
                break;
            }
        }
        let since = match last_sound {
            Some(h) => h * HOP + WINDOW - HOP / 2,
            None => first * HOP,
        };
        if self.samples > since {
            (self.samples - since) as f32 * 1000.0 / SAMPLE_RATE as f32
        } else {
            0.0
        }
    }

    pub fn first_sound(&self, sample: usize, for_stop: bool) -> Option<usize> {
        if !self.known() {
            return Some(sample);
        }
        let below = if for_stop {
            self.refuse_below_voice
        } else {
            self.wake_below_voice
        };
        let (lim, long_lim) = self.limits(below);
        let first = Self::hop_after(sample);
        for h in first..self.hops {
            if self.is_sound_hop(h, &lim, &long_lim) {
                return Some(h * HOP);
            }
        }
        None
    }

    /// Whether `span` of `audio` certainly has no speech. `false` until the room is known.
    pub fn is_quiet(&self, audio: &[f32], span: std::ops::Range<usize>) -> bool {
        self.known()
            && match self.first_sound(span.start, true) {
                Some(sound) => sound >= span.end,
                // The last few samples can be newer than the last measured hop.
                None => span.end < audio.len() || !self.has_sound_after(audio, span.start, true),
            }
    }

    pub fn has_sound_after(&self, audio: &[f32], sample: usize, for_stop: bool) -> bool {
        if !self.known() {
            return true;
        }
        let below = if for_stop {
            self.refuse_below_voice
        } else {
            self.wake_below_voice
        };
        let (lim, long_lim) = self.limits(below);
        let first = Self::hop_after(sample);
        for h in first..self.hops {
            if self.is_sound_hop(h, &lim, &long_lim) {
                return true;
            }
        }
        if for_stop && audio.len() >= WINDOW {
            let end = &audio[audio.len() - WINDOW..];
            let p_end = self.band_power_window(end);
            let mut mirrored = [0.0f32; WINDOW];
            mirrored[..HOP].copy_from_slice(&end[HOP..]);
            for i in 0..HOP {
                mirrored[HOP + i] = end[WINDOW - 1 - i];
            }
            let p_mir = self.band_power_window(&mirrored);
            for b in 0..BANDS {
                if p_end[b] > lim[b] || p_mir[b] > lim[b] {
                    return true;
                }
            }
        }
        false
    }
}
