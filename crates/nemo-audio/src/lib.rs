pub mod resample;
pub mod spsc;
pub mod taps;
pub mod wav;

pub const CAPTURE_RATE: u32 = 48_000;
pub const MODEL_RATE: u32 = 16_000;
pub const SILENCE_FLOOR: f32 = 0.001;
