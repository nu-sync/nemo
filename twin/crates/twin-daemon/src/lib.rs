//! Greenfield Milestone 1 Live Dictation Daemon (`twin-daemon`).
//!
//! Architecture:
//! - Lock-free CoreAudio capture (`cpal`) -> SPSC ring (`twin_audio::spsc`) -> persistent
//!   `twin-audio-worker` (20 ms drain, 48->16 kHz vDSP FIR, incremental peak silence & CRC-32,
//!   50 ms `AUDIO_16K` deltas, off-critical-path stream teardown).
//! - Event-driven CoreAudio HAL device change listener (`AudioObjectAddPropertyListenerBlock`
//!   on `kAudioObjectSystemObject`), zero polling loops.
//! - Zero-idle-wakeup Right Option hotkey monitor (`FlagsChanged` only while idle; dynamic
//!   chord and Escape monitors active only while held or recording/transcribing).
//! - Persistent single-helper `twin-engine-worker` (`Fast.tla` `helpers <= 1`, confirmed
//!   `killpg(SIGKILL)` + `wait()`, `Offline.tla` fail-closed Seatbelt, self-pipe `poll(2)`
//!   cancellation, direct-from-worker `NSPasteboard` + `CGEventPost(Cmd+V)` delivery with
//!   zero UI runloop bounces, and idle auto-unload).
//! - Background buffered JSON telemetry thread (`twin-telemetry`, `0600` log, content-free).
//! - Minimal diffed menu bar (`Nemo Twin`) + non-activating floating recording/draft overlay.

pub mod audio_devices;
pub mod capture;
pub mod delivery;
pub mod engine_worker;
pub mod format;
pub mod hotkey;
pub mod paths;
pub mod sandbox;
pub mod state;
pub mod telemetry;
pub mod ui;
