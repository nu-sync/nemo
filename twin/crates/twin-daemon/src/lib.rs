//! Greenfield Live Dictation Daemon (`twin-daemon`).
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
//! - Constrained `Offline.tla` model download helper (`downloader` + `model_store` + `sandbox`),
//!   owner-only `0600` control socket (`control`), sandboxed one-shot CLI `transcribe`,
//!   persistent `0600` settings (`settings`), native AppKit Settings & Setup/Repair panes
//!   (`preferences` + `window_style`), macOS permissions/startup/sound cues, and content-free
//!   `0600` background telemetry (`telemetry`).

pub mod audio_devices;
pub mod capture;
pub mod control;
pub mod delivery;
pub mod downloader;
pub mod engine_launcher;
pub mod engine_worker;
pub mod format;
pub mod hotkey;
pub mod model_store;
pub mod paths;
pub mod permissions;
pub mod preferences;
pub mod sandbox;
pub mod settings;
pub mod sounds;
pub mod startup;
pub mod state;
pub mod telemetry;
pub mod transcribe;
pub mod ui;
pub mod window_style;
