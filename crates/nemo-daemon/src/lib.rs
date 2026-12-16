//! Live Dictation Daemon (`nemo-daemon`).
//!
//! Architecture:
//! - Lock-free CoreAudio capture (`cpal`) -> SPSC ring (`nemo_audio::spsc`) -> persistent
//!   `nemo-audio-worker` (20 ms drain, 48->16 kHz vDSP FIR, incremental peak silence & CRC-32,
//!   50 ms `AUDIO_16K` deltas, off-critical-path stream teardown).
//! - Event-driven CoreAudio HAL device change listener (`AudioObjectAddPropertyListenerBlock`
//!   on `kAudioObjectSystemObject`), zero polling loops.
//! - Zero-idle-wakeup Right Option hotkey monitor (`FlagsChanged` only while idle; dynamic
//!   chord and Escape monitors active only while held or recording/transcribing).
//! - Persistent single-helper `nemo-engine-worker` (`Fast.tla` `helpers <= 1`, confirmed
//!   `killpg(SIGKILL)` + `wait()`, `Offline.tla` fail-closed Seatbelt, self-pipe `poll(2)`
//!   cancellation, direct-from-worker `NSPasteboard` + `CGEventPost(Cmd+V)` delivery with
//!   zero UI runloop bounces, and idle auto-unload).
//! - Constrained `Offline.tla` model download helper (`downloader` + `model_store` + `sandbox`),
//!   owner-only `0600` control socket (`control`), sandboxed one-shot CLI `transcribe`,
//!   persistent `0600` settings (`settings`), native AppKit Settings & Setup/Repair panes
//!   (`preferences` + `window_style`), macOS permissions/startup/sound cues, and content-free
//!   `0600` background telemetry (`telemetry`).

pub mod audio_clip;
pub mod audio_devices;
pub mod capture;
pub mod control;
pub mod delivery;
pub mod downloader;
pub mod engine_launcher;
pub mod engine_runtime;
mod engine_stderr;
pub mod engine_worker;
pub mod format;
pub mod hotkey;
pub mod model_store;
pub mod paths;
pub mod permissions;
pub mod preferences;
pub mod preview;
pub mod sandbox;
pub mod session;
pub mod settings;
pub mod setup_prompt;
pub mod sounds;
pub mod startup;
pub mod state;
pub mod telemetry;
pub mod transcribe;
pub mod ui;
pub mod voice_cleanup;
pub mod window_style;

/// Request Apple Silicon Performance-core (`QOS_CLASS_USER_INTERACTIVE`) scheduling for
/// Stop-to-paste latency-critical worker threads (`nemo-audio-worker`, `nemo-engine-worker`).
#[cfg(target_os = "macos")]
pub fn set_thread_qos_user_interactive() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(
            qos_class: u32,
            relative_priority: libc::c_int,
        ) -> libc::c_int;
    }
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_thread_qos_user_interactive() {}

/// Request Efficiency-core (`QOS_CLASS_UTILITY`) scheduling for non-critical background
/// writers (`nemo-telemetry`) so disk logging never contends with P-core latency paths.
#[cfg(target_os = "macos")]
pub fn set_thread_qos_utility() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(
            qos_class: u32,
            relative_priority: libc::c_int,
        ) -> libc::c_int;
    }
    const QOS_CLASS_UTILITY: u32 = 0x11;
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_thread_qos_utility() {}

/// Scale macOS `AF_UNIX` socket buffers above the 8 KiB kernel default (`256 KiB` send/recv)
/// and suppress `SIGPIPE` so `StopTail`/`FullAudio` frames never ping-pong across 8 KiB chunks.
pub fn tune_uds_socket(fd: std::os::fd::RawFd) {
    const BUF_BYTES: libc::c_int = 256 * 1024;
    let one: libc::c_int = 1;
    unsafe {
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            (&BUF_BYTES as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            (&BUF_BYTES as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        #[cfg(target_os = "macos")]
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}
