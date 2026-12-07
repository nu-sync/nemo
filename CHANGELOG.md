# Changelog

## Unreleased

- Promote the new native macOS dictation daemon and streaming MLX engine (`twin/`) to the default `Nemo.app` built and installed by `cargo xtask`.
- Update source installation and upgrade documentation for `cargo xtask setup`, `cargo xtask install`, and `cargo xtask upgrade`, and sync the locked `uv` runtime automatically during `cargo xtask install`.
- Make [Nemo Fast](docs/nemo-fast.md) the preferred speech engine for new installs. It drafts locally while you speak and checks the complete recording at Stop.
- Preserve existing selections. MLX Audio, Rust/Metal and the built-in engine remain available as deprecated options. No model is removed.

- Show a native recording and transcription indicator above the Dock.
- Build, package, install, and check Nemo through a Rust Cargo workspace and `cargo xtask`.
- Share packaging and guarded installation between local development and Cargo bootstrap.
- Report the running daemon's executable fingerprint for post-install confirmation.
- Keep the model loaded, and the selected engine selected, after a dictation with no speech.
- Keep the model loaded through a dictation longer than the idle timeout, and when canceling while audio is finishing or text is being pasted.
- Canceling during the launch preload no longer makes Nemo fall back to the included engine.
- Log events carry a timestamp, the app version and build, a dictation ID, and the reason for a failure; each dictation ends with one `dictation` event naming its outcome.
- `scripts/telemetry-report.py` joins log events by dictation and summarizes outcomes, failure reasons and timings.

## 0.2.0

- Local Nemotron dictation on Apple Silicon Macs running macOS 26 or newer.
- Global shortcut, native settings, model management, and automatic paste.
