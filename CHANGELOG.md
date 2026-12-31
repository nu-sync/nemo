# Changelog

## Unreleased

- Raise the recording limit from two minutes to ten. The last ten seconds still count down before Nemo stops and pastes.
- Fix long dictations losing their ending. When you spoke for more than about 36 seconds without pausing at the end of a sentence, the native engine ignored everything after that point, so the live preview froze and the rest never reached your text. Nemo now transcribes long speech in chunks of up to 35 seconds, split at quiet points, and an install fails its health check if a 100-second recording loses words.
- Keep the recording waveform calm while you are silent. It now ignores low hum, tracks the room over five seconds, settles under a loud or accelerating fan and has a **Sensitivity** setting (Low, Medium or High) in **Settings → Customization**. Medium is the recommended default. Recordings and transcripts are unchanged.
- Add `cargo xtask setup-signing` to create and trust a local self-signed `"Nemo Local Signing"` certificate (100% offline signing, no Apple Developer account required) so macOS permissions survive rebuilds; automatically clear stale Accessibility TCC entries on identity-changing `--allow-permission-reset` upgrades, and streamline **Setup & Repair** with 1-click **Reset & Open Accessibility…** and automatic paste-activation relaunch.
- Unify the Cargo workspace at the repository root (`crates/nemo-*`, `xtask/`), move the Python engine to `engine/` and Seatbelt profiles to `sandbox/`, and remove the transitional `twin/` directory and dual-identity flags.
- Switch Nemo exclusively to **Cohere Transcribe 2 (2B)** (`CohereLabs/cohere-transcribe-2.0`, Apache 2.0) on the streaming MLX engine (`engine/`), cutting model download size from ~19.5 GB to **4.3 GB**, peak RAM by **74.5%** (`19.20 -> 4.89 GiB`, enabling 16 GB+ Macs), preview GPU work by **53.5%**, and LibriSpeech-150 WER from `2.40%` to `2.03%`.
- Enable **Clean transcript** (`FLAG_CLEAN_MODE`) by default to remove `"uh"`/`"um"` fillers and repeated words, with zero-restart live toggling in Settings (`Clean transcript`) or via `set-clean on|off` / `--verbatim`.
- Add `nemo quit --if-idle` safe-quit support to the daemon and offscreen `nemo preview-preferences` PNG rendering for Settings and Setup & Repair visual verification.
- Remove the retired Nemotron 30B engine, legacy v1 `nemo-dictate` app (`src/`, `scripts/nemo_fast/`, `--legacy` flags), and legacy model manifest entries; bundle `Cohere-Transcribe-2-Apache-2.0.txt` in `Nemo.app`.
- Document M5 Max benchmarks ([Cohere Transcribe 2 engine & benchmarks](docs/cohere-transcribe-2-prototype.md)) and the rejected [encoder-windowing experiment](docs/next-optimization-encoder-windowing.md).
- Promote the native macOS dictation daemon and streaming MLX engine to the official `Nemo.app` built and installed by `cargo xtask`, syncing the locked `uv` runtime automatically during `cargo xtask install`.
- Show a native recording and transcription indicator above the Dock with upward-growing live drafts.
- Log structured JSON events (`daemon.log`) carrying timestamps, app build, dictation ID, speech profile, and timings without recording transcript text; summarize with `scripts/telemetry-report.py`.

## 0.2.0

- Local Nemotron dictation on Apple Silicon Macs running macOS 26 or newer.
- Global shortcut, native settings, model management, and automatic paste.
