# Nemo Digital Twin (`twin/`)

Clean-room greenfield rewrite of Nemo anchored on PR #65's 4-bit in-place Nemotron 3.5 Transcribe 30B-A4B checkpoint (`cf036bb`), the 48 GB Mac memory budget (<= 38 GiB peak), English-only near-zero WER, and low-latency Stop-to-text finalization.

## Architecture (Milestone 0)
- `crates/twin-protocol`: Frozen 5-message binary UDS wire protocol (`NTM2`) + incremental IEEE CRC-32 + 48-byte binary stage telemetry.
- `crates/twin-audio`: Lock-free SPSC ring buffer + exact 385-tap Accelerate `vDSP_dotprD` streaming 48→16 kHz FIR resampler (bit-exact with full-buffer decimation).
- `crates/twin-app`: Lean single-engine Rust CLI & supervisor (`nemo-twin`), fail-closed Seatbelt `local-only.sb`, zero-poll readiness pipe, confirmed `killpg`/`wait` reaping (`Fast.tla`), and `STOP_TAIL` UDS finalization.
- `engine/`: Greenfield Stage-1 Two-Speed CTC-Gated Rolling MLX engine (`twin-engine`) with pinned offline lockfile (`engine/twin-engine.py.lock`, Python 3.12 + MLX 0.32.4):
  - Fast pulse (windowed 32L ASR-only + 0.8 ms / 0.11 GB pinned 50M CTC head, `overlap=32`) decoupled from event-driven 6-expert 30B-A4B commits (unwindowed on `<=16 s` commits, full 6-expert routing, `strict=True`, stock `mx.argmax`).
  - Selective pause-confirmation commit on idle pauses (`>=200 ms` on `<16 s`, `>=450 ms` on `>=16 s`) and 3–4-word exact ending anchor escalation in full-span `ctc.align_span()`.
  - Staged Stop finalizer (32L ASR + full-span CTC fast-accept first; skips 31L Sortformer when accepted; confirmed pause-commit speaker-inactive fallback; exact prefix-bridged 30B fallback).
  - Fused Metal kernels: `_ROWS4_FUSED` (in-place 4-bit + ReLU² epilogue), `twin_invert_order`, `twin_moe_combine`, direct BF16 `twin_suffix_scan_bf16`, `whole_from_instructions()` for <1 s clips, and verified MTP `k=2` Stop decode.
- `bench/compare-twins.py`: Paired A/B harness comparing installed `~/Applications/Nemo.app` (v1) vs `twin/target/release/nemo-twin` (v2) on the shared read-only `cf036bb` checkpoint with paired bootstrap 95% CIs, `libIOReport` SoC GPU+DRAM Joules, `phys_footprint` memory checks, and hashed-only privacy mode for retained recordings.

## Architecture (Milestone 1 & 2 — Live Daily-Driver Daemon & Packaging)
- `crates/twin-daemon` (`nemo-twin-daemon`): Lean macOS menu bar live dictation daemon & CLI supporting both side-by-side Twin (`com.nemo.twin`, `~/Library/Application Support/NemoTwin`) and promoted official Nemo (`computer.nemo.dictate`, `~/Library/Application Support/Nemo`) identities:
  - Lock-free CoreAudio (`cpal`) -> SPSC ring (`twin-audio::spsc`) -> persistent `twin-audio-worker` (20 ms drain, 48→16 kHz vDSP FIR, peak silence & incremental CRC-32, 50 ms `AUDIO_16K` deltas, off-critical-path stream teardown).
  - Event-driven CoreAudio HAL device listener (`AudioObjectAddPropertyListenerBlock` on `kAudioObjectSystemObject`), zero polling loops.
  - Zero-idle-wakeup Right Option hotkey (`FlagsChanged` only while idle; dynamic chord/Escape monitors only while held or active).
  - Persistent single-helper `twin-engine-worker` (`Fast.tla` `helpers <= 1`, confirmed `killpg(SIGKILL)` + `wait()`, `Offline.tla` fail-closed Seatbelt `local-only.sb`, self-pipe `poll(2)` cancel wakeup, idle auto-unload) with direct-from-worker `NSPasteboard` + `CGEventPost(Cmd+V)` delivery (zero UI runloop bounce, zero ephemeral thread spawns) and background buffered JSON telemetry (`twin-telemetry`).
  - Constrained `Offline.tla` model download helper (`download-worker` + `download_only` Seatbelt sandbox denying `device-microphone`, `process-exec`, and non-model file reads; pinned 25-file `cf036bb` SHA-256 manifest + HTTPS HuggingFace/XetHub host allowlist + confirmed retirement before inference).
  - Owner-only `0600` Unix control socket (`control.sock` + `daemon.lock` single-instance `flock`) with full CLI control (`identity`, `status [--json]`, `readiness`, `permissions`, `start`, `stop`, `cancel`, `copy-last`, `warm`, `unload`, `settings`, `setup`, `quit`, `config`, `transcribe [--json]`, `model <status|verify|download>`).
  - Persistent atomic `0600` `settings.json` (with lenient v1 `config.toml` fallback), native AppKit **Settings** & **Setup & Repair** panes (`nemo-design-system` shared geometry), off-critical-path sound cues (`SoundPlayer`), and `SMAppService` launch-on-startup integration.
- `crates/twin-packager` (`nemo-twin-packager`): Builds and signs self-contained `NemoTwin.app` (`--mode twin`) or official `Nemo.app` (`--mode official`) bundles containing the release binary, bundled `twin-engine/` + `local-only.sb`, licenses, pinned `model-manifest.json`, and `install-receipt.json`, verified via `codesign --verify --deep --strict`.

## Offline Setup & Verification
Sync the pinned Python 3.12 + MLX environment offline (zero network access; `engine/run-engine.sh` runs under `/usr/bin/sandbox-exec -f twin/local-only.sb`):
```sh
uv sync --quiet --offline --locked --script twin/engine/twin-engine.py
cd twin && cargo test --workspace --offline
cd twin && cargo clippy --workspace --all-targets --offline -- -D warnings
cd twin && cargo build --release --workspace --offline
uv run --no-project -m unittest discover -s twin/tests -v
uv run --no-project -m unittest twin/bench/test_compare_twins.py -v
```

## Paired A/B Benchmark Commands
```sh
uv run --no-project twin/bench/compare-twins.py --suite quick --abrupt-ms 50 --order v1-v2 --output artifacts/twin-ab-quick.json
uv run --no-project twin/bench/compare-twins.py --suite librispeech-150 --order abba --output artifacts/twin-ab-ls150.json
uv run --no-project twin/bench/compare-twins.py --suite librispeech-long --order abba --output artifacts/twin-ab-lslong.json
```
