# Nemo Twin (`twin/`)

Greenfield Rust 2024 + Apple Silicon MLX dictation workspace powered by **Cohere Transcribe 2 (2B)** (`CohereLabs/cohere-transcribe-2.0`, Apache 2.0, pinned rev `48365bd`, 4.3 GB download, ~4.9 GB resident RAM — runs comfortably on 16 GB+ Apple Silicon Macs).

## Architecture
- `crates/twin-protocol`: Frozen binary Unix domain socket wire protocol (`NTM2`) with `FLAG_WANT_DRAFT` (bit 0) and `FLAG_CLEAN_MODE` (bit 1), incremental IEEE CRC-32, and 48-byte binary stage telemetry (`FinalMetrics`).
- `crates/twin-audio`: Lock-free SPSC ring buffer + exact 385-tap Accelerate `vDSP_dotprD` streaming 48→16 kHz FIR resampler (bit-exact with full-buffer decimation).
- `crates/twin-app` (`nemo-twin`): Single-engine Rust CLI & supervisor for offline transcription and 1× paced streaming replay (`transcribe`, `replay`, `--clean` default ON / `--verbatim` toggle), fail-closed Seatbelt `local-only.sb`, zero-poll readiness pipe, confirmed `killpg`/`wait` reaping (`Fast.tla`), and `STOP_TAIL` UDS finalization.
- `crates/twin-daemon` (`nemo-twin-daemon` / official `nemo`): macOS menu-bar live dictation daemon & CLI supporting both side-by-side Twin (`com.nemo.twin`, `~/Library/Application Support/NemoTwin`) and official Nemo (`computer.nemo.dictate`, `~/Library/Application Support/Nemo`) identities:
  - Lock-free CoreAudio (`cpal`) -> SPSC ring (`twin-audio::spsc`) -> persistent `twin-audio-worker` (20 ms drain, 48→16 kHz vDSP FIR, peak silence & incremental CRC-32, 50 ms `AUDIO_16K` deltas, off-critical-path stream teardown).
  - Event-driven CoreAudio HAL device listener (`AudioObjectAddPropertyListenerBlock`), zero polling loops.
  - Zero-idle-wakeup Right Option hotkey (`FlagsChanged` only while idle; dynamic chord/Escape monitors only while held or active).
  - Persistent single-helper `twin-engine-worker` (`Fast.tla` `helpers <= 1`, confirmed `killpg(SIGKILL)` + `wait()`, `Offline.tla` fail-closed Seatbelt `local-only.sb`, self-pipe `poll(2)` cancel wakeup, idle auto-unload) with direct-from-worker `NSPasteboard` + `CGEventPost(Cmd+V)` delivery and background buffered JSON telemetry (`twin-telemetry`).
  - Constrained `Offline.tla` model download helper (`download-worker` + `download_only` Seatbelt sandbox denying `device-microphone`, `process-exec`, and non-model file reads; pinned 5-file `48365bd` SHA-256 manifest + HTTPS Hugging Face/XetHub host allowlist + confirmed retirement before inference).
  - Owner-only `0600` Unix control socket (`control.sock` + `daemon.lock` single-instance `flock`) with full CLI control (`identity`, `status [--json]`, `readiness`, `permissions`, `start`, `stop`, `cancel`, `copy-last`, `warm`, `unload`, `settings`, `setup`, `quit [--if-idle]`, `config`, `transcribe [--json] [--clean|--verbatim]`, `model <status|verify|download>`, and offscreen `preview-overlay` / `preview-preferences` renderers).
  - Persistent atomic `0600` `settings.json` (**Clean transcript** ON by default, toggleable live with zero engine restart), native AppKit **Settings** & **Setup & Repair** panes (`nemo-design-system` shared geometry), off-critical-path sound cues (`SoundPlayer`), and `SMAppService` launch-on-startup integration.
- `engine/`: Offline locked Python 3.12 + MLX 0.32.4 (`engine/twin-engine.py.lock`) Cohere Transcribe 2 (2B) rolling inference engine (`twin_engine/{cohere_v2,cohere_scheduler,protocol,server}.py`):
  - Single-graph 48-layer BF16 FastConformer encoder with exact in-place fusions + in-memory 8-bit (`group_size=64`) 8-layer GQA Transformer decoder (`NEMO_COHERE_DECODER_Q8=1`).
  - Rolling background drafts during speech (~400 ms cadence + pause-settling preview) with `<1 ms` `Decision.SPEAKER` fast-accept on settled trailing silence and 1-pass parallel teacher-forced `verify_and_continue` (`Decision.SCORE`, mathematically exact vs full greedy decode) on abrupt endings.
  - Per-request Clean vs Verbatim prompt selection via `FLAG_CLEAN_MODE` (zero restart on toggle).
- `crates/twin-packager` (`nemo-twin-packager`): Builds and signs self-contained `NemoTwin.app` (`--mode twin`) or official `Nemo.app` (`--mode official`) bundles containing the release binary, bundled `twin-engine/` + `local-only.sb`, licenses (`Nemo-MIT.txt`, `Handy-MIT.txt`, `Cohere-Transcribe-2-Apache-2.0.txt`), pinned `model-manifest.json`, and `install-receipt.json`, verified via `codesign --verify --deep --strict`.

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

## Streaming Replay & Transcription Commands
```sh
twin/target/release/nemo-twin replay --drafts --json path/to/clip.wav
twin/target/release/nemo-twin replay --verbatim --drafts --json path/to/clip.wav
twin/target/release/nemo-twin transcribe --json path/to/clip.wav
```
