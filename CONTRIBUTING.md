# Contributing to Nemo

Nemo targets Apple Silicon Macs (16 GB+ unified memory recommended) running macOS 26.2 or newer. Install Rust, Homebrew, `uv` (`brew install uv`), and Xcode Command Line Tools before working on the app.

## Build and check

From the repository root:

```sh
cargo xtask check
cargo xtask build
cargo xtask package
```

`check` runs formatting, Clippy with warnings denied, and workspace tests across the root Cargo workspace (`crates/*`, `xtask`) and Python test suites (`engine/tests/`, `scripts/tests/`) without model weights, microphone access, or audio playback. `package` bundles the release daemon together with the locked Cohere Transcribe 2 MLX speech engine (`engine/`) into a signed `dist/Nemo.app`.

Every pull request runs two [hosted jobs](docs/development.md#hosted-checks). `check` runs the suite above. `offline model` checks the offline process model, which `cargo xtask check` leaves out. It fails after any edit to a file listed in [`source-map.json`](verification/offline/source-map.json). Review the edit against the mapping, then [refresh its hash](verification/offline/README.md#negative-controls-and-maintenance) in the same pull request. To run it yourself, with Java 17 or newer:

```sh
uv run --no-project scripts/verify-offline-model.py --fetch-tools --self-test --output "artifacts/offline-model-$(date +%s)"
```

Use `cargo xtask setup` on a fresh checkout to sync the locked Python runtime, download the pinned 4.3 GB Cohere Transcribe 2 (2B) model, and install `~/Applications/Nemo.app`. Use `cargo xtask install` to update your local app without re-downloading the model. It syncs the locked runtime if needed, preserves the signing-identity guard, refuses to interrupt active dictation, and retains the previous bundle. Set both `NEMO_DATA_DIR` and `NEMO_APP_PATH` to temporary absolute paths for isolated installation tests.

## Make a change

Keep modules focused, follow the existing Rust naming conventions, and cover changed behavior with regression tests. The main event loop owns recording state and native UI updates; microphone setup and inference belong off the UI thread. Preserve pinned model/runtime revisions, fail-closed Seatbelt confinement (`sandbox/local-only.sb`, `sandbox/engine-local-only.sb`), and bundled license notices.

For dictation latency work, start with [Cohere Transcribe 2 engine & benchmarks](docs/cohere-transcribe-2-prototype.md) and [current results and next experiments](docs/instant-dictation-results.md). Encoder windowing was [tried and rejected](docs/next-optimization-encoder-windowing.md). Report paced Stop-to-formatted-text latency (p50/p95/p99), sample sizes, memory/energy costs, and exact transcript matches when proposing a performance change.

A pull request should explain the problem, resulting behavior, and exact verification commands. Include screenshots for visible UI changes (`nemo preview-preferences` / `nemo preview-overlay` render native AppKit panes offscreen). State which microphone, paste, signing, and installation paths were actually exercised; successful compilation does not prove those paths.

Use the [development guide](docs/development.md) for configuration and the [verify-nemo skill](.agents/skills/verify-nemo/SKILL.md) for authorized real-audio checks. Those checks can play speech and open the microphone. Respect requests to keep verification silent.

## Reports and private data

For ordinary bugs, include the Nemo version, macOS version, reproduction steps, and relevant sanitized logs. Do not attach recordings, clipboard contents, full configuration files, signing keys, or access tokens.

Do not disclose an exploitable vulnerability in a public issue. Use GitHub's **Report a vulnerability** action on the repository's Security page when it is available. If that private reporting channel is unavailable, request a private reporting route without posting exploit details or private data. The [release checklist](docs/releasing.md) requires enabling and verifying that channel immediately after changing repository visibility and before announcing the public source release.
