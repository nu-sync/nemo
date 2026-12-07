# Contributing to Nemo

Nemo targets Apple Silicon Macs running macOS 26 or newer. Install Rust, Homebrew, `uv` (`brew install uv`), and Xcode Command Line Tools before working on the app.

## Build and check

From the repository root:

```sh
cargo xtask check
cargo xtask build
cargo xtask package
```

`check` runs formatting, Clippy with warnings denied, and workspace tests without model weights, microphone access, or audio playback. `package` bundles the release daemon together with the locked speech engine (`twin/engine/`) into a signed `dist/Nemo.app`.

Use `cargo xtask setup` on a fresh checkout to sync the locked Python runtime, download the pinned speech model, and install `~/Applications/Nemo.app`. Use `cargo xtask install` to update your local app without re-downloading the model. It syncs the locked runtime if needed, preserves the signing-identity guard, refuses to interrupt active dictation, and retains the previous bundle. Set both `NEMO_DATA_DIR` and `NEMO_APP_PATH` to temporary absolute paths for isolated installation tests.

## Make a change

Keep modules focused, follow the existing Rust naming conventions, and cover changed behavior with regression tests. The main event loop owns recording state and native UI updates; microphone setup and inference belong off the UI thread. Preserve pinned model/runtime revisions and bundled license notices.

For dictation latency work, start with [Nemo Fast and the packaged replay](docs/nemo-fast.md). For the deprecated native engine, see the [Rust/Metal performance frontier](docs/performance.md#rustmetal-performance-frontier). It identifies the current bottleneck and the public recordings used to compare the native worker with stock MLX. Report paced Stop-to-formatted-text latency and exact transcript matches when proposing a performance change.

A pull request should explain the problem, resulting behavior, and exact verification commands. Include screenshots for visible UI changes. State which microphone, paste, signing, and installation paths were actually exercised; successful compilation does not prove those paths.

Use the [development guide](docs/development.md) for configuration and the [verify-nemo skill](.agents/skills/verify-nemo/SKILL.md) for authorized real-audio checks. Those checks can play speech and open the microphone. Respect requests to keep verification silent.

## Reports and private data

For ordinary bugs, include the Nemo version, macOS version, reproduction steps, and relevant sanitized logs. Do not attach recordings, clipboard contents, full configuration files, signing keys, or access tokens.

Do not disclose an exploitable vulnerability in a public issue. Use GitHub's **Report a vulnerability** action on the repository's Security page when it is available. If that private reporting channel is unavailable, request a private reporting route without posting exploit details or private data. The [release checklist](docs/releasing.md) requires enabling and verifying that channel immediately after changing repository visibility and before announcing the public source release.
