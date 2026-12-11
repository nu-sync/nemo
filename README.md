# Nemo

Nemo is a local dictation app for Apple Silicon Macs powered by **Cohere Transcribe 2 (2B)**. Tap **Right Option**, wait for the red recording light, speak naturally, then tap again on your last word. Nemo copies the final text and pastes it into your editor. After the initial model download, inference runs offline inside a macOS Seatbelt sandbox. No account or API key is required.

For 5–15 second recordings, the goal is **50 ms or less from Stop to paste dispatch** at p50, p95 and p99. A December sample on an M5 Max measured **45.6 / 64.0 / 68.1 ms** across 121 pastes. See the [measurements and limits](docs/instant-dictation-results.md).

https://github.com/user-attachments/assets/a1cd95c4-7a84-44b6-8fc1-3d65c1a6a6cd

[MP4](docs/images/live-dictation.mp4) · [View the GIF](docs/images/live-dictation.gif)

## Shortcuts

- **Right Option** starts and stops recording. Keep the destination focused until delivery.
- **Right Command + Right Option** stops and requests Return after paste. Nemo skips Return if it cannot confirm the insertion.
- **Escape** cancels pending work. If an editor misses a paste, use **Copy Last Dictation** from the menu.

## Install

You’ll need an **Apple Silicon Mac** (16 GB+ unified memory recommended) running **macOS 26 or newer**, [Rust](https://rustup.rs), Homebrew, and Apple’s Command Line Tools (`xcode-select --install`). The pinned speech model download is **4.3 GB** and uses about **2.8 GB** of memory on Apple M5 Macs (**~4.8 GB** on M1–M4) while running.

```sh
brew install uv
git clone https://github.com/nu-sync/nemo.git
cd nemo
cargo xtask setup
```

`cargo xtask setup` prepares the local speech runtime, downloads and verifies Cohere Transcribe 2 (2B), and installs and opens `~/Applications/Nemo.app`. If you prefer to download the model inside the app instead, run `cargo xtask install` and use **Setup & Repair**. To keep macOS Microphone and Accessibility permissions intact across future rebuilds without an Apple Developer account, run `cargo xtask setup-signing` once before installing (or see [Upgrade Nemo](docs/upgrading.md#avoid-permission-resets-across-upgrades)).

Open **Setup & Repair** from Nemo’s menu bar icon. Enable **Accessibility** for the shortcut and automatic paste (Nemo relaunches automatically to activate auto-paste when granted while idle), allow **Microphone** access when prompted, and try dictating in the test field. **Clean transcript** is on by default to drop `"uh"`/`"um"` fillers and repeated words. You can change it in **Settings → Text & paste**.

Open **Settings → Customization** to compare [twelve recording themes](docs/live-preview.md#customize-the-panel) and choose where the preview appears. Nemo starts with Classic at the bottom center. Ten themes, including Slate and Tide, keep every line visible as the panel grows upward from the bottom or downward from the top. To hide the words, choose **Settings → Dictation → While speaking → Meter only**.

If something goes wrong, open **Setup & Repair** from the menu or run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness`. To recover your last transcript, choose **Copy Last Dictation** from the menu.

[Upgrade Nemo](docs/upgrading.md) · [Configuration](docs/development.md#configure) · [Cohere Transcribe 2 Engine & Benchmarks](docs/cohere-transcribe-2-prototype.md) · [Development](docs/development.md) · [Contributing](CONTRIBUTING.md)

Nemo is [MIT licensed](LICENSE). Cohere Transcribe 2 weights and MLX model code are Apache 2.0; the app bundles all third-party licenses under `Contents/Resources/licenses/`.
