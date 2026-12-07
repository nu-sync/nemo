# Nemo

Nemo is a local dictation app for Apple Silicon Macs powered by **Cohere Transcribe 2 (2B)**. Tap **right Option** to speak, watch the live draft appear, then tap again to paste clean, formatted text wherever you’re typing. After the initial model download, everything runs offline on your Mac. No account or API key required.

https://github.com/user-attachments/assets/1ce9dac8-0c26-440b-b558-af4a4a7a6c25

[MP4](docs/images/live-dictation.mp4) · [View the GIF](docs/images/live-dictation.gif)

## Install

You’ll need an **Apple Silicon Mac** (16 GB+ unified memory recommended) running **macOS 26 or newer**, [Rust](https://rustup.rs), Homebrew, and Apple’s Command Line Tools (`xcode-select --install`). The pinned speech model download is **4.3 GB** and uses about **4.9 GB** of memory while running.

```sh
brew install uv
git clone https://github.com/nu-sync/nemo.git
cd nemo
cargo xtask setup
```

`cargo xtask setup` prepares the local speech runtime, downloads and verifies Cohere Transcribe 2 (2B), and installs and opens `~/Applications/Nemo.app`. If you prefer to download the model inside the app instead, run `cargo xtask install` and use **Setup & Repair**.

Open **Setup & Repair** from Nemo’s menu bar icon. Enable **Accessibility** for the shortcut and automatic paste, allow **Microphone** access when prompted, and try dictating in the test field. **Clean transcript** is on by default to drop `"uh"`/`"um"` fillers and repeated words; toggle it anytime in **Settings**.

If something goes wrong, open **Setup & Repair** from the menu or run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness`. To recover your last transcript, choose **Copy Last Dictation** from the menu.

[Upgrade Nemo](docs/upgrading.md) · [Configuration](docs/development.md#configure) · [Cohere Transcribe 2 Engine & Benchmarks](docs/cohere-transcribe-2-prototype.md) · [Development](docs/development.md) · [Contributing](CONTRIBUTING.md)

Nemo is [MIT licensed](LICENSE). Cohere Transcribe 2 weights and MLX model code are Apache 2.0; the app bundles all third-party licenses under `Contents/Resources/licenses/`.
