# Nemo

Nemo is a dictation app for Apple Silicon Macs. Tap **right Option** to speak, watch the draft appear, then tap again to paste wherever you’re typing. After the initial model download, everything runs offline on your Mac. No account or API key required.

https://github.com/user-attachments/assets/1ce9dac8-0c26-440b-b558-af4a4a7a6c25

[MP4](docs/images/live-dictation.mp4) · [View the GIF](docs/images/live-dictation.gif)

## Install

You’ll need an **Apple Silicon Mac** running **macOS 26 or newer**, [Rust](https://rustup.rs), Homebrew, and Apple’s Command Line Tools (`xcode-select --install`). The model download is about **19.5 GB**. The model can use tens of GB of memory while running.

```sh
brew install uv
git clone https://github.com/nu-sync/nemo.git
cd nemo
cargo xtask setup
```

`cargo xtask setup` prepares the local speech runtime, downloads and verifies the speech model, and installs and opens `~/Applications/Nemo.app`. If you prefer to download the model inside the app instead, run `cargo xtask install` and use **Setup & Repair**.

Open **Setup & Repair** from Nemo’s menu bar icon. Enable **Accessibility** for the shortcut and automatic paste, allow **Microphone** access when prompted, and try dictating in the test field.

If something goes wrong, open **Setup & Repair** from the menu or run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness`. To recover your last transcript, choose **Copy Last Dictation** from the menu.

[Upgrade Nemo](docs/upgrading.md) · [Configuration](docs/development.md#configure) · [How Nemo Fast works](docs/nemo-fast.md) · [Development](docs/development.md) · [Contributing](CONTRIBUTING.md)

Nemo is [MIT licensed](LICENSE). The app bundles separate licenses for models, runtimes, and sounds.
