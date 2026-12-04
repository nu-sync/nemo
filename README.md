# Nemo

Nemo is a dictation app for Apple Silicon Macs. Tap **right Option** to speak, watch the draft appear, then tap again to paste wherever you’re typing. After the initial model download, everything runs offline on your Mac. No account or API key required.

https://github.com/user-attachments/assets/eb9d5ff6-bb9c-455f-a442-fd7ac8f5c8f8

[MP4](docs/images/live-dictation.mp4) · [View the GIF](docs/images/live-dictation.gif)

## Install

You’ll need **macOS 26 or newer**, [Rust](https://rustup.rs), Homebrew, and Apple’s Command Line Tools (`xcode-select --install`). The model download is about **16 GB**. The model can use tens of GB of memory while running.

```sh
brew install uv
cargo install --locked --git https://github.com/nu-sync/nemo.git nemo-dictate
nemo install
nemo backend setup nemo-fast
nemo
```

Open **Setup & Repair** from Nemo’s menu bar icon. Enable **Accessibility** for the shortcut and automatic paste, allow **Microphone** access when prompted, and try dictating in the test field.

If something goes wrong, run `nemo doctor`. To recover your last transcript, choose **Copy Last Dictation** from the menu.

[Upgrade Nemo](docs/upgrading.md) · [Configuration](docs/development.md#configure) · [How Nemo Fast works](docs/nemo-fast.md) · [Development](docs/development.md) · [Contributing](CONTRIBUTING.md)

Nemo is [MIT licensed](LICENSE). The app bundles separate licenses for models, runtimes, and sounds.
