# Nemo

Nemo is a local dictation app for Apple Silicon Macs powered by **Cohere Transcribe 2 (2B)**. Tap **Right Option**, wait for the red recording light, speak naturally, then tap again on your last word. Nemo copies the final text and pastes it into your editor. After the initial model download, inference runs offline inside a macOS Seatbelt sandbox. No account or API key is required.

For 5–15 second recordings, the goal is **50 ms or less from Stop to paste dispatch** at p50, p95 and p99. A December sample on an M5 Max measured **45.6 / 64.0 / 68.1 ms** across 121 pastes. See the [measurements and limits](docs/instant-dictation-results.md).

https://github.com/user-attachments/assets/a1cd95c4-7a84-44b6-8fc1-3d65c1a6a6cd

[MP4](docs/images/live-dictation.mp4) · [View the GIF](docs/images/live-dictation.gif)

## Shortcuts

Tap **Right Option** to start. Keep the destination focused and choose how to finish while you record.

| Shortcut | Result |
| --- | --- |
| **Right Option** | Paste the final text. |
| **Right Command + Right Option** | Paste the recording as an M4A file. Review it before you send. |
| **Escape** | Cancel the recording or pending delivery. |

Focus a Codex or ChatGPT composer, start recording and watch the live draft. Stop with **Right Command + Right Option** to attach just the audio. With an [audio-capable model such as Astra](docs/dictation-spec.md#audio-for-a-listening-model), you can ask about tone, pauses or background sounds. Nemo never presses Return. The receiving app may upload the file as soon as you paste it.

For a quieter voice recording, open **Settings → Dictation → Voice cleanup** and select **Audio clips only**. Choose **Transcription only** for the draft and final text, or **Audio clips and transcription** for both. **Off** is the default. Keep it off when the model needs to hear the room. [Include the optional model in a source build](docs/development.md#voice-cleanup).

**Copy only** works for either shortcut. Use **⌘V** to paste manually. **Copy Last Dictation** recovers the last text result. Pasted [audio clips](docs/local-only-audit.md#local-data) survive a Nemo restart. Each clip expires after one hour. Save a separate copy for later use.

## Install

You’ll need an **Apple Silicon Mac** (16 GB+ unified memory recommended) running **macOS 26.2 or newer**, [Rust](https://rustup.rs), Homebrew, and Apple’s Command Line Tools (`xcode-select --install`). The pinned speech model download is **4.3 GB** and uses about **2.8 GB** of memory on Apple M5 Macs (**~4.8 GB** on M1–M4) while running.

```sh
brew install uv
git clone https://github.com/nu-sync/nemo.git
cd nemo
cargo xtask setup
```

`cargo xtask setup` prepares the local speech runtime, downloads and verifies Cohere Transcribe 2 (2B), and installs and opens `~/Applications/Nemo.app`. If you prefer to download the model inside the app instead, run `cargo xtask install` and use **Setup & Repair**. To keep macOS Microphone and Accessibility permissions intact across future rebuilds without an Apple Developer account, run `cargo xtask setup-signing` once before installing (or see [Upgrade Nemo](docs/upgrading.md#avoid-permission-resets-across-upgrades)).

The first launch opens **Setup & Repair** while a permission, the model or the speech engine is missing. You can always open it from Nemo’s menu bar icon. Enable **Accessibility** for the shortcut and automatic paste (Nemo relaunches automatically to activate auto-paste when granted while idle), allow **Microphone** access when prompted, and try dictating in the test field. **Clean transcript** is on by default to drop `"uh"`/`"um"` fillers and repeated words. You can change it in **Settings → Text & paste**.

Open **Settings → Customization** to try [150 presets](docs/live-preview.md#customize-the-panel) or combine your own from 150 colors, 10 shapes and 150 waveforms. Changes appear even while you dictate. The full draft grows upward from the bottom center or downward from the top center. Nemo starts with Classic at the bottom. To hide the words, choose **Settings → Dictation → While speaking → Meter only**.

If something goes wrong, open **Setup & Repair** from the menu or run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness`. To recover your last transcript, choose **Copy Last Dictation** from the menu.

[Upgrade Nemo](docs/upgrading.md) · [Configuration](docs/development.md#configure) · [Cohere Transcribe 2 Engine & Benchmarks](docs/cohere-transcribe-2-prototype.md) · [Development](docs/development.md) · [Contributing](CONTRIBUTING.md)

Nemo is [MIT licensed](LICENSE). Cohere Transcribe 2 weights and MLX model code are Apache 2.0; the app bundles all third-party licenses under `Contents/Resources/licenses/`.
