# Nemo

Local voice dictation for Apple Silicon Macs. Tap **right Option** to record, then tap it again to transcribe and paste into the focused app.

Audio is processed on your Mac. No account or API key is required. After installation and model download, dictation works offline.

## Dictation while you speak

The [dictation product spec](docs/dictation-spec.md) defines what to expect from Start through paste, including the 50 ms target and how to test it.

**Nemo Fast is the default for new installations.** It displays a live draft
about one second into a recording and revises it as you speak. At Stop it checks
the ending against the complete recording, corrects uncertain text and sends
one transcript to the focused app. A short request can finish in milliseconds
when the draft is already right. Cold starts and corrections take longer.

Nemo Fast streams on all supported Macs. It uses native MLX for expert
layers by default. On M5 Max it can use an additional 11 GB for faster
scoring when memory and GPU checks pass. [How Fast chooses the implementation](docs/nemo-fast.md#how-fast-selects-expert-projections)

[![Watch Nemo revise a live draft and return the final transcript](docs/images/live-dictation.gif)](docs/images/live-dictation.mp4)

[Watch with sound](docs/images/live-dictation.mp4) · [Record a demo with your own audio](docs/live-preview.md#record-a-demonstration)

Fast spends more compute during speech and can change words. In a
[20-recording comparison](docs/nemo-fast.md#paced-long-recordings), p95
from Stop to formatted text fell from 736 to 119 ms. Normalized word errors
rose from 20 to 28 in 1,596 words, all of the increase on harder speech.
A one-second recording can finish before the first draft and take longer.
See [how streaming works and what we measured](docs/nemo-fast.md).

## Engines

Upgrades keep the engine you selected. To switch, prepare Nemo Fast once,
select it under **Settings → Speech engine**, then quit and reopen Nemo.

| Engine | Status | Setup |
| --- | --- | --- |
| Nemo Fast | Preferred | Bundled Python and MLX helper, about 15.9 GB of pinned model files |
| [MLX Audio](docs/mlx-audio-setup.md) | Deprecated | Original NVFP4 checkpoint |
| [Rust/Metal](docs/rust-metal-verifier.md#use-the-optional-rust-profile) | Deprecated | Registered native launcher and NVFP4 checkpoint |
| Built-in engine | Deprecated | NeMo-Speech.cpp and GGUF weights |

All three deprecated choices still work. You can return to a prepared engine
from the same menu. No migration deletes old models. Removal would require
a separate change. [Setup, migration and rollback](docs/nemo-fast.md#switch-an-existing-installation)

## Install

You need **macOS 26 or newer**, Apple Silicon, [Rust](https://rustup.rs),
Homebrew and Apple's Command Line Tools (`xcode-select --install`). Allow
space for the model, Python environment and native build. The development
Mac was an M5 Max with 128 GB of unified memory. The loaded helper can
occupy tens of GB. Smaller Macs still need qualification.

```sh
brew install uv
cargo install --locked --git https://github.com/nu-sync/nemo.git nemo-dictate
nemo install
nemo backend setup nemo-fast
nemo
```

Setup uses uv to provision Python 3.12 and locked dependencies. It downloads
and verifies the selected weights. No second repository or manual launcher
registration is needed. After setup, inference runs offline. Open **Setup &
Repair** from the menu bar to grant permissions and try the test field.
If you already have Nemo, follow the [upgrade instructions](#update) first.

## Dictate

Wait for the model download to finish, then:

1. Enable **Nemo** in **System Settings → Privacy & Security → Accessibility**. This enables right Option and automatic paste.
2. Click where you want the text to go.
3. Tap **right Option**. Allow **Microphone** access when prompted. Speak when the red recording dot appears.
4. Tap **right Option** again. The indicator changes to **Transcribing**, then disappears when Nemo finishes copying and pasting your words.

Keep the destination app focused until paste finishes. **Cancel** in Nemo’s menu discards the current operation. **Quit** closes Nemo and releases the model.

Click Nemo’s menu-bar dot or run `nemo menu` to open the menu. Choose **Copy Last Dictation** to copy your latest transcript again. Nemo keeps one transcript in memory until you quit.

Agents can run `nemo start` and `nemo stop` to control recording. Use `nemo status --json` to match the recording ID with its delivery outcome. Run `nemo copy-last` to recover the latest transcript directly to the clipboard. The [autonomous operations skill](.agents/skills/operate-nemo/SKILL.md) includes an acoustic acceptance check.

The menu bar dot is gray when idle, red when recording, and amber during setup or transcription. Left Option and Option used with another key keep their normal behavior.

The recording bar appears on the display containing your pointer. By default, it sits above the Dock. The timer shows elapsed seconds. **Updating** stays visible across short gaps between draft updates. After 600 ms without pending work, the bar returns to **Listening** or **Live draft**, depending on the layout. The red dot stays on while the microphone records.

Drafts grow toward the center of the screen without taking keyboard focus. If you share your screen, other people can read them. To hide the words, set `hide_live_draft = true` in [configuration](docs/development.md#configure) and reopen Nemo.

## Recording themes

Open **Settings… → Themes** to change the recording bar. The preview shows your changes at the selected size.

- **Bar size** scales the whole bar, including text and controls. [Compare Small, Medium and Large](docs/images/recording-sizes.png). Medium is the default. Large keeps the original size.
- **Draft text size** adjusts just the words. Try a larger font in a smaller bar.
- **Position** places the bar at the bottom (default) or top of the screen. Stop and Cancel stay in place as the draft grows.
- **Opacity** lets the screen show through the whole bar. Drag the slider from 25% to 100% (default).

Choose from 20 presets, starting with **Midnight**. Switching or resetting a preset keeps your bar size, position and opacity.
**Play sample** shows how words arrive and wrap without opening the microphone.
Mix a palette with another layout, change the font and corners, or choose a voice meter and Stop button. Changes save immediately. **Reset to preset** restores the selected design.

New and revised words fade in while the controls stay in place. Turn off **Fade in new words** for immediate updates. Nemo also respects **Reduce Motion** in macOS.

<img src="docs/images/recording-themes.png" alt="Nemo’s Themes pane with the Midnight preview, size, position and opacity controls" width="520">

## Settings

Choose **Settings…** from Nemo’s menu and select **Settings**, or run `nemo settings`.

| Setting | What it does |
| --- | --- |
| Speech engine | Select Nemo Fast or a deprecated engine. Reopen Nemo to apply. |
| Remove trailing period | Removes the final `.` from each transcript. Off by default. |
| Keep recent recordings | Saves the ten most recent successfully delivered dictations as WAV files in a private temporary folder. Choose **Show in Finder** to open it. Off by default. |
| Launch on startup | Opens Nemo when you log in. macOS may ask you to approve the login item. |
| Sound pack | Choose Handy Marimba or macOS Recording. Preview the start and stop sounds. |

These settings save immediately. For other options, choose **Open configuration** from the menu. The file is `~/Library/Application Support/Nemo/config.toml`; restart Nemo after editing it.

The model loads while you record. By default, MLX unloads after **20 idle minutes** and the included engine unloads after **60 idle seconds**. To override either timeout, set the number of seconds in your configuration:

```toml
idle_unload_seconds = 300
```

See [advanced configuration](docs/development.md#configure) for shortcuts, recording limits, custom models, and inference tuning.

## Update

See the [upgrade guide](docs/upgrading.md) for a short walkthrough, including how to restore Accessibility and check that Nemo Fast is ready.

From a clean checkout on `main`, run:

```sh
cargo xtask upgrade
```

This fetches `origin/main`, fast-forwards the checkout, builds Nemo, and confirms the new app is running. Your selected engine, weights, and settings are reused. The command reports the running app’s microphone and Accessibility grants and opens Setup & Repair if needed. To pick up the command in an older checkout, run `git pull --ff-only` once.

On a fresh install Nemo uses a single available Apple Development identity automatically. A Mac without a suitable identity can build and run Nemo with ad hoc signing. macOS may require new grants after its executable changes. The standard upgrade stops before replacing an app with an incompatible identity. Use `cargo xtask upgrade --allow-permission-reset` only when you choose to accept that change. [Source upgrade and signing details](docs/development.md#safe-upgrades)

With a signed prebuilt Nemo.app, choose **Setup & Repair → Install from File** and select the app. You can use the same action to reinstall. Nemo verifies the bundle, waits for an idle session, and checks that the replacement starts. For a command-line installation of a prebuilt app, use `nemo install --from /path/to/Nemo.app`.

If you originally installed the Cargo launcher directly from GitHub and have no checkout, update that launcher with:

```sh
cargo install --locked --force --git https://github.com/nu-sync/nemo.git nemo-dictate
nemo
```

Nemo keeps your model and settings and retains the previous app in `~/Applications/.Nemo.backups/`. It refuses to replace an app that is recording or transcribing.

If an update changes the app’s signing identity, the installer stops before replacing it. To accept that update:

```sh
nemo install --allow-permission-reset
nemo
```

Open **Setup & Repair** to check access after restarting. If Accessibility looks enabled but Nemo still needs access, choose **Reset Accessibility…** in **Setup & Repair** and confirm. Drag the running app icon into the Accessibility list and turn it on. Nemo checks automatically. The reset affects only Accessibility for copies sharing this bundle ID. If the old row remains, remove it with **−** and add the app again. If controls are locked, contact your administrator.

## Troubleshooting

```sh
nemo doctor
nemo status
```

`doctor` reports model and runtime paths, the input device, and permissions for both the command and the running app. Logs are in `~/Library/Application Support/Nemo/daemon.log` and `inference.log`.

- **No recording or paste:** check Nemo’s Microphone and Accessibility entries in System Settings.
- **Interrupted model download:** choose **Prepare Model** in **Setup & Repair**. If Nemo asks you to reopen it, reopen it and retry. Partial downloads are retained.
- **Build failed:** fix the reported dependency or build error and run `nemo` again. Completed build files are retained.

## Development

Build and install the current checkout with Rust:

```sh
cargo xtask check
cargo xtask install
```

The update command retains the previous app and refuses to interrupt dictation. Run the installed binary with `backend setup nemo-fast` to prepare the preferred engine.

See [development and advanced configuration](docs/development.md) for source builds, CLI commands, packaging, tests, and the application design. See [contributing](CONTRIBUTING.md) and [release preparation](docs/releasing.md) for development and publication requirements. The project’s [verify-nemo skill](.agents/skills/verify-nemo/SKILL.md) exercises real speaker playback, microphone capture, transcription, paste, and idle unloading.

## Licenses

Nemo is [MIT licensed](LICENSE). It uses [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), the [Divergent MLX conversion](https://huggingface.co/divergentlabs/Nemotron-3.5-Transcribe-30B-A4B-MLX), the [AtomicChat IQ4_NL conversion](https://huggingface.co/AtomicChat/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF), and [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp). Model, runtime, and sound licenses are included in `Nemo.app/Contents/Resources/licenses`.
