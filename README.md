# Nemo

Local voice dictation for Apple Silicon Macs. Tap **right Option** to record, then tap it again to transcribe and paste into the focused app.

Audio is processed on your Mac. No account or API key is required. After installation and model download, dictation works offline.

## Performance

Nemo's performance work focuses on running Nemotron 3.5 Transcribe with
Rust and Metal. The goal is 50 ms from Stop to paste dispatch for typical
5–15 second recordings, at the median, p95 and p99.

On an M5 Max, a Rust research build took **102 ms from Stop to formatted
text at the median and 121 ms at p95 and p99** on seven speech-ending
recordings played twice each. Stock MLX Audio took 106 ms and 142 ms.
On eight independent recordings played twice each, Rust took 107 ms at the
median and 155 ms at p95 and p99. Stock MLX took 102 ms and 157 ms.
Including three short recordings per visit, all 36 raw and formatted
transcript pairs matched. These replays end before paste dispatch.
[Rust/Metal performance frontier](docs/performance.md#rustmetal-performance-frontier)

### Earlier engine benchmarks

With the model already loaded, a **30-second dictation took about 0.31 seconds
after Stop** with MLX-Audio on an Apple M5 Max (128 GB). The built-in engine
took **1.07 seconds for inference** on the same clip in a separate test.

| Speech length | `nemo-speech` inference | `mlx-audio` Stop to formatted text |
| --- | ---: | ---: |
| 5 seconds | 0.31 s | 0.14 s |
| 10 seconds | 0.47 s | 0.18 s |
| 30 seconds | 1.07 s | 0.31 s |
| 60 seconds | 1.92 s | 1.05 s |

Each number is a warm median for one saved speech clip. MLX-Audio uses previews
while you speak. Both measurements end before paste, and the wait varies with
the Mac, the passage, and whether the model needs to load. See the
[benchmark methods and results](docs/performance.md#benchmark-numbers-for-the-readme)
or [run the benchmark on another Mac](docs/benchmarking.md#compare-two-macs).

## Engines

Choose a local speech profile under **Dictation settings → Speech engine**.
**MLX Audio (Preferred)** is the default for new installations.
**Rust/Metal (Experimental)** uses the MLX Audio checkpoint and requires a
registered Rust/Metal launcher. Quit and reopen Nemo to apply a change.
[Rust/Metal setup](docs/rust-metal-verifier.md#use-the-optional-rust-profile)

| `backend` | What it is | Needs | Memory while loaded |
| --- | --- | --- | --- |
| `mlx-audio` | MLX-Audio with speculative decoding. **1.50–1.65x faster** than the built-in engine on 5–100 second dictations in the November 9 comparison, with the same word errors. | `uv`, Python 3.12+, 21.6 GB of MLX weights | about 27 GB |
| `nemo-speech` | Built-in NeMo-Speech.cpp runtime. | Its own GGUF weights | about 20 GB |

Upgrades keep the engine used by the existing installation. Setup & Repair checks the selected profile and reuses its existing weights. If MLX fails to load, Nemo can still use a locally available built-in profile as a fallback.
Numbers are from the
[November 9 engine comparison](docs/engine-comparison-2026-11-09.md) on an M5 Max.

## Install

You need **macOS 26 or newer**, an Apple Silicon Mac, [Rust](https://rustup.rs), and [Homebrew](https://brew.sh). Allow about **22 GB** for either model download, plus space for build files.

Install Apple’s Command Line Tools if you haven’t already:

```sh
xcode-select --install
```

Finish that installer, then open Terminal and run:

```sh
cargo install --locked --git https://github.com/nu-sync/nemo.git nemo-dictate
```

Choose one of the following setup paths before opening Nemo.

### Preferred engine

```sh
nemo
```

The first `nemo` run installs build dependencies, builds the inference runtime, and creates Nemo.app. Nemo appears as a **dot in the menu bar**. Open **Setup & Repair** to grant permissions, prepare the model, and try dictation in a test field. Nemo shows the download size before you start and resumes interrupted downloads.

MLX-Audio needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13. If the locked dependencies are missing, run `nemo backend setup mlx-audio` and reopen Nemo. [MLX setup guide](docs/mlx-audio-setup.md)

Later, open **Nemo** from Applications or run `nemo`. Choose **Settings…** from the menu bar and select **Setup & Repair** to check permissions, resume model setup, or reinstall from a signed build.

### Built-in engine

Choose **Built-in engine** under **Settings → Speech engine**, or select it from the command line:

```sh
nemo backend use nemo-speech
```

Open or reopen Nemo. **Setup & Repair** will offer model preparation if this engine’s weights are missing.

## Dictate

Wait for the model download to finish, then:

1. Enable **Nemo** in **System Settings → Privacy & Security → Accessibility**. This enables right Option and automatic paste.
2. Click where you want the text to go.
3. Tap **right Option**. Allow **Microphone** access when prompted. Speak when **Recording** appears at the bottom of the screen.
4. Tap **right Option** again. The indicator changes to **Transcribing**, then disappears when Nemo finishes copying and pasting your words.

Keep the destination app focused until paste finishes. **Cancel** in Nemo’s menu discards the current operation. **Quit** closes Nemo and releases the model.

Click Nemo’s menu-bar dot or run `nemo menu` to open the menu. Choose **Copy Last Dictation** to copy your latest transcript again. Nemo keeps one transcript in memory until you quit.

Agents can run `nemo start` and `nemo stop` to control recording. Use `nemo status --json` to match the recording ID with its delivery outcome. Run `nemo copy-last` to recover the latest transcript directly to the clipboard. The [autonomous operations skill](.agents/skills/operate-nemo/SKILL.md) includes an acoustic acceptance check.

The menu bar dot is gray when idle, red when recording, and amber during setup or transcription. Left Option and Option used with another key keep their normal behavior.

The indicator appears above the Dock on the display containing your pointer. It lets clicks pass through and keeps your destination app focused.

## Settings

Choose **Settings…** from Nemo’s menu and select **Settings**, or run `nemo settings`.

| Setting | What it does |
| --- | --- |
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

Open **Setup & Repair** to check access after restarting. If Accessibility looks enabled in System Settings but Nemo remains untrusted, remove Nemo's entry and add the installed app again.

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

The update command retains the previous app and refuses to interrupt dictation. Python and Bash are not required for building or installing Nemo.

See [development and advanced configuration](docs/development.md) for source builds, CLI commands, packaging, tests, and the application design. See [contributing](CONTRIBUTING.md) and [release preparation](docs/releasing.md) for development and publication requirements. The project’s [verify-nemo skill](.agents/skills/verify-nemo/SKILL.md) exercises real speaker playback, microphone capture, transcription, paste, and idle unloading.

## Licenses

Nemo is [MIT licensed](LICENSE). It uses [NVIDIA Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), the [AtomicChat IQ4_NL conversion](https://huggingface.co/AtomicChat/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF), and [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp). Model, runtime, and sound licenses are included in `Nemo.app/Contents/Resources/licenses`.
