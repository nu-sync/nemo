# Development and advanced configuration

For installation and everyday dictation, start with the [README](../README.md). Run the source-build commands below from a repository checkout.

## Cargo bootstrap

The Cargo-installed `nemo` command prepares and opens a real `Nemo.app`. The app runs the dictation daemon; Setup & Repair offers a resumable download when the selected managed model is missing. Explicit commands such as `nemo status`, `nemo config`, and `nemo model verify` do not trigger installation. `nemo run` starts a daemon directly for development and isolated lifecycle tests.

First setup uses the shared Rust build, packaging, and installation code in `crates/nemo-build`. It installs missing native build dependencies with Homebrew. The model manifest and licenses are embedded in the Cargo binary, so the source checkout is not needed afterward. The preferred [Nemo Fast](nemo-fast.md) engine uses uv to prepare a locked Python 3.12 environment. Native sources and build output are cached under `~/Library/Application Support/Nemo/runtime-builds/`.

A signed receipt records the original Cargo executable's SHA-256. Re-running the same command verifies and reuses the installed app. An update keeps the installer's busy-app refusal, signing-identity check, backup, and rollback behavior. `nemo install` prepares the app without launching it; bare `nemo` handles the launch and checks the responding daemon's executable identity.

| Environment variable | Purpose |
| --- | --- |
| `NEMO_DATA_DIR` | Absolute directory for configuration, models, logs, and build cache. |
| `NEMO_APP_PATH` | Absolute destination ending in `.app`; defaults to `~/Applications/Nemo.app`. |
| `NEMO_RUNTIME` | Override the inference executable when generating default configuration. |
| `NEMO_SIGN_IDENTITY` | Explicit signing identity for packaging. Overrides automatic selection. New installs prefer an available Apple Development identity. Updates reuse the installed authority. |

For an isolated bootstrap test, set **both** `NEMO_DATA_DIR` and `NEMO_APP_PATH`. Changing only the data directory still uses the normal app destination. The launcher and installer forward data/runtime overrides when opening or restoring the app.

To build and verify a separate app without opening it or downloading model weights:

```sh
nemo_check=$(mktemp -d /tmp/nemo-bootstrap.XXXXXX)
cargo install --locked --path . --root "$nemo_check/cargo"
NEMO_DATA_DIR="$nemo_check/data" NEMO_APP_PATH="$nemo_check/Nemo.app" \
  "$nemo_check/cargo/bin/nemo" install
codesign --verify --deep --strict "$nemo_check/Nemo.app"
```

This can install missing build dependencies through Homebrew. Run the same isolated `install` command again to check reuse. `nemo install` does not open the app; bare `nemo` opens it and offers model preparation in Setup & Repair. Keep both overrides when testing that path.

## Configure

Choose **Settings…** in the menu and select **Settings**, or run `nemo settings`, to toggle **Remove trailing period**. Changes save immediately and apply to subsequent transcription output without restarting. The option is off by default and removes only the final `.`.

**Themes** is the third pane. Its preview uses the recording view with sample data. Nemo saves the selected preset and its overrides under `[theme]`. For example, `preset = "midnight"`, `colors = "quiet"` and `font = "georgia"` on separate lines give Midnight a slate palette and serif draft. Choosing another preset clears style overrides and keeps the motion, bar size, position and opacity preferences.

Under `[theme]`, `bar_size` accepts `"small"`, `"medium"` (default) or `"large"`. It scales the whole recording panel. The existing `size` key controls draft text within that panel. The `position` key accepts `"bottom"` (default) or `"top"`. Set `opacity_percent` to an integer from 25 to 100 (default). The slider previews the whole panel during a drag and saves on release.

**Launch on startup** opens Nemo when you log in to your Mac. It uses macOS Login Items and reflects changes made in System Settings. If approval is required, enabling it opens Login Items. This setting is available when running Nemo.app.

**Sound pack** selects Handy Marimba, macOS Recording, Minimal, or Chime for recording start, recording stop, and successful transcript delivery. **Play start**, **Play stop**, and **Play finish** preview the selected pack. Changes save immediately. The macOS pack uses Glass for completion; the other packs have matching completion cues. In `config.toml`, the values are `handy_marimba` (default), `macos_recording`, `minimal`, and `chime`.

For other preferences, use **Open configuration** in the menu, or:

```sh
./target/release/nemo config --hotkey RightOption
```

Quit and reopen Nemo to apply changes. Configuration lives in `~/Library/Application Support/Nemo/config.toml`. Available settings:

```toml
hotkey = "RightOption"
idle_unload_seconds = 60
stay_loaded_while_present = false
max_recording_seconds = 120
hide_live_draft = false
quiet_previews = false
paste = true
remove_trailing_period = false
sound_pack = "handy_marimba"
preload_model = false
model_warmup = false
inference_threads = 0
encoder_batch_size = 1
```

With bundled Fast, [quiet previews](quiet-previews.md) reduce background work during pauses. This experimental setting is off by default.

Set `hide_live_draft = true` to hide provisional words while keeping the timer and worker status. New installations stop after 120 seconds. With bundled Nemo Fast, set `max_recording_seconds = 1000` to allow up to 999.99 seconds. Other engines stop by 300 seconds. See [live preview](live-preview.md#recording-limits) for how longer recordings are split.

`model` and `runtime` are absolute paths; the generated configuration includes both. Model weights live in `~/Library/Application Support/Nemo/models/<pinned revision>/`, independently of this checkout and app upgrades. The installed app includes the inference executable and its libraries. Explicit custom paths remain supported.

For an older checkout with downloaded weights, migrate without downloading again:

```sh
./target/release/nemo model migrate --from "$PWD/models"
```

Migration verifies every SHA-256 first, publishes the managed files, and updates configuration while preserving preferences. It leaves compatibility symlinks so an already-running older app can still load its captured paths. Keep those symlinks until that app has restarted. On the same volume, migration uses hard links and needs no second copy of the weights.

Combinations such as `Control+Shift+Space` are also supported as the `hotkey` value.

The deprecated MLX Audio profile uses eight draft tokens, a 1 GB buffer cache and a 20-minute idle timeout by default. During capture it previews the audio so far at every second from 2 to 16, then at 18 and 24 seconds, one preview at a time. Stop submits the complete recording with a finished preview. The 18-second preview is eligible only if it starts with every token of the completed 12-second preview and the final recording is shorter than 24 seconds. After eight seconds, a speech pause or resumption after a longer pause can also trigger a small GPU submission. Sustained silence and continuous sound generate no periodic wakes. The first audio of a recording, each preview and each of those submissions also asks the helper to keep the GPU at full speed for up to 2.5 seconds, or until the next request, so that Stop does not find it powered down. Set `mtp_draft_tokens = 0` to disable speculation and previews. To override the idle timeout, set `idle_unload_seconds` in seconds. Zero keeps the model resident until shutdown or explicit unload. With MLX the timeout counts from your last keyboard, mouse or trackpad input, not your last dictation: the model stays loaded while you are at the Mac, unloads once you have been away for the timeout, and loads again within a few seconds of your return. Nemo reads only when the last input happened, which needs no permission. Set `stay_loaded_while_present = false` to count from the last dictation instead, as the included engine does. Set `preload_model = true` to start loading MLX in the background when the app opens. The included engine defaults to 60 idle seconds.

New installations select [Nemo Fast](nemo-fast.md) with `backend = "mlx-audio"` and `nemo_fast = true`. Existing MLX configurations without that flag keep the original helper. Existing configurations that omit `backend` keep `nemo-speech`, their original default. Change the engine in **Settings → Speech engine** and reopen Nemo. `mtp_draft_tokens` (0–8) applies to `mlx-audio` only and is cleared when switching to the built-in engine. `inference_threads = 0` selects the runtime default (eight on this laptop); `encoder_batch_size` accepts 1–16. See [performance measurements and profiling](performance.md) before tuning these settings.

## CLI

```sh
./target/release/nemo status
./target/release/nemo toggle
./target/release/nemo cancel
./target/release/nemo warm
./target/release/nemo quit
./target/release/nemo doctor
./target/release/nemo doctor --color always
./target/release/nemo assist
./target/release/nemo assist --dry-run
./target/release/nemo permissions
./target/release/nemo model path
./target/release/nemo model download
./target/release/nemo model verify
./target/release/nemo transcribe recording.wav
./target/release/nemo transcribe --replay-recording --json saved-48khz-mono-pcm16.wav
./target/release/nemo transcribe recording.wav --copy
./target/release/nemo transcribe recording.wav --paste
```

`transcribe` starts its own temporary model process and shuts it down on completion. Use the daemon for repeated dictation so recordings can reuse a loaded model. A normal exit, Control-C, or SIGTERM releases the child process. For ordinary file transcription, Fast mixes multichannel WAVs down to mono and converts integer or float samples to PCM16. The supported sample rate range is 8–192 kHz. By default the daemon discards the audio after use. The clipboard retains the latest transcript.

To keep personal examples for replay, turn on **Keep recent recordings** in Nemo Settings. This takes effect immediately for new dictations and persists across restarts as `keep_recent_recordings = true` in `config.toml`. Choose **Show in Finder** while the setting is on to open the private folder, `$TMPDIR/nemo-replay-<uid>`, where `<uid>` is your numeric user ID. After successful delivery, Nemo saves the exact WAV bytes submitted to inference as `<dictation-id>.wav`. Match the ID to the timing in `daemon.log`. Nemo keeps the ten newest saved dictations, including examples selected individually. Turning the setting off stops automatic saving immediately, including a dictation still in progress. Previously saved files remain available until you delete them, newer saves replace them, or macOS clears its temporary folder.

To select just one example, run `nemo save-next-recording` while the daemon is idle. The command prints the same folder and arms the next normal dictation independently of the Settings switch. Run `nemo cancel` to disarm before recording. Canceling or failing the selected dictation consumes the selection.

Use `nemo transcribe --replay-captured-wav --json <file.wav>` for a finalized Nemo recording. This mode sends the same WAV bytes to inference at the original microphone sample rate. It reruns preview scheduling in paced blocks of approximately 10 ms. The hints available at Stop can differ from the live session. Its `stop_to_text_ms` spans simulated Stop through final WAV construction, inference, and formatting. The daemon's `stop_to_dispatch_ms` includes delivery through paste dispatch. Keep results local and delete temporary WAVs when finished. The system can purge its temporary directory between sessions. Timing a selected live dictation includes one extra in-memory WAV copy. File writing starts after delivery.

`transcribe --replay-recording` feeds a saved 48 kHz mono PCM16 WAV at recording speed without using the microphone or clipboard. With `--json`, each result includes the raw `text`, the `formatted` transcript, the number of `preview_tokens` offered at Stop, and `stop_to_text_ms` through formatting. The matching `recording_replay` event on stderr counts speech-triggered wake submissions. Multiple files share the same helper. The initial model load occurs before each file's replay clock starts if a load is needed.

**Prepare Model** in Setup & Repair resumes an interrupted download for the active backend. The CLI commands `model path`, `model download`, and `model verify` use the configured engine. Run `backend setup nemo-fast` or `backend setup mlx-audio` to prepare the corresponding helper dependencies and weights. Only files with the pinned size and SHA-256 become usable weights. Downloads and migrations share an exclusive lock; canceling retains resumable data. `model verify` checks every pinned digest for managed weights and checks file availability for custom GGUF paths.

## Build and verify

Requires Apple Silicon, macOS 26+, Rust, Homebrew, and Xcode Command Line Tools. The preferred [Nemo Fast](nemo-fast.md) download is about **15.9 GB**. Allow additional space for dependencies and builds. Fast can stream with the original weights. Its optional [packed expert matrices](nemo-fast.md#how-fast-selects-expert-projections) use about 11 GB of additional memory. The older built-in model downloads about 21.35 GB. This is currently macOS-only.

```sh
cargo xtask check          # formatting, Clippy, and tests across both root and twin workspaces
cargo xtask build          # build the official promoted twin daemon (pass --legacy for v1)
cargo xtask package        # create signed official dist/Nemo.app (pass --legacy for v1)
cargo xtask install        # build, package, safely install ~/Applications/Nemo.app, confirm running build
cargo xtask upgrade        # fast-forward clean main, sync locked engine env, and safely install
cargo xtask setup          # prepare locked engine env, download pinned 4-bit model, and install app
cargo xtask download-model # resume pinned 4-bit model downloads and verify hashes
cargo xtask runtime        # build the preserved legacy native Metal runtime (v1 rollback only)
cargo xtask release-check  # inspect release inputs without publishing
cargo xtask privacy-check --gitleaks /path/to/gitleaks # optional source/history review
cargo xtask verify         # run checks and transcribe a generated WAV offline
```

`xtask` is a workspace member. The `.cargo/config.toml` alias runs it through Cargo; no separately installed task runner is needed. `crates/nemo-build` owns the native builder, packager, and installer shared by `xtask` and the Cargo bootstrap. The root package remains `nemo-dictate`, and Cargo shares the workspace lockfile and build directory.

The runtime revision is pinned in `crates/nemo-build/src/native.rs`; model revisions and hashes are in `models/manifest.json`. `cargo xtask check` needs no model, native runtime, microphone, or Accessibility permission. `NEMO_DATA_DIR` selects a separate absolute data directory for tests or another installation; `NEMO_RUNTIME` overrides the default runtime for fresh configurations.

The benchmark contract in `cargo xtask check` requires uv and Python 3.11+. The same tools run the optional diagnostics under `scripts/`, such as `verify-package.py`, `verify-lifecycle.py`, benchmarks, and the installed-audio verification helper. These helpers do not participate in the Rust build or installation path. `cargo xtask verify` needs the native runtime and model; it generates speech to a file and transcribes it without speaker playback or microphone capture. Live dictation checks require explicit authorization when speaker playback or microphone use would be disruptive.

See [release preparation](releasing.md) for source publication and signed app distribution. The dated verification documents record earlier implementations and test runs; their old commands are historical evidence, not current setup instructions.

### Silent indicator preview

```sh
cargo run --locked -- preview-indicator --output artifacts/indicator-preview
```

With `--features preview-tools` before the argument separator, this command also exercises the native theme menus, checks configuration round trips and saves light and dark preferences images when an output directory is supplied.

This previews Recording → Transcribing → hidden using the same native panel as dictation, feeds a synthetic sound envelope into the recording waveform, saves initial and successive PNGs of both visible states, and checks that their animation frames differ. It also checks panel visibility, the Transcribing label, first-click button behavior, stop/cancel callback routing, duplicate-click suppression, foreground-app preservation, and that hidden panels stop scheduling animation. It exits automatically without starting the daemon, opening the microphone, playing sounds, loading a model, or changing configuration. Omit `--output` to preview without saving images. Use this check when an audible dictation test would be disruptive; it does not verify the microphone, shortcut, transcription, or paste path.

### Safe upgrades

For routine source upgrades, run `cargo xtask upgrade` on a clean `main` branch. It fetches the configured origin’s main branch and accepts only a fast-forward. A feature branch, uncommitted work, or local-only commits leave the running app alone. After a busy-app refusal, finish dictating and rerun the same command. Use `cargo xtask install` for an intentional build from local edits.

Rerun the same upgrade after an interruption. A matching verified app and requested signer reuse the existing installation, including its running process and backup history. Two upgrades targeting the same checkout or app cannot run together. Replacement of an existing app uses an atomic filesystem exchange and keeps the prior bundle in the backups folder. If the installer itself is killed during launch confirmation, the next run checks the installed build again. The retained previous app is available for manual recovery if that build cannot start.

On the first install, one available Apple Development identity is selected automatically. To choose among multiple certificates, set `NEMO_SIGN_IDENTITY` to the desired certificate fingerprint from `security find-identity -v -p codesigning`. Upgrades reuse the exact signing certificate when its private key is available. If you renew the certificate, set the new fingerprint explicitly. The installer still compares designated requirements in both directions. Without an identity, ad hoc builds work, but a changed executable may need new microphone and Accessibility grants. To transition an existing installation to a chosen identity, run `NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset` once. Subsequent upgrades can reuse that identity.

After launch, installation reports the running app’s permissions and readiness, including when the installed payload was already current. Missing grants open Setup & Repair. A failed readiness query leaves the verified installation in place and reports that readiness is unverified. Run `nemo upgrade-status` to check again. Installs that defer launch report unchecked permissions when the app is stopped and request a check on the next launch.

If Accessibility looks enabled but Nemo still needs access, choose **Reset Accessibility…** in **Setup & Repair** and confirm. Drag the running app icon into the Accessibility list and turn it on. Nemo checks automatically. The reset affects only Accessibility for copies sharing this bundle ID. If the old row remains, remove it with **−** and add the app again. If controls are locked, contact your administrator.

On managed Macs, prefer successive builds from the same approved signer. After migrating, verify shortcut recording and paste, then install a second changed build without allowing a permission reset. Confirm the same grants and repeat the dictation test. A successful signature check alone cannot confirm these permissions.

The installer copies and verifies the candidate before stopping an idle app, rejects upgrades during recording/transcription/downloads, retains the previous bundle in `~/Applications/.Nemo.backups/`, and restores it if replacement, signature verification, or launch fails. The daemon checks the safe-quit request on its event loop so a newly started recording cannot race the installer. An idle running app is reopened after a successful upgrade. Quit older versions that lack safe-quit support manually before installing. The configuration and model directory are retained.

Use the same signing identity for successive local builds. An ad hoc rebuild can change its macOS permission identity, so the installer refuses that upgrade by default. After reviewing the candidate, explicitly allow a permission reset if needed:

```sh
cargo xtask install --allow-permission-reset
```

Then re-enable Nemo in Accessibility if macOS requires it. Retain the backup path printed by the installer for recovery; an ad hoc rollback can also require permission approval. For stable signed releases, set `NEMO_SIGN_IDENTITY` to a Developer ID Application identity when packaging. Developer ID signing, notarization, and permission continuity across signed releases still require release validation before public distribution.

### CI without hosted minutes

`.github/workflows/check.yml` contains the same local check command. It has **no push or pull-request trigger**. Manual dispatch is also gated on the repository variable `NEMO_ENABLE_HOSTED_CI=true`; leave it unset while Actions minutes are unavailable. Run `cargo xtask check` locally before review. Hosted CI has not been run.

Logs: `~/Library/Application Support/Nemo/daemon.log` and `inference.log`. Transcription timing events in `daemon.log` report model loading, request latency, audio duration, model reuse, and success as JSON, without audio or transcript content. CLI timing events go to stderr. Startup failures from Finder appear in `daemon.log`; `nemo doctor` checks paths and the input device, and distinguishes CLI permissions from those reported by the running daemon. `nemo permissions` inspects its own process without opening a microphone stream. An app launched from Finder can have different permissions than a command run from a permitted terminal.

### Trace a slow or canceled dictation

Filter daemon events by `dictation`. Compare `monotonic_ms` within one process. Use `ts` and `process_pid` to separate restarts. These events mark the work as it happens, even if the helper never returns a response.

- Follow `stop`, `audio_finalized`, `inference_started`, `final_submitted`, `transcription`, `worker_completed`, `delivery` and `dictation_idle`. A cold helper also records `model_load_started`, `helper_started` and `model_load`. A preload can start before the dictation.
- Measure Cancel from `cancel_received` (the first callback or control request Nemo sees) to `cancel_handled` (the event loop starts handling it) and separately to `dictation_idle`. This excludes any OS delay before the callback. During retirement, look for `helper_termination_requested` and `helper_exit` with `confirmed` true.
- Match `helper_pid` and `session` from `stream_started` or `final_submitted` to Fast events in `inference.log`. Whole-file requests can have a null session. Compare the helper's own monotonic times within that process only. Its `unix_ms` is wall time. A gap from `final_queued` to `final_started` is time waiting for the inference owner. Look for `preview_stop_requested`, `preview_stop_observed` and `preview_exited` to see whether an active preview reached a checkpoint or finished. `final_finished` and `final_failed` describe inference before HTTP delivery.

Standalone transcription uses the `cli/` log directory when using the default data directory or sharing a directory with a running daemon. This keeps CLI loads from rotating the daemon’s active log. Isolated replays with an explicit data directory keep their usual paths.

On each load, Nemo keeps the last 256 KiB of each of the previous three nonempty helper logs in `inference.1.log` (newest) through `inference.3.log`. The first line can be partial. If rotation fails, Nemo records `helper_log_rotation_failed` and tries appending to the active log instead. Demotion also keeps a snapshot of the same size in `inference-failed.log`. These owner-only files can contain runtime diagnostics alongside timing records. Review them before sharing. New lifecycle events contain only fixed labels, timing, IDs and status. No audio, transcript, model tokens or authorization headers are added.


### Readiness and recovery

The Nemo window's **Setup & Repair** tab shares the daemon's readiness snapshot. It offers the macOS microphone prompt, Accessibility repair, selected-backend model preparation, and an optional dictation test. It opens when a user first launches a bundle with missing assets or grants. A download starts when the user chooses **Prepare Model**. For local signed artifacts, **Install from File** uses the same installer transaction as `nemo install --from`, including exact-build startup confirmation and rollback. If the app's signing identity changes, the app requires confirmation before continuing and macOS may require fresh grants.

For live Accessibility testing, keep the signed review bundle in an Applications folder under a distinct bundle identifier and the test data in its isolated directory. A temporary bundle can receive a grant while failing System Settings’ app lookup, leaving the Accessibility list without a visible row. If dragging is ignored, use **Copy App Path**, then click **+** in Accessibility and use **Shift–Command–G** to paste the path to the running app.

The first tray row shows readiness independently of recording activity or the last result. When it says **Right Option blocked: enable Accessibility**, click that row to open the Accessibility settings pane and enable Nemo. Permission changes are observed every two seconds. Failed shortcut registration is retried on that interval; a granted permission alone does not count as a registered shortcut.

`nemo doctor` reads the same structured readiness snapshot from the running app. It lists all known blockers and their remedies, including commands that open the appropriate macOS settings pane. Older apps without the readiness protocol are reported as unknown; a stopped app is never reported as ready. Colors are automatic in terminals, disabled for redirected output or `NO_COLOR`, and overridable with `--color always` or `--color never`.

`nemo assist` prints the next blocker and its remedy, speaks the explanation with macOS `say`, then opens the relevant System Settings pane or Nemo Settings when available. Enable the permission yourself, then rerun the command to check the next blocker. The command does not change permissions, start recording, install software, or download models. Use `--silent` to skip speech, or `--dry-run` to print guidance without speech or opening settings. Speech failures still allow the settings action to run and are reported as errors. Assistance reads the running app's readiness without loading local configuration.

`src/readiness.rs` derives readiness from observed permissions, shortcut registration, microphone discovery, model assets, and runtime availability. The event loop owns these observations and projects its existing lifecycle into an `Activity` enum. Readiness does not require a loaded model: the inference worker can load it during recording.

| Observation | Readiness transition |
| --- | --- |
| Accessibility absent for Right Option | Accessibility blocker; settings action available |
| Accessibility granted, registration unsuccessful | Shortcut unavailable; retry every two seconds |
| Shortcut registered and all dependencies available | Ready when idle |
| Permission revoked or dependency lost | Corresponding blocker returns |
| Recording/transcription begins | Activity changes; existing blockers remain visible |

## Verify the MacBook audio path

Use the project skill [$verify-nemo](../.agents/skills/verify-nemo/SKILL.md) to test the installed app with real speaker playback and microphone capture. It checks loading during recording, start → stop → transcribe, actual text delivery, and the full five-minute idle timeout. The skill includes permission checks, evidence capture, and cleanup. It requires an audible speaker output, authorized microphone access, and a controlled paste destination.

## Design

The app and `xtask` share the Rust native builder, packaging, and installer library; the developer command does not wrap Python or Bash scripts. The main event loop owns the recording state, indicator, and all menu updates. Microphone opening and model work happen off the UI thread. Starting, recording, and working are explicit states; busy toggles cannot create overlapping inference jobs. Working records the job kind so only transcription shows the processing indicator. Cancellation marks a job before stopping its owned subprocess, so a late result cannot paste text. One authenticated loopback server serves the daemon's requests; the control socket is in a private directory. No window takes focus during dictation.

The indicator is a borderless, nonactivating AppKit panel centered at the selected edge of the visible area on the pointer's display. The controls stay fixed as the draft grows toward the opposite edge. Click the square button to stop recording and transcribe, or × to cancel and discard the recording. During transcription, × cancels the pending result. The buttons accept the first click without activating Nemo or taking keyboard focus, so the original application remains the paste target. A stop click only applies to an active recording; stale clicks cannot start a new one. Recording appears only after microphone startup succeeds and shows a scrolling history of the captured mono audio's RMS level. Levels cross from the audio callback through an atomic peak meter, so UI reads do not lock the recording buffer. Each frame adds the peak RMS measured since the previous sample. The Cloud curve connects adjacent levels without overshooting them. Silence returns to baseline immediately. Stopping switches to Transcribing with a continuously rotating spinner. Animation redraws run at most once every 33 ms while visible; completion, cancellation, errors, and shutdown hide the panel and stop animation wakeups. It joins Spaces and full-screen apps. This adapts [Handy's documented overlay](https://handy.computer/docs/advanced#overlay-position) and its macOS [panel](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/overlay.rs#L450-L485), [placement](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/overlay.rs#L180-L277), and [stop transition](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/actions.rs#L640-L652) at commit `7bfb2e2c934b798bcf6e3627653aed2439996f89`. Handy uses a Tauri webview; Nemo draws its own native panel without reusing Handy code or assets. Handy's live docs describe position and visibility together, while that source revision separates overlay style and position.

Handy's recording visualization receives `mic-level` events, smooths frequency buckets, and renders reactive bars in [RecordingOverlay.tsx](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src/overlay/RecordingOverlay.tsx#L137-L148). Its [spinner CSS](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src/overlay/RecordingOverlay.css#L385-L399) rotates every 0.7 seconds. Nemo uses a time history of audio amplitude and an elapsed-time native arc instead; it adds no webview, FFT, VAD model, or copied assets. These mechanisms were inspected at the pinned commit; Handy itself was not run as part of this comparison.

The controller is MIT licensed. The model uses OpenMDW-1.1; the native runtime uses Apache-2.0 and includes its third-party notices. Bundled runtime notices are under `Nemo.app/Contents/Resources/licenses`.

## Model and runtime

Uses [NVIDIA Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), the [AtomicChat IQ4_NL conversion](https://huggingface.co/AtomicChat/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF), and NVIDIA's [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) Metal backend. The controller, microphone capture, shortcut, and paste integration are Rust. Inference runs in a managed helper subprocess: the preferred Nemo Fast helper or one of the deprecated engines. No cloud service or API key is required at runtime.

## Microphone selection

Choose **Settings → Preferred mic** to use the system default or a specific input.
Nemo saves the device ID and name in `config.toml`; an omitted `microphone` table
uses the system default. The menu and Settings show the current input. Available
inputs refresh every two seconds without opening a recording stream.

If the saved microphone is unavailable or fails to open, Nemo tries the macOS
default automatically. The saved choice stays selected and takes priority for
new recordings when it becomes usable again. Settings marks the preferred mic
as disconnected and shows the fallback input. The menu shows the mic in use
while recording. If the active mic disconnects, Nemo discards that recording. Start
dictation again to use the fallback. If the default cannot be used, choose another
input in **Settings → Preferred mic** or connect one and retry.

To verify on macOS, select a removable input, disconnect it, and start dictation
with the system default. Reconnect it and confirm that the next recording uses
the saved input. Unplug it during capture and check that a new recording can
start after the interrupted one ends. Follow the `verify-nemo` skill for acoustic
transcription and clipboard verification.

For a brief hardware stream check that discards captured samples:

```sh
cargo test --locked audio::tests::real_microphone_opens_by_id_and_automatically_falls_back -- --ignored --exact
```

The test captures samples and checks the level meter with a simulated missing
preference, with the system default, and with that device selected by ID.
