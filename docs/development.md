# Development and advanced configuration

For installation and everyday dictation, start with the [README](../README.md). Run the source-build commands below from a repository checkout.

## Source installation and isolated testing

`cargo xtask setup` syncs the locked Python 3.12 + MLX speech runtime with `uv`, downloads and verifies the pinned 4-bit Nemotron model into `~/Library/Application Support/Nemo/models/<pinned revision>/`, and packages, installs, and opens `~/Applications/Nemo.app`. `cargo xtask install` syncs the runtime and builds/installs `Nemo.app` without downloading the model first; **Setup & Repair** offers a resumable download when weights are missing.

A signed receipt (`Contents/Resources/install-receipt.json`) records the executable, bundled engine, and metadata hashes. Re-running `cargo xtask install` verifies and reuses an up-to-date app. Updates keep the installer’s busy-app refusal, signing-identity check, backup, and rollback behavior.

| Environment variable | Purpose |
| --- | --- |
| `NEMO_DATA_DIR` | Absolute directory for settings, models, logs, and sockets. |
| `NEMO_APP_PATH` | Absolute destination ending in `.app`; defaults to `~/Applications/Nemo.app`. |
| `NEMO_SIGN_IDENTITY` | Explicit signing identity for packaging. Overrides automatic selection. New installs prefer an available Apple Development identity. Updates reuse the installed authority. |

For an isolated install test, set **both** `NEMO_DATA_DIR` and `NEMO_APP_PATH`. Changing only the data directory still uses the normal app destination.

To build, package, and verify a separate app without opening it or downloading model weights:

```sh
nemo_check=$(mktemp -d /tmp/nemo-install-check.XXXXXX)
NEMO_DATA_DIR="$nemo_check/data" NEMO_APP_PATH="$nemo_check/Nemo.app" \
  cargo xtask install --no-launch
codesign --verify --deep --strict "$nemo_check/Nemo.app"
```

Run the same isolated `install --no-launch` command again to verify payload reuse. Keep both overrides when testing launch or Setup & Repair against the isolated app.

## Configure

Choose **Settings…** from Nemo’s menu bar icon (or run `~/Applications/Nemo.app/Contents/MacOS/nemo settings`). Changes save immediately to `~/Library/Application Support/Nemo/settings.json` with `0600` permissions. When upgrading from an earlier release that used `config.toml`, Nemo imports compatible preferences automatically.

- **Microphone** — Choose the macOS system default or a specific input device. If a saved microphone disconnects, Nemo falls back to the system default and restores your preference once it reconnects.
- **Delivery & formatting** — Toggle **Auto-paste into active app** (`paste`, default on), **Remove trailing period** (`remove_trailing_period`, default on), and **Show live draft while speaking** (`show_live_draft`, default on).
- **Sounds** — Choose **Handy Marimba** (default), **macOS Recording**, **Minimal**, **Chime**, or **Off** (`handy_marimba`, `macos_recording`, `minimal`, `chime`, `off`), and preview cues with **Play start**, **Play stop**, and **Play finish**.
- **Idle unload** — Automatically unload the speech model after inactivity (`0` / Off, `60` / 1 min, `300` / 5 min default, or `900` / 15 min).
- **General** — Toggle **Launch on startup** (via macOS Login Items, available when running `Nemo.app`) and **Keep recent recordings**.

To inspect the effective configuration from the terminal:

```sh
~/Applications/Nemo.app/Contents/MacOS/nemo config
```

Settings stored in `~/Library/Application Support/Nemo/settings.json`:

```json
{
  "microphone": null,
  "paste": true,
  "remove_trailing_period": true,
  "show_live_draft": true,
  "idle_unload_secs": 300,
  "preload_model": false,
  "sound_pack": "handy_marimba",
  "keep_recent_recordings": false
}
```

Model weights live in `~/Library/Application Support/Nemo/models/<pinned revision>/`, independently of this checkout and app upgrades. The installed `Nemo.app` bundles its speech engine (`Contents/Resources/twin-engine/`), Seatbelt sandbox profile (`local-only.sb`), pinned model manifest, and licenses.

## CLI

The installed app executable at `~/Applications/Nemo.app/Contents/MacOS/nemo` provides CLI control for the running daemon and offline transcription:

```sh
NEMO="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
"$NEMO" status
"$NEMO" status --json
"$NEMO" readiness
"$NEMO" permissions
"$NEMO" start
"$NEMO" stop
"$NEMO" cancel
"$NEMO" copy-last
"$NEMO" warm
"$NEMO" unload
"$NEMO" settings
"$NEMO" setup
"$NEMO" config
"$NEMO" quit
"$NEMO" model status
"$NEMO" model verify
"$NEMO" model download
"$NEMO" transcribe recording.wav
"$NEMO" transcribe --json recording.wav
```

`transcribe` runs an isolated, Seatbelt-confined engine subprocess and shuts it down on completion. Use the running daemon for repeated dictation so recordings reuse the loaded model. By default the daemon discards captured audio after delivery, and the clipboard retains the latest transcript.

To keep personal examples for replay, turn on **Keep recent recordings** in **Settings**. This takes effect immediately for new dictations and persists as `keep_recent_recordings` in `settings.json`.

**Prepare Model** in **Setup & Repair** (and `model download`) resumes an interrupted download inside a constrained download sandbox. Only files matching the pinned size and SHA-256 digest in `models/manifest.json` become usable weights. `model verify` checks every pinned digest.

## Build and verify

Requires Apple Silicon, macOS 26+, Rust, Homebrew, `uv`, and Xcode Command Line Tools. The pinned 4-bit speech model download is about **19.5 GB** (18.2 GiB). Allow additional space for dependencies and builds. The preserved legacy built-in model downloads about 21.35 GB. This is currently macOS-only.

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

`xtask` is a workspace member. The `.cargo/config.toml` alias runs it through Cargo; no separately installed task runner is needed. `twin/` builds the official `Nemo.app` (`twin-daemon`, `twin-packager`, and `twin/engine/`), and `crates/nemo-build` owns the shared guarded installer used by `xtask`. The preserved legacy `nemo-dictate` package remains available via `--legacy` flags for rollback and paired A/B comparisons.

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

After launch, installation reports the running app’s permissions and readiness, including when the installed payload was already current. Missing grants open Setup & Repair. A failed readiness query leaves the verified installation in place and reports that readiness is unverified. Run `~/Applications/Nemo.app/Contents/MacOS/nemo upgrade-status` (or `readiness`) to check again. Installs that defer launch report unchecked permissions when the app is stopped and request a check on the next launch.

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

Logs: `~/Library/Application Support/Nemo/daemon.log` and `inference.log`. Transcription timing events in `daemon.log` report model loading, request latency, audio duration, model reuse, and success as JSON, without audio or transcript content. Startup failures from Finder appear in `daemon.log`. Run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness` to inspect permissions, microphone, and model status reported by the running daemon; `permissions --self` inspects the CLI process itself without opening a microphone stream. An app launched from Finder can have different permissions than a command run from a permitted terminal.

### Trace a slow or canceled dictation

Filter daemon events by `dictation`. Compare `monotonic_ms` within one process. Use `ts` and `process_pid` to separate restarts. These events mark the work as it happens, even if the helper never returns a response.

- Follow `stop`, `audio_finalized`, `inference_started`, `final_submitted`, `transcription`, `worker_completed`, `delivery` and `dictation_idle`. A cold helper also records `model_load_started`, `helper_started` and `model_load`. A preload can start before the dictation.
- Measure Cancel from `cancel_received` (the first callback or control request Nemo sees) to `cancel_handled` (the event loop starts handling it) and separately to `dictation_idle`. This excludes any OS delay before the callback. During retirement, look for `helper_termination_requested` and `helper_exit` with `confirmed` true.
- Match `helper_pid` and `session` from `stream_started` or `final_submitted` to Fast events in `inference.log`. Whole-file requests can have a null session. Compare the helper's own monotonic times within that process only. Its `unix_ms` is wall time. A gap from `final_queued` to `final_started` is time waiting for the inference owner. Look for `preview_stop_requested`, `preview_stop_observed` and `preview_exited` to see whether an active preview reached a checkpoint or finished. `final_finished` and `final_failed` describe inference before HTTP delivery.

Standalone transcription uses the `cli/` log directory when using the default data directory or sharing a directory with a running daemon. This keeps CLI loads from rotating the daemon’s active log. Isolated replays with an explicit data directory keep their usual paths.

On each load, Nemo keeps the last 256 KiB of each of the previous three nonempty helper logs in `inference.1.log` (newest) through `inference.3.log`. The first line can be partial. If rotation fails, Nemo records `helper_log_rotation_failed` and tries appending to the active log instead. Demotion also keeps a snapshot of the same size in `inference-failed.log`. These owner-only files can contain runtime diagnostics alongside timing records. Review them before sharing. New lifecycle events contain only fixed labels, timing, IDs and status. No audio, transcript, model tokens or authorization headers are added.


### Readiness and recovery

The Nemo window’s **Setup & Repair** tab shares the daemon’s readiness snapshot. It guides you through the three required checks (**Microphone**, **Shortcut & paste**, and **Speech model**) and includes an optional dictation test. Choose **Prepare Model** to start or resume the pinned model download inside the constrained download sandbox.

For live Accessibility testing, keep the signed review bundle in an Applications folder under a distinct bundle identifier and the test data in its isolated directory. A temporary bundle can receive a grant while failing System Settings’ app lookup, leaving the Accessibility list without a visible row. If dragging is ignored, use **Copy App Path**, then click **+** in Accessibility and use **Shift–Command–G** to paste the path to the running app.

Run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness` (or `status --json`) to read the structured readiness snapshot from the running app. Readiness does not require a loaded model: the inference worker loads it automatically during recording.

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

Uses [NVIDIA Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) via the pinned 4-bit MLX checkpoint ([`wcygan/Nemotron-3.5-Transcribe-30B-A4B-MLX-Nemo-4bit`](https://huggingface.co/wcygan/Nemotron-3.5-Transcribe-30B-A4B-MLX-Nemo-4bit)) running inside Nemo’s Seatbelt-confined local MLX engine. The controller, microphone capture, shortcut, and paste integration are Rust. No cloud service or API key is required at runtime. The legacy GGUF / [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) build remains available via `--legacy` flags in `cargo xtask` for rollback and A/B comparisons.

## Microphone selection

Choose **Settings → Microphone** to use the system default or a specific input.
Nemo saves the device ID and name in `settings.json` (and imports existing `microphone` preferences from `config.toml`); a `null` microphone entry uses the system default. The menu and Settings show the current input, updated via CoreAudio device-change notifications without polling.

If the saved microphone is unavailable or fails to open, Nemo tries the macOS
default automatically. The saved choice stays selected and takes priority for
new recordings when it becomes usable again. Settings marks the preferred mic
as disconnected and shows the fallback input. The menu shows the mic in use
while recording. If the active mic disconnects, Nemo discards that recording. Start
dictation again to use the fallback. If the default cannot be used, choose another
input in **Settings → Microphone** or connect one and retry.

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
