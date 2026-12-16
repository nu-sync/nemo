# Development and advanced configuration

For installation and everyday dictation, start with the [README](../README.md). Run the source-build commands below from a repository checkout.

## Source installation and isolated testing

`cargo xtask setup` syncs the locked Python 3.12 + MLX speech runtime with `uv`, downloads and verifies the pinned 4.3 GB Cohere Transcribe 2 (2B) model into `~/Library/Application Support/Nemo/models/<pinned revision>/`, and packages, installs, and opens `~/Applications/Nemo.app`. `cargo xtask install` syncs the runtime and builds/installs `Nemo.app` without downloading the model first; **Setup & Repair** offers a resumable download when weights are missing.

A signed receipt (`Contents/Resources/install-receipt.json`) records the executable, bundled engine, metadata hashes, and `signing_mode` (`"certificate"` or `"adhoc"`). Re-running `cargo xtask install` verifies and reuses an up-to-date app. Updates keep the installer’s busy-app refusal, signing-identity check, backup, and rollback behavior.

| Environment variable | Purpose |
| --- | --- |
| `NEMO_DATA_DIR` | Absolute directory for settings, models, logs, and sockets. |
| `NEMO_APP_PATH` | Absolute destination ending in `.app`; defaults to `~/Applications/Nemo.app`. |
| `NEMO_SIGN_IDENTITY` | Explicit signing identity for packaging. Overrides automatic selection. New installs prefer an unambiguous `Apple Development` identity, then a local `"Nemo Local Signing"` certificate (`cargo xtask setup-signing`). Updates reuse the installed authority. |

For an isolated install test, set **both** `NEMO_DATA_DIR` and `NEMO_APP_PATH`. Changing only the data directory still uses the normal app destination.

To build, package, and verify a separate app without opening it or downloading model weights:

```sh
nemo_check=$(mktemp -d /tmp/nemo-install-check.XXXXXX)
NEMO_DATA_DIR="$nemo_check/data" NEMO_APP_PATH="$nemo_check/Nemo.app" \
  cargo xtask install --no-launch
codesign --verify --deep --strict "$nemo_check/Nemo.app"
```

Run the same isolated `install --no-launch` command again to verify payload reuse. Keep both overrides when testing launch or Setup & Repair against the isolated app.

## Voice cleanup

**Settings → Dictation → Voice cleanup** takes effect at the next Start. The setting also applies to the next `nemo transcribe` invocation. **Clean transcript** independently controls text cleanup.

| Choice | `voice_cleanup` | Audio clip | Live draft, final dictation and WAV transcription |
| --- | --- | --- | --- |
| Off (default) | `off` | Original | Original |
| Audio clips only | `audio_clips` | Enhanced | Original |
| Transcription only | `transcription` | Original | Enhanced |
| Audio clips and transcription | `both` | Enhanced | Enhanced |

For Apple Silicon, prepare the optional files once in this checkout before packaging or installing. Allow about 45 MiB of extra space in the app.

```sh
uv run --no-project --python '>=3.11' scripts/prepare-voice-cleanup.py
cargo xtask package
```

The preparation script verifies the [pinned files](../models/voice-cleanup.json) before staging them under `vendor/voice-cleanup`. Use `--from-dir DIR` with the six unpacked files for offline setup. The packager checks the staged bytes, signs both libraries and bundles the model and licenses. A checkout without the directory still builds. Its picker is unavailable unless you need to turn off a previously saved choice. A failed cleanup stops that recording. Select Off to retry with the original sound.

### Compare a take locally

Run the signed app on an explicitly selected mono PCM16 WAV (16 or 48 kHz, up to 120 seconds). Choose a new directory on each invocation.

```sh
private=$(mktemp -d /tmp/nemo-listen.XXXXXX)
for mode in off audio-clips transcription both; do
  dist/Nemo.app/Contents/MacOS/nemo preview-voice-cleanup "$TAKE" \
    --mode "$mode" --output "$private/$mode"
done
```

Each private directory contains the full-rate `clip.wav` before AAC, the actual `clip.m4a` export, and a PCM16 copy of the recognition input, `speech.wav`. Keep these files private and remove them after review. Playback and clipboard delivery stay off. The command reports processing and final drain time separately from encoding, recognition and paste. Use a fresh `NEMO_DATA_DIR` with cleanup off when transcribing `speech.wav` to avoid filtering it twice.

## Configure

Choose **Settings…** from Nemo’s menu bar icon (or run `~/Applications/Nemo.app/Contents/MacOS/nemo settings`). Changes save immediately to `~/Library/Application Support/Nemo/settings.json` with `0600` permissions. When upgrading from an earlier release that used `config.toml`, Nemo imports compatible preferences automatically.

- **Dictation** groups the microphone, **While speaking** (`show_live_draft`), shortcuts and a link to **Customization**. If a saved microphone disconnects, Nemo uses an available input and returns to the preferred device when it reconnects.
- **Customization** offers [150 presets](live-preview.md#customize-the-panel) and independent choices for `preview.color`, `preview.shape`, `preview.waveform` and `preview.edge`. **Sensitivity** (`preview.sensitivity`: `low`, `medium` by default, or `high`) sets how much sound [moves the waveform](waveform-sensitivity.md). Each edit updates the example and active recording. Legacy theme names in `preview.shape` load as presets. Split becomes Classic and Halo becomes Aurora. The next save writes the five fields.
- **Text & paste** controls automatic paste (`paste`), trailing period removal (`remove_trailing_period`) and filler reduction (`clean_transcript`). All three default to on.
- **Sounds** lets you choose a pack or Off and preview Start, Stop and Finish separately. **Compact finish** (`compact_finish_cue`, default off) keeps Stop and skips Finish for successful delivery within 120 ms.
- **General** shows the model, offers **Open Nemo at login** when running Nemo.app and sets the idle unload interval to Never, 1 minute, 5 minutes (default) or 15 minutes.
- **Setup & repair** shows permission, input, model and speech engine readiness. Once ready, you can test dictation in a dedicated field.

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
  "preview": { "color": "classic", "shape": "card", "waveform": "levels", "edge": "bottom", "sensitivity": "medium" },
  "clean_transcript": true,
  "voice_cleanup": "off",
  "idle_unload_secs": 300,
  "preload_model": false,
  "sound_pack": "handy_marimba",
  "compact_finish_cue": false,
  "keep_recent_recordings": false
}
```

Model weights live in `~/Library/Application Support/Nemo/models/<pinned revision>/`, independently of this checkout and app upgrades. The installed `Nemo.app` bundles its speech engine (`Contents/Resources/engine/`), Seatbelt sandbox profiles (`local-only.sb`, `engine-local-only.sb`), pinned model manifest, and licenses.

## CLI

The installed app executable at `~/Applications/Nemo.app/Contents/MacOS/nemo` provides CLI control for the running daemon and offline transcription:

```sh
NEMO="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
"$NEMO" status
"$NEMO" status --json
"$NEMO" readiness
"$NEMO" check-engine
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
"$NEMO" relaunch
"$NEMO" quit
"$NEMO" model status
"$NEMO" model verify
"$NEMO" model download
"$NEMO" transcribe recording.wav
"$NEMO" transcribe --json recording.wav
```

`transcribe` runs an isolated, Seatbelt-confined engine subprocess and shuts it down on completion. Use the running daemon for repeated dictation so recordings reuse the loaded model. Right Option delivers text. Right Command + Right Option ends the same live preview and delivers a [temporary audio file](local-only-audit.md#local-data). Both honor `paste`. Transcript cleanup and punctuation only affect text.

The audio worker packs mono samples into signed 16-bit PCM before resampling for the speech model. The delivery worker uses AudioToolbox to encode AAC in M4A only on request. Common 44.1 and 48 kHz inputs retain their rate at a target of 96 kb/s. Lower input rates use up to 48 kb/s through 24 kHz. The encoder caps output at 48 kHz. No external codec executable is required.

The older `keep_recent_recordings` key is retained for compatibility. The daemon has no active recording-history writer. Use only explicitly selected private files with the replay harness. Setup test text stays out of Copy Last Dictation, though the macOS clipboard may retain a copy.

**Prepare Model** in **Setup & Repair** (and `model download`) resumes an interrupted download inside a constrained download sandbox. Only files matching the pinned size and SHA-256 digest in `models/manifest.json` become usable weights. `model verify` checks every pinned digest.

## Build and verify

Requires Apple Silicon (16 GB+ unified memory recommended), macOS 26.2+ (the locked MLX files are built for 26.2), Rust, Homebrew, `uv`, and Xcode Command Line Tools. The pinned Cohere Transcribe 2 (2B) speech model download is **4.3 GB** (`4,296,643,625` B across 5 files) and uses about 2.8 GB of unified memory on M5 Macs and 4.8 GB on M1–M4 while loaded. Allow additional space for dependencies and builds. This is currently macOS-only.

```sh
cargo xtask check          # formatting, Clippy, and tests across the Rust workspace and Python test suites
cargo xtask build          # build the release daemon and CLI
cargo xtask package        # create signed dist/Nemo.app
cargo xtask install        # build, package, safely install ~/Applications/Nemo.app, confirm running build
cargo xtask upgrade        # fast-forward clean main, sync locked engine env, and safely install
cargo xtask setup          # prepare locked engine env, download pinned Cohere 2B model, and install app
cargo xtask setup-signing  # create & trust a local "Nemo Local Signing" code-signing cert (no Apple Dev account needed)
cargo xtask download-model # resume pinned Cohere 2B model download and verify SHA-256 digests
cargo xtask release-check  # inspect release inputs without publishing
cargo xtask privacy-check --gitleaks /path/to/gitleaks # optional source/history review
cargo xtask verify         # run checks and transcribe a generated WAV offline
```

`xtask` is a member of the single root Cargo workspace (`crates/nemo-build`, `crates/nemo-protocol`, `crates/nemo-audio`, `crates/nemo-daemon`, `crates/nemo-packager`, `crates/nemo-replay`, `xtask/`). The `.cargo/config.toml` alias runs it through Cargo; no separately installed task runner is needed. `nemo-daemon`, `nemo-packager`, and `engine/` build and package `Nemo.app`, and `crates/nemo-build` owns the shared guarded installer used by `xtask`.

Model revisions and SHA-256 digests are pinned in `models/manifest.json`; the Python MLX runtime is locked in `engine/nemo-engine.py.lock`. `cargo xtask check` needs no model weights, microphone, or Accessibility permission. `NEMO_DATA_DIR` selects a separate absolute data directory for isolated tests.

The benchmark and test checks in `cargo xtask check` require `uv` and Python 3.11+. The same tools run the optional diagnostics under `scripts/`, such as `verify-offline.py`, `verify-offline-model.py` and benchmarks. `cargo xtask verify` needs the locked runtime and pinned Cohere Transcribe 2 weights; it generates speech to a WAV file and transcribes it offline without speaker playback or microphone capture. Live dictation checks require explicit authorization when speaker playback or microphone use would be disruptive.

See [release preparation](releasing.md) for source publication and signed app distribution. See [verification](verification.md) to choose a check.

### Silent UI preview

```sh
~/Applications/Nemo.app/Contents/MacOS/nemo preview-overlay --output artifacts/overlay-preview
~/Applications/Nemo.app/Contents/MacOS/nemo preview-preferences --output artifacts/preferences-preview
```

The [isolated preview commands](live-preview.md#inspect-without-recording) render every theme at both positions and all six Settings pages. The harness checks native control actions and frames using synthetic data. It leaves live recording and paste untested.

### Safe upgrades

For routine source upgrades, run `cargo xtask upgrade` on a clean `main` branch. It fetches the configured origin’s main branch and accepts only a fast-forward. A feature branch, uncommitted work, or local-only commits leave the running app alone. After a busy-app refusal, finish dictating and rerun the same command. Use `cargo xtask install` for an intentional build from local edits.

Rerun the same upgrade after an interruption. A matching verified app and requested signer reuse the existing installation, including its running process and backup history. Two upgrades targeting the same checkout or app cannot run together. Replacement of an existing app uses an atomic filesystem exchange and keeps the prior bundle in the backups folder. If the installer itself is killed during launch confirmation, the next run checks the installed build again. The retained previous app is available for manual recovery if that build cannot start.

On the first install, Nemo automatically selects an unambiguous `Apple Development` identity if available, or else a local `"Nemo Local Signing"` certificate created with `cargo xtask setup-signing` (10-year RSA-2048 self-signed Code Signing certificate in `~/Library/Keychains/login.keychain-db`, signed offline with `--timestamp=none --options runtime`, requiring no Apple Developer account). Run `cargo xtask setup-signing --help` for `--name` and `--force` options; re-running without `--force` is idempotent whenever a stable signing identity already exists. To choose among multiple certificates, set `NEMO_SIGN_IDENTITY` to the desired certificate fingerprint from `security find-identity -v -p codesigning`. Upgrades reuse the exact signing certificate when its private key is available. If you renew the certificate, set the new fingerprint explicitly. The installer still compares designated requirements in both directions. Without an identity, ad hoc builds work (`signing_mode: "adhoc"` in `install-receipt.json`), but a changed executable may need new Microphone and Accessibility grants. To transition an existing ad hoc installation to a stable certificate, run `cargo xtask setup-signing` followed by `cargo xtask upgrade --allow-permission-reset` (or `NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset`) once. Subsequent upgrades reuse that identity automatically.

When an upgrade to a standard `~/Applications` or `/Applications` destination replaces an existing bundle with `--allow-permission-reset` and the signing identity actually changed (`same_identity == false`), the installer automatically clears stale Accessibility entries via `/usr/bin/tccutil reset Accessibility computer.nemo.dictate` right after swapping the bundle and before launching the new app (best-effort; never rolls back a verified install, and never runs on fresh installs, same-identity upgrades, or isolated temporary test destinations).

After launch, installation reports the running app’s permissions and readiness, including when the installed payload was already current. Missing grants open Setup & Repair. A failed readiness query leaves the verified installation in place and reports that readiness is unverified. Run `~/Applications/Nemo.app/Contents/MacOS/nemo upgrade-status` (or `readiness`) to check again. Installs that defer launch report unchecked permissions when the app is stopped and request a check on the next launch.

If Accessibility looks enabled but Nemo still needs access (or when running an ad hoc build), choose **Reset & Open Accessibility…** in **Setup & Repair** and confirm. Nemo atomically runs `tccutil reset Accessibility computer.nemo.dictate`, calls `AXIsProcessTrustedWithOptions(kAXTrustedCheckOptionPrompt=true)` to register the current build in the Accessibility list, and opens **Privacy & Security → Accessibility** so you only need to flip the toggle ON. When Accessibility flips from off to on while **Setup & Repair** is open and Nemo is idle, Nemo automatically relaunches itself once to activate auto-paste (`CGPreflightPostEventAccess`) and reopens **Setup & Repair** (otherwise click **Finish & Relaunch Nemo**). The reset affects only Accessibility for copies sharing this bundle ID. If the old row remains, remove it with **−** and add the app again. If controls are locked, contact your administrator.

On managed Macs, prefer successive builds from the same approved signer. After migrating, verify shortcut recording and paste, then install a second changed build without allowing a permission reset. Confirm the same grants and repeat the dictation test. A successful signature check alone cannot confirm these permissions.

The installer copies and verifies the candidate before stopping an idle app, rejects upgrades during recording/transcription/downloads, retains the previous bundle in `~/Applications/.Nemo.backups/`, and restores it if replacement, signature verification, or launch fails. The daemon checks the safe-quit request on its event loop so a newly started recording cannot race the installer. An idle running app is reopened after a successful upgrade. Quit older versions that lack safe-quit support manually before installing. The configuration and model directory are retained.

Use the same signing identity for successive local builds. An ad hoc rebuild can change its macOS permission identity, so the installer refuses that upgrade by default. After reviewing the candidate, explicitly allow a permission reset if needed:

```sh
cargo xtask install --allow-permission-reset
```

Then re-enable Nemo in Accessibility if macOS requires it. Retain the backup path printed by the installer for recovery; an ad hoc rollback can also require permission approval. For stable signed releases, set `NEMO_SIGN_IDENTITY` to a Developer ID Application identity when packaging. Developer ID signing, notarization, and permission continuity across signed releases still require release validation before public distribution.

### Hosted checks

[`check.yml`](../.github/workflows/check.yml) runs on every pull request, on every push to `main`, and on demand with `gh workflow run check.yml`. It uses the standard `macos-26` runner, which is [free for public repositories](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). A newer push cancels the older run of the same pull request. Runs on `main` always finish.

There are two jobs, so a stale review never hides a failing test:

- `check` runs `cargo xtask check --skip-mlx`.
- `offline model` runs the [offline process model](../verification/offline/README.md).

Neither covers:

| Not covered | Why | Check it locally |
| --- | --- | --- |
| Locked MLX engine tests | Nobody has shown that they pass on the runner's virtual GPU | `cargo xtask check --require-mlx` |
| Transcription | The speech model is not downloaded | `cargo xtask verify` |
| Voice cleanup on real audio | Its [optional files](#voice-cleanup) are not downloaded, and its tests pass without them | Prepare the files, then run `cargo xtask check` |
| Microphone, paste, permissions, signing identities | They need a real Mac and its owner | [$verify-nemo](../.agents/skills/verify-nemo/SKILL.md) |

The `offline model` job fails when a pull request changes a file listed in [`source-map.json`](../verification/offline/source-map.json), including `main.rs`, `engine_worker.rs` and `coordinator.rs`. Review the change against the mapping, then [refresh the hashes](../verification/offline/README.md#negative-controls-and-maintenance) in the same pull request. Run both checks before pushing:

```sh
cargo xtask check
uv run --no-project scripts/verify-offline-model.py --fetch-tools --self-test --output "artifacts/offline-model-$(date +%s)"
```

Logs: the app writes `~/Library/Application Support/Nemo/daemon.log`, and `nemo transcribe` writes `inference.log` beside it. Timing events report model loading, request latency, audio duration, model reuse, and success as JSON, without audio or transcript content. Run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness` to inspect permissions, microphone, and model status reported by the running daemon; `permissions --self` inspects the CLI process itself without opening a microphone stream. An app launched from Finder can have different permissions than a command run from a permitted terminal.

### Trace a slow or canceled dictation

Use `uv run --no-project scripts/telemetry-report.py --comparison --by build`. Correlate `session_id` or `dictation` within the same build and process. The [timing events](delivery-latency.md#timing-events) distinguish Start, audio readiness, Stop, dispatch, closure and idle. Audio attachments emit their own `audio_clip` event to keep encoding time out of text latency statistics. Use the automatic paste group for the dispatch goal.

### Readiness and recovery

The Nemo window’s **Setup & Repair** tab shares the daemon’s readiness snapshot. It guides you through the three required checks (**Microphone**, **Shortcut & paste**, and **Speech model**) and includes an optional dictation test. Choose **Prepare Model** to start or resume the pinned model download inside the constrained download sandbox.

The speech model only counts as ready when the engine can start too. At launch, Nemo resolves the engine's Python as a dictation would and imports the engine on a background thread, without loading the model. If `uv`, the locked packages or engine files are missing, **Setup & Repair** names the missing part and what to do, and Nemo starts no recording that it could not transcribe. If the packages are installed but do not load, the check reinstalls them from uv's cache, still offline. The app tries that once and repeats it only after a check has passed. uv keeps a separate environment for each copy of the engine, so syncing the source checkout does not repair the app's. Nemo checks again when you return to the window, choose **Check Again**, try to dictate, or after the engine fails to start. Run `nemo check-engine` for the same check without the app. If the engine stops before it is ready, the last line it wrote to stderr is in the failed `model_load` event in `daemon.log`.

Nemo opens **Setup & Repair** by itself at launch while the model, the engine, microphone access or Accessibility is missing. Closing the window is remembered in `run/setup-dismissed` for those parts, so it stays closed on later launches until something else is missing. The rules are in `setup_prompt.rs`, where they can be tested without a window.

For live Accessibility testing, keep the signed review bundle in an Applications folder under a distinct bundle identifier and the test data in its isolated directory. A temporary bundle can receive a grant while failing System Settings’ app lookup, leaving the Accessibility list without a visible row. If dragging is ignored, use **Copy App Path**, then click **+** in Accessibility and use **Shift–Command–G** to paste the path to the running app.

Run `~/Applications/Nemo.app/Contents/MacOS/nemo readiness` (or `status --json`) to read the structured readiness snapshot from the running app. Readiness does not require a loaded model: the inference worker loads it automatically during recording.

| Observation | Readiness transition |
| --- | --- |
| Accessibility absent for Right Option | Accessibility blocker; settings action available |
| Accessibility granted while running, `post_events` cached false | Right Option registers live via `com.apple.accessibility.api`; auto-relaunches once to activate auto-paste when **Setup & Repair** is open and idle (otherwise **Finish & Relaunch Nemo** offered) |
| Engine runtime missing (`engine_runtime_ready: false`) | Speech model blocker with instructions; **Check Again** available |
| Shortcut registered and all dependencies available | Ready when idle |
| Permission revoked or dependency lost | Corresponding blocker returns |
| Recording/transcription begins | Activity changes; existing blockers remain visible |

## Verify the MacBook audio path

Use the project skill [$verify-nemo](../.agents/skills/verify-nemo/SKILL.md) to test the installed app with real speaker playback and microphone capture. It needs permission to play sound and use the microphone. Checking visible paste also needs a scratch text field.

## Design

The app and `xtask` share the Rust native builder, packaging, and installer library; the developer command does not wrap Python or Bash scripts. The main event loop owns the recording state, indicator, and all menu updates. Microphone opening and model work happen off the UI thread. Starting, recording, and working are explicit states; busy toggles cannot create overlapping inference jobs. Working records the job kind so only transcription shows the processing indicator. Cancellation marks a job before stopping its owned subprocess, so a late result cannot paste text. The daemon talks to one engine process over a Unix socket in a private directory. The control socket is also private. No window takes focus during dictation.

The [recording panel](live-preview.md) stays on the pointer’s display, centered along the chosen edge of the visible area. It accepts the first click without activating Nemo. Stop stays pinned as words wrap. Only Stop during opening or recording can request finalization. Escape cancels dictation, including a pending result during transcription. A stale click cannot start a recording.

The [preview statechart](../verification/preview/README.md) describes how styling changes interact with visibility, controls and cancellation. The audio worker publishes RMS and both peak magnitudes for each 5 ms of speech to a lock-free ring with room for 160 ms. The UI receives only those measurements. An AppKit display link interpolates the waveform history at up to 120 Hz. Stop clears provisional text immediately. Long waits show progress dots. The display link pauses when hidden or showing a static recovery hint. See [profiling the preview](live-preview.md#measure-motion) for the synthetic release fixture.

This adapts [Handy's documented overlay](https://handy.computer/docs/advanced#overlay-position) and its macOS [panel](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/overlay.rs#L450-L485), [placement](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/overlay.rs#L180-L277), and [stop transition](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src-tauri/src/actions.rs#L640-L652) at commit `7bfb2e2c934b798bcf6e3627653aed2439996f89`. Handy uses a Tauri webview; Nemo draws its own native panel without reusing Handy code or assets. Handy's live docs describe position and visibility together, while that source revision separates overlay style and position.

Handy's recording visualization receives `mic-level` events, smooths frequency buckets, and renders reactive bars in [RecordingOverlay.tsx](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src/overlay/RecordingOverlay.tsx#L137-L148). Its [spinner CSS](https://github.com/cjpais/Handy/blob/7bfb2e2c934b798bcf6e3627653aed2439996f89/src/overlay/RecordingOverlay.css#L385-L399) rotates every 0.7 seconds. Nemo draws a history of audio amplitude directly in AppKit. These mechanisms were inspected at the pinned commit; Handy itself was not run as part of this comparison.

The controller is MIT licensed. Cohere Transcribe 2 weights and MLX model code are Apache-2.0. Bundled license notices (`Nemo-MIT.txt`, `Handy-MIT.txt`, and `Cohere-Transcribe-2-Apache-2.0.txt`) are under `Nemo.app/Contents/Resources/licenses`.

## Model and runtime

Uses [Cohere Transcribe 2 (2B)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0, pinned revision `48365bd792a8542f8a833ee468c261106a9dc80d`) running inside Nemo’s Seatbelt-confined (`sandbox/local-only.sb`, `sandbox/engine-local-only.sb`) local MLX engine (`engine/`). The controller, microphone capture, shortcut, and paste integration are Rust (`crates/`). No cloud service or API key is required at runtime. See [Cohere Transcribe 2 engine & benchmarks](cohere-transcribe-2-prototype.md) and [current results](instant-dictation-results.md).

## Microphone selection

Choose **Settings → Dictation → Microphone** to use the system default or a specific input.
Nemo saves the device ID and name in `settings.json` (and imports existing `microphone` preferences from `config.toml`); a `null` microphone entry uses the system default. The menu and Settings show the current input, updated via CoreAudio device-change notifications without polling.

If the saved microphone is unavailable or fails to open, Nemo tries the macOS
default automatically. The saved choice stays selected and takes priority for
new recordings when it becomes usable again. Settings marks the preferred mic
as disconnected and shows the fallback input. The menu shows the mic in use
while recording. If the active mic disconnects, Nemo discards that recording. Start
dictation again to use the fallback. If the default cannot be used, choose another
input in **Settings → Dictation → Microphone** or connect one and retry.

To verify on macOS, select a removable input, disconnect it, and start dictation
with the system default. Reconnect it and confirm that the next recording uses
the saved input. Unplug it during capture and check that a new recording can
start after the interrupted one ends. Follow the `verify-nemo` skill for acoustic
transcription and clipboard verification.

For automated audio and microphone regression checks:

```sh
cargo test --package nemo-audio --offline
cargo test --package nemo-daemon --offline audio_devices
```

The first covers the capture ring buffer and resampling. The second covers device selection. Neither records audio.
