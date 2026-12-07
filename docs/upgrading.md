# Upgrade Nemo

Finish any active dictation first. Keep your existing settings and model files in place. Nemo preserves compatible settings, reuses existing compatible weights, and lets you upgrade without a developer certificate.

## Install the update

From a clean checkout on `main`, run

```sh
cargo xtask upgrade
```

This fetches the latest source, updates the local speech runtime, builds and installs `~/Applications/Nemo.app`, and checks the running app.

If you installed an earlier release with `cargo install` and do not have a checkout yet, clone the repository and run `cargo xtask setup`:

```sh
brew install uv
git clone https://github.com/nu-sync/nemo.git
cd nemo
cargo xtask setup
```

Without a signing certificate, Nemo uses ad hoc signing. A rebuild can change the identity macOS associates with your permissions. If the installer stops for that reason and you trust the update, rerun

```sh
cargo xtask upgrade --allow-permission-reset
```

(Or pass `--allow-permission-reset` to `cargo xtask setup`.) The flag accepts the identity change. You still control which permissions macOS grants.

### Avoid permission resets across upgrades

On first install, Nemo automatically signs `Nemo.app` with an available `Apple Development` certificate if your keychain has one, and subsequent upgrades reuse that exact certificate so microphone and Accessibility grants survive rebuilds.

If your existing install uses ad hoc signing, check available certificates with `security find-identity -v -p codesigning` (or create a free personal `Apple Development` certificate in Xcode) and migrate once:

```sh
NEMO_SIGN_IDENTITY=<40-char-fingerprint> cargo xtask upgrade --allow-permission-reset
```

After that one-time migration, plain `cargo xtask upgrade` reuses the certificate automatically.

## Restore access if needed

Open **Setup & Repair**. If all three checks pass, skip the reset.

1. **Microphone** — Click **Continue** and allow access if prompted.
2. **Accessibility** — Turn on Nemo in **System Settings → Privacy & Security → Accessibility**. Nemo listens for macOS Accessibility updates (`com.apple.accessibility.api`) and registers the Right Option hotkey automatically.
3. **Relaunch for auto-paste (first grant or reset)** — macOS WindowServer caches synthetic key-posting permission (`CGPreflightPostEventAccess`) per process, so auto-paste may stay inactive until Nemo restarts. When **Setup & Repair** shows **Relaunch Nemo** (or choose **Relaunch Nemo (Enable Auto-Paste)** from the menu bar, or run `~/Applications/Nemo.app/Contents/MacOS/nemo relaunch`), click it once; Nemo restarts cleanly and reopens **Setup & Repair**.
4. **Already enabled, but Nemo still reports missing access?** The switch may refer to the previous build. Click **Reset Accessibility…** in Nemo and confirm the dialog. Drag the app icon (or click **Reveal App** / **Copy App Path**) into the Accessibility list and turn it on. Nemo checks again automatically.

The reset clears Accessibility for copies sharing Nemo’s bundle ID. It leaves microphone access and other apps alone. If the old entry remains, select it, click **−**, and add the app back in. If the controls are locked, contact your administrator.

## Check setup and try dictation

Upgrades preserve compatible preferences (such as microphone selection, sound pack, paste mode, and idle unload) and reuse existing Cohere Transcribe 2 weights automatically. **Clean transcript** is now enabled by default (`clean_transcript = true`) and can be switched back to verbatim anytime in **Settings**.

If you upgraded from an earlier Nemotron 30B release, open **Setup & Repair** and choose **Prepare Model** (or run `cargo xtask download-model`) to download the pinned **4.3 GB** Cohere Transcribe 2 (2B) model. Once Cohere Transcribe 2 is verified, you can optionally reclaim ~19.5 GB of disk space by removing the retired Nemotron directory (`~/Library/Application Support/Nemo/models/cf036bb858c3cfd47a2b82a5bf2ca760cfef6824`).

The first recording can take a second while Nemo loads the model into memory. Once setup is complete, try two short dictations in a scratch document. Check that text appears after each Stop.

For signing options and installation details, see [Safe upgrades](development.md#safe-upgrades).
