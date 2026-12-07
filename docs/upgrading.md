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

## Restore access if needed

Open **Setup & Repair**. If all three checks pass, skip the reset.

1. **Microphone** — Click **Continue** and allow access if prompted.
2. **Accessibility** — Turn on Nemo in **System Settings → Privacy & Security → Accessibility**.
3. **Already enabled, but Nemo still reports missing access?** The switch may refer to the previous build. Click **Reset Accessibility…** in Nemo and confirm. Drag the app icon (or click **Reveal App** / **Copy App Path**) into the Accessibility list and turn it on. Nemo checks again automatically.

The reset clears Accessibility for copies sharing Nemo’s bundle ID. It leaves microphone access and other apps alone. If the old entry remains, select it, click **−**, and add the app back in. If the controls are locked, contact your administrator.

## Check setup and try dictation

Upgrades preserve compatible preferences (such as microphone selection, sound pack, paste mode, and idle unload) and reuse existing Cohere Transcribe 2 weights automatically. **Clean transcript** is now enabled by default (`clean_transcript = true`) and can be switched back to verbatim anytime in **Settings**.

If you upgraded from an earlier Nemotron 30B release, open **Setup & Repair** and choose **Prepare Model** (or run `cargo xtask download-model`) to download the pinned **4.3 GB** Cohere Transcribe 2 (2B) model. Once Cohere Transcribe 2 is verified, you can optionally reclaim ~19.5 GB of disk space by removing the retired Nemotron directory (`~/Library/Application Support/Nemo/models/cf036bb858c3cfd47a2b82a5bf2ca760cfef6824`).

The first recording can take a second while Nemo loads the model into memory. Once setup is complete, try two short dictations in a scratch document. Check that text appears after each Stop.

For signing options and installation details, see [Safe upgrades](development.md#safe-upgrades).
