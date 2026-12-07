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

(Or pass `--allow-permission-reset` to `cargo xtask setup` or `cargo xtask install`.) When an upgrade changes the app’s signing identity in `~/Applications` or `/Applications`, the installer automatically runs `tccutil reset Accessibility computer.nemo.dictate` right after replacing the bundle so macOS doesn’t keep a stale Accessibility toggle pointing at the previous build. Microphone access and other apps are left untouched, and you still control which permissions macOS grants.

### Avoid permission resets across upgrades

On first install, Nemo automatically signs `Nemo.app` with an available `Apple Development` certificate if your keychain has one, or else a local `"Nemo Local Signing"` certificate, and subsequent upgrades reuse that exact certificate so Microphone and Accessibility grants survive rebuilds.

No Apple Developer account is required — create and trust a 10-year local `"Nemo Local Signing"` certificate in your login keychain once (macOS will ask for your password or Touch ID to trust it for code signing):

```sh
cargo xtask setup-signing
```

If your existing install uses ad hoc signing, run a one-time migration upgrade after creating the certificate (or pass `NEMO_SIGN_IDENTITY=<40-char-fingerprint>` if you have multiple certificates in `security find-identity -v -p codesigning`):

```sh
cargo xtask upgrade --allow-permission-reset
```

After that one-time migration, plain `cargo xtask upgrade` and `cargo xtask install` reuse the certificate automatically and sign 100% offline (`--timestamp=none`).

## Restore access if needed

Open **Setup & Repair**. If all three checks pass, skip the reset.

1. **Microphone** — Click **Continue** and allow access if prompted.
2. **Accessibility** — Turn on Nemo in **System Settings → Privacy & Security → Accessibility**. Nemo listens for macOS Accessibility updates (`com.apple.accessibility.api`) and registers the Right Option hotkey immediately.
3. **Auto-paste activation (automatic relaunch)** — macOS WindowServer caches synthetic key-posting permission (`CGPreflightPostEventAccess`) per process. When you grant Accessibility while **Setup & Repair** is open and Nemo is idle, Nemo automatically restarts itself once and reopens **Setup & Repair** with auto-paste ready. If you granted access while the window was closed or Nemo was busy, click **Finish & Relaunch Nemo** (or choose **Relaunch Nemo (Enable Auto-Paste)** from the menu bar, or run `~/Applications/Nemo.app/Contents/MacOS/nemo relaunch`).
4. **Already enabled, or running an ad hoc build?** If the Accessibility switch still points to an older build, click **Reset & Open Accessibility…** (or **Reset Accessibility…**) in **Setup & Repair** and confirm. Nemo atomically clears stale entries for `computer.nemo.dictate`, registers the current build so a fresh Nemo row appears automatically, and opens **Privacy & Security → Accessibility** — just flip the toggle ON.

The reset clears Accessibility only for copies sharing Nemo’s bundle ID, leaving Microphone access and other apps alone. If the old entry remains, select it, click **−**, and add the app back in (using **Reveal App** or **Copy App Path**). If the controls are locked, contact your administrator.

## Check setup and try dictation

Upgrades preserve compatible preferences (such as microphone selection, sound pack, paste mode, and idle unload) and reuse existing Cohere Transcribe 2 weights automatically. **Clean transcript** is now enabled by default (`clean_transcript = true`) and can be switched back to verbatim anytime in **Settings**.

If you upgraded from an earlier Nemotron 30B release, open **Setup & Repair** and choose **Prepare Model** (or run `cargo xtask download-model`) to download the pinned **4.3 GB** Cohere Transcribe 2 (2B) model. Once Cohere Transcribe 2 is verified, you can optionally reclaim ~19.5 GB of disk space by removing the retired Nemotron directory (`~/Library/Application Support/Nemo/models/cf036bb858c3cfd47a2b82a5bf2ca760cfef6824`).

The first recording can take a second while Nemo loads the model into memory. Once setup is complete, try two short dictations in a scratch document. Check that text appears after each Stop.

For signing options and installation details, see [Safe upgrades](development.md#safe-upgrades).
