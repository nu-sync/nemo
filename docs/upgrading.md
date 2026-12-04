# Upgrade Nemo

Finish any active dictation first. Keep your existing settings and model files in place. Nemo reuses compatible weights, and you can upgrade without a developer certificate.

## Install the update

From a clean checkout on `main`, run

```sh
cargo xtask upgrade
```

This fetches the latest source, builds and installs Nemo, and checks the running app. If you use a prebuilt app instead, choose **Setup & Repair → Install from File…** and select the new bundle.

Without a signing certificate, Nemo uses ad hoc signing. A rebuild can change the identity macOS associates with your permissions. If the installer stops for that reason and you trust the update, rerun

```sh
cargo xtask upgrade --allow-permission-reset
```

The flag accepts the identity change. You still control which permissions macOS grants.

## Restore access if needed

Open **Setup & Repair**. If all three checks pass, skip the reset.

1. **Microphone** — Click **Continue** and allow access if prompted.
2. **Accessibility** — Turn on Nemo in **System Settings → Privacy & Security → Accessibility**.
3. **Already enabled, but Nemo still reports missing access?** The switch may refer to the previous build. Click **Reset Accessibility…** in Nemo and confirm. Drag the app icon from Setup & Repair into the Accessibility list and turn it on. Nemo checks again automatically.

The reset clears Accessibility for copies sharing Nemo’s bundle ID. It leaves microphone access and other apps alone. If the old entry remains, select it, click **−**, and drag the running app back in. If the controls are locked, contact your administrator.

## Check the engine and try dictation

Upgrades preserve your selected engine. To switch, choose **Settings → Speech engine → Nemo Fast (Preferred)**, then quit and reopen Nemo. Complete any remaining preparation in **Setup & Repair**.

The first recording can take longer while Nemo loads the model into memory. Once setup is complete, try two short dictations in a scratch document. Check that text appears after each Stop.

For signing options and installation details, see [Safe upgrades](development.md#safe-upgrades).
