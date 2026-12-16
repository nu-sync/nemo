# Verification journeys

Run from the repository root.

```sh
nemo="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
```

## Silent file transcription

Use a public recording and a private data folder that borrows the installed model.

```sh
data=$(mktemp -d)
ln -s "$HOME/Library/Application Support/Nemo/models" "$data/models"
afconvert -f WAVE -d LEI16@16000 -c 1 benchmarks/speech/audio/005s-lunch.flac "$data/lunch.wav"
NEMO_DATA_DIR="$data" "$nemo" transcribe --json "$data/lunch.wav"
```

Compare the words with `benchmarks/speech/text/005s-lunch.txt`. Nemo starts a separate
engine, so this says nothing about a warm app. `cargo xtask verify` does the same for a
fresh build.

## Acoustic round trip

This plays a spoken phrase through the speakers and records it with the
microphone. Built-in MacBook speakers and microphone work. Headphones and virtual
inputs do not test the same path.

```sh
uv run --no-project --python 3.13 python .agents/skills/operate-nemo/scripts/verify.py \
  --output "artifacts/operate-nemo-$(date +%s)"
```

The helper starts its own daemon with a private data folder and paste off, then
stops it. Add `--visible-paste` to check insertion in a temporary editor. The
[operate-nemo skill](../../operate-nemo/SKILL.md) explains the evidence in `steps.json`.

To check the physical shortcut, ask the user to dictate once and read that session
with `uv run --no-project scripts/telemetry-report.py --dictation last`.

## Idle unloading

Nemo unloads the model after `idle_unload_secs` without work, 300 by default. Look for
`model_unload` with reason `idle` in `daemon.log`:

```sh
grep '"model_unload"' "$HOME/Library/Application Support/Nemo/daemon.log" | tail -3
```

Every dictation restarts the timer. Reading status does not. If the app is in
constant use, the automated test covers the same worker with a scripted engine:

```sh
cargo test --locked -p nemo-daemon --test mock_uds_e2e idle_auto_unload
```

## Stale Accessibility permission

After an ad hoc update, System Settings can show Nemo switched on while the app
reports `accessibility: false`. Toggling it or restarting does not repair that.

1. Confirm with `nemo permissions`.
2. With the user's agreement, open **Setup & Repair** with `nemo setup` and choose
   **Reset & Open Accessibility…**. It clears only Nemo's old entry, registers
   the running build and opens System Settings.
3. The user turns Nemo on and approves any password or Touch ID prompt.
4. Check `nemo readiness`. If `relaunch_required_for_paste` is true, use
   **Finish & Relaunch Nemo**.

If the old row remains, remove it with **−** and add the app again. In the file
picker, Command-Shift-G accepts the path from **Copy App Path**.

## Settings these checks do not cover

The spoken check compares words, so it cannot test **Remove trailing period**.
Compare the exact delivered text with that setting on and off. Opening at login
needs its own macOS login-item check.
