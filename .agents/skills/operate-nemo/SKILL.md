---
name: operate-nemo
description: Operate Nemo autonomously through its CLI, verify retry-safe recording and clipboard recovery, and correlate delivery with a dictation ID.
---

# Operate Nemo from the CLI

Use the executable in the target app bundle for both control and identity. With multiple running copies, set `NEMO_DATA_DIR` to the selected daemon’s data directory. A CLI from a newer build can reach an older daemon through the same socket.

## Read-only preflight

Run `nemo identity` and `nemo status --json`. Check the executable and PID. An idle daemon reports `activity: idle`. An active recording belongs to its current operator. Leave it alone. For a blocker read `nemo readiness`, which reports `model_ready`, `microphone_ready`, `accessibility_ready`, `paste_ready` and `relaunch_required_for_paste`. `nemo setup` opens the window that fixes them. OS permission grants require the Mac owner. For silent verification use the [file and offline journeys](../verify-nemo/SKILL.md).

## Recording and recovery

| Task | Command | What to verify |
| --- | --- | --- |
| Begin | `nemo start` | Wait for `activity: recording` and save `active_dictation_id`. Repeating Start during this recording returns `recording` with the same ID. Start can be refused with `paused`, `model not ready` or `busy`. |
| Finish | `nemo stop` | A Stop during microphone startup is queued. Repeating Stop during processing or idle returns `already-stopped`. |
| Check delivery | `nemo status --json` | Poll with a deadline until `last_completed.id` matches the saved ID. Outcomes are `delivered`, `empty`, `failed` and `canceled`. Delivery follows the configured clipboard or paste mode. |
| Recover | `nemo copy-last` | `copied` means the clipboard write succeeded. `empty` means the app has no remembered transcript. On `busy`, wait for delivery/cancellation and retry within a deadline. |
| Open the UI | `nemo settings` or `nemo setup` | The window takes focus, so ask first. |

Status holds one completed result. If a different ID supersedes yours, report the original result as unverified. Recall always copies the most recent remembered text. After a failed dictation this may still be an earlier transcript. A new Start from idle begins a new session.

## Run the acoustic acceptance check

With permission for speaker playback, microphone and clipboard testing, run this from the repo root on a Mac with the model prepared. Use a fresh evidence directory. The helper starts a signed app executable with a private data directory and a copy of the current settings with paste disabled. Supply `--app /absolute/path/to/Nemo.app` to exercise a staged build.

```sh
uv run --no-project --python 3.13 python .agents/skills/operate-nemo/scripts/verify.py \
  --output "artifacts/operate-nemo-$(date +%s)"
```

The helper checks empty recall, idle Stop, repeated Start/Stop around a real spoken fixture, the matching completion ID, and exact clipboard recovery after inserting a sentinel. It records the build identity and results in `steps.json`. Its pasteboard helper keeps the original representations in RAM and restores them if the test still owns the contents. An unrelated clipboard change makes recovery inconclusive. Review the final cleanup result.

## Verify Stop-to-paste in a scratch editor

Use this journey when asked to verify visible paste and clipboard recovery. It needs an unlocked graphical session, speaker-to-microphone audio, and the installed app’s Microphone and Accessibility grants. The helper opens and focuses its own temporary native text editor. Leave it in front until it closes.

```sh
uv run --no-project --python 3.13 python .agents/skills/operate-nemo/scripts/verify.py \
  --visible-paste --output "artifacts/operate-paste-$(date +%s)"
```

This mode enables paste in the test daemon’s private settings. The helper checks the foreground PID before Start and Stop. After Nemo sends the paste keystroke, the editor checks its focused text view for the spoken fixture and compares the inserted string with the clipboard. The verifier claims that clipboard generation, overwrites it with a sentinel, calls `nemo copy-last`, and checks exact recovery. It closes the scratch editor and restores the original clipboard when it still owns it.

[View the contact sheet from a live run](../../../docs/images/scratch-editor-contact-sheet.png) to see the pasted text, the replacement clipboard value, and the exact text recovered by `nemo copy-last`.

In `steps.json`, check the matching dictation ID, the `scratch paste` receipt, `exact recall matched`, and `clipboard cleanup`. The receipt reports Nemo’s `stop_to_dispatch_ms` from the delivery event and the same-host wall-clock interval from invoking CLI Stop to insertion in the text view. Each run measures one spoken fixture.

For idle unloading, latency analysis or offline verification, use the corresponding [project journey](../verify-nemo/references/journeys.md), [telemetry guide](../read-nemo-telemetry/SKILL.md), or [offline check](../verify-offline/SKILL.md).
