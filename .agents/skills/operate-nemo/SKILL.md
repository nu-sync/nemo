---
name: operate-nemo
description: Operate Nemo autonomously through its CLI, verify retry-safe recording and clipboard recovery, correlate delivery with a dictation ID, and inspect the native menu without a person clicking the status dot.
---

# Operate Nemo from the CLI

Use the executable in the target app bundle for both control and identity. With multiple running copies, set `NEMO_DATA_DIR` to the selected daemon’s data directory. A CLI from a newer build can reach an older daemon through the same socket.

## Read-only preflight

Run `nemo identity` and `nemo status --json`. Check the executable and PID. An idle daemon reports `activity: idle`. An active recording belongs to its current operator. Leave it alone. For a readiness blocker use `nemo assist --dry-run`. OS permission grants require the Mac owner. For silent verification use the [file and offline journeys](../verify-nemo/SKILL.md).

## Recording and recovery

| Task | Command | What to verify |
| --- | --- | --- |
| Begin | `nemo start` | Wait for `activity: recording` and save `active_dictation_id`. Repeating Start during this recording returns `recording` with the same ID. |
| Finish | `nemo stop` | A Stop during microphone startup is queued. Repeating Stop during processing or idle returns `already-stopped`. |
| Check delivery | `nemo status --json` | Poll with a deadline until `last_completed.id` matches the saved ID. Outcomes are `delivered`, `failed` and `canceled`. Delivery follows the configured clipboard or paste mode. |
| Recover | `nemo copy-last` | `copied` means the clipboard write succeeded. `empty` means the app has no remembered transcript. On `busy`, wait for delivery/cancellation and retry within a deadline. |
| Inspect the UI | `nemo menu` | In a graphical macOS session inspect the running PID’s native menu and choose Settings… through accessibility. Confirm the Settings window appears. |

Status holds one completed result. If a different ID supersedes yours, report the original result as unverified. Recall always copies the most recent remembered text. After a failed dictation this may still be an earlier transcript. A new Start from idle begins a new session.

## Run the acoustic acceptance check

With permission for speaker playback, microphone and clipboard testing, run this from the repo root on a Mac with the model prepared. Use a fresh evidence directory. The helper starts a signed app executable with a private data directory and a copy of the current config with paste disabled. Supply `--app /absolute/path/to/Nemo.app` to exercise a staged build.

```sh
uv run --no-project --python 3.13 python .agents/skills/operate-nemo/scripts/verify.py \
  --output "artifacts/operate-nemo-$(date +%s)"
```

The helper checks empty recall, idle Stop, repeated Start/Stop around a real spoken fixture, the matching completion ID, and exact clipboard recovery after inserting a sentinel. It records the build identity and results in `steps.json`. Its pasteboard helper keeps the original representations in RAM and restores them if the test still owns the contents. An unrelated clipboard change makes recovery inconclusive. Review the final cleanup result.

For visible paste into a scratch editor, idle unloading, latency or offline verification, use the corresponding [project journey](../verify-nemo/references/journeys.md), [telemetry guide](../read-nemo-telemetry/SKILL.md), or [offline check](../verify-offline/SKILL.md).
