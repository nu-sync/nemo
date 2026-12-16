---
name: verify-nemo
description: Check that Nemo still dictates after a runtime change or install. Starts with silent file transcription and telemetry, then covers speaker-to-microphone recording, clipboard delivery, visible paste, idle unloading and stale permissions when authorized.
---
# Verify Nemo on a Mac

Pick the smallest check that answers the question. The user is probably working
on this Mac, so start silently. Playing sound, opening the microphone, using the
clipboard or taking focus needs their permission first.

| Question | Check | Disturbs the user |
| --- | --- | --- |
| Does this build transcribe? | [Silent file transcription](references/journeys.md#silent-file-transcription) | No, but it uses the GPU |
| How long do real dictations wait? | `uv run --no-project scripts/telemetry-report.py --comparison --by build` | No |
| Is the installed app ready? | `nemo readiness` and `nemo permissions` | No |
| Does speech reach the clipboard? | [Acoustic round trip](references/journeys.md#acoustic-round-trip) | Sound, microphone, clipboard |
| Does text appear in an editor? | The same helper with `--visible-paste` | Also takes focus |
| Does the model unload when idle? | [Idle unloading](references/journeys.md#idle-unloading) | No |
| Why is paste blocked after an update? | [Stale permission](references/journeys.md#stale-accessibility-permission) | Changes a grant |

`nemo` means `~/Applications/Nemo.app/Contents/MacOS/nemo`.

## Rules

- Use the installed executable with its existing grants. Do not rebuild, re-sign,
  reinstall or reset permissions to make a check pass.
- `nemo permissions` asks the running app. `nemo permissions --self` describes the
  command-line process, whose answer can differ.
- Run one acoustic check at a time. An active recording belongs to the user.
- Keep results in ignored `artifacts/`. Keep failed and inconclusive runs. Do not
  save clipboard contents or recordings.

## What each result proves

A file transcript says nothing about the microphone. A clipboard match says
nothing about visible paste. `stop_to_dispatch_ms` ends when Nemo sends the
keystroke, not when text appears. Report the build from `nemo identity`, what you
ran, and what you did not run.
