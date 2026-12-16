# Telemetry journey index

Run from the repository root. Every journey except the last only reads the log.

| Journey | Entry point | Success looks like |
| --- | --- | --- |
| Health summary | `telemetry-report.py` | A group with `dictations` above zero, `outcomes` that sum to `dictations - unfinished`, and a saved report |
| Trace one dictation | `telemetry-report.py --dictation last` | Every line shares one `session_id` and one `process_pid`; the last is a `dictation` event unless one is in progress |
| Compare builds | `telemetry-report.py --by build` | One group per build; the running build's key matches `nemo identity` |
| Find when it started | `telemetry-report.py --by day`, then `--since`/`--until` | The window narrows to the first day or minute the outcome or timing changed |
| Explain the slow tail | `telemetry-report.py --tail` | Every dictation above the p95 `stop_to_dispatch_ms` has its step times and one `label` |
| Request time after a preview, builds before December 7, 2026 | `telemetry-report.py --previews` | Warm `request_ms` in 1-second bins past the last preview, and a `gap_source` that says how many rows recorded the gap |
| Isolated CLI events | Dev binary, temporary `NEMO_DATA_DIR` | Stamped `model_load` and `transcription` events from a build that is not installed |

## Health summary

```sh
"$HOME/Applications/Nemo.app/Contents/MacOS/nemo" identity
uv run --no-project scripts/telemetry-report.py --by build \
  --output artifacts/telemetry/health-NEW.json
```

Replace `NEW` with an unused name. Nothing to clean up; the report stays in
`artifacts/telemetry/`.

## Trace one dictation

```sh
uv run --no-project scripts/telemetry-report.py --dictation slowest
```

Subtract `monotonic_ms` values to see gaps the timing fields do not cover.

## Compare builds

```sh
uv run --no-project scripts/telemetry-report.py --by build
```

Compare groups only when each has enough dictations for the number in question.
A build that never ran as the daemon shows as `no build`.

## Explain the slow tail

```sh
uv run --no-project scripts/telemetry-report.py --tail
```

`labels` counts the likely causes and `dictations` lists the slow ones, slowest
first. For each, compare `finalization_ms`, `load_wait_ms`, `request_ms` and
`delivery_ms` with `stop_to_dispatch_ms` to see which step the time went to,
then trace an `unexplained` one with `--dictation <id>`. A group with fewer
than 20 delivered dictations has an empty tail, because its p95 is its maximum.

## Request time after a preview

For builds before December 7, 2026. Current builds do not log what this view needs.

```sh
uv run --no-project scripts/telemetry-report.py --previews --since 2026-11-25
```

`gap_source` counts the rows whose `seconds_past_preview` is `recorded` and the
rows where it is derived from an older build's preview schedule. The two are
not the same measure, and builds on different schedules preview at different
rates, so do not pool them: replace the date with the day the builds to read
were installed, or add `--by build`. The `daemon_started` events in the log
give each build's start, and the
[event reference](events.md#derived-preview-gaps) says which builds a
derived gap is wrong for. Read `request_ms_2_to_24_s` across its bins first,
then check that the same pattern holds inside each band of
`request_ms_by_length`. A bin with a handful of dictations is a lead only.

## Isolated CLI events

This owns everything it starts: a temporary data directory and a short-lived
engine process that exits with the command. It does not touch the installed
app, the microphone, the speakers or the clipboard. It loads the model on the
GPU, so do not run it during a benchmark.

```sh
cargo build --locked
work="$(mktemp -d)"
cp "$HOME/Library/Application Support/Nemo/settings.json" "$work/"
ln -s "$HOME/Library/Application Support/Nemo/models" "$work/models"
say -v Samantha -o "$work/phrase.wav" --data-format=LEI16@16000 "The quick brown fox."
NEMO_DATA_DIR="$work" ./target/debug/nemo-daemon transcribe --json "$work/phrase.wav" 2> "$work/events.log"
uv run --no-project scripts/telemetry-report.py --log "$work/events.log"
rm -rf "$work"
```

Success: the transcript prints, and the report's `model_loads` shows
`succeeded` 1. CLI events have no `session_id` or `build`, so `dictations`
is zero; outcome events need the installed app. Copy `events.log` into
`artifacts/telemetry/` before removing the directory if the proof must outlive
the run. The model directory is a symlink, so removing `$work` removes only the
link.

## Not covered

- Producing `canceled` or `failed` outcomes on purpose. They need a real
  recording in the installed app; read them when they occur in ordinary use.
- Visible insertion in the target app. Telemetry stops at paste dispatch; use
  [verify-nemo](../../verify-nemo/SKILL.md) for that.
