---
name: read-nemo-telemetry
description: Read Nemo's local dictation telemetry in daemon.log to find failures, slow steps and regressions, compare builds, and decide what to improve. Use for "what does the log say", dictation success rates, failure reasons, tracing one dictation, checking whether an installed change helped, or adding a new event or field.
---

# Read Nemo telemetry

Nemo records what each dictation did in a local log. This skill reads that log,
turns it into evidence, and uses the evidence to choose and check improvements.
Run commands from the repository root.

## Where the data comes from

Both logs hold one JSON object per line, are append-only and have mode 0600.

| Log | Holds | Written by |
| --- | --- | --- |
| `daemon.log` | Every dictation in the app | `Telemetry::emit` in [`telemetry.rs`](../../../crates/nemo-daemon/src/telemetry.rs) |
| `inference.log` | `nemo transcribe` runs, also printed to the terminal | `emit_inference_event` in [`transcribe.rs`](../../../crates/nemo-daemon/src/transcribe.rs) |

They are in `~/Library/Application Support/Nemo`, or in `NEMO_DATA_DIR` when it is set.
Older builds also wrote plain status lines to `daemon.log`.

[Event reference](references/events.md) lists every event and field. The data
is local and never leaves the Mac. It has no audio and no transcript text, but
`error` can name a microphone or a path, so do not paste raw lines into a pull
request, issue, or any outside service.

## Whose instance this is

The installed app is the user's and is usually in use. Reading the log changes
nothing and needs no permission. Do not quit, restart, or reconfigure the app,
and do not record, play audio, or paste to produce events. To produce events
without the user's app, use the isolated CLI journey in the
[journey index](references/journeys.md).

## Check the data is usable

```sh
"$HOME/Applications/Nemo.app/Contents/MacOS/nemo" identity
uv run --no-project scripts/telemetry-report.py --by build
```

The first 12 characters of `identity`'s `sha256` are the `build` on every event
that app writes. Usable means the report has a group for that build with
`dictations` above zero. `unstamped_events_skipped` counts lines written before
events had timestamps; `scripts/latency-report.py` still reads those.

## Read

| Question | Command |
| --- | --- |
| How are dictations going overall? | `uv run --no-project scripts/telemetry-report.py` |
| How do 5–15 s dictations compare across devices? | `... --comparison --by build` |
| Did a new build change anything? | `... --by build` |
| When did something start? | `... --by day`, then narrow with `--since 2026-11-22T01:24 --until ...` (UTC) |
| What happened in one dictation? | `... --dictation last`, `--dictation slowest`, or `--dictation <id>`. IDs repeat after a restart, so check that every line has the same `process_pid` |
| What made the slowest dictations slow? | `... --tail` |
| I want to analyze it myself | `... --rows` prints one JSON row per dictation |

`--tail` accepts `--by`, `--since` and `--until` like the summary. `--previews` reads
only [older builds](#builds-before-december-7-2026).
Keep proof with `--output artifacts/telemetry/NAME.json`. `artifacts/` is ignored
by git, and the script refuses to overwrite a file.

Read a summary in this order:

1. `outcomes` and `delivered_rate`: how many dictations reached the user.
   `empty` means no speech was found.
2. `failed_steps`: the reasons, most common first. `delivery: None` is an empty or
   canceled transcript, not a fault. `failures` groups every current
   failure under `null`, because the `dictation` event has no `error`. For final request failures, check `--rows` for `initial_failure`,
   `retry_count` and `recovery_outcome`. Older builds lack this event.
3. `delivered_timings`: where a delivered dictation spent its time. `finalization_ms`
   and `request_ms` are the report's names for `audio_finalize_ms` and
   `ipc_and_engine_ms`. `stop_to_inference_ms`, `trailing_quiet_ms` and
   `confirmation_ms` are `null` on current builds.
4. `cold_dictations` and `waited_for_load`: how many dictations a model load ran
   in, and how many of those were still waiting for it after Stop. The rest
   loaded while the person was speaking. `warm_start_rate` and
   `ready_at_stop_rate` are the same two counts as shares of all dictations,
   and `model_unloads` counts unloads by reason.
5. `cold` and `warm`: outcomes, cancel rate and delivered timings for each
   group. `load_wait_ms` under `cold` is the wait after Stop.
6. `model_loads`: loads that `succeeded` or `failed`. Current builds do not log a
   load that a cancel stopped.

A dictation is cold when a `model_load` belongs to it. `reused_model` cannot
tell you that: the load starts at the record request, ahead of the audio, so the
field stays true even when the dictation waited.

For the product goal, filter to 5–15 seconds inclusive and identify automatic
paste dispatches. Some builds emit the same delivery fields for clipboard-only
and Setup tests. Label mixed or uncertain samples. Report p50, p95, p99, count
and the fraction above 50 ms. Dispatch cannot establish visible insertion.

## Read the tail

`--tail` lists each delivered dictation above the p95 `stop_to_dispatch_ms`,
slowest first, with its `finalization_ms`, `load_wait_ms`, `request_ms` and
`delivery_ms`. The `label` names one likely cause, taken from the slowest of
those steps:

| Label | The dictation |
| --- | --- |
| `cold start` | Spent longest waiting for a model load |
| `engine whole`, `engine ctc_span`, `engine speaker`, `engine score` | Spent longest in the request. The second word is the engine's `decision` |
| `unexplained` | Fits none of these. Trace it with `--dictation last`, `slowest` or its ID |

An `engine` label does not say why the request was slow. Compare `encode_ms`,
`score_ms`, `pending_ms` and `ipc_overhead_ms` in `--rows`.

## Turn a reading into an improvement

1. Save a baseline report for the running build before changing anything.
2. Name one finding and the number that should move, such as "`failed at
   recording` falls" or "`stop_to_dispatch_ms` p50 falls".
3. Choose the route:
   - A failure reason: trace one case with `--dictation <id>`, then reproduce
     and fix it as a bug.
   - Inference time (`request_ms`, `load_ms`): use
     [continuous-hill-climbing](../continuous-hill-climbing/SKILL.md), which
     measures on frozen audio. Field data only confirms the result afterward.
   - A step the log cannot explain: add the missing event or field first.
4. Make the change and run `cargo xtask check`.
5. Installing replaces the app the user is dictating with, so get a go-ahead,
   then run `cargo xtask install`. It refuses while a dictation is in progress;
   retry once the app is idle.
6. Let ordinary dictation accumulate, then compare `--by build`. Report the
   sample size with the result.

## Limits to state with any result

- `stop_to_dispatch_ms` ends when the paste keystroke is sent, not when text
  appears in the other app.
- Timings cover delivered dictations only.
- A distribution with `p95_sample_warning: true` has fewer than 100 samples; its
  p95 and p99 are close to the maximum.
- Field dictations differ in length and content between builds. A difference in
  `request_ms` across builds is a lead, not a measurement; confirm it on frozen
  audio.
- `unfinished` dictations have no closing event: one is in progress, or the
  daemon stopped mid-dictation.
- `version` is the Cargo version and is the same for every development build.
  Compare by `build`.
- `cold` and `load_wait_ms` are derived by the report, not logged.
  [The event reference](references/events.md#what-the-report-derives) says how.
- A `--tail` label is a lead. Confirm a cause on frozen audio before acting on
  it.

## Builds before December 7, 2026

Earlier engines logged different events, and a long-lived log still holds them.
[Their event reference](references/events.md#builds-before-december-7-2026) lists the
fields. Nothing in this section reads a current build: `--previews` reports zero
dictations and `gap_source` is `unknown`.

Check the runtime profile and the original `transcription` event. A legacy engine label
or zero hint tokens can coexist with successful streaming. Inspect `nemo_fast_mode`,
`nemo_fast_decision`, `pending_ms` and preview work where available. Time between worker
completion and delivery can also explain a miss.

`--tail` has more labels for these builds:

| Label | The dictation |
| --- | --- |
| `worker handoff` | Spent longest between the worker's result and delivery |
| `Fast ...` | Spent longest in the request. The rest is `nemo_fast_decision` |
| `long recording` | Ran 24 seconds or more, past the last preview |
| `no hint` | Was offered no preview tokens: it ended before its first preview, or no preview finished in time |
| `late-ending` | Ended 2 seconds or more after its last preview |

`--previews` prints `request_ms` by the seconds between a recording's last
preview and its end, in 1-second bins: pooled for recordings of 2 to 24
seconds, then inside each length band. `gap_source` counts the rows whose gap
the build recorded and the rows where the report derived it from the build's
preview schedule. `hint_offered` gives the recordings of 2 seconds or
more, how many of them come from a build that logs `preview_tokens`, and the
share of those that were offered tokens. The view covers warm delivered
dictations only, because a model load holds up the previews of a cold one.
Pool builds that share a `gap_source` with `--since` and `--until`, or split
them with `--by build`.

State these limits with any result:

- `seconds_past_preview` is exact only where `gap_source` is `recorded`. Elsewhere the
  report [assumes a schedule](references/events.md#derived-preview-gaps). That is too
  long a gap for a build that previews every second and does not log `preview_seconds`.
- `trailing_quiet_ms` measures level, not speech. Quiet speech under the voice
  level counts as quiet, and steady noise above it counts as sound.
- `preview_tokens` counts hint tokens offered at Stop, not tokens the engine
  kept.
- A recording that ends later after a preview is slower for two reasons: the
  GPU loses residency about 2 seconds after its last work, and the hint covers
  less of the audio. A jump between the `1-2 s` and `2-3 s` bins points to
  residency; a steady rise points to uncovered audio.

## Add an event or a field

1. Emit through `crates/nemo-daemon/src/telemetry.rs`. Give a step that can fail
   `success` and `error` fields.
2. Never include audio, transcript text, clipboard contents or the target app.
   Counts, durations, sizes and enumerated labels are fine.
3. Keep existing field names: `scripts/verify-installed.py` and
   `scripts/latency-report.py` read them.
4. A dictation that ends in a new place must still write its one `dictation` event in
   `crates/nemo-daemon/src/coordinator.rs`.
5. Add the field to [events.md](references/events.md) and
   `docs/delivery-latency.md`, read it in `scripts/telemetry-report.py`, and cover
   both with a test.
6. Check a real line: run the isolated CLI journey, or install and read
   `--dictation last`.
