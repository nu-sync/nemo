# Nemo event reference

One JSON object per line. Source: `src/telemetry.rs` and its call sites.

## On every event

| Field | Meaning |
| --- | --- |
| `event` | The event name |
| `ts` | When it was written, UTC, RFC 3339 with milliseconds |
| `version` | Cargo version of the build |
| `build` | First 12 characters of the daemon executable's SHA-256. Absent from CLI runs |
| `dictation` | The dictation's start time in Unix milliseconds. Present while a dictation is under way; shared by all its events |
| `success`, `error` | On steps that can fail. `error` is the text the menu shows |

## Events

| Event | Written when | Fields |
| --- | --- | --- |
| `daemon_started` | The app starts | `backend`, `idle_unload_seconds`, `preload_model`, `paste`, `max_recording_seconds` |
| `model_load` | An engine load finishes or fails | `engine`, `identity`, `load_ms` |
| `capture_start` | The microphone opened or failed to | `microphone_start_ms`, `recording_started` |
| `audio_finalized` | Stop closed the stream and built the WAV | `finalization_ms` |
| `inference_started` | The worker took the transcription job | `stop_to_inference_ms` |
| `transcription` | The engine answered or failed | `engine`, `audio_seconds`, `request_ms`, `model_load_ms`, `total_ms`, `reused_model`, `real_time_factor`, `preview_tokens` |
| `delivery` | The clipboard write and paste dispatch finished | `delivery_ms`, `stop_to_dispatch_ms` |
| `dictation` | A dictation ended, once per dictation | `outcome`, `phase`, `duration_ms`, `error` |
| `backend_demoted` | The selected engine failed and the included one took over | `engine`, `fallback`, `reason`, `log` |

`dictation.outcome` is `delivered`, `canceled` or `failed`. `dictation.phase` is how
far it got: `microphone`, `recording`, `audio`, `transcription` or `delivery`.

A `model_load` has a `dictation` only when it finished while one was under way.
The launch preload has none. Neither does a load that was canceled by discarding
the recording: the dictation closes before the load notices. That load began
with the dictation, so its `ts` minus `load_ms` is the dictation's ID to within
a millisecond. A canceled load has `success: false` and the `error` `Canceled`;
any other `error` is a load that failed.

`reused_model` is true when the request did not start a model load. It does not
mean nobody waited. The load starts at the record request, so a dictation that
waited for it after Stop still has `reused_model: true` and `model_load_ms: 0`.
To find cold dictations, join `model_load` to the dictation, as the report does.

`preview_tokens` is the number of hint tokens the last finished recording
preview offered with the final request; 0 means no hint. The engine keeps only
the tokens it verifies, and drops a hint that does not fit beside a long
recording, so the count is tokens offered, not tokens used. Builds older than
commit `0dcb1a2` (November 23, 2026) do not write the field.

## A delivered dictation, in order

```text
capture_start -> audio_finalized -> inference_started -> transcription -> delivery -> dictation
```

`stop_to_inference_ms`, `stop_to_dispatch_ms` and `finalization_ms` all start at
Stop. `microphone_start_ms` starts at the record request. `duration_ms` runs from
the record request to the end, so it includes the time spent speaking.

## What the report derives

`scripts/telemetry-report.py` adds these to each row of `--rows`. None of them
is in the log.

| Field | How it is derived |
| --- | --- |
| `cold` | A `model_load` belongs to the dictation: it carries the dictation's ID, or it has none and began inside the dictation |
| `load_ms`, `load_outcome` | From that load. `load_outcome` is `succeeded`, `canceled` or `failed` |
| `waited_for_load` | The load was logged after `audio_finalized`, so the dictation waited for it after Stop |
| `load_wait_ms` | `stop_to_inference_ms` minus `finalization_ms`: the wait for the inference worker once the audio was ready. On a cold dictation it is the rest of the load; on a warm one it is about a millisecond |
| `seconds_past_preview` | `audio_seconds` minus the last preview point the recording reached; `null` under 2 s |

`seconds_past_preview` assumes previews at 2, 4, 8, 12, 18 and 24 seconds
(`PREVIEW_SECONDS` in `src/audio.rs`). The log does not record the schedule.
Builds older than commit `0dcb1a2` previewed at 3, 6, 12 and 24 seconds, and
builds from there to `a5a3f12` (November 24, 2026) had no 18-second preview, so
the field is wrong for those builds wherever the schedules differ. A delivered
row with no `preview_tokens` comes from a build on the oldest schedule.

## What is not recorded

Audio levels, transcript length, how many preview tokens the engine kept, the
preview schedule, model unloads and engine memory have no event yet.
