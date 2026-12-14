# Nemo event reference

One JSON object per line. Source: `src/telemetry.rs` and its call sites.

## On every event

| Field | Meaning |
| --- | --- |
| `event` | The event name |
| `ts` | When it was written, UTC, RFC 3339 with milliseconds |
| `version` | Cargo version of the build |
| `build` | First 12 characters of the daemon executable's SHA-256. Absent from CLI runs |
| `speech_profile` | Active configured profile after configuration loads. One of `mlx-audio`, `rust-metal` or `nemo-speech` |
| `dictation` | The dictation's start time in Unix milliseconds. Present while a dictation is under way; shared by all its events |
| `success`, `error` | On steps that can fail. `error` is the text the menu shows |

## Events

| Event | Written when | Fields |
| --- | --- | --- |
| `daemon_started` | The app starts | `backend`, `idle_unload_seconds`, `stay_loaded_while_present`, `preload_model`, `paste`, `max_recording_seconds` |
| `model_load` | An engine load finishes or fails | `engine`, `runtime_profile`, `identity`, `load_ms` |
| `model_unload` | The idle timer unloaded the engine | `reason` |
| `capture_start` | The microphone opened or failed to | `microphone_start_ms`, `recording_started` |
| `audio_finalized` | Stop built the WAV | `finalization_ms`, `preview_seconds`, `trailing_quiet_ms` |
| `inference_started` | The worker took the transcription job | `stop_to_inference_ms` |
| `transcription` | The engine answered or failed | `engine`, `runtime_profile`, `audio_seconds`, `request_ms`, `model_load_ms`, `total_ms`, `reused_model`, `real_time_factor`, `preview_tokens` |
| `delivery` | The clipboard write and any paste dispatch finished | `delivery_target`, `delivery_ms`, `stop_to_dispatch_ms`, [Stop timing boundaries](../../../../docs/delivery-latency.md#timing-events) |
| `dictation` | A dictation ended, once per dictation | `outcome`, `phase`, `duration_ms`, `error` |
| `overlay_presence` | WindowServer was not showing the recording panel, or shows it again | `repair` (`reorder`, `replace` or `restored`), `misses` (consecutive 50 to 100 ms checks off screen), `appkit_visible`, `appkit_on_active_space` (what AppKit claimed). Repeated reorders in one outage are not logged |
| `backend_demoted` | The selected runtime failed and a fallback took over | `engine`, `fallback`, `failed_profile`, `fallback_profile`, `reason`, `log` |

`speech_profile` remains the configured choice throughout the process, including
after a runtime demotion. `runtime_profile` identifies the runtime that handled
a step. The Rust/Metal runtime can still use MLX for part of a request.
`telemetry-report.py --by profile` groups by `speech_profile`; older events
without the tag appear under `unknown`. The `--rows` view carries the
transcription `runtime_profile` and, when present, `model_load_profile`,
`failed_profile` and `fallback_profile`.

`dictation.outcome` is `delivered`, `canceled` or `failed`. `dictation.phase` is how
far it got: `microphone`, `recording`, `audio`, `transcription` or `delivery`.

`model_unload.reason` is `away` when the person had not touched the keyboard,
mouse or trackpad for the idle timeout, and `idle` when the timeout counted
from the last dictation alone (`stay_loaded_while_present` off). After an
`away` unload, the next `model_load` without a `dictation` is usually the load
that greets their return. An unload by a cancel, a failure or a settings change
writes no event.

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

`preview_seconds` is the seconds of audio covered by the recording preview
whose tokens became the hint: 7 when the hint came from the 7-second preview.
It is `null` when there was no hint. A build that records the field always
writes the key, so a missing key means an older build, not a missing hint.
`audio_seconds` minus `preview_seconds` is the audio the hint does not cover.
That can be more than the spacing between previews, because a preview that had
not finished at Stop is not the hint.

`trailing_quiet_ms` is how long the recording was quiet before Stop: the time
from the end of the last sound to the end of the recording. Sound is a 10 ms
window with an RMS of 0.01 or more, the level the daemon treats as voice, and
the windows are counted back from the end. A recording with no sound at that
level reports its whole length. The field is a duration; it holds no audio and
no text.

Both fields are `null` when finalization failed. Older builds write neither.

`finalization_ms` runs from Stop to the finished WAV. Builds up to commit
`c90654d` (November 29, 2026) closed the microphone first, which added a fixed
18 ms to every dictation. Later builds close it after the recording is sent, so
the field is under a millisecond. A step in `finalization_ms` between two builds is that change, not
a change in the machine.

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
| `seconds_past_preview` | `audio_seconds` minus `preview_seconds` where the build logged it, and `null` where it logged `null`. On older rows, `audio_seconds` minus the last preview point the recording reached on its build's schedule, and `null` when it reached none |
| `gap_source` | Where `seconds_past_preview` came from: `recorded`, `derived from 2/4/8/12/18/24 s` or `derived from 3/6/12/24 s` |

A `recorded` gap runs from the preview that became the hint. A derived gap runs
from the last preview point the recording reached, whether or not that preview
finished in time, because older builds did not say which preview hinted a
recording. The report picks the schedule (`PREVIEW_SECONDS` in `src/audio.rs`
at the time) from what the row logged:

| The row has | Its build | Schedule used |
| --- | --- | --- |
| No `preview_tokens` | Older than commit `0dcb1a2` | 3, 6, 12 and 24 seconds |
| `preview_tokens`, no `preview_seconds` | From `0dcb1a2` on | 2, 4, 8, 12, 18 and 24 seconds |
| `preview_seconds` | Records the preview | None: the gap is recorded |

The middle row is wrong for two kinds of build. Builds from `0dcb1a2` to
`a5a3f12` (November 24, 2026) had no 18-second preview, so their derived gap is
too short for recordings of 18 to 24 seconds. Builds from commit `635bab7`
(November 29, 2026) preview every second up to 16 seconds, so one that does not
log `preview_seconds` gets a derived gap that is too long.

## What is not recorded

Audio levels, transcript length, how many preview tokens the engine kept, the
preview schedule, unloads other than the idle timer's and engine memory have no
event yet.
