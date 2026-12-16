# Nemo event reference

One JSON object per line. The daemon writes `daemon.log` through
`crates/nemo-daemon/src/telemetry.rs`. `nemo transcribe` writes `inference.log` through
`emit_inference_event` in `crates/nemo-daemon/src/transcribe.rs`.

A long-lived log also holds events from engines that Nemo no longer uses. See
[builds before December 7, 2026](#builds-before-december-7-2026). Some events below were
added after that date, so an absent event or field can mean an older build.

## On every event

| Field | Meaning |
| --- | --- |
| `event` | The event name |
| `ts` | When it was recorded, UTC, RFC 3339 with milliseconds |
| `monotonic_ms` | Milliseconds since this process started its log. Compare only within one process. Absent from CLI events |
| `process_pid` | The process that wrote it |
| `version` | Cargo version of the build |
| `build` | First 12 characters of the daemon executable's SHA-256. Absent from CLI events |
| `session_id` | The dictation it belongs to. Absent outside a dictation |

`session_id` counts up from 1 in each process, so the same number returns after every
restart. Join events on `build`, `process_pid` and `session_id` together.
`--dictation <id>` matches the number in every process. When it prints more than one
`process_pid`, keep the one you want.

`success` and `error` appear on steps that can fail. `error` says why, and can name a
microphone or a path.

## Events in a dictation

| Event | Written when | Fields |
| --- | --- | --- |
| `dictation_requested` | A Start was accepted | `origin`, `session_kind`, `start_enqueue_ms` |
| `capture_start` | The microphone opened or failed to | `microphone_start_ms`, `stream_open_ms`, `capture_backend`, `input_discovery_ms`, `input_config_ms`, `stream_build_ms`, `stream_play_ms`, `input_cache_hit`, `input_refreshed`, `sample_rate`, `voice_cleanup`, `session_kind`, `success`, `error` |
| `capture_first_input` | The audio worker first saw input | `open_to_first_input_ms`, `start_to_first_input_ms`, `session_kind` |
| `capture_ready` | The app showed that it is listening | `start_to_listening_ms`, `start_to_cue_request_ms` (`null` with sounds off) |
| `ready_cue` | The Start sound was played. Absent with sounds off | `start_to_cue_play_ms`, `cue_play_call_ms` |
| `stop_requested` | Stop was accepted | `stop_enqueue_ms`, `stop_monotonic_ms`, `queued_during_open`, `audio_clip` (a file was requested) |
| `audio_silence` | The recording was empty or below the silence floor, so nothing was transcribed | `audio_seconds`, `audio_finalize_ms`, `peak_abs`, `dropped_frames` |
| `delivery` | The transcript was pasted, copied or found empty | [See below](#delivery) |
| `audio_clip` | An audio file was pasted or copied | `outcome`, `delivery_target`, `audio_seconds`, `stop_to_dispatch_ms`, `audio_finalize_ms`, `delivery_ms`, `clipboard_ms`, `paste_ms`, `dropped_frames`, `session_kind` |
| `stream_closed` | The microphone stream closed. This can follow the paste | `stop_to_close_ms` |
| `dictation` | The dictation ended, once per accepted Start | `dictation`, `outcome`, `result`, `phase`, `origin`, `session_kind`, `speech_profile`, `duration_ms`, `stop_to_idle_ms` |
| `setup_insertion` | The Setup test field was checked for the pasted text | `confirmed`, `dispatch_to_observed_ms`, `observation_ms` |

`origin` is `shortcut`, `menu`, `control` or `setup`. `session_kind` is `live`, `setup` or
`dry_run`. The report leaves the last two out.

| `dictation.outcome` | `dictation.result` | Meaning |
| --- | --- | --- |
| `delivered` | `paste_dispatched` | Nemo sent the paste keystroke |
| `delivered` | `copied` | The text or file stayed on the clipboard |
| `empty` | `empty` | No speech was found |
| `canceled` | `canceled` | The person discarded it, or Nemo quit |
| `failed` | `failed` | A step failed |

`dictation.phase` is where it ended: `recording`, `transcription` or `delivery`. A
microphone that failed to open ends at `recording`. `dictation` on this event and on
`delivery` repeats `session_id`.

This event has no `error`. Only `capture_start`, `model_load` and `audio_stream_load_error`
give a reason. An engine that could not start leaves one in `model_load`. An engine that
failed after it started, or a failed `delivery`, leaves none in the log.

### Delivery

| Fields | Meaning |
| --- | --- |
| `outcome` | `pasted`, `copied_only`, `copied_accessibility_missing`, `copied_target_changed`, `empty`, `canceled_before_copy` or `canceled_before_paste` |
| `delivery_target` | `frontmost_app`, `clipboard` or `none` |
| `success` | Text was pasted or copied. It is `false` for an empty or canceled transcript |
| `stop_to_dispatch_ms`, `stop_to_formatted_text_ms` | From Stop to the end of delivery, and to the final text |
| `audio_finalize_ms`, `audio_to_engine_queue_ms`, `ipc_and_engine_ms`, `delivery_ms` | The steps after Stop, in order |
| `clipboard_ms`, `paste_ms` | Parts of `delivery_ms` |
| `total_engine_ms`, `ipc_overhead_ms` | `ipc_and_engine_ms` split into the engine's own time and the rest |
| `encode_ms`, `ctc_ms`, `score_ms`, `pending_ms` | Engine stages |
| `decision` | How the engine settled the text: `whole`, `ctc_span`, `speaker` or `score` |
| `streamed`, `need_full_fallback` | Whether drafts made while recording were used, and whether the whole recording had to be sent again |
| `preview_work_ms`, `pulse_updates`, `commit_updates` | Draft work while recording |
| `reused_model` | No model load was needed for this recording's audio. A load started at Start still reads `true` |
| `audio_seconds`, `total_samples_16k`, `tail_samples_16k`, `coalesced_audio_chunks`, `dropped_frames` | How much audio there was and how it reached the engine |
| `output_tokens`, `phys_footprint_mb` | Transcript length in tokens and engine memory |
| `gap_since_last_draft_ms`, `gap_since_last_chunk_ms`, `time_since_last_dictation_ms` | Idle time before the final request, when known |
| `stop_monotonic_ms` | When Stop happened, on the `monotonic_ms` clock |
| `speech_profile`, `clean_transcript`, `session_kind` | Settings behind the request |

The [Stop timing table](../../../../docs/delivery-latency.md#timing-events) explains what
these boundaries can and cannot show.

## Other events

| Event | Written when | Fields |
| --- | --- | --- |
| `daemon_started` | The app starts | `app`, `bundle_id`, `sandbox`, `dry_run_delivery`, `paste_enabled`, `drafts_enabled`, `idle_unload_secs`, `preload`, `speech_profile`, `clean_transcript`, `model_ready` |
| `daemon_stopped` | The app quits normally | `relaunch` |
| `model_load` | An engine load finishes or fails | `load_ms`, `python_cache_hit`, `python_resolve_ms`, `spawn_to_ready_ms`, `uds_connect_ms`, `sandbox`, `success`, `error`. If the engine stopped before it was ready, the error includes the last line it wrote to stderr |
| `engine_check` | Nemo checked whether the engine can start: at launch, from Setup & Repair, and after a failed start | `ready`, `problem` (`app_incomplete`, `uv_missing`, `packages_missing`, `packages_broken`, or `start_failed` when the import hung), `error`, `check_ms` |
| `model_unload` | The engine was unloaded | `reason`: `idle` (the idle timer), `model_change` or `manual` (the unload command) |
| `audio_stream_load_error` | A load failed while audio was arriving. Stop tries again | `error` |
| `overlay_presence` | WindowServer was not showing the recording panel, or shows it again | `repair` (`reorder`, `replace` or `restored`), `misses` (consecutive 50 to 100 ms checks off screen), `appkit_visible`, `appkit_on_active_space` (what AppKit claimed). Repeated reorders in one outage are not logged |
| `audio_devices_changed` | macOS reported a device change | `device_count` |
| `permissions_changed` | A permission changed | `accessibility`, `post_events`, `paste_allowed`, `needs_relaunch_for_paste`, `microphone` |
| `hotkey_registered`, `hotkey_revoked` | The shortcut started or stopped working after a permission change | `source` and `post_events`, or none |
| `auto_relaunch_for_paste`, `relaunch_failed` | Nemo reopened itself to pick up a permission, or could not | `source`, or `error` |

A `model_load` has a `session_id` when a dictation started it. A launch preload has none.
A load stopped by a cancel writes no event. When a load fails at Stop, the dictation ends as
`failed` at `transcription`. Quitting and canceling can also unload the engine without a
`model_unload`.

`speech_profile` is on `daemon_started`, `delivery` and `dictation`, and is always
`cohere-transcribe-2`. `telemetry-report.py --by profile` puts events without it under
`unknown`.

## CLI events

`nemo transcribe` writes `model_load` and one `transcription` per file, to `inference.log`
and to the terminal. `transcription` has `audio_seconds`, `stop_to_final_ms`, `success`,
`error` and the engine fields of `delivery`. They have no `session_id`, `build` or
`monotonic_ms`.

## A delivered dictation, in order

```text
dictation_requested -> capture_start -> capture_first_input -> capture_ready, ready_cue
  -> stop_requested -> delivery -> stream_closed -> dictation
```

Lines come from several threads, so neighbors can swap. Fields that begin `stop_to_` start
at Stop. Fields that begin `start_to_`, and `duration_ms`, start at the record request, so
`duration_ms` includes the time spent speaking.

## What the report derives

`scripts/telemetry-report.py` adds these to each row of `--rows`. None of them
is in the log.

| Field | How current builds fill it |
| --- | --- |
| `finalization_ms`, `request_ms` | Copies of `audio_finalize_ms` and `ipc_and_engine_ms`, so builds can be compared |
| `engine` | `speech_profile` |
| `cold` | A `model_load` carries the dictation's ID |
| `load_ms`, `load_outcome` | From that load. `load_outcome` is `succeeded` or `failed` |
| `waited_for_load` | The load ended after Stop |
| `load_wait_ms` | On a cold dictation, how long the load ran after the audio was ready. Absent on a warm one |
| `gap_source` | `unknown`. Only older builds recorded previews in a way the report can use |

`audio_clip` is not joined into the rows. A dictation that delivered a file counts in
`outcomes` and has no delivery timings.

## What is not recorded

Transcript text, the target app, what the engine drafted at each step, and when the pasted
text became visible.

## Builds before December 7, 2026

Commit `3ba110c` replaced the engines that wrote these. Current builds write none of them.

- `dictation` was the only ID: the start time in Unix milliseconds, shared by every event
  of a dictation. There was no `session_id`.
- `speech_profile` was on every event: `mlx-audio`, `rust-metal` or `nemo-speech`. It named
  the configured choice even after a demotion. `runtime_profile` named the runtime that
  handled a step. The Rust/Metal runtime could also use MLX for part of a request.
- `dictation` events had an `error`, no `result` and no `empty` outcome. `phase` could also
  be `microphone` or `audio`.

| Event | Written when | Fields |
| --- | --- | --- |
| `daemon_started` | The app started | `backend`, `idle_unload_seconds`, `stay_loaded_while_present`, `preload_model`, `paste`, `max_recording_seconds` |
| `model_load` | An engine load finished, failed or was canceled | `engine`, `runtime_profile`, `identity`, `load_ms` |
| `model_unload` | The idle timer unloaded the engine | `reason` |
| `capture_start` | The microphone opened or failed to | `microphone_start_ms`, `recording_started` |
| `audio_finalized` | Stop built the WAV | `finalization_ms`, `preview_seconds`, `trailing_quiet_ms` |
| `inference_started` | The worker took the transcription job | `stop_to_inference_ms` |
| `transcription` | The engine answered or failed | `engine`, `runtime_profile`, `audio_seconds`, `request_ms`, `model_load_ms`, `total_ms`, `reused_model`, `real_time_factor`, `preview_tokens` |
| `delivery` | The clipboard write and any paste finished | `delivery_target`, `delivery_ms`, `stop_to_dispatch_ms`, [earlier Stop boundaries](../../../../docs/delivery-latency.md#earlier-timing-events) |
| `backend_demoted` | The selected runtime failed and a fallback took over | `engine`, `fallback`, `failed_profile`, `fallback_profile`, `reason`, `log` |

```text
capture_start -> audio_finalized -> inference_started -> transcription -> delivery -> dictation
```

`model_unload.reason` was `away` when the person had not touched the keyboard, mouse or
trackpad for the idle timeout, and `idle` when the timeout counted from the last dictation
alone (`stay_loaded_while_present` off). Other unloads wrote no event.

A load canceled by discarding the recording had no `dictation`, because the dictation
closed first. It had `success: false` and the `error` `Canceled`. Its `ts` minus `load_ms`
falls inside the dictation it belongs to, which is how the report joins it. `reused_model`
was true whenever the load began before the request, even when the dictation waited for it.

`preview_tokens` is the number of hint tokens the last finished recording preview offered
with the final request; 0 means no hint. It counts tokens offered, not tokens the engine
kept. Builds older than commit `0dcb1a2` (November 23, 2026) do not write it.

`preview_seconds` is the seconds of audio covered by that preview, or `null` with no hint.
A build that records the field always writes the key, so a missing key means an older build.

`trailing_quiet_ms` is the time from the last sound to the end of the recording. Sound is a
10 ms window with an RMS of 0.01 or more. A recording with no sound at that level reports
its whole length. This and `preview_seconds` are `null` when finalization failed.

`finalization_ms` ran from Stop to the finished WAV. Builds up to commit `c90654d`
(November 29, 2026) closed the microphone first, which added a fixed 18 ms. Later ones
close it after the recording is sent. A step between two such builds is that change.

### Derived preview gaps

For these builds the report also derives `seconds_past_preview`: the audio after the last
preview. `waited_for_load` means the load was logged after `audio_finalized`, and
`load_wait_ms` is `stop_to_inference_ms` minus `finalization_ms`, about a millisecond on a
warm dictation.

A `recorded` gap is `audio_seconds` minus `preview_seconds`. A derived gap runs from the
last preview point the recording reached, whether or not that preview finished in time. The
report picks the schedule from what the row logged:

| The row has | Its build | Schedule used |
| --- | --- | --- |
| No `preview_tokens` | Older than commit `0dcb1a2` | 3, 6, 12 and 24 seconds |
| `preview_tokens`, no `preview_seconds` | From `0dcb1a2` on | 2, 4, 8, 12, 18 and 24 seconds |
| `preview_seconds` | Records the preview | None: the gap is recorded |

The middle row is wrong for two kinds of build. Builds from `0dcb1a2` to `a5a3f12`
(November 24, 2026) had no 18-second preview, so their derived gap is too short for
recordings of 18 to 24 seconds. Builds from `635bab7` (November 29, 2026) preview every
second up to 16 seconds, so one that does not log `preview_seconds` gets a gap that is too
long.
