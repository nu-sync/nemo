# Dictation delivery latency

## Timing events

The current Rust daemon joins events by build, process and session ID.
Compare monotonic times within a single daemon process. The [performance
map](performance-mapping.md) links each step to its implementation.

| Event | Meaning |
| --- | --- |
| `dictation_requested` | Origin and session kind. Setup and dry-run sessions stay out of live aggregates. |
| `capture_start` | Device discovery, configuration, build and play times. Configuration splits into `input_capability_ms` and `input_format_ms`. `input_fast_path` indicates the experimental built-in input check. |
| `capture_first_input` | Audio worker first observed accepted input. This includes time to the drain tick. |
| `capture_ready`, `ready_cue` | UI readiness, optional Start sound request and the worker call to the player. Neither a pixel presentation timestamp nor audible speaker onset is available. |
| `stop_requested` | Original Stop clock and enqueue cost, including Stops while opening. |
| `finalization_failure` | `initial_failure`, `retry_count`, `finalization_stage`, `recovery_outcome` and `finalization_elapsed_ms` cover the original request through recovery. A recovered result still needs a delivery event. |
| `delivery` | Finalization, queue, IPC and engine, format, clipboard and dispatch. Check success, target and outcome. Also [why Stop was or was not instant](../.agents/skills/read-nemo-telemetry/references/events.md#why-a-stop-was-or-was-not-instant), and the voice level, room level and quiet time, which are measured after dispatch. |
| `audio_clip` | Audio Stop through file creation, clipboard and paste dispatch. Recorded separately from text delivery. |
| `stream_closed` | Controller received the close receipt for a finalized stream. This can follow dispatch. |
| `dictation` | One terminal record per accepted Start on normal shutdown or completion. Empty, failed and canceled sessions remain distinct. The result field distinguishes copies and paste dispatches. Both retain the control API's delivered status. |
| `setup_insertion` | Bounded test field observation. Time to first observed match is distinct from the end of the duplicate check. |

Text and audio paste require the original process to remain frontmost and no
detected field or window change. An editor can hide field identity. Nemo checks
the clipboard generation and cancellation immediately before posting ⌘V.
macOS cannot make a focus check and subsequent event delivery atomic.
Automatic text paste declares `org.nspasteboard.TransientType` with the text.
Clipboard managers may ignore this request. A changed destination still leaves
the text available for manual paste unless another writer replaced it.
Clipboard-only mode and Copy Last Dictation write ordinary text.
The receiving app controls attachment handling. Nemo never sends Return.

```sh
uv run --no-project scripts/telemetry-report.py --comparison --by build
```

The automatic paste group is the field latency measure. The replay clock
ends at formatted text. The test field gives separate evidence about insertion.
Fallback to Copy Last Dictation is manual and never repeats a paste.

### Experimental preview timing

For builds with `preview_trial=parallel_v1`, use [the delivery fields](../.agents/skills/read-nemo-telemetry/references/events.md#experimental-preview-and-ending-verification)
`preview_at_stop`, `verification_path` and `rewound_tokens_band` to separate
preview interruptions, reuse and substantial corrections. Compare `pending_ms`,
`score_ms` and `stop_to_dispatch_ms` within similar recording lengths. Work on
an adopted preview can fall inside the wait. Always include deliveries without
these fields in the overall timing and count failed attempts separately.

---

## Historical implementation and measurements

The following October notes describe the previous helper architecture.
Use the table above for current event names and ordering.

The October 30 source update reduces paste overhead and moves audio finalization
and delivery off the menu event loop. It starts model preparation when microphone
opening is requested, overlapping both operations. The existing five-minute
retention and optional startup preload settings are unchanged. Streaming audio
recognition is outside this change.

## Runtime ownership

**Historical**, October 30, 2026. Some details below no longer match the app.

The event loop owns Starting, Recording, and Working. Microphone attempts and stopped dictations have
IDs that completion events match against the active state. The cancellation token
follows the session through opening, preparation, finalization, inference, and delivery. The existing model worker still owns the inference process.

On Stop, the UI enters Transcribing immediately and transfers the recording to a
background finalizer. That thread closes the microphone and encodes WAV without
waiting behind model loading. Its result returns to the event loop, which queues
inference only if the request is still active. The event loop then queues the
Stop cue. A dedicated sound worker owns the audio objects and accepts cues
in request order, including Settings auditions. It skips pending Start and
Stop requests from canceled dictations. A successful transcript starts a
background delivery task. The UI remains Transcribing until delivery completes.
Canceled or stale results cannot schedule another stage. Delivery checks cancellation
before touching the clipboard and again before posting paste events. Cancellation
after clipboard writing has begun cannot restore the previous clipboard, and posted
paste events cannot be recalled.

Clipboard writes use NSPasteboard instead of spawning pbcopy. Successful synchronous
clipboard writes are followed by the existing Command-V event pair without the
former fixed 100 ms wait. Accessibility checks and copy-only behavior remain.
Microphone setup failure or declined device fallback cancels speculative preparation.

### Earlier timing events

The existing backend events still measure inference and loading. Additional local,
content-free JSON events cover these boundaries:

| Event | Field | Boundary |
| --- | --- | --- |
| `capture_start` | `microphone_start_ms` | Start request to microphone setup result, including thread scheduling |
| `audio_finalized` | `finalization_ms` | Stop handling to WAV completion. The microphone closes after the recording is sent |
| `audio_finalized` | `trailing_quiet_ms` | End of the last sound in the recording to the end of the recording |
| `inference_started` | `stop_to_inference_ms` | Stop handling to model worker beginning the transcription job |
| `delivery` | `delivery_target` | `frontmost_app`, `clipboard` or the Setup test `field` |
| `delivery` | `stop_to_worker_return_ms`, `stop_to_worker_publish_ms` | Stop to the worker receiving its final result from the backend, then about to post it to the event loop |
| `delivery` | `stop_to_callback_entry_ms`, `stop_to_transcript_accept_ms` | Stop to the Finished callback entering and then accepting the transcript after its preliminary work |
| `delivery` | `stop_to_cue_request_ms`, `stop_to_cue_request_return_ms` | Stop to the main thread submitting the cue to its worker and returning from submission |
| `delivery` | `stop_to_cue_callback_exit_ms` | Stop to the end of the audio-finalization callback after rendering |
| `delivery` | `stop_to_cue_start_ms`, `stop_to_cue_return_ms` | Earlier instrumentation builds measured the synchronous main-thread call |
| `delivery` | `stop_to_delivery_start_ms`, `stop_to_formatted_text_ms` | Stop to the delivery closure starting and to the final text being ready |
| `delivery` | `delivery_ms` | Background delivery call, including clipboard writing and paste dispatch |
| `delivery` | `stop_to_dispatch_ms` | Stop handling to delivery call completion |

The delivery timestamps use the same monotonic Stop origin. The report's
`worker_to_publish_ms` covers the worker's existing completion log and
`publish_to_callback_ms` covers posting the result through callback entry.
`callback_to_accept_ms` covers work inside the Finished callback before
transcript acceptance. `delivery_start_ms` runs from acceptance to the
delivery closure starting. These four intervals make up `handoff_ms`.
`stop_cue_enqueue_ms` measures submission on the event loop. The sound may
begin later on the worker. For earlier instrumentation builds that called
sound synchronously, `handoff_cue_overlap_ms` measures the part of the
worker-return-to-callback interval when that call was active. Overlap alone
cannot establish why the callback started late.

Run `uv run --no-project scripts/telemetry-report.py --comparison --by build`.
`automatic_paste` shows successful frontmost-app dispatch and formatted-text
distributions separately for 5–15 second recordings. Use `--rows` to
inspect the timing boundaries per dictation. Older
logs lack these boundaries and structured targets. Visible insertion
requires observation.

Every event also carries `ts` (UTC, RFC 3339), `version`, `build` (the first 12
characters of the daemon executable's SHA-256, which tells development builds apart)
and, while a dictation is under way, `dictation`: its start time in Unix milliseconds,
shared by all of its events so they can be joined. An event with `success: false` gives
the reason in `error`.

Each dictation ends with one `dictation` event:

| Field | Meaning |
| --- | --- |
| `outcome` | `delivered`, `canceled` or `failed` |
| `phase` | How far it got: `microphone`, `recording`, `audio`, `transcription` or `delivery` |
| `duration_ms` | Record request to the end of the dictation |
| `error` | The failure shown in the menu, when `outcome` is `failed` |

The daemon writes one `daemon_started` event with the settings that shape timing.
Once the process loads its configuration, each event carries `speech_profile`.
It records the active Settings choice for the process, using `mlx-audio`,
`rust-metal` or `nemo-speech`. Reopen Nemo to apply a saved profile change.
`model_load` and `transcription` carry `runtime_profile` for the runtime that
handled the step. A demotion event names the failed and fallback profiles.
An experimental Rust/Metal runtime can still use MLX for part of a request.

Use `uv run --no-project scripts/telemetry-report.py --comparison --by profile`
to compare delivered dictations by configured profile. Records without a
profile tag appear under `unknown`. The report joins events by dictation and
summarizes outcomes, failure reasons and timings.
[Telemetry guide](../.agents/skills/read-nemo-telemetry/SKILL.md)

The `transcription` event also carries `preview_tokens`: the number of hint tokens the
last finished recording preview offered with the final request, or 0 for no hint. It
counts tokens offered, not tokens the engine kept. Builds older than commit `0dcb1a2`
do not write it.

The `audio_finalized` event also carries `preview_seconds`: the seconds of audio covered
by the recording preview whose tokens became the hint, or `null` when there was no hint.
A build that records the field always writes the key, so a missing key means an older
build. The report subtracts it from `audio_seconds` to get the audio the hint did not
cover; for older builds it derives that from the preview schedule the build used.

`trailing_quiet_ms` on the same event is how long the recording was quiet before Stop.
It is measured in 10 ms windows counted back from the end, and sound is a window with an
RMS of 0.01 or more, the level the daemon treats as voice. A recording with no sound at
that level reports its whole length. The pass stops at the first window with sound and
copies nothing, and its time is part of `finalization_ms`. The field is a duration and
holds no audio or text.

A record request refused for missing microphone permission is a `failed` dictation at
`microphone`. A model load outside a dictation has no `dictation` field. Neither does a
load canceled by discarding the recording, because the dictation closes first; the
report attaches that load to the dictation it began in.

Dispatch completion does not establish text insertion or pixel rendering in another
app. `stop_to_inference_ms` includes finalization and queueing; backend readiness can
still wait for an unfinished preparation job. These events contain no audio or text.

## Verification and measured scope

**Historical**, October 30, 2026. The last command block no longer runs.

On the M5 Max, ten alternating baseline/native pairs exercised actual NSTextView
paste insertion with distinct Unicode fixtures. Every one of the twenty pastes
produced exactly one receipt containing the expected text. Copy-only and pre-canceled
delivery checks also passed. The baseline recreates the previous pbcopy plus 100 ms
wait and shares the same paste-event implementation with the current code.

| Path | Median insertion time | Minimum–maximum | Runs |
| --- | ---: | ---: | ---: |
| Previous delivery behavior | 119.6 ms | 113.3–181.3 ms | 10 |
| Native clipboard, no fixed wait | 44.8 ms | 36.3–51.0 ms | 10 |

The median difference was 74.8 ms in this scratch app. Dispatch itself took a median
115.4 ms for the baseline and 0.26 ms for native delivery. The removed fixed wait
explains the dispatch improvement; recipient event processing still separates
dispatch from insertion, so a 100 ms removed wait does not promise a 100 ms visible
gain. Insertion receipts use same-host wall clocks and are not rendered-frame
measurements. Other apps, system contention, and real dictations may differ.
No inference speedup is claimed.

A final rerun of the same ten-pair method also passed: baseline median 125.7 ms
(120.1–188.6 ms), native median 47.4 ms (35.3–50.6 ms), a 78.2 ms median difference.
Native delivery won all ten pairs in that rerun. Across both runs, all forty paste
receipts contained exactly the expected text. Both copy/cancellation checks passed.

Evidence is retained locally in `artifacts/performance/latency-update/delivery-01/`
and `artifacts/performance/latency-update/delivery-final/`.
The reusable check builds an isolated probe against the actual delivery code,
opens its own scratch app, alternates both paths, and restores prior plain-text
clipboard content if the clipboard still contains its fixture:

```sh
python3 scripts/verify-delivery.py \
  --output artifacts/performance/delivery-NEW
```

The new release build also passed isolated preparation checks with the real model:
cancellation during loading reaped the runtime, cancellation after readiness retained
it, and neither changed the clipboard. Cold and warm acoustic dictation through the
MacBook speakers and microphone produced the expected reference text in the native
scratch window, checked through the native UI as well as insertion receipts. These
are functional checks, not a paired end-to-end performance comparison. The development
instance used isolated data/app paths and the installed model/runtime. The initial development checks did not replace the installed app. A separate
TextEdit attempt was inconclusive because the foreground guard refused to begin;
it provides no TextEdit compatibility proof. The installed verification below uses
the native scratch target instead.

Run standard verification and the supplemental preparation checks:

```sh
cargo xtask check
cargo build --release --locked
python3 scripts/verify-performance.py --recording-only \
  --binary target/release/nemo \
  --runtime "$HOME/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech" \
  --model "$(target/release/nemo model path)" \
  --output artifacts/performance/preparation-NEW
```

## Decisions shaped by principles

- **Experience First:** remove a fixed wait on every paste and keep feedback responsive
  while finalization and delivery run.
- **Foundational Thinking:** keep inference ownership in the existing worker and pass
  IDs/cancellation tokens through completion events, retaining Working until delivery.
- **Build the Lever / Prove It Works:** retain a repeatable insertion checker using
  production delivery code and validate real acoustic dictation and visible text.
- **Explain the Number:** report actual insertion separately from event dispatch,
  preserve all paired timings, and limit the gain to the measured target.
- **Test Behavior, Not Implementation:** assert exact inserted Unicode text, exactly
  one receipt per paste, copy-only output, and unchanged clipboard on pre-cancellation.

## Installed verification

**Historical**, October 30, 2026. Use [verify-nemo](../.agents/skills/verify-nemo/SKILL.md) today.

The final October 30 installed build includes the overlay Stop/Cancel controls
from PR #5 and this latency update. The installer reused the existing signing
identity and preserved configuration. Deep/strict signature verification passed;
the installed executable matched the signed package, and its receipt matched the
release source executable. Both Microphone and Accessibility permissions remained
authorized. Active dictations caused safe installation refusals; the final prepared
package was installed through the same `nemo_build::install` API during an idle window.

The final cue-ordering build passed one cold and one warm acoustic dictation using
the actual installed daemon, MacBook speakers/microphone, and native scratch target.
Both insertions matched the reference exactly with the configured trailing-period
removal, and native UI inspection confirmed the text. Both runs reused the same
model PID after its initial preparation. A read-only process sampler observed that
runtime before the successful `capture_start` event, confirming preparation began
before microphone setup finished. Cold loading completed during Recording in
2.624 seconds.

| Final installed span | Cold run | Warm run |
| --- | ---: | ---: |
| Microphone setup | 107.3 ms | 125.3 ms |
| Audio finalization, off the event loop | 15.79 ms | 18.76 ms |
| Stop to inference-worker dispatch | 15.93 ms | 19.08 ms |
| Clipboard/paste-event dispatch call | 8.526 ms | 0.606 ms |
| Stop to delivery-call completion | 421.85 ms | 410.98 ms |

Queueing inference before playing the stop cue leaves about 0.14–0.31 ms between
finalization completion and inference dispatch in these two functional runs. The
cue starts after microphone closure, so it cannot enter the recording. These are
not a paired before/after benchmark or pixel-render measurements. Source ownership
and the matching installed binary establish the background finalization/delivery
paths; no frame-rate improvement is claimed.

An earlier installed build of the same delivery implementation also passed one
cold and five warm acoustic runs, all with exact insertion. Those five warm delivery
calls took a median 0.674 ms (0.643–0.774 ms). This confirms the fixed paste wait is
absent across repeated installed requests. The separate 75–78 ms insertion gain
belongs to the paired delivery probe, not an installed before/after comparison.

The final installed executable passed isolated preparation cancellation: early
cancellation reaped the loading runtime, cancellation after readiness retained it,
and the clipboard remained unchanged. Its test processes were reaped. The verifier
retains the new pipeline events without treating them as backend jobs; its regression
test exercises that distinction.

The live five-minute observer checked the first combined installed build before
the cue-ordering correction. It saw the same model PID present at 299.675 seconds
and absent at 300.740 seconds, measured from a Ready-log mtime proxy with roughly
one-second process polling; the daemon remained ready. Cue ordering does not change
the worker's idle timeout. Evidence is retained in `installed-latency/idle/`; its old
note about a fixed 100 ms delivery offset is superseded by the corrected verifier.

Local evidence is under `artifacts/performance/installed-latency/`:
`release-summary.json`, `release-cold/`, `release-warm/`,
`release-paste-events.jsonl`, `release-startup-overlap.json`, and
`release-cancellation/`. The initial six-run measurements are in `summary.json`,
`cold/`, and `warm-1/` through `warm-5/`. Foreground guards refused intermediate
attempts when ChatGPT had focus; those attempts produced no test paste and remain
recorded separately.

Final release source SHA-256:
`47ad01f8629af69f20e2d26921ea10f463ab5b84c438cc82e79a8ba16a201eee`.
Final installed signed executable SHA-256:
`ad379905e389b7cf4366226ae27d668d788fb927dcfac855d443afd1cd51a3b9`.

```sh
cargo xtask install
codesign --verify --deep --strict "$HOME/Applications/Nemo.app"
# Keep a scratch target foreground; this plays the known reference aloud.
python3 scripts/verify-installed.py --roundtrip-only \
  --paste-target "Nemo Delivery Check" \
  --output artifacts/performance/installed-cold-NEW
python3 scripts/verify-installed.py --roundtrip-only --warm \
  --paste-target "Nemo Delivery Check" \
  --output artifacts/performance/installed-warm-NEW
python3 -m unittest discover -s scripts/tests -v
```

The paste probe creates its scratch target temporarily. To use that target for an
installed acoustic check, build `scripts/verification/PasteTarget.swift` inside a
scratch app bundle named `Nemo Delivery Check` and pass it an insertion-event file,
or use an existing scratch editor and its actual foreground application name.
Visible insertion must still be checked separately.
