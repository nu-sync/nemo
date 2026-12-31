# Microphone capture lifecycle model (`Capture.tla` + Lean 4)

This verification suite pairs two formal layers with OS-level Seatbelt confinement
and Rust compile-time linear capability tokens (`RecordingPermit` -> `StreamClosedReceipt`):

1. **Finite-state concurrency model checking (`Capture.tla`, TLC 1.7.4):**
   Exhaustively explores all interleavings of user Start/Stop/Cancel, queued Stop
   during microphone startup, auto-finalize at the recording limit, deferred CoreAudio teardown,
   silence/hardware errors, real-time CoreAudio callbacks (`rt_push_interleaved`),
   and daemon shutdown across **43 reachable states** (plus deadlock freedom across
   **42 reachable non-shutdown states**).
2. **Unbounded machine-checked proofs (`../capture-lean/`, Lean 4):**
   Proves by induction over **unbounded session IDs (`Nat`)** and **arbitrary-length
   execution traces** that every safety invariant, monotonic session-ID bound, linear
   permit conservation law, and explicit-trigger trace requirement holds with zero
   `sorry` and zero custom axioms.

This is formal verification of the capture lifecycle protocol and pure Rust state
machine under explicit assumptions — not a proof of `cpal`, CoreAudio, or macOS kernel
internals. Keep runtime Seatbelt kernel checks (`cargo test -p nemo-daemon sandbox::tests`)
and E2E slow-stream-close tests (`mock_uds_e2e`) alongside these proofs.

## Run

Requires Python 3.11+, Java 17+, checksum-pinned TLC 1.7.4, and (for `--check-lean`)
Lean 4 / `lake`:

```sh
python3 scripts/verify-capture-model.py --fetch-tools --self-test --check-lean \
  --output artifacts/capture-model-NEW
```

Expected exit code is **0** (`status: "passed"`).

## Checked properties

| Invariant | Meaning |
| --- | --- |
| `TypeOK` | All controller, audio worker, engine, and capability variables have valid domains. |
| `IdleMeansMicClosed` | Whenever `phase = "idle"`, no OS audio stream is open, `activeGate = FALSE`, `permitCount = 0`, and no audio receipt is pending. |
| `ShutdownMeansMicClosed` | After daemon shutdown, no audio stream, gate, or permit remains live. |
| `NoSpontaneousRecording` | Any open stream, open RT gate, or live `RecordingPermit` requires `userAuthorized = TRUE`. |
| `NoSamplesOutsideWindow` | `rt_push_interleaved` never accepts audio frames outside an active, user-authorized, non-canceled `starting`/`recording` window — even during deferred CoreAudio teardown or concurrent cancel. |
| `StreamOpenOnlyInWindow` | CoreAudio `cpal::Stream` is only ever open during a user-initiated non-idle session. |
| `SinglePermitConservation` | At most one `RecordingPermit` exists at any time (`permitCount <= 1`), and any open stream holds that permit. |
| `NonCaptureProcessesHaveNoMic` | Neither `nemo-engine` nor `download-worker` holds `device-microphone` capability (`sandbox/engine-local-only.sb` + `confine_download_only`). |
| `DeadlockFree` | With shutdown disabled (`DeadlockFree.cfg`), every active session state has a forward progress transition back toward `idle`. |

## Findings caught and fixed during modeling

1. **`nemo-engine` lacked `(deny device-microphone)` (and macOS rejects cross-profile nested `sandbox_apply`):**
   `sandbox/local-only.sb` previously denied only `network*`, leaving the Python/MLX
   inference subprocess without a kernel-level microphone denial even though it inherits
   app TCC attribution. Testing the real release binary also revealed that macOS Seatbelt
   returns `EPERM` when a `local-only.sb`-confined daemon tries to `sandbox-exec` a child
   with a *different* profile (`engine-local-only.sb`). Fixed both:
   - Added `sandbox/engine-local-only.sb` with `(deny network*)` and `(deny device-microphone)`.
   - Confined CLI file transcription (`nemo transcribe`) directly with
     `confine_engine_local_only()`.
   - Added pre-confined `engine-launcher` (`engine_launcher.rs`) spawned BEFORE
     `confine_local_only()` in the live daemon, applying `confine_engine_local_only()`
     immediately so every spawned `nemo-engine` inherits kernel-enforced
     `sandbox_check(pid, "device-microphone", 0) == 1` and outbound TCP `EPERM`.
2. **Stop -> immediate Cancel race (`Transcribing -> Canceling`):** `DaemonState::request_cancel()`
   previously hardcoded `awaiting_audio: false` in `Phase::Transcribing`, allowing a return to
   `Idle` while `finalize_session` was still dropping `cpal::Stream`. `DaemonState` now tracks
   `awaiting_stream_close` through `Phase::Transcribing`, `Phase::ClosingAudio`, and
   `Phase::Canceling`, requiring a linear `StreamClosedReceipt` before returning to `Idle`
   without adding latency to Stop-to-paste delivery.
3. **`Starting` + cancel vs. `active_gate` race:** A cancel arriving between the initial
   canceled check and `active_gate.store(true)` in `run_audio_worker` could briefly re-open
   `active_gate`. Fixed with a `SeqCst` Dekker fence before `backend.open()` plus a monotonic
   `!canceled.load(Ordering::Acquire)` check in the CoreAudio RT callback.
4. **Deadlock on `StreamError` while `Starting` (caught by `DeadlockFree.cfg`):** TLC
   produced a 7-state deadlock counterexample when an immediate `StreamError` arrived before
   `AudioEvent::Started` transitioned `Starting -> Recording`, because `on_audio_terminated`
   did not match `Phase::Starting`. Updated `on_audio_terminated` and `on_stream_closed` to
   handle `Phase::Starting`, eliminating the deadlock.

The abstract ControllerReceiveStarted corresponds to a first input event in
the normal path. With Stop queued it can also represent the open acknowledgment
that triggers immediate finalization. A queued Stop before the worker opens
the stream can retire the permit without opening an input. The abstract gate
excludes samples after either form of Stop.

## Statechart

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Starting: UserStart (mints linear RecordingPermit)
    Starting --> Idle: StartFailed / StreamError (StreamClosedReceipt)
    Starting --> Starting: QueueStop (freeze gate immediately)
    Starting --> Idle: AudioStoppedBeforeOpen (StreamClosedReceipt)
    Starting --> Recording: First input accepted (activeGate = true)
    Starting --> Transcribing: AudioStarted with queued Stop (activeGate = false)
    Starting --> Canceling: UserCancel (canceled = true, activeGate = false)
    Recording --> Transcribing: UserStop (activeGate = false) / AutoFinalize
    Recording --> Idle: StreamError / Silence (StreamClosedReceipt)
    Recording --> Canceling: UserCancel (canceled = true, activeGate = false)
    Transcribing --> Transcribing: StreamClosedReceipt (awaiting_stream_close = false)
    Transcribing --> ClosingAudio: EngineFinished while stream still closing
    Transcribing --> Idle: EngineFinished after StreamClosedReceipt
    Transcribing --> Canceling: UserCancel (preserves awaiting_stream_close)
    ClosingAudio --> Idle: StreamClosedReceipt
    Canceling --> Idle: Both StreamClosedReceipt and EngineFinished
```

## Negative controls

`--self-test` verifies seven deliberate defects are each caught by their intended invariant:
1. `spontaneous-start` (`RequireUserTrigger = FALSE` -> `NoSpontaneousRecording`)
2. `ungated-stop` (`GateBeforeStop = FALSE` -> `NoSamplesOutsideWindow`)
3. `missing-dekker-cancel-gate` (`DekkerCancelGate = FALSE` -> `NoSamplesOutsideWindow`)
4. `premature-idle-on-delivery` (`WaitStreamCloseBeforeIdle = FALSE` -> `IdleMeansMicClosed`)
5. `premature-idle-on-transcribing-cancel` (`WaitStreamCloseOnCancel = FALSE` -> `IdleMeansMicClosed`)
6. `engine-mic-allowed` (`DenyEngineMic = FALSE` -> `NonCaptureProcessesHaveNoMic`)
7. `duplicate-stream-no-permit` (`LinearPermit = FALSE` -> `SinglePermitConservation`)

And mutating `sandbox/engine-local-only.sb` in scratch space must fail the `source-map.json` drift gate.

## When watched source changes

`cargo xtask check` does not run this model. Run it after changing a file listed in
[`source-map.json`](source-map.json). Review the change against that file's mapping,
update its `sha256`, then run the command above. A stale hash fails as source drift
before any property is checked.
