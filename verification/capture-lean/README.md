# Unbounded Lean 4 proofs for Nemo microphone capture

Machine-checked Lean 4 proofs (zero `sorry`, zero external dependencies, zero
`Classical.choice`) proving nine anti-spying invariants over **unbounded session IDs
(`Nat`)**, **unbounded CoreAudio frame counts (`Nat`)**, and **arbitrary-length
execution traces (`List Action`)**.

## Verify

```sh
cd verification/capture-lean
lake build
lake env lean CaptureProof.lean
```

Or run the combined TLA+ + negative-controls + source-drift + Lean 4 suite from the
repository root:

```sh
python3 scripts/verify-capture-model.py --self-test --check-lean \
  --output artifacts/capture-model-check
```

## Proved theorems (`CaptureProof/Invariants.lean`)

1. `idle_implies_mic_closed`: `phase = .idle` implies `streamOpen = false`, `activeGate = false`, `permitCount = 0`, `awaitingAudio = false`.
2. `shutdown_implies_mic_closed`: `phase = .shutdown` implies `streamOpen = false`, `activeGate = false`, `permitCount = 0`.
3. `zero_samples_ever_accepted_outside_window`: `samplesAcceptedOutsideWindow = 0` in every reachable state across arbitrary CoreAudio callbacks.
4. `no_spontaneous_recording`: any open stream, open RT gate, or live `RecordingPermit` requires `userAuthorized = true`.
5. `stream_open_implies_active_authorized_session`: any open stream belongs to a live, user-authorized non-idle/non-shutdown session whose session ID matches the stream's session ID.
6. `single_permit_conservation`: `permitCount <= 1` in every reachable state, and `streamOpen = true` implies `permitCount = 1`.
7. `monotonic_session_ids`: `nextSessionId` never decreases across arbitrary-length traces.
8. `recording_requires_explicit_user_start_in_trace`: any trace from `init` reaching an open stream, open RT gate, live permit, or recorded sample MUST contain an explicit `Action.userStart` event.
9. `non_capture_processes_never_have_mic`: neither `twin-engine` nor `download-worker` holds `device-microphone` capability.
