/-!
# Nemo Microphone Capture Formal Model (Unbounded Lean 4)

Formalizes the exact interaction between:
- `DaemonState` (`crates/nemo-daemon/src/state.rs`)
- `AudioWorker`, `LiveStream`, `rt_push_interleaved` (`crates/nemo-daemon/src/capture.rs`)
- `EngineWorker` completion/cancel notifications (`crates/nemo-daemon/src/engine_worker.rs`)
- macOS Seatbelt process microphone capabilities (`sandbox/engine-local-only.sb`, `sandbox.rs`)

Unlike finite-state TLC model checking, session IDs (`Nat`), sample counts (`Nat`),
and execution traces (`List Action`) are completely unbounded.
-/

namespace CaptureProof

/-- Processes in a Nemo daemon family. -/
inductive Process where
  | controller
  | engine
  | downloadHelper
  deriving DecidableEq, Repr

/-- Whether macOS Seatbelt permits `device-microphone` for each process.
    Both `nemo-engine` (`sandbox/engine-local-only.sb`) and `download-worker`
    (`confine_download_only`) apply `(deny device-microphone)` fail-closed. -/
def hasMicCapability : Process → Bool
  | .controller => true
  | .engine => false
  | .downloadHelper => false

/-- Controller session lifecycle phase (`crates/nemo-daemon/src/state.rs`). -/
inductive Phase where
  | idle
  | starting
  | recording
  | transcribing
  | closingAudio
  | canceling
  | shutdown
  deriving DecidableEq, Repr

/-- Asynchronous audio worker state (`crates/nemo-daemon/src/capture.rs`). -/
inductive AudioState where
  | idle
  | cmdStart
  | openStream
  | finalizing
  | closedPending
  deriving DecidableEq, Repr

/-- Pending linear `StreamClosedReceipt` event in flight from `AudioWorker`. -/
inductive ReceiptKind where
  | none
  | streamClosed
  | startFailed
  | audioTerminated
  | canceled
  deriving DecidableEq, Repr

/-- Full state of the Nemo capture lifecycle with unbounded session IDs & sample counters. -/
structure State where
  phase : Phase
  nextSessionId : Nat
  activeSessionId : Option Nat
  streamSessionId : Option Nat
  userAuthorized : Bool
  stopQueued : Bool
  canceled : Bool
  awaitingAudio : Bool
  awaitingEngine : Bool
  permitCount : Nat
  audioState : AudioState
  streamOpen : Bool
  activeGate : Bool
  startedPending : Bool
  receiptPending : ReceiptKind
  enginePending : Bool
  samplesAcceptedInWindow : Nat
  samplesAcceptedOutsideWindow : Nat
  deriving DecidableEq, Repr

/-- Initial idle daemon state before any user trigger. -/
def init : State :=
  { phase := .idle
    nextSessionId := 1
    activeSessionId := none
    streamSessionId := none
    userAuthorized := false
    stopQueued := false
    canceled := false
    awaitingAudio := false
    awaitingEngine := false
    permitCount := 0
    audioState := .idle
    streamOpen := false
    activeGate := false
    startedPending := false
    receiptPending := .none
    enginePending := false
    samplesAcceptedInWindow := 0
    samplesAcceptedOutsideWindow := 0 }

/-- All transitions of the Nemo capture lifecycle. -/
inductive Action where
  | userStart
  | audioStartCanceledBeforeOpen
  | audioOpenStream
  | audioStartFailed
  | userQueueStopDuringStart
  | controllerReceiveStarted
  | userStop
  | audioAutoFinalize
  | audioFinalizeSendStopTail
  | audioCloseAfterStopTail
  | audioTerminateSilenceOrError
  | userCancel
  | audioCancelClose
  | controllerReceiveAudioReceipt
  | controllerReceiveEngineFinished
  | rtAudioCallback (frames : Nat)
  | shutdown
  deriving DecidableEq, Repr

/-- Helper returning a clean idle state preserving monotonic session ID and counters. -/
def toIdle (s : State) (audioIdle : Bool) (engineIdle : Bool) : State :=
  { s with
    phase := .idle
    activeSessionId := none
    userAuthorized := false
    stopQueued := false
    canceled := false
    awaitingAudio := false
    awaitingEngine := false
    audioState := if audioIdle then .idle else s.audioState
    receiptPending := if audioIdle then .none else s.receiptPending
    startedPending := false
    enginePending := if engineIdle then false else s.enginePending }

/-- Whether `s` is currently inside an authorized, active, non-canceled recording window. -/
def inRecordingWindow (s : State) : Bool :=
  (s.phase == .starting || s.phase == .recording) && s.userAuthorized && !s.canceled && !s.stopQueued

/-- Single-step inductive transition relation faithfully mirroring Rust `state.rs` & `capture.rs`. -/
inductive Step : State → Action → State → Prop where
  /-- Explicit user Start mints the unique linear `RecordingPermit` for `nextSessionId`. -/
  | userStart {s : State} :
      s.phase = .idle →
      s.audioState = .idle →
      s.receiptPending = .none →
      s.startedPending = false →
      s.enginePending = false →
      Step s .userStart
        { s with
          phase := .starting
          nextSessionId := s.nextSessionId + 1
          activeSessionId := some s.nextSessionId
          userAuthorized := true
          stopQueued := false
          canceled := false
          awaitingAudio := true
          awaitingEngine := false
          permitCount := s.permitCount + 1
          audioState := .cmdStart }

  /-- `AudioWorker` sees `canceled = true` before/at Dekker SeqCst fence: never opens mic. -/
  | audioStartCanceledBeforeOpen {s : State} :
      s.audioState = .cmdStart →
      s.canceled = true →
      Step s .audioStartCanceledBeforeOpen
        { s with
          audioState := .closedPending
          activeGate := false
          streamOpen := false
          streamSessionId := none
          permitCount := s.permitCount - 1
          receiptPending := .canceled }

  /-- `AudioWorker` opens CoreAudio stream consuming the linear `RecordingPermit`. -/
  | audioOpenStream {s : State} :
      s.audioState = .cmdStart →
      s.canceled = false →
      Step s .audioOpenStream
        { s with
          streamOpen := true
          streamSessionId := s.activeSessionId
          activeGate := !s.stopQueued
          audioState := .openStream
          startedPending := true }

  /-- Startup without an active stream. A queued Stop can retire the permit before open.
      Both receipts have the same effect on the controller during startup. -/
  | audioStartFailed {s : State} :
      s.audioState = .cmdStart →
      Step s .audioStartFailed
        { s with
          audioState := .closedPending
          activeGate := false
          streamOpen := false
          streamSessionId := none
          permitCount := s.permitCount - 1
          receiptPending := if s.stopQueued then .audioTerminated else .startFailed }

  /-- User queues Stop while microphone is opening (`queue_stop_during_start`). -/
  | userQueueStopDuringStart {s : State} :
      s.phase = .starting →
      s.stopQueued = false →
      Step s .userQueueStopDuringStart { s with stopQueued := true, activeGate := false }

  /-- Controller receives `AudioEvent::Ready` with no queued Stop (`Starting -> Recording`). -/
  | controllerReceiveStartedNormal {s : State} :
      s.startedPending = true →
      s.phase = .starting →
      s.canceled = false →
      s.stopQueued = false →
      Step s .controllerReceiveStarted
        { s with
          startedPending := false
          phase := .recording }

  /-- Controller receives `AudioEvent::Started` with queued Stop (`Starting -> Transcribing`). -/
  | controllerReceiveStartedQueuedStop {s : State} :
      s.startedPending = true →
      s.phase = .starting →
      s.canceled = false →
      s.stopQueued = true →
      Step s .controllerReceiveStarted
        { s with
          startedPending := false
          phase := .transcribing
          stopQueued := false
          awaitingEngine := true
          activeGate := false
          audioState := if s.audioState = .openStream then .finalizing else s.audioState }

  /-- Controller ignores late `AudioEvent::Started` once no longer in `Starting` or canceled. -/
  | controllerReceiveStartedIgnored {s : State} :
      s.startedPending = true →
      (s.phase ≠ .starting ∨ s.canceled = true) →
      Step s .controllerReceiveStarted { s with startedPending := false }

  /-- User stops recording: closes `activeGate` synchronously and starts finalization. -/
  | userStop {s : State} :
      s.phase = .recording →
      Step s .userStop
        { s with
          phase := .transcribing
          awaitingEngine := true
          activeGate := false
          audioState := if s.audioState = .openStream then .finalizing else s.audioState }

  /-- `AudioWorker` hits 120s `MAX_RECORDING_SECONDS` cap and auto-finalizes. -/
  | audioAutoFinalize {s : State} :
      s.audioState = .openStream →
      s.phase = .recording →
      s.canceled = false →
      Step s .audioAutoFinalize
        { s with
          activeGate := false
          audioState := .finalizing }

  /-- `AudioWorker` sends `StopTail` to engine before tearing down CoreAudio stream. -/
  | audioFinalizeSendStopTail {s : State} :
      s.audioState = .finalizing →
      s.streamOpen = true →
      s.canceled = false →
      s.enginePending = false →
      Step s .audioFinalizeSendStopTail
        { s with
          activeGate := false
          enginePending := true }

  /-- `AudioWorker` drops `cpal::Stream` (`LiveStream::close`) and emits `StreamClosedReceipt`. -/
  | audioCloseAfterStopTail {s : State} :
      s.audioState = .finalizing →
      s.streamOpen = true →
      s.enginePending = true →
      Step s .audioCloseAfterStopTail
        { s with
          streamOpen := false
          streamSessionId := none
          activeGate := false
          permitCount := s.permitCount - 1
          audioState := .closedPending
          receiptPending := .streamClosed }

  /-- `AudioWorker` terminates on silence or hardware error, closing stream first. -/
  | audioTerminateSilenceOrError {s : State} :
      (s.audioState = .openStream ∨ s.audioState = .finalizing) →
      s.streamOpen = true →
      s.enginePending = false →
      s.canceled = false →
      Step s .audioTerminateSilenceOrError
        { s with
          streamOpen := false
          streamSessionId := none
          activeGate := false
          permitCount := s.permitCount - 1
          audioState := .closedPending
          receiptPending := .audioTerminated
          startedPending := false }

  /-- User cancels (`trigger_cancel`): sets monotonic `canceled = true`, closes `activeGate`,
      and preserves `awaitingAudio` during `Transcribing`. -/
  | userCancel {s : State} :
      (s.phase = .starting ∨ s.phase = .recording ∨ s.phase = .transcribing) →
      Step s .userCancel
        { s with
          canceled := true
          activeGate := false
          phase := .canceling
          awaitingEngine := true
          enginePending := true
          stopQueued := false }

  /-- `AudioWorker` observes cancel, drops `cpal::Stream`, retires permit, emits `Canceled`. -/
  | audioCancelClose {s : State} :
      s.canceled = true →
      (s.audioState = .openStream ∨ s.audioState = .finalizing) →
      s.streamOpen = true →
      Step s .audioCancelClose
        { s with
          streamOpen := false
          streamSessionId := none
          activeGate := false
          permitCount := s.permitCount - 1
          audioState := .closedPending
          receiptPending := .canceled
          startedPending := false }

  /-- Controller processes `StartFailed` receipt in `Starting`. -/
  | recvStartFailedInStarting {s : State} :
      s.receiptPending = .startFailed →
      s.phase = .starting →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `StartFailed` receipt in `Canceling` (engine already done). -/
  | recvStartFailedInCancelingDone {s : State} :
      s.receiptPending = .startFailed →
      s.phase = .canceling →
      s.awaitingEngine = false →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `StartFailed` receipt in `Canceling` (still waiting on engine). -/
  | recvStartFailedInCancelingBusy {s : State} :
      s.receiptPending = .startFailed →
      s.phase = .canceling →
      s.awaitingEngine = true →
      Step s .controllerReceiveAudioReceipt
        { s with receiptPending := .none, audioState := .idle, awaitingAudio := false }

  /-- Controller processes `StreamClosed` receipt in `Transcribing`. -/
  | recvStreamClosedInTranscribing {s : State} :
      s.receiptPending = .streamClosed →
      s.phase = .transcribing →
      Step s .controllerReceiveAudioReceipt
        { s with receiptPending := .none, audioState := .idle, awaitingAudio := false }

  /-- Controller processes `StreamClosed` receipt in `ClosingAudio` -> `Idle`. -/
  | recvStreamClosedInClosingAudio {s : State} :
      s.receiptPending = .streamClosed →
      s.phase = .closingAudio →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `StreamClosed` receipt in `Canceling` (engine already done). -/
  | recvStreamClosedInCancelingDone {s : State} :
      s.receiptPending = .streamClosed →
      s.phase = .canceling →
      s.awaitingEngine = false →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `StreamClosed` receipt in `Canceling` (still waiting on engine). -/
  | recvStreamClosedInCancelingBusy {s : State} :
      s.receiptPending = .streamClosed →
      s.phase = .canceling →
      s.awaitingEngine = true →
      Step s .controllerReceiveAudioReceipt
        { s with receiptPending := .none, audioState := .idle, awaitingAudio := false }

  /-- Controller processes `StreamClosed` receipt in `Starting`/`Recording` (120s auto-finalize). -/
  | recvStreamClosedAutoFinalize {s : State} :
      s.receiptPending = .streamClosed →
      (s.phase = .starting ∨ s.phase = .recording) →
      Step s .controllerReceiveAudioReceipt
        { s with
          receiptPending := .none
          audioState := .idle
          phase := .transcribing
          stopQueued := false
          awaitingAudio := false
          awaitingEngine := true }

  /-- Controller processes `AudioTerminated` (silence/error) in non-canceling active phase. -/
  | recvAudioTerminatedActive {s : State} :
      s.receiptPending = .audioTerminated →
      (s.phase = .starting ∨ s.phase = .recording ∨ s.phase = .transcribing ∨ s.phase = .closingAudio) →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `AudioTerminated` in `Canceling` (engine already done). -/
  | recvAudioTerminatedCancelingDone {s : State} :
      s.receiptPending = .audioTerminated →
      s.phase = .canceling →
      s.awaitingEngine = false →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `AudioTerminated` in `Canceling` (still waiting on engine). -/
  | recvAudioTerminatedCancelingBusy {s : State} :
      s.receiptPending = .audioTerminated →
      s.phase = .canceling →
      s.awaitingEngine = true →
      Step s .controllerReceiveAudioReceipt
        { s with receiptPending := .none, audioState := .idle, awaitingAudio := false }

  /-- Controller processes `Canceled` receipt in `Canceling` (engine already done). -/
  | recvCanceledInCancelingDone {s : State} :
      s.receiptPending = .canceled →
      s.phase = .canceling →
      s.awaitingEngine = false →
      Step s .controllerReceiveAudioReceipt (toIdle s true false)

  /-- Controller processes `Canceled` receipt in `Canceling` (still waiting on engine). -/
  | recvCanceledInCancelingBusy {s : State} :
      s.receiptPending = .canceled →
      s.phase = .canceling →
      s.awaitingEngine = true →
      Step s .controllerReceiveAudioReceipt
        { s with receiptPending := .none, audioState := .idle, awaitingAudio := false }

  /-- Controller processes `EngineFinished` in `Transcribing` while stream still closing. -/
  | recvEngineFinishedTranscribingClosing {s : State} :
      s.enginePending = true →
      s.phase = .transcribing →
      s.awaitingAudio = true →
      Step s .controllerReceiveEngineFinished
        { s with
          enginePending := false
          phase := .closingAudio
          awaitingEngine := false }

  /-- Controller processes `EngineFinished` in `Transcribing` after stream already closed. -/
  | recvEngineFinishedTranscribingIdle {s : State} :
      s.enginePending = true →
      s.phase = .transcribing →
      s.awaitingAudio = false →
      Step s .controllerReceiveEngineFinished (toIdle s false true)

  /-- Controller processes `EngineFinished` in `Recording` (120s auto-finalize beat receipt). -/
  | recvEngineFinishedRecording {s : State} :
      s.enginePending = true →
      s.phase = .recording →
      Step s .controllerReceiveEngineFinished
        { s with
          enginePending := false
          phase := .closingAudio
          awaitingEngine := false }

  /-- Controller processes `EngineFinished` in `Canceling` after audio stream already closed. -/
  | recvEngineFinishedCancelingIdle {s : State} :
      s.enginePending = true →
      s.phase = .canceling →
      s.awaitingAudio = false →
      Step s .controllerReceiveEngineFinished (toIdle s false true)

  /-- Controller processes `EngineFinished` in `Canceling` while audio stream still closing. -/
  | recvEngineFinishedCancelingBusy {s : State} :
      s.enginePending = true →
      s.phase = .canceling →
      s.awaitingAudio = true →
      Step s .controllerReceiveEngineFinished
        { s with
          enginePending := false
          awaitingEngine := false }

  /-- Real-time CoreAudio callback (`rt_push_interleaved` with `!canceled && activeGate`). -/
  | rtAudioCallback {s : State} {frames : Nat} :
      s.streamOpen = true →
      Step s (.rtAudioCallback frames)
        (if s.activeGate && !s.canceled then
          if inRecordingWindow s then
            { s with samplesAcceptedInWindow := s.samplesAcceptedInWindow + frames }
          else
            { s with samplesAcceptedOutsideWindow := s.samplesAcceptedOutsideWindow + frames }
        else
          s)

  /-- Daemon shutdown (`AudioWorker::shutdown`): freezes gate, drops open stream, retires permit. -/
  | shutdown {s : State} :
      s.phase ≠ .shutdown →
      Step s .shutdown
        { s with
          phase := .shutdown
          activeSessionId := none
          streamSessionId := none
          userAuthorized := false
          stopQueued := false
          canceled := false
          awaitingAudio := false
          awaitingEngine := false
          permitCount := 0
          audioState := .idle
          streamOpen := false
          activeGate := false
          startedPending := false
          receiptPending := .none
          enginePending := false }

/-- Multi-step execution of an arbitrary-length action trace. -/
inductive ExecTrace : State → List Action → State → Prop where
  | nil (s : State) : ExecTrace s [] s
  | cons {s₁ s₂ s₃ : State} {a : Action} {rest : List Action} :
      Step s₁ a s₂ →
      ExecTrace s₂ rest s₃ →
      ExecTrace s₁ (a :: rest) s₃

/-- A state is reachable iff some finite execution trace leads to it from `init`. -/
def Reachable (s : State) : Prop :=
  ∃ trace, ExecTrace init trace s

end CaptureProof
