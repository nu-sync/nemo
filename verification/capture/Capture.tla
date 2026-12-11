------------------------------ MODULE Capture ------------------------------
EXTENDS Naturals

CONSTANTS
    RequireUserTrigger,
    GateBeforeStop,
    DekkerCancelGate,
    WaitStreamCloseBeforeIdle,
    WaitStreamCloseOnCancel,
    DenyEngineMic,
    LinearPermit,
    AllowShutdown

VARIABLES
    phase,
    userAuthorized,
    stopQueued,
    canceled,
    awaitingAudio,
    awaitingEngine,
    permitCount,
    audioState,
    streamOpen,
    activeGate,
    startedPending,
    receiptPending,
    enginePending,
    micCapable,
    sampleOutsideWindow

vars == <<
    phase, userAuthorized, stopQueued, canceled,
    awaitingAudio, awaitingEngine, permitCount,
    audioState, streamOpen, activeGate,
    startedPending, receiptPending, enginePending,
    micCapable, sampleOutsideWindow
>>

Processes == {"controller", "engine", "download_helper"}

Init ==
    /\ phase = "idle"
    /\ userAuthorized = FALSE
    /\ stopQueued = FALSE
    /\ canceled = FALSE
    /\ awaitingAudio = FALSE
    /\ awaitingEngine = FALSE
    /\ permitCount = 0
    /\ audioState = "idle"
    /\ streamOpen = FALSE
    /\ activeGate = FALSE
    /\ startedPending = FALSE
    /\ receiptPending = "none"
    /\ enginePending = FALSE
    /\ micCapable = IF DenyEngineMic THEN {"controller"} ELSE {"controller", "engine"}
    /\ sampleOutsideWindow = FALSE

\* Explicit user Start (`Hotkey::Toggle`, `Menu::Toggle`, `StartTest`, `Control::Start`)
\* calls `DaemonState::begin_session()` and mints the single linear `RecordingPermit`.
UserStart ==
    /\ phase = "idle"
    /\ audioState = "idle"
    /\ receiptPending = "none"
    /\ ~startedPending
    /\ ~enginePending
    /\ phase' = "starting"
    /\ userAuthorized' = TRUE
    /\ stopQueued' = FALSE
    /\ canceled' = FALSE
    /\ awaitingAudio' = TRUE
    /\ awaitingEngine' = FALSE
    /\ permitCount' = permitCount + 1
    /\ audioState' = "cmd_start"
    /\ UNCHANGED <<streamOpen, activeGate, startedPending, receiptPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* Negative control: spontaneous microphone activation without user intent.
SpontaneousStart ==
    /\ ~RequireUserTrigger
    /\ phase = "idle"
    /\ ~streamOpen
    /\ streamOpen' = TRUE
    /\ activeGate' = TRUE
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, permitCount, audioState,
                   startedPending, receiptPending, enginePending,
                   micCapable, sampleOutsideWindow>>

\* Negative control: opening a second overlapping microphone stream without a linear permit.
DuplicateOpenWithoutPermit ==
    /\ ~LinearPermit
    /\ streamOpen
    /\ permitCount = 1
    /\ permitCount' = 2
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, audioState, streamOpen,
                   activeGate, startedPending, receiptPending, enginePending,
                   micCapable, sampleOutsideWindow>>

\* AudioWorker processes `AudioCmd::Start` when `canceled` is already set
\* (caught either before or via the SeqCst Dekker fence before `backend.open`).
AudioStartCanceledBeforeOpen ==
    /\ audioState = "cmd_start"
    /\ canceled
    /\ DekkerCancelGate
    /\ audioState' = "closed_pending"
    /\ activeGate' = FALSE
    /\ streamOpen' = FALSE
    /\ permitCount' = permitCount - 1
    /\ receiptPending' = "canceled"
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, startedPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* AudioWorker opens CoreAudio stream (`CoreAudioCapture::open(permit, ...)`).
AudioOpenStream ==
    /\ audioState = "cmd_start"
    /\ (~canceled \/ ~DekkerCancelGate)
    /\ streamOpen' = TRUE
    /\ activeGate' = ~(stopQueued /\ GateBeforeStop)
    /\ audioState' = "open"
    /\ startedPending' = ~canceled
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, permitCount,
                   receiptPending, enginePending, micCapable,
                   sampleOutsideWindow>>

\* AudioWorker fails to open microphone or resampler and revokes the linear permit.
AudioStartFailed ==
    /\ audioState = "cmd_start"
    /\ audioState' = "closed_pending"
    /\ activeGate' = FALSE
    /\ streamOpen' = FALSE
    /\ permitCount' = permitCount - 1
    /\ receiptPending' = "start_failed"
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, startedPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* A Stop that wins before backend.open returns the permit without opening.
AudioStoppedBeforeOpen ==
    /\ stopQueued
    /\ ~canceled
    /\ audioState = "cmd_start"
    /\ audioState' = "closed_pending"
    /\ activeGate' = FALSE
    /\ streamOpen' = FALSE
    /\ permitCount' = permitCount - 1
    /\ receiptPending' = "audio_terminated"
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, startedPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* User presses Stop while microphone is still opening (`queue_stop_during_start`).
UserQueueStopDuringStart ==
    /\ phase = "starting"
    /\ ~stopQueued
    /\ stopQueued' = TRUE
    /\ activeGate' = IF GateBeforeStop THEN FALSE ELSE activeGate
    /\ UNCHANGED <<phase, userAuthorized, canceled, awaitingAudio,
                   awaitingEngine, permitCount, audioState, streamOpen,
                   startedPending, receiptPending, enginePending,
                   micCapable, sampleOutsideWindow>>

\* Controller observes Ready, or Started when Stop is already queued.
ControllerReceiveStarted ==
    /\ startedPending
    /\ startedPending' = FALSE
    /\ IF phase = "starting" /\ ~canceled THEN
           IF stopQueued THEN
               /\ phase' = "transcribing"
               /\ stopQueued' = FALSE
               /\ awaitingEngine' = TRUE
               /\ activeGate' = IF GateBeforeStop THEN FALSE ELSE activeGate
               /\ audioState' = IF audioState = "open" THEN "finalizing" ELSE audioState
           ELSE
               /\ phase' = "recording"
               /\ UNCHANGED <<stopQueued, awaitingEngine, activeGate, audioState>>
       ELSE
           UNCHANGED <<phase, stopQueued, awaitingEngine, activeGate, audioState>>
    /\ UNCHANGED <<userAuthorized, canceled, awaitingAudio, permitCount,
                   streamOpen, receiptPending, enginePending, micCapable,
                   sampleOutsideWindow>>

\* User presses Stop during `recording`: flips `activeGate = FALSE` synchronously,
\* enters `transcribing`, and sends `AudioCmd::Stop`.
UserStop ==
    /\ phase = "recording"
    /\ phase' = "transcribing"
    /\ awaitingEngine' = TRUE
    /\ activeGate' = IF GateBeforeStop THEN FALSE ELSE activeGate
    /\ audioState' = IF audioState = "open" THEN "finalizing" ELSE audioState
    /\ UNCHANGED <<userAuthorized, stopQueued, canceled, awaitingAudio,
                   permitCount, streamOpen, startedPending, receiptPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* AudioWorker hits `MAX_RECORDING_SECONDS` (120 s cap) and auto-finalizes cleanly.
AudioAutoFinalize ==
    /\ audioState = "open"
    /\ phase = "recording"
    /\ ~canceled
    /\ activeGate' = FALSE
    /\ audioState' = "finalizing"
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, permitCount, streamOpen,
                   startedPending, receiptPending, enginePending,
                   micCapable, sampleOutsideWindow>>

\* AudioWorker flushes SPSC + FIR tail and sends `EngineCmd::StopTail` BEFORE
\* closing CoreAudio (so ~18 ms CoreAudio teardown stays off Stop-to-paste).
AudioFinalizeSendStopTail ==
    /\ audioState = "finalizing"
    /\ streamOpen
    /\ ~canceled
    /\ ~enginePending
    /\ activeGate' = FALSE
    /\ enginePending' = TRUE
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, permitCount, audioState,
                   streamOpen, startedPending, receiptPending, micCapable,
                   sampleOutsideWindow>>

\* AudioWorker drops `cpal::Stream` (`LiveStream::close()`) off the critical path
\* and emits `AudioEvent::StreamClosed { receipt }`.
AudioCloseAfterStopTail ==
    /\ audioState = "finalizing"
    /\ streamOpen
    /\ enginePending
    /\ streamOpen' = FALSE
    /\ activeGate' = FALSE
    /\ permitCount' = permitCount - 1
    /\ audioState' = "closed_pending"
    /\ receiptPending' = "stream_closed"
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, startedPending,
                   enginePending, micCapable, sampleOutsideWindow>>

\* AudioWorker terminates with silence or stream error: drops stream first,
\* sends `DiscardSession` (no `StopTail`), and emits receipt.
AudioTerminateSilenceOrError ==
    /\ audioState \in {"open", "finalizing"}
    /\ streamOpen
    /\ ~enginePending
    /\ ~canceled
    /\ streamOpen' = FALSE
    /\ activeGate' = FALSE
    /\ permitCount' = permitCount - 1
    /\ audioState' = "closed_pending"
    /\ receiptPending' = "audio_terminated"
    /\ startedPending' = FALSE
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, enginePending,
                   micCapable, sampleOutsideWindow>>

\* User presses Escape / Cancel (`Coordinator::cancel`): sets monotonic `canceled = TRUE`
\* and `activeGate = FALSE` synchronously, preserving `awaitingAudio` during `transcribing`.
UserCancel ==
    /\ phase \in {"starting", "recording", "transcribing"}
    /\ canceled' = TRUE
    /\ activeGate' = FALSE
    /\ phase' = "canceling"
    /\ awaitingAudio' = IF phase = "transcribing" /\ ~WaitStreamCloseOnCancel
                        THEN FALSE ELSE awaitingAudio
    /\ awaitingEngine' = TRUE
    /\ enginePending' = TRUE
    /\ stopQueued' = FALSE
    /\ UNCHANGED <<userAuthorized, permitCount, audioState, streamOpen,
                   startedPending, receiptPending, micCapable,
                   sampleOutsideWindow>>

\* AudioWorker observes `canceled` or `AudioCmd::Cancel`, drops `cpal::Stream` first,
\* retires the linear permit, and emits `AudioEvent::Canceled { receipt }`.
AudioCancelClose ==
    /\ canceled
    /\ audioState \in {"open", "finalizing"}
    /\ streamOpen
    /\ streamOpen' = FALSE
    /\ activeGate' = FALSE
    /\ permitCount' = permitCount - 1
    /\ audioState' = "closed_pending"
    /\ receiptPending' = "canceled"
    /\ startedPending' = FALSE
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, enginePending,
                   micCapable, sampleOutsideWindow>>

\* Controller receives any terminal `AudioEvent` carrying `StreamClosedReceipt`.
ControllerReceiveAudioReceipt ==
    /\ receiptPending # "none"
    /\ receiptPending' = "none"
    /\ audioState' = "idle"
    /\ CASE receiptPending = "start_failed" ->
           IF phase = "starting" THEN
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
           ELSE IF phase = "canceling" THEN
               IF ~awaitingEngine THEN
                   /\ phase' = "idle"
                   /\ userAuthorized' = FALSE
                   /\ stopQueued' = FALSE
                   /\ canceled' = FALSE
                   /\ awaitingAudio' = FALSE
                   /\ awaitingEngine' = FALSE
                   /\ startedPending' = FALSE
               ELSE
                   /\ awaitingAudio' = FALSE
                   /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                                  awaitingEngine, startedPending>>
           ELSE
               UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                           awaitingAudio, awaitingEngine, startedPending>>
       [] receiptPending = "stream_closed" ->
           IF phase = "transcribing" THEN
               /\ awaitingAudio' = FALSE
               /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                              awaitingEngine, startedPending>>
           ELSE IF phase = "closing_audio" THEN
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
           ELSE IF phase = "canceling" THEN
               IF ~awaitingEngine THEN
                   /\ phase' = "idle"
                   /\ userAuthorized' = FALSE
                   /\ stopQueued' = FALSE
                   /\ canceled' = FALSE
                   /\ awaitingAudio' = FALSE
                   /\ awaitingEngine' = FALSE
                   /\ startedPending' = FALSE
               ELSE
                   /\ awaitingAudio' = FALSE
                   /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                                  awaitingEngine, startedPending>>
           ELSE IF phase \in {"starting", "recording"} THEN
               /\ phase' = "transcribing"
               /\ stopQueued' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = TRUE
               /\ UNCHANGED <<userAuthorized, canceled, startedPending>>
           ELSE
               UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                           awaitingAudio, awaitingEngine, startedPending>>
       [] receiptPending = "audio_terminated" ->
           IF phase \in {"starting", "recording", "transcribing", "closing_audio"} THEN
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
           ELSE IF phase = "canceling" THEN
               IF ~awaitingEngine THEN
                   /\ phase' = "idle"
                   /\ userAuthorized' = FALSE
                   /\ stopQueued' = FALSE
                   /\ canceled' = FALSE
                   /\ awaitingAudio' = FALSE
                   /\ awaitingEngine' = FALSE
                   /\ startedPending' = FALSE
               ELSE
                   /\ awaitingAudio' = FALSE
                   /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                                  awaitingEngine, startedPending>>
           ELSE
               UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                           awaitingAudio, awaitingEngine, startedPending>>
       [] receiptPending = "canceled" ->
           IF phase = "canceling" THEN
               IF ~awaitingEngine THEN
                   /\ phase' = "idle"
                   /\ userAuthorized' = FALSE
                   /\ stopQueued' = FALSE
                   /\ canceled' = FALSE
                   /\ awaitingAudio' = FALSE
                   /\ awaitingEngine' = FALSE
                   /\ startedPending' = FALSE
               ELSE
                   /\ awaitingAudio' = FALSE
                   /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                                  awaitingEngine, startedPending>>
           ELSE IF phase = "closing_audio" THEN
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
           ELSE
               UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                           awaitingAudio, awaitingEngine, startedPending>>
    /\ UNCHANGED <<permitCount, streamOpen, activeGate, enginePending,
                   micCapable, sampleOutsideWindow>>

\* Controller processes `EngineEvent::Delivered`, `SessionCanceled`, or `SessionFailed`.
ControllerReceiveEngineFinished ==
    /\ enginePending
    /\ phase \in {"recording", "transcribing", "canceling"}
    /\ enginePending' = FALSE
    /\ IF phase = "transcribing" THEN
           IF awaitingAudio /\ WaitStreamCloseBeforeIdle THEN
               /\ phase' = "closing_audio"
               /\ awaitingEngine' = FALSE
               /\ UNCHANGED <<userAuthorized, stopQueued, canceled,
                              awaitingAudio, startedPending>>
           ELSE
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
       ELSE IF phase = "recording" THEN
           /\ phase' = "closing_audio"
           /\ awaitingEngine' = FALSE
           /\ UNCHANGED <<userAuthorized, stopQueued, canceled,
                          awaitingAudio, startedPending>>
       ELSE
           \* phase = "canceling"
           IF ~awaitingAudio THEN
               /\ phase' = "idle"
               /\ userAuthorized' = FALSE
               /\ stopQueued' = FALSE
               /\ canceled' = FALSE
               /\ awaitingAudio' = FALSE
               /\ awaitingEngine' = FALSE
               /\ startedPending' = FALSE
           ELSE
               /\ awaitingEngine' = FALSE
               /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                              awaitingAudio, startedPending>>
    /\ UNCHANGED <<permitCount, audioState, streamOpen, activeGate,
                   receiptPending, micCapable, sampleOutsideWindow>>

\* CoreAudio real-time callback fires whenever `streamOpen` is TRUE.
\* Accepts samples into SPSC only if `activeGate` is TRUE and (under Dekker gating) `~canceled`.
RtAudioCallback ==
    /\ streamOpen
    /\ LET accepted == activeGate /\ (~canceled \/ ~DekkerCancelGate)
           inWindow == phase \in {"starting", "recording"} /\ userAuthorized /\ ~canceled /\ ~stopQueued
       IN sampleOutsideWindow' = (sampleOutsideWindow \/ (accepted /\ ~inWindow))
    /\ UNCHANGED <<phase, userAuthorized, stopQueued, canceled,
                   awaitingAudio, awaitingEngine, permitCount, audioState,
                   streamOpen, activeGate, startedPending, receiptPending,
                   enginePending, micCapable>>

\* Daemon quits (`AudioWorker::shutdown`): freezes gate, closes any active stream, joins worker.
Shutdown ==
    /\ AllowShutdown
    /\ phase # "shutdown"
    /\ phase' = "shutdown"
    /\ userAuthorized' = FALSE
    /\ stopQueued' = FALSE
    /\ canceled' = FALSE
    /\ awaitingAudio' = FALSE
    /\ awaitingEngine' = FALSE
    /\ permitCount' = 0
    /\ audioState' = "idle"
    /\ streamOpen' = FALSE
    /\ activeGate' = FALSE
    /\ startedPending' = FALSE
    /\ receiptPending' = "none"
    /\ enginePending' = FALSE
    /\ UNCHANGED <<micCapable, sampleOutsideWindow>>

\* In deadlock-freedom mode (`AllowShutdown = FALSE`), idle is the only permissible
\* quiescent state; every active session state must have a forward progress action.
IdleQuiescent ==
    /\ ~AllowShutdown
    /\ phase = "idle"
    /\ UNCHANGED vars

Next ==
    \/ UserStart
    \/ SpontaneousStart
    \/ DuplicateOpenWithoutPermit
    \/ AudioStartCanceledBeforeOpen
    \/ AudioOpenStream
    \/ AudioStartFailed
    \/ AudioStoppedBeforeOpen
    \/ UserQueueStopDuringStart
    \/ ControllerReceiveStarted
    \/ UserStop
    \/ AudioAutoFinalize
    \/ AudioFinalizeSendStopTail
    \/ AudioCloseAfterStopTail
    \/ AudioTerminateSilenceOrError
    \/ UserCancel
    \/ AudioCancelClose
    \/ ControllerReceiveAudioReceipt
    \/ ControllerReceiveEngineFinished
    \/ RtAudioCallback
    \/ Shutdown
    \/ IdleQuiescent

TypeOK ==
    /\ phase \in {"idle", "starting", "recording", "transcribing",
                  "closing_audio", "canceling", "shutdown"}
    /\ userAuthorized \in BOOLEAN
    /\ stopQueued \in BOOLEAN
    /\ canceled \in BOOLEAN
    /\ awaitingAudio \in BOOLEAN
    /\ awaitingEngine \in BOOLEAN
    /\ permitCount \in 0..2
    /\ audioState \in {"idle", "cmd_start", "open", "finalizing", "closed_pending"}
    /\ streamOpen \in BOOLEAN
    /\ activeGate \in BOOLEAN
    /\ startedPending \in BOOLEAN
    /\ receiptPending \in {"none", "stream_closed", "start_failed",
                           "audio_terminated", "canceled"}
    /\ enginePending \in BOOLEAN
    /\ micCapable \subseteq Processes
    /\ sampleOutsideWindow \in BOOLEAN

IdleMeansMicClosed ==
    phase = "idle" => ~streamOpen /\ ~activeGate /\ permitCount = 0 /\ ~awaitingAudio

ShutdownMeansMicClosed ==
    phase = "shutdown" => ~streamOpen /\ ~activeGate /\ permitCount = 0

NoSpontaneousRecording ==
    (streamOpen \/ activeGate \/ permitCount > 0) => userAuthorized

NoSamplesOutsideWindow ==
    ~sampleOutsideWindow

StreamOpenOnlyInWindow ==
    streamOpen =>
        /\ phase \in {"starting", "recording", "transcribing", "closing_audio", "canceling"}
        /\ userAuthorized

SinglePermitConservation ==
    permitCount <= 1 /\ (streamOpen => permitCount = 1)

NonCaptureProcessesHaveNoMic ==
    micCapable = {"controller"}

Spec == Init /\ [][Next]_vars
=============================================================================
