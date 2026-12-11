import CaptureProof.Model

/-!
# Unbounded Safety & Trace Theorems for Nemo Microphone Capture

Proves by structural induction over arbitrary-length execution traces and unbounded
session IDs (`Nat`) — with zero `sorry` and zero custom axioms — that:
1. `idle_implies_mic_closed`: Idle states NEVER have an open mic, open RT gate, or live permit.
2. `shutdown_implies_mic_closed`: Shutdown states NEVER have an open mic, open RT gate, or permit.
3. `zero_samples_ever_accepted_outside_window`: ZERO samples are ever accepted outside an
   explicitly user-authorized, non-canceled `starting`/`recording` window.
4. `no_spontaneous_recording`: Any open stream, open RT gate, or live permit requires `userAuthorized = true`.
5. `stream_open_implies_active_authorized_session`: Any open stream belongs to a live,
   user-authorized non-idle session with matching session ID.
6. `single_permit_conservation`: At most one linear `RecordingPermit` exists at any instant,
   and any open stream holds that exact permit.
7. `monotonic_session_ids`: Session IDs never decrease across arbitrary-length traces.
8. `recording_requires_explicit_user_start_in_trace`: Any trace reaching an open stream or
   any recorded sample MUST contain an explicit `Action.userStart` event.
9. `non_capture_processes_never_have_mic`: Neither `nemo-engine` nor `download-worker`
   ever possesses `device-microphone` capability.
-/

namespace CaptureProof

/-- Strong inductive invariant coupling controller, audio worker, linear permit, and RT gate. -/
structure SafeState (s : State) : Prop where
  zeroOutside : s.samplesAcceptedOutsideWindow = 0
  canceledIffCanceling : s.canceled = true ↔ s.phase = .canceling
  idleOrShutdownUser : (s.phase = .idle ∨ s.phase = .shutdown) → s.userAuthorized = false
  idleOrShutdownAudio : (s.phase = .idle ∨ s.phase = .shutdown) → s.audioState = .idle
  idleOrShutdownAwaitingEngine : (s.phase = .idle ∨ s.phase = .shutdown) → s.awaitingEngine = false
  idleOrShutdownStarted : (s.phase = .idle ∨ s.phase = .shutdown) → s.startedPending = false
  idleOrShutdownSession : (s.phase = .idle ∨ s.phase = .shutdown) → s.activeSessionId = none
  activeAuthorized : (s.phase ≠ .idle ∧ s.phase ≠ .shutdown) → s.userAuthorized = true
  activeHasSession : (s.phase ≠ .idle ∧ s.phase ≠ .shutdown) → s.activeSessionId.isSome = true
  permitOfAudio : s.permitCount = match s.audioState with
    | .idle | .closedPending => 0
    | .cmdStart | .openStream | .finalizing => 1
  streamOpenIff : s.streamOpen = true ↔ (s.audioState = .openStream ∨ s.audioState = .finalizing)
  streamSessionOfOpen : s.streamSessionId = if s.streamOpen then s.activeSessionId else none
  awaitingAudioIff : s.awaitingAudio = true ↔ s.audioState ≠ .idle
  receiptPendingIff : s.receiptPending ≠ .none ↔ s.audioState = .closedPending
  cmdStartPhase : s.audioState = .cmdStart → (s.phase = .starting ∨ s.phase = .canceling)
  cmdStartNoStarted : s.audioState = .cmdStart → s.startedPending = false
  cmdStartUncanceledNoEngine : (s.audioState = .cmdStart ∧ s.canceled = false) → s.enginePending = false
  enginePendingClosesGate : s.enginePending = true → s.activeGate = false
  gateRequiresOpen : s.activeGate = true → s.audioState = .openStream
  gateImpliesWindow : s.activeGate = true →
    (s.phase = .starting ∨ s.phase = .recording) ∧ s.userAuthorized = true ∧ s.canceled = false ∧ s.stopQueued = false

private theorem audioState_idle_of_awaitingAudio_false {s : State} (hs : SafeState s)
    (h : s.awaitingAudio = false) : s.audioState = .idle := by
  cases ha : s.audioState with
  | idle => rfl
  | cmdStart | openStream | finalizing | closedPending =>
    have := hs.awaitingAudioIff.mpr (by simp [ha])
    simp [h] at this

private theorem receiptPending_none_of_audio_ne_closedPending {s : State} (hs : SafeState s)
    (h : s.audioState ≠ .closedPending) : s.receiptPending = .none := by
  cases hr : s.receiptPending with
  | none => rfl
  | streamClosed | startFailed | audioTerminated | canceled =>
    exact False.elim (h (hs.receiptPendingIff.mp (by simp [hr])))

private theorem audioState_closedPending_of_receipt {s : State} (hs : SafeState s)
    (h : s.receiptPending ≠ .none) : s.audioState = .closedPending :=
  hs.receiptPendingIff.mp h

private theorem activeGate_false_of_audio_ne_open {s : State} (hs : SafeState s)
    (h : s.audioState ≠ .openStream) : s.activeGate = false := by
  cases hg : s.activeGate with
  | false => rfl
  | true => exact False.elim (h (hs.gateRequiresOpen hg))

private theorem streamOpen_false_of_closedPending {s : State} (hs : SafeState s)
    (h : s.audioState = .closedPending) : s.streamOpen = false := by
  cases ho : s.streamOpen with
  | false => rfl
  | true =>
    have := hs.streamOpenIff.mp ho
    simp [h] at this

private theorem streamOpen_false_of_idle {s : State} (hs : SafeState s)
    (h : s.audioState = .idle) : s.streamOpen = false := by
  cases ho : s.streamOpen with
  | false => rfl
  | true =>
    have := hs.streamOpenIff.mp ho
    simp [h] at this

private theorem toIdle_safe_from_audio_idle {s : State} (hs : SafeState s)
    (ha : s.audioState = .idle) (engineIdle : Bool) :
    SafeState (toIdle s false engineIdle) := by
  have hperm : s.permitCount = 0 := by simpa [ha] using hs.permitOfAudio
  have hopen : s.streamOpen = false := streamOpen_false_of_idle hs ha
  have hgate : s.activeGate = false := activeGate_false_of_audio_ne_open hs (by simp [ha])
  have hrec : s.receiptPending = .none :=
    receiptPending_none_of_audio_ne_closedPending hs (by simp [ha])
  have hss : s.streamSessionId = none := by simpa [hopen] using hs.streamSessionOfOpen
  refine {
    zeroOutside := hs.zeroOutside
    canceledIffCanceling := by simp [toIdle]
    idleOrShutdownUser := by simp [toIdle]
    idleOrShutdownAudio := by simp [toIdle, ha]
    idleOrShutdownAwaitingEngine := by simp [toIdle]
    idleOrShutdownStarted := by simp [toIdle]
    idleOrShutdownSession := by simp [toIdle]
    activeAuthorized := by simp [toIdle]
    activeHasSession := by simp [toIdle]
    permitOfAudio := by simp [toIdle, ha, hperm]
    streamOpenIff := by simp [toIdle, ha, hopen]
    streamSessionOfOpen := by simp [toIdle, hopen, hss]
    awaitingAudioIff := by simp [toIdle, ha]
    receiptPendingIff := by simp [toIdle, ha, hrec]
    cmdStartPhase := by simp [toIdle, ha]
    cmdStartNoStarted := by simp [toIdle, ha]
    cmdStartUncanceledNoEngine := by simp [toIdle, ha]
    enginePendingClosesGate := by simp [toIdle, hgate]
    gateRequiresOpen := by simp [toIdle, hgate]
    gateImpliesWindow := by simp [toIdle, hgate]
  }

private theorem toIdle_safe_from_closedPending {s : State} (hs : SafeState s)
    (ha : s.audioState = .closedPending) (engineIdle : Bool) :
    SafeState (toIdle s true engineIdle) := by
  have hperm : s.permitCount = 0 := by simpa [ha] using hs.permitOfAudio
  have hopen : s.streamOpen = false := streamOpen_false_of_closedPending hs ha
  have hgate : s.activeGate = false := activeGate_false_of_audio_ne_open hs (by simp [ha])
  have hss : s.streamSessionId = none := by simpa [hopen] using hs.streamSessionOfOpen
  refine {
    zeroOutside := hs.zeroOutside
    canceledIffCanceling := by simp [toIdle]
    idleOrShutdownUser := by simp [toIdle]
    idleOrShutdownAudio := by simp [toIdle]
    idleOrShutdownAwaitingEngine := by simp [toIdle]
    idleOrShutdownStarted := by simp [toIdle]
    idleOrShutdownSession := by simp [toIdle]
    activeAuthorized := by simp [toIdle]
    activeHasSession := by simp [toIdle]
    permitOfAudio := by simp [toIdle, hperm]
    streamOpenIff := by simp [toIdle, hopen]
    streamSessionOfOpen := by simp [toIdle, hopen, hss]
    awaitingAudioIff := by simp [toIdle]
    receiptPendingIff := by simp [toIdle]
    cmdStartPhase := by simp [toIdle]
    cmdStartNoStarted := by simp [toIdle]
    cmdStartUncanceledNoEngine := by simp [toIdle]
    enginePendingClosesGate := by simp [toIdle, hgate]
    gateRequiresOpen := by simp [toIdle, hgate]
    gateImpliesWindow := by simp [toIdle, hgate]
  }

private theorem clearAudioReceipt_safe {s : State} (hs : SafeState s)
    (hrec : s.receiptPending ≠ .none)
    (hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown) :
    SafeState { s with receiptPending := .none, audioState := .idle, awaitingAudio := false } := by
  have ha : s.audioState = .closedPending := audioState_closedPending_of_receipt hs hrec
  have hperm : s.permitCount = 0 := by simpa [ha] using hs.permitOfAudio
  have hopen : s.streamOpen = false := streamOpen_false_of_closedPending hs ha
  have hgate : s.activeGate = false := activeGate_false_of_audio_ne_open hs (by simp [ha])
  have hss : s.streamSessionId = none := by simpa [hopen] using hs.streamSessionOfOpen
  refine {
    zeroOutside := hs.zeroOutside
    canceledIffCanceling := hs.canceledIffCanceling
    idleOrShutdownUser := fun h => by
      rcases h with h | h
      · exact False.elim (hne.1 h)
      · exact False.elim (hne.2 h)
    idleOrShutdownAudio := by simp
    idleOrShutdownAwaitingEngine := fun h => by
      rcases h with h | h
      · exact False.elim (hne.1 h)
      · exact False.elim (hne.2 h)
    idleOrShutdownStarted := fun h => by
      rcases h with h | h
      · exact False.elim (hne.1 h)
      · exact False.elim (hne.2 h)
    idleOrShutdownSession := fun h => by
      rcases h with h | h
      · exact False.elim (hne.1 h)
      · exact False.elim (hne.2 h)
    activeAuthorized := hs.activeAuthorized
    activeHasSession := hs.activeHasSession
    permitOfAudio := by simp [hperm]
    streamOpenIff := by simp [hopen]
    streamSessionOfOpen := by simp [hopen, hss]
    awaitingAudioIff := by simp
    receiptPendingIff := by simp
    cmdStartPhase := by simp
    cmdStartNoStarted := by simp
    cmdStartUncanceledNoEngine := by simp
    enginePendingClosesGate := by simp [hgate]
    gateRequiresOpen := by simp [hgate]
    gateImpliesWindow := by simp [hgate]
  }

theorem init_safe : SafeState init := {
  zeroOutside := rfl
  canceledIffCanceling := by simp [init]
  idleOrShutdownUser := by simp [init]
  idleOrShutdownAudio := by simp [init]
  idleOrShutdownAwaitingEngine := by simp [init]
  idleOrShutdownStarted := by simp [init]
  idleOrShutdownSession := by simp [init]
  activeAuthorized := by simp [init]
  activeHasSession := by simp [init]
  permitOfAudio := by simp [init]
  streamOpenIff := by simp [init]
  streamSessionOfOpen := by simp [init]
  awaitingAudioIff := by simp [init]
  receiptPendingIff := by simp [init]
  cmdStartPhase := by simp [init]
  cmdStartNoStarted := by simp [init]
  cmdStartUncanceledNoEngine := by simp [init]
  enginePendingClosesGate := by simp [init]
  gateRequiresOpen := by simp [init]
  gateImpliesWindow := by simp [init]
}

theorem step_preserves_safe {s : State} {a : Action} {s' : State}
    (hs : SafeState s) (hstep : Step s a s') : SafeState s' := by
  cases hstep with
  | userStart hphase haudio hrec hstart heng =>
    have hperm : s.permitCount = 0 := by simpa [haudio] using hs.permitOfAudio
    have hopen : s.streamOpen = false := streamOpen_false_of_idle hs haudio
    have hgate : s.activeGate = false := activeGate_false_of_audio_ne_open hs (by simp [haudio])
    have hss : s.streamSessionId = none := by simpa [hopen] using hs.streamSessionOfOpen
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp
      activeHasSession := by simp
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp [hopen]
      streamSessionOfOpen := by simp [hopen, hss]
      awaitingAudioIff := by simp
      receiptPendingIff := by simp [hrec]
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp [hstart]
      cmdStartUncanceledNoEngine := by simp [heng]
      enginePendingClosesGate := by simp [hgate]
      gateRequiresOpen := by simp [hgate]
      gateImpliesWindow := by simp [hgate]
    }
  | audioStartCanceledBeforeOpen haudio hcan =>
    have hperm : s.permitCount = 1 := by simpa [haudio] using hs.permitOfAudio
    have hphase : s.phase = .canceling := hs.canceledIffCanceling.mp hcan
    have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [haudio])
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := by simp [hphase]
      idleOrShutdownAudio := by simp [hphase]
      idleOrShutdownAwaitingEngine := by simp [hphase]
      idleOrShutdownStarted := by simp [hphase]
      idleOrShutdownSession := by simp [hphase]
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | audioOpenStream haudio hcan =>
    have hperm : s.permitCount = 1 := by simpa [haudio] using hs.permitOfAudio
    have hrec : s.receiptPending = .none :=
      receiptPending_none_of_audio_ne_closedPending hs (by simp [haudio])
    have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [haudio])
    have heng : s.enginePending = false := hs.cmdStartUncanceledNoEngine ⟨haudio, hcan⟩
    have hphase : s.phase = .starting := by
      rcases hs.cmdStartPhase haudio with hp | hp
      · exact hp
      · have := hs.canceledIffCanceling.mpr hp
        simp [hcan] at this
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := by simp [hphase]
      idleOrShutdownAudio := by simp [hphase]
      idleOrShutdownAwaitingEngine := by simp [hphase]
      idleOrShutdownStarted := by simp [hphase]
      idleOrShutdownSession := by simp [hphase]
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp [hrec]
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp [heng]
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp [hphase, hauth, hcan]
    }
  | audioStartFailed haudio =>
    have hperm : s.permitCount = 1 := by simpa [haudio] using hs.permitOfAudio
    have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [haudio])
    have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
      rcases hs.cmdStartPhase haudio with hp | hp <;> simp [hp]
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := fun h => by
        rcases h with h | h
        · exact False.elim (hne.1 h)
        · exact False.elim (hne.2 h)
      idleOrShutdownAudio := fun h => by
        rcases h with h | h
        · exact False.elim (hne.1 h)
        · exact False.elim (hne.2 h)
      idleOrShutdownAwaitingEngine := fun h => by
        rcases h with h | h
        · exact False.elim (hne.1 h)
        · exact False.elim (hne.2 h)
      idleOrShutdownStarted := fun h => by
        rcases h with h | h
        · exact False.elim (hne.1 h)
        · exact False.elim (hne.2 h)
      idleOrShutdownSession := fun h => by
        rcases h with h | h
        · exact False.elim (hne.1 h)
        · exact False.elim (hne.2 h)
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by split <;> simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | userQueueStopDuringStart _ _ =>
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := hs.idleOrShutdownUser
      idleOrShutdownAudio := hs.idleOrShutdownAudio
      idleOrShutdownAwaitingEngine := hs.idleOrShutdownAwaitingEngine
      idleOrShutdownStarted := hs.idleOrShutdownStarted
      idleOrShutdownSession := hs.idleOrShutdownSession
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := hs.cmdStartPhase
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := hs.cmdStartUncanceledNoEngine
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | controllerReceiveStartedNormal hstart hphase hcan hstop =>
    have hnotcmd : s.audioState ≠ .cmdStart := fun hc => by
      have := hs.cmdStartNoStarted hc
      simp [hstart] at this
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession ⟨by simp [hphase], by simp [hphase]⟩
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp [hcan]
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp [hauth]
      activeHasSession := by simp [hsid]
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := fun hc => False.elim (hnotcmd hc)
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := fun ⟨hc, _⟩ => False.elim (hnotcmd hc)
      enginePendingClosesGate := hs.enginePendingClosesGate
      gateRequiresOpen := hs.gateRequiresOpen
      gateImpliesWindow := fun _ => ⟨Or.inr rfl, hauth, hcan, hstop⟩
    }
  | controllerReceiveStartedQueuedStop hstart hphase hcan _ =>
    have hnotcmd : s.audioState ≠ .cmdStart := fun hc => by
      have := hs.cmdStartNoStarted hc
      simp [hstart] at this
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession ⟨by simp [hphase], by simp [hphase]⟩
    cases ha : s.audioState with
    | idle | finalizing | closedPending =>
      exact {
        zeroOutside := hs.zeroOutside
        canceledIffCanceling := by simp [hcan]
        idleOrShutdownUser := by simp
        idleOrShutdownAudio := by simp
        idleOrShutdownAwaitingEngine := by simp
        idleOrShutdownStarted := by simp
        idleOrShutdownSession := by simp
        activeAuthorized := by simp [hauth]
        activeHasSession := by simp [hsid]
        permitOfAudio := by simpa [ha] using hs.permitOfAudio
        streamOpenIff := by simpa [ha] using hs.streamOpenIff
        streamSessionOfOpen := hs.streamSessionOfOpen
        awaitingAudioIff := by simpa [ha] using hs.awaitingAudioIff
        receiptPendingIff := by simpa [ha] using hs.receiptPendingIff
        cmdStartPhase := by simp
        cmdStartNoStarted := by simp
        cmdStartUncanceledNoEngine := by simp
        enginePendingClosesGate := by simp
        gateRequiresOpen := by simp
        gateImpliesWindow := by simp
      }
    | cmdStart => exact False.elim (hnotcmd ha)
    | openStream =>
      have hperm : s.permitCount = 1 := by simpa [ha] using hs.permitOfAudio
      have hopen : s.streamOpen = true := hs.streamOpenIff.mpr (Or.inl ha)
      have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [ha])
      have hrec : s.receiptPending = .none :=
        receiptPending_none_of_audio_ne_closedPending hs (by simp [ha])
      exact {
        zeroOutside := hs.zeroOutside
        canceledIffCanceling := by simp [hcan]
        idleOrShutdownUser := by simp
        idleOrShutdownAudio := by simp
        idleOrShutdownAwaitingEngine := by simp
        idleOrShutdownStarted := by simp
        idleOrShutdownSession := by simp
        activeAuthorized := by simp [hauth]
        activeHasSession := by simp [hsid]
        permitOfAudio := by simp [hperm]
        streamOpenIff := by simp [hopen]
        streamSessionOfOpen := hs.streamSessionOfOpen
        awaitingAudioIff := by simp [hawait]
        receiptPendingIff := by simp [hrec]
        cmdStartPhase := by simp
        cmdStartNoStarted := by simp
        cmdStartUncanceledNoEngine := by simp
        enginePendingClosesGate := by simp
        gateRequiresOpen := by simp
        gateImpliesWindow := by simp
      }
  | controllerReceiveStartedIgnored _ _ =>
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := hs.idleOrShutdownUser
      idleOrShutdownAudio := hs.idleOrShutdownAudio
      idleOrShutdownAwaitingEngine := hs.idleOrShutdownAwaitingEngine
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := hs.idleOrShutdownSession
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := hs.cmdStartPhase
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := hs.cmdStartUncanceledNoEngine
      enginePendingClosesGate := hs.enginePendingClosesGate
      gateRequiresOpen := hs.gateRequiresOpen
      gateImpliesWindow := hs.gateImpliesWindow
    }
  | userStop hphase =>
    have hnotcmd : s.audioState ≠ .cmdStart := fun hc => by
      rcases hs.cmdStartPhase hc with hp | hp <;> simp [hphase] at hp
    have hcan : s.canceled = false := by
      cases hc : s.canceled with
      | false => rfl
      | true =>
        have := hs.canceledIffCanceling.mp hc
        simp [hphase] at this
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession ⟨by simp [hphase], by simp [hphase]⟩
    cases ha : s.audioState with
    | idle | finalizing | closedPending =>
      exact {
        zeroOutside := hs.zeroOutside
        canceledIffCanceling := by simp [hcan]
        idleOrShutdownUser := by simp
        idleOrShutdownAudio := by simp
        idleOrShutdownAwaitingEngine := by simp
        idleOrShutdownStarted := by simp
        idleOrShutdownSession := by simp
        activeAuthorized := by simp [hauth]
        activeHasSession := by simp [hsid]
        permitOfAudio := by simpa [ha] using hs.permitOfAudio
        streamOpenIff := by simpa [ha] using hs.streamOpenIff
        streamSessionOfOpen := hs.streamSessionOfOpen
        awaitingAudioIff := by simpa [ha] using hs.awaitingAudioIff
        receiptPendingIff := by simpa [ha] using hs.receiptPendingIff
        cmdStartPhase := by simp
        cmdStartNoStarted := by simp
        cmdStartUncanceledNoEngine := by simp
        enginePendingClosesGate := by simp
        gateRequiresOpen := by simp
        gateImpliesWindow := by simp
      }
    | cmdStart => exact False.elim (hnotcmd ha)
    | openStream =>
      have hperm : s.permitCount = 1 := by simpa [ha] using hs.permitOfAudio
      have hopen : s.streamOpen = true := hs.streamOpenIff.mpr (Or.inl ha)
      have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [ha])
      have hrec : s.receiptPending = .none :=
        receiptPending_none_of_audio_ne_closedPending hs (by simp [ha])
      exact {
        zeroOutside := hs.zeroOutside
        canceledIffCanceling := by simp [hcan]
        idleOrShutdownUser := by simp
        idleOrShutdownAudio := by simp
        idleOrShutdownAwaitingEngine := by simp
        idleOrShutdownStarted := by simp
        idleOrShutdownSession := by simp
        activeAuthorized := by simp [hauth]
        activeHasSession := by simp [hsid]
        permitOfAudio := by simp [hperm]
        streamOpenIff := by simp [hopen]
        streamSessionOfOpen := hs.streamSessionOfOpen
        awaitingAudioIff := by simp [hawait]
        receiptPendingIff := by simp [hrec]
        cmdStartPhase := by simp
        cmdStartNoStarted := by simp
        cmdStartUncanceledNoEngine := by simp
        enginePendingClosesGate := by simp
        gateRequiresOpen := by simp
        gateImpliesWindow := by simp
      }
  | audioAutoFinalize haudio hphase _ =>
    have hperm : s.permitCount = 1 := by simpa [haudio] using hs.permitOfAudio
    have hopen : s.streamOpen = true := hs.streamOpenIff.mpr (Or.inl haudio)
    have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [haudio])
    have hrec : s.receiptPending = .none :=
      receiptPending_none_of_audio_ne_closedPending hs (by simp [haudio])
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := by simp [hphase]
      idleOrShutdownAudio := by simp [hphase]
      idleOrShutdownAwaitingEngine := by simp [hphase]
      idleOrShutdownStarted := by simp [hphase]
      idleOrShutdownSession := by simp [hphase]
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp [hopen]
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp [hrec]
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | audioFinalizeSendStopTail haudio _ _ _ =>
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := hs.idleOrShutdownUser
      idleOrShutdownAudio := hs.idleOrShutdownAudio
      idleOrShutdownAwaitingEngine := hs.idleOrShutdownAwaitingEngine
      idleOrShutdownStarted := hs.idleOrShutdownStarted
      idleOrShutdownSession := hs.idleOrShutdownSession
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := hs.cmdStartPhase
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := by simp [haudio]
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | audioCloseAfterStopTail haudio _ _ =>
    have hperm : s.permitCount = 1 := by simpa [haudio] using hs.permitOfAudio
    have hawait : s.awaitingAudio = true := hs.awaitingAudioIff.mpr (by simp [haudio])
    have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
      constructor <;> intro hp <;> { have := hs.idleOrShutdownAudio (by simp [hp]); simp [haudio] at this }
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownAudio := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownAwaitingEngine := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownStarted := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownSession := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | audioTerminateSilenceOrError haudio _ _ _ =>
    have hperm : s.permitCount = 1 := by
      rcases haudio with ha | ha <;> simpa [ha] using hs.permitOfAudio
    have hawait : s.awaitingAudio = true := by
      rcases haudio with ha | ha <;> exact hs.awaitingAudioIff.mpr (by simp [ha])
    have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
      constructor <;> intro hp <;> {
        have := hs.idleOrShutdownAudio (by simp [hp])
        rcases haudio with ha | ha <;> simp [ha] at this
      }
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownAudio := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownAwaitingEngine := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownStarted := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      idleOrShutdownSession := fun h => by rcases h with h | h <;> simp [hne.1, hne.2] at h
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | userCancel hphase =>
    have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
      rcases hphase with hp | hp | hp <;> simp [hp]
    have hauth : s.userAuthorized = true := hs.activeAuthorized hne
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession hne
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp [hauth]
      activeHasSession := by simp [hsid]
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := by simp
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | audioCancelClose hcan haudio _ =>
    have hperm : s.permitCount = 1 := by
      rcases haudio with ha | ha <;> simpa [ha] using hs.permitOfAudio
    have hawait : s.awaitingAudio = true := by
      rcases haudio with ha | ha <;> exact hs.awaitingAudioIff.mpr (by simp [ha])
    have hphase : s.phase = .canceling := hs.canceledIffCanceling.mp hcan
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := by simp [hphase]
      idleOrShutdownAudio := by simp [hphase]
      idleOrShutdownAwaitingEngine := by simp [hphase]
      idleOrShutdownStarted := by simp [hphase]
      idleOrShutdownSession := by simp [hphase]
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp [hawait]
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }
  | recvStartFailedInStarting hrec _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvStartFailedInCancelingDone hrec _ _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvStartFailedInCancelingBusy hrec hphase _ =>
    exact clearAudioReceipt_safe hs (by simp [hrec]) ⟨by simp [hphase], by simp [hphase]⟩
  | recvStreamClosedInTranscribing hrec hphase =>
    exact clearAudioReceipt_safe hs (by simp [hrec]) ⟨by simp [hphase], by simp [hphase]⟩
  | recvStreamClosedInClosingAudio hrec _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvStreamClosedInCancelingDone hrec _ _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvStreamClosedInCancelingBusy hrec hphase _ =>
    exact clearAudioReceipt_safe hs (by simp [hrec]) ⟨by simp [hphase], by simp [hphase]⟩
  | recvStreamClosedAutoFinalize hrec hphase =>
    have ha : s.audioState = .closedPending := audioState_closedPending_of_receipt hs (by simp [hrec])
    have hperm : s.permitCount = 0 := by simpa [ha] using hs.permitOfAudio
    have hopen : s.streamOpen = false := streamOpen_false_of_closedPending hs ha
    have hgate : s.activeGate = false := activeGate_false_of_audio_ne_open hs (by simp [ha])
    have hss : s.streamSessionId = none := by simpa [hopen] using hs.streamSessionOfOpen
    have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
      rcases hphase with hp | hp <;> simp [hp]
    have hcan : s.canceled = false := by
      cases hc : s.canceled with
      | false => rfl
      | true =>
        have := hs.canceledIffCanceling.mp hc
        rcases hphase with hp | hp <;> simp [hp] at this
    have hauth : s.userAuthorized = true := hs.activeAuthorized hne
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession hne
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp [hcan]
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp [hauth]
      activeHasSession := by simp [hsid]
      permitOfAudio := by simp [hperm]
      streamOpenIff := by simp [hopen]
      streamSessionOfOpen := by simp [hopen, hss]
      awaitingAudioIff := by simp
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp [hgate]
      gateRequiresOpen := by simp [hgate]
      gateImpliesWindow := by simp [hgate]
    }
  | recvAudioTerminatedActive hrec _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvAudioTerminatedCancelingDone hrec _ _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvAudioTerminatedCancelingBusy hrec hphase _ =>
    exact clearAudioReceipt_safe hs (by simp [hrec]) ⟨by simp [hphase], by simp [hphase]⟩
  | recvCanceledInCancelingDone hrec _ _ =>
    exact toIdle_safe_from_closedPending hs (audioState_closedPending_of_receipt hs (by simp [hrec])) false
  | recvCanceledInCancelingBusy hrec hphase _ =>
    exact clearAudioReceipt_safe hs (by simp [hrec]) ⟨by simp [hphase], by simp [hphase]⟩
  | recvEngineFinishedTranscribingClosing heng hphase _ =>
    have hnotcmd : s.audioState ≠ .cmdStart := fun hc => by
      rcases hs.cmdStartPhase hc with hp | hp <;> simp [hphase] at hp
    have hcan : s.canceled = false := by
      cases hc : s.canceled with
      | false => rfl
      | true =>
        have := hs.canceledIffCanceling.mp hc
        simp [hphase] at this
    have hgate : s.activeGate = false := hs.enginePendingClosesGate heng
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession ⟨by simp [hphase], by simp [hphase]⟩
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp [hcan]
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp [hauth]
      activeHasSession := by simp [hsid]
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := fun hc => False.elim (hnotcmd hc)
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp [hgate]
      gateImpliesWindow := by simp [hgate]
    }
  | recvEngineFinishedTranscribingIdle _ _ hawait =>
    exact toIdle_safe_from_audio_idle hs (audioState_idle_of_awaitingAudio_false hs hawait) true
  | recvEngineFinishedRecording heng hphase =>
    have hnotcmd : s.audioState ≠ .cmdStart := fun hc => by
      rcases hs.cmdStartPhase hc with hp | hp <;> simp [hphase] at hp
    have hcan : s.canceled = false := by
      cases hc : s.canceled with
      | false => rfl
      | true =>
        have := hs.canceledIffCanceling.mp hc
        simp [hphase] at this
    have hgate : s.activeGate = false := hs.enginePendingClosesGate heng
    have hauth : s.userAuthorized = true := hs.activeAuthorized ⟨by simp [hphase], by simp [hphase]⟩
    have hsid : s.activeSessionId.isSome = true := hs.activeHasSession ⟨by simp [hphase], by simp [hphase]⟩
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp [hcan]
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp [hauth]
      activeHasSession := by simp [hsid]
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := fun hc => False.elim (hnotcmd hc)
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp [hgate]
      gateImpliesWindow := by simp [hgate]
    }
  | recvEngineFinishedCancelingIdle _ _ hawait =>
    exact toIdle_safe_from_audio_idle hs (audioState_idle_of_awaitingAudio_false hs hawait) true
  | recvEngineFinishedCancelingBusy _ hphase _ =>
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := hs.canceledIffCanceling
      idleOrShutdownUser := hs.idleOrShutdownUser
      idleOrShutdownAudio := hs.idleOrShutdownAudio
      idleOrShutdownAwaitingEngine := by simp [hphase]
      idleOrShutdownStarted := hs.idleOrShutdownStarted
      idleOrShutdownSession := hs.idleOrShutdownSession
      activeAuthorized := hs.activeAuthorized
      activeHasSession := hs.activeHasSession
      permitOfAudio := hs.permitOfAudio
      streamOpenIff := hs.streamOpenIff
      streamSessionOfOpen := hs.streamSessionOfOpen
      awaitingAudioIff := hs.awaitingAudioIff
      receiptPendingIff := hs.receiptPendingIff
      cmdStartPhase := hs.cmdStartPhase
      cmdStartNoStarted := hs.cmdStartNoStarted
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := hs.gateRequiresOpen
      gateImpliesWindow := hs.gateImpliesWindow
    }
  | @rtAudioCallback frames _ =>
    by_cases hg : s.activeGate = true
    · have hw := hs.gateImpliesWindow hg
      have hin : inRecordingWindow s = true := by
        rcases hw.1 with hp | hp <;> simp [inRecordingWindow, hp, hw.2.1, hw.2.2.1, hw.2.2.2]
      have hcond : (s.activeGate && !s.canceled) = true := by simp [hg, hw.2.2.1]
      have hstepEq :
          (if (s.activeGate && !s.canceled) = true then
            if inRecordingWindow s = true then
              { s with samplesAcceptedInWindow := s.samplesAcceptedInWindow + frames }
            else
              { s with samplesAcceptedOutsideWindow := s.samplesAcceptedOutsideWindow + frames }
          else s) = { s with samplesAcceptedInWindow := s.samplesAcceptedInWindow + frames } := by
        simp [hcond, hin]
      rw [hstepEq]
      exact {
        zeroOutside := hs.zeroOutside
        canceledIffCanceling := hs.canceledIffCanceling
        idleOrShutdownUser := hs.idleOrShutdownUser
        idleOrShutdownAudio := hs.idleOrShutdownAudio
        idleOrShutdownAwaitingEngine := hs.idleOrShutdownAwaitingEngine
        idleOrShutdownStarted := hs.idleOrShutdownStarted
        idleOrShutdownSession := hs.idleOrShutdownSession
        activeAuthorized := hs.activeAuthorized
        activeHasSession := hs.activeHasSession
        permitOfAudio := hs.permitOfAudio
        streamOpenIff := hs.streamOpenIff
        streamSessionOfOpen := hs.streamSessionOfOpen
        awaitingAudioIff := hs.awaitingAudioIff
        receiptPendingIff := hs.receiptPendingIff
        cmdStartPhase := hs.cmdStartPhase
        cmdStartNoStarted := hs.cmdStartNoStarted
        cmdStartUncanceledNoEngine := hs.cmdStartUncanceledNoEngine
        enginePendingClosesGate := hs.enginePendingClosesGate
        gateRequiresOpen := hs.gateRequiresOpen
        gateImpliesWindow := hs.gateImpliesWindow
      }
    · have hgf : s.activeGate = false := by cases h : s.activeGate <;> simp_all
      simpa [hgf] using hs
  | shutdown _ =>
    exact {
      zeroOutside := hs.zeroOutside
      canceledIffCanceling := by simp
      idleOrShutdownUser := by simp
      idleOrShutdownAudio := by simp
      idleOrShutdownAwaitingEngine := by simp
      idleOrShutdownStarted := by simp
      idleOrShutdownSession := by simp
      activeAuthorized := by simp
      activeHasSession := by simp
      permitOfAudio := by simp
      streamOpenIff := by simp
      streamSessionOfOpen := by simp
      awaitingAudioIff := by simp
      receiptPendingIff := by simp
      cmdStartPhase := by simp
      cmdStartNoStarted := by simp
      cmdStartUncanceledNoEngine := by simp
      enginePendingClosesGate := by simp
      gateRequiresOpen := by simp
      gateImpliesWindow := by simp
    }

theorem trace_preserves_safe {s : State} {trace : List Action} {s' : State}
    (hs : SafeState s) (htrace : ExecTrace s trace s') : SafeState s' := by
  induction htrace with
  | nil _ => exact hs
  | cons hstep _ ih => exact ih (step_preserves_safe hs hstep)

/-- Every state reachable from `init` across any arbitrary-length trace satisfies `SafeState`. -/
theorem reachable_safe {s : State} (hr : Reachable s) : SafeState s := by
  rcases hr with ⟨trace, htrace⟩
  exact trace_preserves_safe init_safe htrace

/-! ## Headline Anti-Spying Theorems -/

/-- 1. Whenever the daemon is `Idle`, the OS microphone stream is closed, the RT callback
    gate is closed, zero `RecordingPermit`s exist, and no audio receipt is outstanding. -/
theorem idle_implies_mic_closed {s : State} (hr : Reachable s) (hidle : s.phase = .idle) :
    s.streamOpen = false ∧ s.activeGate = false ∧ s.permitCount = 0 ∧ s.awaitingAudio = false := by
  have hs := reachable_safe hr
  have ha := hs.idleOrShutdownAudio (Or.inl hidle)
  refine ⟨streamOpen_false_of_idle hs ha,
          activeGate_false_of_audio_ne_open hs (by simp [ha]),
          by simpa [ha] using hs.permitOfAudio, ?_⟩
  cases hw : s.awaitingAudio with
  | false => rfl
  | true => exact False.elim ((hs.awaitingAudioIff.mp hw) ha)

/-- 2. Whenever the daemon is `Shutdown`, no microphone stream, RT gate, or permit remains live. -/
theorem shutdown_implies_mic_closed {s : State} (hr : Reachable s) (hshut : s.phase = .shutdown) :
    s.streamOpen = false ∧ s.activeGate = false ∧ s.permitCount = 0 := by
  have hs := reachable_safe hr
  have ha := hs.idleOrShutdownAudio (Or.inr hshut)
  exact ⟨streamOpen_false_of_idle hs ha,
         activeGate_false_of_audio_ne_open hs (by simp [ha]),
         by simpa [ha] using hs.permitOfAudio⟩

/-- 3. Across all reachable states and arbitrary CoreAudio callbacks, ZERO audio frames are
    ever accepted outside an explicitly user-authorized, non-canceled recording window. -/
theorem zero_samples_ever_accepted_outside_window {s : State} (hr : Reachable s) :
    s.samplesAcceptedOutsideWindow = 0 :=
  (reachable_safe hr).zeroOutside

/-- 4. No spontaneous recording: an open stream, open RT gate, or live `RecordingPermit`
    always requires `userAuthorized = true`. -/
theorem no_spontaneous_recording {s : State} (hr : Reachable s)
    (hact : s.streamOpen = true ∨ s.activeGate = true ∨ s.permitCount > 0) :
    s.userAuthorized = true := by
  have hs := reachable_safe hr
  have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
    constructor <;> intro hp <;> {
      have ha := hs.idleOrShutdownAudio (by simp [hp])
      rcases hact with ho | hg | hpct
      · have := streamOpen_false_of_idle hs ha; simp [ho] at this
      · have := activeGate_false_of_audio_ne_open hs (by simp [ha]); simp [hg] at this
      · have : s.permitCount = 0 := by simpa [ha] using hs.permitOfAudio
        omega
    }
  exact hs.activeAuthorized hne

/-- 5. Whenever the OS microphone stream is open, the daemon is in a live user-authorized
    non-idle/non-shutdown session whose session ID matches the stream's session ID. -/
theorem stream_open_implies_active_authorized_session {s : State} (hr : Reachable s)
    (hopen : s.streamOpen = true) :
    s.userAuthorized = true ∧
    s.phase ≠ .idle ∧
    s.phase ≠ .shutdown ∧
    s.streamSessionId = s.activeSessionId ∧
    s.activeSessionId.isSome = true := by
  have hs := reachable_safe hr
  have hne : s.phase ≠ .idle ∧ s.phase ≠ .shutdown := by
    constructor <;> intro hp <;> {
      have ha := hs.idleOrShutdownAudio (by simp [hp])
      have := streamOpen_false_of_idle hs ha
      simp [hopen] at this
    }
  refine ⟨hs.activeAuthorized hne, hne.1, hne.2, ?_, hs.activeHasSession hne⟩
  simpa [hopen] using hs.streamSessionOfOpen

/-- 6. Linear permit conservation: at most one `RecordingPermit` exists at any time, and
    any open microphone stream necessarily holds that exact permit. -/
theorem single_permit_conservation {s : State} (hr : Reachable s) :
    s.permitCount ≤ 1 ∧ (s.streamOpen = true → s.permitCount = 1) := by
  have hs := reachable_safe hr
  constructor
  · have := hs.permitOfAudio
    cases ha : s.audioState <;> simp [ha] at this <;> omega
  · intro hopen
    have := hs.streamOpenIff.mp hopen
    rcases this with ha | ha <;> simpa [ha] using hs.permitOfAudio

/-- 7. Monotonic unbounded session IDs: `nextSessionId` never decreases across any trace. -/
theorem step_monotonic_session_id {s : State} {a : Action} {s' : State}
    (hstep : Step s a s') : s.nextSessionId ≤ s'.nextSessionId := by
  cases hstep with
  | userStart => exact Nat.le_succ _
  | rtAudioCallback =>
    by_cases h1 : (s.activeGate && !s.canceled) = true
    · by_cases h2 : inRecordingWindow s = true
      · simp [h1, h2]
      · simp [h1, h2]
    · simp [h1]
  | _ => simp [toIdle]

theorem monotonic_session_ids {s : State} {trace : List Action} {s' : State}
    (htrace : ExecTrace s trace s') : s.nextSessionId ≤ s'.nextSessionId := by
  induction htrace with
  | nil _ => exact Nat.le_refl _
  | cons hstep _ ih => exact Nat.le_trans (step_monotonic_session_id hstep) ih

/-- 8. Trace-level authorization theorem: without an explicit `Action.userStart` in the
    execution history, the system stays permanently un-recording (`streamOpen = false`,
    `activeGate = false`, `permitCount = 0`, `samplesAcceptedInWindow = 0`). -/
private theorem no_userStart_keeps_silent {s : State} {trace : List Action} {s' : State}
    (hs : SafeState s)
    (hno : Action.userStart ∉ trace)
    (htrace : ExecTrace s trace s')
    (hphase : s.phase = .idle ∨ s.phase = .shutdown)
    (hsamples : s.samplesAcceptedInWindow = 0) :
    (s'.phase = .idle ∨ s'.phase = .shutdown) ∧
    s'.streamOpen = false ∧
    s'.activeGate = false ∧
    s'.permitCount = 0 ∧
    s'.samplesAcceptedInWindow = 0 := by
  induction htrace with
  | nil s =>
    have ha := hs.idleOrShutdownAudio hphase
    exact ⟨hphase,
           streamOpen_false_of_idle hs ha,
           activeGate_false_of_audio_ne_open hs (by simp [ha]),
           by simpa [ha] using hs.permitOfAudio,
           hsamples⟩
  | @cons s₁ s₂ s₃ a rest hstep hrest ih =>
    have hneStart : a ≠ Action.userStart := fun heq => hno (by simp [heq])
    have hnoRest : Action.userStart ∉ rest := fun hmem => hno (List.mem_cons_of_mem a hmem)
    have ha := hs.idleOrShutdownAudio hphase
    have hopen : s₁.streamOpen = false := streamOpen_false_of_idle hs ha
    have hstart : s₁.startedPending = false := hs.idleOrShutdownStarted hphase
    have hrec : s₁.receiptPending = .none :=
      receiptPending_none_of_audio_ne_closedPending hs (by simp [ha])
    have hs2 := step_preserves_safe hs hstep
    cases hstep with
    | userStart => exact False.elim (hneStart rfl)
    | audioStartCanceledBeforeOpen ha' _ => simp [ha] at ha'
    | audioOpenStream ha' _ => simp [ha] at ha'
    | audioStartFailed ha' => simp [ha] at ha'
    | userQueueStopDuringStart hp _ => rcases hphase with h | h <;> simp [h] at hp
    | controllerReceiveStartedNormal hs' _ _ _ => simp [hstart] at hs'
    | controllerReceiveStartedQueuedStop hs' _ _ _ => simp [hstart] at hs'
    | controllerReceiveStartedIgnored hs' _ => simp [hstart] at hs'
    | userStop hp => rcases hphase with h | h <;> simp [h] at hp
    | audioAutoFinalize ha' _ _ => simp [ha] at ha'
    | audioFinalizeSendStopTail ha' _ _ _ => simp [ha] at ha'
    | audioCloseAfterStopTail ha' _ _ => simp [ha] at ha'
    | audioTerminateSilenceOrError ha' _ _ _ => rcases ha' with h | h <;> simp [ha] at h
    | userCancel hp =>
      rcases hphase with h | h <;> rcases hp with hp | hp | hp <;> simp [h] at hp
    | audioCancelClose _ ha' _ => rcases ha' with h | h <;> simp [ha] at h
    | recvStartFailedInStarting hr' _ => simp [hrec] at hr'
    | recvStartFailedInCancelingDone hr' _ _ => simp [hrec] at hr'
    | recvStartFailedInCancelingBusy hr' _ _ => simp [hrec] at hr'
    | recvStreamClosedInTranscribing hr' _ => simp [hrec] at hr'
    | recvStreamClosedInClosingAudio hr' _ => simp [hrec] at hr'
    | recvStreamClosedInCancelingDone hr' _ _ => simp [hrec] at hr'
    | recvStreamClosedInCancelingBusy hr' _ _ => simp [hrec] at hr'
    | recvStreamClosedAutoFinalize hr' _ => simp [hrec] at hr'
    | recvAudioTerminatedActive hr' _ => simp [hrec] at hr'
    | recvAudioTerminatedCancelingDone hr' _ _ => simp [hrec] at hr'
    | recvAudioTerminatedCancelingBusy hr' _ _ => simp [hrec] at hr'
    | recvCanceledInCancelingDone hr' _ _ => simp [hrec] at hr'
    | recvCanceledInCancelingBusy hr' _ _ => simp [hrec] at hr'
    | recvEngineFinishedTranscribingClosing _ hp _ => rcases hphase with h | h <;> simp [h] at hp
    | recvEngineFinishedTranscribingIdle _ hp _ => rcases hphase with h | h <;> simp [h] at hp
    | recvEngineFinishedRecording _ hp => rcases hphase with h | h <;> simp [h] at hp
    | recvEngineFinishedCancelingIdle _ hp _ => rcases hphase with h | h <;> simp [h] at hp
    | recvEngineFinishedCancelingBusy _ hp _ => rcases hphase with h | h <;> simp [h] at hp
    | rtAudioCallback ho' => simp [hopen] at ho'
    | shutdown _ =>
      exact ih hs2 hnoRest (Or.inr rfl) hsamples

theorem recording_requires_explicit_user_start_in_trace
    {trace : List Action} {s : State}
    (htrace : ExecTrace init trace s)
    (hrec : s.streamOpen = true ∨ s.activeGate = true ∨ s.permitCount > 0 ∨ s.samplesAcceptedInWindow > 0) :
    Action.userStart ∈ trace := by
  exact Decidable.byContradiction fun hno => by
    have ⟨_, hopen, hgate, hperm, hsamples⟩ :=
      no_userStart_keeps_silent init_safe hno htrace (Or.inl rfl) rfl
    rcases hrec with h | h | h | h
    · simp [hopen] at h
    · simp [hgate] at h
    · omega
    · omega

/-- 9. Process microphone isolation: neither `nemo-engine` nor `download-worker`
    ever possesses `device-microphone` capability. -/
theorem non_capture_processes_never_have_mic (p : Process) (hne : p ≠ .controller) :
    hasMicCapability p = false := by
  cases p with
  | controller => exact False.elim (hne rfl)
  | engine => rfl
  | downloadHelper => rfl

end CaptureProof

