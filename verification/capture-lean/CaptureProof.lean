import CaptureProof.Model
import CaptureProof.Invariants

/-!
# Root entry point and axiom audit for `CaptureProof`

Running `lake build` compiles all theorems and prints their exact axiom footprint
to verify zero `sorryAx` and zero custom axioms.
-/

#print axioms CaptureProof.idle_implies_mic_closed
#print axioms CaptureProof.shutdown_implies_mic_closed
#print axioms CaptureProof.zero_samples_ever_accepted_outside_window
#print axioms CaptureProof.no_spontaneous_recording
#print axioms CaptureProof.stream_open_implies_active_authorized_session
#print axioms CaptureProof.single_permit_conservation
#print axioms CaptureProof.monotonic_session_ids
#print axioms CaptureProof.recording_requires_explicit_user_start_in_trace
#print axioms CaptureProof.non_capture_processes_never_have_mic
