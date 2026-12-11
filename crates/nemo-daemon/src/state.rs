#![forbid(unsafe_code)]
//! Pure daemon session lifecycle state machine upholding `Fast.tla` and `Capture.tla` invariants.
//!
//! Guarantees:
//! - Single active dictation session at a time with strictly monotonic session IDs.
//! - Linear microphone capability tokens ([`RecordingPermit`] -> [`StreamClosedReceipt`]):
//!   only [`DaemonState::begin_start`] (from `Phase::Idle`) can mint a `RecordingPermit`,
//!   and `DaemonState` never returns to `Phase::Idle` until the matching
//!   `StreamClosedReceipt` proves the OS audio stream is closed (or never opened).
//! - Repeated controls while busy never start a second session or duplicate delivery.
//! - Late drafts or completions from a previous session are rejected.
//! - `NoPrematureIdle`: canceling an in-flight session enters `Canceling` until BOTH
//!   the audio worker confirms stream closure and the engine worker confirms drain/reap.

use crate::{
    control::CompletedResult,
    session::{Origin, Session},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

/// Linear capability token granting authority to open at most one live microphone
/// stream for `session_id`.
///
/// Neither `Clone` nor `Copy`. Constructible ONLY by [`DaemonState::begin_start`]
/// when transitioning out of `Phase::Idle`.
#[derive(Debug)]
pub struct RecordingPermit {
    context: Arc<Session>,
}

impl RecordingPermit {
    fn mint(context: Arc<Session>) -> Self {
        Self { context }
    }

    pub fn context(&self) -> &Arc<Session> {
        &self.context
    }

    pub fn session_id(&self) -> u32 {
        self.context.id
    }

    /// Retire this capability token after ensuring no live OS microphone stream
    /// remains open, producing the linear receipt required for `DaemonState` to
    /// return to `Phase::Idle`.
    pub fn revoke(self) -> StreamClosedReceipt {
        StreamClosedReceipt {
            session_id: self.context.id,
        }
    }
}

/// Linear proof that the microphone stream for `session_id` is closed (or never
/// opened) and its [`RecordingPermit`] has been retired.
#[derive(Debug)]
pub struct StreamClosedReceipt {
    session_id: u32,
}

impl StreamClosedReceipt {
    pub fn session_id(&self) -> u32 {
        self.session_id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activity {
    Idle,
    Starting,
    Recording,
    Transcribing,
    Canceling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelTarget {
    None,
    /// Cancel microphone startup before recording began.
    Starting(u32),
    /// Cancel an active recording (audio worker discards capture, engine gets `Op::Cancel`).
    Recording(u32),
    /// Cancel in-flight finalization/inference/delivery (atomic cancel + wake engine worker).
    Transcribing(u32),
}

/// Outcome of delivering a [`StreamClosedReceipt`] to [`DaemonState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioCloseTransition {
    /// Receipt did not match the active session.
    Ignored,
    /// Stream close recorded; still waiting on engine completion/cancel.
    StillBusy,
    /// Transitioned back to `Phase::Idle` with the microphone confirmed closed.
    BecameIdle { canceled: bool },
}

/// Outcome of notifying [`DaemonState`] that the engine finished a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionFinishTransition {
    /// Event did not match the active session.
    Ignored,
    /// Engine finished, but still waiting for [`StreamClosedReceipt`] before returning to `Idle`.
    WaitingForAudioClose,
    /// Both engine work and microphone stream close are confirmed; now `Idle`.
    BecameIdle,
}

#[derive(Debug)]
pub struct SessionHandle {
    pub session_id: u32,
    pub canceled: Arc<AtomicBool>,
}

#[derive(Debug)]
pub enum Phase {
    Idle,
    Starting {
        session_id: u32,
        canceled: Arc<AtomicBool>,
        stop_queued: bool,
    },
    Recording {
        session_id: u32,
        started_at: Instant,
        canceled: Arc<AtomicBool>,
        latest_draft: String,
    },
    Transcribing {
        session_id: u32,
        stopped_at: Instant,
        canceled: Arc<AtomicBool>,
        awaiting_stream_close: bool,
    },
    /// Engine finished (delivery already dispatched) while CoreAudio stream teardown completes.
    /// Holds the session busy until `StreamClosedReceipt` arrives (`IdleMeansMicClosed`).
    ClosingAudio {
        session_id: u32,
    },
    /// Waiting for audio stream close + confirmed engine drain/reap (`NoPrematureIdle`).
    Canceling {
        session_id: u32,
        awaiting_audio: bool,
        awaiting_engine: bool,
    },
}

/// Crash-safe lease pausing new live dictations (e.g. during GPU benchmarks).
///
/// Automatically expires when `expires_at` passes or when `holder_pid` is no longer alive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PauseLease {
    pub expires_at: Instant,
    pub holder_pid: Option<u32>,
    pub reason: Option<String>,
}

pub struct DaemonState {
    next_session_id: u32,
    phase: Phase,
    last_completed: Option<CompletedResult>,
    engine_loaded: bool,
    pause_lease: Option<PauseLease>,
}

impl Default for DaemonState {
    fn default() -> Self {
        Self::new()
    }
}

impl DaemonState {
    pub fn new() -> Self {
        Self {
            next_session_id: 1,
            phase: Phase::Idle,
            last_completed: None,
            engine_loaded: false,
            pause_lease: None,
        }
    }

    /// Install or refresh a pause lease.
    pub fn set_pause_lease(&mut self, lease: PauseLease) {
        self.pause_lease = Some(lease);
    }

    /// Clear any active pause lease; returns `true` if a lease was active.
    pub fn clear_pause_lease(&mut self) -> bool {
        self.pause_lease.take().is_some()
    }

    /// Returns `true` if an unexpired pause lease with a live holder is active,
    /// lazily reaping expired TTL or dead-PID leases so Nemo can never get stuck paused.
    pub fn is_paused(&mut self, now: Instant, pid_alive: impl Fn(u32) -> bool) -> bool {
        let still_valid = match self.pause_lease.as_ref() {
            None => false,
            Some(lease) => now < lease.expires_at && lease.holder_pid.is_none_or(pid_alive),
        };
        if !still_valid {
            self.pause_lease = None;
        }
        still_valid
    }

    pub fn pause_reason(&self) -> Option<&str> {
        self.pause_lease
            .as_ref()
            .and_then(|lease| lease.reason.as_deref())
    }

    pub fn engine_loaded(&self) -> bool {
        self.engine_loaded
    }

    pub fn set_engine_loaded(&mut self, loaded: bool) {
        self.engine_loaded = loaded;
    }

    /// True while the overlay should display the cold-engine `"Warming up…"` cue:
    /// startup or active recording while the speech engine is still loading/warming up
    /// and no non-empty live draft has arrived yet.
    pub fn is_warming_up(&self) -> bool {
        if self.engine_loaded {
            return false;
        }
        match &self.phase {
            Phase::Starting { .. } => true,
            Phase::Recording { latest_draft, .. } => latest_draft.trim().is_empty(),
            Phase::Idle
            | Phase::Transcribing { .. }
            | Phase::ClosingAudio { .. }
            | Phase::Canceling { .. } => false,
        }
    }

    pub fn last_completed(&self) -> Option<&CompletedResult> {
        self.last_completed.as_ref()
    }

    pub fn record_completed(&mut self, id: u32, outcome: impl Into<String>) {
        self.last_completed = Some(CompletedResult {
            id,
            outcome: outcome.into(),
        });
    }

    /// True if Stop was requested while the microphone was still opening.
    pub fn has_queued_stop(&self) -> bool {
        matches!(
            self.phase,
            Phase::Starting {
                stop_queued: true,
                ..
            }
        )
    }

    /// Queue a Stop request while in `Starting` (`opening_microphone`).
    pub fn queue_stop_during_start(&mut self) -> bool {
        if let Phase::Starting { stop_queued, .. } = &mut self.phase {
            let first = !*stop_queued;
            *stop_queued = true;
            first
        } else {
            false
        }
    }

    pub fn activity(&self) -> Activity {
        match self.phase {
            Phase::Idle => Activity::Idle,
            Phase::Starting { .. } => Activity::Starting,
            Phase::Recording { .. } => Activity::Recording,
            Phase::Transcribing { .. } | Phase::ClosingAudio { .. } => Activity::Transcribing,
            Phase::Canceling { .. } => Activity::Canceling,
        }
    }

    /// True if a [`RecordingPermit`] is currently outstanding and its
    /// [`StreamClosedReceipt`] has not yet been returned.
    ///
    /// Invariant (`IdleMeansMicClosed`): `self.activity() == Activity::Idle` implies
    /// `!self.awaiting_stream_close()`.
    pub fn awaiting_stream_close(&self) -> bool {
        match self.phase {
            Phase::Idle => false,
            Phase::Starting { .. } | Phase::Recording { .. } | Phase::ClosingAudio { .. } => true,
            Phase::Transcribing {
                awaiting_stream_close,
                ..
            } => awaiting_stream_close,
            Phase::Canceling { awaiting_audio, .. } => awaiting_audio,
        }
    }

    pub fn is_closing_audio(&self) -> bool {
        matches!(self.phase, Phase::ClosingAudio { .. })
    }

    pub fn active_session_id(&self) -> Option<u32> {
        match self.phase {
            Phase::Idle => None,
            Phase::Starting { session_id, .. }
            | Phase::Recording { session_id, .. }
            | Phase::Transcribing { session_id, .. }
            | Phase::ClosingAudio { session_id }
            | Phase::Canceling { session_id, .. } => Some(session_id),
        }
    }

    pub fn is_busy(&self) -> bool {
        !matches!(self.phase, Phase::Idle)
    }

    /// Escape also cancels a pending microphone open.
    pub fn cancel_hotkey_active(&self) -> bool {
        matches!(
            self.phase,
            Phase::Starting { .. } | Phase::Recording { .. } | Phase::Transcribing { .. }
        )
    }

    pub fn latest_draft(&self) -> &str {
        match &self.phase {
            Phase::Recording { latest_draft, .. } => latest_draft.as_str(),
            _ => "",
        }
    }

    /// Attempt to start a new dictation session. Returns `None` if already busy.
    ///
    pub fn begin_start(&mut self) -> Option<(SessionHandle, RecordingPermit)> {
        self.begin_session(Origin::Control, Instant::now(), true, true)
    }

    /// Sole minting site. Tests default to a simulated destination.
    pub fn begin_session(
        &mut self,
        origin: Origin,
        requested: Instant,
        dry_run: bool,
        paste: bool,
    ) -> Option<(SessionHandle, RecordingPermit)> {
        if !matches!(self.phase, Phase::Idle) {
            return None;
        }
        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.wrapping_add(1).max(1);
        let canceled = Arc::new(AtomicBool::new(false));
        self.phase = Phase::Starting {
            session_id,
            canceled: Arc::clone(&canceled),
            stop_queued: false,
        };
        let context = Arc::new(Session::new(
            session_id,
            Arc::clone(&canceled),
            origin,
            requested,
            dry_run,
            paste,
        ));
        Some((
            SessionHandle {
                session_id,
                canceled,
            },
            RecordingPermit::mint(context),
        ))
    }

    /// Transition `Starting -> Recording` if `session_id` still matches the active session.
    pub fn on_recording_started(&mut self, session_id: u32, now: Instant) -> bool {
        self.on_recording_started_with_queued_stop(session_id, now)
            .is_some()
    }

    /// Transition `Starting -> Recording` and return `Some(stop_was_queued)` on match.
    pub fn on_recording_started_with_queued_stop(
        &mut self,
        session_id: u32,
        now: Instant,
    ) -> Option<bool> {
        match &self.phase {
            Phase::Starting {
                session_id: cur,
                canceled,
                stop_queued,
            } if *cur == session_id && !canceled.load(Ordering::Acquire) => {
                let queued = *stop_queued;
                let canceled = Arc::clone(canceled);
                self.phase = Phase::Recording {
                    session_id,
                    started_at: now,
                    canceled,
                    latest_draft: String::new(),
                };
                Some(queued)
            }
            _ => None,
        }
    }

    /// Record a microphone startup failure once the linear permit is retired.
    pub fn on_start_failed(&mut self, receipt: StreamClosedReceipt) -> AudioCloseTransition {
        let session_id = receipt.session_id();
        match self.phase {
            Phase::Starting {
                session_id: cur, ..
            } if cur == session_id => {
                self.phase = Phase::Idle;
                AudioCloseTransition::BecameIdle { canceled: false }
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_engine,
                ..
            } if cur == session_id => {
                if !awaiting_engine {
                    self.phase = Phase::Idle;
                    AudioCloseTransition::BecameIdle { canceled: true }
                } else {
                    self.phase = Phase::Canceling {
                        session_id: cur,
                        awaiting_audio: false,
                        awaiting_engine,
                    };
                    AudioCloseTransition::StillBusy
                }
            }
            _ => AudioCloseTransition::Ignored,
        }
    }

    /// Accept a live draft update ONLY while actively recording the matching session.
    /// Returns `true` if the visible draft text changed.
    pub fn on_draft(&mut self, session_id: u32, text: String) -> bool {
        if let Phase::Recording {
            session_id: cur,
            latest_draft,
            ..
        } = &mut self.phase
            && *cur == session_id
            && *latest_draft != text
        {
            *latest_draft = text;
            return true;
        }
        false
    }

    /// Transition `Recording -> Transcribing` at Stop, clearing any draft immediately.
    pub fn begin_stop(&mut self, now: Instant) -> Option<SessionHandle> {
        let (session_id, canceled) = match &self.phase {
            Phase::Recording {
                session_id,
                canceled,
                ..
            } => (*session_id, Arc::clone(canceled)),
            _ => return None,
        };
        self.phase = Phase::Transcribing {
            session_id,
            stopped_at: now,
            canceled: Arc::clone(&canceled),
            awaiting_stream_close: true,
        };
        Some(SessionHandle {
            session_id,
            canceled,
        })
    }

    /// Record confirmed CoreAudio stream teardown after `StopTail` handoff
    /// (or after hitting `MAX_RECORDING_SECONDS` auto-finalize).
    pub fn on_stream_closed(
        &mut self,
        receipt: StreamClosedReceipt,
        now: Instant,
    ) -> AudioCloseTransition {
        let session_id = receipt.session_id();
        match &mut self.phase {
            Phase::Transcribing {
                session_id: cur,
                awaiting_stream_close,
                ..
            } if *cur == session_id => {
                *awaiting_stream_close = false;
                AudioCloseTransition::StillBusy
            }
            Phase::ClosingAudio { session_id: cur } if *cur == session_id => {
                self.phase = Phase::Idle;
                AudioCloseTransition::BecameIdle { canceled: false }
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if *cur == session_id => {
                *awaiting_audio = false;
                if !*awaiting_engine {
                    self.phase = Phase::Idle;
                    AudioCloseTransition::BecameIdle { canceled: true }
                } else {
                    AudioCloseTransition::StillBusy
                }
            }
            // Auto-finalize reached `MAX_RECORDING_SECONDS` before user pressed Stop
            // (or before `Started` was processed): stream is already closed, engine is
            // now transcribing `StopTail`.
            Phase::Starting {
                session_id: cur,
                canceled,
                ..
            }
            | Phase::Recording {
                session_id: cur,
                canceled,
                ..
            } if *cur == session_id => {
                let canceled = Arc::clone(canceled);
                self.phase = Phase::Transcribing {
                    session_id,
                    stopped_at: now,
                    canceled,
                    awaiting_stream_close: false,
                };
                AudioCloseTransition::StillBusy
            }
            _ => AudioCloseTransition::Ignored,
        }
    }

    /// Record that audio capture terminated cleanly without handing off `StopTail`
    /// (silence short-circuit or stream hardware error, where engine received `DiscardSession`).
    pub fn on_audio_terminated(&mut self, receipt: StreamClosedReceipt) -> AudioCloseTransition {
        let session_id = receipt.session_id();
        match &mut self.phase {
            Phase::Starting {
                session_id: cur, ..
            }
            | Phase::Transcribing {
                session_id: cur, ..
            }
            | Phase::Recording {
                session_id: cur, ..
            }
            | Phase::ClosingAudio { session_id: cur }
                if *cur == session_id =>
            {
                self.phase = Phase::Idle;
                AudioCloseTransition::BecameIdle { canceled: false }
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if *cur == session_id => {
                *awaiting_audio = false;
                if !*awaiting_engine {
                    self.phase = Phase::Idle;
                    AudioCloseTransition::BecameIdle { canceled: true }
                } else {
                    AudioCloseTransition::StillBusy
                }
            }
            _ => AudioCloseTransition::Ignored,
        }
    }

    /// Request cancellation of the active session. Sets the session's `canceled` atomic
    /// immediately (`Release`) so worker delivery/paste checks veto synchronously, and
    /// transitions to `Canceling` until BOTH audio stream closure and engine drain/reap
    /// are confirmed (`NoPrematureIdle`, `IdleMeansMicClosed`).
    pub fn request_cancel(&mut self) -> CancelTarget {
        match &self.phase {
            Phase::Idle | Phase::ClosingAudio { .. } | Phase::Canceling { .. } => {
                CancelTarget::None
            }
            Phase::Starting {
                session_id,
                canceled,
                ..
            } => {
                let sid = *session_id;
                canceled.store(true, Ordering::SeqCst);
                self.phase = Phase::Canceling {
                    session_id: sid,
                    awaiting_audio: true,
                    awaiting_engine: true,
                };
                CancelTarget::Starting(sid)
            }
            Phase::Recording {
                session_id,
                canceled,
                ..
            } => {
                let sid = *session_id;
                canceled.store(true, Ordering::SeqCst);
                self.phase = Phase::Canceling {
                    session_id: sid,
                    awaiting_audio: true,
                    awaiting_engine: true,
                };
                CancelTarget::Recording(sid)
            }
            Phase::Transcribing {
                session_id,
                canceled,
                awaiting_stream_close,
                ..
            } => {
                let sid = *session_id;
                let still_closing_audio = *awaiting_stream_close;
                canceled.store(true, Ordering::SeqCst);
                self.phase = Phase::Canceling {
                    session_id: sid,
                    awaiting_audio: still_closing_audio,
                    awaiting_engine: true,
                };
                CancelTarget::Transcribing(sid)
            }
        }
    }

    /// Called when audio worker confirms a canceled session's capture is closed and discarded.
    pub fn on_audio_canceled(&mut self, receipt: StreamClosedReceipt) -> AudioCloseTransition {
        let session_id = receipt.session_id();
        match &mut self.phase {
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if *cur == session_id => {
                *awaiting_audio = false;
                if !*awaiting_engine {
                    self.phase = Phase::Idle;
                    AudioCloseTransition::BecameIdle { canceled: true }
                } else {
                    AudioCloseTransition::StillBusy
                }
            }
            Phase::ClosingAudio { session_id: cur } if *cur == session_id => {
                self.phase = Phase::Idle;
                AudioCloseTransition::BecameIdle { canceled: true }
            }
            _ => AudioCloseTransition::Ignored,
        }
    }

    /// Called when engine worker confirms a session finished (delivered, empty,
    /// failed, or canceled & reaped). Rejects stale session IDs, and holds in
    /// `ClosingAudio` if the microphone stream has not yet emitted its
    /// [`StreamClosedReceipt`].
    pub fn on_session_finished(&mut self, session_id: u32) -> SessionFinishTransition {
        match &mut self.phase {
            Phase::Transcribing {
                session_id: cur,
                awaiting_stream_close,
                ..
            } if *cur == session_id => {
                if *awaiting_stream_close {
                    self.phase = Phase::ClosingAudio { session_id };
                    SessionFinishTransition::WaitingForAudioClose
                } else {
                    self.phase = Phase::Idle;
                    SessionFinishTransition::BecameIdle
                }
            }
            // 120s auto-finalize: engine delivered before `AudioEvent::StreamClosed` arrived.
            Phase::Recording {
                session_id: cur, ..
            } if *cur == session_id => {
                self.phase = Phase::ClosingAudio { session_id };
                SessionFinishTransition::WaitingForAudioClose
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if *cur == session_id && *awaiting_engine => {
                *awaiting_engine = false;
                if !*awaiting_audio {
                    self.phase = Phase::Idle;
                    SessionFinishTransition::BecameIdle
                } else {
                    SessionFinishTransition::WaitingForAudioClose
                }
            }
            _ => SessionFinishTransition::Ignored,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_session_and_monotonic_ids_require_stream_close_receipt() {
        let mut st = DaemonState::new();
        assert_eq!(st.activity(), Activity::Idle);
        assert!(!st.awaiting_stream_close());

        let (h1, permit1) = st.begin_start().unwrap();
        assert_eq!(h1.session_id, 1);
        assert_eq!(permit1.session_id(), 1);
        assert!(st.awaiting_stream_close());
        assert!(st.begin_start().is_none(), "must reject overlapping start");

        assert!(st.on_recording_started(1, Instant::now()));
        assert_eq!(st.activity(), Activity::Recording);
        assert!(st.on_draft(1, "hello".into()));
        assert!(!st.on_draft(1, "hello".into()), "identical draft is no-op");
        assert!(!st.on_draft(99, "stale".into()), "stale draft ignored");
        assert_eq!(st.latest_draft(), "hello");

        let stop = st.begin_stop(Instant::now()).unwrap();
        assert_eq!(stop.session_id, 1);
        assert_eq!(st.activity(), Activity::Transcribing);
        assert!(st.awaiting_stream_close());
        assert_eq!(st.latest_draft(), "", "draft cleared on Stop");
        assert!(
            st.begin_stop(Instant::now()).is_none(),
            "double Stop is no-op"
        );

        assert_eq!(
            st.on_session_finished(99),
            SessionFinishTransition::Ignored,
            "stale finish ignored"
        );
        // Engine finishes BEFORE CoreAudio stream drop completes -> ClosingAudio, NOT Idle!
        assert_eq!(
            st.on_session_finished(1),
            SessionFinishTransition::WaitingForAudioClose
        );
        assert!(st.is_closing_audio());
        assert!(st.awaiting_stream_close());
        assert_ne!(st.activity(), Activity::Idle);
        assert!(
            st.begin_start().is_none(),
            "cannot start session 2 until stream 1 is closed"
        );

        // Once stream closes and linear receipt returns -> Idle!
        let receipt1 = permit1.revoke();
        assert_eq!(
            st.on_stream_closed(receipt1, Instant::now()),
            AudioCloseTransition::BecameIdle { canceled: false }
        );
        assert_eq!(st.activity(), Activity::Idle);
        assert!(!st.awaiting_stream_close());

        let (h2, _permit2) = st.begin_start().unwrap();
        assert_eq!(h2.session_id, 2);
    }

    #[test]
    fn stream_closed_before_engine_finished_returns_idle_on_engine_finish() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        assert!(st.on_recording_started(h.session_id, Instant::now()));
        st.begin_stop(Instant::now()).unwrap();

        assert_eq!(
            st.on_stream_closed(permit.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert!(!st.awaiting_stream_close());
        assert_eq!(st.activity(), Activity::Transcribing);

        assert_eq!(
            st.on_session_finished(h.session_id),
            SessionFinishTransition::BecameIdle
        );
        assert_eq!(st.activity(), Activity::Idle);
    }

    #[test]
    fn cancel_waits_for_both_workers_before_idle() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        assert!(st.on_recording_started(h.session_id, Instant::now()));
        assert_eq!(st.request_cancel(), CancelTarget::Recording(1));
        assert!(h.canceled.load(Ordering::Acquire));
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(st.awaiting_stream_close());
        assert!(st.begin_start().is_none(), "NoPrematureIdle during cancel");

        // Only audio done -> still Canceling until engine acknowledges/reaps.
        assert_eq!(
            st.on_audio_canceled(permit.revoke()),
            AudioCloseTransition::StillBusy
        );
        assert!(!st.awaiting_stream_close());
        assert_eq!(st.activity(), Activity::Canceling);

        // Engine confirms -> now Idle.
        assert_eq!(
            st.on_session_finished(1),
            SessionFinishTransition::BecameIdle
        );
        assert_eq!(st.activity(), Activity::Idle);
        assert!(st.begin_start().is_some());
    }

    #[test]
    fn cancel_during_transcribing_before_stream_close_waits_for_audio_receipt() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        st.on_recording_started(h.session_id, Instant::now());
        st.begin_stop(Instant::now()).unwrap();

        // Cancel immediately after Stop while CoreAudio stream is still closing!
        assert_eq!(st.request_cancel(), CancelTarget::Transcribing(1));
        assert!(h.canceled.load(Ordering::Acquire));
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(st.awaiting_stream_close());

        // Engine finishes cancel FIRST -> MUST stay Canceling until stream close receipt!
        assert_eq!(
            st.on_session_finished(1),
            SessionFinishTransition::WaitingForAudioClose
        );
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(st.begin_start().is_none());

        // Stream close receipt arrives -> now Idle!
        assert_eq!(
            st.on_stream_closed(permit.revoke(), Instant::now()),
            AudioCloseTransition::BecameIdle { canceled: true }
        );
        assert_eq!(st.activity(), Activity::Idle);
        assert!(!st.awaiting_stream_close());
    }

    #[test]
    fn cancel_during_transcribing_after_stream_close_waits_only_for_engine() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        st.on_recording_started(h.session_id, Instant::now());
        st.begin_stop(Instant::now()).unwrap();
        assert_eq!(
            st.on_stream_closed(permit.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert!(!st.awaiting_stream_close());

        assert_eq!(st.request_cancel(), CancelTarget::Transcribing(1));
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(!st.awaiting_stream_close());

        assert_eq!(
            st.on_session_finished(1),
            SessionFinishTransition::BecameIdle
        );
        assert_eq!(st.activity(), Activity::Idle);
    }

    #[test]
    fn auto_finalize_from_recording_handles_both_event_orders() {
        // Order A: StreamClosed arrives before Engine Delivered.
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        st.on_recording_started(h.session_id, Instant::now());
        assert_eq!(
            st.on_stream_closed(permit.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert_eq!(st.activity(), Activity::Transcribing);
        assert!(!st.awaiting_stream_close());
        assert_eq!(
            st.on_session_finished(h.session_id),
            SessionFinishTransition::BecameIdle
        );
        assert_eq!(st.activity(), Activity::Idle);

        // Order B: Engine Delivered arrives before StreamClosed.
        let (h2, permit2) = st.begin_start().unwrap();
        st.on_recording_started(h2.session_id, Instant::now());
        assert_eq!(
            st.on_session_finished(h2.session_id),
            SessionFinishTransition::WaitingForAudioClose
        );
        assert!(st.is_closing_audio());
        assert_eq!(
            st.on_stream_closed(permit2.revoke(), Instant::now()),
            AudioCloseTransition::BecameIdle { canceled: false }
        );
        assert_eq!(st.activity(), Activity::Idle);
    }

    #[test]
    fn stream_error_during_starting_returns_idle_without_deadlock() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        assert_eq!(st.activity(), Activity::Starting);
        assert_eq!(
            st.on_audio_terminated(permit.revoke()),
            AudioCloseTransition::BecameIdle { canceled: false }
        );
        assert_eq!(st.activity(), Activity::Idle);
        assert!(!st.awaiting_stream_close());
        assert_eq!(st.active_session_id(), None);
        assert_ne!(st.begin_start().unwrap().0.session_id, h.session_id);
    }

    #[test]
    fn queued_stop_during_starting_fires_once_recording_begins() {
        let mut st = DaemonState::new();
        let (h, permit) = st.begin_start().unwrap();
        assert_eq!(st.activity(), Activity::Starting);
        assert!(st.queue_stop_during_start());
        assert!(
            !st.queue_stop_during_start(),
            "second stop is already queued"
        );
        assert!(st.has_queued_stop());
        assert_eq!(
            st.on_recording_started_with_queued_stop(h.session_id, Instant::now()),
            Some(true)
        );
        assert_eq!(st.activity(), Activity::Recording);
        assert!(st.begin_stop(Instant::now()).is_some());
        assert_eq!(st.activity(), Activity::Transcribing);
        assert_eq!(
            st.on_stream_closed(permit.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert_eq!(
            st.on_session_finished(h.session_id),
            SessionFinishTransition::BecameIdle
        );
        st.record_completed(h.session_id, "delivered");
        assert_eq!(
            st.last_completed(),
            Some(&CompletedResult {
                id: 1,
                outcome: "delivered".into()
            })
        );
    }

    #[test]
    fn warming_up_tracks_cold_engine_and_clears_on_model_loaded_or_first_draft() {
        let mut st = DaemonState::new();
        assert!(!st.engine_loaded());
        assert!(!st.is_warming_up(), "idle never shows warming up");

        // Cold engine: Starting and Recording without draft show warming up.
        let (h1, permit1) = st.begin_start().unwrap();
        assert!(st.is_warming_up());
        assert!(st.on_recording_started(h1.session_id, Instant::now()));
        assert!(st.is_warming_up());

        // Engine finishes loading -> clears warming up immediately.
        st.set_engine_loaded(true);
        assert!(st.engine_loaded());
        assert!(!st.is_warming_up());

        // Stop and finish session while warm.
        st.begin_stop(Instant::now()).unwrap();
        assert!(!st.is_warming_up());
        assert_eq!(
            st.on_stream_closed(permit1.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert_eq!(
            st.on_session_finished(h1.session_id),
            SessionFinishTransition::BecameIdle
        );

        // Next session while engine is already warm -> never shows warming up.
        let (h2, permit2) = st.begin_start().unwrap();
        assert!(!st.is_warming_up());
        assert!(st.on_recording_started(h2.session_id, Instant::now()));
        assert!(!st.is_warming_up());
        st.begin_stop(Instant::now()).unwrap();
        assert_eq!(
            st.on_stream_closed(permit2.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert_eq!(
            st.on_session_finished(h2.session_id),
            SessionFinishTransition::BecameIdle
        );

        // After idle unload / error reap -> cold again; first non-empty draft clears warming up.
        st.set_engine_loaded(false);
        let (h3, permit3) = st.begin_start().unwrap();
        assert!(st.is_warming_up());
        assert!(st.on_recording_started(h3.session_id, Instant::now()));
        assert!(st.is_warming_up());
        assert!(st.on_draft(h3.session_id, "   ".into()));
        assert!(
            st.is_warming_up(),
            "whitespace-only draft does not clear warming up"
        );
        assert!(st.on_draft(h3.session_id, "Hello".into()));
        assert!(
            !st.is_warming_up(),
            "first non-empty draft clears warming up immediately"
        );

        // Stop while still marked unloaded -> Transcribing never shows warming up.
        st.begin_stop(Instant::now()).unwrap();
        assert!(!st.is_warming_up());
        assert_eq!(
            st.on_stream_closed(permit3.revoke(), Instant::now()),
            AudioCloseTransition::StillBusy
        );
        assert_eq!(
            st.on_session_finished(h3.session_id),
            SessionFinishTransition::BecameIdle
        );
    }

    #[test]
    fn pause_lease_reaps_expired_ttl_and_dead_holder_pid() {
        let mut st = DaemonState::new();
        let t0 = Instant::now();
        assert!(!st.is_paused(t0, |_| true));

        st.set_pause_lease(PauseLease {
            expires_at: t0 + std::time::Duration::from_secs(60),
            holder_pid: Some(4242),
            reason: Some("benchmarks running".into()),
        });
        assert!(st.is_paused(t0, |pid| pid == 4242));
        assert_eq!(st.pause_reason(), Some("benchmarks running"));

        // Dead holder PID auto-reaps immediately (crash safety).
        assert!(!st.is_paused(t0, |_| false));
        assert_eq!(st.pause_reason(), None);

        // Expired TTL auto-reaps immediately.
        st.set_pause_lease(PauseLease {
            expires_at: t0 + std::time::Duration::from_secs(10),
            holder_pid: None,
            reason: None,
        });
        assert!(st.is_paused(t0 + std::time::Duration::from_secs(5), |_| true));
        assert!(!st.is_paused(t0 + std::time::Duration::from_secs(10), |_| true));

        // Explicit resume clears active lease.
        st.set_pause_lease(PauseLease {
            expires_at: t0 + std::time::Duration::from_secs(60),
            holder_pid: None,
            reason: None,
        });
        assert!(st.clear_pause_lease());
        assert!(!st.clear_pause_lease());
        assert!(!st.is_paused(t0, |_| true));
    }
}
