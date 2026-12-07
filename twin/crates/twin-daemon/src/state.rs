//! Pure daemon session lifecycle state machine upholding `Fast.tla` invariants.
//!
//! Guarantees:
//! - Single active dictation session at a time with strictly monotonic session IDs.
//! - Repeated controls while busy never start a second session or duplicate delivery.
//! - Late drafts or completions from a previous session are rejected.
//! - `NoPrematureIdle`: canceling an in-flight session enters `Canceling` until the
//!   worker confirms work completion and (when needed) process reaping.

use crate::control::CompletedResult;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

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
    },
    /// Waiting for worker drain + confirmed helper reap (`NoPrematureIdle`).
    Canceling {
        session_id: u32,
        awaiting_audio: bool,
        awaiting_engine: bool,
    },
}

pub struct DaemonState {
    next_session_id: u32,
    phase: Phase,
    last_completed: Option<CompletedResult>,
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
            Phase::Transcribing { .. } => Activity::Transcribing,
            Phase::Canceling { .. } => Activity::Canceling,
        }
    }

    pub fn active_session_id(&self) -> Option<u32> {
        match self.phase {
            Phase::Idle => None,
            Phase::Starting { session_id, .. }
            | Phase::Recording { session_id, .. }
            | Phase::Transcribing { session_id, .. }
            | Phase::Canceling { session_id, .. } => Some(session_id),
        }
    }

    pub fn is_busy(&self) -> bool {
        !matches!(self.phase, Phase::Idle)
    }

    /// True while Escape cancellation should be monitored (`Recording` or `Transcribing`).
    pub fn cancel_hotkey_active(&self) -> bool {
        matches!(
            self.phase,
            Phase::Recording { .. } | Phase::Transcribing { .. }
        )
    }

    pub fn latest_draft(&self) -> &str {
        match &self.phase {
            Phase::Recording { latest_draft, .. } => latest_draft.as_str(),
            _ => "",
        }
    }

    /// Attempt to start a new dictation session. Returns `None` if already busy.
    pub fn begin_start(&mut self) -> Option<SessionHandle> {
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
        Some(SessionHandle {
            session_id,
            canceled,
        })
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

    /// Record a startup failure if `session_id` matches `Starting`.
    pub fn on_start_failed(&mut self, session_id: u32) -> bool {
        match self.phase {
            Phase::Starting {
                session_id: cur, ..
            } if cur == session_id => {
                self.phase = Phase::Idle;
                true
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if cur == session_id => {
                if !awaiting_engine {
                    self.phase = Phase::Idle;
                } else {
                    self.phase = Phase::Canceling {
                        session_id: cur,
                        awaiting_audio: false,
                        awaiting_engine,
                    };
                }
                let _ = awaiting_audio;
                true
            }
            _ => false,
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
        };
        Some(SessionHandle {
            session_id,
            canceled,
        })
    }

    /// Request cancellation of the active session. Sets the session's `canceled` atomic
    /// immediately (`Release`) so worker delivery/paste checks veto synchronously, and
    /// transitions to `Canceling` until workers confirm drain/reap (`NoPrematureIdle`).
    pub fn request_cancel(&mut self) -> CancelTarget {
        match &self.phase {
            Phase::Idle | Phase::Canceling { .. } => CancelTarget::None,
            Phase::Starting {
                session_id,
                canceled,
                ..
            } => {
                let sid = *session_id;
                canceled.store(true, Ordering::Release);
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
                canceled.store(true, Ordering::Release);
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
                ..
            } => {
                let sid = *session_id;
                canceled.store(true, Ordering::Release);
                self.phase = Phase::Canceling {
                    session_id: sid,
                    awaiting_audio: false,
                    awaiting_engine: true,
                };
                CancelTarget::Transcribing(sid)
            }
        }
    }

    /// Called when audio worker confirms a canceled session's capture is discarded.
    pub fn on_audio_canceled(&mut self, session_id: u32) -> bool {
        if let Phase::Canceling {
            session_id: cur,
            awaiting_audio,
            awaiting_engine,
        } = &mut self.phase
            && *cur == session_id
        {
            *awaiting_audio = false;
            if !*awaiting_engine {
                self.phase = Phase::Idle;
                return true;
            }
        }
        false
    }

    /// Called when engine worker confirms a session finished (delivered, empty/silence,
    /// failed, or canceled & reaped). Rejects stale session IDs.
    pub fn on_session_finished(&mut self, session_id: u32) -> bool {
        match &mut self.phase {
            Phase::Transcribing {
                session_id: cur, ..
            } if *cur == session_id => {
                self.phase = Phase::Idle;
                true
            }
            // Audio worker can short-circuit silence directly after Stop or before engine runs.
            Phase::Recording {
                session_id: cur, ..
            } if *cur == session_id => {
                self.phase = Phase::Idle;
                true
            }
            Phase::Canceling {
                session_id: cur,
                awaiting_audio,
                awaiting_engine,
            } if *cur == session_id => {
                *awaiting_engine = false;
                if !*awaiting_audio {
                    self.phase = Phase::Idle;
                    return true;
                }
                false
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_session_and_monotonic_ids() {
        let mut st = DaemonState::new();
        assert_eq!(st.activity(), Activity::Idle);
        let h1 = st.begin_start().unwrap();
        assert_eq!(h1.session_id, 1);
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
        assert_eq!(st.latest_draft(), "", "draft cleared on Stop");
        assert!(
            st.begin_stop(Instant::now()).is_none(),
            "double Stop is no-op"
        );

        assert!(!st.on_session_finished(99), "stale finish ignored");
        assert!(st.on_session_finished(1));
        assert_eq!(st.activity(), Activity::Idle);

        let h2 = st.begin_start().unwrap();
        assert_eq!(h2.session_id, 2);
    }

    #[test]
    fn cancel_waits_for_both_workers_before_idle() {
        let mut st = DaemonState::new();
        let h = st.begin_start().unwrap();
        assert!(st.on_recording_started(h.session_id, Instant::now()));
        assert_eq!(st.request_cancel(), CancelTarget::Recording(1));
        assert!(h.canceled.load(Ordering::Acquire));
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(st.begin_start().is_none(), "NoPrematureIdle during cancel");

        // Only audio done -> still Canceling until engine acknowledges/reaps.
        assert!(!st.on_audio_canceled(1));
        assert_eq!(st.activity(), Activity::Canceling);

        // Engine confirms -> now Idle.
        assert!(st.on_session_finished(1));
        assert_eq!(st.activity(), Activity::Idle);
        assert!(st.begin_start().is_some());
    }

    #[test]
    fn cancel_during_transcribing_holds_until_engine_reap_or_drain() {
        let mut st = DaemonState::new();
        let h = st.begin_start().unwrap();
        st.on_recording_started(h.session_id, Instant::now());
        st.begin_stop(Instant::now()).unwrap();
        assert_eq!(st.request_cancel(), CancelTarget::Transcribing(1));
        assert!(h.canceled.load(Ordering::Acquire));
        assert_eq!(st.activity(), Activity::Canceling);
        assert!(st.begin_start().is_none());
        assert!(st.on_session_finished(1));
        assert_eq!(st.activity(), Activity::Idle);
    }

    #[test]
    fn queued_stop_during_starting_fires_once_recording_begins() {
        let mut st = DaemonState::new();
        let h = st.begin_start().unwrap();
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
        assert!(st.on_session_finished(h.session_id));
        st.record_completed(h.session_id, "delivered");
        assert_eq!(
            st.last_completed(),
            Some(&CompletedResult {
                id: 1,
                outcome: "delivered".into()
            })
        );
    }
}
