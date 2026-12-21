//! Main-thread orchestration shared by every dictation entry point.
//! The state machine owns the microphone permit. The same session travels
//! to the workers, with one immutable Stop request and one terminal record.
#![forbid(unsafe_code)]
use nemo_daemon::{
    capture::AudioWorker,
    engine_worker::{EngineCmd, EngineWorkerHandle},
    session::{Origin, Outcome, Output, QUICK_FINISH_MS, Session},
    settings::{Settings, SoundPack},
    sounds::SoundPlayer,
    state::{Activity, CancelTarget, DaemonState, SessionFinishTransition},
    telemetry::Telemetry,
};
use std::{
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

const PREWARM_COOLDOWN: Duration = Duration::from_secs(2);

pub struct Workers<'a> {
    pub audio: &'a AudioWorker,
    pub engine: &'a EngineWorkerHandle,
    pub sounds: Option<&'a SoundPlayer>,
    pub telemetry: &'a Telemetry,
}

#[derive(Default)]
pub struct Coordinator {
    pub state: DaemonState,
    active: Option<Arc<Session>>,
    opened: bool,
    outcome: Option<(Outcome, &'static str)>,
    last_prewarm_at: Option<Instant>,
}

fn ms(end: Instant, start: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() * 1000.
}

pub fn compact_finish(compact: bool, elapsed_ms: f64) -> bool {
    compact && elapsed_ms <= QUICK_FINISH_MS as f64
}

impl Coordinator {
    pub fn session(&self) -> Option<&Arc<Session>> {
        self.active.as_ref()
    }

    pub fn testing(&self) -> bool {
        self.active.as_ref().is_some_and(|s| s.test.is_some())
    }

    /// Silently warm the speech engine when Right Option is pressed alone from Idle.
    /// Never opens the microphone, plays cues, or changes session activity.
    pub fn prewarm(&mut self, workers: &Workers<'_>, at: Instant) -> bool {
        if !self.should_prewarm(at) {
            return false;
        }
        self.last_prewarm_at = Some(at);
        workers.engine.send(EngineCmd::Prepare {
            session_id: None,
            canceled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        true
    }

    fn should_prewarm(&self, at: Instant) -> bool {
        if self.state.activity() != Activity::Idle || self.state.engine_loaded() {
            return false;
        }
        self.last_prewarm_at
            .is_none_or(|prev| at.saturating_duration_since(prev) >= PREWARM_COOLDOWN)
    }

    pub fn start(
        &mut self,
        workers: &Workers<'_>,
        origin: Origin,
        at: Instant,
        dry_run: bool,
        settings: &Settings,
    ) -> bool {
        let Some((handle, permit)) = self
            .state
            .begin_session(origin, at, dry_run, settings.paste)
        else {
            return false;
        };
        let session = Arc::clone(permit.context());
        self.opened = false;
        self.outcome = None;
        self.last_prewarm_at = None;
        self.active = Some(Arc::clone(&session));
        workers.engine.send(EngineCmd::Prepare {
            session_id: Some(handle.session_id),
            canceled: Arc::clone(&handle.canceled),
        });
        workers.audio.start_with_cleanup(
            permit,
            settings.microphone.clone(),
            settings.show_live_draft,
            settings.voice_cleanup,
            handle.canceled,
        );
        workers.telemetry.emit(
            Some(session.id),
            "dictation_requested",
            serde_json::json!({
                "origin": origin.name(), "session_kind": session.kind(),
                "start_enqueue_ms": ms(Instant::now(), at),
            }),
        );
        true
    }

    pub fn opened(&mut self, workers: &Workers<'_>, id: u32) {
        if self.state.activity() != Activity::Starting || self.state.active_session_id() != Some(id)
        {
            return;
        }
        self.opened = true;
        if self.state.has_queued_stop() {
            self.send_stop(workers);
        }
    }

    pub fn ready(&mut self, workers: &Workers<'_>, id: u32, accepted_at: Instant, pack: SoundPack) {
        let Some(s) = self.active.as_ref().filter(|s| s.id == id) else {
            return;
        };
        if s.stopped.get().is_some() || !self.state.on_recording_started(id, accepted_at) {
            return;
        }
        let _ = s.ready.set(accepted_at);
        let cue_ms = workers.sounds.filter(|_| pack != SoundPack::Off).map(|sp| {
            sp.play_ready(pack, s, workers.telemetry);
            ms(Instant::now(), s.requested)
        });
        workers.telemetry.emit(Some(id), "capture_ready", serde_json::json!({
            "start_to_listening_ms": ms(Instant::now(), s.requested), "start_to_cue_request_ms": cue_ms,
        }));
    }

    pub fn stop(
        &mut self,
        workers: &Workers<'_>,
        at: Instant,
        output: Output,
        pack: SoundPack,
    ) -> bool {
        let Some(s) = self.active.clone() else {
            return false;
        };
        match self.state.activity() {
            Activity::Starting if self.state.queue_stop_during_start() => {}
            Activity::Recording if s.stopped.get().is_none() => {}
            _ => return false,
        }
        workers.audio.freeze();
        let stop = s.stop(at, output);
        if self.opened {
            self.send_stop(workers);
        }
        if let Some(sp) = workers.sounds {
            sp.play_stop(pack, s.id, Arc::clone(&s.canceled));
        }
        workers.telemetry.emit(Some(s.id), "stop_requested", serde_json::json!({
            "stop_enqueue_ms": ms(Instant::now(),stop.at), "stop_monotonic_ms": workers.telemetry.offset_ms(stop.at), "queued_during_open": s.ready.get().is_none(),
            "audio_clip": stop.output == Output::Audio,
        }));
        true
    }

    fn send_stop(&mut self, workers: &Workers<'_>) {
        let Some(s) = &self.active else { return };
        let Some(stop) = s.stopped.get() else { return };
        if self.state.has_queued_stop() {
            self.state.on_recording_started(s.id, stop.at);
        }
        if let Some(handle) = self.state.begin_stop(stop.at) {
            workers.audio.stop(handle.session_id, stop.at);
        }
    }

    pub fn limit(&mut self, id: u32, at: Instant, workers: &Workers<'_>, pack: SoundPack) {
        if self.state.active_session_id() == Some(id)
            && let Some(handle) = self.state.begin_stop(at)
            && let Some(sp) = workers.sounds
        {
            sp.play_stop(pack, id, handle.canceled);
        }
    }

    pub fn cancel(&mut self, workers: &Workers<'_>) -> CancelTarget {
        let target = self.state.request_cancel();
        let sid = match target {
            CancelTarget::None => return target,
            CancelTarget::Starting(id)
            | CancelTarget::Recording(id)
            | CancelTarget::Transcribing(id) => id,
        };
        if let Some(s) = &self.active {
            s.start_cue_canceled.store(true, Ordering::Release);
        }
        if let Some(sp) = workers.sounds {
            sp.cancel_session(sid);
        }
        workers.engine.wake_cancel();
        if matches!(target, CancelTarget::Transcribing(_)) {
            workers
                .engine
                .send(EngineCmd::CancelSession { session_id: sid });
        } else {
            workers.audio.cancel(sid);
        }
        target
    }

    pub fn lose_test_focus(&mut self, workers: &Workers<'_>) {
        if let Some(test) = self.active.as_ref().and_then(|s| s.test.as_ref()) {
            test.focused.store(false, Ordering::Release);
            self.cancel(workers);
        }
    }

    pub fn engine_finished(&mut self, id: u32, outcome: Outcome, phase: &'static str) -> bool {
        if self.state.on_session_finished(id) == SessionFinishTransition::Ignored {
            return false;
        }
        self.outcome = Some((outcome, phase));
        true
    }

    pub fn audio_ended(&mut self, id: u32, outcome: Outcome) {
        if self.active.as_ref().is_some_and(|s| s.id == id) {
            self.outcome.get_or_insert((outcome, "recording"));
        }
    }

    pub fn shutdown(&mut self, telemetry: &Telemetry) {
        self.finish(telemetry);
    }

    pub fn finish_if_idle(&mut self, telemetry: &Telemetry) {
        if self.state.is_busy() {
            return;
        }
        self.finish(telemetry);
    }

    fn finish(&mut self, telemetry: &Telemetry) {
        let Some(s) = self.active.take() else { return };
        let (outcome, phase) = self
            .outcome
            .take()
            .unwrap_or((Outcome::Canceled, "recording"));
        self.state.record_completed(s.id, outcome.control());
        let now = Instant::now();
        telemetry.emit(Some(s.id), "dictation", serde_json::json!({
            "dictation": s.id, "speech_profile": nemo_daemon::model_store::PROFILE_NAME, "origin": s.origin.name(), "session_kind": s.kind(),
            "outcome": outcome.control(), "result": outcome.result(), "phase": phase,
            "duration_ms": ms(now, s.requested), "stop_to_idle_ms": s.stopped.get().map(|stop| ms(now, stop.at)),
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_only_suppresses_fast_finishes_by_request() {
        assert!(!compact_finish(false, 10.));
        assert!(compact_finish(true, 120.));
        assert!(!compact_finish(true, 120.01));
    }

    #[test]
    fn prewarm_respects_idle_loaded_and_cooldown() {
        let mut c = Coordinator::default();
        let t0 = Instant::now();
        assert!(c.should_prewarm(t0));
        c.last_prewarm_at = Some(t0);
        // Suppressed within cooldown (e.g. rapid Option+Arrow navigation).
        assert!(!c.should_prewarm(t0 + Duration::from_millis(500)));
        // Re-enabled after cooldown expires if still cold & idle.
        assert!(c.should_prewarm(t0 + PREWARM_COOLDOWN));
        // Suppressed once engine is warm.
        c.state.set_engine_loaded(true);
        assert!(!c.should_prewarm(t0 + Duration::from_secs(10)));
        // Suppressed while busy even if cold.
        c.state.set_engine_loaded(false);
        let (_handle, permit) = c.state.begin_start().unwrap();
        assert!(!c.should_prewarm(t0 + Duration::from_secs(10)));
        c.state.on_start_failed(permit.revoke());
        assert!(c.should_prewarm(t0 + Duration::from_secs(10)));
    }

    #[test]
    fn stop_is_ignored_while_idle_or_transcribing() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("events");
        let telemetry = Telemetry::start(Some(&log), false, None).unwrap();
        let mut c = Coordinator::default();
        // Calling stop while idle returns false without touching workers.
        let (handle, permit) = c.state.begin_start().unwrap();
        c.active = Some(Arc::clone(permit.context()));
        let id = handle.session_id;
        assert!(c.state.on_recording_started(id, Instant::now()));
        c.state.begin_stop(Instant::now()).unwrap();
        assert_eq!(c.state.activity(), Activity::Transcribing);
        // While transcribing, state cannot accept another stop or start.
        assert!(c.state.begin_start().is_none());
        assert!(c.state.begin_stop(Instant::now()).is_none());
        c.state.on_stream_closed(permit.revoke(), Instant::now());
        assert!(c.engine_finished(id, Outcome::Dispatched, "delivery"));
        c.finish_if_idle(&telemetry);
        assert_eq!(c.state.activity(), Activity::Idle);
        telemetry.shutdown();
    }
    #[test]
    fn terminal_event_once_after_close_and_stale_results_are_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("events");
        let telemetry = Telemetry::start(Some(&log), false, None).unwrap();
        let mut c = Coordinator::default();
        let (handle, permit) = c.state.begin_start().unwrap();
        c.active = Some(Arc::clone(permit.context()));
        let id = handle.session_id;
        assert!(c.state.on_recording_started(id, Instant::now()));
        c.state.begin_stop(Instant::now()).unwrap();
        assert!(c.engine_finished(id, Outcome::Dispatched, "delivery"));
        c.finish_if_idle(&telemetry);
        assert!(c.state.last_completed().is_none());
        assert!(!c.engine_finished(id, Outcome::Failed, "transcription"));
        c.state.on_stream_closed(permit.revoke(), Instant::now());
        c.finish_if_idle(&telemetry);
        c.finish_if_idle(&telemetry);
        assert_eq!(c.state.last_completed().unwrap().outcome, "delivered");
        let (_, next) = c.state.begin_start().unwrap();
        c.active = Some(Arc::clone(next.context()));
        assert!(!c.engine_finished(id, Outcome::Failed, "transcription"));
        let id = next.session_id();
        c.state.on_audio_terminated(next.revoke());
        c.audio_ended(id, Outcome::Empty);
        c.finish_if_idle(&telemetry);
        assert_eq!(c.state.last_completed().unwrap().outcome, "empty");
        telemetry.shutdown();
        let events: Vec<serde_json::Value> = std::fs::read_to_string(log)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["result"], "paste_dispatched");
        assert_eq!(events[0]["phase"], "delivery");
        assert_eq!(events[1]["result"], "empty");
        assert_eq!(events[1]["phase"], "recording");
    }
}
