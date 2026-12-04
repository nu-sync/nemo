//! Dictation survives a broken engine.
//!
//! A failure demotes the selected runtime for the rest of the session. Nemo Fast
//! returns to the previously configured MLX or Rust/Metal profile. Standard MLX
//! Audio takes over for the Rust/Metal profile, and the included engine takes over for
//! standard MLX Audio. Status and telemetry record the reason.
//!
//! Retrying is deliberately not free: a failed load costs seconds on the hot path of a
//! dictation, so the demotion is sticky until the configuration changes or Nemo restarts.

use crate::{
    audio::{RecordingPreview, RecordingWork},
    backend::{Backend, Process},
    config::{Backend as Engine, Config, SpeechProfile},
};
use anyhow::{Context, Result};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

/// What the daemon reports about which engine is actually serving, when that differs
/// from the one the user selected.
pub type Status = Arc<Mutex<Option<Recovery>>>;

#[derive(Clone, Copy)]
pub struct Recovery {
    failed: SpeechProfile,
    active: SpeechProfile,
}

impl Recovery {
    pub fn label(self) -> &'static str {
        match self.active {
            SpeechProfile::MlxAudio => "Using MLX Audio",
            SpeechProfile::RustMetal => "Using Rust/Metal",
            SpeechProfile::NemoSpeech => "Using built-in",
            SpeechProfile::NemoFast => "Using Nemo Fast",
        }
    }
}

impl std::fmt::Display for Recovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} failed; using {}",
            self.failed.label(),
            self.active.label()
        )
    }
}

/// The selected runtime and its fallback, if configured.
pub struct Engines {
    primary: Backend,
    fallback: Option<Backend>,
    demoted: Option<String>,
    status: Status,
}

impl Engines {
    /// Build both engines up front so a failure needs no setup on the hot path. The
    /// fallback shares the primary's process slot: only one engine runs at a time, so a
    /// demotion costs a load but never doubles resident memory.
    pub fn new(config: Config, process: Process, status: Status) -> Result<Self> {
        let fallback_config = if config.nemo_fast {
            let mut alternate = config.clone();
            alternate.nemo_fast = false;
            // A removed native launcher must not hide installed standard MLX.
            if alternate.rust_metal && !alternate.rust_metal_available() {
                alternate.select_backend(Engine::MlxAudio);
            }
            Some(alternate)
        } else if config.speech_profile() == SpeechProfile::RustMetal {
            let mut standard = config.clone();
            standard.select_backend(Engine::MlxAudio);
            Some(standard)
        } else {
            config.included()
        };
        let fallback = fallback_config
            .map(|fallback| Backend::new(fallback, process.clone()))
            .transpose()?;
        Ok(Self {
            primary: Backend::new(config, process)?,
            fallback,
            demoted: None,
            status,
        })
    }

    #[cfg(test)]
    pub(crate) fn fake(primary: Backend, fallback: Option<Backend>) -> Self {
        Self {
            primary,
            fallback,
            demoted: None,
            status: Status::default(),
        }
    }

    /// The replay caller reuses its interrupt flag across files. Give the Stop
    /// clock its own lifetime so it expires before the next file's preparation.
    pub fn replay_stop(
        &self,
        stopped: std::time::Instant,
        audio: std::time::Duration,
    ) -> Arc<AtomicBool> {
        let owner = Arc::new(AtomicBool::new(false));
        if self.primary.runtime_profile() == SpeechProfile::NemoFast {
            self.primary.process.begin_fast_stop(stopped, audio, &owner);
        }
        owner
    }

    /// Whether an engine is loaded and answering.
    pub fn loaded(&self) -> bool {
        self.primary.loaded()
    }

    pub fn recording_work(&self, recording: &Arc<RecordingPreview>, work: RecordingWork) {
        let engine = if self.demoted.is_none() {
            &self.primary
        } else if let Some(mlx) = self
            .fallback
            .as_ref()
            .filter(|fallback| fallback.backend() == Engine::MlxAudio)
        {
            mlx
        } else {
            return;
        };
        if engine.runtime_profile() == SpeechProfile::NemoFast {
            if work == RecordingWork::Chunk {
                engine.stream_audio(recording);
            }
            return;
        }
        match work {
            RecordingWork::Chunk => {}
            RecordingWork::Preview | RecordingWork::PausePreview { .. } => {
                engine.start_preview(recording, work);
            }
            RecordingWork::Started | RecordingWork::SpeechBoundary => engine.hold_gpu(),
        }
    }

    /// Stop the running engine, whichever one it is.
    pub fn unload(&mut self) -> bool {
        let primary = self.primary.unload();
        primary | self.fallback.as_mut().is_some_and(Backend::unload)
    }

    /// Load the engine that will serve the next request.
    pub fn ready(&mut self, canceled: &AtomicBool) -> Result<bool> {
        if self.demoted.is_none() {
            match self.primary.ready(canceled) {
                Ok(reused) => return Ok(reused),
                Err(error) if self.can_fall_back(canceled, &error) => {
                    self.demote(&error, canceled)?
                }
                Err(error) => return Err(error),
            }
        }
        self.serve_fallback(|fallback| fallback.ready(canceled))
            .map(|reused| {
                // The selected engine was replaced, so it did not get reused.
                let _ = reused;
                false
            })
    }

    /// Transcribe with the selected engine or retry with its fallback on failure.
    pub fn transcribe(
        &mut self,
        audio: Vec<u8>,
        canceled: &AtomicBool,
        hint: &crate::audio::RecordingHint,
    ) -> Result<String> {
        if self.demoted.is_some() {
            return self.transcribe_fallback(audio, canceled, hint);
        }
        // Only copy the audio when a second engine exists to try it on.
        let retry = self.fallback.is_some().then(|| audio.clone());
        match self.primary.transcribe(audio, canceled, hint) {
            Ok(text) => Ok(text),
            Err(error) if retry.is_some() && self.can_fall_back(canceled, &error) => {
                let audio = retry.expect("checked above");
                if self.primary.runtime_profile() == SpeechProfile::NemoFast
                    && !crate::backend::fits_standard_request(&audio)
                {
                    return Err(
                        error.context("This recording exceeds the alternate engine's limits")
                    );
                }
                self.demote(&error, canceled)?;
                self.transcribe_fallback(audio, canceled, hint)
                    .with_context(|| {
                        format!(
                            "The selected engine failed ({error:#}) and the fallback engine failed too"
                        )
                    })
            }
            Err(error) => Err(error),
        }
    }

    fn transcribe_fallback(
        &mut self,
        audio: Vec<u8>,
        canceled: &AtomicBool,
        hint: &crate::audio::RecordingHint,
    ) -> Result<String> {
        self.serve_fallback(|fallback| {
            let no_hint = crate::audio::RecordingHint::default();
            let hint = if fallback.backend() == Engine::MlxAudio {
                hint
            } else {
                &no_hint
            };
            fallback.transcribe(audio, canceled, hint)
        })
    }

    fn serve_fallback<T>(&mut self, run: impl FnOnce(&mut Backend) -> Result<T>) -> Result<T> {
        let fallback = self.fallback.as_mut().context(
            "No fallback engine is configured; select the included engine in configuration",
        )?;
        run(fallback)
    }

    /// Cancellation and silence do not justify sending the recording to a second engine.
    fn can_fall_back(&self, canceled: &AtomicBool, error: &anyhow::Error) -> bool {
        // A fresh Fast install downloads only one checkpoint. Keep the primary
        // error and allow retry if the alternate weights were never installed.
        let available = self.fallback.as_ref().is_some_and(|fallback| {
            self.primary.runtime_profile() != SpeechProfile::NemoFast || fallback.assets_present()
        });
        should_fall_back(
            available,
            canceled.load(Ordering::Acquire)
                || self.primary.process.check_dictation().is_err()
                || !crate::backend::at_fault(error),
            &error.to_string(),
        )
    }

    fn demote(&mut self, error: &anyhow::Error, canceled: &AtomicBool) -> Result<()> {
        let reason = format!("{error:#}");
        let selected = self.primary.backend();
        let failed_profile = self.primary.runtime_profile();
        let fallback = self.fallback.as_ref().expect("fallback checked");
        let standing_in = fallback.backend();
        let fallback_profile = fallback.runtime_profile();
        self.primary.process.stop_confirmed()?;
        // Retirement may take time. Honor cancellation even when the worker
        // is still processing a preload with its own independent flag.
        anyhow::ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        self.primary.process.begin_retry()?;
        let kept = crate::backend::log::keep_failure(&self.primary.process.log_dir())
            .ok()
            .flatten();
        crate::telemetry::emit(
            "backend_demoted",
            serde_json::json!({
                "engine": selected.label(),
                "fallback": standing_in.label(),
                "failed_profile": failed_profile.label(),
                "fallback_profile": fallback_profile.label(),
                "reason": reason,
                "log": kept,
            }),
        );
        *self.status.lock().unwrap() = Some(Recovery {
            failed: failed_profile,
            active: fallback_profile,
        });
        self.demoted = Some(reason);
        Ok(())
    }
}

/// The whole decision, kept separate from the process handling so every combination can
/// be checked without spawning an engine.
pub(crate) fn should_fall_back(has_fallback: bool, canceled: bool, error: &str) -> bool {
    has_fallback && !canceled && !error.contains("Canceled")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_falls_back_only_when_there_is_something_behind_it() {
        assert!(should_fall_back(true, false, "helper missing"));
        assert!(!should_fall_back(false, false, "helper missing"));
    }

    #[test]
    fn cancellation_is_never_treated_as_a_failure() {
        assert!(!should_fall_back(true, true, "helper missing"));
        assert!(!should_fall_back(true, false, "Canceled"));
    }

    #[test]
    fn an_engine_that_already_reported_its_own_failure_is_not_retried() {
        // The fallback's own error must not look like a reason to fall back again; there
        // is nothing behind the included engine.
        assert!(!should_fall_back(false, false, "loading timed out"));
    }

    #[test]
    fn a_canceled_request_is_not_an_engine_failure() {
        let canceled = AtomicBool::new(true);
        let error = anyhow::anyhow!("Canceled");
        // No fallback is configured here, so the guard is exercised through its
        // cancellation branch only.
        let engines = Engines {
            primary: Backend::new(Config::default(), Process::default()).unwrap(),
            fallback: None,
            demoted: None,
            status: Status::default(),
        };
        assert!(!engines.can_fall_back(&canceled, &error));
    }

    #[test]
    fn a_dictation_with_no_speech_keeps_the_selected_engine() {
        use crate::backend::fake;
        let (primary, server) = fake::engine(fake::NO_SPEECH);
        let (fallback, _unused) = fake::engine(fake::NO_SPEECH);
        let mut engines = Engines::fake(primary, Some(fallback));
        let error = engines
            .transcribe(fake::wav(), &AtomicBool::new(false), &Default::default())
            .unwrap_err();
        server.join().unwrap();
        assert_eq!(error.to_string(), "No speech recognized");
        assert!(engines.demoted.is_none());
        assert!(engines.status.lock().unwrap().is_none());
        assert!(engines.loaded(), "the selected engine stays loaded");
    }

    #[test]
    fn the_included_engine_is_only_a_fallback_when_another_is_selected() {
        let bundled = Config {
            backend: Engine::NemoSpeech,
            ..Config::default()
        };
        assert!(bundled.included().is_none());
        let config = Config {
            backend: Engine::MlxAudio,
            ..Config::default()
        };
        let included = config.included().expect("a fallback exists");
        assert_eq!(included.backend, Engine::NemoSpeech);
        assert_eq!(included.runtime, Config::default().runtime);
        assert_eq!(included.model, crate::model::Store::managed().decoder());
    }

    #[test]
    fn nemo_fast_preserves_the_native_fallback_and_its_options() {
        let config = Config {
            nemo_fast: true,
            rust_metal: true,
            rust_metal_continuation: true,
            rust_metal_runtime: Some("/usr/bin/true".into()),
            nemo_fast_runtime: Some("/fast".into()),
            nemo_fast_model: Some("/weights".into()),
            ..Config::default()
        };
        config.validate().unwrap();
        let command = crate::backend::engine(&config).command(1234, "test");
        let args: Vec<_> = command.get_args().map(|s| s.to_str().unwrap()).collect();
        assert!(
            args.windows(4)
                .any(|w| w == ["/fast", "serve", "--asr-model", "/weights"])
        );
        assert!(!args.contains(&"--mtp-draft"));
        let engines = Engines::new(config, Process::default(), Status::default()).unwrap();
        assert_eq!(engines.primary.runtime_profile(), SpeechProfile::NemoFast);
        assert_eq!(
            engines.fallback.unwrap().runtime_profile(),
            SpeechProfile::RustMetal
        );
    }

    #[test]
    fn missing_native_launcher_does_not_hide_the_standard_mlx_fallback() {
        let root = tempfile::tempdir().unwrap();
        let config = Config {
            nemo_fast: true,
            rust_metal: true,
            rust_metal_runtime: Some(root.path().join("missing-native")),
            ..Config::default()
        };
        let engines = Engines::new(config, Process::default(), Status::default()).unwrap();
        assert_eq!(
            engines.fallback.unwrap().runtime_profile(),
            SpeechProfile::MlxAudio
        );
    }

    #[test]
    fn fast_without_an_installed_fallback_keeps_its_primary_error() {
        let root = tempfile::tempdir().unwrap();
        let config = Config {
            nemo_fast: true,
            runtime: root.path().join("absent"),
            nemo_fast_runtime: Some(root.path().join("missing-fast")),
            nemo_fast_model: Some(root.path().join("missing-weights")),
            mlx_runtime: Some(root.path().join("missing-mlx")),
            ..Config::default()
        };
        let mut engines = Engines::new(config, Process::default(), Status::default()).unwrap();
        assert!(engines.ready(&AtomicBool::new(false)).is_err());
        assert!(engines.demoted.is_none());
    }

    #[test]
    fn a_missing_rust_metal_launcher_can_fall_back_to_standard_mlx() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            rust_metal: true,
            rust_metal_runtime: Some(dir.path().join("missing.sh")),
            ..Config::default()
        };
        let error = config.check_assets().unwrap_err();
        let engines = Engines::new(config, Process::default(), Status::default()).unwrap();
        assert_eq!(engines.primary.backend(), Engine::MlxAudio);
        assert_eq!(engines.primary.runtime_profile(), SpeechProfile::RustMetal);
        let fallback = engines.fallback.as_ref().unwrap();
        assert_eq!(fallback.backend(), Engine::MlxAudio);
        assert_eq!(fallback.runtime_profile(), SpeechProfile::MlxAudio);
        assert!(engines.can_fall_back(&AtomicBool::new(false), &error));
    }
}
