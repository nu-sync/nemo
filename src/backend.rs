mod deadline;
pub(crate) mod log;
mod stream;
use crate::config::{self, Config};
use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::{Client, multipart};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{self, Read},
    net::TcpListener,
    os::unix::process::CommandExt,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
pub(crate) use stream::Stream;

/// How long the MLX helper keeps the GPU at speed after a recording starts, after each
/// recording preview and after a pause in speech, unless another request arrives first.
/// The GPU powers down within 50 ms of going idle and climbs back through its frequency
/// states inside the next request: on the M5 Max a final request after 0.2 to 1 second of
/// idle was 6-12% slower. Holding costs about 5 W. 2.5 seconds reaches from the start of a
/// recording to its first preview, and from one preview to the next.
const GPU_HOLD_MS: &str = "2500";
const GPU_HOLD_HEADER: &str = "x-nemo-hold-ms";

/// A request that ended without the engine being at fault: it was canceled before it
/// reached the engine, or its audio held nothing to transcribe. The engine stays loaded
/// and stays selected.
#[derive(Debug)]
pub struct Blameless(&'static str);

impl std::fmt::Display for Blameless {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for Blameless {}

/// Whether an error is a reason to retire the engine or fall back from it.
pub fn at_fault(error: &anyhow::Error) -> bool {
    error.downcast_ref::<Blameless>().is_none()
}

fn blameless(holds: bool, why: &'static str) -> Result<()> {
    if holds {
        Ok(())
    } else {
        Err(Blameless(why).into())
    }
}

#[derive(Default)]
enum ProcessState {
    #[default]
    Unloaded,
    Starting(Child),
    Ready {
        child: Child,
        base: String,
    },
    Shutdown,
    // Never reuse a slot whose previous owner could not be confirmed dead.
    RetirementFailed,
}

impl ProcessState {
    fn running(&mut self) -> Result<bool> {
        let child = match self {
            Self::Starting(child) | Self::Ready { child, .. } => child,
            Self::Unloaded | Self::Shutdown => return Ok(false),
            Self::RetirementFailed => bail!("Cannot confirm helper exit. Reopen Nemo."),
        };
        if !helper_exited(child)? {
            return Ok(true);
        }
        self.retire(false)?;
        Ok(false)
    }

    fn retire(&mut self, shutdown: bool) -> Result<bool> {
        self.retire_with(shutdown, Child::wait)
    }

    fn retire_with(
        &mut self,
        shutdown: bool,
        wait: impl FnOnce(&mut Child) -> io::Result<std::process::ExitStatus>,
    ) -> Result<bool> {
        ensure!(
            !matches!(self, Self::RetirementFailed),
            "Cannot confirm helper exit. Reopen Nemo."
        );
        let terminal = shutdown || matches!(self, Self::Shutdown);
        // Hold the slot through wait. Any error leaves it closed, even if a second
        // stop or a fallback load follows. Never signal an uncertain PID again.
        let previous = std::mem::replace(self, Self::RetirementFailed);
        let loaded = matches!(previous, Self::Ready { .. });
        if let Self::Starting(mut child) | Self::Ready { mut child, .. } = previous {
            // The unreaped leader reserves the group ID until wait. The helper
            // and its cached scorer both belong to this private group.
            crate::telemetry::emit(
                "helper_termination_requested",
                serde_json::json!({"helper_pid": child.id()}),
            );
            let group = unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
            let group_error = (group != 0).then(io::Error::last_os_error);
            let _ = child.kill();
            let result = wait(&mut child);
            crate::telemetry::emit(
                "helper_exit",
                serde_json::json!({"helper_pid": child.id(), "confirmed": result.is_ok()}),
            );
            result.context("Cannot confirm inference helper exit")?;
            if let Some(error) = group_error
                && error.raw_os_error() != Some(libc::ESRCH)
            {
                // macOS can report EPERM for a group containing only the exited
                // leader. After reaping, only check existence. Never signal again.
                let missing = unsafe { libc::killpg(child.id() as libc::pid_t, 0) } != 0
                    && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
                if !missing {
                    return Err(error).context("Cannot stop inference helper group");
                }
            }
        }
        *self = if terminal {
            Self::Shutdown
        } else {
            Self::Unloaded
        };
        Ok(loaded)
    }
}

// Observe exit without consuming the leader's identity before group retirement.
fn helper_exited(child: &Child) -> io::Result<bool> {
    loop {
        // The no-status result may leave the structure untouched on Unix.
        let mut status: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let result = unsafe {
            libc::waitid(
                libc::P_PID,
                child.id(),
                &mut status,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if result == 0 {
            return Ok(unsafe { status.si_pid() } != 0);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[derive(Clone, Default)]
pub struct Process {
    state: Arc<Mutex<ProcessState>>,
    budget: Arc<Mutex<Option<deadline::Budget>>>,
    cli_logs: bool,
}

impl Process {
    /// A standalone transcription must not rotate the running daemon's log.
    /// Explicit isolated replay directories retain their historical layout.
    pub fn for_transcription() -> Self {
        Self {
            cli_logs: std::env::var_os("NEMO_DATA_DIR").is_none()
                || crate::control::socket().exists(),
            ..Self::default()
        }
    }

    pub(crate) fn log_dir(&self) -> std::path::PathBuf {
        let data = config::data_dir();
        if self.cli_logs {
            data.join("cli")
        } else {
            data
        }
    }

    pub fn stop_confirmed(&self) -> Result<()> {
        self.state.lock().unwrap().retire(false).map(|_| ())
    }

    pub fn shutdown(&self) {
        if let Err(error) = self.state.lock().unwrap().retire(true) {
            eprintln!("Inference shutdown failed: {error:#}");
        }
    }

    fn start(&self, command: &mut Command, canceled: &AtomicBool) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        ensure!(
            matches!(*state, ProcessState::Unloaded) && !canceled.load(Ordering::Acquire),
            "Canceled"
        );
        self.load_remaining()?;
        let child = command
            .process_group(0)
            .spawn()
            .context("Cannot start inference runtime")?;
        crate::telemetry::emit(
            "helper_started",
            serde_json::json!({"helper_pid":child.id()}),
        );
        *state = ProcessState::Starting(child);
        Ok(())
    }

    fn running(&self) -> Result<bool> {
        self.state.lock().unwrap().running()
    }

    fn mark_ready(&self, base: String, canceled: &AtomicBool) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        ensure!(
            !canceled.load(Ordering::Acquire) && state.running()?,
            "Canceled"
        );
        ensure!(
            matches!(*state, ProcessState::Starting(_)),
            "Inference runtime is not starting"
        );
        self.request_remaining()?;
        let ProcessState::Starting(child) = std::mem::take(&mut *state) else {
            unreachable!();
        };
        *state = ProcessState::Ready { child, base };
        Ok(())
    }

    /// UI polling must never wait behind process startup or retirement.
    pub fn loading(&self) -> bool {
        self.state
            .try_lock()
            .is_ok_and(|state| matches!(*state, ProcessState::Starting(_)))
    }

    /// Whether the engine is loaded and still running.
    pub fn loaded(&self) -> bool {
        self.endpoint().ok().flatten().is_some()
    }

    fn endpoint(&self) -> Result<Option<String>> {
        Ok(self.endpoint_with_pid()?.map(|(base, _)| base))
    }

    fn endpoint_with_pid(&self) -> Result<Option<(String, u32)>> {
        let mut state = self.state.lock().unwrap();
        if state.running()?
            && let ProcessState::Ready { base, child } = &*state
        {
            return Ok(Some((base.clone(), child.id())));
        }
        Ok(None)
    }
}

/// What one inference engine contributes to a load.
///
/// Every engine is a helper process speaking the same loopback contract (`GET /health`,
/// `POST /v1/audio/transcriptions`), so process ownership, readiness, cancellation, the
/// request and its telemetry are shared in [`Backend`]. An engine supplies only what
/// differs: the assets it needs, how it is launched, and the record that identifies it.
pub trait Engine: Send {
    fn kind(&self) -> config::Backend;
    fn runtime_profile(&self) -> config::SpeechProfile;

    /// Fails before anything is spawned when the engine cannot possibly load.
    fn check_assets(&self) -> Result<()>;

    /// The sandboxed command that serves the contract on `127.0.0.1:port`.
    fn command(&self, port: u16, key: &str) -> Command;

    /// Every option that changes what this engine computes, so a latency is never
    /// attributed to an engine whose settings went unrecorded.
    fn identity(&self) -> serde_json::Value;
}

/// The engine the configuration selects. Chosen once per [`Backend`]; nothing above
/// this function learns which engine it got.
pub fn engine(config: &Config) -> Box<dyn Engine> {
    match config.backend {
        config::Backend::NemoSpeech => Box::new(NemoSpeech(config.clone())),
        config::Backend::MlxAudio => Box::new(MlxAudio(config.clone())),
    }
}

fn serve(mut command: Command, model: &std::path::Path, port: u16, key: &str) -> Command {
    command.args(["serve", "--asr-model"]).arg(model).args([
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--api-key",
        key,
    ]);
    command
}

/// The bundled NeMo-Speech.cpp runtime on Metal. It cannot speculate: the runtime
/// forces `mtp_draft` to 0 off CUDA, so the flag is pinned rather than configurable.
struct NemoSpeech(Config);

impl Engine for NemoSpeech {
    fn kind(&self) -> config::Backend {
        config::Backend::NemoSpeech
    }

    fn runtime_profile(&self) -> config::SpeechProfile {
        self.0.speech_profile()
    }

    fn check_assets(&self) -> Result<()> {
        self.0.check_assets()
    }

    fn command(&self, port: u16, key: &str) -> Command {
        let config = &self.0;
        let mut command = serve(
            crate::network::inference_command(&config.runtime_path()),
            &config.model_path(),
            port,
            key,
        );
        command.args([
            "--device",
            "metal",
            "--threads",
            "4",
            "--no-ui",
            "--asr.backend.threads",
            &config.inference_threads.to_string(),
            "--asr.salm.max_sequences",
            "1",
            "--asr.salm.n_ctx_per_sequence",
            "8192",
            "--asr.salm.max_context",
            "8192",
            "--asr.salm.n_batch",
            "512",
            "--asr.salm.encoder_max_batch",
            &config.encoder_batch_size.to_string(),
            "--asr.salm.max_new_tokens",
            "4096",
            "--asr.salm.mtp_draft",
            "0",
            "--write-timeout",
            "300",
            "--max-upload-mb",
            "64",
        ]);
        if !config.model_warmup {
            command.arg("--no-warmup");
        }
        command
    }

    fn identity(&self) -> serde_json::Value {
        serde_json::json!({
            "engine": self.kind().label(),
            "runtime_profile": self.runtime_profile().label(),
            "runtime": self.0.runtime_path(),
            "model": self.0.model_path(),
            "mtp_draft_tokens": 0,
            "inference_threads": self.0.inference_threads,
            "encoder_batch_size": self.0.encoder_batch_size,
            "model_warmup": self.0.model_warmup,
        })
    }
}

/// The MLX-Audio helper with MTP speculative decoding. It takes only the options it
/// implements; the bundled runtime's tuning flags mean nothing to it and are not sent.
struct MlxAudio(Config);

fn fast_environment(command: &mut Command, projection: Option<&str>, wired: Option<&str>) {
    if let Some(mode @ ("auto" | "mlx" | "direct" | "packed")) = projection {
        command.env("NEMO_FAST_PROJECTION", mode);
    }
    if let Some(bytes) = wired.and_then(|value| value.parse::<u64>().ok()) {
        command.env("NEMO_MLX_WIRED", bytes.to_string());
    }
}

impl Engine for MlxAudio {
    fn kind(&self) -> config::Backend {
        config::Backend::MlxAudio
    }

    fn runtime_profile(&self) -> config::SpeechProfile {
        self.0.speech_profile()
    }

    fn check_assets(&self) -> Result<()> {
        self.0.check_assets()
    }

    fn command(&self, port: u16, key: &str) -> Command {
        let mut command = serve(
            crate::network::helper_inference_command(&self.0.runtime_path()),
            &self.0.model_path(),
            port,
            key,
        );
        if !self.0.nemo_fast {
            command.args(["--mtp-draft", &self.0.mtp_draft().to_string()]);
        } else if self.0.uses_bundled_fast() {
            fast_environment(
                &mut command,
                std::env::var("NEMO_FAST_PROJECTION").ok().as_deref(),
                std::env::var("NEMO_MLX_WIRED").ok().as_deref(),
            );
            if self.0.quiet_previews {
                command.arg("--quiet-previews");
            }
        }
        command
    }

    fn identity(&self) -> serde_json::Value {
        serde_json::json!({
            "engine": self.kind().label(),
            "runtime_profile": self.runtime_profile().label(),
            "runtime": self.0.runtime_path(),
            "model": self.0.model_path(),
            "mtp_draft_tokens": (!self.0.nemo_fast).then(|| self.0.mtp_draft()),
            "rust_metal_continuation": self.0.uses_rust_continuation(),
            "quiet_previews": self.0.uses_bundled_fast() && self.0.quiet_previews,
        })
    }
}

pub struct Backend {
    engine: Box<dyn Engine>,
    pub process: Process,
    key: String,
    client: Client,
    scheduled_preview_tags: bool,
}

impl Backend {
    pub fn new(config: Config, process: Process) -> Result<Self> {
        let mut random = [0_u8; 24];
        File::open("/dev/urandom")?.read_exact(&mut random)?;
        let key = random.iter().map(|byte| format!("{byte:02x}")).collect();
        Ok(Self {
            engine: engine(&config),
            process,
            key,
            scheduled_preview_tags: config.uses_rust_continuation(),
            client: Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(300))
                .build()?,
        })
    }

    pub fn loaded(&self) -> bool {
        self.process.loaded()
    }

    /// The engine this process runs, for status and for telemetry that has to attribute a
    /// latency to a specific engine.
    pub fn backend(&self) -> crate::config::Backend {
        self.engine.kind()
    }

    pub fn assets_present(&self) -> bool {
        self.engine.check_assets().is_ok()
    }

    pub fn runtime_profile(&self) -> config::SpeechProfile {
        self.engine.runtime_profile()
    }

    pub fn unload(&mut self) -> bool {
        self.process
            .state
            .lock()
            .unwrap()
            .retire(false)
            .unwrap_or_else(|error| {
                eprintln!("Inference unload failed: {error:#}");
                false
            })
    }

    /// Wake the GPU and have the helper keep it at speed for the request that follows.
    pub fn hold_gpu(&self) {
        if let Ok(Some(base)) = self.process.endpoint() {
            let _ = self
                .client
                .post(format!("{base}/v1/gpu/wake"))
                .bearer_auth(&self.key)
                .header(GPU_HOLD_HEADER, GPU_HOLD_MS)
                .timeout(Duration::from_millis(50))
                .send();
        }
    }

    pub fn start_preview(
        &self,
        recording: &Arc<crate::audio::RecordingPreview>,
        work: crate::audio::RecordingWork,
    ) {
        let Some((index, samples, rate)) = recording.take_prefix(work) else {
            return;
        };
        let Ok(Some(base)) = self.process.endpoint() else {
            recording.finished();
            return;
        };
        let pause = matches!(work, crate::audio::RecordingWork::PausePreview { .. })
            .then(|| recording.pause_tag(index));
        let scheduled_partial = if self.scheduled_preview_tags {
            recording.track_scheduled_preview(pause.is_none().then_some(index))
        } else {
            None
        };
        let seed = recording.seed_for(index);
        let recording = Arc::downgrade(recording);
        let client = self.client.clone();
        let key = self.key.clone();
        thread::spawn(move || {
            #[derive(Deserialize)]
            struct Preview {
                tokens: Vec<u32>,
            }
            let tokens = crate::audio::wav(&samples, rate)
                .ok()
                .filter(|_| recording.strong_count() > 0)
                .and_then(|wav| {
                    let mut request = client
                        .post(format!("{base}/v1/audio/preview"))
                        .bearer_auth(key)
                        .header("content-type", "audio/wav")
                        .header(GPU_HOLD_HEADER, GPU_HOLD_MS)
                        .timeout(Duration::from_secs(3))
                        .body(wav);
                    if let Some(pause) = &pause {
                        request = request.header("X-Nemo-Pause-Preview", pause);
                    }
                    if let Some(tag) = &scheduled_partial {
                        request = request.header("X-Nemo-Scheduled-Preview", tag);
                    }
                    if !seed.is_empty() {
                        request =
                            request.header("X-Nemo-Preview", serde_json::to_string(&seed).ok()?);
                    }
                    request
                        .send()
                        .and_then(|r| r.error_for_status())
                        .and_then(|r| r.json::<Preview>())
                        .ok()
                })
                .map(|preview| preview.tokens);
            if let Some(recording) = recording.upgrade() {
                if let Some(tokens) = tokens
                    && pause.is_none()
                    && tokens.len() <= crate::audio::RecordingPreview::token_limit(index)
                {
                    recording.publish(index, tokens);
                }
                // Whatever the answer, the next preview may now be sent.
                recording.finished();
            }
        });
    }

    pub fn ready(&mut self, canceled: &AtomicBool) -> Result<bool> {
        blameless(!canceled.load(Ordering::Acquire), "Canceled")?;
        if self.process.endpoint()?.is_some() {
            return Ok(true);
        }
        let started = Instant::now();
        crate::telemetry::emit(
            "model_load_started",
            serde_json::json!({"runtime_profile": self.runtime_profile().label()}),
        );
        let result = self.load(canceled);
        // Expiry or cancellation can arrive during health polling, even for
        // a preload whose caller will never submit a transcription.
        if result.is_err() {
            self.unload();
        }
        crate::telemetry::emit_result(
            "model_load",
            &result,
            serde_json::json!({
                "engine": self.backend().label(),
                "runtime_profile": self.runtime_profile().label(),
                "identity": self.engine.identity(),
                "load_ms": started.elapsed().as_secs_f64() * 1000.0,
            }),
        );
        result.map(|()| false)
    }

    fn load(&mut self, canceled: &AtomicBool) -> Result<()> {
        self.unload();
        self.engine.check_assets()?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        drop(listener);
        let logs = self.process.log_dir();
        fs::create_dir_all(&logs)?;
        let log = log::open(&logs).context("Cannot preserve inference diagnostics")?;
        let mut command = self.engine.command(port, &self.key);
        command
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        self.process.start(&mut command, canceled)?;
        let base = format!("http://127.0.0.1:{port}");
        let start = Instant::now();
        loop {
            if canceled.load(Ordering::Acquire) {
                bail!("Canceled");
            }
            ensure!(
                self.process.running()?,
                "Inference runtime exited. See {}",
                logs.join("inference.log").display()
            );
            let mut poll = Duration::from_millis(500);
            if let Some(remaining) = self.process.load_remaining()? {
                poll = poll.min(remaining);
            }
            if let Ok(mut response) = self
                .client
                .get(format!("{base}/health"))
                .timeout(poll)
                .send()
                && response.status().is_success()
                && (self.runtime_profile() != config::SpeechProfile::NemoFast
                    || response.copy_to(&mut io::sink()).is_ok())
            {
                self.process.mark_ready(base, canceled)?;
                return Ok(());
            }
            if start.elapsed() > Duration::from_secs(120) {
                bail!(
                    "Model loading timed out. See {}",
                    logs.join("inference.log").display()
                );
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn transcribe(
        &mut self,
        audio: Vec<u8>,
        canceled: &AtomicBool,
        hint: &crate::audio::RecordingHint,
    ) -> Result<String> {
        let started = Instant::now();
        let mut audio_seconds = None;
        let mut model_load_ms = None;
        let mut reused_model = false;
        let mut request_started = None;
        let mut nemo_fast_mode = None;
        let mut nemo_fast_decision = None;
        let mut preview_work_ms = None;
        let mut pending_ms = None;
        let mut updates = None;
        let result = (|| {
            let fast = self.runtime_profile() == config::SpeechProfile::NemoFast;
            // A full-length mono PCM16 capture at 192 kHz is just under 384 MiB.
            let max_bytes = if fast {
                384 * 1024 * 1024
            } else {
                STANDARD_BYTES
            };
            blameless(
                audio.len() <= max_bytes,
                "WAV input exceeds the engine size limit",
            )?;
            let wav = hound::WavReader::new(std::io::Cursor::new(&audio))
                .map_err(|_| Blameless("Input must be a readable WAV file"))?;
            blameless(
                wav.spec().sample_rate > 0 && wav.duration() > 0,
                "WAV input is empty",
            )?;
            let seconds = wav.duration() as f64 / wav.spec().sample_rate as f64;
            audio_seconds = Some(seconds);
            blameless(
                seconds
                    <= if fast {
                        config::FAST_LIMIT.as_secs_f64()
                    } else {
                        STANDARD_SECONDS
                    },
                "WAV input exceeds the engine dictation limit",
            )?;
            let loading = Instant::now();
            let ready = self.ready(canceled);
            model_load_ms = Some(loading.elapsed().as_secs_f64() * 1000.0);
            reused_model = ready?;
            if reused_model {
                model_load_ms = Some(0.0);
            }
            blameless(!canceled.load(Ordering::Acquire), "Canceled")?;
            request_started = Some(Instant::now());
            let (base, helper_pid) = self
                .process
                .endpoint_with_pid()?
                .context("Inference runtime is not ready")?;
            let mut request = self
                .client
                .post(format!("{base}/v1/audio/transcriptions"))
                .bearer_auth(&self.key);
            if self.runtime_profile() == config::SpeechProfile::NemoFast {
                // The helper also accepts standard multipart. Raw WAV avoids parsing
                // the entire binary recording as an email message after Stop.
                request = request.header("Content-Type", "audio/wav").body(audio);
                if let Some(stream) = &hint.stream {
                    request = request.header("X-Nemo-Session", stream.id);
                }
            } else {
                let part = multipart::Part::bytes(audio)
                    .file_name("recording.wav")
                    .mime_str("audio/wav")?;
                request = request.multipart(
                    multipart::Form::new()
                        .part("file", part)
                        .text("response_format", "json"),
                );
                if !hint.tokens.is_empty() {
                    request =
                        request.header("X-Nemo-Preview", serde_json::to_string(&hint.tokens)?);
                }
                if !hint.alternates.is_empty() {
                    request = request.header(
                        "X-Nemo-Alternate-Previews",
                        serde_json::to_string(&hint.alternates)?,
                    );
                }
                if let Some(pause) = &hint.pause {
                    request = request.header("X-Nemo-Pause-Preview", pause);
                }
                if self.scheduled_preview_tags
                    && let Some(tag) = &hint.scheduled_partial
                {
                    request = request.header("X-Nemo-Scheduled-Preview", tag);
                }
            }
            if let Some(remaining) = self.process.request_remaining()? {
                request = request.timeout(remaining);
            }
            crate::telemetry::emit(
                "final_submitted",
                serde_json::json!({
                    "helper_pid": helper_pid,
                    "session": hint.stream.as_ref().map(|stream| stream.id),
                }),
            );
            let response = request.send().map_err(request_error)?;
            let status = response.status();
            if self.runtime_profile() == config::SpeechProfile::NemoFast {
                let number = |name: &str| {
                    response
                        .headers()
                        .get(name)?
                        .to_str()
                        .ok()?
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && *v >= 0.0)
                };
                preview_work_ms = number("X-Nemo-Earlier");
                pending_ms = number("X-Nemo-Pending");
                updates = response
                    .headers()
                    .get("X-Nemo-Updates")
                    .and_then(|h| h.to_str().ok()?.parse::<u32>().ok());
                // Only log fixed protocol values. Never log arbitrary helper output.
                nemo_fast_decision = Some(
                    match response
                        .headers()
                        .get("X-Nemo-Decision")
                        .map(|h| h.as_bytes())
                    {
                        Some(b"words") => "words",
                        Some(b"speaker") => "speaker",
                        Some(b"score") => "score",
                        Some(b"whole") => "whole",
                        Some(b"segmented") => "segmented",
                        _ => "unknown",
                    },
                );
                nemo_fast_mode = Some(
                    match response.headers().get("X-Nemo-Mode").map(|h| h.as_bytes()) {
                        Some(b"streamed") => "streamed",
                        Some(b"whole") => "whole",
                        _ => "unknown",
                    },
                );
            }
            let body = response.text().map_err(request_error)?;
            self.process.request_remaining()?;
            if status.is_server_error() {
                // An engine that answers 5xx may be broken for good: the bundled runtime's
                // Metal backend stays in an error state after one failed command buffer.
                // Retire it so the next request pays a load instead of failing again.
                self.unload();
            }
            ensure!(status.is_success(), "Transcription failed ({status})");
            blameless(!canceled.load(Ordering::Acquire), "Canceled")?;
            #[derive(Deserialize)]
            struct Transcript {
                text: String,
            }
            let result: Transcript =
                serde_json::from_str(&body).context("Invalid response from inference runtime")?;
            let text = result.text.trim().to_string();
            blameless(!text.is_empty(), "No speech recognized")?;
            Ok(text)
        })();
        let request_ms =
            request_started.map(|start: Instant| start.elapsed().as_secs_f64() * 1000.0);
        let real_time_factor = if result.is_ok() {
            request_ms
                .zip(audio_seconds)
                .map(|(ms, seconds)| ms / 1000.0 / seconds)
        } else {
            None
        };
        crate::telemetry::emit_result(
            "transcription",
            &result,
            serde_json::json!({
                "engine": self.backend().label(),
                "runtime_profile": self.runtime_profile().label(),
                "audio_seconds": audio_seconds,
                "model_load_ms": model_load_ms,
                "request_ms": request_ms,
                "nemo_fast_mode": nemo_fast_mode,
                "nemo_fast_decision": nemo_fast_decision,
                "preview_work_ms": preview_work_ms,
                "pending_ms": pending_ms,
                "preview_updates": updates,
                "total_ms": started.elapsed().as_secs_f64() * 1000.0,
                "reused_model": reused_model,
                "real_time_factor": real_time_factor,
                "preview_tokens": hint.tokens.len(),
            }),
        );
        // Keep the transport error in diagnostics. Killing a helper can close
        // the socket before it replies, but the caller explicitly canceled.
        blameless(!canceled.load(Ordering::Acquire), "Canceled")?;
        result
    }
}

const STANDARD_BYTES: usize = 64 * 1024 * 1024;
const STANDARD_SECONDS: f64 = 300.0;

pub(crate) fn fits_standard_request(audio: &[u8]) -> bool {
    audio.len() <= STANDARD_BYTES
        && hound::WavReader::new(std::io::Cursor::new(audio)).is_ok_and(|wav| {
            f64::from(wav.duration()) / f64::from(wav.spec().sample_rate) <= STANDARD_SECONDS
        })
}

fn request_error(error: reqwest::Error) -> anyhow::Error {
    if error.is_timeout() {
        anyhow::anyhow!("Dictation timed out. Retry or check the speech engine in Setup & Repair.")
    } else {
        anyhow::Error::new(error).context("Transcription request failed")
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.unload();
    }
}

/// Loaded engines that answer one transcription request, for tests in any module.
#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::io::{Read, Write};

    pub const NO_SPEECH: &str = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 11\r\nconnection: close\r\n\r\n{\"text\":\"\"}";

    pub fn engine(response: &'static str) -> (Backend, thread::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut chunk = [0_u8; 4096];
            // The whole upload, so the client is reading when the answer arrives.
            while !request.ends_with(b"--\r\n") {
                let read = stream.read(&mut chunk).unwrap();
                request.extend_from_slice(&chunk[..read]);
            }
            stream.write_all(response.as_bytes()).unwrap();
            request
        });
        let canceled = AtomicBool::new(false);
        let backend = Backend::new(Config::default(), Process::default()).unwrap();
        backend
            .process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        backend.process.mark_ready(base, &canceled).unwrap();
        (backend, server)
    }

    pub fn wav() -> Vec<u8> {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        (0..1600).for_each(|sample| writer.write_sample(sample as i16).unwrap());
        writer.finalize().unwrap();
        wav.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancel_returns_while_the_process_lock_is_held() {
        use std::sync::mpsc;
        let process = Process::default();
        let (locked, ready) = mpsc::channel();
        let (unlock, release) = mpsc::channel();
        let held = process.clone();
        let holder = thread::spawn(move || {
            let _guard = held.state.lock().unwrap();
            locked.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(3)).unwrap();
        });
        ready.recv_timeout(Duration::from_secs(3)).unwrap();
        let preload = AtomicBool::new(false);
        let (tx, retired) = mpsc::channel();
        crate::stop_worker(&process, &preload, move |result| tx.send(result).unwrap()).unwrap();
        assert!(preload.load(Ordering::Acquire));
        assert!(matches!(retired.try_recv(), Err(mpsc::TryRecvError::Empty)));
        unlock.send(()).unwrap();
        holder.join().unwrap();
        retired
            .recv_timeout(Duration::from_secs(3))
            .unwrap()
            .unwrap();
    }

    #[test]
    fn unconfirmed_retirement_never_reopens_the_process_slot() {
        let process = Process::default();
        process
            .start(
                Command::new("/bin/sleep").arg("60"),
                &AtomicBool::new(false),
            )
            .unwrap();
        let result = process.state.lock().unwrap().retire_with(false, |child| {
            child.wait()?; // Clean up the fixture, then simulate a lost exit acknowledgment.
            Err(io::Error::other("injected wait failure"))
        });
        assert!(result.is_err());
        assert!(process.stop_confirmed().is_err());
        assert!(process.endpoint().is_err());
        assert!(
            process
                .start(&mut Command::new("/usr/bin/true"), &AtomicBool::new(false))
                .is_err()
        );
    }

    #[test]
    fn stop_reaps_the_owned_child_and_is_repeatable() {
        let process = Process::default();
        process
            .start(
                Command::new("/bin/sleep").arg("60"),
                &AtomicBool::new(false),
            )
            .unwrap();
        let pid = match &*process.state.lock().unwrap() {
            ProcessState::Starting(child) => child.id(),
            _ => unreachable!(),
        };
        assert!(process.running().unwrap());
        process.stop_confirmed().unwrap();
        process.stop_confirmed().unwrap();
        assert!(!process.running().unwrap());
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
    }

    #[test]
    fn stopped_runtime_can_restart_but_shutdown_is_terminal() {
        let process = Process::default();
        let canceled = AtomicBool::new(false);
        process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        assert!(process.endpoint().unwrap().is_none());
        process
            .mark_ready("http://127.0.0.1:1".into(), &canceled)
            .unwrap();
        assert_eq!(
            process.endpoint().unwrap().as_deref(),
            Some("http://127.0.0.1:1")
        );
        process.stop_confirmed().unwrap();
        assert!(process.endpoint().unwrap().is_none());
        process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        process.shutdown();
        process.stop_confirmed().unwrap();
        assert!(
            process
                .start(Command::new("/bin/sleep").arg("60"), &canceled)
                .is_err()
        );
        assert!(!process.running().unwrap());
        assert!(matches!(
            *process.state.lock().unwrap(),
            ProcessState::Shutdown
        ));
    }

    #[test]
    fn cancellation_prevents_start_and_readiness_publication() {
        let process = Process::default();
        let canceled = AtomicBool::new(true);
        assert!(
            process
                .start(Command::new("/bin/sleep").arg("60"), &canceled)
                .is_err()
        );
        canceled.store(false, Ordering::Release);
        process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        canceled.store(true, Ordering::Release);
        assert!(
            process
                .mark_ready("http://127.0.0.1:1".into(), &canceled)
                .is_err()
        );
        assert!(process.endpoint().unwrap().is_none());
        process.stop_confirmed().unwrap();
    }

    #[test]
    fn exited_ready_runtime_loses_its_endpoint_and_can_restart() {
        let process = Process::default();
        let canceled = AtomicBool::new(false);
        process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        process
            .mark_ready("http://127.0.0.1:1".into(), &canceled)
            .unwrap();
        {
            let mut state = process.state.lock().unwrap();
            let ProcessState::Ready { child, .. } = &mut *state else {
                unreachable!()
            };
            child.kill().unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while process.endpoint().unwrap().is_some() {
            assert!(Instant::now() < deadline, "the exited runtime stayed ready");
            thread::sleep(Duration::from_millis(5));
        }
        process
            .start(Command::new("/bin/sleep").arg("60"), &canceled)
            .unwrap();
        assert!(process.running().unwrap());
        process.stop_confirmed().unwrap();
    }

    fn arguments(command: &Command) -> Vec<String> {
        command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn the_configuration_selects_the_engine_without_a_rebuild() {
        for kind in config::Backend::all() {
            let config = Config {
                backend: kind,
                ..Config::default()
            };
            assert_eq!(engine(&config).kind(), kind);
            assert_eq!(
                Backend::new(config, Process::default()).unwrap().backend(),
                kind
            );
        }
    }

    #[test]
    fn scheduled_preview_tags_require_explicit_opt_in_and_rust_metal() {
        for (backend, rust_metal, continuation, expected) in [
            (config::Backend::MlxAudio, true, true, true),
            (config::Backend::MlxAudio, true, false, false),
            (config::Backend::MlxAudio, false, true, false),
            (config::Backend::NemoSpeech, false, true, false),
        ] {
            let config = Config {
                backend,
                rust_metal,
                rust_metal_continuation: continuation,
                ..Config::default()
            };
            let instance = Backend::new(config, Process::default()).unwrap();
            assert_eq!(instance.scheduled_preview_tags, expected);
        }
    }

    #[test]
    fn every_engine_serves_the_same_loopback_contract() {
        for kind in config::Backend::all() {
            let config = Config {
                backend: kind,
                ..Config::default()
            };
            let arguments = arguments(&engine(&config).command(4321, "secret"));
            for expected in [
                ["serve", "--asr-model"],
                ["--host", "127.0.0.1"],
                ["--port", "4321"],
                ["--api-key", "secret"],
            ] {
                assert!(
                    arguments.windows(2).any(|pair| pair == expected),
                    "{kind:?} is missing {expected:?}: {arguments:?}"
                );
            }
        }
    }

    #[test]
    fn fast_overrides_only_forward_known_modes_and_byte_counts() {
        let mut command = Command::new("helper");
        fast_environment(&mut command, Some("unknown"), Some("-1"));
        assert_eq!(command.get_envs().count(), 0);
        for mode in ["auto", "mlx", "direct", "packed"] {
            fast_environment(&mut command, Some(mode), Some("25000000000"));
            let vars: std::collections::HashMap<_, _> = command
                .get_envs()
                .map(|(k, v)| (k.to_str().unwrap(), v.unwrap().to_str().unwrap()))
                .collect();
            assert_eq!(vars["NEMO_FAST_PROJECTION"], mode);
            assert_eq!(vars["NEMO_MLX_WIRED"], "25000000000");
        }
    }

    #[test]
    fn only_opted_in_bundled_fast_receives_quiet_previews() {
        let mut config = Config {
            backend: config::Backend::MlxAudio,
            nemo_fast: true,
            ..Config::default()
        };
        let enabled = |config: &Config| {
            let engine = engine(config);
            let flag = arguments(&engine.command(1, "k"))
                .iter()
                .any(|arg| arg == "--quiet-previews");
            assert_eq!(engine.identity()["quiet_previews"], flag);
            flag
        };
        assert!(!enabled(&config));
        config.quiet_previews = true;
        assert!(enabled(&config));
        config.nemo_fast_runtime = Some("/custom".into());
        assert!(!enabled(&config));
        config.nemo_fast = false;
        assert!(!enabled(&config));
    }

    #[test]
    fn the_mlx_engine_is_told_its_draft_length_and_nothing_it_cannot_honour() {
        let config = Config {
            backend: config::Backend::MlxAudio,
            mtp_draft_tokens: Some(4),
            inference_threads: 8,
            ..Config::default()
        };
        let engine = engine(&config);
        let arguments = arguments(&engine.command(1, "k"));
        assert!(
            arguments
                .windows(2)
                .any(|pair| pair == ["--mtp-draft", "4"])
        );
        assert!(
            !arguments
                .iter()
                .any(|argument| argument.starts_with("--asr.")),
            "the bundled runtime's flags must not reach another engine: {arguments:?}"
        );
        assert_eq!(engine.identity()["mtp_draft_tokens"], 4);
    }

    #[test]
    fn the_bundled_runtime_never_speculates_and_says_so() {
        let config = Config {
            backend: config::Backend::NemoSpeech,
            ..Config::default()
        };
        let engine = engine(&config);
        let arguments = arguments(&engine.command(1, "k"));
        assert!(
            arguments
                .windows(2)
                .any(|pair| pair == ["--asr.salm.mtp_draft", "0"])
        );
        assert_eq!(engine.identity()["mtp_draft_tokens"], 0);
    }

    #[test]
    fn an_engine_that_answers_a_server_error_is_retired_not_reused() {
        let (mut backend, server) = fake::engine(
            "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        );
        assert!(backend.loaded());
        let error = backend
            .transcribe(fake::wav(), &AtomicBool::new(false), &Default::default())
            .unwrap_err();
        server.join().unwrap();
        assert!(error.to_string().contains("500"), "{error:#}");
        assert!(at_fault(&error));
        assert!(
            !backend.loaded(),
            "a failing engine must not serve the next request"
        );
    }

    #[test]
    fn a_dictation_with_no_speech_is_not_an_engine_failure() {
        let (mut backend, server) = fake::engine(fake::NO_SPEECH);
        let error = backend
            .transcribe(fake::wav(), &AtomicBool::new(false), &Default::default())
            .unwrap_err();
        server.join().unwrap();
        assert_eq!(error.to_string(), "No speech recognized");
        assert!(!at_fault(&error));
        assert!(backend.loaded(), "a healthy engine serves the next request");
    }

    #[test]
    fn a_request_canceled_before_it_starts_is_not_an_engine_failure() {
        let mut backend = Backend::new(Config::default(), Process::default()).unwrap();
        let error = backend.ready(&AtomicBool::new(true)).unwrap_err();
        assert!(!at_fault(&error));
        // Context added on the way up must not hide the verdict.
        assert!(!at_fault(&error.context("Model preparation failed")));
    }

    #[test]
    fn invalid_audio_is_rejected_before_loading_weights() {
        let mut backend = Backend::new(Config::default(), Process::default()).unwrap();
        let error = backend
            .transcribe(vec![0; 44], &AtomicBool::new(false), &Default::default())
            .unwrap_err();
        assert!(error.to_string().contains("readable WAV"));
        assert!(!at_fault(&error));
        assert!(!backend.process.running().unwrap());
    }

    #[test]
    #[ignore = "requires downloaded model and artifacts/sample.wav; run cargo xtask verify"]
    fn real_model_transcribes_repeated_audio() {
        let mut backend = Backend::new(Config::load().unwrap(), Process::default()).unwrap();
        let audio = fs::read("artifacts/sample.wav").unwrap();
        let canceled = AtomicBool::new(false);
        let started = Instant::now();
        backend.ready(&canceled).unwrap();
        println!("model load: {:.3}s", started.elapsed().as_secs_f64());
        for run in 1..=3 {
            let started = Instant::now();
            let text = backend
                .transcribe(audio.clone(), &canceled, &Default::default())
                .unwrap();
            assert_eq!(
                text,
                "The quick brown fox jumps over the lazy dog. This is a local speech recognition test on my laptop."
            );
            println!("warm run {run}: {:.3}s", started.elapsed().as_secs_f64());
        }
    }
}

#[cfg(test)]
mod continuation_cancel_tests;
