use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

/// The engine that runs transcription. Nemo speaks the local HTTP contract that
/// `Backend` and the benchmark harness both drive; any other engine has to speak
/// the same contract to be selectable here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Backend {
    /// The bundled NeMo-Speech.cpp runtime.
    NemoSpeech,
    /// The local MLX helper family, including Nemo Fast.
    #[default]
    MlxAudio,
}

impl Backend {
    /// Every backend, in the order a settings list would show them.
    pub fn all() -> impl Iterator<Item = Self> {
        [Self::MlxAudio, Self::NemoSpeech].into_iter()
    }

    /// The weight profile this backend runs, which is how the store and the CLI
    /// name it.
    pub fn profile(self) -> &'static str {
        match self {
            Self::NemoSpeech => crate::model::DEFAULT_PROFILE,
            Self::MlxAudio => "mlx-audio",
        }
    }

    /// The backend for a profile name, when one exists.
    pub fn from_profile(profile: &str) -> Option<Self> {
        Self::all().find(|backend| backend.profile() == profile)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::NemoSpeech => "nemo-speech",
            Self::MlxAudio => "mlx-audio",
        }
    }

    pub fn settings_title(self) -> &'static str {
        match self {
            Self::MlxAudio => "MLX Audio (Deprecated)",
            Self::NemoSpeech => "Built-in engine (Deprecated)",
        }
    }
}

/// The runtime profile selected in Dictation settings. Rust/Metal uses the MLX
/// Audio backend and its checkpoint. Nemo Fast uses its own checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechProfile {
    MlxAudio,
    RustMetal,
    NemoFast,
    NemoSpeech,
}

impl SpeechProfile {
    pub const ALL: [Self; 4] = [
        Self::NemoFast,
        Self::MlxAudio,
        Self::RustMetal,
        Self::NemoSpeech,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::RustMetal => "rust-metal",
            Self::NemoFast => "nemo-fast",
            Self::MlxAudio => Backend::MlxAudio.label(),
            Self::NemoSpeech => Backend::NemoSpeech.label(),
        }
    }

    pub fn settings_title(self) -> &'static str {
        match self {
            Self::RustMetal => "Rust/Metal (Deprecated)",
            Self::NemoFast => "Nemo Fast (Preferred)",
            Self::MlxAudio => Backend::MlxAudio.settings_title(),
            Self::NemoSpeech => Backend::NemoSpeech.settings_title(),
        }
    }
}

fn legacy_backend() -> Backend {
    Backend::NemoSpeech
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub microphone: Option<crate::audio::Microphone>,
    pub hotkey: crate::shortcut::Shortcut,
    pub model: PathBuf,
    pub runtime: PathBuf,
    /// An existing file that omitted the engine used the old built-in default.
    #[serde(default = "legacy_backend")]
    pub backend: Backend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_runtime: Option<PathBuf>,
    #[serde(skip_serializing_if = "is_default")]
    pub rust_metal: bool,
    /// Fresh installs select Fast. An existing file without this field always
    /// keeps its previous engine, including when a legacy choice is saved again.
    #[serde(default, skip_serializing_if = "is_default")]
    pub nemo_fast: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nemo_fast_runtime: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nemo_fast_model: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rust_metal_runtime: Option<PathBuf>,
    /// The registered launcher supports native continuation and tagged scheduled previews.
    #[serde(skip_serializing_if = "is_default")]
    pub rust_metal_continuation: bool,
    /// Tokens the MLX engine drafts per verification step. 0 disables speculation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_draft_tokens: Option<u8>,
    /// Zero keeps a loaded engine resident until shutdown or an explicit unload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_unload_seconds: Option<u64>,
    /// Count the idle timeout from the last keyboard or mouse input instead of the last
    /// dictation, and load the engine again when the person returns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stay_loaded_while_present: Option<bool>,
    #[serde(skip_serializing_if = "is_default")]
    pub preload_model: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub model_warmup: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub inference_threads: u32,
    #[serde(skip_serializing_if = "is_one")]
    pub encoder_batch_size: u32,
    pub max_recording_seconds: u64,
    pub paste: bool,
    /// Keep draft text off screen while sharing a display.
    #[serde(skip_serializing_if = "is_default")]
    pub hide_live_draft: bool,
    /// Experimental. Pause speculative decoding during quiet stretches in bundled Fast.
    #[serde(skip_serializing_if = "is_default")]
    pub quiet_previews: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub keep_recent_recordings: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub remove_trailing_period: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub sound_pack: crate::sounds::SoundPack,
    #[serde(skip_serializing_if = "is_default")]
    pub theme: crate::theme::Theme,
}

/// The most tokens the model's MTP head drafts per verification step. Every length was
/// measured and the longest won on every clip, so it is also the default.
pub const MAX_MTP_DRAFT: u8 = 8;

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

fn is_one(value: &u32) -> bool {
    *value == 1
}

impl Default for Config {
    fn default() -> Self {
        Self {
            microphone: None,
            hotkey: crate::shortcut::Shortcut::RightOption,
            model: crate::model::Store::managed().decoder(),
            runtime: default_runtime(),
            backend: Backend::default(),
            mlx_runtime: None,
            rust_metal: false,
            rust_metal_runtime: None,
            nemo_fast: false,
            nemo_fast_runtime: None,
            nemo_fast_model: None,
            rust_metal_continuation: false,
            mtp_draft_tokens: None,
            idle_unload_seconds: None,
            stay_loaded_while_present: None,
            preload_model: false,
            model_warmup: false,
            inference_threads: 0,
            encoder_batch_size: 1,
            max_recording_seconds: 120,
            paste: true,
            hide_live_draft: false,
            quiet_previews: false,
            keep_recent_recordings: false,
            remove_trailing_period: false,
            sound_pack: crate::sounds::SoundPack::default(),
            theme: Default::default(),
        }
    }
}

pub fn data_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("NEMO_DATA_DIR") {
        return PathBuf::from(path);
    }
    PathBuf::from(std::env::var_os("HOME").expect("HOME must be set"))
        .join("Library/Application Support/Nemo")
}

fn default_runtime() -> PathBuf {
    if let Some(path) = std::env::var_os("NEMO_RUNTIME") {
        return path.into();
    }
    bundled_runtime()
}

// The legacy GGUF runtime may point outside the current installation.
// Resolve bundled helpers from the app even when upgrading such a config.
fn bundled_runtime() -> PathBuf {
    let executable = std::env::current_exe().expect("executable path is available");
    let bundled = executable
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("Resources/runtime/nemo-speech");
    if bundled.is_file() {
        return bundled;
    }
    if let Some(app) = std::env::var_os("NEMO_APP_PATH") {
        return PathBuf::from(app).join("Contents/Resources/runtime/nemo-speech");
    }
    let adjacent = executable.parent().unwrap().join("nemo-speech");
    if let Some(home) = std::env::var_os("HOME") {
        let installed = PathBuf::from(home)
            .join("Applications/Nemo.app/Contents/Resources/runtime/nemo-speech");
        if installed.is_file() || !adjacent.is_file() {
            return installed;
        }
    }
    adjacent
}

pub fn path() -> PathBuf {
    data_dir().join("config.toml")
}

pub const FAST_LIMIT: std::time::Duration = std::time::Duration::from_millis(999_990);

impl Config {
    pub fn recording_limit(&self) -> std::time::Duration {
        let limit = if self.uses_bundled_fast() {
            FAST_LIMIT
        } else {
            std::time::Duration::from_secs(300)
        };
        std::time::Duration::from_secs(self.max_recording_seconds).min(limit)
    }

    pub fn idle_seconds(&self) -> u64 {
        self.idle_unload_seconds.unwrap_or(match self.backend {
            Backend::MlxAudio => 20 * 60,
            Backend::NemoSpeech => 60,
        })
    }

    /// MLX takes about three seconds to load, long enough to outlast a short recording, so
    /// it stays loaded while the person is at the machine. The included engine keeps its
    /// one-minute timeout from the last dictation.
    pub fn stays_loaded_while_present(&self) -> bool {
        self.stay_loaded_while_present
            .unwrap_or(self.backend == Backend::MlxAudio)
    }

    pub fn recording_previews(&self) -> bool {
        self.backend == Backend::MlxAudio && (self.nemo_fast || self.mtp_draft() > 0)
    }

    // Serde and explicit legacy backend constructors share Config::default().
    // Only a genuinely new installation opts into a different checkpoint.
    fn fresh_install() -> Self {
        Self {
            nemo_fast: true,
            ..Self::default()
        }
    }

    pub fn load() -> Result<Self> {
        ensure!(
            data_dir().is_absolute(),
            "NEMO_DATA_DIR must be an absolute path"
        );
        let file = path();
        let mut config: Self = if file.exists() {
            toml::from_str(&fs::read_to_string(&file)?)
                .with_context(|| format!("Invalid configuration: {}", file.display()))?
        } else {
            let data = data_dir();
            if data.join("setup-seen").is_file() || data.join("daemon.log").is_file() {
                Self {
                    backend: Backend::NemoSpeech,
                    ..Self::default()
                }
            } else {
                Self::fresh_install()
            }
        };
        // Older MLX setup instructions used this sentinel to suppress GGUF downloads.
        if config.model == Path::new("/dev/null") {
            config.model = crate::model::Store::managed().decoder();
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (crate::theme::Theme::MIN_OPACITY..=100).contains(&self.theme.opacity_percent),
            "theme.opacity_percent must be 25–100"
        );
        ensure!(
            (1..=1000).contains(&self.max_recording_seconds),
            "max_recording_seconds must be 1–1000"
        );
        ensure!(
            self.inference_threads <= 256,
            "inference_threads must be 0–256"
        );
        ensure!(
            (1..=16).contains(&self.encoder_batch_size),
            "encoder_batch_size must be 1–16"
        );
        for path in [&self.nemo_fast_runtime, &self.nemo_fast_model]
            .into_iter()
            .flatten()
        {
            ensure!(path.is_absolute(), "Nemo Fast paths must be absolute");
        }
        ensure!(
            self.nemo_fast_runtime.is_some() == self.nemo_fast_model.is_some(),
            "Register both a Nemo Fast launcher and a model, or use the bundled pair"
        );
        ensure!(
            !self.nemo_fast || self.backend == Backend::MlxAudio,
            "Nemo Fast requires the MLX backend"
        );
        if let Some(path) = &self.mlx_runtime {
            ensure!(path.is_absolute(), "mlx_runtime must be an absolute path");
        }
        if let Some(path) = &self.rust_metal_runtime {
            ensure!(
                path.is_absolute(),
                "rust_metal_runtime must be an absolute path"
            );
        }
        if self.rust_metal {
            ensure!(
                self.backend == Backend::MlxAudio,
                "rust_metal requires the mlx-audio backend"
            );
        }
        if self.rust_metal || self.rust_metal_continuation {
            ensure!(
                self.rust_metal_runtime.is_some(),
                "Rust/Metal requires a rust_metal_runtime launcher path"
            );
        }
        if let Some(tokens) = self.mtp_draft_tokens {
            // An option the selected engine would ignore is an error, never a no-op: the
            // bundled runtime parses a draft length and then forces it to zero.
            ensure!(
                self.backend == Backend::MlxAudio,
                "mtp_draft_tokens is only supported by the mlx-audio backend; {} cannot speculate",
                self.backend.label()
            );
            ensure!(
                tokens <= MAX_MTP_DRAFT,
                "mtp_draft_tokens must be 0–{MAX_MTP_DRAFT}"
            );
        }
        Ok(())
    }

    pub fn save(&self) -> Result<()> {
        let _lock = crate::storage::Lock::acquire(&data_dir().join("config.lock"))?;
        self.write()
    }

    pub fn update(edit: impl FnOnce(&mut Self) -> Result<()>) -> Result<Self> {
        let _lock = crate::storage::Lock::acquire(&data_dir().join("config.lock"))?;
        let mut config = Self::load()?;
        edit(&mut config)?;
        config.write()?;
        Ok(config)
    }

    pub fn select_backend(&mut self, backend: Backend) {
        self.backend = backend;
        self.rust_metal = false;
        self.nemo_fast = false;
        if backend == Backend::NemoSpeech {
            self.mtp_draft_tokens = None;
        }
    }

    pub fn speech_profile(&self) -> SpeechProfile {
        match self.backend {
            Backend::MlxAudio if self.nemo_fast => SpeechProfile::NemoFast,
            Backend::MlxAudio if self.rust_metal => SpeechProfile::RustMetal,
            Backend::MlxAudio => SpeechProfile::MlxAudio,
            Backend::NemoSpeech => SpeechProfile::NemoSpeech,
        }
    }

    pub fn uses_rust_continuation(&self) -> bool {
        self.rust_metal_continuation && self.speech_profile() == SpeechProfile::RustMetal
    }

    pub fn select_speech_profile(&mut self, profile: SpeechProfile) -> Result<()> {
        match profile {
            SpeechProfile::MlxAudio => self.select_backend(Backend::MlxAudio),
            SpeechProfile::NemoSpeech => self.select_backend(Backend::NemoSpeech),
            SpeechProfile::NemoFast => {
                // Managed weights can be prepared after selection in Setup & Repair.
                if self.nemo_fast_runtime.is_some() {
                    self.check_registered_fast()?;
                }
                self.backend = Backend::MlxAudio;
                self.nemo_fast = true;
            }
            SpeechProfile::RustMetal => {
                ensure!(
                    self.rust_metal_available(),
                    "The Rust/Metal launcher is missing or not executable"
                );
                self.select_backend(Backend::MlxAudio);
                self.rust_metal = true;
            }
        }
        Ok(())
    }

    pub fn weight_profile(&self) -> &'static str {
        if self.nemo_fast {
            "nemo-fast"
        } else {
            self.backend.profile()
        }
    }

    pub fn uses_bundled_fast(&self) -> bool {
        self.nemo_fast && self.nemo_fast_runtime.is_none()
    }

    pub fn check_registered_fast(&self) -> Result<()> {
        ensure!(
            self.nemo_fast_runtime.as_deref().is_some_and(|path| {
                path.is_absolute()
                    && fs::metadata(path)
                        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            }),
            "Register an executable Nemo Fast launcher with an absolute path"
        );
        ensure!(
            self.nemo_fast_model.as_deref().is_some_and(|path| {
                path.is_absolute()
                    && path.join("config.json").is_file()
                    && path.join("nemo_mlx/pipeline.py").is_file()
            }),
            "Register an absolute Nemo Fast model directory containing config.json and nemo_mlx/pipeline.py"
        );
        Ok(())
    }

    pub fn rust_metal_available(&self) -> bool {
        self.rust_metal_runtime.as_deref().is_some_and(|path| {
            path.is_absolute()
                && fs::metadata(path).is_ok_and(|metadata| {
                    metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
                })
        })
    }

    fn write(&self) -> Result<()> {
        self.validate()?;
        crate::storage::atomic_write(&path(), toml::to_string_pretty(self)?.as_bytes())
    }

    /// The executable selected for the primary runtime.
    pub fn runtime_path(&self) -> PathBuf {
        if self.nemo_fast {
            return self
                .nemo_fast_runtime
                .clone()
                .unwrap_or_else(|| bundled_runtime().with_file_name("nemo-fast.sh"));
        }
        if self.speech_profile() == SpeechProfile::RustMetal
            && let Some(launcher) = &self.rust_metal_runtime
        {
            return launcher.clone();
        }
        self.standard_runtime_path()
    }

    /// The backend's standard executable. MLX Audio defaults to a helper
    /// beside the bundled runtime.
    pub fn standard_runtime_path(&self) -> PathBuf {
        match self.backend {
            Backend::NemoSpeech => self.runtime.clone(),
            Backend::MlxAudio => self.mlx_runtime.clone().unwrap_or_else(|| {
                self.runtime
                    .parent()
                    .map(|directory| directory.join("mlx-runner.sh"))
                    .unwrap_or_else(|| PathBuf::from("mlx-runner.sh"))
            }),
        }
    }

    /// Whether the selected runtime or its standard MLX fallback can be launched.
    /// Backend startup checks the primary separately so failures can be attributed.
    pub fn runtime_available(&self) -> bool {
        if self.nemo_fast
            && (self.runtime_path().is_file() || (self.rust_metal && self.rust_metal_available()))
        {
            return true;
        }
        if self.speech_profile() == SpeechProfile::RustMetal && self.rust_metal_available() {
            return true;
        }
        self.standard_runtime_path().is_file()
    }

    /// Draft tokens per verification step for an engine that speculates.
    pub fn mtp_draft(&self) -> u8 {
        self.mtp_draft_tokens.unwrap_or(MAX_MTP_DRAFT)
    }

    /// The managed weights for this backend. The included runtime takes a GGUF
    /// file; the MLX helper takes the directory its pinned profile lives in, which the
    /// updater and `backend setup` provision.
    pub fn model_path(&self) -> PathBuf {
        if self.nemo_fast
            && let Some(model) = &self.nemo_fast_model
        {
            return model.clone();
        }
        if self.backend == Backend::MlxAudio
            && let Ok(store) = crate::model::Store::profile_at(&data_dir(), self.weight_profile())
        {
            return store.directory;
        }
        self.model.clone()
    }

    /// The configuration that runs the included engine, for when the selected engine
    /// fails.
    ///
    /// The selected engine owns `runtime` and `model`, so falling back rebuilds those two
    /// from the shipped defaults while keeping every setting that has nothing to do with
    /// the engine. Returns `None` when the included engine is already selected, because
    /// there is nothing behind it.
    pub fn included(&self) -> Option<Self> {
        if self.backend == Backend::NemoSpeech {
            return None;
        }
        Some(Self {
            backend: Backend::NemoSpeech,
            rust_metal: false,
            nemo_fast: false,
            mtp_draft_tokens: None,
            runtime: default_runtime(),
            model: crate::model::Store::managed().decoder(),
            ..self.clone()
        })
    }

    pub fn check_assets(&self) -> Result<()> {
        if self.nemo_fast && self.nemo_fast_runtime.is_some() {
            return self.check_registered_fast();
        }
        if self.speech_profile() == SpeechProfile::RustMetal {
            ensure!(
                self.rust_metal_available(),
                "The Rust/Metal launcher is missing or not executable"
            );
        }
        ensure!(
            self.runtime_path().is_file(),
            "Inference runtime missing for backend '{}'. Reinstall Nemo or set the runtime path in configuration",
            self.speech_profile().label()
        );
        self.check_model_assets()
    }

    pub fn check_model_assets(&self) -> Result<()> {
        self.check_model_assets_at(&data_dir())
    }

    fn check_model_assets_at(&self, data: &Path) -> Result<()> {
        if self.nemo_fast && self.nemo_fast_model.is_some() {
            return self.check_registered_fast();
        }
        let Some(store) = self.managed_model_at(data) else {
            return self.check_gguf_assets();
        };
        let state = store.state();
        ensure!(
            state.is_usable(),
            "Weights for backend '{}' are not ready{}{}. Open Setup & Repair to check the existing files or prepare the selected model",
            self.weight_profile(),
            state
                .reason()
                .map(|why| format!(" ({why})"))
                .unwrap_or_default(),
            if matches!(state, crate::model::ProfileState::Unprovisioned { .. }) {
                format!(": {}", store.missing_files().collect::<Vec<_>>().join(", "))
            } else {
                String::new()
            },
        );
        Ok(())
    }

    pub fn managed_model_at(&self, data: &Path) -> Option<crate::model::Store> {
        if self.nemo_fast && self.nemo_fast_model.is_some() {
            return None;
        }
        let store = crate::model::Store::profile_at(data, self.weight_profile())
            .expect("every backend has a model profile");
        (self.backend == Backend::MlxAudio || self.model == store.decoder()).then_some(store)
    }

    fn check_gguf_assets(&self) -> Result<()> {
        ensure!(
            self.model.is_file(),
            "Cannot find the configured decoder at {}. Open Setup & Repair to prepare the managed model",
            self.model.display()
        );
        let manifest = crate::model::manifest();
        if self.model.file_name().and_then(|s| s.to_str()) == Some(&manifest.files[0].name) {
            for asset in &manifest.files {
                let path = self.model.parent().unwrap().join(&asset.name);
                let metadata = fs::metadata(&path).with_context(|| {
                    format!("Missing {}. Download the model again", path.display())
                })?;
                ensure!(
                    metadata.is_file() && metadata.len() == asset.bytes,
                    "Incomplete model: {} must be a file of {} bytes. Check the configured model directory",
                    path.display(),
                    asset.bytes
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_readiness_uses_its_profile_even_when_gguf_is_missing() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path();
        let config = Config {
            backend: Backend::MlxAudio,
            model: data.join("missing.gguf"),
            ..Config::default()
        };
        fs::write(&config.model, b"usable custom GGUF").unwrap();
        assert!(config.check_model_assets_at(data).is_err());
        fs::remove_file(&config.model).unwrap();
        let profile = &crate::model::manifest().profiles[config.backend.profile()];
        let weights = data.join("models").join(&profile.revision);
        for asset in &profile.files {
            let path = weights.join(&asset.name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::File::create(path)
                .unwrap()
                .set_len(asset.bytes)
                .unwrap();
        }
        assert!(config.check_model_assets_at(data).is_ok());
        let included = Config {
            backend: Backend::NemoSpeech,
            ..config
        };
        assert!(included.check_model_assets_at(data).is_err());
    }

    #[test]
    fn managed_gguf_readiness_follows_the_same_pinned_profile_as_the_downloader() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path();
        let store = crate::model::Store::profile_at(data, crate::model::DEFAULT_PROFILE).unwrap();
        let config = Config {
            backend: Backend::NemoSpeech,
            model: store.decoder(),
            ..Config::default()
        };
        assert!(config.check_model_assets_at(data).is_err());
        for asset in &crate::model::manifest().files {
            fs::create_dir_all(&store.directory).unwrap();
            fs::File::create(store.directory.join(&asset.name))
                .unwrap()
                .set_len(asset.bytes)
                .unwrap();
        }
        let alias = store.decoder().with_extension("backing");
        fs::rename(store.decoder(), &alias).unwrap();
        std::os::unix::fs::symlink(&alias, store.decoder()).unwrap();
        assert!(config.check_model_assets_at(data).is_ok());
        fs::write(store.directory.join(".corrupt"), "1").unwrap();
        assert!(config.check_model_assets_at(data).is_err());
        fs::remove_file(store.directory.join(".corrupt")).unwrap();
        assert!(config.check_model_assets_at(data).is_ok());
        fs::remove_file(&alias).unwrap();
        assert!(config.check_model_assets_at(data).is_err());
    }

    #[test]
    fn fast_deadline_caps_at_hundredths_and_respects_shorter_limits() {
        let mut c = Config::fresh_install();
        c.max_recording_seconds = 1000;
        c.validate().unwrap();
        assert_eq!(c.recording_limit().as_millis(), 999_990);
        c.nemo_fast = false;
        assert_eq!(c.recording_limit().as_secs(), 300);
        c.max_recording_seconds = 42;
        assert_eq!(c.recording_limit().as_secs(), 42);
    }

    #[test]
    fn existing_configuration_keeps_inference_defaults() {
        let config: Config = toml::from_str(
            "hotkey = 'RightOption'\nmodel = '/models/decoder.gguf'\nruntime = '/runtime/nemo-speech'\nidle_unload_seconds = 60\nmax_recording_seconds = 120\npaste = true\n",
        )
        .unwrap();
        config.validate().unwrap();
        assert!(!config.remove_trailing_period);
        assert!(!config.hide_live_draft);
        assert_eq!(config.sound_pack, crate::sounds::SoundPack::HandyMarimba);
        assert!(!config.preload_model);
        assert!(!config.model_warmup);
        assert_eq!(config.inference_threads, 0);
        assert_eq!(config.encoder_batch_size, 1);
        assert_eq!(config.idle_seconds(), 60);
    }

    #[test]
    fn mlx_defaults_to_twenty_idle_minutes_and_eight_draft_tokens() {
        let mlx: Config = toml::from_str("backend = 'mlx-audio'").unwrap();
        assert_eq!((mlx.idle_seconds(), mlx.mtp_draft()), (1200, 8));
        assert!(mlx.recording_previews());
        let legacy: Config = toml::from_str("").unwrap();
        assert_eq!(legacy.idle_seconds(), 60);
        assert!(!legacy.recording_previews());
        for seconds in [0, 17, 300] {
            let config: Config = toml::from_str(&format!(
                "backend = 'mlx-audio'\nidle_unload_seconds = {seconds}\nmtp_draft_tokens = 0"
            ))
            .unwrap();
            assert_eq!(config.idle_seconds(), seconds);
            assert!(!config.recording_previews());
        }
    }

    #[test]
    fn only_mlx_stays_loaded_while_the_person_is_present_unless_told_otherwise() {
        let mlx: Config = toml::from_str("backend = 'mlx-audio'").unwrap();
        assert!(mlx.stays_loaded_while_present());
        let legacy: Config = toml::from_str("").unwrap();
        assert!(!legacy.stays_loaded_while_present());
        let off: Config =
            toml::from_str("backend = 'mlx-audio'\nstay_loaded_while_present = false").unwrap();
        assert!(!off.stays_loaded_while_present());
        let on: Config = toml::from_str("stay_loaded_while_present = true").unwrap();
        assert!(on.stays_loaded_while_present());
        assert!(!toml::to_string(&mlx).unwrap().contains("stay_loaded"));
    }

    #[test]
    fn keeping_recent_recordings_is_opt_in_and_survives_other_settings_changes() {
        assert!(!Config::default().keep_recent_recordings);
        let mut config: Config = toml::from_str("backend = 'mlx-audio'\npaste = false").unwrap();
        assert!(!config.keep_recent_recordings);
        assert!(
            !toml::to_string(&config)
                .unwrap()
                .contains("keep_recent_recordings")
        );

        config.keep_recent_recordings = true;
        config.select_backend(Backend::NemoSpeech);
        let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert!(restored.keep_recent_recordings);
        assert!(!restored.paste);
        assert_eq!(restored.backend, Backend::NemoSpeech);
    }

    #[test]
    fn five_minute_performance_configuration_round_trips() {
        let config = Config {
            idle_unload_seconds: Some(300),
            preload_model: true,
            model_warmup: true,
            inference_threads: 18,
            encoder_batch_size: 4,
            ..Config::default()
        };
        config.validate().unwrap();
        let serialized = toml::to_string_pretty(&config).unwrap();
        let restored: Config = toml::from_str(&serialized).unwrap();
        restored.validate().unwrap();
        assert_eq!(toml::to_string_pretty(&restored).unwrap(), serialized);
    }

    #[test]
    fn recording_appearance_has_compatible_defaults_and_bounds() {
        use crate::theme::{BarSize, Position};
        let old: Config = toml::from_str("[theme]\npreset = 'cloud'").unwrap();
        assert_eq!(old.theme.position, Position::Bottom);
        assert_eq!(old.theme.bar_size, BarSize::Medium);
        assert_eq!(old.theme.bar_size.scale(), 0.875);
        assert_eq!(old.theme.alpha(), 1.);
        let saved = toml::to_string(&old.theme).unwrap();
        assert!(!saved.contains("bar_size"));
        assert!(!saved.contains("position") && !saved.contains("opacity_percent"));
        for percent in [0, 24, 25, 63, 100, 101] {
            let config: Config = toml::from_str(&format!(
                "[theme]\nposition = 'top'\nopacity_percent = {percent}"
            ))
            .unwrap();
            assert_eq!(config.validate().is_ok(), (25..=100).contains(&percent));
            assert_eq!(config.theme.position, Position::Top);
            assert_eq!(config.theme.alpha(), f64::from(percent) / 100.);
        }
        assert!(toml::from_str::<Config>("[theme]\nposition = 'left'").is_err());
        assert!(toml::from_str::<Config>("[theme]\nbar_size = 'tiny'").is_err());
    }

    #[test]
    fn bar_size_scales_the_panel_independently_of_draft_text_size() {
        use crate::theme::{BarSize, Size};
        let config: Config = toml::from_str("[theme]\nbar_size = 'small'\nsize = 'large'").unwrap();
        assert_eq!(config.theme.bar_size.scale(), 0.75);
        assert_eq!(config.theme.style().size, Size::Large);
        assert_eq!(BarSize::Medium.scale(), 0.875);
        assert_eq!(BarSize::Large.scale(), 1.);
    }

    #[test]
    fn old_preferences_use_midnight_and_custom_themes_survive_a_reload() {
        use crate::theme::*;
        let mut config: Config = toml::from_str("paste = false").unwrap();
        assert_eq!(config.theme.style(), Preset::Midnight.style());
        assert!(!config.theme.instant_text);
        assert!(!toml::to_string(&config).unwrap().contains("[theme]"));
        assert_eq!(Preset::ALL.len(), 20);
        for &preset in Preset::ALL {
            config.theme = Theme {
                preset,
                colors: Some(Preset::Cloud),
                font: Some(Typeface::Georgia),
                meter: Some(Meter::Paper),
                instant_text: true,
                ..Default::default()
            };
            let saved: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
            assert_eq!(saved.theme, config.theme);
            assert_eq!(saved.theme.style().layout, preset.style().layout);
            assert_eq!(saved.theme.style().colors, Preset::Cloud);
            assert!(!saved.paste);
        }
        assert!(toml::from_str::<Config>("[theme]\npreset = 'unknown'").is_err());
    }

    #[test]
    fn sound_pack_configuration_round_trips_and_rejects_unknown_packs() {
        for (value, expected) in [
            ("handy_marimba", crate::sounds::SoundPack::HandyMarimba),
            ("macos_recording", crate::sounds::SoundPack::MacosRecording),
            ("minimal", crate::sounds::SoundPack::Minimal),
            ("chime", crate::sounds::SoundPack::Chime),
        ] {
            let config: Config = toml::from_str(&format!("sound_pack = '{value}'")).unwrap();
            assert_eq!(config.sound_pack, expected);
            let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
            assert_eq!(restored.sound_pack, expected);
        }
        assert!(toml::from_str::<Config>("sound_pack = 'unknown'").is_err());
    }

    #[test]
    fn zero_idle_timeout_allows_resident_inference() {
        let config: Config = toml::from_str("idle_unload_seconds = 0").unwrap();
        assert_eq!(config.idle_seconds(), 0);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn invalid_inference_tuning_is_rejected() {
        for threads in [257, u32::MAX] {
            let config = Config {
                inference_threads: threads,
                ..Config::default()
            };
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("inference_threads")
            );
        }
        for batch_size in [0, 17, u32::MAX] {
            let config = Config {
                encoder_batch_size: batch_size,
                ..Config::default()
            };
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("encoder_batch_size")
            );
        }
        assert!(toml::from_str::<Config>("inference_threads = -1").is_err());
    }

    fn sample_runtime() -> std::path::PathBuf {
        std::path::PathBuf::from("/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech")
    }

    #[test]
    fn new_configs_prefer_fast_and_existing_configs_keep_their_engine() {
        let config = Config::fresh_install();
        assert_eq!(config.backend, Backend::MlxAudio);
        assert_eq!(config.speech_profile(), SpeechProfile::NemoFast);
        assert_eq!(SpeechProfile::ALL[0], SpeechProfile::NemoFast);
        assert_eq!(config.runtime_path().file_name().unwrap(), "nemo-fast.sh");
        let existing: Config = toml::from_str("backend = 'mlx-audio'").unwrap();
        assert_eq!(existing.speech_profile(), SpeechProfile::MlxAudio);
        assert!(!toml::to_string(&config).unwrap().contains("rust_metal"));
        assert_eq!(Backend::all().next(), Some(Backend::MlxAudio));
        let legacy: Config = toml::from_str("").unwrap();
        assert_eq!(legacy.backend, Backend::NemoSpeech);
        assert_eq!(legacy.speech_profile(), SpeechProfile::NemoSpeech);
        assert_eq!(legacy.runtime_path(), legacy.runtime);
    }

    #[test]
    fn switching_to_fast_ignores_the_legacy_runtime_but_keeps_it_for_rollback() {
        let mut config = Config {
            runtime: "/custom/legacy/nemo-speech".into(),
            backend: Backend::NemoSpeech,
            ..Config::default()
        };
        config
            .select_speech_profile(SpeechProfile::NemoFast)
            .unwrap();
        assert_eq!(
            config.runtime_path(),
            bundled_runtime().with_file_name("nemo-fast.sh")
        );
        config
            .select_speech_profile(SpeechProfile::NemoSpeech)
            .unwrap();
        assert_eq!(
            config.runtime_path(),
            Path::new("/custom/legacy/nemo-speech")
        );
    }

    #[test]
    fn rust_metal_selection_uses_a_provisioned_launcher_and_keeps_mlx_settings() {
        let dir = tempfile::tempdir().unwrap();
        let launcher = dir.path().join("rust-metal.sh");
        let stock = dir.path().join("mlx-runner.sh");
        fs::write(&launcher, b"#!/bin/sh\n").unwrap();
        fs::write(&stock, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o600)).unwrap();
        let mut config = Config {
            mlx_runtime: Some(stock.clone()),
            rust_metal_runtime: Some(launcher.clone()),
            mtp_draft_tokens: Some(4),
            ..Config::default()
        };
        assert_eq!(config.runtime_path(), stock);
        assert!(!config.rust_metal_available());
        assert!(
            config
                .select_speech_profile(SpeechProfile::RustMetal)
                .is_err()
        );
        assert_eq!(config.speech_profile(), SpeechProfile::MlxAudio);

        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();
        let model = config.model_path();
        config
            .select_speech_profile(SpeechProfile::RustMetal)
            .unwrap();
        assert_eq!(config.backend, Backend::MlxAudio);
        assert_eq!(config.runtime_path(), launcher);
        assert_eq!(config.standard_runtime_path(), stock);
        assert_eq!(config.model_path(), model);
        assert_eq!(config.mtp_draft(), 4);
        assert!(config.recording_previews());

        let saved = toml::to_string(&config).unwrap();
        fs::remove_file(&launcher).unwrap();
        let mut config: Config = toml::from_str(&saved).unwrap();
        config.validate().unwrap();
        assert_eq!(config.speech_profile(), SpeechProfile::RustMetal);
        assert!(!config.rust_metal_available());
        assert!(config.runtime_available(), "standard MLX can take over");
        assert!(
            config
                .check_assets()
                .unwrap_err()
                .to_string()
                .contains("Rust/Metal")
        );
        config.select_backend(Backend::MlxAudio);
        assert_eq!(config.speech_profile(), SpeechProfile::MlxAudio);
        assert_eq!(config.rust_metal_runtime, Some(launcher));
        assert_eq!(config.runtime_path(), stock);
        assert_eq!(config.mtp_draft(), 4);
    }

    #[test]
    fn rust_metal_configuration_requires_an_absolute_launcher_and_mlx_audio() {
        for (toml, problem) in [
            (
                "backend = 'mlx-audio'\nrust_metal = true",
                "requires a rust_metal_runtime",
            ),
            (
                "rust_metal_runtime = 'wrapper.sh'",
                "must be an absolute path",
            ),
            (
                "rust_metal = true\nrust_metal_runtime = '/a/wrapper.sh'",
                "requires the mlx-audio backend",
            ),
        ] {
            let config: Config = toml::from_str(toml).unwrap();
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains(problem), "{error}");
        }
    }

    #[test]
    fn either_engine_choice_round_trips_and_does_not_trigger_legacy_default() {
        for backend in Backend::all() {
            let mut config = Config::default();
            config.select_backend(backend);
            let serialized = toml::to_string_pretty(&config).unwrap();
            assert!(serialized.contains(&format!("backend = \"{}\"", backend.profile())));
            assert!(!serialized.contains("mlx_runtime"));
            assert_eq!(
                toml::from_str::<Config>(&serialized).unwrap().backend,
                backend
            );
        }
    }

    #[test]
    fn an_alternative_backend_defaults_beside_the_bundled_runtime() {
        let toml = format!(
            "runtime = {:?}\nbackend = \"mlx-audio\"\n",
            sample_runtime().display().to_string()
        );
        let config = toml::from_str::<Config>(&toml).unwrap();
        assert_eq!(config.backend, Backend::MlxAudio);
        assert_eq!(
            config.runtime_path(),
            std::path::PathBuf::from(
                "/Applications/Nemo.app/Contents/Resources/runtime/mlx-runner.sh"
            )
        );
    }

    #[test]
    fn the_mlx_backend_loads_its_managed_profile_not_the_gguf_control_path() {
        let config = Config {
            backend: Backend::MlxAudio,
            ..Config::default()
        };
        assert_eq!(
            config.model_path(),
            data_dir().join("models").join("main"),
            "the helper must load the profile that setup provisions"
        );
        let bundled: Config = toml::from_str("").unwrap();
        assert_eq!(bundled.model_path(), bundled.model);
    }

    #[test]
    fn an_explicit_helper_path_wins_and_must_be_absolute() {
        let toml = "runtime = \"/opt/nemo/nemo-speech\"\nbackend = \"mlx-audio\"\nmlx_runtime = \"/opt/nemo/helper.py\"\n";
        let config = toml::from_str::<Config>(toml).unwrap();
        assert_eq!(
            config.runtime_path(),
            std::path::PathBuf::from("/opt/nemo/helper.py")
        );

        let relative = "runtime = \"/opt/nemo/nemo-speech\"\nbackend = \"mlx-audio\"\nmlx_runtime = \"helper.py\"\n";
        let config = toml::from_str::<Config>(relative).unwrap();
        assert!(
            config.validate().is_err(),
            "relative helper path must be rejected"
        );
    }

    #[test]
    fn a_draft_length_is_rejected_where_it_would_be_ignored_or_unsupported() {
        let unsupported = Config {
            backend: Backend::NemoSpeech,
            mtp_draft_tokens: Some(4),
            ..Config::default()
        };
        let error = unsupported.validate().unwrap_err().to_string();
        assert!(error.contains("nemo-speech cannot speculate"), "{error}");

        let mlx = |tokens| Config {
            backend: Backend::MlxAudio,
            mtp_draft_tokens: tokens,
            ..Config::default()
        };
        assert_eq!(mlx(None).mtp_draft(), 8);
        mlx(Some(0)).validate().unwrap();
        mlx(Some(8)).validate().unwrap();
        assert!(mlx(Some(9)).validate().is_err());
        assert!(mlx(Some(4)).included().unwrap().validate().is_ok());
    }

    #[test]
    fn an_unknown_backend_is_rejected_rather_than_silently_ignored() {
        let toml = "backend = \"whisper-cpp\"\n";
        assert!(toml::from_str::<Config>(toml).is_err());
    }
}
