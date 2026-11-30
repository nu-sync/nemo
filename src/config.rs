use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// The engine that runs transcription. Nemo speaks the local HTTP contract that
/// `Backend` and the benchmark harness both drive; any other engine has to speak
/// the same contract to be selectable here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Backend {
    /// The bundled `nemo-speech` runtime. The default and the only shipped engine.
    #[default]
    NemoSpeech,
    /// An out-of-tree engine helper (for example an MLX-Audio script) sitting beside
    /// the bundled runtime. Experimental: it needs its own weights and toolchain.
    MlxAudio,
}

impl Backend {
    /// Every backend, in the order a settings list would show them.
    pub fn all() -> impl Iterator<Item = Self> {
        [Self::NemoSpeech, Self::MlxAudio].into_iter()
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub microphone: Option<crate::audio::Microphone>,
    pub hotkey: crate::shortcut::Shortcut,
    pub model: PathBuf,
    pub runtime: PathBuf,
    /// The engine to run. The bundled runtime unless the file names another: MLX-Audio is
    /// faster but opt-in (docs/engine-comparison-2026-11-09.md).
    #[serde(skip_serializing_if = "is_default")]
    pub backend: Backend,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mlx_runtime: Option<PathBuf>,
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
    #[serde(skip_serializing_if = "is_default")]
    pub remove_trailing_period: bool,
    #[serde(skip_serializing_if = "is_default")]
    pub sound_pack: crate::sounds::SoundPack,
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
            mtp_draft_tokens: None,
            idle_unload_seconds: None,
            stay_loaded_while_present: None,
            preload_model: false,
            model_warmup: false,
            inference_threads: 0,
            encoder_batch_size: 1,
            max_recording_seconds: 120,
            paste: true,
            remove_trailing_period: false,
            sound_pack: crate::sounds::SoundPack::default(),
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

impl Config {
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
        self.backend == Backend::MlxAudio && self.mtp_draft() > 0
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
            Self::default()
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
            (1..=300).contains(&self.max_recording_seconds),
            "max_recording_seconds must be 1–300"
        );
        ensure!(
            self.inference_threads <= 256,
            "inference_threads must be 0–256"
        );
        ensure!(
            (1..=16).contains(&self.encoder_batch_size),
            "encoder_batch_size must be 1–16"
        );
        if let Some(path) = &self.mlx_runtime {
            ensure!(path.is_absolute(), "mlx_runtime must be an absolute path");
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

    fn write(&self) -> Result<()> {
        self.validate()?;
        crate::storage::atomic_write(&path(), toml::to_string_pretty(self)?.as_bytes())
    }

    /// The engine executable the configured backend runs. An alternative backend
    /// defaults to a helper sitting beside the bundled runtime, so one install can
    /// carry both without a second configuration key.
    pub fn runtime_path(&self) -> PathBuf {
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

    /// Draft tokens per verification step for an engine that speculates.
    pub fn mtp_draft(&self) -> u8 {
        self.mtp_draft_tokens.unwrap_or(MAX_MTP_DRAFT)
    }

    /// The weights the configured engine loads. The included runtime takes a GGUF
    /// file; the MLX helper takes the directory its pinned profile lives in, which the
    /// updater and `backend setup` provision.
    pub fn model_path(&self) -> PathBuf {
        if self.backend == Backend::MlxAudio
            && let Ok(store) = crate::model::Store::profile_at(&data_dir(), self.backend.profile())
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
            mtp_draft_tokens: None,
            runtime: default_runtime(),
            model: crate::model::Store::managed().decoder(),
            ..self.clone()
        })
    }

    pub fn check_assets(&self) -> Result<()> {
        ensure!(
            self.runtime_path().is_file(),
            "Inference runtime missing for backend '{}'. Reinstall Nemo or set the runtime path in configuration",
            self.backend.label()
        );
        self.check_model_assets()
    }

    pub fn check_model_assets(&self) -> Result<()> {
        self.check_model_assets_at(&data_dir())
    }

    fn check_model_assets_at(&self, data: &Path) -> Result<()> {
        if self.backend == Backend::NemoSpeech {
            return self.check_gguf_assets();
        }
        let state = crate::model::Store::profile_at(data, self.backend.profile())?.state();
        ensure!(
            state.is_usable(),
            "Weights for backend '{}' are not ready{}. Run `nemo backend setup {}`",
            self.backend.label(),
            state
                .reason()
                .map(|why| format!(" ({why})"))
                .unwrap_or_default(),
            self.backend.profile()
        );
        Ok(())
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
                let size = fs::metadata(&path)
                    .with_context(|| {
                        format!("Missing {}. Download the model again", path.display())
                    })?
                    .len();
                ensure!(
                    size == asset.bytes,
                    "Incomplete model: {} has {size} of {} bytes. Download the model again",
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
        assert!(config.check_model_assets_at(data).is_err());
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
    fn existing_configuration_keeps_inference_defaults() {
        let config: Config = toml::from_str(
            "hotkey = 'RightOption'\nmodel = '/models/decoder.gguf'\nruntime = '/runtime/nemo-speech'\nidle_unload_seconds = 60\nmax_recording_seconds = 120\npaste = true\n",
        )
        .unwrap();
        config.validate().unwrap();
        assert!(!config.remove_trailing_period);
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
        assert_eq!(Config::default().idle_seconds(), 60);
        assert!(!Config::default().recording_previews());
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
        assert!(!Config::default().stays_loaded_while_present());
        let off: Config =
            toml::from_str("backend = 'mlx-audio'\nstay_loaded_while_present = false").unwrap();
        assert!(!off.stays_loaded_while_present());
        let on: Config = toml::from_str("stay_loaded_while_present = true").unwrap();
        assert!(on.stays_loaded_while_present());
        assert!(!toml::to_string(&mlx).unwrap().contains("stay_loaded"));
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
    fn the_default_backend_is_the_bundled_runtime() {
        let config = Config::default();
        assert_eq!(config.backend, Backend::NemoSpeech);
        assert_eq!(
            toml::from_str::<Config>("").unwrap().backend,
            Backend::NemoSpeech,
            "the faster engine is opt-in: a file that names none runs the bundled runtime"
        );
        assert_eq!(config.runtime_path(), config.runtime);
    }

    #[test]
    fn the_default_configuration_omits_the_backend_key() {
        let toml = toml::to_string_pretty(&Config::default()).unwrap();
        assert!(
            !toml.contains("backend"),
            "default config must not pin a backend: {toml}"
        );
        assert!(!toml.contains("mlx_runtime"));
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
        assert_eq!(Config::default().model_path(), Config::default().model);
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
