//! Persistent user settings for Nemo with atomic `0600` JSON storage
//! and lenient v1 `config.toml` fallback.

use crate::{audio_devices::Microphone, preview::Appearance};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoundPack {
    #[default]
    HandyMarimba,
    MacosRecording,
    Minimal,
    Chime,
    StudioWoodblock,
    WhisperPulse,
    WoodenDot,
    AirTap,
    DeskTap,
    Off,
}

impl SoundPack {
    pub const ALL: [Self; 10] = [
        Self::HandyMarimba,
        Self::MacosRecording,
        Self::Minimal,
        Self::Chime,
        Self::StudioWoodblock,
        Self::WhisperPulse,
        Self::WoodenDot,
        Self::AirTap,
        Self::DeskTap,
        Self::Off,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::HandyMarimba => "Handy Marimba",
            Self::MacosRecording => "macOS Recording",
            Self::Minimal => "Minimal",
            Self::Chime => "Chime",
            Self::StudioWoodblock => "Studio Woodblock",
            Self::WhisperPulse => "Whisper Pulse",
            Self::WoodenDot => "Wooden Dot",
            Self::AirTap => "Air Tap",
            Self::DeskTap => "Desk Tap",
            Self::Off => "Off",
        }
    }
}

/// Where to route the enhanced microphone signal for a new recording.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceCleanup {
    #[default]
    Off,
    AudioClips,
    Transcription,
    Both,
}

impl VoiceCleanup {
    pub const ALL: [Self; 4] = [Self::Off, Self::AudioClips, Self::Transcription, Self::Both];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::AudioClips => "Audio clips only",
            Self::Transcription => "Transcription only",
            Self::Both => "Audio clips and transcription",
        }
    }

    pub(crate) fn clips(self) -> bool {
        matches!(self, Self::AudioClips | Self::Both)
    }

    pub(crate) fn transcription(self) -> bool {
        matches!(self, Self::Transcription | Self::Both)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub voice_cleanup: VoiceCleanup,
    pub clean_transcript: bool,
    pub microphone: Option<Microphone>,
    pub paste: bool,
    pub remove_trailing_period: bool,
    pub show_live_draft: bool,
    pub preview: Appearance,
    pub idle_unload_secs: u64,
    pub preload_model: bool,
    pub sound_pack: SoundPack,
    pub compact_finish_cue: bool,
    pub keep_recent_recordings: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            clean_transcript: true,
            voice_cleanup: VoiceCleanup::Off,
            microphone: None,
            paste: true,
            remove_trailing_period: true,
            show_live_draft: true,
            preview: Appearance::default(),
            idle_unload_secs: 300,
            preload_model: false,
            sound_pack: SoundPack::HandyMarimba,
            compact_finish_cue: false,
            keep_recent_recordings: false,
        }
    }
}

/// Lenient projection of v1 `config.toml` keys; unknown legacy keys are ignored.
#[derive(Debug, Default, Deserialize)]
struct LegacyConfigToml {
    clean_transcript: Option<bool>,
    microphone: Option<Microphone>,
    paste: Option<bool>,
    remove_trailing_period: Option<bool>,
    hide_live_draft: Option<bool>,
    show_live_draft: Option<bool>,
    preview: Option<Appearance>,
    idle_unload_seconds: Option<u64>,
    idle_unload_secs: Option<u64>,
    preload_model: Option<bool>,
    sound_pack: Option<SoundPack>,
    keep_recent_recordings: Option<bool>,
}

#[derive(Serialize)]
struct ConfigTomlSummary<'a> {
    model_profile: &'static str,
    clean_transcript: bool,
    voice_cleanup: VoiceCleanup,
    model_dir: String,
    engine_cmd: String,
    paste: bool,
    remove_trailing_period: bool,
    show_live_draft: bool,
    preview: Appearance,
    idle_unload_secs: u64,
    preload_model: bool,
    sound_pack: SoundPack,
    compact_finish_cue: bool,
    keep_recent_recordings: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    microphone: Option<&'a Microphone>,
}

impl Settings {
    /// Path to the JSON settings file inside `data_dir`.
    pub fn settings_path(data_dir: &Path) -> PathBuf {
        data_dir.join("settings.json")
    }

    /// Load settings from `<data_dir>/settings.json`, falling back to v1
    /// `<data_dir>/config.toml` when present, or `Settings::default()`.
    pub fn load_from_dir(data_dir: &Path) -> Result<Self> {
        let json_path = Self::settings_path(data_dir);
        match fs::read_to_string(&json_path) {
            Ok(raw) => {
                return serde_json::from_str(&raw)
                    .with_context(|| format!("Invalid settings JSON at {}", json_path.display()));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("Cannot read settings at {}", json_path.display()));
            }
        }

        let toml_path = data_dir.join("config.toml");
        match fs::read_to_string(&toml_path) {
            Ok(raw) => {
                let legacy: LegacyConfigToml = toml::from_str(&raw).with_context(|| {
                    format!("Invalid legacy config TOML at {}", toml_path.display())
                })?;
                Ok(Self::from_legacy(legacy))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(err)
                .with_context(|| format!("Cannot read legacy config at {}", toml_path.display())),
        }
    }

    fn from_legacy(legacy: LegacyConfigToml) -> Self {
        let mut settings = Self::default();
        if let Some(clean_transcript) = legacy.clean_transcript {
            settings.clean_transcript = clean_transcript;
        }
        if let Some(microphone) = legacy.microphone {
            settings.microphone = Some(microphone);
        }
        if let Some(paste) = legacy.paste {
            settings.paste = paste;
        }
        if let Some(remove_trailing_period) = legacy.remove_trailing_period {
            settings.remove_trailing_period = remove_trailing_period;
        }
        if let Some(hide_live_draft) = legacy.hide_live_draft {
            settings.show_live_draft = !hide_live_draft;
        } else if let Some(show_live_draft) = legacy.show_live_draft {
            settings.show_live_draft = show_live_draft;
        }
        if let Some(preview) = legacy.preview {
            settings.preview = preview;
        }
        if let Some(idle) = legacy.idle_unload_seconds.or(legacy.idle_unload_secs) {
            settings.idle_unload_secs = idle;
        }
        if let Some(preload_model) = legacy.preload_model {
            settings.preload_model = preload_model;
        }
        if let Some(sound_pack) = legacy.sound_pack {
            settings.sound_pack = sound_pack;
        }
        if let Some(keep_recent_recordings) = legacy.keep_recent_recordings {
            settings.keep_recent_recordings = keep_recent_recordings;
        }
        settings
    }

    /// Atomically persist settings to `<data_dir>/settings.json` with `0600` permissions.
    pub fn save_to_dir(&self, data_dir: &Path) -> Result<()> {
        fs::create_dir_all(data_dir)
            .with_context(|| format!("Create settings directory {}", data_dir.display()))?;
        let mut bytes = serde_json::to_vec_pretty(self).context("Serialize settings JSON")?;
        bytes.push(b'\n');

        let target = Self::settings_path(data_dir);
        let tmp = data_dir.join(format!(
            ".settings.json.tmp-{}-{}",
            std::process::id(),
            NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));

        let result = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&tmp)
                .with_context(|| format!("Create temporary settings file {}", tmp.display()))?;
            file.write_all(&bytes)
                .with_context(|| format!("Write temporary settings file {}", tmp.display()))?;
            file.sync_all()
                .with_context(|| format!("Sync temporary settings file {}", tmp.display()))?;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
                .with_context(|| format!("Set 0600 permissions on {}", tmp.display()))?;
            fs::rename(&tmp, &target).with_context(|| {
                format!(
                    "Atomically rename {} to {}",
                    tmp.display(),
                    target.display()
                )
            })?;
            Ok(())
        })();

        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    /// Render a clean TOML summary for the `config` CLI subcommand.
    pub fn to_config_toml(&self, model_dir: &Path, engine_cmd: &Path) -> String {
        let summary = ConfigTomlSummary {
            model_profile: crate::model_store::PROFILE_NAME,
            clean_transcript: self.clean_transcript,
            voice_cleanup: self.voice_cleanup,
            model_dir: model_dir.to_string_lossy().into_owned(),
            engine_cmd: engine_cmd.to_string_lossy().into_owned(),
            paste: self.paste,
            remove_trailing_period: self.remove_trailing_period,
            show_live_draft: self.show_live_draft,
            preview: self.preview,
            idle_unload_secs: self.idle_unload_secs,
            preload_model: self.preload_model,
            sound_pack: self.sound_pack,
            compact_finish_cue: self.compact_finish_cue,
            keep_recent_recordings: self.keep_recent_recordings,
            microphone: self.microphone.as_ref(),
        };
        toml::to_string_pretty(&summary).expect("settings summary serializes to valid TOML")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_upgrades_keep_visibility_placement_and_other_settings() {
        use crate::preview::{Edge, Palette};
        let old: Settings = serde_json::from_str(r#"{"show_live_draft":false}"#).unwrap();
        assert!(!old.show_live_draft);
        assert_eq!(old.preview, Appearance::default());
        for (old, color) in [
            ("classic", Palette::Classic),
            ("split", Palette::Classic),
            ("halo", Palette::Aurora),
            ("aurora", Palette::Aurora),
            ("quartz", Palette::Quartz),
            ("tide", Palette::Tide),
            ("fern", Palette::Fern),
            ("linen", Palette::Linen),
            ("iris", Palette::Iris),
            ("ember", Palette::Ember),
            ("ink", Palette::Ink),
            ("slate", Palette::Slate),
            ("future", Palette::Classic),
        ] {
            let settings: Settings = serde_json::from_value(serde_json::json!({
                "show_live_draft": false, "paste": false,
                "preview": { "shape": old, "edge": "top" }
            }))
            .unwrap();
            assert_eq!(settings.preview, color.preset(Edge::Top), "{old}");
            assert!(!settings.show_live_draft && !settings.paste);
            let toml = format!("[preview]\nshape = '{old}'\nedge = 'top'");
            assert_eq!(
                Settings::from_legacy(toml::from_str(&toml).unwrap()).preview,
                settings.preview
            );
        }
    }

    #[test]
    fn unknown_values_only_reset_their_own_axis() {
        use crate::preview::{Edge, Palette, Sensitivity, Shape, Waveform};
        let look: Appearance = serde_json::from_str(
            r#"{"color":"iris","shape":"future","waveform":"echo","edge":"top","sensitivity":"low"}"#,
        )
        .unwrap();
        assert_eq!(
            look,
            Appearance {
                color: Palette::Iris,
                shape: Shape::Card,
                waveform: Waveform::Echo,
                edge: Edge::Top,
                sensitivity: Sensitivity::Low,
            }
        );
        let look: Appearance = serde_json::from_str(
            r#"{"color":"future","shape":"book","waveform":"future","edge":"top","sensitivity":"future"}"#,
        )
        .unwrap();
        assert_eq!(
            look,
            Appearance {
                shape: Shape::Book,
                edge: Edge::Top,
                ..Appearance::default()
            }
        );
    }

    #[test]
    fn independent_preview_settings_roundtrip_in_json_and_toml() {
        use crate::preview::{Edge, Edit, Palette, Sensitivity, Shape, Waveform};
        let colors = Palette::ALL
            .iter()
            .map(|&c| (Edit::Color(c), "color", c.label()));
        let shapes = Shape::ALL
            .iter()
            .map(|&s| (Edit::Shape(s), "shape", s.label()));
        let waves = Waveform::ALL
            .iter()
            .map(|&w| (Edit::Waveform(w), "waveform", w.label()));
        for (edit, key, name) in colors.chain(shapes).chain(waves) {
            for (edge, position) in [(Edge::Top, "top"), (Edge::Bottom, "bottom")] {
                let settings = Settings {
                    preview: edit.apply(Appearance {
                        color: Palette::Iris,
                        shape: Shape::Leaf,
                        waveform: Waveform::Flow,
                        edge,
                        sensitivity: Sensitivity::High,
                    }),
                    show_live_draft: false,
                    ..Settings::default()
                };
                let mut saved = serde_json::json!({
                    "color": "iris", "shape": "leaf", "waveform": "flow", "edge": position,
                    "sensitivity": "high"
                });
                saved[key] = name.to_lowercase().into();
                let json = serde_json::to_value(&settings).unwrap();
                assert_eq!(json["preview"], saved);
                assert_eq!(serde_json::from_value::<Settings>(json).unwrap(), settings);
                let summary = settings.to_config_toml(Path::new("model"), Path::new("engine"));
                let legacy = Settings::from_legacy(toml::from_str(&summary).unwrap());
                assert_eq!(legacy.preview, settings.preview);
            }
        }
    }

    #[test]
    fn default_values_match_spec() {
        let settings = Settings::default();
        assert!(settings.clean_transcript);
        assert_eq!(settings.microphone, None);
        assert!(settings.paste);
        assert!(settings.remove_trailing_period);
        assert!(settings.show_live_draft);
        assert_eq!(settings.idle_unload_secs, 300);
        assert!(!settings.preload_model);
        assert_eq!(settings.sound_pack, SoundPack::HandyMarimba);
        assert!(!settings.keep_recent_recordings);
        assert!(!settings.compact_finish_cue);
    }

    #[test]
    fn legacy_settings_json_ignores_unknown_speech_model_and_defaults_clean_on() {
        let legacy: Settings =
            serde_json::from_str(r#"{"speech_model": "nemo_fast", "paste": false}"#).unwrap();
        assert!(legacy.clean_transcript);
        assert_eq!(legacy.voice_cleanup, VoiceCleanup::Off);
        assert!(!legacy.paste);

        let verbatim: Settings = serde_json::from_str(
            r#"{"speech_model": "cohere_transcribe_2", "clean_transcript": false}"#,
        )
        .unwrap();
        assert!(!verbatim.clean_transcript);
        assert!(verbatim.paste);
    }

    #[test]
    fn sound_pack_all_labels_and_serde_roundtrip() {
        assert_eq!(SoundPack::ALL.len(), 10);
        for (pack, expected_json, expected_label) in [
            (
                SoundPack::HandyMarimba,
                "\"handy_marimba\"",
                "Handy Marimba",
            ),
            (
                SoundPack::MacosRecording,
                "\"macos_recording\"",
                "macOS Recording",
            ),
            (SoundPack::Minimal, "\"minimal\"", "Minimal"),
            (SoundPack::Chime, "\"chime\"", "Chime"),
            (
                SoundPack::StudioWoodblock,
                "\"studio_woodblock\"",
                "Studio Woodblock",
            ),
            (
                SoundPack::WhisperPulse,
                "\"whisper_pulse\"",
                "Whisper Pulse",
            ),
            (SoundPack::WoodenDot, "\"wooden_dot\"", "Wooden Dot"),
            (SoundPack::AirTap, "\"air_tap\"", "Air Tap"),
            (SoundPack::DeskTap, "\"desk_tap\"", "Desk Tap"),
            (SoundPack::Off, "\"off\"", "Off"),
        ] {
            assert!(SoundPack::ALL.contains(&pack));
            assert_eq!(pack.label(), expected_label);
            let encoded = serde_json::to_string(&pack).unwrap();
            assert_eq!(encoded, expected_json);
            let decoded: SoundPack = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, pack);
        }
    }

    #[test]
    fn missing_files_load_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = Settings::load_from_dir(dir.path()).unwrap();
        assert_eq!(loaded, Settings::default());
    }

    #[test]
    fn voice_cleanup_modes_persist_independently_of_text_formatting() {
        let dir = tempfile::tempdir().unwrap();
        for mode in VoiceCleanup::ALL {
            let settings = Settings {
                voice_cleanup: mode,
                ..Settings::default()
            };
            settings.save_to_dir(dir.path()).unwrap();
            let loaded = Settings::load_from_dir(dir.path()).unwrap();
            assert_eq!(loaded.voice_cleanup, mode);
            assert!(loaded.clean_transcript);
        }
    }

    #[test]
    fn atomic_save_sets_0600_and_roundtrips_json() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            clean_transcript: false,
            voice_cleanup: VoiceCleanup::Both,
            microphone: Some(Microphone {
                id: "coreaudio:BuiltInMicrophoneDevice".into(),
                name: "MacBook Pro Microphone".into(),
            }),
            paste: false,
            remove_trailing_period: false,
            show_live_draft: false,
            preview: Appearance::default(),
            idle_unload_secs: 600,
            preload_model: true,
            sound_pack: SoundPack::Off,
            compact_finish_cue: true,
            keep_recent_recordings: true,
        };
        settings.save_to_dir(dir.path()).unwrap();

        let path = Settings::settings_path(dir.path());
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // No leftover temp files.
        let entries: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["settings.json"]);

        let loaded = Settings::load_from_dir(dir.path()).unwrap();
        assert_eq!(loaded, settings);
    }

    #[test]
    fn v1_config_toml_fallback_ignores_unknown_keys_and_maps_fields() {
        let dir = tempfile::tempdir().unwrap();
        let v1_toml = r#"
hotkey = "RightOption"
backend = "mlx-audio"
nemo_fast = true
model = "/models/decoder.gguf"
runtime = "/runtime/nemo-speech"
max_recording_seconds = 120
mtp_draft_tokens = 8
paste = false
remove_trailing_period = false
hide_live_draft = true
idle_unload_seconds = 1200
preload_model = true
keep_recent_recordings = true
sound_pack = "minimal"

[microphone]
id = "coreaudio:USB-Mic"
name = "Studio USB Mic"

[theme]
opacity_percent = 90
"#;
        fs::write(dir.path().join("config.toml"), v1_toml).unwrap();

        let loaded = Settings::load_from_dir(dir.path()).unwrap();
        assert_eq!(
            loaded,
            Settings {
                clean_transcript: true,
                voice_cleanup: VoiceCleanup::Off,
                microphone: Some(Microphone {
                    id: "coreaudio:USB-Mic".into(),
                    name: "Studio USB Mic".into(),
                }),
                paste: false,
                remove_trailing_period: false,
                show_live_draft: false,
                preview: Appearance::default(),
                idle_unload_secs: 1200,
                preload_model: true,
                sound_pack: SoundPack::Minimal,
                compact_finish_cue: false,
                keep_recent_recordings: true,
            }
        );
    }

    #[test]
    fn settings_json_takes_precedence_over_v1_config_toml() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.toml"),
            "paste = false\nhide_live_draft = true\n",
        )
        .unwrap();

        let json_settings = Settings {
            paste: true,
            show_live_draft: true,
            preview: Appearance::default(),
            sound_pack: SoundPack::Chime,
            ..Settings::default()
        };
        json_settings.save_to_dir(dir.path()).unwrap();

        let loaded = Settings::load_from_dir(dir.path()).unwrap();
        assert_eq!(loaded, json_settings);
    }

    #[test]
    fn to_config_toml_emits_parseable_summary() {
        let settings = Settings {
            clean_transcript: true,
            microphone: Some(Microphone {
                id: "coreaudio:mic-1".into(),
                name: "Desk Mic".into(),
            }),
            paste: false,
            sound_pack: SoundPack::MacosRecording,
            ..Settings::default()
        };
        let rendered = settings.to_config_toml(
            Path::new("/Users/test/models/48365bd"),
            Path::new("/Users/test/engine/run-engine.sh"),
        );
        let parsed: toml::Value = toml::from_str(&rendered).expect("valid TOML output");
        assert_eq!(
            parsed["model_profile"].as_str(),
            Some("cohere-transcribe-2")
        );
        assert_eq!(parsed["clean_transcript"].as_bool(), Some(true));
        assert_eq!(parsed["voice_cleanup"].as_str(), Some("off"));
        assert_eq!(
            parsed["model_dir"].as_str(),
            Some("/Users/test/models/48365bd")
        );
        assert_eq!(
            parsed["engine_cmd"].as_str(),
            Some("/Users/test/engine/run-engine.sh")
        );
        assert_eq!(parsed["paste"].as_bool(), Some(false));
        assert_eq!(parsed["sound_pack"].as_str(), Some("macos_recording"));
        assert_eq!(parsed["microphone"]["name"].as_str(), Some("Desk Mic"));
    }
}
