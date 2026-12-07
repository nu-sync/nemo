//! Bundle/data path resolution for both side-by-side `Nemo Twin` and official `Nemo` modes.
//!
//! - In side-by-side Twin mode (`com.nemo.twin`), writable state lives in
//!   `~/Library/Application Support/NemoTwin` while reading the pinned PR #65
//!   `cf036bb` 4-bit checkpoint read-only from `~/Library/Application Support/Nemo/models/...`
//!   when already present.
//! - In official Nemo mode (`computer.nemo.dictate`, auto-detected when packaged as
//!   `Nemo.app` / executable `nemo` or requested with `--official`), writable state lives
//!   in `~/Library/Application Support/Nemo` (or `NEMO_DATA_DIR`).

use crate::model_store::{self, PROFILE_NAME};
use anyhow::{Context, Result, bail, ensure};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

pub const BUNDLE_ID: &str = "com.nemo.twin";
pub const OFFICIAL_BUNDLE_ID: &str = "computer.nemo.dictate";
pub const APP_NAME: &str = "Nemo Twin";
pub const OFFICIAL_APP_NAME: &str = "Nemo";
pub const DEFAULT_MODEL_REV: &str = "cf036bb858c3cfd47a2b82a5bf2ca760cfef6824";

/// Active bundle identity (side-by-side Twin vs promoted official Nemo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeIdentity {
    pub official: bool,
    pub app_name: &'static str,
    pub bundle_id: &'static str,
}

impl RuntimeIdentity {
    pub const TWIN: Self = Self {
        official: false,
        app_name: APP_NAME,
        bundle_id: BUNDLE_ID,
    };

    pub const OFFICIAL: Self = Self {
        official: true,
        app_name: OFFICIAL_APP_NAME,
        bundle_id: OFFICIAL_BUNDLE_ID,
    };

    /// Detect whether this process is running as official `Nemo` or side-by-side `Nemo Twin`.
    pub fn detect(force_official: bool, exe: &Path) -> Self {
        if force_official {
            return Self::OFFICIAL;
        }
        if let Some(bundle_id) = enclosing_bundle_id(exe) {
            if bundle_id == OFFICIAL_BUNDLE_ID {
                return Self::OFFICIAL;
            }
            if bundle_id == BUNDLE_ID {
                return Self::TWIN;
            }
        }
        if exe.file_name().is_some_and(|name| name == "nemo") {
            return Self::OFFICIAL;
        }
        Self::TWIN
    }
}

/// Return the enclosing `.app` bundle path if `exe` is `<App>.app/Contents/MacOS/<bin>`.
pub fn app_bundle_path(exe: &Path) -> Option<PathBuf> {
    let macos = exe.parent()?;
    if macos.file_name()? != "MacOS" {
        return None;
    }
    let contents = macos.parent()?;
    if contents.file_name()? != "Contents" {
        return None;
    }
    let app = contents.parent()?;
    app.extension()
        .is_some_and(|ext| ext == "app")
        .then(|| app.to_path_buf())
}

fn enclosing_bundle_id(exe: &Path) -> Option<String> {
    let app = app_bundle_path(exe)?;
    let info = plist::Value::from_file(app.join("Contents/Info.plist")).ok()?;
    info.as_dictionary()?
        .get("CFBundleIdentifier")?
        .as_string()
        .map(str::to_owned)
}

/// Resolve the isolated writable data directory for `Nemo Twin` (legacy default helper).
pub fn default_data_dir() -> Result<PathBuf> {
    default_data_dir_for(RuntimeIdentity::TWIN)
}

/// Resolve the writable data directory for `identity`, honoring `NEMO_TWIN_DATA_DIR`
/// and `NEMO_DATA_DIR` overrides cleanly.
pub fn default_data_dir_for(identity: RuntimeIdentity) -> Result<PathBuf> {
    if !identity.official
        && let Ok(explicit) = env::var("NEMO_TWIN_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    if let Ok(explicit) = env::var("NEMO_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    if identity.official
        && let Ok(explicit) = env::var("NEMO_TWIN_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var("HOME").context("HOME is not set")?;
    let folder = if identity.official {
        "Nemo"
    } else {
        "NemoTwin"
    };
    Ok(PathBuf::from(home)
        .join("Library/Application Support")
        .join(folder))
}

/// Ensure the data directory exists with owner-only `0700` permissions.
pub fn ensure_data_dir(dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir)
        .with_context(|| format!("create twin data directory {}", dir.display()))?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", dir.display()))?;
    Ok(dir.to_path_buf())
}

/// Resolve the read-only shared PR #65 4-bit model directory.
pub fn default_model_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_MODEL_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var("HOME").context("HOME is not set")?;
    let rev = PathBuf::from(home)
        .join("Library/Application Support/Nemo/models")
        .join(DEFAULT_MODEL_REV);
    if rev.is_dir() {
        return Ok(rev);
    }
    bail!(
        "PR #65 4-bit model not found at {} (pass --model-dir or set NEMO_TWIN_MODEL_DIR)",
        rev.display()
    )
}

/// Resolve the model directory for `nemo-fast` without failing when unprovisioned:
/// 1. Explicit CLI override or `NEMO_TWIN_MODEL_DIR`
/// 2. Managed `<data_dir>/models/<revision>` if present
/// 3. Shared read-only `~/Library/Application Support/Nemo/models/<revision>` if present
/// 4. Managed `<data_dir>/models/<revision>` (target for Setup & Repair download)
pub fn resolve_model_dir(data_dir: &Path, explicit_override: Option<PathBuf>) -> PathBuf {
    resolve_model_dir_for_profile(data_dir, PROFILE_NAME, explicit_override)
}

/// Resolve the model directory for a named manifest profile without failing when unprovisioned.
pub fn resolve_model_dir_for_profile(
    data_dir: &Path,
    profile: &str,
    explicit_override: Option<PathBuf>,
) -> PathBuf {
    if let Some(path) = explicit_override {
        return path;
    }
    if let Ok(explicit) = env::var("NEMO_TWIN_MODEL_DIR")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit);
    }
    let revision = model_store::manifest_for_profile(profile)
        .map(|m| m.revision.as_str())
        .unwrap_or(DEFAULT_MODEL_REV);
    let managed = data_dir.join("models").join(revision);
    if managed.is_dir() {
        return managed;
    }
    if let Ok(home) = env::var("HOME") {
        let shared = PathBuf::from(home)
            .join("Library/Application Support/Nemo/models")
            .join(revision);
        if shared.is_dir() {
            return shared;
        }
    }
    managed
}

/// Validate that the model directory contains required entry files for either
/// Nemotron (`nemo_mlx/pipeline.py`) or Cohere Transcribe 2 (`cohere_asr_v2`).
pub fn check_model_dir(dir: &Path) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "model directory does not exist: {}",
        dir.display()
    );
    let config_path = dir.join("config.json");
    ensure!(
        config_path.is_file(),
        "missing config.json in {}",
        dir.display()
    );
    let is_cohere = fs::read_to_string(&config_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(|m| m.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|model_type| model_type == "cohere_asr_v2");
    if is_cohere {
        for required in [
            "model.safetensors",
            "tokenizer.json",
            "processor_config.json",
        ] {
            ensure!(
                dir.join(required).is_file(),
                "missing {required} in {}",
                dir.display()
            );
        }
    } else {
        ensure!(
            dir.join("nemo_mlx/pipeline.py").is_file(),
            "missing nemo_mlx/pipeline.py in {}",
            dir.display()
        );
    }
    Ok(())
}

/// Locate the `twin-engine` launcher (`run-engine.sh`), checking the enclosing `.app`
/// bundle's `Contents/Resources/twin-engine/run-engine.sh` first so packaged apps are
/// 100% self-contained.
pub fn default_engine_cmd() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_ENGINE")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    if let Ok(exe) = env::current_exe()
        && let Some(app) = app_bundle_path(&exe)
    {
        let bundled = app.join("Contents/Resources/twin-engine/run-engine.sh");
        if bundled.is_file() {
            return Ok(bundled.canonicalize()?);
        }
    }
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/run-engine.sh"),
        PathBuf::from("twin/engine/run-engine.sh"),
        PathBuf::from("engine/run-engine.sh"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c.canonicalize()?);
        }
    }
    bail!("could not locate twin/engine/run-engine.sh (pass --engine-cmd or set NEMO_TWIN_ENGINE)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twin_data_dir_is_isolated_from_v1_nemo_dir() {
        let dir = PathBuf::from("/Users/example/Library/Application Support/NemoTwin");
        let v1_models = PathBuf::from("/Users/example/Library/Application Support/Nemo/models")
            .join(DEFAULT_MODEL_REV);
        assert_ne!(dir, v1_models);
        assert!(!dir.starts_with("/Users/example/Library/Application Support/Nemo/"));
        assert_eq!(BUNDLE_ID, "com.nemo.twin");
        assert_eq!(OFFICIAL_BUNDLE_ID, "computer.nemo.dictate");
    }

    #[test]
    fn runtime_identity_detects_official_vs_twin_executables() {
        assert_eq!(
            RuntimeIdentity::detect(
                false,
                Path::new("/Applications/Nemo.app/Contents/MacOS/nemo")
            ),
            RuntimeIdentity::OFFICIAL
        );
        assert_eq!(
            RuntimeIdentity::detect(
                false,
                Path::new("/Applications/NemoTwin.app/Contents/MacOS/nemo-twin-daemon")
            ),
            RuntimeIdentity::TWIN
        );
        assert_eq!(
            RuntimeIdentity::detect(true, Path::new("/tmp/nemo-twin-daemon")),
            RuntimeIdentity::OFFICIAL
        );
    }

    #[test]
    fn app_bundle_path_extracts_enclosing_bundle() {
        let app = app_bundle_path(Path::new(
            "/tmp/NemoTwin.app/Contents/MacOS/nemo-twin-daemon",
        ));
        assert_eq!(app.as_deref(), Some(Path::new("/tmp/NemoTwin.app")));
        assert!(app_bundle_path(Path::new("/usr/local/bin/nemo")).is_none());
    }

    #[test]
    fn ensure_data_dir_sets_0700_permissions() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("NemoTwin");
        ensure_data_dir(&data_dir).unwrap();
        let mode = fs::metadata(&data_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn check_model_dir_rejects_incomplete_store() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(check_model_dir(tmp.path()).is_err());
        fs::write(tmp.path().join("config.json"), b"{}").unwrap();
        assert!(check_model_dir(tmp.path()).is_err());
        fs::create_dir_all(tmp.path().join("nemo_mlx")).unwrap();
        fs::write(tmp.path().join("nemo_mlx/pipeline.py"), b"# ok").unwrap();
        assert!(check_model_dir(tmp.path()).is_ok());
    }

    #[test]
    fn check_model_dir_accepts_cohere_asr_v2_and_rejects_incomplete_cohere() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("config.json"),
            br#"{"model_type":"cohere_asr_v2"}"#,
        )
        .unwrap();
        assert!(check_model_dir(tmp.path()).is_err());
        fs::write(tmp.path().join("model.safetensors"), b"weights").unwrap();
        fs::write(tmp.path().join("tokenizer.json"), b"{}").unwrap();
        assert!(check_model_dir(tmp.path()).is_err());
        fs::write(tmp.path().join("processor_config.json"), b"{}").unwrap();
        assert!(check_model_dir(tmp.path()).is_ok());
    }

    #[test]
    fn resolve_model_dir_for_profile_uses_pinned_revision_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let cohere = resolve_model_dir_for_profile(tmp.path(), "cohere-transcribe-2", None);
        assert!(
            cohere.ends_with("models/48365bd792a8542f8a833ee468c261106a9dc80d"),
            "unexpected path: {}",
            cohere.display()
        );
    }
}
