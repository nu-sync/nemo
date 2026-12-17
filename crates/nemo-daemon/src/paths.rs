//! Bundle, data, model, and engine path resolution for Nemo (`computer.nemo.dictate`).

use crate::model_store::{self, PROFILE_NAME};
use anyhow::{Context, Result, bail, ensure};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

pub const BUNDLE_ID: &str = "computer.nemo.dictate";
pub const APP_NAME: &str = "Nemo";
pub const DEFAULT_MODEL_REV: &str = "48365bd792a8542f8a833ee468c261106a9dc80d";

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

/// Read `signing_mode` from `<app_bundle>/Contents/Resources/install-receipt.json`
/// via a plain file read (Seatbelt-safe, zero subprocesses).
///
/// Returns `true` only when the bundle receipt explicitly records `"signing_mode": "adhoc"`.
pub fn bundle_is_adhoc_signed(app_bundle: &Path) -> bool {
    let receipt_path = app_bundle.join("Contents/Resources/install-receipt.json");
    let Ok(raw) = fs::read_to_string(receipt_path) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    parsed
        .get("signing_mode")
        .and_then(|value| value.as_str())
        .is_some_and(|mode| mode == "adhoc")
}

/// Resolve the writable Nemo data directory, honoring `NEMO_DATA_DIR`.
pub fn default_data_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Library/Application Support/Nemo"))
}

/// Ensure the data directory exists with owner-only `0700` permissions.
pub fn ensure_data_dir(dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir)
        .with_context(|| format!("create Nemo data directory {}", dir.display()))?;
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", dir.display()))?;
    Ok(dir.to_path_buf())
}

/// Path to the shared owner-only `NTM2` engine socket (`<data_dir>/engine.sock`).
pub fn engine_socket_path(data_dir: &Path) -> PathBuf {
    data_dir.join("engine.sock")
}

/// Resolve the Cohere Transcribe 2 (2B) model directory.
pub fn default_model_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_MODEL_DIR")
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
        "Cohere Transcribe 2 (2B) model not found at {} (pass --model-dir or set NEMO_MODEL_DIR)",
        rev.display()
    )
}

/// Resolve the model directory for `cohere-transcribe-2` without failing when unprovisioned:
/// 1. Explicit CLI override or `NEMO_MODEL_DIR`
/// 2. Managed `<data_dir>/models/<revision>` if present
/// 3. Shared `~/Library/Application Support/Nemo/models/<revision>` if present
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
    if let Ok(explicit) = env::var("NEMO_MODEL_DIR")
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

/// Validate that the model directory contains required Cohere Transcribe 2 (`cohere_asr_v2`) files.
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
    let config_raw = fs::read_to_string(&config_path)
        .with_context(|| format!("read {}", config_path.display()))?;
    let config_json: serde_json::Value = serde_json::from_str(&config_raw)
        .with_context(|| format!("parse {}", config_path.display()))?;
    let model_type = config_json
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    ensure!(
        model_type == "cohere_asr_v2",
        "unsupported model_type {:?} in {} (expected \"cohere_asr_v2\")",
        model_type,
        config_path.display()
    );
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
    Ok(())
}

/// Locate the `nemo-engine` launcher (`run-engine.sh`), checking the enclosing `.app`
/// bundle's `Contents/Resources/engine/run-engine.sh` first so packaged apps are
/// 100% self-contained.
pub fn default_engine_cmd() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_ENGINE")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    if let Ok(exe) = env::current_exe()
        && let Some(app) = app_bundle_path(&exe)
    {
        let bundled = app.join("Contents/Resources/engine/run-engine.sh");
        if bundled.is_file() {
            return Ok(bundled.canonicalize()?);
        }
    }
    let candidates = [
        // Debug builds only: a release binary must not name the builder's folders.
        #[cfg(debug_assertions)]
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/run-engine.sh"),
        PathBuf::from("engine/run-engine.sh"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c.canonicalize()?);
        }
    }
    bail!("could not locate engine/run-engine.sh (pass --engine-cmd or set NEMO_ENGINE)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_nemo_identity_constants_are_preserved() {
        assert_eq!(BUNDLE_ID, "computer.nemo.dictate");
        assert_eq!(APP_NAME, "Nemo");
    }

    #[test]
    fn app_bundle_path_extracts_enclosing_bundle() {
        let app = app_bundle_path(Path::new("/tmp/Nemo.app/Contents/MacOS/nemo"));
        assert_eq!(app.as_deref(), Some(Path::new("/tmp/Nemo.app")));
        assert!(app_bundle_path(Path::new("/usr/local/bin/nemo")).is_none());
    }

    #[test]
    fn bundle_is_adhoc_signed_reads_install_receipt_without_subprocesses() {
        let tmp = tempfile::tempdir().unwrap();
        let app = tmp.path().join("Nemo.app");
        let resources = app.join("Contents/Resources");
        fs::create_dir_all(&resources).unwrap();

        assert!(!bundle_is_adhoc_signed(&app));

        let receipt = resources.join("install-receipt.json");
        fs::write(&receipt, br#"{"signing_mode":"adhoc"}"#).unwrap();
        assert!(bundle_is_adhoc_signed(&app));

        fs::write(&receipt, br#"{"signing_mode":"certificate"}"#).unwrap();
        assert!(!bundle_is_adhoc_signed(&app));

        fs::write(&receipt, br#"{"version":"0.2.0"}"#).unwrap();
        assert!(!bundle_is_adhoc_signed(&app));
    }

    #[test]
    fn ensure_data_dir_sets_0700_permissions() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("Nemo");
        ensure_data_dir(&data_dir).unwrap();
        let mode = fs::metadata(&data_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        assert_eq!(engine_socket_path(&data_dir), data_dir.join("engine.sock"));
    }

    #[test]
    fn check_model_dir_accepts_cohere_asr_v2_and_rejects_incomplete_or_wrong_type() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(check_model_dir(tmp.path()).is_err());
        fs::write(tmp.path().join("config.json"), b"{}").unwrap();
        assert!(check_model_dir(tmp.path()).is_err());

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
    fn resolve_model_dir_uses_pinned_cohere_revision_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let cohere = resolve_model_dir(tmp.path(), None);
        assert!(
            cohere.ends_with("models/48365bd792a8542f8a833ee468c261106a9dc80d"),
            "unexpected path: {}",
            cohere.display()
        );
    }
}
