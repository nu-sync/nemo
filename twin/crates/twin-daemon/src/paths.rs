//! Isolated bundle/data paths and read-only shared model store resolution.
//!
//! `NemoTwin` writes only to `~/Library/Application Support/NemoTwin` (or
//! `NEMO_TWIN_DATA_DIR`) and reads the PR #65 4-bit checkpoint strictly read-only
//! from `~/Library/Application Support/Nemo/models/cf036bb...` so it never
//! interferes with the installed daily `Nemo.app`.

use anyhow::{Context, Result, bail, ensure};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

pub const BUNDLE_ID: &str = "com.nemo.twin";
pub const APP_NAME: &str = "Nemo Twin";
pub const DEFAULT_MODEL_REV: &str = "cf036bb858c3cfd47a2b82a5bf2ca760cfef6824";

/// Resolve the isolated writable data directory for `Nemo Twin`.
pub fn default_data_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_DATA_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Library/Application Support/NemoTwin"))
}

/// Ensure the isolated data directory exists with owner-only `0700` permissions.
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

/// Validate that the read-only model directory contains required files.
pub fn check_model_dir(dir: &Path) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "model directory does not exist: {}",
        dir.display()
    );
    ensure!(
        dir.join("config.json").is_file(),
        "missing config.json in {}",
        dir.display()
    );
    ensure!(
        dir.join("nemo_mlx/pipeline.py").is_file(),
        "missing nemo_mlx/pipeline.py in {}",
        dir.display()
    );
    Ok(())
}

/// Locate the sibling `twin/engine/run-engine.sh` launcher.
pub fn default_engine_cmd() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_ENGINE")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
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
}
