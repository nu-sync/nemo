pub mod install;
pub mod native;
pub mod package;

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    path::Path,
    process::{Command, Stdio},
};

pub fn run(command: &mut Command) -> Result<String> {
    let result = command
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Cannot execute {command:?}"))?;
    ensure!(
        result.status.success(),
        "Command failed ({:?}): {}{}",
        command,
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    Ok(String::from_utf8(result.stdout)?)
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    loop {
        let count = file.read(&mut bytes)?;
        if count == 0 {
            return Ok(format!("{:x}", digest.finalize()));
        }
        digest.update(&bytes[..count]);
    }
}

const CAPTURE_FIR_SOURCE: &str = "nemo-capture-fir.c";

const RUNTIME_FILES: &[&str] = &[
    "nemo-fast.sh",
    "nemo-fast.py",
    "nemo-fast.py.lock",
    "nemo_fast/__init__.py",
    "nemo_fast/acoustic.py",
    "nemo_fast/audio.py",
    "nemo_fast/ending.py",
    "nemo_fast/helper.py",
    "nemo_fast/live.py",
    "nemo_fast/projection.py",
    "nemo_fast/projection-verifier.bin",
    "nemo_fast/rolling.py",
    "nemo_fast/scoring.py",
    "nemo_fast/selection.py",
    "mlx-serve.py",
    "mlx-serve.py.lock",
    "mlx-runner.sh",
    "nemo_mtp.py",
    "nemo_mlx_audio.py",
    "nemo_registers.py",
    "nemo_native_verifier.py",
    "nemo_verifier_capture.py",
    "nemo_prefix.py",
    "nemo_prefix_storage.py",
    "nemo_prepare_prompt_banks.py",
];

/// Hash the helper files and native capture source for `Contents/Resources/runtime`.
///
/// Installers compare this alongside the executable so a helper-only change is not
/// mistaken for an already-current installation.
pub fn runtime_sha256(root: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    for name in RUNTIME_FILES.iter().copied().chain([CAPTURE_FIR_SOURCE]) {
        let path = root.join("scripts").join(name);
        let bytes =
            std::fs::read(&path).with_context(|| format!("Cannot read {}", path.display()))?;
        digest.update(name.as_bytes());
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(&bytes);
    }
    Ok(format!("{:x}", digest.finalize()))
}
