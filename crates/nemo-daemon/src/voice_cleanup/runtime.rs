//! Native Rust + Apple Accelerate DPDFNet2 48 kHz HR speech denoiser runtime.
//!
//! Loads the pinned `dpdfnet2_48khz_hr.onnx` directly with zero ONNX Runtime or
//! third-party C++ dylibs, verifies its SHA-256 once, and reuses a warm denoiser
//! instance across recordings (`reset()` takes ~7 µs).
use anyhow::{Context, Result, ensure};
use nemo_voice_cleanup::DpdfNet2;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex, OnceLock},
};

const MODEL: &str = "Resources/voice-cleanup/dpdfnet2_48khz_hr.onnx";
const PINS: &str = include_str!("../../../../models/voice-cleanup.json");

static CONTENTS: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    let app = crate::paths::app_bundle_path(&std::env::current_exe().ok()?)?;
    let contents = app.join("Contents");
    contents.join(MODEL).is_file().then_some(contents)
});

static WARM_DENOISER: Mutex<Option<DpdfNet2>> = Mutex::new(None);
static MODEL_VERIFIED: OnceLock<Result<(), String>> = OnceLock::new();

pub fn available() -> bool {
    CONTENTS.is_some()
}

fn verify(path: &Path, key: &str) -> Result<()> {
    let pins: serde_json::Value = serde_json::from_str(PINS)?;
    let mut digest = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut digest)?;
    ensure!(
        pins["files"][key]["sha256"] == format!("{:x}", digest.finalize()),
        "Voice cleanup checksum mismatch"
    );
    Ok(())
}

pub(super) struct Denoiser {
    inner: Option<DpdfNet2>,
    pooled: bool,
}

impl Denoiser {
    pub(super) fn open() -> Result<Self> {
        if let Ok(mut slot) = WARM_DENOISER.lock()
            && let Some(mut cached) = slot.take()
        {
            cached.reset();
            return Ok(Self {
                inner: Some(cached),
                pooled: true,
            });
        }
        let contents = CONTENTS
            .as_ref()
            .context("Voice cleanup is unavailable in this build")?;
        let model_path = contents.join(MODEL);
        let verified =
            MODEL_VERIFIED.get_or_init(|| verify(&model_path, MODEL).map_err(|e| format!("{e:#}")));
        if let Err(msg) = verified {
            anyhow::bail!("{msg}");
        }
        let inner = DpdfNet2::from_file(&model_path)?;
        Ok(Self {
            inner: Some(inner),
            pooled: true,
        })
    }

    #[cfg(test)]
    pub(super) fn fixture() -> Result<Option<Self>> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/voice-cleanup");
        let model_path = dir.join("dpdfnet2_48khz_hr.onnx");
        if !model_path.is_file() {
            return Ok(None);
        }
        verify(&model_path, MODEL)?;
        let inner = DpdfNet2::from_file(&model_path)?;
        Ok(Some(Self {
            inner: Some(inner),
            pooled: false,
        }))
    }

    pub(super) fn process(&mut self, input: &[f32], end: bool, out: &mut Vec<f32>) -> Result<()> {
        self.inner
            .as_mut()
            .context("Denoiser already closed")?
            .process(input, end, out)
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        if self.pooled
            && let Some(mut inner) = self.inner.take()
            && let Ok(mut slot) = WARM_DENOISER.lock()
            && slot.is_none()
        {
            inner.reset();
            *slot = Some(inner);
        }
    }
}
