//! Small, worker-confined binding to the pinned sherpa-onnx 2.0.4 C API.
//! Only load the signed application's own framework. The audio callback,
//! preferences window and default capture path never initialize ONNX Runtime.
use super::{HOP, RATE};
use anyhow::{Context, Result, ensure};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    fs::File,
    path::{Path, PathBuf},
    sync::LazyLock,
};

const FRAMEWORK: &str = "Frameworks/libsherpa-onnx-c-api.dylib";
const MODEL: &str = "Resources/voice-cleanup/dpdfnet2_48khz_hr.onnx";
const PINS: &str = include_str!("../../../../models/voice-cleanup.json");

static CONTENTS: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    let app = crate::paths::app_bundle_path(&std::env::current_exe().ok()?)?;
    let contents = app.join("Contents");
    [FRAMEWORK, MODEL, "Frameworks/libonnxruntime.dylib"]
        .iter()
        .all(|path| contents.join(path).is_file())
        .then_some(contents)
});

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

// sherpa-onnx/c-api/c-api.h. OnlineSpeechDenoiserConfig wraps a single
// OfflineSpeechDenoiserModelConfig. DPDFNet's nested tail padding matters.
#[repr(C)]
struct DpdfNet {
    model: *const c_char,
    attenuation_limit_db: f32,
}

#[repr(C)]
struct Config {
    gtcrn: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    dpdfnet: DpdfNet,
    voxlock: [*const c_char; 3],
}

#[repr(C)]
struct Audio {
    samples: *const f32,
    n: i32,
    sample_rate: i32,
}

type Handle = *const c_void;
type GetVersion = unsafe extern "C" fn() -> *const c_char;
type Create = unsafe extern "C" fn(*const Config) -> Handle;
type GetInt = unsafe extern "C" fn(Handle) -> i32;
type Run = unsafe extern "C" fn(Handle, *const f32, i32, i32) -> *const Audio;
type Flush = unsafe extern "C" fn(Handle) -> *const Audio;
type Free = unsafe extern "C" fn(*const Audio);
type Destroy = unsafe extern "C" fn(Handle);

pub(super) struct Denoiser {
    handle: Handle,
    run: Run,
    flush: Flush,
    free: Free,
    destroy: Destroy,
    _library: Library,
}

impl Denoiser {
    pub(super) fn open() -> Result<Self> {
        let contents = CONTENTS
            .as_ref()
            .context("Voice cleanup is unavailable in this build")?;
        Self::load(&contents.join(FRAMEWORK), &contents.join(MODEL))
    }

    #[cfg(test)]
    pub(super) fn fixture() -> Result<Option<Self>> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/voice-cleanup");
        if !dir.exists() {
            return Ok(None);
        }
        let staged = |key: &str| dir.join(Path::new(key).file_name().unwrap());
        static CHECKED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        CHECKED.get_or_init(|| {
            for key in [FRAMEWORK, "Frameworks/libonnxruntime.dylib"] {
                verify(&staged(key), key).unwrap();
            }
        });
        Self::load(&staged(FRAMEWORK), &staged(MODEL)).map(Some)
    }

    fn load(framework: &Path, model: &Path) -> Result<Self> {
        verify(model, MODEL)?;
        let filename = CString::new(model.as_os_str().as_encoded_bytes())?;
        let config = Config {
            gtcrn: c"".as_ptr(),
            num_threads: 1,
            debug: 0,
            provider: c"cpu".as_ptr(),
            dpdfnet: DpdfNet {
                model: filename.as_ptr(),
                attenuation_limit_db: 0.0,
            },
            voxlock: [c"".as_ptr(); 3],
        };
        // SAFETY: Private paths under Contents, pinned before signing (or
        // verified test fixtures). The versioned C ABI above matches the
        // bundled header. All strings live through Create, which copies the
        // settings. Resolve all symbols before allocating the owned handle.
        unsafe {
            let lib = Library::new(framework)?;
            let version = lib.get::<GetVersion>(b"SherpaOnnxGetVersionStr")?();
            ensure!(
                !version.is_null() && CStr::from_ptr(version) == c"2.0.4",
                "Unexpected voice cleanup runtime"
            );
            let rate = *lib.get::<GetInt>(b"SherpaOnnxOnlineSpeechDenoiserGetSampleRate")?;
            let shift =
                *lib.get::<GetInt>(b"SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples")?;
            let run = *lib.get::<Run>(b"SherpaOnnxOnlineSpeechDenoiserRun")?;
            let flush = *lib.get::<Flush>(b"SherpaOnnxOnlineSpeechDenoiserFlush")?;
            let free = *lib.get::<Free>(b"SherpaOnnxDestroyDenoisedAudio")?;
            let destroy = *lib.get::<Destroy>(b"SherpaOnnxDestroyOnlineSpeechDenoiser")?;
            let handle = lib.get::<Create>(b"SherpaOnnxCreateOnlineSpeechDenoiser")?(&config);
            ensure!(!handle.is_null(), "Cannot start voice cleanup");
            let denoiser = Self {
                handle,
                run,
                flush,
                free,
                destroy,
                _library: lib,
            };
            ensure!(
                rate(handle) == RATE as i32 && shift(handle) == HOP as i32,
                "Unexpected voice cleanup frame size"
            );
            Ok(denoiser)
        }
    }

    pub(super) fn process(&mut self, input: &[f32], end: bool, out: &mut Vec<f32>) -> Result<()> {
        // SAFETY: exclusive use of a live handle. Run consumes the slice
        // synchronously. Each non-null result is copied and freed once.
        unsafe {
            if !input.is_empty() {
                let result = (self.run)(
                    self.handle,
                    input.as_ptr(),
                    input.len().try_into()?,
                    RATE as i32,
                );
                self.collect(result, out)?;
            }
            if end {
                self.collect((self.flush)(self.handle), out)?;
            }
        }
        Ok(())
    }

    unsafe fn collect(&self, result: *const Audio, out: &mut Vec<f32>) -> Result<()> {
        // SAFETY: result came from Run/Flush on this handle. Null means
        // buffering. The library owns the contiguous samples until free.
        unsafe {
            if let Some(audio) = result.as_ref() {
                let valid = audio.n == 0
                    || (audio.n > 0
                        && audio.sample_rate == RATE as i32
                        && !audio.samples.is_null());
                if valid && audio.n > 0 {
                    out.extend_from_slice(std::slice::from_raw_parts(
                        audio.samples,
                        audio.n as usize,
                    ));
                }
                (self.free)(result);
                ensure!(valid, "Invalid voice cleanup output");
            }
        }
        Ok(())
    }
}

impl Drop for Denoiser {
    fn drop(&mut self) {
        // SAFETY: the unique handle is destroyed before the library unloads.
        unsafe { (self.destroy)(self.handle) }
    }
}
