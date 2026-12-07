//! Fail-closed macOS Seatbelt confinement (`Offline.tla`, `Capture.tla`).
//!
//! - `confine_local_only()`: mirrors `sandbox/local-only.sb`; denies all non-loopback
//!   network traffic while allowing local Unix domain sockets. Failure to confine
//!   aborts startup (`FailClosed == TRUE`).
//! - `ENGINE_LOCAL_ONLY_PROFILE` / `confine_engine_local_only()`: mirrors
//!   `sandbox/engine-local-only.sb`; denies both external network traffic AND
//!   `device-microphone` so the Python/MLX inference subprocess can never open
//!   any microphone even though it inherits the parent app's TCC grant.
//! - `confine_download_only(data_dir)`: confines the isolated model download helper
//!   so it can reach HTTPS `*:443` and write only inside `<data_dir>/models`, while
//!   denying microphone access, `process-exec`, and reads of private user files.

use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::{CStr, CString, c_char, c_int},
    fs,
    path::Path,
};

pub const LOCAL_ONLY_PROFILE: &str = include_str!("../../../sandbox/local-only.sb");
pub const ENGINE_LOCAL_ONLY_PROFILE: &str = include_str!("../../../sandbox/engine-local-only.sb");

unsafe extern "C" {
    fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
    fn sandbox_free_error(errorbuf: *mut c_char);
}

/// Apply fail-closed local-only Seatbelt confinement to the current process.
///
/// Once applied, the daemon process cannot initiate external network connections
/// (`OperationalConfined` / `AudioConfined` in `Offline.tla`).
pub fn confine_local_only() -> Result<()> {
    confine_with_profile(LOCAL_ONLY_PROFILE)
}

/// Apply fail-closed local-only + microphone-denied Seatbelt confinement to the
/// current process (`nemo-engine`).
pub fn confine_engine_local_only() -> Result<()> {
    confine_with_profile(ENGINE_LOCAL_ONLY_PROFILE)
}

/// Apply fail-closed download-only Seatbelt confinement to the current process.
///
/// Allows outbound TCP `*:443` and local Unix domain sockets, permits writes only
/// inside canonical `<data_dir>/models` and `/dev/null`, denies microphone access
/// and `process-exec`, and restricts reads to system libraries, TLS roots/DNS config,
/// `/dev`, canonical `<data_dir>/models`, and the canonical current executable.
pub fn confine_download_only(data_dir: &Path) -> Result<()> {
    ensure!(
        data_dir.is_absolute(),
        "data_dir must be absolute for download sandbox confinement"
    );
    let models_dir = data_dir.join("models");
    fs::create_dir_all(&models_dir)
        .with_context(|| format!("create models directory {}", models_dir.display()))?;
    let models_canon = models_dir
        .canonicalize()
        .with_context(|| format!("canonicalize models directory {}", models_dir.display()))?;
    let exe_canon = std::env::current_exe()
        .context("locate current executable for download sandbox")?
        .canonicalize()
        .context("canonicalize current executable for download sandbox")?;

    let profile = build_download_only_profile(&models_canon, &exe_canon)?;
    confine_with_profile(&profile)
}

fn build_download_only_profile(models_dir: &Path, exe: &Path) -> Result<String> {
    let quote = |path: &Path| -> Result<String> {
        serde_json::to_string(&path.to_string_lossy()).context("quote Seatbelt path")
    };
    let models_quoted = quote(models_dir)?;
    let exe_quoted = quote(exe)?;
    Ok(format!(
        "(version 1)(allow default)(deny network*)(deny device-microphone)(deny process-exec)\n\
         (allow network-outbound (remote tcp \"*:443\"))\n\
         (allow network* (local unix-socket)(remote unix-socket))\n\
         (deny file-write*)(allow file-write* (subpath {models_quoted})(literal \"/dev/null\"))\n\
         (deny file-read-data)\n\
         (allow file-read-data (literal \"/\")(subpath \"/System\")(subpath \"/usr/bin\")\n\
         (subpath \"/usr/lib\")(subpath \"/usr/share\")(subpath \"/private/etc/ssl\")\n\
         (literal \"/private/etc/hosts\")(literal \"/private/etc/resolv.conf\")\n\
         (literal \"/private/etc/services\")(literal \"/private/etc/protocols\")(literal \"/private/etc/localtime\")\n\
         (subpath \"/dev\")(subpath {models_quoted})(literal {exe_quoted}))"
    ))
}

/// Apply an explicit Seatbelt profile fail-closed (used by unit tests to verify
/// invalid profiles fail closed instead of silently running unconfined).
pub fn confine_with_profile(profile_src: &str) -> Result<()> {
    let profile = CString::new(profile_src)?;
    let mut err: *mut c_char = std::ptr::null_mut();
    // SAFETY: `profile` is a valid NUL-terminated C string and `err` receives
    // an optional sandbox-owned error buffer freed via `sandbox_free_error`.
    let rc = unsafe { sandbox_init(profile.as_ptr(), 0, &mut err) };
    if rc != 0 {
        let msg = if err.is_null() {
            format!("sandbox_init failed with status {rc}")
        } else {
            let s = unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned();
            unsafe { sandbox_free_error(err) };
            s
        };
        bail!("failed to apply local-only Seatbelt sandbox: {msg}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::PathBuf, process::Command};

    #[test]
    fn profile_denies_network_and_allows_unix_sockets() {
        assert!(LOCAL_ONLY_PROFILE.contains("(deny network*)"));
        assert!(
            LOCAL_ONLY_PROFILE
                .contains("(allow network* (local unix-socket) (remote unix-socket))")
        );
        assert!(ENGINE_LOCAL_ONLY_PROFILE.contains("(deny network*)"));
        assert!(ENGINE_LOCAL_ONLY_PROFILE.contains("(deny device-microphone)"));
        assert!(
            ENGINE_LOCAL_ONLY_PROFILE
                .contains("(allow network* (local unix-socket) (remote unix-socket))")
        );
    }

    #[test]
    fn engine_sandbox_denies_microphone_and_external_network_in_kernel() {
        unsafe extern "C" {
            fn sandbox_check(
                pid: libc::pid_t,
                operation: *const c_char,
                filter_type: c_int,
            ) -> c_int;
        }
        const MARKER: &str = "NEMO_ENGINE_SANDBOX_MIC_TEST";
        if std::env::var_os(MARKER).is_some() {
            confine_engine_local_only().unwrap();
            let pid = unsafe { libc::getpid() };
            let mic_op = CString::new("device-microphone").unwrap();
            let mic_rc = unsafe { sandbox_check(pid, mic_op.as_ptr(), 0) };
            assert_eq!(
                mic_rc, 1,
                "expected kernel Seatbelt denial (1) for device-microphone, got {mic_rc}"
            );
            let err = std::net::TcpStream::connect_timeout(
                &"1.1.1.1:443".parse().unwrap(),
                std::time::Duration::from_secs(2),
            )
            .expect_err("engine sandbox must deny external TCP connections");
            assert_eq!(err.raw_os_error(), Some(libc::EPERM));
            return;
        }
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sandbox::tests::engine_sandbox_denies_microphone_and_external_network_in_kernel",
                "--nocapture",
            ])
            .env(MARKER, "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }

    #[test]
    fn invalid_profile_fails_closed() {
        let err = confine_with_profile("(this is not valid seatbelt syntax")
            .expect_err("invalid profile must fail closed");
        assert!(
            err.to_string()
                .contains("failed to apply local-only Seatbelt sandbox"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn download_sandbox_rejects_relative_data_dir() {
        let err = confine_download_only(Path::new("relative/data")).unwrap_err();
        assert!(err.to_string().contains("absolute"), "{err:#}");
    }

    #[test]
    fn download_sandbox_denies_exec_and_private_reads() {
        const MARKER: &str = "NEMO_DOWNLOAD_SANDBOX_TEST";
        const DATA_ENV: &str = "NEMO_DOWNLOAD_SANDBOX_DATA_DIR";
        if let (Some(secret), Some(data_dir)) =
            (std::env::var_os(MARKER), std::env::var_os(DATA_ENV))
        {
            let data_dir = PathBuf::from(data_dir);
            confine_download_only(&data_dir).unwrap();
            unsafe extern "C" {
                fn sandbox_check(
                    pid: libc::pid_t,
                    operation: *const c_char,
                    filter_type: c_int,
                ) -> c_int;
            }
            let pid = unsafe { libc::getpid() };
            let mic_op = CString::new("device-microphone").unwrap();
            assert_eq!(
                unsafe { sandbox_check(pid, mic_op.as_ptr(), 0) },
                1,
                "download sandbox must deny device-microphone in kernel"
            );
            assert_eq!(
                Command::new("/usr/bin/true")
                    .status()
                    .unwrap_err()
                    .raw_os_error(),
                Some(libc::EPERM)
            );
            assert_eq!(fs::read(data_dir.join("models/fixture")).unwrap(), b"model");
            assert_eq!(
                fs::read(secret).unwrap_err().raw_os_error(),
                Some(libc::EPERM)
            );
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        fs::create_dir_all(data.join("models")).unwrap();
        fs::write(data.join("models/fixture"), b"model").unwrap();
        let secret = root.path().join("private-recording.wav");
        fs::write(&secret, b"private synthetic fixture").unwrap();
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sandbox::tests::download_sandbox_denies_exec_and_private_reads",
                "--nocapture",
            ])
            .env(MARKER, &secret)
            .env(DATA_ENV, &data)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}
