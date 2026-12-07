//! Fail-closed macOS Seatbelt local-only confinement (`Offline.tla`).
//!
//! Mirrors `twin/local-only.sb`: denies all non-loopback network traffic while
//! allowing local Unix domain sockets. Failure to confine aborts startup
//! (`FailClosed == TRUE`).

use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_int};

pub const LOCAL_ONLY_PROFILE: &str = include_str!("../../../local-only.sb");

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

    #[test]
    fn profile_denies_network_and_allows_unix_sockets() {
        assert!(LOCAL_ONLY_PROFILE.contains("(deny network*)"));
        assert!(LOCAL_ONLY_PROFILE.contains("(allow network* (local unix-socket) (remote unix-socket))"));
    }

    #[test]
    fn invalid_profile_fails_closed() {
        let err = confine_with_profile("(this is not valid seatbelt syntax")
            .expect_err("invalid profile must fail closed");
        assert!(
            err.to_string().contains("failed to apply local-only Seatbelt sandbox"),
            "unexpected error: {err:#}"
        );
    }
}
