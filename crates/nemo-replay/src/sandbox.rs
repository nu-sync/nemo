//! Fail-closed macOS Seatbelt local-only confinement (`Offline.tla`).

use anyhow::{Result, bail};
use std::ffi::{CStr, CString, c_char, c_int};

pub const ENGINE_LOCAL_ONLY_PROFILE: &str = include_str!("../../../sandbox/engine-local-only.sb");

unsafe extern "C" {
    fn sandbox_init(profile: *const c_char, flags: u64, errorbuf: *mut *mut c_char) -> c_int;
    fn sandbox_free_error(errorbuf: *mut c_char);
}

/// Apply fail-closed local-only + microphone-denied Seatbelt confinement to `nemo-replay`.
/// Denies all non-loopback network traffic and `device-microphone` while allowing local UDS.
pub fn confine_engine_local_only() -> Result<()> {
    let profile = CString::new(ENGINE_LOCAL_ONLY_PROFILE)?;
    let mut err: *mut c_char = std::ptr::null_mut();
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
