//! macOS Launch at Login integration via `SMAppService`.

use anyhow::{Result, anyhow, ensure};
use objc2_foundation::NSBundle;
use objc2_service_management::SMAppService;
pub use objc2_service_management::SMAppServiceStatus;

/// Returns `true` only when running from a packaged `.app` bundle.
pub fn available() -> bool {
    NSBundle::mainBundle()
        .bundlePath()
        .to_string()
        .ends_with(".app")
}

/// Current macOS login-item registration status (`NotFound` when unbundled).
pub fn status() -> SMAppServiceStatus {
    if !available() {
        return SMAppServiceStatus::NotFound;
    }
    unsafe { SMAppService::mainAppService().status() }
}

/// Returns `true` when Launch at Login is enabled for the running app bundle.
pub fn is_enabled() -> bool {
    status() == SMAppServiceStatus::Enabled
}

/// Register or unregister the running `.app` bundle as a macOS login item.
pub fn set_enabled(enabled: bool) -> Result<()> {
    ensure!(
        available(),
        "Open the app bundle to change launch on startup"
    );
    unsafe {
        let service = SMAppService::mainAppService();
        let current = service.status();
        if enabled {
            if current != SMAppServiceStatus::Enabled
                && current != SMAppServiceStatus::RequiresApproval
                && let Err(error) = service.registerAndReturnError()
                && service.status() != SMAppServiceStatus::RequiresApproval
            {
                return Err(anyhow!("{error}"));
            }
            if service.status() == SMAppServiceStatus::RequiresApproval {
                SMAppService::openSystemSettingsLoginItems();
            }
            ensure!(
                matches!(
                    service.status(),
                    SMAppServiceStatus::Enabled | SMAppServiceStatus::RequiresApproval
                ),
                "macOS did not register Nemo Twin as a login item"
            );
        } else if current != SMAppServiceStatus::NotRegistered {
            service
                .unregisterAndReturnError()
                .map_err(|error| anyhow!("{error}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbundled_commands_cannot_register_a_login_item() {
        assert!(!available());
        assert!(!is_enabled());
        assert_eq!(status(), SMAppServiceStatus::NotFound);
        for enabled in [true, false] {
            assert_eq!(
                set_enabled(enabled).unwrap_err().to_string(),
                "Open the app bundle to change launch on startup"
            );
        }
    }
}
