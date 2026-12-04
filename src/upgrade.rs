//! Report the installed daemon's actual grants and active settings together.
//! A permission repair is independent of install transaction rollback.
use crate::{
    bootstrap,
    config::{self, Config},
    control,
    permissions::{Microphone, Snapshot},
    readiness::{Activity, Blocker, Readiness},
    storage,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    thread,
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize)]
pub struct Report {
    identity: Value,
    message: String,
    checking: bool,
    repair: bool,
}

impl Report {
    pub fn new(identity: &Value, config: &Config, grants: Snapshot, state: &Readiness) -> Self {
        let has = |blocker| state.blockers.contains(&blocker);
        let needs_access =
            !grants.accessibility && (config.paste || !grants.shortcut_allowed(&config.hotkey));
        let microphone = match grants.microphone {
            Microphone::Authorized => "authorized",
            Microphone::Denied => "denied",
            Microphone::Restricted => "restricted",
            Microphone::NotDetermined => "not requested",
        };
        let accessibility = if grants.accessibility {
            "granted"
        } else if needs_access {
            "required"
        } else {
            "unused"
        };
        let paste = if !config.paste {
            "clipboard only"
        } else if grants.accessibility {
            "allowed"
        } else {
            "blocked"
        };
        let checking = state.activity == Activity::Checking || has(Blocker::CheckingMicrophones);
        let repair = needs_access
            || !grants.recording_allowed()
            || state
                .blockers
                .iter()
                .any(|b| *b != Blocker::CheckingMicrophones);
        let headline = if needs_access {
            "Needs Accessibility".into()
        } else if repair {
            "Needs setup".into()
        } else {
            state.summary()
        };
        let shortcut = if has(Blocker::Accessibility) || has(Blocker::ShortcutUnavailable) {
            "blocked"
        } else {
            "registered"
        };
        let model = if has(Blocker::ModelMissing) {
            "missing"
        } else {
            "present"
        };
        let mut message = format!(
            "{headline} · microphone {microphone} · Accessibility {accessibility} · shortcut {shortcut} · paste {paste} · {} model {model}",
            config.speech_profile().label()
        );
        for blocker in &state.blockers {
            message.push_str(&format!("\n  {}", blocker.label(&state.shortcut)));
        }
        if needs_access {
            message.push_str(&format!("\n  {}", Blocker::Accessibility.remedy()));
        }
        Self {
            identity: identity.clone(),
            message,
            checking,
            repair,
        }
    }
}

pub fn report(deferred: bool) -> Result<()> {
    ensure!(
        config::data_dir().is_absolute(),
        "NEMO_DATA_DIR must be an absolute path"
    );
    if deferred {
        // A stale socket or another build must not suppress repair on first launch.
        storage::atomic_write(&config::data_dir().join("setup-after-update"), b"1")?;
        if !control::socket().exists() {
            println!("Permissions unchecked. Nemo will check them on next launch.");
            return Ok(());
        }
    }
    let expected = if bootstrap::bundled() {
        let path = std::env::current_exe()?.canonicalize()?;
        let hash = nemo_build::sha256(&path)?;
        Some((path, hash))
    } else {
        None
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let report = loop {
        let report: Report = serde_json::from_str(&control::send("upgrade-status")?)
            .context("The running app did not return an upgrade report")?;
        if let Some((path, hash)) = &expected {
            nemo_build::install::validate_identity(&report.identity, path, hash)?;
        }
        if !report.checking || report.repair || Instant::now() >= deadline {
            break report;
        }
        thread::sleep(Duration::from_millis(100));
    };
    println!("{}", report.message);
    if report.repair {
        ensure!(
            control::send("setup")? == "accepted",
            "Open Setup & Repair to continue"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::readiness::Input;

    fn observe(config: Config, grants: Snapshot) -> Report {
        let state = Readiness::observe(
            Activity::Idle,
            &config.hotkey,
            grants,
            true,
            &Input::Available,
            true,
            true,
        );
        Report::new(&Value::Null, &config, grants, &state)
    }

    #[test]
    fn missing_access_blocks_paste_even_with_a_registered_combination() {
        let grants = Snapshot {
            accessibility: false,
            microphone: Microphone::Authorized,
        };
        let mut config = Config {
            hotkey: "Control+Shift+Space".parse().unwrap(),
            paste: true,
            ..Config::default()
        };
        let report = observe(config.clone(), grants);
        assert!(report.repair);
        assert!(report.message.contains("Needs Accessibility"));
        assert!(report.message.contains("remove its entry"));
        assert!(!report.message.contains("Ready"));
        config.paste = false;
        let report = observe(config.clone(), grants);
        assert!(!report.repair);
        assert!(report.message.contains("clipboard only"));
        config.hotkey = crate::shortcut::Shortcut::RightOption;
        assert!(observe(config, grants).repair);
    }

    #[test]
    fn microphone_denial_and_restored_grants_are_distinct() {
        let mut grants = Snapshot {
            accessibility: true,
            microphone: Microphone::Denied,
        };
        let report = observe(Config::default(), grants);
        assert!(report.repair);
        assert!(report.message.contains("microphone denied"));
        grants.microphone = Microphone::Authorized;
        let report = observe(Config::default(), grants);
        assert!(!report.repair);
        assert!(report.message.contains("Ready"));
    }
}
