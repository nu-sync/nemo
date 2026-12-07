use anyhow::{Result, ensure};
use std::{path::Path, process::Command};

fn available_identities() -> Result<String> {
    crate::run(Command::new("/usr/bin/security").args(["find-identity", "-v", "-p", "codesigning"]))
}

fn identities(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.lines().filter_map(|line| {
        let hash = line.split_whitespace().nth(1)?;
        let (_, name) = line.split_once('"')?;
        let (name, _) = name.rsplit_once('"')?;
        (hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((hash, name))
    })
}

fn first_install_identity(list: &str) -> Result<Option<String>> {
    let mut candidates =
        identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    let Some((hash, name)) = candidates.next() else {
        eprintln!(
            "Using ad hoc signing. Changed builds may need new microphone and Accessibility grants."
        );
        return Ok(None);
    };
    ensure!(
        candidates.next().is_none(),
        "Multiple Apple Development identities. Choose one with NEMO_SIGN_IDENTITY or select ad hoc signing with NEMO_SIGN_IDENTITY=-."
    );
    eprintln!("Signing Nemo with {name}");
    Ok(Some(hash.to_owned()))
}

fn adhoc_migration_hint(list: &str) -> String {
    let mut candidates =
        identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    match (candidates.next(), candidates.next()) {
        (Some((hash, name)), None) => format!(
            "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nFound stable certificate: {name} ({hash}).\nTo avoid future permission resets, migrate once with:\n  NEMO_SIGN_IDENTITY={hash} cargo xtask upgrade --allow-permission-reset"
        ),
        (Some(_), Some(_)) => "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nMultiple Apple Development certificates are available; run `security find-identity -v -p codesigning` and migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset".into(),
        (None, _) => "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nTo avoid future permission resets, create a free Apple Development signing certificate in Xcode, then migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset".into(),
    }
}

pub fn signing_identity(existing: &Path) -> Result<Option<String>> {
    if !existing.try_exists()? {
        return first_install_identity(&available_identities()?);
    }
    let details = Command::new("/usr/bin/codesign")
        .args(["-dv", "--verbose=4"])
        .arg(existing)
        .output()?;
    ensure!(
        details.status.success(),
        "Cannot inspect installed signing identity"
    );
    let details = String::from_utf8_lossy(&details.stderr);
    let Some(authority) = details
        .lines()
        .find_map(|line| line.strip_prefix("Authority="))
    else {
        let available = available_identities().unwrap_or_default();
        eprintln!("{}", adhoc_migration_hint(&available));
        return Ok(None);
    };
    for (hash, name) in identities(&available_identities()?) {
        // Renewed certificates can share a display name. Reuse the actual leaf.
        if name == authority && signer_matches(existing, hash)? {
            return Ok(Some(hash.to_owned()));
        }
    }
    anyhow::bail!(
        "The installed app's signing certificate is unavailable. Set NEMO_SIGN_IDENTITY to a usable identity"
    )
}

pub fn signer_matches(app: &Path, requested: &str) -> Result<bool> {
    if requested == "-" {
        let result = Command::new("/usr/bin/codesign")
            .args(["-dv", "--verbose=4"])
            .arg(app)
            .output()?;
        return Ok(result.status.success()
            && String::from_utf8_lossy(&result.stderr)
                .lines()
                .any(|line| line == "Signature=adhoc"));
    }
    // Test the installed leaf certificate, including when two keys have the same display name.
    let list;
    let hash = if requested.len() == 40 && requested.bytes().all(|b| b.is_ascii_hexdigit()) {
        requested
    } else {
        list = available_identities()?;
        let mut matches = identities(&list).filter(|(_, name)| name.contains(requested));
        let Some((hash, _)) = matches.next() else {
            return Ok(false);
        };
        ensure!(
            matches.next().is_none(),
            "Ambiguous signing identity. Set NEMO_SIGN_IDENTITY to the certificate fingerprint."
        );
        hash
    };
    Ok(Command::new("/usr/bin/codesign")
        .args([
            "--verify",
            "-R",
            &format!("=certificate leaf = H\"{hash}\""),
        ])
        .arg(app)
        .output()?
        .status
        .success())
}

#[cfg(test)]
mod signing_tests {
    use super::*;
    use std::fs;

    #[test]
    fn first_install_selects_only_an_unambiguous_development_identity() {
        let hash = "1".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let distribution = format!("2) {hash} \"Developer ID Application: Local\"");
        assert!(first_install_identity("").unwrap().is_none());
        assert!(first_install_identity(&distribution).unwrap().is_none());
        assert_eq!(
            first_install_identity(&format!("{dev}\n{distribution}")).unwrap(),
            Some(hash.clone())
        );
        assert!(first_install_identity(&format!("{dev}\n{dev}")).is_err());

        let single_hint = adhoc_migration_hint(&dev);
        assert!(single_hint.contains(&format!("NEMO_SIGN_IDENTITY={hash}")));
        assert!(single_hint.contains("Apple Development: Local"));

        let multi_hint = adhoc_migration_hint(&format!("{dev}\n{dev}"));
        assert!(multi_hint.contains("security find-identity"));

        let none_hint = adhoc_migration_hint(&distribution);
        assert!(none_hint.contains("NEMO_SIGN_IDENTITY=<fingerprint>"));
    }

    #[test]
    fn signer_matches_detects_adhoc_signed_bundle() {
        let root = tempfile::tempdir().unwrap();
        let app = root.path().join("Nemo.app");
        fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
        fs::copy("/usr/bin/true", app.join("Contents/MacOS/nemo")).unwrap();
        let mut info = plist::Dictionary::new();
        for (key, value) in [
            ("CFBundleIdentifier", "computer.nemo.dictate"),
            ("CFBundleExecutable", "nemo"),
            ("CFBundleVersion", "0.2.0"),
        ] {
            info.insert(key.into(), plist::Value::String(value.into()));
        }
        plist::Value::Dictionary(info)
            .to_file_xml(app.join("Contents/Info.plist"))
            .unwrap();
        crate::run(
            Command::new("/usr/bin/codesign")
                .args(["--force", "--sign", "-"])
                .arg(&app),
        )
        .unwrap();
        assert!(signer_matches(&app, "-").unwrap());
        assert!(!signer_matches(&app, &"0".repeat(40)).unwrap());
    }
}
