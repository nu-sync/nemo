use anyhow::{Result, ensure};
use std::{path::Path, process::Command};

/// Default common name for a local self-signed Code Signing certificate created by
/// `cargo xtask setup-signing` (no Apple Developer account required).
pub const LOCAL_SIGNING_IDENTITY_NAME: &str = "Nemo Local Signing";

pub fn available_identities() -> Result<String> {
    crate::run(Command::new("/usr/bin/security").args(["find-identity", "-v", "-p", "codesigning"]))
}

pub fn identities(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.lines().filter_map(|line| {
        let hash = line.split_whitespace().nth(1)?;
        let (_, name) = line.split_once('"')?;
        let (name, _) = name.rsplit_once('"')?;
        (hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((hash, name))
    })
}

/// True when `name` is an Apple-issued signing certificate that should request a
/// secure timestamp from Apple's TSA (`--timestamp`). Local self-signed certs use
/// `--timestamp=none` so packaging works 100% offline.
pub fn is_apple_issued_identity_name(name: &str) -> bool {
    name.starts_with("Apple Development:")
        || name.starts_with("Apple Distribution:")
        || name.starts_with("Developer ID Application:")
}

/// Determine whether a signing identity specifier (`-`, 40-hex SHA-1 fingerprint,
/// or certificate name) refers to an Apple-issued signing certificate.
pub fn is_apple_issued_identity(identity: &str) -> bool {
    if identity == "-" {
        return false;
    }
    if is_apple_issued_identity_name(identity) {
        return true;
    }
    if let Ok(list) = available_identities() {
        if identity.len() == 40 && identity.bytes().all(|b| b.is_ascii_hexdigit()) {
            return identities(&list)
                .find(|(hash, _)| hash.eq_ignore_ascii_case(identity))
                .is_some_and(|(_, name)| is_apple_issued_identity_name(name));
        }
        return identities(&list)
            .find(|(_, name)| name.contains(identity))
            .is_some_and(|(_, name)| is_apple_issued_identity_name(name));
    }
    false
}

/// Return an existing unambiguous stable signing certificate (`Apple Development:*`
/// preferred, then `local_name`) as `(sha1_fingerprint, display_name)`.
pub fn find_stable_identity(list: &str, local_name: &str) -> Result<Option<(String, String)>> {
    let mut apple = identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    if let Some((hash, name)) = apple.next() {
        ensure!(
            apple.next().is_none(),
            "Multiple Apple Development identities. Choose one with NEMO_SIGN_IDENTITY or select ad hoc signing with NEMO_SIGN_IDENTITY=-."
        );
        return Ok(Some((hash.to_owned(), name.to_owned())));
    }

    let mut local = identities(list).filter(|(_, name)| *name == local_name);
    if let Some((hash, name)) = local.next() {
        ensure!(
            local.next().is_none(),
            "Multiple {local_name:?} identities found. Choose one with NEMO_SIGN_IDENTITY or clean up duplicates in Keychain Access."
        );
        return Ok(Some((hash.to_owned(), name.to_owned())));
    }

    Ok(None)
}

/// Select an unambiguous stable signing certificate from `security find-identity` output:
/// prefers `Apple Development:*`, then `Nemo Local Signing`, else returns `Ok(None)` for
/// ad-hoc signing with an actionable `cargo xtask setup-signing` hint.
pub fn first_install_identity(list: &str) -> Result<Option<String>> {
    match find_stable_identity(list, LOCAL_SIGNING_IDENTITY_NAME)? {
        Some((hash, name)) => {
            eprintln!("Signing Nemo with {name}");
            Ok(Some(hash))
        }
        None => {
            eprintln!(
                "Using ad hoc signing. Changed builds may need new microphone and Accessibility grants.\nTip: run `cargo xtask setup-signing` once to create a local signing certificate (no Apple Developer account required)."
            );
            Ok(None)
        }
    }
}

pub fn adhoc_migration_hint(list: &str) -> String {
    let mut apple = identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    match (apple.next(), apple.next()) {
        (Some((hash, name)), None) => {
            return format!(
                "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nFound stable certificate: {name} ({hash}).\nTo avoid future permission resets, migrate once with:\n  NEMO_SIGN_IDENTITY={hash} cargo xtask upgrade --allow-permission-reset"
            );
        }
        (Some(_), Some(_)) => {
            return "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nMultiple Apple Development certificates are available; run `security find-identity -v -p codesigning` and migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset".into();
        }
        (None, _) => {}
    }

    let mut local = identities(list).filter(|(_, name)| *name == LOCAL_SIGNING_IDENTITY_NAME);
    match (local.next(), local.next()) {
        (Some((hash, name)), None) => format!(
            "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nFound local signing certificate: {name} ({hash}).\nTo avoid future permission resets, migrate once with:\n  NEMO_SIGN_IDENTITY={hash} cargo xtask upgrade --allow-permission-reset"
        ),
        (Some(_), Some(_)) => format!(
            "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nMultiple {LOCAL_SIGNING_IDENTITY_NAME:?} certificates are available; run `security find-identity -v -p codesigning` and migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset"
        ),
        (None, _) => "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again.\nTo avoid future permission resets (no Apple Developer account required), create a local signing certificate and migrate once:\n  cargo xtask setup-signing\n  cargo xtask install --allow-permission-reset".into(),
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
    fn first_install_prefers_apple_development_then_local_signing_then_adhoc() {
        let apple_hash = "1".repeat(40);
        let local_hash = "2".repeat(40);
        let dev = format!("1) {apple_hash} \"Apple Development: Local\"");
        let local = format!("2) {local_hash} \"{LOCAL_SIGNING_IDENTITY_NAME}\"");
        let distribution = format!("3) {apple_hash} \"Developer ID Application: Local\"");

        assert!(first_install_identity("").unwrap().is_none());
        assert!(first_install_identity(&distribution).unwrap().is_none());
        assert_eq!(
            first_install_identity(&format!("{dev}\n{local}\n{distribution}")).unwrap(),
            Some(apple_hash.clone())
        );
        assert_eq!(
            first_install_identity(&format!("{local}\n{distribution}")).unwrap(),
            Some(local_hash.clone())
        );
        assert!(first_install_identity(&format!("{dev}\n{dev}")).is_err());
        assert!(first_install_identity(&format!("{local}\n{local}")).is_err());

        let single_apple = adhoc_migration_hint(&dev);
        assert!(single_apple.contains(&format!("NEMO_SIGN_IDENTITY={apple_hash}")));
        assert!(single_apple.contains("Apple Development: Local"));

        let single_local = adhoc_migration_hint(&local);
        assert!(single_local.contains(&format!("NEMO_SIGN_IDENTITY={local_hash}")));
        assert!(single_local.contains(LOCAL_SIGNING_IDENTITY_NAME));

        let multi_apple = adhoc_migration_hint(&format!("{dev}\n{dev}"));
        assert!(multi_apple.contains("security find-identity"));

        let multi_local = adhoc_migration_hint(&format!("{local}\n{local}"));
        assert!(multi_local.contains("security find-identity"));

        let none_hint = adhoc_migration_hint(&distribution);
        assert!(none_hint.contains("cargo xtask setup-signing"));
    }

    #[test]
    fn apple_issued_identity_classification_distinguishes_local_self_signed() {
        assert!(is_apple_issued_identity_name(
            "Apple Development: Jane Doe (ABCDE12345)"
        ));
        assert!(is_apple_issued_identity_name(
            "Developer ID Application: Acme Corp (ABCDE12345)"
        ));
        assert!(is_apple_issued_identity_name(
            "Apple Distribution: Acme Corp (ABCDE12345)"
        ));
        assert!(!is_apple_issued_identity_name(LOCAL_SIGNING_IDENTITY_NAME));
        assert!(!is_apple_issued_identity("-"));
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
