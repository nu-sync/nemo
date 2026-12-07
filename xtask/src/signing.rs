use anyhow::{Context, Result, bail, ensure};
use nemo_build::package::{
    LOCAL_SIGNING_IDENTITY_NAME, available_identities, find_stable_identity, identities,
};
use std::{
    env, fs,
    io::Read,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const CERT_VALIDITY_DAYS: &str = "3650";

fn validate_common_name(name: &str) -> Result<&str> {
    let trimmed = name.trim();
    ensure!(
        !trimmed.is_empty(),
        "Signing certificate name cannot be empty"
    );
    ensure!(
        !trimmed
            .chars()
            .any(|c| c.is_control() || c == '\n' || c == '\r'),
        "Signing certificate name cannot contain control characters"
    );
    Ok(trimmed)
}

fn openssl_config(common_name: &str) -> String {
    format!(
        "[req]\n\
         distinguished_name = dn\n\
         x509_extensions = codesign\n\
         prompt = no\n\
         \n\
         [dn]\n\
         CN = {common_name}\n\
         \n\
         [codesign]\n\
         keyUsage = critical, digitalSignature\n\
         extendedKeyUsage = critical, codeSigning\n\
         basicConstraints = critical, CA:false\n\
         subjectKeyIdentifier = hash\n"
    )
}

fn random_hex_passphrase() -> Result<String> {
    let mut bytes = [0u8; 16];
    let mut urandom = fs::File::open("/dev/urandom").context("Open /dev/urandom")?;
    urandom
        .read_exact(&mut bytes)
        .context("Read random passphrase bytes")?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn parse_sha1_fingerprint(output: &str) -> Result<String> {
    let (_, raw) = output
        .split_once('=')
        .with_context(|| format!("Unexpected openssl fingerprint output: {output:?}"))?;
    let hex: String = raw
        .trim()
        .chars()
        .filter(|c| *c != ':')
        .map(|c| c.to_ascii_uppercase())
        .collect();
    ensure!(
        hex.len() == 40 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid SHA-1 fingerprint parsed from openssl: {hex:?}"
    );
    Ok(hex)
}

fn openssl_is_v3(openssl_bin: &Path) -> bool {
    Command::new(openssl_bin)
        .arg("version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| String::from_utf8_lossy(&o.stdout).starts_with("OpenSSL 3."))
}

struct GeneratedCert {
    _dir: tempfile::TempDir,
    cert_pem: PathBuf,
    p12_path: PathBuf,
    passphrase: String,
    sha1_fingerprint: String,
}

fn generate_self_signed_codesign_cert(
    openssl_bin: &Path,
    common_name: &str,
) -> Result<GeneratedCert> {
    let common_name = validate_common_name(common_name)?;
    let dir = tempfile::Builder::new()
        .prefix("nemo-local-signing-")
        .tempdir()
        .context("Create temporary signing directory")?;
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700))
        .context("Set 0700 permissions on temporary signing directory")?;

    let conf_path = dir.path().join("cert.cnf");
    let key_pem = dir.path().join("key.pem");
    let cert_pem = dir.path().join("cert.pem");
    let p12_path = dir.path().join("cert.p12");
    fs::write(&conf_path, openssl_config(common_name))?;

    let req = Command::new(openssl_bin)
        .args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout"])
        .arg(&key_pem)
        .arg("-out")
        .arg(&cert_pem)
        .args(["-days", CERT_VALIDITY_DAYS, "-config"])
        .arg(&conf_path)
        .arg("-sha256")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Execute {}", openssl_bin.display()))?;
    ensure!(
        req.status.success(),
        "openssl req failed: {}",
        String::from_utf8_lossy(&req.stderr).trim()
    );
    fs::set_permissions(&key_pem, fs::Permissions::from_mode(0o600))?;

    let passphrase = random_hex_passphrase()?;
    let pass_arg = format!("pass:{passphrase}");
    let run_pkcs12 = |legacy: bool| -> Result<std::process::Output> {
        let mut cmd = Command::new(openssl_bin);
        cmd.args(["pkcs12", "-export", "-out"])
            .arg(&p12_path)
            .arg("-inkey")
            .arg(&key_pem)
            .arg("-in")
            .arg(&cert_pem)
            .args(["-passout", &pass_arg]);
        if legacy {
            cmd.arg("-legacy");
        }
        cmd.stdin(Stdio::null())
            .output()
            .with_context(|| format!("Execute {} pkcs12", openssl_bin.display()))
    };

    // OpenSSL 3 defaults to AES-256-CBC PKCS#12 ciphers that macOS `security import`
    // rejects unless `-legacy` is passed; macOS LibreSSL 3.3.6 does not accept `-legacy`.
    let prefer_legacy = openssl_is_v3(openssl_bin);
    let mut p12_out = run_pkcs12(prefer_legacy)?;
    if !p12_out.status.success() && prefer_legacy {
        p12_out = run_pkcs12(false)?;
    }
    ensure!(
        p12_out.status.success(),
        "openssl pkcs12 export failed: {}",
        String::from_utf8_lossy(&p12_out.stderr).trim()
    );
    fs::set_permissions(&p12_path, fs::Permissions::from_mode(0o600))?;

    let fp = Command::new(openssl_bin)
        .args(["x509", "-in"])
        .arg(&cert_pem)
        .args(["-noout", "-fingerprint", "-sha1"])
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Execute {} x509 -fingerprint", openssl_bin.display()))?;
    ensure!(
        fp.status.success(),
        "openssl fingerprint failed: {}",
        String::from_utf8_lossy(&fp.stderr).trim()
    );
    let sha1_fingerprint = parse_sha1_fingerprint(&String::from_utf8(fp.stdout)?)?;

    Ok(GeneratedCert {
        _dir: dir,
        cert_pem,
        p12_path,
        passphrase,
        sha1_fingerprint,
    })
}

fn login_keychain_path() -> Result<PathBuf> {
    let home = env::var_os("HOME").context("HOME is not set")?;
    Ok(PathBuf::from(home).join("Library/Keychains/login.keychain-db"))
}

fn existing_identity_to_reuse(
    identities_list: &str,
    requested_name: &str,
    force: bool,
) -> Result<Option<(String, String)>> {
    if force {
        return Ok(None);
    }
    find_stable_identity(identities_list, requested_name)
}

/// Print a concise non-blocking tip during `cargo xtask setup` when no stable signing
/// certificate is present in the keychain.
pub fn print_setup_signing_tip_if_needed() {
    if env::var("NEMO_SIGN_IDENTITY")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
    {
        return;
    }
    if let Ok(list) = available_identities()
        && let Ok(None) = find_stable_identity(&list, LOCAL_SIGNING_IDENTITY_NAME)
    {
        eprintln!(
            "Tip: run `cargo xtask setup-signing` once to create a local signing certificate so future upgrades keep macOS permissions (no Apple Developer account required)."
        );
    }
}

/// Create and trust a local self-signed Code Signing certificate in the user's login
/// keychain so local Nemo builds keep macOS TCC grants across rebuilds offline.
pub fn run_setup_signing(name: &str, force: bool) -> Result<()> {
    let name = validate_common_name(name)?;
    let existing_list = available_identities().unwrap_or_default();
    if let Some((hash, existing_name)) = existing_identity_to_reuse(&existing_list, name, force)? {
        println!("Stable signing identity already available: {existing_name} ({hash})");
        println!(
            "If ~/Applications/Nemo.app was previously ad-hoc signed, migrate once with:\n  NEMO_SIGN_IDENTITY={hash} cargo xtask install --allow-permission-reset"
        );
        return Ok(());
    }

    let keychain = login_keychain_path()?;
    ensure!(
        keychain.is_file(),
        "Login keychain not found at {}",
        keychain.display()
    );

    let generated = generate_self_signed_codesign_cert(Path::new("/usr/bin/openssl"), name)?;

    let import = Command::new("/usr/bin/security")
        .arg("import")
        .arg(&generated.p12_path)
        .arg("-k")
        .arg(&keychain)
        .args([
            "-f",
            "pkcs12",
            "-P",
            &generated.passphrase,
            "-T",
            "/usr/bin/codesign",
        ])
        .stdin(Stdio::null())
        .output()
        .context("Invoke /usr/bin/security import")?;
    ensure!(
        import.status.success(),
        "Failed to import local signing certificate into {}: {}",
        keychain.display(),
        String::from_utf8_lossy(&import.stderr).trim()
    );

    eprintln!(
        "Trusting \"{name}\" for Code Signing in {} (macOS will ask for your password or Touch ID once)...",
        keychain.display()
    );
    let trust = Command::new("/usr/bin/security")
        .args([
            "add-trusted-cert",
            "-r",
            "trustRoot",
            "-p",
            "codeSign",
            "-k",
        ])
        .arg(&keychain)
        .arg(&generated.cert_pem)
        .status()
        .context("Invoke /usr/bin/security add-trusted-cert")?;
    ensure!(
        trust.success(),
        "macOS did not trust the local signing certificate ({trust}). Retry `cargo xtask setup-signing` or mark \"{name}\" as Always Trust for Code Signing in Keychain Access."
    );

    let updated_list = available_identities()?;
    let verified = identities(&updated_list).any(|(hash, cert_name)| {
        hash.eq_ignore_ascii_case(&generated.sha1_fingerprint) && cert_name == name
    });
    if !verified {
        bail!(
            "Certificate \"{name}\" ({}) was imported but did not appear as valid in `security find-identity -v -p codesigning`.",
            generated.sha1_fingerprint
        );
    }

    println!(
        "Created and trusted local signing certificate: {name} ({})",
        generated.sha1_fingerprint
    );
    println!(
        "Migrate an existing ad-hoc Nemo.app once (future upgrades will keep Accessibility & Microphone grants automatically):\n  NEMO_SIGN_IDENTITY={} cargo xtask install --allow-permission-reset",
        generated.sha1_fingerprint
    );
    println!(
        "Note: Nemo's designated requirement pins this certificate's leaf SHA-1 fingerprint for macOS TCC. If root services ever require Admin trust on your Mac, open Keychain Access and set System/Admin Code Signing trust for \"{name}\"."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_common_name_and_builds_codesign_openssl_config() {
        assert!(validate_common_name("").is_err());
        assert!(validate_common_name("   ").is_err());
        assert!(validate_common_name("Bad\nName").is_err());
        assert_eq!(
            validate_common_name(LOCAL_SIGNING_IDENTITY_NAME).unwrap(),
            "Nemo Local Signing"
        );
        let cfg = openssl_config(LOCAL_SIGNING_IDENTITY_NAME);
        assert!(cfg.contains("CN = Nemo Local Signing"));
        assert!(cfg.contains("extendedKeyUsage = critical, codeSigning"));
        assert!(cfg.contains("basicConstraints = critical, CA:false"));
    }

    #[test]
    fn existing_identity_check_is_idempotent_unless_forced() {
        let apple_hash = "A".repeat(40);
        let local_hash = "B".repeat(40);
        let list = format!(
            "  1) {apple_hash} \"Apple Development: Test\"\n  2) {local_hash} \"Nemo Local Signing\"\n"
        );
        assert_eq!(
            existing_identity_to_reuse(&list, LOCAL_SIGNING_IDENTITY_NAME, false).unwrap(),
            Some((apple_hash, "Apple Development: Test".into()))
        );
        assert_eq!(
            existing_identity_to_reuse(&list, LOCAL_SIGNING_IDENTITY_NAME, true).unwrap(),
            None
        );

        let local_only = format!("  1) {local_hash} \"Nemo Local Signing\"\n");
        assert_eq!(
            existing_identity_to_reuse(&local_only, LOCAL_SIGNING_IDENTITY_NAME, false).unwrap(),
            Some((local_hash, LOCAL_SIGNING_IDENTITY_NAME.into()))
        );
        assert_eq!(
            existing_identity_to_reuse("", LOCAL_SIGNING_IDENTITY_NAME, false).unwrap(),
            None
        );
    }

    #[test]
    fn generates_self_signed_codesign_cert_and_pkcs12_in_isolated_tempdir() {
        let cert = generate_self_signed_codesign_cert(
            Path::new("/usr/bin/openssl"),
            "Nemo Local Signing Unit Test",
        )
        .unwrap();
        assert!(cert.cert_pem.is_file());
        assert!(cert.p12_path.is_file());
        assert_eq!(cert.sha1_fingerprint.len(), 40);
        assert!(cert.sha1_fingerprint.bytes().all(|b| b.is_ascii_hexdigit()));
        let dir_mode = fs::metadata(cert._dir.path()).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let p12_mode = fs::metadata(&cert.p12_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(p12_mode, 0o600);
    }
}
