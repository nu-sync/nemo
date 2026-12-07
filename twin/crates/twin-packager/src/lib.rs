//! Self-contained macOS `.app` bundle packager for Nemo Twin (`NemoTwin.app`)
//! and Official Nemo (`Nemo.app`).

use anyhow::{Context, Result, bail, ensure};
use plist::{Dictionary, Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::Read,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Python engine launcher, scripts, and lockfile bundled into `Contents/Resources/twin-engine/`.
pub const ENGINE_FILES: &[&str] = &[
    "run-engine.sh",
    "twin-engine.py",
    "twin-engine.py.lock",
    "twin_engine/__init__.py",
    "twin_engine/cohere_decoder.py",
    "twin_engine/cohere_kernels.py",
    "twin_engine/cohere_scheduler.py",
    "twin_engine/cohere_v2.py",
    "twin_engine/protocol.py",
    "twin_engine/server.py",
];

const MICROPHONE_USAGE_DESCRIPTION: &str =
    "Nemo records your voice when you toggle dictation. Audio stays on this Mac.";
const MINIMUM_SYSTEM_VERSION: &str = "26.0";
const SANDBOX_PROFILES: &[&str] = &["local-only.sb", "engine-local-only.sb"];

/// Target macOS bundle identity and naming mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum BundleMode {
    Twin,
    Official,
}

impl BundleMode {
    /// `.app` directory name for this mode.
    pub const fn bundle_name(self) -> &'static str {
        match self {
            Self::Twin => "NemoTwin.app",
            Self::Official => "Nemo.app",
        }
    }

    /// Human-visible `CFBundleName` and `CFBundleDisplayName`.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Twin => "Nemo Twin",
            Self::Official => "Nemo",
        }
    }

    /// Executable filename placed under `Contents/MacOS/`.
    pub const fn executable_name(self) -> &'static str {
        match self {
            Self::Twin => "nemo-twin-daemon",
            Self::Official => "nemo",
        }
    }

    /// macOS `CFBundleIdentifier`.
    pub const fn bundle_id(self) -> &'static str {
        match self {
            Self::Twin => "com.nemo.twin",
            Self::Official => "computer.nemo.dictate",
        }
    }

    /// Canonical lowercase mode identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Twin => "twin",
            Self::Official => "official",
        }
    }
}

impl fmt::Display for BundleMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Inputs for building a signed, verified `.app` bundle.
#[derive(Debug, Clone)]
pub struct PackageOptions {
    pub repo_root: PathBuf,
    pub twin_root: PathBuf,
    pub binary: PathBuf,
    pub output: PathBuf,
    pub version: String,
    pub mode: BundleMode,
    pub sign_identity: Option<String>,
}

/// Integrity metadata written to `Contents/Resources/install-receipt.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReceipt {
    pub source_sha256: String,
    pub engine_sha256: String,
    pub bundle_inputs: String,
    pub version: String,
    pub mode: BundleMode,
    pub bundle_id: String,
}

fn run(command: &mut Command) -> Result<String> {
    let result = command
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Cannot execute {command:?}"))?;
    ensure!(
        result.status.success(),
        "Command failed ({:?}): {}{}",
        command,
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    Ok(String::from_utf8(result.stdout)?)
}

/// Compute the lowercase hex SHA-256 digest of a file.
pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut bytes = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut bytes)?;
        if count == 0 {
            return Ok(format!("{:x}", digest.finalize()));
        }
        digest.update(&bytes[..count]);
    }
}

/// Compute a deterministic SHA-256 hash covering all `ENGINE_FILES` and Seatbelt profiles.
pub fn engine_sha256(twin_root: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    for &name in ENGINE_FILES {
        let path = twin_root.join("engine").join(name);
        let bytes = fs::read(&path)
            .with_context(|| format!("Cannot read engine file {}", path.display()))?;
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(&bytes);
    }
    for &profile in SANDBOX_PROFILES {
        let sandbox_path = twin_root.join(profile);
        let sandbox_bytes = fs::read(&sandbox_path)
            .with_context(|| format!("Cannot read sandbox profile {}", sandbox_path.display()))?;
        digest.update(profile.as_bytes());
        digest.update([0]);
        digest.update((sandbox_bytes.len() as u64).to_le_bytes());
        digest.update(&sandbox_bytes);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// Compute a deterministic SHA-256 hash covering bundled licenses, manifest, and entitlements.
pub fn bundle_inputs(repo_root: &Path) -> Result<String> {
    let mut files = BTreeMap::new();
    for name in [
        "LICENSE",
        "assets/sounds/Handy-MIT.txt",
        "models/Cohere-Transcribe-2-Apache-2.0.txt",
        "models/manifest.json",
        "scripts/entitlements.plist",
    ] {
        files.insert(name, repo_root.join(name));
    }
    let mut digest = Sha256::new();
    for (name, path) in files {
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update(sha256(&path)?);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn available_identities() -> Result<String> {
    run(Command::new("/usr/bin/security").args(["find-identity", "-v", "-p", "codesigning"]))
}

fn identities(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.lines().filter_map(|line| {
        let hash = line.split_whitespace().nth(1)?;
        let (_, name) = line.split_once('"')?;
        let (name, _) = name.rsplit_once('"')?;
        (hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((hash, name))
    })
}

/// Select an unambiguous `Apple Development:` code signing identity from
/// `security find-identity -v -p codesigning` output, or `Ok(None)` for ad-hoc signing.
pub fn first_install_identity(list: &str) -> Result<Option<String>> {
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
    eprintln!("Signing bundle with {name}");
    Ok(Some(hash.to_owned()))
}

fn adhoc_migration_hint(list: &str) -> String {
    let mut candidates =
        identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    match (candidates.next(), candidates.next()) {
        (Some((hash, name)), None) => format!(
            "Installed app uses ad hoc signing. Changed builds may need permission approval again.\nFound stable certificate: {name} ({hash}).\nTo avoid future permission resets, migrate once with:\n  NEMO_SIGN_IDENTITY={hash} cargo xtask upgrade --allow-permission-reset"
        ),
        (Some(_), Some(_)) => "Installed app uses ad hoc signing. Changed builds may need permission approval again.\nMultiple Apple Development certificates are available; run `security find-identity -v -p codesigning` and migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset".into(),
        (None, _) => "Installed app uses ad hoc signing. Changed builds may need permission approval again.\nTo avoid future permission resets, create a free Apple Development signing certificate in Xcode, then migrate once with:\n  NEMO_SIGN_IDENTITY=<fingerprint> cargo xtask upgrade --allow-permission-reset".into(),
    }
}

/// Detect the code signing identity that matches an existing installed app bundle,
/// or fall back to [`first_install_identity`] when no installed app exists yet.
pub fn signing_identity(existing_app: &Path) -> Result<Option<String>> {
    if !existing_app.try_exists()? {
        return first_install_identity(&available_identities()?);
    }
    let details = Command::new("/usr/bin/codesign")
        .args(["-dv", "--verbose=4"])
        .arg(existing_app)
        .output()
        .context("Cannot execute /usr/bin/codesign")?;
    ensure!(
        details.status.success(),
        "Cannot inspect installed signing identity for {}",
        existing_app.display()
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
        if name == authority && signer_matches(existing_app, hash)? {
            return Ok(Some(hash.to_owned()));
        }
    }
    bail!(
        "The installed app's signing certificate is unavailable. Set NEMO_SIGN_IDENTITY to a usable identity"
    )
}

/// Check whether `app` is signed with the requested identity (`"-"`, 40-hex leaf fingerprint,
/// or unambiguous display name substring).
pub fn signer_matches(app: &Path, requested: &str) -> Result<bool> {
    if requested == "-" {
        let result = Command::new("/usr/bin/codesign")
            .args(["-dv", "--verbose=4"])
            .arg(app)
            .output()
            .context("Cannot execute /usr/bin/codesign")?;
        return Ok(result.status.success()
            && String::from_utf8_lossy(&result.stderr)
                .lines()
                .any(|line| line == "Signature=adhoc"));
    }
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
        .output()
        .context("Cannot execute /usr/bin/codesign")?
        .status
        .success())
}

fn sign(path: &Path, identity: &str, entitlements: Option<&Path>) -> Result<()> {
    let mut command = Command::new("/usr/bin/codesign");
    command.args(["--force", "--sign", identity]);
    if identity != "-" {
        command.args(["--timestamp", "--options", "runtime"]);
    }
    if let Some(entitlements) = entitlements {
        command.arg("--entitlements").arg(entitlements);
    }
    run(command.arg(path))?;
    Ok(())
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canonical) = path.canonicalize() {
        return canonical;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
        && let Ok(parent_canonical) = parent.canonicalize()
    {
        return parent_canonical.join(name);
    }
    path.to_path_buf()
}

fn check_not_live_install_with_home(output: &Path, home: &Path) -> Result<()> {
    let output_canon = canonicalize_best_effort(output);
    for live_rel in ["Applications/Nemo.app", "Applications/NemoTwin.app"] {
        let installed = home.join(live_rel);
        let installed_canon = canonicalize_best_effort(&installed);
        ensure!(
            output != installed && output_canon != installed_canon,
            "Packaging cannot overwrite the live installed app ({}). Stage to a separate output path and use the installer",
            installed.display()
        );
    }
    Ok(())
}

fn resolve_sign_identity(options: &PackageOptions) -> Result<String> {
    if let Some(explicit) = options
        .sign_identity
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(explicit.to_owned());
    }
    if let Ok(env_id) = std::env::var("NEMO_SIGN_IDENTITY") {
        let trimmed = env_id.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let detected = if let Some(home) = std::env::var_os("HOME") {
        let installed = PathBuf::from(home)
            .join("Applications")
            .join(options.mode.bundle_name());
        signing_identity(&installed)?
    } else {
        first_install_identity(&available_identities()?)?
    };
    Ok(detected.unwrap_or_else(|| "-".into()))
}

/// Build, sign, verify, and atomically publish a self-contained macOS `.app` bundle.
pub fn build_bundle(options: &PackageOptions) -> Result<PathBuf> {
    let output = std::path::absolute(&options.output)?;
    ensure!(
        output
            .extension()
            .is_some_and(|extension| extension == "app"),
        "Output must end in .app: {}",
        output.display()
    );
    ensure!(
        !output.is_symlink(),
        "Package output cannot be a symlink: {}",
        output.display()
    );
    if let Some(home) = std::env::var_os("HOME") {
        check_not_live_install_with_home(&output, Path::new(&home))?;
    }
    ensure!(
        options.binary.is_file(),
        "Source binary is missing or not a file: {}",
        options.binary.display()
    );

    let identity = resolve_sign_identity(options)?;
    let parent = output.parent().context("Output has no parent directory")?;
    fs::create_dir_all(parent)?;

    let workspace = tempfile::Builder::new()
        .prefix(".nemo-twin-package-")
        .tempdir_in(parent)?;
    let staged_name = output
        .file_name()
        .unwrap_or_else(|| options.mode.bundle_name().as_ref());
    let app = workspace.path().join(staged_name);
    let contents = app.join("Contents");
    let macos_dir = contents.join("MacOS");
    let resources_dir = contents.join("Resources");
    let engine_dir = resources_dir.join("twin-engine");
    let licenses_dir = resources_dir.join("licenses");

    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&engine_dir)?;
    fs::create_dir_all(&licenses_dir)?;

    // 1. Copy main daemon executable (chmod 0755).
    let binary_dest = macos_dir.join(options.mode.executable_name());
    fs::copy(&options.binary, &binary_dest).with_context(|| {
        format!(
            "Cannot copy binary {} to {}",
            options.binary.display(),
            binary_dest.display()
        )
    })?;
    fs::set_permissions(&binary_dest, fs::Permissions::from_mode(0o755))?;
    let source_sha256 = sha256(&binary_dest)?;

    // 2. Copy twin-engine files and Seatbelt sandbox profile.
    for &name in ENGINE_FILES {
        let source = options.twin_root.join("engine").join(name);
        let destination = engine_dir.join(name);
        if let Some(dest_parent) = destination.parent() {
            fs::create_dir_all(dest_parent)?;
        }
        fs::copy(&source, &destination)
            .with_context(|| format!("Cannot bundle engine file {}", source.display()))?;
        if name.ends_with(".sh") {
            fs::set_permissions(&destination, fs::Permissions::from_mode(0o755))?;
        }
    }
    for &profile in SANDBOX_PROFILES {
        let sandbox_source = options.twin_root.join(profile);
        fs::copy(&sandbox_source, engine_dir.join(profile)).with_context(|| {
            format!("Cannot bundle sandbox profile {}", sandbox_source.display())
        })?;
    }
    let engine_hash = engine_sha256(&options.twin_root)?;

    // 3. Copy bundled licenses and model manifest.
    for (source_rel, dest_name) in [
        ("LICENSE", "Nemo-MIT.txt"),
        ("assets/sounds/Handy-MIT.txt", "Handy-MIT.txt"),
        (
            "models/Cohere-Transcribe-2-Apache-2.0.txt",
            "Cohere-Transcribe-2-Apache-2.0.txt",
        ),
    ] {
        let source = options.repo_root.join(source_rel);
        fs::copy(&source, licenses_dir.join(dest_name))
            .with_context(|| format!("Cannot bundle license {}", source.display()))?;
    }
    let manifest_source = options.repo_root.join("models/manifest.json");
    fs::copy(&manifest_source, resources_dir.join("model-manifest.json"))
        .with_context(|| format!("Cannot bundle model manifest {}", manifest_source.display()))?;

    let inputs_hash = bundle_inputs(&options.repo_root)?;

    // 4. Write Contents/Info.plist.
    let mut info = Dictionary::new();
    for (key, value) in [
        ("CFBundleExecutable", options.mode.executable_name()),
        ("CFBundleIdentifier", options.mode.bundle_id()),
        ("CFBundleName", options.mode.display_name()),
        ("CFBundleDisplayName", options.mode.display_name()),
        ("CFBundlePackageType", "APPL"),
        ("CFBundleShortVersionString", options.version.as_str()),
        ("CFBundleVersion", options.version.as_str()),
        ("LSMinimumSystemVersion", MINIMUM_SYSTEM_VERSION),
        ("NSMicrophoneUsageDescription", MICROPHONE_USAGE_DESCRIPTION),
    ] {
        info.insert(key.into(), Value::String(value.into()));
    }
    info.insert("LSUIElement".into(), Value::Boolean(true));
    info.insert("NSHighResolutionCapable".into(), Value::Boolean(true));
    Value::Dictionary(info)
        .to_file_xml(contents.join("Info.plist"))
        .context("Cannot write Contents/Info.plist")?;

    // 5. Write Contents/Resources/install-receipt.json.
    let receipt = InstallReceipt {
        source_sha256,
        engine_sha256: engine_hash,
        bundle_inputs: inputs_hash,
        version: options.version.clone(),
        mode: options.mode,
        bundle_id: options.mode.bundle_id().to_owned(),
    };
    fs::write(
        resources_dir.join("install-receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )
    .context("Cannot write Contents/Resources/install-receipt.json")?;

    // 6. Code sign with entitlements and verify strictly before publishing.
    let entitlements = options.repo_root.join("scripts/entitlements.plist");
    sign(&app, &identity, Some(&entitlements))?;
    verify_bundle(&app, options.mode)?;

    // 7. Atomically swap staged bundle into output (preserving previous on failure).
    let previous = workspace.path().join("previous.app");
    if output.exists() {
        fs::rename(&output, &previous)?;
    }
    if let Err(error) = fs::rename(&app, &output) {
        if previous.exists() {
            fs::rename(&previous, &output)
                .context("Cannot restore previous package after packaging failure")?;
        }
        return Err(error.into());
    }

    Ok(output)
}

/// Verify a packaged `.app` bundle's `Info.plist`, executable, engine launcher permissions,
/// and macOS code signature (`codesign --verify --deep --strict`).
pub fn verify_bundle(app: &Path, mode: BundleMode) -> Result<()> {
    let info = Value::from_file(app.join("Contents/Info.plist"))
        .with_context(|| format!("Cannot read Info.plist in {}", app.display()))?;
    let dict = info
        .as_dictionary()
        .with_context(|| format!("Info.plist is not a dictionary in {}", app.display()))?;

    let actual_id = dict.get("CFBundleIdentifier").and_then(Value::as_string);
    ensure!(
        actual_id == Some(mode.bundle_id()),
        "Unexpected CFBundleIdentifier {:?} (expected {:?}) in {}",
        actual_id,
        mode.bundle_id(),
        app.display()
    );

    let actual_exec = dict.get("CFBundleExecutable").and_then(Value::as_string);
    ensure!(
        actual_exec == Some(mode.executable_name()),
        "Unexpected CFBundleExecutable {:?} (expected {:?}) in {}",
        actual_exec,
        mode.executable_name(),
        app.display()
    );

    let executable = app.join("Contents/MacOS").join(mode.executable_name());
    ensure!(
        executable.is_file(),
        "Application executable is missing: {}",
        executable.display()
    );
    ensure!(
        fs::metadata(&executable)?.permissions().mode() & 0o111 != 0,
        "Application executable is not executable: {}",
        executable.display()
    );

    let runner = app.join("Contents/Resources/twin-engine/run-engine.sh");
    ensure!(
        runner.is_file(),
        "Bundled engine launcher is missing: {}",
        runner.display()
    );
    ensure!(
        fs::metadata(&runner)?.permissions().mode() & 0o111 != 0,
        "Bundled engine launcher is not executable: {}",
        runner.display()
    );

    run(Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(app))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    const TEST_ENTITLEMENTS: &[u8] = br#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>com.apple.security.device.audio-input</key><true/></dict></plist>"#;

    struct Fixture {
        _tmp: tempfile::TempDir,
        repo_root: PathBuf,
        twin_root: PathBuf,
        binary: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let repo_root = tmp.path().join("repo");
            let twin_root = repo_root.join("twin");

            for (rel, bytes) in [
                ("LICENSE", &b"MIT License\n"[..]),
                ("assets/sounds/Handy-MIT.txt", b"Handy MIT License\n"),
                (
                    "models/Cohere-Transcribe-2-Apache-2.0.txt",
                    b"Apache License 2.0\n",
                ),
                (
                    "models/manifest.json",
                    b"{\"model\":\"cohere-transcribe-2\"}\n",
                ),
                ("scripts/entitlements.plist", TEST_ENTITLEMENTS),
            ] {
                let path = repo_root.join(rel);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, bytes).unwrap();
            }

            fs::create_dir_all(&twin_root).unwrap();
            fs::write(
                twin_root.join("local-only.sb"),
                b"(version 1)\n(allow default)\n(deny network*)\n",
            )
            .unwrap();
            fs::write(
                twin_root.join("engine-local-only.sb"),
                b"(version 1)\n(allow default)\n(deny network*)\n(deny device-microphone)\n",
            )
            .unwrap();
            for &name in ENGINE_FILES {
                let path = twin_root.join("engine").join(name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                let content = if name == "run-engine.sh" {
                    "#!/usr/bin/env bash\nexit 0\n".to_owned()
                } else {
                    format!("# fixture: {name}\n")
                };
                fs::write(&path, content).unwrap();
            }

            let binary = tmp.path().join("test-daemon-bin");
            fs::copy("/usr/bin/true", &binary).unwrap();

            Self {
                _tmp: tmp,
                repo_root,
                twin_root,
                binary,
            }
        }

        fn out(&self, name: &str) -> PathBuf {
            self._tmp.path().join("out").join(name)
        }
    }

    fn read_info_plist(app: &Path) -> Dictionary {
        Value::from_file(app.join("Contents/Info.plist"))
            .unwrap()
            .into_dictionary()
            .unwrap()
    }

    #[test]
    fn packages_twin_bundle_checks_receipt_and_rejects_tampering() {
        let fx = Fixture::new();
        let expected_bin_sha = sha256(&fx.binary).unwrap();
        let expected_engine_sha = engine_sha256(&fx.twin_root).unwrap();
        let expected_inputs_sha = bundle_inputs(&fx.repo_root).unwrap();

        let output = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: fx.out("NemoTwin.app"),
            version: "0.9.1".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap();

        // Info.plist metadata
        let info = read_info_plist(&output);
        assert_eq!(
            info.get("CFBundleIdentifier").and_then(Value::as_string),
            Some("com.nemo.twin")
        );
        assert_eq!(
            info.get("CFBundleExecutable").and_then(Value::as_string),
            Some("nemo-twin-daemon")
        );
        assert_eq!(
            info.get("CFBundleName").and_then(Value::as_string),
            Some("Nemo Twin")
        );
        assert_eq!(
            info.get("CFBundleDisplayName").and_then(Value::as_string),
            Some("Nemo Twin")
        );
        assert_eq!(
            info.get("CFBundlePackageType").and_then(Value::as_string),
            Some("APPL")
        );
        assert_eq!(
            info.get("CFBundleShortVersionString")
                .and_then(Value::as_string),
            Some("0.9.1")
        );
        assert_eq!(
            info.get("CFBundleVersion").and_then(Value::as_string),
            Some("0.9.1")
        );
        assert_eq!(
            info.get("LSMinimumSystemVersion")
                .and_then(Value::as_string),
            Some("26.0")
        );
        assert_eq!(
            info.get("LSUIElement").and_then(Value::as_boolean),
            Some(true)
        );
        assert_eq!(
            info.get("NSHighResolutionCapable")
                .and_then(Value::as_boolean),
            Some(true)
        );

        // Main executable permissions (note: codesign embeds signature into the bundled Mach-O,
        // while install-receipt.json records the pre-signing source binary SHA-256).
        let bundled_exe = output.join("Contents/MacOS/nemo-twin-daemon");
        assert!(bundled_exe.is_file());
        assert_eq!(
            fs::metadata(&bundled_exe).unwrap().permissions().mode() & 0o777,
            0o755
        );

        // Bundled twin-engine files & execute bit on run-engine.sh
        let engine_dir = output.join("Contents/Resources/twin-engine");
        for &name in ENGINE_FILES {
            assert!(
                engine_dir.join(name).is_file(),
                "missing bundled twin-engine/{name}"
            );
        }
        assert!(engine_dir.join("local-only.sb").is_file());
        assert!(engine_dir.join("engine-local-only.sb").is_file());
        let runner_mode = fs::metadata(engine_dir.join("run-engine.sh"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(runner_mode & 0o111, 0);
        assert_eq!(runner_mode & 0o777, 0o755);

        // Licenses & manifest
        let licenses_dir = output.join("Contents/Resources/licenses");
        assert!(licenses_dir.join("Nemo-MIT.txt").is_file());
        assert!(licenses_dir.join("Handy-MIT.txt").is_file());
        assert!(
            licenses_dir
                .join("Cohere-Transcribe-2-Apache-2.0.txt")
                .is_file()
        );
        assert!(!licenses_dir.join("Model-OpenMDW-1.1.txt").exists());
        assert!(
            output
                .join("Contents/Resources/model-manifest.json")
                .is_file()
        );

        // Receipt hashes match and detect edits
        let receipt: InstallReceipt = serde_json::from_slice(
            &fs::read(output.join("Contents/Resources/install-receipt.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt.source_sha256, expected_bin_sha);
        assert_eq!(receipt.engine_sha256, expected_engine_sha);
        assert_eq!(receipt.bundle_inputs, expected_inputs_sha);
        assert_eq!(receipt.version, "0.9.1");
        assert_eq!(receipt.mode, BundleMode::Twin);
        assert_eq!(receipt.bundle_id, "com.nemo.twin");

        // Editing an engine file changes engine_sha256
        let scheduler = fx.twin_root.join("engine/twin_engine/cohere_scheduler.py");
        let original_scheduler = fs::read(&scheduler).unwrap();
        fs::write(&scheduler, b"# edited cohere scheduler\n").unwrap();
        assert_ne!(receipt.engine_sha256, engine_sha256(&fx.twin_root).unwrap());
        fs::write(&scheduler, original_scheduler).unwrap();

        // Editing local-only.sb or engine-local-only.sb changes engine_sha256
        for profile in SANDBOX_PROFILES {
            let sb = fx.twin_root.join(profile);
            let original_sb = fs::read(&sb).unwrap();
            fs::write(&sb, b"(version 1)\n(deny default)\n").unwrap();
            assert_ne!(receipt.engine_sha256, engine_sha256(&fx.twin_root).unwrap());
            fs::write(&sb, original_sb).unwrap();
        }

        // Editing manifest.json changes bundle_inputs
        let manifest = fx.repo_root.join("models/manifest.json");
        let original_manifest = fs::read(&manifest).unwrap();
        fs::write(&manifest, b"{\"model\":\"edited\"}\n").unwrap();
        assert_ne!(receipt.bundle_inputs, bundle_inputs(&fx.repo_root).unwrap());
        fs::write(&manifest, original_manifest).unwrap();

        // Verification passes for Twin mode, fails for wrong mode, fails on tamper
        assert!(signer_matches(&output, "-").unwrap());
        verify_bundle(&output, BundleMode::Twin).unwrap();
        assert!(verify_bundle(&output, BundleMode::Official).is_err());

        fs::write(
            output.join("Contents/Resources/model-manifest.json"),
            b"tampered",
        )
        .unwrap();
        assert!(verify_bundle(&output, BundleMode::Twin).is_err());
    }

    #[test]
    fn packages_official_bundle_checks_receipt_and_rejects_tampering() {
        let fx = Fixture::new();
        let expected_bin_sha = sha256(&fx.binary).unwrap();
        let expected_engine_sha = engine_sha256(&fx.twin_root).unwrap();
        let expected_inputs_sha = bundle_inputs(&fx.repo_root).unwrap();

        let output = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: fx.out("Nemo.app"),
            version: "2.0.0".into(),
            mode: BundleMode::Official,
            sign_identity: Some("-".into()),
        })
        .unwrap();

        let info = read_info_plist(&output);
        assert_eq!(
            info.get("CFBundleIdentifier").and_then(Value::as_string),
            Some("computer.nemo.dictate")
        );
        assert_eq!(
            info.get("CFBundleExecutable").and_then(Value::as_string),
            Some("nemo")
        );
        assert_eq!(
            info.get("CFBundleName").and_then(Value::as_string),
            Some("Nemo")
        );
        assert_eq!(
            info.get("CFBundleDisplayName").and_then(Value::as_string),
            Some("Nemo")
        );

        let bundled_exe = output.join("Contents/MacOS/nemo");
        assert!(bundled_exe.is_file());
        assert_eq!(
            fs::metadata(&bundled_exe).unwrap().permissions().mode() & 0o777,
            0o755
        );

        let engine_dir = output.join("Contents/Resources/twin-engine");
        for &name in ENGINE_FILES {
            assert!(
                engine_dir.join(name).is_file(),
                "missing bundled twin-engine/{name}"
            );
        }
        assert!(engine_dir.join("local-only.sb").is_file());
        assert!(engine_dir.join("engine-local-only.sb").is_file());
        assert_ne!(
            fs::metadata(engine_dir.join("run-engine.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );

        // Bundled licenses include Apache-2.0 for Cohere Transcribe 2 and omit legacy OpenMDW
        assert!(
            output
                .join("Contents/Resources/licenses/Cohere-Transcribe-2-Apache-2.0.txt")
                .is_file()
        );
        assert!(
            !output
                .join("Contents/Resources/licenses/Model-OpenMDW-1.1.txt")
                .exists()
        );

        let receipt: InstallReceipt = serde_json::from_slice(
            &fs::read(output.join("Contents/Resources/install-receipt.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt.source_sha256, expected_bin_sha);
        assert_eq!(receipt.engine_sha256, expected_engine_sha);
        assert_eq!(receipt.bundle_inputs, expected_inputs_sha);
        assert_eq!(receipt.version, "2.0.0");
        assert_eq!(receipt.mode, BundleMode::Official);
        assert_eq!(receipt.bundle_id, "computer.nemo.dictate");

        verify_bundle(&output, BundleMode::Official).unwrap();
        assert!(verify_bundle(&output, BundleMode::Twin).is_err());

        fs::write(
            output.join("Contents/Resources/model-manifest.json"),
            b"tampered",
        )
        .unwrap();
        assert!(verify_bundle(&output, BundleMode::Official).is_err());
    }

    #[test]
    fn first_install_selects_only_an_unambiguous_development_identity() {
        let hash = "1".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let distribution = format!("2) {hash} \"Developer ID Application: Local\"");

        assert!(first_install_identity("").unwrap().is_none());
        assert!(first_install_identity(&distribution).unwrap().is_none());
        assert_eq!(
            first_install_identity(&format!("{dev}\n{distribution}")).unwrap(),
            Some(hash)
        );
        assert!(first_install_identity(&format!("{dev}\n{dev}")).is_err());
    }

    #[test]
    fn safety_checks_reject_invalid_extension_symlinks_and_live_apps() {
        let fx = Fixture::new();

        // Non-.app output rejected
        let err = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: fx.out("NemoTwin"),
            version: "0.1.0".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap_err();
        assert!(err.to_string().contains(".app"));

        // Symlink output rejected
        let out_dir = fx._tmp.path().join("sym");
        fs::create_dir_all(&out_dir).unwrap();
        let target = out_dir.join("real.app");
        fs::create_dir_all(&target).unwrap();
        let link = out_dir.join("NemoTwin.app");
        symlink(&target, &link).unwrap();
        let err = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: link,
            version: "0.1.0".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap_err();
        assert!(err.to_string().contains("symlink"));

        // Live ~/Applications/Nemo.app and ~/Applications/NemoTwin.app rejected
        let fake_home = fx._tmp.path().join("home");
        fs::create_dir_all(fake_home.join("Applications")).unwrap();
        assert!(
            check_not_live_install_with_home(&fake_home.join("Applications/Nemo.app"), &fake_home)
                .is_err()
        );
        assert!(
            check_not_live_install_with_home(
                &fake_home.join("Applications/NemoTwin.app"),
                &fake_home
            )
            .is_err()
        );
        assert!(
            check_not_live_install_with_home(
                &fake_home.join("Applications/../Applications/NemoTwin.app"),
                &fake_home
            )
            .is_err()
        );
        check_not_live_install_with_home(&fake_home.join("Staging/NemoTwin.app"), &fake_home)
            .unwrap();
    }

    #[test]
    fn repackaging_replaces_existing_staged_bundle_cleanly() {
        let fx = Fixture::new();
        let dest = fx.out("NemoTwin.app");

        build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: dest.clone(),
            version: "0.1.0".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap();

        let second = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: dest.clone(),
            version: "0.2.0".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap();

        verify_bundle(&second, BundleMode::Twin).unwrap();
        let info = read_info_plist(&second);
        assert_eq!(
            info.get("CFBundleVersion").and_then(Value::as_string),
            Some("0.2.0")
        );
    }

    #[test]
    fn verify_bundle_fails_when_engine_runner_loses_execute_bit() {
        let fx = Fixture::new();
        let output = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            twin_root: fx.twin_root.clone(),
            binary: fx.binary.clone(),
            output: fx.out("NemoTwin.app"),
            version: "0.1.0".into(),
            mode: BundleMode::Twin,
            sign_identity: Some("-".into()),
        })
        .unwrap();

        let runner = output.join("Contents/Resources/twin-engine/run-engine.sh");
        fs::set_permissions(&runner, fs::Permissions::from_mode(0o644)).unwrap();
        let err = verify_bundle(&output, BundleMode::Twin).unwrap_err();
        assert!(err.to_string().contains("not executable"));
    }

    #[test]
    fn engine_files_list_matches_repository_twin_engine_directory() {
        let twin_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let repo_root = twin_root.join("..");
        if twin_root.join("engine").is_dir() {
            for &profile in SANDBOX_PROFILES {
                assert!(
                    twin_root.join(profile).is_file(),
                    "missing {}",
                    twin_root.join(profile).display()
                );
            }
            assert!(
                repo_root
                    .join("models/Cohere-Transcribe-2-Apache-2.0.txt")
                    .is_file(),
                "missing bundled Apache-2.0 license for Cohere Transcribe 2"
            );
            for &name in ENGINE_FILES {
                let path = twin_root.join("engine").join(name);
                assert!(path.is_file(), "missing {}", path.display());
            }
        }
    }

    #[test]
    fn adhoc_migration_hint_suggests_detected_development_certificate() {
        let hash = "a".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let single = adhoc_migration_hint(&dev);
        assert!(single.contains(&format!("NEMO_SIGN_IDENTITY={hash}")));
        assert!(single.contains("Apple Development: Local"));

        let multi = adhoc_migration_hint(&format!("{dev}\n{dev}"));
        assert!(multi.contains("security find-identity"));

        let none = adhoc_migration_hint("");
        assert!(none.contains("NEMO_SIGN_IDENTITY=<fingerprint>"));
    }
}
