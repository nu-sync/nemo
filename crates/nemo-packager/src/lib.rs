//! Self-contained macOS `.app` bundle packager for Nemo (`Nemo.app`).

use anyhow::{Context, Result, ensure};
pub use nemo_build::package::{
    LOCAL_SIGNING_IDENTITY_NAME, adhoc_migration_hint, available_identities,
    first_install_identity, is_apple_issued_identity, is_apple_issued_identity_name,
    signer_matches, signing_identity,
};
use plist::{Dictionary, Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub const BUNDLE_NAME: &str = "Nemo.app";
pub const DISPLAY_NAME: &str = "Nemo";
pub const EXECUTABLE_NAME: &str = "nemo";
pub const METAL_ENGINE_NAME: &str = "nemo-metal-engine";
pub const BUNDLE_ID: &str = "computer.nemo.dictate";

/// Python engine launcher, scripts, and lockfile bundled into `Contents/Resources/engine/`.
pub const ENGINE_FILES: &[&str] = &[
    "run-engine.sh",
    "nemo-engine.py",
    "nemo-engine.py.lock",
    "nemo_engine/__init__.py",
    "nemo_engine/cohere_decoder.py",
    "nemo_engine/cohere_kernels.py",
    "nemo_engine/cohere_scheduler.py",
    "nemo_engine/cohere_v2.py",
    "nemo_engine/protocol.py",
    "nemo_engine/room.py",
    "nemo_engine/server.py",
    "nemo_engine/vocabulary.py",
];

const MICROPHONE_USAGE_DESCRIPTION: &str =
    "Nemo records your voice when you toggle dictation. Audio stays on this Mac.";
/// The locked MLX wheels carry a `macosx_26_0` tag, but their libraries and GPU
/// code are built for 26.2 (`vtool -show-build`, `strings mlx.metallib`).
const MINIMUM_SYSTEM_VERSION: &str = "26.2";
const SANDBOX_PROFILES: &[&str] = &["local-only.sb", "engine-local-only.sb"];

/// Inputs for building a signed, verified `Nemo.app` bundle.
#[derive(Debug, Clone)]
pub struct PackageOptions {
    pub repo_root: PathBuf,
    pub binary: PathBuf,
    pub metal_engine: Option<PathBuf>,
    pub output: PathBuf,
    pub version: String,
    pub sign_identity: Option<String>,
}

/// Code-signing mode recorded in `Contents/Resources/install-receipt.json` so the
/// Seatbelt-confined daemon can detect ad-hoc signing via a plain file read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SigningMode {
    Adhoc,
    Certificate,
}

impl SigningMode {
    pub fn from_identity(identity: &str) -> Self {
        if identity == "-" {
            Self::Adhoc
        } else {
            Self::Certificate
        }
    }
}

/// Integrity metadata written to `Contents/Resources/install-receipt.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallReceipt {
    pub source_sha256: String,
    pub engine_sha256: String,
    pub bundle_inputs: String,
    pub version: String,
    pub bundle_id: String,
    pub signing_mode: SigningMode,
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
pub fn engine_sha256(repo_root: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    for &name in ENGINE_FILES {
        let path = repo_root.join("engine").join(name);
        let bytes = fs::read(&path)
            .with_context(|| format!("Cannot read engine file {}", path.display()))?;
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(&bytes);
    }
    for &profile in SANDBOX_PROFILES {
        let sandbox_path = repo_root.join("sandbox").join(profile);
        let sandbox_bytes = fs::read(&sandbox_path)
            .with_context(|| format!("Cannot read sandbox profile {}", sandbox_path.display()))?;
        digest.update(profile.as_bytes());
        digest.update([0]);
        digest.update((sandbox_bytes.len() as u64).to_le_bytes());
        digest.update(&sandbox_bytes);
    }
    Ok(format!("{:x}", digest.finalize()))
}

// Optional for source builds. Verify the files we actually sign, including
// both native libraries, against pins compiled into the packager.
const CLEANUP_MANIFEST: &str = include_str!("../../../models/voice-cleanup.json");

#[derive(Deserialize)]
struct CleanupManifest {
    files: BTreeMap<String, CleanupFile>,
}

#[derive(Deserialize)]
struct CleanupFile {
    sha256: String,
}

fn cleanup_files(repo_root: &Path) -> Result<BTreeMap<String, CleanupFile>> {
    if !repo_root.join("vendor/voice-cleanup").try_exists()? {
        return Ok(BTreeMap::new());
    }
    Ok(serde_json::from_str::<CleanupManifest>(CLEANUP_MANIFEST)?.files)
}

fn bundle_cleanup(repo_root: &Path, contents: &Path, identity: &str) -> Result<()> {
    let files = cleanup_files(repo_root)?;
    if files.is_empty() {
        return Ok(());
    }
    for (dest, spec) in files {
        let target = contents.join(dest);
        let source = repo_root
            .join("vendor/voice-cleanup")
            .join(target.file_name().unwrap());
        fs::create_dir_all(target.parent().unwrap())?;
        fs::copy(&source, &target).with_context(|| format!("Missing {}", source.display()))?;
        ensure!(
            sha256(&target)? == spec.sha256,
            "Invalid voice cleanup file {}",
            source.display()
        );
        if target.extension().is_some_and(|ext| ext == "dylib") {
            sign(&target, identity, None)?;
        }
    }
    fs::copy(
        repo_root.join("models/voice-cleanup-credits.txt"),
        contents.join("Resources/licenses/voice-cleanup-credits.txt"),
    )?;
    Ok(())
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
    if !cleanup_files(repo_root)?.is_empty() {
        // Only the files matching these exact digests can be packaged.
        digest.update(CLEANUP_MANIFEST.as_bytes());
        let credits = "models/voice-cleanup-credits.txt";
        files.insert(credits, repo_root.join(credits));
    }
    for (name, path) in files {
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update(sha256(&path)?);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// Fail if any bundled file names the home folder of the account that built it.
/// A packaged app may leave this Mac, and the path discloses the account name.
fn ensure_no_home_paths(app: &Path, home: &Path) -> Result<()> {
    // "/" and "" would match everything.
    if home.parent().is_none() {
        return Ok(());
    }
    let mut needle = home.as_os_str().as_encoded_bytes().to_vec();
    needle.push(b'/');
    let mut found = Vec::new();
    for file in files_under(app)? {
        let count = count_in_file(&file, &needle)?;
        if count > 0 {
            let name = file.strip_prefix(app).unwrap_or(&file);
            found.push(format!("{} ({count})", name.display()));
        }
    }
    ensure!(
        found.is_empty(),
        "Bundled files contain the builder's home folder: {}. Package with `cargo xtask package`, which removes these paths from Rust binaries",
        found.join(", ")
    );
    Ok(())
}

/// Regular files below `root`, without following symlinks, in a stable order.
fn files_under(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).with_context(|| format!("Cannot list {}", dir.display()))? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                files.push(entry.path());
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Count occurrences of `needle` without loading the whole file.
fn count_in_file(path: &Path, needle: &[u8]) -> Result<usize> {
    let mut file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let mut window = Vec::new();
    let mut chunk = vec![0u8; 1024 * 1024];
    let mut count = 0;
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            return Ok(count);
        }
        window.extend_from_slice(&chunk[..read]);
        count += window
            .windows(needle.len())
            .filter(|bytes| *bytes == needle)
            .count();
        // Keep one byte less than a match so none is counted twice.
        let keep = window.len().min(needle.len() - 1);
        window.drain(..window.len() - keep);
    }
}

fn build_codesign_command(
    path: &Path,
    identity: &str,
    apple_issued: bool,
    entitlements: Option<&Path>,
    keychain: Option<&Path>,
) -> Command {
    let mut command = Command::new("/usr/bin/codesign");
    if let Some(kc) = keychain {
        command.arg("--keychain").arg(kc);
    }
    command.args(["--force", "--sign", identity]);
    if identity != "-" {
        if apple_issued {
            command.args(["--timestamp", "--options", "runtime"]);
        } else {
            // Local self-signed certs sign 100% offline with hardened runtime enabled
            // and never contact Apple's TSA.
            command.args(["--timestamp=none", "--options", "runtime"]);
        }
    }
    if let Some(entitlements) = entitlements {
        command.arg("--entitlements").arg(entitlements);
    }
    command.arg(path);
    command
}

fn sign(path: &Path, identity: &str, entitlements: Option<&Path>) -> Result<()> {
    let apple_issued = is_apple_issued_identity(identity);
    let mut command = build_codesign_command(path, identity, apple_issued, entitlements, None);
    run(&mut command)?;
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
    let installed = home.join("Applications").join(BUNDLE_NAME);
    let installed_canon = canonicalize_best_effort(&installed);
    ensure!(
        output != installed && output_canon != installed_canon,
        "Packaging cannot overwrite the live installed app ({}). Stage to a separate output path and use the installer",
        installed.display()
    );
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
        let installed = PathBuf::from(home).join("Applications").join(BUNDLE_NAME);
        signing_identity(&installed)?
    } else {
        first_install_identity(&available_identities()?)?
    };
    Ok(detected.unwrap_or_else(|| "-".into()))
}

/// Build, sign, verify, and atomically publish a self-contained `Nemo.app` bundle.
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
    let signing_mode = SigningMode::from_identity(&identity);
    let parent = output.parent().context("Output has no parent directory")?;
    fs::create_dir_all(parent)?;

    let workspace = tempfile::Builder::new()
        .prefix(".nemo-package-")
        .tempdir_in(parent)?;
    let staged_name = output.file_name().unwrap_or_else(|| BUNDLE_NAME.as_ref());
    let app = workspace.path().join(staged_name);
    let contents = app.join("Contents");
    let macos_dir = contents.join("MacOS");
    let resources_dir = contents.join("Resources");
    let engine_dir = resources_dir.join("engine");
    let licenses_dir = resources_dir.join("licenses");

    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&engine_dir)?;
    fs::create_dir_all(&licenses_dir)?;

    // 1. Copy main daemon executable (chmod 0755).
    let binary_dest = macos_dir.join(EXECUTABLE_NAME);
    fs::copy(&options.binary, &binary_dest).with_context(|| {
        format!(
            "Cannot copy binary {} to {}",
            options.binary.display(),
            binary_dest.display()
        )
    })?;
    fs::set_permissions(&binary_dest, fs::Permissions::from_mode(0o755))?;
    let source_sha256 = sha256(&binary_dest)?;

    // 1b. Optionally bundle native Rust + Metal 4 NAX engine binary (chmod 0755).
    let mut metal_dest: Option<PathBuf> = None;
    if let Some(ref metal_src) = options.metal_engine {
        ensure!(
            metal_src.is_file(),
            "Metal engine binary is missing or not a file: {}",
            metal_src.display()
        );
        let dest = macos_dir.join(METAL_ENGINE_NAME);
        fs::copy(metal_src, &dest).with_context(|| {
            format!(
                "Cannot copy metal engine {} to {}",
                metal_src.display(),
                dest.display()
            )
        })?;
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o755))?;
        metal_dest = Some(dest);
    }

    // 2. Copy Seatbelt sandbox profiles (and legacy Python engine files only when no
    // native `nemo-metal-engine` binary was provided, keeping Nemo.app 100% Python-free).
    if metal_dest.is_none() {
        for &name in ENGINE_FILES {
            let source = options.repo_root.join("engine").join(name);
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
    }
    for &profile in SANDBOX_PROFILES {
        let sandbox_source = options.repo_root.join("sandbox").join(profile);
        fs::copy(&sandbox_source, engine_dir.join(profile)).with_context(|| {
            format!("Cannot bundle sandbox profile {}", sandbox_source.display())
        })?;
    }
    let engine_hash = if let Some(ref metal_bin) = metal_dest {
        let mut digest = Sha256::new();
        let bytes = fs::read(metal_bin)?;
        digest.update(METAL_ENGINE_NAME.as_bytes());
        digest.update([0]);
        digest.update((bytes.len() as u64).to_le_bytes());
        digest.update(&bytes);
        for &profile in SANDBOX_PROFILES {
            let sandbox_path = options.repo_root.join("sandbox").join(profile);
            let sandbox_bytes = fs::read(&sandbox_path)?;
            digest.update(profile.as_bytes());
            digest.update([0]);
            digest.update((sandbox_bytes.len() as u64).to_le_bytes());
            digest.update(&sandbox_bytes);
        }
        format!("{:x}", digest.finalize())
    } else {
        engine_sha256(&options.repo_root)?
    };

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

    bundle_cleanup(&options.repo_root, &contents, &identity)?;
    let inputs_hash = bundle_inputs(&options.repo_root)?;

    // 4. Write Contents/Info.plist.
    let mut info = Dictionary::new();
    for (key, value) in [
        ("CFBundleExecutable", EXECUTABLE_NAME),
        ("CFBundleIdentifier", BUNDLE_ID),
        ("CFBundleName", DISPLAY_NAME),
        ("CFBundleDisplayName", DISPLAY_NAME),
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
        bundle_id: BUNDLE_ID.to_owned(),
        signing_mode,
    };
    fs::write(
        resources_dir.join("install-receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )
    .context("Cannot write Contents/Resources/install-receipt.json")?;

    if let Some(home) = std::env::var_os("HOME") {
        ensure_no_home_paths(&app, Path::new(&home))?;
    }

    // 6. Code sign nested executables first, then outer bundle with entitlements, and verify strictly.
    if let Some(ref metal_bin) = metal_dest {
        sign(metal_bin, &identity, None)?;
    }
    let entitlements = options.repo_root.join("scripts/entitlements.plist");
    sign(&app, &identity, Some(&entitlements))?;
    verify_bundle(&app)?;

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

/// Verify a packaged `Nemo.app` bundle's `Info.plist`, executable, engine launcher permissions,
/// and macOS code signature (`codesign --verify --deep --strict`).
pub fn verify_bundle(app: &Path) -> Result<()> {
    let info = Value::from_file(app.join("Contents/Info.plist"))
        .with_context(|| format!("Cannot read Info.plist in {}", app.display()))?;
    let dict = info
        .as_dictionary()
        .with_context(|| format!("Info.plist is not a dictionary in {}", app.display()))?;

    let actual_id = dict.get("CFBundleIdentifier").and_then(Value::as_string);
    ensure!(
        actual_id == Some(BUNDLE_ID),
        "Unexpected CFBundleIdentifier {:?} (expected {:?}) in {}",
        actual_id,
        BUNDLE_ID,
        app.display()
    );

    let actual_exec = dict.get("CFBundleExecutable").and_then(Value::as_string);
    ensure!(
        actual_exec == Some(EXECUTABLE_NAME),
        "Unexpected CFBundleExecutable {:?} (expected {:?}) in {}",
        actual_exec,
        EXECUTABLE_NAME,
        app.display()
    );

    let executable = app.join("Contents/MacOS").join(EXECUTABLE_NAME);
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

    let metal_engine = app.join("Contents/MacOS").join(METAL_ENGINE_NAME);
    let legacy_runner = app.join("Contents/Resources/engine/run-engine.sh");
    let active_engine = if metal_engine.is_file() {
        metal_engine
    } else if legacy_runner.is_file() {
        legacy_runner
    } else {
        anyhow::bail!(
            "Bundled speech engine is missing (expected {} or {})",
            metal_engine.display(),
            legacy_runner.display()
        );
    };
    ensure!(
        fs::metadata(&active_engine)?.permissions().mode() & 0o111 != 0,
        "Bundled speech engine is not executable: {}",
        active_engine.display()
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
        binary: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let repo_root = tmp.path().join("repo");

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

            let sandbox_dir = repo_root.join("sandbox");
            fs::create_dir_all(&sandbox_dir).unwrap();
            fs::write(
                sandbox_dir.join("local-only.sb"),
                b"(version 1)\n(allow default)\n(deny network*)\n",
            )
            .unwrap();
            fs::write(
                sandbox_dir.join("engine-local-only.sb"),
                b"(version 1)\n(allow default)\n(deny network*)\n(deny device-microphone)\n",
            )
            .unwrap();
            for &name in ENGINE_FILES {
                let path = repo_root.join("engine").join(name);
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
    fn reject_incomplete_or_substituted_cleanup_before_signing() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let stage = root.join("vendor/voice-cleanup");
        fs::create_dir_all(&stage).unwrap();
        let contents = root.join("Contents");
        assert!(bundle_cleanup(root, &contents, "-").is_err());
        for dest in cleanup_files(root).unwrap().keys() {
            fs::write(stage.join(Path::new(dest).file_name().unwrap()), b"wrong").unwrap();
        }
        let err = bundle_cleanup(root, &contents, "-").unwrap_err();
        assert!(err.to_string().contains("Invalid voice cleanup file"));
    }

    #[test]
    fn packages_nemo_bundle_checks_receipt_and_rejects_tampering() {
        let fx = Fixture::new();
        let expected_bin_sha = sha256(&fx.binary).unwrap();
        let expected_engine_sha = engine_sha256(&fx.repo_root).unwrap();
        let expected_inputs_sha = bundle_inputs(&fx.repo_root).unwrap();

        let output = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            binary: fx.binary.clone(),
            metal_engine: None,
            output: fx.out("Nemo.app"),
            version: "2.0.0".into(),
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
        assert_eq!(
            info.get("CFBundlePackageType").and_then(Value::as_string),
            Some("APPL")
        );
        assert_eq!(
            info.get("CFBundleShortVersionString")
                .and_then(Value::as_string),
            Some("2.0.0")
        );
        assert_eq!(
            info.get("CFBundleVersion").and_then(Value::as_string),
            Some("2.0.0")
        );
        assert_eq!(
            info.get("LSMinimumSystemVersion")
                .and_then(Value::as_string),
            Some("26.2")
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

        let bundled_exe = output.join("Contents/MacOS/nemo");
        assert!(bundled_exe.is_file());
        assert_eq!(
            fs::metadata(&bundled_exe).unwrap().permissions().mode() & 0o777,
            0o755
        );

        let engine_dir = output.join("Contents/Resources/engine");
        for &name in ENGINE_FILES {
            assert!(
                engine_dir.join(name).is_file(),
                "missing bundled engine/{name}"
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

        let receipt: InstallReceipt = serde_json::from_slice(
            &fs::read(output.join("Contents/Resources/install-receipt.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt.source_sha256, expected_bin_sha);
        assert_eq!(receipt.engine_sha256, expected_engine_sha);
        assert_eq!(receipt.bundle_inputs, expected_inputs_sha);
        assert_eq!(receipt.version, "2.0.0");
        assert_eq!(receipt.bundle_id, "computer.nemo.dictate");
        assert_eq!(receipt.signing_mode, SigningMode::Adhoc);

        // Editing an engine file changes engine_sha256
        let scheduler = fx.repo_root.join("engine/nemo_engine/cohere_scheduler.py");
        let original_scheduler = fs::read(&scheduler).unwrap();
        fs::write(&scheduler, b"# edited cohere scheduler\n").unwrap();
        assert_ne!(receipt.engine_sha256, engine_sha256(&fx.repo_root).unwrap());
        fs::write(&scheduler, original_scheduler).unwrap();

        // Editing local-only.sb or engine-local-only.sb changes engine_sha256
        for profile in SANDBOX_PROFILES {
            let sb = fx.repo_root.join("sandbox").join(profile);
            let original_sb = fs::read(&sb).unwrap();
            fs::write(&sb, b"(version 1)\n(deny default)\n").unwrap();
            assert_ne!(receipt.engine_sha256, engine_sha256(&fx.repo_root).unwrap());
            fs::write(&sb, original_sb).unwrap();
        }

        // Editing manifest.json changes bundle_inputs
        let manifest = fx.repo_root.join("models/manifest.json");
        let original_manifest = fs::read(&manifest).unwrap();
        fs::write(&manifest, b"{\"model\":\"edited\"}\n").unwrap();
        assert_ne!(receipt.bundle_inputs, bundle_inputs(&fx.repo_root).unwrap());
        fs::write(&manifest, original_manifest).unwrap();

        assert!(signer_matches(&output, "-").unwrap());
        verify_bundle(&output).unwrap();

        fs::write(
            output.join("Contents/Resources/model-manifest.json"),
            b"tampered",
        )
        .unwrap();
        assert!(verify_bundle(&output).is_err());
    }

    #[test]
    fn packaging_rejects_the_builders_home_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let app = tmp.path().join("Nemo.app");
        let macos = app.join("Contents/MacOS");
        fs::create_dir_all(&macos).unwrap();
        let home = Path::new("/Users/builder");

        fs::write(macos.join("nemo"), b"~/.cargo/registry /Users/builders/x").unwrap();
        ensure_no_home_paths(&app, home).unwrap();
        // A home of "/" must not reject every absolute path.
        ensure_no_home_paths(&app, Path::new("/")).unwrap();

        // One match crosses the boundary between two reads.
        let mut bytes = vec![b'.'; 1024 * 1024 - 5];
        bytes.extend_from_slice(b"/Users/builder/.cargo /Users/builder/src");
        fs::write(macos.join("nemo"), bytes).unwrap();
        let err = ensure_no_home_paths(&app, home).unwrap_err().to_string();
        assert!(err.contains("Contents/MacOS/nemo (2)"), "{err}");
    }

    #[test]
    fn codesign_command_uses_offline_timestamp_none_for_local_certs() {
        let app = Path::new("/tmp/Nemo.app");
        let ent = Path::new("/tmp/entitlements.plist");

        let apple = build_codesign_command(app, "Apple Development: Dev", true, Some(ent), None);
        let apple_args: Vec<_> = apple
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(apple_args.contains(&"--timestamp".into()));
        assert!(apple_args.contains(&"--options".into()));
        assert!(apple_args.contains(&"runtime".into()));

        let local =
            build_codesign_command(app, LOCAL_SIGNING_IDENTITY_NAME, false, Some(ent), None);
        let local_args: Vec<_> = local
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(local_args.contains(&"--timestamp=none".into()));
        assert!(!local_args.contains(&"--timestamp".into()));
        assert!(local_args.contains(&"--options".into()));
        assert!(local_args.contains(&"runtime".into()));

        let adhoc = build_codesign_command(app, "-", false, Some(ent), None);
        let adhoc_args: Vec<_> = adhoc
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!adhoc_args.contains(&"--timestamp".into()));
        assert!(!adhoc_args.contains(&"--timestamp=none".into()));
        assert!(!adhoc_args.contains(&"--options".into()));
    }

    #[test]
    fn isolated_self_signed_cert_preserves_stable_identity_across_rebuilds() {
        let fx = Fixture::new();
        let home = fx._tmp.path().join("isolated-home");
        let kc_dir = home.join("Library/Keychains");
        let prefs_dir = home.join("Library/Preferences");
        fs::create_dir_all(&kc_dir).unwrap();
        fs::create_dir_all(&prefs_dir).unwrap();

        let conf = fx._tmp.path().join("cert.cnf");
        fs::write(
            &conf,
            "[req]\ndistinguished_name = dn\nx509_extensions = codesign\nprompt = no\n\
             [dn]\nCN = Nemo Local Signing Test\n\
             [codesign]\nkeyUsage = critical, digitalSignature\n\
             extendedKeyUsage = critical, codeSigning\n\
             basicConstraints = critical, CA:false\n\
             subjectKeyIdentifier = hash\n",
        )
        .unwrap();

        let key = fx._tmp.path().join("key.pem");
        let cert = fx._tmp.path().join("cert.pem");
        let p12 = fx._tmp.path().join("cert.p12");
        let keychain = kc_dir.join("test.keychain-db");
        let pass = "isolated-test-pass";

        run(Command::new("/usr/bin/openssl")
            .args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout"])
            .arg(&key)
            .arg("-out")
            .arg(&cert)
            .args(["-days", "3650", "-config"])
            .arg(&conf)
            .arg("-sha256"))
        .unwrap();

        run(Command::new("/usr/bin/openssl")
            .args(["pkcs12", "-export", "-out"])
            .arg(&p12)
            .arg("-inkey")
            .arg(&key)
            .arg("-in")
            .arg(&cert)
            .args(["-passout", &format!("pass:{pass}")]))
        .unwrap();

        let fp_out = run(Command::new("/usr/bin/openssl")
            .args(["x509", "-in"])
            .arg(&cert)
            .args(["-noout", "-fingerprint", "-sha1"]))
        .unwrap();
        let hash: String = fp_out
            .split_once('=')
            .unwrap()
            .1
            .trim()
            .replace(':', "")
            .to_ascii_uppercase();
        assert_eq!(hash.len(), 40);

        run(Command::new("/usr/bin/security")
            .env("HOME", &home)
            .args(["create-keychain", "-p", pass])
            .arg(&keychain))
        .unwrap();
        run(Command::new("/usr/bin/security")
            .env("HOME", &home)
            .args(["unlock-keychain", "-p", pass])
            .arg(&keychain))
        .unwrap();
        run(Command::new("/usr/bin/security")
            .env("HOME", &home)
            .arg("import")
            .arg(&p12)
            .arg("-k")
            .arg(&keychain)
            .args(["-f", "pkcs12", "-P", pass, "-T", "/usr/bin/codesign"]))
        .unwrap();
        run(Command::new("/usr/bin/security")
            .env("HOME", &home)
            .args([
                "set-key-partition-list",
                "-S",
                "apple-tool:,apple:,codesign:",
                "-s",
                "-k",
                pass,
            ])
            .arg(&keychain))
        .unwrap();
        run(Command::new("/usr/bin/security")
            .env("HOME", &home)
            .args(["list-keychains", "-d", "user", "-s"])
            .arg(&keychain))
        .unwrap();

        let make_app = |name: &str, bin_src: &str, version: &str| {
            let app = fx.out(name);
            fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
            fs::copy(bin_src, app.join("Contents/MacOS/nemo")).unwrap();
            let mut info = Dictionary::new();
            for (k, v) in [
                ("CFBundleIdentifier", BUNDLE_ID),
                ("CFBundleExecutable", EXECUTABLE_NAME),
                ("CFBundleVersion", version),
            ] {
                info.insert(k.into(), Value::String(v.into()));
            }
            Value::Dictionary(info)
                .to_file_xml(app.join("Contents/Info.plist"))
                .unwrap();
            let entitlements = fx.repo_root.join("scripts/entitlements.plist");
            let mut cmd =
                build_codesign_command(&app, &hash, false, Some(&entitlements), Some(&keychain));
            cmd.env("HOME", &home);
            run(&mut cmd).unwrap();
            app
        };

        let app_v1 = make_app("Nemo-v1.app", "/usr/bin/true", "0.2.0");
        let app_v2 = make_app("Nemo-v2.app", "/usr/bin/false", "0.3.0");

        run(Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(&app_v1))
        .unwrap();
        run(Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(&app_v2))
        .unwrap();

        let dr = Command::new("/usr/bin/codesign")
            .args(["-d", "-r-"])
            .arg(&app_v1)
            .output()
            .unwrap();
        let dr_text = format!(
            "{}{}",
            String::from_utf8_lossy(&dr.stdout),
            String::from_utf8_lossy(&dr.stderr)
        );
        let expected_leaf = format!(
            "identifier \"{BUNDLE_ID}\" and certificate leaf = H\"{}\"",
            hash.to_ascii_lowercase()
        );
        assert!(
            dr_text.contains(&expected_leaf),
            "expected leaf-pinned designated requirement ({expected_leaf}), got: {dr_text}"
        );
        assert!(
            !dr_text.contains("cdhash"),
            "self-signed cert must not fall back to cdhash: {dr_text}"
        );
        assert!(
            nemo_build::install::same_identity(&app_v1, &app_v2).unwrap(),
            "two different builds signed by the same local cert must satisfy same_identity == true"
        );
        assert_eq!(SigningMode::from_identity(&hash), SigningMode::Certificate);
    }

    #[test]
    fn first_install_selects_only_an_unambiguous_development_or_local_identity() {
        let hash = "1".repeat(40);
        let local_hash = "2".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let local = format!("2) {local_hash} \"{LOCAL_SIGNING_IDENTITY_NAME}\"");
        let distribution = format!("3) {hash} \"Developer ID Application: Local\"");

        assert!(first_install_identity("").unwrap().is_none());
        assert!(first_install_identity(&distribution).unwrap().is_none());
        assert_eq!(
            first_install_identity(&format!("{dev}\n{local}\n{distribution}")).unwrap(),
            Some(hash)
        );
        assert_eq!(
            first_install_identity(&format!("{local}\n{distribution}")).unwrap(),
            Some(local_hash)
        );
        assert!(first_install_identity(&format!("{dev}\n{dev}")).is_err());
    }

    #[test]
    fn safety_checks_reject_invalid_extension_symlinks_and_live_app() {
        let fx = Fixture::new();

        let err = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            binary: fx.binary.clone(),
            metal_engine: None,
            output: fx.out("Nemo"),
            version: "0.1.0".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap_err();
        assert!(err.to_string().contains(".app"));

        let out_dir = fx._tmp.path().join("sym");
        fs::create_dir_all(&out_dir).unwrap();
        let target = out_dir.join("real.app");
        fs::create_dir_all(&target).unwrap();
        let link = out_dir.join("Nemo.app");
        symlink(&target, &link).unwrap();
        let err = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            binary: fx.binary.clone(),
            metal_engine: None,
            output: link,
            version: "0.1.0".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap_err();
        assert!(err.to_string().contains("symlink"));

        let fake_home = fx._tmp.path().join("home");
        fs::create_dir_all(fake_home.join("Applications")).unwrap();
        assert!(
            check_not_live_install_with_home(&fake_home.join("Applications/Nemo.app"), &fake_home)
                .is_err()
        );
        assert!(
            check_not_live_install_with_home(
                &fake_home.join("Applications/../Applications/Nemo.app"),
                &fake_home
            )
            .is_err()
        );
        check_not_live_install_with_home(&fake_home.join("Staging/Nemo.app"), &fake_home).unwrap();
    }

    #[test]
    fn repackaging_replaces_existing_staged_bundle_cleanly() {
        let fx = Fixture::new();
        let dest = fx.out("Nemo.app");

        build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            binary: fx.binary.clone(),
            metal_engine: None,
            output: dest.clone(),
            version: "0.1.0".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap();

        let second = build_bundle(&PackageOptions {
            repo_root: fx.repo_root.clone(),
            binary: fx.binary.clone(),
            metal_engine: None,
            output: dest.clone(),
            version: "0.2.0".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap();

        verify_bundle(&second).unwrap();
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
            binary: fx.binary.clone(),
            metal_engine: None,
            output: fx.out("Nemo.app"),
            version: "0.1.0".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap();

        let runner = output.join("Contents/Resources/engine/run-engine.sh");
        fs::set_permissions(&runner, fs::Permissions::from_mode(0o644)).unwrap();
        let err = verify_bundle(&output).unwrap_err();
        assert!(err.to_string().contains("not executable"));
    }

    #[test]
    fn engine_files_list_matches_repository_engine_directory() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if repo_root.join("engine").is_dir() {
            for &profile in SANDBOX_PROFILES {
                let path = repo_root.join("sandbox").join(profile);
                assert!(path.is_file(), "missing {}", path.display());
            }
            assert!(
                repo_root
                    .join("models/Cohere-Transcribe-2-Apache-2.0.txt")
                    .is_file(),
                "missing bundled Apache-2.0 license for Cohere Transcribe 2"
            );
            for &name in ENGINE_FILES {
                let path = repo_root.join("engine").join(name);
                assert!(path.is_file(), "missing {}", path.display());
            }
        }
    }

    #[test]
    fn adhoc_migration_hint_suggests_detected_development_or_local_certificate() {
        let hash = "a".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let local = format!("1) {hash} \"{LOCAL_SIGNING_IDENTITY_NAME}\"");
        let single = adhoc_migration_hint(&dev);
        assert!(single.contains(&format!("NEMO_SIGN_IDENTITY={hash}")));
        assert!(single.contains("Apple Development: Local"));

        let single_local = adhoc_migration_hint(&local);
        assert!(single_local.contains(&format!("NEMO_SIGN_IDENTITY={hash}")));
        assert!(single_local.contains(LOCAL_SIGNING_IDENTITY_NAME));

        let multi = adhoc_migration_hint(&format!("{dev}\n{dev}"));
        assert!(multi.contains("security find-identity"));

        let none = adhoc_migration_hint("");
        assert!(none.contains("cargo xtask setup-signing"));
    }
}
