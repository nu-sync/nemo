mod privacy;
mod rollback;
mod signing;
mod upgrade;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use nemo_build::{install, package};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Build, verify, and install Nemo")]
struct Cli {
    #[command(subcommand)]
    command: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Run formatting, Clippy, Rust tests, and Python unit tests across the workspace.
    Check {
        /// Skip the locked MLX/Metal `engine/tests` pass (run only zero-dependency Python tests).
        #[arg(long, conflicts_with = "require_mlx")]
        skip_mlx: bool,
        /// Fail if Apple Silicon or the offline locked MLX `engine/tests` environment is unavailable.
        #[arg(long, conflicts_with = "skip_mlx")]
        require_mlx: bool,
    },
    /// Build the release executable (`nemo-daemon`).
    Build,
    /// Build a signed Nemo.app bundle without installing it.
    Package {
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Build and safely update the installed application, then confirm the running build.
    Install {
        #[arg(long)]
        destination: Option<PathBuf>,
        #[arg(long)]
        allow_permission_reset: bool,
        #[arg(long)]
        no_launch: bool,
        /// Snapshot the existing app, run post-install health gates, and roll back automatically on failure.
        #[arg(long, conflicts_with = "no_launch")]
        verify_or_rollback: bool,
    },
    /// Fast-forward a clean main checkout, then build, install and check the running app.
    Upgrade {
        /// Permit an identity change that may require new macOS grants.
        #[arg(long)]
        allow_permission_reset: bool,
    },
    /// Prepare dependencies, download the pinned Cohere Transcribe 2 (2B) model, and install Nemo.
    Setup {
        #[arg(long)]
        allow_permission_reset: bool,
        #[arg(long)]
        no_launch: bool,
    },
    /// Create and trust a local self-signed Code Signing certificate in the login keychain (no Apple Developer account required).
    SetupSigning {
        /// Certificate common name to create in the login keychain.
        #[arg(long, default_value = nemo_build::package::LOCAL_SIGNING_IDENTITY_NAME)]
        name: String,
        /// Create a new certificate even if an Apple Development or local signing identity already exists.
        #[arg(long)]
        force: bool,
    },
    /// Download or resume the pinned Cohere Transcribe 2 (2B) model files.
    DownloadModel,
    /// Run checks and transcribe a generated speech file; no speaker playback or microphone.
    Verify,
    /// Check public-release metadata and documentation without publishing.
    ReleaseCheck,
    /// Scan reachable history and a clean source snapshot with Gitleaks.
    PrivacyCheck {
        #[arg(long, default_value = "gitleaks")]
        gitleaks: PathBuf,
    },
}

fn main() {
    if let Err(error) = execute() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn execute() -> Result<()> {
    let cli = Cli::parse();
    let root = workspace_root()?;
    env::set_current_dir(&root)?;
    match cli.command {
        Task::Check {
            skip_mlx,
            require_mlx,
        } => check(&root, MlxTestMode::from_flags(skip_mlx, require_mlx)),
        Task::Build => {
            let binary = timed("Build", || build_daemon(&root))?;
            println!("{}", binary.display());
            Ok(())
        }
        Task::Package { output } => {
            let destination = destination(None)?;
            let out = output.unwrap_or_else(|| root.join("dist/Nemo.app"));
            let sign_identity = env::var("NEMO_SIGN_IDENTITY")
                .ok()
                .or(package::signing_identity(&destination)?);
            let bundled = timed("Package", || {
                package_nemo(&root, &out, sign_identity.as_deref())
            })?;
            println!("{}", bundled.display());
            Ok(())
        }
        Task::Install {
            destination: requested,
            allow_permission_reset,
            no_launch,
            verify_or_rollback,
        } => {
            let dest = destination(requested)?;
            if verify_or_rollback {
                rollback::install_with_verify_or_rollback(&root, dest, allow_permission_reset)
            } else {
                install_checkout(&root, dest, allow_permission_reset, !no_launch)
            }
        }
        Task::Upgrade {
            allow_permission_reset,
        } => upgrade::run_upgrade(&root, allow_permission_reset),
        Task::Setup {
            allow_permission_reset,
            no_launch,
        } => {
            signing::print_setup_signing_tip_if_needed();
            sync_engine_env(&root)?;
            let binary = timed("Build", || build_daemon(&root))?;
            run(Command::new(&binary).args(["model", "download"]))?;
            install_checkout(
                &root,
                destination(None)?,
                allow_permission_reset,
                !no_launch,
            )
        }
        Task::SetupSigning { name, force } => signing::run_setup_signing(&name, force),
        Task::DownloadModel => {
            let binary = timed("Build", || build_daemon(&root))?;
            run(Command::new(binary).args(["model", "download"]))
        }
        Task::Verify => verify(&root),
        Task::ReleaseCheck => release_check(&root),
        Task::PrivacyCheck { gitleaks } => privacy::check(&root, &gitleaks),
    }
}

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("Cannot start {command:?}"))?;
    ensure!(status.success(), "{command:?} failed ({status})");
    Ok(())
}

fn output(command: &mut Command) -> Result<String> {
    let result = command
        .output()
        .with_context(|| format!("Cannot start {command:?}"))?;
    ensure!(
        result.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(String::from_utf8(result.stdout)?)
}

fn timed<T>(label: &str, action: impl FnOnce() -> Result<T>) -> Result<T> {
    let started = Instant::now();
    let result = action();
    eprintln!("{label}: {:.2}s", started.elapsed().as_secs_f64());
    result
}

fn workspace_root() -> Result<PathBuf> {
    let metadata: Value = serde_json::from_str(&output(cargo().args([
        "metadata",
        "--no-deps",
        "--locked",
        "--format-version",
        "1",
    ]))?)?;
    Ok(PathBuf::from(
        metadata["workspace_root"]
            .as_str()
            .context("Cargo metadata has no workspace root")?,
    ))
}

fn package_version() -> Result<String> {
    let metadata: Value = serde_json::from_str(&output(cargo().args([
        "metadata",
        "--no-deps",
        "--locked",
        "--format-version",
        "1",
    ]))?)?;
    metadata["packages"]
        .as_array()
        .context("Cargo metadata has no packages")?
        .iter()
        .find(|package| package["name"] == "nemo-build")
        .and_then(|package| package["version"].as_str())
        .map(str::to_owned)
        .context("Cannot find Nemo package version")
}

/// Rust flags that replace the home folder with `~` in panic locations and other
/// embedded paths, keeping flags the caller set. Separated by 0x1f as Cargo expects.
fn release_rustflags(
    encoded: Option<std::ffi::OsString>,
    plain: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<std::ffi::OsString> {
    let mut flags = encoded.or_else(|| {
        let plain = plain?.into_string().ok()?;
        Some(
            plain
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("\x1f")
                .into(),
        )
    });
    if let Some(home) = home.filter(|home| Path::new(home).parent().is_some()) {
        let flags = flags.get_or_insert_default();
        if !flags.is_empty() {
            flags.push("\x1f");
        }
        flags.push("--remap-path-prefix=");
        flags.push(home);
        flags.push("=~");
    }
    flags
}

fn build_workspace_binary(_root: &Path, package: &str, bin: &str) -> Result<PathBuf> {
    let mut command = cargo();
    if let Some(flags) = release_rustflags(
        env::var_os("CARGO_ENCODED_RUSTFLAGS"),
        env::var_os("RUSTFLAGS"),
        env::var_os("HOME"),
    ) {
        command.env("CARGO_ENCODED_RUSTFLAGS", flags);
    }
    let result = command
        .args([
            "build",
            "--release",
            "--locked",
            "-p",
            package,
            "--bin",
            bin,
            "--message-format=json-render-diagnostics",
        ])
        .stderr(Stdio::inherit())
        .output()?;
    ensure!(
        result.status.success(),
        "Build ({bin}) failed ({})",
        result.status
    );
    built_executable_named(&String::from_utf8(result.stdout)?, bin)
}

fn build_daemon(root: &Path) -> Result<PathBuf> {
    build_workspace_binary(root, "nemo-daemon", "nemo-daemon")
}

fn build_metal_engine(root: &Path) -> Result<PathBuf> {
    build_workspace_binary(root, "nemo-metal", "nemo-metal-engine")
}

fn build_packager(root: &Path) -> Result<PathBuf> {
    build_workspace_binary(root, "nemo-packager", "nemo-packager")
}

fn sync_engine_env(root: &Path) -> Result<()> {
    sync_engine_env_with(Path::new("uv"), &root.join("engine/nemo-engine.py"))
}

fn sync_engine_env_with(uv_bin: &Path, script: &Path) -> Result<()> {
    match Command::new(uv_bin)
        .args(["sync", "--quiet", "--offline", "--locked", "--script"])
        .arg(script)
        .status()
    {
        Ok(status) if status.success() => return Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!(
                "Cannot find `uv` on PATH. Install uv first (for example: `brew install uv`)."
            );
        }
        _ => {}
    }
    run(Command::new(uv_bin)
        .args(["sync", "--quiet", "--locked", "--script"])
        .arg(script))
    .context("Cannot prepare the locked Python runtime with `uv`")
}

fn package_nemo(root: &Path, output_app: &Path, sign_identity: Option<&str>) -> Result<PathBuf> {
    let daemon_bin = build_daemon(root)?;
    let metal_bin = build_metal_engine(root)?;
    let packager_bin = build_packager(root)?;
    let version = package_version()?;
    let mut cmd = Command::new(packager_bin);
    cmd.arg("--binary")
        .arg(&daemon_bin)
        .arg("--metal-engine")
        .arg(&metal_bin)
        .arg("--output")
        .arg(output_app)
        .arg("--repo-root")
        .arg(root)
        .arg("--version")
        .arg(&version);
    if let Some(id) = sign_identity {
        cmd.arg("--sign-identity").arg(id);
    }
    let out = output(&mut cmd)?;
    Ok(PathBuf::from(out.trim()))
}

fn built_executable_named(messages: &str, name: &str) -> Result<PathBuf> {
    messages
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find_map(|message| {
            (message["reason"] == "compiler-artifact" && message["target"]["name"] == name)
                .then(|| message["executable"].as_str().map(PathBuf::from))
                .flatten()
        })
        .with_context(|| format!("Cargo did not report the {name} executable"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MlxTestMode {
    Auto,
    Skip,
    Require,
}

impl MlxTestMode {
    fn from_flags(skip_mlx: bool, require_mlx: bool) -> Self {
        if skip_mlx {
            Self::Skip
        } else if require_mlx {
            Self::Require
        } else {
            Self::Auto
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MlxTestOutcome {
    Ran,
    Skipped(String),
}

fn probe_locked_mlx_python(uv_bin: &Path, script: &Path) -> Result<PathBuf> {
    let sync = Command::new(uv_bin)
        .args(["sync", "--quiet", "--offline", "--locked", "--script"])
        .arg(script)
        .output()
        .with_context(|| format!("Cannot start {}", uv_bin.display()))?;
    ensure!(
        sync.status.success(),
        "uv sync --offline --locked --script {} failed ({}): {}",
        script.display(),
        sync.status,
        String::from_utf8_lossy(&sync.stderr).trim()
    );
    let find = Command::new(uv_bin)
        .args(["python", "find", "--script"])
        .arg(script)
        .output()
        .with_context(|| format!("Cannot start {}", uv_bin.display()))?;
    ensure!(
        find.status.success(),
        "uv python find --script {} failed ({}): {}",
        script.display(),
        find.status,
        String::from_utf8_lossy(&find.stderr).trim()
    );
    let python = String::from_utf8(find.stdout)?.trim().to_owned();
    ensure!(
        !python.is_empty(),
        "uv python find --script {} returned an empty path",
        script.display()
    );
    Ok(PathBuf::from(python))
}

fn run_locked_mlx_engine_tests_with<FProbe, FRun>(
    root: &Path,
    mode: MlxTestMode,
    is_apple_silicon_macos: bool,
    probe: FProbe,
    run_tests: FRun,
) -> Result<MlxTestOutcome>
where
    FProbe: FnOnce(&Path) -> Result<PathBuf>,
    FRun: FnOnce(&Path, &Path) -> Result<()>,
{
    if mode == MlxTestMode::Skip {
        eprintln!("Skipping locked MLX engine/tests (--skip-mlx).");
        return Ok(MlxTestOutcome::Skipped("skipped via --skip-mlx".into()));
    }

    if !is_apple_silicon_macos {
        let reason = "locked MLX engine/tests require Apple Silicon macOS";
        if mode == MlxTestMode::Require {
            anyhow::bail!("{reason} (--require-mlx)");
        }
        eprintln!("Warning: skipping {reason}.");
        return Ok(MlxTestOutcome::Skipped(reason.into()));
    }

    let script = root.join("engine/nemo-engine.py");
    let python = match probe(&script) {
        Ok(python) => python,
        Err(err) => {
            if mode == MlxTestMode::Require {
                return Err(
                    err.context("Locked MLX engine/tests environment unavailable (--require-mlx)")
                );
            }
            let reason = format!("{err:#}");
            eprintln!(
                "Warning: skipping locked MLX engine/tests ({reason}). Pass --require-mlx to treat this as an error."
            );
            return Ok(MlxTestOutcome::Skipped(reason));
        }
    };

    run_tests(&python, Path::new("engine/tests"))?;
    Ok(MlxTestOutcome::Ran)
}

fn run_locked_mlx_engine_tests(root: &Path, mode: MlxTestMode) -> Result<MlxTestOutcome> {
    run_locked_mlx_engine_tests_with(
        root,
        mode,
        cfg!(all(target_os = "macos", target_arch = "aarch64")),
        |script| probe_locked_mlx_python(Path::new("uv"), script),
        |python, tests_dir| {
            run(Command::new(python)
                .args(["-B", "-m", "unittest", "discover", "-s"])
                .arg(tests_dir)
                .arg("-v"))
        },
    )
}

fn check(root: &Path, mlx_mode: MlxTestMode) -> Result<()> {
    let temporary = tempfile::tempdir()?;
    run(cargo().args(["fmt", "--all", "--check"]))?;
    run(Command::new("uv")
        .args([
            "run",
            "--no-project",
            "--python",
            ">=3.11",
            "python",
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            "scripts/tests",
        ])
        .env_remove("NEMO_FRONTIER_DEADLINE"))?;
    run(Command::new("uv").args([
        "run",
        "--no-project",
        "--python",
        ">=3.11",
        "python",
        "-B",
        "-m",
        "unittest",
        "discover",
        "-s",
        "engine/tests",
    ]))?;
    run_locked_mlx_engine_tests(root, mlx_mode)?;
    run(cargo().args([
        "clippy",
        "--workspace",
        "--all-targets",
        "--locked",
        "--",
        "-D",
        "warnings",
    ]))?;
    run(cargo()
        .args(["test", "--workspace", "--locked"])
        .env("NEMO_DATA_DIR", temporary.path().join("data"))
        .env("NEMO_APP_PATH", temporary.path().join("Nemo.app")))
}

fn destination(requested: Option<PathBuf>) -> Result<PathBuf> {
    Ok(requested
        .or_else(|| env::var_os("NEMO_APP_PATH").map(PathBuf::from))
        .unwrap_or(
            PathBuf::from(env::var_os("HOME").context("HOME is not set")?)
                .join("Applications/Nemo.app"),
        ))
}

fn install_checkout(
    root: &Path,
    destination: PathBuf,
    allow_permission_reset: bool,
    launch: bool,
) -> Result<()> {
    sync_engine_env(root)?;
    let sign_identity = env::var("NEMO_SIGN_IDENTITY")
        .ok()
        .or(package::signing_identity(&destination)?);
    let staging = tempfile::tempdir()?;
    let staged_app = staging.path().join("Nemo.app");
    let source = timed("Package", || {
        package_nemo(root, &staged_app, sign_identity.as_deref())
    })?;
    let staged_receipt = fs::read(source.join("Contents/Resources/install-receipt.json"))
        .context("Read staged install-receipt.json")?;
    let installed_receipt = fs::read(destination.join("Contents/Resources/install-receipt.json"));
    let payload_current = installed_receipt.is_ok_and(|cur| cur == staged_receipt)
        && match sign_identity.as_deref() {
            Some(requested) => package::signer_matches(&destination, requested)?,
            None => true,
        };
    let installed_exe = destination.join("Contents/MacOS/nemo");

    if payload_current {
        install::verify(&destination)?;
        println!("Installed payload is current: {}", destination.display());
        if launch {
            timed("Startup", || confirm_running(&installed_exe, &destination))?;
        }
    } else {
        timed("Install", || {
            install::install_with(
                &install::Options {
                    source,
                    destination: destination.clone(),
                    allow_permission_reset,
                    launch: false,
                },
                |_| {
                    if launch {
                        confirm_running(&installed_exe, &destination)
                    } else {
                        Ok(())
                    }
                },
            )
        })
        .map_err(|error| {
            if error.is::<install::SigningIdentityChanged>() {
                error.context("To accept new macOS grants on a source upgrade, rerun cargo xtask upgrade --allow-permission-reset. For a local build use cargo xtask install --allow-permission-reset")
            } else {
                error
            }
        })?;
        println!("Installed {}", destination.display());
    }
    install::report_install(&destination, launch);
    Ok(())
}

fn confirm_running(binary: &Path, app: &Path) -> Result<()> {
    let hash = install::launch_and_confirm(app, || {
        serde_json::from_str(&output(Command::new(binary).arg("identity"))?).map_err(Into::into)
    })?;
    println!("Running build: {hash}");
    Ok(())
}

fn verify(root: &Path) -> Result<()> {
    check(root, MlxTestMode::Auto)?;
    let binary = timed("Build", || build_daemon(root))?;
    let temporary = tempfile::tempdir()?;
    let phrase = "The quick brown fox jumps over the lazy dog. This is a local speech recognition test on my laptop.";
    let aiff = temporary.path().join("sample.aiff");
    let wav = temporary.path().join("sample.wav");
    run(Command::new("/usr/bin/say")
        .args(["-v", "Samantha", "-o"])
        .arg(&aiff)
        .arg(phrase))?;
    run(Command::new("/usr/bin/afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(aiff)
        .arg(&wav))?;
    fs::create_dir_all(root.join("artifacts"))?;
    fs::copy(&wav, root.join("artifacts/sample.wav"))?;
    let transcript = output(
        Command::new(&binary)
            .arg("transcribe")
            .arg(&wav)
            .env("NEMO_DATA_DIR", temporary.path()),
    )?;
    ensure!(
        words(&transcript) == words(phrase),
        "Transcript mismatch: {transcript}"
    );
    fs::write(root.join("artifacts/sample-transcript.txt"), &transcript)?;
    println!("Verified file transcription: {}", transcript.trim());
    Ok(())
}

fn words(text: &str) -> Vec<String> {
    text.split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn validate_manifest(manifest: &Value) -> Result<()> {
    let profiles = manifest["profiles"]
        .as_object()
        .context("Manifest profiles missing")?;
    ensure!(
        profiles.contains_key("cohere-transcribe-2"),
        "Manifest missing required cohere-transcribe-2 profile"
    );
    for (name, profile) in profiles {
        ensure!(
            profile["repository"]
                .as_str()
                .is_some_and(|repo| !repo.is_empty()),
            "Model repository missing for profile {name}"
        );
        ensure!(
            profile["revision"]
                .as_str()
                .is_some_and(|rev| rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit())),
            "Model revision must be a pinned 40-character SHA for profile {name}"
        );
        let files = profile["files"]
            .as_array()
            .with_context(|| format!("Manifest files missing for profile {name}"))?;
        ensure!(!files.is_empty(), "Manifest files empty for profile {name}");
        for file in files {
            ensure!(
                file["name"].as_str().is_some_and(|path| !path.is_empty()),
                "Model filename missing in profile {name}"
            );
            ensure!(
                file["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
                "Model byte size missing in profile {name}"
            );
            ensure!(
                file["sha256"].as_str().is_some_and(|hash| {
                    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                }),
                "Model SHA-256 must be pinned in profile {name}"
            );
        }
    }
    Ok(())
}

fn release_check(root: &Path) -> Result<()> {
    for required in [
        "LICENSE",
        "README.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "docs/releasing.md",
        "models/Cohere-Transcribe-2-Apache-2.0.txt",
        "assets/sounds/Handy-MIT.txt",
        "engine/nemo-engine.py.lock",
        "sandbox/local-only.sb",
        "sandbox/engine-local-only.sb",
    ] {
        ensure!(
            root.join(required).is_file(),
            "Release document missing: {required}"
        );
    }
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("models/manifest.json"))?)?;
    validate_manifest(&manifest)?;
    let _ = workspace_root()?;
    println!(
        "Release metadata checks passed. Signing, notarization, public visibility, and publishing remain separate release steps."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_discovery_uses_cargos_executable_path() {
        let messages = "not json\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"xtask\"},\"executable\":\"/wrong/xtask\"}\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"nemo-daemon\"},\"executable\":\"/custom target/release/nemo-daemon\"}\n";
        assert_eq!(
            built_executable_named(messages, "nemo-daemon").unwrap(),
            PathBuf::from("/custom target/release/nemo-daemon")
        );
        assert!(
            built_executable_named(
                "{\"reason\":\"build-finished\",\"success\":true}",
                "nemo-daemon"
            )
            .is_err()
        );
    }

    #[test]
    fn release_builds_hide_the_home_folder_and_keep_other_flags() {
        let flags = |encoded: Option<&str>, plain: Option<&str>, home: Option<&str>| {
            release_rustflags(
                encoded.map(Into::into),
                plain.map(Into::into),
                home.map(Into::into),
            )
            .map(|flags| flags.into_string().unwrap())
        };
        let home = Some("/Users/a b");
        let remap = "--remap-path-prefix=/Users/a b=~";
        assert_eq!(flags(None, None, home).unwrap(), remap);
        assert_eq!(
            flags(None, Some("-C  debuginfo=1"), home).unwrap(),
            format!("-C\x1fdebuginfo=1\x1f{remap}")
        );
        assert_eq!(
            flags(Some("-Ccodegen-units=1"), Some("-Cignored"), home).unwrap(),
            format!("-Ccodegen-units=1\x1f{remap}")
        );
        assert_eq!(flags(None, None, None), None);
        assert_eq!(flags(None, None, Some("/")), None);
    }

    #[test]
    fn setup_accepts_permission_reset_and_no_launch_flags_and_rejects_legacy() {
        let parsed =
            Cli::try_parse_from(["xtask", "setup", "--allow-permission-reset", "--no-launch"])
                .unwrap();
        assert!(matches!(
            parsed.command,
            Task::Setup {
                allow_permission_reset: true,
                no_launch: true,
            }
        ));
        assert!(Cli::try_parse_from(["xtask", "setup", "--legacy"]).is_err());
        assert!(Cli::try_parse_from(["xtask", "build", "--legacy"]).is_err());
        assert!(Cli::try_parse_from(["xtask", "runtime"]).is_err());

        let signing = Cli::try_parse_from(["xtask", "setup-signing"]).unwrap();
        assert!(matches!(
            signing.command,
            Task::SetupSigning { ref name, force: false } if name == nemo_build::package::LOCAL_SIGNING_IDENTITY_NAME
        ));
        let signing_forced =
            Cli::try_parse_from(["xtask", "setup-signing", "--name", "Custom Cert", "--force"])
                .unwrap();
        assert!(matches!(
            signing_forced.command,
            Task::SetupSigning { ref name, force: true } if name == "Custom Cert"
        ));
    }

    #[test]
    fn repo_manifest_passes_release_validation() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/manifest.json");
        let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
        validate_manifest(&manifest).unwrap();
        let profiles = manifest["profiles"].as_object().unwrap();
        assert_eq!(profiles.len(), 1);
        assert!(profiles.contains_key("cohere-transcribe-2"));
    }

    #[test]
    fn missing_uv_reports_actionable_install_hint() {
        let error = sync_engine_env_with(
            Path::new("/nonexistent/uv-binary-for-test"),
            Path::new("engine/nemo-engine.py"),
        )
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("brew install uv"), "{message}");
    }

    #[test]
    fn check_and_install_cli_flags_parse_and_enforce_conflicts() {
        let check_default = Cli::try_parse_from(["xtask", "check"]).unwrap();
        assert!(matches!(
            check_default.command,
            Task::Check {
                skip_mlx: false,
                require_mlx: false,
            }
        ));

        let check_skip = Cli::try_parse_from(["xtask", "check", "--skip-mlx"]).unwrap();
        assert!(matches!(
            check_skip.command,
            Task::Check {
                skip_mlx: true,
                require_mlx: false,
            }
        ));

        let check_require = Cli::try_parse_from(["xtask", "check", "--require-mlx"]).unwrap();
        assert!(matches!(
            check_require.command,
            Task::Check {
                skip_mlx: false,
                require_mlx: true,
            }
        ));

        assert!(Cli::try_parse_from(["xtask", "check", "--skip-mlx", "--require-mlx"]).is_err());

        let install_default = Cli::try_parse_from(["xtask", "install"]).unwrap();
        assert!(matches!(
            install_default.command,
            Task::Install {
                destination: None,
                allow_permission_reset: false,
                no_launch: false,
                verify_or_rollback: false,
            }
        ));

        let install_rollback =
            Cli::try_parse_from(["xtask", "install", "--verify-or-rollback"]).unwrap();
        assert!(matches!(
            install_rollback.command,
            Task::Install {
                destination: None,
                allow_permission_reset: false,
                no_launch: false,
                verify_or_rollback: true,
            }
        ));

        assert!(
            Cli::try_parse_from(["xtask", "install", "--verify-or-rollback", "--no-launch"])
                .is_err()
        );
    }

    #[test]
    fn locked_mlx_engine_test_modes_handle_skip_auto_and_require() {
        let root = Path::new("/tmp/repo");

        // --skip-mlx never probes or runs tests.
        let skipped = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Skip,
            true,
            |_| panic!("probe must not run under --skip-mlx"),
            |_, _| panic!("tests must not run under --skip-mlx"),
        )
        .unwrap();
        assert!(matches!(skipped, MlxTestOutcome::Skipped(_)));

        // Non-Apple Silicon warns and skips in Auto mode, fails loudly under --require-mlx.
        let auto_non_arm = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Auto,
            false,
            |_| panic!("probe must not run off Apple Silicon"),
            |_, _| panic!("tests must not run off Apple Silicon"),
        )
        .unwrap();
        assert!(matches!(auto_non_arm, MlxTestOutcome::Skipped(_)));
        assert!(
            run_locked_mlx_engine_tests_with(
                root,
                MlxTestMode::Require,
                false,
                |_| Ok(PathBuf::from("/fake/python")),
                |_, _| Ok(()),
            )
            .is_err()
        );

        // Missing offline MLX venv warns and skips in Auto mode, fails loudly under --require-mlx.
        let auto_no_cache = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Auto,
            true,
            |_| anyhow::bail!("offline cache empty"),
            |_, _| panic!("tests must not run without locked python"),
        )
        .unwrap();
        assert!(matches!(auto_no_cache, MlxTestOutcome::Skipped(_)));

        let require_no_cache = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Require,
            true,
            |_| anyhow::bail!("offline cache empty"),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(format!("{require_no_cache:#}").contains("--require-mlx"));

        // Available locked MLX venv runs tests and propagates real test failures.
        let ran = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Auto,
            true,
            |script| {
                assert_eq!(script, root.join("engine/nemo-engine.py"));
                Ok(PathBuf::from("/fake/mlx-python"))
            },
            |python, tests_dir| {
                assert_eq!(python, Path::new("/fake/mlx-python"));
                assert_eq!(tests_dir, Path::new("engine/tests"));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ran, MlxTestOutcome::Ran);

        let failed_test = run_locked_mlx_engine_tests_with(
            root,
            MlxTestMode::Auto,
            true,
            |_| Ok(PathBuf::from("/fake/mlx-python")),
            |_, _| anyhow::bail!("unit test failed"),
        )
        .unwrap_err();
        assert!(format!("{failed_test:#}").contains("unit test failed"));
    }
}
