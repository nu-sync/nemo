mod privacy;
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
    /// Run formatting, Clippy, Rust tests, and Python unit tests across root and twin workspaces.
    Check,
    /// Build the official release executable (`nemo-twin-daemon`).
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
        Task::Check => check(&root),
        Task::Build => {
            let binary = timed("Build", || build_twin_daemon(&root))?;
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
                package_official_twin(&root, &out, sign_identity.as_deref())
            })?;
            println!("{}", bundled.display());
            Ok(())
        }
        Task::Install {
            destination: requested,
            allow_permission_reset,
            no_launch,
        } => {
            let dest = destination(requested)?;
            install_twin_checkout(&root, dest, allow_permission_reset, !no_launch)
        }
        Task::Upgrade {
            allow_permission_reset,
        } => upgrade::run_upgrade(&root, allow_permission_reset),
        Task::Setup {
            allow_permission_reset,
            no_launch,
        } => {
            sync_twin_engine_env(&root)?;
            let binary = timed("Build", || build_twin_daemon(&root))?;
            run(Command::new(&binary).args(["--official", "model", "download"]))?;
            install_twin_checkout(
                &root,
                destination(None)?,
                allow_permission_reset,
                !no_launch,
            )
        }
        Task::DownloadModel => {
            let binary = timed("Build", || build_twin_daemon(&root))?;
            run(Command::new(binary).args(["--official", "model", "download"]))
        }
        Task::Verify => verify_twin(&root),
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

fn build_twin_binary(root: &Path, package: &str, bin: &str) -> Result<PathBuf> {
    let result = cargo()
        .args([
            "build",
            "--manifest-path",
            &root.join("twin/Cargo.toml").to_string_lossy(),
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

fn build_twin_daemon(root: &Path) -> Result<PathBuf> {
    build_twin_binary(root, "twin-daemon", "nemo-twin-daemon")
}

fn build_twin_packager(root: &Path) -> Result<PathBuf> {
    build_twin_binary(root, "twin-packager", "nemo-twin-packager")
}

fn sync_twin_engine_env(root: &Path) -> Result<()> {
    sync_twin_engine_env_with(Path::new("uv"), &root.join("twin/engine/twin-engine.py"))
}

fn sync_twin_engine_env_with(uv_bin: &Path, script: &Path) -> Result<()> {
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

fn package_official_twin(
    root: &Path,
    output_app: &Path,
    sign_identity: Option<&str>,
) -> Result<PathBuf> {
    let daemon_bin = build_twin_daemon(root)?;
    let packager_bin = build_twin_packager(root)?;
    let version = package_version()?;
    let mut cmd = Command::new(packager_bin);
    cmd.args(["--mode", "official", "--binary"])
        .arg(&daemon_bin)
        .arg("--output")
        .arg(output_app)
        .arg("--repo-root")
        .arg(root)
        .arg("--twin-root")
        .arg(root.join("twin"))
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

fn check(root: &Path) -> Result<()> {
    let temporary = tempfile::tempdir()?;
    // 1. Root workspace (`crates/nemo-build` + `xtask`) and shared Python tooling tests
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
        .env("NEMO_APP_PATH", temporary.path().join("Nemo.app")))?;

    // 2. Promoted official Twin workspace (`twin/`)
    let twin_manifest = root.join("twin/Cargo.toml");
    run(cargo().args([
        "fmt",
        "--manifest-path",
        &twin_manifest.to_string_lossy(),
        "--all",
        "--check",
    ]))?;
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
        "twin/tests",
    ]))?;
    run(Command::new("uv").args([
        "run",
        "--no-project",
        "--python",
        ">=3.11",
        "python",
        "-B",
        "-m",
        "unittest",
        "twin/bench/test_compare_twins.py",
    ]))?;
    run(cargo().args([
        "clippy",
        "--manifest-path",
        &twin_manifest.to_string_lossy(),
        "--workspace",
        "--all-targets",
        "--locked",
        "--",
        "-D",
        "warnings",
    ]))?;
    run(cargo()
        .args([
            "test",
            "--manifest-path",
            &twin_manifest.to_string_lossy(),
            "--workspace",
            "--locked",
        ])
        .env("NEMO_DATA_DIR", temporary.path().join("twin-data"))
        .env("NEMO_TWIN_DATA_DIR", temporary.path().join("twin-data"))
        .env("NEMO_APP_PATH", temporary.path().join("TwinNemo.app")))
}

fn destination(requested: Option<PathBuf>) -> Result<PathBuf> {
    Ok(requested
        .or_else(|| env::var_os("NEMO_APP_PATH").map(PathBuf::from))
        .unwrap_or(
            PathBuf::from(env::var_os("HOME").context("HOME is not set")?)
                .join("Applications/Nemo.app"),
        ))
}

fn install_twin_checkout(
    root: &Path,
    destination: PathBuf,
    allow_permission_reset: bool,
    launch: bool,
) -> Result<()> {
    sync_twin_engine_env(root)?;
    let sign_identity = env::var("NEMO_SIGN_IDENTITY")
        .ok()
        .or(package::signing_identity(&destination)?);
    let staging = tempfile::tempdir()?;
    let staged_app = staging.path().join("Nemo.app");
    let source = timed("Package", || {
        package_official_twin(root, &staged_app, sign_identity.as_deref())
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

fn verify_twin(root: &Path) -> Result<()> {
    check(root)?;
    let binary = timed("Build", || build_twin_daemon(root))?;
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
            .args(["--official", "transcribe"])
            .arg(&wav)
            .env("NEMO_DATA_DIR", temporary.path())
            .env_remove("NEMO_TWIN_DATA_DIR"),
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
        "twin/engine/twin-engine.py.lock",
        "twin/local-only.sb",
        "twin/engine-local-only.sb",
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
        let messages = "not json\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"xtask\"},\"executable\":\"/wrong/xtask\"}\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"nemo-twin-daemon\"},\"executable\":\"/custom target/release/nemo-twin-daemon\"}\n";
        assert_eq!(
            built_executable_named(messages, "nemo-twin-daemon").unwrap(),
            PathBuf::from("/custom target/release/nemo-twin-daemon")
        );
        assert!(
            built_executable_named(
                "{\"reason\":\"build-finished\",\"success\":true}",
                "nemo-twin-daemon"
            )
            .is_err()
        );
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
        let error = sync_twin_engine_env_with(
            Path::new("/nonexistent/uv-binary-for-test"),
            Path::new("twin/engine/twin-engine.py"),
        )
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("brew install uv"), "{message}");
    }
}
