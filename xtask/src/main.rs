mod privacy;
mod upgrade;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use nemo_build::{install, native, package};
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
    /// Run formatting, workspace Clippy, and tests across both Nemo and the promoted twin workspace.
    Check,
    /// Build the official release executable (pass --legacy for v1 nemo-dictate).
    Build {
        /// Build the preserved legacy v1 `nemo-dictate` binary instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
    /// Prepare the pinned legacy native speech runtime (v1 rollback only).
    Runtime,
    /// Build a signed Nemo.app bundle without installing it (pass --legacy for v1).
    Package {
        #[arg(long)]
        output: Option<PathBuf>,
        /// Include the legacy WAV demonstration and frame exporter (implies --legacy).
        #[arg(long)]
        preview_tools: bool,
        /// Package the preserved legacy v1 Nemo.app instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
    /// Build and safely update the installed application, then confirm the running build.
    Install {
        #[arg(long)]
        destination: Option<PathBuf>,
        #[arg(long)]
        allow_permission_reset: bool,
        #[arg(long)]
        no_launch: bool,
        /// Install the preserved legacy v1 Nemo.app instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
    /// Fast-forward a clean main checkout, then build, install and check the running app.
    Upgrade {
        /// Permit an identity change that may require new macOS grants.
        #[arg(long)]
        allow_permission_reset: bool,
        /// Upgrade using the preserved legacy v1 Nemo.app instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
    /// Prepare dependencies, download the pinned 4-bit model, and install Nemo.
    Setup {
        #[arg(long)]
        allow_permission_reset: bool,
        #[arg(long)]
        no_launch: bool,
        /// Set up the preserved legacy v1 build instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
    /// Download or resume the pinned model files.
    DownloadModel {
        /// Download legacy v1 GGUF weights instead of the promoted 4-bit checkpoint.
        #[arg(long)]
        legacy: bool,
    },
    /// Run checks and transcribe a generated speech file; no speaker playback or microphone.
    Verify {
        /// Verify the preserved legacy v1 binary instead of the promoted twin.
        #[arg(long)]
        legacy: bool,
    },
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
        Task::Build { legacy } => {
            let binary = if legacy {
                timed("Build (legacy)", build_legacy)?
            } else {
                timed("Build (twin)", || build_twin_daemon(&root))?
            };
            println!("{}", binary.display());
            Ok(())
        }
        Task::Runtime => {
            native::prepare_tools()?;
            println!("{}", timed("Runtime", || native::build(&root))?.display());
            Ok(())
        }
        Task::Package {
            output,
            preview_tools,
            legacy,
        } => {
            let destination = destination(None)?;
            if legacy || preview_tools {
                let binary = timed("Build (legacy)", || build_legacy_with_tools(preview_tools))?;
                let mut options = legacy_package_options(&root, binary, output)?;
                if options.sign_identity.is_none() {
                    options.sign_identity = package::signing_identity(&destination)?;
                }
                println!(
                    "{}",
                    timed("Package (legacy)", || package::build(&options))?.display()
                );
            } else {
                let out = output.unwrap_or_else(|| root.join("dist/Nemo.app"));
                let sign_identity = env::var("NEMO_SIGN_IDENTITY")
                    .ok()
                    .or(package::signing_identity(&destination)?);
                let bundled = timed("Package (twin)", || {
                    package_official_twin(&root, &out, sign_identity.as_deref())
                })?;
                println!("{}", bundled.display());
            }
            Ok(())
        }
        Task::Install {
            destination: requested,
            allow_permission_reset,
            no_launch,
            legacy,
        } => {
            let dest = destination(requested)?;
            if legacy {
                install_legacy_checkout(&root, dest, allow_permission_reset, !no_launch)
            } else {
                install_twin_checkout(&root, dest, allow_permission_reset, !no_launch)
            }
        }
        Task::Upgrade {
            allow_permission_reset,
            legacy,
        } => upgrade::run_upgrade(&root, allow_permission_reset, legacy),
        Task::Setup {
            allow_permission_reset,
            no_launch,
            legacy,
        } => {
            if legacy {
                native::prepare_tools()?;
                timed("Runtime", || native::build(&root))?;
                let binary = timed("Build (legacy)", build_legacy)?;
                let manifest: Value =
                    serde_json::from_slice(&fs::read(root.join("models/manifest.json"))?)?;
                if manifest["files"]
                    .as_array()
                    .context("Model manifest has no files")?
                    .iter()
                    .any(|file| {
                        file["name"]
                            .as_str()
                            .is_some_and(|name| root.join("models").join(name).is_file())
                    })
                {
                    run(Command::new(&binary)
                        .args(["model", "migrate", "--from"])
                        .arg(root.join("models")))?;
                }
                run(Command::new(&binary).args(["model", "download"]))?;
                install_legacy_checkout(
                    &root,
                    destination(None)?,
                    allow_permission_reset,
                    !no_launch,
                )
            } else {
                sync_twin_engine_env(&root)?;
                let binary = timed("Build (twin)", || build_twin_daemon(&root))?;
                run(Command::new(&binary).args(["--official", "model", "download"]))?;
                install_twin_checkout(
                    &root,
                    destination(None)?,
                    allow_permission_reset,
                    !no_launch,
                )
            }
        }
        Task::DownloadModel { legacy } => {
            if legacy {
                run(Command::new(timed("Build (legacy)", build_legacy)?)
                    .args(["model", "download"]))
            } else {
                let binary = timed("Build (twin)", || build_twin_daemon(&root))?;
                run(Command::new(binary).args(["--official", "model", "download"]))
            }
        }
        Task::Verify { legacy } => {
            if legacy {
                verify_legacy(&root)
            } else {
                verify_twin(&root)
            }
        }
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
        .find(|package| package["name"] == "nemo-dictate")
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
        "Twin build ({bin}) failed ({})",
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

fn build_legacy() -> Result<PathBuf> {
    build_legacy_with_tools(false)
}

fn build_legacy_with_tools(preview_tools: bool) -> Result<PathBuf> {
    let mut command = cargo();
    command.arg("build");
    if preview_tools {
        command.args(["--features", "nemo-dictate/preview-tools"]);
    }
    let result = command
        .args([
            "--release",
            "--locked",
            "-p",
            "nemo-dictate",
            "--bin",
            "nemo",
            "--message-format=json-render-diagnostics",
        ])
        .stderr(Stdio::inherit())
        .output()?;
    ensure!(
        result.status.success(),
        "Nemo build failed ({})",
        result.status
    );
    built_executable(&String::from_utf8(result.stdout)?)
}

fn built_executable(messages: &str) -> Result<PathBuf> {
    built_executable_named(messages, "nemo")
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
    // 1. Root workspace (v1 + xtask + nemo-build)
    run(cargo().args(["fmt", "--all", "--check"]))?;
    run(Command::new("uv")
        .args([
            "run",
            "--no-project",
            "--python",
            ">=3.11",
            "python",
            "-m",
            "unittest",
            "discover",
            "-s",
            "scripts/tests",
            "-p",
            "test_frontier_budget*.py",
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
        "scripts/tests",
        "-p",
        "test_nemo_fast.py",
    ]))?;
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
        .env("NEMO_APP_PATH", temporary.path().join("Nemo.app"))
        .env_remove("NEMO_RUNTIME"))?;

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

fn legacy_package_options(
    root: &Path,
    binary: PathBuf,
    requested: Option<PathBuf>,
) -> Result<package::Options> {
    Ok(package::Options {
        root: root.to_path_buf(),
        binary,
        native_dir: root.join("vendor/NeMo-Speech.cpp/build/metal-server/bin"),
        output: requested.unwrap_or_else(|| root.join("dist/Nemo.app")),
        version: package_version()?,
        sign_identity: env::var("NEMO_SIGN_IDENTITY").ok(),
    })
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
    let source = timed("Package (twin)", || {
        package_official_twin(root, &staged_app, sign_identity.as_deref())
    })?;
    let staged_receipt = fs::read(source.join("Contents/Resources/install-receipt.json"))
        .context("Read staged twin install-receipt.json")?;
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
        timed("Install (twin)", || {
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

fn install_legacy_checkout(
    root: &Path,
    destination: PathBuf,
    allow_permission_reset: bool,
    launch: bool,
) -> Result<()> {
    let binary = timed("Build (legacy)", build_legacy)?;
    let mut options = legacy_package_options(root, binary.clone(), None)?;
    if receipt_matches(
        &destination,
        &nemo_build::sha256(&binary)?,
        &nemo_build::runtime_sha256(root)?,
        &options.version,
        &package::bundle_inputs(root, &options.native_dir)?,
    ) && match &options.sign_identity {
        Some(requested) => package::signer_matches(&destination, requested)?,
        None => true,
    } {
        install::verify(&destination)?;
        println!("Installed payload is current: {}", destination.display());
        if launch {
            timed("Startup", || confirm_running(&binary, &destination))?;
        }
    } else {
        if options.sign_identity.is_none() {
            options.sign_identity = package::signing_identity(&destination)?;
        }
        let staging = tempfile::tempdir()?;
        options.output = staging.path().join("Nemo.app");
        let source = timed("Package (legacy)", || package::build(&options))?;
        timed("Install (legacy)", || {
            install::install_with(
                &install::Options {
                    source,
                    destination: destination.clone(),
                    allow_permission_reset,
                    launch: false,
                },
                |_| {
                    if launch {
                        confirm_running(&binary, &destination)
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

fn receipt_matches(app: &Path, hash: &str, runtime: &str, version: &str, inputs: &str) -> bool {
    fs::read(app.join("Contents/Resources/install-receipt.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .is_some_and(|receipt| {
            receipt["source_sha256"] == hash
                && receipt["runtime_sha256"] == runtime
                && receipt["version"] == version
                && receipt["bundle_inputs"] == inputs
        })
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
    let binary = timed("Build (twin)", || build_twin_daemon(root))?;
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
            .env("NEMO_DATA_DIR", temporary.path()),
    )?;
    ensure!(
        words(&transcript) == words(phrase),
        "Transcript mismatch: {transcript}"
    );
    fs::write(root.join("artifacts/sample-transcript.txt"), &transcript)?;
    println!("Verified twin file transcription: {}", transcript.trim());
    Ok(())
}

fn verify_legacy(root: &Path) -> Result<()> {
    check(root)?;
    let binary = timed("Build (legacy)", build_legacy)?;
    let temporary = tempfile::tempdir()?;
    let configuration = output(Command::new(&binary).arg("config"))?;
    fs::write(temporary.path().join("config.toml"), configuration)?;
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
            .arg(wav)
            .env("NEMO_DATA_DIR", temporary.path()),
    )?;
    ensure!(
        words(&transcript) == words(phrase),
        "Transcript mismatch: {transcript}"
    );
    fs::create_dir_all(root.join("artifacts"))?;
    fs::write(root.join("artifacts/sample-transcript.txt"), &transcript)?;
    println!("Verified file transcription: {}", transcript.trim());
    run(cargo().env("NEMO_DATA_DIR", temporary.path()).args([
        "test",
        "--release",
        "--locked",
        "-p",
        "nemo-dictate",
        "real_model_transcribes_repeated_audio",
        "--",
        "--ignored",
        "--nocapture",
    ]))
}

fn words(text: &str) -> Vec<String> {
    text.split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn release_check(root: &Path) -> Result<()> {
    for required in [
        "LICENSE",
        "README.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "docs/releasing.md",
        "models/LICENSE",
        "assets/sounds/Handy-MIT.txt",
        "twin/engine/twin-engine.py.lock",
        "twin/local-only.sb",
    ] {
        ensure!(
            root.join(required).is_file(),
            "Release document missing: {required}"
        );
    }
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("models/manifest.json"))?)?;
    ensure!(
        manifest["revision"]
            .as_str()
            .is_some_and(|revision| revision.len() == 40),
        "Model revision must be pinned"
    );
    for file in manifest["files"]
        .as_array()
        .context("Manifest files missing")?
    {
        ensure!(
            file["sha256"]
                .as_str()
                .is_some_and(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())),
            "Model SHA-256 must be pinned"
        );
    }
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
        let messages = "not json\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"xtask\"},\"executable\":\"/wrong/xtask\"}\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"nemo\"},\"executable\":\"/custom target/release/nemo\"}\n{\"reason\":\"compiler-artifact\",\"target\":{\"name\":\"nemo-twin-daemon\"},\"executable\":\"/custom target/release/nemo-twin-daemon\"}\n";
        assert_eq!(
            built_executable(messages).unwrap(),
            PathBuf::from("/custom target/release/nemo")
        );
        assert_eq!(
            built_executable_named(messages, "nemo-twin-daemon").unwrap(),
            PathBuf::from("/custom target/release/nemo-twin-daemon")
        );
        assert!(built_executable("{\"reason\":\"build-finished\",\"success\":true}").is_err());
    }

    #[test]
    fn installed_receipt_matches_only_the_same_payload_and_version() {
        let temporary = tempfile::tempdir().unwrap();
        let receipt = temporary
            .path()
            .join("Contents/Resources/install-receipt.json");
        fs::create_dir_all(receipt.parent().unwrap()).unwrap();
        fs::write(
            receipt,
            "{\"source_sha256\":\"new-binary\",\"runtime_sha256\":\"new-runtime\",\"version\":\"0.2.0\",\"bundle_inputs\":\"native+assets\"}",
        )
        .unwrap();
        assert!(receipt_matches(
            temporary.path(),
            "new-binary",
            "new-runtime",
            "0.2.0",
            "native+assets"
        ));
        assert!(!receipt_matches(
            temporary.path(),
            "new-binary",
            "new-runtime",
            "0.2.0",
            "changed native library"
        ));
        assert!(!receipt_matches(
            temporary.path(),
            "old-binary",
            "new-runtime",
            "0.2.0",
            "native+assets"
        ));
        assert!(!receipt_matches(
            temporary.path(),
            "new-binary",
            "old-runtime",
            "0.2.0",
            "native+assets"
        ));
        assert!(!receipt_matches(
            temporary.path(),
            "new-binary",
            "new-runtime",
            "0.1.0",
            "native+assets"
        ));
    }

    #[test]
    fn setup_accepts_permission_reset_and_no_launch_flags() {
        let parsed =
            Cli::try_parse_from(["xtask", "setup", "--allow-permission-reset", "--no-launch"])
                .unwrap();
        assert!(matches!(
            parsed.command,
            Task::Setup {
                allow_permission_reset: true,
                no_launch: true,
                legacy: false,
            }
        ));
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
