use crate::{config, control, storage};
use anyhow::{Context, Result, bail, ensure};
use nemo_build::{install::verify as verify_app, sha256};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const CACHE_RECIPE: &str = "metal-server-asr-v1";
const PAYLOAD: &[(&str, &[u8])] = &[
    (
        "scripts/nemo-fast.sh",
        include_bytes!("../scripts/nemo-fast.sh"),
    ),
    (
        "scripts/nemo-fast.py",
        include_bytes!("../scripts/nemo-fast.py"),
    ),
    (
        "scripts/nemo-fast.py.lock",
        include_bytes!("../scripts/nemo-fast.py.lock"),
    ),
    (
        "scripts/nemo_fast/__init__.py",
        include_bytes!("../scripts/nemo_fast/__init__.py"),
    ),
    (
        "scripts/nemo_fast/acoustic.py",
        include_bytes!("../scripts/nemo_fast/acoustic.py"),
    ),
    (
        "scripts/nemo_fast/audio.py",
        include_bytes!("../scripts/nemo_fast/audio.py"),
    ),
    (
        "scripts/nemo-capture-fir.c",
        include_bytes!("../scripts/nemo-capture-fir.c"),
    ),
    (
        "scripts/nemo_fast/ending.py",
        include_bytes!("../scripts/nemo_fast/ending.py"),
    ),
    (
        "scripts/nemo_fast/helper.py",
        include_bytes!("../scripts/nemo_fast/helper.py"),
    ),
    (
        "scripts/nemo_fast/live.py",
        include_bytes!("../scripts/nemo_fast/live.py"),
    ),
    (
        "scripts/nemo_fast/projection.py",
        include_bytes!("../scripts/nemo_fast/projection.py"),
    ),
    (
        "scripts/nemo_fast/projection-verifier.bin",
        include_bytes!("../scripts/nemo_fast/projection-verifier.bin"),
    ),
    (
        "scripts/nemo_fast/rolling.py",
        include_bytes!("../scripts/nemo_fast/rolling.py"),
    ),
    (
        "scripts/nemo_fast/scoring.py",
        include_bytes!("../scripts/nemo_fast/scoring.py"),
    ),
    (
        "scripts/nemo_fast/selection.py",
        include_bytes!("../scripts/nemo_fast/selection.py"),
    ),
    (
        "scripts/entitlements.plist",
        include_bytes!("../scripts/entitlements.plist"),
    ),
    (
        "scripts/mlx-serve.py",
        include_bytes!("../scripts/mlx-serve.py"),
    ),
    (
        "scripts/mlx-serve.py.lock",
        include_bytes!("../scripts/mlx-serve.py.lock"),
    ),
    (
        "scripts/mlx-runner.sh",
        include_bytes!("../scripts/mlx-runner.sh"),
    ),
    (
        "scripts/nemo_mtp.py",
        include_bytes!("../scripts/nemo_mtp.py"),
    ),
    (
        "scripts/nemo_mlx_audio.py",
        include_bytes!("../scripts/nemo_mlx_audio.py"),
    ),
    (
        "scripts/nemo_native_verifier.py",
        include_bytes!("../scripts/nemo_native_verifier.py"),
    ),
    (
        "scripts/nemo_verifier_capture.py",
        include_bytes!("../scripts/nemo_verifier_capture.py"),
    ),
    (
        "scripts/nemo_registers.py",
        include_bytes!("../scripts/nemo_registers.py"),
    ),
    (
        "scripts/nemo_prefix.py",
        include_bytes!("../scripts/nemo_prefix.py"),
    ),
    (
        "scripts/nemo_prefix_storage.py",
        include_bytes!("../scripts/nemo_prefix_storage.py"),
    ),
    (
        "scripts/nemo_prepare_prompt_banks.py",
        include_bytes!("../scripts/nemo_prepare_prompt_banks.py"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE-APACHE",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE-APACHE"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE-EXPM1F",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE-EXPM1F"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE-FUNCTIONAL-ALGORITHMS",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE-FUNCTIONAL-ALGORITHMS"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE-PYTORCH-FLOAT8",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE-PYTORCH-FLOAT8"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/LICENSE-PYTORCH-METAL",
        include_bytes!("../scripts/rust-continuation/mamba-dt/LICENSE-PYTORCH-METAL"),
    ),
    (
        "scripts/rust-continuation/mamba-dt/README.md",
        include_bytes!("../scripts/rust-continuation/mamba-dt/README.md"),
    ),
    ("LICENSE", include_bytes!("../LICENSE")),
    ("models/LICENSE", include_bytes!("../models/LICENSE")),
    (
        "models/manifest.json",
        include_bytes!("../models/manifest.json"),
    ),
    (
        "assets/sounds/Handy-MIT.txt",
        include_bytes!("../assets/sounds/Handy-MIT.txt"),
    ),
];

pub fn bundled() -> bool {
    std::env::current_exe().is_ok_and(|path| bundled_executable(&path))
}

fn bundled_executable(path: &Path) -> bool {
    path.file_name() == Some(OsStr::new("nemo"))
        && path.parent().and_then(Path::file_name) == Some(OsStr::new("MacOS"))
        && path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            == Some(OsStr::new("Contents"))
        && path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .and_then(Path::extension)
            == Some(OsStr::new("app"))
}

struct Paths {
    data: PathBuf,
    app: PathBuf,
    cache: PathBuf,
}

impl Paths {
    fn new(data: PathBuf, app: PathBuf) -> Result<Self> {
        ensure!(data.is_absolute(), "NEMO_DATA_DIR must be an absolute path");
        ensure!(
            app.is_absolute() && app.extension() == Some(OsStr::new("app")),
            "NEMO_APP_PATH must be an absolute path ending in .app"
        );
        ensure!(!app.is_symlink(), "The app destination cannot be a symlink");
        let build = format!(
            "{:x}",
            Sha256::digest(format!("{}:{CACHE_RECIPE}", nemo_build::native::REVISION))
        );
        let cache = data.join("runtime-builds").join(&build[..16]);
        Ok(Self { data, app, cache })
    }

    fn current() -> Result<Self> {
        let app = match std::env::var_os("NEMO_APP_PATH") {
            Some(path) => path.into(),
            None => PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?)
                .join("Applications/Nemo.app"),
        };
        Self::new(config::data_dir(), app)
    }
}

#[derive(Deserialize)]
struct Receipt {
    source_sha256: String,
    version: String,
}

fn receipt_matches(bytes: &[u8], source_sha256: &str) -> bool {
    serde_json::from_slice::<Receipt>(bytes).is_ok_and(|receipt| {
        receipt.source_sha256 == source_sha256 && receipt.version == env!("CARGO_PKG_VERSION")
    })
}

#[derive(Clone, Default)]
struct Runner {
    canceled: Arc<AtomicBool>,
    group: Arc<Mutex<Option<u32>>>,
}

impl Runner {
    fn with_signals() -> Result<Self> {
        let runner = Self::default();
        let stopping = runner.clone();
        ctrlc::set_handler(move || stopping.cancel())?;
        Ok(runner)
    }

    fn cancel(&self) {
        self.canceled.store(true, Ordering::Release);
        if let Some(group) = *self.group.lock().unwrap() {
            unsafe { libc::kill(-(group as i32), libc::SIGINT) };
        }
    }

    fn run(&self, command: &mut Command, step: &str) -> Result<()> {
        let mut group = self.group.lock().unwrap();
        ensure!(!self.canceled.load(Ordering::Acquire), "Canceled");
        let child = command
            .process_group(0)
            .stdin(Stdio::null())
            .spawn()
            .with_context(|| format!("Cannot start {step}"))?;
        *group = Some(child.id());
        drop(group);
        let mut running = Running {
            child,
            group: &self.group,
        };
        let mut canceled_at = None;
        loop {
            let mut group = self.group.lock().unwrap();
            if let Some(status) = running.child.try_wait()? {
                if !status.success() || self.canceled.load(Ordering::Acquire) {
                    unsafe { libc::kill(-(running.child.id() as i32), libc::SIGKILL) };
                }
                *group = None;
                ensure!(!self.canceled.load(Ordering::Acquire), "Canceled");
                ensure!(
                    status.success(),
                    "{step} failed ({status}); run nemo again to retry"
                );
                return Ok(());
            }
            if self.canceled.load(Ordering::Acquire) {
                let started = canceled_at.get_or_insert_with(Instant::now);
                if started.elapsed() >= Duration::from_secs(2) {
                    unsafe { libc::kill(-(running.child.id() as i32), libc::SIGKILL) };
                }
            }
            drop(group);
            thread::sleep(Duration::from_millis(50));
        }
    }
}

struct Running<'a> {
    child: Child,
    group: &'a Mutex<Option<u32>>,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        let mut group = self.group.lock().unwrap();
        if *group == Some(self.child.id()) {
            unsafe { libc::kill(-(self.child.id() as i32), libc::SIGKILL) };
            *group = None;
        }
        drop(group);
        let _ = self.child.wait();
    }
}

fn write_payload(root: &Path) -> Result<()> {
    for (name, bytes) in PAYLOAD {
        storage::atomic_write(&root.join(name), bytes)?;
    }
    Ok(())
}

struct Setup {
    paths: Paths,
    runner: Runner,
    _lock: storage::Lock,
}

impl Setup {
    fn new() -> Result<Self> {
        let paths = Paths::current()?;
        let lock = storage::Lock::acquire(&paths.data.join("bootstrap.lock"))?;
        Ok(Self {
            paths,
            runner: Runner::with_signals()?,
            _lock: lock,
        })
    }

    fn install(&self, allow_permission_reset: bool, confirm_launch: bool) -> Result<PathBuf> {
        let executable = std::env::current_exe()?;
        let source = sha256(&executable)?;
        if self.paths.app.exists() {
            verify_app(&self.paths.app)
                .context("The existing Nemo app did not pass verification")?;
            if fs::read(
                self.paths
                    .app
                    .join("Contents/Resources/install-receipt.json"),
            )
            .is_ok_and(|bytes| receipt_matches(&bytes, &source))
                && match std::env::var("NEMO_SIGN_IDENTITY") {
                    Ok(requested) => {
                        nemo_build::package::signer_matches(&self.paths.app, &requested)?
                    }
                    Err(_) => true,
                }
            {
                return Ok(self.paths.app.clone());
            }
        }
        eprintln!("Preparing Nemo.app. The native speech runtime is built once and cached.");
        write_payload(&self.paths.cache)?;
        let mut prepare = Command::new(&executable);
        prepare
            .arg("prepare-app")
            .arg("--root")
            .arg(&self.paths.cache)
            .arg("--binary")
            .arg(&executable)
            .arg("--destination")
            .arg(&self.paths.app);
        if allow_permission_reset {
            prepare.arg("--allow-permission-reset");
        }
        if confirm_launch {
            prepare.arg("--confirm-launch");
        }
        self.runner.run(&mut prepare, "native app preparation")?;
        Ok(self.paths.app.clone())
    }
}

pub fn prepare(
    root: PathBuf,
    binary: PathBuf,
    destination: PathBuf,
    allow_permission_reset: bool,
    confirm_launch: bool,
) -> Result<()> {
    nemo_build::native::prepare_tools()?;
    let native_dir = nemo_build::native::build(&root)?;
    let sign_identity = match std::env::var("NEMO_SIGN_IDENTITY") {
        Ok(identity) => Some(identity),
        Err(_) => nemo_build::package::signing_identity(&destination)?,
    };
    let output = root.join("candidate/Nemo.app");
    nemo_build::package::build(&nemo_build::package::Options {
        root,
        binary,
        native_dir,
        output: output.clone(),
        version: env!("CARGO_PKG_VERSION").into(),
        sign_identity,
    })?;
    nemo_build::install::install_with(
        &nemo_build::install::Options {
            source: output,
            destination,
            allow_permission_reset,
            launch: false,
        },
        |app| {
            if confirm_launch {
                confirm_installed_app(app)?;
            }
            Ok(())
        },
    )?;
    Ok(())
}

pub fn install(allow_permission_reset: bool) -> Result<PathBuf> {
    ensure_cargo_launcher(&std::env::current_exe()?)?;
    Setup::new()?.install(allow_permission_reset, false)
}

pub fn install_bundle(
    source: &Path,
    allow_permission_reset: bool,
    repair_on_launch: bool,
) -> Result<()> {
    let executable = std::env::current_exe()?;
    let destination = if bundled_executable(&executable) {
        executable.ancestors().nth(3).unwrap().to_owned()
    } else {
        Paths::current()?.app
    };
    let data = config::data_dir();
    ensure!(data.is_absolute(), "NEMO_DATA_DIR must be an absolute path");
    let failure_notice = data.join("update-error.txt");
    let backup = nemo_build::install::install_with(
        &nemo_build::install::Options {
            source: source.to_owned(),
            destination: destination.clone(),
            allow_permission_reset,
            launch: false,
        },
        |installed| {
            if repair_on_launch {
                storage::atomic_write(&data.join("setup-after-update"), b"1")?;
            }
            confirm_installed_app(installed).inspect_err(|_| {
                let _ = storage::atomic_write(
                    &failure_notice,
                    b"The replacement did not start. Check the retained backup before retrying.",
                );
            })?;
            Ok(())
        },
    )?;
    println!("Installed and started {}", destination.display());
    nemo_build::install::report_install(&destination, true);
    if let Some(backup) = backup {
        println!("Previous build: {}", backup.display());
    }
    Ok(())
}

fn confirm_installed_app(app: &Path) -> Result<String> {
    nemo_build::install::launch_and_confirm(app, || {
        serde_json::from_str(&control::send("identity")?).map_err(Into::into)
    })
}

fn ensure_cargo_launcher(executable: &Path) -> Result<()> {
    ensure!(
        !bundled_executable(executable),
        "Use the Cargo-installed nemo command to install or update Nemo.app"
    );
    Ok(())
}

#[derive(Deserialize)]
struct Identity {
    pid: u32,
    executable: Option<PathBuf>,
}

fn identity_matches(identity: &Identity, executable: &Path) -> bool {
    identity.pid != 0
        && executable.canonicalize().is_ok_and(|expected| {
            identity
                .executable
                .as_ref()
                .and_then(|path| path.canonicalize().ok())
                .is_some_and(|actual| actual == expected)
        })
}

fn app_running(app: &Path) -> Result<bool> {
    let Ok(response) = control::send("identity") else {
        return Ok(false);
    };
    let identity: Identity = serde_json::from_str(&response)
        .context("The running Nemo instance does not report its executable identity")?;
    Ok(identity_matches(
        &identity,
        &app.join("Contents/MacOS/nemo"),
    ))
}

pub fn launch() -> Result<()> {
    ensure_cargo_launcher(&std::env::current_exe()?)?;
    let setup = Setup::new()?;
    let app = setup.install(false, true)?;
    if control::send("status").is_ok() {
        ensure!(
            app_running(&app)?,
            "Nemo is already running outside this app. Quit that instance before starting Nemo.app"
        );
        println!("Nemo is already running");
        nemo_build::install::report_install(&app, true);
        return Ok(());
    }
    eprintln!("Opening {}", app.display());
    let mut open = Command::new("/usr/bin/open");
    open.arg("-n");
    for name in ["NEMO_DATA_DIR", "NEMO_RUNTIME"] {
        if let Some(value) = std::env::var_os(name) {
            let mut assignment = std::ffi::OsString::from(name);
            assignment.push("=");
            assignment.push(value);
            open.arg("--env").arg(assignment);
        }
    }
    open.arg(&app);
    setup.runner.run(&mut open, "app launch")?;
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        ensure!(!setup.runner.canceled.load(Ordering::Acquire), "Canceled");
        if app_running(&app)? && control::send("status").is_ok() {
            println!("Nemo is running");
            nemo_build::install::report_install(&app, true);
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
    bail!(
        "Nemo did not become ready. See {}",
        setup.paths.data.join("daemon.log").display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_actual_bundle_layout_bypasses_bootstrap() {
        assert!(bundled_executable(Path::new(
            "/Applications/Nemo.app/Contents/MacOS/nemo"
        )));
        for path in [
            "/Users/test/.cargo/bin/nemo",
            "/tmp/Nemo.app/nemo",
            "/tmp/Contents/MacOS/nemo",
            "/tmp/Nemo.app/Contents/MacOS/other",
        ] {
            assert!(!bundled_executable(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn the_bundled_executable_cannot_reinstall_its_signed_bytes() {
        let bundled = Path::new("/Applications/Nemo.app/Contents/MacOS/nemo");
        assert_eq!(
            ensure_cargo_launcher(bundled).unwrap_err().to_string(),
            "Use the Cargo-installed nemo command to install or update Nemo.app"
        );
        assert!(ensure_cargo_launcher(Path::new("/Users/test/.cargo/bin/nemo")).is_ok());
    }

    #[test]
    fn setup_paths_are_absolute_and_keep_isolated_data_separate() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("private-data");
        let app = root.path().join("apps/Nemo.app");
        let paths = Paths::new(data.clone(), app.clone()).unwrap();
        assert_eq!(paths.app, app);
        assert!(paths.cache.starts_with(data.join("runtime-builds")));
        assert!(Paths::new("relative".into(), app.clone()).is_err());
        assert!(Paths::new(data.clone(), "Nemo.app".into()).is_err());
        assert!(Paths::new(data, root.path().join("app")).is_err());
    }

    #[test]
    fn signed_bundle_receipts_match_the_original_cargo_payload() {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "source_sha256": "original bytes", "version": env!("CARGO_PKG_VERSION")
        }))
        .unwrap();
        assert!(receipt_matches(&bytes, "original bytes"));
        assert!(!receipt_matches(&bytes, "different build"));
        assert!(!receipt_matches(b"not a receipt", "original bytes"));
    }

    #[test]
    fn embedded_setup_does_not_need_a_repository_checkout() {
        let root = tempfile::tempdir().unwrap();
        write_payload(root.path()).unwrap();
        write_payload(root.path()).unwrap();
        assert_eq!(
            nemo_build::runtime_sha256(root.path()).unwrap(),
            nemo_build::runtime_sha256(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap()
        );
        for (name, bytes) in PAYLOAD {
            assert_eq!(fs::read(root.path().join(name)).unwrap(), *bytes);
        }
        assert_eq!(
            fs::read(root.path().join("scripts/nemo_mlx_audio.py")).unwrap(),
            include_bytes!("../scripts/nemo_mlx_audio.py").as_slice()
        );
    }

    #[test]
    fn daemon_identity_accepts_path_aliases_but_not_another_executable() {
        let root = tempfile::tempdir().unwrap();
        let real = root.path().join("real/Nemo.app/Contents/MacOS/nemo");
        fs::create_dir_all(real.parent().unwrap()).unwrap();
        fs::write(&real, b"app").unwrap();
        std::os::unix::fs::symlink(root.path().join("real"), root.path().join("alias")).unwrap();
        let aliased = root.path().join("alias/Nemo.app/Contents/MacOS/nemo");
        let mut identity = Identity {
            pid: 123,
            executable: Some(real),
        };
        assert!(identity_matches(&identity, &aliased));
        let other = root.path().join("other-nemo");
        fs::write(&other, b"another app").unwrap();
        identity.executable = Some(other);
        assert!(!identity_matches(&identity, &aliased));
        identity.executable = None;
        assert!(!identity_matches(&identity, &aliased));
    }

    #[test]
    fn cancellation_stops_only_the_owned_command_group() {
        let root = tempfile::tempdir().unwrap();
        let pid_file = root.path().join("child.pid");
        let runner = Runner::default();
        let running = runner.clone();
        let path = pid_file.clone();
        let task = thread::spawn(move || {
            running.run(
                Command::new("/bin/sh")
                    .args([
                        "-c",
                        "sleep 30 & echo $! > \"$1\"; wait",
                        "nemo-bootstrap-test",
                    ])
                    .arg(path),
                "test command",
            )
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut child = None;
        while child.is_none() && Instant::now() < deadline {
            child = fs::read_to_string(&pid_file)
                .ok()
                .and_then(|pid| pid.trim().parse::<u32>().ok());
            if child.is_none() {
                thread::sleep(Duration::from_millis(10));
            }
        }
        runner.cancel();
        assert!(
            task.join()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("Canceled")
        );
        let child = child.expect("child started before cancellation");
        let state = Command::new("/bin/ps")
            .args(["-p", &child.to_string(), "-o", "stat="])
            .output()
            .unwrap();
        let status = String::from_utf8_lossy(&state.stdout);
        assert!(
            status.trim().is_empty() || status.trim().starts_with('Z'),
            "child still running: {status}"
        );
        assert!(runner.group.lock().unwrap().is_none());
    }
}
