use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    fs::{self, OpenOptions},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

pub struct Options {
    pub source: PathBuf,
    pub destination: PathBuf,
    pub allow_permission_reset: bool,
    pub launch: bool,
}

#[derive(Debug)]
pub struct SigningIdentityChanged;

impl std::fmt::Display for SigningIdentityChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("The update changes code identity and may reset macOS permissions. Use a stable signing identity or explicitly allow a permission reset. The installed app is unchanged")
    }
}

impl std::error::Error for SigningIdentityChanged {}

const BUNDLE_ID: &str = "computer.nemo.dictate";

type Executor<'a> = dyn Fn(&mut Command) -> Result<String> + 'a;
type AccessibilityResetter<'a> = dyn Fn(&str) -> Result<()> + 'a;

pub fn verify(app: &Path) -> Result<()> {
    verify_with(app, &crate::run)
}

fn verify_with(app: &Path, execute: &Executor<'_>) -> Result<()> {
    let info = plist::Value::from_file(app.join("Contents/Info.plist"))?;
    ensure!(
        info.as_dictionary()
            .and_then(|info| info.get("CFBundleIdentifier"))
            .and_then(plist::Value::as_string)
            == Some("computer.nemo.dictate"),
        "Refusing an unrelated application: {}",
        app.display()
    );
    ensure!(
        app.join("Contents/MacOS/nemo").is_file(),
        "Application executable is missing: {}",
        app.display()
    );
    execute(
        Command::new("/usr/bin/codesign")
            .args(["--verify", "--deep", "--strict"])
            .arg(app),
    )?;
    Ok(())
}

pub fn open(app: &Path) -> Result<()> {
    open_with(app, &crate::run)
}

fn open_with(app: &Path, execute: &Executor<'_>) -> Result<()> {
    let mut command = Command::new("/usr/bin/open");
    command.arg("-g");
    let overrides: Vec<_> = ["NEMO_DATA_DIR", "NEMO_MODEL_DIR"]
        .into_iter()
        .filter_map(|name| {
            std::env::var_os(name).map(|value| {
                let mut assignment = std::ffi::OsString::from(name);
                assignment.push("=");
                assignment.push(value);
                assignment
            })
        })
        .collect();
    if !overrides.is_empty() {
        command.arg("-n");
        for value in overrides {
            command.arg("--env").arg(value);
        }
    }
    execute(command.arg(app))?;
    Ok(())
}

/// Launch the installed bundle and require an identity reply from that exact build.
pub fn launch_and_confirm(app: &Path, query: impl Fn() -> Result<Value>) -> Result<String> {
    let executable = app.join("Contents/MacOS/nemo").canonicalize()?;
    let expected = crate::sha256(&executable)?;
    if let Ok(identity) = query() {
        validate_identity(&identity, &executable, &expected)?;
        return Ok(expected);
    }
    let before = running_pids(&executable)?;
    ensure!(
        before.is_empty(),
        "Installed Nemo is running but unresponsive; finish or quit it before retrying"
    );
    open(app)?;
    let result = (|| {
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Ok(identity) = query() {
                validate_identity(&identity, &executable, &expected)?;
                return Ok(expected.clone());
            }
            thread::sleep(Duration::from_millis(100));
        }
        bail!("Installed Nemo did not become ready within 15 seconds")
    })();
    if result.is_err() {
        stop_started_app(&executable)?;
    }
    result
}

/// Run only after the replacement transaction has succeeded. Missing grants or
/// a failed readiness query should never roll back a verified, running build.
pub fn report_install(app: &Path, launched: bool) {
    let mut command = Command::new(app.join("Contents/MacOS/nemo"));
    command.arg("upgrade-status");
    if !launched {
        command.arg("--deferred");
    }
    match crate::run(&mut command) {
        Ok(report) => print!("{report}"),
        Err(error) => eprintln!(
            "Installed. Readiness unverified. Open Setup & Repair to check permissions. {error:#}"
        ),
    }
}

pub fn validate_identity(identity: &Value, executable: &Path, expected: &str) -> Result<()> {
    ensure!(
        identity["pid"].as_u64().is_some_and(|pid| pid > 0),
        "Daemon identity has no process ID"
    );
    ensure!(
        identity["sha256"] == expected,
        "The responding daemon does not match the installed build"
    );
    let reported = identity["executable"]
        .as_str()
        .context("Daemon identity has no executable")?;
    ensure!(
        Path::new(reported).canonicalize()? == executable,
        "A daemon outside the installed app is responding"
    );
    Ok(())
}

fn running_pids(executable: &Path) -> Result<Vec<u32>> {
    let processes = crate::run(Command::new("/bin/ps").args(["-A", "-o", "pid=,comm="]))?;
    Ok(processes
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let (pid, name) = line.split_once(char::is_whitespace)?;
            let pid = pid.parse::<u32>().ok()?;
            (pid != std::process::id() && same_path(Path::new(name.trim()), executable))
                .then_some(pid)
        })
        .collect())
}

fn stop_started_app(executable: &Path) -> Result<()> {
    let owned = running_pids(executable)?;
    for pid in &owned {
        crate::run(Command::new("/bin/kill").args(["-TERM", &pid.to_string()]))?;
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let remaining: Vec<_> = running_pids(executable)?
            .into_iter()
            .filter(|pid| owned.contains(pid))
            .collect();
        if remaining.is_empty() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            for pid in remaining {
                crate::run(Command::new("/bin/kill").args(["-KILL", &pid.to_string()]))?;
            }
            let killed_deadline = Instant::now() + Duration::from_secs(2);
            while running_pids(executable)?
                .iter()
                .any(|pid| owned.contains(pid))
            {
                ensure!(
                    Instant::now() < killed_deadline,
                    "Candidate process did not exit; restore the retained backup after stopping it"
                );
                thread::sleep(Duration::from_millis(50));
            }
            return Ok(());
        }
        thread::sleep(Duration::from_millis(50));
    }
}

pub fn same_identity(existing: &Path, candidate: &Path) -> Result<bool> {
    same_identity_with(existing, candidate, &crate::run)
}

fn same_identity_with(existing: &Path, candidate: &Path, execute: &Executor<'_>) -> Result<bool> {
    for (app, requirement_app) in [(candidate, existing), (existing, candidate)] {
        let result = Command::new("/usr/bin/codesign")
            .args(["-d", "-r-"])
            .arg(requirement_app)
            .output()?;
        ensure!(
            result.status.success(),
            "Cannot read code identity: {}",
            requirement_app.display()
        );
        let details = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        let requirement = details
            .lines()
            .find_map(|line| line.trim_start_matches("# ").strip_prefix("designated => "))
            .context("Cannot read designated requirement")?;
        if execute(
            Command::new("/usr/bin/codesign")
                .args(["--verify", "--strict", "-R"])
                .arg(format!("={requirement}"))
                .arg(app),
        )
        .is_err()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn running(app: &Path, execute: &Executor<'_>) -> Result<bool> {
    let executable = app.join("Contents/MacOS/nemo");
    let processes = execute(Command::new("/bin/ps").args(["-A", "-o", "pid=,comm="]))?;
    Ok(processes.lines().any(|line| {
        line.trim()
            .split_once(char::is_whitespace)
            .is_some_and(|(pid, path)| {
                pid.parse::<u32>().ok() != Some(std::process::id())
                    && same_path(Path::new(path.trim()), &executable)
            })
    }))
}

fn same_path(reported: &Path, expected: &Path) -> bool {
    reported == expected
        || (reported.is_absolute()
            && reported.file_name() == expected.file_name()
            && reported
                .canonicalize()
                .ok()
                .zip(expected.canonicalize().ok())
                .is_some_and(|(actual, expected)| actual == expected))
}

fn stop_idle(destination: &Path, execute: &Executor<'_>) -> Result<bool> {
    if !running(destination, execute)? {
        return Ok(false);
    }
    let executable = destination.join("Contents/MacOS/nemo");
    let reply = execute(Command::new(&executable).arg("identity"))
        .context("Cannot identify the running app. Quit the older Nemo when idle and retry.")?;
    let identity = serde_json::from_str(&reply).context("Unexpected running app identity")?;
    validate_identity(
        &identity,
        &executable.canonicalize()?,
        &crate::sha256(&executable)?,
    )
    .context("Cannot safely stop this app using the selected data directory")?;
    let state = execute(Command::new(&executable).arg("status"))?;
    ensure!(
        !matches!(
            state.trim(),
            "Recording"
                | "Opening microphone"
                | "Transcribing"
                | "Loading model"
                | "Downloading model"
                | "Canceling"
                | "Canceling microphone request"
        ),
        "Nemo is busy ({}). Finish or cancel before upgrading",
        state.trim()
    );
    ensure!(
        execute(Command::new(&executable).args(["quit", "--if-idle"]))?.trim() == "accepted",
        "Nemo refused a safe quit. Finish the operation or quit the older app manually before upgrading"
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while running(destination, execute)? {
        ensure!(
            Instant::now() < deadline,
            "Nemo did not exit. The installed app has not been replaced"
        );
        thread::sleep(Duration::from_millis(50));
    }
    Ok(true)
}

struct InstallLock(std::fs::File);
impl Drop for InstallLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

// Both paths are on the destination volume. macOS exchanges the directory entries in
// one operation, so an interruption cannot leave the installed app path empty.
fn swap_bundles(left: &Path, right: &Path) -> Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let left = CString::new(left.as_os_str().as_bytes())?;
    let right = CString::new(right.as_os_str().as_bytes())?;
    if unsafe { libc::renamex_np(left.as_ptr(), right.as_ptr(), libc::RENAME_SWAP) } != 0 {
        return Err(std::io::Error::last_os_error())
            .context("Cannot atomically exchange Nemo bundles");
    }
    Ok(())
}

fn reset_stale_accessibility(bundle_id: &str, execute: &Executor<'_>) -> Result<()> {
    execute(Command::new("/usr/bin/tccutil").args(["reset", "Accessibility", bundle_id]))?;
    Ok(())
}

fn is_standard_applications_bundle(destination: &Path) -> bool {
    let Some(parent) = destination.parent() else {
        return false;
    };
    let parent_canon = parent
        .canonicalize()
        .unwrap_or_else(|_| parent.to_path_buf());
    if parent == Path::new("/Applications") || parent_canon == Path::new("/Applications") {
        return true;
    }
    if let Some(home) = std::env::var_os("HOME") {
        let user_apps = PathBuf::from(home).join("Applications");
        let user_apps_canon = user_apps
            .canonicalize()
            .unwrap_or_else(|_| user_apps.clone());
        if parent == user_apps || parent_canon == user_apps_canon {
            return true;
        }
    }
    false
}

pub fn install(options: &Options) -> Result<Option<PathBuf>> {
    install_with(options, |_| Ok(()))
}

pub fn install_with(
    options: &Options,
    confirm: impl FnOnce(&Path) -> Result<()>,
) -> Result<Option<PathBuf>> {
    let destination = std::path::absolute(&options.destination)?;
    install_execute(
        options,
        &crate::run,
        &|bundle_id| {
            if is_standard_applications_bundle(&destination) {
                reset_stale_accessibility(bundle_id, &crate::run)
            } else {
                Ok(())
            }
        },
        confirm,
    )
}

fn install_execute(
    options: &Options,
    execute: &Executor<'_>,
    reset_tcc: &AccessibilityResetter<'_>,
    confirm: impl FnOnce(&Path) -> Result<()>,
) -> Result<Option<PathBuf>> {
    let source = std::path::absolute(&options.source)?;
    let destination = std::path::absolute(&options.destination)?;
    ensure!(
        destination
            .extension()
            .is_some_and(|extension| extension == "app"),
        "Destination must end in .app"
    );
    ensure!(
        !destination.is_symlink(),
        "Destination cannot be an application symlink"
    );
    ensure!(
        source != destination
            && (!destination.exists() || source.canonicalize()? != destination.canonicalize()?),
        "Source and destination must differ"
    );
    verify_with(&source, execute)?;
    let parent = destination.parent().context("Destination has no parent")?;
    fs::create_dir_all(parent)?;
    let stem = destination
        .file_stem()
        .context("Destination has no name")?
        .to_string_lossy();
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(parent.join(format!(".{stem}.install.lock")))?;
    ensure!(
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0,
        "Another installer is using this destination"
    );
    let _lock = InstallLock(lock);
    if destination.exists() {
        verify_with(&destination, execute)?;
    }
    let temporary = tempfile::Builder::new()
        .prefix(&format!(".{stem}.install-"))
        .tempdir_in(parent)?;
    let staged = temporary.path().join(destination.file_name().unwrap());
    execute(Command::new("/usr/bin/ditto").arg(&source).arg(&staged))?;
    verify_with(&staged, execute)?;
    let identity_changed = if destination.exists() {
        !same_identity_with(&destination, &staged, execute)?
    } else {
        false
    };
    if identity_changed && !options.allow_permission_reset {
        return Err(SigningIdentityChanged.into());
    }
    let backup = if destination.exists() {
        let backups = parent.join(format!(".{stem}.backups"));
        fs::create_dir_all(&backups)?;
        let reserved = tempfile::Builder::new()
            .prefix("build-")
            .suffix(".app")
            .tempdir_in(backups)?;
        let path = reserved.path().to_owned();
        reserved.close()?;
        Some(path)
    } else {
        None
    };
    let was_running = stop_idle(&destination, execute)?;
    let mut published = false;
    let result = (|| {
        if let Some(backup) = &backup {
            fs::rename(&staged, backup)?;
            swap_bundles(backup, &destination)?;
        } else {
            fs::rename(&staged, &destination)?;
        }
        published = true;
        verify_with(&destination, execute)?;
        if identity_changed && options.allow_permission_reset {
            match reset_tcc(BUNDLE_ID) {
                Ok(()) => {
                    eprintln!(
                        "Cleared stale Accessibility entry for {BUNDLE_ID} after signing identity change. Re-enable Nemo in System Settings -> Privacy & Security -> Accessibility."
                    );
                }
                Err(err) => {
                    eprintln!(
                        "Warning: could not clear stale Accessibility entry for {BUNDLE_ID}: {err:#}. If auto-paste does not respond, click Reset & Open Accessibility in Setup & Repair."
                    );
                }
            }
        }
        if was_running && options.launch {
            open_with(&destination, execute)?;
        }
        confirm(&destination)?;
        Ok(())
    })();
    if let Err(error) = result {
        let rollback = (|| -> Result<()> {
            if let Some(backup) = &backup {
                if published {
                    swap_bundles(backup, &destination)?;
                }
                // Move the rejected candidate under the temporary directory for cleanup.
                if backup.exists() {
                    fs::rename(backup, temporary.path().join("failed.app"))?;
                }
            } else if published {
                fs::rename(&destination, temporary.path().join("failed.app"))?;
            }
            if was_running && destination.exists() {
                open_with(&destination, execute)?;
            }
            Ok(())
        })();
        rollback.with_context(|| {
            format!("Installation failed ({error:#}); automatic rollback also failed")
        })?;
        return Err(error);
    }
    Ok(backup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn app(path: &Path, version: &str, identifier: &str) {
        fs::create_dir_all(path.join("Contents/MacOS")).unwrap();
        fs::copy("/usr/bin/true", path.join("Contents/MacOS/nemo")).unwrap();
        let mut info = plist::Dictionary::new();
        for (key, value) in [
            ("CFBundleIdentifier", identifier),
            ("CFBundleExecutable", "nemo"),
            ("CFBundleVersion", version),
        ] {
            info.insert(key.into(), plist::Value::String(value.into()));
        }
        plist::Value::Dictionary(info)
            .to_file_xml(path.join("Contents/Info.plist"))
            .unwrap();
        crate::run(
            Command::new("/usr/bin/codesign")
                .args(["--force", "--sign", "-"])
                .arg(path),
        )
        .unwrap();
    }
    fn version(path: &Path) -> String {
        plist::Value::from_file(path.join("Contents/Info.plist"))
            .unwrap()
            .as_dictionary()
            .unwrap()["CFBundleVersion"]
            .as_string()
            .unwrap()
            .into()
    }
    fn options(root: &Path) -> Options {
        Options {
            source: root.join("source/Nemo.app"),
            destination: root.join("installed/Nemo.app"),
            allow_permission_reset: true,
            launch: false,
        }
    }

    #[test]
    fn fresh_install_retains_the_source_and_upgrades_retain_a_verified_backup() {
        let root = tempfile::tempdir().unwrap();
        let mut options = options(root.path());
        app(&options.source, "1", "computer.nemo.dictate");
        assert!(install(&options).unwrap().is_none());
        assert_eq!(version(&options.destination), "1");
        assert_eq!(version(&options.source), "1");
        options.allow_permission_reset = false;
        let backup = install(&options).unwrap().unwrap();
        assert_eq!(version(&backup), "1");
        assert!(same_identity(&options.source, &options.destination).unwrap());
        verify(&backup).unwrap();
    }

    #[test]
    fn changed_identity_and_unrelated_app_fail_before_quitting() {
        let root = tempfile::tempdir().unwrap();
        let mut options = options(root.path());
        app(&options.source, "2", "computer.nemo.dictate");
        app(&options.destination, "1", "computer.nemo.dictate");
        options.allow_permission_reset = false;
        assert!(
            install(&options)
                .unwrap_err()
                .to_string()
                .contains("code identity")
        );
        assert_eq!(version(&options.destination), "1");
        options.allow_permission_reset = true;
        fs::remove_dir_all(&options.destination).unwrap();
        app(&options.destination, "1", "example.unrelated");
        assert!(
            install(&options)
                .unwrap_err()
                .to_string()
                .contains("unrelated")
        );
        assert_eq!(version(&options.destination), "1");
    }

    #[test]
    fn failed_build_confirmation_restores_the_previous_bundle() {
        let root = tempfile::tempdir().unwrap();
        let options = options(root.path());
        app(&options.source, "2", "computer.nemo.dictate");
        app(&options.destination, "1", "computer.nemo.dictate");
        let error = install_with(&options, |installed| {
            assert_eq!(version(installed), "2");
            anyhow::bail!("running build does not match");
        })
        .unwrap_err();
        assert!(error.to_string().contains("does not match"));
        assert_eq!(version(&options.destination), "1");
        verify(&options.destination).unwrap();
    }

    #[test]
    fn interruption_during_confirmation_retains_both_verified_bundles() {
        const FIXTURE: &str = "NEMO_TEST_INTERRUPTED_INSTALL";
        if let Some(root) = std::env::var_os(FIXTURE) {
            install_with(&options(Path::new(&root)), |_| std::process::exit(77)).unwrap();
            panic!("Confirmation callback did not run");
        }
        let root = tempfile::tempdir().unwrap();
        let fixture = options(root.path());
        app(&fixture.source, "2", "computer.nemo.dictate");
        app(&fixture.destination, "1", "computer.nemo.dictate");
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "install::tests::interruption_during_confirmation_retains_both_verified_bundles",
            ])
            .env(FIXTURE, root.path())
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(77));
        assert_eq!(version(&fixture.destination), "2");
        verify(&fixture.destination).unwrap();
        let backup = fs::read_dir(fixture.destination.parent().unwrap().join(".Nemo.backups"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert_eq!(version(&backup), "1");
        verify(&backup).unwrap();
    }

    fn running_identity(app: &Path) -> Result<String> {
        let executable = app.join("Contents/MacOS/nemo");
        Ok(
            serde_json::json!({"pid":123, "executable":executable.canonicalize()?,
            "sha256":crate::sha256(&executable)?})
            .to_string(),
        )
    }

    #[test]
    fn mismatched_control_socket_cannot_stop_another_app() {
        let root = tempfile::tempdir().unwrap();
        let opts = options(root.path());
        app(&opts.destination, "1", "computer.nemo.dictate");
        app(&opts.source, "2", "computer.nemo.dictate");
        let execute = |cmd: &mut Command| {
            if cmd.get_program() == "/bin/ps" {
                return Ok(format!(
                    "123 {}",
                    opts.destination.join("Contents/MacOS/nemo").display()
                ));
            }
            assert_eq!(cmd.get_args().next().unwrap(), "identity");
            running_identity(&opts.source)
        };
        assert!(stop_idle(&opts.destination, &execute).is_err());
    }

    #[test]
    fn a_recording_started_after_preflight_prevents_replacement() {
        let root = tempfile::tempdir().unwrap();
        let options = options(root.path());
        app(&options.source, "2", "computer.nemo.dictate");
        app(&options.destination, "1", "computer.nemo.dictate");
        let execute = |command: &mut Command| {
            let args: Vec<_> = command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            if command.get_program() == "/bin/ps" {
                return Ok(format!(
                    "123 {}\n",
                    options.destination.join("Contents/MacOS/nemo").display()
                ));
            }
            if args == ["identity"] {
                return running_identity(&options.destination);
            }
            if args == ["status"] {
                return Ok("Ready".into());
            }
            if args == ["quit", "--if-idle"] {
                anyhow::bail!("Safe quit refused (busy)");
            }
            crate::run(command)
        };
        assert!(
            install_execute(&options, &execute, &|_| Ok(()), |_| Ok(()))
                .unwrap_err()
                .to_string()
                .contains("busy")
        );
        assert_eq!(version(&options.destination), "1");
    }

    #[test]
    fn failed_post_install_verification_restores_and_reopens_the_old_app() {
        let root = tempfile::tempdir().unwrap();
        let options = options(root.path());
        app(&options.source, "2", "computer.nemo.dictate");
        app(&options.destination, "1", "computer.nemo.dictate");
        let stopped = Cell::new(false);
        let opened = Cell::new(false);
        let execute = |command: &mut Command| {
            let args: Vec<_> = command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            if command.get_program() == "/bin/ps" {
                return Ok(if stopped.get() {
                    String::new()
                } else {
                    format!(
                        "123 {}\n",
                        options.destination.join("Contents/MacOS/nemo").display()
                    )
                });
            }
            if args == ["identity"] {
                return running_identity(&options.destination);
            }
            if args == ["status"] {
                return Ok("Ready".into());
            }
            if args == ["quit", "--if-idle"] {
                stopped.set(true);
                return Ok("accepted".into());
            }
            if command.get_program() == "/usr/bin/open" {
                assert_eq!(version(&options.destination), "1");
                opened.set(true);
                return Ok(String::new());
            }
            if args.first().is_some_and(|arg| arg == "--verify")
                && args.last() == Some(&options.destination.to_string_lossy().into_owned())
                && version(&options.destination) == "2"
            {
                anyhow::bail!("post-install failure");
            }
            crate::run(command)
        };
        assert!(
            install_execute(&options, &execute, &|_| Ok(()), |_| Ok(()))
                .unwrap_err()
                .to_string()
                .contains("post-install failure")
        );
        assert_eq!(version(&options.destination), "1");
        assert!(opened.get());
        verify(&options.destination).unwrap();
    }

    #[test]
    fn tcc_reset_runs_only_on_identity_changing_upgrade_and_never_rolls_back() {
        let root = tempfile::tempdir().unwrap();
        let mut opts = options(root.path());
        app(&opts.source, "1", BUNDLE_ID);

        // 1. Fresh install NEVER calls tccutil.
        let calls = std::cell::RefCell::new(Vec::<String>::new());
        let reset_hook = |bundle_id: &str| {
            calls.borrow_mut().push(bundle_id.to_owned());
            Ok(())
        };
        install_execute(&opts, &crate::run, &reset_hook, |_| Ok(())).unwrap();
        assert!(
            calls.borrow().is_empty(),
            "fresh install must not reset TCC"
        );

        // 2. Stable identity upgrade (same_identity == true) NEVER calls tccutil.
        opts.allow_permission_reset = true;
        install_execute(&opts, &crate::run, &reset_hook, |_| Ok(())).unwrap();
        assert!(
            calls.borrow().is_empty(),
            "same-identity upgrade must not reset TCC"
        );

        // 3. Identity-changing upgrade (allow_permission_reset && !same_identity) calls
        //    tccutil reset Accessibility computer.nemo.dictate once, after swap and before confirm.
        fs::remove_dir_all(&opts.source).unwrap();
        app(&opts.source, "2", BUNDLE_ID);
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let reset_recording = |bundle_id: &str| {
            events.borrow_mut().push(format!("reset:{bundle_id}"));
            // Verify command builder formats exact tccutil args.
            let recorded_cmd = std::cell::RefCell::new(Vec::new());
            let fake_exec = |cmd: &mut Command| {
                let mut recorded = recorded_cmd.borrow_mut();
                recorded.push(cmd.get_program().to_string_lossy().into_owned());
                recorded.extend(cmd.get_args().map(|a| a.to_string_lossy().into_owned()));
                Ok(String::new())
            };
            reset_stale_accessibility(bundle_id, &fake_exec)?;
            assert_eq!(
                *recorded_cmd.borrow(),
                [
                    "/usr/bin/tccutil",
                    "reset",
                    "Accessibility",
                    "computer.nemo.dictate"
                ]
            );
            Ok(())
        };
        install_execute(&opts, &crate::run, &reset_recording, |installed| {
            events
                .borrow_mut()
                .push(format!("confirm:v{}", version(installed)));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            *events.borrow(),
            vec![
                "reset:computer.nemo.dictate".to_owned(),
                "confirm:v2".to_owned()
            ]
        );

        // 4. Best-effort: tccutil failure logs a warning and does NOT roll back a verified install.
        fs::remove_dir_all(&opts.source).unwrap();
        app(&opts.source, "3", BUNDLE_ID);
        let failing_reset = |_: &str| anyhow::bail!("simulated tccutil failure");
        install_execute(&opts, &crate::run, &failing_reset, |_| Ok(())).unwrap();
        assert_eq!(version(&opts.destination), "3");
        verify(&opts.destination).unwrap();
    }
}
