//! Can this Mac start the speech engine?
//!
//! The engine is a Python program, and its interpreter and packages live outside the app.
//! Setup & Repair asks here instead of assuming they exist. The check resolves the same
//! interpreter as a dictation would and imports the engine, without loading a model or
//! using the GPU. It can take seconds after a restart, so call it off the UI thread.

use crate::{
    engine_stderr::last_line,
    engine_worker::{
        helper_path_for_home, reinstall_locked_engine_packages, resolve_locked_engine_python,
    },
};
use std::{
    fs,
    io::{Read, Seek},
    os::unix::{fs::PermissionsExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// Importing takes about 0.3 s. After this long nothing is known to be missing, but the
/// engine is not known to work either.
const IMPORT_TIMEOUT: Duration = Duration::from_secs(60);

/// Everything the engine is made of, next to `run-engine.sh`.
const ENGINE_FILES: [&str; 11] = [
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

/// `nemo-engine.py` imports the server, which imports the scheduler once it has a model.
const IMPORT_ENGINE: &str = "import nemo_engine.server, nemo_engine.cohere_scheduler";

/// Why the engine cannot start, with the words shown to people.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeProblem {
    /// Nemo's own engine files are missing.
    AppIncomplete,
    /// `uv` finds the engine's Python, and it is not installed.
    UvMissing,
    /// `uv` is installed, but the locked Python packages are not on this Mac.
    PackagesMissing,
    /// Python cannot load its packages, not even after reinstalling them.
    PackagesBroken,
    /// Everything was found, and the engine still did not become ready.
    StartFailed,
}

impl RuntimeProblem {
    pub const fn code(self) -> &'static str {
        match self {
            Self::AppIncomplete => "app_incomplete",
            Self::UvMissing => "uv_missing",
            Self::PackagesMissing => "packages_missing",
            Self::PackagesBroken => "packages_broken",
            Self::StartFailed => "start_failed",
        }
    }

    /// One line for the checklist.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::AppIncomplete => "Speech engine can’t start: parts of Nemo are missing",
            Self::UvMissing => "Speech engine can’t start: uv isn’t installed",
            Self::PackagesMissing => "Speech engine can’t start: its Python packages are missing",
            Self::PackagesBroken => "Speech engine can’t start: its Python packages won’t load",
            Self::StartFailed => "Speech engine didn’t start",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::AppIncomplete => "Reinstall Nemo",
            Self::UvMissing => "Install uv for the speech engine",
            Self::PackagesMissing => "Finish installing the speech engine",
            Self::PackagesBroken => "Repair the speech engine",
            Self::StartFailed => "The speech engine didn’t start",
        }
    }

    /// What happened and what to do about it.
    pub const fn guidance(self) -> &'static str {
        match self {
            Self::AppIncomplete => {
                "This copy of Nemo is missing files its speech engine needs. Replace it with a fresh copy, then open it again."
            }
            Self::UvMissing => {
                "Nemo uses uv to run its speech engine. In Terminal, run “brew install uv”, then “cargo xtask setup” in Nemo’s source folder."
            }
            Self::PackagesMissing => {
                "Nemo works offline and can’t download these packages itself. In Terminal, run “cargo xtask setup” in Nemo’s source folder."
            }
            Self::PackagesBroken => {
                "Python can’t load these packages, and reinstalling them from uv’s cache didn’t help. In Terminal, run “uv cache clean”, then “cargo xtask setup” in Nemo’s source folder."
            }
            Self::StartFailed => {
                "Its files are in place, but it didn’t become ready. Try again. If that fails, the reason is in ~/Library/Application Support/Nemo/daemon.log."
            }
        }
    }
}

/// What is known about the engine's runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineRuntime {
    #[default]
    Checking,
    Ready,
    Unavailable(RuntimeProblem),
}

impl EngineRuntime {
    pub fn problem(self) -> Option<RuntimeProblem> {
        match self {
            Self::Unavailable(problem) => Some(problem),
            Self::Checking | Self::Ready => None,
        }
    }

    /// A dictation is certain to fail. A failed start may have been a one-off, so the
    /// next dictation is allowed to try again.
    pub fn blocks_dictation(self) -> bool {
        self.problem()
            .is_some_and(|problem| problem != RuntimeProblem::StartFailed)
    }

    /// Apply a check result. A check only shows that the files load, so it cannot clear
    /// a failed start. A running engine outranks any check.
    pub fn after_check(self, result: Result<(), RuntimeProblem>, engine_loaded: bool) -> Self {
        match result {
            _ if engine_loaded => Self::Ready,
            Err(problem) => Self::Unavailable(problem),
            Ok(()) if self == Self::Unavailable(RuntimeProblem::StartFailed) => self,
            Ok(()) => Self::Ready,
        }
    }

    /// The engine never became ready. Keep a more specific reason if there is one.
    pub fn after_failed_start(self) -> Self {
        if self.blocks_dictation() {
            self
        } else {
            Self::Unavailable(RuntimeProblem::StartFailed)
        }
    }
}

/// A failed check, with the technical reason for the log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeFailure {
    pub problem: RuntimeProblem,
    pub detail: Option<String>,
}

impl From<RuntimeProblem> for RuntimeFailure {
    fn from(problem: RuntimeProblem) -> Self {
        Self {
            problem,
            detail: None,
        }
    }
}

/// Check the interpreter and packages that a dictation would use. Pass the same cache file
/// and sandbox profile as the engine, so that a good result also prepares the first start.
/// With `repair`, packages that do not load are reinstalled, which can take half a minute.
pub fn check_engine_runtime(
    engine_cmd: &Path,
    cache_file: Option<&Path>,
    sandbox_profile: Option<&str>,
    repair: bool,
) -> Result<(), RuntimeFailure> {
    if !engine_cmd.is_file() {
        return Err(RuntimeProblem::AppIncomplete.into());
    }
    if engine_cmd.file_name().is_none_or(|n| n != "run-engine.sh") {
        return Ok(()); // A custom engine brings its own runtime.
    }
    let engine_dir = engine_cmd.parent().unwrap_or(Path::new("."));
    if ENGINE_FILES
        .iter()
        .any(|name| !engine_dir.join(name).is_file())
    {
        return Err(RuntimeProblem::AppIncomplete.into());
    }

    let broken = |result: &Result<(), RuntimeFailure>| matches!(result, Err(failure) if failure.problem == RuntimeProblem::PackagesBroken);
    let import = |python: &Path| import_engine(python, engine_dir, sandbox_profile, IMPORT_TIMEOUT);
    let mut resolved = resolve_locked_engine_python(engine_cmd, cache_file, sandbox_profile, None);
    let mut result = import(resolved.path.as_deref().ok_or_else(missing_runtime)?);
    if broken(&result) && resolved.from_cache {
        // The engine repairs a damaged cached environment the same way.
        if let Some(file) = cache_file {
            let _ = fs::remove_file(file);
        }
        resolved = resolve_locked_engine_python(engine_cmd, cache_file, sandbox_profile, None);
        result = import(resolved.path.as_deref().ok_or_else(missing_runtime)?);
    }
    // uv calls an environment complete without loading it, and keeps one per copy of the
    // script. So only reinstalling from here repairs the packages that this app uses.
    if repair
        && broken(&result)
        && resolved.is_locked_environment()
        && reinstall_locked_engine_packages(engine_cmd, sandbox_profile)
    {
        result = import(resolved.path.as_deref().ok_or_else(missing_runtime)?);
    }
    result
}

fn missing_runtime() -> RuntimeFailure {
    let home = std::env::var_os("HOME");
    if find_executable("uv", &helper_path_for_home(home.as_deref())).is_some() {
        RuntimeProblem::PackagesMissing.into()
    } else {
        RuntimeProblem::UvMissing.into()
    }
}

fn find_executable(name: &str, path: &std::ffi::OsStr) -> Option<PathBuf> {
    std::env::split_paths(path)
        .map(|dir| dir.join(name))
        .find(|candidate| {
            fs::metadata(candidate)
                .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        })
}

/// Import the whole engine, which loads MLX, NumPy and the tokenizer.
fn import_engine(
    python: &Path,
    engine_dir: &Path,
    sandbox_profile: Option<&str>,
    timeout: Duration,
) -> Result<(), RuntimeFailure> {
    let broken = |detail: String| RuntimeFailure {
        problem: RuntimeProblem::PackagesBroken,
        detail: Some(detail),
    };
    let mut command = match sandbox_profile {
        Some(profile) => {
            let mut command = Command::new("/usr/bin/sandbox-exec");
            command.arg("-p").arg(profile).arg(python);
            command
        }
        None => Command::new(python),
    };
    let mut errors = tempfile::tempfile().map_err(|err| broken(err.to_string()))?;
    let stderr = errors.try_clone().map_err(|err| broken(err.to_string()))?;
    let home = std::env::var_os("HOME");
    command
        .args(["-B", "-c", IMPORT_ENGINE])
        .current_dir(engine_dir)
        .env_clear()
        .env("PATH", helper_path_for_home(home.as_deref()))
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .envs(home.map(|home| ("HOME", home)))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr)
        .process_group(0);
    let mut child = command.spawn().map_err(|err| broken(err.to_string()))?;
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
            Ok(None) | Err(_) => {
                // SAFETY: the child is unreaped and leads its own process group.
                unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
                let _ = child.wait();
                return Err(RuntimeFailure {
                    problem: RuntimeProblem::StartFailed,
                    detail: Some("importing the engine did not finish".into()),
                });
            }
        }
    };
    if status.success() {
        return Ok(());
    }
    let mut text = Vec::new();
    let _ = errors.rewind();
    let _ = errors.take(64 * 1024).read_to_end(&mut text);
    let reason = last_line(&text).unwrap_or_default();
    Err(broken(format!("{status}: {reason}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        tmp: tempfile::TempDir,
        engine: PathBuf,
        cache: PathBuf,
    }

    impl Fixture {
        /// An engine folder whose cached interpreter is a shell script.
        fn new(python: &str) -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("engine");
            fs::create_dir_all(dir.join("nemo_engine")).unwrap();
            for name in ENGINE_FILES.into_iter().chain(["run-engine.sh"]) {
                fs::write(dir.join(name), "").unwrap();
            }
            let bin = tmp.path().join("venv/bin");
            fs::create_dir_all(&bin).unwrap();
            fs::write(tmp.path().join("venv/pyvenv.cfg"), "").unwrap();
            let interpreter = bin.join("python3");
            fs::write(&interpreter, format!("#!/bin/sh\n{python}\n")).unwrap();
            fs::set_permissions(&interpreter, fs::Permissions::from_mode(0o755)).unwrap();
            Self {
                engine: dir.join("run-engine.sh"),
                cache: tmp.path().join("cache.json"),
                tmp,
            }
        }

        fn import(&self) -> Result<(), RuntimeFailure> {
            self.import_within(IMPORT_TIMEOUT)
        }

        fn import_within(&self, timeout: Duration) -> Result<(), RuntimeFailure> {
            import_engine(
                &self.tmp.path().join("venv/bin/python3"),
                self.engine.parent().unwrap(),
                None,
                timeout,
            )
        }
    }

    #[test]
    fn imports_the_engine_from_its_own_folder() {
        // The stand-in interpreter checks what it was asked to do, and where.
        let fx = Fixture::new(
            r#"[ "$1 $2 $3" = "-B -c import nemo_engine.server, nemo_engine.cohere_scheduler" ] && [ -f nemo_engine/server.py ]"#,
        );
        assert_eq!(fx.import(), Ok(()));
    }

    #[test]
    fn reports_why_the_packages_cannot_be_loaded() {
        let fx = Fixture::new("echo trace >&2; echo \"No module named 'mlx'\" >&2; exit 1");
        let failure = fx.import().unwrap_err();
        assert_eq!(failure.problem, RuntimeProblem::PackagesBroken);
        let detail = failure.detail.unwrap();
        assert!(detail.ends_with("No module named 'mlx'"), "{detail}");
    }

    #[test]
    fn an_import_that_hangs_is_neither_ready_nor_missing() {
        let fx = Fixture::new("sleep 30");
        let started = Instant::now();
        let failure = fx.import_within(Duration::from_millis(100)).unwrap_err();
        assert_eq!(failure.problem, RuntimeProblem::StartFailed);
        assert!(started.elapsed() < Duration::from_secs(10));
        let state = EngineRuntime::Checking.after_check(Err(failure.problem), false);
        assert_ne!(state, EngineRuntime::Ready);
        assert!(!state.blocks_dictation(), "a slow Mac may still dictate");
    }

    #[test]
    fn missing_engine_files_mean_an_incomplete_app() {
        let fx = Fixture::new("exit 0");
        let check = || check_engine_runtime(&fx.engine, Some(&fx.cache), None, true);
        for name in ENGINE_FILES {
            let path = fx.tmp.path().join("engine").join(name);
            fs::remove_file(&path).unwrap();
            let problem = check().unwrap_err().problem;
            assert_eq!(problem, RuntimeProblem::AppIncomplete, "{name}");
            fs::write(&path, "").unwrap();
        }
        fs::remove_file(&fx.engine).unwrap();
        assert_eq!(check().unwrap_err().problem, RuntimeProblem::AppIncomplete);
    }

    #[test]
    fn knows_every_file_of_the_engine() {
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine");
        let mut names = vec![
            "nemo-engine.py".to_owned(),
            "nemo-engine.py.lock".to_owned(),
        ];
        for entry in fs::read_dir(engine.join("nemo_engine")).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            if name.ends_with(".py") {
                names.push(format!("nemo_engine/{name}"));
            }
        }
        names.sort();
        assert_eq!(names, ENGINE_FILES);
    }

    #[test]
    fn a_custom_engine_brings_its_own_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = tmp.path().join("mock-engine");
        fs::write(&engine, "").unwrap();
        assert_eq!(check_engine_runtime(&engine, None, None, true), Ok(()));
    }

    #[test]
    fn looks_for_an_executable_file_only() {
        let tmp = tempfile::tempdir().unwrap();
        let (empty, full) = (tmp.path().join("a"), tmp.path().join("b"));
        fs::create_dir_all(empty.join("uv")).unwrap();
        fs::create_dir_all(&full).unwrap();
        let path = std::env::join_paths([&empty, &full]).unwrap();
        fs::write(full.join("uv"), "").unwrap();
        assert_eq!(find_executable("uv", &path), None);
        fs::set_permissions(full.join("uv"), fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(find_executable("uv", &path), Some(full.join("uv")));
    }

    #[test]
    fn a_check_never_hides_a_failed_start() {
        use EngineRuntime::{Checking, Ready, Unavailable};
        use RuntimeProblem::{StartFailed, UvMissing};

        assert_eq!(Checking.after_check(Ok(()), false), Ready);
        assert_eq!(
            Ready.after_check(Err(UvMissing), false),
            Unavailable(UvMissing)
        );
        let failed = Ready.after_failed_start();
        assert_eq!(failed, Unavailable(StartFailed));
        assert_eq!(failed.after_check(Ok(()), false), failed);
        assert_eq!(
            failed.after_check(Err(UvMissing), false),
            Unavailable(UvMissing)
        );
        // Only a running engine proves that it starts.
        assert_eq!(failed.after_check(Ok(()), true), Ready);
        assert_eq!(Checking.after_check(Err(UvMissing), true), Ready);

        // A known reason is more useful than "it failed".
        assert_eq!(
            Unavailable(UvMissing).after_failed_start(),
            Unavailable(UvMissing)
        );
        // One failed start must not lock people out of dictation.
        assert!(!failed.blocks_dictation());
        assert!(!Checking.blocks_dictation());
        assert!(Unavailable(UvMissing).blocks_dictation());
    }
}
