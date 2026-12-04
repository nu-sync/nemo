//! One clock per live Stop, visible even to a preload already occupying the worker.
//! Dropping the dictation's cancellation flag also removes its deadline. No timer
//! thread can wake later and kill a different recording's helper.

use super::*;
use std::sync::Weak;

const LOAD_ALLOWANCE: Duration = Duration::from_secs(90);

pub(super) struct Budget {
    owner: Weak<AtomicBool>,
    started: Instant,
    inference: Duration,
    ready: Option<Instant>,
}

impl Budget {
    fn check_owner(&self) -> Result<bool> {
        let Some(owner) = self.owner.upgrade() else {
            return Ok(false);
        };
        blameless(!owner.load(Ordering::Acquire), "Canceled")?;
        Ok(true)
    }

    fn remaining(&self, now: Instant) -> Result<Duration> {
        // Loading may borrow up to 90 seconds. A quick load cannot spend
        // the unused allowance waiting behind a stalled preview.
        let end = match self.ready {
            Some(ready) => ready + self.inference,
            None => self.started + LOAD_ALLOWANCE,
        };
        let remaining = end.saturating_duration_since(now);
        ensure!(
            !remaining.is_zero(),
            "Dictation timed out. Retry or check the speech engine in Setup & Repair."
        );
        Ok(remaining)
    }
}

impl Process {
    pub fn begin_fast_stop(&self, stopped: Instant, audio: Duration, canceled: &Arc<AtomicBool>) {
        // Allow a whole-recording decode when a rolling preview was unusable.
        // Preserve the existing five-minute request ceiling for long recordings.
        let inference = (Duration::from_secs(8)
            + audio.saturating_sub(Duration::from_secs(15)) / 3)
            .min(Duration::from_secs(300));
        *self.budget.lock().unwrap() = Some(Budget {
            owner: Arc::downgrade(canceled),
            started: stopped,
            inference,
            // Assume a warm helper until a load actually observes this Stop.
            ready: Some(stopped),
        });
    }

    pub(crate) fn check_dictation(&self) -> Result<()> {
        if let Some(budget) = self.budget.lock().unwrap().as_ref() {
            budget.check_owner()?;
        }
        Ok(())
    }

    pub(crate) fn begin_retry(&self) -> Result<()> {
        if let Some(budget) = self.budget.lock().unwrap().as_mut()
            && budget.check_owner()?
        {
            budget.started = Instant::now();
            budget.ready = Some(budget.started);
        }
        Ok(())
    }

    pub(super) fn load_remaining(&self) -> Result<Option<Duration>> {
        let mut guard = self.budget.lock().unwrap();
        if let Some(budget) = guard.as_mut()
            && budget.check_owner()?
        {
            budget.ready = None;
            return budget.remaining(Instant::now()).map(Some);
        }
        Ok(None)
    }

    pub(super) fn request_remaining(&self) -> Result<Option<Duration>> {
        let mut guard = self.budget.lock().unwrap();
        if let Some(budget) = guard.as_mut()
            && budget.check_owner()?
        {
            let now = Instant::now();
            if budget.ready.is_none() {
                budget.remaining(now)?;
                budget.ready = Some(now);
            }
            return budget.remaining(now).map(Some);
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::SpeechProfile, engines::Engines};
    use std::io::{BufRead, BufReader, Write};

    #[test]
    fn stop_counts_queue_time_and_drops_with_its_owner() {
        let process = Process::default();
        let owner = Arc::new(AtomicBool::new(false));
        process.begin_fast_stop(
            Instant::now() - Duration::from_secs(9),
            Duration::from_secs(5),
            &owner,
        );
        assert!(process.request_remaining().is_err());
        process.begin_fast_stop(
            Instant::now() - Duration::from_secs(9),
            Duration::from_secs(120),
            &owner,
        );
        assert!(process.request_remaining().unwrap().is_some());
        owner.store(true, Ordering::Release);
        assert!(process.begin_retry().is_err());
        assert!(process.load_remaining().is_err());
        drop(owner);
        assert!(process.request_remaining().unwrap().is_none());
    }

    #[test]
    fn a_quick_load_cannot_spend_its_unused_time_on_a_stalled_preview() {
        let process = Process::default();
        let owner = Arc::new(AtomicBool::new(false));
        process.begin_fast_stop(Instant::now(), Duration::from_secs(10), &owner);
        assert!(process.load_remaining().unwrap().unwrap() > Duration::from_secs(80));
        assert!(process.request_remaining().unwrap().unwrap() <= Duration::from_secs(8));
    }

    // Exercise actual load polling, HTTP, process retirement and fallback with
    // the test binary as a local helper. Isolate logs even under plain cargo test.
    struct Fixture(SpeechProfile);

    impl Engine for Fixture {
        fn kind(&self) -> config::Backend {
            config::Backend::MlxAudio
        }
        fn runtime_profile(&self) -> SpeechProfile {
            self.0
        }
        fn check_assets(&self) -> Result<()> {
            Ok(())
        }
        fn identity(&self) -> serde_json::Value {
            serde_json::Value::Null
        }
        fn command(&self, port: u16, _: &str) -> Command {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "backend::deadline::tests::stalled_helper_recovers_once",
            ])
            .env("NEMO_TEST_PORT", port.to_string())
            .env("NEMO_TEST_PROFILE", self.0.label());
            cmd
        }
    }

    fn serve_fixture(port: String) {
        let fast = std::env::var("NEMO_TEST_PROFILE").unwrap() == "nemo-fast";
        let data = config::data_dir();
        if fast {
            fs::write(data.join("primary.pid"), std::process::id().to_string()).unwrap();
        } else {
            let old = fs::read_to_string(data.join("primary.pid"))
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(
                unsafe { libc::kill(old, 0) },
                -1,
                "old helper must have exited"
            );
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
        }
        let listener = TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
        for socket in listener.incoming() {
            let mut stream = BufReader::new(socket.unwrap());
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert!(stream.read_line(&mut headers).unwrap() > 0);
            }
            let body = if headers.starts_with("GET /health") {
                if fast && scenario() == "load" {
                    File::create_new(data.join("loading")).unwrap();
                    thread::sleep(Duration::from_secs(10));
                    return;
                }
                "{}"
            } else {
                let len = headers
                    .to_lowercase()
                    .lines()
                    .find_map(|s| s.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut wav = vec![0; len];
                stream.read_exact(&mut wav).unwrap();
                let expected = fake::wav();
                assert!(wav.windows(expected.len()).any(|w| w == expected));
                if fast {
                    File::create_new(data.join("waiting")).unwrap();
                    // Headers alone must not satisfy the absolute deadline.
                    stream
                        .get_mut()
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n")
                        .unwrap();
                    thread::sleep(Duration::from_secs(10));
                    return;
                }
                File::create_new(data.join("retried")).unwrap();
                r#"{"text":"recovered"}"#
            };
            write!(
                stream.get_mut(),
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    }

    fn scenario() -> String {
        std::env::var("NEMO_TEST_DEADLINE_CHILD").unwrap()
    }

    fn wait_for_marker(name: &str) {
        let until = Instant::now() + Duration::from_secs(3);
        while !config::data_dir().join(name).exists() {
            assert!(Instant::now() < until, "missing {name}");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn stalled_helper_recovers_once() {
        if let Ok(port) = std::env::var("NEMO_TEST_PORT") {
            return serve_fixture(port);
        }
        if std::env::var_os("NEMO_TEST_DEADLINE_CHILD").is_none() {
            for case in ["load", "reply", "cancel"] {
                let root = tempfile::tempdir().unwrap();
                if case == "reply" {
                    fs::create_dir(root.path().join("run")).unwrap();
                    File::create(root.path().join("run/control.sock")).unwrap();
                    fs::write(root.path().join("inference.log"), "active daemon").unwrap();
                }
                let output = Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "backend::deadline::tests::stalled_helper_recovers_once",
                        "--nocapture",
                    ])
                    .env("NEMO_TEST_DEADLINE_CHILD", case)
                    .env("NEMO_DATA_DIR", root.path())
                    .env("NEMO_APP_PATH", root.path().join("Nemo.app"))
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(root.path().join("retried").exists(), case != "cancel");
                if case == "reply" {
                    assert_eq!(
                        fs::read_to_string(root.path().join("inference.log")).unwrap(),
                        "active daemon"
                    );
                    assert!(root.path().join("cli/inference.log").exists());
                    assert!(!root.path().join("inference.1.log").exists());
                }
            }
            return;
        }
        let process = Process::for_transcription();
        let backend = |profile| {
            let mut backend = Backend::new(Config::default(), process.clone()).unwrap();
            backend.engine = Box::new(Fixture(profile));
            backend
        };
        let mut engines = Engines::fake(
            backend(SpeechProfile::NemoFast),
            Some(backend(SpeechProfile::MlxAudio)),
        );
        let canceled = Arc::new(AtomicBool::new(false));
        let now = Instant::now();
        if scenario() == "load" {
            // Publish Stop after the preload has already entered its health wait.
            let preload = thread::spawn(move || {
                engines.ready(&AtomicBool::new(false)).unwrap();
                engines
            });
            wait_for_marker("loading");
            process.begin_fast_stop(
                Instant::now() - LOAD_ALLOWANCE,
                Duration::from_secs(5),
                &canceled,
            );
            engines = preload.join().unwrap();
        } else {
            engines.ready(&canceled).unwrap();
            process.begin_fast_stop(
                Instant::now() - Duration::from_secs(7),
                Duration::from_secs(5),
                &canceled,
            );
        }
        let cancel = (scenario() == "cancel").then(|| {
            let flag = canceled.clone();
            thread::spawn(move || {
                wait_for_marker("waiting");
                flag.store(true, Ordering::Release);
            })
        });
        let result = engines.transcribe(fake::wav(), &canceled, &Default::default());
        if let Some(cancel) = cancel {
            cancel.join().unwrap();
            assert_eq!(result.unwrap_err().to_string(), "Canceled");
        } else {
            assert_eq!(result.unwrap(), "recovered");
        }
        assert!(now.elapsed() < Duration::from_secs(5));
    }
}
