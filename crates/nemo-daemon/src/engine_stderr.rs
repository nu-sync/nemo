//! Keeps the end of what the engine writes to stderr.
//!
//! An engine that stops before it is ready reports why only there, for example as the last
//! line of a Python traceback. The app has no terminal, so without this the reason is lost.

use std::{
    io::{self, Read, Write},
    process::Stdio,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Duration,
};

const KEEP_BYTES: usize = 4096;

/// How long to wait for the rest of the output after the engine has exited.
const FINISH_TIMEOUT: Duration = Duration::from_millis(500);

/// Passes the engine's stderr on to ours and remembers the last few KiB.
pub(crate) struct StderrTail {
    kept: Arc<Mutex<Vec<u8>>>,
    finished: mpsc::Receiver<()>,
}

impl StderrTail {
    /// The stderr for the engine, and what reads it. Falls back to plain inheritance, so
    /// that this never stops an engine from starting. Drop the `Command` after spawning,
    /// because it holds the writing end open.
    pub(crate) fn capture() -> (Stdio, Option<Self>) {
        match Self::forward_to(io::stderr()) {
            Ok((stderr, tail)) => (stderr, Some(tail)),
            Err(_) => (Stdio::inherit(), None),
        }
    }

    fn forward_to(mut out: impl Write + Send + 'static) -> io::Result<(Stdio, Self)> {
        let (mut reader, writer) = io::pipe()?;
        let kept = Arc::new(Mutex::new(Vec::new()));
        let (done, finished) = mpsc::channel();
        let ours = Arc::clone(&kept);
        thread::Builder::new()
            .name("nemo-engine-stderr".into())
            .spawn(move || {
                let _done = done; // Dropping it reports the end.
                let mut buf = [0u8; 1024];
                loop {
                    let n = match reader.read(&mut buf) {
                        Ok(0) => return,
                        Ok(n) => n,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => return,
                    };
                    let _ = out.write_all(&buf[..n]);
                    if let Ok(mut kept) = ours.lock() {
                        kept.extend_from_slice(&buf[..n]);
                        let excess = kept.len().saturating_sub(KEEP_BYTES);
                        kept.drain(..excess);
                    }
                }
            })?;
        Ok((writer.into(), Self { kept, finished }))
    }

    /// The last line of an engine that has exited, or nothing if it was silent.
    pub(crate) fn last_line(&self) -> Option<String> {
        let _ = self.finished.recv_timeout(FINISH_TIMEOUT);
        last_line(&self.kept.lock().ok()?)
    }
}

/// The last line with text in it, shortened to fit a log entry.
pub(crate) fn last_line(output: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(output);
    let line = text.lines().rev().find(|line| !line.trim().is_empty())?;
    Some(line.trim().chars().take(300).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn run(script: &str) -> (Vec<u8>, StderrTail) {
        let out = Shared::default();
        let (stderr, tail) = StderrTail::forward_to(out.clone()).unwrap();
        let mut command = Command::new("/bin/sh");
        command.args(["-c", script]).stderr(stderr);
        command.status().unwrap();
        drop(command);
        tail.finished.recv_timeout(Duration::from_secs(5)).ok();
        let passed_on = out.0.lock().unwrap().clone();
        (passed_on, tail)
    }

    #[test]
    fn passes_output_on_and_keeps_the_last_line() {
        let (out, tail) = run("echo Traceback >&2; echo 'ValueError: no model' >&2; echo >&2");
        assert_eq!(out, b"Traceback\nValueError: no model\n\n");
        assert_eq!(tail.last_line().as_deref(), Some("ValueError: no model"));
    }

    #[test]
    fn keeps_a_bounded_amount_of_a_long_output() {
        let script = "i=0; while [ $i -lt 400 ]; do echo 'a line of forty characters or thereabouts' >&2; i=$((i+1)); done; echo last >&2";
        let (out, tail) = run(script);
        assert!(out.len() > 3 * KEEP_BYTES);
        assert!(tail.kept.lock().unwrap().len() <= KEEP_BYTES);
        assert_eq!(tail.last_line().as_deref(), Some("last"));
    }

    #[test]
    fn a_silent_engine_has_no_last_line() {
        assert_eq!(run("exit 1").1.last_line(), None);
        assert_eq!(last_line(b" \n\n"), None);
        assert_eq!(last_line(&[b'x'; 900]).unwrap().len(), 300);
    }
}
