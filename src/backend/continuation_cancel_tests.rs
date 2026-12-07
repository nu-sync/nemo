use super::*;
use crate::{
    CancelAction, Completion, Event, Job, Outcome, State, TranscriptTiming, WorkKind, engines,
};
use std::{io::Write, path::Path, sync::mpsc};

fn wait_for<T>(mut observation: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(value) = observation() {
            return value;
        }
        assert!(
            Instant::now() < deadline,
            "fault test observation timed out"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn pid_is_running(pid: i32) -> bool {
    let status = Command::new("/bin/ps")
        .args(["-o", "state=", "-p", &pid.to_string()])
        .output()
        .unwrap();
    status.status.success() && !status.stdout.starts_with(b"Z")
}

struct UnrelatedProcess(Child);

impl Drop for UnrelatedProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct StalledScorer(i32);

impl Drop for StalledScorer {
    fn drop(&mut self) {
        if pid_is_running(self.0) {
            // The only process we target here is the test fixture's reported scorer PID.
            unsafe { libc::kill(self.0, libc::SIGKILL) };
        }
    }
}

fn start_owned_scorer(process: &Process, directory: &Path) -> StalledScorer {
    let marker = directory.join("scorer.pid");
    let disarm = directory.join("exit-parent");
    let mut launcher = Command::new("/bin/sh");
    launcher
        .args([
            "-c",
            r#"/bin/sleep 60 &
                 printf '%s\n' "$!" > "$1"
                 while [ ! -f "$2" ]; do /bin/sleep 0.01; done"#,
            "owned-test-helper",
        ])
        .arg(&marker)
        .arg(disarm);
    process
        .start(&mut launcher, &AtomicBool::new(false))
        .unwrap();
    let scorer = StalledScorer(wait_for(|| {
        fs::read_to_string(&marker).ok()?.trim().parse().ok()
    }));
    assert!(pid_is_running(scorer.0));
    scorer
}

#[test]
fn retiring_an_inference_helper_ends_a_stalled_cached_scorer() {
    let outside = UnrelatedProcess(Command::new("/bin/sleep").arg("60").spawn().unwrap());
    let outside_pid = outside.0.id() as i32;
    for exited_before_retire in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let process = Process::default();
        let scorer = start_owned_scorer(&process, directory.path());
        let canceled = AtomicBool::new(false);
        process
            .mark_ready("http://127.0.0.1:1".into(), &canceled)
            .unwrap();
        let start = Instant::now();
        if exited_before_retire {
            fs::write(directory.path().join("exit-parent"), b"").unwrap();
            wait_for(|| (!process.running().unwrap()).then_some(()));
        } else {
            process.stop_confirmed().unwrap();
        }
        wait_for(|| (!pid_is_running(scorer.0)).then_some(()));
        assert!(!process.loaded());
        assert!(pid_is_running(outside_pid));
        eprintln!(
            "scorer retired in {:.1} ms (parent already exiting: {exited_before_retire})",
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}

fn loopback_reply(
    text: &'static str,
    release: mpsc::Receiver<()>,
    accepted: mpsc::Sender<String>,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut request = Vec::new();
        let mut chunk = [0_u8; 4096];
        while !request.ends_with(b"--\r\n") {
            let read = stream.read(&mut chunk).unwrap();
            assert!(read > 0);
            request.extend_from_slice(&chunk[..read]);
        }
        let headers = std::str::from_utf8(
            &request[..request.windows(4).position(|w| w == b"\r\n\r\n").unwrap()],
        )
        .unwrap()
        .to_ascii_lowercase();
        accepted.send(headers).unwrap();
        release.recv_timeout(Duration::from_secs(3)).unwrap();
        let body = serde_json::json!({ "text": text }).to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    });
    (address, handle)
}

fn serve(process: &Process, address: String) {
    let flag = AtomicBool::new(false);
    process
        .start(Command::new("/bin/sleep").arg("60"), &flag)
        .unwrap();
    process.mark_ready(address, &flag).unwrap();
}

#[test]
fn canceled_continuation_does_not_deliver_a_late_reply_or_reuse_its_request() {
    let first_id = 101;
    let second_id = 102;
    let process = Process::default();
    let config = Config {
        backend: config::Backend::MlxAudio,
        rust_metal: true,
        ..Config::default()
    };
    let backend = Backend::new(config, process.clone()).unwrap();
    let (jobs, queue) = mpsc::channel();
    let (events, completions) = mpsc::channel();
    let preload_canceled = Arc::new(AtomicBool::new(false));
    let stopped = preload_canceled.clone();
    let background = thread::spawn(move || {
        crate::worker(
            queue,
            engines::Engines::fake(backend, None),
            None,
            Duration::ZERO,
            Arc::new(AtomicBool::new(false)),
            || None,
            stopped,
            |event| events.send(event).is_ok(),
        )
    });

    let (release_old, old_reply) = mpsc::channel();
    let (arrival_old, old_request) = mpsc::channel();
    let (old_address, old_server) = loopback_reply("stale transcript", old_reply, arrival_old);
    serve(&process, old_address);
    let first = Arc::new(AtomicBool::new(false));
    let mut state = State::Working {
        id: first_id,
        canceled: first.clone(),
        kind: WorkKind::Transcribe,
    };
    jobs.send(Job::Transcribe(
        first_id,
        fake::wav(),
        first,
        Instant::now(),
        crate::audio::RecordingHint {
            tokens: vec![15, 19],
            ..Default::default()
        },
    ))
    .unwrap();
    assert!(
        old_request
            .recv_timeout(Duration::from_secs(3))
            .unwrap()
            .contains("x-nemo-preview: [15,19]")
    );

    assert!(matches!(
        state.request_cancel(),
        CancelAction::StopWorker(101)
    ));
    let (tx, rx) = mpsc::channel();
    crate::stop_worker(&process, &preload_canceled, move |result| {
        tx.send(result).unwrap()
    })
    .unwrap();
    rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
    assert!(!state.finish_cancellation(first_id, Completion::Retirement));
    assert!(!process.loaded());
    let stale = Ok(Outcome::Transcript(
        "stale transcript".into(),
        TranscriptTiming::new(Instant::now()),
    ));
    assert!(!state.accepts_result(first_id, &stale));
    release_old.send(()).unwrap();
    let Event::Finished(id, result) = completions.recv_timeout(Duration::from_secs(3)).unwrap()
    else {
        panic!("expected the canceled final to report");
    };
    assert_eq!(id, first_id);
    assert_eq!(result.err().unwrap().to_string(), "Canceled");
    assert!(state.finish_cancellation(id, Completion::Worker));
    old_server.join().unwrap();

    let (release_new, new_reply) = mpsc::channel();
    let (arrival_new, new_request) = mpsc::channel();
    let (new_address, new_server) = loopback_reply("fresh transcript", new_reply, arrival_new);
    serve(&process, new_address);
    let second = Arc::new(AtomicBool::new(false));
    state = State::Working {
        id: second_id,
        canceled: second.clone(),
        kind: WorkKind::Transcribe,
    };
    assert!(!state.accepts_result(first_id, &stale));
    assert!(!state.finish_cancellation(first_id, Completion::Worker));
    let stopped = Instant::now();
    jobs.send(Job::Transcribe(
        second_id,
        fake::wav(),
        second,
        stopped,
        crate::audio::RecordingHint {
            tokens: vec![31],
            ..Default::default()
        },
    ))
    .unwrap();
    let headers = new_request.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(headers.contains("x-nemo-preview: [31]") && !headers.contains("[15,19]"));
    release_new.send(()).unwrap();
    let Event::Finished(id, result) = completions.recv_timeout(Duration::from_secs(3)).unwrap()
    else {
        panic!("expected the fresh final to report");
    };
    assert_eq!(id, second_id);
    assert!(state.accepts_result(id, &result));
    let Ok(Outcome::Transcript(text, timing)) = result else {
        panic!("expected the fresh transcript");
    };
    assert_eq!(text, "fresh transcript");
    assert_eq!(timing.stopped, stopped);
    assert!(timing.worker_returned >= stopped);
    assert!(timing.worker_publishing >= timing.worker_returned);
    new_server.join().unwrap();
    drop(jobs);
    background.join().unwrap();
}
