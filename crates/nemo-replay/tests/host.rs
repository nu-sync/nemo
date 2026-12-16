//! The host outlives the benchmark's process group, so these check that it never outlives the
//! benchmark itself. `scripts/tests/test_replay_host.py` repeats them through `open`.

use std::{
    io::{BufRead, BufReader, Read, Write},
    os::unix::net::{UnixListener, UnixStream},
    process::{Child, Command},
    time::{Duration, Instant},
};

struct Run {
    host: Child,
    control: BufReader<UnixStream>,
    replies: BufReader<UnixStream>,
    stderr: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

fn start(script: &str) -> Run {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("s");
    let listener = UnixListener::bind(&socket).unwrap();
    let host = Command::new(env!("CARGO_BIN_EXE_nemo-replay-host"))
        .arg(&socket)
        .spawn()
        .unwrap();
    let mut control = listener.accept().unwrap().0;
    let replies = listener.accept().unwrap().0;
    for stream in [&control, &replies] {
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
    }
    let stderr = dir.path().join("stderr");
    let request = serde_json::json!({
        "argv": ["/bin/sh", "-c", script],
        "env": {"PATH": "/usr/bin:/bin", "GREETING": "hello"},
        "stderr": stderr,
    });
    writeln!(control, "{request}").unwrap();
    Run {
        host,
        control: BufReader::new(control),
        replies: BufReader::new(replies),
        stderr,
        _dir: dir,
    }
}

impl Run {
    fn field(&mut self, name: &str) -> i64 {
        let mut line = String::new();
        self.control.read_line(&mut line).unwrap();
        let value: serde_json::Value = serde_json::from_str(&line).unwrap();
        value[name]
            .as_i64()
            .unwrap_or_else(|| panic!("no {name} in {line}"))
    }

    fn reply(&mut self) -> String {
        let mut line = String::new();
        self.replies.read_line(&mut line).unwrap();
        line.trim().to_owned()
    }
}

fn gone(pid: i64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if unsafe { libc::kill(pid as i32, 0) } != 0 {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

#[test]
fn passes_output_environment_and_exit_status_through() {
    let mut run = start("echo \"$GREETING\"; echo trouble >&2; exit 3");
    run.field("pid");
    let mut output = String::new();
    run.replies.read_to_string(&mut output).unwrap();
    assert_eq!(output, "hello\n");
    assert_eq!(run.field("exit"), 3);
    assert!(run.host.wait().unwrap().success());
    assert_eq!(std::fs::read_to_string(&run.stderr).unwrap(), "trouble\n");
}

#[test]
fn losing_the_benchmark_kills_the_replay_and_its_engine() {
    let mut run = start("sleep 60 & echo $!; wait");
    let replay = run.field("pid");
    let engine: i64 = run.reply().parse().unwrap();
    // What the kernel does when the benchmark is killed with -9.
    drop((run.control, run.replies));
    assert!(gone(engine), "the engine was left running");
    assert!(run.host.wait().is_ok());
    assert!(gone(replay), "the replay was left running");
}

#[test]
fn a_crashed_replay_does_not_leave_its_engine() {
    let mut run = start("sleep 60 & echo $!; kill -9 $$");
    run.field("pid");
    let engine: i64 = run.reply().parse().unwrap();
    assert_eq!(run.field("exit"), -9);
    assert!(gone(engine), "the engine was left running");
    run.host.wait().unwrap();
}
