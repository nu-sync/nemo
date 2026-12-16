//! Runs one replay inside a background app's process family.
//!
//! macOS schedules an engine started by a background app more slowly than one started from a
//! shell. `scripts/replay_host.py` wraps this program in an app bundle without a window, menu
//! or Dock item and starts it with `open`. That puts it outside the benchmark's process group,
//! so it holds a connection to the benchmark: when that closes for any reason, kill -9
//! included, the replay and its engine are killed.
//!
//! Protocol over the Unix socket named by the only argument: the first connection is control,
//! the second becomes the command's stdout. In: one JSON line with the command. Out:
//! `{"pid":N}`, then `{"exit":CODE}`.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::{BufRead, BufReader, Read, Write},
    os::{
        fd::OwnedFd,
        unix::{
            net::UnixStream,
            process::{CommandExt, ExitStatusExt},
        },
    },
    path::PathBuf,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
struct Request {
    argv: Vec<String>,
    env: HashMap<String, String>,
    stderr: PathBuf,
}

fn kill_group(pid: i32) {
    unsafe { libc::killpg(pid, libc::SIGKILL) };
}

fn main() -> Result<()> {
    let socket = std::env::args_os().nth(1).context("missing socket path")?;
    let mut control = UnixStream::connect(&socket).context("connect control")?;
    let replies = UnixStream::connect(&socket).context("connect replies")?;
    let mut input = BufReader::new(control.try_clone()?);
    let mut line = String::new();
    input.read_line(&mut line)?;
    let request: Request = serde_json::from_str(&line).context("read the command")?;
    let (program, args) = request.argv.split_first().context("empty command")?;

    let mut command = Command::new(program);
    command
        .args(args)
        .env_clear()
        .envs(&request.env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(OwnedFd::from(replies)))
        .stderr(
            OpenOptions::new()
                .append(true)
                .create(true)
                .open(&request.stderr)?,
        )
        .process_group(0);
    let mut child = command
        .spawn()
        .with_context(|| format!("start {program}"))?;
    // The command still holds our end of the reply stream. Without this the benchmark would
    // never see its end.
    drop(command);
    let pid = child.id() as i32;

    // The benchmark sends nothing more, so this returns only when it is gone or has had enough.
    std::thread::spawn(move || {
        let _ = input.read(&mut [0]);
        kill_group(pid);
    });

    let announced = writeln!(control, "{{\"pid\":{pid}}}");
    if announced.is_err() {
        kill_group(pid);
    }
    let status = child.wait()?;
    // An engine can outlive a replay that crashed.
    kill_group(pid);
    let code = status
        .code()
        .unwrap_or_else(|| -status.signal().unwrap_or(1));
    let _ = writeln!(control, "{{\"exit\":{code}}}");
    Ok(())
}
