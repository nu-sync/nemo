//! Send only new frames. A single pending wake covers all audio accumulated while
//! the helper was busy. Neither capture nor Stop waits for this network thread.
use super::Backend;
use crate::audio::{self, RecordingPreview};
use reqwest::blocking::Client;
use std::{
    io::Read,
    sync::{Arc, Weak, mpsc},
    thread,
    time::Duration,
};

#[derive(Clone)]
pub(crate) struct Stream {
    pub id: usize,
    wake: mpsc::SyncSender<()>,
}

impl Backend {
    pub fn stream_audio(&self, recording: &Arc<RecordingPreview>) {
        if recording.stream.get().is_none() {
            let Ok(Some((base, helper_pid))) = self.process.endpoint_with_pid() else {
                return;
            };
            let id = recording.id;
            crate::telemetry::emit(
                "stream_started",
                serde_json::json!({"helper_pid":helper_pid, "session":id}),
            );
            let weak = Arc::downgrade(recording);
            let client = self.client.clone();
            let key = self.key.clone();
            let (wake, rx) = mpsc::sync_channel(1);
            if thread::Builder::new()
                .name("nemo-audio".into())
                .spawn(move || send(client, base, key, id, weak, rx))
                .is_err()
            {
                return;
            }
            // Only the inference worker starts a stream. Keep the sender alive
            // through the final request by transferring it into RecordingHint.
            let _ = recording.stream.set(Stream { id, wake });
        }
        if let Some(stream) = recording.stream.get() {
            let _ = stream.wake.try_send(());
        }
    }
}

fn send(
    client: Client,
    base: String,
    key: String,
    id: usize,
    recording: Weak<RecordingPreview>,
    rx: mpsc::Receiver<()>,
) {
    let post = |path: &str| {
        client
            .post(format!("{base}/v1/audio/{path}"))
            .bearer_auth(&key)
            .header("X-Nemo-Session", id)
            .timeout(Duration::from_millis(500))
    };
    let mut offset = 0;
    while rx.recv().is_ok() {
        let Some((samples, rate)) = recording.upgrade().and_then(|r| r.tail(offset)) else {
            // Stop dropped the capture handle. The hint still owns the session.
            continue;
        };
        if samples.is_empty() {
            continue;
        }
        let Ok(wav) = audio::wav(&samples, rate) else {
            break;
        };
        let sent = post("chunk")
            .header("X-Nemo-Draft", "1")
            .header("X-Nemo-Offset", offset)
            .header("Content-Type", "audio/wav")
            .body(wav)
            .send();
        // Consume the acknowledgement so the next update can reuse the socket.
        let Ok(response) = sent.and_then(|r| r.error_for_status()) else {
            break;
        };
        let mut body = Vec::new();
        if response.take(256 * 1024).read_to_end(&mut body).is_err() {
            break;
        }
        if let Some(current) = recording.upgrade() {
            // Older helpers return {}. An absent or malformed draft is display-only.
            let ack = serde_json::from_slice::<serde_json::Value>(&body).ok();
            let ack = ack.unwrap_or_default();
            current.set_draft(
                ack["draft"].as_str().unwrap_or(""),
                ack["busy"].as_bool().unwrap_or(false),
            );
        }
        offset += samples.len();
    }
    if let Some(current) = recording.upgrade() {
        current.set_draft("", false);
    }
    // A failed chunk must not close the ID before the authoritative final
    // request arrives. Drain notifications until the last hint is dropped.
    for () in rx {}
    // Covers aborted capture, silence, failed delivery and normal completion.
    // The helper ignores cleanup for an already closed or superseded session.
    if let Ok(mut response) = post("cancel").send() {
        let _ = response.copy_to(&mut std::io::sink());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{backend::Process, config::Config, engines::Engines};
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        process::Command,
        sync::{Mutex, atomic::AtomicBool},
        time::Instant,
    };

    const WAIT: Duration = Duration::from_secs(3);

    struct Request {
        headers: String,
        body: Vec<u8>,
    }

    fn helper(fail_chunk: bool) -> (Engines, mpsc::Receiver<Request>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        listener.set_nonblocking(true).unwrap();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let deadline = Instant::now() + WAIT * 2;
            while Instant::now() < deadline {
                let Ok((mut socket, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                };
                socket.set_nonblocking(false).unwrap();
                socket.set_read_timeout(Some(WAIT)).unwrap();
                let mut reader = BufReader::new(&socket);
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut headers).unwrap(), 0);
                }
                let len = headers
                    .lines()
                    .find_map(|s| s.strip_prefix("content-length: "))
                    .unwrap_or("0")
                    .parse()
                    .unwrap();
                let mut body = vec![0; len];
                reader.read_exact(&mut body).unwrap();
                let cancel = headers.starts_with("POST /v1/audio/cancel ");
                let status = if fail_chunk && headers.starts_with("POST /v1/audio/chunk ") {
                    "503 Busy"
                } else {
                    "200 OK"
                };
                let reply = if headers.starts_with("POST /v1/audio/chunk ") {
                    r#"{"draft":"still speaking","busy":true}"#
                } else {
                    r#"{"text":"ok"}"#
                };
                write!(
                    socket,
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
                tx.send(Request { headers, body }).unwrap();
                if cancel {
                    return;
                }
            }
        });
        let config = Config {
            nemo_fast: true,
            ..Config::default()
        };
        let backend = Backend::new(config, Process::default()).unwrap();
        let key = backend.key.clone();
        let canceled = AtomicBool::new(false);
        backend
            .process
            .start(Command::new("/bin/sleep").arg("30"), &canceled)
            .unwrap();
        backend.process.mark_ready(base, &canceled).unwrap();
        (Engines::fake(backend, None), rx, key)
    }

    #[test]
    fn incremental_frames_match_final_wav_and_stop_keeps_session_alive() {
        let (mut engines, rx, key) = helper(false);
        let samples = Arc::new(Mutex::new(vec![0.1; 2205]));
        let recording = RecordingPreview::new(&samples, 44100);
        let session = format!("x-nemo-session: {}\r\n", recording.id);
        let mut pcm = vec![];
        for offset in [0, 2205] {
            engines.recording_work(&recording, audio::RecordingWork::Chunk);
            let req = rx.recv_timeout(WAIT).unwrap();
            assert!(req.headers.starts_with("POST /v1/audio/chunk "));
            assert!(
                req.headers
                    .contains(&format!("authorization: Bearer {key}"))
            );
            assert!(req.headers.contains(&session));
            assert!(req.headers.contains("x-nemo-draft: 1\r\n"));
            assert!(
                req.headers
                    .contains(&format!("x-nemo-offset: {offset}\r\n"))
            );
            assert_eq!(&req.body[24..28], &44100u32.to_le_bytes());
            pcm.extend_from_slice(&req.body[44..]);
            samples.lock().unwrap().extend(vec![-0.3; 2205]);
        }
        let deadline = Instant::now() + WAIT;
        while recording.draft().0.is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(recording.draft(), (Arc::from("still speaking"), true));
        assert!(RecordingPreview::new(&samples, 44100).draft().0.is_empty());
        let ready = recording.ready();
        drop(recording);
        let hint = ready.for_frames(6615);
        let wav = audio::wav(&samples.lock().unwrap(), 44100).unwrap();
        assert_eq!(pcm, wav[44..44 + 4410 * 2]);
        assert_eq!(
            engines
                .transcribe(wav.clone(), &AtomicBool::new(false), &hint)
                .unwrap(),
            "ok"
        );
        let req = rx.recv_timeout(WAIT).unwrap();
        assert!(req.headers.starts_with("POST /v1/audio/transcriptions "));
        assert!(req.headers.contains(&session));
        assert!(req.headers.contains("content-type: audio/wav"));
        assert_eq!(req.body, wav);
        drop(hint);
        assert!(
            rx.recv_timeout(WAIT)
                .unwrap()
                .headers
                .starts_with("POST /v1/audio/cancel ")
        );
    }

    #[test]
    fn aborted_recording_releases_helper_session() {
        let (engines, rx, _) = helper(false);
        let samples = Arc::new(Mutex::new(vec![0.4; 800]));
        let recording = RecordingPreview::new(&samples, 16000);
        engines.recording_work(&recording, audio::RecordingWork::Chunk);
        let _ = rx.recv_timeout(WAIT).unwrap();
        let id = recording.id;
        drop(recording);
        let req = rx.recv_timeout(WAIT).unwrap();
        assert!(req.headers.starts_with("POST /v1/audio/cancel "));
        assert!(req.headers.contains(&format!("x-nemo-session: {id}\r\n")));
    }

    #[test]
    fn rejected_chunk_still_sends_complete_recording() {
        let (mut engines, rx, _) = helper(true);
        let samples = Arc::new(Mutex::new(vec![0.2; 8000]));
        let recording = RecordingPreview::new(&samples, 16000);
        engines.recording_work(&recording, audio::RecordingWork::Chunk);
        assert!(rx.recv_timeout(WAIT).unwrap().headers.contains("/chunk "));
        let hint = recording.ready().for_frames(8000);
        let wav = audio::wav(&samples.lock().unwrap(), 16000).unwrap();
        assert_eq!(
            engines
                .transcribe(wav.clone(), &AtomicBool::new(false), &hint)
                .unwrap(),
            "ok"
        );
        let req = rx.recv_timeout(WAIT).unwrap();
        assert!(req.headers.contains("/transcriptions "));
        assert!(req.headers.contains("content-type: audio/wav"));
        assert_eq!(req.body, wav);
        drop(recording);
        drop(hint);
        assert!(rx.recv_timeout(WAIT).unwrap().headers.contains("/cancel "));
    }
}
