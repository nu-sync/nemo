//! Explicit, isolated packaged startup measurement. No engine, files or delivery.
//! The real audio worker emits Ready and produces resampled chunks in memory.
use super::*;
use crate::{
    audio_devices::native::size,
    paths::app_bundle_path,
    state::{CancelTarget, DaemonState},
};
use std::{env, path::PathBuf};

pub fn run() -> Result<()> {
    ensure!(
        env::var("NEMO_TEST_MICROPHONE").as_deref() == Ok("1"),
        "requires microphone approval and NEMO_TEST_MICROPHONE=1"
    );
    let trials = env::var("NEMO_TEST_PAIRS")
        .unwrap_or_else(|_| "1".into())
        .parse::<usize>()?;
    ensure!((1..=20).contains(&trials), "expected 1 through 20 trials");
    let app = PathBuf::from(env::var("NEMO_APP_PATH")?);
    let data = PathBuf::from(env::var("NEMO_DATA_DIR")?);
    let home = PathBuf::from(env::var("HOME")?);
    ensure!(
        app.is_absolute()
            && data.is_absolute()
            && app_bundle_path(&env::current_exe()?)
                .context("run from a package")?
                .canonicalize()?
                == app.canonicalize()?
            && app.canonicalize()? != home.join("Applications/Nemo.app")
            && data.canonicalize()? != home.join("Library/Application Support/Nemo"),
        "requires an isolated Nemo.app and data directory"
    );
    ensure!(
        crate::permissions::PermissionsSnapshot::current().recording_allowed(),
        "microphone permission required"
    );
    let input = Inputs::capture_device(None, true)?;
    let idle = || -> Result<()> {
        let current = Inputs::capture_device(None, true)?;
        ensure!(
            current.microphone == input.microphone
                && current.builtin_input_only()?
                && current.current_input_format().is_some_and(|f| {
                    f.channels() == 1
                        && f.sample_rate() == 48000
                        && f.sample_format() == cpal::SampleFormat::F32
                })
                && !current.running_somewhere()?
                && size(&current)? == 512,
            "expected the same idle built-in 48 kHz mono microphone with 512-frame buffer"
        );
        Ok(())
    };
    idle()?;
    let selected = match env::var("NEMO_TEST_INPUT_SELECTION").as_deref() {
        Ok("default") => None,
        Ok("disconnected") => Some(Microphone {
            id: "coreaudio:nemo-probe-unavailable".into(),
            name: "Disconnected probe microphone".into(),
        }),
        Err(env::VarError::NotPresent) => Some(input.microphone.clone()),
        _ => bail!("unknown probe input selection"),
    };
    let (sink, commands, _reader) = EngineWorkerHandle::probe_sink()?;
    let (tx, events) = mpsc::channel();
    let mut worker = AudioWorker::spawn(
        super::packaged_backend(),
        sink,
        Telemetry::start(None, true, None)?,
        Arc::new(move |event| {
            let _ = tx.send((Instant::now(), event));
        }),
    )?;
    let mut state = DaemonState::new();
    let receive = || {
        events
            .recv_timeout(Duration::from_secs(2))
            .context("audio worker timed out")
    };
    let ms = |d: Duration| d.as_secs_f64() * 1000.;
    for trial in 0..trials {
        thread::sleep(Duration::from_millis(200));
        idle()?;
        ensure!(!worker.is_gate_open(), "gate open while idle");
        let (handle, permit) = state.begin_start().context("session busy")?;
        let id = handle.session_id;
        let start = permit.context().requested;
        worker.start(permit, selected.clone(), false, handle.canceled);
        let (opened, event) = receive()?;
        match event {
            AudioEvent::Started {
                session_id,
                microphone,
                sample_rate: 48000,
            } if session_id == id && microphone == input.microphone => {
                ensure!(state.on_recording_started(id, opened), "stale start");
            }
            other => bail!("unexpected start event {other:?}"),
        }
        let ready = match receive()?.1 {
            AudioEvent::Ready {
                session_id,
                accepted_at,
            } if session_id == id => accepted_at,
            other => bail!("expected first input, got {other:?}"),
        };
        ensure!(
            worker.is_gate_open() && input.running_somewhere()?,
            "no active input"
        );
        let frames = size(&input)?;
        thread::sleep(Duration::from_millis(300));
        let cancel = Instant::now();
        ensure!(
            state.request_cancel() == CancelTarget::Recording(id),
            "cancel failed"
        );
        worker.cancel(id);
        let (closed, event) = receive()?;
        match event {
            AudioEvent::Canceled { receipt } if receipt.session_id() == id => {
                state.on_audio_canceled(receipt);
            }
            other => bail!("expected closure, got {other:?}"),
        }
        ensure!(
            !worker.is_gate_open() && !input.running_somewhere()? && size(&input)? == 512,
            "microphone still active or buffer not restored"
        );
        // Cancellation is ordered after all chunks on the worker's FIFO.
        let mut offset = 0;
        let mut leading_zeros = 0;
        loop {
            match commands.try_recv().context("missing cancellation")? {
                EngineCmd::AudioChunk {
                    session_id,
                    sample_offset,
                    samples,
                    ..
                } if session_id == id => {
                    ensure!(
                        sample_offset == offset && samples.iter().all(|x| x.is_finite()),
                        "invalid audio chunk"
                    );
                    if leading_zeros == offset {
                        leading_zeros += samples.iter().take_while(|&&x| x == 0.).count() as u64;
                    }
                    offset += samples.len() as u64;
                }
                EngineCmd::CancelSession { session_id } if session_id == id => break,
                _ => bail!("unexpected command in capture probe"),
            }
        }
        state.on_session_finished(id);
        ensure!(
            !state.is_busy() && offset > leading_zeros,
            "missing nonzero audio or incomplete cancel"
        );
        println!(
            "{}",
            serde_json::json!({
                "trial": trial, "frames": frames, "open_ms": ms(opened-start),
                "ready_ms": ms(ready-start), "close_ms": ms(closed-cancel),
                "leading_zeros_16k": leading_zeros, "samples_16k": offset,
            })
        );
    }
    thread::sleep(Duration::from_millis(200));
    idle()?;
    worker.shutdown();
    idle()
}
