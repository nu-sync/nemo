//! Worktree-only, one utterance. No global shortcut, paste, login item or daemon.
use super::*;
use crate::{audio, backend, config::Config, engines::Engines, output, permissions, replay};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

enum Update {
    Audio(f32, (Arc<str>, bool)),
    Finishing,
}

pub fn demo(config: Config, wav: Option<PathBuf>, frames: Option<PathBuf>) -> Result<()> {
    ensure!(config.nemo_fast, "Select Nemo Fast for this prototype");
    if let Some(dir) = &frames {
        std::fs::create_dir_all(dir)?;
    }
    let mut events = EventLoopBuilder::<()>::new().build();
    events.set_activation_policy(ActivationPolicy::Accessory);
    events.set_activate_ignoring_other_apps(false);
    let stop = Arc::new(AtomicBool::new(false));
    let cancel = Arc::new(AtomicBool::new(false));
    let interrupt = cancel.clone();
    ctrlc::set_handler(move || interrupt.store(true, Ordering::Release))?;
    let (done, abort) = (stop.clone(), cancel.clone());
    let mut ui = Indicator::new(move |action| match action {
        Action::Stop => done.store(true, Ordering::Release),
        Action::Cancel => abort.store(true, Ordering::Release),
    });
    ui.set_theme(config.theme);
    ui.offscreen = frames.is_some();
    let (tx, rx) = mpsc::channel();
    let replaying = wav.is_some();
    let worker = thread::spawn(move || -> Result<Option<String>> {
        let mut engines = Engines::new(
            config.clone(),
            backend::Process::default(),
            Default::default(),
        )?;
        eprintln!("Loading Nemo Fast…");
        engines.ready(&cancel)?;
        if let Some(path) = wav {
            let result = replay::with_frames(
                &path,
                replay::Input::Recording,
                &mut engines,
                &config,
                &cancel,
                |level, preview| {
                    let _ = tx.send(Update::Audio(level, preview.draft()));
                },
            )?;
            return Ok(Some(result.formatted));
        }
        if permissions::Snapshot::current().microphone == permissions::Microphone::NotDetermined {
            let (ready, wait) = mpsc::channel();
            permissions::request_microphone(move || {
                let _ = ready.send(());
            });
            loop {
                match wait.recv_timeout(Duration::from_millis(100)) {
                    Ok(()) => break,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        anyhow::bail!("Microphone prompt closed")
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) if cancel.load(Ordering::Acquire) => {
                        return Ok(None);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                }
            }
        }
        ensure!(
            permissions::Snapshot::current().microphone == permissions::Microphone::Authorized,
            "Allow microphone access in System Settings, then try again"
        );
        let (work, pending) = mpsc::channel();
        let mic = audio::Recording::start(
            crate::config::FAST_LIMIT,
            config.microphone.as_ref(),
            Some(audio::RecordingCallback {
                stream: true,
                submit: Arc::new(move |weak, kind| {
                    let _ = work.send((weak, kind));
                }),
            }),
        )?;
        eprintln!("Listening. Click ■ to finish or × to discard. Only the final text prints here.");
        let started = Instant::now();
        let preview = mic.preview.as_ref().context("No stream")?;
        while !stop.load(Ordering::Acquire) && started.elapsed() < crate::config::FAST_LIMIT {
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            if let Some(error) = mic.error() {
                anyhow::bail!("{error}");
            }
            for (weak, kind) in pending.try_iter() {
                if let Some(r) = weak.upgrade() {
                    engines.recording_work(&r, kind);
                }
            }
            tx.send(Update::Audio(mic.take_level(), preview.draft()))?;
            thread::sleep(Duration::from_millis(10));
        }
        tx.send(Update::Finishing)?;
        let ready = preview.ready();
        let (result, _mic) = mic.finish(ready);
        let recording = result?;
        let text = engines.transcribe(recording.wav, &cancel, &recording.hint)?;
        Ok(Some(
            output::format_transcript(&text, config.remove_trailing_period).to_owned(),
        ))
    });
    let mut level = 0f32;
    let mut count = 0;
    let mut frame = 0;
    let mut timeline = frames
        .as_ref()
        .map(|dir| std::fs::File::create(dir.join("frames.tsv")))
        .transpose()?;

    let mut render = Ok(());
    events.run_return(|event, _, flow| {
        if matches!(event, Event::LoopDestroyed) {
            return;
        }
        for update in rx.try_iter() {
            match update {
                Update::Finishing => ui.set_phase(Phase::Transcribing),
                Update::Audio(rms, state) => {
                    ui.set_phase(Phase::Recording);
                    if replaying && !ui.offscreen {
                        ui.overlay.stop.setHidden(true);
                    }
                    level = level.max(rms);
                    let changed = state.0 != ui.overlay.draft.current;
                    ui.recording(ui.started, state);
                    if changed {
                        count += 1;
                    }
                }
            }
        }
        let due = ui.phase == Phase::Recording && Instant::now() >= ui.next_frame;
        ui.animate(|| std::mem::take(&mut level));
        if due
            && let (Some(dir), Some(log)) = (&frames, &mut timeline)
            && render.is_ok()
        {
            use std::io::Write;
            let time = ui.started.elapsed().as_secs_f64();
            let busy = ui.overlay.view.ivars().borrow().busy;
            let caption = if ui.overlay.draft.current.is_empty() {
                0
            } else {
                count
            };
            let image = format!("overlay-{frame:06}.png");
            render = ui.snapshot(&dir.join(&image)).and_then(|_| {
                writeln!(log, "{time:.6}\t{image}\t{caption}\t{busy}")?;
                Ok(())
            });
            frame += 1;
        }
        *flow = if worker.is_finished() {
            ControlFlow::Exit
        } else {
            ControlFlow::WaitUntil(Instant::now() + FRAME_INTERVAL)
        };
    });
    ui.set_phase(Phase::Hidden);
    let result = worker
        .join()
        .map_err(|_| anyhow::anyhow!("Demo worker stopped"))??;
    render?;
    if let Some(text) = result {
        if let Some(dir) = frames {
            // Only explicit WAV exports retain frames. The ending card shows
            // the authoritative result without synthesizing a paste.
            let mut style = ui.overlay.theme.style();
            style.layout = crate::theme::Layout::Heading;
            let draft = &mut ui.overlay.draft;
            draft.configure(style);
            draft.tag.setStringValue(&NSString::from_str("Final"));
            draft.update(text.as_str().into(), Instant::now(), false);
            let height = draft.layout(WIDTH, 0., 100_000.);
            ui.panel.setContentSize(NSSize::new(WIDTH, height));
            ui.snapshot(&dir.join("final.png"))?;
        }
        println!("{text}");
    }
    Ok(())
}
