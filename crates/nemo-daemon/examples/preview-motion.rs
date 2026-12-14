//! Visible AppKit profiling fixture. Only synthetic text and levels reach the panel.
//! Run with `mbx run --release -p nemo-daemon --example preview-motion -- --fps 120`.
//! Display callbacks measure pacing, not actual presentation. Check the latter
//! with Instruments' Animation Hitches template on the same release executable.
mod comparison;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use nemo_daemon::{
    capture::{VoiceBin, VoiceFrame},
    preferences::{PreferencesAction, PreferencesWindow},
    preview::{Edge, Edit, OverlayPhase, OverlaySnapshot, Palette, Shape, Waveform},
    state::Activity,
    ui::{OverlayController, display_link::LiveOverlay},
};
use objc2::MainThreadMarker;
use serde_json::{Value, json};
use std::{
    cell::{Cell, OnceCell, RefCell},
    mem::MaybeUninit,
    rc::Rc,
    time::{Duration, Instant},
};
use tao::{
    event::{Event, StartCause, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    keyboard::Key,
    platform::{
        macos::{ActivationPolicy, EventLoopExtMacOS},
        run_return::EventLoopExtRunReturn,
    },
};

#[derive(Parser)]
struct Options {
    #[arg(long, default_value = "Aurora")]
    preset: String,
    #[arg(long)]
    shape: Option<String>,
    #[arg(long)]
    waveform: Option<String>,
    /// Show the real picker with no microphone, paste target or settings writes.
    #[arg(long)]
    picker: bool,
    /// Rotate through presets during playback, independently of draft events.
    #[arg(long)]
    cycle: bool,
    #[arg(long, default_value = "bottom", value_parser = ["top", "bottom"])]
    edge: String,
    #[arg(long, default_value_t = 120)]
    fps: u32,
    /// Seconds of active playback, with one full recording every five seconds.
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..=300))]
    duration: u64,
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u64).range(1..=60))]
    idle_seconds: u64,
    #[arg(long)]
    meter_only: bool,
    /// Play the gallery script using its 22-second synthetic PCM fixture.
    #[arg(long)]
    synthetic_pcm: Option<std::path::PathBuf>,
    /// Order the panel out behind AppKit's back this long after the start.
    #[arg(long)]
    lose_window_ms: Option<u64>,
    /// Make this many reorders fail after the loss, to force a new window.
    #[arg(long, default_value_t = 0)]
    ignore_reorders: u8,
}

enum DemoEvent {
    Edit(Edit),
    Stop,
}

struct Usage {
    at: Instant,
    cpu: f64,
    package: u64,
    interrupts: u64,
}

impl Usage {
    fn sample() -> Self {
        let mut cpu = MaybeUninit::<libc::timespec>::uninit();
        let mut usage = MaybeUninit::<libc::rusage_info_v0>::uninit();
        // SAFETY: Both output buffers match the requested Darwin API and flavor.
        // Read them only on success, using process CPU time in seconds.
        unsafe {
            assert_eq!(
                libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, cpu.as_mut_ptr()),
                0
            );
            assert_eq!(
                libc::proc_pid_rusage(
                    libc::getpid(),
                    libc::RUSAGE_INFO_V0,
                    usage.as_mut_ptr().cast()
                ),
                0
            );
            let cpu = cpu.assume_init();
            let usage = usage.assume_init();
            Self {
                at: Instant::now(),
                cpu: cpu.tv_sec as f64 + cpu.tv_nsec as f64 * 1e-9,
                package: usage.ri_pkg_idle_wkups,
                interrupts: usage.ri_interrupt_wkups,
            }
        }
    }

    fn since(&self, start: &Self, callbacks: usize) -> Value {
        let seconds = (self.at - start.at).as_secs_f64();
        json!({
            "seconds": seconds, "callbacks": callbacks,
            "cpu_percent_one_core": 100. * (self.cpu - start.cpu) / seconds,
            "package_idle_wakeups": self.package - start.package,
            "interrupt_wakeups": self.interrupts - start.interrupts,
        })
    }
}

fn intervals(mut ms: Vec<f64>) -> Value {
    ms.sort_unstable_by(f64::total_cmp);
    let p = |percent: usize| ms[(ms.len() * percent).div_ceil(100) - 1];
    json!({"n": ms.len(), "p50": p(50), "p95": p(95), "p99": p(99), "max": p(100)})
}

fn main() -> Result<()> {
    let options = Options::parse();
    ensure!(matches!(options.fps, 60 | 120), "Choose --fps 60 or 120");
    let preset = *Palette::ALL
        .iter()
        .find(|color| color.label().eq_ignore_ascii_case(&options.preset))
        .context("Unknown preset")?;
    let edge = if options.edge == "top" {
        Edge::Top
    } else {
        Edge::Bottom
    };
    let mut appearance = preset.preset(edge);
    if let Some(name) = &options.shape {
        appearance.shape = *Shape::ALL
            .iter()
            .find(|shape| shape.label().eq_ignore_ascii_case(name))
            .context("Unknown shape")?;
    }
    if let Some(name) = &options.waveform {
        appearance.waveform = *Waveform::ALL
            .iter()
            .find(|wave| wave.label().eq_ignore_ascii_case(name))
            .context("Unknown waveform")?;
    }
    let mut events = EventLoopBuilder::<DemoEvent>::with_user_event().build();
    events.set_activation_policy(ActivationPolicy::Accessory);
    events.set_activate_ignoring_other_apps(false);
    let mtm = MainThreadMarker::new().context("Run on the main thread")?;
    let stop_proxy = events.create_proxy();
    let panel = OverlayController::new(
        move |_| {
            let _ = stop_proxy.send_event(DemoEvent::Stop);
        },
        mtm,
    );
    let picker = if options.picker {
        let proxy = events.create_proxy();
        let window = PreferencesWindow::new(&events, move |action| {
            if let PreferencesAction::EditPreview(edit) = action {
                let _ = proxy.send_event(DemoEvent::Edit(edit));
            }
        })?;
        window.show_preview_example(appearance, !options.meter_only);
        Some(window)
    } else {
        None
    };
    let update =
        |activity, words: &str| OverlaySnapshot::from_state(activity, !options.meter_only, words);
    let idle = update(Activity::Idle, "");
    let stress = [
        (0, update(Activity::Starting, "")),
        (180, update(Activity::Recording, "")),
        (620, update(Activity::Recording, "Move the review")),
        (
            1100,
            update(Activity::Recording, "Move the review to Tuesday"),
        ),
        (
            2350,
            update(Activity::Recording, "Move the review to Thursday at three."),
        ),
        (
            3100,
            update(
                Activity::Recording,
                &"Bring the drawings and notes to the review. ".repeat(16),
            ),
        ),
        (
            4000,
            update(
                Activity::Recording,
                &"Bring all the revised drawings to the review. ".repeat(18),
            ),
        ),
        (4560, update(Activity::Transcribing, "")),
    ];
    let (script, length, speech) = if let Some(input) = options.synthetic_pcm.as_deref() {
        let cues = comparison::timeline(!options.meter_only)
            .into_iter()
            .map(|(frame, snapshot, _)| (u64::from(frame * 1000 / comparison::FPS), snapshot))
            .collect();
        let length = u64::from(comparison::COUNT / comparison::FPS);
        (cues, length, Some(comparison::speech_bins(Some(input))?))
    } else {
        (stress.to_vec(), 5, None)
    };
    let before = Rc::new(OnceCell::<Usage>::new());
    let samples = Rc::new(RefCell::new(Vec::with_capacity(
        (options.duration * 125) as usize,
    )));
    let level = {
        let before = before.clone();
        let cursor = Cell::new(0_usize);
        move || {
            let elapsed = before.get().expect("Recorded after startup").at.elapsed();
            // The audio worker generally drains every 10 ms.
            let end = elapsed.as_millis() as usize / 10 * 2;
            let mut voice = VoiceFrame::default();
            let begin = cursor
                .replace(end)
                .max(end.saturating_sub(voice.bins.len()));
            for i in begin..end {
                let ms = i * 5 % 5000;
                if let Some(speech) = &speech {
                    voice.bins[voice.count] = speech[i % speech.len()];
                } else if (180..1450).contains(&ms) || (2100..4560).contains(&ms) {
                    let t = ms as f32 / 1000.;
                    let rms = 0.075 * (t * 12.).sin().powi(2) * (t * 5.).cos().abs();
                    voice.bins[voice.count] = VoiceBin {
                        rms,
                        high: rms * (1.8 + 0.6 * (t * 73.).sin()),
                        low: rms * (1.8 + 0.6 * (t * 61.).cos()),
                    };
                }
                voice.count += 1;
            }
            voice
        }
    };
    // Observe every display callback, including any stray ticks after dismissal.
    // The production driver alone decides when to pause its display link.
    let overlay = LiveOverlay::with_observer(panel, level, options.fps, {
        let samples = samples.clone();
        move |target| samples.borrow_mut().push((Instant::now(), target))
    });
    // Time each repair from the simulated loss.
    let lost = Rc::new(Cell::new(None::<Instant>));
    let repairs = Rc::new(RefCell::new(Vec::new()));
    overlay.observe_presence({
        let (lost, repairs) = (lost.clone(), repairs.clone());
        move |report| {
            let after_ms = lost.get().map(|at| at.elapsed().as_secs_f64() * 1000.);
            repairs.borrow_mut().push(json!({
                "repair": report.repair.as_str(), "misses": report.misses,
                "appkit_visible": report.appkit_visible,
                "appkit_on_active_space": report.appkit_on_active_space,
                "after_loss_ms": after_ms,
            }));
        }
    });
    let mut lose_at = options.lose_window_ms.map(Duration::from_millis);
    let mut active = None;
    let mut hidden = None;
    let mut end = None;
    let mut cue = 0_usize;
    let mut cycle = Duration::ZERO;
    let mut ready = None;
    let duration = Duration::from_secs(options.duration);
    let mut deadline = Instant::now();
    let mut interrupted = false;
    let mut current = &idle;
    let mut switches = 0;
    let mut switch_ms = Vec::new();
    let mut next_switch = options.cycle.then_some(Duration::from_millis(500));
    events.run_return(|event, _, control| {
        let mut edit = None;
        match event {
            Event::UserEvent(DemoEvent::Edit(change)) => edit = Some(change),
            Event::UserEvent(DemoEvent::Stop)
            | Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                interrupted = true;
                *control = ControlFlow::Exit;
                return;
            }
            Event::WindowEvent {
                event: WindowEvent::KeyboardInput { event, .. },
                ..
            } if event.logical_key == Key::Escape => {
                interrupted = true;
                *control = ControlFlow::Exit;
                return;
            }
            Event::MainEventsCleared
            | Event::NewEvents(StartCause::Init | StartCause::ResumeTimeReached { .. }) => {}
            _ => return,
        }
        let start = before.get_or_init(Usage::sample).at;
        let now = Instant::now();
        if now < start + duration {
            // Content changes arrive on event deadlines, independently of the renderer.
            while start + cycle + Duration::from_millis(script[cue].0) <= now {
                if cue == 0 && !cycle.is_zero() {
                    overlay.apply(&idle, appearance, None, None);
                }
                let (ms, snapshot) = &script[cue];
                match snapshot.phase {
                    OverlayPhase::Starting | OverlayPhase::Hidden => ready = None,
                    OverlayPhase::Recording if ready.is_none() => {
                        ready = Some(start + cycle + Duration::from_millis(*ms));
                    }
                    _ => {}
                }
                current = snapshot;
                overlay.apply(snapshot, appearance, ready, None);
                cue += 1;
                if cue == script.len() {
                    cycle += Duration::from_secs(length);
                    cue = 0;
                }
            }
            deadline = start + duration.min(cycle + Duration::from_millis(script[cue].0));
            if let Some(at) = lose_at {
                if now >= start + at {
                    lose_at = None;
                    lost.set(Some(Instant::now()));
                    overlay.lose_window_for_test(options.ignore_reorders);
                } else {
                    deadline = deadline.min(start + at);
                }
            }
            if let Some(at) = &mut next_switch {
                if now >= start + *at {
                    edit = Some(Edit::Preset(
                        Palette::ALL[(switches + 1) % Palette::ALL.len()],
                    ));
                    *at += Duration::from_millis(500);
                }
                deadline = deadline.min(start + *at);
            }
            if let Some(edit) = edit {
                let begin = Instant::now();
                switches += 1;
                appearance = edit.apply(appearance);
                overlay.apply(current, appearance, ready, None);
                if let Some(window) = &picker {
                    window.apply_preview(appearance, !options.meter_only);
                }
                switch_ms.push(begin.elapsed().as_secs_f64() * 1000.);
            }
        } else if active.is_none() {
            active = Some(Usage::sample());
            if let Some(window) = &picker {
                window.hide();
            }
            overlay.apply(&idle, appearance, None, None);
            deadline = Instant::now() + Duration::from_millis(350);
        } else if now >= deadline {
            if hidden.is_none() {
                hidden = Some(Usage::sample());
                deadline = Instant::now() + Duration::from_secs(options.idle_seconds);
            } else {
                end = Some(Usage::sample());
                *control = ControlFlow::Exit;
                return;
            }
        }
        *control = ControlFlow::WaitUntil(
            overlay
                .poll_deadline(now)
                .map_or(deadline, |d| d.min(deadline)),
        );
    });
    if interrupted {
        return Ok(());
    }
    let end = end.context("Run interrupted")?;
    let active = active.context("Active run interrupted")?;
    let hidden = hidden.context("Hidden run interrupted")?;
    let samples = samples.borrow();
    let idle_callbacks = samples
        .iter()
        .filter(|(time, _)| *time >= hidden.at && *time < end.at)
        .count();
    let samples = &samples[..samples.partition_point(|(time, _)| *time < active.at)];
    ensure!(
        samples.len() >= 2,
        "No display callbacks on the visible panel"
    );
    let elapsed = (samples.last().unwrap().0 - samples[0].0).as_secs_f64();
    let callbacks = samples
        .windows(2)
        .map(|s| (s[1].0 - s[0].0).as_secs_f64() * 1000.);
    let targets = samples.windows(2).map(|s| (s[1].1 - s[0].1) * 1000.);
    let late: Vec<_> = samples
        .windows(2)
        .filter_map(|s| {
            let ms = (s[1].1 - s[0].1) * 1000.;
            (ms > 1500. / f64::from(options.fps)).then(|| json!({
            "at_ms": s[0].0.duration_since(before.get().unwrap().at).as_millis(), "gap_ms": ms
        }))
        })
        .collect();
    let missed: usize = targets
        .clone()
        .map(|dt| ((dt * f64::from(options.fps) / 1000.).round() as usize).saturating_sub(1))
        .sum();
    println!(
        "{}",
        json!({
            "appearance": appearance, "switches": switches, "picker": options.picker,
            "requested_hz": options.fps, "meter_only": options.meter_only,
            "active": active.since(before.get().context("No startup")?, samples.len()),
            "hidden": end.since(&hidden, idle_callbacks),
            "callback_hz": (samples.len() - 1) as f64 / elapsed,
            "callback_ms": intervals(callbacks.collect()), "target_ms": intervals(targets.collect()),
            "missed_requested_slots": missed, "late_targets": late,
            "switch_ms": (!switch_ms.is_empty()).then(|| intervals(switch_ms)),
            "repairs": *repairs.borrow(),
        })
    );
    ensure!(
        idle_callbacks == 0,
        "Received {idle_callbacks} display callbacks after dismissal"
    );
    Ok(())
}
