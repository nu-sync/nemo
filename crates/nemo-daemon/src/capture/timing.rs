//! Explicitly opted-in, local microphone timing. Never log or persist samples.
//! Keep the real permit, SPSC and first-input polling. Omit the UI and engine.
use super::*;
use crate::state::DaemonState;

#[test]
#[ignore = "activates the built-in microphone briefly for each trial"]
fn compare_startup() -> Result<()> {
    ensure!(
        std::env::var("NEMO_TEST_MICROPHONE").as_deref() == Ok("1"),
        "requires permission and NEMO_TEST_MICROPHONE=1"
    );
    let pairs = std::env::var("NEMO_TEST_PAIRS")
        .unwrap_or_else(|_| "5".into())
        .parse::<usize>()?;
    ensure!((1..=100).contains(&pairs), "expected 1 through 100 pairs");
    let idle_ms = std::env::var("NEMO_TEST_IDLE_MS")
        .unwrap_or_else(|_| "100".into())
        .parse::<u64>()?;
    ensure!(
        (100..=10000).contains(&idle_ms),
        "expected 100 to 10000 ms idle"
    );
    let input = Inputs::capture_device(None, true)?;
    let format = input
        .current_input_format()
        .context("unknown input format")?;
    ensure!(
        input.builtin_input_only()?
            && format.channels() == 1
            && format.sample_format() == cpal::SampleFormat::F32,
        "requires a built-in input-only microphone with mono float PCM"
    );
    let mut state = DaemonState::new();
    for pair in 0..pairs {
        for native in [pair % 2 != 0, pair % 2 == 0] {
            let current = Inputs::capture_device(None, true)?;
            ensure!(
                current.microphone.id == input.microphone.id
                    && current.builtin_input_only()?
                    && current.current_input_format().as_ref() == Some(&format),
                "input changed"
            );
            ensure!(!current.running_somewhere()?, "microphone already active");
            trial(&mut state, &current, pair, native, idle_ms)?;
        }
    }
    Ok(())
}

fn trial(
    state: &mut DaemonState,
    input: &CaptureDevice,
    pair: usize,
    native: bool,
    idle_ms: u64,
) -> Result<()> {
    let (producer, consumer) = spsc::channel::<f32>(SPSC_CAPACITY);
    let active = Arc::new(AtomicBool::new(true));
    let dropped = Arc::new(AtomicU64::new(0));
    let error = Arc::new(AtomicBool::new(false));
    let mut samples = Vec::with_capacity(4096);
    let (_sender, receiver) = mpsc::channel::<()>();
    let path = if native {
        InputPath::Native
    } else {
        InputPath::CompareCpal
    };
    let (handle, permit) = state.begin_start().context("previous stream still open")?;
    let start = permit.context().requested;
    let (mic, rate, guard, times) = CoreAudioCapture::open_device_stream(
        Some(&input.microphone),
        producer,
        active.clone(),
        handle.canceled,
        dropped.clone(),
        error.clone(),
        path,
    )?;
    let opened = Instant::now();
    ensure!(
        mic.id == input.microphone.id && times.native == native && times.config.fast_path,
        "unexpected route or fallback"
    );
    let stream = LiveStream::new(permit, rate, mic, guard);
    let mut first = None;
    let mut first_frames = 0;
    let mut signal = None;
    let mut zero_frames = 0;
    let mut leading_zeros = 0;
    let mut longest_zero_run = 0;
    let mut total_frames = 0;
    let observe = std::env::var("NEMO_TEST_OBSERVE").as_deref() == Ok("1");
    while opened.elapsed() < Duration::from_millis(if observe { 300 } else { 250 })
        && !error.load(Ordering::Acquire)
    {
        samples.clear();
        let count = consumer.drain_into(&mut samples);
        if count > 0 {
            let now = Instant::now();
            if first.is_none() {
                first = Some(now);
                first_frames = count;
            }
            ensure!(samples.iter().all(|v| v.is_finite()), "invalid input");
            for &sample in &samples {
                total_frames += 1;
                if sample == 0. {
                    zero_frames += 1;
                    longest_zero_run = longest_zero_run.max(zero_frames);
                    if signal.is_none() {
                        leading_zeros += 1;
                    }
                } else {
                    signal.get_or_insert(now);
                    zero_frames = 0;
                }
            }
            if !observe && signal.is_some() {
                break;
            }
        }
        let _ = receiver.recv_timeout(FIRST_INPUT_INTERVAL);
    }
    let running = input.running_somewhere();
    active.store(false, Ordering::Release);
    let stopping = Instant::now();
    let receipt = stream.close();
    let closed = Instant::now();
    state.on_audio_terminated(receipt);
    while input.running_somewhere()? {
        ensure!(
            stopping.elapsed() < Duration::from_secs(1),
            "device still active after close"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let idle = Instant::now();
    thread::sleep(Duration::from_millis(idle_ms));
    ensure!(!input.running_somewhere()?, "unexpected device activation");
    ensure!(
        consumer.try_recycle().is_some(),
        "callback still owns producer"
    );
    ensure!(running?, "device activity was not observable");
    ensure!(
        !error.load(Ordering::Acquire) && dropped.load(Ordering::Acquire) == 0,
        "capture failed or dropped samples"
    );
    let ms = |d: Duration| d.as_secs_f64() * 1000.;
    eprintln!(
        "{}",
        serde_json::json!({
            "leading_zeros": leading_zeros, "longest_zero_run": longest_zero_run,
            "total_frames": total_frames, "observe": observe, "pause_ms": idle_ms, "pair": pair, "native": native, "rate": rate, "first_frames": first_frames,
            "discovery_ms": times.discovery_ms, "cached": times.cached, "refreshed": times.refreshed,
            "config_ms": times.config.capability_ms + times.config.format_ms,
            "open_ms": ms(opened - start), "build_ms": times.build_ms, "play_ms": times.play_ms,
            "first_ms": first.map(|t| ms(t - start)), "nonzero_ms": signal.map(|t| ms(t - start)),
            "close_ms": ms(closed - stopping), "idle_ms": ms(idle - stopping)
        })
    );
    ensure!(
        signal.is_some(),
        "no nonzero input during observation; check permission and mute state"
    );
    Ok(())
}
