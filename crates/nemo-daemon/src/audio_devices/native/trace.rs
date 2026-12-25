//! Test-only timing of the device call and the first input timestamp.
//! No audio on disk. A new, stopped registration per trial, destroyed at Stop.
use super::*;
use crate::{
    capture::{LiveStream, rt_push_f32_mono},
    state::DaemonState,
};
use nemo_audio::spsc;
use objc2_core_audio_types::AudioTimeStampFlags;
use std::{
    sync::atomic::AtomicU64,
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

#[allow(deprecated)]
fn ticks() -> u64 {
    // SAFETY: reads the same host clock as AudioTimeStamp.mHostTime.
    unsafe { libc::mach_absolute_time() }
}

fn cpu_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the current thread clock writes to an initialized timespec.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) },
        0
    );
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[test]
#[ignore = "requires explicit approval for brief built-in microphone timing"]
#[allow(deprecated)]
fn device_start() -> Result<()> {
    ensure!(
        std::env::var("NEMO_TEST_MICROPHONE").as_deref() == Ok("1"),
        "microphone test not enabled"
    );
    let pairs = std::env::var("NEMO_TEST_PAIRS")
        .unwrap_or_else(|_| "2".into())
        .parse::<usize>()?;
    ensure!((1..=20).contains(&pairs), "expected 1..20 pairs");
    let mut clock = libc::mach_timebase_info { numer: 0, denom: 0 };
    // SAFETY: writable timebase structure.
    ensure!(
        unsafe { libc::mach_timebase_info(&mut clock) } == 0 && clock.denom > 0,
        "clock unavailable"
    );
    let scale = f64::from(clock.numer) / f64::from(clock.denom) / 1e6;
    let mut state = DaemonState::new();
    let input = Inputs::capture_device(None, true)?;
    let smaller = std::env::var("NEMO_TEST_CHANGE_BUFFER")
        .ok()
        .map(|s| s.parse::<u32>())
        .transpose()?;
    ensure!(
        matches!(smaller, None | Some(32 | 64 | 128 | 256)),
        "invalid test size"
    );
    for pair in 0..pairs {
        for prepared in [pair % 2 == 1, pair % 2 == 0] {
            if let Some(small) = smaller {
                let frames = if prepared { small } else { 512 };
                ensure!(
                    input.builtin_input_only()?
                        && !input.running_somewhere()?
                        && size(&input)? == 512,
                    "expected idle default 512"
                );
                let change = ticks();
                let mut restore = Restore::new(&input, 512, frames)?;
                let change_ms = (ticks() - change) as f64 * scale;
                let result = run(&mut state, &input, scale, pair, true, Some(frames));
                restore.finish()?;
                eprintln!("verified original 512 after {frames}, change_ms={change_ms}");
                result?;
            } else {
                run(&mut state, &input, scale, pair, prepared, None)?;
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Timing {
    callback: AtomicU64,
    host: AtomicU64,
    violations: AtomicU64,
    frames: AtomicU64,
    first_index: AtomicU64,
    index_valid: AtomicBool,
}

fn run(
    state: &mut DaemonState,
    input: &CaptureDevice,
    scale: f64,
    pair: usize,
    prepared: bool,
    requested: Option<u32>,
) -> Result<()> {
    let check = || -> Result<()> {
        let current = Inputs::capture_device(None, true)?;
        ensure!(
            input.hal_id == current.hal_id
                && input.microphone == current.microphone
                && current.builtin_input_only()?
                && !current.running_somewhere()?
                && current
                    .current_input_format()
                    .is_some_and(|f| f.sample_rate() == 48000
                        && f.channels() == 1
                        && f.sample_format() == cpal::SampleFormat::F32),
            "requires unchanged, idle built-in input"
        );
        Ok(())
    };
    check()?;
    let (tx, rx) = spsc::channel::<f32>(131072);
    let mut scratch = Vec::with_capacity(16384);
    let error = Arc::new(AtomicBool::new(false));
    let active = Arc::new(AtomicBool::new(false));
    let gate = active.clone();
    let stamps = Arc::new(Timing::default());
    let seen = stamps.clone();
    let arm = || {
        input.register_timed(48000, error.clone(), move |data, time| {
            if !gate.load(Ordering::Acquire) {
                seen.violations.fetch_add(1, Ordering::Relaxed);
                return;
            }
            if seen.callback.load(Ordering::Relaxed) == 0 {
                seen.callback.store(ticks(), Ordering::Release);
                if time.mFlags.contains(AudioTimeStampFlags::SampleTimeValid) {
                    seen.index_valid.store(true, Ordering::Release);
                    seen.first_index
                        .store(time.mSampleTime.to_bits(), Ordering::Release);
                }
                seen.frames.store(data.len() as u64, Ordering::Release);
                if time.mFlags.contains(AudioTimeStampFlags::HostTimeValid) {
                    seen.host.store(time.mHostTime, Ordering::Release);
                }
            }
            rt_push_f32_mono(data, &gate, &tx, &seen.violations);
        })
    };
    let mut request = || (ticks(), state.begin_start().context("previous stream open"));
    let (start, session, mut stream, setup) = if prepared {
        let reg = ticks();
        let stream = arm()?;
        let elapsed = ticks() - reg;
        ensure!(!input.running_somewhere()?, "registration activated input");
        thread::sleep(Duration::from_millis(100));
        ensure!(
            !input.running_somewhere()? && stamps.violations.load(Ordering::Acquire) == 0,
            "unexpected idle activity"
        );
        let (start, session) = request();
        (start, session?, stream, elapsed)
    } else {
        let (start, session) = request();
        (start, session?, arm()?, 0)
    };
    let (handle, permit) = session;
    check()?;
    ensure!(!handle.canceled.load(Ordering::Acquire), "cancelled");
    active.store(true, Ordering::Release);
    let scheduled = std::env::var("NEMO_TEST_SCHEDULE").as_deref() == Ok("1") && prepared;
    let wall = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
    let cpu = cpu_ns();
    let call = ticks();
    let aligned = if scheduled {
        // SAFETY: numeric fields admit zero initialization. Only host time is marked valid.
        let mut when: AudioTimeStamp = unsafe { std::mem::zeroed() };
        when.mFlags = AudioTimeStampFlags::HostTimeValid;
        when.mHostTime = call;
        // SAFETY: use this owned registration and writable timestamp for input only.
        let status = unsafe {
            objc2_core_audio::AudioDeviceStartAtTime(
                stream.device,
                stream.id,
                NonNull::from(&mut when),
                objc2_core_audio::kAudioDeviceStartTimeIsInputFlag,
            )
        };
        ensure!(status == 0, "scheduled start failed {status:#x}");
        stream.started = true;
        Some(when.mHostTime)
    } else {
        stream.start()?;
        None
    };
    let returned = ticks();
    let cpu_ms = (cpu_ns() - cpu) as f64 / 1e6;
    let live = LiveStream::new(permit, 48000, input.microphone.clone(), Box::new(stream));
    let mut first = None;
    let mut signal = None;
    let duration = Instant::now();
    while duration.elapsed() < Duration::from_millis(300) && !error.load(Ordering::Acquire) {
        scratch.clear();
        if rx.drain_into(&mut scratch) > 0 {
            let now = ticks();
            first.get_or_insert(now);
            ensure!(scratch.iter().all(|x| x.is_finite()), "invalid data");
            if scratch.iter().any(|x| *x != 0.) {
                signal.get_or_insert(now);
            }
        }
        thread::sleep(Duration::from_millis(1));
    }
    let actual = size(input);
    let running = input.running_somewhere();
    active.store(false, Ordering::Release);
    let stop = ticks();
    state.on_audio_terminated(live.close());
    let closed = ticks();
    ensure!(!input.running_somewhere()?, "mic still running");
    thread::sleep(Duration::from_millis(200));
    ensure!(
        running? && !input.running_somewhere()? && rx.try_recycle().is_some(),
        "unexpected activity or callback lifetime"
    );
    ensure!(
        !error.load(Ordering::Acquire) && stamps.violations.load(Ordering::Acquire) == 0,
        "stream error, late callback or overflow"
    );
    let frames = stamps.frames.load(Ordering::Acquire);
    let actual = actual?;
    ensure!(
        requested.is_none_or(|n| actual == n && frames == u64::from(n)),
        "requested {requested:?}, read {actual}, received {frames}"
    );
    let rel = |t: u64| (i128::from(t) - i128::from(start)) as f64 * scale;
    let host = stamps.host.load(Ordering::Acquire);
    ensure!(
        host >= start && host <= stamps.callback.load(Ordering::Acquire),
        "missing or stale timestamp"
    );
    eprintln!(
        "{}",
        serde_json::json!({
            "aligned_ms": aligned.map(rel),
            "first_index": stamps.index_valid.load(Ordering::Acquire)
                .then(|| f64::from_bits(stamps.first_index.load(Ordering::Acquire))),
            "request_ticks": start,
            "ms_per_tick": scale,
            "frames": frames,
            "pair": pair,
            "prepared": prepared,
            "epoch": wall,
            "before_ms": setup as f64 * scale,
            "precall_ms": rel(call),
            "call_ms": rel(returned) - rel(call),
            "cpu_ms": cpu_ms,
            "sample_ms": rel(host),
            "callback_ms": rel(stamps.callback.load(Ordering::Acquire)),
            "drain_ms": rel(first.context("no frames")?),
            "signal_ms": rel(signal.context("no signal")?),
            "close_ms": (closed-stop) as f64 * scale
        })
    );
    Ok(())
}

#[test]
#[ignore = "metadata only, requires idle built-in default input"]
fn buffer_limits() -> Result<()> {
    use objc2_core_audio::{
        AudioObjectIsPropertySettable, kAudioDevicePropertyBufferFrameSize,
        kAudioDevicePropertyBufferFrameSizeRange,
    };
    let input = Inputs::capture_device(None, true)?;
    ensure!(
        input.builtin_input_only()? && !input.running_somewhere()?,
        "requires idle built-in input"
    );
    let addr = address(
        kAudioDevicePropertyBufferFrameSize,
        kAudioObjectPropertyScopeGlobal,
    );
    let range = address(
        kAudioDevicePropertyBufferFrameSizeRange,
        kAudioObjectPropertyScopeGlobal,
    );
    let mut bounds = AudioValueRange {
        mMinimum: 0.,
        mMaximum: 0.,
    };
    let mut writable = 0;
    // SAFETY: initialized device address and writable Boolean.
    let status = unsafe {
        AudioObjectIsPropertySettable(
            input.hal_id,
            NonNull::from(&addr),
            NonNull::from(&mut writable),
        )
    };
    ensure!(status == 0, "buffer property query failed");
    ensure!(
        read_property(input.hal_id, &range, std::slice::from_mut(&mut bounds))? as usize
            == size_of::<AudioValueRange>(),
        "invalid size range"
    );
    eprintln!(
        "buffer={} writable={writable} range={bounds:?}",
        read_scalar::<u32>(input.hal_id, &addr)?
    );
    Ok(())
}
