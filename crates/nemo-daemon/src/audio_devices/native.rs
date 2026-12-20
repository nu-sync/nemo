//! Direct HAL input for an input-only built-in microphone.
//! Each stopped registration belongs to one recording. The small-buffer path
//! changes the device only, from Start through teardown.
#[cfg(test)]
mod trace;
use super::*;
use objc2_core_audio::{
    AudioDeviceCreateIOProcIDWithBlock, AudioDeviceDestroyIOProcID, AudioDeviceIOBlock,
    AudioDeviceIOProcID, AudioDeviceStart, AudioDeviceStop,
};
use objc2_core_audio_types::{AudioBufferList, AudioTimeStamp};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct Registration {
    device: AudioObjectID,
    id: AudioDeviceIOProcID,
    started: bool,
    #[cfg(feature = "native-capture")]
    rate: u32,
    #[cfg(feature = "native-capture")]
    uid: String,
    #[cfg(feature = "native-capture")]
    restore: Option<Restore>,
}

impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: the non-null registration belongs exclusively to this guard.
        // HAL retains the block, including its buffers, until destruction.
        let (stopped, destroyed) = unsafe {
            let stopped = !self.started || AudioDeviceStop(self.device, self.id) == 0;
            let destroyed = AudioDeviceDestroyIOProcID(self.device, self.id) == 0;
            (stopped, destroyed)
        };
        // Restore only after HAL releases the device. Also run on failed Start.
        #[cfg(feature = "native-capture")]
        drop(self.restore.take());
        if !stopped && !destroyed {
            // Neither call confirmed release. Never issue an idle receipt.
            std::process::abort();
        }
    }
}

impl CaptureDevice {
    pub(crate) fn register_mono(
        &self,
        rate: u32,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32]) + Sync + Send + 'static,
    ) -> Result<Registration> {
        self.register_timed(rate, error, move |data, _| consume(data))
    }

    fn register_timed(
        &self,
        rate: u32,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32], &AudioTimeStamp) + Sync + Send + 'static,
    ) -> Result<Registration> {
        ensure!(
            self.builtin_input_only()?
                && self
                    .current_input_format()
                    .is_some_and(|c| c.channels() == 1
                        && c.sample_format() == cpal::SampleFormat::F32
                        && c.sample_rate() == rate),
            "direct input requires built-in mono float PCM"
        );
        let block = RcBlock::new(
            move |_: NonNull<AudioTimeStamp>,
                  data: NonNull<AudioBufferList>,
                  input: NonNull<AudioTimeStamp>,
                  _: NonNull<AudioBufferList>,
                  _: NonNull<AudioTimeStamp>| {
                // SAFETY: HAL supplies an initialized list and data for the callback.
                if !unsafe { forward_mono(data, |samples| consume(samples, input.as_ref())) } {
                    error.store(true, Ordering::Release);
                }
            },
        );
        let mut id = None;
        // SAFETY: CoreAudio copies this block. All captures are owned and thread safe.
        let status = unsafe {
            AudioDeviceCreateIOProcIDWithBlock(
                NonNull::from(&mut id),
                self.hal_id,
                None,
                RcBlock::as_ptr(&block) as AudioDeviceIOBlock,
            )
        };
        ensure!(
            status == 0 && id.is_some(),
            "register microphone callback ({status})"
        );
        Ok(Registration {
            device: self.hal_id,
            id,
            started: false,
            #[cfg(feature = "native-capture")]
            rate,
            #[cfg(feature = "native-capture")]
            uid: self.microphone.id.clone(),
            #[cfg(feature = "native-capture")]
            restore: None,
        })
    }
}

impl Registration {
    #[cfg(feature = "native-capture")]
    pub(crate) fn prepare_frames(&mut self, input: &CaptureDevice, frames: u32) -> Result<()> {
        ensure!(!self.started && self.restore.is_none(), "already opened");
        ensure!(
            input.hal_id == self.device
                && input.microphone.id == self.uid
                && describe(self.device)?.id == self.uid
                && is_microphone(self.device)?
                && input.builtin_input_only()?
                && input
                    .current_input_format()
                    .is_some_and(|f| f.channels() == 1
                        && f.sample_rate() == self.rate
                        && f.sample_format() == cpal::SampleFormat::F32),
            "prepared microphone route or format changed"
        );
        ensure!(matches!(frames, 32 | 512), "unsupported input buffer");
        self.restore = Some(Restore::new(input, frames)?);
        Ok(())
    }

    pub(crate) fn start(&mut self) -> Result<()> {
        // SAFETY: only a successfully registered, non-null IOProc can reach here.
        let status = unsafe { AudioDeviceStart(self.device, self.id) };
        ensure!(status == 0, "start microphone ({status})");
        self.started = true;
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "local HAL metadata and registration only, run with device-microphone denied"]
fn registration_only() -> Result<()> {
    use objc2_core_audio::{
        kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyLatency,
        kAudioDevicePropertySafetyOffset,
    };
    let input = Inputs::capture_device(None, true)?;
    ensure!(
        input.builtin_input_only()? && !input.running_somewhere()?,
        "requires idle built-in input"
    );
    let format = input.current_input_format().context("no input format")?;
    let read = |selector, scope| read_scalar::<u32>(input.hal_id, &address(selector, scope));
    eprintln!(
        "format={format:?} frames={} latency={:?} safety={:?}",
        read(
            kAudioDevicePropertyBufferFrameSize,
            kAudioObjectPropertyScopeGlobal
        )?,
        read(kAudioDevicePropertyLatency, kAudioObjectPropertyScopeInput),
        read(
            kAudioDevicePropertySafetyOffset,
            kAudioObjectPropertyScopeInput
        )
    );
    let called = Arc::new(AtomicBool::new(false));
    let first = std::env::var("NEMO_FIRST_SETUP").ok();
    let pairs = if first.is_some() { 1 } else { 31 };
    for pair in 0..pairs {
        for native in [pair % 2 == 1, pair % 2 == 0] {
            if let Some(kind) = first.as_deref() {
                ensure!(matches!(kind, "native" | "cpal"), "invalid setup");
                if native != (kind == "native") {
                    continue;
                }
            }
            ensure!(!input.running_somewhere()?, "device busy");
            let flag = called.clone();
            let start = Instant::now();
            let guard = if native {
                Some(
                    input.register_mono(format.sample_rate(), called.clone(), move |_| {
                        flag.store(true, Ordering::Release)
                    })?,
                )
            } else {
                ensure!(input.device.supports_input(), "CPAL input probe failed");
                None
            };
            let elapsed = start.elapsed();
            ensure!(!input.running_somewhere()?, "unexpected activation");
            drop(guard);
            ensure!(
                !called.load(Ordering::Acquire) && !input.running_somewhere()?,
                "unexpected callback or device activity"
            );
            eprintln!("setup {pair} {native} {}", elapsed.as_micros());
        }
    }
    Ok(())
}

/// Safety: list must be readable up to its stated count and any accepted
/// mono buffer must contain initialized f32 samples for this call.
unsafe fn forward_mono(data: NonNull<AudioBufferList>, consume: impl FnOnce(&[f32])) -> bool {
    // A zero-length list can be shorter than Rust's one-element representation.
    if unsafe { std::ptr::addr_of!((*data.as_ptr()).mNumberBuffers).read() } != 1 {
        return false;
    }
    let buf = unsafe { &data.as_ref().mBuffers[0] };
    let ptr = buf.mData.cast::<f32>();
    let bytes = buf.mDataByteSize as usize;
    if buf.mNumberChannels != 1
        || ptr.is_null()
        || !ptr.is_aligned()
        || bytes == 0
        || !bytes.is_multiple_of(size_of::<f32>())
    {
        return false;
    }
    // No allocation and no borrow escaping the synchronous callback.
    consume(unsafe { std::slice::from_raw_parts(ptr, bytes / size_of::<f32>()) });
    true
}

#[cfg(test)]
#[test]
fn forwards_only_complete_mono_buffers() {
    use objc2_core_audio_types::AudioBuffer;
    let mut samples = [0.25f32, -0.5];
    let mut list = AudioBufferList {
        mNumberBuffers: 1,
        mBuffers: [AudioBuffer {
            mNumberChannels: 1,
            mDataByteSize: 8,
            mData: samples.as_mut_ptr().cast(),
        }],
    };
    // SAFETY: the array remains live and the advertised byte count never exceeds it.
    assert!(unsafe { forward_mono(NonNull::from(&list), |v| assert_eq!(v, samples)) });
    let reject = |list: &AudioBufferList| {
        assert!(!unsafe {
            forward_mono(NonNull::from(list), |_| panic!("accepted invalid layout"))
        });
    };
    list.mNumberBuffers = 0;
    reject(&list);
    list.mNumberBuffers = 1;
    list.mBuffers[0].mNumberChannels = 2;
    reject(&list);
    list.mBuffers[0].mNumberChannels = 1;
    list.mBuffers[0].mDataByteSize = 7;
    reject(&list);
    list.mBuffers[0].mDataByteSize = 8;
    list.mBuffers[0].mData = std::ptr::null_mut();
    reject(&list);
}

fn buffer_address() -> AudioObjectPropertyAddress {
    address(
        objc2_core_audio::kAudioDevicePropertyBufferFrameSize,
        kAudioObjectPropertyScopeGlobal,
    )
}
pub(crate) fn size(input: &CaptureDevice) -> Result<u32> {
    read_scalar(input.hal_id, &buffer_address())
}
fn set_size(device: AudioObjectID, frames: u32) -> Result<()> {
    // SAFETY: non-null pointer to a live UInt32 with its exact byte count.
    let status = unsafe {
        objc2_core_audio::AudioObjectSetPropertyData(
            device,
            NonNull::from(&buffer_address()),
            0,
            std::ptr::null(),
            size_of::<u32>() as u32,
            NonNull::from(&frames).cast(),
        )
    };
    ensure!(status == 0, "set buffer size failed {status}");
    let start = Instant::now();
    while read_scalar::<u32>(device, &buffer_address())? != frames {
        ensure!(
            start.elapsed() < Duration::from_millis(500),
            "size did not settle at {frames}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    Ok(())
}

// Lives inside Registration, independent of the worker's current default input.
struct Restore {
    device: AudioObjectID,
    uid: String,
    frames: u32,
}
impl Restore {
    fn new(input: &CaptureDevice, frames: u32) -> Result<Self> {
        ensure!(
            size(input)? == 512 && !input.running_somewhere()?,
            "expected idle microphone with 512-frame buffer"
        );
        let guard = Self {
            device: input.hal_id,
            uid: input.microphone.id.clone(),
            frames,
        };
        if frames != 512 {
            set_size(input.hal_id, frames)?;
        }
        Ok(guard)
    }

    fn finish(&mut self) -> Result<()> {
        if self.frames != 512 {
            ensure!(
                describe(self.device)?.id == self.uid,
                "device identity changed"
            );
            let actual = read_scalar::<u32>(self.device, &buffer_address())?;
            ensure!(
                actual == self.frames || actual == 512,
                "buffer changed by another client"
            );
            if actual != 512 {
                set_size(self.device, 512)?;
            }
        }
        ensure!(
            read_scalar::<u32>(self.device, &buffer_address())? == 512,
            "failed to restore 512"
        );
        self.frames = 512;
        Ok(())
    }
}
impl Drop for Restore {
    fn drop(&mut self) {
        if self.frames != 512
            && let Err(e) = self.finish()
        {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "buffer restoration failed: {e}");
        }
    }
}
