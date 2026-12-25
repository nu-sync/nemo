//! Direct HAL input for CoreAudio microphones (built-in, USB, combo, multi-channel).
//! Each stopped registration belongs to one recording. Optional small-buffer resizing
//! changes the device only when idle and supported, from Start through teardown.
#[cfg(test)]
mod trace;
use super::*;
use cpal::{FromSample, Sample};
use objc2_core_audio::{
    AudioDeviceCreateIOProcIDWithBlock, AudioDeviceDestroyIOProcID, AudioDeviceIOBlock,
    AudioDeviceIOProcID, AudioDeviceStart, AudioDeviceStop, AudioObjectIsPropertySettable,
    kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyBufferFrameSizeRange,
};
use objc2_core_audio_types::{AudioBuffer, AudioBufferList, AudioTimeStamp, AudioValueRange};
use std::sync::atomic::{AtomicBool, Ordering};

/// Fixed stack scratch size inside the real-time CoreAudio callback (zero heap allocs).
const RT_DOWNMIX_CHUNK: usize = 512;

pub(crate) struct Registration {
    device: AudioObjectID,
    id: AudioDeviceIOProcID,
    started: bool,
    #[cfg(feature = "native-capture")]
    format: NativeInputFormat,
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
    #[cfg(test)]
    pub(crate) fn register_mono(
        &self,
        rate: u32,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32]) + Sync + Send + 'static,
    ) -> Result<Registration> {
        self.register_timed(rate, error, move |data, _| consume(data))
    }

    #[cfg(test)]
    fn register_timed(
        &self,
        rate: u32,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32], &AudioTimeStamp) + Sync + Send + 'static,
    ) -> Result<Registration> {
        let format = NativeInputFormat {
            sample_rate: rate,
            channels: 1,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 1,
        };
        ensure!(
            self.builtin_input_only()? && self.native_input_format() == Some(format),
            "direct input requires built-in mono float PCM"
        );
        self.register_native_timed(format, error, consume)
    }

    #[cfg(feature = "native-capture")]
    pub(crate) fn register_native(
        &self,
        format: NativeInputFormat,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32]) + Sync + Send + 'static,
    ) -> Result<Registration> {
        self.register_native_timed(format, error, move |data, _| consume(data))
    }

    fn register_native_timed(
        &self,
        format: NativeInputFormat,
        error: Arc<AtomicBool>,
        consume: impl Fn(&[f32], &AudioTimeStamp) + Sync + Send + 'static,
    ) -> Result<Registration> {
        ensure!(
            is_microphone(self.hal_id)? && self.native_input_format() == Some(format),
            "direct HAL input format or route unavailable"
        );
        let block = RcBlock::new(
            move |_: NonNull<AudioTimeStamp>,
                  data: NonNull<AudioBufferList>,
                  input: NonNull<AudioTimeStamp>,
                  _: NonNull<AudioBufferList>,
                  _: NonNull<AudioTimeStamp>| {
                // SAFETY: HAL supplies an initialized list and data for the callback.
                if !unsafe {
                    forward_audio_buffers(data, format, |samples| consume(samples, input.as_ref()))
                } {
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
            format,
            #[cfg(feature = "native-capture")]
            uid: self.microphone.id.clone(),
            #[cfg(feature = "native-capture")]
            restore: None,
        })
    }
}

impl Registration {
    #[cfg(feature = "native-capture")]
    pub(crate) fn prepare_frames(&mut self, input: &CaptureDevice, frames: u32) -> Result<u32> {
        ensure!(!self.started && self.restore.is_none(), "already opened");
        ensure!(
            input.hal_id == self.device
                && input.microphone.id == self.uid
                && describe(self.device)?.id == self.uid
                && is_microphone(self.device)?
                && input.native_input_format() == Some(self.format),
            "prepared microphone route or format changed"
        );
        ensure!(matches!(frames, 32 | 512), "unsupported input buffer");
        let current = size(input)?;
        let running = input.running_somewhere().unwrap_or(true);
        let settable = buffer_size_settable(self.device).unwrap_or(false);
        let range = buffer_size_range(self.device).ok();
        if should_resize_buffer(current, frames, running, settable, range)
            && let Ok(restore) = Restore::new(input, current, frames)
        {
            self.restore = Some(restore);
            return Ok(frames);
        }
        Ok(size(input).unwrap_or(current))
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

/// Safety: `data` must be readable up to its stated `mNumberBuffers` count, and every
/// buffer must point to initialized samples matching `format` for the duration of this call.
///
/// Real-time safety: ZERO heap allocations, ZERO locks, ZERO syscalls.
unsafe fn forward_audio_buffers(
    data: NonNull<AudioBufferList>,
    format: NativeInputFormat,
    mut consume: impl FnMut(&[f32]),
) -> bool {
    // Read mNumberBuffers without forming &AudioBufferList (which only covers 1 buffer).
    let num_buffers = unsafe { std::ptr::addr_of!((*data.as_ptr()).mNumberBuffers).read() };
    if num_buffers == 0 || num_buffers != format.expected_buffers {
        return false;
    }
    // SAFETY: Caller guarantees `data` has `num_buffers` initialized `AudioBuffer` entries.
    let buffers = unsafe {
        let first = std::ptr::addr_of!((*data.as_ptr()).mBuffers).cast::<AudioBuffer>();
        std::slice::from_raw_parts(first, num_buffers as usize)
    };
    let sample_bytes = format.sample_format.byte_size() as usize;
    let sample_align = match format.sample_format {
        NativeSampleFormat::F32 => std::mem::align_of::<f32>(),
        NativeSampleFormat::I16 => std::mem::align_of::<i16>(),
        NativeSampleFormat::I32 => std::mem::align_of::<i32>(),
    };
    let mut expected_frames: Option<usize> = None;
    let mut total_channels: usize = 0;
    for buf in buffers {
        let ch = buf.mNumberChannels as usize;
        let bytes = buf.mDataByteSize as usize;
        if ch == 0
            || buf.mData.is_null()
            || !(buf.mData as usize).is_multiple_of(sample_align)
            || bytes == 0
        {
            return false;
        }
        let Some(frame_bytes) = sample_bytes.checked_mul(ch) else {
            return false;
        };
        if !bytes.is_multiple_of(frame_bytes) {
            return false;
        }
        let frames = bytes / frame_bytes;
        if let Some(prev) = expected_frames {
            if prev != frames {
                return false;
            }
        } else {
            expected_frames = Some(frames);
        }
        total_channels = match total_channels.checked_add(ch) {
            Some(v) => v,
            None => return false,
        };
    }
    let Some(frames) = expected_frames else {
        return false;
    };
    if frames == 0 || total_channels != usize::from(format.channels) {
        return false;
    }

    // Zero-copy fast path for mono f32 (matches built-in microphone).
    if buffers.len() == 1
        && buffers[0].mNumberChannels == 1
        && format.sample_format == NativeSampleFormat::F32
    {
        // SAFETY: Alignment, non-null, and byte length were validated above.
        let samples = unsafe { std::slice::from_raw_parts(buffers[0].mData.cast::<f32>(), frames) };
        consume(samples);
        return true;
    }

    match format.sample_format {
        NativeSampleFormat::F32 => {
            unsafe { downmix_buffers::<f32>(buffers, frames, total_channels, consume) };
        }
        NativeSampleFormat::I16 => {
            unsafe { downmix_buffers::<i16>(buffers, frames, total_channels, consume) };
        }
        NativeSampleFormat::I32 => {
            unsafe { downmix_buffers::<i32>(buffers, frames, total_channels, consume) };
        }
    }
    true
}

/// Safety: every buffer in `buffers` must be non-null, aligned to `T`, and hold
/// `frames * mNumberChannels` initialized `T` elements.
unsafe fn downmix_buffers<T: Copy>(
    buffers: &[AudioBuffer],
    frames: usize,
    total_channels: usize,
    mut consume: impl FnMut(&[f32]),
) where
    f32: FromSample<T>,
{
    let mut scratch = [0.0f32; RT_DOWNMIX_CHUNK];
    let inv_ch = 1.0f32 / (total_channels as f32);

    if buffers.len() == 1 {
        let ch = buffers[0].mNumberChannels as usize;
        // SAFETY: Validated by caller.
        let src = unsafe { std::slice::from_raw_parts(buffers[0].mData.cast::<T>(), frames * ch) };
        let mut frame_offset = 0;
        while frame_offset < frames {
            let chunk = (frames - frame_offset).min(RT_DOWNMIX_CHUNK);
            if ch == 1 {
                for (dst, &s) in scratch[..chunk]
                    .iter_mut()
                    .zip(&src[frame_offset..frame_offset + chunk])
                {
                    *dst = f32::from_sample(s);
                }
            } else {
                for (i, dst) in scratch[..chunk].iter_mut().enumerate() {
                    let base = (frame_offset + i) * ch;
                    let mut sum = 0.0f32;
                    for &s in &src[base..base + ch] {
                        sum += f32::from_sample(s);
                    }
                    *dst = sum * inv_ch;
                }
            }
            consume(&scratch[..chunk]);
            frame_offset += chunk;
        }
        return;
    }

    let mut frame_offset = 0;
    while frame_offset < frames {
        let chunk = (frames - frame_offset).min(RT_DOWNMIX_CHUNK);
        scratch[..chunk].fill(0.0);
        for buf in buffers {
            let ch = buf.mNumberChannels as usize;
            // SAFETY: Validated by caller.
            let src = unsafe { std::slice::from_raw_parts(buf.mData.cast::<T>(), frames * ch) };
            if ch == 1 {
                for (dst, &s) in scratch[..chunk]
                    .iter_mut()
                    .zip(&src[frame_offset..frame_offset + chunk])
                {
                    *dst += f32::from_sample(s);
                }
            } else {
                for (i, dst) in scratch[..chunk].iter_mut().enumerate() {
                    let base = (frame_offset + i) * ch;
                    for &s in &src[base..base + ch] {
                        *dst += f32::from_sample(s);
                    }
                }
            }
        }
        for dst in &mut scratch[..chunk] {
            *dst *= inv_ch;
        }
        consume(&scratch[..chunk]);
        frame_offset += chunk;
    }
}

#[cfg(test)]
#[test]
fn forwards_only_complete_mono_buffers() {
    let mono_f32 = NativeInputFormat {
        sample_rate: 48000,
        channels: 1,
        sample_format: NativeSampleFormat::F32,
        expected_buffers: 1,
    };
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
    assert!(unsafe {
        forward_audio_buffers(NonNull::from(&list), mono_f32, |v| assert_eq!(v, samples))
    });
    let reject = |list: &AudioBufferList| {
        assert!(!unsafe {
            forward_audio_buffers(NonNull::from(list), mono_f32, |_| {
                panic!("accepted invalid layout")
            })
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
        kAudioDevicePropertyBufferFrameSize,
        kAudioObjectPropertyScopeGlobal,
    )
}

#[cfg(feature = "native-capture")]
fn buffer_size_settable(device: AudioObjectID) -> Result<bool> {
    let addr = buffer_address();
    let mut writable = 0u8;
    // SAFETY: initialized device address and writable Boolean.
    let status = unsafe {
        AudioObjectIsPropertySettable(device, NonNull::from(&addr), NonNull::from(&mut writable))
    };
    ensure!(status == 0, "buffer settability query failed ({status})");
    Ok(writable != 0)
}

#[cfg(feature = "native-capture")]
fn buffer_size_range(device: AudioObjectID) -> Result<(f64, f64)> {
    let addr = address(
        kAudioDevicePropertyBufferFrameSizeRange,
        kAudioObjectPropertyScopeGlobal,
    );
    let mut bounds = AudioValueRange {
        mMinimum: 0.0,
        mMaximum: 0.0,
    };
    let bytes = read_property(device, &addr, std::slice::from_mut(&mut bounds))?;
    ensure!(
        bytes as usize == size_of::<AudioValueRange>(),
        "invalid buffer size range"
    );
    Ok((bounds.mMinimum, bounds.mMaximum))
}

#[cfg(any(test, feature = "native-capture"))]
fn should_resize_buffer(
    current: u32,
    requested: u32,
    running: bool,
    settable: bool,
    range: Option<(f64, f64)>,
) -> bool {
    requested > 0
        && requested < current
        && !running
        && settable
        && range
            .is_some_and(|(min, max)| min <= f64::from(requested) && f64::from(requested) <= max)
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
    original_frames: u32,
    active_frames: u32,
}
impl Restore {
    fn new(input: &CaptureDevice, original_frames: u32, target_frames: u32) -> Result<Self> {
        ensure!(
            size(input)? == original_frames && !input.running_somewhere()?,
            "expected idle microphone at {original_frames}-frame buffer"
        );
        let guard = Self {
            device: input.hal_id,
            uid: input.microphone.id.clone(),
            original_frames,
            active_frames: target_frames,
        };
        if target_frames != original_frames {
            set_size(input.hal_id, target_frames)?;
        }
        Ok(guard)
    }

    fn finish(&mut self) -> Result<()> {
        if self.active_frames != self.original_frames {
            ensure!(
                describe(self.device)?.id == self.uid,
                "device identity changed"
            );
            let actual = read_scalar::<u32>(self.device, &buffer_address())?;
            ensure!(
                actual == self.active_frames || actual == self.original_frames,
                "buffer changed by another client"
            );
            if actual != self.original_frames {
                set_size(self.device, self.original_frames)?;
            }
        }
        ensure!(
            read_scalar::<u32>(self.device, &buffer_address())? == self.original_frames,
            "failed to restore {}",
            self.original_frames
        );
        self.active_frames = self.original_frames;
        Ok(())
    }
}
impl Drop for Restore {
    fn drop(&mut self) {
        if self.active_frames != self.original_frames
            && let Err(e) = self.finish()
        {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "buffer restoration failed: {e}");
        }
    }
}

#[cfg(test)]
mod downmix_tests {
    use super::*;

    #[repr(C)]
    struct MultiBufferList<const N: usize> {
        num_buffers: u32,
        buffers: [AudioBuffer; N],
    }

    impl<const N: usize> MultiBufferList<N> {
        fn as_non_null(&self) -> NonNull<AudioBufferList> {
            NonNull::from(self).cast()
        }
    }

    fn collect_buffers<const N: usize>(
        list: &MultiBufferList<N>,
        format: NativeInputFormat,
    ) -> Option<Vec<f32>> {
        let mut out = Vec::new();
        // SAFETY: `MultiBufferList<N>` is `#[repr(C)]` with layout identical to CoreAudio's
        // `AudioBufferList` of length `N`.
        let ok = unsafe {
            forward_audio_buffers(list.as_non_null(), format, |chunk| {
                out.extend_from_slice(chunk);
            })
        };
        ok.then_some(out)
    }

    #[test]
    fn stereo_and_quad_interleaved_f32_downmix_to_mono() {
        let mut stereo = [0.2f32, 0.6, -0.4, 0.4, 1.0, -0.2];
        let list = MultiBufferList {
            num_buffers: 1,
            buffers: [AudioBuffer {
                mNumberChannels: 2,
                mDataByteSize: std::mem::size_of_val(&stereo) as u32,
                mData: stereo.as_mut_ptr().cast(),
            }],
        };
        let fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 2,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 1,
        };
        let out = collect_buffers(&list, fmt).expect("stereo interleaved f32");
        assert_eq!(out.len(), 3);
        assert!((out[0] - 0.4).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 0.4).abs() < 1e-6);

        let mut quad = [0.4f32, 0.8, 0.0, 0.4, -0.8, -0.4, 0.0, 0.4];
        let list4 = MultiBufferList {
            num_buffers: 1,
            buffers: [AudioBuffer {
                mNumberChannels: 4,
                mDataByteSize: std::mem::size_of_val(&quad) as u32,
                mData: quad.as_mut_ptr().cast(),
            }],
        };
        let fmt4 = NativeInputFormat {
            sample_rate: 96000,
            channels: 4,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 1,
        };
        let out4 = collect_buffers(&list4, fmt4).expect("quad interleaved f32");
        assert_eq!(out4.len(), 2);
        assert!((out4[0] - 0.4).abs() < 1e-6);
        assert!((out4[1] - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn non_interleaved_multi_buffer_f32_downmix_to_mono() {
        let mut ch0 = [0.2f32, -0.6, 1.0];
        let mut ch1 = [0.6f32, 0.2, -0.2];
        let mut ch2 = [0.4f32, 0.4, 0.4];
        let list = MultiBufferList {
            num_buffers: 3,
            buffers: [
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&ch0) as u32,
                    mData: ch0.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&ch1) as u32,
                    mData: ch1.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&ch2) as u32,
                    mData: ch2.as_mut_ptr().cast(),
                },
            ],
        };
        let fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 3,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 3,
        };
        let out = collect_buffers(&list, fmt).expect("3ch planar f32");
        assert_eq!(out.len(), 3);
        assert!((out[0] - 0.4).abs() < 1e-6);
        assert!((out[1] - 0.0).abs() < 1e-6);
        assert!((out[2] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn multi_stream_hybrid_buffers_downmix_to_mono() {
        let mut stream0 = [0.4f32, 0.8, -0.4, 0.0];
        let mut stream1 = [0.0f32, 0.4, 0.4, 0.8];
        let list = MultiBufferList {
            num_buffers: 2,
            buffers: [
                AudioBuffer {
                    mNumberChannels: 2,
                    mDataByteSize: std::mem::size_of_val(&stream0) as u32,
                    mData: stream0.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 2,
                    mDataByteSize: std::mem::size_of_val(&stream1) as u32,
                    mData: stream1.as_mut_ptr().cast(),
                },
            ],
        };
        let fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 4,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 2,
        };
        let out = collect_buffers(&list, fmt).expect("2x2ch hybrid f32");
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.4).abs() < 1e-6);
        assert!((out[1] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn i16_and_i32_interleaved_and_planar_match_cpal_sample_scaling() {
        let mut stereo_i16 = [16384i16, 0, i16::MIN, 0];
        let list_i16 = MultiBufferList {
            num_buffers: 1,
            buffers: [AudioBuffer {
                mNumberChannels: 2,
                mDataByteSize: std::mem::size_of_val(&stereo_i16) as u32,
                mData: stereo_i16.as_mut_ptr().cast(),
            }],
        };
        let fmt_i16 = NativeInputFormat {
            sample_rate: 44100,
            channels: 2,
            sample_format: NativeSampleFormat::I16,
            expected_buffers: 1,
        };
        let out_i16 = collect_buffers(&list_i16, fmt_i16).expect("stereo i16");
        assert_eq!(out_i16.len(), 2);
        assert!((out_i16[0] - 0.25).abs() < 1e-6);
        assert!((out_i16[1] - (-0.5)).abs() < 1e-6);

        let mut left_i32 = [i32::MIN, 1 << 30];
        let mut right_i32 = [0i32, 1 << 30];
        let list_i32 = MultiBufferList {
            num_buffers: 2,
            buffers: [
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&left_i32) as u32,
                    mData: left_i32.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&right_i32) as u32,
                    mData: right_i32.as_mut_ptr().cast(),
                },
            ],
        };
        let fmt_i32 = NativeInputFormat {
            sample_rate: 48000,
            channels: 2,
            sample_format: NativeSampleFormat::I32,
            expected_buffers: 2,
        };
        let out_i32 = collect_buffers(&list_i32, fmt_i32).expect("planar i32");
        assert_eq!(out_i32.len(), 2);
        assert!((out_i32[0] - (-0.5)).abs() < 1e-6);
        assert!((out_i32[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn large_buffer_spanning_multiple_rt_chunks_preserves_every_frame() {
        let frames = RT_DOWNMIX_CHUNK * 2 + 137;
        let mut left: Vec<f32> = (0..frames).map(|i| (i as f32) * 0.001).collect();
        let mut right: Vec<f32> = (0..frames).map(|i| (i as f32) * 0.003).collect();
        let list = MultiBufferList {
            num_buffers: 2,
            buffers: [
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: (frames * size_of::<f32>()) as u32,
                    mData: left.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: (frames * size_of::<f32>()) as u32,
                    mData: right.as_mut_ptr().cast(),
                },
            ],
        };
        let fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 2,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 2,
        };
        let out = collect_buffers(&list, fmt).expect("large planar f32");
        assert_eq!(out.len(), frames);
        for (i, &v) in out.iter().enumerate() {
            let expected = (i as f32) * 0.002;
            assert!((v - expected).abs() < 1e-5, "frame {i}: {v} != {expected}");
        }
    }

    #[test]
    fn rejects_mismatched_buffer_counts_frame_lengths_and_unaligned_pointers() {
        let mut left = [0.25f32, 0.5, 0.75];
        let mut right = [0.25f32, 0.5];
        let fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 2,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 2,
        };
        // Mismatched frame counts across buffers.
        let mismatched = MultiBufferList {
            num_buffers: 2,
            buffers: [
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&left) as u32,
                    mData: left.as_mut_ptr().cast(),
                },
                AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: std::mem::size_of_val(&right) as u32,
                    mData: right.as_mut_ptr().cast(),
                },
            ],
        };
        assert!(collect_buffers(&mismatched, fmt).is_none());

        // Wrong buffer count (expects 2, got 1).
        let wrong_count = MultiBufferList {
            num_buffers: 1,
            buffers: [AudioBuffer {
                mNumberChannels: 2,
                mDataByteSize: 8,
                mData: right.as_mut_ptr().cast(),
            }],
        };
        assert!(collect_buffers(&wrong_count, fmt).is_none());

        // Unaligned pointer for f32.
        let mut bytes = [0u8; 16];
        let unaligned_ptr = unsafe { bytes.as_mut_ptr().add(1) };
        let unaligned = MultiBufferList {
            num_buffers: 1,
            buffers: [AudioBuffer {
                mNumberChannels: 1,
                mDataByteSize: 8,
                mData: unaligned_ptr.cast(),
            }],
        };
        let mono_fmt = NativeInputFormat {
            sample_rate: 48000,
            channels: 1,
            sample_format: NativeSampleFormat::F32,
            expected_buffers: 1,
        };
        assert!(collect_buffers(&unaligned, mono_fmt).is_none());
    }

    #[test]
    fn buffer_resize_policy_protects_running_and_fixed_buffer_devices() {
        // Idle, settable, 32 in range, current 512 -> resize.
        assert!(should_resize_buffer(
            512,
            32,
            false,
            true,
            Some((14.0, 4096.0))
        ));
        // Idle, settable, 32 in range, current 256 -> resize.
        assert!(should_resize_buffer(
            256,
            32,
            false,
            true,
            Some((32.0, 1024.0))
        ));
        // Already at or below requested -> do not touch.
        assert!(!should_resize_buffer(
            32,
            32,
            false,
            true,
            Some((14.0, 4096.0))
        ));
        assert!(!should_resize_buffer(
            16,
            32,
            false,
            true,
            Some((14.0, 4096.0))
        ));
        assert!(!should_resize_buffer(
            512,
            512,
            false,
            true,
            Some((14.0, 4096.0))
        ));
        // Running combo USB device -> do not disturb other clients.
        assert!(!should_resize_buffer(
            512,
            32,
            true,
            true,
            Some((14.0, 4096.0))
        ));
        // Non-settable property -> do not touch.
        assert!(!should_resize_buffer(
            512,
            32,
            false,
            false,
            Some((14.0, 4096.0))
        ));
        // 32 outside device's supported range -> do not touch.
        assert!(!should_resize_buffer(
            512,
            32,
            false,
            true,
            Some((64.0, 1024.0))
        ));
        // Missing range -> do not touch.
        assert!(!should_resize_buffer(512, 32, false, true, None));
    }
}
