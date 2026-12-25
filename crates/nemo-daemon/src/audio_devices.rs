//! CoreAudio HAL device discovery and event-driven device change listener.
//!
//! Uses `AudioObjectAddPropertyListenerBlock` on `kAudioObjectSystemObject` for
//! `kAudioHardwarePropertyDevices` and `kAudioHardwarePropertyDefaultInputDevice`.
//! Zero 2-second polling loops and zero thread spawns.

#[cfg(any(test, feature = "native-capture"))]
pub(crate) mod native;

use anyhow::{Context, Result, ensure};
use block2::{DynBlock, RcBlock};
use cpal::traits::{DeviceTrait, HostTrait};
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2_core_audio::{
    AudioObjectAddPropertyListenerBlock, AudioObjectGetPropertyData,
    AudioObjectGetPropertyDataSize, AudioObjectHasProperty, AudioObjectID,
    AudioObjectPropertyAddress, AudioObjectRemovePropertyListenerBlock,
    kAudioAggregateDevicePropertyTapList, kAudioDevicePropertyAvailableNominalSampleRates,
    kAudioDevicePropertyDeviceUID, kAudioDevicePropertyStreamFormat, kAudioDevicePropertyStreams,
    kAudioDevicePropertyTransportType, kAudioDeviceTransportTypeBuiltIn,
    kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDevices,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal,
    kAudioObjectPropertyScopeInput, kAudioObjectPropertyScopeOutput, kAudioObjectSystemObject,
    kAudioObjectUnknown,
};
#[cfg(any(test, feature = "native-capture"))]
use objc2_core_audio::{
    kAudioDevicePropertyStreamConfiguration, kAudioStreamPropertyVirtualFormat,
};
#[cfg(any(test, feature = "native-capture"))]
use objc2_core_audio_types::{AudioBuffer, AudioBufferList};
use objc2_core_audio_types::{
    AudioStreamBasicDescription, AudioValueRange, kAudioFormatFlagIsNonInterleaved,
    kAudioFormatFlagIsPacked, kAudioFormatFlagIsSignedInteger, kAudioFormatFlagsNativeFloatPacked,
    kAudioFormatLinearPCM,
};
use objc2_core_foundation::{CFArray, CFRetained, CFString};
use serde::{Deserialize, Serialize};
use std::{
    mem::size_of,
    ptr::NonNull,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;
/// TTL for cached CoreAudio HAL input enumeration (invalidated immediately by `DeviceChangeListener`).
const INPUTS_CACHE_TTL: Duration = Duration::from_secs(60);

// The public microphone ID is stable across reconnects. A HAL object ID is only
// a hint for avoiding a second device scan and can be reassigned by CoreAudio.
struct InputSnapshot {
    captured_at: Instant,
    inputs: Inputs,
    hal_ids: Vec<AudioObjectID>,
    default_id: AudioObjectID,
}

static INPUTS_CACHE: Mutex<Option<Arc<InputSnapshot>>> = Mutex::new(None);

/// Validated native PCM sample representation delivered by CoreAudio HAL IOProcs.
#[cfg(any(test, feature = "native-capture"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeSampleFormat {
    F32,
    I16,
    I32,
}

#[cfg(any(test, feature = "native-capture"))]
impl NativeSampleFormat {
    pub(crate) const fn byte_size(self) -> u32 {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::I16 => 2,
        }
    }
}

/// Validated direct CoreAudio HAL input layout across all input streams on a device.
#[cfg(any(test, feature = "native-capture"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeInputFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: NativeSampleFormat,
    pub expected_buffers: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Microphone {
    pub id: String,
    pub name: String,
}

pub(crate) struct CaptureDevice {
    pub microphone: Microphone,
    pub device: cpal::Device,
    pub cached: bool,
    hal_id: AudioObjectID,
}

impl CaptureDevice {
    #[cfg(feature = "native-capture")]
    pub(crate) fn same_device(&self, other: &Self) -> bool {
        self.hal_id == other.hal_id && self.microphone.id == other.microphone.id
    }

    #[cfg(any(test, feature = "native-capture"))]
    pub(crate) fn running_somewhere(&self) -> Result<bool> {
        read_scalar::<u32>(
            self.hal_id,
            &address(
                objc2_core_audio::kAudioDevicePropertyDeviceIsRunningSomewhere,
                kAudioObjectPropertyScopeGlobal,
            ),
        )
        .map(|v| v != 0)
    }

    /// CPAL 0.17.3 repeats supports_input inside build_input_stream.
    /// Both probes construct a temporary AudioUnit for buffer limits.
    /// Only a built-in microphone with no output to loop back can skip
    /// the duplicate check, and only with a valid native PCM format.
    pub(crate) fn builtin_input_only(&self) -> Result<bool> {
        let transport: u32 = read_scalar(
            self.hal_id,
            &address(
                kAudioDevicePropertyTransportType,
                kAudioObjectPropertyScopeGlobal,
            ),
        )?;
        let outputs = property_size(
            self.hal_id,
            &address(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput),
        )?;
        let rates = property_size(
            self.hal_id,
            &address(
                kAudioDevicePropertyAvailableNominalSampleRates,
                kAudioObjectPropertyScopeGlobal,
            ),
        )?;
        Ok(input_only_preflight(transport, outputs, rates))
    }

    /// Read the same input property as CPAL 0.17.3's default_input_config.
    /// CPAL also creates a temporary AudioUnit to query buffer size limits.
    /// Nemo always requests BufferSize::Default, so it never uses those limits.
    pub fn current_input_format(&self) -> Option<cpal::SupportedStreamConfig> {
        let property = address(
            kAudioDevicePropertyStreamFormat,
            kAudioObjectPropertyScopeInput,
        );
        // SAFETY: All fields of AudioStreamBasicDescription are numeric scalars.
        let mut format: AudioStreamBasicDescription = unsafe { std::mem::zeroed() };
        let bytes =
            read_property(self.hal_id, &property, std::slice::from_mut(&mut format)).ok()?;
        if bytes as usize != size_of::<AudioStreamBasicDescription>() {
            return None;
        }
        input_format(format)
    }

    /// Inspect all input streams directly via CoreAudio HAL metadata without
    /// spawning a CPAL AudioUnit. Supports built-in, USB, combo, multi-channel,
    /// interleaved, non-interleaved, and multi-stream PCM devices whose streams
    /// share a supported sample rate and sample format.
    #[cfg(any(test, feature = "native-capture"))]
    pub(crate) fn native_input_format(&self) -> Option<NativeInputFormat> {
        let rate_bytes = property_size(
            self.hal_id,
            &address(
                kAudioDevicePropertyAvailableNominalSampleRates,
                kAudioObjectPropertyScopeGlobal,
            ),
        )
        .ok()?;
        if !direct_hal_preflight(rate_bytes) {
            return None;
        }
        let streams = input_stream_formats(self.hal_id)?;
        let format = combine_stream_formats(&streams)?;
        let (cfg_buffers, cfg_channels) = input_stream_configuration(self.hal_id)?;
        if cfg_buffers != format.expected_buffers || cfg_channels != format.channels {
            return None;
        }
        Some(format)
    }
}

// capture_device already checked input streams, UID and taps. The current
// PCM format proves a nonzero channel count at a valid sample rate.
fn input_only_preflight(transport: u32, output_bytes: u32, rate_bytes: u32) -> bool {
    transport == kAudioDeviceTransportTypeBuiltIn
        && output_bytes == 0
        && direct_hal_preflight(rate_bytes)
}

fn direct_hal_preflight(rate_bytes: u32) -> bool {
    rate_bytes != 0 && (rate_bytes as usize).is_multiple_of(size_of::<AudioValueRange>())
}

#[cfg(any(test, feature = "native-capture"))]
fn input_stream_formats(hal_id: AudioObjectID) -> Option<Vec<AudioStreamBasicDescription>> {
    let streams_addr = address(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput);
    let streams_bytes = property_size(hal_id, &streams_addr).ok()?;
    if streams_bytes == 0 || !(streams_bytes as usize).is_multiple_of(size_of::<AudioObjectID>()) {
        return None;
    }
    let mut stream_ids =
        vec![0 as AudioObjectID; streams_bytes as usize / size_of::<AudioObjectID>()];
    let read_bytes = read_property(hal_id, &streams_addr, &mut stream_ids).ok()?;
    stream_ids.truncate(read_bytes as usize / size_of::<AudioObjectID>());
    if stream_ids.is_empty() {
        return None;
    }

    let virtual_addr = address(
        kAudioStreamPropertyVirtualFormat,
        kAudioObjectPropertyScopeGlobal,
    );
    let mut formats = Vec::with_capacity(stream_ids.len());
    for &stream_id in &stream_ids {
        // SAFETY: All fields of AudioStreamBasicDescription are numeric scalars.
        let mut asbd: AudioStreamBasicDescription = unsafe { std::mem::zeroed() };
        let ok = read_property(stream_id, &virtual_addr, std::slice::from_mut(&mut asbd))
            .is_ok_and(|bytes| bytes as usize == size_of::<AudioStreamBasicDescription>());
        if ok {
            formats.push(asbd);
        } else if stream_ids.len() == 1 {
            let dev_addr = address(
                kAudioDevicePropertyStreamFormat,
                kAudioObjectPropertyScopeInput,
            );
            let bytes = read_property(hal_id, &dev_addr, std::slice::from_mut(&mut asbd)).ok()?;
            if bytes as usize != size_of::<AudioStreamBasicDescription>() {
                return None;
            }
            formats.push(asbd);
        } else {
            return None;
        }
    }
    Some(formats)
}

#[cfg(any(test, feature = "native-capture"))]
fn input_stream_configuration(hal_id: AudioObjectID) -> Option<(u32, u16)> {
    let cfg_addr = address(
        kAudioDevicePropertyStreamConfiguration,
        kAudioObjectPropertyScopeInput,
    );
    let cfg_bytes = property_size(hal_id, &cfg_addr).ok()?;
    if (cfg_bytes as usize) < size_of::<u32>() {
        return None;
    }
    // u64 backing guarantees alignment for AudioBufferList (align 8 on 64-bit macOS).
    let mut storage = vec![0u64; (cfg_bytes as usize).div_ceil(size_of::<u64>())];
    let read_bytes = read_property(hal_id, &cfg_addr, &mut storage).ok()? as usize;
    if read_bytes < size_of::<u32>() {
        return None;
    }
    let list_ptr = storage.as_ptr().cast::<AudioBufferList>();
    // SAFETY: storage is 8-byte aligned and holds at least size_of::<u32>() initialized bytes.
    let num_buffers = unsafe { std::ptr::addr_of!((*list_ptr).mNumberBuffers).read() };
    let header_offset = std::mem::offset_of!(AudioBufferList, mBuffers);
    let needed_bytes =
        header_offset.checked_add((num_buffers as usize).checked_mul(size_of::<AudioBuffer>())?)?;
    if read_bytes < needed_bytes {
        return None;
    }
    // SAFETY: storage holds at least num_buffers AudioBuffer elements starting at mBuffers.
    let buffers = unsafe {
        let first = std::ptr::addr_of!((*list_ptr).mBuffers).cast::<AudioBuffer>();
        std::slice::from_raw_parts(first, num_buffers as usize)
    };
    let mut total_channels: u16 = 0;
    for buf in buffers {
        let ch = u16::try_from(buf.mNumberChannels).ok()?;
        if ch == 0 {
            return None;
        }
        total_channels = total_channels.checked_add(ch)?;
    }
    Some((num_buffers, total_channels))
}

#[cfg(any(test, feature = "native-capture"))]
fn parse_native_stream_asbd(
    format: AudioStreamBasicDescription,
) -> Option<(u32, u16, NativeSampleFormat, u32)> {
    let channels = u16::try_from(format.mChannelsPerFrame).ok()?;
    let rate = format.mSampleRate as u32;
    if format.mFormatID != kAudioFormatLinearPCM
        || channels == 0
        || !(8_000..=192_000).contains(&rate)
        || f64::from(rate) != format.mSampleRate
    {
        return None;
    }
    let planar = format.mFormatFlags & kAudioFormatFlagIsNonInterleaved != 0;
    let flags = format.mFormatFlags & !kAudioFormatFlagIsNonInterleaved;
    let sample_format = match format.mBitsPerChannel {
        32 if flags == kAudioFormatFlagsNativeFloatPacked => NativeSampleFormat::F32,
        16 if flags == (kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked) => {
            NativeSampleFormat::I16
        }
        32 if flags == (kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked) => {
            NativeSampleFormat::I32
        }
        _ => return None,
    };
    let bytes_per_frame = sample_format.byte_size() * if planar { 1 } else { u32::from(channels) };
    if format.mFramesPerPacket != 1
        || format.mBytesPerFrame != bytes_per_frame
        || format.mBytesPerPacket != bytes_per_frame
    {
        return None;
    }
    let buffers = if planar { u32::from(channels) } else { 1 };
    Some((rate, channels, sample_format, buffers))
}

#[cfg(any(test, feature = "native-capture"))]
fn combine_stream_formats(streams: &[AudioStreamBasicDescription]) -> Option<NativeInputFormat> {
    let first = *streams.first()?;
    let (sample_rate, mut total_channels, sample_format, mut expected_buffers) =
        parse_native_stream_asbd(first)?;
    for &stream in &streams[1..] {
        let (rate, channels, fmt, buffers) = parse_native_stream_asbd(stream)?;
        if rate != sample_rate || fmt != sample_format {
            return None;
        }
        total_channels = total_channels.checked_add(channels)?;
        expected_buffers = expected_buffers.checked_add(buffers)?;
    }
    Some(NativeInputFormat {
        sample_rate,
        channels: total_channels,
        sample_format,
        expected_buffers,
    })
}

/// Only handle unambiguous native PCM here. CPAL chooses an interleaved
/// callback layout independently of the device's native channel layout.
fn input_format(format: AudioStreamBasicDescription) -> Option<cpal::SupportedStreamConfig> {
    let channels = u16::try_from(format.mChannelsPerFrame).ok()?;
    let rate = format.mSampleRate as u32;
    if format.mFormatID != kAudioFormatLinearPCM
        || channels == 0
        || rate == 0
        || f64::from(rate) != format.mSampleRate
    {
        return None;
    }
    let planar = format.mFormatFlags & kAudioFormatFlagIsNonInterleaved != 0;
    let flags = format.mFormatFlags & !kAudioFormatFlagIsNonInterleaved;
    let sample = match format.mBitsPerChannel {
        32 if flags == kAudioFormatFlagsNativeFloatPacked => cpal::SampleFormat::F32,
        16 if flags == (kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked) => {
            cpal::SampleFormat::I16
        }
        _ => return None,
    };
    let bytes_per_frame =
        sample.sample_size() as u32 * if planar { 1 } else { u32::from(channels) };
    if format.mFramesPerPacket != 1
        || format.mBytesPerFrame != bytes_per_frame
        || format.mBytesPerPacket != bytes_per_frame
    {
        return None;
    }
    Some(cpal::SupportedStreamConfig::new(
        channels,
        rate,
        cpal::SupportedBufferSize::Unknown,
        sample,
    ))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub devices: Vec<Microphone>,
    pub default: Option<Microphone>,
}

fn default_input_id() -> Result<AudioObjectID> {
    read_scalar(
        SYSTEM,
        &address(
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal,
        ),
    )
}

impl InputSnapshot {
    fn query() -> Result<Arc<Self>> {
        let property = address(
            kAudioHardwarePropertyDevices,
            kAudioObjectPropertyScopeGlobal,
        );
        let bytes = property_size(SYSTEM, &property)?;
        let mut ids = vec![0; bytes as usize / size_of::<AudioObjectID>()];
        let bytes = read_property(SYSTEM, &property, &mut ids)?;
        ids.truncate(bytes as usize / size_of::<AudioObjectID>());

        let default_id = default_input_id().unwrap_or(kAudioObjectUnknown);

        let mut inputs = Inputs::default();
        let mut hal_ids = Vec::new();
        for id in ids {
            if !is_microphone(id).unwrap_or(false) {
                continue;
            }
            let Ok(device) = describe(id) else {
                continue;
            };
            if id == default_id {
                inputs.default = Some(device.clone());
            }
            inputs.devices.push(device);
            hal_ids.push(id);
        }
        let snapshot = Arc::new(Self {
            captured_at: Instant::now(),
            inputs,
            hal_ids,
            default_id,
        });
        if let Ok(mut guard) = INPUTS_CACHE.lock() {
            *guard = Some(Arc::clone(&snapshot));
        }
        Ok(snapshot)
    }

    fn cached() -> Option<Arc<Self>> {
        let guard = INPUTS_CACHE.lock().ok()?;
        guard
            .as_ref()
            .filter(|entry| entry.captured_at.elapsed() < INPUTS_CACHE_TTL)
            .cloned()
    }

    fn resolve(
        &self,
        selected: Option<&Microphone>,
        default_id: AudioObjectID,
        cached: bool,
    ) -> Option<(&Microphone, AudioObjectID)> {
        let mic = self.inputs.resolve(selected)?;
        // The listener runs asynchronously. A default switch may have beaten
        // its notification. A missing selection may also have reconnected.
        // Only fall back to a different microphone after fresh enumeration.
        if cached && selected.map_or(self.default_id != default_id, |sel| sel.id != mic.id) {
            return None;
        }
        let index = self
            .inputs
            .devices
            .iter()
            .position(|item| item.id == mic.id)?;
        Some((mic, self.hal_ids[index]))
    }
}

impl Inputs {
    /// Enumerate available input microphones directly via CoreAudio HAL metadata
    /// without instantiating an audio unit or opening any stream.
    pub fn current() -> Result<Self> {
        Ok(InputSnapshot::query()?.inputs.clone())
    }

    pub fn cached_or_current() -> Result<Self> {
        match InputSnapshot::cached() {
            Some(snapshot) => Ok(snapshot.inputs.clone()),
            None => Self::current(),
        }
    }

    /// Resolve the device on the capture worker. Never cache the stream format
    /// or AudioUnit. Validate the HAL object against its persistent UID and
    /// input/tap status before letting CPAL use it, even after a cache hit.
    pub(crate) fn capture_device(
        selected: Option<&Microphone>,
        refresh: bool,
    ) -> Result<CaptureDevice> {
        let (snapshot, cached) = match InputSnapshot::cached().filter(|_| !refresh) {
            Some(snapshot) => (snapshot, true),
            None => (InputSnapshot::query()?, false),
        };
        let default_id = if cached && selected.is_none() {
            default_input_id()?
        } else {
            snapshot.default_id
        };
        let (mic, id) = snapshot
            .resolve(selected, default_id, cached)
            .context("No microphone available. Connect an input device")?;
        type CoreAudioDevice = <cpal::platform::CoreAudioHost as HostTrait>::Device;
        let device: cpal::Device = CoreAudioDevice::new(id).into();
        ensure!(
            device.id()?.to_string() == mic.id && is_microphone(id)?,
            "Microphone changed before recording started"
        );
        Ok(CaptureDevice {
            microphone: mic.clone(),
            device,
            cached,
            hal_id: id,
        })
    }

    /// Invalidate the cached CoreAudio HAL input list so the next lookup queries live HAL state.
    pub fn invalidate_cache() {
        if let Ok(mut guard) = INPUTS_CACHE.lock() {
            *guard = None;
        }
    }

    pub fn resolve(&self, selected: Option<&Microphone>) -> Option<&Microphone> {
        selected
            .and_then(|sel| self.devices.iter().find(|d| d.id == sel.id))
            .or(self.default.as_ref())
            .or_else(|| self.devices.first())
    }
}

/// Event-driven CoreAudio HAL property listener for device list and default input changes.
///
/// Unregisters both listener blocks automatically on `Drop`.
pub struct DeviceChangeListener {
    queue: DispatchRetained<DispatchQueue>,
    block: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>,
    devices_addr: AudioObjectPropertyAddress,
    default_input_addr: AudioObjectPropertyAddress,
}

impl DeviceChangeListener {
    pub fn register(on_change: impl Fn() + Send + Sync + 'static) -> Result<Self> {
        let queue = DispatchQueue::new("computer.nemo.dictate.coreaudio", None);
        let block = RcBlock::new(
            move |_num_addresses: u32, _addresses: NonNull<AudioObjectPropertyAddress>| {
                Inputs::invalidate_cache();
                on_change();
            },
        );
        let devices_addr = address(
            kAudioHardwarePropertyDevices,
            kAudioObjectPropertyScopeGlobal,
        );
        let default_input_addr = address(
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal,
        );
        let listener_ptr = RcBlock::as_ptr(&block)
            as *mut DynBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>;

        // SAFETY: `devices_addr` is valid for the duration of the call, `queue` is retained
        // by `Self`, and `block` is copied by CoreAudio and retained by `Self` until removed
        // in `Drop`.
        let status_devices = unsafe {
            AudioObjectAddPropertyListenerBlock(
                SYSTEM,
                NonNull::from(&devices_addr),
                Some(&*queue),
                listener_ptr,
            )
        };
        ensure!(
            status_devices == 0,
            "AudioObjectAddPropertyListenerBlock(kAudioHardwarePropertyDevices) failed ({status_devices})"
        );

        let status_default = unsafe {
            AudioObjectAddPropertyListenerBlock(
                SYSTEM,
                NonNull::from(&default_input_addr),
                Some(&*queue),
                listener_ptr,
            )
        };
        if status_default != 0 {
            unsafe {
                let _ = AudioObjectRemovePropertyListenerBlock(
                    SYSTEM,
                    NonNull::from(&devices_addr),
                    Some(&*queue),
                    listener_ptr,
                );
            }
            anyhow::bail!(
                "AudioObjectAddPropertyListenerBlock(kAudioHardwarePropertyDefaultInputDevice) failed ({status_default})"
            );
        }

        Ok(Self {
            queue,
            block,
            devices_addr,
            default_input_addr,
        })
    }
}

impl Drop for DeviceChangeListener {
    fn drop(&mut self) {
        let listener_ptr = RcBlock::as_ptr(&self.block)
            as *mut DynBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>;
        // SAFETY: Both addresses were registered with the exact same queue and listener block.
        unsafe {
            let _ = AudioObjectRemovePropertyListenerBlock(
                SYSTEM,
                NonNull::from(&self.devices_addr),
                Some(&*self.queue),
                listener_ptr,
            );
            let _ = AudioObjectRemovePropertyListenerBlock(
                SYSTEM,
                NonNull::from(&self.default_input_addr),
                Some(&*self.queue),
                listener_ptr,
            );
        }
    }
}

fn is_microphone(id: AudioObjectID) -> Result<bool> {
    let input = address(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput);
    if property_size(id, &input)? == 0 {
        return Ok(false);
    }
    let taps = address(
        kAudioAggregateDevicePropertyTapList,
        kAudioObjectPropertyScopeGlobal,
    );
    if !unsafe { AudioObjectHasProperty(id, NonNull::from(&taps)) } {
        return Ok(true);
    }
    let taps: *mut CFArray = read_scalar(id, &taps)?;
    Ok(NonNull::new(taps).is_none_or(|taps| unsafe { CFRetained::from_raw(taps) }.count() == 0))
}

fn describe(id: AudioObjectID) -> Result<Microphone> {
    let uid = string_property(id, kAudioDevicePropertyDeviceUID)?;
    let name = string_property(id, kAudioObjectPropertyName)?;
    Ok(Microphone {
        id: cpal::DeviceId(cpal::HostId::CoreAudio, uid).to_string(),
        name,
    })
}

fn string_property(id: AudioObjectID, selector: u32) -> Result<String> {
    let raw: *mut CFString = read_scalar(id, &address(selector, kAudioObjectPropertyScopeGlobal))?;
    let raw = NonNull::new(raw).context("CoreAudio returned no device metadata")?;
    Ok(unsafe { CFRetained::from_raw(raw) }.to_string())
}

fn address(selector: u32, scope: u32) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    }
}

fn property_size(id: AudioObjectID, address: &AudioObjectPropertyAddress) -> Result<u32> {
    let mut bytes = 0;
    let status = unsafe {
        AudioObjectGetPropertyDataSize(
            id,
            NonNull::from(address),
            0,
            std::ptr::null(),
            NonNull::from(&mut bytes),
        )
    };
    ensure!(
        status == 0,
        "Cannot read CoreAudio property size ({status})"
    );
    Ok(bytes)
}

fn read_scalar<T: Copy + Default>(
    id: AudioObjectID,
    address: &AudioObjectPropertyAddress,
) -> Result<T> {
    let mut value = T::default();
    let bytes = read_property(id, address, std::slice::from_mut(&mut value))?;
    ensure!(
        bytes as usize == size_of::<T>(),
        "Unexpected CoreAudio property size"
    );
    Ok(value)
}

fn read_property<T: Copy>(
    id: AudioObjectID,
    address: &AudioObjectPropertyAddress,
    buffer: &mut [T],
) -> Result<u32> {
    let mut bytes = u32::try_from(std::mem::size_of_val(buffer))?;
    if bytes == 0 {
        return Ok(0);
    }
    let status = unsafe {
        AudioObjectGetPropertyData(
            id,
            NonNull::from(address),
            0,
            std::ptr::null(),
            NonNull::from(&mut bytes),
            NonNull::from(&mut buffer[0]).cast(),
        )
    };
    ensure!(status == 0, "Cannot read CoreAudio property ({status})");
    ensure!(
        bytes as usize <= std::mem::size_of_val(buffer),
        "Unexpected CoreAudio property size"
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn only_builtin_input_without_outputs_can_skip_duplicate_probe() {
        let builtin = kAudioDeviceTransportTypeBuiltIn;
        let rate = size_of::<AudioValueRange>() as u32;
        assert!(input_only_preflight(builtin, 0, rate));
        assert!(!input_only_preflight(0, 0, rate));
        assert!(!input_only_preflight(builtin, 4, rate));
        assert!(!input_only_preflight(builtin, 0, 0));
        assert!(!input_only_preflight(builtin, 0, rate - 1));
    }

    const MONO: AudioStreamBasicDescription = AudioStreamBasicDescription {
        mSampleRate: 48000.0,
        mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: kAudioFormatFlagsNativeFloatPacked,
        mBytesPerPacket: 4,
        mFramesPerPacket: 1,
        mBytesPerFrame: 4,
        mChannelsPerFrame: 1,
        mBitsPerChannel: 32,
        mReserved: 0,
    };

    #[test]
    fn hal_pcm_preserves_current_channels_rate_type_and_default_buffer() {
        for (raw, expected) in [
            (MONO, cpal::SampleFormat::F32),
            (
                AudioStreamBasicDescription {
                    mFormatFlags: MONO.mFormatFlags | kAudioFormatFlagIsNonInterleaved,
                    mChannelsPerFrame: 2,
                    ..MONO
                },
                cpal::SampleFormat::F32,
            ),
            (
                AudioStreamBasicDescription {
                    mSampleRate: 44100.0,
                    mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
                    mChannelsPerFrame: 2,
                    mBitsPerChannel: 16,
                    ..MONO
                },
                cpal::SampleFormat::I16,
            ),
        ] {
            let supported = input_format(raw).expect("native PCM");
            assert_eq!(supported.sample_format(), expected);
            assert_eq!(
                supported.config(),
                cpal::StreamConfig {
                    channels: raw.mChannelsPerFrame as u16,
                    sample_rate: raw.mSampleRate as u32,
                    buffer_size: cpal::BufferSize::Default,
                }
            );
        }
    }

    #[test]
    fn incomplete_or_unfamiliar_input_format_defers_to_cpal() {
        let edits: &[fn(&mut AudioStreamBasicDescription)] = &[
            |f| f.mSampleRate = 0.0,
            |f| f.mSampleRate = 48000.5,
            |f| f.mSampleRate = f64::NAN,
            |f| f.mSampleRate = f64::INFINITY,
            |f| f.mChannelsPerFrame = 0,
            |f| f.mChannelsPerFrame = 65537,
            |f| f.mFormatID = 0,
            |f| f.mFormatFlags &= !kAudioFormatFlagIsPacked,
            |f| f.mFormatFlags |= kAudioFormatFlagIsSignedInteger,
            |f| f.mBitsPerChannel = 24,
            |f| f.mBytesPerFrame = 2,
            |f| f.mFramesPerPacket = 0,
            |f| f.mBytesPerPacket = 0,
        ];
        for edit in edits {
            let mut format = MONO;
            edit(&mut format);
            assert!(input_format(format).is_none(), "{format:?}");
        }
    }

    #[test]
    fn fresh_resolution_retries_saved_uid_after_default_fallback() {
        let builtin = Microphone {
            id: "coreaudio:builtin".into(),
            name: "Built-in".into(),
        };
        let saved = Microphone {
            id: "coreaudio:usb".into(),
            name: "Samson Q9U".into(),
        };
        let mut inputs = Inputs {
            devices: vec![builtin.clone()],
            default: Some(builtin.clone()),
        };
        assert_eq!(inputs.resolve(Some(&saved)), Some(&builtin));
        inputs.devices.push(saved.clone());
        assert_eq!(inputs.resolve(Some(&saved)), Some(&saved));
        assert_eq!(inputs.resolve(None), Some(&builtin));
    }

    #[test]
    fn cached_hal_id_requires_current_default_or_matching_explicit_microphone() {
        let builtin = Microphone {
            id: "coreaudio:builtin".into(),
            name: "Mic".into(),
        };
        let usb = Microphone {
            id: "coreaudio:usb".into(),
            name: "Mic".into(),
        };
        let snapshot = InputSnapshot {
            captured_at: Instant::now(),
            inputs: Inputs {
                devices: vec![builtin.clone(), usb.clone()],
                default: Some(builtin.clone()),
            },
            hal_ids: vec![10, 11],
            default_id: 10,
        };
        assert_eq!(snapshot.resolve(None, 10, true), Some((&builtin, 10)));
        assert_eq!(snapshot.resolve(None, 11, true), None);
        assert_eq!(snapshot.resolve(Some(&usb), 10, true), Some((&usb, 11)));
        assert_eq!(
            snapshot.resolve(Some(&builtin), 11, true),
            Some((&builtin, 10))
        );
        let missing = Microphone {
            id: "coreaudio:gone".into(),
            name: "Mic".into(),
        };
        assert_eq!(snapshot.resolve(Some(&missing), 10, true), None);
        assert_eq!(
            snapshot.resolve(Some(&missing), 10, false),
            Some((&builtin, 10))
        );
    }

    #[test]
    fn hal_metadata_uses_cpal_device_ids_without_opening_streams() {
        let inputs = Inputs::current().expect("CoreAudio HAL device query");
        for mic in &inputs.devices {
            let id: cpal::DeviceId = mic.id.parse().expect("valid cpal DeviceId");
            assert_eq!(id.0, cpal::HostId::CoreAudio);
            assert_eq!(id.to_string(), mic.id);
        }
        if let Some(default) = inputs.default {
            assert!(inputs.devices.contains(&default));
        }
    }

    #[test]
    fn event_driven_property_listener_registers_and_unregisters_cleanly() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let listener = DeviceChangeListener::register(move || {
            hits_cb.fetch_add(1, Ordering::Relaxed);
        })
        .expect("register CoreAudio property listener blocks");
        drop(listener);
    }

    #[test]
    fn cached_inputs_reuses_snapshot_until_invalidated() {
        Inputs::invalidate_cache();
        let fresh = Inputs::current().expect("initial CoreAudio HAL query");
        let cached = Inputs::cached_or_current().expect("cached CoreAudio HAL lookup");
        assert_eq!(fresh, cached);
        Inputs::invalidate_cache();
        let reloaded = Inputs::cached_or_current().expect("reloaded CoreAudio HAL lookup");
        assert_eq!(reloaded.devices.len(), fresh.devices.len());
    }

    #[test]
    fn direct_hal_preflight_requires_nonzero_aligned_sample_rate_ranges() {
        let range = size_of::<AudioValueRange>() as u32;
        assert!(direct_hal_preflight(range));
        assert!(direct_hal_preflight(range * 4));
        assert!(!direct_hal_preflight(0));
        assert!(!direct_hal_preflight(range - 1));
    }

    #[test]
    fn native_stream_format_supports_usb_multichannel_planar_i16_i32_and_rates() {
        // Stereo interleaved 44.1 kHz i16 (typical USB mic)
        let usb_i16 = AudioStreamBasicDescription {
            mSampleRate: 44100.0,
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4,
            mBytesPerFrame: 4,
            mChannelsPerFrame: 2,
            mBitsPerChannel: 16,
            ..MONO
        };
        assert_eq!(
            combine_stream_formats(&[usb_i16]),
            Some(NativeInputFormat {
                sample_rate: 44100,
                channels: 2,
                sample_format: NativeSampleFormat::I16,
                expected_buffers: 1,
            })
        );

        // 4-channel non-interleaved 96 kHz i32 (USB audio interface)
        let usb_i32_planar = AudioStreamBasicDescription {
            mSampleRate: 96000.0,
            mFormatFlags: kAudioFormatFlagIsSignedInteger
                | kAudioFormatFlagIsPacked
                | kAudioFormatFlagIsNonInterleaved,
            mBytesPerPacket: 4,
            mBytesPerFrame: 4,
            mChannelsPerFrame: 4,
            mBitsPerChannel: 32,
            ..MONO
        };
        assert_eq!(
            combine_stream_formats(&[usb_i32_planar]),
            Some(NativeInputFormat {
                sample_rate: 96000,
                channels: 4,
                sample_format: NativeSampleFormat::I32,
                expected_buffers: 4,
            })
        );

        // Multi-stream device (two 2-channel interleaved 48 kHz f32 streams)
        let stereo_f32 = AudioStreamBasicDescription {
            mBytesPerPacket: 8,
            mBytesPerFrame: 8,
            mChannelsPerFrame: 2,
            ..MONO
        };
        assert_eq!(
            combine_stream_formats(&[stereo_f32, stereo_f32]),
            Some(NativeInputFormat {
                sample_rate: 48000,
                channels: 4,
                sample_format: NativeSampleFormat::F32,
                expected_buffers: 2,
            })
        );

        // 16 kHz mono (Bluetooth HFP / AirPods)
        let bt_16k = AudioStreamBasicDescription {
            mSampleRate: 16000.0,
            ..MONO
        };
        assert_eq!(
            combine_stream_formats(&[bt_16k]),
            Some(NativeInputFormat {
                sample_rate: 16000,
                channels: 1,
                sample_format: NativeSampleFormat::F32,
                expected_buffers: 1,
            })
        );
    }

    #[test]
    fn native_stream_format_rejects_mismatched_or_unsupported_layouts() {
        assert_eq!(combine_stream_formats(&[]), None);

        // Out-of-range sample rates for live resampler (< 8k or > 192k)
        assert_eq!(
            combine_stream_formats(&[AudioStreamBasicDescription {
                mSampleRate: 4000.0,
                ..MONO
            }]),
            None
        );
        assert_eq!(
            combine_stream_formats(&[AudioStreamBasicDescription {
                mSampleRate: 384000.0,
                ..MONO
            }]),
            None
        );

        // Mismatched sample rates across streams
        let r44 = AudioStreamBasicDescription {
            mSampleRate: 44100.0,
            ..MONO
        };
        assert_eq!(combine_stream_formats(&[MONO, r44]), None);

        // Mismatched sample formats across streams (f32 + i32)
        let i32_mono = AudioStreamBasicDescription {
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            ..MONO
        };
        assert_eq!(combine_stream_formats(&[MONO, i32_mono]), None);

        // 24-bit packed defers to CPAL
        let i24_mono = AudioStreamBasicDescription {
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBitsPerChannel: 24,
            mBytesPerFrame: 3,
            mBytesPerPacket: 3,
            ..MONO
        };
        assert_eq!(combine_stream_formats(&[i24_mono]), None);
    }

    #[test]
    fn live_hal_devices_report_metadata_without_opening_streams() {
        let inputs = Inputs::current().expect("CoreAudio HAL device query");
        for mic in &inputs.devices {
            if let Ok(dev) = Inputs::capture_device(Some(mic), false)
                && let Some(fmt) = dev.native_input_format()
            {
                assert!((8_000..=192_000).contains(&fmt.sample_rate));
                assert!(fmt.channels > 0);
                assert!(fmt.expected_buffers > 0);
            }
        }
    }
}
