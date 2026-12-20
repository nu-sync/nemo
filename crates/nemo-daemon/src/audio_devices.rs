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
}

// capture_device already checked input streams, UID and taps. The current
// PCM format proves a nonzero channel count at a valid sample rate.
fn input_only_preflight(transport: u32, output_bytes: u32, rate_bytes: u32) -> bool {
    transport == kAudioDeviceTransportTypeBuiltIn
        && output_bytes == 0
        && rate_bytes != 0
        && (rate_bytes as usize).is_multiple_of(size_of::<AudioValueRange>())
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
}
