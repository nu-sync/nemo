//! CoreAudio HAL device discovery and event-driven device change listener.
//!
//! Uses `AudioObjectAddPropertyListenerBlock` on `kAudioObjectSystemObject` for
//! `kAudioHardwarePropertyDevices` and `kAudioHardwarePropertyDefaultInputDevice`.
//! Zero 2-second polling loops and zero thread spawns.

use anyhow::{Context, Result, ensure};
use block2::{DynBlock, RcBlock};
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2_core_audio::{
    AudioObjectAddPropertyListenerBlock, AudioObjectGetPropertyData,
    AudioObjectGetPropertyDataSize, AudioObjectHasProperty, AudioObjectID,
    AudioObjectPropertyAddress, AudioObjectRemovePropertyListenerBlock,
    kAudioAggregateDevicePropertyTapList, kAudioDevicePropertyDeviceUID,
    kAudioDevicePropertyStreams, kAudioHardwarePropertyDefaultInputDevice,
    kAudioHardwarePropertyDevices, kAudioObjectPropertyElementMain, kAudioObjectPropertyName,
    kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyScopeInput, kAudioObjectSystemObject,
    kAudioObjectUnknown,
};
use objc2_core_foundation::{CFArray, CFRetained, CFString};
use serde::{Deserialize, Serialize};
use std::{
    mem::size_of,
    ptr::NonNull,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;
/// TTL for cached CoreAudio HAL input enumeration (invalidated immediately by `DeviceChangeListener`).
const INPUTS_CACHE_TTL: Duration = Duration::from_secs(60);

static INPUTS_CACHE: OnceLock<Mutex<Option<(Instant, Inputs)>>> = OnceLock::new();

fn inputs_cache() -> &'static Mutex<Option<(Instant, Inputs)>> {
    INPUTS_CACHE.get_or_init(|| Mutex::new(None))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Microphone {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub devices: Vec<Microphone>,
    pub default: Option<Microphone>,
}

impl Inputs {
    /// Enumerate available input microphones directly via CoreAudio HAL metadata
    /// without instantiating an audio unit or opening any stream.
    pub fn current() -> Result<Self> {
        let property = address(
            kAudioHardwarePropertyDevices,
            kAudioObjectPropertyScopeGlobal,
        );
        let bytes = property_size(SYSTEM, &property)?;
        let mut ids = vec![0; bytes as usize / size_of::<AudioObjectID>()];
        let bytes = read_property(SYSTEM, &property, &mut ids)?;
        ids.truncate(bytes as usize / size_of::<AudioObjectID>());

        let default_id = read_scalar(
            SYSTEM,
            &address(
                kAudioHardwarePropertyDefaultInputDevice,
                kAudioObjectPropertyScopeGlobal,
            ),
        )
        .unwrap_or(kAudioObjectUnknown);

        let mut inputs = Inputs::default();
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
        }
        if let Ok(mut guard) = inputs_cache().lock() {
            *guard = Some((Instant::now(), inputs.clone()));
        }
        Ok(inputs)
    }

    /// Return the recently observed CoreAudio HAL input list without issuing synchronous
    /// HAL property IPC on every dictation Start. Refreshes automatically when empty,
    /// expired, or invalidated by [`DeviceChangeListener`] / [`Self::invalidate_cache`].
    pub fn cached_or_current() -> Result<Self> {
        if let Ok(guard) = inputs_cache().lock()
            && let Some((captured_at, cached)) = guard.as_ref()
            && captured_at.elapsed() < INPUTS_CACHE_TTL
        {
            return Ok(cached.clone());
        }
        Self::current()
    }

    /// Invalidate the cached CoreAudio HAL input list so the next lookup queries live HAL state.
    pub fn invalidate_cache() {
        if let Ok(mut guard) = inputs_cache().lock() {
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
