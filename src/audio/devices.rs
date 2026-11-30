//! Read CoreAudio device metadata without creating an audio unit.
use super::{Inputs, Microphone};
use anyhow::{Context, Result, ensure};
use objc2_core_audio::{
    AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectHasProperty,
    AudioObjectID, AudioObjectPropertyAddress, kAudioAggregateDevicePropertyTapList,
    kAudioDevicePropertyDeviceUID, kAudioDevicePropertyStreams,
    kAudioHardwarePropertyDefaultInputDevice, kAudioHardwarePropertyDevices,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal,
    kAudioObjectPropertyScopeInput, kAudioObjectSystemObject, kAudioObjectUnknown,
};
use objc2_core_foundation::{CFArray, CFRetained, CFString};
use std::{mem::size_of, ptr::NonNull};

const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

pub(super) fn current() -> Result<Inputs> {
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
            // A device can disappear between enumeration and the metadata reads.
            continue;
        };
        if id == default_id {
            inputs.default = Some(device.clone());
        }
        inputs.devices.push(device);
    }
    Ok(inputs)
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
    // SAFETY: the address is initialized and remains valid for the call.
    if !unsafe { AudioObjectHasProperty(id, NonNull::from(&taps)) } {
        return Ok(true);
    }
    // The HAL returns a retained CFArray of process tap UIDs for an aggregate device.
    let taps: *mut CFArray = read_scalar(id, &taps)?;
    // SAFETY: this property returns an owned CFArray reference when non-null.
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
    // SAFETY: the UID and name properties return owned CFString references.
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
    // SAFETY: address and size point to initialized values for the duration of the call.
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
    // SAFETY: each caller supplies the documented property type. The HAL receives
    // the initialized buffer and its byte capacity.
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
    #[test]
    fn hal_metadata_uses_cpal_device_ids_without_opening_streams() {
        let inputs = super::current().expect("CoreAudio device discovery");
        for microphone in &inputs.devices {
            let id: cpal::DeviceId = microphone.id.parse().expect("valid CPAL device ID");
            assert_eq!(id.0, cpal::HostId::CoreAudio);
            assert_eq!(id.to_string(), microphone.id);
        }
        if let Some(default) = inputs.default {
            assert!(inputs.devices.contains(&default));
        }
    }
}
