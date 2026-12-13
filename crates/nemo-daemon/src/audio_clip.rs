//! Compact, session-owned microphone audio. Only an explicit audio Stop creates a file.
use anyhow::{Context, Result, ensure};
use objc2_audio_toolbox::{
    AudioConverterRef, AudioConverterSetProperty, AudioFileFlags, AudioFileID,
    AudioFileSetProperty, ExtAudioFileCreateWithURL, ExtAudioFileDispose, ExtAudioFileGetProperty,
    ExtAudioFileRef, ExtAudioFileSetProperty, ExtAudioFileWrite, kAudioConverterEncodeBitRate,
    kAudioFileM4AType, kAudioFilePropertyReserveDuration, kExtAudioFileProperty_AudioConverter,
    kExtAudioFileProperty_AudioFile, kExtAudioFileProperty_ClientDataFormat,
    kExtAudioFileProperty_ConverterConfig,
};
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, kAudioFormatFlagIsPacked,
    kAudioFormatFlagIsSignedInteger, kAudioFormatLinearPCM, kAudioFormatMPEG4AAC,
};
use objc2_core_foundation::CFURL;
use std::{
    fmt, fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    ptr::{self, NonNull},
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::TempPath;

// The restart sweep recognizes this exact file name format.
pub(crate) const CLIP_ID_LEN: usize = 6;

#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct AudioClip {
    rate: u32,
    pcm: Vec<i16>,
}

impl fmt::Debug for AudioClip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioClip")
            .field("frames", &self.pcm.len())
            .finish_non_exhaustive()
    }
}

impl AudioClip {
    pub(crate) fn new(rate: u32) -> Self {
        Self {
            rate,
            pcm: Vec::new(),
        }
    }

    /// Called on the drain worker, never in the CoreAudio callback. Preserve the
    /// input bandwidth, pauses and levels independently of the model's 16 kHz FIR.
    pub(crate) fn append(&mut self, mono: &[f32]) {
        self.pcm
            .extend(mono.iter().map(|s| (s * 32768.0).round() as i16));
    }

    pub(crate) fn pcm(&self) -> &[i16] {
        &self.pcm
    }

    pub fn frames(&self) -> usize {
        self.pcm.len()
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// No intermediate WAV. TempPath rolls back partial writes and cancellation.
    pub(crate) fn encode(&self, dir: &Path, canceled: &AtomicBool) -> Result<Option<TempPath>> {
        ensure!(!self.pcm.is_empty(), "Empty audio clip");
        if canceled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let path = tempfile::Builder::new()
            .prefix("Nemo-")
            .rand_bytes(CLIP_ID_LEN)
            .suffix(".m4a")
            .tempfile_in(dir)?
            .into_temp_path();
        let url = CFURL::from_file_path(&path).context("Invalid audio clip URL")?;
        let mut format = AudioStreamBasicDescription {
            mSampleRate: f64::from(
                [
                    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100,
                ]
                .into_iter()
                .find(|&r| r >= self.rate)
                .unwrap_or(48_000),
            ),
            mFormatID: kAudioFormatMPEG4AAC,
            mFormatFlags: 0,
            mBytesPerPacket: 0,
            mFramesPerPacket: 1024,
            mBytesPerFrame: 0,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 0,
            mReserved: 0,
        };
        let mut file = ptr::null_mut();
        // SAFETY: the URL and mono format live through Create. Only the fresh
        // tempfile in our private directory may be overwritten.
        status(unsafe {
            ExtAudioFileCreateWithURL(
                &url,
                kAudioFileM4AType,
                NonNull::from(&mut format),
                ptr::null(),
                (AudioFileFlags::EraseFile | AudioFileFlags::DontPageAlignAudioData).bits(),
                NonNull::from(&mut file),
            )
        })?;
        let result = self.write(file, canceled);
        // SAFETY: one Dispose per successful Create, including errors. It also
        // flushes the AAC encoder and finalizes the M4A container before paste.
        let closed = unsafe { ExtAudioFileDispose(file) };
        result?;
        status(closed)?;
        if canceled.load(Ordering::Acquire) {
            return Ok(None);
        }
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        Ok(Some(path))
    }

    fn write(&self, file: ExtAudioFileRef, canceled: &AtomicBool) -> Result<()> {
        let mut pcm = AudioStreamBasicDescription {
            mSampleRate: f64::from(self.rate),
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsPacked | kAudioFormatFlagIsSignedInteger,
            mBytesPerPacket: 2,
            mFramesPerPacket: 1,
            mBytesPerFrame: 2,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 16,
            mReserved: 0,
        };
        let mut converter: AudioConverterRef = ptr::null_mut();
        let mut size = size_of::<AudioConverterRef>() as u32;
        let mut bit_rate: u32 = match self.rate {
            ..=12_000 => 24_000,
            12_001..=24_000 => 48_000,
            _ => 96_000,
        };
        // SAFETY: each property buffer is the matching CoreAudio type and size.
        // The converter belongs to the open file. A null CFArrayRef tells the
        // file to pick up changes made directly to that converter.
        unsafe {
            let mut audio_file: AudioFileID = ptr::null_mut();
            let mut bytes = size_of::<AudioFileID>() as u32;
            status(ExtAudioFileGetProperty(
                file,
                kExtAudioFileProperty_AudioFile,
                NonNull::from(&mut bytes),
                NonNull::from(&mut audio_file).cast(),
            ))?;
            ensure!(!audio_file.is_null(), "Missing audio file");
            // Reserve the actual packet table rather than CoreAudio's default
            // multi-minute header (about 60 KiB even for a one-second clip).
            let mut seconds = self.frames() as f64 / f64::from(self.rate);
            status(AudioFileSetProperty(
                audio_file,
                kAudioFilePropertyReserveDuration,
                size_of_val(&seconds) as u32,
                NonNull::from(&mut seconds).cast(),
            ))?;
            status(ExtAudioFileSetProperty(
                file,
                kExtAudioFileProperty_ClientDataFormat,
                size_of_val(&pcm) as u32,
                NonNull::from(&mut pcm).cast(),
            ))?;
            status(ExtAudioFileGetProperty(
                file,
                kExtAudioFileProperty_AudioConverter,
                NonNull::from(&mut size),
                NonNull::from(&mut converter).cast(),
            ))?;
            ensure!(!converter.is_null(), "No AAC converter");
            status(AudioConverterSetProperty(
                converter,
                kAudioConverterEncodeBitRate,
                size_of_val(&bit_rate) as u32,
                NonNull::from(&mut bit_rate).cast(),
            ))?;
            let mut config = ptr::null::<objc2_core_foundation::CFArray>();
            status(ExtAudioFileSetProperty(
                file,
                kExtAudioFileProperty_ConverterConfig,
                size_of_val(&config) as u32,
                NonNull::from(&mut config).cast(),
            ))?;
        }
        for chunk in self.pcm.chunks(16_384) {
            if canceled.load(Ordering::Acquire) {
                break;
            }
            let mut buffers = AudioBufferList {
                mNumberBuffers: 1,
                mBuffers: [AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: size_of_val(chunk) as u32,
                    mData: chunk.as_ptr().cast_mut().cast(),
                }],
            };
            // SAFETY: synchronous Write only reads this contiguous mono slice.
            status(unsafe {
                ExtAudioFileWrite(file, chunk.len() as u32, NonNull::from(&mut buffers))
            })?;
        }
        Ok(())
    }
}

fn status(code: i32) -> Result<()> {
    ensure!(code == 0, "Could not encode audio clip (CoreAudio {code})");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn native_m4a_round_trips_duration_bandwidth_and_pauses() {
        let dir = tempfile::tempdir().unwrap();
        for (input, output) in [
            (48_000, 48_000),
            (44_100, 44_100),
            (16_000, 16_000),
            (8_000, 8_000),
            (96_000, 48_000),
            (12_345, 16_000),
        ] {
            let mut clip = AudioClip::new(input);
            // A partial last block and a tone above the preview's Nyquist limit.
            let frequency = if input >= 44_100 { 10_000.0 } else { 440.0 };
            let samples: Vec<_> = (0..input * 2 + 123)
                .map(|i| {
                    let phase = i as f32 * std::f32::consts::TAU / input as f32;
                    if (input * 7 / 10..input * 8 / 10).contains(&i) {
                        // Quiet background chime 700 ms into the recording.
                        (phase * 1000.).sin() * 0.01
                    } else if (input / 2..input).contains(&i) {
                        0.0
                    } else {
                        (phase * frequency).sin() * 0.5
                    }
                })
                .collect();
            for block in samples.chunks(511) {
                clip.append(block);
            }
            let file = clip
                .encode(dir.path(), &AtomicBool::new(false))
                .unwrap()
                .unwrap();
            let meta = fs::metadata(&file).unwrap();
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
            assert!(meta.len() < samples.len() as u64 * 2);
            let info = Command::new("/usr/bin/afinfo").arg(&file).output().unwrap();
            let description = String::from_utf8_lossy(&info.stdout);
            assert!(
                info.status.success() && description.contains("aac "),
                "{description}"
            );
            assert!(
                description.contains(&format!("{output} Hz")),
                "{description}"
            );
            let frames = (clip.frames() as f64 * output as f64 / input as f64).round() as usize;
            assert!(
                description.contains(&format!("{frames} valid frames")),
                "{description}"
            );
            if output == 48_000 {
                let wav = dir.path().join(format!("{input}.wav"));
                assert!(
                    Command::new("/usr/bin/afconvert")
                        .args(["-f", "WAVE", "-d", "LEI16"])
                        .arg(&file)
                        .arg(&wav)
                        .status()
                        .unwrap()
                        .success()
                );
                let (pcm, rate) = nemo_audio::wav::read_mono_pcm16(&wav).unwrap();
                assert_eq!(rate, 48_000);
                assert_eq!(pcm.len(), frames);
                let peak = |part: &[i16]| part.iter().map(|s| s.unsigned_abs()).max().unwrap();
                assert!(peak(&pcm[500..20_000]) > 8_000);
                // A speech gate or trimming the pause would lose this event or
                // shift it in time. Leave room for the AAC transition windows.
                assert!(peak(&pcm[27_000..32_000]) < 100);
                assert!((200..600).contains(&peak(&pcm[34_000..38_000])));
                assert!(peak(&pcm[40_000..45_000]) < 100);
                assert!(peak(&pcm[frames - 1000..]) > 8_000);
                fs::remove_file(wav).unwrap();
            }
        }
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    #[test]
    fn pcm_saturates_and_cancellation_leaves_no_file() {
        let mut clip = AudioClip::new(48_000);
        clip.append(&[-2., -1., -0.5, 0., 0.5, 1., 2.]);
        assert_eq!(
            clip.pcm,
            [i16::MIN, i16::MIN, -16384, 0, 16384, i16::MAX, i16::MAX]
        );
        let dir = tempfile::tempdir().unwrap();
        assert!(
            clip.encode(dir.path(), &AtomicBool::new(true))
                .unwrap()
                .is_none()
        );
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }
}
