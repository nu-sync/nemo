use anyhow::{Context, Result, ensure};
use std::{fs::File, io::BufReader, path::Path};

pub const MAX_RECORDING_SECONDS: u64 = 1000;

pub fn read_mono_pcm16(path: &Path) -> Result<(Vec<i16>, u32)> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut reader = hound::WavReader::new(BufReader::new(file))
        .with_context(|| format!("invalid WAV {}", path.display()))?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected mono PCM16 WAV (got {} ch, {}-bit {:?})",
        spec.channels,
        spec.bits_per_sample,
        spec.sample_format
    );
    ensure!(
        matches!(spec.sample_rate, 16_000 | 48_000),
        "expected 48 kHz or 16 kHz WAV (got {} Hz)",
        spec.sample_rate
    );
    ensure!(
        u64::from(reader.duration()) <= MAX_RECORDING_SECONDS * u64::from(spec.sample_rate),
        "WAV exceeds {} s limit",
        MAX_RECORDING_SECONDS
    );
    let pcm = reader.samples::<i16>().collect::<Result<Vec<_>, _>>()?;
    Ok((pcm, spec.sample_rate))
}
