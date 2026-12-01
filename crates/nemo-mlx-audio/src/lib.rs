//! Opt-in acoustic and prompt embedding bridge for the pinned MLX graph bank.

mod detokenize;
mod mlx;
mod resample;
mod tokens;
mod wav;

use mlx::{Graph, Stream, Tensor};
use std::{
    collections::BTreeMap,
    ffi::{CStr, c_char},
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr, slice,
};

const WIDTH: usize = 2688;
const FILTER_TAPS: usize = 385;
const MAX_MEL_FRAMES: usize = 4000;
// Scheduled previews may append 160 ms of silence beyond the captured PCM.
const PREVIEW_PADDING_SAMPLES: usize = 2560;

pub struct AcousticBank {
    stream: Stream,
    logmel: Graph,
    asr: Graph,
    finish: Graph,
    resampler: resample::Resampler,
    shapes: BTreeMap<usize, usize>,
    output: Vec<u16>,
    preview: Option<resample::PreviewMemo>,
    reused_preview_blocks: usize,
}

#[repr(C)]
pub struct Prepared {
    words: *const u16,
    rows: usize,
    samples: usize,
}

impl AcousticBank {
    fn open(root: &Path) -> Option<Self> {
        let shapes = load_shapes(&fs::read_to_string(root.join("shapes.tsv")).ok()?)?;
        let taps = fs::read(root.join("filter.f64")).ok()?;
        if taps.len() != FILTER_TAPS * 8 {
            return None;
        }
        let taps: Vec<_> = taps
            .chunks_exact(8)
            .map(|tap| f64::from_le_bytes(tap.try_into().expect("8-byte filter coefficient")))
            .collect();
        if taps.iter().any(|tap| !tap.is_finite()) {
            return None;
        }

        let stream = Stream::pinned()?;
        Some(Self {
            stream,
            logmel: Graph::open(&root.join("logmel.mlxfn"))?,
            asr: Graph::open(&root.join("asr.mlxfn"))?,
            finish: Graph::open(&root.join("finish.mlxfn"))?,
            resampler: resample::Resampler::new(&taps),
            shapes,
            output: Vec::new(),
            preview: None,
            reused_preview_blocks: 0,
        })
    }

    fn remember_preview(&mut self, wav: &[u8]) -> bool {
        let Some(pcm) = wav::pcm48(wav) else {
            return false;
        };
        let samples = (pcm.len() / 2).div_ceil(3);
        let Some((&maximum, _)) = self.shapes.last_key_value() else {
            return false;
        };
        if samples > maximum + PREVIEW_PADDING_SAMPLES {
            return false;
        }
        if let Some(memo) =
            resample::PreviewMemo::build(&self.resampler, pcm, self.preview.as_ref())
        {
            self.preview = Some(memo);
            true
        } else {
            false
        }
    }

    fn prepare(&mut self, wav: &[u8]) -> Option<Prepared> {
        let preview = self.preview.take();
        self.reused_preview_blocks = 0;
        let pcm = wav::pcm48(wav)?;
        let samples = (pcm.len() / 2).div_ceil(3);
        let rows = *self.shapes.get(&samples)?;
        let (audio, reused) = self.resampler.decimate_pcm(pcm, preview.as_ref());
        self.reused_preview_blocks = reused;
        let audio = Tensor::waveform(&audio)?;
        // Export cannot represent this contiguous conversion. Keep the same
        // ASR dispatch order as the pinned helper before adding the speaker graph.
        let mel = self
            .logmel
            .apply(&[&audio], false)?
            .contiguous(&self.stream)?;
        let encoded = self.asr.apply(&[&mel], true)?;
        let embeddings = self.finish.apply(&[&mel, &encoded], false)?;
        embeddings
            .contiguous(&self.stream)?
            .copy_bf16(rows, WIDTH, &mut self.output)?;
        Some(Prepared {
            words: self.output.as_ptr(),
            rows,
            samples,
        })
    }
}

fn load_shapes(manifest: &str) -> Option<BTreeMap<usize, usize>> {
    let mut shapes = BTreeMap::new();
    for line in manifest.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let [samples, frames, rows] = <[&str; 3]>::try_from(fields).ok()?;
        let samples = samples.parse::<usize>().ok()?;
        let rows = rows.parse::<usize>().ok()?;
        let frames = frames.parse::<usize>().ok()?;
        if frames != samples / 160
            || !(1..=MAX_MEL_FRAMES).contains(&frames)
            || rows != 64 + frames.div_ceil(8)
            || shapes.insert(samples, rows).is_some()
        {
            return None;
        }
    }
    (!shapes.is_empty()).then_some(shapes)
}

/// Open one bank on the helper's main MLX GPU stream.
///
/// # Safety
///
/// `root` must be a valid C string throughout the call. The returned handle
/// must be owned by one thread and closed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_audio_open(root: *const c_char) -> *mut AcousticBank {
    if root.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let root = unsafe { CStr::from_ptr(root) }.to_str().ok()?;
        AcousticBank::open(Path::new(root)).map(|bank| Box::into_raw(Box::new(bank)))
    })
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

/// Close an open bank.
///
/// # Safety
///
/// `bank` must be null or a live handle returned by `nemo_mlx_audio_open`.
/// Call only after all borrowed embedding pointers have been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_audio_close(bank: *mut AcousticBank) {
    if !bank.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(Box::from_raw(bank)) }));
    }
}

/// Prepare one WAV and return borrowed BF16 words on success.
///
/// # Safety
///
/// `bank` must be an exclusively borrowed live handle. `wav` must point to
/// `length` initialized bytes and `prepared` must be writable. Copy the
/// returned words before invoking the bank again or closing it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_audio_prepare(
    bank: *mut AcousticBank,
    wav: *const u8,
    length: usize,
    prepared: *mut Prepared,
) -> i32 {
    if bank.is_null() || wav.is_null() || prepared.is_null() || length > isize::MAX as usize {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        (*bank).prepare(slice::from_raw_parts(wav, length))
    }));
    if let Ok(Some(result)) = result {
        unsafe { ptr::write(prepared, result) };
        0
    } else {
        1
    }
}

/// Remember the completed FFT windows of one optional preview.
///
/// # Safety
///
/// `bank` must be an exclusively borrowed live handle. `wav` must point to
/// `length` initialized bytes for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_audio_remember_preview(
    bank: *mut AcousticBank,
    wav: *const u8,
    length: usize,
) -> i32 {
    if bank.is_null() || wav.is_null() || length > isize::MAX as usize {
        return 1;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        (*bank).remember_preview(slice::from_raw_parts(wav, length))
    })) {
        Ok(true) => 0,
        _ => 1,
    }
}

/// Report how many complete windows the most recent prepare call reused.
///
/// # Safety
///
/// `bank` must be null or a live bank on its owning thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_audio_reused_preview_blocks(bank: *const AcousticBank) -> usize {
    unsafe { bank.as_ref() }.map_or(0, |bank| bank.reused_preview_blocks)
}

fn digest_matches_hex(digest: &[u8], expected: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    digest.len() * 2 == expected.len()
        && digest
            .iter()
            .zip(expected.as_bytes().chunks_exact(2))
            .all(|(&byte, pair)| pair == [HEX[usize::from(byte >> 4)], HEX[usize::from(byte & 15)]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_abi_rejects_null_bank() {
        assert_eq!(
            unsafe { nemo_mlx_audio_remember_preview(ptr::null_mut(), c"wav".as_ptr().cast(), 3) },
            1
        );
        assert_eq!(
            unsafe { nemo_mlx_audio_reused_preview_blocks(ptr::null()) },
            0
        );
    }

    #[test]
    fn admits_multiple_lengths_and_validates_rows() {
        let shapes = load_shapes("22080\t138\t82\n99360\t621\t142\n").unwrap();
        assert_eq!(shapes.get(&22080), Some(&82));
        assert_eq!(shapes.get(&99360), Some(&142));
        assert_eq!(shapes.get(&100_000), None);
        assert!(load_shapes("99360\t621\t141\n").is_none());
        assert!(load_shapes("99360\t621\t142\n99360\t621\t142\n").is_none());
    }
}
