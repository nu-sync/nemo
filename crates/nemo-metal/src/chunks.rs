//! Splits long recordings into chunks the encoder can hold.
//!
//! Matches `split_audio_chunks` in `engine/nemo_engine/cohere_v2.py`: chunks are at
//! most 35 s and end at the quietest 100 ms of their final 5 s, so a cut avoids words.

const SAMPLE_RATE: usize = 16_000;
/// Longest audio sent to the encoder at once. Its buffers hold 36 s.
pub const MAX_CHUNK_SAMPLES: usize = 35 * SAMPLE_RATE;
const SEARCH_SAMPLES: usize = 5 * SAMPLE_RATE;
const QUIET_WINDOW_SAMPLES: usize = 1_600; // 100 ms
const STEP_SAMPLES: usize = 320; // 20 ms

/// Where the first chunk of `audio` ends, or `None` when all of it fits in one chunk.
pub fn first_chunk_end(audio: &[f32]) -> Option<usize> {
    if audio.len() <= MAX_CHUNK_SAMPLES {
        return None;
    }
    let quietest = (MAX_CHUNK_SAMPLES - SEARCH_SAMPLES..=MAX_CHUNK_SAMPLES - QUIET_WINDOW_SAMPLES)
        .step_by(STEP_SAMPLES)
        .map(|start| {
            let window = &audio[start..start + QUIET_WINDOW_SAMPLES];
            (start, window.iter().map(|s| s * s).sum::<f32>())
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(MAX_CHUNK_SAMPLES, |(start, _)| start);
    // Cut inside the quiet window, on a 20 ms frame, to keep the words on both sides whole.
    Some(quietest + 2 * STEP_SAMPLES)
}

/// Join the transcripts of two neighboring stretches of audio.
pub fn join_text(before: &str, after: &str) -> String {
    match (before.is_empty(), after.is_empty()) {
        (true, _) => after.to_owned(),
        (false, true) => before.to_owned(),
        (false, false) => format!("{before} {after}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(audio: &[f32]) -> Vec<usize> {
        let mut rest = audio;
        let mut lengths = Vec::new();
        while let Some(end) = first_chunk_end(rest) {
            lengths.push(end);
            rest = &rest[end..];
        }
        lengths.push(rest.len());
        lengths
    }

    #[test]
    fn audio_that_fits_is_not_split() {
        assert_eq!(first_chunk_end(&[]), None);
        assert_eq!(first_chunk_end(&vec![0.1; MAX_CHUNK_SAMPLES]), None);
    }

    #[test]
    fn every_sample_of_a_long_recording_lands_in_a_chunk_that_fits() {
        for seconds in [36, 60, 120, 300] {
            for level in [0.0, 0.1] {
                let audio = vec![level; seconds * SAMPLE_RATE + 7];
                let lengths = split(&audio);
                assert_eq!(lengths.iter().sum::<usize>(), audio.len());
                assert!(lengths.iter().all(|&n| n > 0 && n <= MAX_CHUNK_SAMPLES));
            }
        }
    }

    #[test]
    fn the_cut_lands_in_the_gap_between_words() {
        let mut audio = vec![0.1; 50 * SAMPLE_RATE];
        let gap = 32 * SAMPLE_RATE + 4_000..32 * SAMPLE_RATE + 6_000; // 125 ms
        audio[gap.clone()].fill(0.0);
        let cut = first_chunk_end(&audio).unwrap();
        assert!(gap.contains(&cut), "{cut} is outside {gap:?}");
        assert_eq!(cut % STEP_SAMPLES, 0);
    }
}
