//! A single clock, script and synthetic speech input for both preview examples.
use anyhow::{Context, Result, ensure};
use nemo_daemon::{capture::VoiceBin, preview::OverlaySnapshot, state::Activity};
use std::{fs, path::Path};

pub const FPS: u32 = 60;
pub const COUNT: u32 = 22 * FPS;
pub const BINS_PER_SECOND: u32 = 200;

use Cue::*;

enum Cue {
    Open,
    Listen,
    Say(&'static str),
    Revise(&'static str),
    Stop,
    Finish,
}

// Frame, script action, optional chapter in the player.
const CUES: &[(u32, Cue, &str)] = &[
    (0, Open, "Opening"),
    (18, Listen, "Speaking"),
    (40, Say("Move the"), ""),
    (68, Say(" design review"), ""),
    (100, Say(" to Tuesday"), ""),
    (
        132,
        Revise("Move the design review to Thursday"),
        "Correction",
    ),
    (156, Say(" at ten."), "Pause"),
    (204, Say(" I’ll"), "Long draft"),
    (225, Say(" send"), ""),
    (256, Say(" the latest"), ""),
    (290, Say(" sketches to Maya"), ""),
    (337, Say(" and ask her"), ""),
    (376, Say(" to bring"), ""),
    (415, Say(" the color samples"), ""),
    (462, Say(" from yesterday’s"), ""),
    (490, Say(" meeting."), ""),
    (541, Say(" Could you"), ""),
    (582, Say(" book the room"), ""),
    (632, Say(" with the tall windows?"), ""),
    (693, Say(" I want to see"), ""),
    (754, Say(" how the colors look"), ""),
    (801, Say(" in daylight"), ""),
    (853, Say(" before we pick"), ""),
    (899, Say(" the fabric"), ""),
    (956, Say(" for the new"), ""),
    (991, Say(" chairs."), ""),
    (1068, Stop, "Quick stop"),
    (1071, Finish, ""),
    (1110, Open, "Restart"),
    (1128, Listen, ""),
    (1153, Say("Let’s"), ""),
    (1181, Say(" meet by"), ""),
    (1215, Say(" the window."), ""),
    (1248, Stop, "Finishing"),
    (1290, Finish, "Complete"),
];

fn synthetic_bin(index: u32) -> VoiceBin {
    let frame = index * FPS / BINS_PER_SECOND;
    if !matches!(frame, 18..156 | 204..490 | 519..632 | 659..991 | 1128..1231) {
        return VoiceBin::default();
    }
    let t = index as f32 / BINS_PER_SECOND as f32;
    let syllable = (t * 12. + (t * 5.).sin()).sin().powi(4);
    let stress = 0.55 + 0.3 * (t * 4.).sin() + 0.15 * (t * 19.).cos();
    let rms = 0.003 + 0.115 * syllable * stress;
    VoiceBin {
        rms,
        high: rms * (1.8 + 0.6 * (t * 73.).sin()),
        low: rms * (1.8 + 0.6 * (t * 61.).cos()),
    }
}

pub fn speech_bins(path: Option<&Path>) -> Result<Vec<VoiceBin>> {
    let count = COUNT * BINS_PER_SECOND / FPS;
    let Some(path) = path else {
        return Ok((0..count).map(synthetic_bin).collect());
    };
    let pcm = fs::read(path).with_context(|| format!("Reading {}", path.display()))?;
    const SAMPLES: usize = 16_000 / BINS_PER_SECOND as usize;
    ensure!(
        pcm.len() == count as usize * SAMPLES * 2,
        "Expected 22 seconds of 16 kHz mono signed 16-bit PCM"
    );
    Ok(pcm
        .chunks_exact(SAMPLES * 2)
        .map(|chunk| {
            let samples: [f32; SAMPLES] = std::array::from_fn(|i| {
                f32::from(i16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]])) / 32768.
            });
            VoiceBin::from_samples(&samples)
        })
        .collect())
}

pub fn timeline(drafts: bool) -> Vec<(u32, OverlaySnapshot, &'static str)> {
    let mut draft = String::new();
    CUES.iter()
        .map(|&(frame, ref cue, label)| {
            let activity = match cue {
                Open => Activity::Starting,
                Listen => {
                    draft.clear();
                    Activity::Recording
                }
                Say(words) | Revise(words) => {
                    if matches!(cue, Revise(_)) {
                        draft.clear();
                    }
                    draft.push_str(words);
                    Activity::Recording
                }
                Stop => Activity::Transcribing,
                Finish => Activity::Idle,
            };
            let snapshot = OverlaySnapshot::from_state(activity, drafts, &draft);

            (frame, snapshot, label)
        })
        .collect()
}
