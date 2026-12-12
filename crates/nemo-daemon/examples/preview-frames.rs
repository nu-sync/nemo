//! Render a repeatable, silent comparison with the same AppKit views as dictation.
//! mbx run --release -p nemo-daemon --example preview-frames -- --output /tmp/frames
mod comparison;
use anyhow::{Context, Result};
use clap::Parser;
use comparison::{BINS_PER_SECOND, COUNT, FPS, speech_bins, timeline};
use nemo_daemon::{
    capture::{VoiceBin, VoiceFrame},
    preview::{Appearance, Edge, OverlayPhase, Palette},
    ui::OverlayController,
};
use objc2::{MainThreadMarker, rc::autoreleasepool};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
use tao::{
    event_loop::EventLoopBuilder,
    platform::macos::{ActivationPolicy, EventLoopExtMacOS},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    output: PathBuf,
    /// Optional silent input for the meter. Supply 22 seconds of synthetic
    /// speech in raw mono, 16 kHz, signed little-endian 16-bit PCM.
    #[arg(long)]
    synthetic_pcm: Option<PathBuf>,
    /// Export just these presets to bound PNG storage. Omit for the full catalog.
    #[arg(long, value_delimiter = ',')]
    presets: Vec<String>,
}

fn render(
    output: &Path,
    look: Appearance,
    size: &mut [f64; 2],
    bins: &[VoiceBin],
    mtm: MainThreadMarker,
) -> Result<()> {
    let dir = output.join(format!("{}-{:?}", look.color.label(), look.edge));
    fs::create_dir_all(&dir)?;
    let mut overlay = OverlayController::new_offscreen(mtm);
    let mut cues = timeline(true).into_iter().peekable();
    let mut start = 0;
    let mut visible = false;
    let mut recording = false;
    let dt = 1. / f64::from(FPS);
    for frame in 0..COUNT {
        autoreleasepool(|_| {
            if let Some((_, snapshot, _)) = cues.next_if(|cue| cue.0 == frame) {
                if snapshot.phase == OverlayPhase::Recording && !recording {
                    start = frame;
                }
                recording = snapshot.phase == OverlayPhase::Recording;
                visible = snapshot.phase != OverlayPhase::Hidden;
                overlay.apply_with_appearance(&snapshot, look);
            }
            let elapsed = Duration::from_secs_f64(f64::from(frame - start) * dt);
            // Each 5 ms interval is consumed once, even when frame boundaries
            // fall between samples. Reuse the same timeline for every design.
            let offset = |frame: u32| (frame * BINS_PER_SECOND / FPS) as usize;
            let segment = &bins[offset(frame)..offset(frame + 1)];
            let mut voice = VoiceFrame {
                count: segment.len(),
                ..VoiceFrame::default()
            };
            voice.bins[..segment.len()].copy_from_slice(segment);
            overlay.tick_with_voice(dt, elapsed, voice);
            // Lock the player's scale to the largest visible frame in points.
            // Once ordered out, the panel resets to a generic canvas size.
            if visible {
                let current = overlay.display_view().bounds().size;
                size[0] = size[0].max(current.width);
                size[1] = size[1].max(current.height);
            }
            overlay.snapshot_frame_png(&dir.join(format!("{frame:04}.png")))
        })?;
    }
    println!("{}", dir.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    for name in &args.presets {
        anyhow::ensure!(
            Palette::ALL
                .iter()
                .any(|p| name.eq_ignore_ascii_case(p.label())),
            "Unknown preset: {name}"
        );
    }
    let bins = speech_bins(args.synthetic_pcm.as_deref())?;
    let mut event_loop = EventLoopBuilder::<()>::with_user_event().build();
    event_loop.set_activation_policy(ActivationPolicy::Accessory);
    event_loop.set_activate_ignoring_other_apps(false);
    let mtm = MainThreadMarker::new().context("AppKit requires the main thread")?;
    let frames = args.output.join("frames");
    let mut sizes = BTreeMap::new();
    let mut designs = Vec::new();
    for &color in Palette::ALL {
        if !args.presets.is_empty()
            && !args
                .presets
                .iter()
                .any(|name| name.eq_ignore_ascii_case(color.label()))
        {
            continue;
        }
        designs.push(color.label());
        let size = sizes.entry(color.label()).or_insert([0.; 2]);
        for edge in Edge::ALL {
            render(&frames, color.preset(edge), size, &bins, mtm)?;
        }
    }
    let stages: Vec<_> = timeline(true)
        .iter()
        .filter(|cue| !cue.2.is_empty())
        .map(|cue| (f64::from(cue.0) / f64::from(FPS), cue.2))
        .collect();
    let manifest = serde_json::json!({ "fps": FPS, "count": COUNT, "stages": stages, "sizes": sizes, "designs": designs });
    fs::write(
        frames.join("manifest.js"),
        format!("window.PREVIEW = {manifest};\n"),
    )?;
    for (name, contents) in [
        (
            "index.html",
            include_bytes!("../../../verification/preview/comparison/index.html").as_slice(),
        ),
        (
            "style.css",
            include_bytes!("../../../verification/preview/comparison/style.css").as_slice(),
        ),
        (
            "player.js",
            include_bytes!("../../../verification/preview/comparison/player.js").as_slice(),
        ),
        (
            "coast.jpg",
            include_bytes!("../assets/coast.jpg").as_slice(),
        ),
        ("dusk.jpg", include_bytes!("../assets/dusk.jpg").as_slice()),
    ] {
        fs::write(args.output.join(name), contents)?;
    }
    println!("{}", args.output.join("index.html").display());
    Ok(())
}
