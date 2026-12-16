mod conditions;
mod engine;
mod format;
mod replay;
mod sandbox;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use engine::{Engine, EngineConfig, check_model_dir};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

const DEFAULT_PROFILE: &str = "cohere-transcribe-2";

#[derive(Deserialize)]
struct ManifestProfile {
    repository: String,
    revision: String,
}

#[derive(Deserialize)]
struct RootManifest {
    #[serde(default)]
    profiles: BTreeMap<String, ManifestProfile>,
}

#[derive(Parser)]
#[command(
    name = "nemo-replay",
    about = "Nemo Cohere Transcribe 2 (2B) replay CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug)]
struct TranscribeArgs {
    /// Emit one JSON report per input file on stdout.
    #[arg(long)]
    json: bool,
    /// Replay 48 kHz mono PCM16 WAVs at real-time speaking pace and measure Stop-to-text.
    #[arg(long)]
    replay_recording: bool,
    #[command(flatten)]
    pacing: replay::Pacing,
    /// Preserve trailing period instead of Nemo's default removal.
    #[arg(long)]
    keep_period: bool,
    /// Request push drafts during streaming replay.
    #[arg(long)]
    drafts: bool,
    /// Enable Clean Mode (`FLAG_CLEAN_MODE`, default ON) to remove filler words and repetitions.
    #[arg(long, conflicts_with = "verbatim")]
    clean: bool,
    /// Disable Clean Mode and emit verbatim transcripts (for exact WER benchmarks).
    #[arg(long, conflicts_with = "clean")]
    verbatim: bool,
    /// Path to prepared Cohere Transcribe 2 (2B) model directory.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Path to nemo-engine launcher script or binary.
    #[arg(long)]
    engine_cmd: Option<PathBuf>,
    /// Disable Seatbelt sandbox (for debugging only).
    #[arg(long)]
    no_sandbox: bool,
    /// Input mono PCM16 WAV files.
    #[arg(required = true)]
    files: Vec<PathBuf>,
}

#[derive(Subcommand)]
enum Commands {
    /// Print executable identity JSON.
    Identity,
    /// Transcribe WAV files using the UDS binary nemo-engine (paced replay or whole-file).
    Transcribe(TranscribeArgs),
    /// Replay WAV files at real-time speaking pace and measure Stop-to-text latency.
    Replay(TranscribeArgs),
}

fn embedded_profile() -> Result<ManifestProfile> {
    let root: RootManifest = serde_json::from_str(include_str!("../../../models/manifest.json"))
        .context("parse embedded models/manifest.json")?;
    root.profiles
        .into_iter()
        .find(|(k, _)| k == DEFAULT_PROFILE)
        .map(|(_, v)| v)
        .with_context(|| {
            format!("profile '{DEFAULT_PROFILE}' not found in embedded models/manifest.json")
        })
}

fn resolve_model_dir(explicit_dir: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(path) = explicit_dir {
        return Ok(path);
    }
    if let Ok(explicit) = env::var("NEMO_MODEL_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let profile = embedded_profile()?;
    let home = PathBuf::from(env::var("HOME").context("HOME is not set")?);
    let mut candidates = vec![
        home.join("Library/Application Support/Nemo/models")
            .join(&profile.revision),
    ];
    let hf_hub = env::var("HF_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| PathBuf::from(v).join("hub"))
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let hf_repo = format!("models--{}", profile.repository.replace('/', "--"));
    candidates.push(
        hf_hub
            .join(hf_repo)
            .join("snapshots")
            .join(&profile.revision),
    );

    for candidate in &candidates {
        if candidate.is_dir() {
            return Ok(candidate.clone());
        }
    }
    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "model profile '{DEFAULT_PROFILE}' (rev {}) not found in [{searched}] (pass --model-dir)",
        profile.revision
    )
}

fn default_engine_cmd() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_ENGINE")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    // Resolve sibling `engine/run-engine.sh` relative to manifest/repo or cwd.
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/run-engine.sh"),
        PathBuf::from("engine/run-engine.sh"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c.canonicalize()?);
        }
    }
    anyhow::bail!("could not locate engine/run-engine.sh (pass --engine-cmd or set NEMO_ENGINE)")
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let digest = Sha256::digest(&bytes);
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Identity => {
            let exe = env::current_exe()?.canonicalize()?;
            let digest = sha256_file(&exe)?;
            println!(
                "{}",
                serde_json::json!({
                    "executable": exe.display().to_string(),
                    "pid": std::process::id(),
                    "sha256": digest
                })
            );
            Ok(())
        }
        Commands::Transcribe(args) => run_transcribe(args, false),
        Commands::Replay(args) => run_transcribe(args, true),
    }
}

fn run_transcribe(args: TranscribeArgs, force_replay: bool) -> Result<()> {
    let replay_recording = force_replay || args.replay_recording;
    if !replay_recording && !args.pacing.is_default() {
        bail!("callback timing options require replay or --replay-recording");
    }
    let clean_mode = !args.verbatim;
    let model_dir = resolve_model_dir(args.model_dir)?;
    check_model_dir(&model_dir)?;
    let engine_cmd = match args.engine_cmd {
        Some(p) => p,
        None => default_engine_cmd()?,
    };

    if !args.no_sandbox {
        sandbox::confine_engine_local_only()?;
    }

    let cfg = EngineConfig {
        engine_cmd,
        model_dir,
        sandbox: !args.no_sandbox,
        extra_env: Vec::new(),
    };
    let mut engine = Engine::spawn(&cfg)?;
    eprintln!(
        "{}",
        serde_json::json!({
            "event": "engine_ready",
            "load_ms": engine.load_ms,
            "socket": engine.socket_path().display().to_string(),
            "sandbox": !args.no_sandbox,
            "clean_mode": clean_mode,
        })
    );

    let remove_period = !args.keep_period;
    for file in &args.files {
        let report = if replay_recording {
            replay::transcribe_replay(
                file,
                &mut engine,
                remove_period,
                args.drafts,
                clean_mode,
                args.pacing,
            )?
        } else {
            replay::transcribe_whole_file(file, &mut engine, remove_period, clean_mode)?
        };
        eprintln!(
            "{}",
            serde_json::json!({
                "event": "transcription",
                "file": report.file,
                "mode": report.mode,
                "decision": report.decision,
                "stop_to_text_ms": report.stop_to_text_ms,
                "rust_finalize_ms": report.rust_finalize_ms,
                "ipc_and_engine_ms": report.ipc_and_engine_ms,
                "metrics": report.metrics,
            })
        );
        if args.json {
            println!("{}", serde_json::to_string(&report)?);
        } else {
            println!("{}", report.formatted);
        }
    }
    engine.shutdown();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_transcribe_and_replay_with_clean_and_verbatim_flags() {
        // Default is Clean Mode (verbatim = false)
        let cli = Cli::try_parse_from(["nemo-replay", "transcribe", "--json", "clip.wav"]).unwrap();
        match cli.command {
            Commands::Transcribe(args) => {
                assert!(!args.verbatim);
                assert!(args.json);
                assert!(!args.replay_recording);
            }
            _ => panic!("expected Transcribe"),
        }

        let cli = Cli::try_parse_from([
            "nemo-replay",
            "replay",
            "--verbatim",
            "--drafts",
            "clip.wav",
        ])
        .unwrap();
        match cli.command {
            Commands::Replay(args) => {
                assert!(args.verbatim);
                assert!(!args.clean);
                assert!(args.drafts);
            }
            _ => panic!("expected Replay"),
        }

        let cli =
            Cli::try_parse_from(["nemo-replay", "transcribe", "--clean", "clip.wav"]).unwrap();
        match cli.command {
            Commands::Transcribe(args) => {
                assert!(args.clean);
                assert!(!args.verbatim);
            }
            _ => panic!("expected Transcribe"),
        }

        assert!(
            Cli::try_parse_from([
                "nemo-replay",
                "transcribe",
                "--clean",
                "--verbatim",
                "clip.wav"
            ])
            .is_err()
        );
    }

    #[test]
    fn embedded_manifest_resolves_cohere_profile() {
        let cohere = embedded_profile().unwrap();
        assert_eq!(cohere.repository, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(cohere.revision, "48365bd792a8542f8a833ee468c261106a9dc80d");
    }

    #[test]
    fn cli_bounds_callback_schedules() {
        let parse = |frames: &str, jitter: &str| {
            Cli::try_parse_from([
                "nemo-replay",
                "replay",
                "--capture-frames",
                frames,
                "--callback-jitter-ms",
                jitter,
                "clip.wav",
            ])
        };
        assert!(parse("480", "0").is_ok());
        assert!(parse("512", "4").is_ok());
        assert!(parse("511", "2").is_err());
        assert!(parse("512", "5").is_err());
    }
}
