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

const DEFAULT_PROFILE: &str = "nemo-fast";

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
#[command(name = "nemo-twin", about = "Clean-room Nemo Digital Twin (v2) CLI")]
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
    /// Preserve trailing period instead of Nemo's default removal.
    #[arg(long)]
    keep_period: bool,
    /// Request push drafts during streaming replay.
    #[arg(long)]
    drafts: bool,
    /// Request Clean Mode (`FLAG_CLEAN_MODE`) to remove fillers and repetitions on Cohere Transcribe 2.
    #[arg(long)]
    clean: bool,
    /// Path to prepared model directory (overrides --model-profile and default store).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Named manifest model profile (`nemo-fast` or `cohere-transcribe-2`).
    #[arg(long, alias = "profile")]
    model_profile: Option<String>,
    /// Path to twin-engine launcher script or binary.
    #[arg(long)]
    engine_cmd: Option<PathBuf>,
    /// Disable Seatbelt sandbox (for debugging only).
    #[arg(long)]
    no_sandbox: bool,
    /// Disable custom Metal kernel fusions (ablation toggle).
    #[arg(long)]
    no_fusions: bool,
    /// Override MTP decode speculation depth at Stop (1, 2, or 3).
    #[arg(long)]
    mtp_k: Option<u8>,
    /// Input mono PCM16 WAV files.
    #[arg(required = true)]
    files: Vec<PathBuf>,
}

#[derive(Subcommand)]
enum Commands {
    /// Print executable identity JSON (parity with Nemo v1).
    Identity,
    /// Transcribe WAV files using the UDS binary twin-engine (paced replay or whole-file).
    Transcribe(TranscribeArgs),
    /// Replay WAV files at real-time speaking pace and measure Stop-to-text latency.
    Replay(TranscribeArgs),
}

fn normalize_profile_name(raw: &str) -> Result<&'static str> {
    match raw.trim() {
        "nemo-fast" | "nemo_fast" => Ok("nemo-fast"),
        "cohere-transcribe-2" | "cohere_transcribe_2" => Ok("cohere-transcribe-2"),
        other => {
            bail!("unknown model profile '{other}' (expected 'nemo-fast' or 'cohere-transcribe-2')")
        }
    }
}

fn embedded_profile(profile: &str) -> Result<ManifestProfile> {
    let root: RootManifest = serde_json::from_str(include_str!("../../../../models/manifest.json"))
        .context("parse embedded models/manifest.json")?;
    root.profiles
        .into_iter()
        .find(|(k, _)| k == profile)
        .map(|(_, v)| v)
        .with_context(|| format!("profile '{profile}' not found in embedded models/manifest.json"))
}

fn resolve_model_dir(
    explicit_dir: Option<PathBuf>,
    explicit_profile: Option<&str>,
) -> Result<PathBuf> {
    if let Some(path) = explicit_dir {
        return Ok(path);
    }
    if explicit_profile.is_none()
        && let Ok(explicit) = env::var("NEMO_TWIN_MODEL_DIR")
        && !explicit.trim().is_empty()
    {
        return Ok(PathBuf::from(explicit));
    }
    let profile_name = match explicit_profile {
        Some(raw) => normalize_profile_name(raw)?,
        None => DEFAULT_PROFILE,
    };
    let profile = embedded_profile(profile_name)?;
    let home = PathBuf::from(env::var("HOME").context("HOME is not set")?);
    let mut candidates = vec![
        home.join("Library/Application Support/Nemo/models")
            .join(&profile.revision),
        home.join("Library/Application Support/NemoTwin/models")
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
        "model profile '{profile_name}' (rev {}) not found in [{searched}] (pass --model-dir)",
        profile.revision
    )
}

fn default_engine_cmd() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_ENGINE") {
        return Ok(PathBuf::from(explicit));
    }
    // Resolve sibling `twin/engine/run-engine.sh` relative to manifest/repo or cwd.
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/run-engine.sh"),
        PathBuf::from("twin/engine/run-engine.sh"),
        PathBuf::from("engine/run-engine.sh"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c.canonicalize()?);
        }
    }
    anyhow::bail!("could not locate twin/engine/run-engine.sh (pass --engine-cmd)")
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
                    "sha256": digest,
                    "twin": true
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
    let model_dir = resolve_model_dir(args.model_dir, args.model_profile.as_deref())?;
    check_model_dir(&model_dir)?;
    let engine_cmd = match args.engine_cmd {
        Some(p) => p,
        None => default_engine_cmd()?,
    };

    if !args.no_sandbox {
        sandbox::confine_local_only()?;
    }

    let mut extra_env = Vec::new();
    if args.no_fusions {
        extra_env.push(("NEMO_TWIN_FUSIONS".into(), "0".into()));
    }
    if let Some(k) = args.mtp_k {
        extra_env.push(("NEMO_TWIN_MTP_K".into(), k.to_string()));
    }

    let cfg = EngineConfig {
        engine_cmd,
        model_dir,
        sandbox: !args.no_sandbox,
        extra_env,
    };
    let mut engine = Engine::spawn(&cfg)?;
    eprintln!(
        "{}",
        serde_json::json!({
            "event": "twin_ready",
            "load_ms": engine.load_ms,
            "socket": engine.socket_path().display().to_string(),
            "sandbox": !args.no_sandbox,
            "clean_mode": args.clean,
        })
    );

    let remove_period = !args.keep_period;
    for file in &args.files {
        let report = if replay_recording {
            replay::transcribe_replay(file, &mut engine, remove_period, args.drafts, args.clean)?
        } else {
            replay::transcribe_whole_file(file, &mut engine, remove_period, args.clean)?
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
    fn cli_parses_transcribe_and_replay_with_profile_and_clean_flags() {
        let cli = Cli::try_parse_from([
            "nemo-twin",
            "transcribe",
            "--profile",
            "cohere-transcribe-2",
            "--clean",
            "--json",
            "clip.wav",
        ])
        .unwrap();
        match cli.command {
            Commands::Transcribe(args) => {
                assert_eq!(args.model_profile.as_deref(), Some("cohere-transcribe-2"));
                assert!(args.clean);
                assert!(args.json);
                assert!(!args.replay_recording);
            }
            _ => panic!("expected Transcribe"),
        }

        let cli = Cli::try_parse_from([
            "nemo-twin",
            "replay",
            "--model-profile",
            "nemo-fast",
            "--clean",
            "--drafts",
            "clip.wav",
        ])
        .unwrap();
        match cli.command {
            Commands::Replay(args) => {
                assert_eq!(args.model_profile.as_deref(), Some("nemo-fast"));
                assert!(args.clean);
                assert!(args.drafts);
            }
            _ => panic!("expected Replay"),
        }
    }

    #[test]
    fn embedded_manifest_resolves_both_nemo_fast_and_cohere_profiles() {
        let nemo = embedded_profile("nemo-fast").unwrap();
        assert_eq!(nemo.revision, "cf036bb858c3cfd47a2b82a5bf2ca760cfef6824");
        let cohere = embedded_profile("cohere-transcribe-2").unwrap();
        assert_eq!(cohere.repository, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(cohere.revision, "48365bd792a8542f8a833ee468c261106a9dc80d");
        assert_eq!(
            normalize_profile_name("cohere_transcribe_2").unwrap(),
            "cohere-transcribe-2"
        );
        assert!(normalize_profile_name("bogus").is_err());
    }
}
