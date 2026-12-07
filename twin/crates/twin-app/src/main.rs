mod engine;
mod format;
mod replay;
mod sandbox;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use engine::{Engine, EngineConfig, check_model_dir};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const DEFAULT_MODEL_REV: &str = "cf036bb858c3cfd47a2b82a5bf2ca760cfef6824";

#[derive(Parser)]
#[command(name = "nemo-twin", about = "Clean-room Nemo Digital Twin (v2) CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print executable identity JSON (parity with Nemo v1).
    Identity,
    /// Transcribe WAV files using the UDS binary twin-engine (paced replay or whole-file).
    Transcribe {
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
        /// Path to prepared model directory (defaults to shared Nemo cf036bb store, read-only).
        #[arg(long)]
        model_dir: Option<PathBuf>,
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
    },
}

fn default_model_dir() -> Result<PathBuf> {
    if let Ok(explicit) = env::var("NEMO_TWIN_MODEL_DIR") {
        return Ok(PathBuf::from(explicit));
    }
    let home = env::var("HOME").context("HOME is not set")?;
    let base = PathBuf::from(home).join("Library/Application Support/Nemo/models");
    let rev = base.join(DEFAULT_MODEL_REV);
    if rev.is_dir() {
        return Ok(rev);
    }
    anyhow::bail!(
        "PR #65 4-bit model not found at {} (pass --model-dir)",
        rev.display()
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
        Commands::Transcribe {
            json,
            replay_recording,
            keep_period,
            drafts,
            model_dir,
            engine_cmd,
            no_sandbox,
            no_fusions,
            mtp_k,
            files,
        } => {
            let model_dir = match model_dir {
                Some(p) => p,
                None => default_model_dir()?,
            };
            check_model_dir(&model_dir)?;
            let engine_cmd = match engine_cmd {
                Some(p) => p,
                None => default_engine_cmd()?,
            };

            if !no_sandbox {
                sandbox::confine_local_only()?;
            }

            let mut extra_env = Vec::new();
            if no_fusions {
                extra_env.push(("NEMO_TWIN_FUSIONS".into(), "0".into()));
            }
            if let Some(k) = mtp_k {
                extra_env.push(("NEMO_TWIN_MTP_K".into(), k.to_string()));
            }

            let cfg = EngineConfig {
                engine_cmd,
                model_dir,
                sandbox: !no_sandbox,
                extra_env,
            };
            let mut engine = Engine::spawn(&cfg)?;
            eprintln!(
                "{}",
                serde_json::json!({
                    "event": "twin_ready",
                    "load_ms": engine.load_ms,
                    "socket": engine.socket_path().display().to_string(),
                    "sandbox": !no_sandbox,
                })
            );

            let remove_period = !keep_period;
            for file in &files {
                let report = if replay_recording {
                    replay::transcribe_replay(file, &mut engine, remove_period, drafts)?
                } else {
                    replay::transcribe_whole_file(file, &mut engine, remove_period)?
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
                if json {
                    println!("{}", serde_json::to_string(&report)?);
                } else {
                    println!("{}", report.formatted);
                }
            }
            engine.shutdown();
            Ok(())
        }
    }
}
