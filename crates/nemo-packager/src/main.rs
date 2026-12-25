use anyhow::{Context, Result};
use clap::Parser;
use nemo_packager::{BUNDLE_NAME, PackageOptions, build_bundle};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "nemo-packager",
    about = "Build a self-contained signed macOS Nemo.app bundle"
)]
struct Cli {
    /// Path to the compiled daemon binary to place under Contents/MacOS/nemo.
    #[arg(long)]
    binary: PathBuf,

    /// Optional path to the compiled native Metal engine binary (Contents/MacOS/nemo-metal-engine).
    #[arg(long)]
    metal_engine: Option<PathBuf>,

    /// Output `.app` bundle path (defaults to `<repo-root>/dist/Nemo.app`).
    #[arg(long)]
    output: Option<PathBuf>,

    /// Repository root containing engine/, sandbox/, LICENSE, assets/, models/, and scripts/entitlements.plist.
    #[arg(long)]
    repo_root: Option<PathBuf>,

    /// Bundle version string written to Info.plist and install-receipt.json.
    #[arg(long, default_value = env!("CARGO_PKG_VERSION"))]
    version: String,

    /// Code signing identity (`-` for ad-hoc, SHA-1 fingerprint, or certificate name).
    #[arg(long)]
    sign_identity: Option<String>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let repo_root = match cli.repo_root {
        Some(path) => path,
        None => std::env::current_dir().context("Cannot determine current directory")?,
    };
    let output = cli
        .output
        .unwrap_or_else(|| repo_root.join("dist").join(BUNDLE_NAME));

    let packaged = build_bundle(&PackageOptions {
        repo_root,
        binary: cli.binary,
        metal_engine: cli.metal_engine,
        output,
        version: cli.version,
        sign_identity: cli.sign_identity,
    })?;

    println!("{}", packaged.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_all_packager_flags() {
        let cli = Cli::try_parse_from([
            "nemo-packager",
            "--binary",
            "/tmp/nemo",
            "--output",
            "/tmp/Nemo.app",
            "--repo-root",
            "/tmp/repo",
            "--version",
            "1.2.3",
            "--sign-identity",
            "-",
        ])
        .unwrap();

        assert_eq!(cli.binary, PathBuf::from("/tmp/nemo"));
        assert_eq!(cli.output, Some(PathBuf::from("/tmp/Nemo.app")));
        assert_eq!(cli.repo_root, Some(PathBuf::from("/tmp/repo")));
        assert_eq!(cli.version, "1.2.3");
        assert_eq!(cli.sign_identity.as_deref(), Some("-"));
    }

    #[test]
    fn cli_defaults_version_and_sign_identity() {
        let cli = Cli::try_parse_from(["nemo-packager", "--binary", "/tmp/bin"]).unwrap();
        assert_eq!(cli.version, env!("CARGO_PKG_VERSION"));
        assert!(cli.sign_identity.is_none());
        assert!(cli.output.is_none());
    }
}
