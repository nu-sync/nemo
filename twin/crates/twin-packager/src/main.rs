use anyhow::{Context, Result};
use clap::Parser;
use std::path::PathBuf;
use twin_packager::{BundleMode, PackageOptions, build_bundle};

#[derive(Parser, Debug)]
#[command(
    name = "nemo-twin-packager",
    about = "Build a self-contained signed macOS .app bundle for Nemo Twin or Official Nemo"
)]
struct Cli {
    /// Bundle mode: `twin` (NemoTwin.app) or `official` (Nemo.app).
    #[arg(long, value_enum, default_value_t = BundleMode::Twin)]
    mode: BundleMode,

    /// Path to the compiled daemon binary to place under Contents/MacOS/.
    #[arg(long)]
    binary: PathBuf,

    /// Output `.app` bundle path (defaults to `<twin-root>/target/package/<bundle>`).
    #[arg(long)]
    output: Option<PathBuf>,

    /// Repository root containing LICENSE, assets/, models/, and scripts/entitlements.plist.
    #[arg(long)]
    repo_root: Option<PathBuf>,

    /// Twin root containing engine/ and local-only.sb (defaults to `<repo-root>/twin`).
    #[arg(long)]
    twin_root: Option<PathBuf>,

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
    let twin_root = cli.twin_root.unwrap_or_else(|| repo_root.join("twin"));
    let output = cli.output.unwrap_or_else(|| {
        twin_root
            .join("target/package")
            .join(cli.mode.bundle_name())
    });

    let packaged = build_bundle(&PackageOptions {
        repo_root,
        twin_root,
        binary: cli.binary,
        output,
        version: cli.version,
        mode: cli.mode,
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
            "nemo-twin-packager",
            "--mode",
            "official",
            "--binary",
            "/tmp/nemo",
            "--output",
            "/tmp/Nemo.app",
            "--repo-root",
            "/tmp/repo",
            "--twin-root",
            "/tmp/repo/twin",
            "--version",
            "1.2.3",
            "--sign-identity",
            "-",
        ])
        .unwrap();

        assert_eq!(cli.mode, BundleMode::Official);
        assert_eq!(cli.binary, PathBuf::from("/tmp/nemo"));
        assert_eq!(cli.output, Some(PathBuf::from("/tmp/Nemo.app")));
        assert_eq!(cli.repo_root, Some(PathBuf::from("/tmp/repo")));
        assert_eq!(cli.twin_root, Some(PathBuf::from("/tmp/repo/twin")));
        assert_eq!(cli.version, "1.2.3");
        assert_eq!(cli.sign_identity.as_deref(), Some("-"));
    }

    #[test]
    fn cli_defaults_mode_to_twin() {
        let cli = Cli::try_parse_from(["nemo-twin-packager", "--binary", "/tmp/bin"]).unwrap();
        assert_eq!(cli.mode, BundleMode::Twin);
        assert_eq!(cli.version, env!("CARGO_PKG_VERSION"));
        assert!(cli.sign_identity.is_none());
    }
}
