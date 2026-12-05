use anyhow::{Context, Result, ensure};
use plist::{Dictionary, Value};
use std::{
    collections::HashSet,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

const MLX_SHADER_ASSETS: &str = "scripts/rust-continuation/mamba-dt";
const MLX_SHADER_NOTICES: &[&str] = &[
    "README.md",
    "LICENSE",
    "LICENSE-APACHE",
    "LICENSE-EXPM1F",
    "LICENSE-PYTORCH-METAL",
    "LICENSE-PYTORCH-FLOAT8",
    "LICENSE-FUNCTIONAL-ALGORITHMS",
];

pub struct Options {
    pub root: PathBuf,
    pub binary: PathBuf,
    pub native_dir: PathBuf,
    pub output: PathBuf,
    pub version: String,
    pub sign_identity: Option<String>,
}

fn available_identities() -> Result<String> {
    crate::run(Command::new("/usr/bin/security").args(["find-identity", "-v", "-p", "codesigning"]))
}

fn identities(list: &str) -> impl Iterator<Item = (&str, &str)> {
    list.lines().filter_map(|line| {
        let hash = line.split_whitespace().nth(1)?;
        let (_, name) = line.split_once('"')?;
        let (name, _) = name.rsplit_once('"')?;
        (hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((hash, name))
    })
}

fn first_install_identity(list: &str) -> Result<Option<String>> {
    let mut candidates =
        identities(list).filter(|(_, name)| name.starts_with("Apple Development:"));
    let Some((hash, name)) = candidates.next() else {
        eprintln!(
            "Using ad hoc signing. Changed builds may need new microphone and Accessibility grants."
        );
        return Ok(None);
    };
    ensure!(
        candidates.next().is_none(),
        "Multiple Apple Development identities. Choose one with NEMO_SIGN_IDENTITY or select ad hoc signing with NEMO_SIGN_IDENTITY=-."
    );
    eprintln!("Signing Nemo with {name}");
    Ok(Some(hash.to_owned()))
}

pub fn signing_identity(existing: &Path) -> Result<Option<String>> {
    if !existing.try_exists()? {
        return first_install_identity(&available_identities()?);
    }
    let details = Command::new("/usr/bin/codesign")
        .args(["-dv", "--verbose=4"])
        .arg(existing)
        .output()?;
    ensure!(
        details.status.success(),
        "Cannot inspect installed signing identity"
    );
    let details = String::from_utf8_lossy(&details.stderr);
    let Some(authority) = details
        .lines()
        .find_map(|line| line.strip_prefix("Authority="))
    else {
        eprintln!(
            "Installed Nemo uses ad hoc signing. Changed builds may need permission approval again. To migrate, set NEMO_SIGN_IDENTITY to an approved Apple certificate fingerprint and allow the identity change once."
        );
        return Ok(None);
    };
    for (hash, name) in identities(&available_identities()?) {
        // Renewed certificates can share a display name. Reuse the actual leaf.
        if name == authority && signer_matches(existing, hash)? {
            return Ok(Some(hash.to_owned()));
        }
    }
    anyhow::bail!(
        "The installed app's signing certificate is unavailable. Set NEMO_SIGN_IDENTITY to a usable identity"
    )
}

fn dependencies(source: &Path, native: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut result = Vec::new();
    let dependencies = crate::run(Command::new("/usr/bin/otool").arg("-L").arg(source))?;
    for line in dependencies.lines().skip(1) {
        let dependency = line.trim().split(" (").next().unwrap_or_default();
        if dependency.starts_with("/System/") || dependency.starts_with("/usr/lib/") {
            continue;
        }
        let dependency_name = Path::new(dependency)
            .file_name()
            .context("Runtime dependency has no filename")?;
        if Some(dependency_name) == source.file_name() {
            continue;
        }
        let candidates = [
            PathBuf::from(dependency),
            source.parent().unwrap().join(dependency_name),
            native.join(dependency_name),
            Path::new("/opt/homebrew/lib").join(dependency_name),
        ];
        let resolved = candidates
            .into_iter()
            .find(|path| path.is_file())
            .with_context(|| format!("Cannot resolve {dependency} used by {}", source.display()))?;
        result.push((dependency.to_owned(), resolved));
    }
    Ok(result)
}

// Cover every source copied into the bundle outside the binary and the helper receipt.
pub fn bundle_inputs(root: &Path, native: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut files = std::collections::BTreeMap::new();
    for name in [
        "LICENSE",
        "assets/sounds/Handy-MIT.txt",
        "models/manifest.json",
        "scripts/entitlements.plist",
        "vendor/NeMo-Speech.cpp/LICENSE",
        "vendor/NeMo-Speech.cpp/NOTICE",
        "vendor/NeMo-Speech.cpp/THIRD_PARTY_NOTICES.md",
    ] {
        files.insert(name.to_owned(), root.join(name));
    }
    let capture_source = format!("scripts/{}", crate::CAPTURE_FIR_SOURCE);
    files.insert(capture_source.clone(), root.join(capture_source));
    for name in MLX_SHADER_NOTICES {
        let path = format!("{MLX_SHADER_ASSETS}/{name}");
        files.insert(path.clone(), root.join(path));
    }
    if root.join("models/LICENSE").is_file() {
        files.insert("models/LICENSE".into(), root.join("models/LICENSE"));
    }
    let mut pending = vec![native.join("nemo-speech")];
    while let Some(path) = pending.pop() {
        let name = format!(
            "runtime/{}",
            path.file_name()
                .context("Missing runtime filename")?
                .to_string_lossy()
        );
        if files.contains_key(&name) {
            continue;
        }
        pending.extend(
            dependencies(&path, native)?
                .into_iter()
                .map(|(_, path)| path),
        );
        files.insert(name, path);
    }
    let mut digest = Sha256::new();
    for (name, path) in files {
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update(crate::sha256(&path)?);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub fn signer_matches(app: &Path, requested: &str) -> Result<bool> {
    if requested == "-" {
        let result = Command::new("/usr/bin/codesign")
            .args(["-dv", "--verbose=4"])
            .arg(app)
            .output()?;
        return Ok(result.status.success()
            && String::from_utf8_lossy(&result.stderr)
                .lines()
                .any(|line| line == "Signature=adhoc"));
    }
    // Test the installed leaf certificate, including when two keys have the same display name.
    let list;
    let hash = if requested.len() == 40 && requested.bytes().all(|b| b.is_ascii_hexdigit()) {
        requested
    } else {
        list = available_identities()?;
        let mut matches = identities(&list).filter(|(_, name)| name.contains(requested));
        let Some((hash, _)) = matches.next() else {
            return Ok(false);
        };
        ensure!(
            matches.next().is_none(),
            "Ambiguous signing identity. Set NEMO_SIGN_IDENTITY to the certificate fingerprint."
        );
        hash
    };
    Ok(Command::new("/usr/bin/codesign")
        .args([
            "--verify",
            "-R",
            &format!("=certificate leaf = H\"{hash}\""),
        ])
        .arg(app)
        .output()?
        .status
        .success())
}

pub fn build(options: &Options) -> Result<PathBuf> {
    let output = std::path::absolute(&options.output)?;
    ensure!(
        output
            .extension()
            .is_some_and(|extension| extension == "app"),
        "Output must end in .app"
    );
    ensure!(!output.is_symlink(), "Package output cannot be a symlink");
    if let Some(home) = std::env::var_os("HOME") {
        let installed = PathBuf::from(home).join("Applications/Nemo.app");
        ensure!(
            output != installed
                && (!output.exists()
                    || output.canonicalize()? != installed.canonicalize().unwrap_or(installed)),
            "Packaging cannot overwrite the installed app. Use the installer"
        );
    }
    let parent = output.parent().context("Output has no parent")?;
    fs::create_dir_all(parent)?;
    let workspace = tempfile::Builder::new()
        .prefix(".nemo-package-")
        .tempdir_in(parent)?;
    let app = workspace.path().join("Nemo.app");
    let contents = app.join("Contents");
    let runtime = contents.join("Resources/runtime");
    fs::create_dir_all(&runtime)?;
    for &name in crate::RUNTIME_FILES {
        let source = options.root.join("scripts").join(name);
        let destination = runtime.join(name);
        fs::create_dir_all(destination.parent().expect("runtime directory"))?;
        fs::copy(&source, &destination)
            .with_context(|| format!("Cannot bundle {}", source.display()))?;
        let mode = fs::metadata(&destination)?.permissions().mode();
        let mode = if name.ends_with(".sh") {
            mode | 0o111
        } else {
            mode
        };
        fs::set_permissions(&destination, fs::Permissions::from_mode(mode))?;
    }
    #[cfg(target_arch = "aarch64")]
    crate::run(
        Command::new("/usr/bin/xcrun")
            .args([
                "clang",
                "-arch",
                "arm64",
                "-mmacosx-version-min=26.0",
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-dynamiclib",
                "-install_name",
                "@rpath/libnemo-capture-fir.dylib",
            ])
            .arg(options.root.join("scripts").join(crate::CAPTURE_FIR_SOURCE))
            .arg("-o")
            .arg(runtime.join("libnemo-capture-fir.dylib")),
    )?;
    fs::create_dir_all(contents.join("MacOS"))?;
    let binary = contents.join("MacOS/nemo");
    fs::copy(&options.binary, &binary)?;
    let source_sha256 = crate::sha256(&binary)?;
    let runtime_sha256 = crate::runtime_sha256(&options.root)?;
    let identity = options
        .sign_identity
        .clone()
        .or_else(|| std::env::var("NEMO_SIGN_IDENTITY").ok())
        .unwrap_or_else(|| "-".into());
    let native = std::path::absolute(&options.native_dir)?;
    let mut queue = vec![native.join("nemo-speech")];
    let mut copied = HashSet::new();
    while let Some(source) = queue.pop() {
        let name = source
            .file_name()
            .context("Runtime dependency has no filename")?
            .to_owned();
        if !copied.insert(name.clone()) {
            continue;
        }
        let destination = runtime.join(&name);
        fs::create_dir_all(destination.parent().expect("runtime directory"))?;
        fs::copy(&source, &destination)
            .with_context(|| format!("Cannot copy {}", source.display()))?;
        let mode = fs::metadata(&destination)?.permissions().mode();
        fs::set_permissions(&destination, fs::Permissions::from_mode(mode | 0o200))?;
        let mut changes = Command::new("/usr/bin/install_name_tool");
        let mut changed = false;
        for (dependency, resolved) in dependencies(&source, &native)? {
            let dependency_name = resolved
                .file_name()
                .context("Dependency has no name")?
                .to_owned();
            queue.push(resolved);
            changes.arg("-change").arg(dependency).arg(format!(
                "@loader_path/{}",
                dependency_name.to_string_lossy()
            ));
            changed = true;
        }
        if source
            .extension()
            .is_some_and(|extension| extension == "dylib")
        {
            changes
                .arg("-id")
                .arg(format!("@rpath/{}", name.to_string_lossy()));
            changed = true;
        }
        if changed {
            crate::run(changes.arg(&destination))?;
        }
    }
    for entry in fs::read_dir(&runtime)? {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "dylib")
        {
            sign(&path, &identity, None)?;
        }
    }
    sign(&runtime.join("nemo-speech"), &identity, None)?;
    let mut info = Dictionary::new();
    for (key, value) in [
        ("CFBundleExecutable", "nemo"),
        ("CFBundleIdentifier", "computer.nemo.dictate"),
        ("CFBundleName", "Nemo"),
        ("CFBundleDisplayName", "Nemo"),
        ("CFBundlePackageType", "APPL"),
        ("CFBundleShortVersionString", &options.version),
        ("CFBundleVersion", &options.version),
        ("LSMinimumSystemVersion", "26.0"),
        (
            "NSMicrophoneUsageDescription",
            "Nemo records your voice when you toggle dictation. Audio stays on this Mac.",
        ),
    ] {
        info.insert(key.into(), Value::String(value.into()));
    }
    info.insert("LSUIElement".into(), Value::Boolean(true));
    info.insert("NSHighResolutionCapable".into(), Value::Boolean(true));
    Value::Dictionary(info).to_file_xml(contents.join("Info.plist"))?;
    let licenses = contents.join("Resources/licenses");
    fs::create_dir_all(&licenses)?;
    for (source, destination) in [
        ("LICENSE", "Nemo-MIT.txt"),
        ("assets/sounds/Handy-MIT.txt", "Handy-MIT.txt"),
    ] {
        fs::copy(options.root.join(source), licenses.join(destination))?;
    }
    if options.root.join("models/LICENSE").is_file() {
        fs::copy(
            options.root.join("models/LICENSE"),
            licenses.join("Model-OpenMDW-1.1.txt"),
        )?;
    }
    for name in ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"] {
        fs::copy(
            options.root.join("vendor/NeMo-Speech.cpp").join(name),
            licenses.join(format!("NeMo-Speech-{name}")),
        )?;
    }
    let mlx_notices = licenses.join("MLX-shaders");
    fs::create_dir(&mlx_notices)?;
    for name in MLX_SHADER_NOTICES {
        fs::copy(
            options.root.join(MLX_SHADER_ASSETS).join(name),
            mlx_notices.join(name),
        )?;
    }
    fs::copy(
        options.root.join("models/manifest.json"),
        contents.join("Resources/model-manifest.json"),
    )?;
    fs::write(
        contents.join("Resources/install-receipt.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"source_sha256":source_sha256,"runtime_sha256":runtime_sha256,"bundle_inputs":bundle_inputs(&options.root,&native)?,"version":options.version}),
        )?,
    )?;
    sign(
        &app,
        &identity,
        Some(&options.root.join("scripts/entitlements.plist")),
    )?;
    crate::install::verify(&app)?;
    let previous = workspace.path().join("previous.app");
    if output.exists() {
        fs::rename(&output, &previous)?;
    }
    if let Err(error) = fs::rename(&app, &output) {
        if previous.exists() {
            fs::rename(&previous, &output)
                .context("Cannot restore previous package after packaging failure")?;
        }
        return Err(error.into());
    }
    Ok(output)
}

fn sign(path: &Path, identity: &str, entitlements: Option<&Path>) -> Result<()> {
    let mut command = Command::new("/usr/bin/codesign");
    command.args(["--force", "--sign", identity]);
    if identity != "-" {
        command.args(["--timestamp", "--options", "runtime"]);
    }
    if let Some(entitlements) = entitlements {
        command.arg("--entitlements").arg(entitlements);
    }
    crate::run(command.arg(path))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_preserves_original_payload_receipt_and_rejects_tampering() {
        let root = tempfile::tempdir().unwrap();
        for (path, bytes) in [
            ("LICENSE", &b"MIT"[..]), ("assets/sounds/Handy-MIT.txt", b"Handy MIT"),
            ("models/manifest.json", b"{}"), ("vendor/NeMo-Speech.cpp/LICENSE", b"Apache"),
            ("vendor/NeMo-Speech.cpp/NOTICE", b"notice"), ("vendor/NeMo-Speech.cpp/THIRD_PARTY_NOTICES.md", b"third party"),
            ("scripts/entitlements.plist", b"<?xml version=\"1.0\"?><!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\"><plist version=\"1.0\"><dict/></plist>"),
            ("scripts/mlx-serve.py", b"print('helper')"),
            ("scripts/mlx-serve.py.lock", b"lock"),
            ("scripts/nemo_mtp.py", b"pass"),
            ("scripts/nemo_mlx_audio.py", b"# Acoustic bindings"),
            ("scripts/nemo_registers.py", b"pass"),
            ("scripts/nemo_native_verifier.py", b"pass"),
            ("scripts/nemo_verifier_capture.py", b"pass"),
            ("scripts/nemo_prefix.py", b"pass"),
            ("scripts/nemo_prefix_storage.py", b"pass"),
            ("scripts/nemo_prepare_prompt_banks.py", b"pass"),
            ("scripts/mlx-runner.sh", b"#!/bin/sh\nexec python3\n"),
        ] {
            let path = root.path().join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        for name in crate::RUNTIME_FILES
            .iter()
            .filter(|n| n.starts_with("nemo-fast") || n.starts_with("nemo_fast/"))
        {
            let path = root.path().join("scripts").join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"# Fast helper fixture").unwrap();
        }
        let shader_notices = root.path().join(MLX_SHADER_ASSETS);
        fs::create_dir_all(&shader_notices).unwrap();
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let capture_source = root.path().join("scripts").join(crate::CAPTURE_FIR_SOURCE);
        fs::copy(
            repo.join("scripts").join(crate::CAPTURE_FIR_SOURCE),
            &capture_source,
        )
        .unwrap();
        for name in MLX_SHADER_NOTICES {
            fs::copy(
                repo.join(MLX_SHADER_ASSETS).join(name),
                shader_notices.join(name),
            )
            .unwrap();
        }
        let binary = root.path().join("binary");
        let native = root.path().join("native");
        fs::create_dir(&native).unwrap();
        fs::copy("/usr/bin/true", &binary).unwrap();
        fs::copy("/usr/bin/true", native.join("nemo-speech")).unwrap();
        let expected = crate::sha256(&binary).unwrap();
        let output = build(&Options {
            root: root.path().to_owned(),
            binary,
            native_dir: native.clone(),
            output: root.path().join("Nemo.app"),
            version: "9.8.7".into(),
            sign_identity: Some("-".into()),
        })
        .unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(
            &fs::read(output.join("Contents/Resources/install-receipt.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["source_sha256"], expected);
        assert_eq!(
            receipt["runtime_sha256"],
            crate::runtime_sha256(root.path()).unwrap()
        );
        assert_eq!(
            receipt["bundle_inputs"],
            bundle_inputs(root.path(), &native).unwrap()
        );
        for name in MLX_SHADER_NOTICES {
            assert_eq!(
                fs::read(
                    output
                        .join("Contents/Resources/licenses/MLX-shaders")
                        .join(name)
                )
                .unwrap(),
                fs::read(shader_notices.join(name)).unwrap()
            );
        }
        let capture_bytes = fs::read(&capture_source).unwrap();
        let mut changed_capture = capture_bytes.clone();
        changed_capture.extend_from_slice(b"\n/* package test edit */");
        fs::write(&capture_source, changed_capture).unwrap();
        assert_ne!(
            receipt["runtime_sha256"],
            crate::runtime_sha256(root.path()).unwrap()
        );
        assert_ne!(
            receipt["bundle_inputs"],
            bundle_inputs(root.path(), &native).unwrap()
        );
        fs::write(&capture_source, capture_bytes).unwrap();
        let notice = shader_notices.join("LICENSE-PYTORCH-METAL");
        let original_notice = fs::read(&notice).unwrap();
        fs::write(&notice, b"changed notice").unwrap();
        assert_ne!(
            receipt["bundle_inputs"],
            bundle_inputs(root.path(), &native).unwrap()
        );
        fs::write(notice, original_notice).unwrap();
        fs::write(root.path().join("models/manifest.json"), b"changed").unwrap();
        assert_ne!(
            receipt["bundle_inputs"],
            bundle_inputs(root.path(), &native).unwrap()
        );
        assert!(signer_matches(&output, "-").unwrap());
        assert_eq!(receipt["version"], "9.8.7");
        crate::install::verify(&output).unwrap();
        let runtime = output.join("Contents/Resources/runtime");
        #[cfg(target_arch = "aarch64")]
        {
            let library = runtime.join("libnemo-capture-fir.dylib");
            assert!(signer_matches(&library, "-").unwrap());
            let exports =
                crate::run(Command::new("/usr/bin/nm").args(["-gU"]).arg(library)).unwrap();
            assert!(exports.lines().any(|line| line.ends_with(" _nemo_fir_v1")));
        }
        assert!(!runtime.join(crate::CAPTURE_FIR_SOURCE).exists());
        assert_eq!(
            fs::read(runtime.join("nemo_mlx_audio.py")).unwrap(),
            b"# Acoustic bindings".as_slice()
        );
        fs::write(root.path().join("scripts/nemo_mlx_audio.py"), b"# Changed").unwrap();
        assert_ne!(
            receipt["runtime_sha256"],
            crate::runtime_sha256(root.path()).unwrap()
        );
        for &name in crate::RUNTIME_FILES {
            assert!(runtime.join(name).is_file(), "missing bundled {name}");
        }
        assert_ne!(
            fs::metadata(runtime.join("mlx-runner.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        fs::write(
            output.join("Contents/Resources/model-manifest.json"),
            b"tampered",
        )
        .unwrap();
        assert!(crate::install::verify(&output).is_err());
    }
}

#[cfg(test)]
mod signing_tests {
    use super::*;
    #[test]
    fn first_install_selects_only_an_unambiguous_development_identity() {
        let hash = "1".repeat(40);
        let dev = format!("1) {hash} \"Apple Development: Local\"");
        let distribution = format!("2) {hash} \"Developer ID Application: Local\"");
        assert!(first_install_identity("").unwrap().is_none());
        assert!(first_install_identity(&distribution).unwrap().is_none());
        assert_eq!(
            first_install_identity(&format!("{dev}\n{distribution}")).unwrap(),
            Some(hash)
        );
        assert!(first_install_identity(&format!("{dev}\n{dev}")).is_err());
    }
}
