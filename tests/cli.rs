use std::{
    fs,
    process::{Command, Output},
};

#[test]
fn download_helper_rejects_urls_and_arbitrary_commands() {
    use std::{io::Write, process::Stdio};
    let root = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_nemo"))
        .args([
            "download-worker",
            "--parent-pid",
            &std::process::id().to_string(),
        ])
        .env_clear()
        .env("NEMO_DATA_DIR", root.path().join("data"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"https://example.com/private-audio\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert_eq!(output.stdout, b"ready\n");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Invalid model download command"));
    assert!(
        !root
            .path()
            .join("data/models")
            .read_dir()
            .unwrap()
            .any(|entry| entry.is_ok())
    );
}

fn cli(root: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nemo"))
        .args(args)
        .env("NEMO_DATA_DIR", root.join("data"))
        .env("HOME", root.join("home"))
        .env_remove("NEMO_APP_PATH")
        .env_remove("NEMO_RUNTIME")
        .current_dir(root)
        .output()
        .unwrap()
}

fn register_rust_metal(
    root: &std::path::Path,
    launcher: &std::path::Path,
    continuation: bool,
) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nemo"));
    command.args(["backend", "register-rust-metal"]);
    if continuation {
        command.arg("--continuation");
    }
    command
        .arg(launcher)
        .env("NEMO_DATA_DIR", root.join("data"))
        .env("NEMO_APP_PATH", root.join("Nemo.app"))
        .env("HOME", root.join("home"))
        .env_remove("NEMO_RUNTIME")
        .current_dir(root)
        .output()
        .unwrap()
}

#[test]
fn registering_a_rust_metal_launcher_preserves_the_selected_engine_and_preferences() {
    use std::os::unix::fs::PermissionsExt;

    for selection in [
        "backend = 'nemo-speech'\n",
        "backend = 'mlx-audio'\nmtp_draft_tokens = 6\nrust_metal = true\nrust_metal_runtime = '/old/launcher.sh'\n",
    ] {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        fs::create_dir(&data).unwrap();
        let config_path = data.join("config.toml");
        fs::write(
            &config_path,
            format!(
                "{selection}hotkey = 'Control+Shift+Space'\nmodel = '/custom/model.gguf'\nruntime = '/custom/runtime'\npaste = false\nremove_trailing_period = true\n"
            ),
        )
        .unwrap();
        let before = cli(root.path(), &["config"]);
        assert!(before.status.success());
        let mut expected: toml::Value = toml::from_slice(&before.stdout).unwrap();
        let launcher = root.path().join("qualified launcher.sh");
        fs::write(&launcher, "#!/bin/sh\ntouch launcher-invoked\n").unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();

        expected.as_table_mut().unwrap().insert(
            "rust_metal_runtime".into(),
            launcher.to_str().unwrap().into(),
        );
        for continuation in [true, false] {
            let output = register_rust_metal(root.path(), &launcher, continuation);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("Rust/Metal (Deprecated)"));
            if continuation {
                expected
                    .as_table_mut()
                    .unwrap()
                    .insert("rust_metal_continuation".into(), true.into());
            } else {
                expected
                    .as_table_mut()
                    .unwrap()
                    .remove("rust_metal_continuation");
            }
            let saved: toml::Value = toml::from_slice(&fs::read(&config_path).unwrap()).unwrap();
            assert_eq!(saved, expected);
        }
        assert!(!root.path().join("launcher-invoked").exists());
        assert!(!root.path().join("Nemo.app").exists());
        assert!(!data.join("models").exists());
        assert!(!data.join("inference.log").exists());
    }
}

#[test]
fn registering_an_invalid_rust_metal_launcher_leaves_configuration_untouched() {
    use std::{os::unix::fs::PermissionsExt, path::Path};

    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    fs::create_dir(&data).unwrap();
    let config_path = data.join("config.toml");
    let before = b"backend = 'mlx-audio'\nrust_metal_runtime = '/previous/launcher.sh'\n";
    fs::write(&config_path, before).unwrap();
    let executable = root.path().join("executable.sh");
    let non_executable = root.path().join("non-executable.sh");
    for (path, mode) in [(&executable, 0o700), (&non_executable, 0o600)] {
        fs::write(path, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    for launcher in [
        Path::new("executable.sh"),
        root.path().join("missing.sh").as_path(),
        root.path(),
        &non_executable,
    ] {
        let output = register_rust_metal(root.path(), launcher, true);
        assert!(!output.status.success(), "Accepted {}", launcher.display());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("absolute path to an executable file")
        );
        assert_eq!(fs::read(&config_path).unwrap(), before);
    }
}

#[test]
fn recording_replay_rejects_unsupported_pcm_before_loading_a_model() {
    let root = tempfile::tempdir().unwrap();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = hound::WavWriter::create(root.path().join("input.wav"), spec).unwrap();
    wav.write_sample(1_i16).unwrap();
    wav.finalize().unwrap();

    let output = cli(
        root.path(),
        &["transcribe", "--replay-recording", "input.wav"],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("48 kHz mono PCM16"));
    assert!(!root.path().join("data/inference.log").exists());
}

#[test]
fn captured_replay_rejects_impossible_samples_and_conflicting_options() {
    let root = tempfile::tempdir().unwrap();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 44_100,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = hound::WavWriter::create(root.path().join("captured.wav"), spec).unwrap();
    wav.write_sample(i16::MIN).unwrap();
    wav.finalize().unwrap();
    let output = cli(
        root.path(),
        &["transcribe", "--replay-captured-wav", "captured.wav"],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot emit"));
    assert!(!root.path().join("data/inference.log").exists());

    for option in ["--replay-recording", "--copy", "--paste"] {
        let output = cli(
            root.path(),
            &[
                "transcribe",
                "--replay-captured-wav",
                option,
                "captured.wav",
            ],
        );
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("cannot be used with"));
    }
}

#[test]
fn fresh_configuration_works_outside_the_checkout() {
    let root = tempfile::tempdir().unwrap();
    let output = cli(root.path(), &["config"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let config: toml::Value = toml::from_str(&String::from_utf8(output.stdout).unwrap()).unwrap();
    assert_eq!(config["backend"].as_str(), Some("mlx-audio"));
    assert_eq!(config["nemo_fast"].as_bool(), Some(true));
    let model = std::path::PathBuf::from(config["model"].as_str().unwrap());
    assert!(model.starts_with(root.path().join("data/models")));
    assert!(!config["runtime"].as_str().unwrap().contains("vendor"));
    assert_eq!(
        config["runtime"].as_str(),
        root.path()
            .join("home/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech")
            .to_str()
    );
    assert!(config.get("remove_trailing_period").is_none());
    let path = cli(root.path(), &["model", "path"]);
    assert_eq!(
        String::from_utf8(path.stdout).unwrap().trim(),
        root.path()
            .join("data/models/40d4c323933d0a324ed9ab3f2112942903c7c1d5")
            .to_str()
            .unwrap()
    );
}

#[test]
fn an_existing_install_without_a_config_keeps_its_previous_engine() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    fs::create_dir(&data).unwrap();
    fs::write(data.join("daemon.log"), "").unwrap();
    let output = cli(root.path(), &["config"]);
    assert!(output.status.success());
    let config: toml::Value = toml::from_slice(&output.stdout).unwrap();
    assert_eq!(config["backend"].as_str(), Some("nemo-speech"));
}

#[test]
fn switching_back_from_legacy_mlx_setup_restores_the_managed_model_path() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    fs::create_dir(&data).unwrap();
    let config_path = data.join("config.toml");
    fs::write(
        &config_path,
        "backend = 'mlx-audio'\nmodel = '/dev/null'\npaste = false\n",
    )
    .unwrap();

    let result = cli(root.path(), &["backend", "use", "nemo-speech"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let saved: toml::Value = toml::from_str(&fs::read_to_string(config_path).unwrap()).unwrap();
    let decoder = std::path::Path::new(saved["model"].as_str().unwrap());
    assert!(decoder.starts_with(data.join("models")));
    assert_eq!(saved["paste"].as_bool(), Some(false));
    assert!(!data.join("models").exists());
}

#[test]
fn updating_a_shortcut_preserves_existing_model_and_preferences() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("data")).unwrap();
    let config_path = root.path().join("data/config.toml");
    fs::write(&config_path, "hotkey = 'Control+Shift+Space'\nmodel = '/custom/model.gguf'\nruntime = '/custom/nemo-speech'\nidle_unload_seconds = 17\nmax_recording_seconds = 42\npaste = false\nremove_trailing_period = true\nsound_pack = 'macos_recording'\n[theme]\npreset = 'quiet'\nfont = 'menlo'\nposition = 'top'\nbar_size = 'large'\nopacity_percent = 65\n").unwrap();
    let output = cli(root.path(), &["config", "--hotkey", "RightOption"]);
    assert!(output.status.success());
    let config: toml::Value = toml::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(config["hotkey"].as_str(), Some("RightOption"));
    assert_eq!(config["model"].as_str(), Some("/custom/model.gguf"));
    assert_eq!(config["idle_unload_seconds"].as_integer(), Some(17));
    assert_eq!(config["paste"].as_bool(), Some(false));
    assert_eq!(config["remove_trailing_period"].as_bool(), Some(true));
    assert_eq!(config["sound_pack"].as_str(), Some("macos_recording"));
    assert_eq!(config["theme"]["preset"].as_str(), Some("quiet"));
    assert_eq!(config["theme"]["font"].as_str(), Some("menlo"));
    assert_eq!(config["theme"]["position"].as_str(), Some("top"));
    assert_eq!(config["theme"]["bar_size"].as_str(), Some("large"));
    assert_eq!(config["theme"]["opacity_percent"].as_integer(), Some(65));
    for optional in [
        "preload_model",
        "model_warmup",
        "inference_threads",
        "encoder_batch_size",
    ] {
        assert!(
            config.get(optional).is_none(),
            "Default-only settings must not make an older app's config unreadable: {optional}"
        );
    }
    let before = fs::read(&config_path).unwrap();
    assert!(
        !cli(root.path(), &["config", "--hotkey", "invalid-key"])
            .status
            .success()
    );
    assert_eq!(fs::read(&config_path).unwrap(), before);
}

#[test]
fn permissions_can_be_inspected_without_a_microphone_stream_or_daemon() {
    let root = tempfile::tempdir().unwrap();
    let output = cli(root.path(), &["permissions"]);
    assert!(output.status.success());
    let permissions: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(permissions["accessibility"].is_boolean());
    assert!(
        ["authorized", "not_determined", "denied", "restricted"]
            .contains(&permissions["microphone"].as_str().unwrap())
    );
    assert!(!root.path().join("data/run/control.sock").exists());
}

fn doctor_with_readiness(color: &str) -> Output {
    with_readiness(
        r#"{"activity":"idle","shortcut":"Right Option","blockers":["accessibility"]}"#,
        &["doctor", "--color", color],
    )
}

fn with_readiness(response: &str, args: &[&str]) -> Output {
    with_control_reply("readiness\n", response, args)
}

fn with_control_reply(expected_command: &'static str, response: &str, args: &[&str]) -> Output {
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::net::UnixListener,
        thread,
    };
    let root = tempfile::tempdir().unwrap();
    let run = root.path().join("data/run");
    fs::create_dir_all(&run).unwrap();
    let listener = UnixListener::bind(run.join("control.sock")).unwrap();
    let response = response.to_owned();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut command = String::new();
        BufReader::new(&stream).read_line(&mut command).unwrap();
        assert_eq!(command, expected_command);
        writeln!(stream, "{response}").unwrap();
    });
    let output = Command::new(env!("CARGO_BIN_EXE_nemo"))
        .args(args)
        .env("NEMO_DATA_DIR", root.path().join("data"))
        .env("HOME", root.path().join("home"))
        .env("NO_COLOR", "1")
        .env_remove("NEMO_RUNTIME")
        .env_remove("NEMO_APP_PATH")
        .output()
        .unwrap();
    server.join().unwrap();
    output
}

#[test]
fn menu_requires_the_running_app_to_accept_the_request() {
    let accepted = with_control_reply("menu\n", "accepted", &["menu"]);
    assert!(accepted.status.success());
    assert_eq!(accepted.stdout, b"accepted\n");

    let older_app = with_control_reply("menu\n", "unknown command", &["menu"]);
    assert!(!older_app.status.success());
    assert!(String::from_utf8_lossy(&older_app.stderr).contains("Start the updated Nemo app"));
}

#[test]
fn doctor_reports_the_apps_accessibility_blocker_and_direct_settings_command() {
    let output = doctor_with_readiness("auto");
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.starts_with("Nemo doctor\n\nATTENTION  Right Option blocked: enable Accessibility\n")
    );
    assert!(text.contains("Source: running Nemo app"));
    assert!(text.contains("Open settings: open 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility'"));
    assert!(text.contains("CLI permissions (this process only):"));
    assert!(!text.contains('\x1b'));
}

#[test]
fn doctor_can_force_color_when_redirected() {
    let output = doctor_with_readiness("always");
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("\x1b[33mATTENTION\x1b[0m  Right Option blocked: enable Accessibility"));
}

#[test]
fn doctor_does_not_warn_about_unused_gguf_weights_when_mlx_is_ready() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    fs::create_dir(&data).unwrap();
    fs::write(data.join("config.toml"), "backend = 'mlx-audio'\n").unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../models/manifest.json")).unwrap();
    let profile = &manifest["profiles"]["mlx-audio"];
    let weights = data
        .join("models")
        .join(profile["revision"].as_str().unwrap());
    for asset in profile["files"].as_array().unwrap() {
        let path = weights.join(asset["name"].as_str().unwrap());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::File::create(path)
            .unwrap()
            .set_len(asset["bytes"].as_u64().unwrap())
            .unwrap();
    }

    let output = cli(root.path(), &["doctor", "--color", "never"]);
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("OK  Model assets [mlx-audio]"));
    assert!(!report.contains("ABSENT  Weights [nemo-speech]"));
    assert!(!report.contains("Weights [nemo-speech]"));
}

#[test]
fn doctor_identifies_the_missing_companion_when_the_gguf_decoder_exists() {
    let root = tempfile::tempdir().unwrap();
    let data = root.path().join("data");
    fs::create_dir(&data).unwrap();
    fs::write(data.join("config.toml"), "backend = 'nemo-speech'\n").unwrap();
    let output = cli(root.path(), &["model", "path"]);
    assert!(output.status.success());
    let decoder = std::path::PathBuf::from(String::from_utf8(output.stdout).unwrap().trim());
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../models/manifest.json")).unwrap();
    let files = manifest["files"].as_array().unwrap();
    fs::create_dir_all(decoder.parent().unwrap()).unwrap();
    fs::File::create(decoder)
        .unwrap()
        .set_len(files[0]["bytes"].as_u64().unwrap())
        .unwrap();

    let output = cli(root.path(), &["doctor", "--color", "never"]);
    assert!(output.status.success());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("CHECK  Model assets [nemo-speech]"));
    assert!(report.contains(files[1]["name"].as_str().unwrap()));
}

#[test]
fn doctor_does_not_claim_readiness_when_the_app_is_stopped() {
    let root = tempfile::tempdir().unwrap();
    let output = cli(root.path(), &["doctor", "--color", "never"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("STOPPED  Cannot inspect the Nemo app:"));
    assert!(text.contains("Open Nemo.app, then run doctor again."));
    assert!(!text.contains("Ready —"));
    assert!(!text.contains('\x1b'));
}

#[test]
fn assist_dry_run_explains_only_the_next_blocker_and_its_settings_destination() {
    let output = with_readiness(
        r#"{"activity":"idle","shortcut":"Right Option","blockers":["accessibility","model_missing"]}"#,
        &["assist", "--dry-run"],
    );
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.starts_with(
            "Right Option blocked: enable Accessibility. Enable Nemo in System Settings"
        )
    );
    assert!(text.contains(
        "Would open: x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
    ));
    assert!(!text.contains("model missing"));
}

#[test]
fn assist_rechecks_readiness_after_a_blocker_has_been_resolved() {
    let blocked = with_readiness(
        r#"{"activity":"idle","shortcut":"Right Option","blockers":["microphone_permission"]}"#,
        &["assist", "--dry-run"],
    );
    assert!(blocked.status.success());
    let text = String::from_utf8(blocked.stdout).unwrap();
    assert!(text.contains("Recording blocked: enable Microphone."));
    assert!(text.contains(
        "Would open: x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
    ));
    let ready = with_readiness(
        r#"{"activity":"idle","shortcut":"Right Option","blockers":[]}"#,
        &["assist", "--dry-run"],
    );
    assert!(ready.status.success());
    assert_eq!(
        String::from_utf8(ready.stdout).unwrap(),
        "Nemo is ready. Tap Right Option to start recording.\n"
    );
}

#[test]
fn assist_can_explain_a_stopped_app_even_with_invalid_local_configuration() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir_all(root.path().join("data")).unwrap();
    fs::write(root.path().join("data/config.toml"), "invalid TOML").unwrap();
    let output = cli(root.path(), &["assist", "--dry-run"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("Open Nemo.app, then run nemo assist again."));
    assert!(!text.contains("Would open"));
    assert!(!root.path().join("data/run").exists());
}

#[test]
fn assist_does_not_guess_at_settings_for_an_older_daemon() {
    let output = with_readiness("unknown command", &["assist", "--dry-run"]);
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "The running Nemo app does not provide readiness. Reopen the updated Nemo app, then run nemo assist again.\n"
    );
}

#[test]
fn missing_model_verification_fails_without_downloading_or_creating_files() {
    let root = tempfile::tempdir().unwrap();
    assert!(!cli(root.path(), &["model", "verify"]).status.success());
    assert!(!root.path().join("data/models").exists());
}

#[test]
fn explicit_inspection_commands_never_bootstrap_an_application() {
    let root = tempfile::tempdir().unwrap();
    let app = root.path().join("Nemo.app");
    for arguments in [
        vec!["--help"],
        vec!["config"],
        vec!["permissions"],
        vec!["model", "path"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_nemo"))
            .args(arguments)
            .env("NEMO_DATA_DIR", root.path().join("data"))
            .env("NEMO_APP_PATH", &app)
            .current_dir(root.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!app.exists());
        assert!(!root.path().join("data/runtime-builds").exists());
        assert!(!root.path().join("data/models").exists());
    }
}

#[test]
fn configuration_uses_an_explicit_app_destination_before_it_is_installed() {
    let root = tempfile::tempdir().unwrap();
    let app = root.path().join("Nemo.app");
    let output = Command::new(env!("CARGO_BIN_EXE_nemo"))
        .arg("config")
        .env("NEMO_DATA_DIR", root.path().join("data"))
        .env("NEMO_APP_PATH", &app)
        .env_remove("NEMO_RUNTIME")
        .output()
        .unwrap();
    assert!(output.status.success());
    let config: toml::Value = toml::from_str(&String::from_utf8(output.stdout).unwrap()).unwrap();
    assert_eq!(
        config["runtime"].as_str(),
        app.join("Contents/Resources/runtime/nemo-speech").to_str()
    );
    assert!(!app.exists());
}

#[test]
fn invalid_bootstrap_paths_fail_before_creating_setup_state() {
    let root = tempfile::tempdir().unwrap();
    for (data, app) in [
        (
            root.path().join("data"),
            std::path::PathBuf::from("relative/Nemo.app"),
        ),
        (
            std::path::PathBuf::from("relative-data"),
            root.path().join("Nemo.app"),
        ),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_nemo"))
            .env("NEMO_DATA_DIR", data)
            .env("NEMO_APP_PATH", app)
            .current_dir(root.path())
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("absolute path"));
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
    }
}

#[test]
fn installer_quit_requires_an_explicit_idle_acknowledgement() {
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::net::UnixListener,
        thread,
    };
    for (response, expected_success) in [
        ("accepted", true),
        ("busy", false),
        ("unknown command", false),
    ] {
        let root = tempfile::tempdir().unwrap();
        let run = root.path().join("data/run");
        fs::create_dir_all(&run).unwrap();
        let listener = UnixListener::bind(run.join("control.sock")).unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut command = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut command)
                .unwrap();
            assert_eq!(command.trim(), "quit-idle");
            writeln!(stream, "{response}").unwrap();
        });
        let output = cli(root.path(), &["quit", "--if-idle"]);
        server.join().unwrap();
        assert_eq!(output.status.success(), expected_success);
    }
}

#[test]
#[ignore = "requires a graphical macOS session; silent daemon startup only"]
fn daemon_identity_keeps_the_startup_fingerprint_after_the_file_is_replaced() {
    use std::{
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };
    struct Daemon(std::process::Child);
    impl Drop for Daemon {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let root = tempfile::tempdir().unwrap();
    let binary = root.path().join("nemo");
    fs::copy(env!("CARGO_BIN_EXE_nemo"), &binary).unwrap();
    let expected = nemo_build::sha256(&binary).unwrap();
    let mut daemon = Daemon(
        Command::new(&binary)
            .arg("run")
            .env("NEMO_DATA_DIR", root.path().join("data"))
            .env("NEMO_APP_PATH", root.path().join("Nemo.app"))
            .env_remove("NEMO_RUNTIME")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let identity = loop {
        let response = cli(root.path(), &["identity"]);
        if response.status.success() {
            break serde_json::from_slice::<serde_json::Value>(&response.stdout).unwrap();
        }
        assert!(
            daemon.0.try_wait().unwrap().is_none(),
            "daemon exited during startup"
        );
        assert!(Instant::now() < deadline, "daemon did not start");
        thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(identity["pid"].as_u64(), Some(daemon.0.id() as u64));
    assert_eq!(identity["sha256"], expected);
    let replacement = root.path().join("replacement");
    fs::copy("/usr/bin/true", &replacement).unwrap();
    fs::rename(replacement, &binary).unwrap();
    assert_ne!(nemo_build::sha256(&binary).unwrap(), expected);
    let response = cli(root.path(), &["identity"]);
    assert!(response.status.success());
    let identity: serde_json::Value = serde_json::from_slice(&response.stdout).unwrap();
    assert_eq!(identity["sha256"], expected);
    assert_eq!(identity["pid"].as_u64(), Some(daemon.0.id() as u64));
}

#[test]
fn microphone_preference_survives_process_restarts_and_other_setting_updates() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("data")).unwrap();
    let path = root.path().join("data/config.toml");
    fs::write(
        &path,
        "[microphone]\nid = 'coreaudio:headset-uid'\nname = 'USB Headset'\n",
    )
    .unwrap();
    for args in [
        vec!["config"],
        vec!["config", "--hotkey", "RightOption"],
        vec!["config"],
    ] {
        let output = cli(root.path(), &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let config: toml::Value =
            toml::from_str(&String::from_utf8(output.stdout).unwrap()).unwrap();
        assert_eq!(
            config["microphone"]["id"].as_str(),
            Some("coreaudio:headset-uid")
        );
        assert_eq!(config["microphone"]["name"].as_str(), Some("USB Headset"));
    }
    fs::write(&path, "").unwrap();
    let output = cli(root.path(), &["config"]);
    let config: toml::Value = toml::from_str(&String::from_utf8(output.stdout).unwrap()).unwrap();
    assert!(config.get("microphone").is_none());
}

#[test]
fn save_next_recording_reports_the_running_daemons_private_directory() {
    let path = "/private/var/folders/example/T/nemo-replay-501";
    for response in [path, "busy", "unknown command"] {
        let output =
            with_control_reply("save-next-recording\n", response, &["save-next-recording"]);
        assert_eq!(output.status.success(), response == path);
        if output.status.success() {
            assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), path);
        } else {
            assert!(String::from_utf8_lossy(&output.stderr).contains(response));
        }
    }
}

#[test]
fn copy_last_reports_actual_clipboard_result() {
    for response in [
        "copied",
        "empty",
        "busy",
        "clipboard-error",
        "unknown command",
    ] {
        let output = with_control_reply("copy-last\n", response, &["copy-last"]);
        assert_eq!(output.status.success(), response == "copied");
        if output.status.success() {
            assert_eq!(output.stdout, b"copied\n");
        } else {
            assert!(output.stdout.is_empty());
            assert!(String::from_utf8_lossy(&output.stderr).contains(response));
        }
    }
}

#[test]
fn explicit_recording_commands_accept_only_the_requested_direction() {
    for (wire, args, response, ok) in [
        ("start\n", ["start"], "starting", true),
        ("start\n", ["start"], "recording", true),
        ("start\n", ["start"], "busy", false),
        (
            "start\n",
            ["start"],
            "microphone-permission-required",
            false,
        ),
        ("stop\n", ["stop"], "stopping", true),
        ("stop\n", ["stop"], "already-stopped", true),
        ("stop\n", ["stop"], "unknown command", false),
    ] {
        let output = with_control_reply(wire, response, &args);
        assert_eq!(output.status.success(), ok);
    }
}

#[test]
fn registering_nemo_fast_is_opt_in_and_reversible() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    assert!(cli(dir, &["backend", "use", "mlx-audio"]).status.success());
    let model = dir.join("external model");
    fs::create_dir(&model).unwrap();
    let register = [
        "backend",
        "register-nemo-fast",
        "/usr/bin/true",
        model.to_str().unwrap(),
    ];
    assert!(!cli(dir, &register).status.success());
    fs::write(model.join("config.json"), "{}").unwrap();
    assert!(!cli(dir, &register).status.success());
    fs::create_dir(model.join("nemo_mlx")).unwrap();
    fs::write(model.join("nemo_mlx/pipeline.py"), "").unwrap();
    assert!(cli(dir, &register).status.success());
    let read = || -> toml::Value { toml::from_slice(&cli(dir, &["config"]).stdout).unwrap() };
    let before = read();
    assert!(before.get("nemo_fast").is_none());
    assert!(cli(dir, &["backend", "use", "nemo-fast"]).status.success());
    assert_eq!(read()["nemo_fast"].as_bool(), Some(true));
    assert!(cli(dir, &["backend", "use", "mlx-audio"]).status.success());
    assert_eq!(read(), before);
    assert!(
        cli(dir, &["backend", "unregister-nemo-fast"])
            .status
            .success()
    );
    assert!(read().get("nemo_fast_model").is_none());
    assert!(read().get("nemo_fast_runtime").is_none());
    assert!(model.join("config.json").exists());
}

#[test]
fn managed_fast_can_be_selected_before_setup_and_legacy_choices_survive_restart() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let listing = || String::from_utf8(cli(dir, &["backend", "list"]).stdout).unwrap();
    assert!(listing().starts_with("* nemo-fast: preferred, bundled"));
    assert_eq!(listing().matches("deprecated").count(), 3);
    for name in ["mlx-audio", "nemo-speech", "nemo-fast"] {
        assert!(cli(dir, &["backend", "use", name]).status.success());
        assert!(listing().contains(&format!("* {name}:")));
        assert_eq!(listing().matches("* ").count(), 1);
    }
    assert!(!dir.join("data/models").exists());
    assert!(!cli(dir, &["model", "verify"]).status.success());
}

#[test]
fn deferred_upgrade_marks_the_next_launch_without_claiming_permissions() {
    let root = tempfile::tempdir().unwrap();
    let output = cli(root.path(), &["upgrade-status", "--deferred"]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("Permissions unchecked"));
    assert!(root.path().join("data/setup-after-update").is_file());
    assert!(!root.path().join("data/run/control.sock").exists());
}

#[test]
fn upgrade_rejects_an_unresponsive_daemon_instead_of_claiming_readiness() {
    let output = with_control_reply("upgrade-status\n", "unresponsive", &["upgrade-status"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
}

#[test]
fn bundled_upgrade_checks_the_reporting_executable_before_opening_repair() {
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::net::UnixListener,
        thread,
    };
    for matching in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        let app = root.path().join("Nemo.app");
        let exe = app.join("Contents/MacOS/nemo");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::copy(env!("CARGO_BIN_EXE_nemo"), &exe).unwrap();
        let hash = if matching {
            nemo_build::sha256(&exe).unwrap()
        } else {
            "old-build".into()
        };
        let report = serde_json::json!({
            "identity": {"pid": 1, "executable": exe, "sha256": hash},
            "message": "Needs Accessibility",
            "checking": false,
            "repair": true,
        });
        fs::create_dir_all(data.join("run")).unwrap();
        let listener = UnixListener::bind(data.join("run/control.sock")).unwrap();
        let server = thread::spawn(move || {
            let reply = |expected: &str, response: &str| {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = String::new();
                BufReader::new(&stream).read_line(&mut request).unwrap();
                assert_eq!(request.trim(), expected);
                writeln!(stream, "{response}").unwrap();
            };
            reply("upgrade-status", &report.to_string());
            if matching {
                reply("setup", "accepted");
            }
        });
        let output = Command::new(&exe)
            .arg("upgrade-status")
            .env("NEMO_APP_PATH", app)
            .env("NEMO_DATA_DIR", data)
            .output()
            .unwrap();
        assert_eq!(output.status.success(), matching, "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).contains("Needs Accessibility"),
            matching
        );
        if !matching {
            assert!(String::from_utf8_lossy(&output.stderr).contains("does not match"));
        }
        server.join().unwrap();
    }
}
