use crate::{
    audio,
    config::{self, Config},
    control, permissions,
    readiness::{Activity, Readiness},
};
use clap::ValueEnum;
use std::{io::IsTerminal, sync::mpsc, thread, time::Duration};

#[derive(Clone, Copy, ValueEnum)]
pub enum Color {
    Auto,
    Always,
    Never,
}

impl Color {
    fn enabled(self) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => {
                std::io::stdout().is_terminal()
                    && std::env::var_os("NO_COLOR").is_none()
                    && std::env::var("TERM").as_deref() != Ok("dumb")
            }
        }
    }
}

fn row(color: bool, code: u8, label: &str, text: &str) -> String {
    if color {
        format!("\x1b[{code}m{label}\x1b[0m  {text}\n")
    } else {
        format!("{label}  {text}\n")
    }
}

pub fn report(readiness: &Readiness, color: bool) -> String {
    let mut output = String::from("Nemo doctor\n\n");
    if readiness.blockers.is_empty() && readiness.activity != Activity::Checking {
        output.push_str(&row(color, 32, "OK", &readiness.summary()));
    } else {
        output.push_str(&row(color, 33, "ATTENTION", &readiness.summary()));
    }
    output.push_str(&format!(
        "Activity: {}\nSource: running Nemo app\n",
        readiness.activity.label()
    ));
    for blocker in &readiness.blockers {
        output.push('\n');
        output.push_str(&row(
            color,
            33,
            "ACTION",
            &blocker.label(&readiness.shortcut),
        ));
        output.push_str(blocker.remedy());
        output.push('\n');
        if let Some(url) = blocker.settings_url() {
            output.push_str(&format!("Open settings: open '{url}'\n"));
        }
    }
    output
}

pub fn run(config: &Config, color: Color) {
    let color = color.enabled();
    match control::send("readiness") {
        Ok(json) => match serde_json::from_str::<Readiness>(&json) {
            Ok(readiness) => print!("{}", report(&readiness, color)),
            Err(_) => {
                println!("Nemo doctor\n");
                print!(
                    "{}",
                    row(
                        color,
                        33,
                        "UNKNOWN",
                        "Running app does not provide readiness. Reopen the updated Nemo app."
                    )
                );
                println!(
                    "Daemon status: {}",
                    control::send("status").unwrap_or_else(|_| "unavailable".into())
                );
                println!(
                    "Daemon permissions: {}",
                    control::send("permissions").unwrap_or_else(|_| "unavailable".into())
                );
            }
        },
        Err(error) => {
            println!("Nemo doctor\n");
            print!(
                "{}",
                row(
                    color,
                    31,
                    "STOPPED",
                    &format!("Cannot inspect the Nemo app: {error}")
                )
            );
            println!("Open Nemo.app, then run doctor again.");
        }
    }
    println!();
    let runtime_path = config.runtime_path();
    let runtime = runtime_path.is_file();
    print!(
        "{}",
        row(
            color,
            if runtime { 32 } else { 31 },
            if runtime { "OK" } else { "MISSING" },
            &format!(
                "Runtime ({}): {}",
                config.backend.label(),
                runtime_path.display()
            )
        )
    );
    let speculation = match config.backend {
        crate::config::Backend::NemoSpeech => "off (not available in this runtime)".to_string(),
        crate::config::Backend::MlxAudio => match config.mtp_draft() {
            0 => "off (mtp_draft_tokens = 0)".to_string(),
            tokens => format!("MTP, {tokens} draft tokens per step"),
        },
    };
    print!(
        "{}",
        row(
            color,
            32,
            "INFO",
            &format!("Speculative decoding: {speculation}")
        )
    );
    let custom_gguf = config.backend == config::Backend::NemoSpeech
        && config.model != crate::model::Store::managed().decoder();
    for (name, state) in crate::model::Store::profiles() {
        let scope = if name != config.backend.profile() {
            " (inactive)"
        } else if custom_gguf {
            " (unused managed copy)"
        } else {
            ""
        };
        let state = match state {
            crate::model::ProfileState::Verified => "verified".into(),
            crate::model::ProfileState::Present => "present".into(),
            state => format!("not provisioned ({})", state.reason().unwrap_or_default()),
        };
        print!(
            "{}",
            row(
                color,
                32,
                "INFO",
                &format!("Weights [{name}]{scope}: {state}")
            )
        );
    }
    if config.backend != crate::config::Backend::NemoSpeech {
        let observed = crate::prerequisite::Observed::current();
        let state = observed.state();
        print!(
            "{}",
            row(
                color,
                if state.is_ready() { 32 } else { 31 },
                if state.is_ready() { "OK" } else { "MISSING" },
                &format!(
                    "Helper tools: {}{}{}",
                    state
                        .reason()
                        .unwrap_or_else(|| "uv and python3 present".to_string()),
                    state
                        .remedy()
                        .map(|command| format!(" -- run: {command}"))
                        .unwrap_or_default(),
                    observed
                        .python
                        .as_deref()
                        .map(|v| format!(" ({v})"))
                        .unwrap_or_default()
                )
            )
        );
    }
    let model = format!("Model assets [{}]", config.backend.label());
    let report = match config.check_model_assets() {
        Ok(()) => row(color, 32, "OK", &model),
        Err(error) => row(color, 33, "CHECK", &format!("{model}: {error:#}")),
    };
    print!("{report}");
    println!(
        "Config: {}\nConfigured shortcut: {}",
        config::path().display(),
        config.hotkey
    );
    let local = permissions::Snapshot::current();
    println!("Foreground app: {}", crate::output::frontmost_app());
    println!(
        "CLI permissions (this process only): Accessibility={}, Microphone={:?}",
        local.accessibility, local.microphone
    );
    if !local.recording_allowed() {
        print!(
            "{}",
            row(
                color,
                33,
                "NOT TESTED",
                "Microphone discovery requires microphone permission"
            )
        );
        println!("Log: {}", config::data_dir().join("daemon.log").display());
        return;
    }
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let _ = sender.send(audio::Inputs::current());
    });
    match receiver.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(inputs)) => {
            match inputs.resolve(config.microphone.as_ref()) {
                Some(device) => {
                    let fallback = config
                        .microphone
                        .as_ref()
                        .is_some_and(|selected| selected.id != device.id);
                    let source = if fallback {
                        " (system default fallback)"
                    } else {
                        ""
                    };
                    print!(
                        "{}",
                        row(
                            color,
                            32,
                            "OK",
                            &format!("Microphone: {}{source}", device.name)
                        )
                    );
                    if permissions::Snapshot::current().microphone
                        == permissions::Microphone::Authorized
                    {
                        match audio::probe(device) {
                            Ok(configuration) => print!(
                                "{}",
                                row(
                                    color,
                                    32,
                                    "OK",
                                    &format!("Microphone stream configuration: {configuration}")
                                )
                            ),
                            Err(error) => print!(
                                "{}",
                                row(
                                    color,
                                    31,
                                    "ERROR",
                                    &format!(
                                        "Microphone stream configuration unsupported: {error:#}. Reconnect it or choose another input in Nemo Settings."
                                    )
                                )
                            ),
                        }
                    } else {
                        print!(
                            "{}",
                            row(
                                color,
                                33,
                                "NOT TESTED",
                                "Microphone stream configuration requires microphone permission"
                            )
                        );
                    }
                }
                None => print!("{}", row(color, 31, "BLOCKED", "No microphone available")),
            }
            for device in inputs.devices {
                println!("Input device: {} ({})", device.name, device.id);
            }
        }
        Ok(Err(error)) => print!(
            "{}",
            row(color, 31, "ERROR", &format!("Microphones: {error:#}"))
        ),
        Err(_) => print!(
            "{}",
            row(
                color,
                33,
                "WAITING",
                "Microphone discovery timed out; check the macOS permission dialog."
            )
        ),
    }
    println!("Log: {}", config::data_dir().join("daemon.log").display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_explains_accessibility_from_the_daemon_and_prints_the_fix() {
        let readiness = Readiness::observe(
            Activity::Idle,
            &crate::shortcut::Shortcut::RightOption,
            permissions::Snapshot {
                accessibility: false,
                microphone: permissions::Microphone::Authorized,
            },
            false,
            &crate::readiness::Input::Available,
            true,
            true,
        );
        let plain = report(&readiness, false);
        assert!(
            plain.starts_with(
                "Nemo doctor\n\nATTENTION  Right Option blocked: enable Accessibility\n"
            )
        );
        assert!(plain.contains("Source: running Nemo app"));
        assert!(plain.contains("Open settings: open 'x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility'"));
        assert!(!plain.contains('\x1b'));
        let colored = report(&readiness, true);
        assert!(
            colored
                .contains("\x1b[33mATTENTION\x1b[0m  Right Option blocked: enable Accessibility")
        );
    }
}
