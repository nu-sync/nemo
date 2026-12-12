use std::{
    io::{self, BufRead, Write},
    process::{Command, Stdio},
    sync::atomic::AtomicBool,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use nemo_daemon::delivery::{
    DeliveryOutcome, DeliverySink, LastDictation, MacOsDeliverySink, can_post_events,
    deliver_transcript, frontmost_app_name, is_accessibility_trusted,
};

fn baseline(text: &str, sink: &MacOsDeliverySink) -> anyhow::Result<()> {
    let mut child = Command::new("/usr/bin/pbcopy")
        .stdin(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(text.as_bytes())?;
    anyhow::ensure!(child.wait()?.success(), "pbcopy failed");
    thread::sleep(Duration::from_millis(100));
    sink.post_paste(&AtomicBool::new(false))?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    anyhow::ensure!(
        is_accessibility_trusted() && can_post_events(),
        "Existing Accessibility permission required"
    );
    let sink = MacOsDeliverySink::default();
    let last_dictation = LastDictation::default();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (variant, text) = line
            .split_once('\t')
            .ok_or_else(|| anyhow::anyhow!("variant and fixture required"))?;
        anyhow::ensure!(
            frontmost_app_name() == "Nemo Delivery Check",
            "Scratch target lost foreground focus"
        );
        let unix_seconds = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64();
        let started = Instant::now();
        let canceled = AtomicBool::new(variant == "canceled");
        if variant == "baseline" {
            baseline(text, &sink)?;
        } else {
            let outcome = deliver_transcript(
                text,
                false,
                variant != "copy",
                &canceled,
                &sink,
                &last_dictation,
            )?;
            if variant == "canceled" {
                anyhow::ensure!(
                    outcome == DeliveryOutcome::CanceledBeforeCopy,
                    "Cancellation was not honored: {outcome:?}"
                );
            }
        }
        println!(
            "{}",
            serde_json::json!({"start_unix_seconds": unix_seconds, "dispatch_ms": started.elapsed().as_secs_f64() * 1000.0})
        );
        io::stdout().flush()?;
    }
    Ok(())
}
