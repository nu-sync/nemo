//! Published file URLs outlive the daemon. Keep timers disposable and derive
//! the remaining lifetime from the finalized file on each launch.
use anyhow::{Context, Result, ensure};
use dispatch2::{DispatchQoS, DispatchQueue, DispatchTime, GlobalQueueIdentifier};
use std::{
    env, fs,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const LIFETIME: Duration = Duration::from_secs(3600);

fn directory(data_override: Option<&Path>) -> Result<PathBuf> {
    let root = match data_override {
        Some(data) => data.to_owned(),
        None => PathBuf::from(env::var_os("HOME").context("Missing home directory")?)
            .join("Library/Caches/Nemo"),
    };
    Ok(root.join("AudioClips"))
}

fn private_directory(dir: &Path) -> Result<()> {
    let meta = dir.symlink_metadata()?;
    ensure!(
        meta.is_dir() && meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0,
        "Audio clip storage must be a private directory"
    );
    Ok(())
}

pub(super) fn prepare(data_override: Option<&Path>) -> Result<PathBuf> {
    let dir = directory(data_override)?;
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)?;
    private_directory(&dir)?;
    Ok(dir)
}

// Cleanup only recognizes files produced by AudioClip::encode.
fn is_clip(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("Nemo-"))
        .and_then(|name| name.strip_suffix(".m4a"))
        .is_some_and(|id| {
            id.len() == crate::audio_clip::CLIP_ID_LEN
                && id.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

fn remaining(modified: SystemTime, now: SystemTime) -> Duration {
    LIFETIME.saturating_sub(now.duration_since(modified).unwrap_or_default())
}

fn expire(path: &Path, original: &fs::Metadata) {
    // A receiver may have moved the clip or replaced it with something else.
    if let Some(dir) = path.parent()
        && private_directory(dir).is_ok()
        && let Ok(current) = path.symlink_metadata()
        && current.is_file()
        && current.dev() == original.dev()
        && current.ino() == original.ino()
    {
        let _ = fs::remove_file(path);
    }
}

pub(super) fn schedule(path: &Path) -> Result<()> {
    schedule_at(path, SystemTime::now())
}

fn schedule_at(path: &Path, now: SystemTime) -> Result<()> {
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file() && is_clip(path), "Unexpected audio clip");
    let delay = remaining(meta.modified()?, now);
    if delay.is_zero() {
        expire(path, &meta);
    } else {
        let path = path.to_owned();
        let when = DispatchTime::try_from(delay).expect("at most one hour");
        DispatchQueue::global_queue(GlobalQueueIdentifier::QualityOfService(
            DispatchQoS::Utility,
        ))
        .after(when, move || expire(&path, &meta))
        .map_err(|_| anyhow::anyhow!("Could not schedule clip cleanup"))?;
    }
    Ok(())
}

/// Run on the delivery worker at startup. Missing storage is normal for
/// text-only users. One unreadable entry must not block other clips or text.
pub(super) fn resume(data_override: Option<&Path>) {
    let Ok(dir) = directory(data_override) else {
        return;
    };
    if private_directory(&dir).is_err() {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if is_clip(&path) {
                let _ = schedule(&path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{os::unix::fs::symlink, thread, time::Instant};

    #[test]
    fn restart_preserves_the_original_deadline_and_reaps_only_expired_clips() {
        let data = tempfile::tempdir().unwrap();
        let root = Some(data.path());
        resume(root);
        assert!(!directory(root).unwrap().exists());
        let dir = prepare(root).unwrap();
        assert_eq!(dir.metadata().unwrap().mode() & 0o777, 0o700);
        let old = dir.join("Nemo-old123.m4a");
        let fresh = dir.join("Nemo-new123.m4a");
        let unrelated = dir.join("other.m4a");
        let link = dir.join("Nemo-lnk123.m4a");
        let now = SystemTime::now();
        for path in [&old, &unrelated] {
            fs::File::create(path)
                .unwrap()
                .set_modified(now - LIFETIME)
                .unwrap();
        }
        fs::write(&fresh, b"new").unwrap();
        symlink(&unrelated, &link).unwrap();
        resume(root);
        assert!(!old.exists());
        assert!(fresh.exists() && unrelated.exists() && link.is_symlink());
        assert_eq!(
            remaining(now, now + LIFETIME - Duration::from_secs(1)),
            Duration::from_secs(1)
        );
        // Advance to just before expiry, then exercise the real dispatch timer.
        let modified = fresh.metadata().unwrap().modified().unwrap();
        schedule_at(&fresh, modified + LIFETIME - Duration::from_millis(20)).unwrap();
        let until = Instant::now() + Duration::from_secs(3);
        while fresh.exists() && Instant::now() < until {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!fresh.exists());
        assert!(unrelated.exists() && link.is_symlink());
    }

    #[test]
    fn cleanup_refuses_redirected_storage_and_replacement_files() {
        let data = tempfile::tempdir().unwrap();
        let root = Some(data.path());
        let dir = prepare(root).unwrap();
        let original = dir.join("Nemo-abc123.m4a");
        fs::write(&original, b"clip").unwrap();
        let meta = original.metadata().unwrap();
        fs::rename(&original, dir.join("saved.m4a")).unwrap();
        fs::write(&original, b"replacement").unwrap();
        expire(&original, &meta);
        assert!(original.is_file());

        let other = data.path().join("other");
        fs::rename(&dir, &other).unwrap();
        symlink(&other, &dir).unwrap();
        assert!(prepare(root).is_err());
        fs::File::open(&original)
            .unwrap()
            .set_modified(SystemTime::now() - LIFETIME)
            .unwrap();
        resume(root);
        assert!(original.exists());
    }
}
