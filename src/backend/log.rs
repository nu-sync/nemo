//! Keep recent helper output local, separate from the structured daemon log.
use anyhow::Result;
use std::{
    fs::{self, File},
    io::{ErrorKind, Read, Seek, SeekFrom},
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
};

const TAIL_BYTES: u64 = 256 * 1024;
const HISTORY: usize = 3;

fn tail(path: &Path) -> Result<Option<Vec<u8>>> {
    let mut file = match File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
    {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        other => other?,
    };
    let offset = file.metadata()?.len().saturating_sub(TAIL_BYTES);
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(TAIL_BYTES).read_to_end(&mut bytes)?;
    Ok((!bytes.is_empty()).then_some(bytes))
}

fn rotate(data: &Path) -> Result<File> {
    let current = data.join("inference.log");
    if let Some(bytes) = tail(&current)? {
        let slot = |n| data.join(format!("inference.{n}.log"));
        for n in (1..HISTORY).rev() {
            match fs::rename(slot(n), slot(n + 1)) {
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                other => other?,
            }
        }
        crate::storage::atomic_write(&slot(1), &bytes)?;
    }
    // Replace only after preserving the old output. An older writer holding
    // its descriptor cannot append to the next helper's log.
    Ok(tempfile::NamedTempFile::new_in(data)?.persist(current)?)
}

pub(super) fn open(data: &Path) -> Result<File> {
    if let Ok(log) = rotate(data) {
        return Ok(log);
    }
    // A failed snapshot must neither erase evidence nor prevent dictation
    // when the active log is still writable.
    crate::telemetry::emit("helper_log_rotation_failed", serde_json::json!({}));
    let log = File::options()
        .append(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(data.join("inference.log"))?;
    log.set_permissions(fs::Permissions::from_mode(0o600))?;
    Ok(log)
}

pub(crate) fn keep_failure(data: &Path) -> Result<Option<PathBuf>> {
    let Some(bytes) = tail(&data.join("inference.log"))? else {
        return Ok(None);
    };
    let failed = data.join("inference-failed.log");
    crate::storage::atomic_write(&failed, &bytes)?;
    Ok(Some(failed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reload_preserves_private_bounded_history_even_without_fallback() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        for n in 0..5 {
            let mut active = open(dir).unwrap();
            active
                .write_all(&vec![n; TAIL_BYTES as usize + 10])
                .unwrap();
        }
        keep_failure(dir).unwrap();
        let mut next = open(dir).unwrap();
        next.write_all(b"new").unwrap();
        for (name, value) in [
            ("inference.1.log", 4),
            ("inference.2.log", 3),
            ("inference.3.log", 2),
            ("inference-failed.log", 4),
        ] {
            assert_eq!(
                fs::read(dir.join(name)).unwrap(),
                vec![value; TAIL_BYTES as usize]
            );
        }
        assert_eq!(fs::read(dir.join("inference.log")).unwrap(), b"new");
        assert_eq!(fs::read_dir(dir).unwrap().count(), HISTORY + 2);
        for entry in fs::read_dir(dir).unwrap() {
            assert_eq!(
                entry.unwrap().metadata().unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn failed_archive_keeps_the_original_and_empty_loads_do_not_evict_history() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let mut old = open(dir).unwrap();
        old.write_all(b"stalled").unwrap();
        fs::write(dir.join("inference.2.log"), b"").unwrap();
        fs::create_dir(dir.join("inference.3.log")).unwrap();
        open(dir).unwrap().write_all(b"+next").unwrap();
        assert_eq!(
            fs::read(dir.join("inference.log")).unwrap(),
            b"stalled+next"
        );
        fs::remove_dir(dir.join("inference.3.log")).unwrap();
        open(dir).unwrap();
        old.write_all(b"late").unwrap();
        open(dir).unwrap();
        assert_eq!(
            fs::read(dir.join("inference.1.log")).unwrap(),
            b"stalled+next"
        );
    }
}
