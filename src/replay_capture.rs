use anyhow::{Result, ensure};
use std::{
    collections::BTreeMap,
    fs,
    io::{ErrorKind, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread,
    time::Instant,
};

const WINDOW: usize = 10;

#[derive(Default)]
pub struct Capture {
    armed: Option<PathBuf>,
    selected: Option<Selected>,
    automatic: Option<Arc<Mutex<bool>>>,
    writer: Option<Arc<Mutex<Writer>>>,
}

pub struct Selected {
    id: u64,
    path: PathBuf,
    wav: Vec<u8>,
    automatic: Option<Arc<Mutex<bool>>>,
}

#[derive(Default)]
struct Writer {
    running: bool,
    pending: BTreeMap<u64, Selected>,
}

fn directory_path() -> PathBuf {
    std::env::temp_dir().join(format!("nemo-replay-{}", unsafe { libc::geteuid() }))
}

pub fn directory() -> Result<PathBuf> {
    let path = directory_path();
    prepare_directory(&path)?;
    Ok(path)
}

impl Capture {
    pub fn set_automatic(&mut self, enabled: bool) {
        if enabled {
            self.automatic
                .get_or_insert_with(|| Arc::new(Mutex::new(true)));
        } else if let Some(consent) = self.automatic.take() {
            *consent.lock().unwrap() = false;
            if self
                .selected
                .as_ref()
                .is_some_and(|s| s.automatic.is_some())
            {
                self.selected = None;
            }
            if let Some(writer) = &self.writer {
                writer
                    .lock()
                    .unwrap()
                    .pending
                    .retain(|_, s| s.automatic.is_none());
            }
        }
    }

    pub fn cancel(&mut self) {
        self.armed = None;
        self.selected = None;
    }

    pub fn arm(&mut self, reply: &mut impl Write, deadline: Instant) -> Result<()> {
        self.arm_in(&directory_path(), reply, deadline)
    }

    fn arm_in(
        &mut self,
        directory: &Path,
        reply: &mut impl Write,
        deadline: Instant,
    ) -> Result<()> {
        if Instant::now() < deadline && prepare_directory(directory).is_err() {
            writeln!(reply, "cannot prepare private replay directory")?;
            return Ok(());
        }
        if Instant::now() >= deadline {
            writeln!(reply, "unresponsive")?;
        } else {
            // Reply directly to the requesting client. A closed socket must leave any previous
            // selection untouched, even when the event loop processes a queued request late.
            reply.write_all(format!("{}\n", directory.display()).as_bytes())?;
            self.armed = Some(directory.into());
        }
        Ok(())
    }

    pub fn begin(&mut self, dictation_id: u64) {
        self.begin_with(dictation_id, directory_path);
    }

    fn begin_with(&mut self, id: u64, automatic_directory: impl FnOnce() -> PathBuf) {
        let choice = self.armed.take().map(|dir| (dir, None)).or_else(|| {
            self.automatic
                .as_ref()
                .map(|consent| (automatic_directory(), Some(consent.clone())))
        });
        self.selected = choice.map(|(dir, automatic)| Selected {
            id,
            path: dir.join(format!("{id}.wav")),
            wav: Vec::new(),
            automatic,
        });
    }

    pub fn finalized(&mut self, wav: &[u8]) {
        if let Some(capture) = &mut self.selected {
            capture.wav = wav.to_vec();
        }
    }

    fn finish(&mut self, delivered: bool) -> Option<Selected> {
        self.selected
            .take()
            .filter(|s| delivered && !s.wav.is_empty())
    }

    pub fn complete(&mut self, delivered: bool) {
        let Some(capture) = self.finish(delivered) else {
            return;
        };
        let writer = self.writer.get_or_insert_with(Default::default).clone();
        let mut state = writer.lock().unwrap();
        state.pending.insert(capture.id, capture);
        if state.pending.len() > WINDOW {
            state.pending.pop_first();
        }
        if state.running {
            return;
        }
        state.running = true;
        drop(state);
        thread::spawn(move || {
            loop {
                let mut state = writer.lock().unwrap();
                let Some((_, capture)) = state.pending.pop_first() else {
                    state.running = false;
                    break;
                };
                drop(state);
                if capture.save().is_err() {
                    eprintln!("Could not save the selected replay recording");
                }
            }
        });
    }
}

fn prepare_directory(directory: &Path) -> Result<()> {
    ensure!(
        directory.is_absolute()
            && directory
                .to_str()
                .is_some_and(|p| !p.contains(['\n', '\r'])),
        "Expected an absolute directory for the control response"
    );
    match fs::DirBuilder::new().mode(0o700).create(directory) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        result => result?,
    }
    check_directory(directory)
}

fn check_directory(directory: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(directory)?;
    ensure!(
        metadata.is_dir()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.permissions().mode() & 0o777 == 0o700,
        "Expected a user-owned private replay directory"
    );
    Ok(())
}

impl Selected {
    fn save(self) -> Result<()> {
        if self
            .automatic
            .as_ref()
            .is_some_and(|consent| !*consent.lock().unwrap())
        {
            return Ok(());
        }
        let directory = self.path.parent().expect("capture path has a directory");
        prepare_directory(directory)?;
        // A second Nemo instance can use the same per-user directory. Serialize publication
        // and pruning, including after a restart or a delayed save with an older ID.
        let lock = fs::File::open(directory)?;
        lock.lock()?;
        let consent = self.automatic.as_ref().map(|c| c.lock().unwrap());
        if consent.as_deref() == Some(&false) {
            return Ok(());
        }
        let mut file = tempfile::NamedTempFile::new_in(directory)?;
        file.write_all(&self.wav)?;
        file.persist_noclobber(&self.path)?;
        drop(consent);
        prune(directory)?;
        Ok(())
    }
}

fn prune(directory: &Path) -> Result<()> {
    let mut saved = BTreeMap::new();
    for entry in fs::read_dir(directory)? {
        let path = entry?.path();
        let Some(id) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if path.file_name().and_then(|s| s.to_str()) != Some(&format!("{id}.wav")) {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            result => result?,
        };
        if meta.is_file()
            && meta.uid() == unsafe { libc::geteuid() }
            && meta.nlink() == 1
            && meta.permissions().mode() & 0o777 == 0o600
            && hound::WavReader::open(&path).is_ok_and(|r| {
                let spec = r.spec();
                spec.channels == 1
                    && spec.bits_per_sample == 16
                    && spec.sample_format == hound::SampleFormat::Int
            })
        {
            saved.insert(id, path);
        }
    }
    for (_, path) in saved.into_iter().rev().skip(WINDOW) {
        match fs::remove_file(path) {
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            result => result?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{os::unix::net::UnixStream, time::Duration};

    fn arm(capture: &mut Capture, directory: &Path) {
        let mut reply = Vec::new();
        capture
            .arm_in(
                directory,
                &mut reply,
                Instant::now() + Duration::from_secs(2),
            )
            .unwrap();
        assert_eq!(reply, format!("{}\n", directory.display()).as_bytes());
    }

    #[test]
    fn selected_delivery_preserves_exact_audio_once_in_a_private_file() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("replay");
        let mut capture = Capture::default();
        let wav = crate::audio::wav(&[-0.5, 0.0, 1.0], 48_000).unwrap();
        arm(&mut capture, &directory);
        arm(&mut capture, &directory);
        capture.begin(12);
        capture.finalized(&wav);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        capture.finish(true).unwrap().save().unwrap();
        let path = directory.join("12.wav");
        assert_eq!(fs::read(&path).unwrap(), wav);
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(&directory).unwrap().mode() & 0o777, 0o700);
        capture.begin(13);
        capture.finalized(&wav);
        assert!(capture.finish(true).is_none());
        arm(&mut capture, &directory);
        capture.begin(12);
        capture.finalized(b"new bytes");
        assert!(capture.finish(true).unwrap().save().is_err());
        assert_eq!(fs::read(&path).unwrap(), wav);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
    }

    #[test]
    fn failed_or_discarded_attempt_consumes_the_arm() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("replay");
        let mut capture = Capture::default();
        arm(&mut capture, &directory);
        capture.begin(20);
        capture.finalized(b"discard");
        assert!(capture.finish(false).is_none());
        arm(&mut capture, &directory);
        capture.begin(21);
        capture.begin(22);
        capture.finalized(b"ordinary");
        assert!(capture.finish(true).is_none());
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
    }

    #[test]
    fn a_dropped_client_or_expired_request_does_not_arm_the_next_recording() {
        let root = tempfile::tempdir().unwrap();
        let previous = root.path().join("previous");
        let directory = root.path().join("replay");
        for previously_armed in [false, true] {
            let mut capture = Capture::default();
            if previously_armed {
                arm(&mut capture, &previous);
            }
            let (mut reply, client) = UnixStream::pair().unwrap();
            drop(client);
            assert!(
                capture
                    .arm_in(
                        &directory,
                        &mut reply,
                        Instant::now() + Duration::from_secs(2)
                    )
                    .is_err()
            );
            let mut expired = Vec::new();
            capture
                .arm_in(&directory, &mut expired, Instant::now())
                .unwrap();
            assert_eq!(expired, b"unresponsive\n");
            let mut invalid = Vec::new();
            capture
                .arm_in(
                    Path::new("relative"),
                    &mut invalid,
                    Instant::now() + Duration::from_secs(2),
                )
                .unwrap();
            assert_eq!(invalid, b"cannot prepare private replay directory\n");
            capture.begin(7);
            capture.finalized(b"chosen only with the earlier acknowledgement");
            let file = capture.finish(true);
            assert_eq!(file.is_some(), previously_armed);
            if let Some(file) = file {
                assert_eq!(file.path, previous.join("7.wav"));
            }
        }
    }

    #[test]
    fn disabling_automatic_capture_revokes_only_unpublished_automatic_recordings() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("replay");
        let wav = crate::audio::wav(&[0.0, 0.5], 44_100).unwrap();
        let mut capture = Capture::default();
        capture.begin_with(1, || {
            panic!("ordinary capture consulted its save directory")
        });
        capture.set_automatic(true);
        capture.finalized(&wav);
        assert!(capture.finish(true).is_none());
        for id in [2, 3] {
            capture.begin_with(id, || dir.clone());
            capture.finalized(&wav);
            if id == 2 {
                capture.cancel();
                assert!(capture.finish(true).is_none());
            }
        }
        let queued = capture.finish(true).unwrap();
        capture.begin_with(4, || dir.clone());
        capture.set_automatic(false);
        capture.finalized(&wav);
        assert!(capture.finish(true).is_none());
        capture.set_automatic(true);
        queued.save().unwrap();
        assert!(!dir.exists());
        arm(&mut capture, &dir);
        capture.begin_with(5, || dir.clone());
        capture.finalized(&wav);
        capture.set_automatic(false);
        capture.finish(true).unwrap().save().unwrap();
        assert_eq!(fs::read(dir.join("5.wav")).unwrap(), wav);
    }

    #[test]
    fn a_delayed_writer_keeps_only_the_newest_pending_deliveries() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("replay");
        prepare_directory(&dir).unwrap();
        let lock = fs::File::open(&dir).unwrap();
        lock.lock().unwrap();
        let mut capture = Capture::default();
        capture.set_automatic(true);
        let wav = crate::audio::wav(&[-0.5, 0.0, 1.0], 48_000).unwrap();
        for id in 0..32 {
            capture.begin_with(id, || dir.clone());
            capture.finalized(&wav);
            capture.complete(true);
        }
        let writer = capture.writer.as_ref().unwrap();
        assert!(writer.lock().unwrap().pending.len() <= WINDOW);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        drop(lock);
        let deadline = Instant::now() + Duration::from_secs(5);
        while writer.lock().unwrap().running {
            assert!(Instant::now() < deadline, "writer did not finish");
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), WINDOW);
        for id in 22..32 {
            assert_eq!(fs::read(dir.join(format!("{id}.wav"))).unwrap(), wav);
        }
    }

    #[test]
    fn restarts_and_late_saves_keep_the_ten_newest_recording_ids() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("replay");
        prepare_directory(&dir).unwrap();
        let wav = crate::audio::wav(&[0.5], 48_000).unwrap();
        fs::write(dir.join("3.wav"), b"unrelated").unwrap();
        fs::set_permissions(dir.join("3.wav"), fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(dir.join("3.wav"), dir.join("4.wav")).unwrap();
        fs::write(dir.join("005.wav"), &wav).unwrap();
        for ids in [[10, 12, 14, 16, 18, 20, 22], [23, 21, 19, 17, 15, 13, 11]] {
            let mut capture = Capture::default();
            capture.set_automatic(true);
            for id in ids {
                capture.begin_with(id, || dir.clone());
                capture.finalized(&wav);
                capture.finish(true).unwrap().save().unwrap();
            }
        }
        for id in 10..=23 {
            assert_eq!(dir.join(format!("{id}.wav")).exists(), id >= 14);
        }
        assert_eq!(fs::read(dir.join("3.wav")).unwrap(), b"unrelated");
        assert!(dir.join("4.wav").is_symlink());
        assert!(dir.join("005.wav").exists());
    }

    #[test]
    fn refuses_a_symlinked_destination() {
        let root = tempfile::tempdir().unwrap();
        let link = root.path().join("link");
        std::os::unix::fs::symlink(root.path(), &link).unwrap();
        assert!(prepare_directory(&link).is_err());
    }
}
