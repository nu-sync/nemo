//! Pinned speech model manifests (`nemo-fast`, `cohere-transcribe-2`), provisioning
//! state, SHA-256 verification, and resumable HTTPS-allowlisted asset downloader.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

pub const PROFILE_NAME: &str = "nemo-fast";
pub const COHERE_PROFILE_NAME: &str = "cohere-transcribe-2";

/// Records that a profile's files failed their digest check, so the finding survives
/// a restart without re-hashing multi-gigabyte tensors on every launch.
pub const CORRUPT_MARKER: &str = ".corrupt";

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct AssetSource {
    pub name: String,
    pub repository: String,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct ModelAsset {
    #[serde(default)]
    pub source: Option<AssetSource>,
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct ModelManifest {
    pub repository: String,
    pub revision: String,
    pub files: Vec<ModelAsset>,
}

#[derive(Deserialize)]
struct RootManifest {
    #[serde(default)]
    profiles: BTreeMap<String, ModelManifest>,
}

fn embedded_profiles() -> &'static BTreeMap<String, ModelManifest> {
    static PROFILES: OnceLock<BTreeMap<String, ModelManifest>> = OnceLock::new();
    PROFILES.get_or_init(|| {
        let root: RootManifest =
            serde_json::from_str(include_str!("../../../../models/manifest.json"))
                .expect("valid embedded model manifest");
        root.profiles
    })
}

/// Look up an embedded model manifest by profile name (e.g. `"nemo-fast"`, `"cohere-transcribe-2"`).
pub fn manifest_for_profile(profile: &str) -> Result<&'static ModelManifest> {
    embedded_profiles().get(profile).with_context(|| {
        let known: Vec<&str> = embedded_profiles().keys().map(String::as_str).collect();
        format!(
            "Unknown model profile '{profile}'. Known profiles: {}",
            known.join(", ")
        )
    })
}

/// Embedded `nemo-fast` model manifest extracted from `models/manifest.json`.
pub fn manifest() -> &'static ModelManifest {
    manifest_for_profile(PROFILE_NAME).expect("embedded manifest must define the nemo-fast profile")
}

/// Provisioning lifecycle of the pinned `nemo-fast` checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ProfileState {
    /// Not every pinned file is on disk at its pinned length.
    Unprovisioned { missing: usize, total: usize },
    /// Sizes and embedded Python sources match. Full tensor hashes require verification.
    Present,
    /// Every pinned file matched its pinned SHA-256 digest.
    Verified,
    /// One or more pinned files did not match their pinned digest.
    Corrupt { mismatched: usize },
}

impl ProfileState {
    /// A usable profile has every pinned file present at the pinned length and no
    /// known digest mismatch.
    pub fn is_usable(self) -> bool {
        matches!(self, Self::Present | Self::Verified)
    }

    /// Actionable explanation when the profile cannot be used.
    pub fn reason(self) -> Option<String> {
        match self {
            Self::Unprovisioned { missing, total } => Some(format!(
                "{missing} of {total} pinned weight files are missing or the wrong size"
            )),
            Self::Corrupt { mismatched } => Some(format!(
                "{mismatched} pinned weight files did not match their digest; provision again"
            )),
            Self::Present | Self::Verified => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelStore {
    pub directory: PathBuf,
    manifest: ModelManifest,
}

impl ModelStore {
    /// Store rooted at `<data_dir>/models/<revision>` for the embedded `nemo-fast` manifest.
    pub fn at_data_dir(data_dir: &Path) -> Self {
        Self::for_profile(data_dir, PROFILE_NAME)
            .expect("embedded manifest must define the nemo-fast profile")
    }

    /// Store rooted at `<data_dir>/models/<revision>` for a named manifest profile.
    pub fn for_profile(data_dir: &Path, profile: &str) -> Result<Self> {
        let m = manifest_for_profile(profile)?.clone();
        let directory = data_dir.join("models").join(&m.revision);
        Ok(Self {
            directory,
            manifest: m,
        })
    }

    /// Store rooted directly at `dir` for the embedded `nemo-fast` manifest.
    pub fn at_directory(dir: PathBuf) -> Self {
        Self {
            directory: dir,
            manifest: manifest().clone(),
        }
    }

    /// Store rooted directly at `dir` for a named manifest profile.
    pub fn at_directory_for_profile(dir: PathBuf, profile: &str) -> Result<Self> {
        let m = manifest_for_profile(profile)?.clone();
        Ok(Self {
            directory: dir,
            manifest: m,
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    /// Missing or wrong-sized pinned asset names.
    pub fn missing_files(&self) -> impl Iterator<Item = &str> {
        self.manifest.files.iter().filter_map(|asset| {
            (!fs::metadata(self.directory.join(&asset.name))
                .is_ok_and(|m| m.is_file() && m.len() == asset.bytes))
            .then_some(asset.name.as_str())
        })
    }

    /// Observe provisioning state from disk: checks all pinned file sizes, the
    /// persisted `.corrupt` marker, and SHA-256 digests of all pinned `.py` files.
    pub fn state(&self) -> ProfileState {
        let total = self.manifest.files.len();
        let missing = self.missing_files().count();
        if missing > 0 {
            return ProfileState::Unprovisioned { missing, total };
        }
        if let Some(mismatched) = self.recorded_mismatches() {
            return ProfileState::Corrupt { mismatched };
        }
        let mismatched = self
            .manifest
            .files
            .iter()
            .filter(|asset| asset.name.ends_with(".py"))
            .filter(|asset| {
                !file_digest_matches(
                    &self.directory.join(&asset.name),
                    asset,
                    &AtomicBool::new(false),
                )
                .unwrap_or(false)
            })
            .count();
        if mismatched == 0 {
            ProfileState::Present
        } else {
            ProfileState::Corrupt { mismatched }
        }
    }

    fn recorded_mismatches(&self) -> Option<usize> {
        let text = fs::read_to_string(self.directory.join(CORRUPT_MARKER)).ok()?;
        text.trim().parse().ok()
    }

    fn record_verification(&self, mismatched: usize) {
        let marker = self.directory.join(CORRUPT_MARKER);
        if mismatched == 0 {
            let _ = fs::remove_file(marker);
        } else {
            let _ = atomic_write_0600(&marker, mismatched.to_string().as_bytes());
        }
    }

    /// Hash every pinned file under an exclusive `flock` install lock and update `.corrupt`.
    pub fn verify_state(&self, canceled: &AtomicBool) -> Result<ProfileState> {
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        if let state @ ProfileState::Unprovisioned { .. } = self.state() {
            bail!("{}", state.reason().unwrap_or_default());
        }
        let _lock = InstallLock::acquire(&self.directory.join("install.lock"))?;
        match self.state() {
            state @ ProfileState::Unprovisioned { .. } => {
                bail!("{}", state.reason().unwrap_or_default())
            }
            ProfileState::Verified => Ok(ProfileState::Verified),
            ProfileState::Present | ProfileState::Corrupt { .. } => {
                let mut mismatched = 0;
                for asset in &self.manifest.files {
                    if !file_digest_matches(&self.directory.join(&asset.name), asset, canceled)? {
                        mismatched += 1;
                    }
                }
                ensure!(!canceled.load(Ordering::Acquire), "Canceled");
                self.record_verification(mismatched);
                Ok(if mismatched == 0 {
                    ProfileState::Verified
                } else {
                    ProfileState::Corrupt { mismatched }
                })
            }
        }
    }

    /// Verify all pinned files and return an error if the store is not usable.
    pub fn verify(&self, canceled: &AtomicBool) -> Result<()> {
        let state = self.verify_state(canceled)?;
        ensure!(state.is_usable(), "{}", state.reason().unwrap_or_default());
        Ok(())
    }

    pub fn total_bytes(&self) -> u64 {
        self.manifest.files.iter().map(|asset| asset.bytes).sum()
    }

    pub fn downloaded_bytes(&self) -> u64 {
        self.manifest
            .files
            .iter()
            .map(|asset| {
                let target = self.directory.join(&asset.name);
                let bytes = |path: &Path| fs::metadata(path).map_or(0, |m| m.len());
                bytes(&target)
                    .max(bytes(&part_path(&target)))
                    .min(asset.bytes)
            })
            .sum()
    }

    pub fn asset_url(&self, asset: &ModelAsset) -> String {
        let (repo, revision, name) = match &asset.source {
            Some(source) => (&source.repository, &source.revision, &source.name),
            None => (
                &self.manifest.repository,
                &self.manifest.revision,
                &asset.name,
            ),
        };
        format!("https://huggingface.co/{repo}/resolve/{revision}/{name}")
    }

    /// Download and verify all pinned assets into `self.directory` with `.part` resume,
    /// strict HTTPS host allowlist, `0444` atomic publish, and `flock` install lock.
    pub fn download(&self, canceled: &AtomicBool) -> Result<()> {
        fs::create_dir_all(&self.directory)
            .with_context(|| format!("Create model directory {}", self.directory.display()))?;
        let _lock = InstallLock::acquire(&self.directory.join("install.lock"))?;
        for asset in &self.manifest.files {
            let url = self.asset_url(asset);
            download_asset_from_url(&self.directory, asset, &url, canceled, 8)?;
        }
        self.record_verification(0);
        Ok(())
    }
}

/// Exclusive non-blocking advisory lock via `flock(2)`.
struct InstallLock {
    file: File,
}

impl InstallLock {
    fn acquire(path: &Path) -> Result<Self> {
        fs::create_dir_all(path.parent().context("Install lock has no parent")?)?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        ensure!(
            unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0,
            "Another operation is using {}. Try again when it finishes",
            path.display()
        );
        Ok(Self { file })
    }
}

impl Drop for InstallLock {
    fn drop(&mut self) {
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

fn atomic_write_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("Target file has no parent")?;
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn part_path(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn publish(partial: &Path, target: &Path, asset: &ModelAsset, canceled: &AtomicBool) -> Result<()> {
    if let Err(error) = verify_file(partial, asset, canceled) {
        if !canceled.load(Ordering::Acquire) {
            let _ = fs::remove_file(partial);
        }
        return Err(error.context("Download was not published; retry to download a fresh copy"));
    }
    File::open(partial)?.sync_all()?;
    fs::set_permissions(partial, fs::Permissions::from_mode(0o444))?;
    fs::rename(partial, target)?;
    Ok(())
}

fn download_asset_from_url(
    directory: &Path,
    asset: &ModelAsset,
    url: &str,
    canceled: &AtomicBool,
    retries: u8,
) -> Result<()> {
    let target = directory.join(&asset.name);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let existing_matches = match fs::metadata(&target) {
        Ok(metadata) => {
            ensure!(
                metadata.is_file(),
                "{} is not a model file",
                target.display()
            );
            metadata.len() == asset.bytes && file_digest_matches(&target, asset, canceled)?
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(error).with_context(|| format!("Cannot check {}", target.display()));
        }
    };
    if existing_matches {
        return Ok(());
    }
    ensure!(!canceled.load(Ordering::Acquire), "Canceled");

    let partial = part_path(&target);
    ensure!(
        !fs::symlink_metadata(&partial).is_ok_and(|m| m.file_type().is_symlink()),
        "Refusing a symlink at {}",
        partial.display()
    );
    if verify_file(&partial, asset, canceled).is_ok() {
        return publish(&partial, &target, asset, canceled);
    }
    if fs::metadata(&partial).is_ok_and(|m| m.len() >= asset.bytes) {
        fs::remove_file(&partial)?;
    }
    ensure!(!canceled.load(Ordering::Acquire), "Canceled");

    let client = download_client()?;
    let mut result = Ok(());
    for attempt in 0..=retries {
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        result = transfer(&client, url, &partial, asset.bytes, canceled);
        if result.is_ok() || canceled.load(Ordering::Acquire) {
            break;
        }
        if attempt < retries {
            for _ in 0..20 {
                ensure!(!canceled.load(Ordering::Acquire), "Canceled");
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
    result?;
    publish(&partial, &target, asset, canceled)?;
    eprintln!("Verified {}", asset.name);
    Ok(())
}

fn download_client() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(30))
        .build()?)
}

fn transfer(
    client: &reqwest::blocking::Client,
    initial: &str,
    partial: &Path,
    bytes: u64,
    canceled: &AtomicBool,
) -> Result<()> {
    let url = resolve_download_url(client, initial, canceled)?;
    ensure!(!canceled.load(Ordering::Acquire), "Canceled");
    let offset = fs::metadata(partial).map_or(0, |metadata| metadata.len());
    let mut request = client.get(&url);
    if offset > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={offset}-"));
    }
    let mut response = request.send()?.error_for_status()?;
    if offset > 0 {
        ensure!(
            response.status() == reqwest::StatusCode::PARTIAL_CONTENT,
            "Model server did not honor the resume range"
        );
        let expected = format!("bytes {offset}-{}/{}", bytes - 1, bytes);
        ensure!(
            response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                == Some(expected.as_str()),
            "Invalid model resume range"
        );
    } else {
        ensure!(
            response.status() == reqwest::StatusCode::OK,
            "Unexpected model response"
        );
    }
    let mut output = OpenOptions::new().create(true).append(true).open(partial)?;
    let mut written = offset;
    let mut buffer = [0; 64 * 1024];
    loop {
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        let count = response.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        written += count as u64;
        ensure!(written <= bytes, "Model response exceeds the pinned size");
        output.write_all(&buffer[..count])?;
    }
    ensure!(written == bytes, "Incomplete model response");
    Ok(())
}

/// Strict HTTPS host allowlist for pinned Hugging Face and XetHub model endpoints.
pub fn allowed_download_url(url: &str) -> Result<()> {
    let url = reqwest::Url::parse(url)?;
    ensure!(
        url.scheme() == "https"
            && url.username().is_empty()
            && url.password().is_none()
            && url.port_or_known_default() == Some(443)
            && matches!(
                url.host_str(),
                Some(
                    "huggingface.co"
                        | "us.aws.cdn.hf.co"
                        | "cas-bridge.xethub.hf.co"
                        | "cdn-lfs.huggingface.co"
                        | "cdn-lfs-us-1.hf.co"
                )
            ),
        "Model download destination is not approved"
    );
    Ok(())
}

fn resolve_download_url(
    client: &reqwest::blocking::Client,
    initial: &str,
    canceled: &AtomicBool,
) -> Result<String> {
    #[cfg(test)]
    if initial.starts_with("http://127.0.0.1:") {
        return Ok(initial.to_owned());
    }
    let mut url = reqwest::Url::parse(initial)?;
    for _ in 0..8 {
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        allowed_download_url(url.as_str())?;
        let response = client.head(url.clone()).send()?.error_for_status()?;
        if response.status().is_success() {
            return Ok(url.into());
        }
        ensure!(
            response.status().is_redirection(),
            "Unexpected model download response"
        );
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .context("Missing model redirect destination")?
            .to_str()?;
        url = url.join(location)?;
    }
    bail!("Too many model download redirects")
}

fn verify_file(path: &Path, asset: &ModelAsset, canceled: &AtomicBool) -> Result<()> {
    ensure!(
        file_digest_matches(path, asset, canceled)?,
        "Checksum mismatch: {}",
        path.display()
    );
    Ok(())
}

fn file_digest_matches(path: &Path, asset: &ModelAsset, canceled: &AtomicBool) -> Result<bool> {
    let mut file = File::open(path).with_context(|| format!("Missing {}", path.display()))?;
    ensure!(
        file.metadata()?.len() == asset.bytes,
        "Incomplete model {}",
        path.display()
    );
    let mut checksum = Sha256::new();
    let mut buffer = vec![0; asset.bytes.clamp(1, 1024 * 1024) as usize];
    loop {
        ensure!(!canceled.load(Ordering::Acquire), "Canceled");
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        checksum.update(&buffer[..read]);
    }
    Ok(format!("{:x}", checksum.finalize()) == asset.sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader},
        net::TcpListener,
        thread,
    };

    fn fixture_store(root: &Path, filename: &str, bytes: &[u8], digest_bytes: &[u8]) -> ModelStore {
        ModelStore {
            directory: root.join("managed"),
            manifest: ModelManifest {
                repository: "test/model".into(),
                revision: "test-rev".into(),
                files: vec![ModelAsset {
                    source: None,
                    name: filename.into(),
                    bytes: bytes.len() as u64,
                    sha256: format!("{:x}", Sha256::digest(digest_bytes)),
                }],
            },
        }
    }

    fn serve_once(response: Vec<u8>) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/weights", listener.local_addr().unwrap());
        let worker = thread::spawn(move || {
            let (mut connection, _) = listener.accept().unwrap();
            let mut request = String::new();
            let mut reader = BufReader::new(connection.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                request.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            connection.write_all(&response).unwrap();
            request
        });
        (url, worker)
    }

    #[test]
    fn embedded_nemo_fast_manifest_pins_25_files_and_revision() {
        let m = manifest();
        assert_eq!(m.revision, "cf036bb858c3cfd47a2b82a5bf2ca760cfef6824");
        assert_eq!(m.files.len(), 25);

        let store = ModelStore::at_data_dir(Path::new("/tmp/nemo-twin-test"));
        assert_eq!(
            store.directory(),
            Path::new("/tmp/nemo-twin-test/models/cf036bb858c3cfd47a2b82a5bf2ca760cfef6824")
        );
        assert!(store.total_bytes() > 19_000_000_000);

        let head = m
            .files
            .iter()
            .find(|a| a.name == "ending/model-ctc-bf16.safetensors")
            .expect("pinned CTC head asset");
        assert_eq!(
            store.asset_url(head),
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4/resolve/66c6adc4020179567074d0399cda2a4eeb2bb347/model-ctc-bf16.safetensors"
        );
    }

    #[test]
    fn embedded_cohere_transcribe_2_manifest_pins_five_files_and_digests() {
        let m = manifest_for_profile(COHERE_PROFILE_NAME).unwrap();
        assert_eq!(m.repository, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(m.revision, "48365bd792a8542f8a833ee468c261106a9dc80d");
        assert_eq!(m.revision.len(), 40);
        assert_eq!(m.files.len(), 5);

        let names: Vec<&str> = m.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "config.json",
                "processor_config.json",
                "generation_config.json",
                "tokenizer.json",
                "model.safetensors",
            ]
        );

        let store =
            ModelStore::for_profile(Path::new("/tmp/nemo-twin-test"), COHERE_PROFILE_NAME).unwrap();
        assert_eq!(
            store.directory(),
            Path::new("/tmp/nemo-twin-test/models/48365bd792a8542f8a833ee468c261106a9dc80d")
        );
        assert!(store.total_bytes() > 4_290_000_000);
        for asset in &m.files {
            assert!(asset.bytes > 0, "asset {} must be non-empty", asset.name);
            assert_eq!(asset.sha256.len(), 64);
            assert!(asset.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            allowed_download_url(&store.asset_url(asset)).unwrap();
        }
        assert!(ModelStore::for_profile(Path::new("/tmp"), "does-not-exist").is_err());
    }

    #[test]
    fn profile_state_transitions_and_corrupt_marker_persistence() {
        let root = tempfile::tempdir().unwrap();
        let store = fixture_store(root.path(), "weights.safetensors", b"SAFE", b"SAFE");
        fs::create_dir_all(&store.directory).unwrap();

        let missing = store.state();
        assert_eq!(
            missing,
            ProfileState::Unprovisioned {
                missing: 1,
                total: 1
            }
        );
        assert!(!missing.is_usable());
        assert!(missing.reason().unwrap().contains("missing"));

        // Wrong size stays unprovisioned.
        fs::write(store.directory.join("weights.safetensors"), b"TOO_LONG").unwrap();
        assert!(!store.state().is_usable());

        // Exact size -> Present.
        fs::write(store.directory.join("weights.safetensors"), b"SAFE").unwrap();
        assert_eq!(store.state(), ProfileState::Present);
        assert!(store.state().is_usable());
        assert!(store.state().reason().is_none());

        // Explicit verification reaches Verified.
        let canceled = AtomicBool::new(false);
        assert_eq!(
            store.verify_state(&canceled).unwrap(),
            ProfileState::Verified
        );
        assert!(!store.directory.join(CORRUPT_MARKER).exists());

        // Corrupt bytes -> verify_state records .corrupt marker that persists across state() calls.
        fs::write(store.directory.join("weights.safetensors"), b"EVIL").unwrap();
        let corrupt = store.verify_state(&canceled).unwrap();
        assert_eq!(corrupt, ProfileState::Corrupt { mismatched: 1 });
        assert!(!corrupt.is_usable());
        assert!(corrupt.reason().unwrap().contains("digest"));
        assert_eq!(store.state(), ProfileState::Corrupt { mismatched: 1 });

        // Fixing bytes + explicit verify clears the .corrupt marker.
        fs::write(store.directory.join("weights.safetensors"), b"SAFE").unwrap();
        assert_eq!(store.state(), ProfileState::Corrupt { mismatched: 1 });
        assert_eq!(
            store.verify_state(&canceled).unwrap(),
            ProfileState::Verified
        );
        assert_eq!(store.state(), ProfileState::Present);
    }

    #[test]
    fn python_asset_tampering_is_detected_even_when_length_matches() {
        let root = tempfile::tempdir().unwrap();
        let original = b"def decode(): return 1\n";
        let store = fixture_store(root.path(), "nemo_mlx/pipeline.py", original, original);
        let target = store.directory.join("nemo_mlx/pipeline.py");
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(&target, original).unwrap();
        assert_eq!(store.state(), ProfileState::Present);

        fs::write(&target, vec![b'x'; original.len()]).unwrap();
        assert_eq!(store.state(), ProfileState::Corrupt { mismatched: 1 });

        fs::write(&target, original).unwrap();
        assert_eq!(store.state(), ProfileState::Present);
    }

    #[test]
    fn url_host_allowlist_accepts_only_approved_https_endpoints() {
        for bad in [
            "http://huggingface.co/model",
            "https://huggingface.co.evil.test/model",
            "https://example.com/model",
            "https://user:secret@huggingface.co/model",
            "https://huggingface.co:8443/model",
            "file:///tmp/model",
        ] {
            assert!(allowed_download_url(bad).is_err(), "must reject {bad}");
        }
        for good in [
            "https://huggingface.co/model",
            "https://us.aws.cdn.hf.co/model?signature=ok",
            "https://cas-bridge.xethub.hf.co/blob",
            "https://cdn-lfs.huggingface.co/blob",
            "https://cdn-lfs-us-1.hf.co/blob",
        ] {
            allowed_download_url(good).unwrap_or_else(|e| panic!("must allow {good}: {e:#}"));
        }
    }

    #[test]
    fn loopback_http_transfer_resumes_partial_and_publishes_read_only() {
        let root = tempfile::tempdir().unwrap();
        let bytes = b"NEMO test safetensors payload";
        let store = fixture_store(root.path(), "ending/head.safetensors", bytes, bytes);
        fs::create_dir_all(&store.directory).unwrap();
        let asset = &store.manifest.files[0];
        let target = store.directory.join(&asset.name);
        let partial = part_path(&target);

        // First transfer truncates after 5 bytes.
        let (url, server) = serve_once(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\nNEMO ",
                bytes.len()
            )
            .into_bytes(),
        );
        let canceled = AtomicBool::new(false);
        assert!(download_asset_from_url(&store.directory, asset, &url, &canceled, 0).is_err());
        server.join().unwrap();
        assert!(!target.exists());
        assert_eq!(fs::read(&partial).unwrap(), &bytes[..5]);
        assert_eq!(store.downloaded_bytes(), 5);

        // Second transfer resumes from byte 5 and publishes atomically as 0444.
        let mut response = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 5-{}/{}\r\nConnection: close\r\n\r\n",
            bytes.len() - 5,
            bytes.len() - 1,
            bytes.len()
        )
        .into_bytes();
        response.extend_from_slice(&bytes[5..]);
        let (url, server) = serve_once(response);
        download_asset_from_url(&store.directory, asset, &url, &canceled, 0).unwrap();
        let req = server.join().unwrap();
        assert!(req.to_lowercase().contains("range: bytes=5-"), "{req}");
        assert_eq!(fs::read(&target).unwrap(), bytes);
        assert!(!partial.exists());
        assert_eq!(
            fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o444
        );
        assert_eq!(store.downloaded_bytes(), bytes.len() as u64);
    }

    #[test]
    fn bad_digest_is_rejected_and_does_not_overwrite_published_file() {
        let root = tempfile::tempdir().unwrap();
        let expected = b"expected weights!";
        let bad_body = b"corrupted payload";
        assert_eq!(expected.len(), bad_body.len());
        let store = fixture_store(root.path(), "model.safetensors", expected, expected);
        fs::create_dir_all(&store.directory).unwrap();
        let asset = &store.manifest.files[0];
        let target = store.directory.join(&asset.name);
        let partial = part_path(&target);
        fs::write(&target, b"old published copy").unwrap();

        let mut response = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            bad_body.len()
        )
        .into_bytes();
        response.extend_from_slice(bad_body);
        let (url, server) = serve_once(response);

        let err =
            download_asset_from_url(&store.directory, asset, &url, &AtomicBool::new(false), 0)
                .unwrap_err();
        server.join().unwrap();
        assert!(format!("{err:#}").contains("Checksum mismatch"), "{err:#}");
        assert_eq!(fs::read(&target).unwrap(), b"old published copy");
        assert!(
            !partial.exists(),
            "bad partial should be removed for fresh retry"
        );
    }

    #[test]
    fn install_lock_is_exclusive_and_released_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let lock_path = root.path().join("install.lock");
        let lock = InstallLock::acquire(&lock_path).unwrap();
        assert!(InstallLock::acquire(&lock_path).is_err());
        drop(lock);
        assert!(InstallLock::acquire(&lock_path).is_ok());
    }
}
