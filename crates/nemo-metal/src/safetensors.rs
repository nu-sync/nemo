//! Zero-dependency safetensors reader + 64-byte-aligned binary cache packer.
//!
//! Converts Nemo's pre-quantized `w8a8` safetensors cache into a 64-byte-aligned
//! binary blob + JSON index once, then zero-copy `mmap`s it directly into Metal
//! unified memory (`newBufferWithBytesNoCopy`) in <2 ms on every subsequent run.

use crate::metal::{Buf, Gpu};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const ALIGN: u64 = 64;
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct PackedIndex {
    version: u32,
    source_len: u64,
    tensors: HashMap<String, TensorMeta>,
}

pub struct PackedWeights {
    pub buf: Buf,
    pub tensors: HashMap<String, TensorMeta>,
}

impl PackedWeights {
    /// Load a 64-byte-aligned weight blob from `safetensors_path`, packing once into
    /// a sibling `.nmw` + `.nmw.json` cache file if missing or stale.
    pub fn load(gpu: &Gpu, safetensors_path: &Path) -> Result<Self> {
        let src_meta = fs::metadata(safetensors_path)
            .with_context(|| format!("stat {}", safetensors_path.display()))?;
        let source_len = src_meta.len();

        let (bin_path, idx_path) = cache_paths(safetensors_path);
        let need_pack = if bin_path.is_file() && idx_path.is_file() {
            match fs::read_to_string(&idx_path)
                .ok()
                .and_then(|s| serde_json::from_str::<PackedIndex>(&s).ok())
            {
                Some(idx) => idx.version != FORMAT_VERSION || idx.source_len != source_len,
                None => true,
            }
        } else {
            true
        };

        if need_pack {
            pack_safetensors(safetensors_path, &bin_path, &idx_path, source_len)?;
        }

        let idx_str = fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let idx: PackedIndex = serde_json::from_str(&idx_str)?;
        let buf = gpu.map_file(&bin_path)?;
        Ok(Self {
            buf,
            tensors: idx.tensors,
        })
    }

    pub fn offset(&self, name: &str) -> Result<u64> {
        self.tensors
            .get(name)
            .map(|t| t.offset)
            .with_context(|| format!("missing tensor: {name}"))
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor: {name}"))
    }
}

fn cache_paths(safetensors_path: &Path) -> (PathBuf, PathBuf) {
    let mut bin = safetensors_path.as_os_str().to_os_string();
    bin.push(".nmw");
    let mut idx = bin.clone();
    idx.push(".json");
    (PathBuf::from(bin), PathBuf::from(idx))
}

#[derive(Deserialize)]
struct RawStEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn pack_safetensors(
    src_path: &Path,
    bin_path: &Path,
    idx_path: &Path,
    source_len: u64,
) -> Result<()> {
    let mut f = File::open(src_path).with_context(|| format!("open {}", src_path.display()))?;
    let mut hdr_len_bytes = [0u8; 8];
    f.read_exact(&mut hdr_len_bytes)?;
    let hdr_len = u64::from_le_bytes(hdr_len_bytes);
    if hdr_len > 64 * 1024 * 1024 {
        bail!("safetensors header too large: {hdr_len}");
    }
    let mut hdr_buf = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_buf)?;
    let data_base = 8u64 + hdr_len;

    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)?;
    let mut entries: Vec<(String, RawStEntry)> = Vec::with_capacity(raw_map.len());
    for (k, v) in raw_map {
        if k == "__metadata__" {
            continue;
        }
        let e: RawStEntry =
            serde_json::from_value(v).with_context(|| format!("parse safetensors entry {k}"))?;
        entries.push((k, e));
    }
    // Sort by source offset for sequential disk reads.
    entries.sort_by_key(|(_, e)| e.data_offsets[0]);

    let tmp_bin = bin_path.with_extension("nmw.tmp");
    let out_file = File::create(&tmp_bin)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    let mut copy_buf = vec![0u8; 4 * 1024 * 1024];
    let zeros = [0u8; ALIGN as usize];

    let mut cur_off = 0u64;
    let mut packed_tensors = HashMap::with_capacity(entries.len());

    for (name, e) in entries {
        let nbytes = e.data_offsets[1] - e.data_offsets[0];
        let pad = (ALIGN - (cur_off % ALIGN)) % ALIGN;
        if pad > 0 {
            writer.write_all(&zeros[..pad as usize])?;
            cur_off += pad;
        }
        let tensor_off = cur_off;
        f.seek(SeekFrom::Start(data_base + e.data_offsets[0]))?;
        let mut rem = nbytes as usize;
        while rem > 0 {
            let chunk = rem.min(copy_buf.len());
            f.read_exact(&mut copy_buf[..chunk])?;
            writer.write_all(&copy_buf[..chunk])?;
            rem -= chunk;
        }
        cur_off += nbytes;
        packed_tensors.insert(
            name,
            TensorMeta {
                dtype: e.dtype,
                shape: e.shape,
                offset: tensor_off,
                nbytes,
            },
        );
    }
    // Pad file end to 64B boundary.
    let end_pad = (ALIGN - (cur_off % ALIGN)) % ALIGN;
    if end_pad > 0 {
        writer.write_all(&zeros[..end_pad as usize])?;
    }
    writer.flush()?;
    drop(writer);

    fs::rename(&tmp_bin, bin_path)?;
    let idx = PackedIndex {
        version: FORMAT_VERSION,
        source_len,
        tensors: packed_tensors,
    };
    let tmp_idx = idx_path.with_extension("json.tmp");
    fs::write(&tmp_idx, serde_json::to_vec(&idx)?)?;
    fs::rename(&tmp_idx, idx_path)?;
    Ok(())
}
