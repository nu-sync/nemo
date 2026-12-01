//! Token operations for the pinned Nemotron checkpoint.

use crate::{WIDTH, detokenize::Detokenizer};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, c_char},
    fs::{File, Metadata},
    io::{Read, Seek, SeekFrom},
    os::unix::fs::{FileExt, MetadataExt},
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr, slice,
};

const VOCABULARY: u32 = 131_072;
const ROW_BYTES: usize = WIDTH * 2;
const TABLE_BYTES: u64 = VOCABULARY as u64 * ROW_BYTES as u64;
const MAX_DRAFT: usize = 512;
const TABLE_SHA256: &str = "23cfea34d0e9b93a1699a7e0dbb54e00ab89ee51c86b43f19df81967e2fd6ead";

#[derive(PartialEq, Eq)]
struct FileStamp {
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl From<Metadata> for FileStamp {
    fn from(metadata: Metadata) -> Self {
        Self {
            size: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }
}

struct EmbeddingTable {
    file: File,
    offset: u64,
    stamp: FileStamp,
}

impl EmbeddingTable {
    fn open(model: &Path) -> Option<Self> {
        let mut file = File::open(model.join("model-00001-of-00002.safetensors")).ok()?;
        let metadata = file.metadata().ok()?;
        if !metadata.is_file() {
            return None;
        }
        let stamp = metadata.into();
        let mut size = [0; 8];
        file.read_exact(&mut size).ok()?;
        let size = u64::from_le_bytes(size);
        if !(1..=8 * 1024 * 1024).contains(&size) {
            return None;
        }
        let mut header = vec![0; size as usize];
        file.read_exact(&mut header).ok()?;
        let header: Value = serde_json::from_slice(&header).ok()?;
        let weight = header.get("backbone.embeddings.weight")?;
        let [rows, width] = weight.get("shape")?.as_array()?.as_slice() else {
            return None;
        };
        if weight.get("dtype")?.as_str()? != "BF16"
            || rows.as_u64()? != VOCABULARY as u64
            || width.as_u64()? != WIDTH as u64
        {
            return None;
        }
        let [start, end] = weight.get("data_offsets")?.as_array()?.as_slice() else {
            return None;
        };
        let (start, end) = (start.as_u64()?, end.as_u64()?);
        let offset = (8 + size).checked_add(start)?;
        let table = Self {
            file,
            offset,
            stamp,
        };
        if end.checked_sub(start)? != TABLE_BYTES
            || offset.checked_add(TABLE_BYTES)? > table.stamp.size
        {
            return None;
        }
        let mut file = &table.file;
        file.seek(SeekFrom::Start(offset)).ok()?;
        let mut sha = Sha256::new();
        let mut block = vec![0; 1024 * 1024];
        let mut remaining = TABLE_BYTES;
        while remaining != 0 {
            let len = remaining.min(block.len() as u64) as usize;
            file.read_exact(&mut block[..len]).ok()?;
            sha.update(&block[..len]);
            remaining -= len as u64;
        }
        (crate::digest_matches_hex(&sha.finalize(), TABLE_SHA256) && table.unchanged())
            .then_some(table)
    }

    fn unchanged(&self) -> bool {
        self.file
            .metadata()
            .is_ok_and(|metadata| self.stamp == metadata.into())
    }

    fn gather(&self, ids: &[u32], output: &mut [u8]) -> Option<()> {
        if ids.iter().any(|&id| id >= VOCABULARY) || !self.unchanged() {
            return None;
        }
        for (&id, row) in ids.iter().zip(output.chunks_exact_mut(ROW_BYTES)) {
            self.file
                .read_exact_at(row, self.offset + u64::from(id) * ROW_BYTES as u64)
                .ok()?;
        }
        self.unchanged().then_some(())
    }
}

pub struct TokenRuntime {
    embeddings: EmbeddingTable,
    decoder: Detokenizer,
    text: String,
}

#[repr(C)]
pub struct TokenText {
    bytes: *const u8,
    len: usize,
}

/// # Safety
///
/// The model path must be a valid C string. The returned handle belongs to one
/// thread and must be closed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_tokens_open(model: *const c_char) -> *mut TokenRuntime {
    if model.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let model = Path::new(unsafe { CStr::from_ptr(model) }.to_str().ok()?);
        let decoder = Detokenizer::open(model)?;
        let embeddings = EmbeddingTable::open(model)?;
        Some(Box::into_raw(Box::new(TokenRuntime {
            embeddings,
            decoder,
            text: String::new(),
        })))
    })
    .ok()
    .flatten()
    .unwrap_or(ptr::null_mut())
}

/// # Safety
///
/// The handle must be null or owned by the caller and no longer in use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_tokens_close(handle: *mut TokenRuntime) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
///
/// `ids` and `output` must refer to nonoverlapping readable and writable
/// buffers with the supplied bounds. The handle must be open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_tokens_embed(
    handle: *const TokenRuntime,
    ids: *const u32,
    count: usize,
    output: *mut u8,
    capacity: usize,
) -> i32 {
    if handle.is_null()
        || ids.is_null()
        || output.is_null()
        || count > MAX_DRAFT
        || capacity != count * ROW_BYTES
    {
        return 1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ids = unsafe { slice::from_raw_parts(ids, count) };
        let output = unsafe { slice::from_raw_parts_mut(output, capacity) };
        unsafe { &*handle }.embeddings.gather(ids, output)
    }))
    .ok()
    .flatten()
    .map_or(1, |()| 0)
}

/// # Safety
///
/// The handle must be open and exclusively borrowed. `ids` must contain
/// `count` readable, aligned token IDs and `output` must be writable.
/// The returned bytes are borrowed until the next decode or close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_mlx_tokens_decode(
    handle: *mut TokenRuntime,
    ids: *const u32,
    count: usize,
    output: *mut TokenText,
) -> i32 {
    if handle.is_null()
        || ids.is_null()
        || output.is_null()
        || count > isize::MAX as usize / size_of::<u32>()
    {
        return 1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let runtime = unsafe { &mut *handle };
        let ids = unsafe { slice::from_raw_parts(ids, count) };
        runtime.text = runtime.decoder.decode(ids)?;
        unsafe {
            output.write(TokenText {
                bytes: runtime.text.as_ptr(),
                len: runtime.text.len(),
            })
        };
        Some(())
    }))
    .ok()
    .flatten()
    .map_or(1, |()| 0)
}
