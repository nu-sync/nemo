//! Zero-dependency safetensors reader + 64-byte-aligned binary cache packer.
//!
//! Supports both:
//! 1. Nemo's pre-quantized `w8a8` safetensors cache (pass-through 64B-aligned pack), and
//! 2. Raw HuggingFace `model.safetensors` (BF16), performing exact symmetric per-channel
//!    `int8` quantization, fused QKV/Gate-Up/Cross-KV packing, depthwise conv transpose,
//!    BatchNorm fusion, and RoPE frequency table generation directly in pure Rust.
//!
//! The resulting `.nmw` + `.nmw.json` cache is zero-copy `mmap`ed into Metal unified
//! memory (`newBufferWithBytesNoCopy`) in <2 ms on every subsequent run.

use crate::metal::{Buf, Gpu};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const ALIGN: u64 = 64;
const FORMAT_VERSION: u32 = 1;

const ENC_LAYERS: usize = 48;
const DEC_LAYERS: usize = 8;
const ENC_QUANT_FLOOR: f32 = 1e-8;
const DEC_QUANT_FLOOR: f32 = 1e-12;

const RAW_MODEL_SENTINEL: &str = "encoder.layers.0.feed_forward1.gate_proj.weight";
const PREQUANT_SENTINEL: &str = "e.0.ff1._q_gu_w";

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
    /// Load a 64-byte-aligned weight blob from `safetensors_path`, auto-detecting
    /// whether it is a pre-quantized `w8a8` safetensors file or a raw BF16
    /// `model.safetensors` file, and packing/quantizing once into `.nmw` + `.nmw.json`
    /// if missing or stale.
    pub fn load(gpu: &Gpu, safetensors_path: &Path) -> Result<Self> {
        let src_meta = fs::metadata(safetensors_path)
            .with_context(|| format!("stat {}", safetensors_path.display()))?;
        let source_len = src_meta.len();

        let is_raw = detect_raw_safetensors(safetensors_path)?;
        let (bin_path, idx_path) = if is_raw {
            raw_cache_paths(safetensors_path, source_len)
        } else {
            sibling_cache_paths(safetensors_path)
        };

        let need_pack = !is_cache_valid(&bin_path, &idx_path, source_len);
        if need_pack {
            if is_raw {
                pack_raw_model_to_nmw(safetensors_path, &bin_path, &idx_path, source_len)?;
            } else {
                pack_safetensors(safetensors_path, &bin_path, &idx_path, source_len)?;
            }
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

    /// Load weights directly from a raw HuggingFace `model_dir` containing `model.safetensors`,
    /// quantizing and packing into a cached `.nmw` file on first run.
    pub fn load_from_raw_model(gpu: &Gpu, model_dir: &Path) -> Result<Self> {
        let raw_path = model_dir.join("model.safetensors");
        if !raw_path.is_file() {
            bail!("raw model not found: {}", raw_path.display());
        }
        Self::load(gpu, &raw_path)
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

fn is_cache_valid(bin_path: &Path, idx_path: &Path, source_len: u64) -> bool {
    if !bin_path.is_file() || !idx_path.is_file() {
        return false;
    }
    match fs::read_to_string(idx_path)
        .ok()
        .and_then(|s| serde_json::from_str::<PackedIndex>(&s).ok())
    {
        Some(idx) => idx.version == FORMAT_VERSION && idx.source_len == source_len,
        None => false,
    }
}

fn sibling_cache_paths(safetensors_path: &Path) -> (PathBuf, PathBuf) {
    let mut bin = safetensors_path.as_os_str().to_os_string();
    bin.push(".nmw");
    let mut idx = bin.clone();
    idx.push(".json");
    (PathBuf::from(bin), PathBuf::from(idx))
}

fn idx_path_for_bin(bin_path: &Path) -> PathBuf {
    let mut idx = bin_path.as_os_str().to_os_string();
    idx.push(".json");
    PathBuf::from(idx)
}

/// Resolve the `.nmw` + `.nmw.json` cache paths for a raw `model.safetensors`.
///
/// Priority:
/// 1. `NEMO_METAL_NMW_CACHE` env var if set and non-empty.
/// 2. `~/Library/Caches/Nemo/cohere-v2-quant-cache/native-w8a8-v1-<model_size>.nmw`
///    (if `HOME` is set and the cache directory can be created).
/// 3. Fallback: `<model_dir>/model.safetensors.nmw`.
pub fn raw_cache_paths(raw_safetensors_path: &Path, source_len: u64) -> (PathBuf, PathBuf) {
    if let Ok(override_path) = std::env::var("NEMO_METAL_NMW_CACHE") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            let bin = PathBuf::from(trimmed);
            if let Some(parent) = bin.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            let idx = idx_path_for_bin(&bin);
            return (bin, idx);
        }
    }

    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let cache_dir = PathBuf::from(home)
            .join("Library")
            .join("Caches")
            .join("Nemo")
            .join("cohere-v2-quant-cache");
        if fs::create_dir_all(&cache_dir).is_ok() {
            let bin = cache_dir.join(format!("native-w8a8-v1-{source_len}.nmw"));
            let idx = idx_path_for_bin(&bin);
            return (bin, idx);
        }
    }

    sibling_cache_paths(raw_safetensors_path)
}

#[derive(Deserialize)]
struct RawStEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct SafetensorsReader {
    file: File,
    data_base: u64,
    entries: HashMap<String, RawStEntry>,
}

impl SafetensorsReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hdr_len_bytes = [0u8; 8];
        file.read_exact(&mut hdr_len_bytes)?;
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        if hdr_len > 64 * 1024 * 1024 {
            bail!("safetensors header too large: {hdr_len}");
        }
        let mut hdr_buf = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_buf)?;
        let data_base = 8u64 + hdr_len;

        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)?;
        let mut entries = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let e: RawStEntry = serde_json::from_value(v)
                .with_context(|| format!("parse safetensors entry {k}"))?;
            entries.insert(k, e);
        }
        Ok(Self {
            file,
            data_base,
            entries,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn read_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("missing raw tensor: {name}"))?;
        let nbytes = (e.data_offsets[1] - e.data_offsets[0]) as usize;
        self.file
            .seek(SeekFrom::Start(self.data_base + e.data_offsets[0]))?;
        let mut buf = vec![0u8; nbytes];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

fn detect_raw_safetensors(path: &Path) -> Result<bool> {
    let reader = SafetensorsReader::open(path)?;
    if reader.contains(RAW_MODEL_SENTINEL) {
        Ok(true)
    } else if reader.contains(PREQUANT_SENTINEL) {
        Ok(false)
    } else {
        // Default to pre-quantized pass-through for unknown/minimal test files.
        Ok(false)
    }
}

/// Convert a single IEEE 754 bfloat16 bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert an `f32` to IEEE 754 bfloat16 using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN: quieten and preserve payload top bits
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Symmetric per-channel `int8` quantization of a `[rows, cols]` row-major BF16 weight matrix.
///
/// For each row `n`:
/// - `scale[n] = max(max_k(|wf[n, k]|) / 127.0, floor)`
/// - `q[n, k] = (wf[n, k] / scale[n]).round_ties_even().clamp(-127.0, 127.0) as i8`
pub fn quantize_bf16_rows_i8(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    floor: f32,
) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(
        bf16_bytes.len(),
        rows * cols * 2,
        "bf16 byte length mismatch for [{rows}, {cols}]"
    );
    let mut wq = vec![0u8; rows * cols];
    let mut scales = vec![0.0_f32; rows];

    let quantize_chunk = |row_start: usize, wq_chunk: &mut [u8], scales_chunk: &mut [f32]| {
        let n_rows = scales_chunk.len();
        for local_r in 0..n_rows {
            let r = row_start + local_r;
            let row_bytes = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
            let mut max_abs = 0.0_f32;
            for c in 0..cols {
                let bits = u16::from_le_bytes([row_bytes[c * 2], row_bytes[c * 2 + 1]]);
                let a = bf16_to_f32(bits).abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = (max_abs / 127.0_f32).max(floor);
            scales_chunk[local_r] = scale;
            let out_row = &mut wq_chunk[local_r * cols..(local_r + 1) * cols];
            for c in 0..cols {
                let bits = u16::from_le_bytes([row_bytes[c * 2], row_bytes[c * 2 + 1]]);
                let wf = bf16_to_f32(bits);
                let q = (wf / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                out_row[c] = q as u8;
            }
        }
    };

    // Parallelize across row chunks for large matrices using std::thread::scope.
    let n_threads = if rows * cols >= 262_144 && rows >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    if n_threads <= 1 {
        quantize_chunk(0, &mut wq, &mut scales);
    } else {
        let rows_per_chunk = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut wq_rest = wq.as_mut_slice();
            let mut scales_rest = scales.as_mut_slice();
            let mut row_start = 0usize;
            while row_start < rows {
                let take = rows_per_chunk.min(rows - row_start);
                let (wq_head, wq_tail) = wq_rest.split_at_mut(take * cols);
                let (sc_head, sc_tail) = scales_rest.split_at_mut(take);
                wq_rest = wq_tail;
                scales_rest = sc_tail;
                let start = row_start;
                s.spawn(move || quantize_chunk(start, wq_head, sc_head));
                row_start += take;
            }
        });
    }

    (wq, scales)
}

/// Transpose a `[d, k]` row-major BF16 tensor into `[k, d]` row-major BF16 bytes.
pub fn transpose_bf16_dk_to_kd(dw_bytes: &[u8], d: usize, k: usize) -> Vec<u8> {
    assert_eq!(dw_bytes.len(), d * k * 2);
    let mut out = vec![0u8; d * k * 2];
    for c in 0..d {
        for j in 0..k {
            let src = (c * k + j) * 2;
            let dst = (j * d + c) * 2;
            out[dst] = dw_bytes[src];
            out[dst + 1] = dw_bytes[src + 1];
        }
    }
    out
}

/// Fuse depthwise conv bias and BatchNorm1d parameters into `(bn_scale, bn_bias)` in `f32`:
/// - `scale = bn_w / sqrt(running_var + 1e-5)`
/// - `bias = (bn_b - running_mean * scale) + dw_b * scale`
pub fn fuse_depthwise_bn(
    bn_w_bf16: &[u8],
    bn_b_bf16: &[u8],
    running_mean_bf16: &[u8],
    running_var_bf16: &[u8],
    dw_b_bf16: &[u8],
) -> (Vec<f32>, Vec<f32>) {
    let n = bn_w_bf16.len() / 2;
    assert_eq!(bn_b_bf16.len(), n * 2);
    assert_eq!(running_mean_bf16.len(), n * 2);
    assert_eq!(running_var_bf16.len(), n * 2);
    assert_eq!(dw_b_bf16.len(), n * 2);

    let mut scale = Vec::with_capacity(n);
    let mut bias = Vec::with_capacity(n);
    for i in 0..n {
        let rd = |b: &[u8]| bf16_to_f32(u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]));
        let w = rd(bn_w_bf16);
        let b = rd(bn_b_bf16);
        let m = rd(running_mean_bf16);
        let v = rd(running_var_bf16);
        let db = rd(dw_b_bf16);
        let s = w / (v + 1e-5_f32).sqrt();
        let fused_b = (b - m * s) + db * s;
        scale.push(s);
        bias.push(fused_b);
    }
    (scale, bias)
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn rope_inv_freq(head_dim: usize) -> Vec<f32> {
    let half = head_dim / 2;
    (0..half)
        .map(|j| 10000.0_f32.powf(-2.0 * (j as f32) / (head_dim as f32)))
        .collect()
}

struct NmwWriter {
    writer: BufWriter<File>,
    cur_off: u64,
    tensors: HashMap<String, TensorMeta>,
}

impl NmwWriter {
    fn create(tmp_path: &Path, expected_tensors: usize) -> Result<Self> {
        let out_file =
            File::create(tmp_path).with_context(|| format!("create {}", tmp_path.display()))?;
        Ok(Self {
            writer: BufWriter::with_capacity(4 * 1024 * 1024, out_file),
            cur_off: 0,
            tensors: HashMap::with_capacity(expected_tensors),
        })
    }

    fn write_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: &str,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<()> {
        let zeros = [0u8; ALIGN as usize];
        let pad = (ALIGN - (self.cur_off % ALIGN)) % ALIGN;
        if pad > 0 {
            self.writer.write_all(&zeros[..pad as usize])?;
            self.cur_off += pad;
        }
        let tensor_off = self.cur_off;
        self.writer.write_all(bytes)?;
        let nbytes = bytes.len() as u64;
        self.cur_off += nbytes;
        self.tensors.insert(
            name.into(),
            TensorMeta {
                dtype: dtype.to_owned(),
                shape,
                offset: tensor_off,
                nbytes,
            },
        );
        Ok(())
    }

    fn finish(
        mut self,
        tmp_bin: &Path,
        bin_path: &Path,
        idx_path: &Path,
        source_len: u64,
    ) -> Result<()> {
        let zeros = [0u8; ALIGN as usize];
        let end_pad = (ALIGN - (self.cur_off % ALIGN)) % ALIGN;
        if end_pad > 0 {
            self.writer.write_all(&zeros[..end_pad as usize])?;
        }
        self.writer.flush()?;
        drop(self.writer);

        fs::rename(tmp_bin, bin_path)?;
        let idx = PackedIndex {
            version: FORMAT_VERSION,
            source_len,
            tensors: self.tensors,
        };
        let tmp_idx = PathBuf::from(format!("{}.tmp.{}", idx_path.display(), std::process::id()));
        fs::write(&tmp_idx, serde_json::to_vec(&idx)?)?;
        fs::rename(&tmp_idx, idx_path)?;
        Ok(())
    }
}

/// Quantize and pack a raw HuggingFace `model.safetensors` (BF16) into a 64-byte-aligned
/// `.nmw` + `.nmw.json` cache containing all 1,805 tensors expected by `CohereMetalEngine`.
pub fn pack_raw_model_to_nmw(
    src_path: &Path,
    bin_path: &Path,
    idx_path: &Path,
    source_len: u64,
) -> Result<()> {
    let mut reader = SafetensorsReader::open(src_path)?;
    let tmp_bin = PathBuf::from(format!("{}.tmp.{}", bin_path.display(), std::process::id()));
    let mut out = NmwWriter::create(&tmp_bin, 1805)?;

    // 1. Subsampler & global pass-throughs (BF16, 14 tensors)
    let sub_layers: [(usize, Vec<usize>); 5] = [
        (0, vec![256, 3, 3, 1]),
        (2, vec![256, 3, 3, 1]),
        (3, vec![256, 1, 1, 256]),
        (5, vec![256, 3, 3, 1]),
        (6, vec![256, 1, 1, 256]),
    ];
    for (idx, w_shape) in sub_layers {
        let w = reader.read_bytes(&format!("encoder.pre_encode.conv.{idx}.weight"))?;
        let b = reader.read_bytes(&format!("encoder.pre_encode.conv.{idx}.bias"))?;
        out.write_tensor(
            format!("p.model.encoder.subsampler.layers.{idx}.weight"),
            "BF16",
            w_shape,
            &w,
        )?;
        out.write_tensor(
            format!("p.model.encoder.subsampler.layers.{idx}.bias"),
            "BF16",
            vec![256],
            &b,
        )?;
    }
    {
        let w = reader.read_bytes("encoder.pre_encode.out.weight")?;
        let b = reader.read_bytes("encoder.pre_encode.out.bias")?;
        out.write_tensor(
            "p.model.encoder.subsampler.linear.weight",
            "BF16",
            vec![1280, 4096],
            &w,
        )?;
        out.write_tensor(
            "p.model.encoder.subsampler.linear.bias",
            "BF16",
            vec![1280],
            &b,
        )?;
        let out_norm = reader.read_bytes("encoder.final_norm.weight")?;
        out.write_tensor(
            "p.model.encoder.out_norm.weight",
            "BF16",
            vec![1280],
            &out_norm,
        )?;
        let bridge = reader.read_bytes("transf_decoder._decoder.encoder_bridge.weight")?;
        out.write_tensor(
            "p.model.decoder.proj.weight",
            "BF16",
            vec![1024, 1280],
            &bridge,
        )?;
    }

    // Precompute encoder RoPE inverse frequencies once.
    let enc_rope_bytes = f32_slice_to_le_bytes(&rope_inv_freq(160));

    // 2. 48 Encoder layers (34 tensors per layer = 1,632 tensors)
    for i in 0..ENC_LAYERS {
        for norm in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ] {
            let b = reader.read_bytes(&format!("encoder.layers.{i}.{norm}.weight"))?;
            out.write_tensor(
                format!("p.model.encoder.layers.{i}.{norm}.weight"),
                "BF16",
                vec![1280],
                &b,
            )?;
        }
        for qk in ["q_norm", "k_norm"] {
            let b = reader.read_bytes(&format!("encoder.layers.{i}.self_attn.{qk}.weight"))?;
            out.write_tensor(
                format!("p.model.encoder.layers.{i}.self_attn.{qk}.weight"),
                "BF16",
                vec![160],
                &b,
            )?;
        }

        // FF1 & FF2
        for (short, raw_ff) in [("ff1", "feed_forward1"), ("ff2", "feed_forward2")] {
            let mut gu_w =
                reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.gate_proj.weight"))?;
            let up_w = reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.up_proj.weight"))?;
            gu_w.extend_from_slice(&up_w);
            let (q_gu_w, q_gu_s) = quantize_bf16_rows_i8(&gu_w, 7680, 1280, ENC_QUANT_FLOOR);
            out.write_tensor(
                format!("e.{i}.{short}._q_gu_w"),
                "I8",
                vec![7680, 1280],
                &q_gu_w,
            )?;
            out.write_tensor(
                format!("e.{i}.{short}._q_gu_s"),
                "F32",
                vec![7680],
                &f32_slice_to_le_bytes(&q_gu_s),
            )?;

            let mut gu_b =
                reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.gate_proj.bias"))?;
            let up_b = reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.up_proj.bias"))?;
            gu_b.extend_from_slice(&up_b);
            out.write_tensor(
                format!("e.{i}.{short}._gate_up_b"),
                "BF16",
                vec![7680],
                &gu_b,
            )?;

            let dn_w =
                reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.down_proj.weight"))?;
            let (q_dn_w, q_dn_s) = quantize_bf16_rows_i8(&dn_w, 1280, 3840, ENC_QUANT_FLOOR);
            out.write_tensor(
                format!("e.{i}.{short}._q_dn_w"),
                "I8",
                vec![1280, 3840],
                &q_dn_w,
            )?;
            out.write_tensor(
                format!("e.{i}.{short}._q_dn_s"),
                "F32",
                vec![1280],
                &f32_slice_to_le_bytes(&q_dn_s),
            )?;
            let dn_b = reader.read_bytes(&format!("encoder.layers.{i}.{raw_ff}.down_proj.bias"))?;
            out.write_tensor(format!("e.{i}.{short}._q_dn_b"), "BF16", vec![1280], &dn_b)?;
        }

        // Self-attention
        {
            let mut qkv_w =
                reader.read_bytes(&format!("encoder.layers.{i}.self_attn.linear_q.weight"))?;
            let k_w =
                reader.read_bytes(&format!("encoder.layers.{i}.self_attn.linear_k.weight"))?;
            let v_w =
                reader.read_bytes(&format!("encoder.layers.{i}.self_attn.linear_v.weight"))?;
            qkv_w.extend_from_slice(&k_w);
            qkv_w.extend_from_slice(&v_w);
            let (q_qkv_w, q_qkv_s) = quantize_bf16_rows_i8(&qkv_w, 3840, 1280, ENC_QUANT_FLOOR);
            out.write_tensor(
                format!("e.{i}.attn._q_qkv_w"),
                "I8",
                vec![3840, 1280],
                &q_qkv_w,
            )?;
            out.write_tensor(
                format!("e.{i}.attn._q_qkv_s"),
                "F32",
                vec![3840],
                &f32_slice_to_le_bytes(&q_qkv_s),
            )?;

            let o_w =
                reader.read_bytes(&format!("encoder.layers.{i}.self_attn.linear_out.weight"))?;
            let (q_o_w, q_o_s) = quantize_bf16_rows_i8(&o_w, 1280, 1280, ENC_QUANT_FLOOR);
            out.write_tensor(format!("e.{i}.attn._q_o_w"), "I8", vec![1280, 1280], &q_o_w)?;
            out.write_tensor(
                format!("e.{i}.attn._q_o_s"),
                "F32",
                vec![1280],
                &f32_slice_to_le_bytes(&q_o_s),
            )?;
            let o_b =
                reader.read_bytes(&format!("encoder.layers.{i}.self_attn.linear_out.bias"))?;
            out.write_tensor(format!("e.{i}.attn._q_o_b"), "BF16", vec![1280], &o_b)?;
            out.write_tensor(
                format!("e.{i}.attn._rope_inv_freq"),
                "F32",
                vec![80],
                &enc_rope_bytes,
            )?;
        }

        // Convolution module
        {
            let pw1_w =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.pointwise_conv1.weight"))?;
            let (q_pw1_w, q_pw1_s) = quantize_bf16_rows_i8(&pw1_w, 2560, 1280, ENC_QUANT_FLOOR);
            out.write_tensor(
                format!("e.{i}.conv._q_pw1_w"),
                "I8",
                vec![2560, 1280],
                &q_pw1_w,
            )?;
            out.write_tensor(
                format!("e.{i}.conv._q_pw1_s"),
                "F32",
                vec![2560],
                &f32_slice_to_le_bytes(&q_pw1_s),
            )?;
            let pw1_b =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.pointwise_conv1.bias"))?;
            out.write_tensor(format!("e.{i}.conv._pw1_b"), "BF16", vec![2560], &pw1_b)?;

            let pw2_w =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.pointwise_conv2.weight"))?;
            let (q_pw2_w, q_pw2_s) = quantize_bf16_rows_i8(&pw2_w, 1280, 1280, ENC_QUANT_FLOOR);
            out.write_tensor(
                format!("e.{i}.conv._q_pw2_w"),
                "I8",
                vec![1280, 1280],
                &q_pw2_w,
            )?;
            out.write_tensor(
                format!("e.{i}.conv._q_pw2_s"),
                "F32",
                vec![1280],
                &f32_slice_to_le_bytes(&q_pw2_s),
            )?;
            let pw2_b =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.pointwise_conv2.bias"))?;
            out.write_tensor(format!("e.{i}.conv._pw2_b"), "BF16", vec![1280], &pw2_b)?;

            let dw_w =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.depthwise_conv.weight"))?;
            out.write_tensor(format!("e.{i}.conv._dw_w"), "BF16", vec![1280, 9, 1], &dw_w)?;
            let dw_kd = transpose_bf16_dk_to_kd(&dw_w, 1280, 9);
            out.write_tensor(
                format!("e.{i}.conv._dw_w_kd"),
                "BF16",
                vec![9, 1280],
                &dw_kd,
            )?;

            let bn_w = reader.read_bytes(&format!("encoder.layers.{i}.conv.batch_norm.weight"))?;
            let bn_b = reader.read_bytes(&format!("encoder.layers.{i}.conv.batch_norm.bias"))?;
            let rm =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.batch_norm.running_mean"))?;
            let rv =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.batch_norm.running_var"))?;
            let dw_b =
                reader.read_bytes(&format!("encoder.layers.{i}.conv.depthwise_conv.bias"))?;
            let (bn_scale, bn_bias) = fuse_depthwise_bn(&bn_w, &bn_b, &rm, &rv, &dw_b);
            out.write_tensor(
                format!("e.{i}.conv._bn_scale"),
                "F32",
                vec![1280],
                &f32_slice_to_le_bytes(&bn_scale),
            )?;
            out.write_tensor(
                format!("e.{i}.conv._bn_bias"),
                "F32",
                vec![1280],
                &f32_slice_to_le_bytes(&bn_bias),
            )?;
        }
    }

    // 3. 8 Decoder layers (19 tensors per layer = 152 tensors)
    let mut ck_norm_all = Vec::with_capacity(DEC_LAYERS * 128 * 2);
    let mut cross_k_all = Vec::with_capacity(DEC_LAYERS * 1024 * 1024 * 2);
    let mut cross_v_all = Vec::with_capacity(DEC_LAYERS * 1024 * 1024 * 2);

    for i in 0..DEC_LAYERS {
        let pfx = format!("transf_decoder._decoder.layers.{i}");

        let norm_specs: [(&str, &str, usize); 7] = [
            ("in_norm_w", "self_norm.weight", 1024),
            ("post_norm_w", "cross_norm.weight", 1024),
            ("fin_norm_w", "ffn_norm.weight", 1024),
            ("sq_norm_w", "self_attention.q_norm.weight", 128),
            ("sk_norm_w", "self_attention.k_norm.weight", 128),
            ("cq_norm_w", "cross_attention.q_norm.weight", 128),
            ("ck_norm_w", "cross_attention.k_norm.weight", 128),
        ];
        for (dst_suffix, src_suffix, dim) in norm_specs {
            let b = reader.read_bytes(&format!("{pfx}.{src_suffix}"))?;
            if dst_suffix == "ck_norm_w" {
                ck_norm_all.extend_from_slice(&b);
            }
            out.write_tensor(format!("d.layers.{i}.{dst_suffix}"), "BF16", vec![dim], &b)?;
        }

        // Self-attention QKV (1024 + 512 + 512 = 2048 x 1024)
        {
            let mut qkv_w = reader.read_bytes(&format!("{pfx}.self_attention.q_proj.weight"))?;
            let k_w = reader.read_bytes(&format!("{pfx}.self_attention.k_proj.weight"))?;
            let v_w = reader.read_bytes(&format!("{pfx}.self_attention.v_proj.weight"))?;
            qkv_w.extend_from_slice(&k_w);
            qkv_w.extend_from_slice(&v_w);
            let (wq, scales) = quantize_bf16_rows_i8(&qkv_w, 2048, 1024, DEC_QUANT_FLOOR);
            out.write_tensor(
                format!("d.layers.{i}.qkv_proj.wq"),
                "I8",
                vec![2048, 1024],
                &wq,
            )?;
            out.write_tensor(
                format!("d.layers.{i}.qkv_proj.scales"),
                "F32",
                vec![2048],
                &f32_slice_to_le_bytes(&scales),
            )?;
        }

        // Single-matrix quantized projections
        let proj_specs: [(&str, &str, usize, usize); 4] = [
            ("so_proj", "self_attention.o_proj.weight", 1024, 1024),
            ("cq_proj", "cross_attention.q_proj.weight", 1024, 1024),
            ("co_proj", "cross_attention.o_proj.weight", 1024, 1024),
            ("down_proj", "ffn.down_proj.weight", 1024, 3072),
        ];
        for (dst_name, src_suffix, rows, cols) in proj_specs {
            let w = reader.read_bytes(&format!("{pfx}.{src_suffix}"))?;
            let (wq, scales) = quantize_bf16_rows_i8(&w, rows, cols, DEC_QUANT_FLOOR);
            out.write_tensor(
                format!("d.layers.{i}.{dst_name}.wq"),
                "I8",
                vec![rows, cols],
                &wq,
            )?;
            out.write_tensor(
                format!("d.layers.{i}.{dst_name}.scales"),
                "F32",
                vec![rows],
                &f32_slice_to_le_bytes(&scales),
            )?;
        }

        // FFN gate_up (3072 + 3072 = 6144 x 1024)
        {
            let mut gu_w = reader.read_bytes(&format!("{pfx}.ffn.gate_proj.weight"))?;
            let up_w = reader.read_bytes(&format!("{pfx}.ffn.up_proj.weight"))?;
            gu_w.extend_from_slice(&up_w);
            let (wq, scales) = quantize_bf16_rows_i8(&gu_w, 6144, 1024, DEC_QUANT_FLOOR);
            out.write_tensor(
                format!("d.layers.{i}.gate_up.wq"),
                "I8",
                vec![6144, 1024],
                &wq,
            )?;
            out.write_tensor(
                format!("d.layers.{i}.gate_up.scales"),
                "F32",
                vec![6144],
                &f32_slice_to_le_bytes(&scales),
            )?;
        }

        // Accumulate cross-attention K and V for global mega-projection
        cross_k_all.extend_from_slice(
            &reader.read_bytes(&format!("{pfx}.cross_attention.k_proj.weight"))?,
        );
        cross_v_all.extend_from_slice(
            &reader.read_bytes(&format!("{pfx}.cross_attention.v_proj.weight"))?,
        );
    }

    // 4. Global decoder tensors (7 tensors)
    out.write_tensor(
        "d.ck_norm_w_all",
        "BF16",
        vec![DEC_LAYERS, 128],
        &ck_norm_all,
    )?;
    {
        cross_k_all.extend_from_slice(&cross_v_all);
        drop(cross_v_all);
        let (wq, scales) = quantize_bf16_rows_i8(&cross_k_all, 16384, 1024, DEC_QUANT_FLOOR);
        out.write_tensor("d.cross_kv_mega.wq", "I8", vec![16384, 1024], &wq)?;
        out.write_tensor(
            "d.cross_kv_mega.scales",
            "F32",
            vec![16384],
            &f32_slice_to_le_bytes(&scales),
        )?;
    }
    {
        let emb_w =
            reader.read_bytes("transf_decoder._decoder.embedding.token_embedding.weight")?;
        let (wq, scales) = quantize_bf16_rows_i8(&emb_w, 16384, 1024, DEC_QUANT_FLOOR);
        out.write_tensor("d.embed_tokens.linear.wq", "I8", vec![16384, 1024], &wq)?;
        out.write_tensor(
            "d.embed_tokens.linear.scales",
            "F32",
            vec![16384],
            &f32_slice_to_le_bytes(&scales),
        )?;
    }
    {
        let norm_w = reader.read_bytes("transf_decoder._decoder.final_norm.weight")?;
        out.write_tensor("d.norm_w", "BF16", vec![1024], &norm_w)?;
        let dec_rope = f32_slice_to_le_bytes(&rope_inv_freq(128));
        out.write_tensor("d.rope_inv_freq", "F32", vec![64], &dec_rope)?;
    }

    out.finish(&tmp_bin, bin_path, idx_path, source_len)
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

    let tmp_bin = PathBuf::from(format!("{}.tmp.{}", bin_path.display(), std::process::id()));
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
    let tmp_idx = PathBuf::from(format!("{}.tmp.{}", idx_path.display(), std::process::id()));
    fs::write(&tmp_idx, serde_json::to_vec(&idx)?)?;
    fs::rename(&tmp_idx, idx_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn bf16_roundtrip_and_rne() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 127.0, -3.5, 1e-6] {
            let b = f32_to_bf16(v);
            let rt = bf16_to_f32(b);
            assert!(
                (rt - v).abs() <= v.abs() * 0.01 + 1e-7,
                "v={v} rt={rt} bits={b:#06x}"
            );
        }
        // Exact tie-to-even check: 1.0 + 2^-8 (midpoint between 1.0 and 1.0 + 2^-7) rounds to even (1.0)
        let mid_even = f32::from_bits(0x3F80_8000);
        assert_eq!(f32_to_bf16(mid_even), 0x3F80);
        // 1.0 + 2^-7 + 2^-8 (midpoint between odd 0x3F81 and even 0x3F82) rounds to even (0x3F82)
        let mid_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16(mid_odd), 0x3F82);
    }

    #[test]
    fn quantize_bf16_rows_ties_to_even_and_floor() {
        // Row 0: max = 127.0 => scale = 1.0.
        // Values: 0.5 -> 0 (even), 1.5 -> 2 (even), 2.5 -> 2 (even), -1.5 -> -2 (even), 127.0 -> 127
        // Row 1: all zeros => scale = floor (1e-8), all q = 0.
        let vals = [0.5_f32, 1.5, 2.5, -1.5, 127.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let bf16 = f32s_to_bf16_bytes(&vals);
        let (wq, scales) = quantize_bf16_rows_i8(&bf16, 2, 5, ENC_QUANT_FLOOR);

        assert_eq!(scales[0], 1.0);
        assert_eq!(scales[1], ENC_QUANT_FLOOR);
        let q0: Vec<i8> = wq[..5].iter().map(|&b| b as i8).collect();
        assert_eq!(q0, vec![0, 2, 2, -2, 127]);
        let q1: Vec<i8> = wq[5..10].iter().map(|&b| b as i8).collect();
        assert_eq!(q1, vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn dw_transpose_dk_to_kd() {
        // [D=3, K=2]:
        // d=0: [1, 2]
        // d=1: [3, 4]
        // d=2: [5, 6]
        // Transposed [K=2, D=3]:
        // k=0: [1, 3, 5]
        // k=1: [2, 4, 6]
        let raw = f32s_to_bf16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let trans = transpose_bf16_dk_to_kd(&raw, 3, 2);
        let out: Vec<f32> = trans
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(out, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn bn_fusion_matches_formula() {
        let bn_w = f32s_to_bf16_bytes(&[2.0, -0.5]);
        let bn_b = f32s_to_bf16_bytes(&[0.25, 1.0]);
        let rm = f32s_to_bf16_bytes(&[0.5, -1.0]);
        let rv = f32s_to_bf16_bytes(&[4.0, 9.0]);
        let dw_b = f32s_to_bf16_bytes(&[0.75, 0.5]);

        let (scale, bias) = fuse_depthwise_bn(&bn_w, &bn_b, &rm, &rv, &dw_b);
        let exp_s0 = 2.0_f32 / (4.0_f32 + 1e-5_f32).sqrt();
        let exp_b0 = (0.25_f32 - 0.5_f32 * exp_s0) + 0.75_f32 * exp_s0;
        let exp_s1 = -0.5_f32 / (9.0_f32 + 1e-5_f32).sqrt();
        let exp_b1 = (1.0_f32 + exp_s1) + 0.5_f32 * exp_s1;

        assert!((scale[0] - exp_s0).abs() < 1e-6);
        assert!((bias[0] - exp_b0).abs() < 1e-6);
        assert!((scale[1] - exp_s1).abs() < 1e-6);
        assert!((bias[1] - exp_b1).abs() < 1e-6);
    }

    #[test]
    fn rope_inv_freq_endpoints() {
        let enc = rope_inv_freq(160);
        assert_eq!(enc.len(), 80);
        assert!((enc[0] - 1.0).abs() < 1e-7);
        assert!((enc[79] - 10000.0_f32.powf(-158.0 / 160.0)).abs() < 1e-7);

        let dec = rope_inv_freq(128);
        assert_eq!(dec.len(), 64);
        assert!((dec[0] - 1.0).abs() < 1e-7);
    }
}
