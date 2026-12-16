//! Frozen 5-message binary Unix domain socket wire protocol between Nemo and `nemo-engine`.
//!
//! Frame layout (16-byte little-endian header + `payload_len` bytes):
//!   [0..4]   magic       = b"NTM2"
//!   [4]      op          = Op discriminant
//!   [5]      flags       = bitflags (bit 0 = WANT_DRAFT, bit 1 = CLEAN_MODE)
//!   [6..8]   reserved    = 0
//!   [8..12]  session_id  = u32 monotonic recording session id
//!   [12..16] payload_len = u32 byte count following header

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::io::{self, IoSlice, Read, Write};

pub const MAGIC: [u8; 4] = *b"NTM2";
pub const HEADER_LEN: usize = 16;
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024; // 64 MiB safety cap (1,000 s @ 16 kHz f32)

pub const FLAG_WANT_DRAFT: u8 = 1 << 0;
pub const FLAG_CLEAN_MODE: u8 = 1 << 1;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// App -> Engine: [u64 sample_offset][raw f32 LE 16 kHz mono samples]
    Audio16k = 0x01,
    /// App -> Engine: [u64 total_samples][u32 crc32][raw f32 LE unsent tail samples]
    StopTail = 0x02,
    /// App -> Engine: empty payload
    Cancel = 0x03,
    /// Engine -> App: [u32 revision][utf-8 draft text]
    DraftEvent = 0x04,
    /// Engine -> App: [u32 text_len][utf-8 text][FinalMetrics binary struct (48 bytes)]
    FinalText = 0x05,
    /// Engine -> App: empty payload — streamed buffer mismatched; app must send FullAudio
    NeedFull = 0x06,
    /// App -> Engine: [u64 total_samples][u32 crc32][raw f32 LE full 16 kHz recording]
    FullAudio = 0x07,
    /// Engine -> App: empty payload acknowledgement (e.g. Cancel, Unload, Ping)
    Ack = 0x08,
    /// Engine -> App: [utf-8 error message]
    Error = 0x09,
    /// App -> Engine: empty payload — request graceful unload/shutdown
    Unload = 0x0A,
    /// App -> Engine: empty payload — liveness ping
    Ping = 0x0B,
}

impl Op {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0x01 => Ok(Self::Audio16k),
            0x02 => Ok(Self::StopTail),
            0x03 => Ok(Self::Cancel),
            0x04 => Ok(Self::DraftEvent),
            0x05 => Ok(Self::FinalText),
            0x06 => Ok(Self::NeedFull),
            0x07 => Ok(Self::FullAudio),
            0x08 => Ok(Self::Ack),
            0x09 => Ok(Self::Error),
            0x0A => Ok(Self::Unload),
            0x0B => Ok(Self::Ping),
            other => bail!("unknown protocol op 0x{other:02x}"),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Whole = 0,
    CtcSpan = 1,
    Speaker = 2,
    Score = 3,
}

impl Decision {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::CtcSpan,
            2 => Self::Speaker,
            3 => Self::Score,
            _ => Self::Whole,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::CtcSpan => "ctc_span",
            Self::Speaker => "speaker",
            Self::Score => "score",
        }
    }
}

/// Fixed 48-byte little-endian stage telemetry appended to every `FinalText` reply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FinalMetrics {
    pub encode_ms: f32,
    pub ctc_ms: f32,
    pub score_ms: f32,
    pub pending_ms: f32,
    pub total_engine_ms: f32,
    pub preview_work_ms: f32,
    pub phys_footprint_mb: f32,
    pub pulse_updates: u32,
    pub commit_updates: u32,
    pub decision_code: u8,
    pub streamed: u8,
    /// Why the last draft was or was not the final text. See [`FinalMetrics::draft_reuse`].
    pub reuse_code: u8,
    /// How far a sound was over the limit at Stop, in steps of 0.5 dB.
    pub over_limit_half_db: u8,
    pub output_tokens: u32,
    pub total_samples_16k: u32,
}

impl FinalMetrics {
    pub const WIRE_LEN: usize = 48;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut buf = [0u8; Self::WIRE_LEN];
        buf[0..4].copy_from_slice(&self.encode_ms.to_le_bytes());
        buf[4..8].copy_from_slice(&self.ctc_ms.to_le_bytes());
        buf[8..12].copy_from_slice(&self.score_ms.to_le_bytes());
        buf[12..16].copy_from_slice(&self.pending_ms.to_le_bytes());
        buf[16..20].copy_from_slice(&self.total_engine_ms.to_le_bytes());
        buf[20..24].copy_from_slice(&self.preview_work_ms.to_le_bytes());
        buf[24..28].copy_from_slice(&self.phys_footprint_mb.to_le_bytes());
        buf[28..32].copy_from_slice(&self.pulse_updates.to_le_bytes());
        buf[32..36].copy_from_slice(&self.commit_updates.to_le_bytes());
        buf[36] = self.decision_code;
        buf[37] = self.streamed;
        buf[38] = self.reuse_code;
        buf[39] = self.over_limit_half_db;
        buf[40..44].copy_from_slice(&self.output_tokens.to_le_bytes());
        buf[44..48].copy_from_slice(&self.total_samples_16k.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == Self::WIRE_LEN,
            "expected {} bytes for FinalMetrics, got {}",
            Self::WIRE_LEN,
            bytes.len()
        );
        let f = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let u = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        Ok(Self {
            encode_ms: f(0),
            ctc_ms: f(4),
            score_ms: f(8),
            pending_ms: f(12),
            total_engine_ms: f(16),
            preview_work_ms: f(20),
            phys_footprint_mb: f(24),
            pulse_updates: u(28),
            commit_updates: u(32),
            decision_code: bytes[36],
            streamed: bytes[37],
            reuse_code: bytes[38],
            over_limit_half_db: bytes[39],
            output_tokens: u(40),
            total_samples_16k: u(44),
        })
    }

    pub fn decision(&self) -> Decision {
        Decision::from_u8(self.decision_code)
    }

    /// The name of `Reuse` in `engine/nemo_engine/protocol.py`. Engines before it send 0.
    pub fn draft_reuse(&self) -> &'static str {
        match self.reuse_code {
            1 => "reused",
            2 => "no_draft",
            3 => "mode_changed",
            4 => "other_chunk",
            5 => "unfinished_text",
            6 => "not_settled",
            7 => "expired",
            8 => "short_pause",
            9 => "sound_after_draft",
            10 => "sound_at_stop",
            11 => "room_unknown",
            12 => "silence",
            13 => "full_audio",
            14 => "level",
            15 => "unwritten_sound",
            _ => "unknown",
        }
    }

    /// How far the loudest sound was over the limit, if a sound kept Stop from being instant.
    pub fn sound_over_limit_db(&self) -> Option<f32> {
        matches!(self.reuse_code, 6 | 9 | 10).then(|| f32::from(self.over_limit_half_db) / 2.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub op: Op,
    pub flags: u8,
    pub session_id: u32,
    pub payload: Vec<u8>,
}

/// Borrowed view of an incoming frame backed by [`FrameReader`]'s reusable payload buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRef<'a> {
    pub op: Op,
    pub flags: u8,
    pub session_id: u32,
    pub payload: &'a [u8],
}

#[inline]
fn build_header(
    op: Op,
    flags: u8,
    session_id: u32,
    payload_len: usize,
) -> Result<[u8; HEADER_LEN]> {
    ensure!(
        payload_len <= MAX_PAYLOAD_LEN,
        "payload length {payload_len} exceeds cap {MAX_PAYLOAD_LEN}"
    );
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4] = op as u8;
    header[5] = flags;
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..12].copy_from_slice(&session_id.to_le_bytes());
    header[12..16].copy_from_slice(&(payload_len as u32).to_le_bytes());
    Ok(header)
}

#[cfg(target_endian = "little")]
#[inline]
fn f32_slice_as_le_bytes(samples: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no uninitialized padding bytes, and on little-endian platforms
    // its byte layout matches `f32::to_le_bytes()` identically.
    unsafe {
        std::slice::from_raw_parts(
            samples.as_ptr().cast::<u8>(),
            std::mem::size_of_val(samples),
        )
    }
}

fn write_all_vectored<W: Write>(writer: &mut W, mut bufs: &mut [IoSlice<'_>]) -> io::Result<()> {
    // Cap per-call iovec slice count well below macOS `IOV_MAX` (1024).
    const MAX_IOV_BATCH: usize = 64;
    IoSlice::advance_slices(&mut bufs, 0);
    while !bufs.is_empty() {
        let batch = bufs.len().min(MAX_IOV_BATCH);
        match writer.write_vectored(&bufs[..batch]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole vectored frame",
                ));
            }
            Ok(n) => IoSlice::advance_slices(&mut bufs, n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

pub fn write_frame<W: Write>(
    writer: &mut W,
    op: Op,
    flags: u8,
    session_id: u32,
    payload: &[u8],
) -> Result<()> {
    let header = build_header(op, flags, session_id, payload.len())?;
    if payload.is_empty() {
        writer.write_all(&header).context("write frame header")?;
    } else {
        let mut slices = [IoSlice::new(&header), IoSlice::new(payload)];
        write_all_vectored(writer, &mut slices).context("write frame")?;
    }
    Ok(())
}

/// Write an `Op::Audio16k` frame directly from `f32` sample slices with zero copy and
/// a single vectored `writev(2)` syscall on little-endian targets.
pub fn write_audio_chunk_slices_frame<W: Write>(
    writer: &mut W,
    flags: u8,
    session_id: u32,
    sample_offset: u64,
    sample_slices: &[&[f32]],
) -> Result<()> {
    let sample_bytes: usize = sample_slices
        .iter()
        .map(|s| std::mem::size_of_val(*s))
        .sum();
    let payload_len = 8 + sample_bytes;
    let header = build_header(Op::Audio16k, flags, session_id, payload_len)?;
    let offset_bytes = sample_offset.to_le_bytes();

    #[cfg(target_endian = "little")]
    {
        // Fast stack path for typical <= 8 slices (zero heap allocation).
        if sample_slices.len() <= 8 {
            let mut slices = [IoSlice::new(&[]); 10];
            slices[0] = IoSlice::new(&header);
            slices[1] = IoSlice::new(&offset_bytes);
            for (i, s) in sample_slices.iter().enumerate() {
                slices[2 + i] = IoSlice::new(f32_slice_as_le_bytes(s));
            }
            write_all_vectored(writer, &mut slices[..2 + sample_slices.len()])
                .context("write Audio16k frame")?;
        } else {
            let mut slices = Vec::with_capacity(2 + sample_slices.len());
            slices.push(IoSlice::new(&header));
            slices.push(IoSlice::new(&offset_bytes));
            for s in sample_slices {
                slices.push(IoSlice::new(f32_slice_as_le_bytes(s)));
            }
            write_all_vectored(writer, &mut slices).context("write Audio16k frame")?;
        }
        Ok(())
    }

    #[cfg(not(target_endian = "little"))]
    {
        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&offset_bytes);
        for slice in sample_slices {
            for &s in *slice {
                payload.extend_from_slice(&s.to_le_bytes());
            }
        }
        write_frame(writer, Op::Audio16k, flags, session_id, &payload)
    }
}

/// Write a single `Op::Audio16k` frame directly from `samples_f32` (zero-copy vectored write).
pub fn write_audio_chunk_frame<W: Write>(
    writer: &mut W,
    flags: u8,
    session_id: u32,
    sample_offset: u64,
    samples_f32: &[f32],
) -> Result<()> {
    write_audio_chunk_slices_frame(writer, flags, session_id, sample_offset, &[samples_f32])
}

/// Write an `Op::StopTail` or `Op::FullAudio` frame directly from one or more `f32` slices
/// with zero intermediate copy and a single vectored `writev(2)` syscall on little-endian targets.
pub fn write_stop_tail_slices_frame<W: Write>(
    writer: &mut W,
    op: Op,
    flags: u8,
    session_id: u32,
    total_samples: u64,
    crc: u32,
    sample_slices: &[&[f32]],
) -> Result<()> {
    let sample_bytes: usize = sample_slices
        .iter()
        .map(|s| std::mem::size_of_val(*s))
        .sum();
    let payload_len = 12 + sample_bytes;
    let header = build_header(op, flags, session_id, payload_len)?;
    let mut meta = [0u8; 12];
    meta[0..8].copy_from_slice(&total_samples.to_le_bytes());
    meta[8..12].copy_from_slice(&crc.to_le_bytes());

    #[cfg(target_endian = "little")]
    {
        if sample_slices.len() <= 8 {
            let mut slices = [IoSlice::new(&[]); 10];
            slices[0] = IoSlice::new(&header);
            slices[1] = IoSlice::new(&meta);
            for (i, s) in sample_slices.iter().enumerate() {
                slices[2 + i] = IoSlice::new(f32_slice_as_le_bytes(s));
            }
            write_all_vectored(writer, &mut slices[..2 + sample_slices.len()])
                .context("write StopTail/FullAudio frame")?;
        } else {
            let mut slices = Vec::with_capacity(2 + sample_slices.len());
            slices.push(IoSlice::new(&header));
            slices.push(IoSlice::new(&meta));
            for s in sample_slices {
                slices.push(IoSlice::new(f32_slice_as_le_bytes(s)));
            }
            write_all_vectored(writer, &mut slices).context("write StopTail/FullAudio frame")?;
        }
        Ok(())
    }

    #[cfg(not(target_endian = "little"))]
    {
        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&meta);
        for slice in sample_slices {
            for &s in *slice {
                payload.extend_from_slice(&s.to_le_bytes());
            }
        }
        write_frame(writer, op, flags, session_id, &payload)
    }
}

/// Write an `Op::StopTail` or `Op::FullAudio` frame directly from `tail_f32` (zero-copy vectored write).
pub fn write_stop_tail_frame<W: Write>(
    writer: &mut W,
    op: Op,
    flags: u8,
    session_id: u32,
    total_samples: u64,
    crc: u32,
    tail_f32: &[f32],
) -> Result<()> {
    write_stop_tail_slices_frame(
        writer,
        op,
        flags,
        session_id,
        total_samples,
        crc,
        &[tail_f32],
    )
}

/// Reusable poll-aware buffered reader for `NTM2` UDS frames.
///
/// Reads header + payload in a single `read(2)` syscall for small frames (`FinalText`,
/// `DraftEvent`, `Ack`, `NeedFull`), reuses an internal payload buffer across calls to
/// [`Self::read_frame_ref`] (zero heap allocation per frame in steady state), and exposes
/// `has_buffered()` so callers using `poll(2)` never block waiting on already-buffered bytes.
pub struct FrameReader {
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    payload_buf: Vec<u8>,
}

impl Default for FrameReader {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameReader {
    const PAYLOAD_SHRINK_THRESHOLD: usize = 64 * 1024;
    const PAYLOAD_RETAIN_CAP: usize = 4096;

    pub fn new() -> Self {
        Self {
            buf: vec![0u8; 4096],
            pos: 0,
            filled: 0,
            payload_buf: Vec::with_capacity(512),
        }
    }

    /// True if unread bytes are already buffered from an earlier `read(2)` syscall.
    #[inline]
    pub fn has_buffered(&self) -> bool {
        self.pos < self.filled
    }

    /// Current capacity of the reusable payload buffer (primarily for tests/diagnostics).
    #[inline]
    pub fn payload_capacity(&self) -> usize {
        self.payload_buf.capacity()
    }

    fn read_exact_into<R: Read>(&mut self, reader: &mut R, mut dst: &mut [u8]) -> io::Result<()> {
        while !dst.is_empty() {
            let avail = self.filled - self.pos;
            if avail > 0 {
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                if self.pos == self.filled {
                    self.pos = 0;
                    self.filled = 0;
                }
                dst = &mut dst[take..];
                continue;
            }
            // Bypass scratch buffer when reading a large payload directly into destination.
            if dst.len() >= self.buf.len() {
                reader.read_exact(dst)?;
                return Ok(());
            }
            match reader.read(&mut self.buf) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                }
                Ok(n) => {
                    self.pos = 0;
                    self.filled = n;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Read the next frame into `self`'s reusable payload buffer without allocating per frame.
    pub fn read_frame_ref<R: Read>(&mut self, reader: &mut R) -> Result<FrameRef<'_>> {
        let mut header = [0u8; HEADER_LEN];
        self.read_exact_into(reader, &mut header)
            .context("read frame header")?;
        ensure!(header[0..4] == MAGIC, "invalid protocol magic");
        let op = Op::from_u8(header[4])?;
        let flags = header[5];
        let session_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let payload_len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        ensure!(
            payload_len <= MAX_PAYLOAD_LEN,
            "incoming payload length {} exceeds cap {}",
            payload_len,
            MAX_PAYLOAD_LEN
        );
        // Trim oversized capacity left behind by an unusually large frame so steady-state RAM stays tiny.
        if self.payload_buf.capacity() > Self::PAYLOAD_SHRINK_THRESHOLD
            && payload_len <= Self::PAYLOAD_RETAIN_CAP
        {
            self.payload_buf = Vec::with_capacity(Self::PAYLOAD_RETAIN_CAP);
        }
        let mut payload = std::mem::take(&mut self.payload_buf);
        payload.resize(payload_len, 0);
        let read_res = if payload_len > 0 {
            self.read_exact_into(reader, &mut payload)
                .context("read frame payload")
        } else {
            Ok(())
        };
        self.payload_buf = payload;
        read_res?;
        Ok(FrameRef {
            op,
            flags,
            session_id,
            payload: &self.payload_buf[..payload_len],
        })
    }

    pub fn read_frame<R: Read>(&mut self, reader: &mut R) -> Result<Frame> {
        let frame = self.read_frame_ref(reader)?;
        Ok(Frame {
            op: frame.op,
            flags: frame.flags,
            session_id: frame.session_id,
            payload: frame.payload.to_vec(),
        })
    }
}

pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame> {
    let mut header = [0u8; HEADER_LEN];
    reader
        .read_exact(&mut header)
        .context("read frame header")?;
    ensure!(header[0..4] == MAGIC, "invalid protocol magic");
    let op = Op::from_u8(header[4])?;
    let flags = header[5];
    let session_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let payload_len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    ensure!(
        payload_len <= MAX_PAYLOAD_LEN,
        "incoming payload length {} exceeds cap {}",
        payload_len,
        MAX_PAYLOAD_LEN
    );
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader
            .read_exact(&mut payload)
            .context("read frame payload")?;
    }
    Ok(Frame {
        op,
        flags,
        session_id,
        payload,
    })
}

pub fn encode_audio_chunk(sample_offset: u64, samples_f32: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + std::mem::size_of_val(samples_f32));
    out.extend_from_slice(&sample_offset.to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(f32_slice_as_le_bytes(samples_f32));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &s in samples_f32 {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    out
}

pub fn encode_stop_tail(total_samples: u64, crc: u32, tail_f32: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + std::mem::size_of_val(tail_f32));
    out.extend_from_slice(&total_samples.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        out.extend_from_slice(f32_slice_as_le_bytes(tail_f32));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &s in tail_f32 {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    out
}

/// Decode a `FinalText` payload into a zero-copy `&str` slice and [`FinalMetrics`].
pub fn decode_final_text_str(payload: &[u8]) -> Result<(&str, FinalMetrics)> {
    ensure!(
        payload.len() >= 4 + FinalMetrics::WIRE_LEN,
        "FinalText payload too short: {}",
        payload.len()
    );
    let text_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    ensure!(
        payload.len() == 4 + text_len + FinalMetrics::WIRE_LEN,
        "FinalText length mismatch: payload={} expected={}",
        payload.len(),
        4 + text_len + FinalMetrics::WIRE_LEN
    );
    let text = std::str::from_utf8(&payload[4..4 + text_len]).context("FinalText invalid UTF-8")?;
    let metrics = FinalMetrics::decode(&payload[4 + text_len..])?;
    Ok((text, metrics))
}

pub fn decode_final_text(payload: &[u8]) -> Result<(String, FinalMetrics)> {
    let (text, metrics) = decode_final_text_str(payload)?;
    Ok((text.to_owned(), metrics))
}

/// Decode a `DraftEvent` payload into `(revision, &str)` with zero intermediate allocation.
pub fn decode_draft_event_str(payload: &[u8]) -> Result<(u32, &str)> {
    ensure!(payload.len() >= 4, "DraftEvent payload too short");
    let revision = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let text = std::str::from_utf8(&payload[4..]).context("DraftEvent invalid UTF-8")?;
    Ok((revision, text))
}

pub fn decode_draft_event(payload: &[u8]) -> Result<(u32, String)> {
    let (revision, text) = decode_draft_event_str(payload)?;
    Ok((revision, text.to_owned()))
}

/// Incremental IEEE 802.3 CRC-32 matching Python `zlib.crc32` byte-for-byte.
#[derive(Debug, Clone, Copy)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn update_aarch64_crc32(mut c: u32, mut bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};
    while bytes.len() >= 8 {
        let word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        c = __crc32d(c, word);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let word = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        c = __crc32w(c, word);
        bytes = &bytes[4..];
    }
    if bytes.len() >= 2 {
        let half = u16::from_le_bytes(bytes[..2].try_into().unwrap());
        c = __crc32h(c, half);
        bytes = &bytes[2..];
    }
    if let Some(&b) = bytes.first() {
        c = __crc32b(c, b);
    }
    c
}

#[inline]
fn update_table_crc32(mut c: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        c = CRC32_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    c
}

impl Crc32 {
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("crc") {
                // SAFETY: guarded by runtime feature detection for ARMv8 CRC instructions.
                self.state = unsafe { update_aarch64_crc32(self.state, bytes) };
                return;
            }
        }
        self.state = update_table_crc32(self.state, bytes);
    }

    pub fn update_f32(&mut self, samples: &[f32]) {
        #[cfg(target_endian = "little")]
        {
            self.update(f32_slice_as_le_bytes(samples));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &s in samples {
                self.update(&s.to_le_bytes());
            }
        }
    }

    pub const fn finalize(self) -> u32 {
        self.state ^ 0xFFFF_FFFF
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn crc32_matches_standard_vector() {
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        assert_eq!(crc.finalize(), 0xCBF4_3926);
    }

    #[test]
    fn frame_roundtrip_and_metrics_wire_layout() {
        let metrics = FinalMetrics {
            encode_ms: 6.5,
            ctc_ms: 0.8,
            score_ms: 19.2,
            pending_ms: 1.4,
            total_engine_ms: 27.9,
            preview_work_ms: 340.0,
            phys_footprint_mb: 19_120.5,
            pulse_updates: 28,
            commit_updates: 5,
            decision_code: Decision::CtcSpan as u8,
            streamed: 1,
            reuse_code: 9,
            over_limit_half_db: 13,
            output_tokens: 34,
            total_samples_16k: 160_000,
        };
        let text = "Move the review to Thursday at three.";
        let mut payload = Vec::new();
        payload.extend_from_slice(&(text.len() as u32).to_le_bytes());
        payload.extend_from_slice(text.as_bytes());
        payload.extend_from_slice(&metrics.encode());

        let mut wire = Vec::new();
        write_frame(&mut wire, Op::FinalText, FLAG_WANT_DRAFT, 42, &payload).unwrap();
        let frame = read_frame(&mut Cursor::new(wire)).unwrap();
        assert_eq!(frame.op, Op::FinalText);
        assert_eq!(frame.flags, FLAG_WANT_DRAFT);
        assert_eq!(frame.session_id, 42);
        let (decoded_text, decoded_metrics) = decode_final_text(&frame.payload).unwrap();
        assert_eq!(decoded_text, text);
        assert_eq!(decoded_metrics, metrics);
        assert_eq!(decoded_metrics.decision(), Decision::CtcSpan);
        assert_eq!(metrics.encode()[36..40], [1, 1, 9, 13]);
        assert_eq!(decoded_metrics.draft_reuse(), "sound_after_draft");
        assert_eq!(decoded_metrics.sound_over_limit_db(), Some(6.5));
    }

    #[test]
    fn metrics_from_older_and_newer_engines_have_an_unknown_reason() {
        for reuse_code in [0, 200] {
            let metrics = FinalMetrics {
                reuse_code,
                over_limit_half_db: 4,
                ..FinalMetrics::default()
            };
            let decoded = FinalMetrics::decode(&metrics.encode()).unwrap();
            assert_eq!(decoded.draft_reuse(), "unknown");
            assert_eq!(decoded.sound_over_limit_db(), None);
        }
    }

    #[test]
    fn reasons_have_the_names_that_the_engine_uses() {
        let source = include_str!("../../../engine/nemo_engine/protocol.py");
        let (_, reuse) = source.split_once("class Reuse(IntEnum):").unwrap();
        let (reuse, _) = reuse.split_once("@dataclass").unwrap();
        let mut codes = 0;
        for line in reuse.lines() {
            let Some((name, rest)) = line.trim().split_once(" = ") else {
                continue;
            };
            let code = rest.split_whitespace().next().unwrap().parse().unwrap();
            let metrics = FinalMetrics {
                reuse_code: code,
                ..FinalMetrics::default()
            };
            assert_eq!(metrics.draft_reuse(), name.to_lowercase());
            codes += 1;
        }
        assert_eq!(codes, 16);
    }

    #[test]
    fn clean_mode_flag_roundtrips_across_audio_stop_and_full_frames() {
        assert_eq!(FLAG_WANT_DRAFT, 1);
        assert_eq!(FLAG_CLEAN_MODE, 2);

        let samples = [0.25_f32, -0.5_f32];
        let mut crc = Crc32::new();
        crc.update_f32(&samples);
        let digest = crc.finalize();

        let audio_payload = encode_audio_chunk(0, &samples);
        let stop_payload = encode_stop_tail(samples.len() as u64, digest, &samples);

        for (op, flags, payload) in [
            (
                Op::Audio16k,
                FLAG_WANT_DRAFT | FLAG_CLEAN_MODE,
                audio_payload.as_slice(),
            ),
            (Op::StopTail, FLAG_CLEAN_MODE, stop_payload.as_slice()),
            (Op::FullAudio, FLAG_CLEAN_MODE, stop_payload.as_slice()),
        ] {
            let mut wire = Vec::new();
            write_frame(&mut wire, op, flags, 7, payload).unwrap();
            let frame = read_frame(&mut Cursor::new(wire)).unwrap();
            assert_eq!(frame.op, op);
            assert_eq!(frame.flags, flags);
            assert_ne!(frame.flags & FLAG_CLEAN_MODE, 0);
            assert_eq!(frame.session_id, 7);
            assert_eq!(frame.payload, payload);
        }
    }

    #[test]
    fn hardware_crc32_matches_table_reference_across_lengths_and_splits() {
        let data: Vec<u8> = (0..1027).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        for len in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 63, 128, 513, 1027] {
            let slice = &data[..len];
            let mut hw = Crc32::new();
            hw.update(slice);
            let expected = update_table_crc32(0xFFFF_FFFF, slice) ^ 0xFFFF_FFFF;
            assert_eq!(hw.finalize(), expected, "mismatch at len={len}");
        }
        // Unaligned subslice and incremental updates
        let mut inc = Crc32::new();
        inc.update(&data[1..14]);
        inc.update(&data[14..99]);
        inc.update(&data[99..512]);
        let expected_sub = update_table_crc32(0xFFFF_FFFF, &data[1..512]) ^ 0xFFFF_FFFF;
        assert_eq!(inc.finalize(), expected_sub);

        // f32 bulk path vs scalar to_le_bytes reference
        let samples: Vec<f32> = (0..137).map(|i| (i as f32 - 60.0) * 0.0137).collect();
        let mut crc_f32 = Crc32::new();
        crc_f32.update_f32(&samples);
        let mut scalar = 0xFFFF_FFFFu32;
        for &s in &samples {
            scalar = update_table_crc32(scalar, &s.to_le_bytes());
        }
        assert_eq!(crc_f32.finalize(), scalar ^ 0xFFFF_FFFF);
    }

    #[test]
    fn vectored_audio_and_stop_frames_match_encoded_wire_bytes_and_frame_reader() {
        let s1 = [0.125_f32, -0.25_f32, 0.5_f32];
        let s2 = [0.75_f32, -1.0_f32];
        let all: Vec<f32> = s1.iter().chain(s2.iter()).copied().collect();

        let mut crc = Crc32::new();
        crc.update_f32(&all);
        let digest = crc.finalize();

        let mut expected_audio = Vec::new();
        let audio_payload = encode_audio_chunk(800, &all);
        write_frame(
            &mut expected_audio,
            Op::Audio16k,
            FLAG_WANT_DRAFT | FLAG_CLEAN_MODE,
            9,
            &audio_payload,
        )
        .unwrap();

        let mut vectored_audio = Vec::new();
        write_audio_chunk_slices_frame(
            &mut vectored_audio,
            FLAG_WANT_DRAFT | FLAG_CLEAN_MODE,
            9,
            800,
            &[&s1, &s2],
        )
        .unwrap();
        assert_eq!(vectored_audio, expected_audio);

        let mut expected_stop = Vec::new();
        let stop_payload = encode_stop_tail(all.len() as u64, digest, &all);
        write_frame(
            &mut expected_stop,
            Op::StopTail,
            FLAG_CLEAN_MODE,
            9,
            &stop_payload,
        )
        .unwrap();

        let mut vectored_stop = Vec::new();
        write_stop_tail_slices_frame(
            &mut vectored_stop,
            Op::StopTail,
            FLAG_CLEAN_MODE,
            9,
            all.len() as u64,
            digest,
            &[&s1, &s2],
        )
        .unwrap();
        assert_eq!(vectored_stop, expected_stop);

        // FrameReader reads back-to-back frames cleanly and reports buffered state accurately.
        let mut combined = Vec::new();
        combined.extend_from_slice(&vectored_audio);
        combined.extend_from_slice(&vectored_stop);
        let mut cursor = Cursor::new(combined);
        let mut reader = FrameReader::new();
        assert!(!reader.has_buffered());
        let f1 = reader.read_frame(&mut cursor).unwrap();
        assert_eq!(f1.op, Op::Audio16k);
        assert_eq!(f1.payload, audio_payload);
        assert!(
            reader.has_buffered(),
            "second frame should already be buffered"
        );
        let f2 = reader.read_frame(&mut cursor).unwrap();
        assert_eq!(f2.op, Op::StopTail);
        assert_eq!(f2.payload, stop_payload);
        assert!(!reader.has_buffered());
    }

    #[test]
    fn frame_reader_reuses_payload_buffer_and_trims_after_large_frame() {
        let mut wire = Vec::new();
        let draft1 = [1u32.to_le_bytes().as_slice(), b"hello world"].concat();
        let draft2 = [2u32.to_le_bytes().as_slice(), b"hello world again"].concat();
        let huge = vec![0xABu8; 80 * 1024];
        write_frame(&mut wire, Op::DraftEvent, 0, 5, &draft1).unwrap();
        write_frame(&mut wire, Op::DraftEvent, 0, 5, &draft2).unwrap();
        write_frame(&mut wire, Op::Error, 0, 5, &huge).unwrap();
        write_frame(&mut wire, Op::DraftEvent, 0, 5, &draft1).unwrap();

        let mut cursor = Cursor::new(wire);
        let mut reader = FrameReader::new();

        let ptr1 = {
            let f = reader.read_frame_ref(&mut cursor).unwrap();
            assert_eq!(f.op, Op::DraftEvent);
            assert_eq!(
                decode_draft_event_str(f.payload).unwrap(),
                (1, "hello world")
            );
            f.payload.as_ptr()
        };
        let ptr2 = {
            let f = reader.read_frame_ref(&mut cursor).unwrap();
            assert_eq!(
                decode_draft_event_str(f.payload).unwrap(),
                (2, "hello world again")
            );
            f.payload.as_ptr()
        };
        assert_eq!(
            ptr1, ptr2,
            "steady-state small frames must reuse the exact same payload buffer allocation"
        );

        {
            let f = reader.read_frame_ref(&mut cursor).unwrap();
            assert_eq!(f.payload.len(), huge.len());
            assert!(reader.payload_capacity() >= huge.len());
        }
        {
            let f = reader.read_frame_ref(&mut cursor).unwrap();
            assert_eq!(
                decode_draft_event_str(f.payload).unwrap(),
                (1, "hello world")
            );
        }
        assert!(
            reader.payload_capacity() <= 8192,
            "oversized payload capacity should trim back after returning to small frames"
        );
    }
}
