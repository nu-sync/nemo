//! Frozen 5-message binary Unix domain socket wire protocol between `twin-app` and `twin-engine`.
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
use std::io::{Read, Write};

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
            other => bail!("unknown twin protocol op 0x{other:02x}"),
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
    pub reserved: [u8; 2],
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
        buf[38..40].copy_from_slice(&self.reserved);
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
            reserved: [bytes[38], bytes[39]],
            output_tokens: u(40),
            total_samples_16k: u(44),
        })
    }

    pub fn decision(&self) -> Decision {
        Decision::from_u8(self.decision_code)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub op: Op,
    pub flags: u8,
    pub session_id: u32,
    pub payload: Vec<u8>,
}

pub fn write_frame<W: Write>(
    writer: &mut W,
    op: Op,
    flags: u8,
    session_id: u32,
    payload: &[u8],
) -> Result<()> {
    ensure!(
        payload.len() <= MAX_PAYLOAD_LEN,
        "payload length {} exceeds cap {}",
        payload.len(),
        MAX_PAYLOAD_LEN
    );
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4] = op as u8;
    header[5] = flags;
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..12].copy_from_slice(&session_id.to_le_bytes());
    header[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    writer.write_all(&header).context("write frame header")?;
    if !payload.is_empty() {
        writer.write_all(payload).context("write frame payload")?;
    }
    Ok(())
}

pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame> {
    let mut header = [0u8; HEADER_LEN];
    reader
        .read_exact(&mut header)
        .context("read frame header")?;
    ensure!(header[0..4] == MAGIC, "invalid twin protocol magic");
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
    for &s in samples_f32 {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn encode_stop_tail(total_samples: u64, crc: u32, tail_f32: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + std::mem::size_of_val(tail_f32));
    out.extend_from_slice(&total_samples.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    for &s in tail_f32 {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn decode_final_text(payload: &[u8]) -> Result<(String, FinalMetrics)> {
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
    let text =
        String::from_utf8(payload[4..4 + text_len].to_vec()).context("FinalText invalid UTF-8")?;
    let metrics = FinalMetrics::decode(&payload[4 + text_len..])?;
    Ok((text, metrics))
}

pub fn decode_draft_event(payload: &[u8]) -> Result<(u32, String)> {
    ensure!(payload.len() >= 4, "DraftEvent payload too short");
    let revision = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let text = String::from_utf8(payload[4..].to_vec()).context("DraftEvent invalid UTF-8")?;
    Ok((revision, text))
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

impl Crc32 {
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let mut c = self.state;
        for &b in bytes {
            c = CRC32_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
        }
        self.state = c;
    }

    pub fn update_f32(&mut self, samples: &[f32]) {
        for &s in samples {
            self.update(&s.to_le_bytes());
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
            reserved: [0, 0],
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
}
