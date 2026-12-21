"""Frozen 5-message binary UDS wire protocol matching `nemo-protocol` byte-for-byte."""

from dataclasses import dataclass
from enum import IntEnum
import socket
import struct
import zlib

MAGIC = b"NTM2"
HEADER = struct.Struct("<4sBBHII")
METRICS = struct.Struct("<7fIIBBBBII")
MAX_PAYLOAD_LEN = 64 * 1024 * 1024

FLAG_WANT_DRAFT = 1 << 0
FLAG_CLEAN_MODE = 1 << 1


class Op(IntEnum):
    AUDIO_16K = 0x01
    STOP_TAIL = 0x02
    CANCEL = 0x03
    DRAFT_EVENT = 0x04
    FINAL_TEXT = 0x05
    NEED_FULL = 0x06
    FULL_AUDIO = 0x07
    ACK = 0x08
    ERROR = 0x09
    UNLOAD = 0x0A
    PING = 0x0B


class Decision(IntEnum):
    WHOLE = 0
    CTC_SPAN = 1
    SPEAKER = 2
    SCORE = 3


# FINAL_TEXT response flags, independent of the request flags. Preserve the
# existing 48-byte metrics payload. A zero flag from older engines is unknown.
STOP_PROFILE = 0x80
PREVIEW_STATE = {"none": 0, "preempt": 1, "adopt": 2, "bypass": 3}


class Reuse(IntEnum):
    """Why the last draft was or was not the final text. Older engines send 0."""

    UNKNOWN = 0
    REUSED = 1
    NO_DRAFT = 2
    MODE_CHANGED = 3
    OTHER_CHUNK = 4
    UNFINISHED_TEXT = 5
    NOT_SETTLED = 6  # a sound in the last 180 ms that the draft heard
    EXPIRED = 7  # more than 2 s of audio after the draft
    SHORT_PAUSE = 8  # less than 200 ms of quiet in all
    SOUND_AFTER_DRAFT = 9
    SOUND_AT_STOP = 10  # only in the last 60 ms, such as the key that stopped the recording
    ROOM_UNKNOWN = 11
    SILENCE = 12
    FULL_AUDIO = 13
    LEVEL = 14  # refused by the level rules, with NEMO_COHERE_ROOM=0
    UNWRITTEN_SOUND = 15  # the draft heard 500 ms of sounds and wrote no word for them


@dataclass
class Verification:
    expanded: bool = False
    alternative: bool = False
    completed: bool = False

    def flags(self, draft, result) -> int:
        """Bits 2–4 describe verification, 5–6 bucket the original draft rewind."""
        common = 0
        for a, b in zip(draft, result):
            if a != b:
                break
            common += 1
        rewound = len(draft) - common
        bucket = 0 if not rewound else 1 if rewound <= 3 else 2 if rewound <= 15 else 3
        exact = common == len(draft) == len(result)
        if not self.expanded:
            outcome = 1 if exact else 2
        elif self.alternative:
            outcome = 4 if self.completed else 5
        else:
            outcome = 3 if exact else 6
        return (outcome << 2) | (bucket << 5)


@dataclass
class FinalMetrics:
    encode_ms: float = 0.0
    ctc_ms: float = 0.0
    score_ms: float = 0.0
    pending_ms: float = 0.0
    total_engine_ms: float = 0.0
    preview_work_ms: float = 0.0
    phys_footprint_mb: float = 0.0
    pulse_updates: int = 0
    commit_updates: int = 0
    decision_code: int = 0
    streamed: int = 0
    output_tokens: int = 0
    total_samples_16k: int = 0
    reuse_code: int = 0
    over_limit_db: float = 0.0
    response_flags: int = 0  # Header only, never part of encode().

    def encode(self) -> bytes:
        return METRICS.pack(
            self.encode_ms,
            self.ctc_ms,
            self.score_ms,
            self.pending_ms,
            self.total_engine_ms,
            self.preview_work_ms,
            self.phys_footprint_mb,
            self.pulse_updates,
            self.commit_updates,
            self.decision_code,
            self.streamed,
            self.reuse_code,
            min(255, round(self.over_limit_db * 2)),
            self.output_tokens,
            self.total_samples_16k,
        )


def _recv_exact(conn: socket.socket, n: int) -> memoryview | None:
    if n == 0:
        return memoryview(b"")
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = conn.recv_into(view[got:])
        if chunk == 0:
            if got == 0:
                return None
            raise EOFError(f"truncated UDS frame ({got}/{n} bytes)")
        got += chunk
    return view.toreadonly()


def read_frame(conn: socket.socket) -> tuple[Op, int, int, memoryview] | None:
    hdr = _recv_exact(conn, HEADER.size)
    if hdr is None:
        return None
    magic, op, flags, _reserved, session_id, payload_len = HEADER.unpack(hdr)
    if magic != MAGIC:
        raise ValueError(f"invalid magic: {magic!r}")
    if payload_len > MAX_PAYLOAD_LEN:
        raise ValueError(f"payload length {payload_len} exceeds cap {MAX_PAYLOAD_LEN}")
    payload = _recv_exact(conn, payload_len)
    if payload is None:
        raise EOFError("EOF before frame payload")
    return Op(op), flags, session_id, payload


def write_frame(conn: socket.socket, op: Op, flags: int, session_id: int, payload: bytes = b"") -> None:
    hdr = HEADER.pack(MAGIC, int(op), flags, 0, session_id, len(payload))
    if payload:
        conn.sendall(hdr + payload)
    else:
        conn.sendall(hdr)


def encode_final_text(text: str, metrics: FinalMetrics) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<I", len(encoded)) + encoded + metrics.encode()


def encode_draft_event(revision: int, text: str) -> bytes:
    return struct.pack("<I", revision) + text.encode("utf-8")


def decode_audio_chunk(payload: bytes | bytearray | memoryview) -> tuple[int, memoryview]:
    if len(payload) < 8 or (len(payload) - 8) % 4 != 0:
        raise ValueError(f"invalid AUDIO_16K payload length {len(payload)}")
    (offset,) = struct.unpack_from("<Q", payload, 0)
    view = payload if isinstance(payload, memoryview) else memoryview(payload)
    return offset, view[8:]


def decode_stop_tail(payload: bytes | bytearray | memoryview) -> tuple[int, int, memoryview]:
    if len(payload) < 12 or (len(payload) - 12) % 4 != 0:
        raise ValueError(f"invalid STOP_TAIL payload length {len(payload)}")
    total_samples, expected_crc = struct.unpack_from("<QI", payload, 0)
    view = payload if isinstance(payload, memoryview) else memoryview(payload)
    return total_samples, expected_crc, view[12:]


def crc32_bytes(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    return zlib.crc32(data, seed) & 0xFFFFFFFF
