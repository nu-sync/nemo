"""Rolling-draft streaming scheduler for Cohere Transcribe 2 (`cohere_asr_v2`).

Provides the UDS runtime interface (`warm`, `push_audio`,
`finish_tail`, `finish_full`, `cancel`) with:
- Incremental IEEE CRC-32 verification (returns `(None, None)` on mismatch to trigger `NEED_FULL`)
- Single-active-session isolation and immediate preemption on Stop/Cancel
- Zero-copy growable audio backing store and incremental 20 ms frame RMS tracking
- Bounded Apple Silicon wired memory residency (`mx.set_wired_limit`) and warm-cache retention
- DVFS-aware rolling background drafts (`200 ms` active cadence, `350 ms` first draft) that stay
  inside Apple Silicon CLPC's peak-clock window during speech while using zero idle power.
  Meter-only sessions (`want_draft=False`, the text is hidden) space mid-speech drafts `600 ms`
  apart (`NEMO_COHERE_HIDDEN_DRAFT_MS`) and keep the `150 ms` pause spacing
- Immediate pause settling (`180 ms` silence), bounded pause-coalescing deferral (`120..179 ms`,
  <=60 ms) to prevent late-pause preemption stalls, quiet-resumption waking, and stationary room
  noise-floor adaptation for real MacBook microphones
- Split cold warmup: fast pre-`READY` core `3 s` bucket followed by cooperatively preemptible
  post-`READY` lazy warmup of remaining tile buckets (`11 s`, `6 s`, `1.5 s`)
- Reuse eligible punctuated sentences across long pauses. For full-context comparisons,
  disable sentence freezing and allow later speech to revise the whole active chunk.
- Sub-50 ms Stop finalization:
  - `< 1 ms` fast-accept (`Decision.SPEAKER`) when the draft already settled into trailing
    silence and the uncovered tail remains silent (with matching `clean_mode`)
  - Fused encode + 1-pass parallel `verify_and_continue` (`Decision.SCORE`) otherwise
- Immediate `clean_mode` (clean vs verbatim) switching with zero restart
- Multi-chunk (>35 s) quiet-boundary freezing so long continuous dictations also finish fast
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

from . import cohere_v2
from .protocol import Decision, FinalMetrics, PREVIEW_STATE, Reuse, STOP_PROFILE, Verification, crc32_bytes
from .room import Room

SAMPLE_RATE = cohere_v2.SAMPLE_RATE
FRAME_MS = 20
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000  # 320 samples (20 ms)

# Bounded wired working-set cap (preserves headroom on 16 GB Macs, avoids pinning 100+ GB on 128 GB)
MAX_WIRED_LIMIT_BYTES = 8 * 1024 * 1024 * 1024
MAX_WIRED_LIMIT_FRACTION = 0.75

# Growable audio / RMS buffer defaults (freed immediately when session closes)
INITIAL_AUDIO_CAPACITY_SAMPLES = 8 * SAMPLE_RATE  # 8 s (~512 KB)
INITIAL_RMS_CAPACITY_FRAMES = 512  # 10.24 s (~2 KB)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _env_float(
    name: str, default: float, *, minimum: float = 0.0, maximum: float = 1.0
) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if not np.isfinite(val):
            return default
        return min(maximum, max(minimum, val))
    except ValueError:
        return default


# Rolling preview cadence (50 ms-aligned; M5 Max CLPC holds P13 across <=300 ms active intervals)
FIRST_DRAFT_MS = _env_int("NEMO_COHERE_FIRST_DRAFT_MS", 350, minimum=200)
DRAFT_STEP_MS = _env_int("NEMO_COHERE_DRAFT_STEP_MS", 200, minimum=100)
PAUSE_DRAFT_STEP_MS = _env_int("NEMO_COHERE_PAUSE_DRAFT_STEP_MS", 150, minimum=100)
# Meter-only sessions (`want_draft=False`) never show a draft, and nearly every Stop re-encodes
# anyway, so mid-speech previews can be sparser. A pause still settles at `PAUSE_DRAFT_STEP_MS`,
# which keeps `Decision.SPEAKER` reuse and the seed tokens for `verify_and_continue` fresh.
HIDDEN_DRAFT_STEP_MS = max(
    DRAFT_STEP_MS, _env_int("NEMO_COHERE_HIDDEN_DRAFT_MS", 600, minimum=100)
)
PREVIEW_SYNC_STRIDE = _env_int("NEMO_COHERE_PREVIEW_SYNC_STRIDE", 8, minimum=1)

# Pause-coalescing: when a due preview falls close to settling (120..179 ms silent), defer up to
# 60 ms so we settle cleanly in one shot at SETTLE_SILENCE_MS without stalling short inter-word gaps.
PAUSE_COALESCE_MIN_SILENCE_MS = _env_int("NEMO_COHERE_PAUSE_COALESCE_MIN_MS", 120, minimum=0)
PAUSE_COALESCE_MAX_DEFER_MS = _env_int("NEMO_COHERE_PAUSE_COALESCE_MAX_DEFER_MS", 60, minimum=0)

# Quiet-resumption waking: after a settled pause on a quiet mic, wake on soft resumed speech down
# to `QUIET_RESUME_RATIO * thresh` while staying >=2x above the measured pause floor to avoid
# false wakeups on stationary room noise.
QUIET_RESUME_RATIO = _env_float("NEMO_COHERE_QUIET_RESUME_RATIO", 0.6, minimum=0.2, maximum=1.0)

# Split cold warmup: warm core 3 s bucket synchronously before READY, then warm remaining tile
# buckets (11 s, 6 s, 1.5 s) lazily in the background with immediate preemption on SessionStart.
LAZY_WARMUP_ENABLED = _env_flag("NEMO_COHERE_LAZY_WARMUP", True)

# Silence thresholds (conservative against quiet voices: LS-150 min peak RMS is 0.0256)
WHOLE_SILENCE_RMS = 0.0005  # -66 dBFS: digital / muted silence
TAIL_SILENCE_RMS_CAP = 0.004  # -48 dBFS: studio silence ceiling
TAIL_SILENCE_PEAK_RATIO = 0.04
SETTLE_SILENCE_MS = _env_int("NEMO_COHERE_SETTLE_SILENCE_MS", 180, minimum=120)
FAST_ACCEPT_TOTAL_SILENCE_MS = 200
FAST_ACCEPT_MAX_UNCOVERED_MS = 2000
STOP_SOUND_MS = 60  # a sound this close to Stop is reported apart from others

# Compare sounds with the room (`room.py`). Off restores the level rules below everywhere.
ROOM_ENABLED = _env_flag("NEMO_COHERE_ROOM", True)
# A draft can be reused for 2 s. Renew it during a longer pause so that Stop stays instant.
PAUSE_RENEW_MS = 1500
# Once nobody has said a word for 10 s, stop renewing. Small noises then start a draft at most
# every 1.5 s, unless they come this close to the loudest speech.
PAUSE_RENEW_LIMIT_MS = 10_000
SPEECH_AGAIN_RATIO = 0.1  # 20 dB
# The model sometimes skips a whisper next to louder speech, and writes it when it hears more of
# the pause. So after this much sound without a new word, a second draft has to agree.
UNWRITTEN_SOUND_MS = 500

# Stationary real-room microphone noise-floor adaptation (zero change on clean studio audio)
NOISE_FLOOR_MIN_FRAMES = 40  # >=0.8 s before estimating ambient noise floor
NOISE_FLOOR_WINDOW_FRAMES = 9  # 180 ms contiguous stationary window
NOISE_FLOOR_MIN_PEAK_RMS = 0.08  # require clear speech (>=-22 dBFS) before adapting above cap
NOISE_FLOOR_MAX_PEAK_RATIO = 0.05  # ambient floor must stay >=26 dB below peak speech
NOISE_FLOOR_MAX_RATIO = 1.45  # max/min flatness across contiguous 180 ms floor window
NOISE_FLOOR_MAX_CAP = 0.0095  # -40.4 dBFS hard ceiling (protects quiet trailing consonants)
NOISE_FLOOR_MULT = 1.35

# Sentence-boundary prefix freezing (never mid-clause; only completed .?! + >=600 ms pause)
SENTENCE_FREEZE_ENABLED = _env_flag("NEMO_COHERE_SENTENCE_FREEZE", True)
FREEZE_PAUSE_MS = _env_int("NEMO_COHERE_FREEZE_PAUSE_MS", 600, minimum=300)
MIN_FREEZE_CHUNK_MS = _env_int("NEMO_COHERE_MIN_FREEZE_CHUNK_MS", 4500, minimum=2000)
FREEZE_MIN_MARGIN_MS = 180

_SENTENCE_END_CHARS = frozenset(".?!。？！")
_NON_TERMINAL_ABBREVS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "no.",
        "fig.",
        "u.s.",
        "u.k.",
    }
)

_LIBSYSTEM = None
_PID = os.getpid()


class Interrupted(Exception):
    """Raised on cooperative preemption checkpoints when Stop or Cancel arrives."""


def phys_footprint_mb() -> float:
    """Read true Apple Silicon GPU+CPU physical memory footprint via proc_pid_rusage."""
    global _LIBSYSTEM
    try:
        if _LIBSYSTEM is None:
            _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        # rusage_info_v4 is 296 bytes; ri_phys_footprint is uint64 at byte offset 72.
        buf = (ctypes.c_ubyte * 512)()
        rc = _LIBSYSTEM.proc_pid_rusage(_PID, 4, ctypes.byref(buf))
        if rc == 0:
            fp = ctypes.c_uint64.from_buffer(buf, 72).value
            return fp / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _partial_rms(samples: np.ndarray) -> float:
    """Measure the short last frame without padding or touching the incremental RMS cache."""
    if not len(samples):
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


@dataclass(slots=True)
class _FrameEnergy:
    # Only complete frames are eligible for 180 ms noise-floor windows. A partial
    # frame still participates in every peak and trailing-silence decision.
    complete: np.ndarray
    peak: float
    partial_rms: float
    partial_samples: int

    def trailing_ms(self, threshold: float) -> float:
        if self.partial_rms >= threshold:
            return 0.0
        return (
            trailing_silence_ms_from_rms(self.complete, threshold)
            + self.partial_samples * 1000 / SAMPLE_RATE
        )


def _frame_rms_slice(
    audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    full_rms: np.ndarray | None = None,
) -> _FrameEnergy:
    """Measure [start, end), borrowing cached full frames when aligned."""
    frames, remainder = divmod(end_sample - start_sample, FRAME_SAMPLES)
    frame_start, offset = divmod(start_sample, FRAME_SAMPLES)
    complete_end = end_sample - remainder
    if full_rms is not None and not offset and frame_start + frames <= full_rms.size:
        complete = full_rms[frame_start : frame_start + frames]
    elif frames:
        block = audio[start_sample:complete_end].reshape(frames, FRAME_SAMPLES)
        complete = np.sqrt(np.mean(block * block, axis=1))
    else:
        complete = np.empty(0, dtype=np.float32)
    peak = float(np.max(complete)) if frames else 0.0
    partial = _partial_rms(audio[complete_end:end_sample]) if remainder else 0.0
    return _FrameEnergy(complete, max(peak, partial), partial, remainder)


def frame_rms_values(audio: np.ndarray) -> np.ndarray:
    """Return per-frame energies, including a final partial frame when present."""
    energy = _frame_rms_slice(audio, 0, len(audio))
    if energy.partial_samples:
        return np.append(energy.complete, np.float32(energy.partial_rms))
    return energy.complete


def max_frame_rms(audio: np.ndarray) -> float:
    """Return the peak RMS, including a final partial frame (0.0 for empty audio)."""
    return _frame_rms_slice(audio, 0, len(audio)).peak


def adaptive_silence_threshold(
    peak_rms: float,
    frame_rms: np.ndarray | None = None,
) -> float:
    """Choose a conservative per-clip silence RMS threshold.

    Adapts downward for quiet voices (e.g. peak RMS 0.025 -> threshold 0.001) and,
    when `frame_rms` contains a contiguous 180 ms stationary real-room microphone
    noise floor above `TAIL_SILENCE_RMS_CAP` (-48 dBFS) with >=26 dB SNR below peak
    speech, adapts tightly above that floor (capped at -40.4 dBFS) with zero change
    on clean studio or continuous-speech clips.
    """
    base = min(
        TAIL_SILENCE_RMS_CAP,
        max(WHOLE_SILENCE_RMS, peak_rms * TAIL_SILENCE_PEAK_RATIO),
    )
    k = NOISE_FLOOR_WINDOW_FRAMES
    if (
        frame_rms is None
        or frame_rms.size < NOISE_FLOOR_MIN_FRAMES
        or frame_rms.size < k
        or peak_rms < NOISE_FLOOR_MIN_PEAK_RMS
    ):
        return base
    # O(N) sliding window mean to locate the quietest contiguous 180 ms floor window.
    csum = np.empty(frame_rms.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(frame_rms, out=csum[1:])
    win_means = (csum[k:] - csum[:-k]) / k
    j = int(np.argmin(win_means))
    w = frame_rms[j : j + k]
    w_min = float(np.min(w))
    w_max = float(np.max(w))
    w_mean = float(win_means[j])
    if (
        w_min > base
        and w_max < peak_rms * NOISE_FLOOR_MAX_PEAK_RATIO
        and w_max <= w_min * NOISE_FLOOR_MAX_RATIO
    ):
        floor_thresh = w_mean * NOISE_FLOOR_MULT
        return min(NOISE_FLOOR_MAX_CAP, peak_rms * 0.055, max(base, floor_thresh))
    return base


def trailing_silence_ms_from_rms(rms: np.ndarray, threshold: float) -> int:
    """Count contiguous silent 20 ms frames at the right edge of precomputed `rms`."""
    if rms.size == 0:
        return 0
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return int(rms.size * FRAME_MS)
    silent_frames = int(rms.size - 1 - active[-1])
    return silent_frames * FRAME_MS


def trailing_silence_ms(audio: np.ndarray, threshold: float) -> float:
    """Count contiguous quiet frames, with exact duration for an incomplete final frame."""
    return _frame_rms_slice(audio, 0, len(audio)).trailing_ms(threshold)


def is_whole_audio_silent(audio: np.ndarray, *, max_rms: float | None = None) -> bool:
    """Return True only when the entire audio buffer is effectively digital silence."""
    if len(audio) == 0:
        return True
    peak = max_frame_rms(audio) if max_rms is None else max_rms
    return peak < WHOLE_SILENCE_RMS


def is_complete_sentence_text(text: str) -> bool:
    """Return True iff `text` ends with clean sentence-ending punctuation (not ellipsis/abbrev)."""
    stripped = text.rstrip()
    if not stripped or stripped[-1] not in _SENTENCE_END_CHARS:
        return False
    if stripped.endswith(".."):
        return False
    last_word = stripped.rsplit(None, 1)[-1].lower()
    if last_word in _NON_TERMINAL_ABBREVS:
        return False
    # Reject single-letter initials like "J." or "A."
    if len(last_word) == 2 and last_word[1] == "." and last_word[0].isalpha():
        return False
    return True


def _pause_continues(
    audio: np.ndarray,
    active_start: int,
    draft_samples: int,
    thresh: float,
    full_rms: np.ndarray | None = None,
) -> bool:
    """Recheck the settled pause and detect even quiet speech in the uncovered tail.

    Catches soft resumed speech on quiet mics down to `QUIET_RESUME_RATIO * thresh` while staying
    >=2x above the settled pause floor so stationary room noise never triggers false wakeups.
    """
    tail = _frame_rms_slice(audio, draft_samples, len(audio), full_rms)
    if tail.peak >= thresh:
        return False
    pause_start = max(
        active_start,
        draft_samples - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000,
    )
    pause = _frame_rms_slice(audio, pause_start, draft_samples, full_rms)
    return pause.peak < thresh and tail.peak < max(
        WHOLE_SILENCE_RMS * 2.0, thresh * QUIET_RESUME_RATIO, pause.peak * 2.0
    )


def can_fast_accept_draft(
    *,
    draft: DraftState | None,
    audio: np.ndarray,
    active_start: int,
    clean_mode: bool,
    language: str,
    full_rms: np.ndarray | None = None,
    room: Room | None = None,
) -> bool:
    """Decide whether to reuse the draft at Stop. `reuse_draft` says why."""
    reuse = reuse_draft(
        draft=draft,
        audio=audio,
        active_start=active_start,
        clean_mode=clean_mode,
        language=language,
        full_rms=full_rms,
        room=room,
    )
    return reuse is Reuse.REUSED


def reuse_draft(
    *,
    draft: DraftState | None,
    audio: np.ndarray,
    active_start: int,
    clean_mode: bool,
    language: str,
    full_rms: np.ndarray | None = None,
    room: Room | None = None,
) -> Reuse:
    """Decide whether to reuse the draft at Stop given the observed audio coverage.

    Two reuse paths:
    1. Exact sample match (`draft.audio_samples == len(audio)`): the draft already ran
       the full model on the exact final audio buffer in the requested mode/language.
    2. Settled trailing silence: the draft itself already observed >=SETTLE_SILENCE_MS of
       trailing silence after the last speech, the entire uncovered tail `[draft.audio_samples:]`
       holds no sound that stands out from the room, total trailing silence is >=200 ms,
       the draft does not end with a hyphenated partial word, and it wrote what it heard.
    """
    if draft is None:
        return Reuse.NO_DRAFT
    if draft.clean_mode != clean_mode or draft.language != language:
        return Reuse.MODE_CHANGED
    total_samples = len(audio)
    if draft.chunk_start != active_start or draft.audio_samples > total_samples:
        return Reuse.OTHER_CHUNK
    if draft.audio_samples == total_samples:
        return Reuse.REUSED
    if not draft.text or draft.text.rstrip().endswith("-"):
        return Reuse.UNFINISHED_TEXT
    reuse = _settled_tail(
        audio, active_start, draft.audio_samples, draft.trailing_silence_ms, full_rms, room
    )
    if reuse is Reuse.REUSED and room is not None and _left_sounds_out(draft, room):
        return Reuse.UNWRITTEN_SOUND
    return reuse


def _left_sounds_out(draft: DraftState, room: Room) -> bool:
    """Whether the draft heard enough sounds without writing a word that it may have skipped one."""
    return room.sounds_ms(draft.unwritten_since, draft.audio_samples) >= UNWRITTEN_SOUND_MS


def _plain_words(text: str) -> str:
    return " ".join("".join(c for c in word if c.isalnum()) for word in text.lower().split())


def _settled_tail(
    audio: np.ndarray,
    active_start: int,
    covered: int,
    quiet_ms: float,
    full_rms: np.ndarray | None,
    room: Room | None = None,
) -> Reuse:
    """Use identical checks for pending and finished drafts."""
    if quiet_ms < SETTLE_SILENCE_MS:
        # Without a room no pause can be noticed, so do not blame the speaker.
        return Reuse.NOT_SETTLED if room is None or room.known else Reuse.ROOM_UNKNOWN
    end = len(audio)
    uncovered_ms = (end - covered) * 1000 / SAMPLE_RATE
    if uncovered_ms > FAST_ACCEPT_MAX_UNCOVERED_MS:
        return Reuse.EXPIRED
    if quiet_ms + uncovered_ms < FAST_ACCEPT_TOTAL_SILENCE_MS:
        return Reuse.SHORT_PAUSE

    active = _frame_rms_slice(audio, active_start, end, full_rms)
    if active.peak < WHOLE_SILENCE_RMS:
        return Reuse.SILENCE
    if room is None:
        threshold = adaptive_silence_threshold(active.peak, active.complete)
        quiet = _pause_continues(audio, active_start, covered, threshold, full_rms)
        return Reuse.REUSED if quiet else Reuse.LEVEL
    if not room.known:
        return Reuse.ROOM_UNKNOWN
    sound = room.sound_before_stop(audio, covered)
    if sound is None:
        return Reuse.REUSED
    if sound >= end - STOP_SOUND_MS * SAMPLE_RATE // 1000:
        return Reuse.SOUND_AT_STOP
    return Reuse.SOUND_AFTER_DRAFT


@dataclass
class FrozenChunk:
    start: int
    end: int
    clean_mode: bool
    language: str
    tokens: tuple[int, ...]
    text: str


@dataclass
class DraftState:
    chunk_start: int
    audio_samples: int
    tokens: tuple[int, ...]
    text: str
    clean_mode: bool
    language: str
    peak_rms: float
    trailing_silence_ms: float
    settled: bool = False
    # Where the first draft with these words ended. No new word has been heard since.
    words_since: int = 0
    # Sounds from here on may be words that the model skipped. Like `words_since`, until a
    # second draft in the same pause has the same words.
    unwritten_since: int = 0
    older: tuple[tuple[int, ...], ...] = ()
    verification_flags: int = 0


@dataclass
class CohereSession:
    session_id: int
    want_draft: bool = False
    clean_mode: bool = False
    sample_count: int = 0
    crc: int = 0
    stop_event: threading.Event = field(default_factory=threading.Event)
    draft: DraftState | None = None
    frozen_chunks: list[FrozenChunk] = field(default_factory=list)
    last_draft_sched_ms: int = 0
    pulse_updates: int = 0
    commit_updates: int = 0
    preview_work_ms: float = 0.0
    draft_rev: int = 0
    last_emitted_text: str = ""
    in_flight: bool = False
    in_flight_samples: int = 0
    in_flight_chunk_start: int = 0
    in_flight_clean_mode: bool = False
    in_flight_trailing_silence_ms: float = 0
    closed: bool = False
    room: Room | None = field(default=None, repr=False)
    # A finished sentence and the sample to cut at, once a new word proves that speech went on.
    sentence: tuple[DraftState, int] | None = None
    last_word: int = 0  # where the last draft with a new word ended
    # Zero-copy growable float32 audio store + incremental 20 ms frame RMS store.
    # Reallocation replaces `_audio_buf` / `_rms_buf` with a fresh array so existing
    # slice views handed to an in-flight GPU preview remain immutable without copying.
    _audio_buf: np.ndarray | None = field(default=None, repr=False)
    _rms_buf: np.ndarray | None = field(default=None, repr=False)
    _rms_count: int = field(default=0, repr=False)
    _max_frame_rms: float = field(default=0.0, repr=False)

    def append_f32_bytes(self, f32_bytes: memoryview | bytes | bytearray) -> int:
        """Append 16 kHz little-endian float32 PCM and incrementally update 20 ms RMS."""
        n_new = len(f32_bytes) // 4
        if n_new == 0:
            return 0
        needed = self.sample_count + n_new
        if self._audio_buf is None:
            cap = max(INITIAL_AUDIO_CAPACITY_SAMPLES, needed)
            self._audio_buf = np.empty(cap, dtype="<f4")
        elif needed > len(self._audio_buf):
            new_cap = max(len(self._audio_buf) * 2, needed)
            new_buf = np.empty(new_cap, dtype="<f4")
            new_buf[: self.sample_count] = self._audio_buf[: self.sample_count]
            self._audio_buf = new_buf

        incoming = np.frombuffer(f32_bytes, dtype="<f4", count=n_new)
        self._audio_buf[self.sample_count : needed] = incoming
        self.sample_count = needed

        # Incrementally compute RMS only for newly completed 20 ms frames.
        total_frames = self.sample_count // FRAME_SAMPLES
        if total_frames > self._rms_count:
            f_start = self._rms_count
            new_frames = self._audio_buf[
                f_start * FRAME_SAMPLES : total_frames * FRAME_SAMPLES
            ].reshape(-1, FRAME_SAMPLES)
            new_rms = np.sqrt(np.mean(new_frames * new_frames, axis=1))
            if self._rms_buf is None:
                cap = max(INITIAL_RMS_CAPACITY_FRAMES, total_frames)
                self._rms_buf = np.empty(cap, dtype=np.float32)
            elif total_frames > len(self._rms_buf):
                new_cap = max(len(self._rms_buf) * 2, total_frames)
                new_rbuf = np.empty(new_cap, dtype=np.float32)
                new_rbuf[: self._rms_count] = self._rms_buf[: self._rms_count]
                self._rms_buf = new_rbuf
            self._rms_buf[f_start:total_frames] = new_rms
            self._rms_count = total_frames
            chunk_max = float(np.max(new_rms))
            if chunk_max > self._max_frame_rms:
                self._max_frame_rms = chunk_max
        if self.room is not None:
            self.room.push(self._audio_buf, self.sample_count)
        return n_new

    def audio_view(self, end_samples: int | None = None) -> np.ndarray:
        """Return a zero-copy float32 slice view over `[0 : end_samples]`."""
        n = self.sample_count if end_samples is None else min(end_samples, self.sample_count)
        if n <= 0 or self._audio_buf is None:
            return np.empty(0, dtype="<f4")
        return self._audio_buf[:n]

    def rms_view(self, end_samples: int | None = None) -> np.ndarray:
        """Return a zero-copy float32 slice view over completed 20 ms frame RMS."""
        n = self.sample_count if end_samples is None else min(end_samples, self.sample_count)
        n_frames = min(self._rms_count, n // FRAME_SAMPLES)
        if n_frames <= 0 or self._rms_buf is None:
            return np.empty(0, dtype=np.float32)
        return self._rms_buf[:n_frames]

    def max_rms(self) -> float:
        """Include the uncommitted suffix without promoting its peak to the cache."""
        if self.sample_count == self._rms_count * FRAME_SAMPLES:
            return self._max_frame_rms
        tail = self.audio_view()[self._rms_count * FRAME_SAMPLES :]
        return max(self._max_frame_rms, _partial_rms(tail))

    def active_chunk_start(self) -> int:
        return self.frozen_chunks[-1].end if self.frozen_chunks else 0

    def quiet_ms(self, energy: _FrameEnergy, threshold: float) -> float:
        """How long the recording has ended in a pause, by its level or by the room."""
        level = energy.trailing_ms(threshold)
        return level if self.room is None else max(level, self.room.quiet_ms())


@dataclass
class _StopProfile:
    """Replay-only measurements. Keep text, token IDs and audio out of the event."""

    session_id: int
    preview_at_stop: str
    covered_samples: int

    @classmethod
    def capture(cls, sess: CohereSession, *, force_whole: bool = False) -> _StopProfile:
        preview = "none"
        if sess.in_flight:
            preview = "preempt" if sess.stop_event.is_set() else "adopt"
        draft = sess.draft
        covered = draft.audio_samples if draft else sess.active_chunk_start()
        return cls(sess.session_id, preview, 0 if force_whole else covered)

    def emit(
        self,
        metrics: FinalMetrics,
        active_samples: int,
        energy: _FrameEnergy | None,
        seed: tuple[int, ...],
        result: list[int] | tuple[int, ...],
    ) -> None:
        quiet_samples = active_samples
        if energy is not None:
            threshold = adaptive_silence_threshold(energy.peak, energy.complete)
            quiet_samples = round(energy.trailing_ms(threshold) * SAMPLE_RATE / 1000)
        matched = 0
        for before, after in zip(seed, result):
            if before != after:
                break
            matched += 1
        event = {
            "event": "cohere_stop_profile",
            "session_id": self.session_id,
            "preview_at_stop": self.preview_at_stop,
            "covered_samples": self.covered_samples,
            "uncovered_samples": metrics.total_samples_16k - self.covered_samples,
            "active_samples": active_samples,
            "trailing_quiet_samples": quiet_samples,
            "draft_tokens": len(seed),
            "matched_tokens": matched,
            "rewound_tokens": len(seed) - matched,
            "output_tokens": metrics.output_tokens,
            "decision": Decision(metrics.decision_code).name,
            "pending_ms": metrics.pending_ms,
            "encode_ms": metrics.encode_ms,
            "score_ms": metrics.score_ms,
            "total_engine_ms": metrics.total_engine_ms,
        }
        try:
            print(json.dumps(event), file=sys.stderr, flush=True)
        except OSError:
            pass  # Profile output must not turn a completed dictation into a retry.


class CohereRuntime:
    """Cohere Transcribe 2 (2.15B) rolling-draft UDS runtime."""

    supports_clean_mode = True

    def __init__(
        self,
        model_dir: Path,
        *,
        language: str | None = None,
        decoder_q8: bool | None = None,
        sentence_freeze: bool | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.language = cohere_v2.resolve_language(language)
        self.decoder_q8 = cohere_v2.resolve_decoder_q8(decoder_q8)
        self.sentence_freeze = (
            SENTENCE_FREEZE_ENABLED if sentence_freeze is None else bool(sentence_freeze)
        )
        self.profile_replay = os.environ.get("NEMO_COHERE_REPLAY_PROFILE") == "1"
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="nemo-cohere-gpu"
        )
        self.lock = threading.Lock()
        self.sessions: dict[int, CohereSession] = {}
        self.model: cohere_v2.CohereAsrV2Model | None = None
        self.wired_limit_bytes: int = 0
        self._lazy_warm_stop = threading.Event()
        self._lazy_warm_done = threading.Event()
        self._lazy_warm_pending: bool = False
        self._lazy_warm_started: bool = False
        # MLX streams are thread-local: initialize and warm on the GPU worker thread.
        self.executor.submit(self._init_on_gpu).result()

    def _configure_wired_limit(self) -> int:
        """Ensure bounded Apple Silicon wired residency without overriding model-level config."""
        model_wired = int(getattr(self.model, "wired_limit_bytes", 0) or 0)
        if model_wired > 0:
            return model_wired
        raw_env = os.environ.get("NEMO_COHERE_WIRED_LIMIT_MB", "auto").strip().lower()
        if raw_env in ("0", "off", "false", "none"):
            return 0
        try:
            import mlx.core as mx

            max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
            if max_ws <= 0:
                return 0
            target = min(int(max_ws * MAX_WIRED_LIMIT_FRACTION), MAX_WIRED_LIMIT_BYTES)
            prev = int(mx.set_wired_limit(target))
            if prev > 0:
                # Preserve any explicit wired limit already configured by `cohere_v2.load_model`.
                mx.set_wired_limit(prev)
                return prev
            return target
        except Exception:
            return 0

    def _init_on_gpu(self) -> None:
        self.model = cohere_v2.load_model(
            self.model_dir,
            decoder_q8=self.decoder_q8,
            fuse_encoder=True,
        )
        self.wired_limit_bytes = self._configure_wired_limit()

    def sync(self) -> None:
        import mlx.core as mx

        mx.synchronize()

    def warm(self, *, lazy: bool | None = None) -> dict:
        """Warm encoder, greedy decode, and 1-pass verify_and_continue Metal kernels.

        When `lazy` is True (default via `LAZY_WARMUP_ENABLED`), warms the core `3 s` bucket
        (covering both prompt caches, `32..96` encoder tiles, `decode_greedy`, and
        `verify_and_continue`) synchronously before `READY` and marks the remaining tile buckets
        (`11 s`, `6 s`, `1.5 s`) for preemptible background warmup via `start_lazy_warm()`.
        """
        use_lazy = LAZY_WARMUP_ENABLED if lazy is None else bool(lazy)
        with self.lock:
            self._lazy_warm_stop.clear()
            self._lazy_warm_done.clear()
            self._lazy_warm_pending = use_lazy
            self._lazy_warm_started = False
        return self.executor.submit(self._warm_on_gpu, use_lazy).result()

    def start_lazy_warm(self) -> None:
        """Start post-`READY` background warmup of deferred tile buckets (preempts on session)."""
        with self.lock:
            if (
                not self._lazy_warm_pending
                or self._lazy_warm_started
                or self._lazy_warm_stop.is_set()
                or self.sessions
            ):
                return
            self._lazy_warm_started = True
        self.executor.submit(self._warm_lazy_on_gpu)

    def _cancel_lazy_warm(self) -> None:
        """Signal any pending or in-flight post-`READY` lazy warmup to yield immediately."""
        if not self._lazy_warm_stop.is_set():
            self._lazy_warm_stop.set()

    def _warm_on_gpu(self, use_lazy: bool = False) -> dict:
        assert self.model is not None
        t0 = perf_counter()
        rng = np.random.default_rng(0)
        # Pre-populate both prompt caches (Clean mode is default; verbatim is live-toggleable).
        prompt_clean = self.model.prompt_tokens(self.language, "clean")
        prompt_verb = self.model.prompt_tokens(self.language, "verbatim")
        sample_draft = self.model._tokenizer.encode(
            "Please save a seat near the window.", add_special_tokens=False
        ).ids

        if use_lazy:
            # Eagerly warm the core 3 s bucket (32..96 encoder tile, bucket-64 decoder, greedy +
            # verify kernels, and both prompt caches) so READY fires fast while Dictation #1 stays
            # well under 50 ms even if it starts 0 ms after READY.
            synth_3s = (rng.standard_normal(3 * SAMPLE_RATE) * 1e-3).astype(np.float32)
            mem, val = self.model.encode(synth_3s)
            _ = self.model.decode_greedy(mem, val, prompt_verb, max_tokens=2)
            _ = self.model.verify_and_continue(mem, val, prompt_clean, sample_draft, max_tokens=2)
            from . import cohere_kernels

            cohere_kernels.precompile_nax_encoder_kernels()
        else:
            # Warm >96-frame (11 s), 65..96-frame (6 s), 32..64-frame (3 s), and <32-frame (1.5 s)
            # Metal/NAX tile buckets largest-to-smallest so activation buffers stay hot in MLX's
            # bounded cache for Dictation #1. `max_tokens=2` suffices to warm M>=2 verify and M=1
            # greedy kernels without wasting ~20-40 ms decoding random noise.
            synth_11s = (rng.standard_normal(11 * SAMPLE_RATE) * 1e-3).astype(np.float32)
            mem3, val3 = self.model.encode(synth_11s)
            _ = self.model.verify_and_continue(mem3, val3, prompt_clean, sample_draft, max_tokens=2)

            synth_6s = (rng.standard_normal(6 * SAMPLE_RATE) * 1e-3).astype(np.float32)
            mem2, val2 = self.model.encode(synth_6s)
            _ = self.model.verify_and_continue(mem2, val2, prompt_clean, sample_draft, max_tokens=2)

            synth_3s = (rng.standard_normal(3 * SAMPLE_RATE) * 1e-3).astype(np.float32)
            mem, val = self.model.encode(synth_3s)
            _ = self.model.decode_greedy(mem, val, prompt_verb, max_tokens=2)
            _ = self.model.verify_and_continue(mem, val, prompt_clean, sample_draft, max_tokens=2)
            from . import cohere_kernels

            cohere_kernels.precompile_nax_encoder_kernels()

            synth_1_5s = (rng.standard_normal(int(1.5 * SAMPLE_RATE)) * 1e-3).astype(np.float32)
            _ = self.model.encode(synth_1_5s)

        self.sync()
        if not use_lazy:
            self._lazy_warm_done.set()
        # Intentionally retain MLX's bounded (512 MB) buffer cache after warmup so Dictation #1
        # does not pay first-use Metal buffer re-allocation / page-fault latency.
        decoder_mod = (
            self.model.model.get("decoder")
            if isinstance(getattr(self.model, "model", None), dict)
            else None
        )
        info = {
            "event": "cohere_engine_warm",
            "warm_ms": round((perf_counter() - t0) * 1000.0, 1),
            "warm_mode": "eager_3s" if use_lazy else "full",
            "language": self.language,
            "decoder_q8": self.model.decoder_quantized,
            "decoder_mode": getattr(decoder_mod, "decoder_mode", "unknown"),
            "encoder_fused": self.model.encoder_fused,
            "encoder_quant": getattr(self.model, "encoder_quant_mode", "bf16"),
            "w8a8_cache_hit": bool(getattr(self.model, "w8a8_cache_hit", False)),
            "wired_limit_mb": round(self.wired_limit_bytes / (1024.0 * 1024.0), 1),
            "phys_footprint_mb": round(phys_footprint_mb(), 1),
        }
        print(json.dumps(info), file=sys.stderr, flush=True)
        return info

    def _warm_lazy_on_gpu(self) -> None:
        """Warm deferred tile buckets (11 s, 6 s, 1.5 s) after READY; yields on session start."""
        import mlx.core as mx

        assert self.model is not None
        if self._lazy_warm_stop.is_set():
            self._lazy_warm_done.set()
            return
        t0 = perf_counter()
        rng = np.random.default_rng(1)
        prompt_clean = self.model.prompt_tokens(self.language, "clean")
        sample_draft = self.model._tokenizer.encode(
            "Please save a seat near the window.", add_special_tokens=False
        ).ids
        buckets_done: list[str] = []
        interrupted = False

        def check(*pending, sync: bool = False):
            if self._lazy_warm_stop.is_set():
                raise Interrupted
            if sync:
                if pending:
                    mx.eval(*pending)
                else:
                    self.sync()
                if self._lazy_warm_stop.is_set():
                    raise Interrupted

        try:
            for label, secs, run_verify in (
                ("11s", 11.0, True),
                ("6s", 6.0, True),
                ("1.5s", 1.5, False),
            ):
                if self._lazy_warm_stop.is_set():
                    interrupted = True
                    break
                synth = (rng.standard_normal(int(secs * SAMPLE_RATE)) * 1e-3).astype(np.float32)
                mem, val = self.model.encode(
                    synth, check=check, sync_stride=PREVIEW_SYNC_STRIDE
                )
                if run_verify:
                    _ = self.model.verify_and_continue(
                        mem, val, prompt_clean, sample_draft, max_tokens=2, check=check
                    )
                buckets_done.append(label)
            if not interrupted and not self._lazy_warm_stop.is_set():
                self.sync()
        except Interrupted:
            interrupted = True
        except Exception as exc:
            print(
                f"cohere lazy warm warning: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            self._lazy_warm_pending = False
            self._lazy_warm_done.set()
            info = {
                "event": "cohere_engine_warm_lazy",
                "status": "preempted" if interrupted else "done",
                "buckets_done": buckets_done,
                "lazy_warm_ms": round((perf_counter() - t0) * 1000.0, 1),
            }
            print(json.dumps(info), file=sys.stderr, flush=True)

    def _get_or_create(
        self, session_id: int, want_draft: bool, clean_mode: bool
    ) -> CohereSession:
        with self.lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                # Single-active-session isolation: preempt any stale open sessions.
                for other in self.sessions.values():
                    other.stop_event.set()
                    other.closed = True
                # Release the old audio as soon as any in-flight preview yields.
                self.sessions.clear()
                sess = CohereSession(
                    session_id=session_id,
                    want_draft=want_draft,
                    clean_mode=clean_mode,
                    room=Room() if ROOM_ENABLED else None,
                )
                self.sessions[session_id] = sess
            else:
                sess.want_draft = want_draft
                if sess.clean_mode != clean_mode:
                    sess.clean_mode = clean_mode
                    sess.draft = None
                    sess.frozen_chunks.clear()
                    sess.last_draft_sched_ms = 0
            return sess

    def _maybe_freeze_settled_sentence(
        self,
        sess: CohereSession,
        energy: _FrameEnergy,
        active_start: int,
        thresh: float,
    ) -> bool:
        """Freeze a completed sentence into `sess.frozen_chunks` when speech resumes after a pause.

        Must be called under `self.lock` while `not sess.in_flight` and `sess.draft.settled`.
        Never splices mid-clause: requires >=MIN_FREEZE_CHUNK_MS chunk duration, terminal `.`/`?`/`!`
        punctuation (excluding abbreviations/ellipses), and >=FREEZE_PAUSE_MS contiguous silence
        before the newly arrived speech.
        """
        if not self.sentence_freeze:
            return False
        draft = sess.draft
        if (
            draft is None
            or not draft.settled
            or draft.chunk_start != active_start
            or draft.clean_mode != sess.clean_mode
            or draft.language != self.language
            or not is_complete_sentence_text(draft.text)
        ):
            return False

        # Speech may restart in the partial frame. Its *start* is a valid
        # boundary, but only full quiet frames count toward the pause.
        active_rms = energy.complete
        draft_frame_end = (draft.audio_samples - active_start) // FRAME_SAMPLES
        if draft_frame_end <= 0 or draft_frame_end > active_rms.size:
            return False
        tail_active = np.flatnonzero(active_rms[draft_frame_end:] >= thresh)
        if tail_active.size:
            new_speech_frame = draft_frame_end + int(tail_active[0])
        elif energy.partial_rms >= thresh:
            new_speech_frame = active_rms.size
        else:
            return False

        # Find the last active 20 ms frame before the pause inside the draft.
        prev_active = np.flatnonzero(active_rms[:draft_frame_end] >= thresh)
        if prev_active.size == 0:
            return False
        prev_speech_end_frame = int(prev_active[-1]) + 1

        pause_frames = new_speech_frame - prev_speech_end_frame
        pause_ms = pause_frames * FRAME_MS
        if pause_ms < FREEZE_PAUSE_MS:
            return False

        # Cut cleanly inside the silent valley, preserving >=FREEZE_MIN_MARGIN_MS on both sides.
        margin_frames = max(1, FREEZE_MIN_MARGIN_MS // FRAME_MS)
        cut_frame = max(
            prev_speech_end_frame + margin_frames,
            new_speech_frame - margin_frames,
        )
        cut_frame = min(cut_frame, new_speech_frame - 1)
        cut_sample = active_start + cut_frame * FRAME_SAMPLES

        if (cut_sample - active_start) * 1000 // SAMPLE_RATE < MIN_FREEZE_CHUNK_MS:
            return False
        self._freeze(sess, draft, cut_sample)
        return True

    def _finished_sentence(
        self, sess: CohereSession, draft: DraftState
    ) -> tuple[DraftState, int] | None:
        """The settled draft and where to cut, if its pause was long enough to end a sentence.

        The sound that ended the pause may be a click or a truck. So the sentence is only frozen
        when the next draft has more words. Otherwise noise would be transcribed on its own.
        """
        room = sess.room
        if (
            not self.sentence_freeze
            or room is None
            or not room.known
            or not is_complete_sentence_text(draft.text)
        ):
            return None
        covered = draft.audio_samples
        new_sound = room.first_sound(covered)
        pause_start = covered - int(draft.trailing_silence_ms * SAMPLE_RATE / 1000)
        if (
            new_sound is None
            or new_sound - pause_start < FREEZE_PAUSE_MS * SAMPLE_RATE // 1000
        ):
            return None
        margin = FREEZE_MIN_MARGIN_MS * SAMPLE_RATE // 1000
        cut = min(max(pause_start + margin, new_sound - margin), new_sound - FRAME_SAMPLES)
        cut -= cut % FRAME_SAMPLES
        if (cut - draft.chunk_start) * 1000 // SAMPLE_RATE < MIN_FREEZE_CHUNK_MS:
            return None
        # Audio after the cut is read again. What the draft already wrote must not be in it.
        if cut < covered and room.first_sound(cut) != new_sound:
            return None
        return draft, cut

    def _freeze_if_speech_went_on(
        self, sess: CohereSession, draft: DraftState, words: str
    ) -> None:
        """Freeze the finished sentence if `draft` continues it with another word."""
        if sess.sentence is None or sess.closed:
            return
        sentence, cut = sess.sentence
        before = _plain_words(sentence.text)
        if words == before:
            return
        sess.sentence = None
        rest = _frame_rms_slice(sess.audio_view(), cut, sess.sample_count)
        if (
            words.startswith(before + " ")
            and (sentence.chunk_start, sentence.clean_mode) == (draft.chunk_start, draft.clean_mode)
            and rest.peak >= WHOLE_SILENCE_RMS  # or the rest would be skipped as silence
        ):
            self._freeze(sess, sentence, cut)

    @staticmethod
    def _freeze(sess: CohereSession, draft: DraftState, cut_sample: int) -> None:
        sess.frozen_chunks.append(
            FrozenChunk(
                start=draft.chunk_start,
                end=cut_sample,
                clean_mode=draft.clean_mode,
                language=draft.language,
                tokens=draft.tokens,
                text=draft.text,
            )
        )
        sess.draft = None

    @staticmethod
    def _unwritten_since(room: Room, before: DraftState | None, draft: DraftState) -> int:
        """Where sounds without a word begin, for a draft with the same words as the one before."""
        if before is None or before.words_since != draft.words_since:
            return draft.words_since
        if (
            before.settled
            and draft.settled
            and not room.sounds_ms(before.audio_samples, draft.audio_samples)
        ):
            return draft.audio_samples  # two drafts of one pause agree
        return before.unwritten_since

    @staticmethod
    def _should_renew(sess: CohereSession, draft: DraftState) -> bool:
        """Whether a quiet pause needs another draft: the last one is old, or may lack a word."""
        age_ms = (sess.sample_count - draft.audio_samples) * 1000 // SAMPLE_RATE
        silent_ms = (sess.sample_count - draft.words_since) * 1000 // SAMPLE_RATE
        return silent_ms < PAUSE_RENEW_LIMIT_MS and (
            age_ms >= PAUSE_RENEW_MS or _left_sounds_out(draft, sess.room)
        )

    @staticmethod
    def _nobody_speaks(sess: CohereSession, full_rms: np.ndarray) -> bool:
        """Whether there was no new word for 10 s, and nothing as loud as speech right now."""
        if sess.room is None or not full_rms.size:
            return False
        silent_ms = (sess.sample_count - sess.last_word) * 1000 // SAMPLE_RATE
        return bool(
            silent_ms >= PAUSE_RENEW_LIMIT_MS
            and full_rms[-1] < SPEECH_AGAIN_RATIO * sess._max_frame_rms
        )

    def _eval_preview_schedule(
        self, sess: CohereSession, elapsed_ms: int
    ) -> tuple[bool, int, float]:
        """Decide whether to schedule a preview, returning `(should_sched, active_start, trail_sil_ms)`.

        Computes `active_rms` and `adaptive_silence_threshold` at most once per chunk so
        `push_audio` does not re-scan the session RMS array when scheduling a preview.
        """
        if elapsed_ms < FIRST_DRAFT_MS or sess.in_flight:
            return False, 0, 0

        active_start = sess.active_chunk_start()
        active_samples = sess.sample_count - active_start
        active_elapsed_ms = (active_samples * 1000) // SAMPLE_RATE
        gap_ms = elapsed_ms - sess.last_draft_sched_ms
        # Spacing between mid-speech drafts: 200 ms when the text is shown, sparser when hidden.
        # A finished sentence waiting for the next draft to prove that speech went on is part of
        # pause handling, so it keeps the regular spacing and freezes as early as before.
        step_ms = (
            DRAFT_STEP_MS
            if sess.want_draft or sess.sentence is not None
            else HIDDEN_DRAFT_STEP_MS
        )
        if sess.draft is not None and sess.draft.settled and gap_ms < PAUSE_DRAFT_STEP_MS:
            return False, active_start, 0

        full_rms = sess.rms_view()
        if gap_ms < PAUSE_RENEW_MS and self._nobody_speaks(sess, full_rms):
            return False, active_start, 0
        # Before the next regular draft, only a newly settled pause can
        # trigger an unsettled draft. A loud last complete frame rules that
        # out even with the maximum noise floor and up to 319 quiet samples.
        if (
            gap_ms < step_ms
            and sess.draft is not None
            and not sess.draft.settled
            and active_start % FRAME_SAMPLES == 0
            and active_samples >= FRAME_SAMPLES
            and full_rms[-1] >= NOISE_FLOOR_MAX_CAP
            and (sess.room is None or sess.room.quiet_ms() < SETTLE_SILENCE_MS)
        ):
            return False, active_start, 0

        audio_view = sess.audio_view()
        active_rms = _frame_rms_slice(audio_view, active_start, sess.sample_count, full_rms)

        if sess.draft is None:
            if active_rms.peak < WHOLE_SILENCE_RMS:
                return False, active_start, 0
            if sess.frozen_chunks:
                due = active_elapsed_ms >= step_ms
            else:
                due = gap_ms >= step_ms or sess.last_draft_sched_ms == 0
            if not due:
                return False, active_start, 0
            threshold = adaptive_silence_threshold(active_rms.peak, active_rms.complete)
            return True, active_start, sess.quiet_ms(active_rms, threshold)

        peak_rms = max(sess.draft.peak_rms, active_rms.peak)
        thresh = adaptive_silence_threshold(peak_rms, active_rms.complete)
        if sess.draft.settled:
            # Avoid a new preview while the same quiet pause continues.
            covered = sess.draft.audio_samples
            if sess.room is not None and sess.room.known:
                if sess.room.first_sound(covered) is None:
                    if not self._should_renew(sess, sess.draft):
                        return False, active_start, 0
                    return True, active_start, sess.quiet_ms(active_rms, thresh)
            elif _pause_continues(audio_view, active_start, covered, thresh, full_rms):
                return False, active_start, 0
            if sess.room is not None:
                # A click during the pause leaves the cut before it valid.
                sess.sentence = self._finished_sentence(sess, sess.draft) or sess.sentence
                return True, active_start, sess.quiet_ms(active_rms, thresh)
            # Only complete frames can establish the duration of the cut.
            # A soft or partial resumption still wakes verification even if
            # it cannot justify reusing an earlier sentence.
            if self._maybe_freeze_settled_sentence(sess, active_rms, active_start, thresh):
                start = sess.active_chunk_start()
                if (sess.sample_count - start) * 1000 < DRAFT_STEP_MS * SAMPLE_RATE:
                    return False, start, 0
                tail = _frame_rms_slice(audio_view, start, sess.sample_count, full_rms)
                threshold = adaptive_silence_threshold(tail.peak, tail.complete)
                return True, start, tail.trailing_ms(threshold)
            return True, active_start, active_rms.trailing_ms(thresh)

        tsil_now = sess.quiet_ms(active_rms, thresh)
        snap_tsil = tsil_now if active_rms.peak >= WHOLE_SILENCE_RMS else 0

        if tsil_now >= SETTLE_SILENCE_MS:
            # First time crossing into settled silence since this unsettled draft: fire the
            # settling draft IMMEDIATELY (no 220 ms refractory delay!) so Stop hits SPEAKER <1 ms.
            if sess.draft.trailing_silence_ms < SETTLE_SILENCE_MS:
                return True, active_start, snap_tsil
            if gap_ms >= PAUSE_DRAFT_STEP_MS:
                return True, active_start, snap_tsil
            return False, active_start, 0

        if gap_ms >= step_ms:
            # Pause coalescing: if speaker is close to settling (120..179 ms), defer up to 60 ms
            # so we settle in one shot at SETTLE_SILENCE_MS without stalling short inter-word gaps.
            if (
                PAUSE_COALESCE_MAX_DEFER_MS > 0
                and PAUSE_COALESCE_MIN_SILENCE_MS <= tsil_now < SETTLE_SILENCE_MS
                and gap_ms < step_ms + PAUSE_COALESCE_MAX_DEFER_MS
            ):
                return False, active_start, 0
            return True, active_start, snap_tsil

        return False, active_start, 0

    def _should_schedule_preview(self, sess: CohereSession, elapsed_ms: int) -> bool:
        return self._eval_preview_schedule(sess, elapsed_ms)[0]

    def _can_adopt_inflight_preview(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        full_rms: np.ndarray,
        clean_mode: bool,
    ) -> bool:
        """Return True iff an already-running preview should finish instead of being aborted.

        Strictly safe in two cases matching `can_fast_accept_draft`:
        1. Exact sample match (`in_flight_samples == len(audio)`): the in-flight preview is
           already transcribing the exact final audio buffer in the requested mode.
        2. Settled silent tail: the in-flight preview already has >=SETTLE_SILENCE_MS of
           trailing silence at its right edge and the remaining uncovered tail stays strictly
           below the adaptive silence threshold (so letting it finish yields `Decision.SPEAKER`
           instead of aborting and re-encoding from scratch).
        """
        if not sess.in_flight or sess.in_flight_clean_mode != clean_mode:
            return False
        if sess.room is not None and can_fast_accept_draft(
            draft=sess.draft,
            audio=audio,
            active_start=sess.active_chunk_start(),
            clean_mode=clean_mode,
            language=self.language,
            full_rms=full_rms,
            room=sess.room,
        ):
            return False  # the finished draft already answers, so do not wait for a renewal
        total_samples = len(audio)
        in_samples = sess.in_flight_samples
        active_start = sess.in_flight_chunk_start
        if in_samples <= 0 or in_samples > total_samples or active_start > in_samples:
            return False
        if total_samples - active_start > cohere_v2.CHUNK_SECONDS * SAMPLE_RATE:
            return False
        if any(
            fc.clean_mode != clean_mode or fc.language != self.language
            for fc in sess.frozen_chunks
        ):
            return False
        if in_samples == total_samples:
            return True
        reuse = _settled_tail(
            audio,
            active_start,
            in_samples,
            sess.in_flight_trailing_silence_ms,
            full_rms,
            sess.room,
        )
        return reuse is Reuse.REUSED

    def push_audio(
        self,
        session_id: int,
        sample_offset: int,
        f32_bytes: memoryview,
        want_draft: bool,
        draft_cb,
        *,
        clean_mode: bool = False,
    ) -> None:
        """Append 16 kHz float32 samples and schedule a rolling draft preview if GPU is idle."""
        self._cancel_lazy_warm()
        sess = self._get_or_create(session_id, want_draft, clean_mode)
        with self.lock:
            if sess.closed or sess.stop_event.is_set():
                return
            if sample_offset != sess.sample_count:
                # Continuity gap; clear draft & frozen chunks so Stop triggers NEED_FULL.
                sess.draft = None
                sess.sentence = None
                sess.frozen_chunks.clear()
                return
            sess.append_f32_bytes(f32_bytes)
            sess.crc = crc32_bytes(f32_bytes, sess.crc)

            elapsed_ms = (sess.sample_count * 1000) // SAMPLE_RATE
            should_sched, active_start, snap_trail_sil = self._eval_preview_schedule(
                sess, elapsed_ms
            )
            if not should_sched:
                return
            sess.last_draft_sched_ms = elapsed_ms
            # Zero-copy immutable slice views (growable buffer reallocates on growth).
            snap_samples = sess.sample_count
            snap_audio = sess.audio_view(snap_samples)
            snap_rms = sess.rms_view(snap_samples)
            snap_clean = sess.clean_mode
            sess.in_flight = True
            sess.in_flight_samples = snap_samples
            sess.in_flight_chunk_start = active_start
            sess.in_flight_clean_mode = snap_clean
            sess.in_flight_trailing_silence_ms = snap_trail_sil

        self.executor.submit(
            self._run_preview_on_gpu,
            sess,
            snap_audio,
            snap_rms,
            snap_samples,
            snap_clean,
            draft_cb,
            snap_trail_sil,
        )

    def _mode_str(self, clean_mode: bool) -> str:
        return "clean" if clean_mode else "verbatim"

    def _resolve_chunk_spans(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        clean_mode: bool,
    ) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        """Preserve valid long-recording prefixes and split any >35 s active tail."""
        valid_frozen: list[FrozenChunk] = []
        expected_start = 0
        total = len(audio)
        for fc in sess.frozen_chunks:
            if (
                fc.start == expected_start
                and fc.end > fc.start
                and fc.end <= total
                and fc.clean_mode == clean_mode
                and fc.language == self.language
            ):
                valid_frozen.append(fc)
                expected_start = fc.end
            else:
                break
        sess.frozen_chunks = valid_frozen

        frozen_end = valid_frozen[-1].end if valid_frozen else 0
        tail_spans = cohere_v2.split_audio_chunks(audio[frozen_end:])
        if not tail_spans:
            if valid_frozen:
                return [(fc.start, fc.end) for fc in valid_frozen], (frozen_end, frozen_end)
            return [], (0, 0)
        shifted_tail = [(frozen_end + s, frozen_end + e) for s, e in tail_spans]
        prefix_spans = [(fc.start, fc.end) for fc in valid_frozen] + shifted_tail[:-1]
        return prefix_spans, shifted_tail[-1]

    def _encode_pipelined(
        self,
        audio: np.ndarray,
        *,
        check=None,
        sync_stride: int | None = None,
    ):
        """Encode audio without a trailing sync barrier on non-preemptible Stop paths.

        When `check is not None` (preemptible background previews), keeps the trailing
        `mx.eval(memory)` sync so Stop can preempt cleanly between encoder and decoder
        without waiting for an in-flight decoder Pass 1 command buffer.
        """
        assert self.model is not None
        if (
            check is None
            and isinstance(self.model, cohere_v2.CohereAsrV2Model)
            and cohere_v2.resolve_stop_pipeline()
        ):
            return self.model.encode(
                audio, check=None, sync_stride=sync_stride, sync=False
            )
        return self.model.encode(audio, check=check, sync_stride=sync_stride)

    def _run_preview_on_gpu(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        full_rms: np.ndarray,
        snap_samples: int,
        clean_mode: bool,
        draft_cb,
        quiet_ms: float = 0.0,
    ) -> None:
        import mlx.core as mx

        assert self.model is not None
        t0 = perf_counter()
        interrupted = False
        ran_gpu = False

        def check(*pending, sync: bool = False):
            if sess.stop_event.is_set() or sess.clean_mode != clean_mode:
                raise Interrupted
            # An adopted preview already has the final input. Keep the cancellation
            # checks above, but let subsequent GPU submissions overlap on the same stream.
            if sync and not sess.closed:
                if pending:
                    # `mx.eval(*pending)` already synchronizes pending arrays; no extra sync needed.
                    mx.eval(*pending)
                else:
                    self.sync()
                if sess.stop_event.is_set():
                    raise Interrupted

        try:
            if sess.stop_event.is_set():
                interrupted = True
                return
            sess.pulse_updates += 1
            prompt_ids = self.model.prompt_tokens(self.language, self._mode_str(clean_mode))
            prefix_spans, (active_start, active_end) = self._resolve_chunk_spans(
                sess, audio, clean_mode
            )
            if active_end <= active_start:
                return

            # Freeze any newly completed >35 s prefix chunks incrementally.
            if prefix_spans:
                p_enc, p_dec = self._ensure_frozen_chunks(
                    sess, audio, prefix_spans, prompt_ids, clean_mode, check=check
                )
                if p_enc > 0.0 or p_dec > 0.0:
                    ran_gpu = True

            active_audio = audio[active_start:active_end]
            active_rms = _frame_rms_slice(audio, active_start, active_end, full_rms)
            active_peak = active_rms.peak
            if is_whole_audio_silent(active_audio, max_rms=active_peak):
                return

            prev_draft = sess.draft
            prev_tokens: tuple[int, ...] = ()
            if (
                prev_draft is not None
                and prev_draft.chunk_start == active_start
                and prev_draft.clean_mode == clean_mode
                and prev_draft.language == self.language
            ):
                prev_tokens = prev_draft.tokens

            ran_gpu = True
            if isinstance(self.model, cohere_v2.CohereAsrV2Model):
                mem, val = self.model.encode(
                    active_audio, check=check, sync_stride=PREVIEW_SYNC_STRIDE, sync=False
                )
                # Keep the encoder/decoder barrier for ordinary previews. An adopted
                # one can continue straight into verification on the same MLX stream.
                if val is None:
                    check(mem, sync=True)
                else:
                    check(mem, val, sync=True)
            else:
                mem, val = self._encode_pipelined(
                    active_audio, check=check, sync_stride=PREVIEW_SYNC_STRIDE
                )
            verification = Verification() if prev_tokens else None
            if prev_tokens:
                assert prev_draft is not None
                toks = self.model.verify_and_continue(
                    mem, val, prompt_ids, prev_tokens, check=check,
                    older=prev_draft.older if sess.closed else (),
                    verification=verification,
                )
            else:
                toks = self.model.decode_greedy(mem, val, prompt_ids, check=check)

            if sess.stop_event.is_set():
                interrupted = True
                return

            active_text = self.model.decode_text(toks)
            thresh = adaptive_silence_threshold(active_peak, active_rms.complete)
            trail_sil = active_rms.trailing_ms(thresh)
            if sess.room is not None:
                # `push_audio` measured this snapshot. The room has moved on since.
                trail_sil = max(trail_sil, quiet_ms)
            settled = (
                bool(active_text)
                and not active_text.rstrip().endswith("-")
                and trail_sil >= SETTLE_SILENCE_MS
            )

            words = _plain_words(active_text)
            if not words:
                words_since = active_start
            elif (
                prev_draft is not None
                and prev_draft.chunk_start == active_start
                and _plain_words(prev_draft.text) == words
            ):
                words_since = prev_draft.words_since
            else:
                words_since = snap_samples

            next_draft = DraftState(
                chunk_start=active_start,
                audio_samples=snap_samples,
                tokens=tuple(toks),
                text=active_text,
                clean_mode=clean_mode,
                language=self.language,
                peak_rms=active_peak,
                trailing_silence_ms=trail_sil,
                settled=settled,
                words_since=words_since,
                unwritten_since=words_since,
                older=((prev_tokens,) + prev_draft.older[:5] if prev_tokens and prev_draft else ()),
                verification_flags=verification.flags(prev_tokens, toks) if verification else 0,
            )
            with self.lock:
                if words and words_since == snap_samples:
                    sess.last_word = snap_samples
                elif sess.room is not None:
                    next_draft.unwritten_since = self._unwritten_since(
                        sess.room, prev_draft, next_draft
                    )
                # An adopted preview may still seed finalization after Stop, but a
                # canceled or superseded preview must never replace the new state.
                if sess.stop_event.is_set() or sess.clean_mode != clean_mode:
                    interrupted = True
                    return
                sess.draft = next_draft
                sess.commit_updates += 1
                combined_text = cohere_v2.join_segment_texts(
                    [c.text for c in sess.frozen_chunks] + [active_text],
                    language=self.language,
                )
                if sess.room is not None:
                    sess.room.learn(words_since, snap_samples)
                    self._freeze_if_speech_went_on(sess, next_draft, words)
                if not sess.want_draft or sess.closed or not draft_cb:
                    return
                if not combined_text or combined_text == sess.last_emitted_text:
                    return
                sess.draft_rev += 1
                sess.last_emitted_text = combined_text
            # Never hold the scheduler lock across a potentially blocking socket write.
            draft_cb(sess.session_id, sess.draft_rev, combined_text)
        except Interrupted:
            interrupted = True
        except Exception as exc:
            print(
                f"cohere preview warning: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            # Skip GPU sync on preemption, adopted finishes, or no-op previews so
            # `_finish_on_gpu` begins immediately.
            if ran_gpu and not interrupted and not sess.stop_event.is_set() and not sess.closed:
                self.sync()
            sess.preview_work_ms += (perf_counter() - t0) * 1000.0
            with self.lock:
                sess.in_flight = False
                sess.in_flight_samples = 0
                sess.in_flight_trailing_silence_ms = 0

    def _ensure_frozen_chunks(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        prefix_spans: list[tuple[int, int]],
        prompt_ids: list[int],
        clean_mode: bool,
        *,
        check=None,
    ) -> tuple[float, float]:
        """Ensure all completed prefix chunks (< active chunk) are transcribed in `clean_mode`."""
        assert self.model is not None
        enc_ms = 0.0
        dec_ms = 0.0

        # Discard frozen chunks if mode/language/boundaries no longer match.
        valid_frozen: list[FrozenChunk] = []
        for idx, (s, e) in enumerate(prefix_spans):
            if idx < len(sess.frozen_chunks):
                fc = sess.frozen_chunks[idx]
                if (
                    fc.start == s
                    and fc.end == e
                    and fc.clean_mode == clean_mode
                    and fc.language == self.language
                ):
                    valid_frozen.append(fc)
                    continue
            break
        sess.frozen_chunks = valid_frozen

        for s, e in prefix_spans[len(sess.frozen_chunks) :]:
            chunk_audio = audio[s:e]
            if is_whole_audio_silent(chunk_audio):
                toks: list[int] = []
                text = ""
            else:
                t_e0 = perf_counter()
                mem, val = self._encode_pipelined(
                    chunk_audio,
                    check=check,
                    sync_stride=PREVIEW_SYNC_STRIDE if check is not None else None,
                )
                enc_ms += (perf_counter() - t_e0) * 1000.0

                t_d0 = perf_counter()
                seed: tuple[int, ...] = ()
                if (
                    sess.draft is not None
                    and sess.draft.chunk_start == s
                    and sess.draft.clean_mode == clean_mode
                    and sess.draft.language == self.language
                ):
                    seed = sess.draft.tokens
                if seed:
                    toks = self.model.verify_and_continue(
                        mem, val, prompt_ids, seed, check=check
                    )
                else:
                    toks = self.model.decode_greedy(mem, val, prompt_ids, check=check)
                dec_ms += (perf_counter() - t_d0) * 1000.0
                text = self.model.decode_text(toks)
            sess.frozen_chunks.append(
                FrozenChunk(
                    start=s,
                    end=e,
                    clean_mode=clean_mode,
                    language=self.language,
                    tokens=tuple(toks),
                    text=text,
                )
            )
            if sess.draft is not None and sess.draft.chunk_start == s:
                sess.draft = None
        return enc_ms, dec_ms

    def finish_tail(
        self,
        session_id: int,
        total_samples: int,
        expected_crc: int,
        tail_bytes: memoryview,
        *,
        clean_mode: bool = False,
    ) -> tuple[str | None, FinalMetrics | None]:
        """Immediately preempt running preview, validate CRC, and finalize transcription.

        Returns `(None, None)` on sample-count or CRC-32 mismatch (caller sends `NEED_FULL`).
        """
        t_queued = perf_counter()
        self._cancel_lazy_warm()
        with self.lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                if (
                    total_samples == len(tail_bytes) // 4
                    and crc32_bytes(tail_bytes) == expected_crc
                ):
                    sess = CohereSession(session_id=session_id, clean_mode=clean_mode)
                    sess.append_f32_bytes(tail_bytes)
                    sess.crc = expected_crc
                    self.sessions[session_id] = sess
                else:
                    return None, None
            else:
                tail_samples = len(tail_bytes) // 4
                if sess.sample_count + tail_samples != total_samples:
                    sess.stop_event.set()
                    return None, None
                new_crc = crc32_bytes(tail_bytes, sess.crc)
                if new_crc != expected_crc:
                    sess.stop_event.set()
                    return None, None
                if tail_samples > 0:
                    sess.append_f32_bytes(tail_bytes)
                    sess.crc = new_crc
                # Only preempt the in-flight preview when it cannot be adopted verbatim as
                # the final settled result (avoids aborting & re-encoding an already-settling
                # silent-tail or exact-match preview right before Stop).
                if not self._can_adopt_inflight_preview(
                    sess, sess.audio_view(), sess.rms_view(), clean_mode
                ):
                    sess.stop_event.set()
            sess.closed = True
            # Zero-copy view: `sess.closed = True` guarantees no further writes.
            audio_view = sess.audio_view()
            rms_view = sess.rms_view()
            peak_all = sess.max_rms()
            profile = _StopProfile.capture(sess)

            # Reuse the published result while an obsolete renewal unwinds. Only
            # a simple single segment with a verified tail can skip the GPU owner.
            if (
                sess.in_flight and sess.stop_event.is_set()
                and sess.room is not None and not sess.frozen_chunks
                and total_samples <= cohere_v2.CHUNK_SECONDS * SAMPLE_RATE
                and sess.draft is not None
                and not is_whole_audio_silent(audio_view, max_rms=peak_all)
                and can_fast_accept_draft(
                    draft=sess.draft, audio=audio_view, active_start=0, clean_mode=clean_mode,
                    language=self.language, full_rms=rms_view, room=sess.room,
                )
            ):
                draft = sess.draft
                self.sessions.pop(session_id)
                text = cohere_v2.join_segment_texts([draft.text], language=self.language)
                metrics = FinalMetrics(
                    encode_ms=0.0, ctc_ms=0.0, score_ms=0.0, pending_ms=0.0,
                    total_engine_ms=(perf_counter() - t_queued) * 1000.0,
                    preview_work_ms=sess.preview_work_ms, phys_footprint_mb=phys_footprint_mb(),
                    pulse_updates=sess.pulse_updates, commit_updates=sess.commit_updates,
                    decision_code=int(Decision.SPEAKER), streamed=1, output_tokens=len(draft.tokens),
                    total_samples_16k=total_samples, reuse_code=int(Reuse.REUSED), over_limit_db=0.0,
                    response_flags=STOP_PROFILE | PREVIEW_STATE["bypass"],
                )
                if self.profile_replay:
                    energy = _frame_rms_slice(audio_view, 0, total_samples, rms_view)
                    profile.emit(metrics, total_samples, energy, draft.tokens, draft.tokens)
                return text, metrics

        fut = self.executor.submit(
            self._finish_on_gpu,
            sess,
            audio_view,
            rms_view,
            peak_all,
            clean_mode,
            t_queued,
            False,
            profile,
        )
        try:
            return fut.result()
        finally:
            with self.lock:
                if self.sessions.get(session_id) is sess:
                    self.sessions.pop(session_id)

    def finish_full(
        self,
        session_id: int,
        total_samples: int,
        expected_crc: int,
        full_bytes: memoryview,
        *,
        clean_mode: bool = False,
    ) -> tuple[str, FinalMetrics]:
        """Authoritative whole-audio transcription (used after `NEED_FULL` or direct CLI)."""
        t_queued = perf_counter()
        self._cancel_lazy_warm()
        if len(full_bytes) // 4 != total_samples or crc32_bytes(full_bytes) != expected_crc:
            raise ValueError("FullAudio CRC or length mismatch")
        with self.lock:
            sess = self.sessions.pop(session_id, None) or CohereSession(
                session_id=session_id, clean_mode=clean_mode
            )
            sess.stop_event.set()
            sess.closed = True
            sess.sample_count = total_samples
            profile = _StopProfile.capture(sess, force_whole=True) if self.profile_replay else None
        # Zero-copy when caller passes read-only bytes/memoryview; safe copy only if mutable.
        buf = full_bytes if full_bytes.readonly else bytes(full_bytes)
        audio_view = np.frombuffer(buf, dtype="<f4", count=total_samples)
        return self.executor.submit(
            self._finish_on_gpu,
            sess,
            audio_view,
            None,
            None,
            clean_mode,
            t_queued,
            True,
            profile,
        ).result()

    def cancel(self, session_id: int) -> None:
        """Immediately cancel and clean up an active recording session."""
        self._cancel_lazy_warm()
        with self.lock:
            sess = self.sessions.pop(session_id, None)
            if sess is not None:
                sess.stop_event.set()
                sess.closed = True

    def cancel_all(self) -> None:
        """Cancel and release all open recording sessions (e.g. on UDS disconnect)."""
        self._cancel_lazy_warm()
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
            for sess in sessions:
                sess.stop_event.set()
                sess.closed = True

    def _finish_on_gpu(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        full_rms: np.ndarray | None,
        peak_all: float | None,
        clean_mode: bool,
        t_queued: float,
        force_whole: bool = False,
        profile: _StopProfile | None = None,
    ) -> tuple[str, FinalMetrics]:
        assert self.model is not None
        t_start = perf_counter()
        pending_ms = (t_start - t_queued) * 1000.0
        preview = profile.preview_at_stop if profile is not None else "none"
        response_flags = STOP_PROFILE | PREVIEW_STATE[preview]

        if force_whole:
            sess.draft = None
            sess.frozen_chunks.clear()

        encode_ms = 0.0
        score_ms = 0.0
        decision = Decision.WHOLE
        streamed = 0
        output_tokens = 0
        text = ""
        active_start = 0
        active_rms = None
        reuse = Reuse.FULL_AUDIO if force_whole else Reuse.SILENCE
        over_limit_db = 0.0
        seed: tuple[int, ...] = ()
        toks: list[int] | tuple[int, ...] = ()

        if is_whole_audio_silent(audio, max_rms=peak_all):
            # Pure silence: skip model completely and return empty string in <1 ms.
            text = ""
            decision = Decision.WHOLE
            streamed = 0
            output_tokens = 0
        else:
            prompt_ids = self.model.prompt_tokens(self.language, self._mode_str(clean_mode))

            # Discard draft and frozen chunks immediately if clean_mode or language changed at Stop.
            draft = sess.draft
            mode_changed = draft is not None and (
                draft.clean_mode != clean_mode or draft.language != self.language
            )
            if mode_changed:
                draft = None
                sess.draft = None
                sess.frozen_chunks.clear()
            if any(
                fc.clean_mode != clean_mode or fc.language != self.language
                for fc in sess.frozen_chunks
            ):
                draft = None
                sess.draft = None
                sess.frozen_chunks.clear()

            prefix_spans, (active_start, active_end) = self._resolve_chunk_spans(
                sess, audio, clean_mode
            )

            if prefix_spans:
                p_enc, p_dec = self._ensure_frozen_chunks(
                    sess, audio, prefix_spans, prompt_ids, clean_mode, check=None
                )
                encode_ms += p_enc
                score_ms += p_dec
                # Refresh local draft in case _ensure_frozen_chunks consumed it.
                draft = sess.draft

            prefix_texts = [fc.text for fc in sess.frozen_chunks]
            prefix_tokens = sum(len(fc.tokens) for fc in sess.frozen_chunks)

            active_audio = audio[active_start:active_end]
            active_rms = _frame_rms_slice(audio, active_start, active_end, full_rms)
            active_peak = active_rms.peak
            silent = is_whole_audio_silent(active_audio, max_rms=active_peak)
            if not silent and not force_whole:
                reuse = reuse_draft(
                    draft=draft,
                    audio=audio,
                    active_start=active_start,
                    clean_mode=clean_mode,
                    language=self.language,
                    full_rms=full_rms,
                    room=sess.room,
                )
                if mode_changed:
                    reuse = Reuse.MODE_CHANGED

            if silent:
                active_text = ""
                active_tokens = 0
                decision = Decision.SPEAKER if prefix_spans else Decision.WHOLE
                streamed = 1 if prefix_spans else 0
            elif reuse is Reuse.REUSED:
                assert draft is not None
                active_text = draft.text
                active_tokens = len(draft.tokens)
                seed = toks = draft.tokens
                if preview == "adopt":
                    response_flags |= draft.verification_flags
                decision = Decision.SPEAKER
                streamed = 1
            else:
                t_e0 = perf_counter()
                mem, val = self._encode_pipelined(active_audio, check=None)
                encode_ms += (perf_counter() - t_e0) * 1000.0

                t_s0 = perf_counter()
                usable_draft = (
                    draft is not None
                    and draft.chunk_start == active_start
                    and draft.clean_mode == clean_mode
                    and draft.language == self.language
                    and len(draft.tokens) > 0
                )
                if usable_draft:
                    assert draft is not None
                    seed = draft.tokens
                    verification = Verification()
                    toks = self.model.verify_and_continue(
                        mem, val, prompt_ids, seed, check=None,
                        older=draft.older, verification=verification,
                    )
                    response_flags |= verification.flags(seed, toks)
                    decision = Decision.SCORE
                    streamed = 1
                else:
                    toks = self.model.decode_greedy(mem, val, prompt_ids, check=None)
                    decision = Decision.WHOLE
                    streamed = 0
                score_ms += (perf_counter() - t_s0) * 1000.0
                active_text = self.model.decode_text(toks)
                active_tokens = len(toks)

            text = cohere_v2.join_segment_texts(
                prefix_texts + [active_text], language=self.language
            )
            output_tokens = prefix_tokens + active_tokens
            if draft is not None and sess.room is not None:
                heard = draft.audio_samples
                if reuse is Reuse.NOT_SETTLED:
                    settling = SETTLE_SILENCE_MS * SAMPLE_RATE // 1000
                    over_limit_db = sess.room.over_limit_db(heard - settling, heard)
                elif reuse in (Reuse.SOUND_AFTER_DRAFT, Reuse.SOUND_AT_STOP):
                    over_limit_db = sess.room.over_limit_db(heard, len(audio))

        # No redundant `self.sync()` here: CPU already holds materialized `text` (and on
        # `SPEAKER`/silence zero GPU ops ran). Any discarded speculative post-EOS `async_eval`
        # step finishes harmlessly on the FIFO default Metal stream while UDS delivers `FINAL_TEXT`.
        total_engine_ms = (perf_counter() - t_queued) * 1000.0
        metrics = FinalMetrics(
            encode_ms=encode_ms,
            ctc_ms=0.0,
            score_ms=score_ms,
            pending_ms=pending_ms,
            total_engine_ms=total_engine_ms,
            preview_work_ms=sess.preview_work_ms,
            phys_footprint_mb=phys_footprint_mb(),
            pulse_updates=sess.pulse_updates,
            commit_updates=sess.commit_updates,
            decision_code=int(decision),
            streamed=streamed,
            output_tokens=output_tokens,
            total_samples_16k=len(audio),
            reuse_code=int(reuse),
            over_limit_db=over_limit_db,
            response_flags=response_flags,
        )
        if self.profile_replay and profile is not None:
            profile.emit(metrics, len(audio) - active_start, active_rms, seed, toks)
        return text, metrics
