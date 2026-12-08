"""Rolling-draft streaming scheduler for Cohere Transcribe 2 (`cohere_asr_v2`).

Provides the UDS runtime interface (`warm`, `push_audio`,
`finish_tail`, `finish_full`, `cancel`) with:
- Incremental IEEE CRC-32 verification (returns `(None, None)` on mismatch to trigger `NEED_FULL`)
- Single-active-session isolation and immediate preemption on Stop/Cancel
- Zero-copy growable audio backing store and incremental 20 ms frame RMS tracking
- Bounded Apple Silicon wired memory residency (`mx.set_wired_limit`) and warm-cache retention
- DVFS-aware rolling background drafts (`200 ms` active cadence, `350 ms` first draft) that stay
  inside Apple Silicon CLPC's peak-clock window during speech while using zero idle power
- Immediate pause settling (`180 ms` silence), bounded pause-coalescing deferral (`120..179 ms`,
  <=60 ms) to prevent late-pause preemption stalls, quiet-resumption waking, and stationary room
  noise-floor adaptation for real MacBook microphones
- Split cold warmup: fast pre-`READY` core `3 s` bucket followed by cooperatively preemptible
  post-`READY` lazy warmup of remaining tile buckets (`11 s`, `6 s`, `1.5 s`)
- Safe sentence-boundary prefix freezing on completed `.`/`?`/`!` utterances separated by clear
  `>=600 ms` inter-sentence pauses, keeping active Stop chunks short and cutting preview GPU churn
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
from .protocol import Decision, FinalMetrics, crc32_bytes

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

# Stationary real-room microphone noise-floor adaptation (zero change on clean studio audio)
NOISE_FLOOR_MIN_FRAMES = 40  # >=0.8 s before estimating ambient noise floor
NOISE_FLOOR_WINDOW_FRAMES = 9  # 180 ms contiguous stationary window
NOISE_FLOOR_MIN_PEAK_RMS = 0.08  # require clear speech (>=-22 dBFS) before adapting above cap
NOISE_FLOOR_MAX_PEAK_RATIO = 0.05  # ambient floor must stay >=26 dB below peak speech
NOISE_FLOOR_MAX_RATIO = 1.45  # max/min flatness across contiguous 180 ms floor window
NOISE_FLOOR_MAX_CAP = 0.0095  # -40.4 dBFS hard ceiling (protects quiet trailing consonants)
NOISE_FLOOR_MULT = 1.35

# Safe sentence-boundary prefix freezing (never mid-clause; only completed .?! + >=600 ms pause)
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


def frame_rms_values(audio: np.ndarray) -> np.ndarray:
    """Compute per-20 ms frame RMS energy over 16 kHz float32 audio."""
    n = (len(audio) // FRAME_SAMPLES) * FRAME_SAMPLES
    if n == 0:
        if len(audio) == 0:
            return np.empty(0, dtype=np.float32)
        rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
        return np.array([rms], dtype=np.float32)
    frames = audio[:n].reshape(-1, FRAME_SAMPLES)
    return np.sqrt(np.mean(frames * frames, axis=1))


def max_frame_rms(audio: np.ndarray) -> float:
    """Return peak 20 ms frame RMS across `audio` (0.0 for empty audio)."""
    rms = frame_rms_values(audio)
    if rms.size == 0:
        return 0.0
    return float(np.max(rms))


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


def trailing_silence_ms(audio: np.ndarray, threshold: float) -> int:
    """Count contiguous silent 20 ms frames at the right edge of `audio`."""
    return trailing_silence_ms_from_rms(frame_rms_values(audio), threshold)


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


def _frame_rms_slice(
    audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    full_rms: np.ndarray | None,
) -> np.ndarray:
    """Slice precomputed 20 ms frame RMS when frame-aligned, else compute directly."""
    if (
        full_rms is not None
        and start_sample % FRAME_SAMPLES == 0
        and end_sample - start_sample >= FRAME_SAMPLES
    ):
        f0 = start_sample // FRAME_SAMPLES
        f1 = end_sample // FRAME_SAMPLES
        if f1 <= full_rms.size:
            return full_rms[f0:f1]
    return frame_rms_values(audio[start_sample:end_sample])


def _quiet_resume_threshold(
    audio: np.ndarray,
    active_start: int,
    draft_samples: int,
    thresh: float,
    full_rms: np.ndarray | None = None,
) -> float:
    """Compute settled-pause wake threshold for quiet speech resumption.

    Catches soft resumed speech on quiet mics down to `QUIET_RESUME_RATIO * thresh` while staying
    >=2x above the settled pause floor so stationary room noise never triggers false wakeups.
    """
    pause_start = max(
        active_start,
        draft_samples - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000,
    )
    pause_rms = _frame_rms_slice(audio, pause_start, draft_samples, full_rms)
    pause_peak = float(np.max(pause_rms)) if pause_rms.size else thresh
    return min(
        thresh,
        max(WHOLE_SILENCE_RMS * 2.0, thresh * QUIET_RESUME_RATIO, pause_peak * 2.0),
    )


def can_fast_accept_draft(
    *,
    draft: DraftState | None,
    audio: np.ndarray,
    active_start: int,
    clean_mode: bool,
    language: str,
    full_rms: np.ndarray | None = None,
) -> bool:
    """Return True iff `draft` can be accepted verbatim at Stop with zero accuracy loss.

    Two strictly safe paths:
    1. Exact sample match (`draft.audio_samples == len(audio)`): the draft already ran
       the full model on the exact final audio buffer in the requested mode/language.
    2. Settled trailing silence: the draft itself already observed >=SETTLE_SILENCE_MS of
       trailing silence after the last speech, the entire uncovered tail `[draft.audio_samples:]`
       stays below the adaptive silence threshold, total trailing silence is >=200 ms,
       and the draft does not end with a hyphenated partial word.
    """
    if draft is None:
        return False
    if draft.clean_mode != clean_mode or draft.language != language:
        return False
    if draft.chunk_start != active_start:
        return False
    total_samples = len(audio)
    if draft.audio_samples > total_samples:
        return False
    if draft.audio_samples == total_samples:
        return True
    if not draft.text or draft.text.rstrip().endswith("-"):
        return False
    if draft.trailing_silence_ms < SETTLE_SILENCE_MS:
        return False
    uncovered_samples = total_samples - draft.audio_samples
    uncovered_ms = (uncovered_samples * 1000) // SAMPLE_RATE
    if uncovered_ms > FAST_ACCEPT_MAX_UNCOVERED_MS:
        return False
    if draft.trailing_silence_ms + uncovered_ms < FAST_ACCEPT_TOTAL_SILENCE_MS:
        return False

    active_rms = _frame_rms_slice(audio, active_start, total_samples, full_rms)
    tail_rms = _frame_rms_slice(audio, draft.audio_samples, total_samples, full_rms)
    tail_peak = float(np.max(tail_rms)) if tail_rms.size else 0.0
    peak_rms = max(draft.peak_rms, tail_peak)
    thresh = adaptive_silence_threshold(peak_rms, active_rms)
    wake_thresh = _quiet_resume_threshold(
        audio, active_start, draft.audio_samples, thresh, full_rms
    )
    if tail_peak >= wake_thresh:
        return False
    # Re-verify the last SETTLE_SILENCE_MS inside the draft against the final clip threshold
    # in case peak_rms or noise floor was updated.
    check_start = max(
        active_start,
        draft.audio_samples - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000,
    )
    check_rms = _frame_rms_slice(audio, check_start, total_samples, full_rms)
    check_peak = float(np.max(check_rms)) if check_rms.size else 0.0
    return check_peak < thresh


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
    trailing_silence_ms: int
    settled: bool = False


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
    in_flight_trailing_silence_ms: int = 0
    closed: bool = False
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
        """Peak 20 ms frame RMS across all samples (handling clips < 20 ms cleanly)."""
        if self._rms_count > 0:
            return self._max_frame_rms
        if self.sample_count > 0 and self._audio_buf is not None:
            return max_frame_rms(self._audio_buf[: self.sample_count])
        return 0.0

    def active_chunk_start(self) -> int:
        return self.frozen_chunks[-1].end if self.frozen_chunks else 0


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
                for other_id, other in list(self.sessions.items()):
                    if other_id != session_id and not other.closed:
                        other.stop_event.set()
                        other.closed = True
                sess = CohereSession(
                    session_id=session_id,
                    want_draft=want_draft,
                    clean_mode=clean_mode,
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
        active_rms: np.ndarray,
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

        # Find the first newly active 20 ms frame after `draft.audio_samples`.
        draft_frame_end = (draft.audio_samples - active_start) // FRAME_SAMPLES
        if draft_frame_end <= 0 or draft_frame_end >= active_rms.size:
            return False
        tail_active = np.flatnonzero(active_rms[draft_frame_end:] >= thresh)
        if tail_active.size == 0:
            return False
        new_speech_frame = draft_frame_end + int(tail_active[0])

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

        chunk_ms = ((cut_sample - active_start) * 1000) // SAMPLE_RATE
        if chunk_ms < MIN_FREEZE_CHUNK_MS:
            return False

        sess.frozen_chunks.append(
            FrozenChunk(
                start=active_start,
                end=cut_sample,
                clean_mode=draft.clean_mode,
                language=draft.language,
                tokens=draft.tokens,
                text=draft.text,
            )
        )
        sess.draft = None
        return True

    def _eval_preview_schedule(
        self, sess: CohereSession, elapsed_ms: int
    ) -> tuple[bool, int, int]:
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

        audio_view = sess.audio_view()
        full_rms = sess.rms_view()
        active_rms = _frame_rms_slice(audio_view, active_start, sess.sample_count, full_rms)

        def _trail_sil_for(rms_arr: np.ndarray, peak: float | None = None, thresh: float | None = None) -> int:
            pk = (float(np.max(rms_arr)) if rms_arr.size else 0.0) if peak is None else peak
            if pk < WHOLE_SILENCE_RMS:
                return 0
            th = adaptive_silence_threshold(pk, rms_arr) if thresh is None else thresh
            return trailing_silence_ms_from_rms(rms_arr, th)

        if sess.draft is None:
            active_peak = float(np.max(active_rms)) if active_rms.size else 0.0
            if active_peak < WHOLE_SILENCE_RMS:
                return False, active_start, 0
            if sess.frozen_chunks:
                # Newly opened chunk after a frozen sentence: wait for meaningful speech duration.
                if active_elapsed_ms < DRAFT_STEP_MS:
                    return False, active_start, 0
                return True, active_start, _trail_sil_for(active_rms, peak=active_peak)
            if gap_ms >= DRAFT_STEP_MS or sess.last_draft_sched_ms == 0:
                return True, active_start, _trail_sil_for(active_rms, peak=active_peak)
            return False, active_start, 0

        # If the previous draft already settled into silence, stay idle while silence continues
        # to save GPU power and keep the GPU completely free for Stop.
        if sess.draft.settled:
            tail_rms = _frame_rms_slice(
                audio_view, sess.draft.audio_samples, sess.sample_count, full_rms
            )
            tail_peak = float(np.max(tail_rms)) if tail_rms.size else 0.0
            peak_rms = max(sess.draft.peak_rms, tail_peak)
            thresh = adaptive_silence_threshold(peak_rms, active_rms)
            wake_thresh = _quiet_resume_threshold(
                audio_view, active_start, sess.draft.audio_samples, thresh, full_rms
            )
            if tail_rms.size == 0 or tail_peak < wake_thresh:
                return False, active_start, 0
            # New speech energy arrived after a settled pause!
            if tail_peak >= thresh and self._maybe_freeze_settled_sentence(
                sess, active_rms, active_start, thresh
            ):
                # Completed sentence frozen; wait until new chunk accumulates enough speech.
                new_start = sess.active_chunk_start()
                new_active_ms = ((sess.sample_count - new_start) * 1000) // SAMPLE_RATE
                if new_active_ms < DRAFT_STEP_MS:
                    return False, new_start, 0
                new_rms = _frame_rms_slice(audio_view, new_start, sess.sample_count, full_rms)
                return True, new_start, _trail_sil_for(new_rms)
            if gap_ms >= PAUSE_DRAFT_STEP_MS:
                return True, active_start, _trail_sil_for(active_rms, peak=peak_rms, thresh=thresh)
            return False, active_start, 0

        # Unsettled draft: check current trailing silence using precomputed O(1)-slice frame RMS.
        active_peak = float(np.max(active_rms)) if active_rms.size else 0.0
        peak_rms = max(sess.draft.peak_rms, active_peak)
        thresh = adaptive_silence_threshold(peak_rms, active_rms)
        tsil_now = trailing_silence_ms_from_rms(active_rms, thresh)
        snap_tsil = tsil_now if active_peak >= WHOLE_SILENCE_RMS else 0

        if tsil_now >= SETTLE_SILENCE_MS:
            # First time crossing into settled silence since this unsettled draft: fire the
            # settling draft IMMEDIATELY (no 220 ms refractory delay!) so Stop hits SPEAKER <1 ms.
            if sess.draft.trailing_silence_ms < SETTLE_SILENCE_MS:
                return True, active_start, snap_tsil
            if gap_ms >= PAUSE_DRAFT_STEP_MS:
                return True, active_start, snap_tsil
            return False, active_start, 0

        if gap_ms >= DRAFT_STEP_MS:
            # Pause coalescing: if speaker is close to settling (120..179 ms), defer up to 60 ms
            # so we settle in one shot at SETTLE_SILENCE_MS without stalling short inter-word gaps.
            if (
                PAUSE_COALESCE_MAX_DEFER_MS > 0
                and PAUSE_COALESCE_MIN_SILENCE_MS <= tsil_now < SETTLE_SILENCE_MS
                and gap_ms < DRAFT_STEP_MS + PAUSE_COALESCE_MAX_DEFER_MS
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
        if sess.in_flight_trailing_silence_ms < SETTLE_SILENCE_MS:
            return False
        uncovered_ms = ((total_samples - in_samples) * 1000) // SAMPLE_RATE
        if uncovered_ms > FAST_ACCEPT_MAX_UNCOVERED_MS:
            return False
        if sess.in_flight_trailing_silence_ms + uncovered_ms < FAST_ACCEPT_TOTAL_SILENCE_MS:
            return False
        active_rms = _frame_rms_slice(audio, active_start, total_samples, full_rms)
        if active_rms.size == 0:
            return False
        peak_rms = float(np.max(active_rms))
        if peak_rms < WHOLE_SILENCE_RMS:
            return False
        thresh = adaptive_silence_threshold(peak_rms, active_rms)
        tail_rms = _frame_rms_slice(audio, in_samples, total_samples, full_rms)
        if tail_rms.size > 0 and float(np.max(tail_rms)) >= thresh:
            return False
        check_start = max(
            active_start,
            in_samples - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000,
        )
        check_rms = _frame_rms_slice(audio, check_start, total_samples, full_rms)
        return check_rms.size == 0 or float(np.max(check_rms)) < thresh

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
        )

    def _mode_str(self, clean_mode: bool) -> str:
        return "clean" if clean_mode else "verbatim"

    def _resolve_chunk_spans(
        self,
        sess: CohereSession,
        audio: np.ndarray,
        clean_mode: bool,
    ) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        """Preserve valid frozen sentence/chunk prefixes and split any >35 s active tail."""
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
    ) -> None:
        import mlx.core as mx

        assert self.model is not None
        t0 = perf_counter()
        interrupted = False
        ran_gpu = False

        def check(*pending, sync: bool = False):
            if sess.stop_event.is_set():
                raise Interrupted
            if sync:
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
            peak_all = float(np.max(full_rms)) if full_rms.size else max_frame_rms(audio)
            if is_whole_audio_silent(audio, max_rms=peak_all):
                return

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
            active_peak = float(np.max(active_rms)) if active_rms.size else max_frame_rms(active_audio)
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
            mem, val = self._encode_pipelined(
                active_audio, check=check, sync_stride=PREVIEW_SYNC_STRIDE
            )
            if prev_tokens:
                toks = self.model.verify_and_continue(
                    mem, val, prompt_ids, prev_tokens, check=check
                )
            else:
                toks = self.model.decode_greedy(mem, val, prompt_ids, check=check)

            if sess.stop_event.is_set():
                interrupted = True
                return

            active_text = self.model.decode_text(toks)
            thresh = adaptive_silence_threshold(active_peak, active_rms)
            trail_sil = trailing_silence_ms_from_rms(active_rms, thresh)
            settled = (
                bool(active_text)
                and not active_text.rstrip().endswith("-")
                and trail_sil >= SETTLE_SILENCE_MS
            )

            sess.draft = DraftState(
                chunk_start=active_start,
                audio_samples=snap_samples,
                tokens=tuple(toks),
                text=active_text,
                clean_mode=clean_mode,
                language=self.language,
                peak_rms=active_peak,
                trailing_silence_ms=trail_sil,
                settled=settled,
            )
            sess.commit_updates += 1

            combined_text = cohere_v2.join_segment_texts(
                [c.text for c in sess.frozen_chunks] + [active_text],
                language=self.language,
            )
            if (
                sess.want_draft
                and not sess.closed
                and draft_cb
                and combined_text
                and combined_text != sess.last_emitted_text
            ):
                sess.draft_rev += 1
                sess.last_emitted_text = combined_text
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

        fut = self.executor.submit(
            self._finish_on_gpu,
            sess,
            audio_view,
            rms_view,
            peak_all,
            clean_mode,
            t_queued,
            False,
        )
        try:
            return fut.result()
        finally:
            with self.lock:
                self.sessions.pop(session_id, None)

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
    ) -> tuple[str, FinalMetrics]:
        assert self.model is not None
        t_start = perf_counter()
        pending_ms = (t_start - t_queued) * 1000.0

        if force_whole:
            sess.draft = None
            sess.frozen_chunks.clear()

        encode_ms = 0.0
        score_ms = 0.0
        decision = Decision.WHOLE
        streamed = 0
        output_tokens = 0
        text = ""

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
            if draft is not None and (
                draft.clean_mode != clean_mode or draft.language != self.language
            ):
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
            active_peak = (
                float(np.max(active_rms))
                if active_rms.size
                else (max_frame_rms(active_audio) if len(active_audio) > 0 else 0.0)
            )

            if is_whole_audio_silent(active_audio, max_rms=active_peak):
                active_text = ""
                active_tokens = 0
                decision = Decision.SPEAKER if prefix_spans else Decision.WHOLE
                streamed = 1 if prefix_spans else 0
            elif can_fast_accept_draft(
                draft=draft,
                audio=audio,
                active_start=active_start,
                clean_mode=clean_mode,
                language=self.language,
                full_rms=full_rms,
            ):
                assert draft is not None
                active_text = draft.text
                active_tokens = len(draft.tokens)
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
                    toks = self.model.verify_and_continue(
                        mem, val, prompt_ids, draft.tokens, check=None
                    )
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
        )
        return text, metrics
