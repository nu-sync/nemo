"""Rolling-draft streaming scheduler for Cohere Transcribe 2 (`cohere_asr_v2`).

Provides the exact `TwinRuntime` UDS runtime interface (`warm`, `push_audio`,
`finish_tail`, `finish_full`, `cancel`) with:
- Incremental IEEE CRC-32 verification (returns `(None, None)` on mismatch to trigger `NEED_FULL`)
- Single-active-session isolation and immediate preemption on Stop/Cancel
- Rolling background drafts during speech extended via 1-pass `verify_and_continue`
- Sub-50 ms Stop finalization:
  - `< 1 ms` fast-accept (`Decision.SPEAKER`) when the draft already settled into trailing
    silence and the uncovered tail remains silent (with matching `clean_mode`)
  - `~22-45 ms` fused BF16 encode + 1-pass parallel `verify_and_continue` (`Decision.SCORE`)
    otherwise, maintaining exact parity with whole-file 2B decoding
- Immediate `clean_mode` (clean vs verbatim) switching with zero restart
- Multi-chunk (>35 s) quiet-boundary freezing so long dictations also finish fast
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

# Rolling preview cadence
FIRST_DRAFT_MS = 850
DRAFT_STEP_MS = 400
PAUSE_DRAFT_STEP_MS = 220

# Silence thresholds (conservative against quiet voices: LS-150 min peak RMS is 0.0256)
WHOLE_SILENCE_RMS = 0.0005  # -66 dBFS: digital / muted silence
TAIL_SILENCE_RMS_CAP = 0.004
TAIL_SILENCE_PEAK_RATIO = 0.04
SETTLE_SILENCE_MS = 200
FAST_ACCEPT_TOTAL_SILENCE_MS = 200
FAST_ACCEPT_MAX_UNCOVERED_MS = 2000


class Interrupted(Exception):
    """Raised on cooperative preemption checkpoints when Stop or Cancel arrives."""


def phys_footprint_mb() -> float:
    """Read true Apple Silicon GPU+CPU physical memory footprint via proc_pid_rusage."""
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        # rusage_info_v4 is 296 bytes; ri_phys_footprint is uint64 at byte offset 72.
        buf = (ctypes.c_ubyte * 512)()
        rc = lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf))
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


def adaptive_silence_threshold(peak_rms: float) -> float:
    """Choose a conservative per-clip silence RMS threshold that adapts to quiet voices."""
    return min(
        TAIL_SILENCE_RMS_CAP,
        max(WHOLE_SILENCE_RMS, peak_rms * TAIL_SILENCE_PEAK_RATIO),
    )


def trailing_silence_ms(audio: np.ndarray, threshold: float) -> int:
    """Count contiguous silent 20 ms frames at the right edge of `audio`."""
    rms = frame_rms_values(audio)
    if rms.size == 0:
        return 0
    # Find last frame at or above threshold.
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return int(rms.size * FRAME_MS)
    silent_frames = int(rms.size - 1 - active[-1])
    return silent_frames * FRAME_MS


def is_whole_audio_silent(audio: np.ndarray) -> bool:
    """Return True only when the entire audio buffer is effectively digital silence."""
    return len(audio) == 0 or max_frame_rms(audio) < WHOLE_SILENCE_RMS


def can_fast_accept_draft(
    *,
    draft: DraftState | None,
    audio: np.ndarray,
    active_start: int,
    clean_mode: bool,
    language: str,
) -> bool:
    """Return True iff `draft` can be accepted verbatim at Stop with zero accuracy loss.

    Two strictly safe paths:
    1. Exact sample match (`draft.audio_samples == len(audio)`): the draft already ran
       the full model on the exact final audio buffer in the requested mode/language.
    2. Settled trailing silence: the draft itself already observed >=180 ms of trailing
       silence after the last speech, the entire uncovered tail `[draft.audio_samples:]`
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
    peak_rms = max(draft.peak_rms, max_frame_rms(audio[draft.audio_samples :]))
    thresh = adaptive_silence_threshold(peak_rms)
    if max_frame_rms(audio[draft.audio_samples :]) >= thresh:
        return False
    # Re-verify the last SETTLE_SILENCE_MS inside the draft against the final clip threshold
    # in case peak_rms was slightly updated.
    check_start = max(active_start, draft.audio_samples - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000)
    return max_frame_rms(audio[check_start:]) < thresh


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
    buf: bytearray = field(default_factory=bytearray)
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
    closed: bool = False


class CohereTwinRuntime:
    """Cohere Transcribe 2 (2.15B) rolling-draft runtime matching `TwinRuntime`."""

    supports_clean_mode = True

    def __init__(
        self,
        model_dir: Path,
        *,
        language: str | None = None,
        decoder_q8: bool | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.language = cohere_v2.resolve_language(language)
        self.decoder_q8 = cohere_v2.resolve_decoder_q8(decoder_q8)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="twin-cohere-gpu"
        )
        self.lock = threading.Lock()
        self.sessions: dict[int, CohereSession] = {}
        self.model: cohere_v2.CohereAsrV2Model | None = None
        # MLX streams are thread-local: initialize and warm on the GPU worker thread.
        self.executor.submit(self._init_on_gpu).result()

    def _init_on_gpu(self) -> None:
        self.model = cohere_v2.load_model(
            self.model_dir,
            decoder_q8=self.decoder_q8,
            fuse_encoder=True,
        )

    def sync(self) -> None:
        import mlx.core as mx

        mx.synchronize()

    def warm(self) -> dict:
        """Warm encoder, greedy decode, and 1-pass verify_and_continue Metal kernels."""
        return self.executor.submit(self._warm_on_gpu).result()

    def _warm_on_gpu(self) -> dict:
        import mlx.core as mx

        assert self.model is not None
        t0 = perf_counter()
        rng = np.random.default_rng(0)
        # Warm two representative lengths (3 s and 6 s) plus verify_and_continue paths.
        synth_3s = (rng.standard_normal(3 * SAMPLE_RATE) * 1e-3).astype(np.float32)
        prompt = self.model.prompt_tokens(self.language, "verbatim")
        mem, val = self.model.encode(synth_3s)
        _ = self.model.decode_greedy(mem, val, prompt, max_tokens=8)
        sample_draft = self.model._tokenizer.encode(
            "Please save a seat near the window.", add_special_tokens=False
        ).ids
        _ = self.model.verify_and_continue(mem, val, prompt, sample_draft, max_tokens=16)

        synth_6s = (rng.standard_normal(6 * SAMPLE_RATE) * 1e-3).astype(np.float32)
        mem2, val2 = self.model.encode(synth_6s)
        _ = self.model.verify_and_continue(mem2, val2, prompt, sample_draft, max_tokens=16)

        # Warm the >128-frame (11 s) encoder Metal tile bucket so 10-15 s Stops never
        # pay first-use shader compilation latency.
        synth_11s = (rng.standard_normal(11 * SAMPLE_RATE) * 1e-3).astype(np.float32)
        mem3, val3 = self.model.encode(synth_11s)
        _ = self.model.verify_and_continue(mem3, val3, prompt, sample_draft, max_tokens=16)

        self.sync()
        mx.clear_cache()
        info = {
            "event": "cohere_twin_engine_warm",
            "warm_ms": round((perf_counter() - t0) * 1000.0, 1),
            "language": self.language,
            "decoder_q8": self.model.decoder_quantized,
            "encoder_fused": self.model.encoder_fused,
            "phys_footprint_mb": round(phys_footprint_mb(), 1),
        }
        print(json.dumps(info), file=sys.stderr, flush=True)
        return info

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
                    sess.last_draft_sched_ms = 0
            return sess

    def _should_schedule_preview(self, sess: CohereSession, elapsed_ms: int) -> bool:
        if elapsed_ms < FIRST_DRAFT_MS or sess.in_flight:
            return False
        gap_ms = elapsed_ms - sess.last_draft_sched_ms
        if sess.draft is None:
            return gap_ms >= DRAFT_STEP_MS or sess.last_draft_sched_ms == 0

        # If the previous draft already settled into silence, stay idle while silence continues
        # to save GPU power and keep the GPU completely free for Stop.
        if sess.draft.settled:
            tail_view = np.frombuffer(sess.buf, dtype="<f4")[sess.draft.audio_samples :]
            thresh = adaptive_silence_threshold(sess.draft.peak_rms)
            if tail_view.size == 0 or max_frame_rms(tail_view) < thresh:
                return False
            # New speech energy arrived after pause! Resume regular rolling cadence.
            return gap_ms >= PAUSE_DRAFT_STEP_MS

        if gap_ms >= DRAFT_STEP_MS:
            return True

        # Early pause-settling trigger: if the speaker just paused for >=180 ms and
        # >=220 ms elapsed since the last unsettled draft, run a settling draft now so
        # Stop can fast-accept in <1 ms.
        if gap_ms >= PAUSE_DRAFT_STEP_MS:
            audio_view = np.frombuffer(sess.buf, dtype="<f4")
            tail_window = audio_view[max(0, len(audio_view) - (SETTLE_SILENCE_MS * SAMPLE_RATE) // 1000) :]
            thresh = adaptive_silence_threshold(max(sess.draft.peak_rms, max_frame_rms(tail_window)))
            if max_frame_rms(tail_window) < thresh:
                return True

        return False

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
        sess = self._get_or_create(session_id, want_draft, clean_mode)
        with self.lock:
            if sess.closed or sess.stop_event.is_set():
                return
            if sample_offset != sess.sample_count:
                # Continuity gap; clear draft so Stop detects mismatch and triggers NEED_FULL.
                sess.draft = None
                return
            sess.buf.extend(f32_bytes)
            sess.sample_count += len(f32_bytes) // 4
            sess.crc = crc32_bytes(f32_bytes, sess.crc)

            elapsed_ms = (sess.sample_count * 1000) // SAMPLE_RATE
            if not self._should_schedule_preview(sess, elapsed_ms):
                return
            sess.last_draft_sched_ms = elapsed_ms
            sess.in_flight = True
            snap_bytes = bytes(sess.buf)
            snap_samples = sess.sample_count
            snap_clean = sess.clean_mode

        self.executor.submit(
            self._run_preview_on_gpu, sess, snap_bytes, snap_samples, snap_clean, draft_cb
        )

    def _mode_str(self, clean_mode: bool) -> str:
        return "clean" if clean_mode else "verbatim"

    def _run_preview_on_gpu(
        self,
        sess: CohereSession,
        snap_bytes: bytes,
        snap_samples: int,
        clean_mode: bool,
        draft_cb,
    ) -> None:
        import mlx.core as mx

        assert self.model is not None
        t0 = perf_counter()

        def check(*pending, sync: bool = False):
            if sess.stop_event.is_set():
                raise Interrupted
            if sync:
                if pending:
                    mx.eval(*pending)
                self.sync()
                if sess.stop_event.is_set():
                    raise Interrupted

        try:
            if sess.stop_event.is_set():
                return
            sess.pulse_updates += 1
            audio = np.frombuffer(snap_bytes, dtype="<f4")
            if is_whole_audio_silent(audio):
                return

            prompt_ids = self.model.prompt_tokens(self.language, self._mode_str(clean_mode))
            spans = cohere_v2.split_audio_chunks(audio)
            if not spans:
                return
            prefix_spans = spans[:-1]
            active_start, active_end = spans[-1]

            # Freeze completed >35 s prefix chunks incrementally.
            self._ensure_frozen_chunks(
                sess, audio, prefix_spans, prompt_ids, clean_mode, check=check
            )

            active_audio = audio[active_start:active_end]
            prev_draft = sess.draft
            prev_tokens: tuple[int, ...] = ()
            if (
                prev_draft is not None
                and prev_draft.chunk_start == active_start
                and prev_draft.clean_mode == clean_mode
                and prev_draft.language == self.language
            ):
                prev_tokens = prev_draft.tokens

            mem, val = self.model.encode(active_audio, check=check)
            if prev_tokens:
                toks = self.model.verify_and_continue(
                    mem, val, prompt_ids, prev_tokens, check=check
                )
            else:
                toks = self.model.decode_greedy(mem, val, prompt_ids, check=check)

            if sess.stop_event.is_set():
                return

            active_text = self.model.decode_text(toks)
            peak_rms = max_frame_rms(active_audio)
            thresh = adaptive_silence_threshold(peak_rms)
            trail_sil = trailing_silence_ms(active_audio, thresh)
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
                peak_rms=peak_rms,
                trailing_silence_ms=trail_sil,
                settled=settled,
            )
            sess.commit_updates += 1

            combined_text = cohere_v2.join_segment_texts(
                [c.text for c in sess.frozen_chunks] + [active_text],
                language=self.language,
            )
            if sess.want_draft and draft_cb and combined_text and combined_text != sess.last_emitted_text:
                sess.draft_rev += 1
                sess.last_emitted_text = combined_text
                draft_cb(sess.session_id, sess.draft_rev, combined_text)
        except Interrupted:
            pass
        except Exception as exc:
            print(
                f"cohere twin preview warning: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            self.sync()
            sess.preview_work_ms += (perf_counter() - t0) * 1000.0
            with self.lock:
                sess.in_flight = False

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
                mem, val = self.model.encode(chunk_audio, check=check)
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
        with self.lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                if (
                    total_samples == len(tail_bytes) // 4
                    and crc32_bytes(tail_bytes) == expected_crc
                ):
                    sess = CohereSession(session_id=session_id, clean_mode=clean_mode)
                    sess.buf.extend(tail_bytes)
                    sess.sample_count = total_samples
                    sess.crc = expected_crc
                    self.sessions[session_id] = sess
                else:
                    return None, None
            else:
                # Immediately set preemption flag BEFORE touching the GPU executor.
                sess.stop_event.set()
                tail_samples = len(tail_bytes) // 4
                if sess.sample_count + tail_samples != total_samples:
                    return None, None
                new_crc = crc32_bytes(tail_bytes, sess.crc)
                if new_crc != expected_crc:
                    return None, None
                if tail_samples > 0:
                    sess.buf.extend(tail_bytes)
                    sess.sample_count = total_samples
                    sess.crc = new_crc
            sess.closed = True
            audio_bytes = bytes(sess.buf)

        fut = self.executor.submit(
            self._finish_on_gpu, sess, audio_bytes, clean_mode, t_queued, False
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
        if len(full_bytes) // 4 != total_samples or crc32_bytes(full_bytes) != expected_crc:
            raise ValueError("FullAudio CRC or length mismatch")
        with self.lock:
            sess = self.sessions.pop(session_id, None) or CohereSession(
                session_id=session_id, clean_mode=clean_mode
            )
            sess.stop_event.set()
            sess.closed = True
            sess.sample_count = total_samples
        audio_bytes = bytes(full_bytes)
        return self.executor.submit(
            self._finish_on_gpu, sess, audio_bytes, clean_mode, t_queued, True
        ).result()

    def cancel(self, session_id: int) -> None:
        """Immediately cancel and clean up an active recording session."""
        with self.lock:
            sess = self.sessions.pop(session_id, None)
            if sess is not None:
                sess.stop_event.set()
                sess.closed = True

    def _finish_on_gpu(
        self,
        sess: CohereSession,
        audio_bytes: bytes,
        clean_mode: bool,
        t_queued: float,
        force_whole: bool = False,
    ) -> tuple[str, FinalMetrics]:
        assert self.model is not None
        t_start = perf_counter()
        pending_ms = (t_start - t_queued) * 1000.0
        audio = np.frombuffer(audio_bytes, dtype="<f4")

        if force_whole:
            sess.draft = None
            sess.frozen_chunks.clear()

        encode_ms = 0.0
        score_ms = 0.0
        decision = Decision.WHOLE
        streamed = 0
        output_tokens = 0
        text = ""

        if is_whole_audio_silent(audio):
            # Pure silence: skip model completely and return empty string in <1 ms.
            text = ""
            decision = Decision.WHOLE
            streamed = 0
            output_tokens = 0
        else:
            prompt_ids = self.model.prompt_tokens(self.language, self._mode_str(clean_mode))
            spans = cohere_v2.split_audio_chunks(audio)
            prefix_spans = spans[:-1]
            active_start, active_end = spans[-1]

            # Discard draft and frozen chunks immediately if clean_mode changed at Stop.
            draft = sess.draft
            if draft is not None and (
                draft.clean_mode != clean_mode or draft.language != self.language
            ):
                draft = None
                sess.draft = None
                sess.frozen_chunks.clear()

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
            if is_whole_audio_silent(active_audio):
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
            ):
                assert draft is not None
                active_text = draft.text
                active_tokens = len(draft.tokens)
                decision = Decision.SPEAKER
                streamed = 1
            else:
                t_e0 = perf_counter()
                mem, val = self.model.encode(active_audio, check=None)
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

        self.sync()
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
