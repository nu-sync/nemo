"""Two-Speed CTC-Gated Rolling Scheduler for Nemo Twin.

Decouples the cheap 250 ms live pulse (windowed 32L ASR + 0.8 ms / 0.11 GB CTC head)
from event-driven 6-expert 30B-A4B LLM commits (~5-7x per 10 s instead of 36x!), cutting
recording DRAM & battery by ~75-80% while keeping full 6-expert English accuracy and
sub-50 ms Stop-to-text latency even on abrupt human stops.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

from . import acoustic, ctc, kernels, scoring
from .protocol import Decision, FinalMetrics
from .scoring import Interrupted

SAMPLE_RATE = 16_000
PULSE_STEP_MS = 250
FIRST_IDLE_PULSE_STEP_MS = 200
PENDING_PULSE_STEP_MS = 150
FAST_PENDING_PULSE_STEP_MS = 100
FIRST_PULSE_MS = 500
FIRST_COMMIT_MS = 1000
MIN_INITIAL_COMMIT_ROWS = 13
COMMIT_WORD_BURST = 3
COMMIT_AGING_WAIT_MS = 350
COMMIT_STALE_GAP_MS = 450
COMMIT_MAX_GAP_MS = 1000
CLAUSE_PAUSE_MS = 150
PAUSE_CONFIRM_GAP_MS = 200
LONG_PAUSE_CONFIRM_GAP_MS = 450
PAUSE_CONFIRM_MAX_ATTEMPTS = 2
REFRESH_INTERVAL_MS = 12000
LONG_TEMPLATE_CUTOFF_MS = 12000
UNWINDOWED_COMMIT_MAX_RETAINED_ROWS = 192
BRIDGE_CAPTURE_MIN_OFFER = 28
BRIDGE_CAPTURE_IDLE_MIN_OFFER = 14
BRIDGE_CAPTURE_SYNC_MAX_GAP = 20
BRIDGE_CAPTURE_IDLE_MAX_GAP = 12
WINDOWED_STOP_KEEP_TAIL_CAP = 24
WINDOW_SECONDS = 100


def asr_overlap_rows(retained_rows: int) -> int:
    """Use 32 overlap rows (~2.56 s) so Conformer+CTC always receives >=44 rows when skipping,
    eliminating short-window CTC syllable stutters ("quicklyly", "exted") without adding
    encode latency to windowed CTC fast-accepts."""
    return 32


def commit_template_len(*, refresh: bool, elapsed_ms: int, template_len: int) -> int:
    """Keep the 8 fixed template rows in Bridge only on short (<12 s) non-refresh commits.
    On >=12 s clips (matching v1), recompute the 8 post-audio template rows fresh at Stop so
    final-word audio arriving after the last commit is never hidden behind frozen template K/V."""
    return 0 if (refresh or elapsed_ms >= LONG_TEMPLATE_CUTOFF_MS) else template_len


def should_use_unwindowed_commit(*, refresh: bool, retained_rows: int) -> bool:
    """Match v1's unwindowed recording commits on <=16 s prompts (eliminating windowed
    Conformer/Sortformer drift during 5-15 s clips and the first 16 s of long clips),
    while keeping fast CTC pulses and Stop finalization windowed."""
    return refresh or retained_rows <= UNWINDOWED_COMMIT_MAX_RETAINED_ROWS


def pause_confirm_gap_ms(elapsed_ms: int) -> int:
    """Use 200 ms pause confirmation on <=16 s utterances (catching short trailing silences)
    and 450 ms on long (>=16 s) utterances so short mid-passage breaths do not add commits."""
    return LONG_PAUSE_CONFIRM_GAP_MS if elapsed_ms >= 16000 else PAUSE_CONFIRM_GAP_MS


def should_confirm_pause_commit(
    *,
    saved_partial: bool,
    confirmed_30b: bool,
    confirm_attempts: int,
    has_uncommitted: bool,
    elapsed_ms: int,
    last_commit_ms: int,
    align_accepted: bool,
) -> bool:
    """Decide whether an idle pause pulse should run ONE confirming 30B commit.

    When CTC already accepts (`align_accepted=True`), Stage 2 `ctc_span` will fast-accept at
    Stop in ~15 ms with zero extra GPU work. When CTC disagrees (`ending_mismatch`,
    `weak_anchor`, or `acoustic_revision`), running a confirming 30B commit into the pause
    advances `saved.audio_samples` into silence for Stage 3 `SPEAKER`, verifies true 30B
    stability (`confirmed_30b`), refreshes `saved.ctc_words`, and fills `saved.bridge`.
    """
    return (
        not saved_partial
        and not confirmed_30b
        and confirm_attempts < PAUSE_CONFIRM_MAX_ATTEMPTS
        and not has_uncommitted
        and not align_accepted
        and (elapsed_ms - last_commit_ms) >= pause_confirm_gap_ms(elapsed_ms)
    )


def needs_bridge_capture(
    bridge: scoring.Bridge | None,
    *,
    offer_len: int,
    elapsed_ms: int = LONG_TEMPLATE_CUTOFF_MS,
    idle: bool = False,
    min_offer: int = BRIDGE_CAPTURE_MIN_OFFER,
    idle_min_offer: int = BRIDGE_CAPTURE_IDLE_MIN_OFFER,
    sync_max_gap: int = BRIDGE_CAPTURE_SYNC_MAX_GAP,
    idle_max_gap: int = BRIDGE_CAPTURE_IDLE_MAX_GAP,
) -> bool:
    """Decide whether to rebuild a shattered Bridge via `capture_bridge()`.

    - During active commits (`idle=False`): rebuild whenever a medium/long utterance
      (`elapsed_ms >= 8 s` and `offer_len > 28`) leaves `>20` unbridged tokens
      (`bridge.matched < offer_len - 20`), bounding worst-case Stop re-decode latency
      (fixes 175.wav 55/107, 179.wav 12/95, 177.wav 25/57, and 11-15 s early-edit shatters
      like 2902-9008-0013.wav) while skipping mild tail rewinds (`<=20` tokens).
    - On an idle pulse (`idle=True`, speaker paused): lazily repair shattered bridges (`>12`
      unbridged tokens, `offer_len > 14`) across both short and long clips without delaying active speech.
    """
    if idle:
        if offer_len <= idle_min_offer:
            return False
        return bridge is None or bridge.matched < offer_len - idle_max_gap
    if offer_len <= min_offer or elapsed_ms < 8000:
        return False
    return bridge is None or bridge.matched < offer_len - sync_max_gap


def stop_bridge_keep_tail(
    *,
    offer_len: int,
    alignment: ctc.SpanAlignment | None,
    windowed: bool,
) -> int:
    """Compute how many trailing tokens to keep unbridged at Stop from CTC alignment."""
    keep_tail = 4
    if alignment is not None and alignment.match_ratio < 0.85:
        est_unmatched = max(4, int(offer_len * (1.0 - alignment.match_ratio)) + 4)
        cap = WINDOWED_STOP_KEEP_TAIL_CAP if windowed else offer_len
        keep_tail = min(offer_len, est_unmatched, cap)
    return keep_tail


def ctc_warmup_drop_rows(skip_rows: int, overlap_rows: int) -> int:
    """Trim unconditioned left-edge warmup rows from windowed CTC text while retaining 12 rows
    before `retained_rows` plus the entire unfrozen tail."""
    if skip_rows <= 0 or overlap_rows <= 12:
        return 0
    return overlap_rows - 12


def count_uncommitted_words(
    saved_offer_text: str,
    saved_ctc_words: tuple[str, ...],
    cur_ctc_words: tuple[str, ...],
) -> int:
    """Count uncommitted spoken words relative to the last 30B commit.

    Skips redundant 30B commits when 30B already predicted CTC's trailing words ahead of the
    50M CTC head, while still catching repeated phrases and trailing word completions.
    """
    if not cur_ctc_words:
        return 0
    offer_words = ctc.normalize_words(saved_offer_text)
    new_words = ctc.count_new_words(saved_ctc_words, cur_ctc_words)
    if (
        new_words > 0
        and not saved_offer_text.endswith("-")
        and len(offer_words) >= 2
        and len(cur_ctc_words) >= 2
        and offer_words[-2:] == cur_ctc_words[-2:]
        and saved_ctc_words[-2:] != offer_words[-2:]
        and not any(
            cur_ctc_words[i : i + 2] == offer_words[-2:] for i in range(len(cur_ctc_words) - 2)
        )
    ):
        return 0
    if new_words > 0:
        return new_words
    # Catch cases where `count_new_words(saved_ctc_words, cur_ctc_words)` folded to 0 via
    # `edge_offset=1`, yet the final CTC word changed relative to `saved_ctc_words` and is
    # genuinely ahead of (or correcting) 30B's `saved_offer_text`:
    #   1. 30B dropped an early partial syllable ("garden." vs CTC "garden shhip" -> "garden shed").
    #   2. 30B guessed wrong on a partial prefix ("gate." vs CTC "g" -> "garden").
    #   3. 30B emitted a hyphenated or shorter prefix ("ex-" / "emerg-" / "late.") that CTC expanded.
    if (
        saved_ctc_words
        and cur_ctc_words[-1] != saved_ctc_words[-1]
        and (not offer_words or cur_ctc_words[-1] != offer_words[-1])
    ):
        offer_new = ctc.count_new_words(offer_words, cur_ctc_words) if offer_words else 0
        if (
            offer_new > 0
            or saved_offer_text.endswith("-")
            or cur_ctc_words[-1].startswith(saved_ctc_words[-1])
            or (
                offer_words
                and cur_ctc_words[-1].startswith(offer_words[-1])
                and len(cur_ctc_words[-1]) > len(offer_words[-1])
            )
        ):
            return max(1, offer_new)
    return 0


def pulse_step_ms(
    *,
    saved_exists: bool,
    has_uncommitted: bool,
    last_pulse_ms: int,
    last_commit_ms: int,
    needs_confirm: bool = False,
) -> int:
    """Choose the next ASR+CTC pulse interval: 250 ms settled idle (200 ms on the first idle
    pulse after an unconfirmed <16 s commit so pause confirmation finishes before short trailing
    silences end), 150 ms normal pending, and 100 ms fast pending when commit is stale."""
    if not saved_exists:
        return PENDING_PULSE_STEP_MS
    if not has_uncommitted:
        return FIRST_IDLE_PULSE_STEP_MS if needs_confirm else PULSE_STEP_MS
    stale = (last_pulse_ms - last_commit_ms) >= (COMMIT_STALE_GAP_MS - FAST_PENDING_PULSE_STEP_MS)
    return FAST_PENDING_PULSE_STEP_MS if stale else PENDING_PULSE_STEP_MS


def should_commit_pulse(
    *,
    saved_exists: bool,
    elapsed_ms: int,
    total_rows: int,
    ctc_words: tuple[str, ...],
    new_words: int,
    last_word_change_ms: int,
    last_commit_ms: int,
    uncommitted_since_ms: int | None = None,
) -> bool:
    """Decide whether a fast CTC pulse should escalate to a full 6-expert 30B commit."""
    if not saved_exists:
        return (
            elapsed_ms >= FIRST_COMMIT_MS
            and total_rows >= MIN_INITIAL_COMMIT_ROWS
            and len(ctc_words) >= 1
        )
    if new_words <= 0:
        return False
    # Do not let a 1-letter consonant onset fragment (e.g. "g" before "garden") trigger an early
    # 2-word burst commit that makes 30B guess the wrong word (e.g. "gate.").
    effective_burst = new_words
    if ctc_words and len(ctc_words[-1]) == 1 and ctc_words[-1] not in ("a", "i"):
        effective_burst = max(1, new_words - 1)
    if effective_burst >= COMMIT_WORD_BURST:
        return True
    pause_ready = elapsed_ms - last_word_change_ms >= CLAUSE_PAUSE_MS
    gap_ms = elapsed_ms - last_commit_ms
    wait_ms = (elapsed_ms - uncommitted_since_ms) if uncommitted_since_ms is not None else 0
    # Never commit a single evolving syllable on its very first pulse unless COMMIT_MAX_GAP_MS
    # elapsed; commit once aged >=350 ms, or after 1 fast pending pulse (>=100 ms) when the last
    # commit is already stale (>=450 ms) so abrupt stops stay fresh without inflating steady-speech commits.
    aging_ready = wait_ms >= COMMIT_AGING_WAIT_MS or (
        wait_ms >= FAST_PENDING_PULSE_STEP_MS and gap_ms >= COMMIT_STALE_GAP_MS
    )
    return pause_ready or aging_ready or gap_ms >= COMMIT_MAX_GAP_MS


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


@dataclass
class Publication:
    prefix: scoring.Prefix
    offer: tuple[int, ...]
    offer_text: str
    ctc_words: tuple[str, ...]
    audio_samples: int
    stable: bool = False
    confirmed_30b: bool = False
    confirm_attempts: int = 0
    bridge: scoring.Bridge | None = None
    partial: bool = False
    last_commit_ms: int = 0
    last_refresh_ms: int = 0


@dataclass
class RecordingSession:
    session_id: int
    want_draft: bool = False
    buf: bytearray = field(default_factory=bytearray)
    sample_count: int = 0
    crc: int = 0
    stop_event: threading.Event = field(default_factory=threading.Event)
    saved: Publication | None = None
    last_pulse_ms: int = 0
    last_ctc_tail: tuple[str, ...] = ()
    last_word_change_ms: int = 0
    uncommitted_since_ms: int | None = None
    has_uncommitted: bool = True
    pulse_updates: int = 0
    commit_updates: int = 0
    preview_work_ms: float = 0.0
    draft_rev: int = 0
    in_flight: bool = False
    closed: bool = False


class TwinRuntime:
    def __init__(self, model_dir: Path, *, use_fusions: bool = True, mtp_k: int | None = None):
        self.model_dir = model_dir
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="twin-gpu")
        self.lock = threading.Lock()
        self.sessions: dict[int, RecordingSession] = {}
        # MLX streams are thread-local: initialize the model and warm on the GPU worker thread.
        self.executor.submit(self._init_on_gpu, model_dir, use_fusions, mtp_k).result()

    def _init_on_gpu(self, model_dir: Path, use_fusions: bool, mtp_k: int | None):
        import mlx.core as mx

        sys.path.insert(0, str(model_dir))
        from nemo_mlx import pipeline, spec as nemo_spec

        self.tr = pipeline.Transcriber(model_dir, speculative=True)
        self.audio_start = self.tr.prompt_ids().index(self.tr.audio_token)
        self.template_len = len(self.tr.prompt_ids()) - self.audio_start - 1
        self.instructions = scoring.build_instructions(self.tr)
        self.ctc_weights = ctc.load_weights(model_dir / "ending/model-ctc-bf16.safetensors")

        self.use_fusions = False
        self.fusion_reason = "disabled"
        if use_fusions:
            ok, reason = kernels.verify_fused_math(self.tr)
            self.use_fusions = ok
            self.fusion_reason = reason

        # Probe higher MTP depth (k=2) cleanly for Stop decode tails.
        chosen_k = 1
        if mtp_k is not None:
            requested_k = max(1, min(3, mtp_k))
            if requested_k == 1 or nemo_spec.FUSED_SSM.get(requested_k + 1, False):
                chosen_k = requested_k
        elif nemo_spec.FUSED_SSM.get(3, False):
            # Verified bitwise exact M=3 fused SSM (k=2 drafts/round) cuts Stop decode passes!
            chosen_k = 2
        self.stop_mtp_k = chosen_k
        self.commit_mtp_k = chosen_k

        mx.clear_cache()

    def sync(self):
        import mlx.core as mx

        mx.synchronize(self.tr.gen_stream)
        mx.synchronize()

    def warm(self) -> dict:
        """Warm all Metal shaders on the dedicated GPU worker thread."""
        return self.executor.submit(self._warm_on_gpu).result()

    def _warm_on_gpu(self) -> dict:
        import mlx.core as mx
        import numpy as np

        t0 = perf_counter()
        synth_3s = np.zeros(3 * SAMPLE_RATE, dtype=np.float32)
        stage = acoustic.encode_asr_stage(
            self.tr, synth_3s, retained_rows=0, overlap_rows=0, allow_skip=False
        )
        if self.ctc_weights is not None:
            ctc.predict_text(stage.speech, self.ctc_weights)
        rows, _ = acoustic.complete_fusion(self.tr, stage, self.instructions.inputs, self.audio_start)
        scoring.whole_from_instructions(
            self.tr, self.instructions, rows, use_fusions=self.use_fusions, mtp_k=self.stop_mtp_k
        )
        fixed, _, _ = scoring.initial_commit(
            self.tr, self.instructions, rows, use_fusions=self.use_fusions, mtp_k=self.commit_mtp_k
        )
        offer = tuple(self.tr.tok.encode("One two three four five six.", add_special_tokens=False))
        synth_3_5s = np.zeros(int(3.5 * SAMPLE_RATE), dtype=np.float32)
        stage2 = acoustic.encode_asr_stage(
            self.tr,
            synth_3_5s,
            retained_rows=len(fixed.inputs) - self.audio_start,
            overlap_rows=16,
            allow_skip=True,
        )
        rows2, _ = acoustic.complete_fusion(self.tr, stage2, fixed.inputs, self.audio_start)
        scoring.score_commit_or_final(
            self.tr,
            rows2,
            fixed,
            offer,
            final=True,
            use_fusions=self.use_fusions,
            mtp_k=self.stop_mtp_k,
        )
        self.sync()
        mx.clear_cache()
        info = {
            "event": "twin_engine_warm",
            "warm_ms": round((perf_counter() - t0) * 1000.0, 1),
            "fusions": self.use_fusions,
            "fusion_reason": self.fusion_reason,
            "stop_mtp_k": self.stop_mtp_k,
            "ctc_loaded": self.ctc_weights is not None,
            "phys_footprint_mb": round(phys_footprint_mb(), 1),
        }
        print(json.dumps(info), file=sys.stderr, flush=True)
        return info

    def _get_or_create(self, session_id: int, want_draft: bool) -> RecordingSession:
        with self.lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                sess = RecordingSession(session_id=session_id, want_draft=want_draft)
                self.sessions[session_id] = sess
            return sess

    def push_audio(self, session_id: int, sample_offset: int, f32_bytes: memoryview, want_draft: bool, draft_cb):
        """Append 16 kHz float32 samples and schedule Two-Speed Pulse/Commit if GPU is idle."""
        from .protocol import crc32_bytes

        sess = self._get_or_create(session_id, want_draft)
        with self.lock:
            if sess.closed or sess.stop_event.is_set():
                return
            if sample_offset != sess.sample_count:
                # Continuity gap; mark closed for streaming so Stop requests FullAudio cleanly.
                sess.saved = None
                return
            sess.buf.extend(f32_bytes)
            sess.sample_count += len(f32_bytes) // 4
            sess.crc = crc32_bytes(f32_bytes, sess.crc)

            elapsed_ms = (sess.sample_count * 1000) // SAMPLE_RATE
            if elapsed_ms < FIRST_PULSE_MS or sess.in_flight:
                return
            step_ms = pulse_step_ms(
                saved_exists=sess.saved is not None,
                has_uncommitted=sess.has_uncommitted,
                last_pulse_ms=sess.last_pulse_ms,
                last_commit_ms=sess.saved.last_commit_ms if sess.saved is not None else 0,
                needs_confirm=(
                    sess.saved is not None
                    and elapsed_ms < 16000
                    and not sess.saved.stable
                    and not sess.saved.partial
                    and sess.saved.confirm_attempts < PAUSE_CONFIRM_MAX_ATTEMPTS
                ),
            )
            if elapsed_ms - sess.last_pulse_ms < step_ms:
                return
            sess.last_pulse_ms = elapsed_ms
            sess.in_flight = True
            # Snapshot contiguous numpy view up to current sample_count (zero extra audio resample!).
            snap_bytes = bytes(sess.buf)
            snap_samples = sess.sample_count

        self.executor.submit(self._run_pulse_and_maybe_commit, sess, snap_bytes, snap_samples, elapsed_ms, draft_cb)

    def _run_pulse_and_maybe_commit(self, sess: RecordingSession, snap_bytes: bytes, snap_samples: int, elapsed_ms: int, draft_cb):
        import mlx.core as mx
        import numpy as np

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
            audio = np.frombuffer(snap_bytes, dtype="<f4")
            saved = sess.saved
            retained_rows = (len(saved.prefix.inputs) - self.audio_start) if saved else 0
            # Windowed ASR-only pulse: keep 32 overlap rows for consistent windowed CTC context.
            overlap = asr_overlap_rows(retained_rows)
            allow_skip = saved is not None and elapsed_ms >= 3500

            stage = acoustic.encode_asr_stage(
                self.tr,
                audio,
                retained_rows=retained_rows,
                overlap_rows=overlap,
                allow_skip=allow_skip,
                check=check,
            )
            sess.pulse_updates += 1

            # Multi-window (>40 s) skips fast CTC pulse and falls back to periodic commit.
            pause_confirm = False
            if stage.multi_window or self.ctc_weights is None:
                need_commit = (
                    (saved is None and stage.total_rows >= MIN_INITIAL_COMMIT_ROWS)
                    or (saved is not None and elapsed_ms - saved.last_commit_ms >= COMMIT_MAX_GAP_MS)
                )
                sess.has_uncommitted = saved is None or not need_commit
                ctc_words: tuple[str, ...] = ()
            else:
                drop_rows = ctc_warmup_drop_rows(stage.skip_rows, stage.overlap_rows)
                ctc_text = ctc.predict_text(stage.speech, self.ctc_weights, drop_rows=drop_rows)
                ctc_words = ctc.normalize_words(ctc_text)
                ctc_tail = ctc_words[-2:]
                if ctc_tail != sess.last_ctc_tail:
                    sess.last_ctc_tail = ctc_tail
                    sess.last_word_change_ms = elapsed_ms

                if saved is None:
                    need_commit = should_commit_pulse(
                        saved_exists=False,
                        elapsed_ms=elapsed_ms,
                        total_rows=stage.total_rows,
                        ctc_words=ctc_words,
                        new_words=len(ctc_words),
                        last_word_change_ms=sess.last_word_change_ms,
                        last_commit_ms=0,
                    )
                    sess.has_uncommitted = True
                else:
                    new_words = count_uncommitted_words(saved.offer_text, saved.ctc_words, ctc_words)
                    if new_words > 0:
                        if sess.uncommitted_since_ms is None:
                            sess.uncommitted_since_ms = elapsed_ms
                    else:
                        sess.uncommitted_since_ms = None
                    need_commit = should_commit_pulse(
                        saved_exists=True,
                        elapsed_ms=elapsed_ms,
                        total_rows=stage.total_rows,
                        ctc_words=ctc_words,
                        new_words=new_words,
                        last_word_change_ms=sess.last_word_change_ms,
                        last_commit_ms=saved.last_commit_ms,
                        uncommitted_since_ms=sess.uncommitted_since_ms,
                    )
                    sess.has_uncommitted = new_words > 0
                    if not need_commit and new_words == 0 and elapsed_ms - saved.last_commit_ms >= pause_confirm_gap_ms(elapsed_ms):
                        pulse_align = ctc.align_span(
                            saved.offer_text,
                            ctc_text,
                            full_window=(stage.skip_rows == 0 and drop_rows == 0),
                            prev_ctc_words=saved.ctc_words,
                        )
                        if pulse_align.accepted:
                            saved.stable = True
                        elif should_confirm_pause_commit(
                            saved_partial=saved.partial,
                            confirmed_30b=saved.confirmed_30b,
                            confirm_attempts=saved.confirm_attempts,
                            has_uncommitted=False,
                            elapsed_ms=elapsed_ms,
                            last_commit_ms=saved.last_commit_ms,
                            align_accepted=False,
                        ):
                            need_commit = True
                            pause_confirm = True

            if not need_commit:
                # If the speaker paused and a previous commit left `saved.bridge` shattered,
                # repair Bridge lazily on this idle pulse without delaying active speech.
                if (
                    saved is not None
                    and not saved.partial
                    and not sess.has_uncommitted
                    and not sess.stop_event.is_set()
                    and needs_bridge_capture(
                        saved.bridge,
                        offer_len=len(saved.offer),
                        elapsed_ms=elapsed_ms,
                        idle=True,
                    )
                ):
                    try:
                        tpl = commit_template_len(
                            refresh=False,
                            elapsed_ms=saved.last_commit_ms,
                            template_len=self.template_len,
                        )
                        if saved.bridge is None or saved.bridge.template == tpl:
                            cap_stage = stage
                            if (
                                should_use_unwindowed_commit(refresh=False, retained_rows=retained_rows)
                                and cap_stage.skip_rows > 0
                            ):
                                cap_stage = acoustic.encode_asr_stage(
                                    self.tr,
                                    audio,
                                    retained_rows=0,
                                    overlap_rows=0,
                                    allow_skip=False,
                                    check=check,
                                )
                            rows, _ = acoustic.complete_fusion(
                                self.tr, cap_stage, saved.prefix.inputs, self.audio_start, check=check
                            )
                            rebuilt = scoring.capture_bridge(
                                self.tr,
                                rows,
                                saved.prefix,
                                saved.offer,
                                partial_bridge=saved.bridge,
                                template=tpl,
                                use_fusions=self.use_fusions,
                                check=check,
                            )
                            if rebuilt is not None:
                                saved.bridge = rebuilt
                    except Interrupted:
                        pass
                return

            # ---- Slow 30B-A4B Full 6-Expert Commit ----
            if sess.stop_event.is_set():
                return
            if saved is None:
                # Re-encode from frame 0 if stage had skipped anything, then run initial commit.
                rows, _ = acoustic.complete_fusion(
                    self.tr, stage, self.instructions.inputs, self.audio_start, check=check
                )
                fixed, offer, partial = scoring.initial_commit(
                    self.tr,
                    self.instructions,
                    rows,
                    use_fusions=self.use_fusions,
                    mtp_k=self.commit_mtp_k,
                    check=check,
                )
                if 0 < len(offer) < 512:
                    offer_text = self.tr.tok.decode(offer, skip_special_tokens=False).strip()
                    sess.saved = Publication(
                        prefix=fixed,
                        offer=offer,
                        offer_text=offer_text,
                        ctc_words=ctc_words,
                        audio_samples=snap_samples,
                        stable=False,
                        bridge=None,
                        partial=partial,
                        last_commit_ms=elapsed_ms,
                        last_refresh_ms=elapsed_ms,
                    )
                    sess.commit_updates += 1
                    sess.has_uncommitted = False
                    sess.uncommitted_since_ms = None
                    if sess.want_draft and draft_cb:
                        sess.draft_rev += 1
                        draft_cb(sess.session_id, sess.draft_rev, offer_text)
            else:
                refresh = (elapsed_ms - saved.last_refresh_ms >= REFRESH_INTERVAL_MS) and elapsed_ms >= 16000
                prefix = self.instructions if refresh else saved.prefix
                if should_use_unwindowed_commit(refresh=refresh, retained_rows=retained_rows) and stage.skip_rows > 0:
                    stage = acoustic.encode_asr_stage(
                        self.tr, audio, retained_rows=0, overlap_rows=0, allow_skip=False, check=check
                    )
                rows, _ = acoustic.complete_fusion(
                    self.tr, stage, prefix.inputs, self.audio_start, check=check
                )
                # Never freeze the 8 post-audio template rows on refreshes or >=12 s clips, and
                # NEVER insert stale Bridge projections during recording commits (cached K keys
                # carry baked-in RoPE positions from the commit's audio length; inserting them
                # across growing audio collides with new audio RoPE positions). Bridge is inserted
                # ONLY at Stop finalization, where audio grew by only a few rows.
                template = commit_template_len(
                    refresh=refresh,
                    elapsed_ms=elapsed_ms,
                    template_len=self.template_len,
                )
                offer, fixed, bridge = scoring.score_commit_or_final(
                    self.tr,
                    rows,
                    prefix,
                    saved.offer,
                    final=False,
                    use_fusions=self.use_fusions,
                    template=template,
                    mtp_k=self.commit_mtp_k,
                    check=check,
                )
                if 0 < len(offer) < 512:
                    offer_text = self.tr.tok.decode(offer, skip_special_tokens=False).strip()
                    same_offer = offer == saved.offer
                    pub = Publication(
                        prefix=fixed,
                        offer=offer,
                        offer_text=offer_text,
                        ctc_words=ctc_words,
                        audio_samples=snap_samples,
                        stable=same_offer,
                        confirmed_30b=same_offer,
                        confirm_attempts=(saved.confirm_attempts + 1) if pause_confirm else 0,
                        bridge=bridge,
                        partial=False,
                        last_commit_ms=elapsed_ms,
                        last_refresh_ms=elapsed_ms if refresh else saved.last_refresh_ms,
                    )
                    sess.saved = pub
                    sess.commit_updates += 1
                    sess.has_uncommitted = False
                    sess.uncommitted_since_ms = None
                    if sess.want_draft and draft_cb and offer != saved.offer:
                        sess.draft_rev += 1
                        draft_cb(sess.session_id, sess.draft_rev, offer_text)
                    # Publish BEFORE optional bridge capture so an interrupted capture never
                    # discards the strictly verified commit above. During active speech, only
                    # repair catastrophic (>50%) shatters synchronously; milder shatters repair
                    # lazily on the next idle pulse.
                    if (
                        needs_bridge_capture(
                            bridge,
                            offer_len=len(offer),
                            elapsed_ms=elapsed_ms,
                            idle=False,
                        )
                        and not sess.stop_event.is_set()
                    ):
                        try:
                            rebuilt = scoring.capture_bridge(
                                self.tr,
                                rows,
                                fixed,
                                offer,
                                partial_bridge=bridge,
                                template=template,
                                use_fusions=self.use_fusions,
                                check=check,
                            )
                            if rebuilt is not None:
                                pub.bridge = rebuilt
                        except Interrupted:
                            pass
        except Interrupted:
            pass
        except Exception as exc:
            print(f"twin pulse/commit warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        finally:
            self.sync()
            sess.preview_work_ms += (perf_counter() - t0) * 1000.0
            with self.lock:
                sess.in_flight = False

    def finish_tail(self, session_id: int, total_samples: int, expected_crc: int, tail_bytes: memoryview) -> tuple[str | None, FinalMetrics | None]:
        """Immediately preempt running preview, validate CRC, and run Staged Stop Finalizer.

        Returns `(None, None)` if streamed buffer mismatched (caller sends `NEED_FULL`).
        """
        from .protocol import crc32_bytes

        t_queued = perf_counter()
        with self.lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                if total_samples == len(tail_bytes) // 4 and crc32_bytes(tail_bytes) == expected_crc:
                    sess = RecordingSession(session_id=session_id)
                    sess.buf.extend(tail_bytes)
                    sess.sample_count = total_samples
                    sess.crc = expected_crc
                    self.sessions[session_id] = sess
                else:
                    return None, None
            else:
                # Immediately set preemption flag BEFORE touching the GPU executor!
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

        fut = self.executor.submit(self._finish_on_gpu, sess, audio_bytes, t_queued)
        try:
            return fut.result()
        finally:
            with self.lock:
                self.sessions.pop(session_id, None)

    def finish_full(self, session_id: int, total_samples: int, expected_crc: int, full_bytes: memoryview) -> tuple[str, FinalMetrics]:
        from .protocol import crc32_bytes

        t_queued = perf_counter()
        if len(full_bytes) // 4 != total_samples or crc32_bytes(full_bytes) != expected_crc:
            raise ValueError("FullAudio CRC or length mismatch")
        with self.lock:
            sess = self.sessions.pop(session_id, None) or RecordingSession(session_id=session_id)
            sess.stop_event.set()
            sess.closed = True
            sess.saved = None
            sess.sample_count = total_samples
        audio_bytes = bytes(full_bytes)
        return self.executor.submit(self._finish_on_gpu, sess, audio_bytes, t_queued).result()

    def cancel(self, session_id: int):
        with self.lock:
            sess = self.sessions.pop(session_id, None)
            if sess is not None:
                sess.stop_event.set()
                sess.closed = True

    def _finish_on_gpu(self, sess: RecordingSession, audio_bytes: bytes, t_queued: float) -> tuple[str, FinalMetrics]:
        import numpy as np

        t_start = perf_counter()
        pending_ms = (t_start - t_queued) * 1000.0
        audio = np.frombuffer(audio_bytes, dtype="<f4")
        saved = sess.saved

        encode_ms = 0.0
        ctc_ms = 0.0
        score_ms = 0.0
        decision = Decision.WHOLE
        streamed = 0
        ids: tuple[int, ...] = ()
        text = ""

        if saved is not None:
            try:
                retained = len(saved.prefix.inputs) - self.audio_start
                overlap = asr_overlap_rows(retained)

                # Stage 1: Windowed 32L ASR encoder ONLY (skips 31L Sortformer!).
                t_e0 = perf_counter()
                stage = acoustic.encode_asr_stage(
                    self.tr,
                    audio,
                    retained_rows=retained,
                    overlap_rows=overlap,
                    allow_skip=True,
                )
                encode_ms = (perf_counter() - t_e0) * 1000.0

                # Stage 2: 0.8 ms Full-Span CTC Alignment!
                alignment = None
                if not stage.multi_window and not saved.partial and self.ctc_weights is not None:
                    t_c0 = perf_counter()
                    drop_rows = ctc_warmup_drop_rows(stage.skip_rows, stage.overlap_rows)
                    heard = ctc.predict_text(stage.speech, self.ctc_weights, drop_rows=drop_rows)
                    alignment = ctc.align_span(
                        saved.offer_text,
                        heard,
                        full_window=(stage.skip_rows == 0 and drop_rows == 0),
                        prev_ctc_words=saved.ctc_words,
                    )
                    ctc_ms = (perf_counter() - t_c0) * 1000.0
                    if alignment.accepted:
                        ids = saved.offer
                        text = saved.offer_text
                        decision = Decision.CTC_SPAN
                        streamed = 1

                # Stage 3: Only run 31L Sortformer + fusion if CTC did not fast-accept!
                if not ids:
                    t_f0 = perf_counter()
                    rows, pooled = acoustic.complete_fusion(
                        self.tr, stage, saved.prefix.inputs, self.audio_start
                    )
                    encode_ms += (perf_counter() - t_f0) * 1000.0

                    # Speaker-silence fallback matching v1's exact acoustic safety guarantee:
                    # require a real confirming 30B commit (`confirmed_30b`, non-partial,
                    # non-hyphenated) plus 31L Sortformer speaker inactivity from
                    # `saved.audio_samples - 60 ms` through Stop (not vetoed by 50M CTC jitter).
                    if (
                        pooled is not None
                        and not saved.partial
                        and not saved.offer_text.rstrip().endswith("-")
                        and saved.confirmed_30b
                        and ctc.speaker_inactive(
                            self.tr.model.perception.encoder,
                            pooled,
                            rows.shape[1],
                            saved.audio_samples,
                        )
                    ):
                        ids = saved.offer
                        text = saved.offer_text
                        decision = Decision.SPEAKER
                        streamed = 1
                    else:
                        # Stage 4: Full 6-expert strict delta score with Layer-51 pruning!
                        t_s0 = perf_counter()
                        if len(audio) < 3 * SAMPLE_RATE:
                            # Short utterance (<3 s): full audio from instructions, strict=True.
                            if stage.skip_rows > 0:
                                full_stage = acoustic.encode_asr_stage(
                                    self.tr, audio, retained_rows=0, overlap_rows=0, allow_skip=False
                                )
                                rows, _ = acoustic.complete_fusion(
                                    self.tr, full_stage, self.instructions.inputs, self.audio_start
                                )
                            ids, _, _ = scoring.score_commit_or_final(
                                self.tr,
                                rows,
                                self.instructions,
                                saved.offer,
                                final=True,
                                use_fusions=self.use_fusions,
                                mtp_k=self.stop_mtp_k,
                            )
                        else:
                            # CTC-guided Bridge rewind: rewind further on interior mismatch, capped
                            # on windowed CTC so a short-window mismatch never drops a 100-token Bridge.
                            keep_tail = stop_bridge_keep_tail(
                                offer_len=len(saved.offer),
                                alignment=alignment,
                                windowed=stage.skip_rows > 0,
                            )
                            bridge = (
                                saved.bridge.slice_prefix(len(saved.offer), keep_tail=keep_tail)
                                if saved.bridge
                                else None
                            )
                            ids, _, _ = scoring.score_commit_or_final(
                                self.tr,
                                rows,
                                saved.prefix,
                                saved.offer,
                                final=True,
                                use_fusions=self.use_fusions,
                                bridge=bridge,
                                mtp_k=self.stop_mtp_k,
                            )
                        score_ms = (perf_counter() - t_s0) * 1000.0
                        text = self.tr.tok.decode(ids, skip_special_tokens=False).strip()
                        decision = Decision.SCORE
                        streamed = 1
            except Exception as exc:
                print(f"twin streamed finish fallback ({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
                ids = ()
                text = ""

        # Authoritative whole-recording fallback (fast `whole_from_instructions()` for <= 40 s!).
        if not text or not (0 < len(ids) < 512):
            t_e0 = perf_counter()
            stage = acoustic.encode_asr_stage(
                self.tr, audio, retained_rows=0, overlap_rows=0, allow_skip=False
            )
            rows, _ = acoustic.complete_fusion(self.tr, stage, self.instructions.inputs, self.audio_start)
            encode_ms = (perf_counter() - t_e0) * 1000.0

            t_s0 = perf_counter()
            ids = scoring.whole_from_instructions(
                self.tr,
                self.instructions,
                rows,
                use_fusions=self.use_fusions,
                mtp_k=self.stop_mtp_k,
            )
            score_ms = (perf_counter() - t_s0) * 1000.0
            text = self.tr.tok.decode(ids, skip_special_tokens=False).strip()
            decision = Decision.WHOLE
            streamed = 0

        self.sync()
        total_engine_ms = (perf_counter() - t_queued) * 1000.0
        metrics = FinalMetrics(
            encode_ms=encode_ms,
            ctc_ms=ctc_ms,
            score_ms=score_ms,
            pending_ms=pending_ms,
            total_engine_ms=total_engine_ms,
            preview_work_ms=sess.preview_work_ms,
            phys_footprint_mb=phys_footprint_mb(),
            pulse_updates=sess.pulse_updates,
            commit_updates=sess.commit_updates,
            decision_code=int(decision),
            streamed=streamed,
            output_tokens=len(ids),
            total_samples_16k=len(audio),
        )
        return text, metrics
