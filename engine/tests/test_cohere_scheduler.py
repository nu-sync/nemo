"""Unit tests for `nemo_engine.cohere_scheduler` (deterministic CPU-only fakes + edge cases)."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))

from nemo_engine import protocol, server

try:
    import numpy as np

    from nemo_engine import cohere_scheduler as cs

    HAS_MLX_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    cs = None  # type: ignore[assignment]
    HAS_MLX_DEPS = False


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return mock.Mock(ids=[10, 20, 30])


class _FakeModel:
    """Deterministic lightweight stand-in for `CohereAsrV2Model` (zero GPU required)."""

    def __init__(self, *, text_fn=None, encode_delay_s: float = 0.0, sync_checkpoints: int = 0):
        self.decoder_quantized = True
        self.encoder_fused = True
        self._tokenizer = _FakeTokenizer()
        self.text_fn = text_fn or (lambda audio, mode: f"spoken {len(audio)}")
        self.encode_delay_s = encode_delay_s
        self.sync_checkpoints = sync_checkpoints
        self.encode_calls: list[tuple[int, bool]] = []
        self.encode_sync_strides: list[int | None] = []
        self.verify_calls: int = 0
        self.greedy_calls: int = 0
        self.verify_max_tokens: list[int] = []
        self.greedy_max_tokens: list[int] = []
        self.last_prompt_modes: list[str] = []

    def prompt_tokens(self, language: str = "en", transcript_mode: str = "verbatim") -> list[int]:
        self.last_prompt_modes.append(transcript_mode)
        return [1, 2, 3] if transcript_mode == "verbatim" else [1, 2, 4]

    def encode(self, audio_16k: np.ndarray, *, check=None, sync_stride: int | None = None):
        self.encode_calls.append((len(audio_16k), check is not None))
        self.encode_sync_strides.append(sync_stride)
        if check is not None:
            check()
            for _ in range(self.sync_checkpoints):
                if self.encode_delay_s > 0:
                    time.sleep(self.encode_delay_s / max(1, self.sync_checkpoints))
                check(sync=True)
        elif self.encode_delay_s > 0:
            time.sleep(self.encode_delay_s)
        return audio_16k, len(audio_16k)

    def decode_greedy(self, mem, val, prompt_ids, *, max_tokens: int = 1024, check=None):
        if check is not None:
            check()
        self.greedy_calls += 1
        self.greedy_max_tokens.append(max_tokens)
        mode = "clean" if prompt_ids[-1] == 4 else "verbatim"
        txt = self.text_fn(mem, mode)
        return [ord(ch) for ch in txt]

    def verify_and_continue(
        self, mem, val, prompt_ids, draft_token_ids, *, max_tokens: int = 1024, check=None, older=(), verification=None
    ):
        if check is not None:
            check()
        self.verify_calls += 1
        self.verify_max_tokens.append(max_tokens)
        mode = "clean" if prompt_ids[-1] == 4 else "verbatim"
        txt = self.text_fn(mem, mode)
        return [ord(ch) for ch in txt]

    def decode_text(self, token_ids):
        return "".join(chr(t) for t in token_ids).strip()


def _make_mock_runtime(model: _FakeModel, *, sentence_freeze: bool = True) -> cs.CohereRuntime:
    with (
        mock.patch.object(cs.cohere_v2, "load_model", return_value=model),
        mock.patch.object(cs.CohereRuntime, "_configure_wired_limit", return_value=4 * 1024**3),
    ):
        rt = cs.CohereRuntime(
            Path("/tmp/fake-cohere"),
            language="en",
            decoder_q8=True,
            sentence_freeze=sentence_freeze,
        )
    rt.sync = mock.MagicMock()  # type: ignore[method-assign]
    return rt


def _tone(seconds: float, amp: float = 0.15, freq_hz: float = 440.0) -> np.ndarray:
    t = np.arange(int(round(seconds * cs.SAMPLE_RATE)), dtype=np.float32) / cs.SAMPLE_RATE
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype("<f4")


def _silence(seconds: float, noise_rms: float = 0.0, seed: int = 0) -> np.ndarray:
    n = int(round(seconds * cs.SAMPLE_RATE))
    if noise_rms <= 0.0:
        return np.zeros(n, dtype="<f4")
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) * noise_rms).astype("<f4")


def _connect(sock_path: Path, deadline: float) -> socket.socket:
    """Connect to a test server. Its file appears at bind, before it listens."""
    while True:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.connect(str(sock_path))
            return client
        except ConnectionRefusedError:
            client.close()
            if time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def _last_word_after(seconds: float, text: str):
    """A model that writes the last word once it has heard it."""
    heard = round(seconds * cs.SAMPLE_RATE)
    return lambda audio, _mode: text if len(audio) >= heard else text.rsplit(None, 1)[0]


def _stream_deterministic(
    rt: cs.CohereRuntime,
    sid: int,
    audio: np.ndarray,
    *,
    chunk_ms: int = 50,
    tail_ms: int = 40,
    clean_mode: bool = False,
    stop_clean_mode: bool | None = None,
    want_draft: bool = True,
):
    drafts: list[tuple[int, int, str]] = []
    f32 = np.ascontiguousarray(audio, dtype="<f4")
    total = len(f32)
    tail_n = min(total, (tail_ms * cs.SAMPLE_RATE) // 1000)
    stream_end = total - tail_n
    step = (chunk_ms * cs.SAMPLE_RATE) // 1000

    pos = 0
    while pos < stream_end:
        nxt = min(pos + step, stream_end)
        rt.push_audio(
            sid,
            pos,
            memoryview(f32[pos:nxt].tobytes()),
            want_draft,
            lambda s, r, t: drafts.append((s, r, t)),
            clean_mode=clean_mode,
        )
        pos = nxt
        rt.executor.submit(lambda: None).result()

    tail_mv = memoryview(f32[stream_end:].tobytes())
    crc = protocol.crc32_bytes(f32.tobytes())
    final_clean = clean_mode if stop_clean_mode is None else stop_clean_mode
    if hasattr(rt.sync, "reset_mock"):
        rt.sync.reset_mock()
    text, metrics = rt.finish_tail(sid, total, crc, tail_mv, clean_mode=final_clean)
    return text, metrics, drafts


class ServerDisconnectCleanupTests(unittest.TestCase):
    def test_server_cancels_active_session_on_client_disconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            sock_path = Path(tmp) / "engine.sock"

            fake_rt = mock.MagicMock()
            fake_rt.warm.return_value = {}
            disconnect_done = threading.Event()

            def on_cancel(_sid):
                disconnect_done.set()

            fake_rt.cancel.side_effect = on_cancel

            with (
                mock.patch.object(server, "create_runtime", return_value=fake_rt),
                mock.patch.object(server.signal, "signal"),
            ):
                t = threading.Thread(
                    target=server.serve, args=(model_dir, sock_path), daemon=True
                )
                t.start()
                deadline = time.monotonic() + 5.0
                while not sock_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(sock_path.exists())

                # Connect, start an active session, then drop the socket abruptly.
                c1 = _connect(sock_path, deadline)
                protocol.write_frame(c1, protocol.Op.PING, 0, 1)
                op, _, _, _ = protocol.read_frame(c1)
                self.assertEqual(op, protocol.Op.ACK)
                payload = (0).to_bytes(8, "little") + b"\x00\x00\x00\x00"
                protocol.write_frame(c1, protocol.Op.AUDIO_16K, 0, 1, payload)
                c1.close()
                self.assertTrue(disconnect_done.wait(timeout=3.0))
                self.assertGreaterEqual(fake_rt.cancel.call_count, 1)

                # Cleanly stop the server via UNLOAD.
                c2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                c2.connect(str(sock_path))
                protocol.write_frame(c2, protocol.Op.UNLOAD, 0, 0)
                op2, _, _, _ = protocol.read_frame(c2)
                self.assertEqual(op2, protocol.Op.ACK)
                c2.close()
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive())
                self.assertGreaterEqual(fake_rt.cancel_all.call_count, 1)


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class ZeroCopyAndRmsTests(unittest.TestCase):
    def test_all_partial_frame_lengths_are_measured_without_rounding_up(self):
        for remainder in range(1, cs.FRAME_SAMPLES):
            with self.subTest(remainder=remainder):
                for level in (0.0, 0.0002, 0.1):
                    audio = np.concatenate([_silence(0.16), np.full(remainder, level, dtype="<f4")])
                    sess = cs.CohereSession(session_id=1)
                    sess.append_f32_bytes(audio.tobytes())
                    self.assertEqual(len(sess.rms_view()), 8)
                    self.assertAlmostEqual(sess.max_rms(), level, places=6)
                    self.assertAlmostEqual(cs.max_frame_rms(audio), level, places=6)
                    self.assertEqual(cs.is_whole_audio_silent(audio), level < cs.WHOLE_SILENCE_RMS)
                    self.assertEqual(
                        cs.trailing_silence_ms(audio, cs.WHOLE_SILENCE_RMS),
                        0 if level > cs.WHOLE_SILENCE_RMS else len(audio) * 1000 / cs.SAMPLE_RATE,
                    )
                    # A short fragment is temporary. Once the frame fills, only the
                    # recomputed 20 ms energy should count towards its peak.
                    sess.append_f32_bytes(_silence(0.02)[: cs.FRAME_SAMPLES - remainder].tobytes())
                    self.assertAlmostEqual(
                        sess.max_rms(), level * (remainder / cs.FRAME_SAMPLES) ** 0.5, places=6
                    )

    def test_growable_session_buffer_preserves_old_slice_views_and_exact_rms(self):
        sess = cs.CohereSession(session_id=1)
        rng = np.random.default_rng(7)
        # Stream 10 s (> 8 s initial capacity) in 50 ms chunks to force buffer growth.
        full = (rng.standard_normal(10 * cs.SAMPLE_RATE) * 0.1).astype("<f4")
        step = 800  # 50 ms
        early_view = None
        early_snapshot_copy = None
        for pos in range(0, len(full), step):
            chunk = full[pos : pos + step]
            sess.append_f32_bytes(memoryview(chunk.tobytes()))
            if pos == 2 * cs.SAMPLE_RATE:
                early_view = sess.audio_view(sess.sample_count)
                early_snapshot_copy = early_view.copy()

        assert early_view is not None and early_snapshot_copy is not None
        # Earlier zero-copy view must remain completely unmutated even after reallocation.
        np.testing.assert_array_equal(early_view, early_snapshot_copy)
        np.testing.assert_array_equal(sess.audio_view(), full)
        # Incremental frame RMS must match batch `frame_rms_values` closely.
        expected_rms = cs.frame_rms_values(full)
        np.testing.assert_allclose(sess.rms_view(), expected_rms, rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(sess.max_rms(), float(np.max(expected_rms)), places=6)


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class NoiseFloorTests(unittest.TestCase):
    def test_adaptive_silence_threshold_preserves_studio_and_quiet_voices_and_handles_room_noise(self):
        # 1. Studio clip: unchanged (stays <= TAIL_SILENCE_RMS_CAP = 0.004).
        studio = np.concatenate([_tone(2.0, amp=0.2), _silence(0.5)])
        s_rms = cs.frame_rms_values(studio)
        self.assertAlmostEqual(
            cs.adaptive_silence_threshold(float(np.max(s_rms)), s_rms),
            cs.adaptive_silence_threshold(float(np.max(s_rms))),
            places=7,
        )

        # 2. Quiet voice (peak ~0.025): threshold scales DOWN (~0.001), never up.
        quiet = np.concatenate([_tone(2.0, amp=0.035), _silence(0.5)])
        q_rms = cs.frame_rms_values(quiet)
        q_peak = float(np.max(q_rms))
        self.assertLess(cs.adaptive_silence_threshold(q_peak, q_rms), 0.002)

        # 3. Continuous speech with ZERO silence: must NOT trigger noise-floor elevation.
        t = np.arange(3 * cs.SAMPLE_RATE, dtype=np.float32) / cs.SAMPLE_RATE
        # Modulate amplitude between 0.015 and 0.25 with no pauses.
        env = 0.015 + 0.235 * (0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t))
        cont = (env * np.sin(2 * np.pi * 300 * t)).astype("<f4")
        c_rms = cs.frame_rms_values(cont)
        c_peak = float(np.max(c_rms))
        self.assertAlmostEqual(
            cs.adaptive_silence_threshold(c_peak, c_rms),
            cs.TAIL_SILENCE_RMS_CAP,
            places=6,
        )

        # 4. Real-room microphone noise (-45 dBFS / 0.0055 RMS) + clear speech (0.25 amp):
        #    Base threshold (0.004) fails to see trailing silence; noise-floor adaptation recovers it.
        room_clip = np.concatenate([_tone(2.0, amp=0.25), _silence(0.5)]) + _silence(
            2.5, noise_rms=0.0055, seed=99
        )
        r_rms = cs.frame_rms_values(room_clip)
        r_peak = float(np.max(r_rms))
        base_th = cs.adaptive_silence_threshold(r_peak)
        adapt_th = cs.adaptive_silence_threshold(r_peak, r_rms)
        self.assertLess(cs.trailing_silence_ms_from_rms(r_rms, base_th), 100)
        self.assertGreater(adapt_th, 0.006)
        self.assertLessEqual(adapt_th, cs.NOISE_FLOOR_MAX_CAP)
        self.assertGreaterEqual(cs.trailing_silence_ms_from_rms(r_rms, adapt_th), 440)


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class SchedulerBehaviorTests(unittest.TestCase):
    def test_replay_profile_is_opt_in_content_free_and_keeps_protocol_layout(self):
        prefix = _tone(0.6)
        tail = np.concatenate([_tone(0.04), _silence(0.021)])
        audio = np.concatenate([prefix, tail])
        model = _FakeModel(text_fn=lambda a, _: "Clare" if len(a) > len(prefix) else "Claire")
        for enabled in (False, True):
            with mock.patch.dict(os.environ, {"NEMO_COHERE_REPLAY_PROFILE": str(int(enabled))}):
                rt = _make_mock_runtime(model)
            self.addCleanup(rt.executor.shutdown)
            log = io.StringIO()
            with redirect_stderr(log):
                rt.push_audio(1, 0, memoryview(prefix.tobytes()), False, None)
                rt.executor.submit(lambda: None).result()
                text, metrics = rt.finish_tail(
                    1, len(audio), protocol.crc32_bytes(audio.tobytes()), memoryview(tail.tobytes())
                )
            self.assertEqual(text, "Clare")
            self.assertEqual(len(metrics.encode()), 48)
            if not enabled:
                self.assertEqual(log.getvalue(), "")
                continue
            profile = json.loads(log.getvalue())
            self.assertEqual(profile["event"], "cohere_stop_profile")
            self.assertEqual(profile["covered_samples"], len(prefix))
            self.assertEqual(profile["uncovered_samples"], len(tail))
            self.assertEqual(profile["trailing_quiet_samples"], 336)
            self.assertEqual(profile["active_samples"], len(audio))
            self.assertEqual(profile["draft_tokens"], 6)
            self.assertEqual(profile["matched_tokens"], 3)
            self.assertEqual(profile["rewound_tokens"], 3)
            self.assertEqual(profile["decision"], "SCORE")
            self.assertEqual(profile["preview_at_stop"], "none")
            self.assertNotIn("Cla", log.getvalue())
            self.assertTrue(all(isinstance(v, (str, int, float)) for v in profile.values()))

    def test_each_partial_tail_is_checked_before_accept_adopt_and_wake(self):
        rt = _make_mock_runtime(_FakeModel())
        self.addCleanup(rt.executor.shutdown)
        for offset in (0, 127):
            prefix = np.concatenate([_tone(0.6), _silence(0.2), _silence(0.02)[:offset]])
            draft = cs.DraftState(
                chunk_start=0, audio_samples=len(prefix), tokens=(1,), text="A draft.",
                clean_mode=False, language="en", peak_rms=0.11,
                trailing_silence_ms=200, settled=True,
            )
            for remainder in range(1, cs.FRAME_SAMPLES):
                for level in (0.0, 0.0002, 0.003, 0.1):
                    with self.subTest(offset=offset, remainder=remainder, level=level):
                        audio = np.concatenate(
                            [prefix, _silence(0.42), np.full(remainder, level, dtype="<f4")]
                        )
                        sess = cs.CohereSession(session_id=1, draft=draft)
                        sess.append_f32_bytes(audio.tobytes())
                        silent = level < 0.0024
                        self.assertEqual(
                            rt._should_schedule_preview(sess, len(audio) * 1000 // cs.SAMPLE_RATE),
                            not silent,
                        )
                        self.assertEqual(
                            cs.can_fast_accept_draft(
                                draft=draft, audio=audio, active_start=0, clean_mode=False,
                                language="en", full_rms=sess.rms_view(),
                            ),
                            silent,
                        )
                        sess.in_flight = True
                        sess.in_flight_samples = len(prefix)
                        sess.in_flight_trailing_silence_ms = 200
                        self.assertEqual(
                            rt._can_adopt_inflight_preview(sess, audio, sess.rms_view(), False),
                            silent,
                        )

    def test_settled_pause_cannot_cut_off_the_last_sound(self):
        settled = np.concatenate([_tone(5.2), _silence(0.62)])

        def hear_tail(audio, _mode):
            return "new sound" if np.any(audio[len(settled):]) else "old draft"

        rt = _make_mock_runtime(_FakeModel(text_fn=hear_tail))
        self.addCleanup(rt.executor.shutdown)
        for visible in (True, False):
            for ms in range(22):
                with self.subTest(visible=visible, ms=ms):
                    audio = np.concatenate([settled, _tone(ms / 1000)])
                    text, _, drafts = _stream_deterministic(rt, 1, audio, want_draft=visible)
                    self.assertEqual(text, "new sound" if ms else "old draft")
                    self.assertEqual(bool(drafts), visible)

    def test_immediate_pause_settling_eliminates_refractory_speaker_misses(self):
        # Craft a clip where speech ends right after a rolling preview so the old 220 ms
        # refractory lockout would miss settling before a 260 ms trailing pause ends.
        model = _FakeModel(text_fn=_last_word_after(1.1, "Finished sentence."))
        rt = _make_mock_runtime(model)
        try:
            # 1.15 s speech + 0.26 s silence (total 1.41 s).
            audio = np.concatenate([_tone(1.15, amp=0.18), _silence(0.26)])
            text, metrics, _ = _stream_deterministic(rt, 11, audio, chunk_ms=50, tail_ms=40)
            self.assertEqual(text, "Finished sentence.")
            assert metrics is not None
            self.assertEqual(metrics.decision_code, int(protocol.Decision.SPEAKER))
            self.assertEqual(metrics.encode_ms, 0.0)
            self.assertEqual(metrics.score_ms, 0.0)
            # No redundant `sync()` should be called on a zero-GPU fast-accept Stop.
            rt.sync.assert_not_called()
        finally:
            rt.executor.shutdown(wait=True)

    def test_pause_coalescing_defers_near_settle_only_and_not_short_gaps(self):
        # Verify `_should_schedule_preview`:
        # 1) Does NOT defer short inter-word pauses (< PAUSE_COALESCE_MIN_SILENCE_MS = 120 ms).
        # 2) Defers near-settle pauses (120..179 ms) up to PAUSE_COALESCE_MAX_DEFER_MS (60 ms).
        # 3) Releases deferral once gap reaches DRAFT_STEP_MS + PAUSE_COALESCE_MAX_DEFER_MS.
        # 4) Fires immediately once silence reaches SETTLE_SILENCE_MS (180 ms).
        model = _FakeModel(text_fn=lambda a, m: "Draft text")
        rt = _make_mock_runtime(model)
        try:
            # Case 1: 100 ms silence (< 120 ms) -> must fire immediately at DRAFT_STEP_MS!
            sess_short = rt._get_or_create(112, True, False)
            audio_short = np.concatenate([_tone(1.0, amp=0.18), _silence(0.10)])
            sess_short.append_f32_bytes(memoryview(audio_short.tobytes()))
            sess_short.draft = cs.DraftState(
                chunk_start=0,
                audio_samples=int(0.8 * cs.SAMPLE_RATE),
                tokens=(1, 2),
                text="Draft text",
                clean_mode=False,
                language="en",
                peak_rms=0.12,
                trailing_silence_ms=0,
                settled=False,
            )
            elapsed_short = (sess_short.sample_count * 1000) // cs.SAMPLE_RATE
            sess_short.last_draft_sched_ms = elapsed_short - cs.DRAFT_STEP_MS
            self.assertTrue(rt._should_schedule_preview(sess_short, elapsed_short))

            # Case 2: 140 ms silence (inside [120, 180) coalesce window) -> must DEFER at DRAFT_STEP_MS.
            sess = rt._get_or_create(12, True, False)
            audio = np.concatenate([_tone(1.0, amp=0.18), _silence(0.14)])
            sess.append_f32_bytes(memoryview(audio.tobytes()))
            sess.draft = cs.DraftState(
                chunk_start=0,
                audio_samples=int(0.8 * cs.SAMPLE_RATE),
                tokens=(1, 2),
                text="Draft text",
                clean_mode=False,
                language="en",
                peak_rms=0.12,
                trailing_silence_ms=0,
                settled=False,
            )
            elapsed_ms = (sess.sample_count * 1000) // cs.SAMPLE_RATE
            sess.last_draft_sched_ms = elapsed_ms - cs.DRAFT_STEP_MS
            self.assertFalse(rt._should_schedule_preview(sess, elapsed_ms))

            # Case 3: Once gap reaches DRAFT_STEP_MS + PAUSE_COALESCE_MAX_DEFER_MS (260 ms), must fire.
            sess.last_draft_sched_ms = elapsed_ms - (
                cs.DRAFT_STEP_MS + cs.PAUSE_COALESCE_MAX_DEFER_MS
            )
            self.assertTrue(rt._should_schedule_preview(sess, elapsed_ms))

            # Case 4: Reset gap to DRAFT_STEP_MS and push silence past SETTLE_SILENCE_MS (180 ms)
            # -> immediate settle MUST fire!
            sess.last_draft_sched_ms = elapsed_ms - cs.DRAFT_STEP_MS
            sess.append_f32_bytes(memoryview(_silence(0.06).tobytes()))
            elapsed_ms2 = (sess.sample_count * 1000) // cs.SAMPLE_RATE
            self.assertTrue(rt._should_schedule_preview(sess, elapsed_ms2))
        finally:
            rt.executor.shutdown(wait=True)

    def test_tuned_cadence_defaults_and_silent_start_does_not_lock_out_first_draft(self):
        self.assertEqual(cs.FIRST_DRAFT_MS, 350)
        self.assertEqual(cs.DRAFT_STEP_MS, 200)
        self.assertEqual(cs.PAUSE_DRAFT_STEP_MS, 150)
        self.assertEqual(cs.PAUSE_COALESCE_MIN_SILENCE_MS, 120)
        self.assertEqual(cs.PAUSE_COALESCE_MAX_DEFER_MS, 60)
        self.assertEqual(cs.SETTLE_SILENCE_MS, 180)
        self.assertAlmostEqual(cs.QUIET_RESUME_RATIO, 0.6, places=6)
        self.assertTrue(cs.LAZY_WARMUP_ENABLED)

        model = _FakeModel(text_fn=lambda a, m: "First words.")
        rt = _make_mock_runtime(model)
        try:
            # Push 0.45 s of pure leading silence (>= FIRST_DRAFT_MS): must NOT schedule a GPU no-op
            # or burn `last_draft_sched_ms`.
            lead_sil = _silence(0.45)
            rt.push_audio(113, 0, memoryview(lead_sil.tobytes()), True, None)
            rt.executor.submit(lambda: None).result()
            sess = rt.sessions[113]
            self.assertEqual(sess.last_draft_sched_ms, 0)
            self.assertEqual(len(model.encode_calls), 0)

            # Next 0.05 s chunk contains speech -> must schedule IMMEDIATELY with zero lockout!
            speech = _tone(0.05, amp=0.18)
            rt.push_audio(113, len(lead_sil), memoryview(speech.tobytes()), True, None)
            rt.executor.submit(lambda: None).result()
            self.assertEqual(len(model.encode_calls), 1)
            self.assertIsNotNone(sess.draft)
        finally:
            rt.executor.shutdown(wait=True)

    def test_quiet_resumption_wakes_on_soft_speech_without_waking_on_room_noise(self):
        model = _FakeModel(text_fn=lambda a, m: "Before pause.")
        rt = _make_mock_runtime(model)
        try:
            # 1. Clean mic: loud speech (0.20) + clean pause (0.24 s zeros) -> settled draft.
            sess = rt._get_or_create(114, True, False)
            clean_prefix = np.concatenate([_tone(0.60, amp=0.20), _silence(0.24)])
            sess.append_f32_bytes(memoryview(clean_prefix.tobytes()))
            sess.draft = cs.DraftState(
                chunk_start=0,
                audio_samples=len(clean_prefix),
                tokens=(1, 2),
                text="Before pause.",
                clean_mode=False,
                language="en",
                peak_rms=0.14,
                trailing_silence_ms=240,
                settled=True,
            )
            sess.last_draft_sched_ms = 600
            # Soft resumed consonant (amp=0.0045 -> RMS ~0.0032: below TAIL_SILENCE_RMS_CAP=0.004
            # but clearly above quiet wake_thresh=0.0024!).
            soft_resume = _tone(0.06, amp=0.0045)
            sess.append_f32_bytes(memoryview(soft_resume.tobytes()))
            elapsed_ms = (sess.sample_count * 1000) // cs.SAMPLE_RATE
            self.assertTrue(rt._should_schedule_preview(sess, elapsed_ms))
            # Fast-accept must also refuse to drop the quiet resumed tail!
            self.assertFalse(
                cs.can_fast_accept_draft(
                    draft=sess.draft,
                    audio=sess.audio_view(),
                    active_start=0,
                    clean_mode=False,
                    language="en",
                    full_rms=sess.rms_view(),
                )
            )

            # 2. Moderate room noise (-51 dBFS / 0.0026 RMS): must NOT falsely wake while silent!
            sess_room = rt._get_or_create(115, True, False)
            room_prefix = np.concatenate([_tone(0.60, amp=0.20), _silence(0.24)]) + _silence(
                0.84, noise_rms=0.0026, seed=42
            )
            sess_room.append_f32_bytes(memoryview(room_prefix.tobytes()))
            sess_room.draft = cs.DraftState(
                chunk_start=0,
                audio_samples=len(room_prefix),
                tokens=(1, 2),
                text="Before pause.",
                clean_mode=False,
                language="en",
                peak_rms=0.14,
                trailing_silence_ms=240,
                settled=True,
                unwritten_since=len(room_prefix),
            )
            sess_room.last_draft_sched_ms = 600
            more_room = _silence(0.08, noise_rms=0.0026, seed=43)
            sess_room.append_f32_bytes(memoryview(more_room.tobytes()))
            elapsed_room = (sess_room.sample_count * 1000) // cs.SAMPLE_RATE
            self.assertFalse(rt._should_schedule_preview(sess_room, elapsed_room))
        finally:
            rt.executor.shutdown(wait=True)

    def test_room_noise_clip_fast_accepts_via_noise_floor_adaptation(self):
        model = _FakeModel(text_fn=_last_word_after(2.1, "Room noise works."))
        rt = _make_mock_runtime(model)
        try:
            clean = np.concatenate([_tone(2.2, amp=0.25), _silence(0.35)])
            noisy = clean + _silence(len(clean) / cs.SAMPLE_RATE, noise_rms=0.0055, seed=17)
            text, metrics, _ = _stream_deterministic(rt, 13, noisy, chunk_ms=50, tail_ms=40)
            self.assertEqual(text, "Room noise works.")
            assert metrics is not None
            self.assertEqual(metrics.decision_code, int(protocol.Decision.SPEAKER))
        finally:
            rt.executor.shutdown(wait=True)

    def test_complete_sentence_punctuation_guard(self):
        self.assertTrue(cs.is_complete_sentence_text("Hello world."))
        self.assertTrue(cs.is_complete_sentence_text("Is it ready? "))
        self.assertTrue(cs.is_complete_sentence_text("Done!"))
        self.assertTrue(cs.is_complete_sentence_text("こんにちは。"))
        # Must reject partial clauses, ellipses, abbreviations, and initials.
        self.assertFalse(cs.is_complete_sentence_text("Hello world,"))
        self.assertFalse(cs.is_complete_sentence_text("Hello world"))
        self.assertFalse(cs.is_complete_sentence_text("Wait..."))
        self.assertFalse(cs.is_complete_sentence_text("Meet Dr."))
        self.assertFalse(cs.is_complete_sentence_text("Use e.g."))
        self.assertFalse(cs.is_complete_sentence_text("John A."))
        self.assertFalse(cs.is_complete_sentence_text(""))

    def test_sentence_boundary_prefix_freezing_and_clean_mode_invalidation(self):
        # Two sentences separated by a 700 ms silence pause:
        # Sentence 1 = 4.6 s speech + 0.70 s pause; Sentence 2 = 2.0 s speech + 0.04 s abrupt tail.
        def fake_text(chunk: np.ndarray, mode: str) -> str:
            dur = len(chunk) / cs.SAMPLE_RATE
            prefix = "[clean] " if mode == "clean" else ""
            if dur > 6.0:
                return f"{prefix}First sentence. Second sentence."
            if dur > 3.5:
                return f"{prefix}First sentence."
            return f"{prefix}Second sentence."

        model = _FakeModel(text_fn=fake_text)
        rt = _make_mock_runtime(model, sentence_freeze=True)
        try:
            audio = np.concatenate(
                [_tone(4.6, amp=0.18), _silence(0.70), _tone(2.0, amp=0.18), _silence(0.04)]
            )
            text, metrics, _ = _stream_deterministic(
                rt, 21, audio, chunk_ms=50, tail_ms=40, clean_mode=False
            )
            self.assertEqual(text, "First sentence. Second sentence.")
            assert metrics is not None
            self.assertEqual(metrics.decision_code, int(protocol.Decision.SCORE))
            # Final Stop encode must ONLY encode the ~2.2 s second sentence, NOT the full 7.34 s clip!
            final_stop_encodes = [n for n, is_prev in model.encode_calls if not is_prev]
            self.assertEqual(len(final_stop_encodes), 1)
            self.assertLess(final_stop_encodes[0], int(3.0 * cs.SAMPLE_RATE))

            # Toggling clean_mode at Stop MUST discard frozen chunks and re-encode the full clip in clean mode!
            model.encode_calls.clear()
            text2, metrics2, _ = _stream_deterministic(
                rt,
                22,
                audio,
                chunk_ms=50,
                tail_ms=40,
                clean_mode=False,
                stop_clean_mode=True,
            )
            self.assertEqual(text2, "[clean] First sentence. Second sentence.")
            assert metrics2 is not None
            self.assertEqual(metrics2.decision_code, int(protocol.Decision.WHOLE))
            stop_encodes2 = [n for n, is_prev in model.encode_calls if not is_prev]
            self.assertEqual(stop_encodes2, [len(audio)])
        finally:
            rt.executor.shutdown(wait=True)

    def test_sentence_boundary_is_independent_of_callback_splitting_the_first_resumed_frame(self):
        rt = _make_mock_runtime(_FakeModel())
        self.addCleanup(rt.executor.shutdown)
        speech = _tone(4.6)
        for pause_frames in (29, 30, 35):
            prefix = np.concatenate([speech, np.zeros(pause_frames * cs.FRAME_SAMPLES, dtype=np.float32)])
            cuts = []
            for size in (1, 160, 319, 320, 321):
                sess = cs.CohereSession(1)
                audio = np.concatenate([prefix, np.full(size, 0.1, dtype=np.float32)])
                sess.append_f32_bytes(memoryview(audio.tobytes()))
                sess.draft = cs.DraftState(0, len(prefix), (1,), "Complete.", False, "en", 0.15,
                                           20 * pause_frames, settled=True)
                rt._eval_preview_schedule(sess, len(audio) * 1000 // cs.SAMPLE_RATE)
                cuts.append(sess.active_chunk_start())
            self.assertEqual(len(set(cuts)), 1)
            self.assertEqual(cuts[0] > 0, pause_frames >= 30)

    def test_active_frames_skip_noise_scan_only_between_draft_deadlines(self):
        rt = _make_mock_runtime(_FakeModel(text_fn=lambda a, m: "Ready."))
        self.addCleanup(rt.executor.shutdown)
        for visible, step in ((True, cs.DRAFT_STEP_MS), (False, cs.HIDDEN_DRAFT_STEP_MS)):
            for n in (0, 1, cs.FRAME_SAMPLES - 1):
                with self.subTest(visible=visible, n=n):
                    sid = n + 1 + (100 if visible else 0)
                    # A complete active frame followed by a short quiet remainder.
                    samples = np.concatenate([_tone(1.0), np.zeros(n, dtype=np.float32)])
                    rt.push_audio(sid, 0, memoryview(samples.tobytes()), visible, lambda *_: None)
                    rt.executor.submit(lambda: None).result()
                    sess = rt.sessions[sid]
                    with mock.patch.object(
                        cs, "adaptive_silence_threshold", wraps=cs.adaptive_silence_threshold
                    ) as scan:
                        self.assertFalse(
                            rt._eval_preview_schedule(sess, sess.last_draft_sched_ms + 10)[0]
                        )
                        scan.assert_not_called()
                        self.assertTrue(
                            rt._eval_preview_schedule(sess, sess.last_draft_sched_ms + step)[0]
                        )
                        scan.assert_called_once()

    def test_earlier_words_remain_correctable_across_a_punctuated_pause(self):
        early = "Claire on March 8 at 4."
        corrected = "Clare on March 18 at 5. Yes, yes."

        def fake_text(chunk, mode):
            text = corrected if len(chunk) >= 6 * cs.SAMPLE_RATE else early
            return f"[{mode}] {text}"

        model = _FakeModel(text_fn=fake_text)
        rt = _make_mock_runtime(model, sentence_freeze=False)
        self.addCleanup(rt.executor.shutdown)
        for pause in (0.55, 0.6, 0.7, 0.75):
            audio = np.concatenate([_tone(4.6), _silence(pause), _tone(2.0), _silence(0.04)])
            for clean in (False, True):
                mode = "clean" if clean else "verbatim"
                for visible in (False, True):
                    with self.subTest(pause=pause, clean=clean, visible=visible):
                        model.encode_calls.clear()
                        text, metrics, drafts = _stream_deterministic(
                            rt, 21, audio, clean_mode=clean, want_draft=visible
                        )
                        self.assertEqual(text, f"[{mode}] {corrected}")
                        self.assertEqual(metrics.decision_code, int(protocol.Decision.SCORE))
                        self.assertEqual(
                            [n for n, preview in model.encode_calls if not preview], [len(audio)]
                        )
                        if visible:
                            self.assertEqual(drafts[0][2], f"[{mode}] {early}")
                            self.assertEqual(drafts[-1][2], text)
                        else:
                            self.assertEqual(drafts, [])

        model.encode_calls.clear()
        text, metrics, _ = _stream_deterministic(rt, 22, audio, stop_clean_mode=True)
        self.assertEqual(text, f"[clean] {corrected}")
        self.assertEqual(metrics.decision_code, int(protocol.Decision.WHOLE))
        self.assertEqual([n for n, preview in model.encode_calls if not preview], [len(audio)])

    def test_resumption_before_next_preview_rechecks_whole_context(self):
        before = np.concatenate([_tone(4.6), _silence(0.7)])
        after = _tone(0.01, amp=0.006)
        audio = np.concatenate([before, after])
        model = _FakeModel(text_fn=lambda a, _: "Clare." if len(a) == len(audio) else "Claire.")
        rt = _make_mock_runtime(model)
        self.addCleanup(rt.executor.shutdown)
        rt.push_audio(1, 0, memoryview(before.tobytes()), False, None)
        rt.executor.submit(lambda: None).result()
        self.assertTrue(rt.sessions[1].draft.settled)
        text, metrics = rt.finish_tail(
            1, len(audio), protocol.crc32_bytes(audio.tobytes()), memoryview(after.tobytes())
        )
        self.assertEqual(text, "Clare.")
        self.assertEqual(metrics.decision_code, int(protocol.Decision.SCORE))
        self.assertEqual(model.encode_calls, [(len(before), True), (len(audio), False)])

    def test_long_paused_dictation_preserves_each_required_chunk_exactly_once(self):
        # Each chunk has a unique marker. Never allow punctuation alone to freeze
        # an extra prefix. Force both incremental and final-only chunk handling.
        audio = np.concatenate(
            [np.concatenate([_tone(5.3, amp=0.05 + i / 100), _silence(0.7)]) for i in range(20)]
        )
        spans = cs.cohere_v2.split_audio_chunks(audio)

        def identify_chunk(a, _):
            return f"Part {round(float(a.max()) * 100)}."

        expected = [identify_chunk(audio[start:end], "") for start, end in spans]
        self.assertEqual(len(set(expected)), 4)
        model = _FakeModel(text_fn=identify_chunk)
        rt = _make_mock_runtime(model, sentence_freeze=False)
        self.addCleanup(rt.executor.shutdown)
        text, _, _ = _stream_deterministic(rt, 1, audio, chunk_ms=300)
        self.assertEqual(text, " ".join(expected))
        self.assertTrue(all(n <= 35 * cs.SAMPLE_RATE for n, _ in model.encode_calls))
        model.encode_calls.clear()
        text, _ = rt.finish_full(
            2, len(audio), protocol.crc32_bytes(audio.tobytes()), memoryview(audio.tobytes())
        )
        self.assertEqual(text, " ".join(expected))
        self.assertEqual([n for n, _ in model.encode_calls], [end - start for start, end in spans])

    def test_mid_clause_pause_without_terminal_punctuation_never_freezes(self):
        model = _FakeModel(text_fn=lambda a, m: "Still mid clause,")
        rt = _make_mock_runtime(model)
        try:
            audio = np.concatenate(
                [_tone(4.6, amp=0.18), _silence(0.80), _tone(1.5, amp=0.18), _silence(0.04)]
            )
            _, _, _ = _stream_deterministic(rt, 23, audio, chunk_ms=50, tail_ms=40)
            stop_encodes = [n for n, is_prev in model.encode_calls if not is_prev]
            # Must encode the entire clip (never froze mid-clause comma!).
            self.assertEqual(stop_encodes, [len(audio)])
        finally:
            rt.executor.shutdown(wait=True)

    def test_preempted_preview_skips_redundant_finally_sync(self):
        started = threading.Event()

        class _SlowPreviewModel(_FakeModel):
            def encode(self, audio_16k, *, check=None, sync_stride=None):
                if check is not None:
                    started.set()
                    for _ in range(20):
                        time.sleep(0.005)
                        check()
                return audio_16k, len(audio_16k)

        model = _SlowPreviewModel(text_fn=lambda a, m: "Preempted ok.")
        rt = _make_mock_runtime(model)
        try:
            audio = np.concatenate([_tone(0.6, amp=0.18), _tone(0.1, amp=0.18)])
            part1 = np.ascontiguousarray(audio[: int(0.6 * cs.SAMPLE_RATE)], dtype="<f4")
            tail = np.ascontiguousarray(audio[int(0.6 * cs.SAMPLE_RATE) :], dtype="<f4")
            rt.push_audio(31, 0, memoryview(part1.tobytes()), True, None)
            self.assertTrue(started.wait(timeout=2.0))
            t0 = time.perf_counter()
            text, metrics = rt.finish_tail(
                31,
                len(audio),
                protocol.crc32_bytes(audio.tobytes()),
                memoryview(tail.tobytes()),
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(text, "Preempted ok.")
            assert metrics is not None
            # Preemption should finish quickly (well under 100 ms) with zero redundant `sync()`.
            self.assertLess(dt_ms, 80.0)
            rt.sync.assert_not_called()
        finally:
            rt.executor.shutdown(wait=True)

    def test_reusable_draft_does_not_wait_for_worker_and_speech_still_invalidates_it(self):
        for speaking in (False, True):
            with self.subTest(speaking=speaking):
                started, release = threading.Event(), threading.Event()
                original = np.concatenate([_tone(1.8), _silence(0.34)])
                renewal = _silence(1.54)
                tail = _tone(0.12) if speaking else _silence(0.02)
                audio = np.concatenate([original, renewal, tail])

                class RenewalModel(_FakeModel):
                    def encode(self, audio_16k, *, check=None, sync_stride=None):
                        if check is not None and len(audio_16k) > len(original):
                            started.set()
                            release.wait(timeout=2)
                            check()
                        return audio_16k, len(audio_16k)

                model = RenewalModel(text_fn=lambda a, _: "New word" if len(a) == len(audio) else "Ready.")
                rt = _make_mock_runtime(model)
                try:
                    rt.push_audio(7, 0, memoryview(original.tobytes()), True, None)
                    rt.executor.submit(lambda: None).result()
                    rt.push_audio(7, len(original), memoryview(renewal.tobytes()), True, None)
                    self.assertTrue(started.wait(timeout=1))
                    session = rt.sessions[7]
                    self.assertTrue(session.in_flight)
                    self.assertTrue(session.draft.settled)
                    if speaking:
                        # Release the fake encoder only after finish_tail has made its decision.
                        def release_after_stop():
                            session.stop_event.wait(timeout=1)
                            release.set()
                        threading.Thread(target=release_after_stop, daemon=True).start()
                    text, metrics = rt.finish_tail(
                        7, len(audio), protocol.crc32_bytes(audio.tobytes()), memoryview(tail.tobytes())
                    )
                    self.assertNotIn(7, rt.sessions)
                    self.assertTrue(session.stop_event.is_set())
                    if speaking:
                        self.assertEqual(text, "New word")
                        self.assertEqual(metrics.decision_code, cs.Decision.SCORE)
                    else:
                        self.assertEqual(text, "Ready.")
                        self.assertTrue(session.in_flight)
                        self.assertEqual(metrics.pending_ms, 0)
                        self.assertEqual(metrics.response_flags, 0x83)
                        self.assertEqual(metrics.decision_code, cs.Decision.SPEAKER)
                        self.assertEqual(metrics.reuse_code, cs.Reuse.REUSED)
                finally:
                    release.set()
                    rt.executor.shutdown(wait=True)

    def test_adopt_inflight_settling_preview_with_silent_tail_avoids_reencode(self):
        started = threading.Event()
        drafts: list[tuple[int, int, str]] = []

        class _SlowSettlingModel(_FakeModel):
            def encode(self, audio_16k, *, check=None, sync_stride=None):
                self.encode_calls.append((len(audio_16k), check is not None))
                if check is not None:
                    started.set()
                    time.sleep(0.025)
                    check()
                return audio_16k, len(audio_16k)

        model = _SlowSettlingModel(text_fn=lambda a, m: "Settled in flight.")
        rt = _make_mock_runtime(model)
        try:
            # 0.60 s speech + 0.20 s silence (preview starts here, settling!) + 0.04 s silent tail.
            part1 = np.concatenate([_tone(0.60, amp=0.18), _silence(0.20)])
            tail = _silence(0.04)
            full = np.concatenate([part1, tail])
            rt.push_audio(
                51,
                0,
                memoryview(part1.tobytes()),
                True,
                lambda s, r, t: drafts.append((s, r, t)),
                clean_mode=False,
            )
            self.assertTrue(started.wait(timeout=2.0))
            text, metrics = rt.finish_tail(
                51,
                len(full),
                protocol.crc32_bytes(full.tobytes()),
                memoryview(tail.tobytes()),
                clean_mode=False,
            )
            self.assertEqual(text, "Settled in flight.")
            assert metrics is not None
            # Must adopt the in-flight settling preview -> SPEAKER, zero re-encode, no late draft!
            self.assertEqual(metrics.decision_code, int(protocol.Decision.SPEAKER))
            self.assertEqual(metrics.encode_ms, 0.0)
            self.assertEqual(metrics.score_ms, 0.0)
            self.assertEqual(len(model.encode_calls), 1)
            self.assertEqual(drafts, [])
        finally:
            rt.executor.shutdown(wait=True)

    def test_adopt_inflight_exact_match_and_reject_noisy_tail_or_mode_change(self):
        started = threading.Event()

        class _SlowModel(_FakeModel):
            def encode(self, audio_16k, *, check=None, sync_stride=None):
                self.encode_calls.append((len(audio_16k), check is not None))
                if check is not None:
                    started.set()
                    for _ in range(10):
                        time.sleep(0.004)
                        check()
                return audio_16k, len(audio_16k)

        # 1. Exact sample match (empty tail) MUST adopt even without trailing silence.
        model1 = _SlowModel(text_fn=lambda a, m: "Exact match.")
        rt1 = _make_mock_runtime(model1)
        try:
            part = _tone(0.60, amp=0.18)
            rt1.push_audio(52, 0, memoryview(part.tobytes()), True, None, clean_mode=False)
            self.assertTrue(started.wait(timeout=2.0))
            text, metrics = rt1.finish_tail(
                52, len(part), protocol.crc32_bytes(part.tobytes()), memoryview(b""), clean_mode=False
            )
            self.assertEqual(text, "Exact match.")
            assert metrics is not None
            self.assertEqual(metrics.decision_code, int(protocol.Decision.SPEAKER))
            self.assertEqual(len(model1.encode_calls), 1)
        finally:
            rt1.executor.shutdown(wait=True)

        # 2. Speech burst in tail MUST preempt settling preview and re-encode!
        started.clear()
        model2 = _SlowModel(text_fn=lambda a, m: "Tail speech." if len(a) > int(0.81 * cs.SAMPLE_RATE) else "Old.")
        rt2 = _make_mock_runtime(model2)
        try:
            part1 = np.concatenate([_tone(0.60, amp=0.18), _silence(0.20)])
            speech_tail = _tone(0.06, amp=0.18)
            full = np.concatenate([part1, speech_tail])
            rt2.push_audio(53, 0, memoryview(part1.tobytes()), True, None, clean_mode=False)
            self.assertTrue(started.wait(timeout=2.0))
            text, metrics = rt2.finish_tail(
                53,
                len(full),
                protocol.crc32_bytes(full.tobytes()),
                memoryview(speech_tail.tobytes()),
                clean_mode=False,
            )
            self.assertEqual(text, "Tail speech.")
            assert metrics is not None
            self.assertNotEqual(metrics.decision_code, int(protocol.Decision.SPEAKER))
            self.assertEqual(len(model2.encode_calls), 2)
        finally:
            rt2.executor.shutdown(wait=True)

        # 3. Clean-mode toggle at Stop MUST preempt settling preview and re-encode in clean mode!
        started.clear()
        model3 = _SlowModel(text_fn=lambda a, m: f"[{m}] ok")
        rt3 = _make_mock_runtime(model3)
        try:
            part1 = np.concatenate([_tone(0.60, amp=0.18), _silence(0.20)])
            tail = _silence(0.04)
            full = np.concatenate([part1, tail])
            rt3.push_audio(54, 0, memoryview(part1.tobytes()), True, None, clean_mode=False)
            self.assertTrue(started.wait(timeout=2.0))
            text, metrics = rt3.finish_tail(
                54,
                len(full),
                protocol.crc32_bytes(full.tobytes()),
                memoryview(tail.tobytes()),
                clean_mode=True,
            )
            self.assertEqual(text, "[clean] ok")
            assert metrics is not None
            self.assertEqual(metrics.decision_code, int(protocol.Decision.WHOLE))
            self.assertEqual(len(model3.encode_calls), 2)
        finally:
            rt3.executor.shutdown(wait=True)

    def test_cancel_all_preempts_and_clears_open_sessions(self):
        model = _FakeModel()
        rt = _make_mock_runtime(model)
        try:
            chunk = memoryview(_tone(0.2).tobytes())
            rt.push_audio(41, 0, chunk, False, None)
            self.assertIn(41, rt.sessions)
            sess = rt.sessions[41]
            rt.cancel_all()
            self.assertEqual(rt.sessions, {})
            self.assertTrue(sess.stop_event.is_set())
            self.assertTrue(sess.closed)
        finally:
            rt.executor.shutdown(wait=True)

    def test_superseded_session_releases_audio_before_disconnect(self):
        rt = _make_mock_runtime(_FakeModel())
        self.addCleanup(rt.executor.shutdown)
        chunk = memoryview(_tone(0.2).tobytes())
        rt.push_audio(1, 0, chunk, False, None)
        previous = rt.sessions[1]
        for sid in range(2, 10):
            rt.push_audio(sid, 0, chunk, False, None)
            self.assertEqual(list(rt.sessions), [sid])
        self.assertTrue(previous.stop_event.is_set())
        self.assertTrue(previous.closed)

    def test_mode_change_during_decode_discards_old_preview_before_publication(self):
        decoding = threading.Event()
        release = threading.Event()

        class _WaitAtDecode(_FakeModel):
            def decode_text(self, token_ids):
                decoding.set()
                release.wait(timeout=2.0)
                return super().decode_text(token_ids)

        rt = _make_mock_runtime(_WaitAtDecode(text_fn=lambda _, mode: mode))
        self.addCleanup(rt.executor.shutdown)
        self.addCleanup(release.set)
        drafts = []
        callback = lambda sid, revision, text: drafts.append(text)
        chunk = _tone(0.6)
        rt.push_audio(1, 0, memoryview(chunk.tobytes()), True, callback)
        self.assertTrue(decoding.wait(timeout=2.0))
        rt.push_audio(1, len(chunk), memoryview(chunk.tobytes()), True, callback, clean_mode=True)
        release.set()
        rt.executor.submit(lambda: None).result()
        self.assertEqual(drafts, [])
        self.assertIsNone(rt.sessions[1].draft)
        rt.push_audio(1, 2 * len(chunk), memoryview(chunk.tobytes()), True, callback, clean_mode=True)
        rt.executor.submit(lambda: None).result()
        self.assertEqual(drafts, ["clean"])

    def test_warm_populates_both_clean_and_verbatim_and_lazy_warms_remaining_buckets(self):
        # 1. Default lazy warmup: eager 3 s bucket before READY, then [11s, 6s, 1.5s] lazily.
        model = _FakeModel()
        rt = _make_mock_runtime(model)
        try:
            info = rt.warm()
            self.assertEqual(info["event"], "cohere_engine_warm")
            self.assertEqual(info["warm_mode"], "eager_3s")
            self.assertIn("clean", model.last_prompt_modes)
            self.assertIn("verbatim", model.last_prompt_modes)
            self.assertEqual(info["wired_limit_mb"], 4096.0)
            self.assertEqual([n for n, _ in model.encode_calls], [3 * cs.SAMPLE_RATE])
            rt.sync.assert_called_once()

            rt.start_lazy_warm()
            self.assertTrue(rt._lazy_warm_done.wait(timeout=2.0))
            self.assertEqual(
                [n for n, _ in model.encode_calls],
                [
                    3 * cs.SAMPLE_RATE,
                    11 * cs.SAMPLE_RATE,
                    6 * cs.SAMPLE_RATE,
                    int(1.5 * cs.SAMPLE_RATE),
                ],
            )
            # Lazy warmup buckets pass cooperative check + PREVIEW_SYNC_STRIDE.
            self.assertEqual([has_chk for _, has_chk in model.encode_calls], [False, True, True, True])
        finally:
            rt.executor.shutdown(wait=True)

        # 2. Explicit full synchronous warmup (`lazy=False`): covers all 4 buckets eagerly.
        model_full = _FakeModel()
        rt_full = _make_mock_runtime(model_full)
        try:
            info_full = rt_full.warm(lazy=False)
            self.assertEqual(info_full["warm_mode"], "full")
            self.assertEqual(
                [n for n, _ in model_full.encode_calls],
                [
                    11 * cs.SAMPLE_RATE,
                    6 * cs.SAMPLE_RATE,
                    3 * cs.SAMPLE_RATE,
                    int(1.5 * cs.SAMPLE_RATE),
                ],
            )
            rt_full.sync.assert_called_once()
        finally:
            rt_full.executor.shutdown(wait=True)

    def test_lazy_warmup_preempts_immediately_when_session_starts(self):
        lazy_started = threading.Event()

        class _SlowLazyModel(_FakeModel):
            def encode(self, audio_16k, *, check=None, sync_stride=None):
                self.encode_calls.append((len(audio_16k), check is not None))
                if check is not None and len(audio_16k) == 11 * cs.SAMPLE_RATE:
                    lazy_started.set()
                    for _ in range(40):
                        time.sleep(0.005)
                        check()
                return audio_16k, len(audio_16k)

        model = _SlowLazyModel(text_fn=lambda a, m: "Dictation 1 ok.")
        rt = _make_mock_runtime(model)
        try:
            rt.warm(lazy=True)
            rt.sync.reset_mock()
            rt.start_lazy_warm()
            self.assertTrue(lazy_started.wait(timeout=2.0))

            # Dictation #1 arrives immediately -> must preempt lazy warmup without running 6s/1.5s
            # or paying a redundant sync().
            audio = _tone(0.6, amp=0.18)
            raw = audio.tobytes()
            t0 = time.perf_counter()
            text, metrics = rt.finish_full(
                71, len(audio), protocol.crc32_bytes(raw), memoryview(raw), clean_mode=True
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(text, "Dictation 1 ok.")
            assert metrics is not None
            self.assertLess(dt_ms, 80.0)
            self.assertTrue(rt._lazy_warm_done.wait(timeout=1.0))
            # Only 3s (eager), 11s (preempted lazy), and 0.6s (Dictation #1) should have run!
            self.assertEqual(
                [n for n, _ in model.encode_calls],
                [3 * cs.SAMPLE_RATE, 11 * cs.SAMPLE_RATE, len(audio)],
            )
            rt.sync.assert_not_called()
        finally:
            rt.executor.shutdown(wait=True)

    def test_configure_wired_limit_preserves_model_limit_and_env_disable(self):
        model = _FakeModel()
        model.wired_limit_bytes = 3880 * 1024 * 1024
        with mock.patch.object(cs.cohere_v2, "load_model", return_value=model):
            rt = cs.CohereRuntime(
                Path("/tmp/fake-cohere"),
                language="en",
                decoder_q8=True,
            )
        try:
            self.assertEqual(rt.wired_limit_bytes, 3880 * 1024 * 1024)
        finally:
            rt.executor.shutdown(wait=True)

        model_disabled = _FakeModel()
        model_disabled.wired_limit_bytes = 0
        with (
            mock.patch.dict(os.environ, {"NEMO_COHERE_WIRED_LIMIT_MB": "0"}),
            mock.patch.object(cs.cohere_v2, "load_model", return_value=model_disabled),
        ):
            rt2 = cs.CohereRuntime(
                Path("/tmp/fake-cohere"),
                language="en",
                decoder_q8=True,
            )
        try:
            self.assertEqual(rt2.wired_limit_bytes, 0)
        finally:
            rt2.executor.shutdown(wait=True)

    def test_warm_uses_compact_max_tokens_and_preview_uses_sync_stride_4(self):
        model = _FakeModel(text_fn=lambda a, m: "Stride test")
        rt = _make_mock_runtime(model)
        try:
            rt.warm()
            rt.start_lazy_warm()
            self.assertTrue(rt._lazy_warm_done.wait(timeout=2.0))
            self.assertEqual(model.verify_max_tokens, [2, 2, 2])
            self.assertEqual(model.greedy_max_tokens, [2])

            model.encode_sync_strides.clear()
            audio = _tone(0.85, amp=0.18)
            _stream_deterministic(rt, 61, audio, chunk_ms=50, tail_ms=40)
            # Preview encode passes PREVIEW_SYNC_STRIDE (default 8); Stop encode passes None.
            self.assertIn(cs.PREVIEW_SYNC_STRIDE, model.encode_sync_strides)
            self.assertEqual(cs.PREVIEW_SYNC_STRIDE, 8)
            self.assertIsNone(model.encode_sync_strides[-1])
        finally:
            rt.executor.shutdown(wait=True)

    def test_push_audio_deduplicates_adaptive_silence_threshold_when_scheduling_preview(self):
        model = _FakeModel(text_fn=lambda a, m: "Dedup test")
        rt = _make_mock_runtime(model)
        try:
            # Prime an unsettled draft at 0.6 s.
            part1 = _tone(0.60, amp=0.18)
            rt.push_audio(62, 0, memoryview(part1.tobytes()), True, None)
            rt.executor.submit(lambda: None).result()
            self.assertIsNotNone(rt.sessions[62].draft)

            # Push 0.32 s more audio -> triggers a scheduled preview on unsettled draft.
            part2 = _tone(0.32, amp=0.18)
            with mock.patch.object(
                cs, "adaptive_silence_threshold", wraps=cs.adaptive_silence_threshold
            ) as thresh_spy:
                rt.push_audio(62, len(part1), memoryview(part2.tobytes()), True, None)
                # Must scan `adaptive_silence_threshold` at most ONCE during push_audio!
                self.assertEqual(thresh_spy.call_count, 1)
            rt.executor.submit(lambda: None).result()
        finally:
            rt.executor.shutdown(wait=True)


class ServerGcAndProtocolZeroCopyTests(unittest.TestCase):
    def test_read_frame_returns_readonly_memoryview_zero_copy(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            raw = b"\x01\x02\x03\x04" * 16
            payload = (0).to_bytes(8, "little") + raw
            protocol.write_frame(a, protocol.Op.AUDIO_16K, protocol.FLAG_WANT_DRAFT, 9, payload)
            frame = protocol.read_frame(b)
            self.assertIsNotNone(frame)
            assert frame is not None
            op, flags, sid, got = frame
            self.assertEqual((op, flags, sid), (protocol.Op.AUDIO_16K, protocol.FLAG_WANT_DRAFT, 9))
            self.assertIsInstance(got, memoryview)
            self.assertTrue(got.readonly)
            self.assertEqual(got, payload)
            off, view = protocol.decode_audio_chunk(got)
            self.assertEqual(off, 0)
            self.assertIsInstance(view, memoryview)
            self.assertTrue(view.readonly)
            self.assertEqual(protocol.crc32_bytes(view), protocol.crc32_bytes(raw))
        finally:
            a.close()
            b.close()

    def test_server_freezes_gc_and_sets_256k_uds_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            sock_path = Path(tmp) / "engine.sock"

            fake_rt = mock.MagicMock()
            fake_rt.warm.return_value = {}
            observed_bufs: list[tuple[int, int]] = []
            orig_accept = socket.socket.accept

            def spy_accept(self_sock):
                conn, addr = orig_accept(self_sock)
                return conn, addr

            real_read_frame = protocol.read_frame

            def capture_sock_bufs(conn):
                if not observed_bufs:
                    observed_bufs.append(
                        (
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
                        )
                    )
                return real_read_frame(conn)

            with (
                mock.patch.object(server, "create_runtime", return_value=fake_rt),
                mock.patch.object(server.signal, "signal"),
                mock.patch.object(server.gc, "freeze") as freeze_mock,
                mock.patch.object(server, "read_frame", side_effect=capture_sock_bufs),
            ):
                t = threading.Thread(
                    target=server.serve, args=(model_dir, sock_path), daemon=True
                )
                t.start()
                deadline = time.monotonic() + 5.0
                while not sock_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(sock_path.exists())

                c = _connect(sock_path, deadline)
                protocol.write_frame(c, protocol.Op.UNLOAD, 0, 0)
                op, _, _, _ = protocol.read_frame(c)
                self.assertEqual(op, protocol.Op.ACK)
                c.close()
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive())
                freeze_mock.assert_called_once()
                fake_rt.start_lazy_warm.assert_called_once()
                self.assertEqual(len(observed_bufs), 1)
                rcv, snd = observed_bufs[0]
                self.assertGreaterEqual(rcv, server.UDS_SOCKET_BUF_BYTES)
                self.assertGreaterEqual(snd, server.UDS_SOCKET_BUF_BYTES)

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_encode_pipelined_passes_sync_false_for_cohere_model_and_keeps_mock_compat(self):
        assert cs is not None and np is not None
        fake = _FakeModel()
        rt = _make_mock_runtime(fake)
        audio = np.zeros(1600, dtype=np.float32)

        # Fake model without `sync` kwarg keeps working.
        mem, val = rt._encode_pipelined(audio, check=None, sync_stride=None)
        self.assertEqual(len(fake.encode_calls), 1)
        self.assertIsNotNone(mem)
        self.assertEqual(val, len(audio))

        # Real CohereAsrV2Model subclass receives `sync=False`.
        observed: list[dict] = []

        class _RealLikeModel(cs.cohere_v2.CohereAsrV2Model):
            def __init__(self):
                pass

            def encode(self, audio_16k, *, check=None, sync_stride=None, sync=True):
                observed.append({"check": check, "sync_stride": sync_stride, "sync": sync})
                return "mem", None

        rt.model = _RealLikeModel()
        mem2, val2 = rt._encode_pipelined(audio, check=None, sync_stride=4)
        self.assertEqual((mem2, val2), ("mem", None))
        # Preemptible preview (`check is not None`) must keep default `sync=True`.
        sentinel_check = lambda *_a, **_kw: None
        mem3, val3 = rt._encode_pipelined(audio, check=sentinel_check, sync_stride=4)
        self.assertEqual((mem3, val3), ("mem", None))
        # Explicit `NEMO_COHERE_STOP_PIPELINE=0` disables `sync=False` on Stop.
        with mock.patch.dict(os.environ, {"NEMO_COHERE_STOP_PIPELINE": "0"}, clear=False):
            mem4, val4 = rt._encode_pipelined(audio, check=None, sync_stride=4)
            self.assertEqual((mem4, val4), ("mem", None))
        self.assertEqual(
            observed,
            [
                {"check": None, "sync_stride": 4, "sync": False},
                {"check": sentinel_check, "sync_stride": 4, "sync": True},
                {"check": None, "sync_stride": 4, "sync": True},
            ],
        )


@unittest.skipUnless(HAS_MLX_DEPS, "requires numpy nemo-engine environment")
class HiddenDraftCadenceTests(unittest.TestCase):
    """Meter-only sessions (`want_draft=False`) preview sparsely mid-speech, not at pauses."""

    def _runtime(self):
        rt = _make_mock_runtime(_FakeModel(text_fn=lambda a, m: f"spoken {len(a)}"))
        self.addCleanup(rt.executor.shutdown)
        return rt

    @staticmethod
    def _unsettled_session(rt, sid: int, want_draft: bool, silence_ms: int):
        """One second of speech plus `silence_ms` of quiet, with an unsettled draft of the speech."""
        sess = rt._get_or_create(sid, want_draft, False)
        audio = np.concatenate([_tone(1.0, amp=0.18), _silence(silence_ms / 1000)])
        sess.append_f32_bytes(memoryview(audio.tobytes()))
        sess.draft = cs.DraftState(
            chunk_start=0,
            audio_samples=int(0.8 * cs.SAMPLE_RATE),
            tokens=(1, 2),
            text="Draft text",
            clean_mode=False,
            language="en",
            peak_rms=0.12,
            trailing_silence_ms=0,
            settled=False,
        )
        return sess, (sess.sample_count * 1000) // cs.SAMPLE_RATE

    def test_defaults_keep_visible_timing_and_relax_hidden_timing(self):
        self.assertEqual(cs.DRAFT_STEP_MS, 200)
        self.assertEqual(cs.PAUSE_DRAFT_STEP_MS, 150)
        self.assertEqual(cs.HIDDEN_DRAFT_STEP_MS, 600)

    def test_hidden_cadence_env_override_and_floor(self):
        code = "from nemo_engine import cohere_scheduler as cs; print(cs.HIDDEN_DRAFT_STEP_MS)"
        for raw, expected in (("900", "900"), ("50", str(cs.DRAFT_STEP_MS)), ("junk", "600")):
            with self.subTest(raw=raw):
                env = {**os.environ, "NEMO_COHERE_HIDDEN_DRAFT_MS": raw}
                out = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=ENGINE_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(out.stdout.strip(), expected)

    def test_mid_speech_deadline_is_600_ms_hidden_and_200_ms_visible(self):
        rt = self._runtime()
        for visible, step in ((True, 200), (False, 600)):
            sess, elapsed = self._unsettled_session(rt, 10 + visible, visible, silence_ms=0)
            with self.subTest(visible=visible):
                sess.last_draft_sched_ms = elapsed - (step - 10)
                self.assertFalse(rt._should_schedule_preview(sess, elapsed))
                sess.last_draft_sched_ms = elapsed - step
                self.assertTrue(rt._should_schedule_preview(sess, elapsed))
        # The 200 ms deadline is not enough once the text is hidden.
        sess, elapsed = self._unsettled_session(rt, 20, False, silence_ms=0)
        sess.last_draft_sched_ms = elapsed - 200
        self.assertFalse(rt._should_schedule_preview(sess, elapsed))

    def test_settling_a_pause_ignores_the_hidden_spacing(self):
        rt = self._runtime()
        for visible in (True, False):
            # 200 ms of silence crosses `SETTLE_SILENCE_MS` after only 150 ms of spacing.
            sess, elapsed = self._unsettled_session(rt, 30 + visible, visible, silence_ms=200)
            with self.subTest(visible=visible):
                sess.last_draft_sched_ms = elapsed - cs.PAUSE_DRAFT_STEP_MS
                self.assertTrue(rt._should_schedule_preview(sess, elapsed))

    def test_settled_draft_resumes_and_renews_at_the_regular_pause_spacing(self):
        rt = self._runtime()
        for visible in (True, False):
            sess = rt._get_or_create(40 + visible, visible, False)
            speech = _tone(1.0, amp=0.18)
            sess.append_f32_bytes(memoryview(np.concatenate([speech, _silence(0.4)]).tobytes()))
            sess.draft = cs.DraftState(
                chunk_start=0,
                audio_samples=sess.sample_count,
                tokens=(1, 2),
                text="Done",
                clean_mode=False,
                language="en",
                peak_rms=0.18,
                trailing_silence_ms=400,
                settled=True,
            )
            with self.subTest(visible=visible):
                # Speech resumes right after the settled draft: the next draft is due at once
                # (after the 150 ms pause spacing), however slowly hidden drafts run mid-speech.
                sess.append_f32_bytes(memoryview(_tone(0.05, amp=0.18).tobytes()))
                elapsed = (sess.sample_count * 1000) // cs.SAMPLE_RATE
                sess.last_draft_sched_ms = elapsed - cs.PAUSE_DRAFT_STEP_MS
                self.assertTrue(rt._should_schedule_preview(sess, elapsed))
                sess.last_draft_sched_ms = elapsed - (cs.PAUSE_DRAFT_STEP_MS - 20)
                self.assertFalse(rt._should_schedule_preview(sess, elapsed))

    def test_a_sentence_waiting_for_its_next_word_keeps_the_regular_spacing(self):
        rt = self._runtime()
        sess, elapsed = self._unsettled_session(rt, 50, False, silence_ms=0)
        sess.last_draft_sched_ms = elapsed - 200
        self.assertFalse(rt._should_schedule_preview(sess, elapsed))
        sess.sentence = (sess.draft, int(0.5 * cs.SAMPLE_RATE))
        self.assertTrue(rt._should_schedule_preview(sess, elapsed))

    def test_toggling_the_text_on_mid_session_restores_the_200_ms_rhythm(self):
        rt = self._runtime()
        sess, elapsed = self._unsettled_session(rt, 60, False, silence_ms=0)
        sess.last_draft_sched_ms = elapsed - 250
        self.assertFalse(rt._should_schedule_preview(sess, elapsed))
        # The next push carries the new setting and schedules the 250 ms old draft at once.
        rt.push_audio(60, sess.sample_count, memoryview(b""), True, lambda *_: None)
        rt.executor.submit(lambda: None).result()
        self.assertTrue(sess.want_draft)
        self.assertEqual(sess.last_draft_sched_ms, elapsed)

    def test_continuous_speech_schedules_a_third_of_the_gpu_previews_when_hidden(self):
        starts = {}
        for visible in (True, False):
            rt = self._runtime()
            sid = 70 + visible
            audio = np.ascontiguousarray(_tone(4.0, amp=0.18), dtype="<f4")
            step = cs.SAMPLE_RATE // 20  # 50 ms
            marks: list[int] = []
            for pos in range(0, len(audio), step):
                rt.push_audio(
                    sid,
                    pos,
                    memoryview(audio[pos : pos + step].tobytes()),
                    visible,
                    lambda *_: None,
                )
                rt.executor.submit(lambda: None).result()
                last = rt.sessions[sid].last_draft_sched_ms
                if last and (not marks or marks[-1] != last):
                    marks.append(last)
            starts[visible] = marks
        gaps_visible = [b - a for a, b in zip(starts[True], starts[True][1:])]
        gaps_hidden = [b - a for a, b in zip(starts[False], starts[False][1:])]
        self.assertTrue(gaps_visible and gaps_hidden)
        self.assertGreaterEqual(min(gaps_visible), 200)
        self.assertLessEqual(max(gaps_visible), 300)
        self.assertGreaterEqual(min(gaps_hidden), 600)
        self.assertLessEqual(max(gaps_hidden), 700)
        self.assertGreaterEqual(len(starts[True]), 2 * len(starts[False]))


if __name__ == "__main__":
    unittest.main()
