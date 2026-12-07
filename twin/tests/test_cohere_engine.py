"""Unit and integration tests for Cohere Transcribe 2 (`cohere_asr_v2`) in Nemo Twin."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

TWIN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TWIN_ROOT.parent
sys.path.insert(0, str(TWIN_ROOT / "engine"))

from twin_engine import protocol, server

try:
    import numpy as np

    from twin_engine import cohere_scheduler, cohere_v2

    HAS_MLX_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    cohere_scheduler = None  # type: ignore[assignment]
    cohere_v2 = None  # type: ignore[assignment]
    HAS_MLX_DEPS = False

_ENV_MODEL_DIR = os.environ.get("NEMO_COHERE_MODEL_DIR", "").strip()
DEFAULT_COHERE_SNAPSHOT = (
    Path(_ENV_MODEL_DIR)
    if _ENV_MODEL_DIR
    else Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--CohereLabs--cohere-transcribe-2.0"
    / "snapshots"
    / "48365bd792a8542f8a833ee468c261106a9dc80d"
)
_ENV_CLEAN_WAV = os.environ.get("NEMO_COHERE_CLEAN_TEST_WAV", "").strip()
CLEAN_TEST_WAV = Path(_ENV_CLEAN_WAV) if _ENV_CLEAN_WAV else None
SPEECH_CORPUS_DIR = REPO_ROOT / "benchmarks" / "speech"


def _read_wav_f32(path: Path):
    assert np is not None
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 16000
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _decode_fixture_f32(fixture_id: str):
    flac_path = SPEECH_CORPUS_DIR / "audio" / f"{fixture_id}.flac"
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / f"{fixture_id}.wav"
        subprocess.run(
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(flac_path),
                str(wav_path),
            ],
            check=True,
        )
        return _read_wav_f32(wav_path)


def _stream_audio_and_wait(
    runtime,
    session_id: int,
    audio,
    *,
    chunk_ms: int = 100,
    tail_ms: int = 80,
    want_draft: bool = True,
    clean_mode: bool = False,
    stop_clean_mode: bool | None = None,
    wait_between_previews: bool = True,
):
    """Stream 16 kHz audio into `runtime` in chunks, letting previews finish deterministically."""
    assert np is not None
    drafts: list[tuple[int, int, str]] = []

    def push_draft(sid: int, rev: int, text: str) -> None:
        drafts.append((sid, rev, text))

    f32 = np.ascontiguousarray(audio, dtype="<f4")
    total_samples = len(f32)
    tail_samples = min(total_samples, (tail_ms * 16_000) // 1000)
    stream_end = total_samples - tail_samples
    step = (chunk_ms * 16_000) // 1000

    pos = 0
    while pos < stream_end:
        nxt = min(pos + step, stream_end)
        chunk_bytes = memoryview(f32[pos:nxt].tobytes())
        runtime.push_audio(
            session_id,
            pos,
            chunk_bytes,
            want_draft,
            push_draft,
            clean_mode=clean_mode,
        )
        pos = nxt
        if wait_between_previews:
            # Wait deterministically for any scheduled preview to finish (simulates 1x pacing).
            runtime.executor.submit(lambda: None).result()

    tail_bytes = memoryview(f32[stream_end:].tobytes())
    expected_crc = protocol.crc32_bytes(f32.tobytes())
    final_clean = clean_mode if stop_clean_mode is None else stop_clean_mode
    text, metrics = runtime.finish_tail(
        session_id,
        total_samples,
        expected_crc,
        tail_bytes,
        clean_mode=final_clean,
    )
    return text, metrics, drafts


class ProtocolAndDispatchTests(unittest.TestCase):
    def test_flag_clean_mode_constant_and_metrics_size_unchanged(self):
        self.assertEqual(protocol.MAGIC, b"NTM2")
        self.assertEqual(protocol.FLAG_WANT_DRAFT, 1 << 0)
        self.assertEqual(protocol.FLAG_CLEAN_MODE, 1 << 1)
        self.assertEqual(protocol.METRICS.size, 48)
        self.assertEqual(int(protocol.Decision.WHOLE), 0)
        self.assertEqual(int(protocol.Decision.CTC_SPAN), 1)
        self.assertEqual(int(protocol.Decision.SPEAKER), 2)
        self.assertEqual(int(protocol.Decision.SCORE), 3)

    def test_flag_clean_mode_uds_frame_roundtrip(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            combined_flags = protocol.FLAG_WANT_DRAFT | protocol.FLAG_CLEAN_MODE
            pcm = b"\x00" * (160 * 4)
            audio_payload = struct.pack("<Q", 0) + pcm
            protocol.write_frame(a, protocol.Op.AUDIO_16K, combined_flags, 7, audio_payload)
            op, flags, sid, got = protocol.read_frame(b)
            self.assertEqual(op, protocol.Op.AUDIO_16K)
            self.assertTrue(bool(flags & protocol.FLAG_WANT_DRAFT))
            self.assertTrue(bool(flags & protocol.FLAG_CLEAN_MODE))
            self.assertEqual(sid, 7)
            offset, view = protocol.decode_audio_chunk(got)
            self.assertEqual(offset, 0)
            self.assertEqual(len(view), len(pcm))

            stop_payload = struct.pack("<QI", 160, protocol.crc32_bytes(pcm))
            protocol.write_frame(a, protocol.Op.STOP_TAIL, protocol.FLAG_CLEAN_MODE, 7, stop_payload)
            op2, flags2, sid2, got2 = protocol.read_frame(b)
            self.assertEqual(op2, protocol.Op.STOP_TAIL)
            self.assertFalse(bool(flags2 & protocol.FLAG_WANT_DRAFT))
            self.assertTrue(bool(flags2 & protocol.FLAG_CLEAN_MODE))
            self.assertEqual(sid2, 7)
            total, crc, tail = protocol.decode_stop_tail(got2)
            self.assertEqual(total, 160)
            self.assertEqual(crc, protocol.crc32_bytes(pcm))
            self.assertEqual(len(tail), 0)
        finally:
            a.close()
            b.close()

    def test_model_type_detection_and_auto_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            cohere_dir = Path(tmp) / "cohere"
            cohere_dir.mkdir()
            (cohere_dir / "config.json").write_text(
                json.dumps({"model_type": "cohere_asr_v2"}), encoding="utf-8"
            )
            nemo_dir = Path(tmp) / "nemo"
            nemo_dir.mkdir()
            (nemo_dir / "config.json").write_text(
                json.dumps({"model_type": "nemotron_h"}), encoding="utf-8"
            )
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()

            self.assertEqual(server.detect_model_type(cohere_dir), "cohere_asr_v2")
            self.assertEqual(server.detect_model_type(nemo_dir), "nemotron_h")
            self.assertEqual(server.detect_model_type(empty_dir), "")

            fake_cohere = object()
            fake_nemo = object()
            mock_cohere_cls = mock.MagicMock(return_value=fake_cohere)
            fake_cohere_mod = types.ModuleType("twin_engine.cohere_scheduler")
            fake_cohere_mod.CohereTwinRuntime = mock_cohere_cls  # type: ignore[attr-defined]
            with (
                mock.patch.dict(
                    sys.modules, {"twin_engine.cohere_scheduler": fake_cohere_mod}
                ),
                mock.patch.object(
                    server, "TwinRuntime", return_value=fake_nemo
                ) as mock_nemo_cls,
            ):
                self.assertIs(server.create_runtime(cohere_dir), fake_cohere)
                mock_cohere_cls.assert_called_once_with(cohere_dir)
                mock_nemo_cls.assert_not_called()

                self.assertIs(server.create_runtime(nemo_dir), fake_nemo)
                mock_nemo_cls.assert_called_once()

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy twin-engine environment")
    def test_helpers_language_chunks_and_silence_rules(self):
        assert np is not None and cohere_v2 is not None and cohere_scheduler is not None
        self.assertEqual(cohere_v2.resolve_language("en"), "en")
        self.assertEqual(cohere_v2.resolve_language("auto"), "auto")
        self.assertEqual(cohere_v2.resolve_language("JA"), "ja")
        with self.assertRaises(ValueError):
            cohere_v2.resolve_language("klingon")

        self.assertEqual(cohere_v2.join_segment_texts(["Hello.", "World."], "en"), "Hello. World.")
        self.assertEqual(cohere_v2.join_segment_texts(["こんにちは", "世界"], "ja"), "こんにちは世界")

        # Quiet-boundary splitter: <=35 s is a single span, >35 s splits near quietest window.
        short = np.zeros(10 * 16_000, dtype=np.float32)
        self.assertEqual(cohere_v2.split_audio_chunks(short), [(0, len(short))])
        long_audio = np.full(40 * 16_000, 0.2, dtype=np.float32)
        # Put a silent valley at 32.0 s .. 32.2 s.
        long_audio[32 * 16_000 : int(32.2 * 16_000)] = 0.0
        spans = cohere_v2.split_audio_chunks(long_audio)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[0][1], 32 * 16_000)
        self.assertEqual(spans[1], (32 * 16_000, len(long_audio)))

        # Fast-accept safety rules
        speech_then_silence = np.concatenate(
            [
                np.full(3 * 16_000, 0.1, dtype=np.float32),
                np.zeros(int(0.4 * 16_000), dtype=np.float32),
            ]
        )
        draft_settled = cohere_scheduler.DraftState(
            chunk_start=0,
            audio_samples=int(3.25 * 16_000),
            tokens=(10, 20, 30),
            text="Hello world.",
            clean_mode=False,
            language="en",
            peak_rms=0.1,
            trailing_silence_ms=240,
            settled=True,
        )
        self.assertTrue(
            cohere_scheduler.can_fast_accept_draft(
                draft=draft_settled,
                audio=speech_then_silence,
                active_start=0,
                clean_mode=False,
                language="en",
            )
        )
        # Mode mismatch MUST reject fast-accept.
        self.assertFalse(
            cohere_scheduler.can_fast_accept_draft(
                draft=draft_settled,
                audio=speech_then_silence,
                active_start=0,
                clean_mode=True,
                language="en",
            )
        )
        # Speech burst in uncovered tail MUST reject fast-accept.
        speech_tail = speech_then_silence.copy()
        speech_tail[int(3.3 * 16_000) : int(3.35 * 16_000)] = 0.05
        self.assertFalse(
            cohere_scheduler.can_fast_accept_draft(
                draft=draft_settled,
                audio=speech_tail,
                active_start=0,
                clean_mode=False,
                language="en",
            )
        )
        # Draft with <200 ms trailing silence inside draft MUST reject fast-accept.
        draft_unsettled = cohere_scheduler.DraftState(
            chunk_start=0,
            audio_samples=int(3.04 * 16_000),
            tokens=(10, 20),
            text="Hello",
            clean_mode=False,
            language="en",
            peak_rms=0.1,
            trailing_silence_ms=40,
            settled=False,
        )
        self.assertFalse(
            cohere_scheduler.can_fast_accept_draft(
                draft=draft_unsettled,
                audio=speech_then_silence,
                active_start=0,
                clean_mode=False,
                language="en",
            )
        )


@unittest.skipUnless(
    HAS_MLX_DEPS and (DEFAULT_COHERE_SNAPSHOT / "model.safetensors").is_file(),
    f"Requires mlx/numpy and cached Cohere Transcribe 2 snapshot at {DEFAULT_COHERE_SNAPSHOT}",
)
class CohereEngineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert cohere_scheduler is not None
        cls.runtime = cohere_scheduler.CohereTwinRuntime(
            DEFAULT_COHERE_SNAPSHOT, language="en", decoder_q8=True
        )
        cls.warm_info = cls.runtime.warm()
        cls.wav_005s = _decode_fixture_f32("005s-lunch")
        cls.wav_010s = _decode_fixture_f32("010s-garden")

    def test_model_loaded_with_q8_decoder_and_fused_bf16_encoder(self):
        assert self.runtime.model is not None
        self.assertTrue(self.runtime.model.decoder_quantized)
        self.assertTrue(self.runtime.model.encoder_fused)
        self.assertTrue(self.warm_info["decoder_q8"])
        self.assertTrue(self.warm_info["encoder_fused"])

    def test_verify_and_continue_exact_token_parity(self):
        assert self.runtime.model is not None
        model = self.runtime.model
        prompt = model.prompt_tokens("en", "verbatim")

        def run_checks():
            for wav in (self.wav_005s, self.wav_010s):
                mem, val = model.encode(wav)
                ref = model.decode_greedy(mem, val, prompt)
                self.assertGreater(len(ref), 8)

                # 1. Empty draft
                self.assertEqual(model.verify_and_continue(mem, val, prompt, []), ref)
                # 2. Exact full draft
                self.assertEqual(model.verify_and_continue(mem, val, prompt, ref), ref)
                # 3. Tail extension (missing last 5 tokens)
                self.assertEqual(model.verify_and_continue(mem, val, prompt, ref[:-5]), ref)
                # 4. Mid-prefix corruption (must rewind KV cache cleanly and regenerate exact suffix)
                mid = len(ref) // 2
                mutated = list(ref)
                mutated[mid] = (mutated[mid] + 29) % 10000 + 100
                self.assertEqual(model.verify_and_continue(mem, val, prompt, mutated), ref)
                # 5. First-token corruption (complete rewind to offset == len(prompt))
                bad_first = list(ref)
                bad_first[0] = (bad_first[0] + 41) % 10000 + 100
                self.assertEqual(model.verify_and_continue(mem, val, prompt, bad_first), ref)
                # 6. Overshooting draft with extra trailing bogus tokens (must hit EOS early)
                self.assertEqual(
                    model.verify_and_continue(mem, val, prompt, ref + [100, 101, 102]),
                    ref,
                )
                # 7. Budget cap strictly respected
                capped = model.verify_and_continue(mem, val, prompt, ref, max_tokens=6)
                self.assertEqual(capped, ref[:6])

        self.runtime.executor.submit(run_checks).result()

    def test_rolling_drafts_finish_tail_matches_finish_full_on_nemo_fixtures(self):
        assert np is not None and cohere_scheduler is not None
        for sid_base, wav in ((101, self.wav_005s), (102, self.wav_010s)):
            full_bytes = memoryview(np.ascontiguousarray(wav, dtype="<f4").tobytes())
            full_crc = protocol.crc32_bytes(full_bytes)
            full_text, full_metrics = self.runtime.finish_full(
                sid_base, len(wav), full_crc, full_bytes, clean_mode=False
            )
            self.assertEqual(full_metrics.decision_code, int(protocol.Decision.WHOLE))
            self.assertEqual(full_metrics.streamed, 0)
            self.assertTrue(full_text)

            tail_text, tail_metrics, drafts = _stream_audio_and_wait(
                self.runtime,
                sid_base + 100,
                wav,
                chunk_ms=100,
                tail_ms=80,
                want_draft=True,
                clean_mode=False,
            )
            self.assertEqual(tail_text, full_text)
            assert tail_metrics is not None
            self.assertEqual(tail_metrics.streamed, 1)
            self.assertIn(
                tail_metrics.decision_code,
                (int(protocol.Decision.SPEAKER), int(protocol.Decision.SCORE)),
            )
            self.assertGreaterEqual(len(drafts), 1)
            self.assertGreaterEqual(tail_metrics.commit_updates, 1)

            # Abrupt stop: trim trailing silence to 50 ms so Decision.SCORE runs verify_and_continue.
            thresh = cohere_scheduler.adaptive_silence_threshold(
                cohere_scheduler.max_frame_rms(wav)
            )
            sil_ms = cohere_scheduler.trailing_silence_ms(wav, thresh)
            trim_samples = max(0, ((sil_ms - 50) * 16_000) // 1000)
            abrupt_wav = wav[: len(wav) - trim_samples] if trim_samples > 0 else wav
            abrupt_bytes = memoryview(np.ascontiguousarray(abrupt_wav, dtype="<f4").tobytes())
            abrupt_ref, _ = self.runtime.finish_full(
                sid_base + 200,
                len(abrupt_wav),
                protocol.crc32_bytes(abrupt_bytes),
                abrupt_bytes,
                clean_mode=False,
            )
            abrupt_text, abrupt_metrics, _ = _stream_audio_and_wait(
                self.runtime,
                sid_base + 300,
                abrupt_wav,
                chunk_ms=100,
                tail_ms=120,
                want_draft=True,
                clean_mode=False,
            )
            self.assertEqual(abrupt_text, abrupt_ref)
            assert abrupt_metrics is not None
            self.assertEqual(abrupt_metrics.decision_code, int(protocol.Decision.SCORE))
            self.assertEqual(abrupt_metrics.streamed, 1)

    def test_clean_mode_prompt_and_immediate_stop_toggle_discards_draft(self):
        assert self.runtime.model is not None and np is not None
        verb_prompt = self.runtime.model.prompt_tokens("en", "verbatim")
        clean_prompt = self.runtime.model.prompt_tokens("en", "clean")
        self.assertNotEqual(verb_prompt, clean_prompt)

        wav = self.wav_005s
        wav_bytes = memoryview(np.ascontiguousarray(wav, dtype="<f4").tobytes())
        clean_ref, _ = self.runtime.finish_full(
            499, len(wav), protocol.crc32_bytes(wav_bytes), wav_bytes, clean_mode=True
        )
        toggled_text, toggled_metrics, _ = _stream_audio_and_wait(
            self.runtime,
            500,
            wav,
            chunk_ms=150,
            tail_ms=100,
            want_draft=True,
            clean_mode=False,
            stop_clean_mode=True,
        )
        self.assertEqual(toggled_text, clean_ref)
        assert toggled_metrics is not None
        self.assertEqual(toggled_metrics.decision_code, int(protocol.Decision.WHOLE))

    @unittest.skipUnless(
        CLEAN_TEST_WAV is not None and CLEAN_TEST_WAV.is_file(),
        "set NEMO_COHERE_CLEAN_TEST_WAV to a disfluent 16 kHz WAV to run clean-vs-verbatim check",
    )
    def test_clean_vs_verbatim_mode_on_disfluent_wav(self):
        assert CLEAN_TEST_WAV is not None and np is not None
        wav = _read_wav_f32(CLEAN_TEST_WAV)
        wav_bytes = memoryview(np.ascontiguousarray(wav, dtype="<f4").tobytes())
        wav_crc = protocol.crc32_bytes(wav_bytes)

        verb_text, _ = self.runtime.finish_full(
            501, len(wav), wav_crc, wav_bytes, clean_mode=False
        )
        clean_text, _ = self.runtime.finish_full(
            502, len(wav), wav_crc, wav_bytes, clean_mode=True
        )
        self.assertIn("uh", verb_text.lower())
        self.assertNotIn("uh", clean_text.lower())

        toggled_text, toggled_metrics, _ = _stream_audio_and_wait(
            self.runtime,
            503,
            wav,
            chunk_ms=150,
            tail_ms=100,
            want_draft=True,
            clean_mode=False,
            stop_clean_mode=True,
        )
        self.assertEqual(toggled_text, clean_text)
        assert toggled_metrics is not None
        self.assertEqual(toggled_metrics.decision_code, int(protocol.Decision.WHOLE))

    def test_five_seconds_silence_returns_empty_string(self):
        assert np is not None
        sil = np.zeros(5 * 16_000, dtype="<f4")
        text, metrics, drafts = _stream_audio_and_wait(
            self.runtime, 601, sil, chunk_ms=250, tail_ms=250, want_draft=True
        )
        self.assertEqual(text, "")
        self.assertEqual(drafts, [])
        assert metrics is not None
        self.assertEqual(metrics.output_tokens, 0)
        self.assertLess(metrics.total_engine_ms, 10.0)

    def test_crc_mismatch_and_continuity_gap_return_none_for_need_full(self):
        assert np is not None
        wav = np.ascontiguousarray(self.wav_005s[: 2 * 16_000], dtype="<f4")
        first = memoryview(wav[: 16_000].tobytes())
        tail = memoryview(wav[16_000:].tobytes())
        real_crc = protocol.crc32_bytes(wav.tobytes())

        # 1. Bad CRC on STOP_TAIL
        self.runtime.push_audio(701, 0, first, False, None)
        t_bad, m_bad = self.runtime.finish_tail(701, len(wav), real_crc ^ 0xDEADBEEF, tail)
        self.assertIsNone(t_bad)
        self.assertIsNone(m_bad)

        # 2. Sample count mismatch on STOP_TAIL
        self.runtime.push_audio(702, 0, first, False, None)
        t_len, m_len = self.runtime.finish_tail(702, len(wav) + 16, real_crc, tail)
        self.assertIsNone(t_len)
        self.assertIsNone(m_len)

        # 3. Continuity gap on push_audio -> finish_tail returns (None, None)
        self.runtime.push_audio(703, 0, first, False, None)
        self.runtime.push_audio(703, 16_000 + 320, tail, False, None)
        t_gap, m_gap = self.runtime.finish_tail(703, len(wav), real_crc, memoryview(b""))
        self.assertIsNone(t_gap)
        self.assertIsNone(m_gap)

    def test_cancel_cleans_session_and_next_session_succeeds(self):
        assert np is not None
        wav = np.ascontiguousarray(self.wav_005s, dtype="<f4")
        chunk = memoryview(wav[: 2 * 16_000].tobytes())
        self.runtime.push_audio(801, 0, chunk, True, None)
        self.runtime.cancel(801)
        self.assertNotIn(801, self.runtime.sessions)
        # Follow-up session works cleanly after cancel.
        text, metrics, _ = _stream_audio_and_wait(
            self.runtime, 802, wav, chunk_ms=200, tail_ms=100, want_draft=True
        )
        self.assertTrue(text and "lunch" in text.lower())
        assert metrics is not None
        self.assertGreater(metrics.output_tokens, 0)


if __name__ == "__main__":
    unittest.main()
