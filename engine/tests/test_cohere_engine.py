"""Unit and integration tests for Cohere Transcribe 2 (`cohere_asr_v2`) in Nemo."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
import wave

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parent
sys.path.insert(0, str(ENGINE_ROOT))

from nemo_engine import protocol, server

try:
    import mlx.core as mx
    import numpy as np

    from nemo_engine import cohere_decoder, cohere_scheduler, cohere_v2

    HAS_MLX_DEPS = True
except ImportError:
    mx = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    cohere_decoder = None  # type: ignore[assignment]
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
    def test_preview_trial_flags_are_in_the_response_header_only(self):
        stats = protocol.Verification(expanded=True, alternative=True, completed=True)
        flags = protocol.STOP_PROFILE | protocol.PREVIEW_STATE["preempt"] | stats.flags(range(20), [98])
        self.assertEqual(flags, 0xF1)
        metrics = protocol.FinalMetrics(response_flags=flags)
        self.assertEqual(metrics.encode(), protocol.FinalMetrics().encode())
        runtime = mock.Mock()
        runtime.finish_tail.return_value = ("Ready", metrics)
        state = server._ServerState(runtime)
        client, worker = socket.socketpair()
        state.register_conn(1, worker)
        thread = threading.Thread(
            target=server._handle_client,
            args=(1, worker, False, state, threading.Event(), lambda: None),
        )
        thread.start()
        try:
            with client:
                client.settimeout(2)
                protocol.write_frame(client, protocol.Op.STOP_TAIL, 0, 17, struct.pack("<QI", 0, 0))
                op, result_flags, sid, payload = protocol.read_frame(client)
                self.assertEqual((op, result_flags, sid), (protocol.Op.FINAL_TEXT, 0xF1, 17))
                self.assertEqual(bytes(payload), protocol.encode_final_text("Ready", protocol.FinalMetrics()))
        finally:
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_verification_flags_report_exact_repair_and_partial_paths(self):
        v = protocol.Verification()
        self.assertEqual(v.flags([1], [1]), 1 << 2)
        self.assertEqual(v.flags([1], [1, 2]), 2 << 2)
        v.expanded = True
        self.assertEqual(v.flags([1], [1]), 3 << 2)
        self.assertEqual(v.flags([1, 2], [1, 3]), (6 << 2) | (1 << 5))
        v.alternative = True
        self.assertEqual(v.flags(range(5), [0, 9]), (5 << 2) | (2 << 5))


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

    def test_model_type_detection_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cohere_dir = Path(tmp) / "cohere"
            cohere_dir.mkdir()
            (cohere_dir / "config.json").write_text(
                json.dumps({"model_type": "cohere_asr_v2"}), encoding="utf-8"
            )
            other_dir = Path(tmp) / "other"
            other_dir.mkdir()
            (other_dir / "config.json").write_text(
                json.dumps({"model_type": "unsupported_model"}), encoding="utf-8"
            )
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()

            self.assertEqual(server.detect_model_type(cohere_dir), "cohere_asr_v2")
            self.assertEqual(server.detect_model_type(other_dir), "unsupported_model")
            self.assertEqual(server.detect_model_type(empty_dir), "")

            fake_cohere = object()
            mock_cohere_cls = mock.MagicMock(return_value=fake_cohere)
            fake_cohere_mod = types.ModuleType("nemo_engine.cohere_scheduler")
            fake_cohere_mod.CohereRuntime = mock_cohere_cls  # type: ignore[attr-defined]
            with mock.patch.dict(
                sys.modules, {"nemo_engine.cohere_scheduler": fake_cohere_mod}
            ):
                self.assertIs(server.create_runtime(cohere_dir), fake_cohere)
                mock_cohere_cls.assert_called_once_with(cohere_dir)

                with self.assertRaisesRegex(ValueError, "cohere_asr_v2"):
                    server.create_runtime(other_dir)
                with self.assertRaisesRegex(ValueError, "cohere_asr_v2"):
                    server.create_runtime(empty_dir)

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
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

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_decoder_mode_resolution_and_non_m5_fallback(self):
        assert cohere_decoder is not None
        with mock.patch.object(cohere_decoder, "supports_m5_nax", return_value=True):
            self.assertEqual(cohere_decoder.resolve_decoder_mode(True, mode="auto"), "nax_i8")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(False, mode="auto"), "bf16")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(True, mode="bf16"), "bf16")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(True, mode="q8"), "q8")
        # M1-M4 Macs without MPP NAX must cleanly fall back without crashing.
        with mock.patch.object(cohere_decoder, "supports_m5_nax", return_value=False):
            self.assertEqual(cohere_decoder.resolve_decoder_mode(True, mode="auto"), "q8")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(False, mode="auto"), "bf16")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(True, mode="nax_i8"), "q8")
            self.assertEqual(cohere_decoder.resolve_decoder_mode(False, mode="nax_i8"), "bf16")
        with self.assertRaises(ValueError):
            cohere_decoder.resolve_decoder_mode(True, mode="invalid_mode")

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_speculative_suffix_proposal_rules_and_guards(self):
        assert cohere_decoder is not None

        class _FakeTok:
            def __init__(self, vocab: dict[str, int]):
                self._vocab = vocab

            def get_vocab(self) -> dict[str, int]:
                return dict(self._vocab)

        vocab = {
            ",": 10,
            ".": 11,
            "?": 12,
            "\u2581that": 20,
            "\u2581That": 21,
            "\u2581i": 22,
            "\u2581I": 23,
            "\u2581and": 30,
            "\u2581uh": 31,
            "\u2581was": 32,
            "\u2581great": 33,
            "\u2581really": 34,
            "\u2581good": 35,
            "\u2581today": 36,
            "\u2581the": 37,
            "\u2581store": 38,
            "\u2581window": 39,
            "\u2581meet": 40,
            "\u2581ends": 41,
        }
        tables = cohere_decoder.TokenizerEditTables(_FakeTok(vocab))
        self.assertIn(11, tables.sent_end_ids)
        self.assertIn(10, tables.punct_ids)
        self.assertNotIn(10, tables.sent_end_ids)
        self.assertEqual(tables.lower_to_cap[20], 21)
        self.assertEqual(tables.cap_to_lower[21], 20)

        # 1. Comma deletion (`010s-garden` pattern): [',', '▁and', '▁was', '▁great', '.'] -> '▁and'
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(30, [10, 30, 32, 33, 11], 0, tables),
            ([32, 33, 11], 2),
        )
        # 2. Clean-mode filler deletion: [',', '▁uh', ',', '▁really', '▁good', '▁today', '.'] -> '▁really'
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(
                34, [10, 31, 10, 34, 35, 36, 11], 0, tables
            ),
            ([35, 36, 11], 4),
        )
        # 3. Punctuation + capitalization flip: `, that` -> `. That` and `. That` -> `, that`
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(11, [10, 20, 32, 33, 11], 0, tables),
            ([21, 32, 33, 11], 1),
        )
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(10, [11, 21, 32, 33, 11], 0, tables),
            ([20, 32, 33, 11], 1),
        )
        # Pronoun "I" stays capitalized across `, I` <-> `. I`!
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(11, [10, 23, 32, 33, 11], 0, tables),
            ([23, 32, 33, 11], 1),
        )
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(10, [11, 23, 32, 33, 11], 0, tables),
            ([23, 32, 33, 11], 1),
        )
        # 4. Period deletion + case flip: `. That was great.` -> `▁that`
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(20, [11, 21, 32, 33, 11], 0, tables),
            ([32, 33, 11], 2),
        )
        # 5. Punctuation insertion before a word: `that was great.` -> `,` or `.`
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(10, [20, 32, 33, 11], 0, tables),
            ([20, 32, 33, 11], 0),
        )
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(11, [20, 32, 33, 11], 0, tables),
            ([21, 32, 33, 11], 0),
        )
        # 6. Distant repeated stopword (`▁the` 7 tokens later) MUST NOT false-jump.
        distant = [39, 11, 32, 33, 34, 35, 36, 37, 40, 41, 11]
        self.assertIsNone(
            cohere_decoder.propose_high_confidence_suffix(37, distant, 0, tables)
        )
        # 7. Short suffix (<3 tokens remaining) skips repair.
        self.assertIsNone(
            cohere_decoder.propose_high_confidence_suffix(11, [10, 20, 32], 0, tables)
        )

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_fast_kv_cache_zero_copy_prefill_trim_and_growth(self):
        assert cohere_decoder is not None and mx is not None
        with mx.stream(mx.cpu):
            kv = cohere_decoder.FastKVCache()
            self.assertTrue(kv.empty())
            k0 = mx.ones((1, 4, 10, 128), dtype=mx.bfloat16)
            v0 = mx.full((1, 4, 10, 128), 2.0, dtype=mx.bfloat16)
            rk, rv = kv.update_and_fetch(k0, v0)
            self.assertIs(rk, k0)
            self.assertIs(rv, v0)
            self.assertEqual(kv.size(), 10)

            # Trim to 6 and overwrite 4 tokens inside existing slab (no reallocation).
            self.assertEqual(kv.trim(4), 4)
            self.assertEqual(kv.size(), 6)
            k1 = mx.full((1, 4, 4, 128), 3.0, dtype=mx.bfloat16)
            v1 = mx.full((1, 4, 4, 128), 4.0, dtype=mx.bfloat16)
            rk1, rv1 = kv.update_and_fetch(k1, v1)
            mx.eval(rk1, rv1)
            self.assertEqual(rk1.shape, (1, 4, 10, 128))
            self.assertEqual(float(rk1[0, 0, 5, 0].item()), 1.0)
            self.assertEqual(float(rk1[0, 0, 6, 0].item()), 3.0)

            # Appending 1 more token grows slab by step (256) cleanly.
            k2 = mx.full((1, 4, 1, 128), 5.0, dtype=mx.bfloat16)
            v2 = mx.full((1, 4, 1, 128), 6.0, dtype=mx.bfloat16)
            rk2, rv2 = kv.update_and_fetch(k2, v2)
            mx.eval(rk2, rv2)
            self.assertEqual(rk2.shape, (1, 4, 11, 128))
            self.assertEqual(float(rk2[0, 0, 10, 0].item()), 5.0)
            self.assertGreater(kv.nbytes, 0)

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_synthetic_decoder_verify_and_repair_parity_on_cpu(self):
        assert cohere_v2 is not None and cohere_decoder is not None and mx is not None
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            cfg = cohere_v2.ModelConfig(
                encoder_config={
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "intermediate_size": 128,
                    "attention_bias": False,
                    "mlp_bias": True,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "convolution_bias": True,
                    "conv_kernel_size": 3,
                    "subsampling_factor": 4,
                    "subsampling_conv_channels": 16,
                    "subsampling_conv_kernel_size": 3,
                    "subsampling_conv_stride": 2,
                    "num_mel_bins": 16,
                },
                decoder_config={
                    "vocab_size": 64,
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "intermediate_size": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "attention_bias": False,
                    "mlp_bias": False,
                    "max_position_embeddings": 128,
                    "encoder_hidden_size": 64,
                },
                vocab_size=64,
                tie_word_embeddings=True,
                eos_token_id=3,
                decoder_start_token_id=4,
            )

            class _FakeTok:
                def get_vocab(self):
                    return {",": 10, ".": 11, "\u2581that": 20, "\u2581That": 21}

            mx.random.seed(123)
            for mode_arg in ("bf16", "q8"):
                m = cohere_v2.CohereAsrV2Model(cfg)
                params = [
                    (k, v.astype(mx.bfloat16))
                    for k, v in cohere_v2.tree_flatten(m.parameters())
                ]
                m.load_weights(params)
                m.model["decoder"].optimize(
                    quantize=(mode_arg == "q8"), mode=mode_arg, tokenizer=_FakeTok()
                )
                mx.eval(m.parameters())
                mem = mx.random.normal((1, 20, 64), dtype=mx.bfloat16)
                val = mx.ones((1, 20), dtype=mx.bool_)
                mx.eval(mem, val)
                prompt = [4, 5, 6, 7]
                ref = m.decode_greedy(mem, val, prompt, max_tokens=20)
                self.assertGreaterEqual(len(ref), 10)
                for draft in (
                    [],
                    list(ref),
                    list(ref[:-4]),
                    list(ref[:4]) + [(ref[4] + 9) % 60 + 4] + list(ref[5:]),
                    list(ref[:4]) + [10] + list(ref[4:]),
                    list(ref[:4]) + list(ref[5:]),
                    list(ref[:3]) + [55] + list(ref[4:10]) + [56] + list(ref[11:]),
                    [15 + (i * 7) % 40 for i in range(len(ref))],
                ):
                    self.assertEqual(
                        m.verify_and_continue(mem, val, prompt, draft, max_tokens=20),
                        ref,
                    )
                    self.assertEqual(
                        m.verify_and_continue(mem, val, prompt, draft, max_tokens=6),
                        ref[:6],
                    )
        finally:
            mx.set_default_device(prev_dev)

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_encoder_stop_async_flush_and_encode_sync_false_bit_exact(self):
        assert mx is not None and np is not None and cohere_v2 is not None
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            cfg = cohere_v2.ModelConfig(
                encoder_config={
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 6,
                    "num_attention_heads": 2,
                    "head_dim": 16,
                    "attention_bias": False,
                    "mlp_bias": False,
                    "conv_kernel_size": 9,
                    "convolution_bias": False,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "subsampling_conv_kernel_size": 3,
                    "subsampling_conv_stride": 2,
                    "subsampling_conv_channels": 16,
                    "subsampling_factor": 8,
                    "num_mel_bins": 128,
                },
                decoder_config={
                    "hidden_size": 32,
                    "encoder_hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "attention_bias": False,
                    "mlp_bias": False,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "vocab_size": 64,
                    "max_position_embeddings": 128,
                },
                vocab_size=64,
                tie_word_embeddings=True,
                eos_token_id=3,
                decoder_start_token_id=4,
            )
            mx.random.seed(7)
            m = cohere_v2.CohereAsrV2Model(cfg)
            m.eval()
            mx.eval(m.parameters())

            audio = np.random.default_rng(7).standard_normal(16_000).astype(np.float32) * 0.05
            wf = mx.array(audio, dtype=mx.float32)
            feats, lengths, seq_len_int = m._extract_features_fast(wf)
            feats = feats.astype(m._encoder_dtype())
            enc = m.model["encoder"]

            # 1. Custom async_flush_layers flushes at requested layer indices on Stop (`check=None`)
            #    and produces bit-exact identical output to `async_flush_layers=()`.
            flushed: list[int] = []
            real_async_eval = mx.async_eval

            def spy_async_eval(*args, **kwargs):
                flushed.append(len(args))
                return real_async_eval(*args, **kwargs)

            with mock.patch.object(cohere_v2.mx, "async_eval", side_effect=spy_async_eval):
                out_none, val_none, _ = enc(
                    feats, lengths, valid_len_int=seq_len_int, async_flush_layers=()
                )
                mx.eval(out_none)
                self.assertEqual(len(flushed), 0)

                out_flushed, val_flushed, _ = enc(
                    feats, lengths, valid_len_int=seq_len_int, async_flush_layers=(1, 3)
                )
                mx.eval(out_flushed)
                self.assertEqual(len(flushed), 2)

            self.assertIsNone(val_none)
            self.assertIsNone(val_flushed)
            self.assertTrue(bool(mx.array_equal(out_none, out_flushed).item()))

            # 2. `encode(..., sync=False)` skips trailing `mx.eval(memory)` and pipelines
            #    bit-exact identically into `decode_greedy` and `verify_and_continue`.
            eval_calls = 0
            real_eval = mx.eval

            def spy_eval(*args, **kwargs):
                nonlocal eval_calls
                eval_calls += 1
                return real_eval(*args, **kwargs)

            with mock.patch.object(cohere_v2.mx, "eval", side_effect=spy_eval):
                mem_sync, val_sync = m.encode(audio, sync=True)
                self.assertEqual(eval_calls, 1)
                eval_calls = 0
                mem_nosync, val_nosync = m.encode(audio, sync=False)
                self.assertEqual(eval_calls, 0)

            self.assertIsNone(val_sync)
            self.assertIsNone(val_nosync)
            prompt = [4, 5, 6]
            ref_toks = m.decode_greedy(mem_sync, val_sync, prompt, max_tokens=10)
            pipe_toks = m.decode_greedy(mem_nosync, val_nosync, prompt, max_tokens=10)
            self.assertEqual(pipe_toks, ref_toks)
            mem_nosync2, val_nosync2 = m.encode(audio, sync=False)
            self.assertEqual(
                m.verify_and_continue(mem_nosync2, val_nosync2, prompt, ref_toks[:3], max_tokens=10),
                ref_toks,
            )
            mx.eval(mem_nosync)
            self.assertTrue(bool(mx.array_equal(mem_sync, mem_nosync).item()))
        finally:
            mx.set_default_device(prev_dev)

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_stop_pipeline_env_gate_and_inline_frontend_bit_exact(self):
        assert mx is not None and cohere_v2 is not None
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEMO_COHERE_STOP_PIPELINE", None)
            self.assertTrue(cohere_v2.resolve_stop_pipeline())
            os.environ["NEMO_COHERE_STOP_PIPELINE"] = "0"
            self.assertFalse(cohere_v2.resolve_stop_pipeline())
            os.environ["NEMO_COHERE_STOP_PIPELINE"] = "1"
            self.assertTrue(cohere_v2.resolve_stop_pipeline())

        # Verify self-contained CohereAudioFrontend matches stock mlx_audio bit-for-bit.
        from mlx_audio.stt.models.cohere_asr.audio import (
            CohereAudioFrontend as StockFrontend,
        )
        from mlx_audio.stt.models.cohere_asr.config import (
            PreprocessorConfig as StockConfig,
        )

        ref = StockFrontend(StockConfig())
        got = cohere_v2.CohereAudioFrontend(cohere_v2.PreprocessorConfig())
        ref_win, got_win = ref._stft_window(), got._stft_window()
        mx.eval(ref_win, got_win, ref.fb, got.fb)
        self.assertTrue(bool(mx.array_equal(ref_win, got_win).item()))
        self.assertTrue(bool(mx.array_equal(ref.fb, got.fb).item()))

    @unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
    def test_w8a8_disk_cache_write_hit_parity_corrupt_stale_prune_and_readonly_fallback(self):
        assert mx is not None and np is not None and cohere_v2 is not None
        from mlx.utils import tree_flatten
        from tokenizers import Tokenizer, models

        from nemo_engine import cohere_kernels

        if not cohere_kernels.has_nax_support():
            self.skipTest("requires M5+ NAX hardware for w8a8 quantization")

        cfg_dict = {
            "model_type": "cohere_asr_v2",
            "encoder_config": {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "head_dim": 32,
                "attention_bias": False,
                "mlp_bias": False,
                "conv_kernel_size": 9,
                "convolution_bias": False,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10000.0},
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "subsampling_conv_channels": 16,
                "subsampling_factor": 8,
                "num_mel_bins": 128,
            },
            "decoder_config": {
                "hidden_size": 64,
                "encoder_hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "attention_bias": False,
                "mlp_bias": False,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10000.0},
                "vocab_size": 64,
                "max_position_embeddings": 128,
            },
            "vocab_size": 64,
            "tie_word_embeddings": True,
            "eos_token_id": 3,
            "decoder_start_token_id": 4,
        }

        def _collect_all(model):
            out = {f"p.{k}": v for k, v in tree_flatten(model.parameters())}
            model.model["encoder"].export_fused_state(out)
            for k, v in tree_flatten(model.model["decoder"]._optimized.parameters()):
                out[f"d.{k}"] = v
            return out

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "model"
            cache_dir = root / "cache"
            model_dir.mkdir()

            (model_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
            vocab = {
                "<|startofcontext|>": 0,
                "<|startoftranscript|>": 1,
                "<|pnc|>": 2,
                "<|endoftext|>": 3,
                "<|bos|>": 4,
                "<|clean|>": 5,
                "<|verbatim|>": 6,
                "<|en|>": 7,
                "hello": 8,
            }
            tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="hello"))
            tok.save(str(model_dir / "tokenizer.json"))

            mx.random.seed(123)
            src_model = cohere_v2.CohereAsrV2Model(cfg_dict)
            src_weights = {
                k: v.astype(mx.bfloat16) for k, v in tree_flatten(src_model.parameters())
            }
            mx.eval(src_weights)
            mx.save_safetensors(str(model_dir / "model.safetensors"), src_weights)
            del src_model, src_weights

            # 1. Uncached reference load
            ref_model = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=False,
                wired_limit_mb=0,
            )
            self.assertFalse(ref_model.w8a8_cache_hit)
            self.assertEqual(ref_model.encoder_quant_mode, "w8a8")

            # 2. Cold miss populates cache atomically + prunes stale files beyond bound
            cache_dir.mkdir()
            for idx in range(4):
                stale = cache_dir / f"stale{idx}.safetensors"
                stale.write_bytes(b"stale")
                os.utime(stale, (1_000 + idx, 1_000 + idx))
            old_tmp = cache_dir / ".tmp-99999-old.safetensors"
            old_tmp.write_bytes(b"tmp")
            os.utime(old_tmp, (1_000, 1_000))

            miss_model = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=True,
                cache_dir=cache_dir,
                wired_limit_mb=0,
            )
            self.assertFalse(miss_model.w8a8_cache_hit)
            self.assertFalse(old_tmp.exists())
            cached_files = [
                p for p in cache_dir.glob("*.safetensors") if not p.name.startswith(".")
            ]
            self.assertEqual(len(cached_files), cohere_v2.MAX_W8A8_CACHE_ENTRIES)

            # 3. Warm hit loads bit-exact identical weights & outputs
            hit_model = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=True,
                cache_dir=cache_dir,
                wired_limit_mb=0,
            )
            self.assertTrue(hit_model.w8a8_cache_hit)
            self.assertEqual(hit_model.encoder_quant_mode, "w8a8")
            ref_all = _collect_all(ref_model)
            hit_all = _collect_all(hit_model)
            self.assertEqual(set(ref_all.keys()), set(hit_all.keys()))
            for k in ref_all:
                self.assertEqual(ref_all[k].dtype, hit_all[k].dtype, k)
                self.assertEqual(ref_all[k].shape, hit_all[k].shape, k)
                self.assertTrue(bool(mx.array_equal(ref_all[k], hit_all[k]).item()), k)

            audio = np.random.default_rng(9).standard_normal(16_000).astype(np.float32) * 0.05
            prompt = [4, 0, 1, 2, 5, 7]
            mem_ref, val_ref = ref_model.encode(audio, sync=True)
            mem_hit, val_hit = hit_model.encode(audio, sync=True)
            self.assertTrue(bool(mx.array_equal(mem_ref, mem_hit).item()))
            self.assertEqual(
                hit_model.decode_greedy(mem_hit, val_hit, prompt, max_tokens=8),
                ref_model.decode_greedy(mem_ref, val_ref, prompt, max_tokens=8),
            )

            # 4. Env gate disables cache cleanly
            with mock.patch.dict(
                os.environ,
                {
                    "NEMO_COHERE_W8A8_DISK_CACHE": "0",
                    "NEMO_COHERE_W8A8_CACHE_DIR": str(cache_dir),
                },
                clear=False,
            ):
                env_off = cohere_v2.load_model(
                    model_dir,
                    encoder_quant="w8a8",
                    decoder_q8=True,
                    wired_limit_mb=0,
                )
                self.assertFalse(env_off.w8a8_cache_hit)

            # 5. Corrupt cache file falls back cleanly and refreshes valid cache
            cache_key = cohere_v2._compute_w8a8_cache_key(
                model_dir,
                encoder_quant="w8a8",
                decoder_mode=ref_model.model["decoder"].decoder_mode,
                load_alignment_heads=False,
            )
            cache_file = cache_dir / f"{cache_key}.safetensors"
            self.assertTrue(cache_file.is_file())
            cache_file.write_bytes(b"corrupted-safetensors-payload")
            recovered = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=True,
                cache_dir=cache_dir,
                wired_limit_mb=0,
            )
            self.assertFalse(recovered.w8a8_cache_hit)
            rehit = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=True,
                cache_dir=cache_dir,
                wired_limit_mb=0,
            )
            self.assertTrue(rehit.w8a8_cache_hit)

            # 6. Stale format_version metadata falls back cleanly
            mx.save_safetensors(
                str(cache_file),
                {"dummy": mx.zeros((1,), dtype=mx.float32)},
                metadata={"format_version": "999", "cache_key": cache_key},
            )
            stale_fallback = cohere_v2.load_model(
                model_dir,
                encoder_quant="w8a8",
                decoder_q8=True,
                disk_cache=True,
                cache_dir=cache_dir,
                wired_limit_mb=0,
            )
            self.assertFalse(stale_fallback.w8a8_cache_hit)

            # 7. Read-only cache directory gracefully falls back without error or chmod
            ro_dir = root / "readonly_cache"
            ro_dir.mkdir(mode=0o500)
            os.chmod(ro_dir, 0o500)
            try:
                ro_model = cohere_v2.load_model(
                    model_dir,
                    encoder_quant="w8a8",
                    decoder_q8=True,
                    disk_cache=True,
                    cache_dir=ro_dir,
                    wired_limit_mb=0,
                )
                self.assertFalse(ro_model.w8a8_cache_hit)
                self.assertEqual(list(ro_dir.iterdir()), [])
                self.assertEqual(ro_dir.stat().st_mode & 0o777, 0o500)
            finally:
                os.chmod(ro_dir, 0o700)


@unittest.skipUnless(
    HAS_MLX_DEPS and (DEFAULT_COHERE_SNAPSHOT / "model.safetensors").is_file(),
    f"Requires mlx/numpy and cached Cohere Transcribe 2 snapshot at {DEFAULT_COHERE_SNAPSHOT}",
)
class CohereEngineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert cohere_scheduler is not None
        cls.runtime = cohere_scheduler.CohereRuntime(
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
        self.assertGreater(self.runtime.wired_limit_bytes, 0)
        self.assertEqual(
            self.runtime.wired_limit_bytes, self.runtime.model.wired_limit_bytes
        )

    def test_trailing_invalid_encoder_frame_matches_decoder_all_valid_contract(self):
        assert self.runtime.model is not None and cohere_decoder is not None and np is not None
        model = self.runtime.model
        prompt = model.prompt_tokens("en", "verbatim")
        # 160 samples/mel-frame: trimming trailing zero-pad mel frame keeps BOTH
        # seq_len % 8 == 0 (480 frames -> 60 enc frames; 6.0 s = 600 frames -> 75 enc frames)
        # and seq_len % 8 == 1 (481 frames -> 61 enc frames) strictly all_valid (`valid is None`).
        wav_mod0 = self.wav_005s[: 480 * 160]
        wav_mod1 = self.wav_005s[: 481 * 160]
        wav_6s = np.pad(self.wav_005s, (0, max(0, 96_000 - len(self.wav_005s))))[:96_000]

        def run_checks():
            mem0, val0 = model.encode(wav_mod0)
            self.assertIsNone(val0)
            self.assertEqual(mem0.shape[1], 60)
            self.assertTrue(cohere_decoder._all_valid_fast(val0))
            ref0 = model.decode_greedy(mem0, val0, prompt)
            self.assertEqual(model.verify_and_continue(mem0, val0, prompt, ref0[:-3]), ref0)

            mem1, val1 = model.encode(wav_mod1)
            self.assertIsNone(val1)
            self.assertEqual(mem1.shape[1], 61)
            self.assertTrue(cohere_decoder._all_valid_fast(val1))
            ref1 = model.decode_greedy(mem1, val1, prompt)
            self.assertEqual(model.verify_and_continue(mem1, val1, prompt, ref1[:-3]), ref1)

            mem6, val6 = model.encode(wav_6s)
            self.assertIsNone(val6)
            self.assertEqual(mem6.shape[1], 75)
            self.assertTrue(cohere_decoder._all_valid_fast(val6))

        self.runtime.executor.submit(run_checks).result()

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

    def test_speculative_suffix_repair_edit_scenarios_masked_and_preemption(self):
        assert self.runtime.model is not None and mx is not None and cohere_decoder is not None
        assert cohere_scheduler is not None
        model = self.runtime.model
        tok = model._tokenizer
        assert tok is not None
        prompt = model.prompt_tokens("en", "verbatim")
        comma_id = tok.encode(",", add_special_tokens=False).ids[0]
        period_id = tok.encode(".", add_special_tokens=False).ids[0]
        uh_ids = tok.encode(", uh,", add_special_tokens=False).ids
        tables = cohere_decoder.TokenizerEditTables(tok)

        def run_checks():
            for wav in (self.wav_005s, self.wav_010s):
                mem, val = model.encode(wav)
                ref = model.decode_greedy(mem, val, prompt)

                # 1. Comma deletion (real 010s-garden streaming rewind pattern)
                d_comma_del = list(ref[:5]) + [comma_id] + list(ref[5:])
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_comma_del), ref)

                # 2. Clean-mode filler deletion (`, uh,`)
                d_filler = list(ref[:5]) + uh_ids + list(ref[5:])
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_filler), ref)

                # 3. Punctuation + capitalization flip (`, that` -> `. That`)
                for idx in range(2, len(ref) - 4):
                    if ref[idx] == period_id and ref[idx + 1] in tables.cap_to_lower:
                        d_pcap = list(ref)
                        d_pcap[idx] = comma_id
                        d_pcap[idx + 1] = tables.cap_to_lower[ref[idx + 1]]
                        self.assertEqual(
                            model.verify_and_continue(mem, val, prompt, d_pcap), ref
                        )
                        break

                # 4. Missing word in draft (insertion at idx=5, incl. repeated stopword case!)
                d_ins = list(ref[:5]) + list(ref[6:])
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_ins), ref)

                # 5. Multi-token rewrite (replace 2 tokens with 3 bogus tokens)
                d_multi = list(ref[:4]) + [100, 101, 102] + list(ref[6:])
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_multi), ref)

                # 6. Two separate mid-sentence edits in one utterance
                d_two = list(ref)
                d_two[3] = (d_two[3] + 31) % 10000 + 100
                mid = len(ref) // 2
                if mid > 6:
                    d_two[mid] = (d_two[mid] + 37) % 10000 + 100
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_two), ref)

                # 7. Unrelated adversarial garbage draft
                d_garbage = [100 + (i * 17) % 5000 for i in range(len(ref))]
                self.assertEqual(model.verify_and_continue(mem, val, prompt, d_garbage), ref)

                # 8. Masked (non-all-valid) encoder memory with trailing padded frames
                mem_pad = mx.pad(mem, ((0, 0), (0, 4), (0, 0)))
                base_val = (
                    val if val is not None else mx.ones((1, mem.shape[1]), dtype=mx.bool_)
                )
                val_pad = mx.concatenate([base_val, mx.zeros((1, 4), dtype=mx.bool_)], axis=1)
                mx.eval(mem_pad, val_pad)
                ref_pad = model.decode_greedy(mem_pad, val_pad, prompt)
                self.assertEqual(
                    model.verify_and_continue(mem_pad, val_pad, prompt, d_comma_del),
                    ref_pad,
                )

                # 9. Cooperative preemption `check()` fires right after Pass 1 / between repair passes
                calls = 0

                def preempt_after_pass1(*_args, **_kwargs):
                    nonlocal calls
                    calls += 1
                    if calls >= 2:
                        raise cohere_scheduler.Interrupted

                with self.assertRaises(cohere_scheduler.Interrupted):
                    model.verify_and_continue(
                        mem, val, prompt, d_comma_del, check=preempt_after_pass1
                    )
                self.assertEqual(calls, 2)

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
            # The last partial frame can contribute a fraction of a millisecond.
            trim_samples = max(0, round((sil_ms - 50) * cohere_scheduler.SAMPLE_RATE / 1000))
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
