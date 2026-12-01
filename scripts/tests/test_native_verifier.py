import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nemo_native_verifier import FixedPrefixAdmission, NativeVerifier


class VerifierTests(unittest.TestCase):
    model = SimpleNamespace(llm=None, config=SimpleNamespace(eos_token_id=[99]))

    def decode(self, rows, hint, limit, passes, native_recovery=True, admission=None):
        verifier = NativeVerifier.__new__(NativeVerifier)

        verifier.native_recovery = native_recovery
        verifier.admission = admission

        def score(lm, embeddings, proposal):
            expected, predictions = passes.pop(0)
            self.assertEqual(proposal, expected)
            self.assertEqual(len(predictions), len(proposal) + 1)
            return predictions

        verifier.score = score
        result = verifier.decode(self.model, range(rows), hint, limit)
        self.assertFalse(passes)
        return result

    def test_mismatch_rechecks_suffix_with_corrected_prefix(self):
        self.assertEqual(
            self.decode(10, [1, 2, 3], 8, [([1, 2, 3], [1, 7, 8, 9]), ([1, 7, 3], [1, 7, 3, 99])]),
            [1, 7, 3, 99],
        )

    def test_nonterminal_draft_restarts_cached_mlx_recovery(self):
        self.assertIsNone(self.decode(10, [1, 2], 8, [([1, 2], [1, 7, 3])], native_recovery=False))

    def test_accepted_end_token_stops_before_trailing_draft(self):
        self.assertEqual(self.decode(10, [1, 99, 3], 8, [([1, 99, 3], [1, 99, 3, 4])]), [1, 99])

    def test_token_limit_counts_bonus_prediction(self):
        self.assertEqual(self.decode(10, [1, 2], 2, [([1], [1, 8])]), [1, 8])

    def test_full_context_falls_back_without_returning_partial_text(self):
        self.assertIsNone(self.decode(511, [1], 4, [([1], [1, 2])]))


    def test_required_prefix_guard_validates_the_truncated_offer(self):
        admission = FixedPrefixAdmission(bytes(56 * 2688 * 2), [261])
        embeddings = SimpleNamespace(shape=(219, 2688))
        self.assertFalse(admission.admits(embeddings, 39))

        checked_offers = []
        def decline(embeddings, offer_length):
            checked_offers.append(offer_length)
            return False

        guard = SimpleNamespace(admits=decline)
        self.assertIsNone(self.decode(219, list(range(100, 142)), 40, [],
                                      native_recovery=False, admission=guard))
        self.assertEqual(checked_offers, [39])
        self.assertEqual(self.decode(219, [1], 40, [([1], [99, 2])], admission=guard), [99])
        self.assertEqual(checked_offers, [39])

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
    def test_native_prefix_matches_bits_and_keeps_the_first_scored_row_outside_it(self):
        import mlx.core as mx

        with mx.stream(mx.cpu):
            prefix = bytes(56 * 2688 * 2)
            admission = FixedPrefixAdmission(prefix, [160])
            identical = mx.zeros((151, 2688), mx.bfloat16)
            changed = mx.concatenate([mx.ones((1, 2688), mx.bfloat16), identical[1:]], axis=0)
            self.assertTrue(admission.admits(identical, 9))
            self.assertFalse(admission.admits(changed, 9))
            self.assertFalse(admission.admits(identical.astype(mx.float32), 9))
            self.assertFalse(admission.admits(identical[:56], 104))

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
    def test_rust_draft_rows_keep_existing_verifier_request_bytes(self):
        import mlx.core as mx

        verifier = NativeVerifier.__new__(NativeVerifier)
        verifier.cached = False
        verifier.child = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(struct.pack("<II", 6, 11)))

        def embed(ids):
            self.assertEqual(ids, [6])
            return bytes.fromhex("0040") * 2688

        verifier.tokens = SimpleNamespace(embed=embed)
        with mx.stream(mx.cpu):
            prompt = mx.ones((1, 2688), dtype=mx.bfloat16)
            self.assertEqual(verifier.score(None, prompt, [6]), (6, 11))
        self.assertEqual(verifier.child.stdin.getvalue(),
                         struct.pack("<II", 2, 2) + bytes.fromhex("803f") * 2688
                         + bytes.fromhex("0040") * 2688)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
    def test_refused_rust_draft_rows_use_existing_mlx_gather(self):
        import mlx.core as mx

        verifier = NativeVerifier.__new__(NativeVerifier)
        verifier.cached = False
        verifier.tokens = SimpleNamespace(embed=lambda _: None)
        verifier.child = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(struct.pack("<II", 6, 11)))
        with mx.stream(mx.cpu):
            prompt = mx.ones((1, 2688), dtype=mx.bfloat16)
            lm = SimpleNamespace(backbone=SimpleNamespace(
                embeddings=lambda ids: mx.broadcast_to(ids[:, None], (ids.size, 2688)).astype(mx.bfloat16)
            ))
            self.assertEqual(verifier.score(lm, prompt, [6]), (6, 11))
        self.assertEqual(verifier.child.stdin.getvalue(),
                         struct.pack("<II", 2, 2) + bytes.fromhex("803f") * 2688
                         + bytes.fromhex("c040") * 2688)

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_refused_rust_text_replays_only_pre_eos_ids_to_mlx_decoder(self):
        from nemo_mlx_audio import TokenRuntime

        tokenizer = object()
        model = SimpleNamespace(_tokenizer=tokenizer, config=SimpleNamespace(eos_token_id=[11]))
        runtime = SimpleNamespace(decode=Mock(return_value=None))
        stages = Mock()
        decoder = Mock(text="  restored text ")
        with (patch("nemo_mtp.audio_tokens", return_value=iter([0, 1, 11, 8])) as generate,
              patch("nemo_mtp.StreamingDetokenizer", return_value=decoder) as open_decoder):
            text = TokenRuntime.transcribe(runtime, model, None, None, 8, 2048, (), stages, (), ())
        self.assertEqual(text, "restored text")
        generate.assert_called_once_with(model, None, None, 8, 2048, (), stages=stages,
                                         alternates=(), scheduled=())
        runtime.decode.assert_called_once_with([0, 1])
        open_decoder.assert_called_once_with(tokenizer, skip_special_tokens=False)
        self.assertEqual(decoder.add_token.call_args_list, [call(0), call(1)])
        decoder.finalize.assert_called_once_with()
        self.assertEqual(stages.count.call_args_list, [call(tokens=1), call(tokens=1)])
        stages.mark.assert_called_once_with("emit")


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
class CaptureTests(unittest.TestCase):
    def test_later_recovery_replays_the_committed_input_and_accepted_proposal(self):
        import mlx.core as mx
        import numpy as np
        from nemo_verifier_capture import Capture

        def embed(ids):
            return mx.broadcast_to(ids[:, None], (ids.size, 2688)).astype(mx.bfloat16)

        lm = SimpleNamespace(backbone=SimpleNamespace(embeddings=embed))
        with tempfile.TemporaryDirectory() as directory, mx.stream(mx.cpu):
            prefix = embed(mx.array([100, 101]))
            capture = Capture(directory, prefix, [99], 8.95)
            offered = embed(mx.array([100, 101, 1, 2]))[None]
            capture.save(lm, offered, [1, 2], [1, 7, 3], 5.0)
            capture.save(lm, embed(mx.array([7, 3, 4]))[None], [3, 4], [3, 8, 9], 2.0, 7)
            capture.save(lm, embed(mx.array([8]))[None], [], [99], 2.0, 8)

            meta = json.loads((capture.directory / "02.json").read_text())
            self.assertEqual(meta["committed_before"], [1, 7, 3])
            self.assertEqual(meta["mlx_pass_rows"], 1)
            self.assertEqual(meta["prefix_rows"], 6)
            data = (capture.directory / "02.nvr1").read_bytes()
            ids = mx.array(np.frombuffer(data[8:], dtype="<u2").reshape(6, 2688))
            self.assertEqual(ids.view(mx.bfloat16)[:, 0].astype(mx.int32).tolist(),
                             [100, 101, 1, 7, 3, 8])
