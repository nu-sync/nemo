import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nemo_native_verifier import NativeVerifier


class VerifierTests(unittest.TestCase):
    model = SimpleNamespace(llm=None, config=SimpleNamespace(eos_token_id=[99]))

    def decode(self, rows, hint, limit, passes, native_recovery=True):
        verifier = NativeVerifier.__new__(NativeVerifier)

        verifier.native_recovery = native_recovery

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
