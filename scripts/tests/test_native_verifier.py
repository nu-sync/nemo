import sys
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
