"""Checks for greedy tree verification on sibling and incomplete paths."""
import unittest

from test_cohere_decoder import HAS_MLX_DEPS, cohere_decoder as cd, mx


@unittest.skipUnless(HAS_MLX_DEPS, "requires MLX")
class EndingTreeTests(unittest.TestCase):
    def test_reuse_revisions_only_through_shared_anchor(self):
        older = [(1, 2, 4, 5, 6, 7), (1, 3, 4, 5, 6, 8), (1, 2, 4, 5, 6, 7), (1, 2, 5, 6)]
        self.assertEqual(list(cd.ending_candidates([1, 3, 4, 5, 6, 9], older)), [(1, 2, 4, 5, 6, 9)])

    def test_attention_and_positions_follow_ancestry(self):
        with mx.stream(mx.cpu):
            extra, edges, (mask, delta) = cd._pack_tree(2, [1, 2, 3], [[1, 7, 8], [1, 7, 9], [6]], 9)
            self.assertEqual(extra, [7, 8, 9, 6])
            self.assertEqual(delta.tolist(), [0, 0, 0, 0, 0, -2, -2, -3, -6])
            self.assertEqual(edges[4, 9], 6)
            attention = mask[0, 0].tolist()
            self.assertEqual([j for j, ok in enumerate(attention[7]) if ok], [0, 1, 2, 5, 7])
            self.assertEqual([j for j, ok in enumerate(attention[8]) if ok], [0, 1, 8])

    def test_sibling_end_cannot_truncate_selected_path(self):
        edges = {(0, 1): 1, (1, 2): 2, (1, 3): 3, (3, 4): 4}
        self.assertIsNone(cd._verified_leaf(edges, [1, 3, 0, 5, 0], 0, 10))
        self.assertEqual(cd._verified_leaf(edges, [1, 3, 0, 4, 0], 0, 10), [1, 3, 4])
        self.assertEqual(cd._verified_leaf(edges, [1, 3, 0, 5, 0], 0, 3), [1, 3, 5])
        self.assertEqual(cd._verified_leaf(edges, [0, 3, 0, 5, 0], 0, 3), [])

    def test_expansion_cap_and_duplicates(self):
        with mx.stream(mx.cpu):
            self.assertIsNone(cd._pack_tree(2, [1, 2], [(1, 2)], 3))
            extra, *_ = cd._pack_tree(2, [1, 2], [range(3, 500)], 504)
            self.assertEqual(len(extra), 96)

    def test_gather_partial_branch_overwrites_unused_sibling(self):
        with mx.stream(mx.cpu):
            cache = cd.make_cache(2)
            tensor = mx.arange(9).reshape(1, 1, 9, 1)
            for layer in cache:
                layer["self"].update_and_fetch(tensor, tensor + 10)
            cd._keep_path(cache, 2, [1, 4, 6])
            for layer in cache:
                kv = layer["self"]
                self.assertEqual(kv.offset, 5)
                k, v = kv.update_and_fetch(tensor[..., :1, :], tensor[..., :1, :] + 10)
                self.assertEqual(k.flatten().tolist(), [0, 1, 2, 5, 7, 0])
                self.assertEqual(v.flatten().tolist(), [10, 11, 12, 15, 17, 10])

    def test_vocabulary_bias_follows_every_tree_path_exactly(self):
        """Each tree row gets the bonus of its own path, as token-by-token greedy decoding would."""
        import numpy as np
        from nemo_engine import vocabulary

        vocab = 24
        bias = vocabulary.VocabularyBias([(1, 7, 8), (7, 9), (6, 7)], 2.5, 3)
        rng = np.random.default_rng(7)
        draft = [1, 2, 3]
        with mx.stream(mx.cpu):
            extra, edges, _ = cd._pack_tree(2, draft, [[1, 7, 8], [1, 7, 9], [6, 7], [6]], 9)
            rows = len(draft) + 1 + len(extra)
            states = cd._tree_states(bias, edges, rows)
            logits = mx.array(rng.normal(size=(rows, vocab)).astype(np.float32) * 2)
            batched = bias.argmax_rows(logits, states)
            parent = {node: key for key, node in edges.items()}
            for node in range(rows):
                path = []
                at = node
                while at:
                    at, token = parent[at]
                    path.append(token)
                reference = bias.argmax_token(logits[node], bias.state_after(path[::-1]))
                self.assertEqual(states[node], bias.state_after(path[::-1]), node)
                self.assertEqual(batched[node], reference, node)
        # The shared-prefix branch must have reached a vocabulary state, so the test bites.
        self.assertTrue(any(states))
