"""Run the real continuation loop against deterministic target replies on the CPU."""

from contextlib import redirect_stderr
import importlib.util
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nemo_cached_verifier import ContinuationDeclined, MAX_PASSES, MAX_ROWS, WIDTH

EOS = 99
VOCAB = 100


class Worker:
    continuation = True
    pinned_draft = False

    def __init__(self, replies):
        self.closed = False
        self.replies = iter(replies)
        self.admission = self
        self.admissions = []
        self.frames = []
        self.inputs = []

    def admits(self, embeddings, offer):
        self.admissions.append((len(embeddings), offer))
        return True

    def request(self, deadline, rows, heads, prefix, payload, vocabulary):
        import numpy as np

        self.frames.append((prefix, rows, heads))
        if prefix + rows > MAX_ROWS or prefix >= MAX_ROWS:
            raise ContinuationDeclined("context_limit")
        column = np.frombuffer(payload, dtype="<u2").reshape(rows, WIDTH)[:, 0]
        tokens = (column.astype(np.uint32) << 16).view(np.float32).astype(int).tolist()
        self.inputs.append(tokens[-heads:] if prefix else tokens[-(heads - 1):])
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        if len(reply) != heads:
            raise AssertionError(f"fixture needs {heads} predictions, got {reply}")
        return tuple(reply), bytes(rows * WIDTH * 2)

    def close(self):
        self.closed = True


class DraftCache:
    def __init__(self):
        self.offset = 0
        self.state = None

    def trim(self, rows):
        self.offset -= rows


@unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
class ContinuationCommitTests(unittest.TestCase):
    def decode(self, hint, *, worker=None, ordinary=(), proposals=(), rows=128, depth=2, limit=16,
               pending=None, native_hint=()):
        import mlx.core as mx
        import nemo_mtp

        ordinary = iter(ordinary)
        proposals = iter(proposals)
        scored_on_mlx = []
        repaired = []
        stages = nemo_mtp.Stages()

        def target_hidden(backbone, tokens, cache, checkpoint, register_weights=False):
            predictions = next(ordinary)
            scored_on_mlx.append(tokens[0, :, 0].astype(mx.int32).tolist())
            return mx.array([0] * (tokens.shape[1] - len(predictions)) + list(predictions))[None, :, None]

        def embed(ids):
            return mx.broadcast_to(ids[..., None].astype(mx.bfloat16), (*ids.shape, WIDTH))

        def propose(*_):
            return mx.array(next(proposals))

        def repair(cache, keep, rejected):
            repaired.append((keep, rejected))

        def mtp(tokens, hidden, cache):
            cache[0].offset += tokens.shape[1]
            return tokens

        def tail(mtp, tokens, hidden, cache):
            return mtp(tokens, hidden, cache)[:, -1:]

        class Head:
            weight = SimpleNamespace(shape=(VOCAB,))

            def __call__(self, hidden):
                return (hidden == mx.arange(VOCAB)).astype(mx.float32)

        lm = SimpleNamespace(backbone=SimpleNamespace(embeddings=embed),
                             make_cache=lambda: [SimpleNamespace(state=None)],
                             finish_verification=repair, mtp=mtp, lm_head=Head())
        model = SimpleNamespace(llm=lm, config=SimpleNamespace(eos_token_id=[EOS]))
        log = io.StringIO()
        with (mx.stream(mx.cpu), redirect_stderr(log),
              patch.multiple(nemo_mtp, _native_verifier=worker, _prefix_model=None,
                             _continuation_capture_dir=None, _verifier_capture_dir=None,
                             generation_stream=mx.cpu, target_hidden=target_hidden,
                             propose=propose, draft_tail=tail, KVCache=DraftCache)):
            tokens = list(nemo_mtp.verified_tokens(
                model, mx.zeros((rows, WIDTH), mx.bfloat16), None, depth, limit, hint,
                stages=stages, pending=pending, native_hint=native_hint,
            ))
        return tokens, stages.counts, log.getvalue(), scored_on_mlx, repaired

    def test_commits_only_matching_prefix_and_correction_through_multiple_rollbacks(self):
        hint = [10, 40]
        scores = [[10, 20, 21], [30, 31, 72], [51, 99, 71], [70, 99, 71]]
        proposed = [30, 40, 50, 60, 70, 99]
        worker = Worker(scores)
        tokens, counts, _, mlx_batches, _ = self.decode(hint, worker=worker, proposals=proposed)
        ordinary, _, _, _, repairs = self.decode(hint, ordinary=scores, proposals=proposed)
        self.assertEqual(tokens, [10, 20, 30, 31, 51, 70, EOS])
        self.assertEqual(tokens, ordinary)
        self.assertEqual(worker.frames, [(0, 130, 3), (129, 3, 3), (131, 3, 3), (132, 3, 3)])
        self.assertEqual(worker.inputs, [[10, 40], [20, 30, 40], [31, 50, 60], [51, 70, EOS]])
        self.assertEqual(mlx_batches, [])
        self.assertEqual(repairs, [(129, 1), (2, 1), (1, 2)])
        self.assertEqual(counts["rust_target_passes"], 4)

    def test_terminal_mismatch_and_bonus_do_not_need_next_state(self):
        for scores, expected in (([EOS, 20, 21], [EOS]), ([10, 20, EOS], [10, 20, EOS])):
            with self.subTest(scores=scores):
                worker = Worker([scores])
                tokens, counts, _, mlx_batches, _ = self.decode([10, 20], worker=worker)
                self.assertEqual(tokens, expected)
                self.assertEqual(tokens, self.decode([10, 20], ordinary=[scores])[0])
                self.assertEqual(worker.frames, [(0, 130, 3)])
                self.assertEqual(mlx_batches, [])
                self.assertEqual(counts["rust_target_passes"], 1)

    def test_eos_inside_live_draft_excludes_following_proposals_and_ignores_bonus(self):
        # The third speculative token is generated before the verifier sees EOS.
        hint, draft = [10], [30, EOS, 77]
        scores = [[10, 20], [30, EOS, 88]]
        worker = Worker(scores)
        tokens, _, _, _, _ = self.decode(hint, worker=worker, proposals=draft, depth=3)
        self.assertEqual(tokens, [10, 20, 30, EOS])
        self.assertEqual(tokens, self.decode(hint, ordinary=scores, proposals=draft, depth=3)[0])
        self.assertEqual(worker.inputs, [[10], [20, 30, EOS]])
        self.assertEqual(worker.frames, [(0, 129, 2), (129, 3, 3)])

    def test_wrong_eos_draft_is_rolled_back_and_next_request_starts_at_zero(self):
        scores = [[10, 20], [30, 31, 88], [EOS, 88, 88], [10, EOS]]
        worker = Worker(scores)
        tokens, _, _, _, _ = self.decode([10], worker=worker, proposals=[30, EOS, 60, 70])
        repeated, _, _, _, _ = self.decode([10], worker=worker)
        self.assertEqual(tokens, [10, 20, 30, 31, EOS])
        self.assertEqual(repeated, [10, EOS])
        self.assertEqual(worker.frames, [(0, 129, 2), (129, 3, 3), (131, 3, 3), (0, 129, 2)])

    def test_exact_context_boundary_and_overflow_fall_back_without_partial_output(self):
        worker = Worker([[10, EOS], [10, 20], [10, EOS]])
        self.assertEqual(self.decode([10], worker=worker, rows=511)[0], [10, EOS])
        tokens, counts, log, _, _ = self.decode(
            [10], worker=worker, rows=511, ordinary=[[EOS, 31]], proposals=[40, 50],
        )
        self.assertEqual(tokens, [EOS])
        self.assertNotIn("rust_target_passes", counts)
        self.assertIn("continuation fallback reason=context_limit", log)
        self.assertFalse(worker.closed)
        self.assertEqual(self.decode([10], worker=worker, ordinary=[[EOS]], rows=512)[0], [EOS])
        self.assertEqual(self.decode([10], worker=worker, rows=511)[0], [10, EOS])
        self.assertEqual(worker.admissions, [(511, 1), (511, 1), (511, 1)])
        self.assertEqual(worker.frames, [(0, 512, 2), (0, 512, 2), (512, 3, 3), (0, 512, 2)])

    def test_generation_cap_replays_pinned_and_returns_ordinary_truncated_result(self):
        worker = Worker([[10, 20], [30, 31]])
        options = dict(ordinary=[[10, 20], [30, 31]], limit=4)
        pinned, _, _, _, _ = self.decode([10], proposals=[30], **options)
        tokens, counts, log, _, _ = self.decode([10], worker=worker, proposals=[30, 30], **options)
        self.assertEqual(tokens, [10, 20, 30, 31])
        self.assertEqual(tokens, pinned)
        self.assertIn("continuation fallback reason=token_limit", log)
        self.assertNotIn("rust_target_passes", counts)

    def test_pass_limit_declines_before_sending_another_worker_frame(self):
        worker = Worker([[10, 20], *([[51, EOS]] * (MAX_PASSES - 1)), [10, EOS]])
        tokens, counts, log, _, _ = self.decode(
            [10], worker=worker, ordinary=[[EOS, 88]], proposals=[77] * MAX_PASSES, depth=1,
        )
        self.assertEqual(tokens, [EOS])
        self.assertNotIn("rust_target_passes", counts)
        self.assertIn("continuation fallback reason=pass_limit", log)
        self.assertEqual(len(worker.frames), MAX_PASSES)
        self.assertFalse(worker.closed)
        self.assertEqual(self.decode([10], worker=worker)[0], [10, EOS])
        self.assertEqual(worker.frames[-1], (0, 129, 2))

    def test_worker_fault_discards_provisional_tokens_before_ordinary_retry(self):
        worker = Worker([[10, 20], [30, 40, 50], TimeoutError("worker stopped")])
        pending = []
        tokens, counts, log, _, _ = self.decode(
            [10], worker=worker, ordinary=[[EOS, 88]], proposals=[30, 40, 60, 70], pending=pending,
        )
        self.assertEqual(tokens, [EOS])
        self.assertEqual(pending, [])
        self.assertEqual(counts["hint_accepted"], 0)
        self.assertNotIn("rust_target_passes", counts)
        self.assertIn("continuation fallback reason=timeout", log)
        self.assertTrue(worker.closed)

    def test_worker_fault_retries_the_published_hint_after_a_scheduled_partial_offer(self):
        hint = list(range(10, 22))
        extended = [*hint, 23]
        worker = Worker([[*extended, 24], [30, 40, 50], TimeoutError("second repair stopped")])
        worker.rows = {153, 154}
        with patch.dict("os.environ", NEMO_RUST_SCHEDULED_PARTIAL="1"):
            tokens, counts, log, mlx_batches, _ = self.decode(
                hint, worker=worker, ordinary=[[EOS, *([88] * len(hint))]],
                proposals=[30, 40, 60, 70], rows=141, limit=32, native_hint=extended,
            )
        self.assertEqual(worker.frames[0], (0, 154, 14))
        self.assertEqual(len(worker.frames), 3)
        self.assertEqual(worker.inputs[0], extended)
        self.assertEqual(mlx_batches[0][-len(hint):], hint)
        self.assertEqual(tokens, [EOS])
        self.assertEqual(counts["hint_offered"], len(hint))
        self.assertNotIn("rust_target_passes", counts)
        self.assertIn("continuation fallback reason=timeout", log)
        self.assertTrue(worker.closed)


if __name__ == "__main__":
    unittest.main()
