import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
class DraftTests(unittest.TestCase):
    def test_failed_native_continuation_discards_partial_tokens_and_counters(self):
        import nemo_mtp
        from nemo_cached_verifier import ContinuationDeclined

        model = SimpleNamespace(llm=SimpleNamespace(lm_head=SimpleNamespace(weight=SimpleNamespace(shape=(100,)))),
                                config=SimpleNamespace(eos_token_id=[99]))
        guard = MagicMock()
        guard.admits.return_value = True
        worker = SimpleNamespace(continuation=True, closed=False, admission=guard, pinned_draft=True)
        stages = nemo_mtp.Stages()

        def decode(*args, native=None):
            if native is not None:
                stages.count(proposed=4)
                yield 7
                raise ContinuationDeclined("pass_limit")
            stages.count(proposed=1)
            yield from (8, 99)

        with (patch.object(nemo_mtp, "_native_verifier", worker),
              patch.object(nemo_mtp, "_verified_tokens", side_effect=decode) as verify):
            result = list(nemo_mtp.verified_tokens(model, range(130), None, 8, 5, [4], stages=stages))
        self.assertEqual(result, [8, 99])
        self.assertEqual(stages.counts, {"proposed": 1})
        self.assertEqual(verify.call_count, 2)
        guard.admits.assert_called_once_with(range(130), 1)

    def test_native_continuation_bypasses_initial_shape_and_stays_out_of_previews(self):
        import nemo_mtp

        guard = MagicMock()
        guard.admits.return_value = False
        worker = SimpleNamespace(continuation=True, closed=False, admission=guard, pinned_draft=True)
        with (patch.object(nemo_mtp, "_native_verifier", worker),
              patch.object(nemo_mtp, "_verified_tokens", return_value=iter(())) as verify):
            list(nemo_mtp.verified_tokens(None, range(130), None, 8, 5, [4], checkpoint=lambda: None))
            list(nemo_mtp.verified_tokens(None, range(130), None, 8, 5, []))
            list(nemo_mtp.verified_tokens(None, range(130), None, 8, 5, [4]))
        self.assertEqual(verify.call_count, 3)
        guard.admits.assert_called_once_with(range(130), 1)

    def test_pinned_draft_builds_mlx_state_only_for_a_nonterminal_rust_decision(self):
        import mlx.core as mx
        import nemo_mtp

        with mx.stream(mx.cpu):
            audio = mx.ones((3, 4), mx.bfloat16)
            hidden = mx.ones((1, 4, 4), mx.bfloat16)
            lm = SimpleNamespace(
                make_cache=MagicMock(return_value=[]),
                backbone=SimpleNamespace(embeddings=lambda ids: mx.ones((1, ids.size, 4), mx.bfloat16)),
                finish_verification=MagicMock(),
                mtp=object(),
            )
            native = SimpleNamespace(pinned_draft=True, score_hidden=MagicMock(),
                                     record_round=MagicMock(), record_pinned=MagicMock())
            with (patch.object(nemo_mtp, "target_hidden", return_value=hidden) as shadow,
                  patch.object(nemo_mtp, "KVCache", return_value=SimpleNamespace(state=())),
                  patch.object(nemo_mtp, "draft_tail", return_value=hidden) as draft):
                native.score_hidden.return_value = ((7, 99), None)
                terminal, accepted = nemo_mtp._verify(lm, audio, [7], None, [99], None, 17, native=native)
                self.assertEqual((terminal[-1], accepted), (99, [7]))
                shadow.assert_not_called()
                draft.assert_not_called()

                native.score_hidden.return_value = ((8, 99), None)
                partial, accepted = nemo_mtp._verify(lm, audio, [7], None, [99], None, 17, native=native)
                self.assertEqual((partial[-1], accepted), (8, []))
                shadow.assert_called_once()
                lm.finish_verification.assert_called_once_with([], 3, 1)
                draft.assert_called_once()
                self.assertEqual(native.record_pinned.call_args.args[1], 4)

    def test_missing_prefix_module_releases_lease_and_uses_stock(self):
        from contextlib import contextmanager
        import nemo_mtp

        events = []

        @contextmanager
        def acquire(total):
            events.append(("acquire", total))
            try:
                yield ("borrowed tensors",), False
            finally:
                events.append(("release", total))

        scores = [91]
        with patch.dict(sys.modules, {"nemo_prefix": None}), \
             patch.object(nemo_mtp, "_prefix_provider", SimpleNamespace(acquire=acquire)), \
             patch.object(nemo_mtp, "verified_preview", return_value="ordinary") as ordinary:
            self.assertEqual(nemo_mtp._verified_final_with_prefix(object(), [2], [5], first_pass=scores),
                             "ordinary")
        self.assertEqual(events, [("acquire", 2), ("release", 2)])
        self.assertEqual(scores, [91])
        self.assertIs(ordinary.call_args.kwargs["first_pass"], scores)

    def test_prefix_allocation_or_type_failure_uses_fresh_stock_caches(self):
        from contextlib import nullcontext
        import nemo_mtp
        import nemo_prefix

        provider = SimpleNamespace(acquire=lambda _: nullcontext(((), False)))
        for failure in (MemoryError, TypeError):
            with self.subTest(failure=failure):
                failed_cache, fresh_cache = [], []
                lm, embedding = MagicMock(), MagicMock()
                lm.make_cache.side_effect = (failed_cache, fresh_cache)
                scores = [91]
                with patch.object(nemo_mtp, "_prefix_provider", provider), \
                     patch.object(nemo_prefix, "matches", return_value=True), \
                     patch.object(nemo_prefix, "run_target", side_effect=failure) as shortened, \
                     patch.object(nemo_mtp, "mx") as mx, \
                     patch.object(nemo_mtp, "KVCache") as drafts, patch.object(nemo_mtp, "target_hidden") as stock:
                    mx.argmax.return_value.tolist.return_value = [11, 12]
                    state, accepted = nemo_mtp._verified_final_with_prefix(lm, embedding, [5], eos=(11,),
                                                                          first_pass=scores)
                self.assertEqual((state, accepted), ((None, None, None, 11), []))
                self.assertIs(shortened.call_args.args[2], failed_cache)
                self.assertIs(stock.call_args.args[2], fresh_cache)
                self.assertEqual(drafts.call_count, 2)
                self.assertEqual(scores, [91])

    def test_failed_prefix_repair_discards_its_scores_before_ordinary_retry(self):
        from contextlib import nullcontext
        import nemo_mtp
        import nemo_prefix

        scores = [91]
        provider = SimpleNamespace(acquire=lambda _: nullcontext((("borrowed tensors",), False)))
        result = object()

        def broken(lm, embeddings, hint, checkpoint, eos, first_pass, min_rejected, prefix):
            first_pass.append(17)
            raise RuntimeError("incomplete rollback")

        def stock(*args, first_pass, **kwargs):
            self.assertEqual(first_pass, [91])
            first_pass.append(23)
            return result

        with patch.object(nemo_mtp, "_prefix_provider", provider), \
             patch.object(nemo_prefix, "matches", return_value=True), \
             patch.object(nemo_mtp, "_verify", side_effect=broken) as shortened, \
             patch.object(nemo_mtp, "verified_preview", side_effect=stock) as ordinary:
            self.assertIs(nemo_mtp._verified_final_with_prefix(object(), [2], [5], first_pass=scores), result)
        shortened.assert_called_once()
        ordinary.assert_called_once()
        self.assertEqual(scores, [91, 23])

    def test_completed_prefix_lease_publishes_scores_and_one_use(self):
        from contextlib import contextmanager
        import nemo_mtp
        import nemo_prefix

        events = []
        scores = []

        @contextmanager
        def acquire(total):
            events.append(("acquire", total))
            yield ("borrowed tensors",), True
            events.append(("release", total))

        provider = SimpleNamespace(acquire=acquire, applied=lambda n: events.append(("applied", n)))
        result = object()

        def verified(lm, embeddings, hint, checkpoint, eos, first_pass, min_rejected, prefix):
            first_pass.append(13)
            return result

        with patch.object(nemo_mtp, "_prefix_provider", provider), \
             patch.object(nemo_prefix, "matches", return_value=True), \
             patch.object(nemo_mtp, "_verify", side_effect=verified), \
             patch.object(nemo_mtp, "verified_preview", side_effect=AssertionError("unexpected fallback")):
            self.assertIs(nemo_mtp._verified_final_with_prefix(object(), [2], [5], first_pass=scores), result)
        self.assertEqual(scores, [13])
        self.assertEqual(events, [("acquire", 2), ("release", 2), ("applied", 2)])

    def test_changed_prompt_witness_uses_ordinary_verifier_before_seeding(self):
        from contextlib import nullcontext
        import nemo_mtp
        import nemo_prefix

        provider = SimpleNamespace(acquire=lambda _: nullcontext((("another prompt",), True)))
        with patch.object(nemo_mtp, "_prefix_provider", provider), \
             patch.object(nemo_prefix, "matches", return_value=False), \
             patch.object(nemo_mtp, "_verify", side_effect=AssertionError("borrowed an incompatible state")), \
             patch.object(nemo_mtp, "verified_preview", return_value="ordinary") as ordinary:
            self.assertEqual(nemo_mtp._verified_final_with_prefix(object(), [2], [5]), "ordinary")
        ordinary.assert_called_once()

    def test_recording_prepares_registers_once_and_keeps_stock_on_failure(self):
        import nemo_mtp

        nemo_mtp.start_register_preparation.cache_clear()
        self.addCleanup(nemo_mtp.start_register_preparation.cache_clear)
        with patch.object(nemo_mtp.mx, "device_info", return_value={"device_name": "Apple M5 Max"}), \
             patch.object(nemo_mtp.platform, "mac_ver", return_value=("26.2", (), "")), \
             patch.object(nemo_mtp, "Thread") as thread:
            nemo_mtp.start_register_preparation()
            nemo_mtp.start_register_preparation()
            thread.assert_called_once_with(target=nemo_mtp._prepare_registers, daemon=True)
            thread.return_value.start.assert_called_once_with()

        with patch.object(nemo_mtp, "_registers_ready", False), \
             patch.object(nemo_mtp.nemo_registers, "prepare", side_effect=RuntimeError("headers differ")), \
             patch("builtins.print") as log:
            nemo_mtp._prepare_registers()
            self.assertFalse(nemo_mtp._registers_ready)
            log.assert_called_once()

    def test_register_layout_requires_the_scaled_nvfp4_weight_format(self):
        import mlx.core as mx
        from mlx import nn
        from mlx_audio.quantization.nvfp4 import ScaledQuantizedSwitchLinear
        from nemo_mtp import register_layout

        linear = nn.Module()
        linear.weight = mx.zeros((128, 64, 8), dtype=mx.uint32)
        linear.scales = mx.zeros((128, 64, 4), dtype=mx.uint8)
        linear.group_size, linear.bits, linear.mode = 16, 4, "nvfp4"
        self.assertFalse(register_layout(linear, 64, 64))
        scaled = ScaledQuantizedSwitchLinear(linear, mx.ones((128,)), "weight_scale_2")
        self.assertTrue(register_layout(scaled, 64, 64))
        self.assertFalse(register_layout(scaled, 128, 64))
        scaled.pre_quant_scale = mx.ones((64,))
        self.assertFalse(register_layout(scaled, 64, 64))

    def test_register_projections_match_sorted_nvfp4_for_sparse_and_full_tiles(self):
        import platform
        import mlx.core as mx
        import numpy as np
        import nemo_registers

        if (mx.device_info().get("device_name") != "Apple M5 Max"
                or tuple(map(int, platform.mac_ver()[0].split(".")[:2])) < (26, 2)):
            self.skipTest("requires the M5 Max grouped NAX kernel")
        nemo_registers.prepare()
        counts = np.zeros(128, dtype=int)
        counts[1:31:2] = [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 70, 80]
        ids = mx.array(np.repeat(np.arange(128, dtype=np.uint32), counts))
        starts = nemo_registers.offsets(ids, 128)
        self.assertEqual(starts.tolist(), np.r_[0, np.cumsum(counts)[:-1]].tolist())
        rng = np.random.default_rng(37)
        for k, n, name in ((128, 64, "weight_global_scale"), (64, 128, "weight_scale_2")):
            with self.subTest(scale=name):
                weight = mx.array(rng.integers(0, 2**32, (128, n, k // 8), dtype=np.uint32))
                scales = mx.array(rng.integers(20, 96, (128, n, k // 16), dtype=np.uint8))
                input_rows = mx.array(rng.normal(size=(ids.size, 1, k))).astype(mx.bfloat16)
                scale = mx.arange(1, 129, dtype=mx.float32) / 19
                layer = SimpleNamespace(weight=weight, scales=scales, num_experts=128,
                                        global_scale=scale, _scale_name=name)
                factor = 2688 / scale if name == "weight_global_scale" else 2688 * scale
                expected = mx.gather_qmm(input_rows, weight, scales, rhs_indices=ids, transpose=True,
                                         group_size=16, bits=4, mode="nvfp4", global_scale=factor,
                                         sorted_indices=True)
                actual = nemo_registers.project(layer, input_rows, starts)
                self.assertTrue(mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item())

    def test_expert_routes_restore_stock_order_and_bfloat16_sum(self):
        import mlx.core as mx
        from nemo_mtp import pack_routes, routed_sum

        tokens, width = 17, 128
        mx.random.seed(37)
        hidden = mx.random.normal((1, tokens, width)).astype(mx.bfloat16)
        indices = mx.random.randint(0, 12, shape=(1, tokens, 6)).astype(mx.uint32)
        order = mx.argsort(indices.flatten())
        grouped, ids, inverse = pack_routes(hidden, indices)
        self.assertTrue(mx.array_equal(grouped[:, 0], hidden[0, order // 6]).item())
        self.assertTrue(mx.array_equal(ids, indices.flatten()[order]).item())
        self.assertTrue(mx.array_equal(order[inverse], mx.arange(tokens * 6)).item())

        scores = mx.random.uniform(-1, 1, (1, tokens, 6))
        rows = mx.random.normal((tokens * 6, 1, width)).astype(mx.bfloat16)
        expected = (rows[inverse].reshape(1, tokens, 6, width) * scores[..., None]).sum(-2)
        actual = routed_sum(rows, inverse, scores)
        self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.astype(mx.bfloat16).view(mx.uint16)).item())

    def test_partial_final_speaker_window_includes_padding(self):
        import mlx.core as mx
        from nemo_mtp import SingleWindowEncoder

        class ASR:
            def pre_encode(self, features, lengths):
                return mx.zeros((1, 2, 4)), lengths

            def __call__(self, features, lengths):
                return features

        def speaker(features, lengths):
            self.assertEqual(lengths.item(), 16)
            return mx.arange(16).reshape(1, 16, 1)

        encoder = SimpleNamespace(_factor=8, _config={}, asr_encoder=ASR(),
                                  asr_norm=SimpleNamespace(weight=mx.ones((1,))),
                                  diarization_model=speaker, fuse=lambda encoded, probs: probs)
        result = SingleWindowEncoder(encoder)(mx.arange(18).reshape(1, 2, 9).astype(mx.float32))
        self.assertEqual(result.flatten().tolist(), [3.5, 11.5])

    def test_proposals_rescore_original_weights_and_break_ties_by_token_id(self):
        import mlx.core as mx
        from nemo_mtp import propose

        scores = mx.arange(32, dtype=mx.float32)[None]
        # The shortlist ranks 31 first. Original weights tie 20 and 21 in first place.
        weight = mx.array([int(i in (20, 21)) for i in range(32)])[:, None]
        proposal = propose(mx.ones((1, 1)), lambda _: scores, SimpleNamespace(weight=weight))
        self.assertEqual(proposal.item(), 20)

    def test_draft_tail_preserves_attention_history_and_the_last_output(self):
        import mlx.core as mx
        from mlx_audio.lm.models.cache import KVCache
        from mlx_audio.stt.models.nemotron_transcribe.language_model import MultiTokenPrediction
        from nemo_mtp import draft_tail

        width = 32
        args = SimpleNamespace(hidden_size=width, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=16, attention_bias=False, layer_norm_epsilon=1e-5,
                               num_experts_per_tok=1, n_routed_experts=2, n_shared_experts=None,
                               moe_intermediate_size=32, moe_latent_size=None, n_group=1,
                               topk_group=1, norm_topk_prob=False, routed_scaling_factor=1.0)
        mtp = MultiTokenPrediction(args)
        full_cache, tail_cache = [KVCache()], [KVCache()]
        for length in (7, 3, 1):
            inputs = mx.arange(length * width, dtype=mx.float32).reshape(1, length, width)
            hidden = mx.sin(inputs)
            full = mtp(inputs, hidden, full_cache)
            tail = draft_tail(mtp, inputs, hidden, tail_cache)
            self.assertEqual(tail.shape, (1, 1, width))
            self.assertTrue(mx.allclose(tail, full[:, -1:], atol=1e-5).item())
            self.assertEqual(tail_cache[0].offset, full_cache[0].offset)
            for actual, expected in zip(tail_cache[0].state, full_cache[0].state):
                self.assertTrue(mx.array_equal(actual, expected).item())

    def test_verifier_alone_emits_tokens_after_wrong_drafts_and_at_limit(self):
        import mlx.core as mx
        import nemo_mtp
        from nemo_mtp import Stages, verified_tokens

        class Backbone:
            layers = ()
            fa_idx = ssm_idx = 0

            def __init__(self):
                self.verification_batches = []

            def embeddings(self, ids):
                return ids[..., None]

            def __call__(self, *, input_embeddings, cache):
                return input_embeddings

            def norm_f(self, hidden):
                self.verification_batches.append(hidden.flatten().tolist())
                return hidden

        class LM:
            backbone = Backbone()

            def make_cache(self):
                return [SimpleNamespace(state=mx.array([0]))]

            def mtp(self, inputs, hidden, cache):
                cache[0].update_and_fetch(inputs[:, None], inputs[:, None])
                return inputs

            def lm_head(self, hidden):
                return ((hidden + 1) == mx.arange(8)).astype(mx.float32)

            def finish_verification(self, cache, keep, rejected):
                pass

        model = SimpleNamespace(llm=LM(), config=SimpleNamespace(eos_token_id=[4]))
        self.enterContext(patch("nemo_mtp.draft_tail", lambda draft, x, h, cache: draft(x, h, cache)[:, -1:]))
        with patch("nemo_mtp.propose", return_value=mx.array(7)):
            for limit, expected in [(0, []), (1, [1]), (3, [1, 2, 3]), (12, [1, 2, 3, 4])]:
                with self.subTest(limit=limit):
                    self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, limit)),
                                     expected)

        with patch("nemo_mtp.propose", return_value=mx.array(7)):
            for hint in ([1, 2, 3], [1, 6, 3], [7]):
                with self.subTest(hint=hint):
                    tokens = verified_tokens(model, mx.zeros((2, 1)), None, 8, 12, hint)
                    self.assertEqual(list(tokens), [1, 2, 3, 4])

        # The target can emit EOS after a complete hint or instead of a wrong suffix.
        for hint in ([1, 2, 3], [1, 2, 3, 6]):
            with self.subTest(hint=hint), patch.object(model.llm, "finish_verification") as repair:
                self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 12, hint)),
                                 [1, 2, 3, 4])
                repair.assert_not_called()

        # Two prompt positions and the first matching token survive. The remaining
        # two hint tokens must be removed from the recurrent and attention caches.
        with patch.object(model.llm, "finish_verification", wraps=model.llm.finish_verification) as repair, \
             patch("nemo_mtp.propose", return_value=mx.array(7)):
            tokens = verified_tokens(model, mx.zeros((2, 1)), None, 8, 12, [1, 6, 3])
            self.assertEqual(list(tokens), [1, 2, 3, 4])
            self.assertEqual(repair.call_args_list[0].args[1:], (3, 2))

        with patch("nemo_mtp.verified_preview", side_effect=AssertionError("preview exceeds one chunk")), \
             patch("nemo_mtp.propose", return_value=mx.array(7)):
            tokens = verified_tokens(model, mx.zeros((511, 1)), None, 8, 12, [1, 2])
            self.assertEqual(list(tokens), [1, 2, 3, 4])

        # The round that ends the transcript skips the cache repair for a next round,
        # whether it ends at end-of-text or at the token limit.
        for limit, expected, repairs in ((12, [1, 2, 3, 4], 2), (3, [1, 2, 3], 1)):
            with self.subTest(limit=limit), \
                 patch.object(model.llm, "finish_verification", wraps=model.llm.finish_verification) as repair, \
                 patch("nemo_mtp.propose", return_value=mx.array(7)):
                self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, limit)), expected)
                self.assertEqual(repair.call_count, repairs)

        # A short prompt without a hint is verified with filler up to the batched MoE
        # kernel's size; the filler is rejected and decoding continues unchanged.
        model.llm.args = SimpleNamespace(num_experts_per_tok=6)
        model.config.pad_token_id = 0
        with patch("nemo_mtp.verified_preview", wraps=nemo_mtp.verified_preview) as verify, \
             patch("nemo_mtp.propose", return_value=mx.array(7)):
            self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 100)), [1, 2, 3, 4])
            self.assertEqual(verify.call_args.args[2], [0] * 84)
            # A token limit at or below the filler length decodes without filler.
            verify.reset_mock()
            self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 3)), [1, 2, 3])
            verify.assert_not_called()
        # Previews keep their interruptible prefill, and a real hint that fits wins over filler.
        with patch("nemo_mtp.verified_preview", wraps=nemo_mtp.verified_preview) as verify, \
             patch("nemo_mtp.prefill", wraps=nemo_mtp.prefill) as prefill, \
             patch("nemo_mtp.propose", return_value=mx.array(7)):
            tokens = verified_tokens(model, mx.zeros((2, 1)), None, 8, 100, checkpoint=lambda: None)
            self.assertEqual(list(tokens), [1, 2, 3, 4])
            verify.assert_not_called()
            prefill.assert_called_once()
            self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 100, [1, 2])), [1, 2, 3, 4])
            self.assertEqual(verify.call_args.args[2], [1, 2])
        # A filler token that greedy decoding emits is kept: it is output, and only the
        # rest of the filler is rolled back.
        model.config.pad_token_id = 1
        with patch("nemo_mtp.verified_preview", wraps=nemo_mtp.verified_preview) as verify, \
             patch.object(model.llm, "finish_verification", wraps=model.llm.finish_verification) as repair, \
             patch("nemo_mtp.propose", return_value=mx.array(7)):
            self.assertEqual(list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 100)), [1, 2, 3, 4])
            self.assertEqual(verify.call_args.args[2], [1] * 84)
            self.assertEqual(repair.call_args_list[0].args[1:], (3, 83))
        model.config.pad_token_id = 0
        del model.llm.args

        # An early draft EOS can be rejected. Later speculative positions must
        # stay out of the target batch even though the GPU computed them.
        model.llm.backbone.verification_batches.clear()
        with patch("nemo_mtp.propose", return_value=mx.array(4)):
            tokens = list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 12))
        self.assertEqual(tokens, [1, 2, 3, 4])
        # The prompt pass, then one target batch per round.
        self.assertEqual(model.llm.backbone.verification_batches, [[0.0, 0.0], [1, 4], [2, 4], [3, 4]])

        # A stage clock observes the same decode and leaves its tokens alone.
        stages = Stages()
        with patch("nemo_mtp.propose", return_value=mx.array(7)):
            tokens = list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 12, [1, 6, 3], stages=stages))
        self.assertEqual(tokens, [1, 2, 3, 4])
        self.assertEqual(stages.counts, {"hint_offered": 3, "hint_accepted": 1, "passes": 2,
                                         "proposed": 16, "accepted": 0})
        self.assertEqual(set(stages.ms), {"verify_hint", "emit", "draft", "verify", "repair"})
        self.assertTrue(all(elapsed >= 0 for elapsed in stages.ms.values()))
        stages = Stages()
        with patch("nemo_mtp.propose", return_value=mx.array(7)):
            list(verified_tokens(model, mx.zeros((2, 1)), None, 8, 12, stages=stages))
        self.assertIn("prefill", stages.ms)
        self.assertEqual((stages.counts["hint_offered"], stages.counts["passes"]), (0, 3))

        # The first draft word is wrong. One ordinary target round establishes
        # a unique match, after which a long recording can reuse the rest.
        model.config.eos_token_id = [17]
        offered = [29, *range(2, 17)]

        def next_token(hidden, _draft, _head):
            return (hidden[0, 0] + 1).astype(mx.int32)

        def scores(hidden):
            return ((hidden + 1) == mx.arange(32)).astype(mx.float32)

        with patch.object(model.llm, "lm_head", side_effect=scores), patch("nemo_mtp.propose", next_token):
            for seconds, reuses in ((15, False), (15.1, True), (30, True), (30.1, False)):
                with self.subTest(recovery_seconds=seconds):
                    model.llm.backbone.verification_batches.clear()
                    tokens = verified_tokens(model, mx.zeros((2, 1)), None, 3, 24, offered, audio_seconds=seconds)
                    self.assertEqual(list(tokens), list(range(1, 18)))
                    self.assertEqual(list(range(5, 17)) in model.llm.backbone.verification_batches, reuses)

            # The offer could not fit in the prefill and the target never scored it.
            with patch("nemo_mtp.reanchor_hint", wraps=nemo_mtp.reanchor_hint) as reanchor:
                tokens = verified_tokens(model, mx.zeros((511, 1)), None, 3, 24, offered, audio_seconds=20)
                self.assertEqual(list(tokens), list(range(1, 18)))
                reanchor.assert_not_called()

            # An older preview contains the correction. Its splice still proposes a
            # wrong token later in the primary suffix; the ordinary target repairs it.
            offered = [1, 29, *range(3, 8), 22, *range(9, 17)]
            older = list(range(1, 8))
            for seconds, checkpoint, uses_older in ((15, None, False), (15.1, None, True),
                                                    (30, None, True), (30.1, None, False),
                                                    (21, lambda: None, False)):
                with self.subTest(alternate_seconds=seconds, preview=checkpoint is not None):
                    stages = Stages()
                    model.llm.backbone.verification_batches.clear()
                    tokens = verified_tokens(model, mx.zeros((2, 1)), None, 3, 24, offered,
                                             checkpoint=checkpoint, stages=stages, audio_seconds=seconds,
                                             alternates=[older])
                    self.assertEqual(list(tokens), list(range(1, 18)))
                    self.assertEqual("alternate_proposals" in stages.counts, uses_older)
                    self.assertEqual([2, *offered[2:]] in model.llm.backbone.verification_batches, uses_older)

            with patch("nemo_mtp.alternate_draft", side_effect=AssertionError("no verified long rejection")):
                for prompt, primary in ((511, offered), (2, [*range(1, 10), 29, *range(11, 17)])):
                    tokens = verified_tokens(model, mx.zeros((prompt, 1)), None, 3, 24, primary,
                                             audio_seconds=21, alternates=[older])
                    self.assertEqual(list(tokens), list(range(1, 18)))

        # The target resolves the earlier correction. The old-conditioned argmax can
        # still support a wrong later token; all 12 proposals require ordinary verification.
        real_first = nemo_mtp.verified_preview
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: [30, 31])
        for wrong, stale_scores, depth, has_scheduled, skips_first_rollout in (
            (False, False, 8, True, True), (True, False, 8, True, False),
            (True, True, 8, True, True), (False, False, 8, False, False),
            (False, False, 3, True, False),
        ):
            selected = [1, 2, 3, 29, *range(5, 17)]
            scheduled = [*range(1, 15), 16] if has_scheduled else []
            old_scores = list(range(1, 18))
            if wrong:
                selected[14] = 27
            if stale_scores:
                old_scores[14] = 27

            def initial(*args, first_pass, **kwargs):
                state = real_first(*args, first_pass=first_pass, **kwargs)
                if first_pass:
                    first_pass[:] = old_scores
                return state

            model.llm.backbone.verification_batches.clear()
            with self.subTest(wrong=wrong, stale_scores=stale_scores, depth=depth, scheduled=has_scheduled), \
                 patch.object(model, "_tokenizer", tokenizer, create=True), \
                 patch.object(model.llm, "lm_head", side_effect=scores), \
                 patch.object(model.llm, "finish_verification", wraps=model.llm.finish_verification) as repair, \
                 patch("nemo_mtp.verified_preview", side_effect=initial), \
                 patch("nemo_mtp.propose", wraps=next_token) as head:
                result = verified_tokens(model, mx.zeros((2, 1)), None, depth, 32, selected,
                                         audio_seconds=6, scheduled=scheduled)
                self.assertEqual([next(result) for _ in range(5)], list(range(1, 6)))
                self.assertEqual(head.call_count == 0, skips_first_rollout)
                self.assertEqual(list(result), list(range(6, 18)))
                if wrong and stale_scores:
                    self.assertEqual(repair.call_args_list[1].args[1:], (11, 2))
                    self.assertIn([4, *selected[4:]], model.llm.backbone.verification_batches)

        # An inserted old token puts the verified 48-token splice's bonus at old
        # position 56. The next normal draft must rejoin at 57 and keep all eight IDs.
        older = list(range(1, 16))
        with patch.object(model.llm, "lm_head", side_effect=lambda h: ((h + 1) == mx.arange(128)).astype(mx.float32)), \
             patch("nemo_mtp.propose", next_token):
            cases = ((None, 8, 17, 87), (None, 8, 17, 96), (57, 8, 8, 87),
                     (65, 8, 8, 87), (35, 8, None, 87), (None, 3, None, 87))
            for wrong_at, depth, width, terminal in cases:
                with self.subTest(splice_error=wrong_at, draft_depth=depth, terminal=terminal):
                    model.config.eos_token_id = [terminal]
                    offered = [*range(1, 7), 111, *range(7, 74)]
                    if wrong_at is not None:
                        offered[wrong_at] = 111
                    stages = Stages()
                    model.llm.backbone.verification_batches.clear()
                    with patch("nemo_mtp.extend_verified_splice", wraps=nemo_mtp.extend_verified_splice) as resume:
                        result = verified_tokens(model, mx.zeros((2, 1)), None, depth, 100,
                                                 offered, stages=stages, audio_seconds=28.1, alternates=[older])
                        self.assertEqual(list(result), list(range(1, terminal + 1)))
                    batches = model.llm.backbone.verification_batches
                    self.assertEqual(stages.counts.get("widened_after_splice", 0), int(width == 17))
                    if width is None:
                        resume.assert_not_called()
                    else:
                        resume.assert_called_once()
                        self.assertEqual(resume.call_args.args[:3], (list(range(57, 65)), offered, 57))
                        self.assertIn(list(range(56, 57 + width)), batches)
                    if width == 17:
                        self.assertIn(list(range(74, 87)), batches)
                        if terminal == 96:
                            self.assertIn(list(range(87, 96)), batches)


    def test_stage_clock_charges_each_interval_to_the_stage_that_ends_it(self):
        import nemo_mtp

        ticks = iter([10.0, 10.25, 10.75, 11.0, 11.5])
        with patch.object(nemo_mtp, "time", SimpleNamespace(perf_counter=lambda: next(ticks))):
            stages = nemo_mtp.Stages()
            for stage in ("draft", "verify", "draft", "verify"):
                stages.mark(stage)
        self.assertEqual(stages.ms, {"draft": 500.0, "verify": 1000.0})

    def test_filler_reaches_the_batched_moe_kernel_only_when_a_pass_is_short(self):
        from nemo_mtp import sorted_padding

        lm = SimpleNamespace(args=SimpleNamespace(num_experts_per_tok=6))
        self.assertEqual([sorted_padding(lm, n) for n in (77, 85, 86, 439)], [9, 1, 0, 0])
        self.assertEqual(sorted_padding(SimpleNamespace(), 77), 0)

    def test_decoding_receives_embeddings_already_evaluated_on_the_encoder_stream(self):
        import mlx.core as mx
        import nemo_mtp

        # Like mlx-audio's _prepare_inputs: a lazy slice of an evaluated array.
        embeddings = mx.ones((1, 4, 2))
        mx.eval(embeddings)
        embeddings = embeddings[0]
        model = SimpleNamespace(config=SimpleNamespace(audio_locator_tag="<audio>"),
                                _prepare_inputs=lambda *args: (None, embeddings))
        events = []
        real_eval = mx.eval

        def observed_eval(*arrays):
            events.append(("eval", any(array is embeddings for array in arrays)))
            return real_eval(*arrays)

        def decode(model, received, *args):
            events.append(("decode", received is embeddings))
            yield 1

        with patch("nemo_mtp.mx.eval", observed_eval), patch("nemo_mtp.verified_tokens", decode), \
             patch("nemo_mtp.resolve_prompt", return_value="prompt"):
            self.assertEqual(list(nemo_mtp.audio_tokens(model, None, None, 8, 4)), [1])
        self.assertEqual(events, [("eval", True), ("decode", True)])

    def test_extended_preview_uses_only_space_in_the_existing_prefill_window(self):
        import mlx.core as mx
        from nemo_mtp import verified_tokens

        model = SimpleNamespace(llm=object(), config=SimpleNamespace(eos_token_id=[]))
        offered = list(range(80))

        class ObservedDispatch(Exception):
            pass

        with patch("nemo_mtp.verified_preview", side_effect=ObservedDispatch) as verify, \
             patch("nemo_mtp.prefill", side_effect=ObservedDispatch) as prefill:
            for prompt, expected in ((432, 80), (439, 73), (448, 64), (449, None)):
                with self.subTest(prompt=prompt):
                    verify.reset_mock()
                    prefill.reset_mock()
                    tokens = verified_tokens(model, mx.zeros((prompt, 1)), None, 8, 128, offered)
                    with self.assertRaises(ObservedDispatch):
                        next(tokens)
                    if expected is None:
                        verify.assert_not_called()
                        prefill.assert_called_once()
                    else:
                        prefill.assert_not_called()
                        verify.assert_called_once()
                        self.assertEqual(verify.call_args.args[2], offered[:expected])

    def test_agreed_mtp_suffix_preserves_the_original_draft_and_respects_both_limits(self):
        from nemo_mtp import extend_recovery_draft

        natural = list(range(10, 18))
        offered = [2, 99, *range(10, 70)]
        for limit, remaining, width in ((24, 100, 24), (48, 100, 48), (48, 18, 17)):
            with self.subTest(limit=limit, remaining=remaining):
                result = extend_recovery_draft(natural, offered, 1, 8, remaining, limit, {1})
                self.assertEqual(result, offered[2:2 + width])
                self.assertEqual(result[:8], natural)

    def test_an_eos_shifted_suffix_or_insufficient_extra_depth_keeps_the_ordinary_proposal(self):
        from nemo_mtp import extend_recovery_draft

        natural = list(range(10, 18))
        offered = [2, 99, *range(10, 70)]
        shifted = offered.copy()
        shifted[7] = 200
        for draft, old, remaining in ((natural, shifted, 100), ([*natural[:-1], 1], offered, 100),
                                      (natural, offered[:17], 100), (natural, offered, 16), ([], offered, 100)):
            with self.subTest(draft=draft, remaining=remaining):
                self.assertIs(extend_recovery_draft(draft, old, 1, 8, remaining, 24, {1}), draft)
        widened = offered[2:14]
        self.assertIs(extend_recovery_draft(widened, offered[:24], 1, 12, 100, 24, {1}), widened)
        self.assertEqual(extend_recovery_draft(widened, offered[:26], 1, 12, 100, 24, {1}), offered[2:26])

    def test_old_target_ids_only_gate_additional_mtp_positions(self):
        from nemo_mtp import supported_recovery_draft

        natural = list(range(10, 18))
        offered = [4, 99, *range(10, 70)]
        old_target = offered.copy()
        old_target[1:10] = [200] * 9
        self.assertEqual(supported_recovery_draft(natural, offered, 1, 8, 100, 24, {1}, old_target), offered[2:26])
        for predictions in (None, old_target[:6]):
            self.assertIs(supported_recovery_draft(natural, offered, 1, 8, 100, 24, {1}, predictions), natural)

    def test_shifted_six_uses_original_source_positions_for_each_supported_extra_id(self):
        from nemo_mtp import supported_recovery_draft

        natural = list(range(10, 18))
        for prefix, accepted in (([2, 3, 4], 3), ([2, 3, 4, 5, 6, 7, 8], 3)):
            offered = prefix + natural[-6:] + list(range(30, 65))
            expected_end = accepted + 1 + len(natural)
            source_end = len(prefix) + 6
            self.assertNotEqual(source_end, expected_end)
            old_targets = offered.copy()
            old_targets[source_end + 13] = 222
            result = supported_recovery_draft(natural, offered, accepted, 8, 100, 48, {1}, old_targets, True)
            self.assertEqual(result, natural + list(range(30, 43)))
            self.assertIs(supported_recovery_draft(natural, offered, accepted, 8, 100, 24, {1}, old_targets), natural)

    def test_unsupported_or_ambiguous_shift_preserves_every_ordinary_mtp_token(self):
        from nemo_mtp import supported_recovery_draft

        natural = list(range(10, 18))
        offered = [2, 3, 4, *natural[-6:], *range(30, 65)]
        wrong_first_extra = offered.copy()
        wrong_first_extra[9] = 222
        duplicate = offered + natural[-6:]
        for old, predictions in ((offered, wrong_first_extra), (duplicate, duplicate), (offered, offered[:11])):
            self.assertIs(supported_recovery_draft(natural, old, 3, 8, 100, 48, {1}, predictions, True), natural)
        eos = natural[:-1] + [1]
        self.assertIs(supported_recovery_draft(eos, offered, 3, 8, 100, 48, {1}, offered, True), eos)

    def test_an_exact_same_position_proposal_keeps_priority_with_duplicate_substrings(self):
        from nemo_mtp import supported_recovery_draft

        natural = list(range(10, 18))
        offered = [2, 99, *natural, *range(30, 65), *natural[-6:]]
        expected = supported_recovery_draft(natural, offered, 1, 8, 100, 48, {1}, offered)
        self.assertEqual(len(expected), 48)
        self.assertEqual(supported_recovery_draft(natural, offered, 1, 8, 100, 48, {1}, offered, True), expected)

    def test_old_target_disagreement_vetoes_or_clips_at_the_first_unconfirmed_extra_id(self):
        from nemo_mtp import supported_recovery_draft

        natural = list(range(10, 18))
        offered = [4, 99, *range(10, 70)]
        for supported_extra in (0, 4, 7, 8, 17):
            with self.subTest(supported_extra=supported_extra):
                old_target = offered.copy()
                first_wrong = 2 + len(natural) + supported_extra
                old_target[first_wrong] = 999
                result = supported_recovery_draft(natural, offered, 1, 8, 100, 48, {1}, old_target)
                if supported_extra < 8:
                    self.assertIs(result, natural)
                else:
                    self.assertEqual(result, offered[2:first_wrong])

    def test_verified_splice_retains_the_full_mtp_draft_when_either_witness_disagrees(self):
        from nemo_mtp import extend_verified_splice

        offered = list(range(100, 176))
        start = 57
        draft = offered[start:start + 8]
        for mismatch in (start, start + 7, start + 8):
            old_scores = [*offered, 11]
            old_scores[mismatch] = 99
            self.assertIs(extend_verified_splice(draft, offered, start, 100, old_scores), draft)
        wrong_mtp = [99, *draft[1:]]
        self.assertIs(extend_verified_splice(wrong_mtp, offered, start, 100, [*offered, 11]), wrong_mtp)
        for absent in (None, [], offered[:-1]):
            self.assertIs(extend_verified_splice(draft, offered, start, 100, absent), draft)
        old_scores = [*offered, 11]
        old_scores[start + 9] = 99
        self.assertEqual(extend_verified_splice(draft, offered, start, 100, old_scores), offered[start:start + 9])
        self.assertIs(extend_verified_splice(draft, offered, start, 9, [*offered, 11]), draft)
        self.assertEqual(extend_verified_splice(draft, offered, start, 11, [*offered, 11]), offered[start:start + 10])


    def test_recovery_suffix_must_have_a_unique_nearby_anchor_and_extend_the_draft(self):
        from nemo_mtp import reanchor_hint

        offered = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        recovered = [1, 10, 3, 4, 5]
        self.assertEqual(reanchor_hint(offered, recovered, 2, 10), [6, 7, 8, 9])
        self.assertEqual(reanchor_hint(offered, recovered, 4, 10), [])
        self.assertEqual(reanchor_hint(offered, recovered, 2, 3), [])
        self.assertEqual(reanchor_hint([*offered, 3, 4, 5, 6], recovered, 2, 10), [])
        self.assertEqual(reanchor_hint(offered, [0] * 6 + recovered, 2, 10), [])

    def test_older_preview_must_match_the_correction_and_rejoin_unambiguously(self):
        from nemo_mtp import alternate_draft

        offered = [1, 2, 90, *range(4, 80)]
        corrected = [1, 2, 3]
        seven = list(range(1, 8))
        eight = list(range(1, 9))
        self.assertEqual(alternate_draft(offered, [seven, eight], corrected, 8, 100), list(range(4, 52)))
        self.assertEqual(alternate_draft(offered, [seven], corrected, 3, 6), [4, 5, 6, 7, 8])
        self.assertEqual(alternate_draft(offered, [seven], corrected, 8, 9), [])
        self.assertEqual(alternate_draft(offered, [seven], [1, 30, 3], 3, 16), [])
        self.assertEqual(alternate_draft(offered, [[1, 2, 3, 88, 89, 91, 92]], corrected, 3, 16), [])
        # Both offers contain the proven correction and a unique rejoin, but disagree on the continuation.
        self.assertEqual(alternate_draft(offered, [seven, [1, 2, 3, 77, 5, 6, 7]], corrected, 3, 16), [])
        six = [1, 2, 3, 4, 5, 6]
        for primary, older in (
            ([*offered, 4, 5, 6], six),
            (offered, [*six, 4, 5, 6]),
            ([*offered[:3], *[99] * 5, *offered[3:]], six),
            (offered[:6], six),
        ):
            with self.subTest(primary=primary, older=older):
                self.assertEqual(alternate_draft(primary, [older], corrected, 2, 20), [])

    def test_interrupted_preview_keeps_draft_ids_only_until_verification_finishes(self):
        import mlx.core as mx
        from nemo_mtp import verified_tokens

        class Interrupted(Exception):
            pass

        lm = SimpleNamespace(backbone=SimpleNamespace(embeddings=lambda ids: ids),
                             mtp=lambda inputs, hidden, cache: hidden,
                             lm_head=lambda hidden: mx.array([[[0, 0, 1]]]))
        model = SimpleNamespace(llm=lm, config=SimpleNamespace(eos_token_id=[2]))
        hidden = mx.zeros((1, 1, 1))
        state = ([], [SimpleNamespace(offset=0)], hidden, 0)
        for interrupted in (False, True):
            pending = []

            def verify(*args):
                self.assertEqual(pending, [1])
                if interrupted:
                    raise Interrupted
                return hidden

            with self.subTest(interrupted=interrupted), \
                 patch("nemo_mtp.prefill", return_value=state), \
                 patch("nemo_mtp.propose", side_effect=[mx.array(1), mx.array(2)]), \
                 patch("nemo_mtp.target_hidden", side_effect=verify):
                tokens = verified_tokens(model, hidden[0], None, 2, 8, checkpoint=lambda: None,
                                         pending=pending)
                self.assertEqual(next(tokens), 0)
                if interrupted:
                    with self.assertRaises(Interrupted):
                        next(tokens)
                    self.assertEqual(pending, [1])
                else:
                    self.assertEqual(list(tokens), [2])
                    self.assertEqual(pending, [])

    def test_punctuation_recovery_recases_only_the_first_draft_token(self):
        from nemo_mtp import punctuation_draft

        class Tokenizer:
            def convert_tokens_to_ids(self, tokens):
                return [99, 98]

            def decode(self, tokens, **kwargs):
                return " show" if tokens == [10] else " Show"

            def encode(self, text, **kwargs):
                return {" show": [10], " Show": [20]}.get(text, [50, 51])

        tokenizer = Tokenizer()
        continuation = list(range(30, 42))
        offered = [1, 98, 10, *continuation]
        self.assertEqual(punctuation_draft(tokenizer, offered, 1, 99, 25), [20, *continuation])
        offered = [1, 99, 20, *continuation]
        self.assertEqual(punctuation_draft(tokenizer, offered, 1, 98, 25), [10, *continuation])
        self.assertEqual(punctuation_draft(tokenizer, offered, 1, 5, 25), [])
        self.assertEqual(punctuation_draft(tokenizer, offered, 1, 98, 3), [])

    def test_a_deeper_final_draft_requires_an_extended_verified_hint(self):
        import mlx.core as mx
        from nemo_mtp import verified_tokens

        backbone = SimpleNamespace(embeddings=lambda tokens: tokens)
        model = SimpleNamespace(
            llm=SimpleNamespace(
                backbone=backbone, lm_head=None, mtp=lambda inputs, hidden, cache: hidden
            ),
            config=SimpleNamespace(eos_token_id=[]),
        )
        state = ([], [SimpleNamespace(offset=0)], mx.zeros((1, 1, 1)), 1)
        offered = [1] * 80

        class ObservedVerification(Exception):
            pass

        with patch("nemo_mtp.verified_preview") as preview, \
             patch("nemo_mtp.propose", return_value=mx.array(2)), \
             patch("nemo_mtp.target_hidden", side_effect=ObservedVerification) as target:
            for accepted, depth, expected in ((64, 8, 9), (65, 8, 12), (65, 4, 5)):
                with self.subTest(accepted=accepted, depth=depth):
                    preview.return_value = (state, offered[:accepted])
                    target.reset_mock()
                    tokens = verified_tokens(model, mx.zeros((439, 1)), None, depth, 128, offered)
                    for _ in range(accepted + 1):
                        self.assertEqual(next(tokens), 1)
                    with self.assertRaises(ObservedVerification):
                        next(tokens)
                    self.assertEqual(target.call_args.args[1].shape, (1, expected))
