"""Unit & parity tests for `nemo_engine.cohere_decoder` optimizations."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))

try:
    import mlx.core as mx
    import numpy as np

    from nemo_engine import cohere_decoder, cohere_kernels, cohere_v2

    HAS_MLX_DEPS = True
except ImportError:
    mx = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    cohere_decoder = None  # type: ignore[assignment]
    cohere_kernels = None  # type: ignore[assignment]
    cohere_v2 = None  # type: ignore[assignment]
    HAS_MLX_DEPS = False


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int]):
        self._vocab = vocab

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class DecoderOptimizationTests(unittest.TestCase):
    def test_fast_kv_cache_progressive_step_schedule(self):
        assert cohere_decoder is not None and mx is not None
        with mx.stream(mx.cpu):
            kv = cohere_decoder.FastKVCache()
            # Prefill 10 tokens (zero-copy, cap=10).
            k0 = mx.ones((1, 4, 10, 128), dtype=mx.bfloat16)
            v0 = mx.ones((1, 4, 10, 128), dtype=mx.bfloat16)
            kv.update_and_fetch(k0, v0)
            assert kv.keys is not None
            self.assertEqual(kv.keys.shape[2], 10)

            # Growth #1: +32 slots (total cap = 42, NOT 266!).
            k1 = mx.full((1, 4, 1, 128), 2.0, dtype=mx.bfloat16)
            v1 = mx.full((1, 4, 1, 128), 2.0, dtype=mx.bfloat16)
            rk, _ = kv.update_and_fetch(k1, v1)
            mx.eval(rk)
            self.assertEqual(kv.keys.shape[2], 42)
            self.assertEqual(kv.size(), 11)
            self.assertEqual(float(rk[0, 0, 10, 0].item()), 2.0)

            # Fill to capacity 42 without growing.
            k_fill = mx.full((1, 4, 31, 128), 3.0, dtype=mx.bfloat16)
            v_fill = mx.full((1, 4, 31, 128), 3.0, dtype=mx.bfloat16)
            kv.update_and_fetch(k_fill, v_fill)
            self.assertEqual(kv.keys.shape[2], 42)
            self.assertEqual(kv.size(), 42)

            # Growth #2: +128 slots (total cap = 170).
            k2 = mx.full((1, 4, 1, 128), 4.0, dtype=mx.bfloat16)
            v2 = mx.full((1, 4, 1, 128), 4.0, dtype=mx.bfloat16)
            rk2, _ = kv.update_and_fetch(k2, v2)
            mx.eval(rk2)
            self.assertEqual(kv.keys.shape[2], 170)
            self.assertEqual(float(rk2[0, 0, 42, 0].item()), 4.0)

            # Fill to capacity 170, then Growth #3: +256 slots (total cap = 426).
            k_fill2 = mx.full((1, 4, 127, 128), 5.0, dtype=mx.bfloat16)
            v_fill2 = mx.full((1, 4, 127, 128), 5.0, dtype=mx.bfloat16)
            kv.update_and_fetch(k_fill2, v_fill2)
            self.assertEqual(kv.keys.shape[2], 170)
            k3 = mx.full((1, 4, 1, 128), 6.0, dtype=mx.bfloat16)
            v3 = mx.full((1, 4, 1, 128), 6.0, dtype=mx.bfloat16)
            rk3, _ = kv.update_and_fetch(k3, v3)
            mx.eval(rk3)
            self.assertEqual(kv.keys.shape[2], 426)
            self.assertEqual(float(rk3[0, 0, 170, 0].item()), 6.0)

    def test_fast_kv_cache_trim_then_grow_past_cap_matches_naive_concat(self):
        assert cohere_decoder is not None and mx is not None
        mx.random.seed(123)
        with mx.stream(mx.cpu):
            # Case 1: Exact LS-150 crash shape (`cap=40`, trim to `prev=5`, append `seq_len=36` -> `new_offset=41 > cap`).
            # Previously computed `pad_len = 32` from `new_offset - cap = 1`, slicing `[:5] + zeros(32) = 37 < 41`.
            kv = cohere_decoder.FastKVCache()
            k0 = mx.random.normal((1, 4, 40, 128)).astype(mx.bfloat16)
            v0 = mx.random.normal((1, 4, 40, 128)).astype(mx.bfloat16)
            kv.update_and_fetch(k0, v0)
            self.assertEqual(kv.trim(35), 35)
            self.assertEqual(kv.size(), 5)

            k1 = mx.random.normal((1, 4, 36, 128)).astype(mx.bfloat16)
            v1 = mx.random.normal((1, 4, 36, 128)).astype(mx.bfloat16)
            rk, rv = kv.update_and_fetch(k1, v1)
            ref_k = mx.concatenate([k0[:, :, :5, :], k1], axis=2)
            ref_v = mx.concatenate([v0[:, :, :5, :], v1], axis=2)
            mx.eval(rk, rv, ref_k, ref_v)
            self.assertEqual(rk.shape, (1, 4, 41, 128))
            self.assertTrue(bool(mx.array_equal(rk, ref_k).item()))
            self.assertTrue(bool(mx.array_equal(rv, ref_v).item()))

            # Case 2: Multiple trim + grow cycles (including `cap=32` -> trim to 28 -> append 8 -> trim to 0 -> append 40).
            kv2 = cohere_decoder.FastKVCache()
            seq_k = mx.random.normal((1, 4, 32, 128)).astype(mx.bfloat16)
            seq_v = mx.random.normal((1, 4, 32, 128)).astype(mx.bfloat16)
            kv2.update_and_fetch(seq_k, seq_v)

            ops = [
                (4, 8),    # prev=28 < cap=32, append 8 -> new_offset=36 > 32
                (30, 58),  # prev=6 < cap=60, append 58 -> new_offset=64 > 60 (seq_len=58 > 32)
                (64, 40),  # prev=0 < cap, append 40
                (35, 130), # triggers larger step schedule after trim
            ]
            for trim_n, add_n in ops:
                self.assertEqual(kv2.trim(trim_n), trim_n)
                keep = seq_k.shape[2] - trim_n
                ka = mx.random.normal((1, 4, add_n, 128)).astype(mx.bfloat16)
                va = mx.random.normal((1, 4, add_n, 128)).astype(mx.bfloat16)
                got_k, got_v = kv2.update_and_fetch(ka, va)
                seq_k = ka if keep == 0 else mx.concatenate([seq_k[:, :, :keep, :], ka], axis=2)
                seq_v = va if keep == 0 else mx.concatenate([seq_v[:, :, :keep, :], va], axis=2)
                mx.eval(got_k, got_v, seq_k, seq_v)
                self.assertEqual(kv2.size(), int(seq_k.shape[2]))
                self.assertTrue(bool(mx.array_equal(got_k, seq_k).item()))
                self.assertTrue(bool(mx.array_equal(got_v, seq_v).item()))

    def test_in_loop_post_eos_guard_skips_wasted_step_after_sentence_end(self):
        assert cohere_decoder is not None and mx is not None
        eos_id = 3
        dot_id = 11
        vocab = {".": dot_id, "\u2581hello": 20, "\u2581world": 21, "\u2581Next": 22}

        class _StubBackend:
            def __init__(self, script: list[int]):
                self._compiled_step_fn = None
                self.edit_tables = cohere_decoder.TokenizerEditTables(_FakeTokenizer(vocab))
                self.script = list(script)
                self.calls: list[int] = []

            def forward_hidden(self, ids, memory, valid, cache, *, all_valid=None):
                tok = int(ids[0, 0].item())
                self.calls.append(tok)
                idx = len(self.calls) - 1
                nxt = self.script[idx] if idx < len(self.script) else eos_id
                return mx.array([[[nxt]]], dtype=mx.int32)

            def project_logits(self, h, tie_word_embeddings, proj_out):
                nxt = int(h[0, 0, 0].item())
                logits = mx.full((1, 1, 32), -10.0, dtype=mx.float32)
                one_hot = (mx.arange(32) == nxt).astype(mx.float32) * 20.0
                return logits + one_hot[None, None, :]

        with mx.stream(mx.cpu):
            # Case 1: Multi-token tail ending in `.` -> EOS.
            # Without in-loop guard, `.` queues a wasted 4th speculative step after EOS!
            b1 = _StubBackend([21, dot_id, eos_id, 99])
            cache1 = [{"self": cohere_decoder.FastKVCache(), "cross": None}]
            mem = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
            accepted1, resync1 = cohere_decoder.OptimizedDecoderBackend.step_greedy_loop(
                b1,  # type: ignore[arg-type]
                [20],
                20,
                16,
                mem,
                None,
                cache1,
                eos_id=eos_id,
                tie_word_embeddings=True,
                proj_out=None,
                all_valid=True,
            )
            self.assertEqual(accepted1, [20, 21, dot_id])
            self.assertIsNone(resync1)
            # Only 3 forward steps (`20 -> 21`, `21 -> .`, `. -> EOS`), zero wasted post-EOS step!
            self.assertEqual(b1.calls, [20, 21, dot_id])

            # Case 2: Multi-sentence continuation after `.` (`20 -> . -> 22 -> . -> EOS`).
            b2 = _StubBackend([dot_id, 22, dot_id, eos_id])
            cache2 = [{"self": cohere_decoder.FastKVCache(), "cross": None}]
            accepted2, _ = cohere_decoder.OptimizedDecoderBackend.step_greedy_loop(
                b2,  # type: ignore[arg-type]
                [20],
                20,
                16,
                mem,
                None,
                cache2,
                eos_id=eos_id,
                tie_word_embeddings=True,
                proj_out=None,
                all_valid=True,
            )
            self.assertEqual(accepted2, [20, dot_id, 22, dot_id])
            self.assertEqual(b2.calls, [20, dot_id, 22, dot_id])

    def test_speculative_suffix_case_flip_and_substitution_rules(self):
        assert cohere_decoder is not None
        vocab = {
            ",": 10,
            ".": 11,
            "\u2581that": 20,
            "\u2581That": 21,
            "\u2581their": 30,
            "\u2581there": 31,
            "\u2581was": 32,
            "\u2581great": 33,
            "\u2581today": 34,
            "ing": 35,  # subword continuation (no leading ▁)
            "\u2581the": 36,
        }
        tables = cohere_decoder.TokenizerEditTables(_FakeTokenizer(vocab))

        # Rule 5: Case-only flip without punctuation change works even with allow_substitution=False.
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(21, [20, 32, 33, 34, 11], 0, tables),
            ([32, 33, 34, 11], 1),
        )
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(20, [21, 32, 33, 34, 11], 0, tables),
            ([32, 33, 34, 11], 1),
        )

        # Rule 6: 1-to-1 word substitution at clean word boundary requires allow_substitution=True.
        self.assertIsNone(
            cohere_decoder.propose_high_confidence_suffix(31, [30, 32, 33, 34, 11], 0, tables)
        )
        self.assertEqual(
            cohere_decoder.propose_high_confidence_suffix(
                31, [30, 32, 33, 34, 11], 0, tables, allow_substitution=True
            ),
            ([32, 33, 34, 11], 1),
        )
        # Must NOT propose substitution when next draft token is a subword continuation (`ing`).
        self.assertIsNone(
            cohere_decoder.propose_high_confidence_suffix(
                31, [30, 35, 32, 33, 11], 0, tables, allow_substitution=True
            )
        )
        # Must NOT propose substitution when `next_tok_id` appears later inside the anchor window.
        self.assertIsNone(
            cohere_decoder.propose_high_confidence_suffix(
                36, [30, 32, 33, 34, 32, 33, 36, 34, 11], 0, tables, allow_substitution=True
            )
        )

    def test_all_valid_fast_none_skips_numpy_readback_and_matches_true_mask(self):
        assert cohere_decoder is not None and cohere_v2 is not None and mx is not None
        with mock.patch.object(cohere_decoder.np, "asarray") as asarray_spy:
            self.assertTrue(cohere_decoder._all_valid_fast(None))
            asarray_spy.assert_not_called()

        # Verify decode_greedy_optimized & verify_and_continue_optimized accept `valid=None`.
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            cfg = cohere_v2.ModelConfig(
                encoder_config={
                    "hidden_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "intermediate_size": 64,
                    "attention_bias": False,
                    "mlp_bias": False,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "convolution_bias": True,
                    "conv_kernel_size": 9,
                    "subsampling_factor": 8,
                    "subsampling_conv_channels": 8,
                    "subsampling_conv_kernel_size": 3,
                    "subsampling_conv_stride": 2,
                    "num_mel_bins": 16,
                },
                decoder_config={
                    "vocab_size": 64,
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "intermediate_size": 64,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "attention_bias": False,
                    "mlp_bias": False,
                    "max_position_embeddings": 128,
                    "encoder_hidden_size": 32,
                },
                vocab_size=64,
                tie_word_embeddings=True,
                eos_token_id=3,
                decoder_start_token_id=4,
            )
            mx.random.seed(11)
            model = cohere_v2.CohereAsrV2Model(cfg, load_alignment_heads=False)
            model.model["decoder"].optimize(quantize=False, mode="bf16")
            mem = mx.random.normal((1, 8, 32)).astype(mx.bfloat16)
            val_ones = mx.ones((1, 8), dtype=mx.bool_)
            mx.eval(mem, val_ones)
            prompt = [4, 5, 6]
            g_ones = model.decode_greedy(mem, val_ones, prompt, max_tokens=10)
            g_none = model.decode_greedy(mem, None, prompt, max_tokens=10)  # type: ignore[arg-type]
            self.assertEqual(g_none, g_ones)
            v_none = model.verify_and_continue(
                mem, None, prompt, g_ones[: max(1, len(g_ones) - 1)], max_tokens=10  # type: ignore[arg-type]
            )
            self.assertEqual(v_none, g_ones)
        finally:
            mx.set_default_device(prev_dev)

    def test_supports_m5_nax_reuses_cohere_kernels_cached_probe(self):
        assert cohere_decoder is not None and cohere_kernels is not None
        prev_cache = cohere_decoder._MPP_SUPPORTED_CACHE
        try:
            cohere_decoder._MPP_SUPPORTED_CACHE = None
            with (
                mock.patch.object(
                    cohere_kernels, "has_metal4_nax", return_value=True, create=True
                ) as probe_fn,
                mock.patch.object(cohere_decoder, "_nax_i8_kernel") as kern_spy,
            ):
                self.assertTrue(cohere_decoder.supports_m5_nax())
                probe_fn.assert_called_once()
                kern_spy.assert_not_called()

            # Fallback to `_NAX_SUPPORT_CACHE` when `has_metal4_nax` is not exported.
            cohere_decoder._MPP_SUPPORTED_CACHE = None
            prev_kcache = cohere_kernels._NAX_SUPPORT_CACHE
            try:
                cohere_kernels._NAX_SUPPORT_CACHE = False
                with mock.patch.object(cohere_decoder, "_nax_i8_kernel") as kern_spy2:
                    if hasattr(cohere_kernels, "has_metal4_nax"):
                        with mock.patch.object(cohere_kernels, "has_metal4_nax", None):
                            self.assertFalse(cohere_decoder.supports_m5_nax())
                    else:
                        self.assertFalse(cohere_decoder.supports_m5_nax())
                    kern_spy2.assert_not_called()
            finally:
                cohere_kernels._NAX_SUPPORT_CACHE = prev_kcache
        finally:
            cohere_decoder._MPP_SUPPORTED_CACHE = prev_cache

    def test_fused_qkv_norm_rope_and_coop_nax_i8_parity_on_metal(self):
        assert cohere_decoder is not None and mx is not None
        if not mx.metal.is_available():
            self.skipTest("Metal unavailable")

        # 1. Precomputed inv_freq + metal::sincos QKV norm RoPE parity vs stock MLX.
        mx.random.seed(19)
        heads, kv_heads, head_dim = 8, 4, 128
        eps, theta = 2.44140625e-10, 10000.0
        t = 12
        qkv = mx.random.normal((1, t, (heads + 2 * kv_heads) * head_dim)).astype(mx.bfloat16)
        q_nw = (mx.random.normal((head_dim,)) * 0.2 + 1.0).astype(mx.bfloat16)
        k_nw = (mx.random.normal((head_dim,)) * 0.2 + 1.0).astype(mx.bfloat16)
        inv_freq = (theta ** (-2.0 * mx.arange(0, head_dim // 2, dtype=mx.float32) / head_dim)).astype(
            mx.float32
        )
        offset = 7
        off_arr = mx.array([offset], dtype=mx.int32)
        kern, tg = cohere_decoder._fused_qkv_norm_rope_kernel(heads, kv_heads, head_dim, eps)
        q_got, k_got, v_got = kern(
            inputs=[qkv, q_nw, k_nw, inv_freq, off_arr],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[
                (1, heads, t, head_dim),
                (1, kv_heads, t, head_dim),
                (1, kv_heads, t, head_dim),
            ],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )

        qd, kvd = heads * head_dim, kv_heads * head_dim
        q_ref = mx.fast.rope(
            mx.fast.rms_norm(qkv[..., :qd].reshape(1, t, heads, head_dim), q_nw, eps).transpose(
                0, 2, 1, 3
            ),
            head_dim,
            traditional=False,
            base=theta,
            scale=1.0,
            offset=offset,
        )
        k_ref = mx.fast.rope(
            mx.fast.rms_norm(
                qkv[..., qd : qd + kvd].reshape(1, t, kv_heads, head_dim), k_nw, eps
            ).transpose(0, 2, 1, 3),
            head_dim,
            traditional=False,
            base=theta,
            scale=1.0,
            offset=offset,
        )
        v_ref = qkv[..., qd + kvd :].reshape(1, t, kv_heads, head_dim).transpose(0, 2, 1, 3)
        mx.eval(q_got, k_got, v_got, q_ref, k_ref, v_ref)

        self.assertLessEqual(float(mx.max(mx.abs(q_got.astype(mx.float32) - q_ref.astype(mx.float32))).item()), 0.05)
        self.assertLessEqual(float(mx.max(mx.abs(k_got.astype(mx.float32) - k_ref.astype(mx.float32))).item()), 0.05)
        self.assertTrue(bool(mx.array_equal(v_got, v_ref).item()))

        # 2. Cooperative Dout.store NAX INT8 linear (full + partial tiles, with & without residual).
        if cohere_decoder.supports_m5_nax():
            for m, k, n, add_res in [(37, 256, 128, False), (64, 256, 128, True)]:
                x = mx.random.normal((m, k)).astype(mx.bfloat16)
                w = (mx.random.normal((n, k)) * 0.1).astype(mx.bfloat16)
                res = mx.random.normal((m, n)).astype(mx.bfloat16)
                lin = cohere_decoder.RowwiseInt8Linear(w)
                mx.eval(x, res, lin.wq, lin.scales)
                ref = (
                    res + lin._fallback_bf16(x) if add_res else lin._fallback_bf16(x)
                )
                got = lin.add_residual(x, res) if add_res else lin(x)
                mx.eval(ref, got)
                max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
                self.assertLessEqual(max_diff, 0.15)

    def test_fast_decoder_kernels_env_gate_and_nax_tile_selection(self):
        assert cohere_decoder is not None
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEMO_COHERE_DECODER_FAST_KERNELS", None)
            self.assertTrue(cohere_decoder._fast_decoder_kernels_enabled())
        for val in ("0", "false", "FALSE", "no", "off"):
            with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": val}):
                self.assertFalse(cohere_decoder._fast_decoder_kernels_enabled())
        for val in ("1", "true", "yes", "on"):
            with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": val}):
                self.assertTrue(cohere_decoder._fast_decoder_kernels_enabled())

        for n in (128, 1024, 2048, 4096, 6144, 16384):
            self.assertEqual(
                cohere_decoder._select_nax_tile(n, fast_kernels=False), (32, 64, 4)
            )
        for n in (128, 1024, 2048):
            self.assertEqual(
                cohere_decoder._select_nax_tile(n, fast_kernels=True), (32, 32, 4)
            )
        for n in (4096, 6144, 16384):
            self.assertEqual(
                cohere_decoder._select_nax_tile(n, fast_kernels=True), (32, 128, 4)
            )

    def test_fast_decoder_kernels_bit_exact_parity_on_metal(self):
        assert cohere_decoder is not None and mx is not None
        if not mx.metal.is_available():
            self.skipTest("Metal unavailable")

        mx.random.seed(41)
        eps = 2.44140625e-10

        # 1. Vectorized bfloat4 SwiGLU matches scalar SwiGLU bit-for-bit.
        inter = 3072
        gu = mx.random.normal((19, 2 * inter)).astype(mx.bfloat16)
        k_scalar = cohere_decoder._fused_swiglu_split_kernel(inter)
        k_vec4 = cohere_decoder._fused_swiglu_split_vec4_kernel(inter)
        sw_ref = k_scalar(
            inputs=[gu],
            grid=(((inter + 255) // 256) * 256, 19, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(19, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        i4 = inter // 4
        sw_got = k_vec4(
            inputs=[gu],
            grid=(((i4 + 255) // 256) * 256, 19, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(19, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(sw_ref, sw_got)
        self.assertTrue(bool(mx.array_equal(sw_got, sw_ref).item()))

        # 2. Single-kernel RowwiseInt8Embedding matches eager dequantize bit-for-bit for int32 & uint32 ids.
        emb_w = (mx.random.normal((128, 1024)) * 0.1).astype(mx.bfloat16)
        with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "0"}):
            emb_base = cohere_decoder.RowwiseInt8Embedding(emb_w)
        with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "1"}):
            emb_fast = cohere_decoder.RowwiseInt8Embedding(emb_w)
        mx.eval(emb_base.linear.wq, emb_base.linear.scales, emb_fast.linear.wq, emb_fast.linear.scales)
        for ids in (
            mx.array([[7]], dtype=mx.int32),
            mx.array([[7]], dtype=mx.uint32),
            mx.array([[0, 5, 19, 127, 42, 3]], dtype=mx.int32),
            mx.array([[0, 5, 19, 127, 42, 3]], dtype=mx.uint32),
        ):
            e_ref = emb_base(ids)
            e_got = emb_fast(ids)
            mx.eval(e_ref, e_got)
            self.assertEqual(e_got.shape, e_ref.shape)
            self.assertTrue(bool(mx.array_equal(e_got, e_ref).item()))

        # 3. M=1 vec16 GEMV (plain, residual 2D/3D, rmsnorm, rmsnorm_swiglu) parity vs baseline.
        for in_dim, out_dim in ((1024, 1024), (1024, 2048), (3072, 1024), (256, 130)):
            w = (mx.random.normal((out_dim, in_dim)) * 0.1).astype(mx.bfloat16)
            with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "0"}):
                lin_base = cohere_decoder.RowwiseInt8Linear(w)
            with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "1"}):
                lin_fast = cohere_decoder.RowwiseInt8Linear(w)
            x3 = mx.random.normal((1, 1, in_dim)).astype(mx.bfloat16)
            x2 = x3.reshape(1, in_dim)
            r3 = mx.random.normal((1, 1, out_dim)).astype(mx.bfloat16)
            r2 = r3.reshape(1, out_dim)
            nw = (mx.random.normal((in_dim,)) * 0.2 + 1.0).astype(mx.bfloat16)
            mx.eval(lin_base.wq, lin_base.scales, lin_fast.wq, lin_fast.scales, x3, r3, nw)

            # Plain M=1
            p_ref, p_got = lin_base(x3), lin_fast(x3)
            # Residual M=1 (both 3D and 2D shapes)
            res3_ref, res3_got = lin_base.add_residual_m1(x3, r3), lin_fast.add_residual_m1(x3, r3)
            res2_ref, res2_got = lin_base.add_residual_m1(x2, r2), lin_fast.add_residual_m1(x2, r2)
            # RMSNorm M=1
            rn_ref, rn_got = lin_base.rmsnorm_m1(x3, nw, eps), lin_fast.rmsnorm_m1(x3, nw, eps)
            mx.eval(p_ref, p_got, res3_ref, res3_got, res2_ref, res2_got, rn_ref, rn_got)

            for a, b in (
                (p_got, p_ref),
                (res3_got, res3_ref),
                (res2_got, res2_ref),
                (rn_got, rn_ref),
            ):
                self.assertEqual(a.shape, b.shape)
                max_d = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
                self.assertLessEqual(max_d, 1e-2)

        # RMSNorm + SwiGLU M=1 (1024 -> 6144 -> 3072)
        w_gu = (mx.random.normal((6144, 1024)) * 0.1).astype(mx.bfloat16)
        with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "0"}):
            gu_base = cohere_decoder.RowwiseInt8Linear(w_gu)
        with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "1"}):
            gu_fast = cohere_decoder.RowwiseInt8Linear(w_gu)
        x_gu = mx.random.normal((1, 1, 1024)).astype(mx.bfloat16)
        nw_gu = (mx.random.normal((1024,)) * 0.2 + 1.0).astype(mx.bfloat16)
        mx.eval(gu_base.wq, gu_base.scales, gu_fast.wq, gu_fast.scales, x_gu, nw_gu)
        g_ref = gu_base.rmsnorm_swiglu_m1(x_gu, nw_gu, eps)
        g_got = gu_fast.rmsnorm_swiglu_m1(x_gu, nw_gu, eps)
        mx.eval(g_ref, g_got)
        self.assertEqual(g_got.shape, (1, 1, 3072))
        self.assertLessEqual(
            float(mx.max(mx.abs(g_got.astype(mx.float32) - g_ref.astype(mx.float32))).item()),
            1e-2,
        )

        # 4. Occupancy-matched NAX tiles (32x32 for N<4096, 32x128 for N>=4096) bit-exact vs 32x64.
        if cohere_decoder.supports_m5_nax():
            for m, in_dim, out_dim, add_res in (
                (37, 1024, 1024, False),
                (37, 1024, 1024, True),
                (48, 1024, 4096, False),
            ):
                w = (mx.random.normal((out_dim, in_dim)) * 0.1).astype(mx.bfloat16)
                with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "0"}):
                    l0 = cohere_decoder.RowwiseInt8Linear(w)
                with mock.patch.dict(os.environ, {"NEMO_COHERE_DECODER_FAST_KERNELS": "1"}):
                    l1 = cohere_decoder.RowwiseInt8Linear(w)
                xm = mx.random.normal((1, m, in_dim)).astype(mx.bfloat16)
                rm = mx.random.normal((1, m, out_dim)).astype(mx.bfloat16)
                mx.eval(l0.wq, l0.scales, l1.wq, l1.scales, xm, rm)
                y0 = l0.add_residual(xm, rm) if add_res else l0(xm)
                y1 = l1.add_residual(xm, rm) if add_res else l1(xm)
                mx.eval(y0, y1)
                self.assertTrue(bool(mx.array_equal(y1, y0).item()))


if __name__ == "__main__":
    unittest.main()
