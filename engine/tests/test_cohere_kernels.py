"""Unit tests for custom Metal/NAX kernels, memory residency, and encoder optimizations."""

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
    import mlx.nn as nn
    import numpy as np

    from nemo_engine import cohere_kernels, cohere_v2

    HAS_MLX = True
except ImportError:
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    cohere_kernels = None  # type: ignore[assignment]
    cohere_v2 = None  # type: ignore[assignment]
    HAS_MLX = False


def _mini_config(
    *,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_layers: int = 2,
) -> dict:
    return {
        "model_type": "cohere_asr_v2",
        "vocab_size": 64,
        "tie_word_embeddings": True,
        "eos_token_id": 3,
        "decoder_start_token_id": 1,
        "encoder_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "intermediate_size": intermediate_size,
            "attention_bias": False,
            "mlp_bias": True,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
            "convolution_bias": True,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 16,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 128,
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 128,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 256,
            "encoder_hidden_size": hidden_size,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 1,
            "vocab_size": 32,
            "word_boundary_layer": 1,
            "hidden_size": 16,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2],
        },
    }


@unittest.skipUnless(HAS_MLX, "requires mlx/numpy nemo-engine environment")
class CohereKernelUnitTests(unittest.TestCase):
    def test_fused_glu_dwconv1d_bn_silu_parity_all_valid_and_masked(self):
        assert mx is not None and nn is not None and cohere_kernels is not None and cohere_v2 is not None
        if not cohere_kernels.has_metal_support():
            self.skipTest("requires Metal backend")
        mx.random.seed(7)
        d = 128
        dw_w = (mx.random.normal((d, 9, 1)) * 0.1).astype(mx.bfloat16)
        dw_w_kd = mx.contiguous(dw_w[:, :, 0].T)
        bn_sc = (mx.ones((d,)) + 0.1 * mx.random.normal((d,))).astype(mx.float32)
        bn_bi = (mx.random.normal((d,)) * 0.1).astype(mx.float32)

        for b, t, lens in [
            (1, 13, [13]),
            (1, 63, [63]),
            (1, 64, [63]),   # seq_len % 8 == 0 trailing invalid frame!
            (1, 126, [125]), # 10.00s trailing invalid frame!
            (2, 40, [40, 29]),
        ]:
            ab = mx.random.normal((b, t, 2 * d)).astype(mx.bfloat16)
            lengths = mx.array(lens, dtype=mx.int32)
            valid = mx.arange(t)[None, :] < lengths[:, None]
            valid_f = valid[:, :, None].astype(mx.bfloat16)
            ref = cohere_v2._BN_SILU_FN(
                mx.conv1d(
                    cohere_v2._GLU_MASK_FN(ab[..., :d], ab[..., d:], valid_f),
                    dw_w,
                    stride=1,
                    padding=4,
                    groups=d,
                ),
                bn_sc,
                bn_bi,
            )
            got = cohere_kernels.fused_glu_dwconv1d_bn_silu(
                ab, dw_w_kd, bn_sc, bn_bi, lengths
            )
            self.assertIsNotNone(got)
            mx.eval(ref, got)
            max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))))
            self.assertLess(max_diff, 0.03, f"b={b}, t={t}, lens={lens}, max_diff={max_diff}")

    def test_fused_qkv_norm_rope_parity_and_offset(self):
        assert mx is not None and nn is not None and cohere_kernels is not None
        if not cohere_kernels.has_metal_support():
            self.skipTest("requires Metal backend")
        mx.random.seed(11)
        eps = 2.44140625e-10
        for heads, dh, t, offset, b in [
            (8, 160, 63, 0, 1),
            (8, 160, 25, 17, 1),
            (4, 64, 19, 0, 2),
            (2, 36, 11, 5, 1),  # scalar fallback (dh % 8 != 0)
        ]:
            d = heads * dh
            qkv = mx.random.normal((b, t, 3 * d)).astype(mx.bfloat16)
            q_w = (mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))).astype(mx.bfloat16)
            k_w = (mx.ones((dh,)) + 0.1 * mx.random.normal((dh,))).astype(mx.bfloat16)
            inv_freq = (
                10000.0 ** (-2.0 * mx.arange(0, dh // 2, dtype=mx.float32) / dh)
            ).astype(mx.float32)

            qn = nn.RMSNorm(dh, eps=eps)
            kn = nn.RMSNorm(dh, eps=eps)
            qn.weight = q_w
            kn.weight = k_w
            rope = nn.RoPE(dh, traditional=False, base=10000.0)

            q_r = rope(qn(qkv[..., :d].reshape(b, t, heads, dh)).transpose(0, 2, 1, 3), offset=offset)
            k_r = rope(kn(qkv[..., d : 2 * d].reshape(b, t, heads, dh)).transpose(0, 2, 1, 3), offset=offset)
            v_r = qkv[..., 2 * d :].reshape(b, t, heads, dh).transpose(0, 2, 1, 3)

            got = cohere_kernels.fused_qkv_norm_rope(
                qkv, q_w, k_w, inv_freq, heads=heads, head_dim=dh, eps=eps, rope_offset=offset
            )
            self.assertIsNotNone(got)
            q_g, k_g, v_g = got
            mx.eval(q_r, k_r, v_r, q_g, k_g, v_g)
            self.assertLess(float(mx.max(mx.abs(q_r.astype(mx.float32) - q_g.astype(mx.float32)))), 0.06)
            self.assertLess(float(mx.max(mx.abs(k_r.astype(mx.float32) - k_g.astype(mx.float32)))), 0.06)
            self.assertEqual(float(mx.max(mx.abs(v_r.astype(mx.float32) - v_g.astype(mx.float32)))), 0.0)

    def test_fused_rms_norm_i8_parity(self):
        assert mx is not None and nn is not None and cohere_kernels is not None
        if not cohere_kernels.has_metal_support():
            self.skipTest("requires Metal backend")
        mx.random.seed(13)
        eps = 2.44140625e-10
        # Cover exact-divisor D=1280 (5 SG bfloat4/char4), general D%4==0 (256), and scalar D=130.
        for d in (1280, 256, 130):
            x = mx.random.normal((1, 47, d)).astype(mx.bfloat16)
            w = (mx.ones((d,)) + 0.15 * mx.random.normal((d,))).astype(mx.bfloat16)
            rn = nn.RMSNorm(d, eps=eps)
            rn.weight = w
            ref_bf = rn(x).reshape(47, d).astype(mx.float32)
            sc_ref = mx.maximum(mx.max(mx.abs(ref_bf), axis=-1, keepdims=True) / 127.0, 1e-8)
            ref_deq = mx.clip(mx.round(ref_bf / sc_ref), -127, 127) * sc_ref

            q, s = cohere_kernels.fused_rms_norm_i8(x, w, eps=eps)
            got_deq = q.astype(mx.float32) * s[:, None]
            mx.eval(ref_deq, got_deq)
            max_diff = float(mx.max(mx.abs(ref_deq - got_deq)))
            self.assertLess(max_diff, 0.08, f"d={d} max_diff={max_diff}")

    def test_quantize_activations_row_i8_vec_bit_exact(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_metal_support():
            self.skipTest("requires Metal backend")
        mx.random.seed(17)
        scalar_kern = cohere_kernels._get_quant_row_i8_kernel()
        for k in (256, 1280, 3840, 130):
            for m in (0, 1, 17, 64, 129):
                x = (mx.random.normal((m, k)) * 1.5).astype(mx.bfloat16)
                q_got, s_got = cohere_kernels.quantize_activations_row_i8(x)
                if m == 0:
                    self.assertEqual(q_got.shape, (0, k))
                    self.assertEqual(s_got.shape, (0,))
                    continue
                q_ref, s_ref = scalar_kern(
                    inputs=[x],
                    grid=(m * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(m, k), (m,)],
                    output_dtypes=[mx.int8, mx.float32],
                )
                mx.eval(q_got, s_got, q_ref, s_ref)
                self.assertEqual(int(mx.max(mx.abs(q_got.astype(mx.int32) - q_ref.astype(mx.int32)))), 0, f"m={m} k={k}")
                self.assertEqual(float(mx.max(mx.abs(s_got - s_ref))), 0.0, f"m={m} k={k}")

    def test_nax_quant_o_proj_from_heads_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(23)
        heads, dh = 8, 160
        d = heads * dh
        w = (mx.random.normal((d, d)) * 0.05).astype(mx.bfloat16)
        bias = (mx.random.normal((d,)) * 0.02).astype(mx.bfloat16)
        q8, s8 = cohere_kernels.quantize_sym_int8_per_channel(w)
        q4, s4 = cohere_kernels.quantize_sym_int4_per_channel(w)

        y_empty = cohere_kernels.nax_quant_o_proj_from_heads(
            mx.zeros((1, heads, 0, dh), dtype=mx.bfloat16), q8, s8, bits=8, bias=bias
        )
        self.assertIsNotNone(y_empty)
        assert y_empty is not None
        self.assertEqual(y_empty.shape, (1, 0, d))

        for t in (1, 13, 31, 32, 38, 63, 64, 75, 96, 97, 130):
            y_heads = mx.random.normal((1, heads, t, dh)).astype(mx.bfloat16)
            res = mx.random.normal((1, t, d)).astype(mx.bfloat16)
            y_flat = y_heads.transpose(0, 2, 1, 3).reshape(1, t, d)

            ref8 = cohere_kernels.nax_quant_linear(
                y_flat, q8, s8, bits=8, act_i8=False, bias=bias, residual=res, residual_scale=1.0
            )
            got8 = cohere_kernels.nax_quant_o_proj_from_heads(
                y_heads, q8, s8, bits=8, bias=bias, residual=res
            )
            ref4 = cohere_kernels.nax_quant_linear(
                y_flat, q4, s4, bits=4, act_i8=False, bias=None, residual=None
            )
            got4 = cohere_kernels.nax_quant_o_proj_from_heads(
                y_heads, q4, s4, bits=4, bias=None, residual=None
            )
            self.assertIsNotNone(got8)
            self.assertIsNotNone(got4)
            assert got8 is not None and got4 is not None
            mx.eval(ref8, got8, ref4, got4)
            self.assertLess(float(mx.max(mx.abs(ref8.astype(mx.float32) - got8.astype(mx.float32)))), 0.03, f"o_proj w8 t={t}")
            self.assertLess(float(mx.max(mx.abs(ref4.astype(mx.float32) - got4.astype(mx.float32)))), 0.03, f"o_proj w4 t={t}")

    def test_has_metal4_nax_shares_cached_probe(self):
        assert cohere_kernels is not None
        self.assertEqual(cohere_kernels.has_metal4_nax(), cohere_kernels.has_nax_support())
        with mock.patch.dict(os.environ, {"NEMO_COHERE_DISABLE_METAL_KERNELS": "1"}):
            self.assertFalse(cohere_kernels.has_metal4_nax())

    def test_nax_quant_linear_and_swiglu_boundary_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(19)
        k, n = 256, 128
        w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        bias = (mx.random.normal((n,)) * 0.02).astype(mx.bfloat16)

        q8, s8 = cohere_kernels.quantize_sym_int8_per_channel(w)
        w8_ref = (q8.astype(mx.float32) * s8[:, None]).astype(mx.bfloat16)

        def _unpack_i4(packed: mx.array) -> mx.array:
            lo = (packed & mx.array(0x0F, mx.uint8)).astype(mx.int8)
            lo = mx.where(lo >= 8, lo - 16, lo)
            hi = ((packed >> mx.array(4, mx.uint8)) & mx.array(0x0F, mx.uint8)).astype(mx.int8)
            hi = mx.where(hi >= 8, hi - 16, hi)
            return mx.stack([lo, hi], axis=-1).reshape(packed.shape[0], packed.shape[1] * 2)

        q4c, s4c = cohere_kernels.quantize_sym_int4_per_channel(w)
        w4c_ref = (_unpack_i4(q4c).astype(mx.float32) * s4c[:, None]).astype(mx.bfloat16)

        q4g, s4g = cohere_kernels.quantize_sym_int4_g64(w)
        s4g_nk = s4g.T.astype(mx.float32)[:, :, None]
        w4g_ref = (_unpack_i4(q4g).astype(mx.float32).reshape(n, k // 64, 64) * s4g_nk).reshape(n, k).astype(mx.bfloat16)

        # Cover every tile transition boundary: 0, <16, 16, 17..31, 32, 33..63, 64, 65, 96, 97, 130.
        y_empty = cohere_kernels.nax_quant_linear(
            mx.zeros((1, 0, k), dtype=mx.bfloat16), q8, s8, bits=8, bias=bias
        )
        y_sw_empty = cohere_kernels.nax_quant_swiglu(
            mx.zeros((1, 0, k), dtype=mx.bfloat16), q8, s8, bias, bits=8
        )
        self.assertEqual(y_empty.shape, (1, 0, n))
        self.assertEqual(y_sw_empty.shape, (1, 0, n // 2))

        for m in (1, 13, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 130):
            x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
            res = mx.random.normal((1, m, n)).astype(mx.bfloat16)

            y8 = cohere_kernels.nax_quant_linear(
                x, q8, s8, bits=8, bias=bias, residual=res, residual_scale=0.5
            )
            r8 = res + 0.5 * mx.addmm(bias, x, w8_ref.T)

            y8a8 = cohere_kernels.nax_quant_linear(
                x, q8, s8, bits=8, act_i8=True, bias=bias, residual=res, residual_scale=0.5
            )

            y4c = cohere_kernels.nax_quant_linear(
                x, q4c, s4c, bits=4, bias=bias, residual=res, residual_scale=1.0
            )
            r4c = res + mx.addmm(bias, x, w4c_ref.T)

            y4a8 = cohere_kernels.nax_quant_linear(
                x, q4c, s4c, bits=4, act_i8=True, bias=bias, residual=res, residual_scale=1.0
            )

            y4g = cohere_kernels.nax_quant_linear(
                x, q4g, s4g, bits=4, group_size=64, bias=bias, residual=res, residual_scale=0.5
            )
            r4g = res + 0.5 * mx.addmm(bias, x, w4g_ref.T)

            y_sw8 = cohere_kernels.nax_quant_swiglu(x, q8, s8, bias, bits=8)
            y_sw8a8 = cohere_kernels.nax_quant_swiglu(x, q8, s8, bias, bits=8, act_i8=True)
            gu8 = mx.addmm(bias, x, w8_ref.T)
            r_sw8 = (gu8[..., : n // 2] * mx.sigmoid(gu8[..., : n // 2])) * gu8[..., n // 2 :]

            y_sw4a8 = cohere_kernels.nax_quant_swiglu(x, q4c, s4c, bias, bits=4, act_i8=True)
            gu4c = mx.addmm(bias, x, w4c_ref.T)
            r_sw4c = (gu4c[..., : n // 2] * mx.sigmoid(gu4c[..., : n // 2])) * gu4c[..., n // 2 :]

            y_sw4g = cohere_kernels.nax_quant_swiglu(x, q4g, s4g, bias, bits=4, group_size=64)
            gu4g = mx.addmm(bias, x, w4g_ref.T)
            r_sw4g = (gu4g[..., : n // 2] * mx.sigmoid(gu4g[..., : n // 2])) * gu4g[..., n // 2 :]

            mx.eval(
                y8, y8a8, r8, y4c, y4a8, r4c, y4g, r4g,
                y_sw8, y_sw8a8, r_sw8, y_sw4a8, r_sw4c, y_sw4g, r_sw4g,
            )
            self.assertLess(float(mx.max(mx.abs(y8.astype(mx.float32) - r8.astype(mx.float32)))), 0.05, f"w8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y8a8.astype(mx.float32) - r8.astype(mx.float32)))), 0.08, f"w8a8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y4c.astype(mx.float32) - r4c.astype(mx.float32)))), 0.05, f"w4c m={m}")
            self.assertLess(float(mx.max(mx.abs(y4a8.astype(mx.float32) - r4c.astype(mx.float32)))), 0.08, f"w4a8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y4g.astype(mx.float32) - r4g.astype(mx.float32)))), 0.06, f"w4g m={m}")
            self.assertLess(float(mx.max(mx.abs(y_sw8.astype(mx.float32) - r_sw8.astype(mx.float32)))), 0.06, f"sw8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y_sw8a8.astype(mx.float32) - r_sw8.astype(mx.float32)))), 0.10, f"sw8a8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y_sw4a8.astype(mx.float32) - r_sw4c.astype(mx.float32)))), 0.10, f"sw4a8 m={m}")
            self.assertLess(float(mx.max(mx.abs(y_sw4g.astype(mx.float32) - r_sw4g.astype(mx.float32)))), 0.06, f"sw4g m={m}")

    def test_non_nax_and_non_metal_fallbacks(self):
        assert mx is not None and cohere_kernels is not None and cohere_v2 is not None
        with mock.patch.object(cohere_kernels, "has_nax_support", return_value=False):
            self.assertEqual(cohere_kernels.resolve_encoder_quant("auto"), "bf16")
            self.assertEqual(cohere_kernels.resolve_encoder_quant("w8"), "bf16")
            self.assertEqual(cohere_kernels.resolve_encoder_quant("mixed"), "bf16")
            self.assertEqual(cohere_kernels.resolve_encoder_quant("w4"), "bf16")
            self.assertEqual(cohere_kernels.resolve_encoder_quant("w8a8"), "bf16")

            model = cohere_v2.CohereAsrV2Model(_mini_config())
            model.update(
                mx.tree_map(lambda a: a.astype(mx.bfloat16), model.parameters())
                if hasattr(mx, "tree_map")
                else model.parameters()
            )
            model.fuse_encoder(quant_mode="w8")
            self.assertTrue(model.encoder_fused)
            self.assertEqual(model.encoder_quant_mode, "bf16")
            self.assertFalse(model.model["encoder"].layers[0].feed_forward1._nax_quant)

        with mock.patch.dict(os.environ, {"NEMO_COHERE_DISABLE_METAL_KERNELS": "1"}):
            self.assertFalse(cohere_kernels.has_metal_support())
            self.assertFalse(cohere_kernels.has_nax_support())
            self.assertEqual(cohere_kernels.resolve_encoder_quant("auto"), "bf16")

    def test_dead_alignment_heads_skipped_by_default_and_optional(self):
        assert mx is not None and cohere_v2 is not None
        cfg = _mini_config()
        model_default = cohere_v2.CohereAsrV2Model(cfg, load_alignment_heads=False)
        self.assertFalse(hasattr(model_default, "word_timestamp_head"))
        self.assertFalse(hasattr(model_default, "word_boundary_head"))

        # Synthetic raw checkpoint weights including aux_ctc alignment heads must sanitize cleanly.
        fake_raw = {
            "aux_ctc.heads.1.net.1.weight": mx.zeros((32, 128, 1)),
            "aux_ctc.heads.1.net.1.bias": mx.zeros((32,)),
            "aux_ctc.boundary_head.sub": mx.zeros((8, 16)),
        }
        sanitized = model_default.sanitize(fake_raw)
        self.assertEqual(sanitized, {})

        model_with_heads = cohere_v2.CohereAsrV2Model(cfg, load_alignment_heads=True)
        self.assertTrue(hasattr(model_with_heads, "word_timestamp_head"))
        self.assertTrue(hasattr(model_with_heads, "word_boundary_head"))
        sanitized_with = model_with_heads.sanitize(fake_raw)
        self.assertIn("word_timestamp_head.1.weight", sanitized_with)
        self.assertIn("word_boundary_head.subframe_embeddings", sanitized_with)

    def test_fast_frontend_matches_stock_cohere_audio_frontend(self):
        assert mx is not None and np is not None and cohere_v2 is not None
        model = cohere_v2.CohereAsrV2Model(_mini_config())
        sub = model.model["encoder"].subsampler
        rng = np.random.default_rng(42)
        # Test seq_len % 8 != 0 (1.0s->100, 5.0s->500) and seq_len % 8 == 0 (5.04s->504, 6.0s->600).
        for num_samples in (16_000, 80_000, 80_640, 96_000):
            wav = mx.array((rng.standard_normal(num_samples) * 0.05).astype(np.float32))
            ref_feat, ref_len = model._frontend([wav])
            got_feat, got_len, got_len_int = model._extract_features_fast(wav)
            seq_len = int(ref_len[0].item())
            # Trimmed trailing zero-pad frame keeps `got_feat.shape[1] == seq_len` when `pad_to == 0`.
            self.assertEqual(got_feat.shape, (1, seq_len, 128))
            self.assertEqual(int(got_len[0].item()), seq_len)
            self.assertEqual(got_len_int, seq_len)

            # Subsampler output on trimmed mel MUST match stock padded mel on all valid frames!
            ref_sub, ref_sub_len, _ = sub(ref_feat, ref_len)
            got_sub, got_sub_len, got_sub_int = sub(got_feat, got_len, valid_len_int=got_len_int)
            mx.eval(ref_feat, got_feat, ref_sub, got_sub, ref_sub_len, got_sub_len)
            valid_frames = int(ref_sub_len[0].item())
            self.assertEqual(int(got_sub_len[0].item()), valid_frames)
            self.assertEqual(got_sub_int, valid_frames)
            self.assertEqual(got_sub.shape[1], valid_frames)
            feat_diff = float(mx.max(mx.abs(ref_feat[:, :seq_len, :] - got_feat)))
            sub_diff = float(mx.max(mx.abs(ref_sub[:, :valid_frames, :] - got_sub)))
            self.assertLess(feat_diff, 1e-5, f"samples={num_samples} feat_diff={feat_diff}")
            self.assertLess(sub_diff, 1e-4, f"samples={num_samples} sub_diff={sub_diff}")

        # End-to-end encode on 6.0 s (96,000 samples, seq_len=600 % 8 == 0) must stay all_valid (`valid is None`).
        wav_6s = (rng.standard_normal(96_000) * 0.05).astype(np.float32)
        mem_6s, val_6s = model.encode(wav_6s)
        self.assertIsNone(val_6s)
        self.assertEqual(mem_6s.shape[1], 75)

    def test_bounded_wired_limit_respects_16gb_and_128gb_ceilings(self):
        assert mx is not None and cohere_v2 is not None
        gb = 1024 * 1024 * 1024
        with mock.patch.object(mx.metal, "is_available", return_value=True), \
             mock.patch.object(mx, "set_wired_limit") as mock_wire, \
             mock.patch.object(mx, "set_cache_limit"):
            # 128 GB Mac: must NOT blindly pin 107 GiB!
            with mock.patch.object(
                mx,
                "device_info",
                return_value={
                    "max_recommended_working_set_size": 107 * gb,
                    "memory_size": 128 * gb,
                },
            ), mock.patch.dict(os.environ, {"NEMO_COHERE_WIRED_LIMIT_MB": "auto"}):
                got = cohere_v2._configure_metal_memory(cache_limit_mb=512, encoder_quant="w8")
                self.assertGreater(got, 2 * gb)
                self.assertLess(got, 8 * gb)
                mock_wire.assert_called_with(got)

            # 16 GB Mac: must stay <= 50% RAM (<= 8 GB) and <= 75% max_rec!
            with mock.patch.object(
                mx,
                "device_info",
                return_value={
                    "max_recommended_working_set_size": 10 * gb,
                    "memory_size": 16 * gb,
                },
            ), mock.patch.dict(os.environ, {"NEMO_COHERE_WIRED_LIMIT_MB": "auto"}):
                got16 = cohere_v2._configure_metal_memory(cache_limit_mb=512, encoder_quant="bf16")
                self.assertLessEqual(got16, int(10 * gb * 0.75))
                self.assertGreater(got16, 4 * gb)

            # Explicit disable
            with mock.patch.dict(os.environ, {"NEMO_COHERE_WIRED_LIMIT_MB": "0"}):
                got0 = cohere_v2._configure_metal_memory(cache_limit_mb=512, encoder_quant="w8")
                self.assertEqual(got0, 0)

    def test_encoder_sync_stride_hook_and_all_valid_edge_cases(self):
        assert mx is not None and cohere_v2 is not None
        cfg = _mini_config(num_layers=12)
        model = cohere_v2.CohereAsrV2Model(cfg, load_alignment_heads=False)
        enc = model.model["encoder"]

        sync_calls = []

        def check_cb(arr=None, *, sync=False):
            if sync:
                sync_calls.append(arr is not None)

        # seq_len=64 -> mel_frames=65 -> after 3 stride-2 convs: T=9, valid_len=8 (not all_valid!)
        feats = mx.zeros((1, 65, 128), dtype=mx.float32)
        lengths = mx.array([64], dtype=mx.int32)
        out, valid, _ = enc(feats, lengths, check=check_cb, sync_stride=3, valid_len_int=64)
        mx.eval(out, valid)
        self.assertEqual(out.shape, (1, 9, 128))
        self.assertEqual(valid.tolist(), [[True] * 8 + [False]])
        # 12 layers with sync_stride=3 -> sync at steps 3, 6, 9 (3 times, not at final step 12)
        self.assertEqual(len(sync_calls), 3)

        # seq_len=63 -> mel_frames=64 -> after 3 stride-2 convs: T=8, valid_len=8 (all_valid -> valid is None!)
        sync_calls.clear()
        feats2 = mx.zeros((1, 64, 128), dtype=mx.float32)
        lengths2 = mx.array([63], dtype=mx.int32)
        out2, valid2, _ = enc(feats2, lengths2, check=None, sync_stride=3, valid_len_int=63)
        mx.eval(out2)
        self.assertEqual(out2.shape, (1, 8, 128))
        self.assertIsNone(valid2)
        self.assertEqual(len(sync_calls), 0)

        # Double-buffered sync_stride preemption must raise cleanly before running all layers.
        class _Preempted(Exception):
            pass

        sync_seen = 0

        def preempt_on_second_sync(*pending, sync=False):
            nonlocal sync_seen
            if sync:
                self.assertEqual(len(pending), 1)
                mx.eval(*pending)
                sync_seen += 1
                if sync_seen == 2:
                    raise _Preempted

        with self.assertRaises(_Preempted):
            enc(feats2, lengths2, check=preempt_on_second_sync, sync_stride=3, valid_len_int=63)
        self.assertEqual(sync_seen, 2)

    def test_kernel_opt_env_flag_and_splitk_selector(self):
        assert cohere_kernels is not None
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEMO_COHERE_KERNEL_OPT", None)
            self.assertTrue(cohere_kernels.kernel_opt_enabled())
            self.assertEqual(
                cohere_kernels._select_dynk_splitk_linear(38, 1280, 1280), (16, 32, 8)
            )
            self.assertEqual(
                cohere_kernels._select_dynk_splitk_linear(75, 3840, 1280), (16, 32, 4)
            )
            self.assertEqual(
                cohere_kernels._select_dynk_splitk_linear(125, 3840, 1280), (32, 32, 4)
            )
            self.assertEqual(
                cohere_kernels._select_dynk_splitk_linear(125, 1280, 2560), (32, 32, 2)
            )
            self.assertIsNone(cohere_kernels._select_dynk_splitk_linear(75, 1280, 2560))
            self.assertIsNone(cohere_kernels._select_dynk_splitk_linear(125, 1280, 3840))
            self.assertIsNone(cohere_kernels._select_dynk_splitk_linear(300, 3840, 1280))
            self.assertIsNone(cohere_kernels._select_dynk_splitk_linear(64, 128, 1280))

        with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
            self.assertFalse(cohere_kernels.kernel_opt_enabled())
            self.assertIsNone(cohere_kernels._select_dynk_splitk_linear(125, 3840, 1280))

    def test_nax_dynk_splitk_linear_exact_parity_all_shapes(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(31)

        # Cover Cohere 48L ff_dn (K=3840, N=1280), pw2 (K=1280, N=1280), pw1 (K=1280, N=2560).
        shapes = [
            (3840, 1280, True, 0.5),
            (1280, 1280, False, 1.0),
            (1280, 2560, True, 0.0),
        ]
        m_values = (1, 17, 32, 38, 64, 75, 125, 150, 188, 257)
        for k, n, use_res, res_scale in shapes:
            w = (mx.random.normal((n, k)) * 0.04).astype(mx.bfloat16)
            bias = (mx.random.normal((n,)) * 0.02).astype(mx.bfloat16)
            q8, s8 = cohere_kernels.quantize_sym_int8_per_channel(w)
            q4, s4 = cohere_kernels.quantize_sym_int4_per_channel(w)
            mx.eval(q8, s8, q4, s4, bias)

            for m in m_values:
                x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
                res = mx.random.normal((1, m, n)).astype(mx.bfloat16) if use_res else None
                xq, xs = cohere_kernels.quantize_activations_row_i8(x.reshape(m, k))
                mx.eval(x, xq, xs)

                for bits, qw, sw in ((8, q8, s8), (4, q4, s4)):
                    # W8A8 / W4A8 integer accumulation must be 100% bit-exact (0.0 diff).
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
                        ref_i8 = cohere_kernels.nax_quant_linear(
                            xq, qw, sw, bits=bits, act_i8=True, x_scale=xs,
                            out_shape_prefix=(1, m), bias=bias, residual=res,
                            residual_scale=res_scale or 1.0,
                        )
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "1"}):
                        got_i8 = cohere_kernels.nax_quant_linear(
                            xq, qw, sw, bits=bits, act_i8=True, x_scale=xs,
                            out_shape_prefix=(1, m), bias=bias, residual=res,
                            residual_scale=res_scale or 1.0,
                        )
                    # W8A16 / W4A16 FP32 accumulation must stay within <= 1 BF16 ULP.
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
                        ref_bf = cohere_kernels.nax_quant_linear(
                            x, qw, sw, bits=bits, act_i8=False, bias=bias,
                            residual=res, residual_scale=res_scale or 1.0,
                        )
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "1"}):
                        got_bf = cohere_kernels.nax_quant_linear(
                            x, qw, sw, bits=bits, act_i8=False, bias=bias,
                            residual=res, residual_scale=res_scale or 1.0,
                        )
                    mx.eval(ref_i8, got_i8, ref_bf, got_bf)
                    diff_i8 = float(mx.max(mx.abs(ref_i8.astype(mx.float32) - got_i8.astype(mx.float32))))
                    diff_bf = float(mx.max(mx.abs(ref_bf.astype(mx.float32) - got_bf.astype(mx.float32))))
                    self.assertEqual(diff_i8, 0.0, f"i8 b={bits} m={m} k={k} n={n} diff={diff_i8}")
                    self.assertLessEqual(diff_bf, 0.02, f"bf b={bits} m={m} k={k} n={n} diff={diff_bf}")

    def test_nax_swiglu_areg_bk128_exact_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(37)

        for k, n_out in ((1280, 3840), (256, 128)):
            w = (mx.random.normal((2 * n_out, k)) * 0.04).astype(mx.bfloat16)
            bias = (mx.random.normal((2 * n_out,)) * 0.02).astype(mx.bfloat16)
            q8, s8 = cohere_kernels.quantize_sym_int8_per_channel(w)
            q4, s4 = cohere_kernels.quantize_sym_int4_per_channel(w)
            mx.eval(q8, s8, q4, s4, bias)

            for m in (1, 17, 32, 38, 64, 75, 96, 125, 150):
                x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
                xq, xs = cohere_kernels.quantize_activations_row_i8(x.reshape(m, k))
                mx.eval(x, xq, xs)
                for bits, qw, sw in ((8, q8, s8), (4, q4, s4)):
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
                        ref_i8 = cohere_kernels.nax_quant_swiglu(
                            xq, qw, sw, bias, bits=bits, act_i8=True, x_scale=xs, out_shape_prefix=(1, m)
                        )
                        ref_bf = cohere_kernels.nax_quant_swiglu(
                            x, qw, sw, bias, bits=bits, act_i8=False
                        )
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "1"}):
                        got_i8 = cohere_kernels.nax_quant_swiglu(
                            xq, qw, sw, bias, bits=bits, act_i8=True, x_scale=xs, out_shape_prefix=(1, m)
                        )
                        got_bf = cohere_kernels.nax_quant_swiglu(
                            x, qw, sw, bias, bits=bits, act_i8=False
                        )
                    mx.eval(ref_i8, got_i8, ref_bf, got_bf)
                    diff_i8 = float(mx.max(mx.abs(ref_i8.astype(mx.float32) - got_i8.astype(mx.float32))))
                    diff_bf = float(mx.max(mx.abs(ref_bf.astype(mx.float32) - got_bf.astype(mx.float32))))
                    self.assertEqual(diff_i8, 0.0, f"swiglu i8 b={bits} m={m} k={k} n={n_out} diff={diff_i8}")
                    self.assertLessEqual(diff_bf, 0.02, f"swiglu bf b={bits} m={m} k={k} n={n_out} diff={diff_bf}")

    def test_nax_o_proj_splitk_exact_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(41)

        for heads, dh in ((8, 160), (4, 64)):
            d = heads * dh
            w = (mx.random.normal((d, d)) * 0.04).astype(mx.bfloat16)
            bias = (mx.random.normal((d,)) * 0.02).astype(mx.bfloat16)
            q8, s8 = cohere_kernels.quantize_sym_int8_per_channel(w)
            q4, s4 = cohere_kernels.quantize_sym_int4_per_channel(w)
            mx.eval(q8, s8, q4, s4, bias)

            for t in (1, 17, 32, 38, 64, 75, 96, 125, 150, 188, 257):
                y_heads = mx.random.normal((1, heads, t, dh)).astype(mx.bfloat16)
                res = mx.random.normal((1, t, d)).astype(mx.bfloat16)
                mx.eval(y_heads, res)
                for bits, qw, sw in ((8, q8, s8), (4, q4, s4)):
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
                        ref = cohere_kernels.nax_quant_o_proj_from_heads(
                            y_heads, qw, sw, bits=bits, bias=bias, residual=res
                        )
                    with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "1"}):
                        got = cohere_kernels.nax_quant_o_proj_from_heads(
                            y_heads, qw, sw, bits=bits, bias=bias, residual=res
                        )
                    self.assertIsNotNone(ref)
                    self.assertIsNotNone(got)
                    assert ref is not None and got is not None
                    mx.eval(ref, got)
                    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))))
                    self.assertLessEqual(diff, 0.02, f"o_proj_sk b={bits} h={heads} t={t} diff={diff}")

    def test_fused_swiglu_quant_i8_and_split_path_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(53)

        # Test empty + both zero-divergence (3840) and general (512) intermediate widths.
        q0, s0 = cohere_kernels.fused_swiglu_quant_i8(mx.zeros((0, 7680), dtype=mx.bfloat16))
        self.assertEqual(q0.shape, (0, 3840))
        self.assertEqual(s0.shape, (0,))

        for m in (1, 17, 193, 250):
            for inter in (512, 3840):
                gu = (mx.random.normal((m, 2 * inter)) * 1.5).astype(mx.bfloat16)
                mx.eval(gu)
                q_fused, s_fused = cohere_kernels.fused_swiglu_quant_i8(gu)
                g = gu[:, :inter].astype(mx.float32)
                u = gu[:, inter:].astype(mx.float32)
                h_ref = ((g / (1.0 + mx.exp(-g))) * u).astype(mx.bfloat16)
                q_ref, s_ref = cohere_kernels.quantize_activations_row_i8(h_ref)
                mx.eval(q_fused, s_fused, q_ref, s_ref)
                # Dequantized values must match within 1 quant step (tiny exp rounding only).
                deq_fused = q_fused.astype(mx.float32) * s_fused[:, None]
                deq_ref = q_ref.astype(mx.float32) * s_ref[:, None]
                mx.eval(deq_fused, deq_ref)
                self.assertLessEqual(float(mx.max(mx.abs(deq_fused - deq_ref))), 0.05)

        # End-to-end parity of `nax_quant_swiglu_to_i8` vs `nax_quant_swiglu + quant_row_i8`.
        w_gu = (mx.random.normal((7680, 1280)) * 0.03).astype(mx.bfloat16)
        b_gu = (mx.random.normal((7680,)) * 0.02).astype(mx.bfloat16)
        q_gu, s_gu = cohere_kernels.quantize_sym_int8_per_channel(w_gu)
        x = mx.random.normal((193, 1280)).astype(mx.bfloat16)
        xq, xs = cohere_kernels.quantize_activations_row_i8(x)
        mx.eval(q_gu, s_gu, b_gu, xq, xs)

        hq_split, hs_split = cohere_kernels.nax_quant_swiglu_to_i8(
            xq, q_gu, s_gu, b_gu, x_scale=xs
        )
        h_ref = cohere_kernels.nax_quant_swiglu(
            xq, q_gu, s_gu, b_gu, bits=8, act_i8=True, x_scale=xs, out_shape_prefix=(1, 193)
        )
        hq_ref, hs_ref = cohere_kernels.quantize_activations_row_i8(h_ref.reshape(193, 3840))
        mx.eval(hq_split, hs_split, hq_ref, hs_ref)
        deq_split = hq_split.astype(mx.float32) * hs_split[:, None]
        deq_ref = hq_ref.astype(mx.float32) * hs_ref[:, None]
        mx.eval(deq_split, deq_ref)
        self.assertLessEqual(float(mx.max(mx.abs(deq_split - deq_ref))), 0.05)

    def test_nax_flash_attention_dh160_parity(self):
        assert mx is not None and cohere_kernels is not None
        if not cohere_kernels.has_nax_support():
            self.skipTest("requires Apple M5+ NAX support")
        mx.random.seed(61)
        scale = 160.0**-0.5

        # Empty T=0 and fallback checks.
        q0 = mx.zeros((1, 8, 0, 160), dtype=mx.bfloat16)
        y0 = cohere_kernels.nax_flash_attention_dh160(q0, q0, q0, scale=scale)
        self.assertIsNotNone(y0)
        assert y0 is not None
        self.assertEqual(y0.shape, (1, 8, 0, 160))

        q128 = mx.zeros((1, 8, 16, 128), dtype=mx.bfloat16)
        self.assertIsNone(
            cohere_kernels.nax_flash_attention_dh160(q128, q128, q128, scale=128.0**-0.5)
        )
        q16 = mx.zeros((1, 8, 16, 160), dtype=mx.bfloat16)
        self.assertIsNone(
            cohere_kernels.nax_flash_attention_dh160(
                q16, q16, q16, scale=scale, use_metal=False
            )
        )
        with mock.patch.dict(os.environ, {"NEMO_COHERE_KERNEL_OPT": "0"}):
            self.assertIsNone(
                cohere_kernels.nax_flash_attention_dh160(q16, q16, q16, scale=scale)
            )

        # Cover all 4 dispatch tiers (<=64, 65..128, 129..256, >256) and B=2.
        for b, t in (
            (1, 1),
            (1, 15),
            (1, 16),
            (1, 38),
            (1, 64),
            (1, 65),
            (1, 125),
            (1, 128),
            (1, 129),
            (1, 188),
            (1, 256),
            (1, 257),
            (1, 300),
            (2, 37),
        ):
            q = mx.random.normal((b, 8, t, 160)).astype(mx.bfloat16)
            k = mx.random.normal((b, 8, t, 160)).astype(mx.bfloat16)
            v = mx.random.normal((b, 8, t, 160)).astype(mx.bfloat16)
            got = cohere_kernels.nax_flash_attention_dh160(q, k, v, scale=scale)
            self.assertIsNotNone(got)
            assert got is not None
            qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
            ref = (mx.softmax((qf @ kf.swapaxes(-1, -2)) * scale, axis=-1) @ vf).astype(
                mx.bfloat16
            )
            mx.eval(got, ref)
            diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))))
            self.assertLessEqual(diff, 0.016, f"flash_dh160 b={b} t={t} diff={diff}")


if __name__ == "__main__":
    unittest.main()
