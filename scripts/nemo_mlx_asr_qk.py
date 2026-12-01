"""Fuse the pinned Nemotron ASR query/key LayerNorm and partial RoPE.

The math follows MLX v0.32.4 layer_norm.metal and rope.metal.

MIT License

Copyright © 2023–2024 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import ctypes
import struct
from unittest.mock import patch


HEADS = 10
WIDTH = 128
ROTARY = 64
EPSILON = 1e-5

# Width 128 uses two SIMD sums, 32 lanes and eight successive values per lane.
# Preserve the pinned BF16 rounds on both sides of the affine transform.
KERNEL = r"""
    const uint lane = thread_position_in_grid.x;
    const uint query_or_key = thread_position_in_grid.y / 10;
    const uint head = thread_position_in_grid.y % 10;
    const uint row = thread_position_in_grid.z;
    const int64_t source_row = row * packed_strides[1]
        + query_or_key * packed_strides[2] + head * packed_strides[3];
    const int64_t dest_row = (head * threads_per_grid.z + row) * 128;
    const uint column = lane * 8;

    float values[8] = {0};
    if (column < 128) {
        for (int i = 0; i < 8; ++i) {
            values[i] = float(packed[source_row + (column + i) * packed_strides[4]]);
        }
    }
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += values[i];
    }
    sum = simd_sum(sum);
    const float mean = simd_sum(lane == 0 ? sum : 0.0f) / 128.0f;

    float squares = 0;
    for (int i = 0; i < 8; ++i) {
        const float centered = (column < 128 ? values[i] : mean) - mean;
        values[i] = centered;
        squares += centered * centered;
    }
    squares = simd_sum(squares);
    const float variance = simd_sum(lane == 0 ? squares : 0.0f) / 128.0f;
    const float multiplier = metal::precise::rsqrt(variance + as_type<float>(EPS_BITS));

    if (column >= 128) {
        return;
    }

    const device bfloat16_t* weight = query_or_key == 0 ? qw : kw;
    const device bfloat16_t* bias = query_or_key == 0 ? qb : kb;
    device bfloat16_t* dest = query_or_key == 0 ? qo : ko;

    for (int i = 0; i < 8; ++i) {
        const uint at = column + i;
        const bfloat16_t affine = weight[at] * bfloat16_t(values[i] * multiplier) + bias[at];

        if (at < 64) {
            const float value = float(affine);
            const float partner = simd_shuffle_xor(value, 4);
            const float fraction = float(at % 32) / 32.0f;
            const float inv_freq = metal::exp2(-fraction * as_type<float>(LOG_BASE_BITS));
            const float theta = float(row) * inv_freq;
            const float cosine = metal::fast::cos(theta);
            const float sine = metal::fast::sin(theta);
            dest[dest_row + at] = at < 32
                ? bfloat16_t(value * cosine - partner * sine)
                : bfloat16_t(partner * sine + value * cosine);
        } else {
            dest[dest_row + at] = affine;
        }
    }
"""


def with_asr_qk_fusion(stage, uses):
    import mlx.core as mx
    from mlx_audio.vad.models.nemotron_diarization.nemotron_diarization import Attention

    def float_bits(value):
        return struct.unpack("<I", struct.pack("<f", value))[0]

    log2f = ctypes.CDLL(None).log2f
    log2f.argtypes = (ctypes.c_float,)
    log2f.restype = ctypes.c_float
    source = (KERNEL.replace("EPS_BITS", f"0x{float_bits(EPSILON):08x}u")
              .replace("LOG_BASE_BITS", f"0x{float_bits(log2f(10000.0)):08x}u"))
    kernel = mx.fast.metal_kernel(
        name="nemo_qk_norm_partial_rope",
        input_names=["packed", "qw", "qb", "kw", "kb"],
        output_names=["qo", "ko"],
        source=source,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    )
    stock_attention = Attention.__call__

    def attention(layer, inputs, mask):
        rope = layer.rope
        query_norm, key_norm = layer.q_norm, layer.k_norm
        if not (
            inputs.ndim == 3 and inputs.shape[0] == 1 and inputs.shape[1] > 1
            and inputs.shape[2] == HEADS * WIDTH and inputs.dtype == mx.bfloat16
            and layer.n_heads == HEADS and layer.head_dim == WIDTH
            and rope.dims == ROTARY and not rope.traditional and rope.base == 10000.0
            and rope.scale == 1.0
            and all(norm is not None and norm.eps == EPSILON
                    and norm.weight is not None and norm.bias is not None
                    and norm.weight.shape == (WIDTH,) and norm.bias.shape == (WIDTH,)
                    and norm.weight.dtype == norm.bias.dtype == mx.bfloat16
                    for norm in (query_norm, key_norm))
        ):
            return stock_attention(layer, inputs, mask)

        rows = inputs.shape[1]
        packed = layer.w_qkv(inputs).reshape(1, rows, 3, HEADS, WIDTH)
        query, key = kernel(
            inputs=[packed, query_norm.weight, query_norm.bias, key_norm.weight, key_norm.bias],
            output_shapes=[(1, HEADS, rows, WIDTH)] * 2,
            output_dtypes=[mx.bfloat16] * 2,
            grid=(32, 2 * HEADS, rows),
            threadgroup=(32, 4, 1),
        )
        value = packed[:, :, 2].transpose(0, 2, 1, 3)
        attended = mx.fast.scaled_dot_product_attention(query, key, value, scale=WIDTH**-0.5, mask=mask)
        uses[rows] += 1
        return layer.out_proj(attended.transpose(0, 2, 1, 3).reshape(inputs.shape))

    def encode(*inputs):
        with patch.object(Attention, "__call__", attention):
            return stage(*inputs)

    return encode
