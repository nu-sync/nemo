"""Grouped NVFP4 projections for Nemo's full-audio verifier on M5.

A 32-row expert tile with at most 16 live rows uses one row SIMD group. Its
lanes can unpack directly into their matrix registers. Larger tiles share
one dequantized weight block through MLX's ordinary threadgroup loader.

Portions adapted from the MLX Metal kernels.

MIT License

Copyright © 2023 Apple Inc.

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

from functools import cache
from hashlib import sha256
from pathlib import Path
import re

import mlx.core as mx


# MLX v0.32.4 (36969c0), Copyright © Apple Inc., MIT license. The NAX fragment
# and FP4 conversions come from the installed MLX headers. Verify the source
# before combining our register loader with this specific grouped kernel.
_FRAGMENTS = (
    "steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h",
    "steel/gemm/nax.h", "fp4.h", "fp8.h",
)
_GROUPED = "fp_quantized_nax.h"
# utils.h supplies schedule_row_tile through MLX's built-in JIT preamble.
_SOURCE_SHA256 = "5b3280021d18366f136385befc5d6b765842e5606e8ede8a44589f1b217e8f2e"

# Use the same fragment coordinates, BF16 weights and K accumulation order
# as the ordinary Btile.load from threadgroup memory.
_REGISTER_TILE = """
  if (tgp_bm <= 16) {
    if (sg_active) {
      const short2 lane = BaseNAXFrag::get_coord();
      const float inv_scale_enc = global_scale[group] / (F8E4M3_MAX * F4E2M1_MAX);
      const device uint8_t* expert_w = wl + group * stride_w;
      const device uint8_t* expert_scales = scales + group * stride_s;
      dispatch_bool(rows_in_bounds, [&](auto kAlignedM) {
        for (int k0 = 0; k0 < K; k0 += SK) {
          NAXTile<T, TM, TK> Atile;
          NAXTile<Wtype, BR, BC> Btile;
          if constexpr (kAlignedM.value) {
            Atile.load(xn + k0, K);
          } else {
            Atile.load_safe(xn + k0, K, short2(SK, sgp_sm));
          }

          STEEL_PRAGMA_UNROLL
          for (short r = 0; r < BR; ++r) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < BC; ++c) {
              const int weight_k = k0 + c * 16 + lane.x;
              thread auto& frag = Btile.frag_at(r, c);
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; ++h) {
                const int weight_n = tn + r * 16 + lane.y + h * 8;
                const device uint8_t* bytes = expert_w + weight_n * K_w + weight_k / 2;
                const ushort packed = *reinterpret_cast<const device ushort*>(bytes);
                const uint8_t s = expert_scales[weight_n * K_g + weight_k / group_size];
                const float scale = float(dequantize_scale<Wtype, group_size>(s)) * inv_scale_enc;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) {
                  const uint8_t nibble = uint8_t((packed >> (4 * j)) & 15);
                  frag[h * 4 + j] = static_cast<Wtype>(scale * Dequantize<4, float>{}(nibble));
                }
              }
            }
          }
          tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{},
                          Btile, metal::bool_constant<true>{});
        }
      });
      if (sgp_sm == SM) {
        Dtile.store(y + tm * N + tn, N);
      } else {
        Dtile.store_slice(y + tm * N + tn, N, short2(0, 0), short2(SN, sgp_sm));
      }
    }
  } else {
"""


@cache
def projection_source(fixed_shape=None):
    root = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels"
    try:
        files = {name: (root / name).read_bytes() for name in (*_FRAGMENTS, _GROUPED, "utils.h")}
    except OSError as error:
        raise RuntimeError(f"Cannot read the MLX Metal projection headers: {error}") from error
    if sha256(b"".join(files.values())).hexdigest() != _SOURCE_SHA256:
        raise RuntimeError("The MLX Metal projection headers differ from the verified 0.32.4 sources")

    # Include dependencies in declaration order; Metal resolves its own system headers.
    fragments = "\n".join(files[name].decode() for name in _FRAGMENTS)
    header = re.sub(r'^#(?:include "[^"]+"|pragma once)$', "", fragments, flags=re.MULTILINE)
    grouped = files[_GROUPED].decode()
    loader_start = grouped.index("using namespace metal;")
    loader_end = grouped.index("using namespace mlx::steel;") + len("using namespace mlx::steel;")
    header += "\n" + grouped[loader_start:loader_end] + "\n"

    # The pinned grouped kernel is the last definition in this header. Keep its
    # scheduler, tail stores and dense-tile arithmetic in the compiled function.
    signature = grouped.index("[[kernel]] void fp_gather_qmm_rhs_nax(")
    start = grouped.index("]]) {", signature) + len("]]) {")
    body = grouped[start:].rstrip().removesuffix("}")
    swap = body.index("  // Prepare threadgroup loading operations")
    body = body[:swap] + _REGISTER_TILE + body[swap:] + "\n}"
    name = "nemo_grouped_nvfp4_registers"
    dimensions = "int K = x_shape[2], N = w_shape[1], num_groups = w_shape[0];"
    if fixed_shape is not None:
        experts, inputs, outputs = fixed_shape
        name += f"_{experts}_{inputs}_{outputs}"
        dimensions = f"constexpr int K = {inputs}, N = {outputs}, num_groups = {experts};"
    preamble = f"""
        using T = bfloat;
        using Wtype = bfloat;
        constexpr bool align_N = true, align_K = true, has_global_scale = true;
        constexpr bool transpose = true;
        constexpr int group_size = 16, bits = 4;
        int M = x_shape[0];
        {dimensions}
        uint3 tid = threadgroup_position_in_grid;
        uint simd_group_id = simdgroup_index_in_threadgroup;
        uint simd_lane_id = thread_index_in_simdgroup;
    """
    return name, header, preamble + body


@cache
def _projection_kernel(fixed_shape=None):
    name, header, source = projection_source(fixed_shape)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "w", "scales", "global_scale", "offsets"],
        output_names=["y"], header=header, source=source,
    )


@cache
def _offset_kernel():
    # Lower bound from MLX's gather_mm_offsets.metal, shared between both projections.
    return mx.fast.metal_kernel(
        name="nemo_expert_offsets", input_names=["ids"], output_names=["starts"],
        source="""
            uint expert = thread_position_in_grid.x;
            int lo = 0, hi = ids_shape[0];
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (ids[mid] < expert) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            starts[expert] = lo;
        """,
    )


def offsets(sorted_ids, experts):
    return _offset_kernel()(
        inputs=[sorted_ids.reshape(-1).astype(mx.uint32)], grid=(experts, 1, 1),
        threadgroup=(min(128, experts), 1, 1), output_shapes=[(experts,)], output_dtypes=[mx.int32],
    )[0]


def _multiply(x, weight, scales, factor, starts, *, specialize=False):
    experts, width, _ = weight.shape
    rows = x.shape[0]
    # MLX bounds the number of 32-row tiles without synchronizing on router counts.
    row_tiles = min(rows, (rows + 31) // 32 + experts - 1)
    fixed_shape = (experts, x.shape[-1], width) if specialize else None
    return _projection_kernel(fixed_shape)(
        inputs=[x, weight, scales, factor, starts],
        template=[("BM", 32), ("BN", 64), ("BK", 64), ("WM", 2), ("WN", 2)],
        grid=(width // 64 * 32, row_tiles * 2, 2), threadgroup=(32, 2, 2),
        output_shapes=[(rows, 1, width)], output_dtypes=[mx.bfloat16],
    )[0]


def project(layer, grouped, starts):
    """Apply one aligned ScaledQuantizedSwitchLinear to its sorted BF16 rows."""
    scale = layer.global_scale.astype(mx.float32)
    factor = 2688.0 / scale if layer._scale_name == "weight_global_scale" else 2688.0 * scale
    factor = mx.broadcast_to(factor.reshape(-1), (layer.num_experts,))
    return _multiply(grouped, layer.weight, layer.scales, factor, starts)


def prepare():
    """Compile both kernels and check one staged and one register-loaded expert."""
    # MLX passes inputs with <8 elements in constant memory. Use device arrays
    # for every operand so this compiles the same kernels as the real model.
    ids = mx.array([0] * 17 + [1], dtype=mx.uint32)
    starts = offsets(ids, 8)
    x = mx.ones((18, 1, 64), dtype=mx.bfloat16)
    weight = mx.full((8, 64, 8), 0x22222222, dtype=mx.uint32)  # eight FP4 ones
    scales = mx.full((8, 64, 4), 0x38, dtype=mx.uint8)  # FP8 one
    factors = mx.arange(1, 9, dtype=mx.float32) * 2688.0
    projected = _multiply(x, weight, scales, factors, starts)
    expected = (64 * (ids + 1)).astype(mx.bfloat16).reshape(18, 1, 1)
    if not mx.all(projected == expected).item():
        raise RuntimeError("The MLX register projection failed its startup check")


def standalone_source(inputs, width):
    _, header, body = projection_source((128, inputs, width))
    includes = Path(mx.__file__).parent / "include"
    utils = (includes / "mlx/backend/metal/kernels/utils.h").read_text()
    scheduler = utils[utils.index("template <int BM>\nMETAL_FUNC bool schedule_row_tile"):]
    return ("#include <metal_stdlib>\nusing namespace metal;\ntypedef half float16_t; typedef bfloat bfloat16_t;\n" + header + scheduler + """
kernel void project(device const bfloat *x, device const uint *w, device const uchar *scales,
                    device const float *global_scale, device const int *offsets, device bfloat *y,
                    constant int *x_shape, uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
    constexpr int BM=32, BN=64, BK=64, WM=2, WN=2;
""" + body + "\n}\n")
