# Copyright (c) 2026 Nemo contributors.
# Licensed under the Apache License, Version 2.0.
"""Custom Metal & Apple M5 NAX (Metal 4 MPP) kernels for Cohere Transcribe 2 encoder.

Provides two layers of acceleration with clean automatic fallbacks:
1. Universal Apple Silicon Metal kernels (M1–M5+):
   - `fused_glu_dwconv1d_bn_silu`: Fuses GLU gating, sequence-length masking,
     depthwise Conv1d (kernel=9, pad=4), folded FP32 BatchNorm, and SiLU into one
     threadgroup-tiled kernel (~4–11x faster than stock grouped `mx.conv1d`).
   - `fused_qkv_norm_rope`: Fuses QKV splitting, per-head Q/K RMSNorm,
     `[B, T, H, Dh] -> [B, H, T, Dh]` transposition, and non-traditional RoPE into
     one zero-barrier simdgroup kernel.
2. Apple M5+ Neural Accelerator (`mpp::tensor_ops::matmul2d`) quantized GEMMs:
   - Hardware-native `bfloat x int8_t -> float` (per-channel symmetric W8A16)
   - Hardware-native `bfloat x metal::int4b_format -> float` (per-channel & group-64 W4A16)
   - Hardware-native `int8_t x int8_t -> int32_t` (per-channel W8A8)
   - Fused bias addition, fused residual addition (`x + y` and `x + 0.5 * y`),
     and fused SwiGLU (`silu(gate) * up`) directly inside the NAX register epilogue.
   - Automatically detects M5+ NAX capability and falls back cleanly to standard
     BF16 MLX operations on M1–M4 Macs or CPU devices.
"""

from __future__ import annotations

from functools import lru_cache
import os
import re

import mlx.core as mx
import mlx.nn as nn

SUPPORTED_ENCODER_QUANT_MODES: tuple[str, ...] = (
    "auto",
    "bf16",
    "w8",
    "w8a8",
    "mixed",
    "mixed_a8",
    "w4",
    "w4_g64",
)

_MPP_HEADER = """
#include <metal_stdlib>
#include <metal_numeric>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

_NAX_SUPPORT_CACHE: bool | None = None
_METAL_AVAIL_CACHE: bool | None = None
_MASK_0F_U8: mx.array | None = None
_SHIFT_4_U8: mx.array | None = None


def metal_kernels_disabled() -> bool:
    """Return True if custom Metal kernels are explicitly disabled via env."""
    return os.environ.get("NEMO_COHERE_DISABLE_METAL_KERNELS", "0").strip() == "1"


def kernel_opt_enabled() -> bool:
    """Return True when optimized NAX kernel schedules are enabled (default on).

    Set `NEMO_COHERE_KERNEL_OPT=0` to revert cleanly to the baseline tile/kernel
    schedules for A/B benchmarking or ablation.
    """
    return os.environ.get("NEMO_COHERE_KERNEL_OPT", "1").strip() != "0"


def has_metal_support() -> bool:
    """Return True when MLX Metal backend is available and custom kernels are enabled."""
    global _METAL_AVAIL_CACHE
    if metal_kernels_disabled():
        return False
    if _METAL_AVAIL_CACHE is None:
        try:
            _METAL_AVAIL_CACHE = bool(mx.metal.is_available())
        except Exception:
            _METAL_AVAIL_CACHE = False
    return _METAL_AVAIL_CACHE


def _gpu_generation_from_arch(arch: str) -> int:
    match = re.search(r"applegpu_g(\d+)", arch or "")
    return int(match.group(1)) if match else 0


def _probe_nax_hardware() -> bool:
    """Verify at runtime that Metal 4 MPP `int8_t` + `int4b_format` matmul2d compiles & runs."""
    probe_src = """
using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
metal::tensor<device bfloat, extents_t, metal::tensor_inline> tA((device bfloat*)A, extents_t(64, 16), strides_t{1, 64});
metal::tensor<device metal::int4b_format, extents_t, metal::tensor_inline> tB4((device uchar*)B4, extents_t(64, 16), strides_t{1, 64});
metal::tensor<device int8_t, extents_t, metal::tensor_inline> tB8((device int8_t*)B8, extents_t(64, 16), strides_t{1, 64});
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 16, 64, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto D4 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB4), float>();
auto D8 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB8), float>();
op.run(tA, tB4, D4);
op.run(tA, tB8, D8);
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB4), float>();
for (uint16_t i = 0; i < D4.get_capacity(); i++) {
    Dout[i] = D4[i] + D8[i];
}
metal::tensor<device float, extents_t, metal::tensor_inline> tY(Y, extents_t(16, 16), strides_t{1, 16});
Dout.store(tY);
"""
    try:
        kern = mx.fast.metal_kernel(
            name="cohere_nax_probe",
            input_names=["A", "B4", "B8"],
            output_names=["Y"],
            source=probe_src,
            header=_MPP_HEADER,
        )
        a = mx.zeros((16, 64), dtype=mx.bfloat16)
        b4 = mx.zeros((16, 32), dtype=mx.uint8)
        b8 = mx.zeros((16, 64), dtype=mx.int8)
        y = kern(
            inputs=[a, b4, b8],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(16, 16)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(y)
        return True
    except Exception:
        return False


def has_nax_support() -> bool:
    """Return True when Apple M5+ NAX (Metal 4 MPP quantized matmul2d) is supported."""
    global _NAX_SUPPORT_CACHE
    if metal_kernels_disabled():
        return False
    if _NAX_SUPPORT_CACHE is not None:
        return _NAX_SUPPORT_CACHE
    if not has_metal_support():
        _NAX_SUPPORT_CACHE = False
        return False
    try:
        info = mx.device_info()
        gen = _gpu_generation_from_arch(str(info.get("architecture", "")))
        if gen < 17:
            _NAX_SUPPORT_CACHE = False
            return False
    except Exception:
        _NAX_SUPPORT_CACHE = False
        return False
    _NAX_SUPPORT_CACHE = _probe_nax_hardware()
    return _NAX_SUPPORT_CACHE


def has_metal4_nax() -> bool:
    """Cached Metal 4 MPP NAX capability probe shared across encoder and decoder."""
    return has_nax_support()


def resolve_encoder_quant(value: str | None = None) -> str:
    """Resolve and validate the configured encoder quantization mode.

    Reads `NEMO_COHERE_ENCODER_QUANT` when `value` is None. Defaults to `"auto"`,
    which selects `"w8a8"` (hardware-native M5 NAX `int8 x int8` with fused
    RMSNorm->int8 on big-N projections and `bfloat x int8` on small-N projections)
    when NAX is available, and falls back to `"bf16"` on non-NAX Macs.
    """
    raw = os.environ.get("NEMO_COHERE_ENCODER_QUANT", "auto") if value is None else value
    mode = raw.strip().lower() or "auto"
    if mode in ("none", "off", "0"):
        mode = "bf16"
    if mode not in SUPPORTED_ENCODER_QUANT_MODES:
        raise ValueError(
            f"Unsupported NEMO_COHERE_ENCODER_QUANT={raw!r}; "
            f"expected one of {SUPPORTED_ENCODER_QUANT_MODES}"
        )
    if mode == "auto":
        return "w8a8" if has_nax_support() else "bf16"
    if mode != "bf16" and not has_nax_support():
        return "bf16"
    return mode


# ---------------------------------------------------------------------------
# 1. Universal Apple Silicon Fused Non-GEMM Metal Kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _get_glu_dwconv1d_bn_silu_kernel(kernel_size: int = 9):
    if kernel_size != 9:
        raise ValueError(f"Only kernel_size=9 is supported, got {kernel_size}")
    source = """
constexpr int TILE_T = 32;
constexpr int TILE_C = 32;
constexpr int HALF_K = 4;

const int T = AB_shape[1];
const int D = BN_SCALE_shape[0];

const int c_tile = threadgroup_position_in_grid.x;
const int t_tile = threadgroup_position_in_grid.y;
const int b_idx  = threadgroup_position_in_grid.z;

const int cx = thread_position_in_threadgroup.x;
const int ty = thread_position_in_threadgroup.y;

const int c = c_tile * TILE_C + cx;
const int t0 = t_tile * TILE_T;
const int vlen = LENGTHS[b_idx];

threadgroup bfloat glu_buf[TILE_T + 8][TILE_C];

const int64_t ab_batch = int64_t(b_idx) * T * (2 * D);
for (int r = ty; r < TILE_T + 8; r += 4) {
    int t = t0 + r - HALF_K;
    bfloat g = bfloat(0.0f);
    if (t >= 0 && t < vlen && t < T) {
        int64_t base = ab_batch + int64_t(t) * (2 * D) + c;
        float a = float(AB[base]);
        float bv = float(AB[base + D]);
        g = static_cast<bfloat>(a * (1.0f / (1.0f + metal::exp(-bv))));
    }
    glu_buf[r][cx] = g;
}

threadgroup_barrier(mem_flags::mem_threadgroup);

float w0 = float(DW_W[0 * D + c]);
float w1 = float(DW_W[1 * D + c]);
float w2 = float(DW_W[2 * D + c]);
float w3 = float(DW_W[3 * D + c]);
float w4 = float(DW_W[4 * D + c]);
float w5 = float(DW_W[5 * D + c]);
float w6 = float(DW_W[6 * D + c]);
float w7 = float(DW_W[7 * D + c]);
float w8 = float(DW_W[8 * D + c]);
float sc = BN_SCALE[c];
float bi = BN_BIAS[c];

const int64_t out_batch = int64_t(b_idx) * T * D;
for (int r = ty; r < TILE_T; r += 4) {
    int t = t0 + r;
    if (t < T) {
        float acc = float(glu_buf[r + 0][cx]) * w0
                  + float(glu_buf[r + 1][cx]) * w1
                  + float(glu_buf[r + 2][cx]) * w2
                  + float(glu_buf[r + 3][cx]) * w3
                  + float(glu_buf[r + 4][cx]) * w4
                  + float(glu_buf[r + 5][cx]) * w5
                  + float(glu_buf[r + 6][cx]) * w6
                  + float(glu_buf[r + 7][cx]) * w7
                  + float(glu_buf[r + 8][cx]) * w8;
        float conv_bf = float(static_cast<bfloat>(acc));
        float bn_bf = float(static_cast<bfloat>(fma(conv_bf, sc, bi)));
        float out_v = bn_bf / (1.0f + metal::exp(-bn_bf));
        OUT[out_batch + int64_t(t) * D + c] = static_cast<bfloat>(out_v);
    }
}
"""
    return mx.fast.metal_kernel(
        name="cohere_fused_glu_dwconv1d_k9_bn_silu",
        input_names=["AB", "DW_W", "BN_SCALE", "BN_BIAS", "LENGTHS"],
        output_names=["OUT"],
        source=source,
    )


def fused_glu_dwconv1d_bn_silu(
    ab: mx.array,
    dw_w_kd: mx.array,
    bn_scale: mx.array,
    bn_bias: mx.array,
    lengths: mx.array,
    *,
    use_metal: bool | None = None,
) -> mx.array | None:
    """Run fused Metal GLU + length-mask + DWConv1d(k=9, pad=4) + BN + SiLU.

    Returns None when Metal is unavailable or shapes/dtypes don't match the fast path,
    allowing the caller to fall back cleanly to stock MLX ops.
    """
    b, t, two_d = ab.shape
    d = two_d >> 1
    if use_metal is None:
        use_metal = has_metal_support()
    if (
        not use_metal
        or ab.dtype != mx.bfloat16
        or dw_w_kd.shape != (9, d)
        or (d & 31) != 0
        or t == 0
    ):
        return None
    kern = _get_glu_dwconv1d_bn_silu_kernel(9)
    return kern(
        inputs=[ab, dw_w_kd, bn_scale, bn_bias, lengths],
        grid=((d >> 5) * 32, ((t + 31) >> 5) * 4, b),
        threadgroup=(32, 4, 1),
        output_shapes=[(b, t, d)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(maxsize=16)
def _get_qkv_norm_rope_kernel_scalar(head_dim: int, eps_bits: float):
    half_d = head_dim // 2
    iters = (half_d + 31) // 32
    source = f"""
constexpr int DH = {head_dim};
constexpr int HALF_D = {half_d};
constexpr int ITERS = {iters};
constexpr float EPS = {eps_bits!r}f;

const int T = QKV_shape[1];
const int D_TOTAL = QKV_shape[2] / 3;
const int H = D_TOTAL / DH;

const int t = threadgroup_position_in_grid.x;
const int h = threadgroup_position_in_grid.y;
const int b = threadgroup_position_in_grid.z;
const int lane = thread_index_in_simdgroup;

const int64_t row_base = (int64_t(b) * T + t) * (3 * D_TOTAL) + h * DH;
const device bfloat* q_in = QKV + row_base;
const device bfloat* k_in = q_in + D_TOTAL;
const device bfloat* v_in = k_in + D_TOTAL;

const int64_t out_off = ((int64_t(b) * H + h) * T + t) * DH;
device bfloat* q_out = Q_OUT + out_off;
device bfloat* k_out = K_OUT + out_off;
device bfloat* v_out = V_OUT + out_off;

float q0[ITERS], q1[ITERS], k0[ITERS], k1[ITERS];
float q_sq = 0.0f;
float k_sq = 0.0f;

#pragma unroll
for (int p = 0; p < ITERS; ++p) {{
    int i = lane + p * 32;
    if (i < HALF_D) {{
        float a0 = float(q_in[i]);
        float a1 = float(q_in[i + HALF_D]);
        q0[p] = a0;
        q1[p] = a1;
        q_sq = fma(a0, a0, fma(a1, a1, q_sq));

        float b0 = float(k_in[i]);
        float b1 = float(k_in[i + HALF_D]);
        k0[p] = b0;
        k1[p] = b1;
        k_sq = fma(b0, b0, fma(b1, b1, k_sq));

        v_out[i] = v_in[i];
        v_out[i + HALF_D] = v_in[i + HALF_D];
    }}
}}

float q_rstd = metal::rsqrt(simd_sum(q_sq) * (1.0f / float(DH)) + EPS);
float k_rstd = metal::rsqrt(simd_sum(k_sq) * (1.0f / float(DH)) + EPS);
float pos = float(t + OFFSET[0]);

#pragma unroll
for (int p = 0; p < ITERS; ++p) {{
    int i = lane + p * 32;
    if (i < HALF_D) {{
        float angle = pos * INV_FREQ[i];
        float c_ang;
        float s_ang = metal::sincos(angle, c_ang);

        float qn0 = float(static_cast<bfloat>(q0[p] * q_rstd * float(Q_NORM_W[i])));
        float qn1 = float(static_cast<bfloat>(q1[p] * q_rstd * float(Q_NORM_W[i + HALF_D])));
        q_out[i]          = static_cast<bfloat>(qn0 * c_ang - qn1 * s_ang);
        q_out[i + HALF_D] = static_cast<bfloat>(qn0 * s_ang + qn1 * c_ang);

        float kn0 = float(static_cast<bfloat>(k0[p] * k_rstd * float(K_NORM_W[i])));
        float kn1 = float(static_cast<bfloat>(k1[p] * k_rstd * float(K_NORM_W[i + HALF_D])));
        k_out[i]          = static_cast<bfloat>(kn0 * c_ang - kn1 * s_ang);
        k_out[i + HALF_D] = static_cast<bfloat>(kn0 * s_ang + kn1 * c_ang);
    }}
}}
"""
    return mx.fast.metal_kernel(
        name=f"cohere_fused_qkv_norm_rope_scalar_d{head_dim}",
        input_names=["QKV", "Q_NORM_W", "K_NORM_W", "INV_FREQ", "OFFSET"],
        output_names=["Q_OUT", "K_OUT", "V_OUT"],
        source=source,
    )


@lru_cache(maxsize=16)
def _get_qkv_norm_rope_kernel_vec(heads: int, head_dim: int, eps_bits: float):
    """Multi-simdgroup vectorized QKV split + RMSNorm + RoPE + transpose (1 TG/token).

    Packs all `heads` into a single threadgroup (`heads * 32` threads), shares the
    `sincos` table across all heads in threadgroup SRAM (8x fewer transcendentals),
    and uses `bfloat4` vectorized loads/stores for Q, K, and V.
    """
    half_d = head_dim // 2
    half_d4 = half_d // 4
    dh4 = head_dim // 4
    iters4 = (half_d4 + 31) // 32
    tg_size = heads * 32
    source = f"""
constexpr int H = {heads};
constexpr int DH = {head_dim};
constexpr int HALF_D = {half_d};
constexpr int HALF_D4 = {half_d4};
constexpr int DH4 = {dh4};
constexpr int ITERS4 = {iters4};
constexpr int TG_SIZE = {tg_size};
constexpr float EPS = {eps_bits!r}f;

const int T = QKV_shape[1];
const int D_TOTAL = H * DH;

const int t = threadgroup_position_in_grid.x;
const int b = threadgroup_position_in_grid.y;
const int tid = thread_position_in_threadgroup.x;
const int h = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;

threadgroup float cos_tg[HALF_D];
threadgroup float sin_tg[HALF_D];

const float pos = float(t + OFFSET[0]);
for (int i = tid; i < HALF_D; i += TG_SIZE) {{
    float c_ang;
    float s_ang = metal::sincos(pos * INV_FREQ[i], c_ang);
    cos_tg[i] = c_ang;
    sin_tg[i] = s_ang;
}}

const int64_t row_base = (int64_t(b) * T + t) * (3 * D_TOTAL) + h * DH;
const device bfloat4* q_in0 = reinterpret_cast<const device bfloat4*>(QKV + row_base);
const device bfloat4* q_in1 = reinterpret_cast<const device bfloat4*>(QKV + row_base + HALF_D);
const device bfloat4* k_in0 = reinterpret_cast<const device bfloat4*>(QKV + row_base + D_TOTAL);
const device bfloat4* k_in1 = reinterpret_cast<const device bfloat4*>(QKV + row_base + D_TOTAL + HALF_D);
const device bfloat4* v_in4 = reinterpret_cast<const device bfloat4*>(QKV + row_base + 2 * D_TOTAL);

const int64_t out_off = ((int64_t(b) * H + h) * T + t) * DH;
device bfloat4* q_out0 = reinterpret_cast<device bfloat4*>(Q_OUT + out_off);
device bfloat4* q_out1 = reinterpret_cast<device bfloat4*>(Q_OUT + out_off + HALF_D);
device bfloat4* k_out0 = reinterpret_cast<device bfloat4*>(K_OUT + out_off);
device bfloat4* k_out1 = reinterpret_cast<device bfloat4*>(K_OUT + out_off + HALF_D);
device bfloat4* v_out4 = reinterpret_cast<device bfloat4*>(V_OUT + out_off);

// Vectorized V copy while sincos populates TG memory.
#pragma unroll
for (int i4 = lane; i4 < DH4; i4 += 32) {{
    v_out4[i4] = v_in4[i4];
}}

float4 q0[ITERS4], q1[ITERS4], k0[ITERS4], k1[ITERS4];
float q_sq = 0.0f;
float k_sq = 0.0f;

#pragma unroll
for (int p = 0; p < ITERS4; ++p) {{
    int i4 = lane + p * 32;
    if (i4 < HALF_D4) {{
        float4 a0 = float4(q_in0[i4]);
        float4 a1 = float4(q_in1[i4]);
        q0[p] = a0;
        q1[p] = a1;
        q_sq += dot(a0, a0) + dot(a1, a1);

        float4 b0 = float4(k_in0[i4]);
        float4 b1 = float4(k_in1[i4]);
        k0[p] = b0;
        k1[p] = b1;
        k_sq += dot(b0, b0) + dot(b1, b1);
    }}
}}

float q_rstd = metal::rsqrt(simd_sum(q_sq) * (1.0f / float(DH)) + EPS);
float k_rstd = metal::rsqrt(simd_sum(k_sq) * (1.0f / float(DH)) + EPS);

threadgroup_barrier(mem_flags::mem_threadgroup);

const device bfloat4* qw0 = reinterpret_cast<const device bfloat4*>(Q_NORM_W);
const device bfloat4* qw1 = reinterpret_cast<const device bfloat4*>(Q_NORM_W + HALF_D);
const device bfloat4* kw0 = reinterpret_cast<const device bfloat4*>(K_NORM_W);
const device bfloat4* kw1 = reinterpret_cast<const device bfloat4*>(K_NORM_W + HALF_D);

#pragma unroll
for (int p = 0; p < ITERS4; ++p) {{
    int i4 = lane + p * 32;
    if (i4 < HALF_D4) {{
        int i = i4 << 2;
        float4 c_v = float4(cos_tg[i], cos_tg[i + 1], cos_tg[i + 2], cos_tg[i + 3]);
        float4 s_v = float4(sin_tg[i], sin_tg[i + 1], sin_tg[i + 2], sin_tg[i + 3]);

        float4 qn0 = float4(static_cast<bfloat4>(q0[p] * q_rstd * float4(qw0[i4])));
        float4 qn1 = float4(static_cast<bfloat4>(q1[p] * q_rstd * float4(qw1[i4])));
        q_out0[i4] = static_cast<bfloat4>(qn0 * c_v - qn1 * s_v);
        q_out1[i4] = static_cast<bfloat4>(qn0 * s_v + qn1 * c_v);

        float4 kn0 = float4(static_cast<bfloat4>(k0[p] * k_rstd * float4(kw0[i4])));
        float4 kn1 = float4(static_cast<bfloat4>(k1[p] * k_rstd * float4(kw1[i4])));
        k_out0[i4] = static_cast<bfloat4>(kn0 * c_v - kn1 * s_v);
        k_out1[i4] = static_cast<bfloat4>(kn0 * s_v + kn1 * c_v);
    }}
}}
"""
    return mx.fast.metal_kernel(
        name=f"cohere_fused_qkv_norm_rope_vec_h{heads}_d{head_dim}",
        input_names=["QKV", "Q_NORM_W", "K_NORM_W", "INV_FREQ", "OFFSET"],
        output_names=["Q_OUT", "K_OUT", "V_OUT"],
        source=source,
    )


_ZERO_OFFSET_I32: mx.array | None = None


def _zero_offset_i32() -> mx.array:
    global _ZERO_OFFSET_I32
    if _ZERO_OFFSET_I32 is None:
        _ZERO_OFFSET_I32 = mx.zeros((1,), dtype=mx.int32)
        mx.eval(_ZERO_OFFSET_I32)
    return _ZERO_OFFSET_I32


def fused_qkv_norm_rope(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    inv_freq: mx.array,
    *,
    heads: int,
    head_dim: int,
    eps: float,
    rope_offset: int = 0,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Fused QKV split + Q/K RMSNorm + transpose `[B, H, T, Dh]` + RoPE."""
    b, t, total = qkv.shape
    if use_metal is None:
        use_metal = has_metal_support()
    if (
        not use_metal
        or qkv.dtype != mx.bfloat16
        or (head_dim & 1) != 0
        or total != 3 * heads * head_dim
        or t == 0
    ):
        return None
    offset_arr = (
        _zero_offset_i32()
        if rope_offset == 0
        else mx.array([rope_offset], dtype=mx.int32)
    )
    if heads <= 16 and (head_dim & 7) == 0:
        kern = _get_qkv_norm_rope_kernel_vec(heads, head_dim, float(eps))
        tg = heads * 32
        q, k, v = kern(
            inputs=[qkv, q_norm_w, k_norm_w, inv_freq, offset_arr],
            grid=(t * tg, b, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(b, heads, t, head_dim)] * 3,
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )
        return q, k, v
    kern = _get_qkv_norm_rope_kernel_scalar(head_dim, float(eps))
    q, k, v = kern(
        inputs=[qkv, q_norm_w, k_norm_w, inv_freq, offset_arr],
        grid=(t * 32, heads, b),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, heads, t, head_dim)] * 3,
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return q, k, v


@lru_cache(maxsize=8)
def _get_rms_norm_quant_i8_kernel(d_model: int, eps_bits: float):
    """Single-pass vectorized RMSNorm + per-row dynamic symmetric INT8 quantization."""
    if d_model % 4 == 0:
        d4 = d_model // 4
        # Exact 5-simdgroup divisor (160 threads, 2 bfloat4/thr, 0 branch divergence) for D=1280.
        n_sgs = 5 if (d4 % 160 == 0) else 4
        tg = n_sgs * 32
        iters4 = (d4 + tg - 1) // tg
        sg_sum_expr = " + ".join(f"sg_sq[{i}]" for i in range(n_sgs))
        sg_max_expr = "sg_max[0]"
        for i in range(1, n_sgs):
            sg_max_expr = f"max({sg_max_expr}, sg_max[{i}])"
        exact_div = (d4 % tg) == 0
        guard_open = "" if exact_div else "if (idx < D4) {"
        guard_close = "" if exact_div else "}"
        source = f"""
constexpr int D = {d_model};
constexpr int D4 = {d4};
constexpr int TG = {tg};
constexpr int ITERS4 = {iters4};
constexpr float EPS = {eps_bits!r}f;

const int row = threadgroup_position_in_grid.x;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;

const device bfloat4* xr4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * D);
const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(W);
device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * D);

float4 vals[ITERS4];
float local_sq = 0.0f;
#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * TG;
    {guard_open}
        float4 v = float4(xr4[idx]);
        vals[j] = v;
        local_sq += dot(v, v);
    {guard_close}
}}
local_sq = simd_sum(local_sq);
threadgroup float sg_sq[{n_sgs}];
threadgroup float sg_max[{n_sgs}];
if (lane == 0) sg_sq[sg] = local_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float sum_sq = {sg_sum_expr};
float rstd = metal::rsqrt(sum_sq * (1.0f / float(D)) + EPS);

float local_max = 0.0f;
#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * TG;
    {guard_open}
        float4 nv = float4(static_cast<bfloat4>(vals[j] * rstd * float4(w4[idx])));
        vals[j] = nv;
        float4 av = fabs(nv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    {guard_close}
}}
local_max = simd_max(local_max);
if (lane == 0) sg_max[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = {sg_max_expr};
float sc = max(rmax / 127.0f, 1e-8f);
float inv_sc = 1.0f / sc;
if (tid == 0) S[row] = sc;

#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * TG;
    {guard_open}
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(
            static_cast<int8_t>(qf.x),
            static_cast<int8_t>(qf.y),
            static_cast<int8_t>(qf.z),
            static_cast<int8_t>(qf.w)
        );
    {guard_close}
}}
"""
        return (
            mx.fast.metal_kernel(
                name=f"cohere_fused_rmsnorm_i8_vec_d{d_model}",
                input_names=["X", "W"],
                output_names=["Q", "S"],
                source=source,
            ),
            tg,
        )

    elems_per_thr = (d_model + 127) // 128
    source = f"""
constexpr int D = {d_model};
constexpr int EPT = {elems_per_thr};
constexpr float EPS = {eps_bits!r}f;

const int row = threadgroup_position_in_grid.x;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;

const device bfloat* xr = X + int64_t(row) * D;
device int8_t* qr = Q + int64_t(row) * D;

float vals[EPT];
float local_sq = 0.0f;
#pragma unroll
for (int j = 0; j < EPT; ++j) {{
    int idx = tid + j * 128;
    float v = (idx < D) ? float(xr[idx]) : 0.0f;
    vals[j] = v;
    local_sq = fma(v, v, local_sq);
}}
local_sq = simd_sum(local_sq);
threadgroup float sg_sq[4];
threadgroup float sg_max[4];
if (lane == 0) sg_sq[sg] = local_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float sum_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
float rstd = metal::rsqrt(sum_sq * (1.0f / float(D)) + EPS);

float local_max = 0.0f;
#pragma unroll
for (int j = 0; j < EPT; ++j) {{
    int idx = tid + j * 128;
    if (idx < D) {{
        float nv = float(static_cast<bfloat>(vals[j] * rstd * float(W[idx])));
        vals[j] = nv;
        local_max = max(local_max, fabs(nv));
    }}
}}
local_max = simd_max(local_max);
if (lane == 0) sg_max[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
float sc = max(rmax / 127.0f, 1e-8f);
float inv_sc = 1.0f / sc;
if (tid == 0) S[row] = sc;

#pragma unroll
for (int j = 0; j < EPT; ++j) {{
    int idx = tid + j * 128;
    if (idx < D) {{
        qr[idx] = static_cast<int8_t>(clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f));
    }}
}}
"""
    return (
        mx.fast.metal_kernel(
            name=f"cohere_fused_rmsnorm_i8_d{d_model}",
            input_names=["X", "W"],
            output_names=["Q", "S"],
            source=source,
        ),
        128,
    )


def fused_rms_norm_i8(
    x: mx.array, weight: mx.array, *, eps: float
) -> tuple[mx.array, mx.array]:
    """Fused RMSNorm + dynamic per-row symmetric INT8 quantization.

    Reads `x` once, keeps normalized values in registers, writes `[M, D]` `int8`
    and `[M]` `float32` scales — zero extra kernel launches vs plain RMSNorm.
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    m = x.size // d
    if m == 0:
        return mx.zeros((0, d), dtype=mx.int8), mx.zeros((0,), dtype=mx.float32)
    x2 = x.reshape(m, d)
    if x2.dtype != mx.bfloat16:
        x2 = x2.astype(mx.bfloat16)
    kern, tg = _get_rms_norm_quant_i8_kernel(d, float(eps))
    q, s = kern(
        inputs=[x2, weight],
        grid=(m * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m, d), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


@lru_cache(maxsize=16)
def _get_quant_row_i8_vec_kernel(k_dim: int):
    """Single-pass vectorized (bfloat4 -> register -> char4) rowwise INT8 quantizer."""
    k4 = k_dim // 4
    iters4 = (k4 + 255) // 256
    exact_div = (k4 % 256) == 0
    guard_open = "" if exact_div else "if (idx < K4) {"
    guard_close = "" if exact_div else "}"
    source = f"""
constexpr int K = {k_dim};
constexpr int K4 = {k4};
constexpr int ITERS4 = {iters4};

const int row = threadgroup_position_in_grid.x;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;

const device bfloat4* xr4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * K);
device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * K);

float4 vals[ITERS4];
float local_max = 0.0f;
#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * 256;
    {guard_open}
        float4 v = float4(xr4[idx]);
        vals[j] = v;
        float4 av = fabs(v);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    {guard_close}
}}
local_max = simd_max(local_max);
threadgroup float sg_max[8];
if (lane == 0) sg_max[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = max(
    max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
    max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7]))
);
float sc = max(rmax / 127.0f, 1e-8f);
float inv_sc = 1.0f / sc;
if (tid == 0) S[row] = sc;

#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * 256;
    {guard_open}
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(
            static_cast<int8_t>(qf.x),
            static_cast<int8_t>(qf.y),
            static_cast<int8_t>(qf.z),
            static_cast<int8_t>(qf.w)
        );
    {guard_close}
}}
"""
    return mx.fast.metal_kernel(
        name=f"cohere_quant_row_i8_vec_k{k_dim}",
        input_names=["X"],
        output_names=["Q", "S"],
        source=source,
    )


@lru_cache(maxsize=4)
def _get_quant_row_i8_kernel():
    source = """
const int K = X_shape[1];
const int row = threadgroup_position_in_grid.x;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;

const device bfloat* xr = X + int64_t(row) * K;
device int8_t* qr = Q + int64_t(row) * K;

float local_max = 0.0f;
for (int i = tid; i < K; i += 128) {
    local_max = max(local_max, fabs(float(xr[i])));
}
local_max = simd_max(local_max);
threadgroup float sg_max[4];
if (lane == 0) sg_max[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
float sc = max(rmax / 127.0f, 1e-8f);
float inv_sc = 1.0f / sc;
if (tid == 0) S[row] = sc;
for (int i = tid; i < K; i += 128) {
    qr[i] = static_cast<int8_t>(clamp(rint(float(xr[i]) * inv_sc), -127.0f, 127.0f));
}
"""
    return mx.fast.metal_kernel(
        name="cohere_quant_row_i8",
        input_names=["X"],
        output_names=["Q", "S"],
        source=source,
    )


def quantize_activations_row_i8(x: mx.array) -> tuple[mx.array, mx.array]:
    """Dynamically quantize 2D `[M, K]` BF16 activations per row to symmetric `int8`."""
    m, k = x.shape
    if m == 0:
        return mx.zeros((0, k), dtype=mx.int8), mx.zeros((0,), dtype=mx.float32)
    if x.dtype != mx.bfloat16:
        x = x.astype(mx.bfloat16)
    if (k & 3) == 0 and k <= 8192:
        kern = _get_quant_row_i8_vec_kernel(k)
        q, s = kern(
            inputs=[x],
            grid=(m * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, k), (m,)],
            output_dtypes=[mx.int8, mx.float32],
        )
        return q, s
    kern = _get_quant_row_i8_kernel()
    q, s = kern(
        inputs=[x],
        grid=(m * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, k), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


# ---------------------------------------------------------------------------
# 2. Weight Quantization & Packing Helpers (Load-Time)
# ---------------------------------------------------------------------------


def _pack_sym_int4_bytes(q_i8: mx.array) -> mx.array:
    """Pack signed 4-bit integers in `[-8, 7]` into Metal `int4b_format` (`uint8` pairs).

    Low nibble holds `k = 2*j`, high nibble holds `k = 2*j + 1` in two's complement.
    """
    global _MASK_0F_U8, _SHIFT_4_U8
    if _MASK_0F_U8 is None:
        _MASK_0F_U8 = mx.array(0x0F, dtype=mx.uint8)
        _SHIFT_4_U8 = mx.array(4, dtype=mx.uint8)
    u = q_i8.astype(mx.uint8) & _MASK_0F_U8
    return mx.contiguous(u[:, 0::2] | (u[:, 1::2] << _SHIFT_4_U8))


def quantize_sym_int8_per_channel(weight: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize `[N, K]` BF16 weights to symmetric per-channel `int8` + FP32 scale `[N]`."""
    wf = weight.astype(mx.float32)
    scale = mx.maximum(mx.max(mx.abs(wf), axis=-1) / 127.0, 1e-8)
    q = mx.clip(mx.round(wf / scale[:, None]), -127, 127).astype(mx.int8)
    return mx.contiguous(q), mx.contiguous(scale)


def quantize_sym_int4_per_channel(weight: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize `[N, K]` BF16 weights to packed `int4b_format` `[N, K//2]` + FP32 scale `[N]`."""
    wf = weight.astype(mx.float32)
    scale = mx.maximum(mx.max(mx.abs(wf), axis=-1) / 7.0, 1e-8)
    q = mx.clip(mx.round(wf / scale[:, None]), -8, 7).astype(mx.int8)
    return _pack_sym_int4_bytes(q), mx.contiguous(scale)


def quantize_sym_int4_g64(weight: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize `[N, K]` BF16 weights to packed `int4b_format` `[N, K//2]` + `[K//64, N]` scales."""
    n, k = weight.shape
    if k % 64 != 0:
        raise ValueError(f"Group-64 quantization requires K % 64 == 0, got K={k}")
    wf = weight.astype(mx.float32).reshape(n, k // 64, 64)
    scale_bf = mx.maximum(mx.max(mx.abs(wf), axis=-1) / 7.0, 1e-8).astype(mx.bfloat16)
    scale_f32 = scale_bf.astype(mx.float32)
    q = mx.clip(mx.round(wf / scale_f32[:, :, None]), -8, 7).astype(mx.int8).reshape(n, k)
    return _pack_sym_int4_bytes(q), mx.contiguous(scale_bf.T)


# ---------------------------------------------------------------------------
# 3. Apple M5+ NAX Hardware-Native Quantized GEMM & Fused SwiGLU Kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _get_hw_linear_kernel(
    bits: int,
    act_i8: bool,
    tsm: int,
    tsn: int,
    bk: int,
    sm: int,
    ks: int,
    n_sgs: int,
    has_bias: bool,
    has_res: bool,
    res_half: bool,
    sync_k_loop: bool = True,
):
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    bm = tsm * sm
    use_coop = sm == 1 and ks == 1 and n_sgs > 1
    scope = f"metal::execution_simdgroups<{n_sgs}>" if use_coop else "metal::execution_simdgroup"
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    areg_decl = ""
    run_full = "op.run(a, b, Dacc);"

    inps = ["A", "B", "SW"]
    if act_i8:
        inps.append("SA")
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
    auto Dout = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<BK, TSM>(0, 0)),
        decltype(tB.template slice<BK, TSN>(0, 0)),
        bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];"""
    ]
    if act_i8:
        epi_lines.append("        if (r < rows) d *= SA[m_off + r];")
    if has_bias:
        epi_lines.append("        d += float(BIAS[n_off + c]);")
    if has_res:
        if res_half:
            epi_lines.append(
                "        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ 0.5f * float(static_cast<bfloat>(d));"
            )
        else:
            epi_lines.append(
                "        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ float(static_cast<bfloat>(d));"
            )
    epi_lines.append("        Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("    }")
    epi_code = "\n".join(epi_lines)

    sync_k = (
        "    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);"
        if (sync_k_loop and (sm > 1 or ks > 1))
        else ""
    )
    if ks == 1:
        ks_code = ""
    else:
        ks_code = f"""
    using tg_d_t = metal::tensor<threadgroup {d_t}, extents_t, metal::tensor_inline>;
    threadgroup {d_t} partials[(KS - 1) * SM * TSM * TSN];
    if (sg_active && k_grp > 0) {{
        tg_d_t tP(partials + ((k_grp - 1) * SM + m_sg) * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
        Dacc.store(tP);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active && k_grp == 0) {{
        for (int g = 0; g < KS - 1; ++g) {{
            tg_d_t tP(partials + (g * SM + m_sg) * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
            auto part = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<BK, TSM>(0, 0)),
                decltype(tB.template slice<BK, TSN>(0, 0)),
                {d_t}>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }}
    }}
    if (k_grp != 0 || !sg_active) return;"""

    guard_end = "" if ks > 1 else "if (!sg_active) return;"

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int BK = {bk};
constexpr int SM = {sm};
constexpr int KS = {ks};
constexpr int BM = {bm};

const int M = A_shape[0];
const int K = A_shape[1];
const int N = B_shape[0];

const int tiles_m = (M + BM - 1) / BM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;

const int sg = simdgroup_index_in_threadgroup;
const int k_grp = (KS > 1) ? (sg / SM) : 0;
const int m_sg = (SM > 1) ? (sg % SM) : 0;

int orig_m_off = (tile_m * SM + m_sg) * TSM;
const bool sg_active = (orig_m_off < M);
int m_off = sg_active ? orig_m_off : 0;
if (sg_active && m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = sg_active ? min(TSM, M - m_off) : 0;
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device {a_t}, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device {a_t}*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tB({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});

auto Dacc = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<BK, TSM>(0, 0)),
    decltype(tB.template slice<BK, TSN>(0, 0)),
    {d_t}>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0;
{areg_decl}

const bool full_m = (rows == TSM);
const int k_iters = (K / BK + KS - 1) / KS;
for (int it = 0; it < k_iters; ++it) {{
{sync_k}
    const int k = (it * KS + k_grp) * BK;
    if (!sg_active || k >= K) continue;
    auto b = tB.template slice<BK, TSN>(k, 0);
    if (full_m) {{
        auto a = tA.template slice<BK, TSM>(k, 0);
        {run_full}
    }} else {{
        a_t_ vA((device {a_t}*)(A + int64_t(m_off) * K + k), extents_t(BK, rows), strides_t{{1, K}});
        op.run(vA, b, Dacc);
    }}
}}
{ks_code}
{guard_end}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_lin_b{bits}_a{int(act_i8)}_m{tsm}_n{tsn}_bk{bk}_"
            f"sm{sm}_k{ks}_s{n_sgs}_bi{int(has_bias)}_r{int(has_res)}_h{int(res_half)}"
            f"_sy{int(sync_k_loop)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=128)
def _get_hw_swiglu_kernel(
    bits: int,
    act_i8: bool,
    tsm: int,
    tsn: int,
    bk: int,
    sm: int,
    ks: int,
    n_sgs: int,
    has_bias: bool,
    use_areg: bool = False,
    sync_k_loop: bool = True,
):
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    bm = tsm * sm
    use_coop = sm == 1 and ks == 1 and n_sgs > 1
    use_areg = bool(use_areg and not use_coop)
    scope = f"metal::execution_simdgroups<{n_sgs}>" if use_coop else "metal::execution_simdgroup"
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"

    inps = ["A", "B", "SW"]
    if act_i8:
        inps.append("SA")
    if has_bias:
        inps.append("BIAS")

    sa_mul = "float sa_v = (r < rows) ? SA[m_off + r] : 1.0f;" if act_i8 else "float sa_v = 1.0f;"
    bias_g = "+ float(BIAS[n_off + c])" if has_bias else ""
    bias_u = "+ float(BIAS[N_out + n_off + c])" if has_bias else ""
    areg_decl = (
        f"auto Areg = op.template get_left_input_cooperative_tensor<{a_t}, {b_t}, {d_t}>();"
        if use_areg
        else ""
    )
    run_full = (
        "Areg.load(a); op.run(Areg, bg, Dgate); op.run(Areg, bu, Dup);"
        if use_areg
        else "op.run(a, bg, Dgate); op.run(a, bu, Dup);"
    )
    sync_k = (
        "    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);"
        if (sync_k_loop and (sm > 1 or ks > 1))
        else ""
    )

    if ks == 1:
        ks_code = ""
    else:
        ks_code = f"""
    using tg_d_t = metal::tensor<threadgroup {d_t}, extents_t, metal::tensor_inline>;
    threadgroup {d_t} partials[(KS - 1) * SM * 2 * TSM * TSN];
    if (sg_active && k_grp > 0) {{
        const int base_p = ((k_grp - 1) * SM + m_sg) * 2 * (TSM * TSN);
        tg_d_t tPg(partials + base_p, extents_t(TSN, TSM), strides_t{{1, TSN}});
        tg_d_t tPu(partials + base_p + TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
        Dgate.store(tPg);
        Dup.store(tPu);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active && k_grp == 0) {{
        for (int g = 0; g < KS - 1; ++g) {{
            const int base_p = (g * SM + m_sg) * 2 * (TSM * TSN);
            tg_d_t tPg(partials + base_p, extents_t(TSN, TSM), strides_t{{1, TSN}});
            tg_d_t tPu(partials + base_p + TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
            auto pg = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<BK, TSM>(0, 0)),
                decltype(tBg.template slice<BK, TSN>(0, 0)),
                {d_t}>();
            auto pu = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<BK, TSM>(0, 0)),
                decltype(tBg.template slice<BK, TSN>(0, 0)),
                {d_t}>();
            pg.load(tPg);
            pu.load(tPu);
            #pragma unroll
            for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
                Dgate[i] += pg[i];
                Dup[i] += pu[i];
            }}
        }}
    }}
    if (k_grp != 0 || !sg_active) return;"""

    guard_end = "" if ks > 1 else "if (!sg_active) return;"

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int BK = {bk};
constexpr int SM = {sm};
constexpr int KS = {ks};
constexpr int BM = {bm};

const int M = A_shape[0];
const int K = A_shape[1];
const int N_out = B_shape[0] >> 1;

const int tiles_m = (M + BM - 1) / BM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;

const int sg = simdgroup_index_in_threadgroup;
const int k_grp = (KS > 1) ? (sg / SM) : 0;
const int m_sg = (SM > 1) ? (sg % SM) : 0;

int orig_m_off = (tile_m * SM + m_sg) * TSM;
const bool sg_active = (orig_m_off < M);
int m_off = sg_active ? orig_m_off : 0;
if (sg_active && m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = sg_active ? min(TSM, M - m_off) : 0;
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device {a_t}, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device {a_t}*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tBg({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});
b_t_ tBu({b_ptr_cast}(B + int64_t(N_out + n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});

auto Dgate = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<BK, TSM>(0, 0)),
    decltype(tBg.template slice<BK, TSN>(0, 0)),
    {d_t}>();
auto Dup = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<BK, TSM>(0, 0)),
    decltype(tBg.template slice<BK, TSN>(0, 0)),
    {d_t}>();
#pragma unroll
for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
    Dgate[i] = 0;
    Dup[i] = 0;
}}
{areg_decl}

const bool full_m = (rows == TSM);
const int k_iters = (K / BK + KS - 1) / KS;
for (int it = 0; it < k_iters; ++it) {{
{sync_k}
    const int k = (it * KS + k_grp) * BK;
    if (!sg_active || k >= K) continue;
    auto bg = tBg.template slice<BK, TSN>(k, 0);
    auto bu = tBu.template slice<BK, TSN>(k, 0);
    if (full_m) {{
        auto a = tA.template slice<BK, TSM>(k, 0);
        {run_full}
    }} else {{
        a_t_ vA((device {a_t}*)(A + int64_t(m_off) * K + k), extents_t(BK, rows), strides_t{{1, K}});
        op.run(vA, bg, Dgate);
        op.run(vA, bu, Dup);
    }}
}}
{ks_code}
{guard_end}
auto Dout = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<BK, TSM>(0, 0)),
    decltype(tBg.template slice<BK, TSN>(0, 0)),
    bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
    auto idx = Dgate.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    {sa_mul}
    float g = float(static_cast<bfloat>(float(Dgate[i]) * SW[n_off + c] * sa_v {bias_g}));
    float u = float(static_cast<bfloat>(float(Dup[i]) * SW[N_out + n_off + c] * sa_v {bias_u}));
    Dout[i] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
}}
y_t_ tY(Y + int64_t(m_off) * N_out + n_off, extents_t(TSN, rows), strides_t{{1, N_out}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_swiglu_b{bits}_a{int(act_i8)}_m{tsm}_n{tsn}_"
            f"bk{bk}_sm{sm}_k{ks}_s{n_sgs}_bi{int(has_bias)}"
            f"_ar{int(use_areg)}_sy{int(sync_k_loop)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=128)
def _get_hw_w4g64_linear_kernel(
    tsm: int,
    tsn: int,
    ks: int,
    n_sgs: int,
    has_bias: bool,
    has_res: bool,
    res_half: bool,
):
    scope = (
        "metal::execution_simdgroup"
        if (ks > 1 or n_sgs == 1)
        else f"metal::execution_simdgroups<{n_sgs}>"
    )
    inps = ["A", "B", "SW"]
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
    auto Dout = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<64, TSM>(0, 0)),
        decltype(tB.template slice<64, TSN>(0, 0)),
        bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        float d = Dacc[i];
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];"""
    ]
    if has_bias:
        epi_lines.append("        d += float(BIAS[n_off + c]);")
    if has_res:
        if res_half:
            epi_lines.append(
                "        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ 0.5f * float(static_cast<bfloat>(d));"
            )
        else:
            epi_lines.append(
                "        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ float(static_cast<bfloat>(d));"
            )
    epi_lines.append("        Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("    }")
    epi_code = "\n".join(epi_lines)

    if ks == 1:
        loop_hdr = "for (int g = 0; g < K_g; ++g) {"
        ks_code = ""
    else:
        loop_hdr = "for (int g = k_grp; g < K_g; g += KS) {"
        ks_code = f"""
    using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    threadgroup float partials[(KS - 1) * TSM * TSN];
    if (k_grp > 0) {{
        tg_f_t tP(partials + (k_grp - 1) * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
        Dacc.store(tP);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_grp == 0) {{
        for (int s = 0; s < KS - 1; ++s) {{
            tg_f_t tP(partials + s * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
            auto part = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<64, TSM>(0, 0)),
                decltype(tB.template slice<64, TSN>(0, 0)),
                float>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }}
    }}
    if (k_grp != 0) return;"""

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int KS = {ks};

const int M = A_shape[0];
const int K = A_shape[1];
const int N = B_shape[0];
const int K_g = K >> 6;

const int tiles_m = (M + TSM - 1) / TSM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;
const int k_grp = simdgroup_index_in_threadgroup;

int m_off = tile_m * TSM;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device metal::int4b_format, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, 64, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device bfloat*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tB((device uchar*)(B + int64_t(n_off) * (K >> 1)), extents_t(K, TSN), strides_t{{1, K}});

auto Dacc = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<64, TSM>(0, 0)),
    decltype(tB.template slice<64, TSN>(0, 0)),
    float>();
auto Dtmp = op.template get_destination_cooperative_tensor<
    decltype(tA.template slice<64, TSM>(0, 0)),
    decltype(tB.template slice<64, TSN>(0, 0)),
    float>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

const bool full_m = (rows == TSM);
{loop_hdr}
    const int k = g * 64;
    auto b = tB.template slice<64, TSN>(k, 0);
    if (full_m) {{
        auto a = tA.template slice<64, TSM>(k, 0);
        op.run(a, b, Dtmp);
    }} else {{
        a_t_ vA((device bfloat*)(A + int64_t(m_off) * K + k), extents_t(64, rows), strides_t{{1, K}});
        op.run(vA, b, Dtmp);
    }}
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {{
        int c = Dacc.get_multidimensional_index(i)[0];
        Dacc[i] = fma(Dtmp[i], float(SW[int64_t(g) * N + n_off + c]), Dacc[i]);
    }}
}}
{ks_code}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_w4g64_m{tsm}_n{tsn}_k{ks}_s{n_sgs}_"
            f"bi{int(has_bias)}_r{int(has_res)}_h{int(res_half)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=64)
def _get_hw_w4g64_swiglu_kernel(
    tsm: int,
    tsn: int,
    ks: int,
    n_sgs: int,
    has_bias: bool,
):
    use_areg = ks > 1 or n_sgs == 1
    scope = (
        "metal::execution_simdgroup"
        if use_areg
        else f"metal::execution_simdgroups<{n_sgs}>"
    )
    inps = ["A", "B", "SW"]
    if has_bias:
        inps.append("BIAS")
    bias_g = "+ float(BIAS[n_off + c])" if has_bias else ""
    bias_u = "+ float(BIAS[N_out + n_off + c])" if has_bias else ""
    areg_decl = (
        "auto Areg = op.template get_left_input_cooperative_tensor<bfloat, metal::int4b_format, float>();"
        if use_areg
        else ""
    )
    run_full = (
        "Areg.load(a); op.run(Areg, bg, Dgtmp); op.run(Areg, bu, Dutmp);"
        if use_areg
        else "op.run(a, bg, Dgtmp); op.run(a, bu, Dutmp);"
    )

    if ks == 1:
        loop_hdr = "for (int g = 0; g < K_g; ++g) {"
        ks_code = ""
    else:
        loop_hdr = "for (int g = k_grp; g < K_g; g += KS) {"
        ks_code = f"""
    using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    threadgroup float partials[(KS - 1) * 2 * TSM * TSN];
    if (k_grp > 0) {{
        tg_f_t tPg(partials + ((k_grp - 1) * 2 + 0) * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
        tg_f_t tPu(partials + ((k_grp - 1) * 2 + 1) * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
        Dgate.store(tPg);
        Dup.store(tPu);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_grp == 0) {{
        for (int s = 0; s < KS - 1; ++s) {{
            tg_f_t tPg(partials + (s * 2 + 0) * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
            tg_f_t tPu(partials + (s * 2 + 1) * TSM * TSN, extents_t(TSN, TSM), strides_t{{1, TSN}});
            auto pg = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<64, TSM>(0, 0)),
                decltype(tBg.template slice<64, TSN>(0, 0)),
                float>();
            auto pu = op.template get_destination_cooperative_tensor<
                decltype(tA.template slice<64, TSM>(0, 0)),
                decltype(tBg.template slice<64, TSN>(0, 0)),
                float>();
            pg.load(tPg);
            pu.load(tPu);
            #pragma unroll
            for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
                Dgate[i] += pg[i];
                Dup[i] += pu[i];
            }}
        }}
    }}
    if (k_grp != 0) return;"""

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int KS = {ks};

const int M = A_shape[0];
const int K = A_shape[1];
const int N_tot = B_shape[0];
const int N_out = N_tot >> 1;
const int K_g = K >> 6;

const int tiles_m = (M + TSM - 1) / TSM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;
const int k_grp = simdgroup_index_in_threadgroup;

int m_off = tile_m * TSM;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device metal::int4b_format, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, 64, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device bfloat*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tBg((device uchar*)(B + int64_t(n_off) * (K >> 1)), extents_t(K, TSN), strides_t{{1, K}});
b_t_ tBu((device uchar*)(B + int64_t(N_out + n_off) * (K >> 1)), extents_t(K, TSN), strides_t{{1, K}});

auto Dgate = op.template get_destination_cooperative_tensor<decltype(tA.template slice<64, TSM>(0, 0)), decltype(tBg.template slice<64, TSN>(0, 0)), float>();
auto Dup   = op.template get_destination_cooperative_tensor<decltype(tA.template slice<64, TSM>(0, 0)), decltype(tBg.template slice<64, TSN>(0, 0)), float>();
auto Dgtmp = op.template get_destination_cooperative_tensor<decltype(tA.template slice<64, TSM>(0, 0)), decltype(tBg.template slice<64, TSN>(0, 0)), float>();
auto Dutmp = op.template get_destination_cooperative_tensor<decltype(tA.template slice<64, TSM>(0, 0)), decltype(tBg.template slice<64, TSN>(0, 0)), float>();
#pragma unroll
for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{ Dgate[i] = 0.0f; Dup[i] = 0.0f; }}
{areg_decl}

const bool full_m = (rows == TSM);
{loop_hdr}
    const int k = g * 64;
    auto bg = tBg.template slice<64, TSN>(k, 0);
    auto bu = tBu.template slice<64, TSN>(k, 0);
    if (full_m) {{
        auto a = tA.template slice<64, TSM>(k, 0);
        {run_full}
    }} else {{
        a_t_ vA((device bfloat*)(A + int64_t(m_off) * K + k), extents_t(64, rows), strides_t{{1, K}});
        op.run(vA, bg, Dgtmp);
        op.run(vA, bu, Dutmp);
    }}
    const int64_t sw_row = int64_t(g) * N_tot;
    #pragma unroll
    for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
        int c = Dgate.get_multidimensional_index(i)[0];
        Dgate[i] = fma(Dgtmp[i], float(SW[sw_row + n_off + c]), Dgate[i]);
        Dup[i]   = fma(Dutmp[i], float(SW[sw_row + N_out + n_off + c]), Dup[i]);
    }}
}}
{ks_code}
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA.template slice<64, TSM>(0, 0)), decltype(tBg.template slice<64, TSN>(0, 0)), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
    int c = Dgate.get_multidimensional_index(i)[0];
    float g = float(static_cast<bfloat>(Dgate[i] {bias_g}));
    float u = float(static_cast<bfloat>(Dup[i] {bias_u}));
    Dout[i] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
}}
y_t_ tY(Y + int64_t(m_off) * N_out + n_off, extents_t(TSN, rows), strides_t{{1, N_out}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=f"cohere_nax_w4g64_swiglu_m{tsm}_n{tsn}_k{ks}_s{n_sgs}_bi{int(has_bias)}",
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=256)
def _get_hw_dynk_linear_kernel(
    bits: int,
    act_i8: bool,
    tsm: int,
    tsn: int,
    sm: int,
    sn: int,
    use_coop: bool,
    has_bias: bool,
    has_res: bool,
    res_half: bool,
):
    """One-shot Metal 4 MPP `matmul2d(TSM, TSN, dynamic_extent)` quantized linear kernel.

    Delegates the entire K reduction to Apple M5 NAX hardware pipelining (zero manual
    K-loop, zero threadgroup memory, zero barriers) with fused scale/bias/residual epilogue.
    """
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    n_sgs = sm * sn
    scope = f"metal::execution_simdgroups<{n_sgs}>" if use_coop else "metal::execution_simdgroup"
    bm = tsm if use_coop else tsm * sm
    bn = tsn if use_coop else tsn * sn

    inps = ["A", "B", "SW"]
    if act_i8:
        inps.append("SA")
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    auto idx = Dacc.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    float d = float(Dacc[i]) * SW[n_off + c];"""
    ]
    if act_i8:
        epi_lines.append("    if (r < rows) d *= SA[m_off + r];")
    if has_bias:
        epi_lines.append("    d += float(BIAS[n_off + c]);")
    if has_res:
        if res_half:
            epi_lines.append(
                "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ 0.5f * float(static_cast<bfloat>(d));"
            )
        else:
            epi_lines.append(
                "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ float(static_cast<bfloat>(d));"
            )
    epi_lines.append("    Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("}")
    epi_code = "\n".join(epi_lines)

    m_sg_expr = "0" if use_coop else ("(sg % SM)" if sm > 1 else "0")
    n_sg_expr = "0" if use_coop else ("(sg / SM)" if sn > 1 else "0")
    sm_mul = "1" if use_coop else "SM"
    sn_mul = "1" if use_coop else "SN"

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int SM = {sm};
constexpr int SN = {sn};
constexpr int BM = {bm};
constexpr int BN = {bn};

const int M = A_shape[0];
const int K = A_shape[1];
const int N = B_shape[0];

const int tiles_m = (M + BM - 1) / BM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;

const int sg = simdgroup_index_in_threadgroup;
const int m_sg = {m_sg_expr};
const int n_sg = {n_sg_expr};

int orig_m_off = (tile_m * {sm_mul} + m_sg) * TSM;
if (orig_m_off >= M) return;
int m_off = orig_m_off;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = (tile_n * {sn_mul} + n_sg) * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device {a_t}, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, metal::dynamic_extent, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device {a_t}*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tB({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});

auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), {d_t}>();
const bool full_m = (rows == TSM);
if (full_m) {{
    auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
    auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
    op.run(a, b, Dacc);
}} else {{
    op.run(tA, tB, Dacc);
}}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_dynlin_b{bits}_a{int(act_i8)}_m{tsm}_n{tsn}_"
            f"sm{sm}_sn{sn}_c{int(use_coop)}_bi{int(has_bias)}_r{int(has_res)}_h{int(res_half)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=128)
def _get_hw_dynk_swiglu_kernel(
    bits: int,
    act_i8: bool,
    tsm: int,
    tsn: int,
    sm: int,
    sn: int,
    use_coop: bool,
    has_bias: bool,
):
    """One-shot Metal 4 MPP `matmul2d(TSM, TSN, dynamic_extent)` fused SwiGLU kernel."""
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    n_sgs = sm * sn
    scope = f"metal::execution_simdgroups<{n_sgs}>" if use_coop else "metal::execution_simdgroup"
    bm = tsm if use_coop else tsm * sm
    bn = tsn if use_coop else tsn * sn

    inps = ["A", "B", "SW"]
    if act_i8:
        inps.append("SA")
    if has_bias:
        inps.append("BIAS")

    sa_mul = "float sa_v = (r < rows) ? SA[m_off + r] : 1.0f;" if act_i8 else "float sa_v = 1.0f;"
    bias_g = "+ float(BIAS[n_off + c])" if has_bias else ""
    bias_u = "+ float(BIAS[N_out + n_off + c])" if has_bias else ""

    m_sg_expr = "0" if use_coop else ("(sg % SM)" if sm > 1 else "0")
    n_sg_expr = "0" if use_coop else ("(sg / SM)" if sn > 1 else "0")
    sm_mul = "1" if use_coop else "SM"
    sn_mul = "1" if use_coop else "SN"

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int SM = {sm};
constexpr int SN = {sn};
constexpr int BM = {bm};
constexpr int BN = {bn};

const int M = A_shape[0];
const int K = A_shape[1];
const int N_out = B_shape[0] >> 1;

const int tiles_m = (M + BM - 1) / BM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;

const int sg = simdgroup_index_in_threadgroup;
const int m_sg = {m_sg_expr};
const int n_sg = {n_sg_expr};

int orig_m_off = (tile_m * {sm_mul} + m_sg) * TSM;
if (orig_m_off >= M) return;
int m_off = orig_m_off;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = (tile_n * {sn_mul} + n_sg) * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device {a_t}, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, metal::dynamic_extent, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, {scope}> op;

a_t_ tA((device {a_t}*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{{1, K}});
b_t_ tBg({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});
b_t_ tBu({b_ptr_cast}(B + int64_t(N_out + n_off) * {b_row_stride}), extents_t(K, TSN), strides_t{{1, K}});

auto Dgate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), {d_t}>();
auto Dup   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), {d_t}>();
const bool full_m = (rows == TSM);
if (full_m) {{
    auto a  = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
    auto bg = tBg.template slice<metal::dynamic_extent, TSN>(0, 0);
    auto bu = tBu.template slice<metal::dynamic_extent, TSN>(0, 0);
    op.run(a, bg, Dgate);
    op.run(a, bu, Dup);
}} else {{
    op.run(tA, tBg, Dgate);
    op.run(tA, tBu, Dup);
}}

auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dgate.get_capacity(); i++) {{
    auto idx = Dgate.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    {sa_mul}
    float g = float(static_cast<bfloat>(float(Dgate[i]) * SW[n_off + c] * sa_v {bias_g}));
    float u = float(static_cast<bfloat>(float(Dup[i]) * SW[N_out + n_off + c] * sa_v {bias_u}));
    Dout[i] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
}}
y_t_ tY(Y + int64_t(m_off) * N_out + n_off, extents_t(TSN, rows), strides_t{{1, N_out}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_dynswiglu_b{bits}_a{int(act_i8)}_m{tsm}_n{tsn}_"
            f"sm{sm}_sn{sn}_c{int(use_coop)}_bi{int(has_bias)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=256)
def _get_hw_dynk_splitk_linear_kernel(
    bits: int,
    act_i8: bool,
    tsm: int,
    tsn: int,
    ks: int,
    has_bias: bool,
    has_res: bool,
    res_half: bool,
):
    """Contiguous Split-K one-shot `dynamic_extent` NAX quantized linear kernel.

    Partitions `K` into `KS` contiguous 32-aligned slices so each simdgroup runs a
    single hardware-pipelined `dynamic_extent` NAX matmul (zero manual K-loop, 100%
    sequential DRAM burst streaming) and reduces `KS - 1` partials in threadgroup
    memory. Saturates all 40 M5 Max cores on small-N (`N=1280`) and medium-N
    (`N=2560`) projections during strictly serial 48-layer encoder execution.
    """
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    b_k_shift = ">> 1" if is_4b else ""

    inps = ["A", "B", "SW"]
    if act_i8:
        inps.append("SA")
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    auto idx = Dacc.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    float d = float(Dacc[i]) * SW[n_off + c];"""
    ]
    if act_i8:
        epi_lines.append("    if (r < rows) d *= SA[m_off + r];")
    if has_bias:
        epi_lines.append("    d += float(BIAS[n_off + c]);")
    if has_res:
        if res_half:
            epi_lines.append(
                "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ 0.5f * float(static_cast<bfloat>(d));"
            )
        else:
            epi_lines.append(
                "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
                "+ float(static_cast<bfloat>(d));"
            )
    epi_lines.append("    Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("}")
    epi_code = "\n".join(epi_lines)

    src = f"""
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int KS = {ks};

const int M = A_shape[0];
const int K = A_shape[1];
const int N = B_shape[0];

const int tiles_m = (M + TSM - 1) / TSM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;
const int k_grp = simdgroup_index_in_threadgroup;

int m_off = tile_m * TSM;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = tile_n * TSN;

const int k_chunk = (((K + KS - 1) / KS) + 31) & ~31;
const int k_start = min(k_grp * k_chunk, K);
const int k_len = min(k_chunk, K - k_start);

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device {a_t}, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using tg_d_t = metal::tensor<threadgroup {d_t}, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, metal::dynamic_extent, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

a_t_ tA((device {a_t}*)(A + int64_t(m_off) * K + k_start), extents_t(k_len, rows), strides_t{{1, K}});
b_t_ tB({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride} + (k_start {b_k_shift})), extents_t(k_len, TSN), strides_t{{1, K}});
auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), {d_t}>();

const bool full_m = (rows == TSM);
if (k_len > 0) {{
    if (full_m) {{
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    }} else {{
        op.run(tA, tB, Dacc);
    }}
}} else {{
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0;
}}

threadgroup {d_t} partials[(KS - 1) * TSM * TSN];
if (k_grp > 0) {{
    tg_d_t tP(partials + (k_grp - 1) * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
    Dacc.store(tP);
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_grp != 0) return;

for (int g = 0; g < KS - 1; ++g) {{
    tg_d_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
    auto part = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), {d_t}>();
    part.load(tP);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
}}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_dynk_sk_lin_b{bits}_a{int(act_i8)}_m{tsm}_n{tsn}_"
            f"k{ks}_bi{int(has_bias)}_r{int(has_res)}_h{int(res_half)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


def _select_dynk_splitk_linear(
    m: int, k: int, n: int
) -> tuple[int, int, int] | None:
    """Select `(TSM, TSN, KS)` for contiguous Split-K `dynamic_extent` NAX linear.

    Returns None when standard `dynk` or `BK`-loop tiling is preferred.
    """
    if not kernel_opt_enabled() or (k & 31) != 0 or k < 256 or m > 256:
        return None
    if n <= 1280:
        # Small-N (40 N-tiles on 40-core M5 Max): contiguous Split-K saturates DRAM streams.
        if m <= 96:
            ks = 8 if (m < 32 or k <= 1280) else 4
            return (16, 32, min(ks, max(2, k // 64)))
        return (32, 32, min(4, max(2, k // 64)))
    if n <= 2560 and m > 96:
        # Medium-N (PW1, N=2560): KS=2 contiguous split-K beats KS=1 dynk at 96 < M <= 256.
        return (32, 32, 2)
    return None


def _select_dynk_tile(m: int, n: int) -> tuple[int, int, int, int, bool]:
    """Select tuned `(TSM, TSN, SM, SN, use_coop)` for one-shot `dynamic_extent` K NAX.

    Uses cooperative `64x64` (`execution_simdgroups<4>`) on long clips (`M >= 193`) with
    large `N >= 3840` (`N % 64 == 0`) for 2x higher `A`-tile reuse while keeping
    `>= 240` threadgroups across 40 M5 Max cores; uses `64x32` otherwise.
    """
    if kernel_opt_enabled() and m >= 193 and n >= 3840 and (n & 63) == 0:
        return (64, 64, 2, 2, True)
    return (64, 32, 2, 2, True)


def _select_linear_tile(
    m: int, k: int, n: int, *, group_size: int
) -> tuple[int, int, int, int, int, int]:
    """Select cold-DRAM-tuned `(TSM, TSN, BK, SM, KS, n_sgs)` for Apple M5 Max NAX.

    Cold 48-layer weights (1.1–2.0 GB) exceed SLC, so `KS=4/8` K-splitting is essential
    at `M <= 96` to keep 4–8 concurrent DRAM streams per core; at `M > 96`, cooperative
    `64x32` (`tiles_n >= 40`, `tiles_m >= 2`, `80–240` TGs) saturates all 40 cores with
    zero threadgroup partials.
    """
    if group_size == 64:
        if m < 32:
            return (16, 32, 64, 1, 8 if n <= 1280 else 4, 1)
        if n <= 1280:
            return (32, 32, 64, 1, 8 if m <= 32 else 4, 1)
        return (32, 32, 64, 1, 4, 1) if m <= 96 else (64, 32, 64, 1, 1, 4)

    if m < 32:
        # Single M-tile (`tiles_m = 1`): KS=8 (14 KB partials <= 16 KB) saturates 40 cores on N=1280.
        return (16, 32, 64, 1, 8 if n <= 1280 else 4, 1)
    if m <= 96:
        # 32x32 split-K saturates 40 cores on small N; on large N (3840 -> 120 N-tiles), KS=2 halves TG partials/barrier overhead.
        ks = 2 if (n >= 3840 and m >= 64) else 4
        return (32, 32, 64, 1, ks, 1)
    # Long audio (M > 96): cooperative 64x32 (`execution_simdgroups<4>`, 0 KB partials).
    bk_opt = 128 if (k % 128 == 0) else 64
    return (64, 32, bk_opt, 1, 1, 4)


def _select_swiglu_tile(
    m: int, k: int, n_out: int, *, group_size: int
) -> tuple[int, int, int, int, int, int]:
    """Select cold-DRAM-tuned `(TSM, TSN, BK, SM, KS, n_sgs)` for fused SwiGLU NAX."""
    if group_size == 64:
        if m < 32:
            return (16, 32, 64, 1, 4, 1)
        return (32, 32, 64, 1, 2, 1) if m <= 96 else (64, 32, 64, 1, 1, 4)

    if m < 32:
        return (16, 32, 64, 1, 4, 1)
    if m <= 96:
        # 32x32 split-K (KS=2, 8 KB partials <= 16 KB) with 120 N-tiles.
        return (32, 32, 64, 1, 2, 1)
    bk_opt = 128 if (k % 128 == 0) else 64
    return (64, 32, bk_opt, 1, 1, 4)


def nax_quant_linear(
    x: mx.array,
    q_w: mx.array,
    scale: mx.array,
    *,
    bits: int,
    group_size: int = 0,
    act_i8: bool = False,
    x_scale: mx.array | None = None,
    out_shape_prefix: tuple[int, ...] | None = None,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
    residual_scale: float = 1.0,
) -> mx.array:
    """Hardware-native M5 NAX quantized linear with optional fused bias & residual add.

    If `x_scale` is supplied, `x` is already a 2D `[M, K]` `int8` tensor (e.g. from
    `fused_rms_norm_i8`), skipping any separate activation quantization kernel.
    """
    if x_scale is not None:
        m, k = x.shape
        x_in = x
        s_act = x_scale
        act_i8 = True
        prefix = out_shape_prefix if out_shape_prefix is not None else (m,)
    else:
        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.size // k
        prefix = orig_shape[:-1]
        x2 = x.reshape(m, k)
        if act_i8 and group_size == 0:
            x_in, s_act = quantize_activations_row_i8(x2)
        else:
            x_in = x2
            s_act = None
            act_i8 = False

    n = q_w.shape[0]
    if m == 0:
        return mx.zeros((*prefix, n), dtype=mx.bfloat16)
    res2 = residual.reshape(m, n) if residual is not None else None
    has_bias = bias is not None
    has_res = res2 is not None
    res_half = has_res and (abs(residual_scale - 0.5) < 1e-6)

    if group_size == 64:
        tsm, tsn, bk, sm, ks, n_sgs = _select_linear_tile(m, k, n, group_size=64)
        kern = _get_hw_w4g64_linear_kernel(
            tsm, tsn, ks, n_sgs, has_bias, has_res, res_half
        )
        bm = tsm
        bn = tsn
        thrs = (ks if ks > 1 else n_sgs) * 32
    else:
        splitk_cfg = _select_dynk_splitk_linear(m, k, n)
        if splitk_cfg is not None:
            tsm, tsn, ks = splitk_cfg
            kern = _get_hw_dynk_splitk_linear_kernel(
                bits, act_i8, tsm, tsn, ks, has_bias, has_res, res_half
            )
            bm = tsm
            bn = tsn
            thrs = ks * 32
        elif m > 96:
            # Long audio (both INT8 & BF16 activations): one-shot `dynamic_extent` K hardware-pipelined NAX.
            tsm, tsn, sm, sn, use_coop = _select_dynk_tile(m, n)
            kern = _get_hw_dynk_linear_kernel(
                bits, act_i8, tsm, tsn, sm, sn, use_coop, has_bias, has_res, res_half
            )
            bm = tsm if use_coop else tsm * sm
            bn = tsn if use_coop else tsn * sn
            thrs = sm * sn * 32
        else:
            # Split-K (`M <= 96`) or cooperative `64x32` (`BK=128`) for cold-DRAM bandwidth saturation.
            tsm, tsn, bk, sm, ks, n_sgs = _select_linear_tile(m, k, n, group_size=0)
            use_fast_lin = kernel_opt_enabled()
            if use_fast_lin and bk == 64 and (k % (128 * ks) == 0):
                bk = 128
            kern = _get_hw_linear_kernel(
                bits,
                act_i8,
                tsm,
                tsn,
                bk,
                sm,
                ks,
                n_sgs,
                has_bias,
                has_res,
                res_half,
                sync_k_loop=not use_fast_lin,
            )
            bm = tsm * sm
            bn = tsn
            thrs = (sm * ks if (sm > 1 or ks > 1) else n_sgs) * 32

    inps = [x_in, q_w, scale]
    if s_act is not None:
        inps.append(s_act)
    if has_bias:
        inps.append(bias)
    if has_res:
        inps.append(res2)

    tiles_m = (m + bm - 1) // bm
    tiles_n = n // bn
    out2 = kern(
        inputs=inps,
        grid=(tiles_m * tiles_n * thrs, 1, 1),
        threadgroup=(thrs, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out2.reshape(*prefix, n)


def nax_quant_swiglu(
    x: mx.array,
    q_gu: mx.array,
    scale_gu: mx.array,
    bias_gu: mx.array | None,
    *,
    bits: int,
    group_size: int = 0,
    act_i8: bool = False,
    x_scale: mx.array | None = None,
    out_shape_prefix: tuple[int, ...] | None = None,
) -> mx.array:
    """Hardware-native M5 NAX fused `silu(gate(x)) * up(x)` projection."""
    if x_scale is not None:
        m, k = x.shape
        x_in = x
        s_act = x_scale
        act_i8 = True
        prefix = out_shape_prefix if out_shape_prefix is not None else (m,)
    else:
        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.size // k
        prefix = orig_shape[:-1]
        x2 = x.reshape(m, k)
        if act_i8 and group_size == 0:
            x_in, s_act = quantize_activations_row_i8(x2)
        else:
            x_in = x2
            s_act = None
            act_i8 = False

    n_out = q_gu.shape[0] >> 1
    if m == 0:
        return mx.zeros((*prefix, n_out), dtype=mx.bfloat16)
    has_bias = bias_gu is not None

    if group_size == 64:
        tsm, tsn, bk, sm, ks, n_sgs = _select_swiglu_tile(m, k, n_out, group_size=64)
        kern = _get_hw_w4g64_swiglu_kernel(tsm, tsn, ks, n_sgs, has_bias)
        bm = tsm
        bn = tsn
        thrs = (ks if ks > 1 else n_sgs) * 32
    elif m > 96:
        tsm, tsn, sm, sn, use_coop = _select_dynk_tile(m, n_out)
        kern = _get_hw_dynk_swiglu_kernel(
            bits, act_i8, tsm, tsn, sm, sn, use_coop, has_bias
        )
        bm = tsm if use_coop else tsm * sm
        bn = tsn if use_coop else tsn * sn
        thrs = sm * sn * 32
    elif kernel_opt_enabled():
        if m < 32:
            tsm, tsn, bk, sm, ks, n_sgs = (16, 32, 64, 1, 4, 1)
        else:
            bk = 128 if (k % 256 == 0) else 64
            tsm, tsn, sm, ks, n_sgs = (32, 32, 1, 2, 1)
        kern = _get_hw_swiglu_kernel(
            bits,
            act_i8,
            tsm,
            tsn,
            bk,
            sm,
            ks,
            n_sgs,
            has_bias,
            use_areg=True,
            sync_k_loop=False,
        )
        bm = tsm * sm
        bn = tsn
        thrs = (sm * ks if (sm > 1 or ks > 1) else n_sgs) * 32
    else:
        tsm, tsn, bk, sm, ks, n_sgs = _select_swiglu_tile(m, k, n_out, group_size=0)
        kern = _get_hw_swiglu_kernel(
            bits, act_i8, tsm, tsn, bk, sm, ks, n_sgs, has_bias
        )
        bm = tsm * sm
        bn = tsn
        thrs = (sm * ks if (sm > 1 or ks > 1) else n_sgs) * 32

    inps = [x_in, q_gu, scale_gu]
    if s_act is not None:
        inps.append(s_act)
    if has_bias:
        inps.append(bias_gu)

    tiles_m = (m + bm - 1) // bm
    tiles_n = n_out // bn
    out2 = kern(
        inputs=inps,
        grid=(tiles_m * tiles_n * thrs, 1, 1),
        threadgroup=(thrs, 1, 1),
        output_shapes=[(m, n_out)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out2.reshape(*prefix, n_out)


@lru_cache(maxsize=16)
def _get_fused_swiglu_quant_i8_kernel(inter: int):
    """Single-pass vectorized `silu(gate) * up` + per-row dynamic symmetric INT8 quantization.

    Reads `[M, 2 * inter]` BF16 (`gate` in first `inter` cols, `up` in second `inter` cols)
    once into registers, computes exact BF16-rounded SwiGLU + rowwise absmax, and writes
    `[M, inter]` INT8 + `[M]` float32 scales directly for `down_proj`.
    """
    i4 = inter // 4
    # Exact 6-simdgroup divisor (192 threads, 5 bfloat4/thr, 0 branch divergence) for inter=3840.
    n_sgs = 6 if (i4 % 192 == 0) else 8
    tg = n_sgs * 32
    iters4 = (i4 + tg - 1) // tg
    exact_div = (i4 % tg) == 0
    g_open = "" if exact_div else "if (idx < I4) {"
    g_close = "" if exact_div else "}"
    sg_max_expr = "sg_max[0]"
    for idx_sg in range(1, n_sgs):
        sg_max_expr = f"max({sg_max_expr}, sg_max[{idx_sg}])"
    source = f"""
constexpr int I = {inter};
constexpr int I4 = {i4};
constexpr int TG = {tg};
constexpr int ITERS4 = {iters4};

const int row = threadgroup_position_in_grid.x;
const int tid = thread_position_in_threadgroup.x;
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;

const device bfloat4* gr4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I));
const device bfloat4* ur4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I) + I);
device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * I);

float4 vals[ITERS4];
float local_max = 0.0f;
#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * TG;
    {g_open}
        float4 g = float4(gr4[idx]);
        float4 u = float4(ur4[idx]);
        float4 s = float4(static_cast<bfloat4>((g / (1.0f + metal::exp(-g))) * u));
        vals[j] = s;
        float4 av = fabs(s);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    {g_close}
}}
local_max = simd_max(local_max);
threadgroup float sg_max[{n_sgs}];
if (lane == 0) sg_max[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = {sg_max_expr};
float sc = max(rmax / 127.0f, 1e-8f);
float inv_sc = 1.0f / sc;
if (tid == 0) S[row] = sc;

#pragma unroll
for (int j = 0; j < ITERS4; ++j) {{
    int idx = tid + j * TG;
    {g_open}
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(
            static_cast<int8_t>(qf.x),
            static_cast<int8_t>(qf.y),
            static_cast<int8_t>(qf.z),
            static_cast<int8_t>(qf.w)
        );
    {g_close}
}}
"""
    return (
        mx.fast.metal_kernel(
            name=f"cohere_fused_swiglu_quant_i8_{inter}_sg{n_sgs}",
            input_names=["GU"],
            output_names=["Q", "S"],
            source=source,
        ),
        tg,
    )


def fused_swiglu_quant_i8(gu: mx.array) -> tuple[mx.array, mx.array]:
    """Compute `silu(gate) * up` and rowwise symmetric INT8 quantize in a single Metal pass."""
    m, two_i = gu.shape
    inter = two_i >> 1
    if m == 0:
        return mx.zeros((0, inter), dtype=mx.int8), mx.zeros((0,), dtype=mx.float32)
    if (inter & 3) != 0:
        g = gu[:, :inter].astype(mx.float32)
        u = gu[:, inter:].astype(mx.float32)
        h = ((g / (1.0 + mx.exp(-g))) * u).astype(mx.bfloat16)
        return quantize_activations_row_i8(h)
    kern, tg = _get_fused_swiglu_quant_i8_kernel(inter)
    q, s = kern(
        inputs=[gu],
        grid=(m * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m, inter), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


def nax_quant_swiglu_to_i8(
    x_i8: mx.array,
    q_gu: mx.array,
    scale_gu: mx.array,
    bias_gu: mx.array | None,
    *,
    x_scale: mx.array,
) -> tuple[mx.array, mx.array]:
    """Mid/long-audio (`M >= 97`) split `gate_up` cooperative 64x64 NAX linear + fused SwiGLU->INT8.

    Halves register pressure vs dual-accumulator `dynk_swiglu` (`Dgate`+`Dup`) and eliminates
    the separate `quantize_activations_row_i8` launch before `down_proj`.
    """
    m = x_i8.shape[0]
    n_tot = q_gu.shape[0]
    has_bias = bias_gu is not None
    kern = _get_hw_dynk_linear_kernel(8, True, 64, 64, 2, 2, True, has_bias, False, False)
    inps = [x_i8, q_gu, scale_gu, x_scale]
    if has_bias:
        inps.append(bias_gu)
    tiles_m = (m + 63) // 64
    tiles_n = n_tot // 64
    gu = kern(
        inputs=inps,
        grid=(tiles_m * tiles_n * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n_tot)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return fused_swiglu_quant_i8(gu)


@lru_cache(maxsize=64)
def _get_hw_o_proj_from_heads_kernel(
    bits: int,
    heads: int,
    head_dim: int,
    tsm: int,
    tsn: int,
    n_sgs: int,
    has_bias: bool,
    has_res: bool,
):
    """Fused `[1, H, T, Dh] -> [1, T, N]` NAX quantized output projection (zero transpose copy)."""
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    is_4b = bits == 4
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    b_head_stride = "(DH >> 1)" if is_4b else "DH"

    inps = ["Y_IN", "B", "SW"]
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    auto idx = Dacc.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    float d = float(Dacc[i]) * SW[n_off + c];"""
    ]
    if has_bias:
        epi_lines.append("    d += float(BIAS[n_off + c]);")
    if has_res:
        epi_lines.append(
            "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
            "+ float(static_cast<bfloat>(d));"
        )
    epi_lines.append("    Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("}")
    epi_code = "\n".join(epi_lines)

    src = f"""
constexpr int H = {heads};
constexpr int DH = {head_dim};
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int N_SGS = {n_sgs};

const int M = Y_IN_shape[2];
const int N = B_shape[0];
const int K = H * DH;

const int tiles_m = (M + TSM - 1) / TSM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;

int m_off = tile_m * TSM;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, metal::dynamic_extent, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<N_SGS>> op;

a_t_ tA0((device bfloat*)(Y_IN + int64_t(m_off) * DH), extents_t(DH, rows), strides_t{{1, DH}});
b_t_ tB0({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(DH, TSN), strides_t{{1, K}});
auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

const bool full_m = (rows == TSM);
#pragma unroll
for (int h = 0; h < H; ++h) {{
    a_t_ tAh((device bfloat*)(Y_IN + (int64_t(h) * M + m_off) * DH), extents_t(DH, rows), strides_t{{1, DH}});
    b_t_ tBh({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride} + int64_t(h) * {b_head_stride}), extents_t(DH, TSN), strides_t{{1, K}});
    if (full_m) {{
        auto a = tAh.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tBh.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    }} else {{
        op.run(tAh, tBh, Dacc);
    }}
}}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_oproj_b{bits}_h{heads}_d{head_dim}_m{tsm}_n{tsn}_"
            f"s{n_sgs}_bi{int(has_bias)}_r{int(has_res)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


@lru_cache(maxsize=64)
def _get_hw_o_proj_splitk_kernel(
    bits: int,
    heads: int,
    head_dim: int,
    tsm: int,
    tsn: int,
    ks: int,
    has_bias: bool,
    has_res: bool,
):
    """Split-head (`KS`-way parallel across heads) `[1, H, T, Dh] -> [1, T, N]` NAX o_proj."""
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    is_4b = bits == 4
    b_ptr_cast = "(device uchar*)" if is_4b else "(device int8_t*)"
    b_row_stride = "(K >> 1)" if is_4b else "K"
    b_head_stride = "(DH >> 1)" if is_4b else "DH"
    h_per_sg = heads // ks

    inps = ["Y_IN", "B", "SW"]
    if has_bias:
        inps.append("BIAS")
    if has_res:
        inps.append("RES")

    epi_lines = [
        """
auto Dout = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
    auto idx = Dacc.get_multidimensional_index(i);
    int c = idx[0];
    int r = idx[1];
    float d = float(Dacc[i]) * SW[n_off + c];"""
    ]
    if has_bias:
        epi_lines.append("    d += float(BIAS[n_off + c]);")
    if has_res:
        epi_lines.append(
            "    if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) "
            "+ float(static_cast<bfloat>(d));"
        )
    epi_lines.append("    Dout[i] = static_cast<bfloat>(d);")
    epi_lines.append("}")
    epi_code = "\n".join(epi_lines)

    src = f"""
constexpr int H = {heads};
constexpr int DH = {head_dim};
constexpr int TSM = {tsm};
constexpr int TSN = {tsn};
constexpr int KS = {ks};
constexpr int H_PER_SG = {h_per_sg};

const int M = Y_IN_shape[2];
const int N = B_shape[0];
const int K = H * DH;

const int tiles_m = (M + TSM - 1) / TSM;
const int tgp = threadgroup_position_in_grid.x;
const int tile_m = tgp % tiles_m;
const int tile_n = tgp / tiles_m;
const int k_grp = simdgroup_index_in_threadgroup;

int m_off = tile_m * TSM;
if (m_off + TSM > M && M >= TSM) m_off = M - TSM;
const int rows = min(TSM, M - m_off);
const int n_off = tile_n * TSN;

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using b_t_ = metal::tensor<device {b_t}, extents_t, metal::tensor_inline>;
using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    TSM, TSN, metal::dynamic_extent, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

a_t_ tA0((device bfloat*)(Y_IN + int64_t(m_off) * DH), extents_t(DH, rows), strides_t{{1, DH}});
b_t_ tB0({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride}), extents_t(DH, TSN), strides_t{{1, K}});
auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
#pragma unroll
for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

const bool full_m = (rows == TSM);
const int h0 = k_grp * H_PER_SG;
#pragma unroll
for (int hh = 0; hh < H_PER_SG; ++hh) {{
    int h = h0 + hh;
    a_t_ tAh((device bfloat*)(Y_IN + (int64_t(h) * M + m_off) * DH), extents_t(DH, rows), strides_t{{1, DH}});
    b_t_ tBh({b_ptr_cast}(B + int64_t(n_off) * {b_row_stride} + int64_t(h) * {b_head_stride}), extents_t(DH, TSN), strides_t{{1, K}});
    if (full_m) {{
        auto a = tAh.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tBh.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    }} else {{
        op.run(tAh, tBh, Dacc);
    }}
}}

threadgroup float partials[(KS - 1) * TSM * TSN];
if (k_grp > 0) {{
    tg_f_t tP(partials + (k_grp - 1) * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
    Dacc.store(tP);
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (k_grp != 0) return;

for (int g = 0; g < KS - 1; ++g) {{
    tg_f_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{{1, TSN}});
    auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    part.load(tP);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
}}
{epi_code}
y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{{1, N}});
if (full_m) {{
    auto d = tY.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
}} else {{
    Dout.store(tY);
}}
"""
    return mx.fast.metal_kernel(
        name=(
            f"cohere_nax_oproj_sk_b{bits}_h{heads}_d{head_dim}_m{tsm}_n{tsn}_"
            f"k{ks}_bi{int(has_bias)}_r{int(has_res)}"
        ),
        input_names=inps,
        output_names=["Y"],
        source=src,
        header=_MPP_HEADER,
    )


def nax_quant_o_proj_from_heads(
    y_heads: mx.array,
    q_w: mx.array,
    scale: mx.array,
    *,
    bits: int,
    group_size: int = 0,
    bias: mx.array | None = None,
    residual: mx.array | None = None,
) -> mx.array | None:
    """Directly project SDPA `[1, H, T, Dh]` output via NAX without a transpose+copy kernel.

    Returns None when shape/quant config doesn't match the fast path so caller falls back cleanly.
    """
    if (
        y_heads.ndim != 4
        or y_heads.shape[0] != 1
        or y_heads.dtype != mx.bfloat16
        or group_size != 0
        or bits not in (4, 8)
    ):
        return None
    _, heads, t, dh = y_heads.shape
    n = q_w.shape[0]
    if (dh & 31) != 0 or (n & 31) != 0:
        return None
    if t == 0:
        return mx.zeros((1, 0, n), dtype=mx.bfloat16)

    res2 = residual.reshape(t, n) if residual is not None else None
    has_bias = bias is not None
    has_res = res2 is not None
    inps = [y_heads, q_w, scale]
    if has_bias:
        inps.append(bias)
    if has_res:
        inps.append(res2)

    if kernel_opt_enabled() and heads >= 4 and t <= 256:
        if t <= 96 and (heads % 8) == 0:
            tsm, tsn, ks = 16, 32, 8
        elif (heads % 4) == 0:
            tsm, tsn, ks = (16 if t <= 96 else 32), 32, 4
        else:
            tsm, tsn, ks = 0, 0, 0
        if ks > 0:
            kern = _get_hw_o_proj_splitk_kernel(
                bits, heads, dh, tsm, tsn, ks, has_bias, has_res
            )
            tiles_m = (t + tsm - 1) // tsm
            tiles_n = n // tsn
            thrs = ks * 32
            out2 = kern(
                inputs=inps,
                grid=(tiles_m * tiles_n * thrs, 1, 1),
                threadgroup=(thrs, 1, 1),
                output_shapes=[(t, n)],
                output_dtypes=[mx.bfloat16],
            )[0]
            return out2.reshape(1, t, n)

    tsm = 16 if t < 32 else (32 if t <= 96 else 64)
    tsn = 32
    n_sgs = 4
    kern = _get_hw_o_proj_from_heads_kernel(
        bits, heads, dh, tsm, tsn, n_sgs, has_bias, has_res
    )
    tiles_m = (t + tsm - 1) // tsm
    tiles_n = n // tsn
    thrs = n_sgs * 32
    out2 = kern(
        inputs=inps,
        grid=(tiles_m * tiles_n * thrs, 1, 1),
        threadgroup=(thrs, 1, 1),
        output_shapes=[(t, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out2.reshape(1, t, n)


@lru_cache(maxsize=16)
def _get_nax_flash_attn_dh160_kernel(
    bq: int,
    bk: int,
    n_sgs: int,
    single_pass: bool,
    scale_bits: float,
):
    """Metal 4 NAX bidirectional FlashAttention for head_dim=160 (zero padding).

    Eliminates MLX's silent 4-kernel unfused fallback on head_dim=160 (192 launches
    + 48 `[1, 8, T, T]` score buffers per 48-layer encoder pass -> 48 fused NAX
    launches with zero score buffers).
    """
    rows_per_sg = bq // n_sgs
    bk_iters = bk // 32
    scale_log2 = float(scale_bits) * 1.4426950408889634

    if single_pass:
        s_loads = "\n".join(
            f"        float s{j} = ((lane + {j * 32}) < T) ? (S_tg[r * BK + lane + {j * 32}] * SCALE_LOG2) : -INFINITY;"
            for j in range(bk_iters)
        )
        max_expr = "s0"
        for j in range(1, bk_iters):
            max_expr = f"max({max_expr}, s{j})"
        p_comp = "\n".join(
            f"        float p{j} = ((lane + {j * 32}) < T) ? metal::exp2(s{j} - rmax) : 0.0f;"
            for j in range(bk_iters)
        )
        sum_expr = " + ".join(f"p{j}" for j in range(bk_iters))
        p_stores = "\n".join(
            f"        P_tg[r * BK + lane + {j * 32}] = static_cast<bfloat>(p{j} * inv_sum);"
            for j in range(bk_iters)
        )
        p_zeros = "\n".join(
            f"        P_tg[r * BK + lane + {j * 32}] = bfloat(0.0f);"
            for j in range(bk_iters)
        )
        src = f"""
constexpr int BQ = {bq};
constexpr int BK = {bk};
constexpr int N_SGS = {n_sgs};
constexpr int ROWS_PER_SG = {rows_per_sg};
constexpr float SCALE_LOG2 = {scale_log2!r}f;

const int H = Q_shape[1];
const int T = Q_shape[2];

const int q_tile = threadgroup_position_in_grid.x;
const int h = threadgroup_position_in_grid.y;
const int b = threadgroup_position_in_grid.z;
const int sg = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;

const int q_off = q_tile * BQ;
const int rows = min(BQ, T - q_off);
const bool full_q = (rows == BQ);
const int64_t head_base = (int64_t(b) * H + h) * T * 160;

threadgroup float S_tg[BQ * BK];
threadgroup bfloat P_tg[BQ * BK];

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using qk_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using tg_s_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
using a_p_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
using b_v_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using out_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    BQ, BK, 160, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroups<N_SGS>> op_qk;

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    BQ, 160, BK, false, false, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroups<N_SGS>> op_pv;

qk_t tQ((device bfloat*)(Q + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{{1, 160}});
qk_t tK((device bfloat*)(K + head_base), extents_t(160, T), strides_t{{1, 160}});
tg_s_t tS(S_tg, extents_t(BK, BQ), strides_t{{1, BK}});

auto D_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
op_qk.run(tQ, tK, D_s);
D_s.store(tS);
threadgroup_barrier(mem_flags::mem_threadgroup);

const int r_start = sg * ROWS_PER_SG;
const int r_end = r_start + ROWS_PER_SG;
for (int r = r_start; r < r_end; ++r) {{
    if (r < rows) {{
{s_loads}
        float rmax = simd_max({max_expr});
{p_comp}
        float inv_sum = 1.0f / simd_sum({sum_expr});
{p_stores}
    }} else {{
{p_zeros}
    }}
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

a_p_t tP(P_tg, extents_t(BK, BQ), strides_t{{1, BK}});
b_v_t tV((device bfloat*)(V + head_base), extents_t(160, T), strides_t{{1, 160}});
auto D_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
op_pv.run(tP, tV, D_o);
auto Dout = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < D_o.get_capacity(); ++i) Dout[i] = static_cast<bfloat>(D_o[i]);
out_t tO((device bfloat*)(O + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{{1, 160}});
if (full_q) {{
    auto o_s = tO.template slice<160, BQ>(0, 0);
    Dout.store(o_s);
}} else {{
    Dout.store(tO);
}}
"""
    else:
        s_loads = "\n".join(
            f"            float s{j} = ((k_off + lane + {j * 32}) < T) ? (S_tg[r * BK + lane + {j * 32}] * SCALE_LOG2) : -INFINITY;"
            for j in range(bk_iters)
        )
        max_expr = "s0"
        for j in range(1, bk_iters):
            max_expr = f"max({max_expr}, s{j})"
        p_comp = "\n".join(
            f"            float p{j} = ((k_off + lane + {j * 32}) < T) ? metal::exp2(s{j} - m_new) : 0.0f;"
            for j in range(bk_iters)
        )
        sum_expr = " + ".join(f"p{j}" for j in range(bk_iters))
        p_stores = "\n".join(
            f"            P_tg[r * BK + lane + {j * 32}] = static_cast<bfloat>(p{j});"
            for j in range(bk_iters)
        )
        p_zeros = "\n".join(
            f"            P_tg[r * BK + lane + {j * 32}] = bfloat(0.0f);"
            for j in range(bk_iters)
        )
        src = f"""
constexpr int BQ = {bq};
constexpr int BK = {bk};
constexpr int N_SGS = {n_sgs};
constexpr int ROWS_PER_SG = {rows_per_sg};
constexpr float SCALE_LOG2 = {scale_log2!r}f;

const int H = Q_shape[1];
const int T = Q_shape[2];

const int q_tile = threadgroup_position_in_grid.x;
const int h = threadgroup_position_in_grid.y;
const int b = threadgroup_position_in_grid.z;
const int sg = simdgroup_index_in_threadgroup;
const int lane = thread_index_in_simdgroup;
const int tid = thread_position_in_threadgroup.x;

const int q_off = q_tile * BQ;
const int rows = min(BQ, T - q_off);
const bool full_q = (rows == BQ);
const int64_t head_base = (int64_t(b) * H + h) * T * 160;

threadgroup float S_tg[BQ * BK];
threadgroup bfloat P_tg[BQ * BK];
threadgroup float m_tg[BQ];
threadgroup float l_tg[BQ];
threadgroup float alpha_tg[BQ];

if (tid < BQ) {{
    m_tg[tid] = -INFINITY;
    l_tg[tid] = 0.0f;
    alpha_tg[tid] = 0.0f;
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

using extents_t = metal::dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using qk_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using tg_s_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
using a_p_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
using b_v_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
using out_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    BQ, BK, 160, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroups<N_SGS>> op_qk;

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    BQ, 160, BK, false, false, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroups<N_SGS>> op_pv;

qk_t tQ((device bfloat*)(Q + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{{1, 160}});
tg_s_t tS(S_tg, extents_t(BK, BQ), strides_t{{1, BK}});
a_p_t tP0(P_tg, extents_t(BK, BQ), strides_t{{1, BK}});
b_v_t tV0((device bfloat*)(V + head_base), extents_t(160, min(BK, T)), strides_t{{1, 160}});
auto O0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
#pragma unroll
for (uint16_t i = 0; i < O0.get_capacity(); ++i) O0[i] = 0.0f;

const int r_start = sg * ROWS_PER_SG;
const int r_end = r_start + ROWS_PER_SG;

for (int k_off = 0; k_off < T; k_off += BK) {{
    const int k_rows = min(BK, T - k_off);
    qk_t tK((device bfloat*)(K + head_base + int64_t(k_off) * 160), extents_t(160, k_rows), strides_t{{1, 160}});
    auto D_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    if (full_q && k_rows == BK) {{
        auto q_s = tQ.template slice<160, BQ>(0, 0);
        auto k_s = tK.template slice<160, BK>(0, 0);
        op_qk.run(q_s, k_s, D_s);
    }} else {{
        op_qk.run(tQ, tK, D_s);
    }}
    D_s.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = r_start; r < r_end; ++r) {{
        if (r < rows) {{
{s_loads}
            float rmax = simd_max({max_expr});
            float m_old = m_tg[r];
            float m_new = max(m_old, rmax);
            float alpha = (k_off == 0) ? 0.0f : metal::exp2(m_old - m_new);
{p_comp}
            float rsum = simd_sum({sum_expr});
            if (lane == 0) {{
                m_tg[r] = m_new;
                l_tg[r] = (k_off == 0) ? rsum : fma(l_tg[r], alpha, rsum);
                alpha_tg[r] = alpha;
            }}
{p_stores}
        }} else {{
{p_zeros}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_off > 0) {{
        #pragma unroll
        for (uint16_t i = 0; i < O0.get_capacity(); ++i) {{
            auto idx = O0.get_multidimensional_index(i);
            O0[i] *= alpha_tg[idx[1]];
        }}
    }}
    b_v_t tV((device bfloat*)(V + head_base + int64_t(k_off) * 160), extents_t(160, k_rows), strides_t{{1, 160}});
    if (k_rows == BK) {{
        auto p_s = tP0.template slice<BK, BQ>(0, 0);
        auto v_s = tV.template slice<160, BK>(0, 0);
        op_pv.run(p_s, v_s, O0);
    }} else {{
        op_pv.run(tP0, tV, O0);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
}}

if (tid < rows) {{
    l_tg[tid] = 1.0f / l_tg[tid];
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

auto Dout0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), bfloat>();
#pragma unroll
for (uint16_t i = 0; i < O0.get_capacity(); ++i) {{
    auto idx = O0.get_multidimensional_index(i);
    Dout0[i] = static_cast<bfloat>(O0[i] * l_tg[idx[1]]);
}}
out_t tO((device bfloat*)(O + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{{1, 160}});
if (full_q) {{
    auto o_s = tO.template slice<160, BQ>(0, 0);
    Dout0.store(o_s);
}} else {{
    Dout0.store(tO);
}}
"""
    return mx.fast.metal_kernel(
        name=f"cohere_nax_flash_d160_q{bq}_k{bk}_s{n_sgs}_sp{int(single_pass)}",
        input_names=["Q", "K", "V"],
        output_names=["O"],
        source=src,
        header=_MPP_HEADER,
    )


def nax_flash_attention_dh160(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    use_metal: bool | None = None,
) -> mx.array | None:
    """Fused M5 NAX bidirectional FlashAttention for `[B, H, T, 160]` BF16 inputs.

    Returns None when Metal/NAX is unavailable, `kernel_opt_enabled()` is False, or
    shapes/dtypes do not match the unmasked bidirectional `head_dim=160` fast path.
    """
    if not kernel_opt_enabled():
        return None
    if use_metal is False or not has_nax_support():
        return None
    if (
        q.ndim != 4
        or k.shape != q.shape
        or v.shape != q.shape
        or q.shape[3] != 160
        or q.dtype != mx.bfloat16
        or k.dtype != mx.bfloat16
        or v.dtype != mx.bfloat16
    ):
        return None
    b, h, t, dh = q.shape
    if b == 0 or h == 0 or t == 0:
        return mx.zeros_like(q)

    if t <= 64:
        bq, bk, n_sgs, single_pass = 16, 64, 2, True
    elif t <= 128:
        bq, bk, n_sgs, single_pass = 32, 128, 4, True
    elif t <= 256:
        bq, bk, n_sgs, single_pass = 16, 256, 4, True
    else:
        bq, bk, n_sgs, single_pass = 32, 128, 4, False

    kern = _get_nax_flash_attn_dh160_kernel(bq, bk, n_sgs, single_pass, float(scale))
    tiles_q = (t + bq - 1) // bq
    thrs = n_sgs * 32
    return kern(
        inputs=[q, k, v],
        grid=(tiles_q * thrs, h, b),
        threadgroup=(thrs, 1, 1),
        output_shapes=[(b, h, t, dh)],
        output_dtypes=[mx.bfloat16],
    )[0]


def precompile_nax_encoder_kernels() -> None:
    """Eagerly compile deferred NAX Metal pipelines on tiny dummy tensors during warmup.

    Prevents first-use Metal JIT compilation spikes (+3–10 ms) when the first real
    dictation crosses a sequence-length tier boundary (`T=65`, `T=97`, `T=129`, `T=257`).
    """
    if not (kernel_opt_enabled() and has_nax_support()):
        return
    scale = 160.0**-0.5
    q = mx.zeros((1, 1, 1, 160), dtype=mx.bfloat16)
    outs = []
    for bq, bk, n_sgs, single_pass in (
        (16, 64, 2, True),
        (32, 128, 4, True),
        (16, 256, 4, True),
        (32, 128, 4, False),
    ):
        kern = _get_nax_flash_attn_dh160_kernel(bq, bk, n_sgs, single_pass, scale)
        thrs = n_sgs * 32
        outs.append(
            kern(
                inputs=[q, q, q],
                grid=(thrs, 1, 1),
                threadgroup=(thrs, 1, 1),
                output_shapes=[(1, 1, 1, 160)],
                output_dtypes=[mx.bfloat16],
            )[0]
        )
    gu = mx.zeros((1, 7680), dtype=mx.bfloat16)
    q_sw, s_sw = fused_swiglu_quant_i8(gu)
    outs.extend((q_sw, s_sw))
    # Precompile split gate_up (has_bias=True) and long-audio QKV (has_bias=False) 64x64 NAX kernels.
    x_i8 = mx.zeros((1, 64), dtype=mx.int8)
    w_i8 = mx.zeros((64, 64), dtype=mx.int8)
    s_w = mx.ones((64,), dtype=mx.float32)
    s_a = mx.ones((1,), dtype=mx.float32)
    b_bf = mx.zeros((64,), dtype=mx.bfloat16)
    for has_bias in (True, False):
        lin_k = _get_hw_dynk_linear_kernel(8, True, 64, 64, 2, 2, True, has_bias, False, False)
        inps = [x_i8, w_i8, s_w, s_a, b_bf] if has_bias else [x_i8, w_i8, s_w, s_a]
        outs.append(
            lin_k(
                inputs=inps,
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 64)],
                output_dtypes=[mx.bfloat16],
            )[0]
        )
    mx.eval(*outs)
