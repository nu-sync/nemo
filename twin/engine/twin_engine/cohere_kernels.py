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
def _get_qkv_norm_rope_kernel(head_dim: int, eps_bits: float):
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
        name=f"cohere_fused_qkv_norm_rope_d{head_dim}",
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
    kern = _get_qkv_norm_rope_kernel(head_dim, float(eps))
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
    """Single-pass RMSNorm + per-row dynamic symmetric INT8 quantization (zero extra DRAM read)."""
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
threadgroup float sg_buf[4];
if (lane == 0) sg_buf[sg] = local_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
float sum_sq = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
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
if (lane == 0) sg_buf[sg] = local_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
float rmax = max(max(sg_buf[0], sg_buf[1]), max(sg_buf[2], sg_buf[3]));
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
    return mx.fast.metal_kernel(
        name=f"cohere_fused_rmsnorm_i8_d{d_model}",
        input_names=["X", "W"],
        output_names=["Q", "S"],
        source=source,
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
    kern = _get_rms_norm_quant_i8_kernel(d, float(eps))
    q, s = kern(
        inputs=[x2, weight],
        grid=(m * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, d), (m,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return q, s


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
        if (sm > 1 or ks > 1)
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
):
    a_t = "int8_t" if act_i8 else "bfloat"
    b_t = "metal::int4b_format" if bits == 4 else "int8_t"
    d_t = "int32_t" if act_i8 else "float"
    is_4b = bits == 4
    bm = tsm * sm
    use_coop = sm == 1 and ks == 1 and n_sgs > 1
    use_areg = False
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
        if (sm > 1 or ks > 1)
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


def _select_dynk_tile(m: int, n: int) -> tuple[int, int, int, int, bool]:
    """Select tuned `(TSM, TSN, SM, SN, use_coop)` for one-shot `dynamic_extent` K NAX.

    Uses cooperative 64x32 (`execution_simdgroups<4>`) so `tiles_n = N/32 >= 40` keeps
    all 40 M5 Max cores saturated even on `N = 1280` projections streaming cold DRAM weights.
    """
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
        # 32x32 split-K (KS=4, 12 KB partials <= 16 KB) eliminates the T=64->65 cliff on cold DRAM.
        return (32, 32, 64, 1, 4, 1)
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
    elif act_i8 and m > 96:
        # Long audio with INT8 activations: one-shot `dynamic_extent` K hardware-pipelined NAX.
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
        kern = _get_hw_linear_kernel(
            bits, act_i8, tsm, tsn, bk, sm, ks, n_sgs, has_bias, has_res, res_half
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
    elif act_i8 and m > 96:
        tsm, tsn, sm, sn, use_coop = _select_dynk_tile(m, n_out)
        kern = _get_hw_dynk_swiglu_kernel(
            bits, act_i8, tsm, tsn, sm, sn, use_coop, has_bias
        )
        bm = tsm if use_coop else tsm * sm
        bn = tsn if use_coop else tsn * sn
        thrs = sm * sn * 32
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
