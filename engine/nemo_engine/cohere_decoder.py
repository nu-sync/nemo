# Copyright (c) 2026 Nemo contributors.
# Licensed under the Apache License, Version 2.0.
"""Optimized 8-layer Cohere Transcribe 2 decoder kernels & exact speculative suffix repair.

Provides:
- Exact in-place weight fusions for the 8L GQA Transformer decoder:
  * Fused self-attention QKV projection (`1024 -> 2048`)
  * Fused MLP Gate+Up projection (`1024 -> 6144`)
  * All-8-layer stacked Cross-Attention KV mega-GEMM (`1024 -> 16384`, 16 GEMMs -> 1)
    + single-kernel cross-K RMSNorm & 8-layer transpose split
  * Sliced LM head (`norm + embed_tokens.as_linear` only on needed output positions)
  * Mask-free cross-attention (`cross_mask=None`) when all encoder frames are valid (`B=1`)
  * Zero-allocation `FastKVCache` avoiding 16x 256-slot zero-fills on 1-pass verify hits
- Apple M5 (`applegpu_g17+`) native hardware NAX (`mpp::tensor_ops::matmul2d` `bfloat x int8_t`)
  with fused residual add for `M >= 2` parallel verify/repair/cross-KV + threadgroup-cached fused
  RMSNorm/SwiGLU/residual rowwise-INT8 GEMV for `M = 1` greedy steps (same weights for both paths
  -> exact parity), with automatic clean fallback to fused BF16 or affine Q8 on M1-M4 Macs.
- Fused `qkv_norm_rope` and `cq_norm_transpose` Metal kernels collapsing split + QK-RMSNorm +
  NeoX RoPE + head transpose into single threadgroup-per-token kernels.
- Mathematically exact speculative suffix repair inside `verify_and_continue` (crushing
  mid-sentence punctuation/capitalization/filler rewind tails from ~30-60 ms down to ~4-6 ms
  while maintaining 100% bit-for-bit greedy argmax parity and <2 ms preemption checkpoints).
"""

from __future__ import annotations

from .protocol import Verification

from collections.abc import Callable, Sequence
import os
import re
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import vocabulary

_DECODER_MODE_VALUES = ("auto", "nax_i8", "bf16", "q8")
_STATIC_KV_CAP = 256
_MIN_REPAIR_SUFFIX = 3
_MAX_REPAIR_PASSES = 4
_ANCHOR_WINDOW = 10
_DELETION_LOOKAHEAD = 4

_SWIGLU_FN = mx.compile(lambda g, u: nn.silu(g) * u, shapeless=True)

_HDR_STD = """
#include <metal_stdlib>
using namespace metal;
"""

_HDR_NAX = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

_MPP_SUPPORTED_CACHE: bool | None = None
_KERNEL_CACHE: dict[str, Any] = {}


def _fast_decoder_kernels_enabled() -> bool:
    """Env gate for exact M5 decoder kernel optimizations (default enabled; set '0' for baseline)."""
    return os.environ.get("NEMO_COHERE_DECODER_FAST_KERNELS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _select_nax_tile(out_dim: int, *, fast_kernels: bool) -> tuple[int, int, int]:
    """Select exact NAX matmul2d (bm, bn, nsg) tile maximizing M5 40-core occupancy."""
    if not fast_kernels:
        return 32, 64, 4
    if out_dim >= 4096:
        return 32, 128, 4
    return 32, 32, 4


class FastKVCache:
    """Zero-allocation prefill KV cache; grows progressively (32 -> 128 -> 256) on continuation."""

    step = 256
    _step_schedule = (32, 128, 256)

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self._grow_count: int = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        seq_len = int(keys.shape[2])
        if self.keys is None:
            # Zero-copy prefill/verify: avoids 16x mx.zeros + 16x scatter writes on verify hits.
            self.keys = keys
            self.values = values
            self.offset = seq_len
            return keys, values

        prev = self.offset
        new_offset = prev + seq_len
        cap = int(self.keys.shape[2])
        if new_offset > cap:
            b, n_kv_heads, _, k_dim = keys.shape
            v_dim = values.shape[3]
            cur_step = self._step_schedule[
                min(self._grow_count, len(self._step_schedule) - 1)
            ]
            self._grow_count += 1
            # Because we slice to `:prev` when `prev < cap`, we need at least `seq_len`
            # (`new_offset - prev`) fresh slots, not `new_offset - cap`.
            n_steps = (cur_step + seq_len - 1) // cur_step
            pad_len = n_steps * cur_step
            new_k = mx.zeros((b, n_kv_heads, pad_len, k_dim), keys.dtype)
            new_v = mx.zeros((b, n_kv_heads, pad_len, v_dim), values.dtype)
            if prev == 0:
                self.keys = new_k
                self.values = new_v
            elif prev < cap:
                self.keys = mx.concatenate([self.keys[..., :prev, :], new_k], axis=2)
                self.values = mx.concatenate([self.values[..., :prev, :], new_v], axis=2)
            else:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)

        self.keys[..., prev:new_offset, :] = keys
        self.values[..., prev:new_offset, :] = values
        self.offset = new_offset
        return self.keys[..., :new_offset, :], self.values[..., :new_offset, :]

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        return n

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.keys is None

    def is_trimmable(self) -> bool:
        return True

    @property
    def state(self) -> tuple[mx.array, mx.array]:
        assert self.keys is not None and self.values is not None
        if self.offset == self.keys.shape[2]:
            return self.keys, self.values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    @state.setter
    def state(self, v: tuple[mx.array, mx.array]) -> None:
        self.keys, self.values = v
        self.offset = int(self.keys.shape[2])

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def resolve_decoder_mode(quantize: bool, mode: str | None = None) -> str:
    """Resolve effective decoder backend: 'nax_i8', 'bf16', or 'q8'."""
    raw = (
        os.environ.get("NEMO_COHERE_DECODER_MODE", "auto")
        if mode is None
        else mode
    ).strip().lower() or "auto"
    if raw not in _DECODER_MODE_VALUES:
        raise ValueError(
            f"Unsupported NEMO_COHERE_DECODER_MODE={raw!r}; expected one of {_DECODER_MODE_VALUES}"
        )
    if raw == "auto":
        if not quantize:
            return "bf16"
        return "nax_i8" if supports_m5_nax() else "q8"
    if raw == "nax_i8" and not supports_m5_nax():
        return "q8" if quantize else "bf16"
    return raw


def supports_m5_nax() -> bool:
    """Return True iff running on Apple M5+ (`applegpu_g17+`) with working MPP matmul2d."""
    global _MPP_SUPPORTED_CACHE
    if _MPP_SUPPORTED_CACHE is not None:
        return _MPP_SUPPORTED_CACHE
    try:
        from . import cohere_kernels

        cached_probe = getattr(cohere_kernels, "has_metal4_nax", None)
        if callable(cached_probe):
            _MPP_SUPPORTED_CACHE = bool(cached_probe())
            return _MPP_SUPPORTED_CACHE
        if getattr(cohere_kernels, "_NAX_SUPPORT_CACHE", None) is not None:
            _MPP_SUPPORTED_CACHE = bool(cohere_kernels._NAX_SUPPORT_CACHE)
            return _MPP_SUPPORTED_CACHE
    except Exception:
        pass
    try:
        info = mx.device_info()
        arch = str(info.get("architecture", ""))
        m = re.search(r"applegpu_g(\d+)", arch)
        if m is None or int(m.group(1)) < 17:
            _MPP_SUPPORTED_CACHE = False
            return False
        # Compile & execute the real NAX bfloat x int8_t matmul2d kernel on a tiny 2x64 tile
        # so both MPP availability and actual NAX instruction execution are verified once.
        k = _nax_i8_kernel(add_res=False, bm=32, bn=64, nsg=4)
        probe = k(
            inputs=[
                mx.ones((2, 64), dtype=mx.bfloat16),
                mx.ones((64, 64), dtype=mx.int8),
                mx.ones((64,), dtype=mx.float32),
            ],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2, 64)],
            output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(probe)
        if abs(float(probe[0, 0].item()) - 64.0) > 1.0:
            _MPP_SUPPORTED_CACHE = False
            return False
        _MPP_SUPPORTED_CACHE = True
    except Exception:
        _MPP_SUPPORTED_CACHE = False
    return _MPP_SUPPORTED_CACHE


def _get_kernel(key: str, builder: Callable[[], Any]) -> Any:
    k = _KERNEL_CACHE.get(key)
    if k is None:
        k = builder()
        _KERNEL_CACHE[key] = k
    return k


def _nax_i8_kernel(*, add_res: bool = False, bm: int = 32, bn: int = 64, nsg: int = 4):
    key = f"nax_i8_{bm}x{bn}_sg{nsg}_res{int(add_res)}"

    def _build():
        if add_res:
            epi_expr = (
                "Dout[i] = (gr < M && gc < N) ? "
                "bfloat(fma(acc[i], scales[gc], float(res[int64_t(gr) * N + gc]))) : bfloat(0.0f);"
            )
        else:
            epi_expr = "Dout[i] = (gc < N) ? bfloat(acc[i] * scales[gc]) : bfloat(0.0f);"
        in_names = ["x", "res", "wq", "scales"] if add_res else ["x", "wq", "scales"]
        src = f"""
        constexpr int BM = {bm};
        constexpr int BN = {bn};
        constexpr int NSG = {nsg};
        const int M = x_shape[0];
        const int K = x_shape[1];
        const int N = wq_shape[0];
        const int n0 = int(threadgroup_position_in_grid.x) * BN;
        const int m0 = int(threadgroup_position_in_grid.y) * BM;
        if (m0 >= M || n0 >= N) return;

        device bfloat* x_ptr = const_cast<device bfloat*>(x);
        device int8_t* wq_ptr = const_cast<device int8_t*>(wq);
        device bfloat* out_ptr = out;

        auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            x_ptr, dextents<int32_t, 2>(K, M)
        );
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            wq_ptr, dextents<int32_t, 2>(K, N)
        );

        constexpr auto desc = matmul2d_descriptor(
            BM, BN, static_cast<int>(metal::dynamic_extent),
            false, true, false,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc, execution_simdgroups<NSG>> mm;
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        auto acc = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        mm.run(sA, sB, acc);

        auto Dout = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), bfloat>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
            if (acc.is_valid_element(i)) {{
                auto idx = acc.get_multidimensional_index(i);
                int gr = m0 + idx[1];
                int gc = n0 + idx[0];
                {epi_expr}
            }}
        }}
        const int rows = min(BM, M - m0);
        const int cols = min(BN, N - n0);
        auto tY = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            out_ptr + int64_t(m0) * N + n0,
            dextents<int32_t, 2>(cols, rows),
            metal::array<int32_t, 2>{{1, N}}
        );
        if (rows == BM && cols == BN) {{
            auto d = tY.template slice<BN, BM>(0, 0);
            Dout.store(d);
        }} else {{
            Dout.store(tY);
        }}
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_{key}",
            input_names=in_names,
            output_names=["out"],
            header=_HDR_NAX,
            source=src,
        )

    return _get_kernel(key, _build)


def _i8_gemv_rmsnorm_kernel(eps: float, *, swiglu: bool = False):
    key = f"i8_gv_rn_{int(swiglu)}_{eps:.12e}"

    def _build():
        rps = 2 if swiglu else 4
        nsg = 8
        if swiglu:
            body = f"""
            constexpr int RPS = {rps};
            constexpr int NSG = {nsg};
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int I = wq_shape[0] >> 1;
            const int tid = int(thread_index_in_threadgroup);
            const int sgid = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
            const int row_m = int(threadgroup_position_in_grid.y);

            threadgroup bfloat4 x_tg[768];
            threadgroup float sg_ss[NSG];
            const int K4 = K >> 2;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + row_m * K);
            const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(nw);

            float local_ss = 0.0f;
            for (int k = tid; k < K4; k += NSG * 32) {{
                float4 xv = float4(xp[k]);
                local_ss += dot(xv, xv);
                x_tg[k] = xp[k];
            }}
            float sg_s = simd_sum(local_ss);
            if (lane == 0) sg_ss[sgid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < NSG; ++s) tot_ss += sg_ss[s];
            float inv_rms = rsqrt(tot_ss / float(K) + {eps:.16e}f);
            for (int k = tid; k < K4; k += NSG * 32) {{
                x_tg[k] = bfloat4(float4(x_tg[k]) * inv_rms * float4(nwp[k]));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (base_n >= I || row_m >= M) return;
            float4 ag0[RPS], ag1[RPS], au0[RPS], au1[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                ag0[r] = 0.0f; ag1[r] = 0.0f; au0[r] = 0.0f; au1[r] = 0.0f;
            }}
            const device char4* wg[RPS];
            const device char4* wu[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                int rn = min(base_n + r, I - 1);
                wg[r] = reinterpret_cast<const device char4*>(wq + rn * K);
                wu[r] = reinterpret_cast<const device char4*>(wq + (rn + I) * K);
            }}
            for (int k = lane; k < K4; k += 64) {{
                float4 xv0 = float4(x_tg[k]);
                float4 xv1 = float4(x_tg[k + 32]);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPS; ++r) {{
                    ag0[r] = fma(xv0, float4(wg[r][k]), ag0[r]);
                    ag1[r] = fma(xv1, float4(wg[r][k + 32]), ag1[r]);
                    au0[r] = fma(xv0, float4(wu[r][k]), au0[r]);
                    au1[r] = fma(xv1, float4(wu[r][k + 32]), au1[r]);
                }}
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                float4 fg = ag0[r] + ag1[r];
                float4 fu = au0[r] + au1[r];
                int rn = base_n + r;
                float g = simd_sum(fg.x + fg.y + fg.z + fg.w) * scales[min(rn, I - 1)];
                float u = simd_sum(fu.x + fu.y + fu.z + fu.w) * scales[min(rn, I - 1) + I];
                if (lane == 0 && rn < I) {{
                    out[row_m * I + rn] = bfloat((g / (1.0f + exp(-g))) * u);
                }}
            }}
            """
        else:
            body = f"""
            constexpr int RPS = {rps};
            constexpr int NSG = {nsg};
            const int M = x_shape[0];
            const int K = x_shape[1];
            const int N = wq_shape[0];
            const int tid = int(thread_index_in_threadgroup);
            const int sgid = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
            const int row_m = int(threadgroup_position_in_grid.y);

            threadgroup bfloat4 x_tg[768];
            threadgroup float sg_ss[NSG];
            const int K4 = K >> 2;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + row_m * K);
            const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(nw);

            float local_ss = 0.0f;
            for (int k = tid; k < K4; k += NSG * 32) {{
                float4 xv = float4(xp[k]);
                local_ss += dot(xv, xv);
                x_tg[k] = xp[k];
            }}
            float sg_s = simd_sum(local_ss);
            if (lane == 0) sg_ss[sgid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < NSG; ++s) tot_ss += sg_ss[s];
            float inv_rms = rsqrt(tot_ss / float(K) + {eps:.16e}f);
            for (int k = tid; k < K4; k += NSG * 32) {{
                x_tg[k] = bfloat4(float4(x_tg[k]) * inv_rms * float4(nwp[k]));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (base_n >= N || row_m >= M) return;
            float4 a0[RPS], a1[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{ a0[r] = 0.0f; a1[r] = 0.0f; }}
            const device char4* wp[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                int rn = min(base_n + r, N - 1);
                wp[r] = reinterpret_cast<const device char4*>(wq + rn * K);
            }}
            for (int k = lane; k < K4; k += 64) {{
                float4 xv0 = float4(x_tg[k]);
                float4 xv1 = float4(x_tg[k + 32]);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPS; ++r) {{
                    a0[r] = fma(xv0, float4(wp[r][k]), a0[r]);
                    a1[r] = fma(xv1, float4(wp[r][k + 32]), a1[r]);
                }}
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                float4 fa = a0[r] + a1[r];
                float tot = simd_sum(fa.x + fa.y + fa.z + fa.w);
                int rn = base_n + r;
                if (lane == 0 && rn < N) {{
                    out[row_m * N + rn] = bfloat(tot * scales[rn]);
                }}
            }}
            """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_i8_rn_{int(swiglu)}",
            input_names=["x", "nw", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=body,
        )

    return _get_kernel(key, _build)


def _i8_gemv_res_kernel():
    def _build():
        src = """
        constexpr int RPS = 4;
        constexpr int NSG = 8;
        const int M = x_shape[0];
        const int K = x_shape[1];
        const int N = wq_shape[0];
        const int tid = int(thread_index_in_threadgroup);
        const int sgid = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
        const int row_m = int(threadgroup_position_in_grid.y);

        threadgroup bfloat4 x_tg[768];
        const int K4 = K >> 2;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + row_m * K);
        for (int k = tid; k < K4; k += NSG * 32) {
            x_tg[k] = xp[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (base_n >= N || row_m >= M) return;
        float4 a0[RPS], a1[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
        const device char4* wp[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            int rn = min(base_n + r, N - 1);
            wp[r] = reinterpret_cast<const device char4*>(wq + rn * K);
        }
        for (int k = lane; k < K4; k += 64) {
            float4 xv0 = float4(x_tg[k]);
            float4 xv1 = float4(x_tg[k + 32]);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                a0[r] = fma(xv0, float4(wp[r][k]), a0[r]);
                a1[r] = fma(xv1, float4(wp[r][k + 32]), a1[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            float4 fa = a0[r] + a1[r];
            float tot = simd_sum(fa.x + fa.y + fa.z + fa.w);
            int rn = base_n + r;
            if (lane == 0 && rn < N) {
                out[row_m * N + rn] = bfloat(fma(tot, scales[rn], float(res[row_m * N + rn])));
            }
        }
        """
        return mx.fast.metal_kernel(
            name="nemo_dec_i8_res",
            input_names=["x", "res", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel("i8_gv_res", _build)


def _i8_gemv_plain_kernel():
    def _build():
        src = """
        constexpr int RPS = 4;
        constexpr int NSG = 8;
        const int M = x_shape[0];
        const int K = x_shape[1];
        const int N = wq_shape[0];
        const int tid = int(thread_index_in_threadgroup);
        const int sgid = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
        const int row_m = int(threadgroup_position_in_grid.y);

        threadgroup bfloat4 x_tg[768];
        const int K4 = K >> 2;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + row_m * K);
        for (int k = tid; k < K4; k += NSG * 32) {
            x_tg[k] = xp[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (base_n >= N || row_m >= M) return;
        float4 a0[RPS], a1[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
        const device char4* wp[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            int rn = min(base_n + r, N - 1);
            wp[r] = reinterpret_cast<const device char4*>(wq + rn * K);
        }
        for (int k = lane; k < K4; k += 64) {
            float4 xv0 = float4(x_tg[k]);
            float4 xv1 = float4(x_tg[k + 32]);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                a0[r] = fma(xv0, float4(wp[r][k]), a0[r]);
                a1[r] = fma(xv1, float4(wp[r][k + 32]), a1[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            float4 fa = a0[r] + a1[r];
            float tot = simd_sum(fa.x + fa.y + fa.z + fa.w);
            int rn = base_n + r;
            if (lane == 0 && rn < N) {
                out[row_m * N + rn] = bfloat(tot * scales[rn]);
            }
        }
        """
        return mx.fast.metal_kernel(
            name="nemo_dec_i8_plain",
            input_names=["x", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel("i8_gv_plain", _build)


def _fused_qkv_norm_rope_kernel(
    heads: int, kv_heads: int, head_dim: int, eps: float
):
    assert head_dim == 128, "fused_qkv_norm_rope expects head_dim=128"
    total_heads = heads + 2 * kv_heads
    key = f"qkv_nr_{heads}_{kv_heads}_{head_dim}_{eps:.12e}"

    def _build():
        in_stride = total_heads * head_dim
        k_end = heads + kv_heads
        src = f"""
        const int T = qkv_shape[1];
        const int t = int(threadgroup_position_in_grid.x);
        if (t >= T) return;
        const int h = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int pos = offset_arr[offset_arr_shape[0] == 1 ? 0 : t] + t;
        const int i0 = lane;
        const int i1 = lane + 32;
        const int base_in = t * {in_stride} + h * 128;

        if (h < {k_end}) {{
            const device bfloat* srcp = qkv + base_in;
            const device bfloat* nw = (h < {heads}) ? q_nw : k_nw;

            float x0 = float(srcp[i0]);
            float x1 = float(srcp[i1]);
            float y0 = float(srcp[i0 + 64]);
            float y1 = float(srcp[i1 + 64]);

            float ss = simd_sum(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
            float inv_rms = rsqrt(ss * (1.0f / 128.0f) + {eps:.16e}f);

            float nx0 = float(bfloat(x0 * inv_rms * float(nw[i0])));
            float nx1 = float(bfloat(x1 * inv_rms * float(nw[i1])));
            float ny0 = float(bfloat(y0 * inv_rms * float(nw[i0 + 64])));
            float ny1 = float(bfloat(y1 * inv_rms * float(nw[i1 + 64])));

            float freq0 = float(pos) * inv_freq[i0];
            float freq1 = float(pos) * inv_freq[i1];
            float c0, c1;
            float s0 = metal::sincos(freq0, c0);
            float s1 = metal::sincos(freq1, c1);

            bfloat rx0 = bfloat(nx0 * c0 - ny0 * s0);
            bfloat ry0 = bfloat(ny0 * c0 + nx0 * s0);
            bfloat rx1 = bfloat(nx1 * c1 - ny1 * s1);
            bfloat ry1 = bfloat(ny1 * c1 + nx1 * s1);

            if (h < {heads}) {{
                device bfloat* dst = q_out + (h * T + t) * 128;
                dst[i0] = rx0; dst[i1] = rx1; dst[i0 + 64] = ry0; dst[i1 + 64] = ry1;
            }} else {{
                int kh = h - {heads};
                device bfloat* dst = k_out + (kh * T + t) * 128;
                dst[i0] = rx0; dst[i1] = rx1; dst[i0 + 64] = ry0; dst[i1 + 64] = ry1;
            }}
        }} else {{
            int vh = h - {k_end};
            const device bfloat4* srcp = reinterpret_cast<const device bfloat4*>(qkv + base_in);
            device bfloat4* dstp = reinterpret_cast<device bfloat4*>(v_out + (vh * T + t) * 128);
            dstp[lane] = srcp[lane];
        }}
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_qkv_nr_{heads}_{kv_heads}",
            input_names=["qkv", "q_nw", "k_nw", "inv_freq", "offset_arr"],
            output_names=["q_out", "k_out", "v_out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel(key, _build), total_heads * 32


def _fused_cq_norm_transpose_kernel(heads: int, head_dim: int, eps: float):
    assert head_dim == 128
    key = f"cq_nt_{heads}_{head_dim}_{eps:.12e}"

    def _build():
        in_stride = heads * head_dim
        src = f"""
        const int T = cq_shape[1];
        const int t = int(threadgroup_position_in_grid.x);
        if (t >= T) return;
        const int h = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const device bfloat4* srcp = reinterpret_cast<const device bfloat4*>(cq + t * {in_stride} + h * 128);
        const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(q_nw);
        device bfloat4* dstp = reinterpret_cast<device bfloat4*>(out + (h * T + t) * 128);

        float4 v = float4(srcp[lane]);
        float ss = simd_sum(dot(v, v));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + {eps:.16e}f);
        dstp[lane] = bfloat4(v * inv_rms * float4(nwp[lane]));
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_cq_nt_{heads}",
            input_names=["cq", "q_nw"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel(key, _build), heads * 32


def _fused_cross_kv_split_kernel(n_layers: int, heads: int, head_dim: int, eps: float):
    """Single-kernel K-RMSNorm + transpose + V-transpose across all 8 layers from cross_kv_mega!"""
    assert head_dim == 128
    key = f"ckv_split_{n_layers}_{heads}_{head_dim}_{eps:.12e}"

    def _build():
        q_dim = heads * head_dim
        half = n_layers * q_dim
        total_dim = 2 * half
        src = f"""
        const int S = kv_all_shape[1];
        const int s = int(threadgroup_position_in_grid.x);
        const int layer = int(threadgroup_position_in_grid.y);
        if (s >= S || layer >= {n_layers}) return;
        const int h = int(simdgroup_index_in_threadgroup); // 0..heads-1
        const int lane = int(thread_index_in_simdgroup);

        const int base_s = s * {total_dim} + layer * {q_dim} + h * 128;
        const device bfloat4* kp = reinterpret_cast<const device bfloat4*>(kv_all + base_s);
        const device bfloat4* vp = reinterpret_cast<const device bfloat4*>(kv_all + base_s + {half});
        const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(ck_nw + layer * 128);

        const int dst_off = ((layer * {heads} + h) * S + s) * 128;
        device bfloat4* k_dst = reinterpret_cast<device bfloat4*>(k_out + dst_off);
        device bfloat4* v_dst = reinterpret_cast<device bfloat4*>(v_out + dst_off);

        float4 kv = float4(kp[lane]);
        float ss = simd_sum(dot(kv, kv));
        float inv_rms = rsqrt(ss * (1.0f / 128.0f) + {eps:.16e}f);
        k_dst[lane] = bfloat4(kv * inv_rms * float4(nwp[lane]));
        v_dst[lane] = vp[lane];
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_ckv_split_{n_layers}_{heads}",
            input_names=["kv_all", "ck_nw"],
            output_names=["k_out", "v_out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel(key, _build), heads * 32


def _i8_gemv_rmsnorm_v16_kernel(
    eps: float, *, swiglu: bool = False, k_max: int = 1024
):
    """Fused RMSNorm + 16-byte (int4) coalesced rowwise-INT8 GEMV (+ optional SwiGLU) for M=1."""
    tg_vecs = 256 if k_max <= 1024 else 768
    key = f"i8_gv_rn_v16_{int(swiglu)}_{tg_vecs}_{eps:.12e}"

    def _build():
        rps = 2 if swiglu else 4
        nsg = 8
        if swiglu:
            body = f"""
            constexpr int RPS = {rps};
            constexpr int NSG = {nsg};
            const int K = x_shape[1];
            const int I = wq_shape[0] >> 1;
            const int tid = int(thread_index_in_threadgroup);
            const int sgid = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;

            threadgroup bfloat4 x_tg[{tg_vecs}];
            threadgroup float sg_ss[NSG];
            const int K4 = K >> 2;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x);
            const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(nw);

            float local_ss = 0.0f;
            for (int k = tid; k < K4; k += NSG * 32) {{
                float4 xv = float4(xp[k]);
                local_ss += dot(xv, xv);
                x_tg[k] = xp[k];
            }}
            float sg_s = simd_sum(local_ss);
            if (lane == 0) sg_ss[sgid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < NSG; ++s) tot_ss += sg_ss[s];
            float inv_rms = rsqrt(tot_ss / float(K) + {eps:.16e}f);
            for (int k = tid; k < K4; k += NSG * 32) {{
                x_tg[k] = bfloat4(float4(x_tg[k]) * inv_rms * float4(nwp[k]));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (base_n >= I) return;
            float4 ag[RPS], au[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{ ag[r] = 0.0f; au[r] = 0.0f; }}
            const device int4* wg[RPS];
            const device int4* wu[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                int rn = min(base_n + r, I - 1);
                wg[r] = reinterpret_cast<const device int4*>(wq + int64_t(rn) * K);
                wu[r] = reinterpret_cast<const device int4*>(wq + int64_t(rn + I) * K);
            }}
            const int K16 = K >> 4;
            for (int k = lane; k < K16; k += 32) {{
                int k4 = k << 2;
                float4 x0 = float4(x_tg[k4]);
                float4 x1 = float4(x_tg[k4 + 1]);
                float4 x2 = float4(x_tg[k4 + 2]);
                float4 x3 = float4(x_tg[k4 + 3]);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPS; ++r) {{
                    int4 g16 = wg[r][k];
                    int4 u16 = wu[r][k];
                    ag[r] = fma(x0, float4(as_type<char4>(g16.x)), ag[r]);
                    ag[r] = fma(x1, float4(as_type<char4>(g16.y)), ag[r]);
                    ag[r] = fma(x2, float4(as_type<char4>(g16.z)), ag[r]);
                    ag[r] = fma(x3, float4(as_type<char4>(g16.w)), ag[r]);
                    au[r] = fma(x0, float4(as_type<char4>(u16.x)), au[r]);
                    au[r] = fma(x1, float4(as_type<char4>(u16.y)), au[r]);
                    au[r] = fma(x2, float4(as_type<char4>(u16.z)), au[r]);
                    au[r] = fma(x3, float4(as_type<char4>(u16.w)), au[r]);
                }}
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                int rn = base_n + r;
                float g = simd_sum(ag[r].x + ag[r].y + ag[r].z + ag[r].w) * scales[min(rn, I - 1)];
                float u = simd_sum(au[r].x + au[r].y + au[r].z + au[r].w) * scales[min(rn, I - 1) + I];
                if (lane == 0 && rn < I) {{
                    out[rn] = bfloat((g / (1.0f + exp(-g))) * u);
                }}
            }}
            """
        else:
            body = f"""
            constexpr int RPS = {rps};
            constexpr int NSG = {nsg};
            const int K = x_shape[1];
            const int N = wq_shape[0];
            const int tid = int(thread_index_in_threadgroup);
            const int sgid = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;

            threadgroup bfloat4 x_tg[{tg_vecs}];
            threadgroup float sg_ss[NSG];
            const int K4 = K >> 2;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x);
            const device bfloat4* nwp = reinterpret_cast<const device bfloat4*>(nw);

            float local_ss = 0.0f;
            for (int k = tid; k < K4; k += NSG * 32) {{
                float4 xv = float4(xp[k]);
                local_ss += dot(xv, xv);
                x_tg[k] = xp[k];
            }}
            float sg_s = simd_sum(local_ss);
            if (lane == 0) sg_ss[sgid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_ss = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < NSG; ++s) tot_ss += sg_ss[s];
            float inv_rms = rsqrt(tot_ss / float(K) + {eps:.16e}f);
            for (int k = tid; k < K4; k += NSG * 32) {{
                x_tg[k] = bfloat4(float4(x_tg[k]) * inv_rms * float4(nwp[k]));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (base_n >= N) return;
            float4 acc[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;
            const device int4* wp[RPS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                int rn = min(base_n + r, N - 1);
                wp[r] = reinterpret_cast<const device int4*>(wq + int64_t(rn) * K);
            }}
            const int K16 = K >> 4;
            for (int k = lane; k < K16; k += 32) {{
                int k4 = k << 2;
                float4 x0 = float4(x_tg[k4]);
                float4 x1 = float4(x_tg[k4 + 1]);
                float4 x2 = float4(x_tg[k4 + 2]);
                float4 x3 = float4(x_tg[k4 + 3]);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPS; ++r) {{
                    int4 w16 = wp[r][k];
                    acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
                    acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
                    acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
                    acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
                }}
            }}
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {{
                float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
                int rn = base_n + r;
                if (lane == 0 && rn < N) {{
                    out[rn] = bfloat(tot * scales[rn]);
                }}
            }}
            """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_i8_rn_v16_{int(swiglu)}_{tg_vecs}",
            input_names=["x", "nw", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=body,
        )

    return _get_kernel(key, _build)


def _i8_gemv_res_v16_kernel():
    """Zero-TG-memory, 16-byte (int4) coalesced rowwise-INT8 GEMV + residual add for M=1."""

    def _build():
        src = """
        constexpr int RPS = 2;
        constexpr int NSG = 8;
        const int K = x_shape[1];
        const int N = wq_shape[0];
        const int sgid = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
        if (base_n >= N) return;

        const int K16 = K >> 4;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x);

        float4 acc[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;

        const device int4* wp[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            int rn = min(base_n + r, N - 1);
            wp[r] = reinterpret_cast<const device int4*>(wq + int64_t(rn) * K);
        }

        for (int k = lane; k < K16; k += 32) {
            int k4 = k << 2;
            float4 x0 = float4(xp[k4]);
            float4 x1 = float4(xp[k4 + 1]);
            float4 x2 = float4(xp[k4 + 2]);
            float4 x3 = float4(xp[k4 + 3]);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                int4 w16 = wp[r][k];
                acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
                acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
                acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
                acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
            int rn = base_n + r;
            if (lane == 0 && rn < N) {
                out[rn] = bfloat(fma(tot, scales[rn], float(res[rn])));
            }
        }
        """
        return mx.fast.metal_kernel(
            name="nemo_dec_i8_res_v16",
            input_names=["x", "res", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel("i8_gv_res_v16", _build)


def _i8_gemv_plain_v16_kernel():
    """Zero-TG-memory, 16-byte (int4) coalesced rowwise-INT8 GEMV for M=1."""

    def _build():
        src = """
        constexpr int RPS = 2;
        constexpr int NSG = 8;
        const int K = x_shape[1];
        const int N = wq_shape[0];
        const int sgid = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int base_n = (int(threadgroup_position_in_grid.x) * NSG + sgid) * RPS;
        if (base_n >= N) return;

        const int K16 = K >> 4;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x);

        float4 acc[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;

        const device int4* wp[RPS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            int rn = min(base_n + r, N - 1);
            wp[r] = reinterpret_cast<const device int4*>(wq + int64_t(rn) * K);
        }

        for (int k = lane; k < K16; k += 32) {
            int k4 = k << 2;
            float4 x0 = float4(xp[k4]);
            float4 x1 = float4(xp[k4 + 1]);
            float4 x2 = float4(xp[k4 + 2]);
            float4 x3 = float4(xp[k4 + 3]);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                int4 w16 = wp[r][k];
                acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
                acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
                acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
                acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
            int rn = base_n + r;
            if (lane == 0 && rn < N) {
                out[rn] = bfloat(tot * scales[rn]);
            }
        }
        """
        return mx.fast.metal_kernel(
            name="nemo_dec_i8_plain_v16",
            input_names=["x", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel("i8_gv_plain_v16", _build)


def _i8_embed_kernel():
    """Single-kernel rowwise-INT8 embedding lookup + dequantization for any batch/seq length."""

    def _build():
        src = """
        const int n_tok = ids_shape[0];
        const int D = wq_shape[1];
        const int tok_idx = int(threadgroup_position_in_grid.y);
        const int d4 = int(thread_position_in_grid.x);
        const int D4 = D >> 2;
        if (tok_idx >= n_tok || d4 >= D4) return;
        const int id = int(ids[tok_idx]);
        const float sc = scales[id];
        const device char4* wp = reinterpret_cast<const device char4*>(wq + int64_t(id) * D);
        device bfloat4* op = reinterpret_cast<device bfloat4*>(out + int64_t(tok_idx) * D);
        op[d4] = bfloat4(float4(wp[d4]) * sc);
        """
        return mx.fast.metal_kernel(
            name="nemo_dec_i8_embed",
            input_names=["ids", "wq", "scales"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel("i8_embed", _build)


def _fused_swiglu_split_vec4_kernel(inter: int):
    key = f"swiglu_split_v4_{inter}"

    def _build():
        src = f"""
        const int M = gu_shape[0];
        const int idx4 = int(thread_position_in_grid.x);
        const int m = int(thread_position_in_grid.y);
        constexpr int I4 = {inter // 4};
        if (idx4 >= I4 || m >= M) return;
        const device bfloat4* gp = reinterpret_cast<const device bfloat4*>(gu + m * {2 * inter});
        const device bfloat4* up = reinterpret_cast<const device bfloat4*>(gu + m * {2 * inter} + {inter});
        device bfloat4* op = reinterpret_cast<device bfloat4*>(out + m * {inter});
        float4 g = float4(gp[idx4]);
        float4 u = float4(up[idx4]);
        op[idx4] = bfloat4((g / (1.0f + exp(-g))) * u);
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_swiglu_v4_{inter}",
            input_names=["gu"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel(key, _build)


def _fused_swiglu_split_kernel(inter: int):
    key = f"swiglu_split_{inter}"

    def _build():
        src = f"""
        const int M = gu_shape[0];
        const int idx = int(thread_position_in_grid.x);
        const int m = int(thread_position_in_grid.y);
        if (idx >= {inter} || m >= M) return;
        const int base = m * {2 * inter};
        float g = float(gu[base + idx]);
        float u = float(gu[base + {inter} + idx]);
        out[m * {inter} + idx] = bfloat((g / (1.0f + exp(-g))) * u);
        """
        return mx.fast.metal_kernel(
            name=f"nemo_dec_swiglu_{inter}",
            input_names=["gu"],
            output_names=["out"],
            header=_HDR_STD,
            source=src,
        )

    return _get_kernel(key, _build)


def _quantize_rowwise_i8(w: mx.array) -> tuple[mx.array, mx.array]:
    wf = w.astype(mx.float32)
    scales = mx.maximum(mx.max(mx.abs(wf), axis=-1) / 127.0, 1e-12)
    wq = mx.clip(mx.round(wf / scales[:, None]), -127, 127).astype(mx.int8)
    return wq, scales


class RowwiseInt8Linear(nn.Module):
    """Per-row symmetric INT8 weight using native M5 NAX (M>=2) & fused GEMV (M=1)."""

    def __init__(self, weight_bf16: mx.array):
        super().__init__()
        self.out_dim = int(weight_bf16.shape[0])
        self.in_dim = int(weight_bf16.shape[1])
        self._fast_gemv = (
            self.in_dim >= 256 and self.in_dim <= 3072 and (self.in_dim % 256 == 0)
        )
        self._fast_kernels = _fast_decoder_kernels_enabled()
        self._nax_bm, self._nax_bn, self._nax_nsg = _select_nax_tile(
            self.out_dim, fast_kernels=self._fast_kernels
        )
        self._nax_tg = self._nax_nsg * 32
        self._nax_gx = ((self.out_dim + self._nax_bn - 1) // self._nax_bn) * self._nax_tg
        self._gx_m1_r4 = ((self.out_dim + 31) // 32) * 256
        self._gx_m1_r2 = ((self.out_dim + 15) // 16) * 256
        self._gx_swiglu_m1 = ((self.out_dim // 2 + 15) // 16) * 256
        self._k_plain_m1 = (
            _i8_gemv_plain_v16_kernel()
            if (self._fast_kernels and self._fast_gemv)
            else _i8_gemv_plain_kernel()
        )
        self._k_res_m1 = (
            _i8_gemv_res_v16_kernel()
            if (self._fast_kernels and self._fast_gemv)
            else _i8_gemv_res_kernel()
        )
        self._k_nax = _nax_i8_kernel(
            add_res=False, bm=self._nax_bm, bn=self._nax_bn, nsg=self._nax_nsg
        )
        self._k_nax_res: Any | None = None
        self.wq, self.scales = _quantize_rowwise_i8(weight_bf16)

    def _fallback_bf16(self, x: mx.array) -> mx.array:
        w = (self.wq.astype(mx.float32) * self.scales[:, None]).astype(mx.bfloat16)
        return x @ w.T

    def __call__(self, x: mx.array) -> mx.array:
        orig = x.shape
        m = x.size // self.in_dim
        if m == 0:
            return mx.zeros((*orig[:-1], self.out_dim), dtype=mx.bfloat16)
        if not self._fast_gemv and m == 1:
            return self._fallback_bf16(x)
        x2 = x.reshape(m, self.in_dim)
        if m == 1:
            gx = self._gx_m1_r2 if self._fast_kernels else self._gx_m1_r4
            return self._k_plain_m1(
                inputs=[x2, self.wq, self.scales],
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(*orig[:-1], self.out_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        gy = (m + self._nax_bm - 1) // self._nax_bm
        out = self._k_nax(
            inputs=[x2, self.wq, self.scales],
            grid=(self._nax_gx, gy, 1),
            threadgroup=(self._nax_tg, 1, 1),
            output_shapes=[(m, self.out_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig[:-1], self.out_dim)

    def add_residual(self, x: mx.array, res: mx.array) -> mx.array:
        orig = x.shape
        m = x.size // self.in_dim
        if m == 0:
            return res
        if not self._fast_gemv and m == 1:
            return res + self._fallback_bf16(x)
        x2 = x.reshape(m, self.in_dim)
        r2 = res.reshape(m, self.out_dim)
        if m == 1:
            gx = self._gx_m1_r2 if self._fast_kernels else self._gx_m1_r4
            return self._k_res_m1(
                inputs=[x2, r2, self.wq, self.scales],
                grid=(gx, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(*orig[:-1], self.out_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        gy = (m + self._nax_bm - 1) // self._nax_bm
        if self._k_nax_res is None:
            self._k_nax_res = _nax_i8_kernel(
                add_res=True, bm=self._nax_bm, bn=self._nax_bn, nsg=self._nax_nsg
            )
        out = self._k_nax_res(
            inputs=[x2, r2, self.wq, self.scales],
            grid=(self._nax_gx, gy, 1),
            threadgroup=(self._nax_tg, 1, 1),
            output_shapes=[(m, self.out_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig[:-1], self.out_dim)

    def rmsnorm_m1(self, x: mx.array, nw: mx.array, eps: float) -> mx.array:
        if not self._fast_gemv:
            return self._fallback_bf16(mx.fast.rms_norm(x, nw, eps))
        k = (
            _i8_gemv_rmsnorm_v16_kernel(eps, swiglu=False, k_max=self.in_dim)
            if self._fast_kernels
            else _i8_gemv_rmsnorm_kernel(eps, swiglu=False)
        )
        return k(
            inputs=[x.reshape(1, self.in_dim), nw, self.wq, self.scales],
            grid=(self._gx_m1_r4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, self.out_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def rmsnorm_swiglu_m1(self, x: mx.array, nw: mx.array, eps: float) -> mx.array:
        inter = self.out_dim // 2
        if not self._fast_gemv:
            gu = self._fallback_bf16(mx.fast.rms_norm(x, nw, eps))
            return _SWIGLU_FN(gu[..., :inter], gu[..., inter:])
        k = (
            _i8_gemv_rmsnorm_v16_kernel(eps, swiglu=True, k_max=self.in_dim)
            if self._fast_kernels
            else _i8_gemv_rmsnorm_kernel(eps, swiglu=True)
        )
        return k(
            inputs=[x.reshape(1, self.in_dim), nw, self.wq, self.scales],
            grid=(self._gx_swiglu_m1, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def add_residual_m1(self, x: mx.array, res: mx.array) -> mx.array:
        if not self._fast_gemv:
            return res + self._fallback_bf16(x)
        gx = self._gx_m1_r2 if self._fast_kernels else self._gx_m1_r4
        return self._k_res_m1(
            inputs=[x.reshape(1, self.in_dim), res.reshape(1, self.out_dim), self.wq, self.scales],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*x.shape[:-1], self.out_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]


class RowwiseInt8Embedding(nn.Module):
    """Tied vocabulary embedding + rowwise-INT8 LM head (lookup + M=1/M>=2 projection)."""

    def __init__(self, weight_bf16: mx.array):
        super().__init__()
        self.vocab_size = int(weight_bf16.shape[0])
        self.hidden_size = int(weight_bf16.shape[1])
        self.linear = RowwiseInt8Linear(weight_bf16)
        self._fast_embed = (
            self.linear._fast_kernels
            and self.hidden_size >= 4
            and (self.hidden_size % 4 == 0)
        )
        self._k_embed = _i8_embed_kernel() if self._fast_embed else None
        d4 = self.hidden_size >> 2
        self._emb_tg = min(256, max(1, d4))
        self._emb_gx = ((d4 + self._emb_tg - 1) // self._emb_tg) * self._emb_tg

    def __call__(self, ids: mx.array) -> mx.array:
        if self._k_embed is not None and ids.size > 0:
            n_tok = int(ids.size)
            return self._k_embed(
                inputs=[ids.reshape(n_tok), self.linear.wq, self.linear.scales],
                grid=(self._emb_gx, n_tok, 1),
                threadgroup=(self._emb_tg, 1, 1),
                output_shapes=[(*ids.shape, self.hidden_size)],
                output_dtypes=[mx.bfloat16],
            )[0]
        rows = self.linear.wq[ids].astype(mx.float32)
        sc = self.linear.scales[ids][..., None]
        return (rows * sc).astype(mx.bfloat16)

    def as_linear(self, x: mx.array) -> mx.array:
        return self.linear(x)

    def rmsnorm_as_linear_m1(self, x: mx.array, nw: mx.array, eps: float) -> mx.array:
        return self.linear.rmsnorm_m1(x, nw, eps)


class _FusedLayerWeights(nn.Module):
    """Compact per-layer fused weights for the 8L Cohere Transcribe 2 decoder."""

    def __init__(self, layer: Any, mode: str):
        super().__init__()
        self.in_norm_w = layer.input_layernorm.weight
        self.post_norm_w = layer.post_attention_layernorm.weight
        self.fin_norm_w = layer.final_layernorm.weight
        self.sq_norm_w = layer.self_attn.q_norm.weight
        self.sk_norm_w = layer.self_attn.k_norm.weight
        self.cq_norm_w = layer.encoder_attn.q_norm.weight
        self.ck_norm_w = layer.encoder_attn.k_norm.weight

        qkv_w = mx.concatenate(
            [
                layer.self_attn.q_proj.weight,
                layer.self_attn.k_proj.weight,
                layer.self_attn.v_proj.weight,
            ],
            axis=0,
        )
        gu_w = mx.concatenate([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], axis=0)
        so_w = layer.self_attn.o_proj.weight
        cq_w = layer.encoder_attn.q_proj.weight
        co_w = layer.encoder_attn.o_proj.weight
        dn_w = layer.mlp.down_proj.weight

        if mode == "nax_i8":
            self.qkv_proj = RowwiseInt8Linear(qkv_w)
            self.so_proj = RowwiseInt8Linear(so_w)
            self.cq_proj = RowwiseInt8Linear(cq_w)
            self.co_proj = RowwiseInt8Linear(co_w)
            self.gate_up = RowwiseInt8Linear(gu_w)
            self.down_proj = RowwiseInt8Linear(dn_w)
        else:
            def _make_lin(w: mx.array):
                lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
                lin.weight = w
                if mode == "q8":
                    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
                return lin

            self.qkv_proj = _make_lin(qkv_w)
            self.so_proj = _make_lin(so_w)
            self.cq_proj = _make_lin(cq_w)
            self.co_proj = _make_lin(co_w)
            self.gate_up = _make_lin(gu_w)
            self.down_proj = _make_lin(dn_w)


class TokenizerEditTables:
    """O(1) punctuation & capitalization lookup tables for speculative suffix repair."""

    def __init__(self, tokenizer: Any | None):
        self.sent_end_ids: frozenset[int] = frozenset()
        self.punct_ids: frozenset[int] = frozenset()
        self.word_start_ids: frozenset[int] = frozenset()
        self.lower_to_cap: dict[int, int] = {}
        self.cap_to_lower: dict[int, int] = {}
        if tokenizer is None:
            return
        vocab: dict[str, int] = tokenizer.get_vocab()
        sent_end: set[int] = set()
        punct: set[int] = set()
        word_start: set[int] = set()
        for piece, tid in vocab.items():
            if piece.startswith("<|") and piece.endswith("|>"):
                continue
            clean = piece.replace("\u2581", "").strip()
            if not clean:
                continue
            if all(not ch.isalnum() for ch in clean):
                punct.add(tid)
                if clean[-1] in ".?!":
                    sent_end.add(tid)
                continue
            prefix = "\u2581" if piece.startswith("\u2581") else ""
            if prefix:
                word_start.add(tid)
            body = piece[1:] if prefix else piece
            # Never lowercase standalone English pronoun "I".
            if body and body[0].islower() and piece != "\u2581i":
                cap_piece = prefix + body[0].upper() + body[1:]
                cap_id = vocab.get(cap_piece)
                if cap_id is not None and cap_id != tid:
                    self.lower_to_cap[tid] = cap_id
                    self.cap_to_lower[cap_id] = tid
            elif piece == "\u2581i":
                cap_id = vocab.get("\u2581I")
                if cap_id is not None:
                    self.lower_to_cap[tid] = cap_id
        self.sent_end_ids = frozenset(sent_end)
        self.punct_ids = frozenset(punct)
        self.word_start_ids = frozenset(word_start)


def propose_high_confidence_suffix(
    next_tok_id: int,
    draft: Sequence[int],
    cursor: int,
    tables: TokenizerEditTables | None,
    *,
    allow_substitution: bool = False,
) -> tuple[list[int], int] | None:
    """Propose an immediate high-confidence repair suffix (after `next_tok_id`) with 0 probe steps.

    Returns `(candidate_suffix, base_cursor)` where `candidate_suffix` begins immediately after
    `next_tok_id` and `base_cursor` is the draft index corresponding to `candidate_suffix[0]`,
    or `None` when the mismatch should fall back to pipelined greedy + 2-gram anchor resync.
    """
    draft_len = len(draft)
    if cursor >= draft_len:
        return None

    punct_ids = tables.punct_ids if tables is not None else frozenset()
    sent_end_ids = tables.sent_end_ids if tables is not None else frozenset()
    word_start_ids = tables.word_start_ids if tables is not None else frozenset()
    lower_to_cap = tables.lower_to_cap if tables is not None else {}
    cap_to_lower = tables.cap_to_lower if tables is not None else {}

    # Rule 1: Exact deletion / Clean-mode filler drop resync (bounded lookahead <= 4 to avoid
    # false jumps onto repeated stopwords far down the sentence).
    max_look = 2 if next_tok_id in punct_ids else _DELETION_LOOKAHEAD
    hi = min(draft_len, cursor + 1 + max_look)
    for j in range(cursor + 1, hi):
        if draft[j] == next_tok_id:
            if draft_len - (j + 1) >= _MIN_REPAIR_SUFFIX:
                return list(draft[j + 1 :]), j + 1
            return None

    # Rule 2: Punctuation deletion with case flip (e.g., "Hello. That was" -> "Hello that was").
    if draft[cursor] in punct_ids and cursor + 1 < draft_len:
        nxt_draft = draft[cursor + 1]
        if (
            cap_to_lower.get(nxt_draft) == next_tok_id
            or lower_to_cap.get(nxt_draft) == next_tok_id
        ):
            if draft_len - (cursor + 2) >= _MIN_REPAIR_SUFFIX:
                return list(draft[cursor + 2 :]), cursor + 2
            return None

    # Rule 3: Punctuation insertion before a word (e.g., "Hello that" -> "Hello, that" or "Hello. That").
    if next_tok_id in punct_ids and draft[cursor] not in punct_ids:
        if draft_len - cursor >= _MIN_REPAIR_SUFFIX:
            if next_tok_id in sent_end_ids:
                cap = lower_to_cap.get(draft[cursor])
                if cap is not None:
                    return [cap, *draft[cursor + 1 :]], cursor
            return list(draft[cursor:]), cursor
        return None

    # Rule 4: Punctuation-to-punctuation substitution (+ optional capitalization flip,
    # e.g., `, that` <-> `. That`, `, I` <-> `. I`, `.` <-> `?`, `,` <-> `;`).
    if (
        cursor + 1 < draft_len
        and draft_len - (cursor + 1) >= _MIN_REPAIR_SUFFIX
        and draft[cursor] in punct_ids
        and next_tok_id in punct_ids
    ):
        nxt_tok = draft[cursor + 1]
        if next_tok_id in sent_end_ids:
            mapped = lower_to_cap.get(nxt_tok, nxt_tok)
        elif draft[cursor] in sent_end_ids:
            mapped = cap_to_lower.get(nxt_tok, nxt_tok)
        else:
            mapped = nxt_tok
        return [mapped, *draft[cursor + 2 :]], cursor + 1

    # Rule 5: Case-only flip without punctuation change (e.g., "apple" <-> "Apple").
    if (
        lower_to_cap.get(draft[cursor]) == next_tok_id
        or cap_to_lower.get(draft[cursor]) == next_tok_id
    ):
        if draft_len - (cursor + 1) >= _MIN_REPAIR_SUFFIX:
            return list(draft[cursor + 1 :]), cursor + 1
        return None

    # Rule 6: 1-to-1 word substitution (e.g., "their" -> "there", "in" -> "on") at a clean
    # word/punctuation boundary when `next_tok_id` is not a distant anchor later in the window.
    if (
        allow_substitution
        and draft_len - (cursor + 1) >= _MIN_REPAIR_SUFFIX
        and next_tok_id not in punct_ids
        and draft[cursor] not in punct_ids
    ):
        nxt_tok = draft[cursor + 1]
        aligned_boundary = (
            not word_start_ids
            or nxt_tok in word_start_ids
            or nxt_tok in punct_ids
        )
        anchor_hi = min(draft_len, cursor + 1 + _ANCHOR_WINDOW)
        if aligned_boundary and next_tok_id not in draft[cursor + 1 : anchor_hi]:
            return list(draft[cursor + 1 :]), cursor + 1

    return None


def _all_valid_fast(valid: mx.array | None) -> bool:
    """Check if all encoder frames are valid for B=1 without launching a Metal reduction."""
    if valid is None:
        return True
    if valid.shape[0] != 1:
        return False
    return bool(np.asarray(valid).all())


class OptimizedDecoderBackend(nn.Module):
    """Fused, optionally rowwise-INT8/Q8 runtime for Cohere Transcribe 2 Decoder."""

    def __init__(self, decoder: Any, c: Any, mode: str, tokenizer: Any | None = None):
        super().__init__()
        self.mode = mode
        self.n_layers = int(c.num_hidden_layers)
        self.heads = int(c.num_attention_heads)
        self.kv_heads = int(c.num_key_value_heads)
        self.head_dim = int(getattr(c, "head_dim", c.hidden_size // self.heads))
        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.inter = int(c.intermediate_size)
        self.scale = self.head_dim**-0.5
        self.eps = float(c.rms_norm_eps)
        self.rope_theta = float(c.rope_parameters["rope_theta"])
        self.rope_inv_freq = (
            self.rope_theta
            ** (-2.0 * mx.arange(0, self.head_dim // 2, dtype=mx.float32) / self.head_dim)
        ).astype(mx.float32)
        self.use_fused_metal = (
            self.head_dim == 128 and (self.heads + 2 * self.kv_heads) <= 32
        )
        self._fast_kernels = _fast_decoder_kernels_enabled()
        self._pos_table_len = (
            int(getattr(c, "max_position_embeddings", 4096))
            if (self.use_fused_metal and self._fast_kernels)
            else 0
        )
        self._pos_table = (
            mx.arange(self._pos_table_len, dtype=mx.int32)
            if self._pos_table_len > 0
            else None
        )
        if self.use_fused_metal:
            self._qkv_nr_kern, self._qkv_nr_tg = _fused_qkv_norm_rope_kernel(
                self.heads, self.kv_heads, self.head_dim, self.eps
            )
            self._cq_nt_kern, self._cq_nt_tg = _fused_cq_norm_transpose_kernel(
                self.heads, self.head_dim, self.eps
            )
            self._ckv_split_kern, self._ckv_split_tg = _fused_cross_kv_split_kernel(
                self.n_layers, self.heads, self.head_dim, self.eps
            )
            if self._fast_kernels and (self.inter % 4 == 0):
                self._swiglu_kern = _fused_swiglu_split_vec4_kernel(self.inter)
                i4 = self.inter >> 2
                self._swiglu_tg = min(256, i4)
                self._swiglu_gx = ((i4 + self._swiglu_tg - 1) // self._swiglu_tg) * self._swiglu_tg
            else:
                self._swiglu_kern = _fused_swiglu_split_kernel(self.inter)
                self._swiglu_tg = min(256, self.inter)
                self._swiglu_gx = (
                    (self.inter + self._swiglu_tg - 1) // self._swiglu_tg
                ) * self._swiglu_tg
        else:
            self._qkv_nr_kern = self._qkv_nr_tg = None
            self._cq_nt_kern = self._cq_nt_tg = None
            self._ckv_split_kern = self._ckv_split_tg = None
            self._swiglu_kern = self._swiglu_tg = self._swiglu_gx = None

        self.norm_w = decoder.norm.weight
        emb_w = decoder.embed_tokens.weight
        if mode == "nax_i8":
            self.embed_tokens = RowwiseInt8Embedding(emb_w)
        elif mode == "q8":
            emb = nn.Embedding(c.vocab_size, c.hidden_size)
            emb.weight = emb_w
            self.embed_tokens = nn.QuantizedEmbedding.from_embedding(
                emb, group_size=64, bits=8
            )
        else:
            emb = nn.Embedding(c.vocab_size, c.hidden_size)
            emb.weight = emb_w
            self.embed_tokens = emb

        self.layers = [_FusedLayerWeights(layer, mode) for layer in decoder.layers]
        self.ck_norm_w_all = mx.stack([ld.ck_norm_w for ld in self.layers], axis=0)

        # All-8-layer stacked Cross-Attention KV mega-GEMM (16 GEMMs -> 1!).
        ck_ws = [layer.encoder_attn.k_proj.weight for layer in decoder.layers]
        cv_ws = [layer.encoder_attn.v_proj.weight for layer in decoder.layers]
        cross_kv_w = mx.concatenate(ck_ws + cv_ws, axis=0)
        if mode == "nax_i8":
            self.cross_kv_mega = RowwiseInt8Linear(cross_kv_w)
        else:
            lin = nn.Linear(c.hidden_size, 2 * self.n_layers * self.q_dim, bias=False)
            lin.weight = cross_kv_w
            self.cross_kv_mega = (
                nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
                if mode == "q8"
                else lin
            )

        self.edit_tables = TokenizerEditTables(tokenizer)
        # In `nax_i8`, our 9 custom fused Metal kernels per layer already match compiled
        # static-KV throughput eagerly without 16x pad/copy overhead on short tails.
        # For `bf16`/`q8` (fallback modes), keep compiled static-KV for long decode runs.
        self._compiled_step_fn = None
        self._compiled_state: list[Any] | None = None
        self._cross_buckets = (64, 128, 256, 512)
        if mode != "nax_i8":
            self._build_compiled_step()

    def _apply_qkv_norm_rope(
        self, qkv: mx.array, ld: _FusedLayerWeights, offset: int | mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, t, _ = qkv.shape
        if self.use_fused_metal and b == 1 and t > 0:
            kern, tg = self._qkv_nr_kern, self._qkv_nr_tg
            off_arr = (
                offset.reshape(-1)
                if isinstance(offset, mx.array)
                else mx.array([int(offset)], dtype=mx.int32)
            )
            return kern(
                inputs=[qkv, ld.sq_norm_w, ld.sk_norm_w, self.rope_inv_freq, off_arr],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[
                    (1, self.heads, t, self.head_dim),
                    (1, self.kv_heads, t, self.head_dim),
                    (1, self.kv_heads, t, self.head_dim),
                ],
                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
            )
        qd, kvd = self.q_dim, self.kv_dim
        q = mx.fast.rms_norm(
            qkv[..., :qd].reshape(b, t, self.heads, self.head_dim),
            ld.sq_norm_w,
            self.eps,
        ).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(
            qkv[..., qd : qd + kvd].reshape(b, t, self.kv_heads, self.head_dim),
            ld.sk_norm_w,
            self.eps,
        ).transpose(0, 2, 1, 3)
        v = qkv[..., qd + kvd :].reshape(b, t, self.kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        q = mx.fast.rope(
            q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
        )
        return q, k, v

    def _apply_cq_norm_transpose(self, cq_raw: mx.array, ld: _FusedLayerWeights) -> mx.array:
        b, t, _ = cq_raw.shape
        if self.use_fused_metal and b == 1 and t > 0:
            kern, tg = self._cq_nt_kern, self._cq_nt_tg
            return kern(
                inputs=[cq_raw, ld.cq_norm_w],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(1, self.heads, t, self.head_dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        return mx.fast.rms_norm(
            cq_raw.reshape(b, t, self.heads, self.head_dim), ld.cq_norm_w, self.eps
        ).transpose(0, 2, 1, 3)

    def compute_cross_kv(self, memory: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """Project encoder `memory` into all 8 layers' cross-attention (K, V) in 2 kernels."""
        b, s, _ = memory.shape
        kv_all = self.cross_kv_mega(memory)
        if self.use_fused_metal and b == 1 and s > 0:
            kern, tg = self._ckv_split_kern, self._ckv_split_tg
            k_all, v_all = kern(
                inputs=[kv_all, self.ck_norm_w_all],
                grid=(s * tg, self.n_layers, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[
                    (self.n_layers, 1, self.heads, s, self.head_dim),
                    (self.n_layers, 1, self.heads, s, self.head_dim),
                ],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
            return [k_all[i] for i in range(self.n_layers)], [
                v_all[i] for i in range(self.n_layers)
            ]
        half = self.n_layers * self.q_dim
        ks = kv_all[..., :half]
        vs = kv_all[..., half:]
        cks: list[mx.array] = []
        cvs: list[mx.array] = []
        for i, ld in enumerate(self.layers):
            lo, hi = i * self.q_dim, (i + 1) * self.q_dim
            k = mx.fast.rms_norm(
                ks[..., lo:hi].reshape(b, s, self.heads, self.head_dim),
                ld.ck_norm_w,
                self.eps,
            ).transpose(0, 2, 1, 3)
            v = vs[..., lo:hi].reshape(b, s, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            cks.append(k)
            cvs.append(v)
        return cks, cvs

    def _swiglu_multi(self, gu: mx.array) -> mx.array:
        b, t, _ = gu.shape
        if self.use_fused_metal and b == 1 and t > 0:
            return self._swiglu_kern(
                inputs=[gu.reshape(t, 2 * self.inter)],
                grid=(self._swiglu_gx, t, 1),
                threadgroup=(self._swiglu_tg, 1, 1),
                output_shapes=[(1, t, self.inter)],
                output_dtypes=[mx.bfloat16],
            )[0]
        n = self.inter
        return _SWIGLU_FN(gu[..., :n], gu[..., n:])

    def forward_hidden(
        self,
        ids: mx.array,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        *,
        all_valid: bool | None = None,
        tree: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """Forward pass through the 8 decoder layers, returning pre-norm hidden states."""
        b, t = ids.shape
        if all_valid is None:
            all_valid = _all_valid_fast(valid)
        cross_mask = None if (all_valid or valid is None) else valid[:, None, None, :]
        mask = "causal" if t > 1 else None

        if cache[0].get("cross") is None:
            cks, cvs = self.compute_cross_kv(memory)
            for layer_cache, ck, cv in zip(cache, cks, cvs):
                layer_cache["cross"] = (ck, cv)

        x = self.embed_tokens(ids)
        is_nax = self.mode == "nax_i8"
        is_m1_nax = is_nax and b == 1 and t == 1
        base_offset = cache[0]["self"].offset
        if self.use_fused_metal and b == 1 and t > 0:
            if self._pos_table is not None and 0 <= base_offset < self._pos_table_len:
                shared_off_arr: mx.array | None = self._pos_table[base_offset : base_offset + 1]
            else:
                shared_off_arr = mx.array([int(base_offset)], dtype=mx.int32)
        else:
            shared_off_arr = None

        if tree is not None:
            assert b == 1 and base_offset == 0 and self.use_fused_metal
            mask, shared_off_arr = tree

        for ld, layer_cache in zip(self.layers, cache):
            kv = layer_cache["self"]
            offset = kv.offset
            rope_off: int | mx.array = (
                shared_off_arr
                if (shared_off_arr is not None and offset == base_offset)
                else offset
            )
            ck, cv = layer_cache["cross"]

            if is_m1_nax:
                qkv = ld.qkv_proj.rmsnorm_m1(x, ld.in_norm_w, self.eps)
                q, k, v = self._apply_qkv_norm_rope(qkv, ld, rope_off)
                k, v = kv.update_and_fetch(k, v)
                y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
                x = ld.so_proj.add_residual_m1(y.reshape(1, 1, -1), x)

                cq_raw = ld.cq_proj.rmsnorm_m1(x, ld.post_norm_w, self.eps)
                cq = self._apply_cq_norm_transpose(cq_raw, ld)
                cy = mx.fast.scaled_dot_product_attention(
                    cq, ck, cv, scale=self.scale, mask=cross_mask
                )
                x = ld.co_proj.add_residual_m1(cy.reshape(1, 1, -1), x)

                mid = ld.gate_up.rmsnorm_swiglu_m1(x, ld.fin_norm_w, self.eps)
                x = ld.down_proj.add_residual_m1(mid, x)
            else:
                h = mx.fast.rms_norm(x, ld.in_norm_w, self.eps)
                qkv = ld.qkv_proj(h)
                q, k, v = self._apply_qkv_norm_rope(qkv, ld, rope_off)
                k, v = kv.update_and_fetch(k, v)
                y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
                y_flat = (
                    y.reshape(b, 1, -1)
                    if t == 1
                    else y.transpose(0, 2, 1, 3).reshape(b, t, -1)
                )
                x = ld.so_proj.add_residual(y_flat, x) if is_nax else x + ld.so_proj(y_flat)

                h = mx.fast.rms_norm(x, ld.post_norm_w, self.eps)
                cq = self._apply_cq_norm_transpose(ld.cq_proj(h), ld)
                cy = mx.fast.scaled_dot_product_attention(
                    cq, ck, cv, scale=self.scale, mask=cross_mask
                )
                cy_flat = (
                    cy.reshape(b, 1, -1)
                    if t == 1
                    else cy.transpose(0, 2, 1, 3).reshape(b, t, -1)
                )
                x = ld.co_proj.add_residual(cy_flat, x) if is_nax else x + ld.co_proj(cy_flat)

                h = mx.fast.rms_norm(x, ld.fin_norm_w, self.eps)
                mid = self._swiglu_multi(ld.gate_up(h))
                x = ld.down_proj.add_residual(mid, x) if is_nax else x + ld.down_proj(mid)
        return x

    def project_logits(
        self,
        hidden: mx.array,
        tie_word_embeddings: bool,
        proj_out: nn.Module | None,
        *,
        start_pos: int = 0,
    ) -> mx.array:
        """Apply final RMSNorm + LM head ONLY to `hidden[:, start_pos:]`."""
        h = hidden[:, start_pos:] if start_pos != 0 else hidden
        if (
            self.mode == "nax_i8"
            and tie_word_embeddings
            and h.shape[0] == 1
            and h.shape[1] == 1
        ):
            return self.embed_tokens.rmsnorm_as_linear_m1(h, self.norm_w, self.eps)
        normed = mx.fast.rms_norm(h, self.norm_w, self.eps)
        if tie_word_embeddings:
            return self.embed_tokens.as_linear(normed)
        assert proj_out is not None
        return proj_out(normed)

    def _build_compiled_step(self) -> None:
        """Build a compiled single-token step with static self-KV + bucketed cross-KV (bf16/q8)."""
        if not self.use_fused_metal or self.n_layers != 8:
            return
        max_kv = _STATIC_KV_CAP
        sk_bufs = [
            mx.zeros((1, self.kv_heads, max_kv, self.head_dim), dtype=mx.bfloat16)
            for _ in range(self.n_layers)
        ]
        sv_bufs = [
            mx.zeros((1, self.kv_heads, max_kv, self.head_dim), dtype=mx.bfloat16)
            for _ in range(self.n_layers)
        ]
        pos_box = [mx.array(0, dtype=mx.int32)]
        state = [sk_bufs, sv_bufs, pos_box]
        mx.eval(state)

        qkv_nr_kern, qkv_nr_tg = _fused_qkv_norm_rope_kernel(
            self.heads, self.kv_heads, self.head_dim, self.eps
        )
        kv_arange = mx.arange(max_kv, dtype=mx.int32)[None, None, None, :]
        mx.eval(kv_arange)

        def _step(
            tok_id,
            cross_mask,
            ck0, ck1, ck2, ck3, ck4, ck5, ck6, ck7,
            cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7,
        ):
            pos = pos_box[0]
            pos1 = pos.reshape(1)
            self_mask = kv_arange <= pos
            cks = (ck0, ck1, ck2, ck3, ck4, ck5, ck6, ck7)
            cvs = (cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7)
            x = self.embed_tokens(tok_id)
            for i, ld in enumerate(self.layers):
                qkv = ld.qkv_proj(mx.fast.rms_norm(x, ld.in_norm_w, self.eps))
                q, k, v = qkv_nr_kern(
                    inputs=[qkv, ld.sq_norm_w, ld.sk_norm_w, self.rope_inv_freq, pos1],
                    grid=(qkv_nr_tg, 1, 1),
                    threadgroup=(qkv_nr_tg, 1, 1),
                    output_shapes=[
                        (1, self.heads, 1, self.head_dim),
                        (1, self.kv_heads, 1, self.head_dim),
                        (1, self.kv_heads, 1, self.head_dim),
                    ],
                    output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
                )
                sk = mx.slice_update(sk_bufs[i], k, start_indices=pos, axes=(2,))
                sv = mx.slice_update(sv_bufs[i], v, start_indices=pos, axes=(2,))
                sk_bufs[i] = sk
                sv_bufs[i] = sv
                y = mx.fast.scaled_dot_product_attention(
                    q, sk, sv, scale=self.scale, mask=self_mask
                )
                x = x + ld.so_proj(y.reshape(1, 1, -1))
                cq_raw = ld.cq_proj(mx.fast.rms_norm(x, ld.post_norm_w, self.eps))
                cq = mx.fast.rms_norm(
                    cq_raw.reshape(1, 1, self.heads, self.head_dim),
                    ld.cq_norm_w,
                    self.eps,
                ).transpose(0, 2, 1, 3)
                cy = mx.fast.scaled_dot_product_attention(
                    cq, cks[i], cvs[i], scale=self.scale, mask=cross_mask
                )
                x = x + ld.co_proj(cy.reshape(1, 1, -1))
                gu = ld.gate_up(mx.fast.rms_norm(x, ld.fin_norm_w, self.eps))
                g, u = mx.split(gu, 2, axis=-1)
                x = x + ld.down_proj(nn.silu(g) * u)
            pos_box[0] = pos + 1
            logits = self.embed_tokens.as_linear(mx.fast.rms_norm(x, self.norm_w, self.eps))
            return mx.argmax(logits[:, -1], axis=-1)

        self._compiled_state = state
        self._compiled_step_fn = mx.compile(_step, inputs=state, outputs=state)

    def _prepare_bucketed_cross_kv(
        self, cache: list[dict], valid: mx.array | None, all_valid: bool
    ) -> tuple[mx.array, tuple[mx.array, ...], tuple[mx.array, ...]] | None:
        t_enc = int(cache[0]["cross"][0].shape[2])
        bucket = 0
        for b in self._cross_buckets:
            if t_enc <= b:
                bucket = b
                break
        if bucket == 0:
            return None
        pad = bucket - t_enc
        if pad == 0:
            cks = tuple(lc["cross"][0] for lc in cache)
            cvs = tuple(lc["cross"][1] for lc in cache)
            cmask = (
                mx.ones((1, 1, 1, bucket), dtype=mx.bool_)
                if (all_valid or valid is None)
                else valid[:, None, None, :]
            )
        else:
            pad_spec = ((0, 0), (0, 0), (0, pad), (0, 0))
            cks = tuple(mx.pad(lc["cross"][0], pad_spec) for lc in cache)
            cvs = tuple(mx.pad(lc["cross"][1], pad_spec) for lc in cache)
            if all_valid or valid is None:
                cmask = mx.arange(bucket, dtype=mx.int32)[None, None, None, :] < t_enc
            else:
                cmask = mx.pad(valid, ((0, 0), (0, pad)))[:, None, None, :]
        return cmask, cks, cvs

    def _load_static_kv_from_cache(self, cache: list[dict]) -> int:
        assert self._compiled_state is not None
        sk_bufs, sv_bufs, pos_box = self._compiled_state
        offset = int(cache[0]["self"].offset)
        for i, layer_cache in enumerate(cache):
            kv = layer_cache["self"]
            if offset > 0:
                k_src = kv.keys[:, :, :offset, :]
                v_src = kv.values[:, :, :offset, :]
                sk_bufs[i] = mx.slice_update(
                    sk_bufs[i], k_src, start_indices=mx.array(0, dtype=mx.int32), axes=(2,)
                )
                sv_bufs[i] = mx.slice_update(
                    sv_bufs[i], v_src, start_indices=mx.array(0, dtype=mx.int32), axes=(2,)
                )
        pos_box[0] = mx.array(offset, dtype=mx.int32)
        return offset

    def _sync_static_kv_back_to_cache(self, cache: list[dict], new_offset: int) -> None:
        assert self._compiled_state is not None
        sk_bufs, sv_bufs, _ = self._compiled_state
        for i, layer_cache in enumerate(cache):
            kv = layer_cache["self"]
            kv.keys = sk_bufs[i][:, :, :new_offset, :]
            kv.values = sv_bufs[i][:, :, :new_offset, :]
            kv.offset = new_offset

    def step_greedy_loop(
        self,
        accepted: list[int],
        seed_tok_id: int,
        remaining: int,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        *,
        eos_id: int,
        tie_word_embeddings: bool,
        proj_out: nn.Module | None,
        all_valid: bool,
        draft: Sequence[int] | None = None,
        draft_cursor: int = 0,
        repair_budget: int = 0,
        check: Callable[..., None] | None = None,
        bias: vocabulary.VocabularyBias | None = None,
    ) -> tuple[list[int], tuple[int, int] | None]:
        """Async-pipelined greedy decode with optional zero-trim 2-gram anchor resync.

        Returns `(accepted, resync_target)` where `resync_target` is `(seed_tok_for_repair, suffix_start_idx)`
        if a confirmed 2-gram draft anchor was hit (with `cache` positioned right BEFORE `seed_tok_for_repair`),
        or `None` if decoding finished (EOS or budget exhausted).

        With a personal vocabulary (`bias`) each step's bonus depends on the token just chosen, so
        the loop runs one synchronized step at a time (`_step_greedy_loop_biased`). Without one,
        nothing below changes.
        """
        if remaining <= 0:
            return accepted, None
        if bias is not None:
            return self._step_greedy_loop_biased(
                accepted,
                seed_tok_id,
                remaining,
                memory,
                valid,
                cache,
                eos_id=eos_id,
                tie_word_embeddings=tie_word_embeddings,
                proj_out=proj_out,
                all_valid=all_valid,
                draft=draft,
                draft_cursor=draft_cursor,
                repair_budget=repair_budget,
                check=check,
                bias=bias,
            )
        if check is not None:
            check()

        cur_offset = int(cache[0]["self"].offset)
        # Skip static-KV copy/pad overhead when `draft is not None` (often only 1-2 probe steps)
        # or on `nax_i8` (where fused Metal kernels already match compiled throughput eagerly).
        bucketed = (
            self._prepare_bucketed_cross_kv(cache, valid, all_valid)
            if (
                self._compiled_step_fn is not None
                and draft is None
                and tie_word_embeddings
                and memory.shape[0] == 1
                and cur_offset < _STATIC_KV_CAP - 2
            )
            else None
        )
        use_compiled = bucketed is not None

        if use_compiled:
            assert bucketed is not None
            cmask, cks, cvs = bucketed
            base_offset = self._load_static_kv_from_cache(cache)
            run_limit = min(remaining, _STATIC_KV_CAP - 1 - base_offset)
            step_count = 0

            def _run_step(tok_arr: mx.array) -> mx.array:
                nonlocal step_count
                step_count += 1
                assert self._compiled_step_fn is not None
                return self._compiled_step_fn(tok_arr[:, None], cmask, *cks, *cvs)
        else:
            run_limit = remaining

            def _run_step(tok_arr: mx.array) -> mx.array:
                h = self.forward_hidden(
                    tok_arr[:, None], memory, valid, cache, all_valid=all_valid
                )
                logits = self.project_logits(h, tie_word_embeddings, proj_out)
                return mx.argmax(logits[:, -1], axis=-1)

        next_tok = _run_step(mx.array([seed_tok_id], dtype=mx.int32))
        mx.async_eval(next_tok)

        sent_end_ids = self.edit_tables.sent_end_ids
        draft_len = len(draft) if draft is not None else 0
        cursor = draft_cursor
        step = 0
        hit_eos = False
        prev_tok_id = seed_tok_id

        while step < run_limit:
            if check is not None:
                check()
            # Smart post-EOS guard on sentence-ending punctuation (both at step==0 and in-loop):
            # avoid queueing a wasted speculative post-EOS M=1 GPU step after `.`/`?`/`!`.
            guard_eos = (
                prev_tok_id in sent_end_ids
                and (
                    draft is None
                    or repair_budget <= 0
                    or draft_len - cursor < _MIN_REPAIR_SUFFIX + 2
                )
            )
            if guard_eos:
                tok = int(next_tok.item())
                if tok == eos_id:
                    hit_eos = True
                    break
                accepted.append(tok)
                step += 1
                prev_tok_id = tok
                if draft is not None:
                    cursor = min(draft_len, cursor + 1)
                if step < run_limit:
                    next_tok = _run_step(mx.array([tok], dtype=mx.int32))
                    mx.async_eval(next_tok)
                continue

            has_more = step + 1 < run_limit
            if has_more:
                after_tok = _run_step(next_tok)
                mx.async_eval(after_tok)
            tok = int(next_tok.item())
            if tok == eos_id:
                hit_eos = True
                break
            accepted.append(tok)
            step += 1
            prev_tok_id = tok

            # Free 2-gram anchor check using the already-in-flight pipelined `after_tok`!
            if (
                draft is not None
                and repair_budget > 0
                and has_more
                and step < run_limit
                and draft_len - cursor >= _MIN_REPAIR_SUFFIX + 2
            ):
                hi = min(draft_len - _MIN_REPAIR_SUFFIX - 1, cursor + _ANCHOR_WINDOW)
                hit_j = -1
                for j in range(cursor, hi):
                    if draft[j] == tok:
                        hit_j = j
                        break
                if hit_j >= 0:
                    if check is not None:
                        check()
                    tok2 = int(after_tok.item())
                    if tok2 == eos_id:
                        hit_eos = True
                        break
                    accepted.append(tok2)
                    step += 1
                    prev_tok_id = tok2
                    if draft[hit_j + 1] == tok2 and step < remaining:
                        if use_compiled:
                            self._sync_static_kv_back_to_cache(cache, base_offset + step_count)
                        return accepted, (tok2, hit_j + 2)
                    # False 1-gram anchor avoided: advance cursor by 1 (never jump to hit_j!).
                    cursor = min(draft_len, cursor + 1)
                    if step < run_limit:
                        next_tok = _run_step(mx.array([tok2], dtype=mx.int32))
                        mx.async_eval(next_tok)
                    continue

            if has_more:
                next_tok = after_tok
                cursor = min(draft_len, cursor + 1)

        if use_compiled:
            self._sync_static_kv_back_to_cache(cache, base_offset + step_count)
            if not hit_eos and step < remaining:
                return self.step_greedy_loop(
                    accepted,
                    accepted[-1],
                    remaining - step,
                    memory,
                    valid,
                    cache,
                    eos_id=eos_id,
                    tie_word_embeddings=tie_word_embeddings,
                    proj_out=proj_out,
                    all_valid=all_valid,
                    draft=draft,
                    draft_cursor=cursor,
                    repair_budget=repair_budget,
                    check=check,
                )
        return accepted, None


    def _step_greedy_loop_biased(
        self,
        accepted: list[int],
        seed_tok_id: int,
        remaining: int,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        *,
        eos_id: int,
        tie_word_embeddings: bool,
        proj_out: nn.Module | None,
        all_valid: bool,
        draft: Sequence[int] | None,
        draft_cursor: int,
        repair_budget: int,
        check: Callable[..., None] | None,
        bias: vocabulary.VocabularyBias,
    ) -> tuple[list[int], tuple[int, int] | None]:
        """Synchronous greedy loop with personal-vocabulary logit bias.

        Same contract as `step_greedy_loop`: `accepted` already ends with `seed_tok_id`, whose
        key/value rows are not yet in `cache`. The trie state is the state after `accepted`.
        The 2-gram anchor resync is kept: a token that equals a draft token starts a probe; if
        the following token also equals the next draft token we hand back `(tok, suffix_start)`
        with `cache` positioned right before `tok` (the caller re-verifies the suffix in
        parallel under the same bias, so correctness never depends on the anchor).
        """
        if check is not None:
            check()
        state = bias.state_after(accepted)
        draft_len = len(draft) if draft is not None else 0
        cursor = draft_cursor
        cur = seed_tok_id
        step = 0
        hit_j = -1
        while step < remaining:
            if check is not None:
                check()
            h = self.forward_hidden(
                mx.array([[cur]], dtype=mx.int32), memory, valid, cache, all_valid=all_valid
            )
            logits = self.project_logits(h, tie_word_embeddings, proj_out)
            tok = bias.argmax_token(logits[:, -1], state)
            if tok == eos_id:
                break
            accepted.append(tok)
            step += 1
            state = bias.step(state, tok)
            if hit_j >= 0:
                if draft[hit_j + 1] == tok and step < remaining:
                    return accepted, (tok, hit_j + 2)
                hit_j = -1
            elif (
                draft is not None
                and repair_budget > 0
                and step < remaining
                and draft_len - cursor >= _MIN_REPAIR_SUFFIX + 2
            ):
                hi = min(draft_len - _MIN_REPAIR_SUFFIX - 1, cursor + _ANCHOR_WINDOW)
                for j in range(cursor, hi):
                    if draft[j] == tok:
                        hit_j = j
                        break
            if draft is not None:
                cursor = min(draft_len, cursor + 1)
            cur = tok
        return accepted, None


def make_cache(num_layers: int) -> list[dict]:
    return [{"self": FastKVCache(), "cross": None} for _ in range(num_layers)]


def _trim_self_cache(cache: list[dict], trim_n: int) -> None:
    if trim_n <= 0:
        return
    for layer_cache in cache:
        layer_cache["self"].trim(trim_n)


def decode_greedy_optimized(
    model: Any,
    backend: OptimizedDecoderBackend,
    memory: mx.array,
    valid: mx.array | None,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 1024,
    check: Callable[..., None] | None = None,
) -> list[int]:
    """Optimized async-pipelined greedy decode from scratch."""
    if memory.shape[1] == 0:
        return []
    budget = model._token_budget(prompt_ids, max_tokens)
    if budget <= 0:
        return []
    if check is not None:
        check()

    eos_id = model.config.eos_token_id
    tie = model.config.tie_word_embeddings
    proj_out = None if tie else model.proj_out
    all_valid = _all_valid_fast(valid)

    bias = vocabulary.get_bias(getattr(model, "_tokenizer", None))
    cache = make_cache(backend.n_layers)
    ids = mx.array([list(prompt_ids)], dtype=mx.int32)
    h = backend.forward_hidden(ids, memory, valid, cache, all_valid=all_valid)
    logits = backend.project_logits(h, tie, proj_out, start_pos=-1)
    if bias is None:
        first_tok = int(mx.argmax(logits[:, -1], axis=-1).item())
    else:
        first_tok = bias.argmax_token(logits[:, -1], 0)
    if first_tok == eos_id:
        return []
    accepted = [first_tok]
    if len(accepted) >= budget:
        return accepted
    accepted, _ = backend.step_greedy_loop(
        accepted,
        first_tok,
        budget - len(accepted),
        memory,
        valid,
        cache,
        eos_id=eos_id,
        tie_word_embeddings=tie,
        proj_out=proj_out,
        all_valid=all_valid,
        check=check,
        bias=bias,
    )
    return accepted


def ending_candidates(draft, older):
    """Reuse a previous revision through a shared 3-token anchor, then keep the latest ending."""
    d = tuple(draft)
    seen = {d}
    index = {d[j - 3 : j]: j for j in range(3, len(d) + 1)}
    for previous in older:
        old = tuple(previous)
        for end in range(len(old), 2, -1):
            j = index.get(old[end - 3 : end])
            if j is not None and abs(j - end) <= 8:
                cand = old[:end] + d[j:]
                if cand not in seen:
                    seen.add(cand)
                    yield cand
                break


def _pack_tree(prompt_len, draft, alternatives, budget):
    """Root is the last prompt token. Branches cannot attend to siblings."""
    edges = {(j, token): j + 1 for j, token in enumerate(draft)}
    parents = []
    extra = []
    for proposal in alternatives:
        parent = 0
        for token in proposal[:budget]:
            node = edges.get((parent, token))
            if node is None:
                if len(extra) >= 96:
                    break
                extra.append(token)
                node = len(draft) + len(extra)
                edges[parent, token] = node
                parents.append(prompt_len - 1 + parent)
            parent = node
    if not extra:
        return None
    length = prompt_len + len(draft) + len(extra)
    allowed = np.tri(length, dtype=np.bool_)
    offsets = np.zeros(length, dtype=np.int32)
    for row, parent in enumerate(parents, prompt_len + len(draft)):
        allowed[row] = allowed[parent]
        allowed[row, row] = True
        offsets[row] = offsets[parent] + parent + 1 - row
    return extra, edges, (mx.array(allowed[None, None]), mx.array(offsets))


def _tree_states(bias, edges, rows):
    """Trie state before predicting each tree row (`0` is the root, after the prompt only).

    A node's state follows from its parent's state and the token on the edge between them.
    Parents always have smaller ids than their children, so one ordered pass is exact.
    """
    states = [0] * rows
    for (parent, token), node in sorted(edges.items(), key=lambda item: item[1]):
        states[node] = bias.step(states[parent], token)
    return states


def _verified_leaf(edges, preds, eos_id, budget, path=None):
    """Only complete paths with an exact greedy continuation can exit early."""
    output = []
    node = 0
    while len(output) < budget:
        token = preds[node]
        if token == eos_id:
            return output
        output.append(token)
        node = edges.get((node, token))
        if node is None:
            return output if len(output) == budget else None
        if path is not None:
            path.append(node)
    return output


def _keep_path(cache, prompt_len, path):
    """Compact only a partially verified alternative before standard greedy recovery."""
    ids = mx.array([*range(prompt_len), *(prompt_len - 1 + i for i in path)], dtype=mx.int32)
    for layer in cache:
        kv = layer["self"]
        kv.keys = mx.take(kv.keys, ids, axis=2)
        kv.values = mx.take(kv.values, ids, axis=2)
        kv.offset = len(ids)


def verify_and_continue_optimized(
    model: Any,
    backend: OptimizedDecoderBackend,
    memory: mx.array,
    valid: mx.array | None,
    prompt_ids: Sequence[int],
    draft_token_ids: Sequence[int],
    *,
    max_tokens: int = 1024,
    older: Sequence[Sequence[int]] = (),
    verification: Verification | None = None,
    check: Callable[..., None] | None = None,
) -> list[int]:
    """1-pass parallel draft verification + exact speculative suffix repair.

    Mathematically identical to `decode_greedy` from scratch: every accepted token
    is verified by exact causal greedy `argmax` against `(memory, valid)`.
    """
    if memory.shape[1] == 0:
        return []
    budget = model._token_budget(prompt_ids, max_tokens)
    if budget <= 0:
        return []
    draft = [int(t) for t in draft_token_ids[:budget]]
    if not draft:
        return decode_greedy_optimized(
            model, backend, memory, valid, prompt_ids, max_tokens=max_tokens, check=check
        )
    if check is not None:
        check()

    prompt = [int(t) for t in prompt_ids]
    prompt_len = len(prompt)
    draft_len = len(draft)
    eos_id = model.config.eos_token_id
    tie = model.config.tie_word_embeddings
    proj_out = None if tie else model.proj_out
    all_valid = _all_valid_fast(valid)
    bias = vocabulary.get_bias(getattr(model, "_tokenizer", None))

    # Pass 1: Parallel verify `prompt + draft`, slicing LM head to `[prompt_len - 1 :]`.
    cache = make_cache(backend.n_layers)
    packed = None
    if (older and backend.mode == "nax_i8" and backend.use_fused_metal
            and prompt_len and prompt_len + draft_len <= 144 and memory.shape[0] == 1):
        alternatives = list(ending_candidates(draft, older))
        packed = _pack_tree(prompt_len, draft, alternatives, budget)
    full_ids = mx.array([prompt + draft + (packed[0] if packed else [])], dtype=mx.int32)
    if packed:
        h = backend.forward_hidden(full_ids, memory, valid, cache, all_valid=all_valid, tree=packed[2])
    else:
        h = backend.forward_hidden(full_ids, memory, valid, cache, all_valid=all_valid)
    logits = backend.project_logits(h, tie, proj_out, start_pos=prompt_len - 1)
    if bias is None:
        preds = mx.argmax(logits[0], axis=-1).tolist()
    elif packed:
        # Every tree row predicts the token after its own root-to-node path, so its trie state
        # is fixed by that path. Draft rows and ending-tree branches share one batched scatter.
        preds = bias.argmax_rows(
            logits[0], _tree_states(bias, packed[1], int(logits.shape[1]))
        )
    else:
        # Row `i` predicts draft position `i` after `prompt + draft[:i]`; its trie state is
        # fixed by `draft[:i]`, so all `L + 1` biased rows come from one batched scatter.
        preds = bias.argmax_rows(logits[0], bias.states_along(draft))
    if check is not None:
        check()

    compacted = False
    if packed:
        path = []
        leaf = _verified_leaf(packed[1], preds, eos_id, budget, path)
        if verification is not None:
            verification.expanded = True
            verification.alternative = bool(path and path[-1] > draft_len)
            verification.completed = leaf is not None
        if leaf is not None:
            return leaf
        if path and path[-1] > draft_len:
            preds = [preds[i] for i in [0, *path]]
            prefix = tuple(preds[:-1])
            draft = list(next(a for a in alternatives if a[:len(prefix)] == prefix)[:budget])
            if len(prefix) < len(draft) and draft[len(prefix)] == preds[-1]:
                draft = draft[:len(prefix)]
            draft_len = len(draft)
            _keep_path(cache, prompt_len, path)
            compacted = True
        else:
            _trim_self_cache(cache, len(packed[0]))
            preds = preds[:draft_len + 1]

    matched = 0
    while (
        matched < draft_len
        and preds[matched] == draft[matched]
        and draft[matched] != eos_id
    ):
        matched += 1

    if matched == draft_len:
        accepted = list(draft)
        if len(accepted) >= budget:
            return accepted
        next_tok_id = int(preds[draft_len])
        if next_tok_id == eos_id:
            return accepted
        accepted.append(next_tok_id)
        if len(accepted) >= budget:
            return accepted
        accepted, _ = backend.step_greedy_loop(
            accepted,
            next_tok_id,
            budget - len(accepted),
            memory,
            valid,
            cache,
            eos_id=eos_id,
            tie_word_embeddings=tie,
            proj_out=proj_out,
            all_valid=all_valid,
            check=check,
            bias=bias,
        )
        return accepted

    # Diverged at `matched < draft_len`: accept prefix + true token `preds[matched]`.
    accepted = draft[:matched]
    next_tok_id = int(preds[matched])
    if next_tok_id == eos_id:
        return accepted
    accepted.append(next_tok_id)
    if len(accepted) >= budget:
        return accepted
    if not compacted:
        _trim_self_cache(cache, draft_len - matched)

    # Phase 2: Mathematically exact speculative suffix repair loop.
    cursor = matched
    repairs_left = _MAX_REPAIR_PASSES

    def _run_parallel_repair(seed_tok: int, cand_suffix: list[int]) -> tuple[int, list[int]]:
        nonlocal repairs_left
        repairs_left -= 1
        max_suf = budget - len(accepted)
        suf = cand_suffix[:max_suf]
        seq = [seed_tok] + suf
        seq_ids = mx.array([seq], dtype=mx.int32)
        h_rep = backend.forward_hidden(seq_ids, memory, valid, cache, all_valid=all_valid)
        logits_rep = backend.project_logits(h_rep, tie, proj_out)
        if bias is None:
            rep_preds = mx.argmax(logits_rep[0], axis=-1).tolist()
        else:
            # `accepted` ends with `seed_tok`; row `j` follows `accepted + suf[:j]`.
            rep_preds = bias.argmax_rows(
                logits_rep[0], bias.states_along(suf, bias.state_after(accepted))
            )
        if check is not None:
            check()
        m2 = 0
        while m2 < len(suf) and rep_preds[m2] == suf[m2] and suf[m2] != eos_id:
            m2 += 1
        return m2, rep_preds

    while len(accepted) < budget:
        if check is not None:
            check()

        proposal = (
            propose_high_confidence_suffix(
                next_tok_id,
                draft,
                cursor,
                backend.edit_tables,
                allow_substitution=True,
            )
            if repairs_left > 0
            else None
        )
        if proposal is not None:
            cand_suffix, base_cursor = proposal
            max_suf = budget - len(accepted)
            cand_suffix = cand_suffix[:max_suf]
            if len(cand_suffix) >= _MIN_REPAIR_SUFFIX:
                m2, rep_preds = _run_parallel_repair(next_tok_id, cand_suffix)
                accepted.extend(cand_suffix[:m2])
                if len(accepted) >= budget:
                    return accepted
                new_tok = int(rep_preds[m2])
                if new_tok == eos_id:
                    return accepted
                accepted.append(new_tok)
                if len(accepted) >= budget:
                    return accepted
                _trim_self_cache(cache, len(cand_suffix) - m2)
                next_tok_id = new_tok
                if m2 == len(cand_suffix):
                    accepted, _ = backend.step_greedy_loop(
                        accepted,
                        next_tok_id,
                        budget - len(accepted),
                        memory,
                        valid,
                        cache,
                        eos_id=eos_id,
                        tie_word_embeddings=tie,
                        proj_out=proj_out,
                        all_valid=all_valid,
                        check=check,
                        bias=bias,
                    )
                    return accepted
                if m2 > 0:
                    cursor = min(draft_len, base_cursor + m2)
                    continue
                # m2 == 0: preserve original `cursor` (don't skip past real alignment on a false jump!).

        # General mismatch / post-miss path: fast greedy + zero-trim 2-gram anchor resync!
        accepted, resync = backend.step_greedy_loop(
            accepted,
            next_tok_id,
            budget - len(accepted),
            memory,
            valid,
            cache,
            eos_id=eos_id,
            tie_word_embeddings=tie,
            proj_out=proj_out,
            all_valid=all_valid,
            draft=draft if repairs_left > 0 else None,
            draft_cursor=cursor,
            repair_budget=repairs_left,
            check=check,
            bias=bias,
        )
        if resync is None or len(accepted) >= budget:
            return accepted
        seed_tok, suf_start = resync
        cand_suffix = list(draft[suf_start : suf_start + (budget - len(accepted))])
        if len(cand_suffix) < _MIN_REPAIR_SUFFIX or repairs_left <= 0:
            next_tok_id = seed_tok
            cursor = suf_start
            continue
        m2, rep_preds = _run_parallel_repair(seed_tok, cand_suffix)
        accepted.extend(cand_suffix[:m2])
        if len(accepted) >= budget:
            return accepted
        new_tok = int(rep_preds[m2])
        if new_tok == eos_id:
            return accepted
        accepted.append(new_tok)
        if len(accepted) >= budget:
            return accepted
        _trim_self_cache(cache, len(cand_suffix) - m2)
        next_tok_id = new_tok
        cursor = min(draft_len, suf_start + m2)
        if m2 == len(cand_suffix):
            accepted, _ = backend.step_greedy_loop(
                accepted,
                next_tok_id,
                budget - len(accepted),
                memory,
                valid,
                cache,
                eos_id=eos_id,
                tie_word_embeddings=tie,
                proj_out=proj_out,
                all_valid=all_valid,
                check=check,
                bias=bias,
            )
            return accepted

    return accepted
