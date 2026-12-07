"""Fused Metal kernels for PR #65's 4-bit in-place routed experts and direct BF16 Mamba scans.

Key wins ported from the Rust/Metal track and specialized for 4-bit in-place reading:
  1. `_ROWS4_FUSED`: reads 4-bit affine group-64 rows in place (`packed_bytes == 0`) with optional
     fused ReLU^2 activation (`Act=True`) in the FC1 register epilogue (saves 23 read/write passes).
  2. `_INVERT_ORDER`: single O(M) Metal scatter replacing the second O(M log M) `mx.argsort(order)`.
  3. `_MOE_COMBINE`: fuses unsort gather + route weighting + K-sum + shared expert + residual add
     into one single DRAM pass per MoE layer (saves 92 passes per forward).
  4. `_SUFFIX_SCAN_BF16`: loads BF16 X, B, C directly into FP32 registers (saves 92 cast passes).
"""

from functools import lru_cache
from typing import NamedTuple


_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"

_COORDS = """
    const uint cx = 4 * (((lane / 4) & 2) | (lane & 1));
    const uint cy = ((lane / 4) & 4) | ((lane / 2) & 3);
"""

_OP = """
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T,T,float>();
    auto b = op.template get_right_input_cooperative_tensor<T,T,float>();
    auto c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
"""

_LAYOUT = _OP + """
    const uint lane = thread_index_in_simdgroup;
""" + _COORDS + """
    bool ok = a.get_capacity() == 8 && b.get_capacity() == 16 && c.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i) {
        const uint x = cx + i%4, y = cy + 8*((i/4)%2), half_tile = 16*(i/8);
        if (!b.is_valid_element(i) || !c.is_valid_element(i)) { ok = false; break; }
        auto bi = b.get_multidimensional_index(i);
        auto ci = c.get_multidimensional_index(i);
        ok = bi[0] == x && bi[1] == y+half_tile && ci[0] == x+half_tile && ci[1] == y;
        if (i < 8) {
            if (!a.is_valid_element(i)) { ok = false; break; }
            auto ai = a.get_multidimensional_index(i);
            ok = ok && ai[0] == x && ai[1] == y;
        }
    }
    matches[lane] = ok;
"""

_TILES = """
    const uint M = uint(ids_shape[0]);
    const uint i = thread_position_in_grid.x;
    if (i >= M || (i && ids[i-1] == ids[i])) return;
    uint end = i + 1;
    while (end < M && ids[end] == ids[i]) ++end;
    for (uint j = i; j < end; j += 16)
        tiles[ids[i] + j/16] = (j << 5) | min(16u, end - j);
"""

# 4-bit affine group-64 in-place reader with optional fused ReLU^2 epilogue (exact BF16 rounding).
_ROWS4_FUSED = """
    const uint tile = tiles[threadgroup_position_in_grid.y];
    if (!tile) return;
    const uint first = tile >> 5, count = tile & 31;
    const uint lane = thread_index_in_simdgroup;
""" + _COORDS + """
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint base = ids[first]*N + col;
    const device ushort* words = reinterpret_cast<const device ushort*>(weights);
    uint xr[2];
    for (uint j = 0; j < 2; ++j) {
        uint r = first + min(cy + 8*j, count - 1);
        xr[j] = Gather ? order[r]/Width : r;
    }
""" + _OP + """
    for (int j = 0; j < 16; ++j) c[j] = 0.f;
    for (uint k = 0; k < K; k += 64) {
        float scale[4], bias[4];
        for (uint j = 0; j < 4; ++j) {
            uint g = (base + cy + j*8)*(K/64) + k/64;
            scale[j] = float(scales[g]);
            bias[j] = float(biases[g]);
        }
        for (uint t = 0; t < 4; ++t) {
            for (uint j = 0; j < 2; ++j)
                for (uint p = 0; p < 4; ++p)
                    a[4*j+p] = x[xr[j]*K + k + t*16 + cx + p];
            for (uint n = 0; n < 2; ++n) {
                const uint at = (base + n*16 + cy)*(K/4) + (k + t*16 + cx)/4;
                const uint v = uint(words[at]) | (uint(words[at + 2*K]) << 16);
                for (uint j = 0; j < 2; ++j)
                    for (uint p = 0; p < 4; ++p) {
                        uint code = (v >> (16*j + 4*p)) & 15;
                        b[8*n+4*j+p] = T(float(code)*scale[2*n+j] + bias[2*n+j]);
                    }
            }
            op.run(a, b, c);
        }
    }
    for (uint n = 0; n < 2; ++n)
        for (uint j = 0; j < 2; ++j)
            if (cy + 8*j < count)
                for (uint p = 0; p < 4; ++p) {
                    T val = T(c[8*n+4*j+p]);
                    if (Act) {
                        float vf = float(val);
                        val = T(vf > 0.f ? vf * vf : 0.f);
                    }
                    out[(first+cy+8*j)*N + col + n*16 + cx + p] = val;
                }
"""

_INVERT_ORDER = """
    const uint M = uint(order_shape[0]);
    const uint i = thread_position_in_grid.x;
    if (i < M) inv[order[i]] = i;
"""

# Fuses unsort gather + route-score weighted sum + shared expert + residual add in one pass.
_MOE_COMBINE = """
    const uint d = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (d >= D) return;
    float acc = 0.f;
    const uint base = t * Width;
    for (uint k = 0; k < Width; ++k) {
        const uint row = inv[base + k];
        acc += float(z[row * D + d]) * float(scores[base + k]);
    }
    const uint off = t * D + d;
    T routed = T(acc);
    T with_shared = T(float(routed) + float(shared[off]));
    out[off] = T(float(with_shared) + float(residual[off]));
"""

# Direct BF16 Mamba suffix scan: identical FP32 recurrence without 3x BF16->FP32 cast passes.
_SUFFIX_SCAN_BF16 = """
    const int M = length[0];
    auto n = thread_position_in_grid.z;
    auto h_idx = n % H;
    auto g_idx = n / G;
    constexpr int n_per_t = Ds / 32;
    auto ds_idx = thread_position_in_threadgroup.x;
    auto d_idx = thread_position_in_grid.y;
    auto i_state = state_in + n * Dh * Ds;
    auto o_state = state_out + n * Dh * Ds;
    auto A = -fast::exp(static_cast<float>(A_log[h_idx]));
    auto D_val = static_cast<float>(D[h_idx]);
    float s[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        s[i] = static_cast<float>(i_state[d_idx * Ds + n_per_t * ds_idx + i]);
    }
    for (int t = 0; t < M; ++t) {
        auto tn = t * H + n;
        auto dt_ = static_cast<float>(dt[tn]);
        auto dA = fast::exp(A * dt_);
        auto C_ = C + (t * NG + g_idx) * Ds;
        auto B_ = B + (t * NG + g_idx) * Ds;
        float acc = 0.0f;
        auto x_ = static_cast<float>(X[tn * Dh + d_idx]);
        for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * ds_idx + i;
            auto dB_by_x = x_ * dt_ * static_cast<float>(B_[s_idx]);
            auto state = dA * s[i] + dB_by_x;
            s[i] = state;
            acc += state * static_cast<float>(C_[s_idx]);
        }
        acc = simd_sum(acc);
        if (thread_index_in_simdgroup == 0) {
            out[tn * Dh + d_idx] = static_cast<T>(acc + x_ * D_val);
        }
    }
    for (int i = 0; i < n_per_t; ++i) {
        o_state[d_idx * Ds + n_per_t * ds_idx + i] = s[i];
    }
"""


class KernelSet(NamedTuple):
    tiles: object
    rows4: object
    invert: object
    combine: object
    scan: object


@lru_cache(None)
def get_kernels() -> KernelSet:
    import mlx.core as mx

    return KernelSet(
        tiles=mx.fast.metal_kernel(
            name="twin_tiles",
            input_names=["ids"],
            output_names=["tiles"],
            source=_TILES,
        ),
        rows4=mx.fast.metal_kernel(
            name="twin_rows4_fused",
            input_names=["x", "order", "ids", "tiles", "weights", "scales", "biases"],
            output_names=["out"],
            source=_ROWS4_FUSED,
            header=_HEADER,
        ),
        invert=mx.fast.metal_kernel(
            name="twin_invert_order",
            input_names=["order"],
            output_names=["inv"],
            source=_INVERT_ORDER,
        ),
        combine=mx.fast.metal_kernel(
            name="twin_moe_combine",
            input_names=["z", "inv", "scores", "shared", "residual"],
            output_names=["out"],
            source=_MOE_COMBINE,
        ),
        scan=mx.fast.metal_kernel(
            name="twin_suffix_scan_bf16",
            input_names=["X", "A_log", "B", "C", "D", "dt", "state_in", "length"],
            output_names=["out", "state_out"],
            source=_SUFFIX_SCAN_BF16,
        ),
    )


def layout_matches() -> bool:
    import mlx.core as mx

    probe = mx.fast.metal_kernel(
        name="twin_layout_probe",
        input_names=["dummy"],
        output_names=["matches"],
        source=_LAYOUT,
        header=_HEADER,
    )
    (matches,) = probe(
        inputs=[mx.zeros((1,))],
        template=[("T", mx.bfloat16)],
        output_shapes=[(32,)],
        output_dtypes=[mx.uint32],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
    )
    return bool(mx.all(matches == 1).item())


def validate_layer(w) -> bool:
    import mlx.core as mx

    k = w.scales.shape[-1] * 64
    return (
        w.bits == 4
        and w.group_size == 64
        and w.mode == "affine"
        and "bias" not in w
        and w.weight.ndim == 3
        and w.weight.shape[:-1] == w.scales.shape[:-1]
        and w.scales.shape == w.biases.shape
        and w.weight.shape[-1] * 32 == 4 * k
        and w.weight.shape[1] % 32 == 0
        and w.weight.dtype == mx.uint32
    )


def verify_fused_math(tr) -> tuple[bool, str]:
    """Verify fused 4-bit MoE (FC1+ReLU^2 + FC2 + invert + combine) against stock SwitchMLP."""
    import mlx.core as mx

    if not layout_matches():
        return False, "incompatible_layout"
    moe_layers = [b.mixer for b in tr.spec.bb.layers if b.block_type == "E"]
    if not moe_layers:
        return False, "no_moe_layers"
    for moe in moe_layers:
        sw = moe.switch_mlp
        if not (validate_layer(sw.fc1) and validate_layer(sw.fc2)):
            return False, "non_4bit_or_unaligned"

    # Run a live parity check on layer 0's real 4-bit weights (T=12 > 8 exercises fused path).
    sample_moe = moe_layers[0]
    mx.random.seed(0)
    x = mx.random.normal((1, 12, 2688)).astype(mx.bfloat16)
    res = mx.random.normal((1, 12, 2688)).astype(mx.bfloat16)
    fused = run_moe_fused(sample_moe, x, res)

    # Stock reference: gate + SwitchMLP + scores + shared + residual.
    ids, scores = sample_moe.gate(x)
    y_ref = sample_moe.switch_mlp(x, ids)
    y_ref = (y_ref * scores[..., None]).sum(axis=-2).astype(x.dtype)
    if sample_moe.config.n_shared_experts is not None:
        y_ref = y_ref + sample_moe.shared_experts(x)
    ref = res + y_ref

    diff = mx.max(mx.abs(fused.astype(mx.float32) - ref.astype(mx.float32))).item()
    if not (diff <= 0.125):
        return False, f"moe_parity_diff_{diff:.4f}"
    return True, f"verified_max_diff_{diff:.4f}"


def run_moe_fused(moe, x_norm, residual):
    """Execute full 6-expert 4-bit MoE block + shared expert + residual in fused Metal passes.

    For tiny batches (T <= 8), MLX's gather_qmv beats 16-row padded cooperative tiles by ~5 ms
    across 23 layers, so dispatch adaptively by batch length `t_len`.
    """
    import mlx.core as mx

    t_len = x_norm.shape[1]
    if t_len <= 8:
        return run_moe_stock(moe, x_norm, residual)

    ks = get_kernels()
    ids, scores = moe.gate(x_norm)
    width = ids.shape[-1]
    dim = x_norm.shape[-1]

    sw = moe.switch_mlp
    flat = ids.flatten()
    order = mx.argsort(flat)
    sorted_ids = flat[order]
    m_size = sorted_ids.size
    groups = sw.fc1.weight.shape[0]

    (blocks,) = ks.tiles(
        inputs=[sorted_ids],
        output_shapes=[(groups + (m_size + 15) // 16,)],
        output_dtypes=[mx.uint32],
        grid=(m_size, 1, 1),
        threadgroup=(128, 1, 1),
        init_value=0,
    )

    # FC1 with fused ReLU^2 epilogue (reads original 4-bit rows in place).
    n1 = sw.fc1.weight.shape[1]
    (y1,) = ks.rows4(
        inputs=[x_norm, order, sorted_ids, blocks, sw.fc1.weight, sw.fc1.scales, sw.fc1.biases],
        template=[
            ("T", x_norm.dtype),
            ("K", dim),
            ("N", n1),
            ("Gather", True),
            ("Width", width),
            ("Act", True),
        ],
        output_shapes=[(m_size, 1, n1)],
        output_dtypes=[x_norm.dtype],
        grid=(n1, blocks.size, 1),
        threadgroup=(32, 1, 1),
    )

    # FC2 reading activated y1 in sorted order.
    n2 = sw.fc2.weight.shape[1]
    (z2,) = ks.rows4(
        inputs=[y1, order, sorted_ids, blocks, sw.fc2.weight, sw.fc2.scales, sw.fc2.biases],
        template=[
            ("T", x_norm.dtype),
            ("K", n1),
            ("N", n2),
            ("Gather", False),
            ("Width", width),
            ("Act", False),
        ],
        output_shapes=[(m_size, 1, n2)],
        output_dtypes=[x_norm.dtype],
        grid=(n2, blocks.size, 1),
        threadgroup=(32, 1, 1),
    )

    # O(M) invert_order replacing O(M log M) mx.argsort(order).
    (inv,) = ks.invert(
        inputs=[order],
        output_shapes=[(m_size,)],
        output_dtypes=[mx.uint32],
        grid=(m_size, 1, 1),
        threadgroup=(128, 1, 1),
    )

    shared = (
        moe.shared_experts(x_norm)
        if moe.config.n_shared_experts is not None
        else mx.zeros_like(x_norm)
    )

    # Single-pass unsort + weighted sum + shared + residual.
    (out,) = ks.combine(
        inputs=[z2, inv, scores.astype(mx.float32), shared, residual],
        template=[("T", x_norm.dtype), ("D", n2), ("Width", width)],
        output_shapes=[residual.shape],
        output_dtypes=[residual.dtype],
        grid=(n2, t_len, 1),
        threadgroup=(128, 1, 1),
    )
    return out


def run_moe_stock(moe, x_norm, residual):
    """Exact stock MLX fallback when fusions are disabled or on non-M5 Macs."""
    ids, scores = moe.gate(x_norm)
    y = moe.switch_mlp(x_norm, ids)
    y = (y * scores[..., None]).sum(axis=-2).astype(x_norm.dtype)
    if moe.config.n_shared_experts is not None:
        y = y + moe.shared_experts(x_norm)
    return residual + y


def suffix_scan_bf16(m, x, b, c, dt, initial):
    """Direct BF16 Mamba suffix scan: eliminates 4 full cast passes per Mamba layer."""
    import mlx.core as mx
    from mlx_audio.lm.models.ssm import compute_dt

    n = x.shape[1]
    h, d, g, s = m.num_heads, m.head_dim, m.n_groups, m.ssm_state_size
    if x.shape[0] != 1 or not n or initial.dtype != mx.float32:
        raise ValueError("Expected single nonempty continuation with FP32 recurrent state")
    ks = get_kernels()
    y, state = ks.scan(
        inputs=[
            x,
            m.A_log,
            b,
            c,
            m.D,
            compute_dt(dt, m.dt_bias, m.time_step_limit),
            initial,
            mx.array([n], mx.int32),
        ],
        template=[
            ("T", x.dtype),
            ("Dh", d),
            ("Ds", s),
            ("H", h),
            ("G", h // g),
            ("NG", g),
        ],
        grid=(32, d, h),
        threadgroup=(32, 8, 1),
        output_shapes=[x.shape, initial.shape],
        output_dtypes=[x.dtype, mx.float32],
    )
    return y, state
