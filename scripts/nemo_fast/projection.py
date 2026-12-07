"""Routed Metal projections for affine three- and four-bit expert matrices.

In the M5 packed layout one 16 by 16 three-bit tile occupies 96 bytes. Each
SIMD lane owns two rows of four codes. The direct reader uses the GPU's
coordinates and the original weights used by ordinary depth-one decoding.
Four-bit codes need no packed copy: each lane's four codes are one aligned
halfword of the original row, so the four-bit kernel reads those rows.
"""
from functools import lru_cache
from typing import NamedTuple


_COORDS = """
    const uint cx = 4 * (((lane / 4) & 2) | (lane & 1));
    const uint cy = ((lane / 4) & 4) | ((lane / 2) & 3);
"""

_PACK = """
    const uint i = thread_position_in_grid.x;
    const uint lane = i % 32, tile = i / 32;
""" + _COORDS + """
    const uint k = (tile % (K / 16)) * 16 + cx;
    const uint row = (tile / (K / 16)) * 16 + cy;
    const device uchar* data = reinterpret_cast<const device uchar*>(words);
    uint codes = 0;
    for (uint j = 0; j < 2; ++j) {
        const uint offset = (row + 8*j) * (K*3/8) + k*3/8;
        const uint v = uint(data[offset]) | (uint(data[offset+1]) << 8);
        codes |= ((v >> ((k & 4) ? 4 : 0)) & 4095) << (12*j);
    }
    for (uint j = 0; j < 3; ++j)
        packed[tile*96 + j*32 + lane] = uchar(codes >> (8*j));
"""

_TILES = """
    const uint i = thread_position_in_grid.x;
    if (i >= M || (i && ids[i-1] == ids[i])) return;
    uint end = i+1;
    while (end < M && ids[end] == ids[i]) ++end;
    // The extra slot per expert keeps partial tiles of adjacent runs disjoint.
    for (uint j = i; j < end; j += 16)
        tiles[ids[i] + j/16] = (j << 5) | min(16u, end-j);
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

_TILE = """
    const uint tile = tiles[threadgroup_position_in_grid.y];
    if (!tile) return;
    const uint first = tile >> 5, count = tile & 31;
"""

_PROJECT = _TILE + """
    const uint lane = thread_index_in_simdgroup;
""" + _COORDS + """
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint base = ids[first]*N + col;
    uint xr[2];
    for (uint j = 0; j < 2; ++j) {
        uint r = first + min(cy + 8*j, count-1);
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
                uint off = ((base/16+n)*(K/16) + k/16 + t)*96 + lane;
                uint v = uint(packed[off]) | (uint(packed[off+32]) << 8) | (uint(packed[off+64]) << 16);
                for (uint j = 0; j < 2; ++j)
                    for (uint p = 0; p < 4; ++p) {
                        uint code = (v >> (12*j + 3*p)) & 7;
                        b[8*n+4*j+p] = T(float(code)*scale[2*n+j]+bias[2*n+j]);
                    }
            }
            op.run(a, b, c);
        }
    }
    for (uint n = 0; n < 2; ++n)
        for (uint j = 0; j < 2; ++j)
            if (cy + 8*j < count)
                for (uint p = 0; p < 4; ++p)
                    out[(first+cy+8*j)*N + col + n*16 + cx + p] = T(c[8*n+4*j+p]);
"""


# Four-bit rows hold codes k..k+3 in halfword k/4, lowest code first, so each
# lane reads its two rows in place using the packed kernel's coordinates.
_ROWS4 = _TILE + """
    const uint lane = thread_index_in_simdgroup;
""" + _COORDS + """
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint base = ids[first]*N + col;
    const device ushort* words = reinterpret_cast<const device ushort*>(packed);
    uint xr[2];
    for (uint j = 0; j < 2; ++j) {
        uint r = first + min(cy + 8*j, count-1);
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
                // Rows cy and cy+8 are 8*(K/4) = 2*K halfwords apart.
                const uint at = (base + n*16 + cy)*(K/4) + (k + t*16 + cx)/4;
                const uint v = uint(words[at]) | (uint(words[at + 2*K]) << 16);
                for (uint j = 0; j < 2; ++j)
                    for (uint p = 0; p < 4; ++p) {
                        uint code = (v >> (16*j + 4*p)) & 15;
                        b[8*n+4*j+p] = T(float(code)*scale[2*n+j]+bias[2*n+j]);
                    }
            }
            op.run(a, b, c);
        }
    }
    for (uint n = 0; n < 2; ++n)
        for (uint j = 0; j < 2; ++j)
            if (cy + 8*j < count)
                for (uint p = 0; p < 4; ++p)
                    out[(first+cy+8*j)*N + col + n*16 + cx + p] = T(c[8*n+4*j+p]);
"""


# Probe the same descriptor, types and SIMD width used by the packed kernel.
# The transposed right operand indexes (k, n), the destination indexes (n, m).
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

_DIRECT = _TILE + _OP + """
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint base = ids[first]*N + col;
    const device ushort* words = reinterpret_cast<const device ushort*>(packed);
    for (ushort i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) c[i] = 0.f;
    for (uint k = 0; k < K; k += 16) {
        for (ushort i = 0; i < a.get_capacity(); ++i) {
            if (!a.is_valid_element(i)) continue;
            auto pos = a.get_multidimensional_index(i);
            uint r = first + min(uint(pos[1]), count-1);
            uint row = Gather ? order[r]/Width : r;
            a[i] = x[row*K + k + pos[0]];
        }
        for (ushort i = 0; i < b.get_capacity(); ++i) {
            if (!b.is_valid_element(i)) continue;
            auto pos = b.get_multidimensional_index(i);
            uint row = base + pos[1];
            uint g = row*(K/64) + k/64;
            // Each 16-code window occupies three halfwords. Read the first
            // or last two, including at the very end of the final row.
            uint skip = pos[0]/8;
            uint at = row*(K*3/16) + (k/16)*3 + skip;
            uint bits = uint(words[at]) | (uint(words[at+1]) << 16);
            uint code = (bits >> (3*pos[0] - 16*skip)) & 7;
            b[i] = T(float(code)*float(scales[g]) + float(biases[g]));
        }
        op.run(a, b, c);
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto pos = c.get_multidimensional_index(i);
        if (uint(pos[1]) < count)
            out[(first+pos[1])*N + col+pos[0]] = T(c[i]);
    }
"""

_HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"


def packed_layout_matches():
    import mlx.core as mx

    probe = mx.fast.metal_kernel(name="nf_layout", input_names=["dummy"], output_names=["matches"],
                                 source=_LAYOUT, header=_HEADER)
    matches, = probe(inputs=[mx.zeros((1,))], template=[("T", mx.bfloat16)],
                     output_shapes=[(32,)], output_dtypes=[mx.uint32],
                     grid=(32, 1, 1), threadgroup=(32, 1, 1))
    return bool(mx.all(matches == 1).item())


class Kernels(NamedTuple):
    pack: object
    tiles: object
    packed: object
    direct: object
    rows4: object


@lru_cache(None)
def kernels():
    import mlx.core as mx

    def make(name, inputs, output, source, header=""):
        return mx.fast.metal_kernel(name="nf_"+name, input_names=inputs.split(), output_names=[output],
                                    source=source, header=header)

    inputs = "x order ids tiles packed scales biases"
    return Kernels(
        make("pack", "words", "packed", _PACK),
        make("dynamic_tiles", "ids", "tiles", "const uint M = uint(ids_shape[0]);\n" + _TILES),
        make("routed_project", inputs, "out", _PROJECT, _HEADER),
        make("direct_project", inputs, "out", _DIRECT, _HEADER),
        make("rows4_project", inputs, "out", _ROWS4, _HEADER),
    )


def validate(w):
    import mlx.core as mx

    k = w.scales.shape[-1]*64
    if (w.bits not in (3, 4) or w.group_size != 64 or w.mode != "affine" or "bias" in w
            or w.weight.ndim != 3 or w.weight.shape[:-1] != w.scales.shape[:-1]
            or w.scales.shape != w.biases.shape or w.weight.shape[-1]*32 != w.bits*k
            or w.weight.shape[1] % 32 or w.weight.dtype != mx.uint32):
        raise ValueError("Expected the aligned, bias-free three- or four-bit projection")


def pack(w):
    import mlx.core as mx

    validate(w)
    if w.bits != 3:
        raise ValueError("Only three-bit projections use a packed copy")
    k = w.scales.shape[-1]*64
    return kernels().pack(inputs=[w.weight], template=[("K", k)], output_shapes=[(w.weight.nbytes,)],
                          output_dtypes=[mx.uint8], grid=(w.weight.nbytes//3, 1, 1), threadgroup=(128, 1, 1))[0]


def tiles(ids, groups):
    import mlx.core as mx

    if not 0 < ids.size < 1 << 26:
        raise ValueError("Invalid route count")
    return kernels().tiles(inputs=[ids], output_shapes=[(groups+(ids.size+15)//16,)],
                           output_dtypes=[mx.uint32], grid=(ids.size, 1, 1), threadgroup=(128, 1, 1), init_value=0)[0]


def project(w, packed, x, order, ids, blocks, gather, width):
    n = w.weight.shape[1]
    if w.bits == 4:
        if packed is not None:
            raise ValueError("Four-bit projections read their original rows")
        kernel = kernels().rows4
    else:
        kernel = kernels().direct if packed is None else kernels().packed
    weights = w.weight if packed is None else packed
    return kernel(inputs=[x, order, ids, blocks, weights, w.scales, w.biases],
                  template=[("T", x.dtype), ("K", x.shape[-1]), ("N", n), ("Gather", gather), ("Width", width)],
                  output_shapes=[(ids.size, 1, n)], output_dtypes=[x.dtype],
                  grid=(n, blocks.size, 1), threadgroup=(32, 1, 1))[0]


def apply(m, weights, x, routes):
    import mlx.core as mx
    from mlx_audio.lm.models.switch_layers import _scatter_unsort

    width = routes.shape[-1]
    if x.dtype != mx.bfloat16:
        raise ValueError("Expected verified BF16 expert inputs")
    if width not in (3, 6) or x.size // x.shape[-1] * width != routes.size:
        raise ValueError("Invalid expert routing")
    flat = routes.flatten()
    order = mx.argsort(flat)
    ids = flat[order]
    blocks = tiles(ids, m.fc1.weight.shape[0])
    y = project(m.fc1, weights[0], x, order, ids, blocks, True, width)
    z = project(m.fc2, weights[1], m.activation(y), order, ids, blocks, False, width)
    return _scatter_unsort(z, mx.argsort(order), routes.shape).squeeze(-2)


def reroute(gate, x, first, keep):
    import mlx.core as mx
    from mlx_audio.lm.models.nemotron_h import group_expert_select

    if gate.n_group != 1 or gate.top_k != 6 or not gate.norm_topk_prob:
        raise ValueError("Unexpected route policy")
    logits = x @ gate.weight.T
    bias = gate.e_score_correction_bias
    ids, weights = first
    experts = mx.arange(bias.size)
    mass = mx.sum(mx.where(ids.reshape(-1, 1) == experts, weights.reshape(-1, 1), 0), axis=0)
    limit = mx.maximum(6, (mx.sum(mass > 0) * keep + 99) // 100)
    winner = mx.argmax(mx.sigmoid(logits.astype(mx.float32)) + bias, axis=-1)
    mandatory = mx.any(winner.reshape(-1, 1) == experts, axis=0)
    limit = mx.maximum(limit, mx.sum(mandatory))
    mass = mx.where(mandatory, 65536. + mass, mass)
    allowed = mx.argsort(mx.argsort(-mass)) < limit
    restricted = mx.where(allowed, bias, mx.array(-4096, dtype=bias.dtype))
    return group_expert_select(logits, restricted, 6, gate.n_group, gate.topk_group,
                               gate.routed_scaling_factor, gate.norm_topk_prob)


def build(tr, info=None):
    """An unavailable optimization must still allow rolling inference."""
    import mlx.core as mx
    from . import selection

    if info is None:
        info = {}
    try:
        return selection.prepare(tr, info)
    except Exception as exc:
        info.update(selected="mlx", packed_bytes=0, error=type(exc).__name__)
    # Leave the exception scope first so the traceback releases partial arrays.
    mx.clear_cache()
    return {}


def experts(moe, x, bank, *, narrow, final):
    """Use three target routes on longer prefixes. Drafts always use six."""
    from mlx_audio.lm.models.nemotron_h import group_expert_select

    gate = moe.gate
    if narrow:
        routes = group_expert_select(x @ gate.weight.T, gate.e_score_correction_bias, 3,
                                     gate.n_group, gate.topk_group, gate.routed_scaling_factor,
                                     gate.norm_topk_prob)
    else:
        routes = gate(x)
        if final and x.shape[1] > 4:
            routes = reroute(gate, x, routes, 60)
    ids, scores = routes
    residual = x
    if moe.moe_latent_size is not None:
        x = moe.fc1_latent_proj(x)
    layer = moe.switch_mlp
    weights = bank.get(id(layer))
    y = apply(layer, weights, x, ids) if weights is not None else layer(x, ids)
    y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
    if moe.moe_latent_size is not None:
        y = moe.fc2_latent_proj(y)
    if moe.config.n_shared_experts is not None:
        y = y + moe.shared_experts(residual)
    return y
