#include <metal_stdlib>
#include <metal_numeric>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

constant constexpr float COHERE_EPS = 2.44140625e-10f; // 2^-32 from config.json
constant constexpr float ATTN_SCALE_LOG2 = 0.07905694150420949f * 1.4426950408889634f; // 1/sqrt(160) * log2(e)

// ---------------------------------------------------------------------------
// 1. Utility kernels: f32 <-> bf16 conversion + read-only SLC eviction
// ---------------------------------------------------------------------------

kernel void f32_to_bf16(
    const device float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = static_cast<bfloat>(src[tid]);
    }
}

kernel void bf16_to_f32(
    const device bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = float(src[tid]);
    }
}

kernel void slc_evict_sum(
    const device float4* src [[buffer(0)]],
    device float* sink [[buffer(1)]],
    constant uint32_t& count4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    float acc = 0.0f;
    for (uint i = tid; i < count4; i += grid_size) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    acc = simd_sum(acc);
    if (tid == 0) {
        sink[0] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2. Single-pass RMSNorm + per-row dynamic symmetric INT8 quant (D = 1280)
// ---------------------------------------------------------------------------

kernel void rmsnorm_quant_i8_d1280(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device int8_t* Q [[buffer(2)]],
    device float* S [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 1280;
    constexpr int TG = 160; // 5 simdgroups, 2 bfloat4/thread, zero divergence
    constexpr int ITERS4 = 2;

    const device bfloat4* xr4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * D);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(W);
    device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * D);

    float4 vals[ITERS4];
    float local_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 v = float4(xr4[idx]);
        vals[j] = v;
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sq[5];
    threadgroup float sg_max[5];
    if (lane == 0) sg_sq[sg] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3] + sg_sq[4];
    float rstd = metal::rsqrt(sum_sq * (1.0f / float(D)) + COHERE_EPS);

    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 nv = float4(static_cast<bfloat4>(vals[j] * rstd * float4(w4[idx])));
        vals[j] = nv;
        float4 av = fabs(nv);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    if (lane == 0) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), sg_max[4]);
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) S[row] = sc;

    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(
            static_cast<int8_t>(qf.x),
            static_cast<int8_t>(qf.y),
            static_cast<int8_t>(qf.z),
            static_cast<int8_t>(qf.w));
    }
}

kernel void rmsnorm_bf16_d1280(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 1280;
    constexpr int TG = 160;
    constexpr int ITERS4 = 2;

    const device bfloat4* xr4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * D);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(W);
    device bfloat4* yr4 = reinterpret_cast<device bfloat4*>(Y + int64_t(row) * D);

    float4 vals[ITERS4];
    float local_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 v = float4(xr4[idx]);
        vals[j] = v;
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sq[5];
    if (lane == 0) sg_sq[sg] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3] + sg_sq[4];
    float rstd = metal::rsqrt(sum_sq * (1.0f / float(D)) + COHERE_EPS);

    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        yr4[idx] = static_cast<bfloat4>(vals[j] * rstd * float4(w4[idx]));
    }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU + rowwise INT8 quant (I = 3840)
// ---------------------------------------------------------------------------

kernel void fused_swiglu_quant_i8_3840(
    const device bfloat* GU [[buffer(0)]],
    device int8_t* Q [[buffer(1)]],
    device float* S [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int I = 3840;
    constexpr int TG = 192; // 6 simdgroups, 5 bfloat4/thread, zero divergence
    constexpr int ITERS4 = 5;

    const device bfloat4* gr4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I));
    const device bfloat4* ur4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(row) * (2 * I) + I);
    device char4* qr4 = reinterpret_cast<device char4*>(Q + int64_t(row) * I);

    float4 vals[ITERS4];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 g = float4(gr4[idx]);
        float4 u = float4(ur4[idx]);
        float4 s = float4(static_cast<bfloat4>((g / (1.0f + metal::exp(-g))) * u));
        vals[j] = s;
        float4 av = fabs(s);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    local_max = simd_max(local_max);
    threadgroup float sg_max[6];
    if (lane == 0) sg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), max(sg_max[4], sg_max[5]));
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) S[row] = sc;

    #pragma unroll
    for (int j = 0; j < ITERS4; ++j) {
        int idx = int(tid) + j * TG;
        float4 qf = clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f);
        qr4[idx] = char4(
            static_cast<int8_t>(qf.x),
            static_cast<int8_t>(qf.y),
            static_cast<int8_t>(qf.z),
            static_cast<int8_t>(qf.w));
    }
}

// ---------------------------------------------------------------------------
// 4. Metal 4 NAX Linear: dynamic_extent (M > 96) & split-K (M <= 96)
// ---------------------------------------------------------------------------

struct LinParams {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t _pad;
};

template<typename A_T, typename D_T, int TSM, int TSN, bool ACT_I8, bool HAS_BIAS, bool HAS_RES, bool RES_HALF>
kernel void nax_lin_dynk_impl(
    const device A_T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    int m_off = tile_m * TSM;
    if (m_off >= M) return;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device A_T, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    a_t_ tA((device A_T*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});

    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
    const bool full_m = (rows == TSM);
    if (full_m) {
        auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
        auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
        op.run(a, b, Dacc);
    } else {
        op.run(tA, tB, Dacc);
    }

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if constexpr (ACT_I8) {
            if (r < rows) d *= SA[m_off + r];
        }
        if constexpr (HAS_BIAS) {
            d += float(BIAS[n_off + c]);
        }
        if constexpr (HAS_RES) {
            if (r < rows) {
                if constexpr (RES_HALF) {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
                }
            }
        }
        Dout[i] = static_cast<bfloat>(d);
    }

    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

template<typename A_T, typename D_T, int TSM, int TSN, int BK, int KS, bool ACT_I8, bool HAS_BIAS, bool HAS_RES, bool RES_HALF>
kernel void nax_lin_splitk_impl(
    const device A_T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint k_grp [[simdgroup_index_in_threadgroup]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    int m_off = tile_m * TSM;
    const bool sg_active = (m_off < M);
    if (!sg_active) m_off = 0;
    const int rows = sg_active ? min(TSM, M - m_off) : 0;
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device A_T, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using tg_d_t = metal::tensor<threadgroup D_T, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    a_t_ tA((device A_T*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});

    auto Dacc = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<BK, TSM>(0, 0)),
        decltype(tB.template slice<BK, TSN>(0, 0)),
        D_T>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0;

    const bool full_m = (rows == TSM);
    const int k_iters = (K / BK + KS - 1) / KS;
    for (int it = 0; it < k_iters; ++it) {
        const int k = (it * KS + int(k_grp)) * BK;
        if (!sg_active || k >= K) continue;
        auto b = tB.template slice<BK, TSN>(k, 0);
        if (full_m) {
            auto a = tA.template slice<BK, TSM>(k, 0);
            op.run(a, b, Dacc);
        } else {
            a_t_ vA((device A_T*)(A + int64_t(m_off) * K + k), extents_t(BK, rows), strides_t{1, K});
            op.run(vA, b, Dacc);
        }
    }

    threadgroup D_T partials[(KS - 1) * TSM * TSN];
    if (sg_active && k_grp > 0) {
        tg_d_t tP(partials + (k_grp - 1) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
        Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_grp != 0 || !sg_active) return;

    for (int g = 0; g < KS - 1; ++g) {
        tg_d_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<
            decltype(tA.template slice<BK, TSM>(0, 0)),
            decltype(tB.template slice<BK, TSN>(0, 0)),
            D_T>();
        part.load(tP);
        #pragma unroll
        for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
    }

    auto Dout = op.template get_destination_cooperative_tensor<
        decltype(tA.template slice<BK, TSM>(0, 0)),
        decltype(tB.template slice<BK, TSN>(0, 0)),
        bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if constexpr (ACT_I8) {
            if (r < rows) d *= SA[m_off + r];
        }
        if constexpr (HAS_BIAS) {
            d += float(BIAS[n_off + c]);
        }
        if constexpr (HAS_RES) {
            if (r < rows) {
                if constexpr (RES_HALF) {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
                }
            }
        }
        Dout[i] = static_cast<bfloat>(d);
    }

    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

// Explicit NAX Linear instantiations used by Cohere 48L w8a8 encoder:
// 1) W8A8 gate_up (bias, no res): 64x64 dynk (M>96), 32x32 BK=128 KS=2 (M<=96)
template [[host_name("nax_w8a8_64x64_bi")]]
kernel void nax_lin_dynk_impl<int8_t, int32_t, 64, 64, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a8_32x32_k2_bi")]]
kernel void nax_lin_splitk_impl<int8_t, int32_t, 32, 32, 128, 2, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// 2) W8A8 down_proj (bias + 0.5 residual): 64x32 dynk (M>96), 32x32 BK=128 KS=4 (M<=96)
template [[host_name("nax_w8a8_64x32_bi_rh")]]
kernel void nax_lin_dynk_impl<int8_t, int32_t, 64, 32, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a8_32x32_k4_bi_rh")]]
kernel void nax_lin_splitk_impl<int8_t, int32_t, 32, 32, 128, 4, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// 3) W8A8 qkv (no bias, no res): 64x32 dynk (M>96), 64x64 dynk (M>=193), 32x32 BK=128 KS=2 (M<=96)
template [[host_name("nax_w8a8_64x32")]]
kernel void nax_lin_dynk_impl<int8_t, int32_t, 64, 32, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a8_64x64")]]
kernel void nax_lin_dynk_impl<int8_t, int32_t, 64, 64, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a8_32x32_k2")]]
kernel void nax_lin_splitk_impl<int8_t, int32_t, 32, 32, 128, 2, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// 4) W8A8 conv_pw1 (bias, no res): 64x32 dynk (M>96), 32x32 BK=128 KS=4 (M<=96)
template [[host_name("nax_w8a8_64x32_bi")]]
kernel void nax_lin_dynk_impl<int8_t, int32_t, 64, 32, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a8_32x32_k4_bi")]]
kernel void nax_lin_splitk_impl<int8_t, int32_t, 32, 32, 128, 4, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// 5) W8A16 conv_pw2 (bias + 1.0 residual): 64x32 dynk (M>96), 32x32 BK=128 KS=4 (M<=96)
template [[host_name("nax_w8a16_64x32_bi_r1")]]
kernel void nax_lin_dynk_impl<bfloat, float, 64, 32, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint);

template [[host_name("nax_w8a16_32x32_k4_bi_r1")]]
kernel void nax_lin_splitk_impl<bfloat, float, 32, 32, 128, 4, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// ---------------------------------------------------------------------------
// 4b. Split-K dynamic_extent NAX Linear (zero manual K-loop, 4x DRAM streams)
// ---------------------------------------------------------------------------

template<typename A_T, typename D_T, int TSM, int TSN, int KS, bool ACT_I8, bool HAS_BIAS, bool HAS_RES, bool RES_HALF>
kernel void nax_lin_dynk_splitk_impl(
    const device A_T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint k_grp [[simdgroup_index_in_threadgroup]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;
    const int k_chunk = K / KS;
    const int k_off = int(k_grp) * k_chunk;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    int m_off = tile_m * TSM;
    const bool sg_active = (m_off < M);
    if (!sg_active) m_off = 0;
    const int rows = sg_active ? min(TSM, M - m_off) : 0;
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device A_T, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using tg_d_t = metal::tensor<threadgroup D_T, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    a_t_ tA((device A_T*)(A + int64_t(m_off) * K + k_off), extents_t(k_chunk, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K + k_off), extents_t(k_chunk, TSN), strides_t{1, K});

    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
    const bool full_m = (rows == TSM);
    if (sg_active) {
        if (full_m) {
            auto a = tA.template slice<metal::dynamic_extent, TSM>(0, 0);
            auto b = tB.template slice<metal::dynamic_extent, TSN>(0, 0);
            op.run(a, b, Dacc);
        } else {
            op.run(tA, tB, Dacc);
        }
    }

    // Parallel 2-step tree reduction for KS=4 (halves static_tg_mem 12KB->8KB for 4 TGs/core),
    // or 1-step reduction for KS=2 (4KB). k_grp==1 writes to slot 1 (its own slot) to avoid
    // racing with k_grp==0 reading slot 0.
    constexpr int TG_SLOTS = (KS == 4) ? 2 : (KS - 1);
    threadgroup D_T partials[TG_SLOTS * TSM * TSN];
    if constexpr (KS == 4) {
        if (sg_active && k_grp >= 2) {
            tg_d_t tP(partials + (k_grp - 2) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            Dacc.store(tP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && k_grp < 2) {
            tg_d_t tP(partials + k_grp * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
            if (k_grp == 1) {
                tg_d_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
                Dacc.store(tP1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp != 0 || !sg_active) return;
        {
            tg_d_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
            part.load(tP1);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }
    } else {
        if (sg_active && k_grp > 0) {
            tg_d_t tP(partials + (k_grp - 1) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            Dacc.store(tP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp != 0 || !sg_active) return;
        for (int g = 0; g < KS - 1; ++g) {
            tg_d_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), D_T>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }
    }

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c];
        if constexpr (ACT_I8) {
            if (r < rows) d *= SA[m_off + r];
        }
        if constexpr (HAS_BIAS) {
            d += float(BIAS[n_off + c]);
        }
        if constexpr (HAS_RES) {
            if (r < rows) {
                if constexpr (RES_HALF) {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
                }
            }
        }
        Dout[i] = static_cast<bfloat>(d);
    }

    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

// Split-K dynk instantiations for all projections (zero manual K-loop)
template [[host_name("nax_w8a8_dksk_32x32_k4_bi_rh")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 32, 4, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a8_dksk_32x16_k4_bi_rh")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 16, 4, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a16_dksk_32x32_k4_bi_r1")]]
kernel void nax_lin_dynk_splitk_impl<bfloat, float, 32, 32, 4, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k4_bi")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 32, 4, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k2_bi")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 32, 2, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k2")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 32, 2, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a8_dksk_32x16_k4_bi")]]
kernel void nax_lin_dynk_splitk_impl<int8_t, int32_t, 32, 16, 4, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

template [[host_name("nax_w8a16_dksk_32x16_k4_bi_r1")]]
kernel void nax_lin_dynk_splitk_impl<bfloat, float, 32, 16, 4, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint);

// ---------------------------------------------------------------------------
// 5. Fused QKV split + Q/K RMSNorm + RoPE + transpose [1, 8, T, 160]
// ---------------------------------------------------------------------------

kernel void qkv_norm_rope_h8_d160(
    const device bfloat* QKV [[buffer(0)]],
    const device bfloat* Q_NORM_W [[buffer(1)]],
    const device bfloat* K_NORM_W [[buffer(2)]],
    const device float* INV_FREQ [[buffer(3)]],
    device bfloat* Q_OUT [[buffer(4)]],
    device bfloat* K_OUT [[buffer(5)]],
    device bfloat* V_OUT [[buffer(6)]],
    constant int32_t& T [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint h [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int H = 8;
    constexpr int DH = 160;
    constexpr int HALF_D = 80;
    constexpr int HALF_D4 = 20;
    constexpr int DH4 = 40;
    constexpr int TG_SIZE = 256;
    constexpr int D_TOTAL = H * DH;

    threadgroup float cos_tg[HALF_D];
    threadgroup float sin_tg[HALF_D];

    const float pos = float(t);
    for (int i = int(tid); i < HALF_D; i += TG_SIZE) {
        float c_ang;
        float s_ang = metal::sincos(pos * INV_FREQ[i], c_ang);
        cos_tg[i] = c_ang;
        sin_tg[i] = s_ang;
    }

    const int64_t row_base = int64_t(t) * (3 * D_TOTAL) + int(h) * DH;
    const device bfloat4* q_in0 = reinterpret_cast<const device bfloat4*>(QKV + row_base);
    const device bfloat4* q_in1 = reinterpret_cast<const device bfloat4*>(QKV + row_base + HALF_D);
    const device bfloat4* k_in0 = reinterpret_cast<const device bfloat4*>(QKV + row_base + D_TOTAL);
    const device bfloat4* k_in1 = reinterpret_cast<const device bfloat4*>(QKV + row_base + D_TOTAL + HALF_D);
    const device bfloat4* v_in4 = reinterpret_cast<const device bfloat4*>(QKV + row_base + 2 * D_TOTAL);

    const int64_t out_off = (int64_t(h) * T + int(t)) * DH;
    device bfloat4* q_out0 = reinterpret_cast<device bfloat4*>(Q_OUT + out_off);
    device bfloat4* q_out1 = reinterpret_cast<device bfloat4*>(Q_OUT + out_off + HALF_D);
    device bfloat4* k_out0 = reinterpret_cast<device bfloat4*>(K_OUT + out_off);
    device bfloat4* k_out1 = reinterpret_cast<device bfloat4*>(K_OUT + out_off + HALF_D);
    device bfloat4* v_out4 = reinterpret_cast<device bfloat4*>(V_OUT + out_off);

    #pragma unroll
    for (int i4 = int(lane); i4 < DH4; i4 += 32) {
        v_out4[i4] = v_in4[i4];
    }

    float4 q0 = 0.0f, q1 = 0.0f, k0 = 0.0f, k1 = 0.0f;
    float q_sq = 0.0f, k_sq = 0.0f;
    int i4 = int(lane);
    if (i4 < HALF_D4) {
        q0 = float4(q_in0[i4]);
        q1 = float4(q_in1[i4]);
        q_sq = dot(q0, q0) + dot(q1, q1);
        k0 = float4(k_in0[i4]);
        k1 = float4(k_in1[i4]);
        k_sq = dot(k0, k0) + dot(k1, k1);
    }

    float q_rstd = metal::rsqrt(simd_sum(q_sq) * (1.0f / float(DH)) + COHERE_EPS);
    float k_rstd = metal::rsqrt(simd_sum(k_sq) * (1.0f / float(DH)) + COHERE_EPS);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i4 < HALF_D4) {
        const device bfloat4* qw0 = reinterpret_cast<const device bfloat4*>(Q_NORM_W);
        const device bfloat4* qw1 = reinterpret_cast<const device bfloat4*>(Q_NORM_W + HALF_D);
        const device bfloat4* kw0 = reinterpret_cast<const device bfloat4*>(K_NORM_W);
        const device bfloat4* kw1 = reinterpret_cast<const device bfloat4*>(K_NORM_W + HALF_D);

        int i = i4 << 2;
        float4 c_v = float4(cos_tg[i], cos_tg[i + 1], cos_tg[i + 2], cos_tg[i + 3]);
        float4 s_v = float4(sin_tg[i], sin_tg[i + 1], sin_tg[i + 2], sin_tg[i + 3]);

        float4 qn0 = float4(static_cast<bfloat4>(q0 * q_rstd * float4(qw0[i4])));
        float4 qn1 = float4(static_cast<bfloat4>(q1 * q_rstd * float4(qw1[i4])));
        q_out0[i4] = static_cast<bfloat4>(qn0 * c_v - qn1 * s_v);
        q_out1[i4] = static_cast<bfloat4>(qn0 * s_v + qn1 * c_v);

        float4 kn0 = float4(static_cast<bfloat4>(k0 * k_rstd * float4(kw0[i4])));
        float4 kn1 = float4(static_cast<bfloat4>(k1 * k_rstd * float4(kw1[i4])));
        k_out0[i4] = static_cast<bfloat4>(kn0 * c_v - kn1 * s_v);
        k_out1[i4] = static_cast<bfloat4>(kn0 * s_v + kn1 * c_v);
    }
}

// ---------------------------------------------------------------------------
// 6. Metal 4 NAX Bidirectional FlashAttention (head_dim = 160)
// ---------------------------------------------------------------------------

template<int BQ, int BK, int N_SGS>
kernel void nax_flash_attn_sp_impl(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant int32_t& T [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int ROWS_PER_SG = BQ / N_SGS;
    constexpr int BK_ITERS = BK / 32;

    const int q_tile = int(tgp.x);
    const int h = int(tgp.y);
    const int q_off = q_tile * BQ;
    const int rows = min(BQ, T - q_off);
    const bool full_q = (rows == BQ);
    const int64_t head_base = int64_t(h) * T * 160;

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

    qk_t tQ((device bfloat*)(Q + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{1, 160});
    qk_t tK((device bfloat*)(K + head_base), extents_t(160, T), strides_t{1, 160});
    tg_s_t tS(S_tg, extents_t(BK, BQ), strides_t{1, BK});

    auto D_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op_qk.run(tQ, tK, D_s);
    D_s.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r_start = int(sg) * ROWS_PER_SG;
    const int r_end = r_start + ROWS_PER_SG;
    for (int r = r_start; r < r_end; ++r) {
        if (r < rows) {
            float s[BK_ITERS];
            float rmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < BK_ITERS; ++j) {
                int col = int(lane) + j * 32;
                s[j] = (col < T) ? (S_tg[r * BK + col] * ATTN_SCALE_LOG2) : -INFINITY;
                rmax = max(rmax, s[j]);
            }
            rmax = simd_max(rmax);
            float p[BK_ITERS];
            float psum = 0.0f;
            #pragma unroll
            for (int j = 0; j < BK_ITERS; ++j) {
                int col = int(lane) + j * 32;
                p[j] = (col < T) ? metal::exp2(s[j] - rmax) : 0.0f;
                psum += p[j];
            }
            float inv_sum = 1.0f / simd_sum(psum);
            #pragma unroll
            for (int j = 0; j < BK_ITERS; ++j) {
                int col = int(lane) + j * 32;
                P_tg[r * BK + col] = static_cast<bfloat>(p[j] * inv_sum);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < BK_ITERS; ++j) {
                P_tg[r * BK + int(lane) + j * 32] = bfloat(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    a_p_t tP(P_tg, extents_t(BK, BQ), strides_t{1, BK});
    b_v_t tV((device bfloat*)(V + head_base), extents_t(160, T), strides_t{1, 160});
    auto D_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    op_pv.run(tP, tV, D_o);
    auto Dout = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < D_o.get_capacity(); ++i) Dout[i] = static_cast<bfloat>(D_o[i]);
    out_t tO((device bfloat*)(O + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{1, 160});
    if (full_q) {
        auto o_s = tO.template slice<160, BQ>(0, 0);
        Dout.store(o_s);
    } else {
        Dout.store(tO);
    }
}

template [[host_name("nax_flash_d160_q16_k64")]]
kernel void nax_flash_attn_sp_impl<16, 64, 2>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint, uint);

template [[host_name("nax_flash_d160_q32_k128")]]
kernel void nax_flash_attn_sp_impl<32, 128, 4>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint, uint);

template [[host_name("nax_flash_d160_q16_k256")]]
kernel void nax_flash_attn_sp_impl<16, 256, 4>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint, uint);

kernel void nax_flash_d160_tiled(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant int32_t& T [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint tid = tid3.x;
    constexpr int BQ = 32;
    constexpr int BK = 128;
    constexpr int N_SGS = 4;
    constexpr int ROWS_PER_SG = 8;
    constexpr int BK_ITERS = 4;

    const int q_tile = int(tgp.x);
    const int h = int(tgp.y);
    const int q_off = q_tile * BQ;
    const int rows = min(BQ, T - q_off);
    const bool full_q = (rows == BQ);
    const int64_t head_base = int64_t(h) * T * 160;

    threadgroup float S_tg[BQ * BK];
    threadgroup bfloat P_tg[BQ * BK];
    threadgroup float m_tg[BQ];
    threadgroup float l_tg[BQ];
    threadgroup float alpha_tg[BQ];

    if (int(tid) < BQ) {
        m_tg[tid] = -INFINITY;
        l_tg[tid] = 0.0f;
        alpha_tg[tid] = 0.0f;
    }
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

    qk_t tQ((device bfloat*)(Q + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{1, 160});
    tg_s_t tS(S_tg, extents_t(BK, BQ), strides_t{1, BK});
    a_p_t tP0(P_tg, extents_t(BK, BQ), strides_t{1, BK});
    b_v_t tV0((device bfloat*)(V + head_base), extents_t(160, min(BK, T)), strides_t{1, 160});
    auto O0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O0.get_capacity(); ++i) O0[i] = 0.0f;

    const int r_start = int(sg) * ROWS_PER_SG;
    const int r_end = r_start + ROWS_PER_SG;

    for (int k_off = 0; k_off < T; k_off += BK) {
        const int k_rows = min(BK, T - k_off);
        qk_t tK((device bfloat*)(K + head_base + int64_t(k_off) * 160), extents_t(160, k_rows), strides_t{1, 160});
        auto D_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        if (full_q && k_rows == BK) {
            auto q_s = tQ.template slice<160, BQ>(0, 0);
            auto k_s = tK.template slice<160, BK>(0, 0);
            op_qk.run(q_s, k_s, D_s);
        } else {
            op_qk.run(tQ, tK, D_s);
        }
        D_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = r_start; r < r_end; ++r) {
            if (r < rows) {
                float s[BK_ITERS];
                float rmax = -INFINITY;
                #pragma unroll
                for (int j = 0; j < BK_ITERS; ++j) {
                    int col = k_off + int(lane) + j * 32;
                    s[j] = (col < T) ? (S_tg[r * BK + int(lane) + j * 32] * ATTN_SCALE_LOG2) : -INFINITY;
                    rmax = max(rmax, s[j]);
                }
                rmax = simd_max(rmax);
                float m_old = m_tg[r];
                float m_new = max(m_old, rmax);
                float alpha = (k_off == 0) ? 0.0f : metal::exp2(m_old - m_new);
                float psum = 0.0f;
                #pragma unroll
                for (int j = 0; j < BK_ITERS; ++j) {
                    int col = k_off + int(lane) + j * 32;
                    float pv = (col < T) ? metal::exp2(s[j] - m_new) : 0.0f;
                    psum += pv;
                    P_tg[r * BK + int(lane) + j * 32] = static_cast<bfloat>(pv);
                }
                float rsum = simd_sum(psum);
                if (lane == 0) {
                    m_tg[r] = m_new;
                    l_tg[r] = (k_off == 0) ? rsum : fma(l_tg[r], alpha, rsum);
                    alpha_tg[r] = alpha;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < BK_ITERS; ++j) {
                    P_tg[r * BK + int(lane) + j * 32] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_off > 0) {
            #pragma unroll
            for (uint16_t i = 0; i < O0.get_capacity(); ++i) {
                auto idx = O0.get_multidimensional_index(i);
                O0[i] *= alpha_tg[idx[1]];
            }
        }
        b_v_t tV((device bfloat*)(V + head_base + int64_t(k_off) * 160), extents_t(160, k_rows), strides_t{1, 160});
        if (k_rows == BK) {
            auto p_s = tP0.template slice<BK, BQ>(0, 0);
            auto v_s = tV.template slice<160, BK>(0, 0);
            op_pv.run(p_s, v_s, O0);
        } else {
            op_pv.run(tP0, tV, O0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < rows) {
        l_tg[tid] = 1.0f / l_tg[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Dout0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < O0.get_capacity(); ++i) {
        auto idx = O0.get_multidimensional_index(i);
        Dout0[i] = static_cast<bfloat>(O0[i] * l_tg[idx[1]]);
    }
    out_t tO((device bfloat*)(O + head_base + int64_t(q_off) * 160), extents_t(160, rows), strides_t{1, 160});
    if (full_q) {
        auto o_s = tO.template slice<160, BQ>(0, 0);
        Dout0.store(o_s);
    } else {
        Dout0.store(tO);
    }
}

// ---------------------------------------------------------------------------
// 7. Direct-from-heads NAX O-projection ([1, 8, T, 160] -> [T, 1280] + res)
// ---------------------------------------------------------------------------

template<int TSM, int TSN, int KS>
kernel void nax_oproj_sk_impl(
    const device bfloat* Y_IN [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* BIAS [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant int32_t& M [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint k_grp [[simdgroup_index_in_threadgroup]])
{
    constexpr int H = 8;
    constexpr int DH = 160;
    constexpr int N = 1280;
    constexpr int K = 1280;
    constexpr int H_PER_SG = H / KS;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    int m_off = tile_m * TSM;
    if (m_off >= M) return;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    a_t_ tA0((device bfloat*)(Y_IN + int64_t(m_off) * DH), extents_t(DH, rows), strides_t{1, DH});
    b_t_ tB0((device int8_t*)(B + int64_t(n_off) * K), extents_t(DH, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

    const bool full_m = (rows == TSM);
    const int h0 = int(k_grp) * H_PER_SG;
    #pragma unroll
    for (int hh = 0; hh < H_PER_SG; ++hh) {
        int h = h0 + hh;
        a_t_ tAh((device bfloat*)(Y_IN + (int64_t(h) * M + m_off) * DH), extents_t(DH, rows), strides_t{1, DH});
        b_t_ tBh((device int8_t*)(B + int64_t(n_off) * K + int64_t(h) * DH), extents_t(DH, TSN), strides_t{1, K});
        if (full_m) {
            auto a = tAh.template slice<metal::dynamic_extent, TSM>(0, 0);
            auto b = tBh.template slice<metal::dynamic_extent, TSN>(0, 0);
            op.run(a, b, Dacc);
        } else {
            op.run(tAh, tBh, Dacc);
        }
    }

    constexpr int TG_SLOTS = (KS == 8) ? 4 : ((KS == 4) ? 2 : (KS - 1));
    threadgroup float partials[TG_SLOTS * TSM * TSN];
    if constexpr (KS == 8) {
        if (k_grp >= 4) {
            tg_f_t tP(partials + (k_grp - 4) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            Dacc.store(tP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp < 4) {
            tg_f_t tP(partials + k_grp * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
            if (k_grp >= 2) {
                tg_f_t tP2(partials + k_grp * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
                Dacc.store(tP2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp < 2) {
            tg_f_t tP(partials + (k_grp + 2) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
            if (k_grp == 1) {
                tg_f_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
                Dacc.store(tP1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp != 0) return;
        {
            tg_f_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP1);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }
    } else if constexpr (KS == 4) {
        if (k_grp >= 2) {
            tg_f_t tP(partials + (k_grp - 2) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            Dacc.store(tP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp < 2) {
            tg_f_t tP(partials + k_grp * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
            if (k_grp == 1) {
                tg_f_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
                Dacc.store(tP1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp != 0) return;
        {
            tg_f_t tP1(partials + (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP1);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }
    } else {
        if (k_grp > 0) {
            tg_f_t tP(partials + (k_grp - 1) * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            Dacc.store(tP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_grp != 0) return;
        for (int g = 0; g < KS - 1; ++g) {
            tg_f_t tP(partials + g * (TSM * TSN), extents_t(TSN, TSM), strides_t{1, TSN});
            auto part = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            part.load(tP);
            #pragma unroll
            for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
        }
    }

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c] + float(BIAS[n_off + c]);
        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
        Dout[i] = static_cast<bfloat>(d);
    }
    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

template [[host_name("nax_oproj_sk_16x32_k8")]]
kernel void nax_oproj_sk_impl<16, 32, 8>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint);

template [[host_name("nax_oproj_sk_32x32_k4")]]
kernel void nax_oproj_sk_impl<32, 32, 4>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint);

template [[host_name("nax_oproj_sk_32x16_k4")]]
kernel void nax_oproj_sk_impl<32, 16, 4>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint);

kernel void nax_oproj_coop_64x32(
    const device bfloat* Y_IN [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* BIAS [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant int32_t& M [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    constexpr int H = 8;
    constexpr int DH = 160;
    constexpr int TSM = 64;
    constexpr int TSN = 32;
    constexpr int N = 1280;
    constexpr int K = 1280;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    int m_off = tile_m * TSM;
    if (m_off >= M) return;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using a_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using b_t_ = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using y_t_ = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    a_t_ tA0((device bfloat*)(Y_IN + int64_t(m_off) * DH), extents_t(DH, rows), strides_t{1, DH});
    b_t_ tB0((device int8_t*)(B + int64_t(n_off) * K), extents_t(DH, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

    const bool full_m = (rows == TSM);
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        a_t_ tAh((device bfloat*)(Y_IN + (int64_t(h) * M + m_off) * DH), extents_t(DH, rows), strides_t{1, DH});
        b_t_ tBh((device int8_t*)(B + int64_t(n_off) * K + int64_t(h) * DH), extents_t(DH, TSN), strides_t{1, K});
        if (full_m) {
            auto a = tAh.template slice<metal::dynamic_extent, TSM>(0, 0);
            auto b = tBh.template slice<metal::dynamic_extent, TSN>(0, 0);
            op.run(a, b, Dacc);
        } else {
            op.run(tAh, tBh, Dacc);
        }
    }

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); i++) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = float(Dacc[i]) * SW[n_off + c] + float(BIAS[n_off + c]);
        if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
        Dout[i] = static_cast<bfloat>(d);
    }
    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    if (full_m) {
        auto d = tY.template slice<TSN, TSM>(0, 0);
        Dout.store(d);
    } else {
        Dout.store(tY);
    }
}

// ---------------------------------------------------------------------------
// 8. Fused GLU + DWConv1d(k=9, pad=4) + BN + SiLU (D = 1280)
// ---------------------------------------------------------------------------

kernel void glu_dwconv1d_k9_bn_silu(
    const device bfloat* AB [[buffer(0)]],
    const device bfloat* DW_W [[buffer(1)]],
    const device float* BN_SCALE [[buffer(2)]],
    const device float* BN_BIAS [[buffer(3)]],
    device bfloat* OUT [[buffer(4)]],
    constant int32_t& T [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    constexpr int TILE_T = 32;
    constexpr int TILE_C = 32;
    constexpr int HALF_K = 4;
    constexpr int D = 1280;

    const int c = int(tgp.x) * TILE_C + int(ltid.x);
    const int t0 = int(tgp.y) * TILE_T;
    const int cx = int(ltid.x);
    const int ty = int(ltid.y);

    threadgroup bfloat glu_buf[TILE_T + 8][TILE_C];

    for (int r = ty; r < TILE_T + 8; r += 4) {
        int t = t0 + r - HALF_K;
        bfloat g = bfloat(0.0f);
        if (t >= 0 && t < T) {
            int64_t base = int64_t(t) * (2 * D) + c;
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
            OUT[int64_t(t) * D + c] = static_cast<bfloat>(out_v);
        }
    }
}
