#include <metal_stdlib>
#include <metal_numeric>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

constant constexpr float DEC_EPS = 2.44140625e-10f;
constant constexpr float DEC_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr float DEC_LOG2E = 1.4426950408889634f;

// ===========================================================================
// PART A: Subsampler Conv2D + Linear + Encoder Bridge Projection
// ===========================================================================

struct SubConvParams {
    int32_t H_in;
    int32_t W_in;
    int32_t H_out;
    int32_t W_out;
};

// Stage 0: Conv2d(1 -> 256, k=3, s=2, pad=1) + SiLU
// Input: [H_in, W_in] bf16; Weight: [256, 3, 3, 1] bf16; Output: [H_out, W_out, 256] bf16
kernel void sub_conv0_silu(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant SubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int oc = int(gid.x);
    int ow = int(gid.y);
    int oh = int(gid.z);
    if (oc >= 256 || ow >= p.W_out || oh >= p.H_out) return;

    float acc = float(B[oc]);
    const device bfloat* w_oc = W + oc * 9;
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= p.H_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= p.W_in) continue;
            acc += float(X[ih * p.W_in + iw]) * float(w_oc[kh * 3 + kw]);
        }
    }
    float v = float(static_cast<bfloat>(acc));
    Y[(oh * p.W_out + ow) * 256 + oc] = static_cast<bfloat>(v / (1.0f + metal::exp(-v)));
}

// Stage 1/2a: Depthwise Conv2d(256, k=3, s=2, pad=1, groups=256)
// Input: [H_in, W_in, 256] bf16; Weight: [256, 3, 3, 1] bf16; Output: [H_out, W_out, 256] bf16
kernel void sub_dwconv2d(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant SubConvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int ow = int(gid.y);
    int oh = int(gid.z);
    if (c >= 256 || ow >= p.W_out || oh >= p.H_out) return;

    float acc = float(B[c]);
    const device bfloat* w_c = W + c * 9;
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= p.H_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= p.W_in) continue;
            acc += float(X[(ih * p.W_in + iw) * 256 + c]) * float(w_c[kh * 3 + kw]);
        }
    }
    Y[(oh * p.W_out + ow) * 256 + c] = static_cast<bfloat>(acc);
}

// Stage 1/2b: Pointwise Conv2d(256 -> 256, k=1) + SiLU
// Input: [N_pos, 256] bf16; Weight: [256, 256] bf16; Output: [N_pos, 256] bf16
kernel void sub_pwconv2d_silu(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* B [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant int32_t& N_pos [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int oc = int(gid.x);
    int pos = int(gid.y);
    if (oc >= 256 || pos >= N_pos) return;

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X + pos * 256);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(W + oc * 256);
    float acc = float(B[oc]);
    for (int k = 0; k < 64; ++k) {
        acc += dot(float4(x4[k]), float4(w4[k]));
    }
    float v = float(static_cast<bfloat>(acc));
    Y[pos * 256 + oc] = static_cast<bfloat>(v / (1.0f + metal::exp(-v)));
}

// Coalesced channel-major transpose: [T, 16, 256] bf16 -> [T, 256, 16] (= [T, 4096]) bf16
kernel void sub_transpose_flatten(
    const device bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant int32_t& T [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int tf = int(gid.y);
    int t = tf >> 4;
    int f = tf & 15;
    if (c >= 256 || t >= T) return;
    Y[int64_t(t) * 4096 + c * 16 + f] = X[int64_t(t) * 4096 + f * 256 + c];
}

// Metal 4 NAX Subsampler Linear: [T, 4096] bf16 @ [1280, 4096]^T bf16 + bias -> [T, 1280] bf16
kernel void sub_linear_nax(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    const device bfloat* BIAS [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant int32_t& M [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int K = 4096;
    constexpr int N = 1280;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    const int m_off = tile_m * TSM;
    if (m_off >= M) return;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using t_bf = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    t_bf tA((device bfloat*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    t_bf tB((device bfloat*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, Dacc);
    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        auto idx = Dacc.get_multidimensional_index(i);
        Dout[i] = static_cast<bfloat>(Dacc[i] + float(BIAS[n_off + idx[0]]));
    }
    t_bf tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    Dout.store(tY);
}

// Encoder bridge: [T, 1280] bf16 @ [1024, 1280]^T bf16 -> [T, 1024] bf16 (Metal 4 NAX)
kernel void enc_bridge_bf16(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant int32_t& M [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int K = 1280;
    constexpr int N = 1024;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    const int m_off = tile_m * TSM;
    if (m_off >= M) return;
    const int rows = min(TSM, M - m_off);
    const int n_off = tile_n * TSN;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using t_bf = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, metal::dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    t_bf tA((device bfloat*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    t_bf tB((device bfloat*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, Dacc);
    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) Dout[i] = static_cast<bfloat>(Dacc[i]);
    t_bf tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    Dout.store(tY);
}

// ===========================================================================
// PART B: 8-Layer GQA Decoder Kernels (`nax_i8`, H=1024, I=3072, nH=8, nKV=4, Dh=128)
// ===========================================================================

struct DecLinParams {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t _pad;
};

// NAX W8A16 linear for multi-token decoder steps (M >= 1) + cross_kv_mega
template<int TSM, int TSN, bool HAS_RES>
kernel void dec_nax_i8_impl(
    const device bfloat* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* RES [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant DecLinParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]])
{
    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    const int m_off = tile_m * TSM;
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
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    a_t_ tA((device bfloat*)(A + int64_t(m_off) * K), extents_t(K, rows), strides_t{1, K});
    b_t_ tB((device int8_t*)(B + int64_t(n_off) * K), extents_t(K, TSN), strides_t{1, K});
    auto Dacc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, Dacc);

    auto Dout = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        auto idx = Dacc.get_multidimensional_index(i);
        int c = idx[0];
        int r = idx[1];
        float d = Dacc[i] * SW[n_off + c];
        if constexpr (HAS_RES) {
            if (r < rows) d = float(RES[int64_t(m_off + r) * N + n_off + c]) + float(static_cast<bfloat>(d));
        }
        Dout[i] = static_cast<bfloat>(d);
    }
    y_t_ tY(Y + int64_t(m_off) * N + n_off, extents_t(TSN, rows), strides_t{1, N});
    Dout.store(tY);
}

template [[host_name("dec_nax_i8_32x32")]]
kernel void dec_nax_i8_impl<32, 32, false>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant DecLinParams&, uint);

template [[host_name("dec_nax_i8_32x32_res")]]
kernel void dec_nax_i8_impl<32, 32, true>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant DecLinParams&, uint);

template [[host_name("dec_nax_i8_32x64")]]
kernel void dec_nax_i8_impl<32, 64, false>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant DecLinParams&, uint);

// Rowwise INT8 embedding lookup: ids [M] -> out [M, 1024] bf16
kernel void dec_embed_i8(
    const device uint32_t* IDS [[buffer(0)]],
    const device int8_t* WQ [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint32_t tok = IDS[m];
    float sc = SW[tok];
    const device char4* w4 = reinterpret_cast<const device char4*>(WQ + int64_t(tok) * 1024);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(OUT + int64_t(m) * 1024);
    for (int i = int(tid); i < 256; i += 128) {
        o4[i] = static_cast<bfloat4>(float4(w4[i]) * sc);
    }
}

// Decoder RMSNorm (D = 1024, 4 simdgroups = 128 threads)
kernel void dec_rmsnorm_1024(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X + int64_t(row) * 1024);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(W);
    device bfloat4* y4 = reinterpret_cast<device bfloat4*>(Y + int64_t(row) * 1024);

    float4 v0 = float4(x4[tid]);
    float4 v1 = float4(x4[tid + 128]);
    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float sg_sq[4];
    if (lane == 0) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = metal::rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) * (1.0f / 1024.0f) + DEC_EPS);

    y4[tid] = static_cast<bfloat4>(v0 * rstd * float4(w4[tid]));
    y4[tid + 128] = static_cast<bfloat4>(v1 * rstd * float4(w4[tid + 128]));
}

// Split cross_kv_mega [S, 16384] -> CK[8, 8, S, 128] (RMSNormed) + CV[8, 8, S, 128]
kernel void dec_cross_kv_split(
    const device bfloat* KV_ALL [[buffer(0)]],
    const device bfloat* CK_NORM_W [[buffer(1)]], // [8, 128]
    device bfloat* CK [[buffer(2)]],             // [8, 8, S, 128]
    device bfloat* CV [[buffer(3)]],             // [8, 8, S, 128]
    constant int32_t& S [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint h [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int s = int(tgp.x);
    int l = int(tgp.y);
    int64_t k_in = int64_t(s) * 16384 + int64_t(l) * 1024 + int(h) * 128;
    int64_t v_in = int64_t(s) * 16384 + 8192 + int64_t(l) * 1024 + int(h) * 128;
    int64_t out_off = ((int64_t(l) * 8 + int(h)) * S + s) * 128;

    const device bfloat4* kin4 = reinterpret_cast<const device bfloat4*>(KV_ALL + k_in);
    const device bfloat4* vin4 = reinterpret_cast<const device bfloat4*>(KV_ALL + v_in);
    const device bfloat4* nw4 = reinterpret_cast<const device bfloat4*>(CK_NORM_W + int64_t(l) * 128);
    device bfloat4* ko4 = reinterpret_cast<device bfloat4*>(CK + out_off);
    device bfloat4* vo4 = reinterpret_cast<device bfloat4*>(CV + out_off);

    float4 kv = float4(kin4[lane]);
    float rstd = metal::rsqrt(simd_sum(dot(kv, kv)) * (1.0f / 128.0f) + DEC_EPS);
    ko4[lane] = static_cast<bfloat4>(kv * rstd * float4(nw4[lane]));
    vo4[lane] = vin4[lane];
}

// Decoder QKV split + Q/K RMSNorm + RoPE + write K/V into static self-KV cache [4, MAX_KV, 128]
struct DecQkvParams {
    int32_t M;
    int32_t offset;
    int32_t max_kv;
    int32_t _pad;
};

kernel void dec_qkv_norm_rope_cache(
    const device bfloat* QKV [[buffer(0)]],      // [M, 2048]
    const device bfloat* SQ_W [[buffer(1)]],     // [128]
    const device bfloat* SK_W [[buffer(2)]],     // [128]
    const device float* INV_FREQ [[buffer(3)]],  // [64]
    device bfloat* Q_OUT [[buffer(4)]],          // [8, M, 128]
    device bfloat* K_CACHE [[buffer(5)]],        // [4, MAX_KV, 128]
    device bfloat* V_CACHE [[buffer(6)]],        // [4, MAX_KV, 128]
    constant DecQkvParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 8 simdgroups (256 threads): sg 0..7 handles Q head sg; sg 0..3 also handles K/V head sg.
    threadgroup float cos_tg[64];
    threadgroup float sin_tg[64];
    float pos = float(int(t) + p.offset);
    if (tid < 64) {
        float c;
        float s = metal::sincos(pos * INV_FREQ[tid], c);
        cos_tg[tid] = c;
        sin_tg[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int64_t row = int64_t(t) * 2048;
    // Q head sg (0..7)
    {
        const device bfloat4* qi0 = reinterpret_cast<const device bfloat4*>(QKV + row + int(sg) * 128);
        const device bfloat4* qi1 = reinterpret_cast<const device bfloat4*>(QKV + row + int(sg) * 128 + 64);
        const device bfloat4* qw0 = reinterpret_cast<const device bfloat4*>(SQ_W);
        const device bfloat4* qw1 = reinterpret_cast<const device bfloat4*>(SQ_W + 64);
        device bfloat4* qo0 = reinterpret_cast<device bfloat4*>(Q_OUT + (int64_t(sg) * p.M + int(t)) * 128);
        device bfloat4* qo1 = reinterpret_cast<device bfloat4*>(Q_OUT + (int64_t(sg) * p.M + int(t)) * 128 + 64);

        float4 a0 = 0.0f, a1 = 0.0f;
        float sq = 0.0f;
        if (lane < 16) {
            a0 = float4(qi0[lane]);
            a1 = float4(qi1[lane]);
            sq = dot(a0, a0) + dot(a1, a1);
        }
        float rstd = metal::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + DEC_EPS);
        if (lane < 16) {
            int i = int(lane) << 2;
            float4 cv = float4(cos_tg[i], cos_tg[i+1], cos_tg[i+2], cos_tg[i+3]);
            float4 sv = float4(sin_tg[i], sin_tg[i+1], sin_tg[i+2], sin_tg[i+3]);
            float4 n0 = float4(static_cast<bfloat4>(a0 * rstd * float4(qw0[lane])));
            float4 n1 = float4(static_cast<bfloat4>(a1 * rstd * float4(qw1[lane])));
            qo0[lane] = static_cast<bfloat4>(n0 * cv - n1 * sv);
            qo1[lane] = static_cast<bfloat4>(n0 * sv + n1 * cv);
        }
    }
    // K/V head sg (0..3)
    if (sg < 4) {
        int kv_pos = p.offset + int(t);
        int64_t dst_off = (int64_t(sg) * p.max_kv + kv_pos) * 128;
        const device bfloat4* vi = reinterpret_cast<const device bfloat4*>(QKV + row + 1536 + int(sg) * 128);
        device bfloat4* vo = reinterpret_cast<device bfloat4*>(V_CACHE + dst_off);
        vo[lane] = vi[lane];

        const device bfloat4* ki0 = reinterpret_cast<const device bfloat4*>(QKV + row + 1024 + int(sg) * 128);
        const device bfloat4* ki1 = reinterpret_cast<const device bfloat4*>(QKV + row + 1024 + int(sg) * 128 + 64);
        const device bfloat4* kw0 = reinterpret_cast<const device bfloat4*>(SK_W);
        const device bfloat4* kw1 = reinterpret_cast<const device bfloat4*>(SK_W + 64);
        device bfloat4* ko0 = reinterpret_cast<device bfloat4*>(K_CACHE + dst_off);
        device bfloat4* ko1 = reinterpret_cast<device bfloat4*>(K_CACHE + dst_off + 64);

        float4 b0 = 0.0f, b1 = 0.0f;
        float sq = 0.0f;
        if (lane < 16) {
            b0 = float4(ki0[lane]);
            b1 = float4(ki1[lane]);
            sq = dot(b0, b0) + dot(b1, b1);
        }
        float rstd = metal::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + DEC_EPS);
        if (lane < 16) {
            int i = int(lane) << 2;
            float4 cv = float4(cos_tg[i], cos_tg[i+1], cos_tg[i+2], cos_tg[i+3]);
            float4 sv = float4(sin_tg[i], sin_tg[i+1], sin_tg[i+2], sin_tg[i+3]);
            float4 n0 = float4(static_cast<bfloat4>(b0 * rstd * float4(kw0[lane])));
            float4 n1 = float4(static_cast<bfloat4>(b1 * rstd * float4(kw1[lane])));
            ko0[lane] = static_cast<bfloat4>(n0 * cv - n1 * sv);
            ko1[lane] = static_cast<bfloat4>(n0 * sv + n1 * cv);
        }
    }
}

// Decoder CQ RMSNorm + transpose [M, 1024] -> [8, M, 128]
kernel void dec_cq_norm_transpose(
    const device bfloat* CQ [[buffer(0)]],
    const device bfloat* CQ_W [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant int32_t& M [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint h [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(CQ + int64_t(t) * 1024 + int(h) * 128);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(CQ_W);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(OUT + (int64_t(h) * M + int(t)) * 128);

    float4 v = float4(x4[lane]);
    float rstd = metal::rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + DEC_EPS);
    o4[lane] = static_cast<bfloat4>(v * rstd * float4(w4[lane]));
}

// Decoder SwiGLU [M, 6144] -> [M, 3072]
kernel void dec_swiglu_3072(
    const device bfloat* GU [[buffer(0)]],
    device bfloat* OUT [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx4 = int(gid.x);
    int m = int(gid.y);
    if (idx4 >= 768) return;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(m) * 6144);
    const device bfloat4* u4 = reinterpret_cast<const device bfloat4*>(GU + int64_t(m) * 6144 + 3072);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(OUT + int64_t(m) * 3072);
    float4 g = float4(g4[idx4]);
    float4 u = float4(u4[idx4]);
    o4[idx4] = static_cast<bfloat4>((g / (1.0f + metal::exp(-g))) * u);
}

// Decoder Causal GQA Self-Attention + Direct Flat Output [M, 1024]
// Grid: (M, 8, 1), TG: (32, 1, 1) — 1 simdgroup per (query_pos, head)
struct DecAttnParams {
    int32_t M;
    int32_t kv_len;   // total valid KV length (offset + M for self, S for cross)
    int32_t offset;   // causal offset (self) or -1 (non-causal cross)
    int32_t kv_stride; // max_kv (self) or S (cross)
};

kernel void dec_attention_flat(
    const device bfloat* Q [[buffer(0)]], // [8, M, 128]
    const device bfloat* K [[buffer(1)]], // [nKV, kv_stride, 128]
    const device bfloat* V [[buffer(2)]], // [nKV, kv_stride, 128]
    device bfloat* OUT [[buffer(3)]],     // [M, 1024] (already transposed & flattened!)
    constant DecAttnParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int m = int(tgp.x);
    int h = int(tgp.y);
    bool is_causal = (p.offset >= 0);
    int kvh = is_causal ? (h >> 1) : h; // GQA 8->4 for self, 8->8 for cross
    int max_k = is_causal ? (p.offset + m + 1) : p.kv_len;

    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(Q + (int64_t(h) * p.M + m) * 128);
    float4 qv = float4(q4[lane]) * DEC_ATTN_SCALE;

    int64_t kv_head_base = int64_t(kvh) * p.kv_stride * 128;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc = 0.0f;

    for (int k = 0; k < max_k; ++k) {
        const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(K + kv_head_base + int64_t(k) * 128);
        const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(V + kv_head_base + int64_t(k) * 128);
        float score = simd_sum(dot(qv, float4(k4[lane])));
        float m_new = max(m_max, score);
        float alpha = (k == 0) ? 0.0f : metal::exp2((m_max - m_new) * DEC_LOG2E);
        float prob = metal::exp2((score - m_new) * DEC_LOG2E);
        l_sum = l_sum * alpha + prob;
        acc = acc * alpha + prob * float4(v4[lane]);
        m_max = m_new;
    }

    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(OUT + int64_t(m) * 1024 + h * 128);
    out4[lane] = static_cast<bfloat4>(acc * (1.0f / l_sum));
}

// Split-K FlashDecoding for M=1 attention.
// Partial: one simdgroup per (head, split). Grid: (DEC_HEADS, splits, 1), TG: (32,1,1).
// Each partial writes [128 float acc, max, sum_exp] at stride 132 floats.
struct DecAttnSplitParams {
    int32_t kv_len;
    int32_t offset;    // causal offset for self-attn, -1 for cross-attn
    int32_t kv_stride; // max_kv (self) or S (cross)
    int32_t splits;
};

kernel void dec_attention_splitk_partial(
    const device bfloat* Q [[buffer(0)]],       // [8, 1, 128]
    const device bfloat* K [[buffer(1)]],       // [nKV, kv_stride, 128]
    const device bfloat* V [[buffer(2)]],       // [nKV, kv_stride, 128]
    device float* PARTIALS [[buffer(3)]],       // [8, splits, 132]
    constant DecAttnSplitParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]], // x = head, y = split
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgp.x);
    int split = int(tgp.y);
    int splits = p.splits;
    bool is_causal = (p.offset >= 0);
    int kvh = is_causal ? (h >> 1) : h;
    int max_k = is_causal ? (p.offset + 1) : p.kv_len;

    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(Q + int64_t(h) * 128);
    float4 qv = float4(q4[lane]) * DEC_ATTN_SCALE;

    int64_t kv_head_base = int64_t(kvh) * p.kv_stride * 128;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc = 0.0f;
    bool has = false;

    for (int k = split; k < max_k; k += splits) {
        const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(K + kv_head_base + int64_t(k) * 128);
        const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(V + kv_head_base + int64_t(k) * 128);
        float score = simd_sum(dot(qv, float4(k4[lane])));
        float4 vv = float4(v4[lane]);
        if (!has) {
            m_max = score;
            l_sum = 1.0f;
            acc = vv;
            has = true;
        } else {
            float m_new = max(m_max, score);
            float alpha = metal::exp2((m_max - m_new) * DEC_LOG2E);
            float prob = metal::exp2((score - m_new) * DEC_LOG2E);
            l_sum = l_sum * alpha + prob;
            acc = acc * alpha + prob * vv;
            m_max = m_new;
        }
    }

    int rec = (h * splits + split) * 132;
    reinterpret_cast<device float4*>(PARTIALS + rec)[lane] = acc;
    if (lane == 0) {
        PARTIALS[rec + 128] = m_max;
        PARTIALS[rec + 129] = l_sum;
    }
}

// Combine split-K partials for one head. Grid: (DEC_HEADS, 1, 1), TG: (32,1,1).
kernel void dec_attention_splitk_combine(
    const device float* PARTIALS [[buffer(0)]],
    device bfloat* OUT [[buffer(1)]],           // [1, 1024]
    constant int32_t& splits [[buffer(2)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    float m_global = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        float ms = PARTIALS[(int(h) * splits + s) * 132 + 128];
        m_global = max(m_global, ms);
    }
    float l_tot = 0.0f;
    float4 acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        int rec = (int(h) * splits + s) * 132;
        float ms = PARTIALS[rec + 128];
        float ls = PARTIALS[rec + 129];
        float w = (ms == -INFINITY) ? 0.0f : metal::exp2((ms - m_global) * DEC_LOG2E);
        l_tot += ls * w;
        float4 a = reinterpret_cast<const device float4*>(PARTIALS + rec)[lane];
        acc = fma(a, float4(w), acc);
    }
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(OUT + int(h) * 128);
    out4[lane] = static_cast<bfloat4>(acc * (1.0f / l_tot));
}

// ===========================================================================
// PART C: Ultra-Fast M=1 Vectorized 16-Byte (int4) INT8 GEMV Kernels
// ===========================================================================

// Fused RMSNorm(1024) + 16-byte (int4) coalesced INT8 GEMV [1, 1024] -> [1, N]
// Grid: (ceil(N / 32), 1, 1), TG: (256, 1, 1) — 8 simdgroups, 4 rows/simdgroup
kernel void dec_gemv_rmsnorm_v16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* NW [[buffer(1)]],
    const device int8_t* WQ [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant int32_t& N [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 8;
    constexpr int RPS = 4;
    threadgroup bfloat4 x_tg[256];
    threadgroup float sg_sq[NSG];

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X);
    const device bfloat4* nw4 = reinterpret_cast<const device bfloat4*>(NW);

    // 256 threads load 256 bfloat4s (1024 elements) in 1 iteration!
    float4 xv = float4(x4[tid]);
    float sq = simd_sum(dot(xv, xv));
    if (lane == 0) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]
                 + sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7];
    float rstd = metal::rsqrt(tot_sq * (1.0f / 1024.0f) + DEC_EPS);
    x_tg[tid] = static_cast<bfloat4>(xv * rstd * float4(nw4[tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int base_n = (int(tgp) * NSG + int(sg)) * RPS;
    if (base_n >= N) return;

    float4 acc[RPS];
    const device int4* wp[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        acc[r] = 0.0f;
        int rn = min(base_n + r, N - 1);
        wp[r] = reinterpret_cast<const device int4*>(WQ + int64_t(rn) * 1024);
    }

    // K = 1024 -> K16 = 64 -> 2 iterations of 32 lanes!
    #pragma unroll
    for (int k = int(lane); k < 64; k += 32) {
        int k4 = k << 2;
        float4 x0 = float4(x_tg[k4]);
        float4 x1 = float4(x_tg[k4 + 1]);
        float4 x2 = float4(x_tg[k4 + 2]);
        float4 x3 = float4(x_tg[k4 + 3]);
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            int4 w16 = wp[r][k];
            acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
            acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
            acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
            acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
        int rn = base_n + r;
        if (lane == 0 && rn < N) {
            Y[rn] = static_cast<bfloat>(tot * SW[rn]);
        }
    }
}

// Fused RMSNorm(1024) + Gate+Up SwiGLU 16-byte (int4) INT8 GEMV [1, 1024] -> [1, 3072]
// Grid: (3072 / 16, 1, 1), TG: (256, 1, 1) — 8 simdgroups, 2 rows/simdgroup
kernel void dec_gemv_rmsnorm_swiglu_v16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* NW [[buffer(1)]],
    const device int8_t* WQ [[buffer(2)]], // [6144, 1024]
    const device float* SW [[buffer(3)]],  // [6144]
    device bfloat* Y [[buffer(4)]],        // [3072]
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 8;
    constexpr int RPS = 2;
    threadgroup bfloat4 x_tg[256];
    threadgroup float sg_sq[NSG];

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X);
    const device bfloat4* nw4 = reinterpret_cast<const device bfloat4*>(NW);

    float4 xv = float4(x4[tid]);
    float sq = simd_sum(dot(xv, xv));
    if (lane == 0) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]
                 + sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7];
    float rstd = metal::rsqrt(tot_sq * (1.0f / 1024.0f) + DEC_EPS);
    x_tg[tid] = static_cast<bfloat4>(xv * rstd * float4(nw4[tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int base_n = (int(tgp) * NSG + int(sg)) * RPS;
    if (base_n >= 3072) return;

    float4 ag[RPS], au[RPS];
    const device int4* wg[RPS];
    const device int4* wu[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
        int rn = min(base_n + r, 3071);
        wg[r] = reinterpret_cast<const device int4*>(WQ + int64_t(rn) * 1024);
        wu[r] = reinterpret_cast<const device int4*>(WQ + int64_t(rn + 3072) * 1024);
    }

    #pragma unroll
    for (int k = int(lane); k < 64; k += 32) {
        int k4 = k << 2;
        float4 x0 = float4(x_tg[k4]);
        float4 x1 = float4(x_tg[k4 + 1]);
        float4 x2 = float4(x_tg[k4 + 2]);
        float4 x3 = float4(x_tg[k4 + 3]);
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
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
        }
    }
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        int rn = base_n + r;
        float g = float(static_cast<bfloat>(simd_sum(ag[r].x + ag[r].y + ag[r].z + ag[r].w) * SW[rn]));
        float u = float(static_cast<bfloat>(simd_sum(au[r].x + au[r].y + au[r].z + au[r].w) * SW[rn + 3072]));
        if (lane == 0 && rn < 3072) {
            Y[rn] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
        }
    }
}

// Zero-TG-memory, 16-byte (int4) coalesced INT8 GEMV + Residual Add: [1, K] -> [1, 1024]
// Grid: (1024 / 32, 1, 1), TG: (256, 1, 1) — 8 simdgroups, 4 rows/simdgroup
kernel void dec_gemv_res_v16(
    const device bfloat* X [[buffer(0)]],
    const device int8_t* WQ [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* RES [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant int32_t& K [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 8;
    constexpr int RPS = 4;
    const int base_n = (int(tgp) * NSG + int(sg)) * RPS;
    if (base_n >= 1024) return;

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X);
    float4 acc[RPS];
    const device int4* wp[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        acc[r] = 0.0f;
        int rn = min(base_n + r, 1023);
        wp[r] = reinterpret_cast<const device int4*>(WQ + int64_t(rn) * K);
    }

    const int K16 = K >> 4;
    for (int k = int(lane); k < K16; k += 32) {
        int k4 = k << 2;
        float4 x0 = float4(x4[k4]);
        float4 x1 = float4(x4[k4 + 1]);
        float4 x2 = float4(x4[k4 + 2]);
        float4 x3 = float4(x4[k4 + 3]);
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            int4 w16 = wp[r][k];
            acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
            acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
            acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
            acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w) * SW[base_n + r];
        int rn = base_n + r;
        if (lane == 0 && rn < 1024) {
            Y[rn] = static_cast<bfloat>(float(RES[rn]) + float(static_cast<bfloat>(tot)));
        }
    }
}

// Pure bandwidth-oriented INT8 GEMV (no RMSNorm inside): [1, K] -> [1, N].
// One warp (simdgroup) computes RPS rows; 8 warps per threadgroup stage X once in SRAM.
template<int K, int RPS, bool HAS_RES>
kernel void dec_gemv_v16_impl(
    const device bfloat* X [[buffer(0)]],
    const device int8_t* WQ [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* RES [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant int32_t& N [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 8;
    constexpr int K4 = K / 4;
    constexpr int K16 = K / 16;
    threadgroup float4 x_tg[K4];

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X);
    for (int i = int(tid); i < K4; i += NSG * 32) {
        x_tg[i] = float4(x4[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int base_n = (int(tgp) * NSG + int(sg)) * RPS;
    if (base_n >= N) return;

    float4 acc[RPS];
    const device int4* wp[RPS];
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        acc[r] = 0.0f;
        int rn = min(base_n + r, N - 1);
        wp[r] = reinterpret_cast<const device int4*>(WQ + int64_t(rn) * K);
    }

    #pragma unroll
    for (int k = int(lane); k < K16; k += 32) {
        int k4 = k << 2;
        float4 x0 = x_tg[k4];
        float4 x1 = x_tg[k4 + 1];
        float4 x2 = x_tg[k4 + 2];
        float4 x3 = x_tg[k4 + 3];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            int4 w16 = wp[r][k];
            acc[r] = fma(x0, float4(as_type<char4>(w16.x)), acc[r]);
            acc[r] = fma(x1, float4(as_type<char4>(w16.y)), acc[r]);
            acc[r] = fma(x2, float4(as_type<char4>(w16.z)), acc[r]);
            acc[r] = fma(x3, float4(as_type<char4>(w16.w)), acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        int rn = base_n + r;
        if (rn < N) {
            float tot = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w) * SW[rn];
            if (lane == 0) {
                float out = float(static_cast<bfloat>(tot));
                if constexpr (HAS_RES) out = float(RES[rn]) + out;
                Y[rn] = static_cast<bfloat>(out);
            }
        }
    }
}

template [[host_name("dec_gemv_1024_r1_v16")]]
kernel void dec_gemv_v16_impl<1024, 1, false>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint, uint);

template [[host_name("dec_gemv_1024_r4_v16")]]
kernel void dec_gemv_v16_impl<1024, 4, false>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint, uint);

template [[host_name("dec_gemv_1024_res_r1_v16")]]
kernel void dec_gemv_v16_impl<1024, 1, true>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint, uint);

template [[host_name("dec_gemv_3072_res_r1_v16")]]
kernel void dec_gemv_v16_impl<3072, 1, true>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint, uint);

// Pure SwiGLU GEMV: [1, 1024] -> gate+up [6144] -> SwiGLU [3072].
// One warp per output row, 8 warps per threadgroup, X staged once in SRAM.
template<int K>
kernel void dec_gemv_swiglu_v16_impl(
    const device bfloat* X [[buffer(0)]],
    const device int8_t* WQ [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int NSG = 8;
    constexpr int K4 = K / 4;
    constexpr int K16 = K / 16;
    threadgroup float4 x_tg[K4];

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(X);
    for (int i = int(tid); i < K4; i += NSG * 32) {
        x_tg[i] = float4(x4[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int rn = int(tgp) * NSG + int(sg);
    if (rn >= 3072) return;
    const device int4* wg = reinterpret_cast<const device int4*>(WQ + int64_t(rn) * K);
    const device int4* wu = reinterpret_cast<const device int4*>(WQ + int64_t(rn + 3072) * K);

    float4 ag = 0.0f;
    float4 au = 0.0f;
    #pragma unroll
    for (int k = int(lane); k < K16; k += 32) {
        int k4 = k << 2;
        float4 x0 = x_tg[k4];
        float4 x1 = x_tg[k4 + 1];
        float4 x2 = x_tg[k4 + 2];
        float4 x3 = x_tg[k4 + 3];
        int4 g16 = wg[k];
        int4 u16 = wu[k];
        ag = fma(x0, float4(as_type<char4>(g16.x)), ag);
        ag = fma(x1, float4(as_type<char4>(g16.y)), ag);
        ag = fma(x2, float4(as_type<char4>(g16.z)), ag);
        ag = fma(x3, float4(as_type<char4>(g16.w)), ag);
        au = fma(x0, float4(as_type<char4>(u16.x)), au);
        au = fma(x1, float4(as_type<char4>(u16.y)), au);
        au = fma(x2, float4(as_type<char4>(u16.z)), au);
        au = fma(x3, float4(as_type<char4>(u16.w)), au);
    }

    float g = float(static_cast<bfloat>(simd_sum(ag.x + ag.y + ag.z + ag.w) * SW[rn]));
    float u = float(static_cast<bfloat>(simd_sum(au.x + au.y + au.z + au.w) * SW[rn + 3072]));
    if (lane == 0) {
        Y[rn] = static_cast<bfloat>((g / (1.0f + metal::exp(-g))) * u);
    }
}

template [[host_name("dec_gemv_1024_swiglu_r1_v16")]]
kernel void dec_gemv_swiglu_v16_impl<1024>(
    const device bfloat*, const device int8_t*, const device float*,
    device bfloat*, uint, uint, uint, uint);

// GPU argmax over vocab_size = 16384 for each row m in [0..M)
// Grid: (M, 1, 1), TG: (256, 1, 1) — 8 simdgroups
kernel void dec_argmax_16384(
    const device bfloat* LOGITS [[buffer(0)]],
    device uint32_t* OUT_IDS [[buffer(1)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const device bfloat* row = LOGITS + int64_t(m) * 16384;
    float best_v = -INFINITY;
    uint32_t best_i = 0;
    for (uint32_t i = tid; i < 16384; i += 256) {
        float v = float(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    // Simdgroup reduction
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint32_t oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if (lane == 0) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sg_v[0];
        uint32_t bi = sg_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) {
                bv = sg_v[s];
                bi = sg_i[s];
            }
        }
        OUT_IDS[m] = bi;
    }
}
