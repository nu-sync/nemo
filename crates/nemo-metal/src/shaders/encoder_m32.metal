#include <metal_stdlib>
#include <metal_numeric>
#include <metal_simdgroup_matrix>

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
// 4. Metal 3.2 simdgroup_float8x8 Tiled Linear (M1-M4 fallback for NAX Linear)
// ---------------------------------------------------------------------------

struct LinParams {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t _pad;
};

template<typename A_T, int TSM, int TSN, int SG_M, int SG_N, bool ACT_I8, bool HAS_BIAS, bool HAS_RES, bool RES_HALF>
kernel void m32_lin_impl(
    const device A_T* A [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device float* SA [[buffer(3)]],
    const device bfloat* BIAS [[buffer(4)]],
    const device bfloat* RES [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant LinParams& p [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BK = 32;
    constexpr int N_SGS = SG_M * SG_N;
    constexpr int N_THREADS = N_SGS * 32;
    constexpr int SG_ROWS = TSM / SG_M;
    constexpr int SG_COLS = TSN / SG_N;
    constexpr int RM = SG_ROWS / 8;
    constexpr int RN = SG_COLS / 8;
    constexpr int SMEM_ELEMS = (TSM * BK + TSN * BK > TSM * TSN) ? (TSM * BK + TSN * BK) : (TSM * TSN);

    const int M = p.M;
    const int K = p.K;
    const int N = p.N;

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    const int m_off = tile_m * TSM;
    const int n_off = tile_n * TSN;
    if (m_off >= M || n_off >= N) return;

    const int sg_m = int(sg) / SG_N;
    const int sg_n = int(sg) % SG_N;
    const int sg_r = sg_m * SG_ROWS;
    const int sg_c = sg_n * SG_COLS;

    threadgroup float smem[SMEM_ELEMS];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + TSM * BK;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k_base = 0; k_base < K; k_base += BK) {
        for (int i = int(tid); i < TSM * BK; i += N_THREADS) {
            int r = i / BK;
            int k = i % BK;
            int gm = m_off + r;
            int gk = k_base + k;
            As[i] = (gm < M && gk < K) ? float(A[int64_t(gm) * K + gk]) : 0.0f;
        }
        for (int i = int(tid); i < TSN * BK; i += N_THREADS) {
            int c = i / BK;
            int k = i % BK;
            int gn = n_off + c;
            int gk = k_base + k;
            Bs[i] = (gn < N && gk < K) ? float(B[int64_t(gn) * K + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a_frag[RM];
            simdgroup_float8x8 b_frag[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(a_frag[im], As + (sg_r + im * 8) * BK + kk, BK);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(b_frag[in], Bs + (sg_c + in * 8) * BK + kk, BK, ulong2(0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a_frag[im], b_frag[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], smem + (sg_r + im * 8) * TSN + (sg_c + in * 8), TSN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < TSM * TSN; i += N_THREADS) {
        int r = i / TSN;
        int c = i % TSN;
        int gm = m_off + r;
        int gn = n_off + c;
        if (gm < M && gn < N) {
            float d = smem[i] * SW[gn];
            if (ACT_I8) {
                d *= SA[gm];
            }
            if (HAS_BIAS) {
                d += float(BIAS[gn]);
            }
            if (HAS_RES) {
                if (RES_HALF) {
                    d = float(RES[int64_t(gm) * N + gn]) + 0.5f * float(static_cast<bfloat>(d));
                } else {
                    d = float(RES[int64_t(gm) * N + gn]) + float(static_cast<bfloat>(d));
                }
            }
            Y[int64_t(gm) * N + gn] = static_cast<bfloat>(d);
        }
    }
}

// Explicit Linear instantiations matching encoder.metal host names and threadgroup sizes:
// 1) W8A8 gate_up (bias, no res): 64x64 (128T), 32x32 k2 (64T)
template [[host_name("nax_w8a8_64x64_bi")]]
kernel void m32_lin_impl<int8_t, 64, 64, 2, 2, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k2_bi")]]
kernel void m32_lin_impl<int8_t, 32, 32, 2, 1, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

// 2) W8A8 down_proj (bias + 0.5 residual): 64x32 (128T), 32x32 k4 (128T)
template [[host_name("nax_w8a8_64x32_bi_rh")]]
kernel void m32_lin_impl<int8_t, 64, 32, 2, 2, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k4_bi_rh")]]
kernel void m32_lin_impl<int8_t, 32, 32, 2, 2, true, true, true, true>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

// 3) W8A8 qkv (no bias, no res): 64x32 (128T), 64x64 (128T), 32x32 k2 (64T)
template [[host_name("nax_w8a8_64x32")]]
kernel void m32_lin_impl<int8_t, 64, 32, 2, 2, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a8_64x64")]]
kernel void m32_lin_impl<int8_t, 64, 64, 2, 2, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k2")]]
kernel void m32_lin_impl<int8_t, 32, 32, 2, 1, true, false, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

// 4) W8A8 conv_pw1 (bias, no res): 64x32 (128T), 32x32 k4 (128T)
template [[host_name("nax_w8a8_64x32_bi")]]
kernel void m32_lin_impl<int8_t, 64, 32, 2, 2, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a8_dksk_32x32_k4_bi")]]
kernel void m32_lin_impl<int8_t, 32, 32, 2, 2, true, true, false, false>(
    const device int8_t*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

// 5) W8A16 conv_pw2 (bias + 1.0 residual): 64x32 (128T), 32x32 k4 (128T)
template [[host_name("nax_w8a16_64x32_bi_r1")]]
kernel void m32_lin_impl<bfloat, 64, 32, 2, 2, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

template [[host_name("nax_w8a16_dksk_32x32_k4_bi_r1")]]
kernel void m32_lin_impl<bfloat, 32, 32, 2, 2, false, true, true, false>(
    const device bfloat*, const device int8_t*, const device float*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant LinParams&, uint, uint, uint);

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
// 6. Metal 3.2 Bidirectional FlashAttention (head_dim = 160)
// ---------------------------------------------------------------------------

template<int BQ, int N_SGS, int TAG = 0>
kernel void m32_flash_attn_d160_impl(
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
    constexpr int D = 160;
    constexpr int BK_TILE = 16;
    constexpr int ROWS_PER_SG = BQ / N_SGS;
    constexpr int N_THREADS = N_SGS * 32;

    const int q_tile = int(tgp.x);
    const int h = int(tgp.y);
    const int q_off = q_tile * BQ;
    const int rows = min(BQ, T - q_off);
    if (rows <= 0) return;

    const int64_t head_base = int64_t(h) * T * D;

    // Max TG memory: BQ=32 -> (32 + 16 + 16) * 160 * 2 = 20480 B <= 32768 B
    threadgroup bfloat Q_tg[BQ * D];
    threadgroup bfloat K_tg[BK_TILE * D];
    threadgroup bfloat V_tg[BK_TILE * D];

    for (int i = int(tid); i < BQ * D; i += N_THREADS) {
        int r = i / D;
        int d = i % D;
        Q_tg[i] = (r < rows) ? Q[head_base + int64_t(q_off + r) * D + d] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_val[ROWS_PER_SG];
    float l_val[ROWS_PER_SG];
    float acc[ROWS_PER_SG][5];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
        m_val[rr] = -INFINITY;
        l_val[rr] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            acc[rr][c] = 0.0f;
        }
    }

    const int r_start = int(sg) * ROWS_PER_SG;
    const int ln = int(lane);

    for (int k_off = 0; k_off < T; k_off += BK_TILE) {
        const int k_rows = min(BK_TILE, T - k_off);
        for (int i = int(tid); i < k_rows * D; i += N_THREADS) {
            int kr = i / D;
            int d = i % D;
            int64_t idx = head_base + int64_t(k_off + kr) * D + d;
            K_tg[i] = K[idx];
            V_tg[i] = V[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
            int r = r_start + rr;
            if (r < rows) {
                int qbase = r * D + ln;
                float q0 = float(Q_tg[qbase]);
                float q1 = float(Q_tg[qbase + 32]);
                float q2 = float(Q_tg[qbase + 64]);
                float q3 = float(Q_tg[qbase + 96]);
                float q4 = float(Q_tg[qbase + 128]);

                for (int kr = 0; kr < k_rows; ++kr) {
                    int kbase = kr * D + ln;
                    float dot_part = q0 * float(K_tg[kbase])
                                   + q1 * float(K_tg[kbase + 32])
                                   + q2 * float(K_tg[kbase + 64])
                                   + q3 * float(K_tg[kbase + 96])
                                   + q4 * float(K_tg[kbase + 128]);
                    float score = simd_sum(dot_part) * ATTN_SCALE_LOG2;
                    float m_new = max(m_val[rr], score);
                    float alpha = (k_off == 0 && kr == 0) ? 0.0f : metal::exp2(m_val[rr] - m_new);
                    float prob = metal::exp2(score - m_new);
                    l_val[rr] = l_val[rr] * alpha + prob;
                    acc[rr][0] = fma(acc[rr][0], alpha, prob * float(V_tg[kbase]));
                    acc[rr][1] = fma(acc[rr][1], alpha, prob * float(V_tg[kbase + 32]));
                    acc[rr][2] = fma(acc[rr][2], alpha, prob * float(V_tg[kbase + 64]));
                    acc[rr][3] = fma(acc[rr][3], alpha, prob * float(V_tg[kbase + 96]));
                    acc[rr][4] = fma(acc[rr][4], alpha, prob * float(V_tg[kbase + 128]));
                    m_val[rr] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int rr = 0; rr < ROWS_PER_SG; ++rr) {
        int r = r_start + rr;
        if (r < rows) {
            float inv_l = 1.0f / l_val[rr];
            device bfloat* o_row = O + head_base + int64_t(q_off + r) * D;
            o_row[ln]       = static_cast<bfloat>(acc[rr][0] * inv_l);
            o_row[ln + 32]  = static_cast<bfloat>(acc[rr][1] * inv_l);
            o_row[ln + 64]  = static_cast<bfloat>(acc[rr][2] * inv_l);
            o_row[ln + 96]  = static_cast<bfloat>(acc[rr][3] * inv_l);
            o_row[ln + 128] = static_cast<bfloat>(acc[rr][4] * inv_l);
        }
    }
}

template [[host_name("nax_flash_d160_q16_k64")]]
kernel void m32_flash_attn_d160_impl<16, 2, 0>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint3, uint, uint);

template [[host_name("nax_flash_d160_q32_k128")]]
kernel void m32_flash_attn_d160_impl<32, 4, 0>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint3, uint, uint);

template [[host_name("nax_flash_d160_q16_k256")]]
kernel void m32_flash_attn_d160_impl<16, 4, 0>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint3, uint, uint);

template [[host_name("nax_flash_d160_tiled")]]
kernel void m32_flash_attn_d160_impl<32, 4, 1>(
    const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*,
    constant int32_t&, uint3, uint3, uint, uint);

// ---------------------------------------------------------------------------
// 7. Metal 3.2 Direct-from-heads O-projection ([1, 8, T, 160] -> [T, 1280] + res)
// ---------------------------------------------------------------------------

template<int TSM, int TSN, int SG_M, int SG_N>
kernel void m32_oproj_impl(
    const device bfloat* Y_IN [[buffer(0)]],
    const device int8_t* B [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    const device bfloat* BIAS [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant int32_t& M [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int H = 8;
    constexpr int DH = 160;
    constexpr int N = 1280;
    constexpr int K = 1280;
    constexpr int BK = 32;
    constexpr int N_SGS = SG_M * SG_N;
    constexpr int N_THREADS = N_SGS * 32;
    constexpr int SG_ROWS = TSM / SG_M;
    constexpr int SG_COLS = TSN / SG_N;
    constexpr int RM = SG_ROWS / 8;
    constexpr int RN = SG_COLS / 8;
    constexpr int SMEM_ELEMS = (TSM * BK + TSN * BK > TSM * TSN) ? (TSM * BK + TSN * BK) : (TSM * TSN);

    const int tiles_m = (M + TSM - 1) / TSM;
    const int tile_m = int(tgp) % tiles_m;
    const int tile_n = int(tgp) / tiles_m;

    const int m_off = tile_m * TSM;
    const int n_off = tile_n * TSN;
    if (m_off >= M || n_off >= N) return;

    const int sg_m = int(sg) / SG_N;
    const int sg_n = int(sg) % SG_N;
    const int sg_r = sg_m * SG_ROWS;
    const int sg_c = sg_n * SG_COLS;

    threadgroup float smem[SMEM_ELEMS];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + TSM * BK;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int h = 0; h < H; ++h) {
        for (int d_base = 0; d_base < DH; d_base += BK) {
            for (int i = int(tid); i < TSM * BK; i += N_THREADS) {
                int r = i / BK;
                int d = i % BK;
                int gm = m_off + r;
                As[i] = (gm < M) ? float(Y_IN[(int64_t(h) * M + gm) * DH + d_base + d]) : 0.0f;
            }
            for (int i = int(tid); i < TSN * BK; i += N_THREADS) {
                int c = i / BK;
                int d = i % BK;
                int gn = n_off + c;
                Bs[i] = (gn < N) ? float(B[int64_t(gn) * K + h * DH + d_base + d]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a_frag[RM];
                simdgroup_float8x8 b_frag[RN];
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    simdgroup_load(a_frag[im], As + (sg_r + im * 8) * BK + kk, BK);
                }
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_load(b_frag[in], Bs + (sg_c + in * 8) * BK + kk, BK, ulong2(0), true);
                }
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    #pragma unroll
                    for (int in = 0; in < RN; ++in) {
                        simdgroup_multiply_accumulate(acc[im][in], a_frag[im], b_frag[in], acc[im][in]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], smem + (sg_r + im * 8) * TSN + (sg_c + in * 8), TSN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < TSM * TSN; i += N_THREADS) {
        int r = i / TSN;
        int c = i % TSN;
        int gm = m_off + r;
        int gn = n_off + c;
        if (gm < M && gn < N) {
            float d = smem[i] * SW[gn] + float(BIAS[gn]);
            d = float(RES[int64_t(gm) * N + gn]) + float(static_cast<bfloat>(d));
            Y[int64_t(gm) * N + gn] = static_cast<bfloat>(d);
        }
    }
}

template [[host_name("nax_oproj_sk_16x32_k8")]]
kernel void m32_oproj_impl<16, 32, 2, 4>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint);

template [[host_name("nax_oproj_sk_32x32_k4")]]
kernel void m32_oproj_impl<32, 32, 2, 2>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint);

template [[host_name("nax_oproj_coop_64x32")]]
kernel void m32_oproj_impl<64, 32, 2, 2>(
    const device bfloat*, const device int8_t*, const device float*,
    const device bfloat*, const device bfloat*, device bfloat*, constant int32_t&, uint, uint, uint);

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
