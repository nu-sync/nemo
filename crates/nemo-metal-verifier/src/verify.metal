#include <metal_stdlib>
using namespace metal;

// Eight output rows and columns per SIMD group. Keep FP32 accumulation and
// round at activation boundaries. p = {rows, inputs, outputs, weight type}.
kernel void linear(device const bfloat *x, device const uchar *raw, device bfloat *out,
                   constant uint4 &p, device const float *scale,
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[64], b[64], c[64];
    simdgroup_float8x8 sum(0.0f);
    for (uint start = 0; start < p.y; start += 8) {
        for (uint i = lane; i < 64; i += 32) {
            uint r = tile.y * 8 + i / 8, n = tile.x * 8 + i / 8, k = start + i % 8;
            a[i] = r < p.x ? float(x[r * p.y + k]) : 0;
            b[i] = p.w ? ((device const float *)raw)[n * p.y + k]
                       : float(((device const bfloat *)raw)[n * p.y + k]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 A, B;
        simdgroup_load(A, a, 8);
        simdgroup_load(B, b, 8, ulong2(0), true);
        simdgroup_multiply_accumulate(sum, A, B, sum);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum, c, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
        uint r = tile.y * 8 + i / 8, n = tile.x * 8 + i % 8;
        if (r < p.x)
            out[r * p.z + n] = bfloat(c[i] * scale[0]);
    }
}

kernel void norm(device const bfloat *x, device const bfloat *w, device bfloat *y, constant uint &width,
                 uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                 uint group [[simdgroup_index_in_threadgroup]],
                 uint tid [[thread_index_in_threadgroup]]) {
    // Match the checkpoint runtime's four reads per lane and two-stage reduction.
    threadgroup float partial[32];
    uint base = 4 * tid;
    float4 v = float4(*(device const bfloat4 *)(x + row * width + base));
    float sum = 0;
    for (uint i = 0; i < 4; i++)
        sum += v[i] * v[i];
    if (group == 0)
        partial[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(sum);
    if (lane == 0)
        partial[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        sum = simd_sum(partial[lane]);
        if (lane == 0)
            partial[0] = precise::rsqrt(sum / float(width) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++)
        y[row * width + base + i] = w[base + i] * bfloat(v[i] * partial[0]);
}

kernel void convolution(device const bfloat *projected, device const bfloat *w,
                        device const bfloat *bias, device bfloat *y,
                        device const bfloat *history, constant uint2 &p,
                        uint2 pos [[thread_position_in_grid]]) {
    uint c = pos.x, t = pos.y;
    float v = 0;
    for (uint j = 0; j < 4; j++) {
        if (t + j >= 3)
            v += float(projected[(t + j - 3) * 10304 + 4096 + c]) * float(w[c * 4 + j]);
        else if (p.x)
            v += float(history[(t + j) * 6144 + c]) * float(w[c * 4 + j]);
    }
    float z = float(bfloat(float(bfloat(v)) + float(bias[c])));
    bfloat activated = bfloat(z / (1 + exp(-z)));
    // Keep X, B and C in separate row-contiguous regions as in MLX.
    if (c < 4096)
        y[t * 4096 + c] = activated;
    else if (c < 5120)
        y[p.y * 4096 + t * 1024 + c - 4096] = activated;
    else
        y[p.y * 5120 + t * 1024 + c - 5120] = activated;
}

// Fill every raw BF16 pattern using the verifier's existing safe-math expression.
kernel void build_silu_tables(device bfloat *conv, device float *gate,
                              uint i [[thread_position_in_grid]]) {
    float z = float(as_type<bfloat>(ushort(i)));
    float result = z / (1 + exp(-z));
    gate[i] = result;
    conv[i] = bfloat(result);
}

kernel void convolution_silu_table(device const bfloat *projected, device const bfloat *w,
                        device const bfloat *bias, device bfloat *y,
                        device const bfloat *history, device const bfloat *table,
                        constant uint2 &p,
                        uint2 pos [[thread_position_in_grid]]) {
    uint c = pos.x, t = pos.y;
    float v = 0;
    for (uint j = 0; j < 4; j++) {
        if (t + j >= 3)
            v += float(projected[(t + j - 3) * 10304 + 4096 + c]) * float(w[c * 4 + j]);
        else if (p.x)
            v += float(history[(t + j) * 6144 + c]) * float(w[c * 4 + j]);
    }
    bfloat z = bfloat(float(bfloat(v)) + float(bias[c]));
    bfloat activated = table[as_type<ushort>(z)];
    // Keep X, B and C in separate row-contiguous regions as in MLX.
    if (c < 4096)
        y[t * 4096 + c] = activated;
    else if (c < 5120)
        y[p.y * 4096 + t * 1024 + c - 4096] = activated;
    else
        y[p.y * 5120 + t * 1024 + c - 5120] = activated;
}

// MLX-Audio's compute_dt_decay prepares a single pair per row and head.
kernel void scan_parameters(device const bfloat *projected, device const bfloat *a,
                            device const bfloat *bias, device float2 *out,
                            uint2 p [[thread_position_in_grid]]) {
    float z = float(projected[p.y * 10304 + 10240 + p.x]) + float(bias[p.x]);
    float dt = max(z, 0.f) + log(1.f + exp(-abs(z)));
    float decay = exp(-float(bfloat(exp(float(a[p.x])))) * dt);
    out[p.y * 64 + p.x] = float2(dt, decay);
}

struct ScanOptions {
    uint rows;
    uint has_initial;
    uint write_output;
    uint write_state;
    uint convolution_rows;
};

kernel void scan(device const bfloat *conv, device const float2 *parameters,
                 device const bfloat *skip, device bfloat *y,
                 device const float *initial, device float *final_state,
                 constant ScanOptions &p, uint3 pos [[thread_position_in_grid]]) {
    uint lane = pos.x, d = pos.y, h = pos.z;
    uint offset = (h * 64 + d) * 128 + lane * 4;
    device const bfloat *b = conv + p.convolution_rows * 4096;
    device const bfloat *c = conv + p.convolution_rows * 5120;
    float state[4] = {0, 0, 0, 0};
    if (p.has_initial)
        for (uint j = 0; j < 4; j++)
            state[j] = initial[offset + j];
    for (uint t = 0; t < p.rows; t++) {
        float2 step = parameters[t * 64 + h];
        float dt = step.x, decay = step.y;
        float x = float(conv[t * 4096 + h * 64 + d]);
        float sum = 0;
        for (uint j = 0; j < 4; j++) {
            uint s = (h / 8) * 128 + lane * 4 + j;
            state[j] = decay * state[j] + (x * dt) * float(b[t * 1024 + s]);
            if (p.write_output)
                sum += state[j] * float(c[t * 1024 + s]);
        }
        if (p.write_output) {
            sum = simd_sum(sum);
            if (lane == 0)
                y[t * 4096 + h * 64 + d] = bfloat(sum + x * float(skip[h]));
        }
    }
    if (p.write_state)
        for (uint j = 0; j < 4; j++)
            final_state[offset + j] = state[j];
}

// NVR1 emits every requested row and retains no recurrent state. Preserve
// each channel's recurrence and accumulation order while loading four BF16s.
kernel void scan_terminal_vector(device const bfloat *conv, device const float2 *parameters,
                                  device const bfloat *skip, device bfloat *y,
                                  device const float *initial, device float *unused,
                                  constant ScanOptions &p, uint3 pos [[thread_position_in_grid]]) {
    uint lane = pos.x, d = pos.y, h = pos.z;
    uint offset = (h * 64 + d) * 128 + lane * 4;
    uint s = (h / 8) * 128 + lane * 4;
    device const bfloat *b = conv + p.convolution_rows * 4096;
    device const bfloat *c = conv + p.convolution_rows * 5120;
    float state[4] = {0, 0, 0, 0};
    if (p.has_initial)
        for (uint j = 0; j < 4; j++)
            state[j] = initial[offset + j];
    for (uint t = 0; t < p.rows; t++) {
        float2 step = parameters[t * 64 + h];
        float x = float(conv[t * 4096 + h * 64 + d]);
        float scale = x * step.x;
        float4 b4 = float4(*(device const bfloat4 *)(b + t * 1024 + s));
        float4 c4 = float4(*(device const bfloat4 *)(c + t * 1024 + s));
        float sum = 0;
        for (uint j = 0; j < 4; j++) {
            state[j] = step.y * state[j] + scale * b4[j];
            sum += state[j] * c4[j];
        }
        sum = simd_sum(sum);
        if (lane == 0)
            y[t * 4096 + h * 64 + d] = bfloat(sum + x * float(skip[h]));
    }
}

kernel void keep_history(device const bfloat *history, device const bfloat *projected,
                         device bfloat *output, constant uint &keep,
                         uint2 p [[thread_position_in_grid]]) {
    uint row = keep + p.y;
    output[p.y * 6144 + p.x] = row < 3 ? history[row * 6144 + p.x]
        : projected[(row - 3) * 10304 + 4096 + p.x];
}

kernel void append_kv(device const bfloat *key, device const bfloat *value,
                      device bfloat *keys, device bfloat *values,
                      constant uint &prefix, uint i [[thread_position_in_grid]]) {
    keys[prefix * 256 + i] = key[i];
    values[prefix * 256 + i] = value[i];
}

kernel void gate_norm(device const bfloat *scanout, device const bfloat *projected,
                      device const bfloat *weight, device bfloat *out,
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint base = group.x * 512, t = group.y;
    float val[16], sum = 0;
    for (uint j = 0; j < 16; j++) {
        uint c = base + 32 * j + lane;
        float g = projected[t * 10304 + c];
        val[j] = float(scanout[t * 4096 + c]) * (g / (1 + exp(-g)));
        sum += val[j] * val[j];
    }
    float inv = rsqrt(simd_sum(sum) / 512.f + 1e-5f);
    for (uint j = 0; j < 16; j++) {
        uint c = base + 32 * j + lane;
        out[t * 4096 + c] = bfloat(val[j] * inv * float(weight[c]));
    }
}

kernel void gate_norm_silu_table(device const bfloat *scanout, device const bfloat *projected,
                      device const bfloat *weight, device bfloat *out,
                      device const float *table,
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint base = group.x * 512, t = group.y;
    float val[16], sum = 0;
    for (uint j = 0; j < 16; j++) {
        uint c = base + 32 * j + lane;
        ushort g = as_type<ushort>(projected[t * 10304 + c]);
        val[j] = float(scanout[t * 4096 + c]) * table[g];
        sum += val[j] * val[j];
    }
    float inv = rsqrt(simd_sum(sum) / 512.f + 1e-5f);
    for (uint j = 0; j < 16; j++) {
        uint c = base + 32 * j + lane;
        out[t * 4096 + c] = bfloat(val[j] * inv * float(weight[c]));
    }
}

kernel void attention(device const bfloat *q, device const bfloat *k, device const bfloat *v,
                      device bfloat *y, constant uint &prefix, uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x, t = group.y;
    float best = -INFINITY, denom = 0;
    float4 acc = 0;
    for (uint s = 0; s <= prefix + t; s++) {
        uint ki = s * 256 + (h / 16) * 128 + lane * 4, qi = t * 4096 + h * 128 + lane * 4;
        float4 Q = float4(*(device const bfloat4 *)(q + qi)),
               K = float4(*(device const bfloat4 *)(k + ki));
        float score = simd_sum(dot(Q, K)) * rsqrt(128.f), next = max(best, score);
        float old = exp(best - next), cur = exp(score - next);
        acc = acc * old + cur * float4(*(device const bfloat4 *)(v + ki));
        denom = denom * old + cur;
        best = next;
    }
    *(device bfloat4 *)(y + t * 4096 + h * 128 + lane * 4) = bfloat4(acc / denom);
}

kernel void route(device const bfloat *x, device const float *w, device const float *bias,
                  device uint *ids, device float *scores, uint t [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float prob[128], rank[128];
    float z = 0;
    for (uint k = 0; k < 2688; k++)
        z += float(x[t * 2688 + k]) * w[lane * 2688 + k];
    prob[lane] = 1 / (1 + exp(-z));
    rank[lane] = prob[lane] + bias[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        for (uint s = 0; s < 6; s++) {
            uint e = 0;
            for (uint i = 1; i < 128; i++)
                if (rank[i] > rank[e])
                    e = i;
            ids[t * 6 + s] = e;
            sum += prob[e];
            rank[e] = -INFINITY;
        }
        for (uint s = 0; s < 6; s++)
            scores[t * 6 + s] = (prob[ids[t * 6 + s]] / sum) * 2.5f;
    }
}
kernel void bucket(device const uint *ids, device int *offsets, device uint *inverse,
                   constant uint &rows, uint e [[thread_position_in_grid]]) {
    uint n = 0;
    for (uint i = 0; i < rows; i++)
        n += ids[i] < e;
    offsets[e] = n;
    for (uint i = 0; i < rows; i++)
        if (ids[i] == e)
            inverse[i] = n++;
}
kernel void pack(device const bfloat *x, device const uint *inverse, device bfloat *out,
                 uint2 p [[thread_position_in_grid]]) {
    out[inverse[p.y] * 2688 + p.x] = x[(p.y / 6) * 2688 + p.x];
}
kernel void packed_source_offsets(device const uint *inverse, device uint *out,
                                  uint route [[thread_position_in_grid]]) {
    // Offsets are in bfloat4 units to keep the FC1 address calculation small.
    out[inverse[route]] = (route / 6) * (2688 / 4);
}
kernel void combine(device const bfloat *rows, device const uint *inverse, device const float *scores,
                    device const bfloat *shared, device const bfloat *hidden, device bfloat *out,
                    uint2 p [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint i = 0; i < 6; i++) {
        uint slot = p.y * 6 + i;
        sum += float(rows[inverse[slot] * 2688 + p.x]) * scores[slot];
    }
    uint i = p.y * 2688 + p.x;
    out[i] = bfloat(float(hidden[i]) + float(bfloat(float(bfloat(sum)) + float(shared[i]))));
}
kernel void relu2(device bfloat *x, uint i [[thread_position_in_grid]]) {
    float v = max(float(x[i]), 0.f);
    x[i] = bfloat(v * v);
}
kernel void residual(device bfloat *y, device const bfloat *x, uint i [[thread_position_in_grid]]) {
    y[i] = bfloat(float(y[i]) + float(x[i]));
}
kernel void greedy(device const bfloat *logits, device uint *ids, uint row [[thread_position_in_grid]]) {
    uint best = 0;
    for (uint i = 1; i < 131072; i++)
        if (logits[row * 131072 + i] > logits[row * 131072 + best])
            best = i;
    ids[row] = best;
}
kernel void copy_tail(device const bfloat *x, device bfloat *out, uint i [[thread_position_in_grid]]) {
    out[i] = x[i];
}

kernel void cast_f32(device const bfloat *input, device float *out,
                      uint index [[thread_position_in_grid]]) {
    out[index] = float(input[index]);
}

kernel void scale_bf16(device const float *input, device const float *scale,
                       device bfloat *out, uint index [[thread_position_in_grid]]) {
    out[index] = bfloat(input[index] * scale[0]);
}
