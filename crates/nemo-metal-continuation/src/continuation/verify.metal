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
                        device const bfloat *history, constant uint &has_history,
                        uint2 pos [[thread_position_in_grid]]) {
    uint c = pos.x, t = pos.y;
    float v = 0;
    for (uint j = 0; j < 4; j++) {
        if (t + j >= 3)
            v += float(projected[(t + j - 3) * 10304 + 4096 + c]) * float(w[c * 4 + j]);
        else if (has_history)
            v += float(history[(t + j) * 6144 + c]) * float(w[c * 4 + j]);
    }
    bfloat z = bfloat(v) + bias[c];
    // Round each BF16 step as the pinned MLX sigmoid does.
    bfloat exponent = bfloat(precise::exp(abs(float(z))));
    bfloat low = bfloat(1) / (bfloat(1) + exponent);
    bfloat sigmoid = z < bfloat(0) ? low : bfloat(1) - low;
    y[t * 6144 + c] = z * sigmoid;
}

// MLX-Audio's compute_dt_decay prepares a single pair per row and head.
kernel void scan_parameters(device const bfloat *projected, device const bfloat *a,
                            device const bfloat *bias, device float2 *out,
                            uint2 p [[thread_position_in_grid]]) {
    float z = float(projected[p.y * 10304 + 10240 + p.x]) + float(bias[p.x]);
    // Pinned MLX LogAddExp uses compensated log1p for this positive tail.
    float exponential = exp(-abs(z)), expanded = 1.f + exponential;
    float tail = expanded == 1.f
        ? exponential : exponential * (log(expanded) / (expanded - 1.f));
    float dt = max(z, 0.f) + tail;
    float decay = precise::exp(-float(bfloat(precise::exp(float(a[p.x])))) * dt);
    out[p.y * 64 + p.x] = float2(dt, decay);
}

kernel void scan(device const bfloat *conv, device const float2 *parameters,
                 device const bfloat *skip, device bfloat *y,
                 device const float *initial, device float *final_state,
                 constant uint4 &p, uint3 pos [[thread_position_in_grid]]) {
    uint lane = pos.x, d = pos.y, h = pos.z;
    uint offset = (h * 64 + d) * 128 + lane * 4;
    float state[4] = {0, 0, 0, 0};
    if (p.y)
        for (uint j = 0; j < 4; j++)
            state[j] = initial[offset + j];
    for (uint t = 0; t < p.x; t++) {
        float2 step = parameters[t * 64 + h];
        float dt = step.x, decay = step.y;
        float x = float(conv[t * 6144 + h * 64 + d]);
        float sum = 0;
        for (uint j = 0; j < 4; j++) {
            uint s = (h / 8) * 128 + lane * 4 + j;
            state[j] = decay * state[j] + (x * dt) * float(conv[t * 6144 + 4096 + s]);
            if (p.z)
                sum += state[j] * float(conv[t * 6144 + 5120 + s]);
        }
        if (p.z) {
            sum = simd_sum(sum);
            if (lane == 0)
                y[t * 4096 + h * 64 + d] = bfloat(sum + x * float(skip[h]));
        }
    }
    if (p.w)
        for (uint j = 0; j < 4; j++)
            final_state[offset + j] = state[j];
}

// Each B/C group starts at a multiple of four BF16 values. Only the
// input loads change from scan; keep the update, reduction and state stores.
kernel void scan_prefill_vector(device const bfloat *conv, device const float2 *parameters,
                 device const bfloat *skip, device bfloat *y,
                 device const float *initial, device float *final_state,
                 constant uint4 &p, uint3 pos [[thread_position_in_grid]]) {
    uint lane = pos.x, d = pos.y, h = pos.z;
    uint offset = (h * 64 + d) * 128 + lane * 4;
    float state[4] = {0, 0, 0, 0};
    if (p.y)
        for (uint j = 0; j < 4; j++)
            state[j] = initial[offset + j];
    for (uint t = 0; t < p.x; t++) {
        float2 step = parameters[t * 64 + h];
        float dt = step.x, decay = step.y;
        float x = float(conv[t * 6144 + h * 64 + d]);
        uint s = (h / 8) * 128 + lane * 4;
        bfloat4 b = *(device const bfloat4 *)(conv + t * 6144 + 4096 + s);
        bfloat4 c = *(device const bfloat4 *)(conv + t * 6144 + 5120 + s);
        float sum = 0;
        for (uint j = 0; j < 4; j++) {
            state[j] = decay * state[j] + (x * dt) * float(b[j]);
            if (p.z)
                sum += state[j] * float(c[j]);
        }
        if (p.z) {
            sum = simd_sum(sum);
            if (lane == 0)
                y[t * 4096 + h * 64 + d] = bfloat(sum + x * float(skip[h]));
        }
    }
    if (p.w)
        for (uint j = 0; j < 4; j++)
            final_state[offset + j] = state[j];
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

// Follow MLX's Sigmoid and rms_single_row<float> (Copyright © Apple Inc., MIT).
kernel void gate_norm(device const bfloat *scanout, device const bfloat *projected,
                      device const bfloat *weight, device bfloat *out,
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint simd_group [[simdgroup_index_in_threadgroup]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[32];
    threadgroup float inverse;
    uint base = group.x * 512 + tid * 4, t = group.y;
    float val[4], sum = 0;
    for (uint j = 0; j < 4; j++) {
        uint c = base + j;
        float g = projected[t * 10304 + c];
        float low = 1.f / (1.f + precise::exp(abs(g)));
        float sigmoid = g < 0.f ? low : 1.f - low;
        float silu = g * sigmoid;
        val[j] = float(scanout[t * 4096 + c]) * silu;
        sum += val[j] * val[j];
    }
    sum = simd_sum(sum);
    if (simd_group == 0)
        partial[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0)
        partial[simd_group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        sum = simd_sum(partial[lane]);
        if (lane == 0)
            inverse = precise::rsqrt(sum / 512.f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 4; j++) {
        uint c = base + j;
        float norm = val[j] * inverse;
        out[t * 4096 + c] = bfloat(norm * float(weight[c]));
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

// The pinned vector SDPA writes [head, row, dim]; the dense output reads [row, head, dim].
kernel void sdpa_vector_rows(device const bfloat *src, device bfloat *dest,
                             constant uint &rows, uint i [[thread_position_in_grid]]) {
    if (i >= rows * 4096) return;
    uint row = i / 4096, head = i / 128 % 32, lane = i % 128;
    dest[i] = src[(head * rows + row) * 128 + lane];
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
kernel void route_logits(device const float *logits, device const float *bias,
                  device uint *ids, device float *scores, uint t [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float prob[128], rank[128];
    float z = logits[t * 128 + lane];
    float low = 1.f / (1.f + precise::exp(abs(z)));
    prob[lane] = z < 0.f ? low : 1.f - low;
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
kernel void combine_precise(device const bfloat *rows, device const uint *inverse, device const float *scores,
                    device const bfloat *shared, device const bfloat *hidden, device bfloat *out,
                    uint2 p [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float sum = 0;
    for (uint i = 0; i < 6; i++) {
        uint slot = p.y * 6 + i;
        volatile float product = float(rows[inverse[slot] * 2688 + p.x]) * scores[slot];
        sum = (product + 0.0f) + sum;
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

kernel void packed_source_offsets(device const uint *inverse, device uint *out,
                                  uint route [[thread_position_in_grid]]) {
    // Offsets are in bfloat4 units to keep the FC1 address calculation small.
    out[inverse[route]] = (route / 6) * (2688 / 4);
}

kernel void bucket_prepared(device const uint *ids, device int *offsets, device uint *inverse,
                   constant uint &rows, uint expert [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint lower_count = 0;
    for (uint i = lane; i < rows; i += 32)
        lower_count += ids[i] < expert;
    uint start = simd_sum(lower_count);
    if (lane == 0)
        offsets[expert] = start;

    // Each SIMD group owns one expert and visits the route indices in order.
    // The lane prefix plus the preceding tiles' count preserves stable order.
    for (uint base = 0; base < rows; base += 32) {
        const uint i = base + lane;
        const uint matches = (i < rows && ids[i] == expert);
        const uint before = simd_prefix_exclusive_sum(matches);
        if (matches != 0)
            inverse[i] = start + before;
        start += simd_sum(matches);
    }
}
kernel void shared_up_stage_f32(device const float *input [[buffer(0)]],
                                device const float *scale [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    const bfloat scaled = bfloat(input[i] * scale[0]);
    const float clamped = max(float(scaled), 0.f);
    const bfloat activated = bfloat(clamped * clamped);
    out[i] = float(activated);
}
