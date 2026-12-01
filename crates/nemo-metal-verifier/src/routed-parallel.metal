kernel void route(device const bfloat *x, device const float *w, device const float *bias,
                  device uint *ids, device float *scores, uint t [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_threadgroup]],
                  uint simd_lane [[thread_index_in_simdgroup]],
                  uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float prob[128], rank[128];
    threadgroup uint sorted[4][6], exceptional_groups[4];
    float z = 0;
    for (uint k = 0; k < 2688; k++)
        z += float(x[t * 2688 + k]) * w[lane * 2688 + k];
    prob[lane] = 1 / (1 + exp(-z));
    rank[lane] = prob[lane] + bias[lane];
    float remaining = rank[lane];
    uint magnitude = as_type<uint>(remaining) & 0x7fffffffu;
    // Keep exceptional values and subnormals on the original comparison path.
    bool exceptional = simd_any(magnitude >= 0x7f800000u ||
                                (magnitude != 0 && magnitude < 0x00800000u));
    if (simd_lane == 0)
        exceptional_groups[group] = exceptional;
    if (!exceptional) {
        for (uint s = 0; s < 6; s++) {
            float best = simd_max(remaining);
            uint chosen = simd_min(remaining == best ? lane : 128u);
            if (simd_lane == 0)
                sorted[group][s] = chosen;
            if (lane == chosen)
                remaining = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        if (exceptional_groups[0] || exceptional_groups[1] ||
            exceptional_groups[2] || exceptional_groups[3]) {
            // Keep the original scan's NaN ordering and exhausted-rank behavior.
            for (uint s = 0; s < 6; s++) {
                uint e = 0;
                for (uint i = 1; i < 128; i++)
                    if (rank[i] > rank[e])
                        e = i;
                ids[t * 6 + s] = e;
                sum += prob[e];
                rank[e] = -INFINITY;
            }
        } else {
            uint cursor[4] = {0, 0, 0, 0};
            for (uint s = 0; s < 6; s++) {
                uint leader = 0;
                uint e = sorted[0][cursor[0]];
                float best = rank[e];
                for (uint g = 1; g < 4; g++) {
                    uint next = sorted[g][cursor[g]];
                    float value = rank[next];
                    // Groups contain consecutive expert IDs in ascending order.
                    if (value > best) {
                        best = value;
                        e = next;
                        leader = g;
                    }
                }
                cursor[leader]++;
                ids[t * 6 + s] = e;
                sum += prob[e];
            }
        }
        for (uint s = 0; s < 6; s++)
            scores[t * 6 + s] = (prob[ids[t * 6 + s]] / sum) * 2.5f;
    }
}
kernel void bucket(device const uint *ids, device int *offsets, device uint *inverse,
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
