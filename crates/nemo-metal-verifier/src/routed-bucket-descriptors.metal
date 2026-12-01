#include <metal_stdlib>
using namespace metal;

kernel void bucket_descriptors(device const uint *ids, device uint *descriptors, device uint *inverse,
                   constant uint &rows, uint expert [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint lower_count = 0;
    for (uint i = lane; i < rows; i += 32)
        lower_count += ids[i] < expert;
    const uint first = simd_sum(lower_count);
    uint start = first;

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

    // The half-open slot intervals for adjacent experts share a boundary.
    const uint first_slot = expert + first / 32u;
    const uint after_slot = expert + 1u + start / 32u;
    for (uint slot = first_slot + lane; slot < after_slot; slot += 32u) {
        const uint row = first + (slot - first_slot) * 32u;
        const uint count = row < start ? min(32u, start - row) : 0u;
        descriptors[slot] = count ? row | (expert << 12u) | (count << 19u) : 0u;
    }
}
