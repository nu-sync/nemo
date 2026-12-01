
// Preserve the original E4M3 -> BF16 -> FP32 and FP32 group-scale product.
kernel void build_routed_scale_lut(
    const device float* global_scale [[buffer(0)]],
    device float* table [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
  const uint expert = index >> 8;
  const uint8_t scale_code = uint8_t(index & 255u);
  const float inv_scale_enc = global_scale[expert] / (F8E4M3_MAX * F4E2M1_MAX);
  const float scale = float(dequantize_scale<bfloat, 16>(scale_code)) * inv_scale_enc;
  table[index] = scale;
}
