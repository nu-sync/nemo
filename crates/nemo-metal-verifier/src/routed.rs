use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

const FC1_SHADER: &str = "5477e9e81c2fec3001526c82a8791ad749dd3537b01e4bdadda7193288714fe1";
const FC2_SHADER: &str = "13783e98bae96d3d646e4cb6e6420fc34fc573c8a193229067f239972efc050f";

// Only replace the FP32 group-scale reads. FP4 conversion, BF16 rounding
// and NAX reduction retain the prepared source's exact instructions.
const SCALE_LUT_EDITS: &[(&str, &str, usize)] = &[
    (
        r#"struct QuantizedBlockLoader {"#,
        r#"struct QuantizedBlockLoader {
  static_assert(bits == 4 && group_size == 16 && has_global_scale);"#,
        1,
    ),
    (
        r#"  // nvfp4 tensor scale, folded into the group scale as fp_dequantize does.
  // Kept in float: it is ~1e-5, so in fp16 small scales lose most bits.
  float inv_scale_enc = 1.0f;"#,
        r#"  const device float* scale_table;"#,
        1,
    ),
    (
        r#"const device float* global_scale = nullptr) thread"#,
        r#"const device float* scale_table_) thread"#,
        1,
    ),
    (
        r#"        scales(scales_ + bi * src_ld / group_size + group_id) {
    if constexpr (has_global_scale) {
      inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    }
  }"#,
        r#"        scales(scales_ + bi * src_ld / group_size + group_id),
        scale_table(scale_table_) {}"#,
        1,
    ),
    (
        r#"      float scale =
          float(dequantize_scale<T, group_size>(scales[i])) * inv_scale_enc;"#,
        r#"      const float scale = scale_table[scales[i]];"#,
        2,
    ),
    (
        r#"device const float *global_scale, device const int *offsets, device bfloat *y,"#,
        r#"device const float *scale_table, device const int *offsets, device bfloat *y,"#,
        1,
    ),
    (
        r#"      const float inv_scale_enc = global_scale[group] / (F8E4M3_MAX * F4E2M1_MAX);"#,
        r#"      const device float* expert_table = scale_table + uint(group) * 256u;"#,
        1,
    ),
    (
        r#"                const float scale = float(dequantize_scale<Wtype, group_size>(s)) * inv_scale_enc;"#,
        r#"                const float scale = expert_table[s];"#,
        1,
    ),
    (
        r#"      global_scale + group);"#,
        r#"      scale_table + uint(group) * 256u);"#,
        1,
    ),
];

pub(super) fn scale_lut_sources(fc1: &str, fc2: &str) -> Result<Option<[String; 2]>> {
    for (name, source, expected) in [
        ("1856.metal", fc1, FC1_SHADER),
        ("2688.metal", fc2, FC2_SHADER),
    ] {
        let actual = format!("{:x}", Sha256::digest(source.as_bytes()));
        if actual != expected {
            eprintln!(
                "[nvr1] routed scale lookup disabled for {name} sha256={actual} expected={expected}"
            );
            return Ok(None);
        }
    }
    let mut fc1 = scale_lut_source(fc1).context("routed fc1 scale lookup source")?;
    let fc2 = scale_lut_source(fc2).context("routed fc2 scale lookup source")?;
    fc1.push_str(include_str!("routed-scale-lut.metal"));
    Ok(Some([fc1, fc2]))
}

fn scale_lut_source(source: &str) -> Result<String> {
    let mut source = source.to_owned();
    for &(original, replacement, count) in SCALE_LUT_EDITS {
        ensure!(
            source.matches(original).count() == count,
            "unexpected routed scale lookup source"
        );
        source = source.replace(original, replacement);
    }
    Ok(source)
}

// The scale LUT admits only the pinned FC1 shader. Substitute its A loads
// while retaining the current route schedule, each B fragment, and the NAX
// accumulation and output store in both direct and staged variants.
pub(super) fn mapped_fc1_source(mut source: String) -> Result<String> {
    let edits = [
        (
            "constant int *x_shape, uint3 threadgroup_position_in_grid",
            "device const uint *source_offsets, constant int *x_shape, uint3 threadgroup_position_in_grid",
        ),
        ("  x += y_row_long * K;\n", ""),
        (
            "  const device T* xn = x + tm * K;\n",
            include_str!("routed-mapped-input.metal"),
        ),
        (
            r#"          if constexpr (kAlignedM.value) {
            Atile.load(xn + k0, K);
          } else {
            Atile.load_safe(xn + k0, K, short2(SK, sgp_sm));
          }"#,
            "          load_a(Atile, k0);",
        ),
        (
            r#"            if constexpr (kAlignedM.value) {
              Atile.load(xn + kk1, K);
            } else {
              Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
            }"#,
            "            load_a(Atile, k * BK + kk1);",
        ),
        ("        xn += BK;\n", ""),
        (
            r#"            const short psk = min(int(SK), max(0, (k_remain - kk1)));
            Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));"#,
            "            load_a(Atile, K_it * BK + kk1);",
        ),
    ];
    for (before, after) in edits {
        ensure!(
            source.matches(before).count() == 1,
            "unexpected mapped FC1 source"
        );
        source = source.replace(before, after);
    }
    Ok(source)
}

pub(super) fn parallel_source(source: &str) -> Result<String> {
    const ROUTE: &str = "kernel void route(";
    const PACK: &str = "kernel void pack(";
    let (before, routed) = source.split_once(ROUTE).context("missing route kernel")?;
    let (_, after) = routed.split_once(PACK).context("missing pack kernel")?;
    Ok([before, include_str!("routed-parallel.metal"), PACK, after].concat())
}

// Only the six full and pruned geometries qualified by the capture screen
// use the sparse schedule. All live slots fit their existing static grids.
pub(super) fn descriptor_geometry(plan_rows: usize, rows: usize) -> bool {
    matches!(
        (plan_rows, rows),
        (261, 205) | (261, 43) | (275, 219) | (275, 45) | (289, 233) | (289, 44)
    )
}

const DESCRIPTOR_EDITS: &[(&str, &str)] = &[
    (
        r#"device const int *offsets"#,
        r#"device const uint *descriptors"#,
    ),
    (r#", num_groups = 128"#, r#""#),
    (
        r#"  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }"#,
        r#"  const uint descriptor = descriptors[tid.y];
  if (descriptor == 0u) {
    return;
  }
  const int y_row = int(descriptor & 4095u);
  const int group = int((descriptor >> 12u) & 127u);
  const short tgp_bm = short(descriptor >> 19u);"#,
    ),
];

pub(super) fn descriptor_source(mut source: String) -> Result<String> {
    const SCHEDULER: &str = "template <int BM>\nMETAL_FUNC bool schedule_row_tile";
    const PROJECT: &str = "kernel void project(";
    let start = source
        .find(SCHEDULER)
        .context("missing routed tile scheduler")?;
    let end = start
        + source[start..]
            .find(PROJECT)
            .context("missing routed projection")?;
    source.replace_range(start..end, "");
    for &(original, replacement) in DESCRIPTOR_EDITS {
        ensure!(
            source.matches(original).count() == 1,
            "unexpected routed descriptor source"
        );
        source = source.replace(original, replacement);
    }
    Ok(source)
}
