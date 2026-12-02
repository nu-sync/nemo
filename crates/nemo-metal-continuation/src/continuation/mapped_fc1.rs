use anyhow::{Result, ensure};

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
