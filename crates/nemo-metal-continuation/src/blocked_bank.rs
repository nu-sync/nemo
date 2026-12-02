//! Reversible array storage for the one shared packed expert bank.
use crate::{Buffer, Metal};
use anyhow::{Context, Result, ensure};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

pub const FLAG: &str = "NEMO_RUST_VERIFIER_SHARED_EXPERT_N8";

const EXPERTS: usize = 128;
const BLOCK_COLUMNS: usize = 8;
const SCALE_GROUP: usize = 16;

pub fn requested() -> bool {
    std::env::var_os(FLAG).is_some_and(|value| value == "1")
}

#[derive(Clone, Copy)]
pub struct Layout {
    output: usize,
    input: usize,
    bytes: usize,
}

impl Layout {
    pub fn for_key(key: &str) -> Option<Self> {
        let (_, role) = key.split_once('.')?;
        let (output, input, bytes) = match role {
            "fc1" => (1856, 2688, 8),
            "fc1.scales" => (1856, 2688, 1),
            "fc2" => (2688, 1856, 8),
            "fc2.scales" => (2688, 1856, 1),
            _ => return None,
        };
        Some(Self {
            output,
            input,
            bytes,
        })
    }

    pub fn write(&self, device: &Metal<dyn MTLDevice>, raw: &[u8]) -> Result<Buffer> {
        ensure!(
            raw.len() == EXPERTS * self.output * (self.input / SCALE_GROUP) * self.bytes,
            "pinned routed buffer size changed"
        );
        let out = device
            .newBufferWithLength_options(raw.len(), MTLResourceOptions::StorageModeShared)
            .context("N8 routed weight allocation")?;
        // The final bank object is still unshared and has never been submitted.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.contents().as_ptr().cast::<u8>(), raw.len())
        };
        let groups = self.input / SCALE_GROUP;
        match self.bytes {
            1 => transpose::<1>(raw, bytes, groups),
            8 => transpose::<8>(raw, bytes, groups),
            _ => unreachable!("only packed tags and words"),
        }
        Ok(out)
    }
}

fn transpose<const WIDTH: usize>(raw: &[u8], output: &mut [u8], groups: usize) {
    let row = groups * WIDTH;
    let slab = BLOCK_COLUMNS * row;
    for (source, packed) in raw.chunks_exact(slab).zip(output.chunks_exact_mut(slab)) {
        for (group, values) in packed.chunks_exact_mut(BLOCK_COLUMNS * WIDTH).enumerate() {
            for (column, dest) in values.chunks_exact_mut(WIDTH).enumerate() {
                let offset = column * row + group * WIDTH;
                dest.copy_from_slice(&source[offset..offset + WIDTH]);
            }
        }
    }
}

const N8_SHADER_EDITS: &[(&str, &str, usize)] = &[
    (
        "MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();",
        "static_assert(reduction_dim == 1 && group_size == 16 && bits == 4);\n  MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();",
        1,
    ),
    (
        "tile_stride(\n            reduction_dim ? BCOLS_PACKED* bytes_per_pack\n                          : BROWS * src_ld * bytes_per_pack / pack_factor),",
        "tile_stride(BCOLS_PACKED * 8 * bytes_per_pack),",
        1,
    ),
    (
        "group_stride(BROWS* src_ld / group_size),",
        "group_stride(n_groups * 8),",
        1,
    ),
    (
        "src(src_ + bi * src_ld * bytes_per_pack / pack_factor +\n            bj * bytes_per_pack),",
        "src(src_ + (((bi >> 3) * (src_ld / group_size) + group_id) * 8 + (bi & 7)) * 8 + (bj % (group_size / pack_factor)) * bytes_per_pack),",
        1,
    ),
    (
        "scales(scales_ + bi * src_ld / group_size + group_id)",
        "scales(scales_ + ((bi >> 3) * (src_ld / group_size) + group_id) * 8 + (bi & 7))",
        1,
    ),
    ("scales[i]", "scales[i * 8]", 2),
    (
        "src[k * bytes_per_pack]",
        "src[(k / n_reads_per_scale) * 64 + (k % n_reads_per_scale) * bytes_per_pack]",
        2,
    ),
    ("scales += n_groups;", "scales += n_groups * 8;", 1),
];

const PROJECT_EDITS: &[(&str, &str, usize)] = &[
    (
        "wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;",
        "wl += (y_col_long >> 3) * K_g * 64;",
        1,
    ),
    (
        "scales += transpose ? y_col_long * K_g : y_col / group_size;",
        "scales += (y_col_long >> 3) * K_g * 8;",
        1,
    ),
    (
        "const device uint8_t* bytes = expert_w + weight_n * K_w + weight_k / 2;",
        "const int stripe = ((weight_n >> 3) * K_g + weight_k / group_size) * 8 + (weight_n & 7);\n                const device uint8_t* bytes = expert_w + stripe * 8 + ((weight_k & 15) >> 1);",
        1,
    ),
    (
        "expert_scales[weight_n * K_g + weight_k / group_size]",
        "expert_scales[stripe]",
        1,
    ),
];

fn apply(source: &str, edits: &[(&str, &str, usize)]) -> Result<String> {
    let mut patched = source.to_owned();
    for &(old, new, expected) in edits {
        ensure!(
            patched.matches(old).count() == expected,
            "pinned routed source changed at {old}"
        );
        patched = patched.replace(old, new);
    }
    Ok(patched)
}

pub fn shader(source: String) -> Result<String> {
    let loader = source
        .find("struct QuantizedBlockLoader {")
        .context("missing routed loader")?;
    let after = loader
        + source[loader..]
            .find("\n};")
            .context("unterminated routed loader")?
        + 3;
    let n8_loader = apply(&source[loader..after], N8_SHADER_EDITS)?;
    let project = apply(&source[after..], PROJECT_EDITS)?;
    Ok(source[..loader].to_owned() + &n8_loader + &project)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const BYTES: usize>(groups: usize) {
        let len = 16 * groups * BYTES;
        let mut original = vec![0u8; len];
        for (i, word) in original.chunks_exact_mut(BYTES).enumerate() {
            word.copy_from_slice(&u64::try_from(i).unwrap().to_le_bytes()[..BYTES]);
        }
        let mut actual = vec![0u8; len];
        transpose::<BYTES>(&original, &mut actual, groups);
        for column in 0..16 {
            for k in 0..groups {
                let old = (column * groups + k) * BYTES;
                let new = ((column / 8 * groups + k) * 8 + column % 8) * BYTES;
                assert_eq!(&original[old..old + BYTES], &actual[new..new + BYTES]);
            }
        }
    }

    #[test]
    fn n8_independently_addresses_each_weight_and_scale() {
        for g in [116, 168] {
            check::<8>(g);
            check::<1>(g);
        }
    }
}
