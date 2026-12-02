// Dispatch contracts from MLX v0.32.4, mlx/backend/metal/scaled_dot_product_attention.cpp
// and mlx/backend/metal/kernels/steel/attn/params.h (Apple Inc., MIT).
use crate::continuation::{Buffer, Encoder, Metal, size};
use anyhow::Result;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{mem::size_of, ptr::NonNull};

const QUERY_HEADS: usize = 32;
const HEAD_DIM: usize = 128;
const KV_HEADS: usize = 2;
const QUERY_TILE: usize = 64;
const KEY_TILE: usize = 32;
pub(crate) const SCALE: f32 = 0.088_388_347_648_318_45_f64 as f32;

// Metal's AttnParams uses 64-bit strides measured in elements.
#[repr(C)]
struct NaxParams {
    batch: i32,
    heads: i32,
    dimension: i32,
    queries: i32,
    keys: i32,
    grouped_head_ratio: i32,
    scale: f32,
    query_tiles: i32,
    key_tiles: i32,
    full_query_tiles: i32,
    full_key_tiles: i32,
    partial_queries: i32,
    partial_keys: i32,
    query_offset: i32,
    query_strides: [i64; 3],
    key_strides: [i64; 3],
    value_strides: [i64; 3],
    output_strides: [i64; 3],
}

impl NaxParams {
    fn new(rows: usize, prefix: usize) -> Self {
        let keys = prefix + rows;
        let query_stride = (QUERY_HEADS * HEAD_DIM) as i64;
        let kv_stride = (KV_HEADS * HEAD_DIM) as i64;
        let query_strides = [rows as i64 * query_stride, HEAD_DIM as i64, query_stride];
        let kv_strides = [keys as i64 * kv_stride, HEAD_DIM as i64, kv_stride];
        Self {
            batch: 1,
            heads: QUERY_HEADS as i32,
            dimension: HEAD_DIM as i32,
            queries: rows as i32,
            keys: keys as i32,
            grouped_head_ratio: (QUERY_HEADS / KV_HEADS) as i32,
            scale: SCALE,
            query_tiles: rows.div_ceil(QUERY_TILE) as i32,
            key_tiles: keys.div_ceil(KEY_TILE) as i32,
            full_query_tiles: (rows / QUERY_TILE) as i32,
            full_key_tiles: (keys / KEY_TILE) as i32,
            partial_queries: (rows % QUERY_TILE) as i32,
            partial_keys: (keys % KEY_TILE) as i32,
            query_offset: prefix as i32,
            query_strides,
            key_strides: kv_strides,
            value_strides: kv_strides,
            output_strides: query_strides,
        }
    }
}

pub(crate) struct Sdpa {
    nax: Vec<Metal<dyn MTLComputePipelineState>>,
    vector: [Metal<dyn MTLComputePipelineState>; 2],
}

impl Sdpa {
    pub(crate) fn load(
        device: &Metal<dyn MTLDevice>,
        library: &Metal<dyn MTLLibrary>,
    ) -> Result<Self> {
        let pipeline = |name: &str, constants: &[(usize, bool)]| {
            let values = MTLFunctionConstantValues::new();
            for (index, value) in constants {
                unsafe {
                    values.setConstantValue_type_atIndex(
                        NonNull::from(value).cast(),
                        MTLDataType::Bool,
                        *index,
                    );
                }
            }
            let function = library
                .newFunctionWithName_constantValues_error(&NSString::from_str(name), &values)
                .map_err(|error| anyhow::anyhow!("{name} function: {error}"))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| anyhow::anyhow!("{name} pipeline: {error}"))
        };
        let mut nax = Vec::with_capacity(4);
        for align_q in [false, true] {
            for align_k in [false, true] {
                nax.push(pipeline(
                    "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
                    &[
                        (200, align_q),
                        (201, align_k),
                        (300, false),
                        (301, true),
                        (302, false),
                        (303, false),
                    ],
                )?);
            }
        }
        let vector = |causal| {
            pipeline(
                "sdpa_vector_bfloat16_t_128_128",
                &[
                    (20, false),
                    (21, causal),
                    (22, causal),
                    (23, false),
                    (24, false),
                    (25, false),
                ],
            )
        };
        Ok(Self {
            nax,
            vector: [vector(false)?, vector(true)?],
        })
    }

    // Scratch layout follows incoming projections: [row, head, dim].
    pub(crate) fn dispatch(
        &self,
        encoder: &Encoder,
        buffers: [&Buffer; 4],
        rows: usize,
        prefix: usize,
    ) {
        let keys = prefix + rows;
        assert!((1..=2).contains(&rows) || rows > 8);
        if rows <= 2 {
            // MLX uses the single-pass vector kernel for our cache capacity. Its output
            // is head-major for more than one row and the caller restores row-major.
            encoder.setComputePipelineState(&self.vector[usize::from(rows > 1)]);
            bind(encoder, buffers);
            let grouped_head_ratio = (QUERY_HEADS / KV_HEADS) as i32;
            let keys = keys as i32;
            let kv_head_stride = HEAD_DIM;
            let kv_seq_stride = KV_HEADS * HEAD_DIM;
            set(encoder, 4, &grouped_head_ratio);
            set(encoder, 5, &keys);
            set(encoder, 6, &kv_head_stride);
            set(encoder, 7, &kv_seq_stride);
            set(encoder, 8, &kv_head_stride);
            set(encoder, 9, &kv_seq_stride);
            set(encoder, 10, &SCALE);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(QUERY_HEADS, rows, 1),
                size(1024, 1, 1),
            );
        } else {
            let index = usize::from(rows.is_multiple_of(QUERY_TILE)) * 2
                + usize::from(keys.is_multiple_of(KEY_TILE));
            encoder.setComputePipelineState(&self.nax[index]);
            bind(encoder, buffers);
            let params = NaxParams::new(rows, prefix);
            set(encoder, 4, &params);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(params.query_tiles as usize, QUERY_HEADS, 1),
                size(32, 4, 1),
            );
        }
    }
}

fn bind(encoder: &Encoder, buffers: [&Buffer; 4]) {
    for (index, buffer) in buffers.into_iter().enumerate() {
        unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
    }
}

fn set<T>(encoder: &Encoder, index: usize, value: &T) {
    unsafe { encoder.setBytes_length_atIndex(NonNull::from(value).cast(), size_of::<T>(), index) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_and_repair_match_pinned_abi() {
        assert_eq!(size_of::<NaxParams>(), 152);
        assert_eq!(std::mem::offset_of!(NaxParams, query_strides), 56);
        assert_eq!(SCALE.to_bits(), 0x3db5_04f3);
        let prefill = NaxParams::new(231, 0);
        assert_eq!((prefill.query_tiles, prefill.key_tiles), (4, 8));
        assert_eq!((prefill.partial_queries, prefill.partial_keys), (39, 7));
        assert_eq!(prefill.query_offset, 0);
        let repair = NaxParams::new(9, 200);
        assert_eq!(
            (repair.queries, repair.keys, repair.query_offset),
            (9, 209, 200)
        );
        assert_eq!((repair.query_tiles, repair.key_tiles), (1, 7));
        assert_eq!((repair.partial_queries, repair.partial_keys), (9, 17));
        assert_eq!(repair.key_strides, [209 * 256, 128, 256]);
        assert_eq!(repair.query_strides, [9 * 4096, 128, 4096]);
    }
}
