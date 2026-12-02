// Dispatch parameters follow MLX 0.32.4 mlx/backend/metal/matmul.cpp and
// kernels/steel/gemm/params.h (Copyright © Apple Inc., MIT).
// Vocabulary reduction follows primitives.cpp ArgReduce::eval_gpu.
use crate::continuation::{Buffer, Encoder, Metal, size};
use anyhow::{Context, Result};
use objc2_foundation::{NSString, NSURL};
use objc2_metal::*;
use std::{cell::RefCell, collections::HashMap, path::Path, ptr::NonNull};

const THIN: &str = "steel_gemm_thin_nax_nt_bfloat16_um2_un2_sm1_sn1_ks4";
const REGULAR: &str = "steel_gemm_fused_nax_nt_bfloat16_bfloat16_bm64_bn128_bk256_wm2_wn4";

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Kernel {
    thin: bool,
    aligned_rows: bool,
    aligned_columns: bool,
    aligned_inputs: bool,
}

#[repr(C)]
struct GemmParams {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: i64,
    batch_stride_b: i64,
    batch_stride_d: i64,
    swizzle_log: i32,
    k_iterations: i32,
    batch_ndim: i32,
    padding: i32,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Gemv {
    One { blocks: usize },
    Wide { vectors: usize, lanes: usize },
}

fn mamba_gemv(rows: usize, columns: usize) -> Option<Gemv> {
    match rows {
        1 => Some(Gemv::One {
            blocks: if columns >= 4096 { 8 } else { 4 },
        }),
        2..=15 => {
            let passes = rows.div_ceil(5);
            Some(Gemv::Wide {
                vectors: rows.div_ceil(passes),
                lanes: if passes == 1 { 32 } else { 16 },
            })
        }
        _ => None,
    }
}

struct Shared {
    matrix: Metal<dyn MTLComputePipelineState>,
    vectors: Vec<Metal<dyn MTLComputePipelineState>>,
    split: Option<[Metal<dyn MTLComputePipelineState>; 2]>,
}

pub(crate) struct Dense {
    pub(crate) library: Metal<dyn MTLLibrary>,
    pub(crate) sdpa: Option<crate::continuation::mlx_sdpa::Sdpa>,
    router: Vec<Metal<dyn MTLComputePipelineState>>,
    argmax: Metal<dyn MTLComputePipelineState>,
    shared: Option<Shared>,
    pipelines: RefCell<HashMap<Kernel, Metal<dyn MTLComputePipelineState>>>,
    gemv: RefCell<HashMap<Gemv, Metal<dyn MTLComputePipelineState>>>,
}

impl Dense {
    pub(crate) fn load(
        device: &Metal<dyn MTLDevice>,
        path: &Path,
        packed: bool,
        packed_attention: bool,
        pinned_sdpa: bool,
    ) -> Result<Self> {
        let path = NSString::from_str(path.to_str().context("invalid MLX metallib path")?);
        let url = NSURL::fileURLWithPath(&path);
        let library = device
            .newLibraryWithURL_error(&url)
            .map_err(|error| anyhow::anyhow!("MLX metallib: {error}"))?;
        let argmax = library
            .newFunctionWithName(&NSString::from_str("argmax_bfloat16"))
            .context("missing MLX BF16 argmax")?;
        let argmax = device
            .newComputePipelineStateWithFunction_error(&argmax)
            .map_err(|error| anyhow::anyhow!("MLX BF16 argmax: {error}"))?;
        let shared = packed
            .then(|| {
                let load = |name: &str| {
                    let function = library
                        .newFunctionWithName(&NSString::from_str(name))
                        .with_context(|| format!("missing {name}"))?;
                    device
                        .newComputePipelineStateWithFunction_error(&function)
                        .map_err(|error| anyhow::anyhow!("{name}: {error}"))
                };
                let matrix = load(
                    "nvfp4_qmm_t_nax_float_gs_16_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0",
                )?;
                let vectors = (2..=5)
                    .map(|tile| {
                        load(&format!(
                            "nvfp4_qmv_wide_float_gs_16_b_4_nv_{tile}_kl_16_batch_0"
                        ))
                    })
                    .collect::<Result<_>>()?;
                let split = packed_attention
                    .then(|| -> Result<_> {
                        Ok([
                            load("nvfp4_qmm_t_splitk_float_gs_16_b_4_alN_true")?,
                            load("steel_gemm_splitk_accum_float32_float32")?,
                        ])
                    })
                    .transpose()?;
                Ok::<_, anyhow::Error>(Shared {
                    matrix,
                    vectors,
                    split,
                })
            })
            .transpose()?;
        Ok(Self {
            router: Self::load_router(device, &library)?,
            sdpa: pinned_sdpa
                .then(|| crate::continuation::mlx_sdpa::Sdpa::load(device, &library))
                .transpose()?,
            library,
            argmax,
            shared,
            pipelines: RefCell::new(HashMap::new()),
            gemv: RefCell::new(HashMap::new()),
        })
    }

    fn load_router(
        device: &Metal<dyn MTLDevice>,
        library: &Metal<dyn MTLLibrary>,
    ) -> Result<Vec<Metal<dyn MTLComputePipelineState>>> {
        let name =
            NSString::from_str("steel_gemm_splitk_nax_nt_float32_float32_bm64_bn64_bk256_wm2_wn2");
        [false, true]
            .into_iter()
            .map(|aligned| {
                let values = MTLFunctionConstantValues::new();
                for (index, value) in [(200, aligned), (201, true)] {
                    unsafe {
                        values.setConstantValue_type_atIndex(
                            NonNull::from(&value).cast(),
                            MTLDataType::Bool,
                            index,
                        );
                    }
                }
                let function = library
                    .newFunctionWithName_constantValues_error(&name, &values)
                    .map_err(|error| anyhow::anyhow!("router split-K function: {error}"))?;
                device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|error| anyhow::anyhow!("router split-K pipeline: {error}"))
            })
            .collect()
    }

    pub(crate) fn router_projection(
        &self,
        e: &Encoder,
        [x, weights, intermediate, output]: [&Buffer; 4],
        rows: usize,
        concurrent: bool,
    ) {
        let tiles_m = rows.div_ceil(64);
        let swizzle = usize::from(tiles_m > 3);
        let swizzle_rows = 1 << swizzle;
        let stride = rows * 128;
        // GEMMSpiltKParams in MLX's pinned Metal GEMM params header.
        let params = [
            rows as i32,
            128,
            2688,
            2688,
            2688,
            128,
            2,
            tiles_m as i32,
            2,
            stride as i32,
            2048,
            swizzle as i32,
            8,
        ];
        e.setComputePipelineState(&self.router[usize::from(rows.is_multiple_of(64))]);
        unsafe {
            for (index, buffer) in [x, weights, intermediate].into_iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(buffer), 0, index);
            }
            e.setBytes_length_atIndex(NonNull::from(&params).cast(), 52, 3);
        }
        let grid = 2 * swizzle_rows * tiles_m.div_ceil(swizzle_rows) * 2;
        e.dispatchThreadgroups_threadsPerThreadgroup(size(grid, 1, 1), size(32, 2, 2));
        if concurrent {
            e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        let [_split, reduce] = self.shared.as_ref().unwrap().split.as_ref().unwrap();
        e.setComputePipelineState(reduce);
        unsafe {
            e.setBuffer_offset_atIndex(Some(intermediate), 0, 0);
            e.setBuffer_offset_atIndex(Some(output), 0, 1);
            for (index, value) in [2, stride as i32, 128].into_iter().enumerate() {
                e.setBytes_length_atIndex(NonNull::from(&value).cast(), 4, 2 + index);
            }
        }
        e.dispatchThreads_threadsPerThreadgroup(size(128, rows, 1), size(32, 4, 1));
    }

    fn pipeline(
        &self,
        device: &Metal<dyn MTLDevice>,
        key: Kernel,
    ) -> Result<Metal<dyn MTLComputePipelineState>> {
        use std::collections::hash_map::Entry;

        Ok(match self.pipelines.borrow_mut().entry(key) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let values = MTLFunctionConstantValues::new();
                let constants = [
                    (100, false),
                    (110, false),
                    (200, key.aligned_rows),
                    (201, key.aligned_columns),
                    (202, key.aligned_inputs),
                ];
                for (index, value) in constants
                    .into_iter()
                    .chain((!key.thin).then_some((10, false)))
                {
                    unsafe {
                        values.setConstantValue_type_atIndex(
                            NonNull::from(&value).cast(),
                            MTLDataType::Bool,
                            index,
                        )
                    }
                }
                let name = if key.thin { THIN } else { REGULAR };
                let function = self
                    .library
                    .newFunctionWithName_constantValues_error(&NSString::from_str(name), &values)
                    .map_err(|error| anyhow::anyhow!("{name}: {error}"))?;
                let pipeline = device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|error| anyhow::anyhow!("{name}: {error}"))?;
                entry.insert(pipeline).clone()
            }
        })
    }

    pub(crate) fn argmax(
        &self,
        encoder: &Encoder,
        logits: &Buffer,
        ids: &Buffer,
        rows: usize,
        width: usize,
    ) {
        // Reduce one contiguous vocabulary axis for each scored row.
        let group = width
            .div_ceil(4)
            .min(self.argmax.maxTotalThreadsPerThreadgroup())
            .next_multiple_of(32);
        let shape = rows as i32;
        let input_stride = width as i64;
        let one = 1i64;
        let ndim = 1usize;
        encoder.setComputePipelineState(&self.argmax);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(logits), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(ids), 0, 1);
            encoder.setBytes_length_atIndex(NonNull::from(&shape).cast(), 4, 2);
            for (index, value) in [(3, &input_stride), (4, &one), (6, &one)] {
                encoder.setBytes_length_atIndex(NonNull::from(value).cast(), 8, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&ndim).cast(), 8, 5);
            encoder.setBytes_length_atIndex(NonNull::from(&width).cast(), 8, 7);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(group, rows, 1), size(group, 1, 1));
    }

    pub(crate) fn split_projection(
        &self,
        e: &Encoder,
        [x, w, scales, intermediate, output]: [&Buffer; 5],
        [rows, inputs, columns, partitions]: [usize; 4],
    ) {
        let [split, reduce] = self
            .shared
            .as_ref()
            .and_then(|shared| shared.split.as_ref())
            .expect("packed attention split-K pipelines loaded");
        let stride = rows * columns;
        e.setComputePipelineState(split);
        unsafe {
            for (index, b) in [w, scales, x, intermediate].into_iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(b), 0, index);
            }
            for (index, value) in [inputs, columns, rows, inputs / partitions, stride]
                .into_iter()
                .enumerate()
            {
                e.setBytes_length_atIndex(NonNull::from(&(value as i32)).cast(), 4, 4 + index);
            }
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(
            size(columns.div_ceil(32), rows.div_ceil(32), partitions),
            size(32, 2, 2),
        );
        e.setComputePipelineState(reduce);
        unsafe {
            e.setBuffer_offset_atIndex(Some(intermediate), 0, 0);
            e.setBuffer_offset_atIndex(Some(output), 0, 1);
            for (index, value) in [partitions, stride, columns].into_iter().enumerate() {
                e.setBytes_length_atIndex(NonNull::from(&(value as i32)).cast(), 4, 2 + index);
            }
        }
        e.dispatchThreads_threadsPerThreadgroup(size(columns, rows, 1), size(32, 4, 1));
    }

    pub(crate) fn shared_projection(
        &self,
        e: &Encoder,
        [x, w, scales, output]: [&Buffer; 4],
        [rows, inputs, columns]: [usize; 3],
    ) {
        let shared = self.shared.as_ref().expect("packed NVFP4 pipelines loaded");
        let (pipeline, input_index, grid, group) = if rows < 25 {
            // The pinned G17 shared-matrix limit is 25 vectors. Below it,
            // quantized.cpp streams up to five inputs through a weight tile.
            let vectors = rows.div_ceil(rows.div_ceil(5));
            (
                &shared.vectors[vectors - 2],
                2,
                size(rows.div_ceil(vectors), columns.div_ceil(4), 1),
                size(32, 2, 1),
            )
        } else {
            (
                &shared.matrix,
                3,
                size(columns.div_ceil(64), rows.div_ceil(64), 1),
                size(32, 2, 2),
            )
        };
        e.setComputePipelineState(pipeline);
        unsafe {
            for (index, buffer) in [
                (0, w),
                (1, scales),
                (input_index, x),
                (input_index + 1, output),
            ] {
                e.setBuffer_offset_atIndex(Some(buffer), 0, index);
            }
            for (index, value) in [inputs as i32, columns as i32, rows as i32]
                .iter()
                .enumerate()
            {
                e.setBytes_length_atIndex(NonNull::from(value).cast(), 4, input_index + 2 + index);
            }
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
    }

    fn mamba_gemv_pipeline(
        &self,
        device: &Metal<dyn MTLDevice>,
        key: Gemv,
    ) -> Result<Metal<dyn MTLComputePipelineState>> {
        use std::collections::hash_map::Entry;
        Ok(match self.gemv.borrow_mut().entry(key) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let function = match key {
                    Gemv::One { blocks } => {
                        let name =
                            format!("gemv_bfloat16_bm{blocks}_bn1_sm1_sn32_tm4_tn4_nc0_axpby0");
                        self.library
                            .newFunctionWithName(&NSString::from_str(&name))
                            .with_context(|| format!("missing {name}"))?
                    }
                    Gemv::Wide { vectors, lanes } => {
                        let name = format!("gemv_wide_bfloat16_nv{vectors}_kl{lanes}");
                        let constants = MTLFunctionConstantValues::new();
                        for index in [0, 1] {
                            unsafe {
                                constants.setConstantValue_type_atIndex(
                                    NonNull::from(&false).cast(),
                                    MTLDataType::Bool,
                                    index,
                                );
                            }
                        }
                        self.library
                            .newFunctionWithName_constantValues_error(
                                &NSString::from_str(&name),
                                &constants,
                            )
                            .map_err(|error| anyhow::anyhow!("{name}: {error}"))?
                    }
                };
                let pipeline = device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|error| anyhow::anyhow!("MLX dense GEMV pipeline: {error}"))?;
                entry.insert(pipeline).clone()
            }
        })
    }

    pub(crate) fn dispatch_mamba(
        &self,
        device: &Metal<dyn MTLDevice>,
        encoder: &Encoder,
        [x, weights, output]: [&Buffer; 3],
        [rows, inputs, columns]: [usize; 3],
    ) -> Result<()> {
        anyhow::ensure!(
            (1..=64).contains(&rows) && matches!((inputs, columns), (2688, 10304) | (4096, 2688)),
            "unsupported short BF16 Mamba projection shape",
        );
        let Some(plan) = mamba_gemv(rows, columns) else {
            return self.dispatch(
                device,
                encoder,
                [x, weights, output],
                [rows, inputs, columns],
            );
        };
        // The pinned contiguous transposed-weight Matmul evaluates dense wide
        // GEMV before thin NAX. Small-row accumulation order is observable in BF16.
        let pipeline = self.mamba_gemv_pipeline(device, plan)?;
        encoder.setComputePipelineState(&pipeline);
        let dim = |index, value: usize| set_bytes(encoder, index, &(value as i32));
        let stride = |index| set_bytes(encoder, index, &0i64);
        unsafe {
            for (index, buffer) in [(0, weights), (1, x), (3, output)] {
                encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
            }
        }
        dim(4, inputs);
        dim(5, columns);
        let (grid, group) = match plan {
            Gemv::One { blocks } => {
                dim(6, inputs);
                dim(9, 1);
                dim(10, 1);
                stride(11);
                stride(12);
                (
                    size(columns.div_ceil(blocks * 4), 1, 1),
                    size(32, 1, blocks),
                )
            }
            Gemv::Wide { lanes, .. } => {
                dim(6, rows);
                dim(7, inputs);
                dim(8, inputs);
                dim(11, 1);
                dim(12, 1);
                stride(13);
                stride(14);
                (
                    size(rows.div_ceil(5), columns.div_ceil(4), 1),
                    size(32, lanes / 8, 1),
                )
            }
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
        Ok(())
    }

    pub(crate) fn dispatch(
        &self,
        device: &Metal<dyn MTLDevice>,
        encoder: &Encoder,
        [x, weights, output]: [&Buffer; 3],
        [rows, inputs, columns]: [usize; 3],
    ) -> Result<()> {
        // MLX's transposed BF16 weight paths for the M5 Max (applegpu_g17s).
        let thin = rows <= 64;
        let (bm, bn, bk) = if thin { (32, 32, 64) } else { (64, 128, 256) };
        let tm = rows.div_ceil(bm);
        let tn = columns.div_ceil(bn);
        let key = Kernel {
            thin,
            aligned_rows: rows.is_multiple_of(bm),
            aligned_columns: columns.is_multiple_of(bn),
            aligned_inputs: inputs.is_multiple_of(bk),
        };
        let pipeline = self.pipeline(device, key)?;
        let params = GemmParams {
            m: rows as i32,
            n: columns as i32,
            k: inputs as i32,
            lda: inputs as i32,
            ldb: inputs as i32,
            ldd: columns as i32,
            tiles_n: tn as i32,
            tiles_m: tm as i32,
            batch_stride_a: 0,
            batch_stride_b: 0,
            batch_stride_d: (rows * columns) as i64,
            swizzle_log: if thin { 0 } else { 2 },
            k_iterations: if thin {
                inputs.div_ceil(bk).div_ceil(4)
            } else {
                inputs / bk
            } as i32,
            batch_ndim: 1,
            padding: 0,
        };
        encoder.setComputePipelineState(&pipeline);
        unsafe {
            for (index, buffer) in [(0, x), (1, weights), (3, output)] {
                encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
            }
            encoder.setBytes_length_atIndex(
                NonNull::from(&params).cast(),
                std::mem::size_of_val(&params),
                4,
            );
        }
        let (grid, group) = if thin {
            (size(tm * tn, 1, 1), size(128, 1, 1))
        } else {
            (size(tn * 4, tm.div_ceil(4), 1), size(32, 4, 2))
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
        Ok(())
    }
}

fn set_bytes<T>(encoder: &Encoder, index: usize, value: &T) {
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(value).cast(), size_of::<T>(), index);
    }
}

// Follow MLX quantized.cpp qmm_splitk for group-16 transposed weights.
pub(crate) fn quantized_split_k(rows: usize, inputs: usize, columns: usize) -> usize {
    let tiles = rows.div_ceil(32) * columns.div_ceil(32);
    let max_parts = (512 / tiles).max(1).min(inputs / 32);
    (1..=max_parts)
        .rev()
        .find(|parts| inputs.is_multiple_of(parts * 32))
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn short_mamba_projection_uses_pinned_dense_dispatch() {
        use super::{Gemv, mamba_gemv};
        assert_eq!(mamba_gemv(1, 10304), Some(Gemv::One { blocks: 8 }));
        assert_eq!(mamba_gemv(1, 2688), Some(Gemv::One { blocks: 4 }));
        for (rows, vectors, lanes) in [(2, 2, 32), (3, 3, 32), (9, 5, 16), (11, 4, 16), (15, 5, 16)]
        {
            assert_eq!(mamba_gemv(rows, 10304), Some(Gemv::Wide { vectors, lanes }));
        }
        assert_eq!(mamba_gemv(16, 10304), None);
    }

    use super::quantized_split_k;

    #[test]
    fn split_k_uses_whole_quantization_and_matrix_tiles() {
        assert_eq!(quantized_split_k(160, 2688, 4096), 1);
        assert_eq!(quantized_split_k(160, 2688, 256), 12);
        assert_eq!(quantized_split_k(197, 2688, 256), 7);
    }
}
