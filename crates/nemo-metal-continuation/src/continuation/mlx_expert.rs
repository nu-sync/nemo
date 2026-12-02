// GatherQMM vector dispatch follows MLX 0.32.4 quantized.cpp and fp_quantized.h
// (Copyright © Apple Inc., MIT). Both routed projection widths use the general
// BF16 NVFP4 matvec kernel because their K dimensions are not aligned to 512.
use crate::continuation::{Buffer, Encoder, Metal, size};
use anyhow::{Context, Result};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;

pub(crate) const MAX_ROWS: usize = 85;
const EXPERTS: i32 = 128;
const ROUTES: usize = 6;

pub(crate) struct GatherQmv {
    pipeline: Metal<dyn MTLComputePipelineState>,
    token_rows: Buffer,
    pub(crate) slots: Buffer,
}

impl GatherQmv {
    pub(crate) fn load(
        device: &Metal<dyn MTLDevice>,
        library: &Metal<dyn MTLLibrary>,
    ) -> Result<Self> {
        Self::load_named(device, library, "nvfp4_gather_qmv_bfloat16_t_gs_16_b_4_hgs")
    }

    pub(crate) fn load_n8(device: &Metal<dyn MTLDevice>) -> Result<Self> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        options.setMathMode(MTLMathMode::Safe);
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("short_n8.metal")),
                Some(&options),
            )
            .map_err(|error| anyhow::anyhow!("N8 short expert library: {error}"))?;
        Self::load_named(
            device,
            &library,
            "nvfp4_gather_qmv_bfloat16_t_gs_16_b_4_hgs_n8_u32",
        )
    }

    fn load_named(
        device: &Metal<dyn MTLDevice>,
        library: &Metal<dyn MTLLibrary>,
        name: &str,
    ) -> Result<Self> {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| format!("missing {name}"))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| anyhow::anyhow!("{name}: {error}"))?;
        fn indices(device: &Metal<dyn MTLDevice>, step: usize) -> Result<Buffer> {
            let data: Vec<u32> = (0..MAX_ROWS * ROUTES)
                .map(|slot| (slot / step) as u32)
                .collect();
            unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(data.as_ptr().cast_mut().cast()).unwrap(),
                    data.len() * size_of::<u32>(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .context("short expert indices")
        }
        Ok(Self {
            pipeline,
            token_rows: indices(device, ROUTES)?,
            slots: indices(device, 1)?,
        })
    }

    pub(crate) fn project(
        &self,
        encoder: &Encoder,
        [weight, scales, factor, input, experts, output]: [&Buffer; 6],
        rows: usize,
        first: bool,
    ) {
        let routes = rows * ROUTES;
        let (lhs, input_rows, k, n) = if first {
            (&self.token_rows, rows, 2688_i32, 1856_i32)
        } else {
            (&self.slots, routes, 1856_i32, 2688_i32)
        };
        debug_assert!(rows <= MAX_ROWS);
        let x_shape = [input_rows as i32, 1, k];
        let x_strides = [i64::from(k), i64::from(k), 1];
        let w_shape = [EXPERTS, n, k / 8];
        let w_strides = [i64::from(n * k / 8), i64::from(k / 8), 1];
        let scale_strides = [i64::from(n * k / 16), i64::from(k / 16), 1];
        let gather_shape = [routes as i32];
        let gather_stride = [1_i64];
        let rank = 1_i32;
        encoder.setComputePipelineState(&self.pipeline);
        unsafe {
            for (index, buffer) in [weight, scales, factor, input, lhs, experts, output]
                .into_iter()
                .enumerate()
            {
                encoder.setBuffer_offset_atIndex(Some(buffer), 0, index);
            }

            fn constant<T>(encoder: &Encoder, value: &T, index: usize) {
                unsafe {
                    encoder.setBytes_length_atIndex(
                        NonNull::from(value).cast(),
                        size_of::<T>(),
                        index,
                    );
                }
            }

            constant(encoder, &k, 7);
            constant(encoder, &n, 8);
            constant(encoder, &rank, 9);
            constant(encoder, &x_shape, 10);
            constant(encoder, &x_strides, 11);
            constant(encoder, &rank, 12);
            constant(encoder, &w_shape, 13);
            constant(encoder, &w_strides, 14);
            constant(encoder, &scale_strides, 15);
            constant(encoder, &rank, 16);
            constant(encoder, &gather_shape, 17);
            constant(encoder, &gather_stride, 18);
            constant(encoder, &gather_stride, 19);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            size(1, n as usize / 8, routes),
            size(32, 2, 1),
        );
    }
}
