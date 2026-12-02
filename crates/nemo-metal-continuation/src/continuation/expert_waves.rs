// Keep the pinned continuation kernels and use concurrent expert epochs only.
use anyhow::Result;
use objc2_metal::{MTLBarrierScope, MTLBuffer, MTLComputeCommandEncoder};

use crate::continuation::{Buffer, Encoder, Verifier, mlx_dense, size};

pub(crate) type Trace = Vec<(&'static str, Buffer)>;
pub(crate) type StagingTrace = Vec<(usize, &'static str, Buffer)>;

pub(crate) fn packed_wave_shape(plan_rows: usize, prepared: bool) -> bool {
    prepared
        && plan_rows > 128
        && mlx_dense::quantized_split_k(plan_rows, 2688, 3712) == 1
        && mlx_dense::quantized_split_k(plan_rows, 3712, 2688) == 1
}

fn barrier(e: &Encoder) {
    e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
}

impl Verifier {
    pub(crate) fn expert_wave_applies(
        &self,
        index: usize,
        plan_rows: usize,
        prepared: bool,
    ) -> bool {
        self.expert_waves
            && self.blocks[index] == b'E'
            && self.mlx_dense.is_some()
            && packed_wave_shape(plan_rows, prepared)
            && self.packed_projections.contains_key(&format!("{index}.up"))
            && self
                .packed_projections
                .contains_key(&format!("{index}.down"))
    }

    pub(crate) fn trace_expert_fc1(
        &self,
        e: &Encoder,
        output: &Buffer,
        trace: &mut Option<&mut Trace>,
    ) -> Result<()> {
        if let Some(trace) = trace {
            let snapshot = self.scratch(output.length())?;
            self.run(
                e,
                "copy_tail",
                &[output, &snapshot],
                &[],
                size(output.length() / 2, 1, 1),
                size(64, 1, 1),
            );
            trace.push(("fc1.bf16", snapshot));
        }
        Ok(())
    }

    pub(crate) fn expert_wave(
        &self,
        e: &Encoder,
        hidden: &Buffer,
        index: usize,
        rows: usize,
        mut trace: Option<&mut Trace>,
        staging_trace: Option<&mut StagingTrace>,
    ) -> Result<Buffer> {
        let weights = |key: &str| &self.weights[&format!("{index}.{key}")];
        let mlx = self.mlx_dense.as_ref().expect("expert wave MLX loaded");
        let [shared_up, shared_up_scales, shared_up_factor] =
            &self.packed_projections[&format!("{index}.up")];
        let [shared_down, shared_down_scales, shared_down_factor] =
            &self.packed_projections[&format!("{index}.down")];
        let x = self.block_norm(e, hidden, index, rows)?;
        let cast = |input: &Buffer, elements| -> Result<Buffer> {
            let f32_input = self.scratch(elements * 4)?;
            self.run(
                e,
                "cast_f32",
                &[input, &f32_input],
                &[],
                size(elements, 1, 1),
                size(128, 1, 1),
            );
            Ok(f32_input)
        };
        let scale = |input: &Buffer, factor: &Buffer, elements| -> Result<Buffer> {
            let output = self.scratch(elements * 2)?;
            self.run(
                e,
                "scale_bf16",
                &[input, factor, &output],
                &[],
                size(elements, 1, 1),
                size(128, 1, 1),
            );
            Ok(output)
        };
        let activate = |buffer: &Buffer, elements| {
            self.run(
                e,
                "relu2",
                &[buffer],
                &[],
                size(elements, 1, 1),
                size(128, 1, 1),
            );
        };
        let routed_rows = rows * 6;
        let ids = self.scratch(routed_rows * 4)?;
        let scores = self.scratch(routed_rows * 4)?;
        let partial = self.scratch(rows * 128 * 8)?;
        let logits = self.scratch(rows * 128 * 4)?;
        let up_raw = self.scratch(rows * 3712 * 4)?;

        barrier(e); // Normalization -> both precision casts.
        let router_input = cast(&x, rows * 2688)?;
        let separate_shared_input = (!self.share_expert_wave_cast)
            .then(|| cast(&x, rows * 2688))
            .transpose()?;
        let shared_input = separate_shared_input.as_ref().unwrap_or(&router_input);
        barrier(e); // Casts -> the independent GEMMs.
        mlx.shared_projection(
            e,
            [shared_input, shared_up, shared_up_scales, &up_raw],
            [rows, 2688, 3712],
        );
        // Its internal barrier orders the router partial and the shared up projection.
        mlx.router_projection(
            e,
            [&router_input, weights("router"), &partial, &logits],
            rows,
            true,
        );
        let staging = if self.fuse_expert_wave_staging {
            let output = self.scratch(rows * 3712 * 4)?;
            self.run(
                e,
                "shared_up_stage_f32",
                &[&up_raw, shared_up_factor, &output],
                &[],
                size(rows * 3712, 1, 1),
                size(128, 1, 1),
            );
            output
        } else {
            scale(&up_raw, shared_up_factor, rows * 3712)?
        };
        barrier(e); // Router reduction and shared-up staging -> route choice.
        self.run(
            e,
            "route_logits",
            &[&logits, weights("correction"), &ids, &scores],
            &[],
            size(rows * 128, 1, 1),
            size(128, 1, 1),
        );
        if !self.fuse_expert_wave_staging {
            activate(&staging, rows * 3712);
        }
        barrier(e); // Route IDs and activated shared-up are ready.
        let shared_down_input = if self.fuse_expert_wave_staging {
            staging
        } else {
            cast(&staging, rows * 3712)?
        };
        if let Some(trace) = staging_trace {
            trace.extend(
                [
                    ("router_input.f32", &router_input),
                    ("router_logits.f32", &logits),
                    ("route_ids.u32", &ids),
                    ("shared_up_input.f32", shared_input),
                    ("shared_down_input.f32", &shared_down_input),
                ]
                .into_iter()
                .map(|(stage, buffer)| (index, stage, buffer.clone())),
            );
        }

        let up = self.scratch(routed_rows * 1856 * 2)?;
        let down = self.scratch(routed_rows * 2688 * 2)?;
        let schedule = self.scratch(512)?;
        let inverse = self.scratch(routed_rows * 4)?;
        self.run(
            e,
            "bucket_prepared",
            &[&ids, &schedule, &inverse],
            &[routed_rows as u32],
            size(128 * 32, 1, 1),
            size(32, 1, 1),
        );
        barrier(e); // Stable route ranks -> input offsets.
        let source_offsets = self.scratch(routed_rows * size_of::<u32>())?;
        self.run(
            e,
            "packed_source_offsets",
            &[&inverse, &source_offsets],
            &[],
            size(routed_rows, 1, 1),
            size(64, 1, 1),
        );
        barrier(e); // Input offsets and bucket boundaries -> routed FC1.
        self.run(
            e,
            "mapped_fc1",
            &[
                &x,
                weights("fc1"),
                weights("fc1.scales"),
                weights("fc1.factor"),
                &schedule,
                &up,
                &source_offsets,
            ],
            &[routed_rows as u32],
            size(
                1856 / 64 * 32,
                routed_rows.min(routed_rows.div_ceil(32) + 127) * 2,
                2,
            ),
            size(32, 2, 2),
        );
        barrier(e); // FC1 -> activation, plus shared-down cast publication.
        if trace.is_some() {
            self.trace_expert_fc1(e, &up, &mut trace)?;
            barrier(e); // Diagnostic snapshot -> activation can now overwrite FC1.
        }
        activate(&up, routed_rows * 1856);
        barrier(e); // Activated routed FC1 -> routed FC2.

        let shared_down_raw = self.scratch(rows * 2688 * 4)?;
        mlx.shared_projection(
            e,
            [
                &shared_down_input,
                shared_down,
                shared_down_scales,
                &shared_down_raw,
            ],
            [rows, 3712, 2688],
        );
        self.wave_large_projection(
            e,
            index,
            "fc2",
            [&up, &schedule, &down],
            [routed_rows, 2688],
        );
        barrier(e); // Shared/routed down projections -> shared BF16 scale.
        let shared = scale(&shared_down_raw, shared_down_factor, rows * 2688)?;
        if let Some(trace) = trace {
            trace.push(("fc2.bf16", down.clone()));
        }
        barrier(e); // Both branches -> original precise combination.
        let out = self.scratch(rows * 2688 * 2)?;
        self.run(
            e,
            "combine_precise",
            &[&down, &inverse, &scores, &shared, hidden, &out],
            &[],
            size(2688, rows, 1),
            size(64, 1, 1),
        );
        Ok(out)
    }

    pub(crate) fn wave_large_projection(
        &self,
        e: &Encoder,
        index: usize,
        key: &str,
        [input, offsets, output]: [&Buffer; 3],
        [rows, columns]: [usize; 2],
    ) {
        let weight = |suffix| &self.weights[&format!("{index}.{key}{suffix}")];
        self.run(
            e,
            key,
            &[
                input,
                weight(""),
                weight(".scales"),
                weight(".factor"),
                offsets,
                output,
            ],
            &[rows as u32],
            size(columns / 64 * 32, rows.min(rows.div_ceil(32) + 127) * 2, 2),
            size(32, 2, 2),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::packed_wave_shape;

    #[test]
    fn waves_require_large_prepared_single_partition_shapes() {
        for rows in [153, 158, 160, 161, 289] {
            assert!(packed_wave_shape(rows, true));
            assert!(!packed_wave_shape(rows, false));
        }
        for rows in [1, 3, 6, 9, 11, 25, 128] {
            assert!(!packed_wave_shape(rows, true));
        }
    }
}
