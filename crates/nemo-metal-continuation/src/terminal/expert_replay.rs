//! Captured projection diagnostics for the opt-in NVR1 worker mode.
use anyhow::{Context, Result, ensure};
use objc2_foundation::NSString;
use objc2_metal::*;
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::HashMap, ffi::OsString};

use crate::terminal::{Buffer, Verifier, resident, size};

const EXPERTS: usize = 128;
const ROWS_PER_TILE: usize = 32;
const ROWS_PER_MATH_TILE: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub rows: usize,
    pub columns: usize,
}

impl Geometry {
    fn tile_slots(self) -> usize {
        self.rows
            .min(self.rows.div_ceil(ROWS_PER_TILE) + EXPERTS - 1)
    }

    pub(super) fn grid(self) -> MTLSize {
        size(self.columns / 64 * 32, self.tile_slots() * 2, 2)
    }

    pub(super) fn group(self) -> MTLSize {
        size(32, 2, 2)
    }
}

pub(super) struct Projection {
    pub name: &'static str,
    pub pipeline: &'static str,
    pub geometry: Geometry,
    pub input: Buffer,
    pub source_offsets: Option<Buffer>,
    pub output: Buffer,
    pub weights: [Buffer; 3],
    pub scale_table: bool,
}

pub(super) struct Layer {
    pub original_rows: usize,
    pub block_rows: usize,
    pub descriptors: bool,
    pub concurrent: bool,
    pub fused_fc1: bool,
    pub prefix_admitted: bool,
    pub ids: Buffer,
    pub schedule: Buffer,
    pub projections: [Projection; 2],
}

pub(super) struct Replay {
    layer: usize,
    warmups: usize,
    samples: usize,
    weight_sets: usize,
    armed: bool,
    captured: RefCell<Option<Layer>>,
    shader_hashes: HashMap<String, String>,
}

impl Replay {
    pub(super) fn parse(args: impl Iterator<Item = OsString>) -> Result<Self> {
        let args: Vec<_> = args.collect();
        let [layer, warmups, samples, weight_sets] = args.as_slice() else {
            anyhow::bail!("expected --expert-replay LAYER WARMUP_PAIRS SAMPLE_PAIRS WEIGHT_SETS");
        };
        let parse = |value: &OsString, field| -> Result<usize> {
            value
                .to_str()
                .with_context(|| format!("invalid {field}"))?
                .parse()
                .with_context(|| format!("invalid {field}"))
        };
        let layer = parse(layer, "expert layer")?;
        let warmups = parse(warmups, "warmup pairs")?;
        let samples = parse(samples, "sample pairs")?;
        let weight_sets = parse(weight_sets, "weight sets")?;
        ensure!(
            samples > 0 && weight_sets >= 2,
            "need samples and at least two weight sets"
        );
        ensure!(
            warmups
                .checked_add(samples)
                .is_some_and(|pairs| pairs <= u32::MAX as usize / 4),
            "too many projection samples"
        );
        Ok(Self {
            layer,
            warmups,
            samples,
            weight_sets,
            armed: false,
            captured: RefCell::new(None),
            shader_hashes: HashMap::new(),
        })
    }

    pub(super) fn validate_layer(&self, blocks: &[u8]) -> Result<()> {
        ensure!(
            blocks.get(self.layer) == Some(&b'E'),
            "layer {} is not an expert block",
            self.layer
        );
        Ok(())
    }

    pub(super) fn arm(&mut self) {
        self.armed = true;
    }

    pub(super) fn active(&self, layer: usize) -> bool {
        self.armed && self.layer == layer
    }

    pub(super) fn record_source(&mut self, pipeline: &str, source: &str) {
        self.shader_hashes
            .insert(pipeline.into(), digest(source.as_bytes()));
    }

    pub(super) fn capture(&self, layer: Layer) {
        self.captured.replace(Some(layer));
    }

    pub(super) fn run(&self, engine: &Verifier, resident: bool, scored_rows: usize) -> Result<()> {
        let layer = self
            .captured
            .borrow_mut()
            .take()
            .context("expert layer was not captured")?;
        let geometry = layer.projections[0].geometry;
        let route_bytes = shared_bytes(&layer.ids, geometry.rows * 4)?;
        let mut histogram = [0; EXPERTS];
        for expert in words(route_bytes) {
            let count = histogram
                .get_mut(expert as usize)
                .context("invalid expert ID")?;
            *count += 1;
        }
        let schedule_words = if layer.descriptors {
            geometry.tile_slots()
        } else {
            EXPERTS
        };
        let schedule_bytes = shared_bytes(&layer.schedule, schedule_words * 4)?;
        let tiles = Tiles::from_routes(
            &histogram,
            geometry,
            layer.descriptors,
            words(schedule_bytes),
        )?;
        eprintln!(
            concat!(
                "{{\"event\":\"metal_expert_layer\",\"pid\":{},\"layer\":{},",
                "\"original_rows\":{},\"block_rows\":{},\"scored_rows\":{},\"routed_rows\":{},",
                "\"prefix_admitted\":{},\"concurrent\":{},\"fused_fc1\":{},\"descriptors\":{},",
                "\"histogram\":{:?},\"tile_live_rows\":{:?},\"active_experts\":{},",
                "\"live_tiles\":{},\"empty_tiles\":{},\"partial_tiles\":{},\"padded_tiles\":{},",
                "\"padded_rows\":{},\"direct_tiles\":{},\"staged_tiles\":{},",
                "\"route_ids_sha256\":{:?},\"schedule_sha256\":{:?}}}"
            ),
            std::process::id(),
            self.layer,
            layer.original_rows,
            layer.block_rows,
            scored_rows,
            geometry.rows,
            layer.prefix_admitted,
            layer.concurrent,
            layer.fused_fc1,
            layer.descriptors,
            histogram,
            tiles.live_rows,
            histogram.iter().filter(|&&count| count > 0).count(),
            tiles.live_rows.len() - tiles.empty,
            tiles.empty,
            tiles.partial,
            tiles.padded,
            tiles.padded_rows,
            tiles.direct,
            tiles.staged,
            digest(route_bytes),
            digest(schedule_bytes),
        );
        let mut run = 0;
        for projection in &layer.projections {
            self.run_projection(engine, &layer, projection, resident, &mut run)?;
        }
        Ok(())
    }

    fn run_projection(
        &self,
        engine: &Verifier,
        layer: &Layer,
        projection: &Projection,
        resident: bool,
        run: &mut u32,
    ) -> Result<()> {
        let geometry = projection.geometry;
        let input_width = if projection.name == "fc1" { 2688 } else { 1856 };
        let mut logical_input = Vec::new();
        let input = if let Some(offsets) = &projection.source_offsets {
            let source_rows = geometry.rows / 6;
            let stride = input_width * 2;
            let source = shared_bytes(&projection.input, source_rows * stride)?;
            let offsets = shared_bytes(offsets, geometry.rows * 4)?;
            logical_input.reserve_exact(geometry.rows * stride);
            for offset in words(offsets) {
                let start = offset as usize * 8;
                ensure!(start.is_multiple_of(stride), "unaligned mapped activation");
                let row = source
                    .get(start..start + stride)
                    .context("mapped activation lies outside the source rows")?;
                logical_input.extend_from_slice(row);
            }
            logical_input.as_slice()
        } else {
            shared_bytes(&projection.input, geometry.rows * input_width * 2)?
        };
        let output_bytes = geometry.rows * geometry.columns * 2;
        let expected = shared_bytes(&projection.output, output_bytes)?;
        let weight_bytes = projection.weights.each_ref().map(|buffer| buffer.length());
        let [matrix, scales, scale_data] = &projection.weights;
        let weight_contents = [
            shared_bytes(matrix, weight_bytes[0])?,
            shared_bytes(scales, weight_bytes[1])?,
            shared_bytes(scale_data, weight_bytes[2])?,
        ];
        let bytes_per_set: usize = weight_bytes.iter().sum();
        let extra_bytes = bytes_per_set
            .checked_mul(self.weight_sets - 1)
            .context("weight copy size overflow")?;
        let available = engine
            .device
            .recommendedMaxWorkingSetSize()
            .saturating_sub(engine.device.currentAllocatedSize() as u64);
        ensure!(
            extra_bytes as u64 <= available,
            "weight copies exceed the recommended Metal working set"
        );
        let mut sets = vec![projection.weights.clone()];
        for _ in 1..self.weight_sets {
            sets.push([
                engine.buffer(weight_contents[0])?,
                engine.buffer(weight_contents[1])?,
                engine.buffer(weight_contents[2])?,
            ]);
        }
        let mut ranges = sets
            .iter()
            .flatten()
            .map(|buffer| {
                let start = buffer.gpuAddress();
                let end = start
                    .checked_add(buffer.length() as u64)
                    .context("GPU weight address overflow")?;
                Ok((start, end))
            })
            .collect::<Result<Vec<_>>>()?;
        ranges.sort_unstable();
        ensure!(
            ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0),
            "GPU weight copies overlap"
        );
        let _copy_residency = resident
            .then(|| {
                // The normal weight set already covers the original packed
                // matrix, group scales, and scalar factors. The derived LUT
                // is separate, so attach it alongside all duplicate operands.
                resident::Weights::attach_scoped(
                    &engine.device,
                    &engine.queue,
                    sets[1..]
                        .iter()
                        .flatten()
                        .chain(projection.scale_table.then_some(&sets[0][2])),
                )
            })
            .transpose()?;
        let output = engine.scratch(output_bytes)?;
        let grid = geometry.grid();
        let group = geometry.group();
        let source_hash = &self.shader_hashes[projection.pipeline];
        eprintln!(
            concat!(
                "{{\"event\":\"metal_expert_geometry\",\"pid\":{},\"layer\":{},\"projection\":{:?},",
                "\"pipeline\":{:?},\"shader_sha256\":{:?},\"input_width\":{},\"output_width\":{},",
                "\"grid\":[{},{},{}],\"threadgroup\":[{},{},{}],",
                "\"mapped_input\":{},\"scale_table\":{},\"resident\":{},\"weight_sets\":{},\"weight_bytes\":{:?},",
                "\"weight_sha256\":{:?},\"bytes_per_weight_set\":{},\"preallocated_copy_bytes\":{},",
                "\"input_sha256\":{:?},\"reference_output_sha256\":{:?}}}"
            ),
            std::process::id(),
            self.layer,
            projection.name,
            projection.pipeline,
            source_hash,
            input_width,
            geometry.columns,
            grid.width,
            grid.height,
            grid.depth,
            group.width,
            group.height,
            group.depth,
            projection.source_offsets.is_some(),
            projection.scale_table,
            resident,
            self.weight_sets,
            weight_bytes,
            weight_contents.map(digest),
            bytes_per_set,
            extra_bytes,
            digest(input),
            digest(expected),
        );

        let dispatch = |set: &[Buffer; 3], label: Option<&NSString>| -> Result<_> {
            let (_, submission) = engine.submit_labeled(layer.concurrent, label, |encoder| {
                engine.run_expert_projection(
                    encoder,
                    projection.pipeline,
                    [
                        &projection.input,
                        &set[0],
                        &set[1],
                        &set[2],
                        &layer.schedule,
                        &output,
                    ],
                    projection.source_offsets.as_ref(),
                    geometry,
                );
                Ok(())
            })?;
            submission.command.waitUntilCompleted();
            submission.check()?;
            Ok(submission.command)
        };

        for pair in 0..self.warmups + self.samples {
            let arms = if pair % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let warmup = pair < self.warmups;
            let weight_set = pair % sets.len();
            for rotating in arms {
                // Give both arms the same kernel history. Only the rotating
                // arm changes weight addresses in the conditioning dispatches.
                for offset in 1..sets.len() {
                    let index = if rotating {
                        (weight_set + offset) % sets.len()
                    } else {
                        weight_set
                    };
                    dispatch(&sets[index], None)?;
                }
                let label = format!(
                    "nemo.expert layer={} projection={} run={}",
                    self.layer, projection.name, run
                );
                let command = dispatch(&sets[weight_set], Some(&NSString::from_str(&label)))?;
                let start = command.GPUStartTime();
                let end = command.GPUEndTime();
                ensure!(
                    start.is_finite() && end.is_finite() && start > 0.0 && end > start,
                    "invalid GPU timestamps for {label}"
                );
                ensure!(
                    shared_bytes(&output, output_bytes)? == expected,
                    "BF16 projection output differs from the captured boundary for {label}"
                );
                let arm = if rotating { "rotating" } else { "reused" };
                eprintln!(
                    concat!(
                        "{{\"event\":\"metal_expert_projection\",\"label\":{:?},\"pid\":{},",
                        "\"layer\":{},\"projection\":{:?},\"run\":{},\"pair\":{},\"arm\":{:?},",
                        "\"warmup\":{},\"weight_set\":{},\"conditioning_dispatches\":{},",
                        "\"gpu_start_s\":{:.12},\"gpu_end_s\":{:.12},\"gpu_ms\":{:.9},\"bf16_exact\":true}}"
                    ),
                    label,
                    std::process::id(),
                    self.layer,
                    projection.name,
                    run,
                    pair,
                    arm,
                    warmup,
                    weight_set,
                    sets.len() - 1,
                    start,
                    end,
                    (end - start) * 1000.0,
                );
                *run += 1;
            }
        }
        Ok(())
    }
}

struct Tiles {
    live_rows: Vec<usize>,
    empty: usize,
    partial: usize,
    padded: usize,
    padded_rows: usize,
    direct: usize,
    staged: usize,
}

impl Tiles {
    fn from_routes(
        histogram: &[usize; EXPERTS],
        geometry: Geometry,
        descriptors: bool,
        schedule: impl Iterator<Item = u32>,
    ) -> Result<Self> {
        let mut counts = vec![0; geometry.tile_slots()];
        let mut expected = vec![0; if descriptors { counts.len() } else { EXPERTS }];
        let mut first = 0;
        let mut dense_slot = 0;
        for (expert, &rows) in histogram.iter().enumerate() {
            if !descriptors {
                expected[expert] = first as u32;
            }
            for tile in 0..rows.div_ceil(ROWS_PER_TILE) {
                let local = tile * ROWS_PER_TILE;
                let count = (rows - local).min(ROWS_PER_TILE);
                let slot = if descriptors {
                    expert + first / ROWS_PER_TILE + tile
                } else {
                    dense_slot
                };
                let actual = counts
                    .get_mut(slot)
                    .context("expert tile lies outside the dispatch grid")?;
                ensure!(*actual == 0, "expert tiles share a dispatch slot");
                *actual = count;
                if descriptors {
                    expected[slot] =
                        (first + local) as u32 | ((expert as u32) << 12) | ((count as u32) << 19);
                }
                dense_slot += 1;
            }
            first += rows;
        }
        ensure!(
            first == geometry.rows,
            "expert histogram differs from routed rows"
        );
        ensure!(
            schedule.eq(expected),
            "captured routing schedule disagrees with the expert histogram"
        );
        Ok(Self {
            empty: counts.iter().filter(|&&n| n == 0).count(),
            partial: counts
                .iter()
                .filter(|&&n| (1..ROWS_PER_TILE).contains(&n))
                .count(),
            padded: counts
                .iter()
                .filter(|&&n| n % ROWS_PER_MATH_TILE != 0)
                .count(),
            padded_rows: counts
                .iter()
                .map(|&n| n.next_multiple_of(ROWS_PER_MATH_TILE) - n)
                .sum(),
            direct: counts
                .iter()
                .filter(|&&n| (1..=ROWS_PER_MATH_TILE).contains(&n))
                .count(),
            staged: counts.iter().filter(|&&n| n > ROWS_PER_MATH_TILE).count(),
            live_rows: counts,
        })
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
}

fn shared_bytes(buffer: &Buffer, length: usize) -> Result<&[u8]> {
    ensure!(
        length <= buffer.length(),
        "projection buffer is shorter than its logical size"
    );
    ensure!(
        buffer.storageMode() == MTLStorageMode::Shared,
        "projection buffer is not shared"
    );
    // Callers only read complete GPU results, and the retained Metal buffer
    // keeps its mapped storage alive for the duration of the borrowed slice.
    Ok(unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), length) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_sparse_descriptors_and_counts_padding() {
        let geometry = Geometry {
            rows: 65,
            columns: 1856,
        };
        let mut histogram = [0; EXPERTS];
        histogram[..3].copy_from_slice(&[36, 28, 1]);
        let mut schedule = vec![0; geometry.tile_slots()];
        schedule[0] = 32 << 19;
        schedule[1] = 32 | (4 << 19);
        schedule[2] = 36 | (1 << 12) | (28 << 19);
        schedule[4] = 64 | (2 << 12) | (1 << 19);
        let tiles =
            Tiles::from_routes(&histogram, geometry, true, schedule.iter().copied()).unwrap();
        assert_eq!(&tiles.live_rows[..5], &[32, 4, 28, 0, 1]);
        assert_eq!(
            (tiles.empty, tiles.partial, tiles.padded, tiles.padded_rows),
            (61, 3, 3, 31)
        );
        assert_eq!((tiles.direct, tiles.staged), (2, 2));
        schedule[3] = 16 << 19;
        assert!(Tiles::from_routes(&histogram, geometry, true, schedule.into_iter()).is_err());
    }

    #[test]
    fn checks_dense_expert_offsets() {
        let geometry = Geometry {
            rows: 33,
            columns: 2688,
        };
        let mut histogram = [0; EXPERTS];
        histogram[1] = 33;
        let mut schedule = [33; EXPERTS];
        schedule[0] = 0;
        schedule[1] = 0;
        let tiles = Tiles::from_routes(&histogram, geometry, false, schedule.into_iter()).unwrap();
        assert_eq!(&tiles.live_rows[..3], &[32, 1, 0]);
        assert_eq!((tiles.empty, tiles.padded_rows), (31, 15));
    }
}
