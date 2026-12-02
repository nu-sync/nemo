//! Optional immutable fixed-prompt state, built with the native verifier.
use anyhow::{Context, Result, ensure};
use objc2_metal::MTLCommandBuffer;
use std::{
    collections::{BTreeSet, HashMap, hash_map::Entry},
    fs,
};

use crate::terminal::{Buffer, Cache, Layer, Verifier, Window, mlx_dense, size};

pub(crate) const ROWS: usize = 56;
const BYTES: usize = ROWS * 2688 * 2;

pub(crate) enum Boundary {
    Mamba { state: Buffer, history: Buffer },
    Attention { keys: Buffer, values: Buffer },
    Expert,
}

pub(crate) struct Bank {
    embeddings: Vec<u8>,
    shapes: HashMap<usize, usize>,
    boundaries: Vec<Vec<Boundary>>,
}

fn packed_plan(rows: usize) -> [usize; 5] {
    // Query, key/value, output, and the two shared expert projections.
    [
        (2688, 4096),
        (2688, 256),
        (4096, 2688),
        (2688, 3712),
        (3712, 2688),
    ]
    .map(|(inputs, outputs)| mlx_dense::quantized_split_k(rows, inputs, outputs))
}

impl Bank {
    pub fn load(engine: &Verifier) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("NEMO_RUST_VERIFIER_PREFIX_EMBEDDINGS") else {
            return Ok(None);
        };
        ensure!(
            engine.packed_attention,
            "fixed prompt requires the packed attention sidecar"
        );
        let embeddings = fs::read(path).context("fixed prompt embeddings")?;
        ensure!(embeddings.len() == BYTES, "invalid fixed prompt shape");
        let shapes = std::env::var("NEMO_RUST_VERIFIER_PREFIX_ROWS")
            .context("fixed prompt requires its original scoring shapes")?;
        let rows = shapes
            .split(',')
            .map(|shape| {
                shape
                    .parse::<usize>()
                    .context("invalid fixed prompt scoring shape")
            })
            .collect::<Result<BTreeSet<_>>>()?;
        for &rows in &rows {
            // Keep both the full pass and suffix on the unaligned regular BF16 path.
            ensure!(
                (129..=512).contains(&rows)
                    && !rows.is_multiple_of(64)
                    && !(rows - ROWS).is_multiple_of(64),
                "unsupported fixed prompt scoring shape: {rows}"
            );
        }
        let mut bank = Self {
            embeddings,
            shapes: HashMap::new(),
            boundaries: Vec::new(),
        };
        let mut plans = HashMap::new();
        for rows in rows {
            let index = match plans.entry(packed_plan(rows)) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let boundaries = Self::prepare(engine, &bank.embeddings, rows)?;
                    let index = bank.boundaries.len();
                    bank.boundaries.push(boundaries);
                    *entry.insert(index)
                }
            };
            bank.shapes.insert(rows, index);
        }
        eprintln!(
            "[nvr-prefix] prepared {} scoring shapes in {} banks",
            bank.shapes.len(),
            bank.boundaries.len()
        );
        Ok(Some(bank))
    }

    pub fn lookup(&self, embeddings: &[u8], rows: usize, heads: usize) -> Option<&[Boundary]> {
        if rows >= ROWS + heads && embeddings.starts_with(&self.embeddings) {
            return self
                .shapes
                .get(&rows)
                .map(|&index| self.boundaries[index].as_slice());
        }
        None
    }

    pub(crate) fn largest(&self) -> Option<(usize, &[Boundary])> {
        let (&rows, &index) = self.shapes.iter().max_by_key(|entry| *entry.0)?;
        Some((rows, self.boundaries[index].as_slice()))
    }

    fn prepare(engine: &Verifier, embeddings: &[u8], rows: usize) -> Result<Vec<Boundary>> {
        // The padded suffix fixes the same dispatch geometry as the real input.
        // Causal processing leaves the first 56 rows independent of its contents.
        let mut inputs = vec![0; rows * 2688 * 2];
        inputs[..BYTES].copy_from_slice(embeddings);
        let mut cache = Cache::new(&engine.blocks);
        cache.advance(0, rows)?;
        engine.forward(&inputs, rows, 1, Some(&mut cache), Window::default(), None)?;
        let (boundaries, submission) = engine.submit(false, |e| {
            cache
                .layers
                .into_iter()
                .map(|layer| {
                    Ok(match layer {
                        Layer::Mamba(Some(mamba)) => {
                            let dummy = &engine.weights["one"];
                            let state = engine.scratch(64 * 64 * 128 * 4)?;
                            engine.run(
                                e,
                                "scan",
                                (
                                    &[
                                        &mamba.convolution,
                                        &mamba.scan_parameters,
                                        dummy,
                                        dummy,
                                        dummy,
                                        &state,
                                    ],
                                    &[5],
                                ),
                                &[ROWS as u32, 0, 0, 1, mamba.convolution_rows],
                                size(32, 64, 64),
                                size(32, 8, 1),
                            );
                            let history = engine.scratch(3 * 6144 * 2)?;
                            engine.run(
                                e,
                                "keep_history",
                                (&[&mamba.history, &mamba.projection, &history], &[2]),
                                &[ROWS as u32],
                                size(6144, 3, 1),
                                size(64, 1, 1),
                            );
                            Boundary::Mamba { state, history }
                        }
                        Layer::Attention(Some((keys, values))) => {
                            Boundary::Attention { keys, values }
                        }
                        Layer::Expert => Boundary::Expert,
                        _ => anyhow::bail!("missing fixed prompt layer state"),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })?;
        submission.command.waitUntilCompleted();
        submission.check()?;
        Ok(boundaries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_shapes_use_three_distinct_packed_plans() {
        let middle = packed_plan(176);
        for rows in [196, 197, 199, 222, 229, 231, 261] {
            assert_eq!(packed_plan(rows), middle);
        }
        assert_ne!(packed_plan(160), middle);
        assert_ne!(packed_plan(289), middle);
        assert_ne!(packed_plan(160), packed_plan(289));
    }

    #[test]
    fn reuse_requires_matching_bytes_shape_and_scorable_suffix() {
        let bank = Bank {
            embeddings: vec![0; BYTES],
            shapes: HashMap::from([(160, 0), (176, 1)]),
            boundaries: vec![Vec::new(), Vec::new()],
        };
        let mut input = vec![0; 160 * 2688 * 2];
        input[BYTES] = 1;
        assert!(bank.lookup(&input, 160, 19).is_some());
        assert_eq!(packed_plan(176), packed_plan(199));
        assert!(bank.lookup(&input, 199, 19).is_none());
        assert!(bank.lookup(&input, 160, 105).is_none());
        input[BYTES - 1] = 1;
        assert!(bank.lookup(&input, 160, 19).is_none());
    }
}
