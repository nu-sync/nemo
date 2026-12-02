//! Shape-checked immutable first-56-row continuation state.
use crate::continuation::{Buffer, Cache, Layer, Verifier, Window, mlx_dense, size};
use anyhow::{Context, Result, ensure};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
};

pub(crate) const ROWS: usize = 56;
pub(crate) const BYTES: usize = ROWS * 2688 * 2;
const KV_BYTES: usize = ROWS * 256 * 2;
const STATE_BYTES: usize = 64 * 64 * 128 * 4;

pub(crate) enum Boundary {
    Mamba { state: Buffer, history: Buffer },
    Attention { keys: Buffer, values: Buffer },
    Expert,
}

pub(crate) struct Plan {
    pub layers: Vec<Boundary>,
    pub normalized: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Signature {
    split_k: [usize; 5],
    attention_keys_aligned: bool,
}

impl Signature {
    fn for_rows(rows: usize) -> Option<Self> {
        // The full pass and resumed suffix use the regular unaligned query
        // variants. Shared and attention projections retain original splits.
        if !(129..=336).contains(&rows)
            || rows.is_multiple_of(64)
            || (rows - ROWS).is_multiple_of(64)
        {
            return None;
        }
        Some(Self {
            split_k: [
                (2688, 4096),
                (2688, 256),
                (4096, 2688),
                (2688, 3712),
                (3712, 2688),
            ]
            .map(|(k, n)| mlx_dense::quantized_split_k(rows, k, n)),
            attention_keys_aligned: rows.is_multiple_of(32),
        })
    }
}

fn geometry_shapes() -> BTreeMap<Signature, Vec<usize>> {
    let mut classes = BTreeMap::<Signature, Vec<usize>>::new();
    for rows in 129..=336 {
        if let Some(signature) = Signature::for_rows(rows) {
            classes.entry(signature).or_default().push(rows);
        }
    }
    classes
}

pub(crate) struct Bank {
    embeddings: Vec<u8>,
    shapes: HashMap<usize, usize>,
    signatures: HashMap<Signature, usize>,
    unique: Vec<Plan>,
}

fn bytes(buffer: &Buffer, length: usize) -> &[u8] {
    assert!(length <= buffer.length());
    // The owned Metal buffers have completed and remain immutable during this borrow.
    unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr().cast(), length) }
}

impl Plan {
    fn prepare(engine: &Verifier, embeddings: &[u8], rows: usize) -> Result<Self> {
        let mut payload = vec![0; rows * 2688 * 2];
        payload[..BYTES].copy_from_slice(embeddings);
        let mut cache = Cache::new(&engine.blocks);
        cache.advance(0, rows)?;
        let (_, normalized) =
            engine.forward(&payload, rows, 1, Some(&mut cache), Window::default(), None)?;
        let normalized = bytes(&normalized, BYTES).to_vec();

        let (layers, submission) = engine.submit(|e| {
            cache
                .layers
                .into_iter()
                .enumerate()
                .map(|(index, layer)| {
                    Ok(match layer {
                        Layer::Mamba(Some(mamba)) => {
                            let dummy = &engine.weights["one"];
                            let state = engine.scratch(STATE_BYTES)?;
                            engine.run(
                                e,
                                "scan",
                                &[
                                    &mamba.convolution,
                                    &mamba.scan_parameters,
                                    &engine.weights[&format!("{index}.skip")],
                                    dummy,
                                    dummy,
                                    &state,
                                ],
                                &[ROWS as u32, 0, 0, 1],
                                size(32, 64, 64),
                                size(32, 8, 1),
                            );
                            let history = engine.scratch(3 * 6144 * 2)?;
                            engine.run(
                                e,
                                "keep_history",
                                &[&mamba.history, &mamba.projection, &history],
                                &[ROWS as u32],
                                size(6144, 3, 1),
                                size(64, 1, 1),
                            );
                            Boundary::Mamba { state, history }
                        }
                        Layer::Attention(Some((keys, values))) => {
                            let copy = |input: &Buffer| -> Result<Buffer> {
                                let prefix = engine.scratch(KV_BYTES)?;
                                engine.run(
                                    e,
                                    "copy_tail",
                                    &[input, &prefix],
                                    &[],
                                    size(KV_BYTES / 2, 1, 1),
                                    size(64, 1, 1),
                                );
                                Ok(prefix)
                            };
                            Boundary::Attention {
                                keys: copy(&keys)?,
                                values: copy(&values)?,
                            }
                        }
                        Layer::Expert => Boundary::Expert,
                        _ => anyhow::bail!("missing prepared prefix layer {index}"),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })?;
        submission.command.waitUntilCompleted();
        submission.check()?;
        Ok(Self { layers, normalized })
    }

    fn matches_exactly(&self, other: &Self) -> bool {
        self.normalized == other.normalized
            && self
                .layers
                .iter()
                .zip(&other.layers)
                .all(|(a, b)| match (a, b) {
                    (
                        Boundary::Mamba {
                            state: a,
                            history: ah,
                        },
                        Boundary::Mamba {
                            state: b,
                            history: bh,
                        },
                    ) => {
                        bytes(a, STATE_BYTES) == bytes(b, STATE_BYTES)
                            && bytes(ah, ah.length()) == bytes(bh, bh.length())
                    }
                    (
                        Boundary::Attention {
                            keys: a,
                            values: av,
                        },
                        Boundary::Attention {
                            keys: b,
                            values: bv,
                        },
                    ) => {
                        bytes(a, KV_BYTES) == bytes(b, KV_BYTES)
                            && bytes(av, KV_BYTES) == bytes(bv, KV_BYTES)
                    }
                    (Boundary::Expert, Boundary::Expert) => true,
                    _ => false,
                })
    }
}

impl Bank {
    pub(crate) fn load(engine: &Verifier) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("NEMO_RUST_VERIFIER_PREPARED_PREFIX") else {
            return Ok(None);
        };
        ensure!(
            engine.cached_ssd.repair_only(),
            "prepared prefix expects repair-only MLX bridge"
        );
        let embeddings = fs::read(path).context("prepared-prefix embeddings")?;
        ensure!(embeddings.len() == BYTES, "invalid prepared prefix shape");
        let mut bank = Self {
            embeddings,
            shapes: HashMap::new(),
            signatures: HashMap::new(),
            unique: Vec::new(),
        };
        let geometry = std::env::var_os("NEMO_RUST_VERIFIER_PREPARED_GEOMETRY")
            .is_some_and(|flag| flag == "1");
        if geometry {
            ensure!(
                std::env::var_os("NEMO_RUST_VERIFIER_PREPARED_ROWS").is_none(),
                "choose geometry or explicit lengths for prepared prefix"
            );
            let classes = geometry_shapes();
            for (&signature, rows) in &classes {
                let representative = rows[rows.len() / 2];
                let index = bank.prepare(engine, representative)?;
                bank.signatures.insert(signature, index);
                eprintln!(
                    "[nvr3-prefix] representative={representative} class_shapes={} bank={index}",
                    rows.len()
                );
            }
            if std::env::var_os("NEMO_PREFILL_VERIFY_GEOMETRY").is_some_and(|flag| flag == "1") {
                let mut verified = 0;
                for (signature, rows) in classes {
                    let expect = &bank.unique[bank.signatures[&signature]];
                    for rows in rows {
                        let candidate = Plan::prepare(engine, &bank.embeddings, rows)?;
                        ensure!(
                            expect.matches_exactly(&candidate),
                            "prepared geometry mismatch for rows={rows} signature={signature:?}"
                        );
                        verified += 1;
                    }
                }
                eprintln!("[nvr3-prefix] verified all {verified} geometry shapes");
            }
        } else {
            let shapes = std::env::var("NEMO_RUST_VERIFIER_PREPARED_ROWS")
                .context("prepared prefix requires original scoring lengths")?;
            let shapes = shapes
                .split(',')
                .map(str::parse::<usize>)
                .collect::<Result<BTreeSet<_>, _>>()?;
            for rows in shapes {
                ensure!(
                    (129..=512).contains(&rows)
                        && !rows.is_multiple_of(64)
                        && !(rows - ROWS).is_multiple_of(64),
                    "unsupported prepared-prefix dispatch length {rows}"
                );
                let index = bank.prepare(engine, rows)?;
                bank.shapes.insert(rows, index);
            }
        }
        eprintln!(
            "[nvr3-prefix] prepared shapes={} signatures={} exact_banks={}",
            bank.shapes.len(),
            bank.signatures.len(),
            bank.unique.len()
        );
        Ok(Some(bank))
    }

    fn prepare(&mut self, engine: &Verifier, rows: usize) -> Result<usize> {
        let prepared = Plan::prepare(engine, &self.embeddings, rows)?;
        let index = self
            .unique
            .iter()
            .position(|plan| plan.matches_exactly(&prepared));
        Ok(index.unwrap_or_else(|| {
            let index = self.unique.len();
            self.unique.push(prepared);
            index
        }))
    }

    pub(crate) fn lookup(&self, embeddings: &[u8], rows: usize, heads: usize) -> Option<&Plan> {
        if rows < ROWS + heads || !embeddings.starts_with(&self.embeddings) {
            return None;
        }
        self.shapes
            .get(&rows)
            .or_else(|| self.signatures.get(&Signature::for_rows(rows)?))
            .map(|&index| &self.unique[index])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_classes_cover_the_pinned_range_without_replay_lengths() {
        let classes = geometry_shapes();
        assert_eq!(classes.len(), 6);
        assert_eq!(classes.values().map(Vec::len).sum::<usize>(), 202);
        let held = Signature::for_rows(161).unwrap();
        let lengths = &classes[&held];
        assert_ne!(lengths[lengths.len() / 2], 161);
        assert_eq!(Signature::for_rows(261), Some(held));
        assert_ne!(Signature::for_rows(153), Some(held));
        assert_ne!(Signature::for_rows(160), Signature::for_rows(158));
        assert!(Signature::for_rows(184).is_none());
        assert!(Signature::for_rows(192).is_none());
        assert!(Signature::for_rows(337).is_none());
    }

    #[test]
    fn exact_shape_and_prefix_bytes_are_required_for_admission() {
        let bank = Bank {
            embeddings: vec![0; BYTES],
            shapes: HashMap::from([(160, 0)]),
            signatures: HashMap::new(),
            unique: vec![Plan {
                layers: Vec::new(),
                normalized: Vec::new(),
            }],
        };
        let mut input = vec![0; 160 * 2688 * 2];
        input[BYTES] = 1;
        assert!(bank.lookup(&input, 160, 19).is_some());
        assert!(bank.lookup(&input, 160, 105).is_none());
        assert!(bank.lookup(&input, 161, 19).is_none());
        input[BYTES - 1] = 1;
        assert!(bank.lookup(&input, 160, 19).is_none());
    }

    #[test]
    fn seeded_cache_uses_absolute_context_and_rewinds_only_the_initial_batch() {
        let mut cache = Cache::new(&[]);
        cache.seed_prefix(ROWS);
        let initial = cache.advance(ROWS, 231 - ROWS).unwrap();
        assert!(!initial.rewind_native_prefill);
        let repair = cache.advance(200, 9).unwrap();
        assert!(repair.rewind_native_prefill && repair.rejected);
        assert_eq!(repair.keep, 200 - ROWS);
        let second = cache.advance(202, 9).unwrap();
        assert!(!second.rewind_native_prefill && second.rejected);
        assert_eq!(second.keep, 2);

        let mut cache = Cache::new(&[]);
        cache.seed_prefix(ROWS);
        cache.advance(ROWS, 197 - ROWS).unwrap();
        let full_accept = cache.advance(197, 3).unwrap();
        assert!(!full_accept.rejected);
        assert_eq!(full_accept.keep, 197 - ROWS);
    }
}
