//! Personal vocabulary: exact greedy-compatible subword trie logit biasing.
//!
//! Mirrors `engine/nemo_engine/vocabulary.py`:
//! - Reads terms from `NEMO_VOCABULARY_PATH`, else `<NEMO_DATA_DIR>/vocabulary.txt`,
//!   else `~/Library/Application Support/Nemo/vocabulary.txt`.
//! - Zero-cost `None` bypass (single `stat`) when the file is missing, empty, oversized,
//!   or `NEMO_VOCABULARY_BIAS <= 0`.
//! - Hot-reloads automatically when `(path, mtime, size, weight)` changes.
//! - Builds an Aho-Corasick automaton over subword token IDs (including glued `"x."`
//!   variants) with precomputed per-state reward token slices for O(1) lookup.

use crate::tokenizer::CohereTokenizer;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DEFAULT_WEIGHT: f32 = 2.5;
pub const MAX_WEIGHT: f32 = 12.0;
pub const MAX_ENTRIES: usize = 500;
pub const MAX_ENTRY_CHARS: usize = 120;
pub const MAX_ENTRY_TOKENS: usize = 32;
pub const MAX_FILE_BYTES: usize = 256 * 1024;
pub const MAX_STATES: usize = 40_000;

const ENV_PATH: &str = "NEMO_VOCABULARY_PATH";
const ENV_DATA_DIR: &str = "NEMO_DATA_DIR";
const ENV_WEIGHT: &str = "NEMO_VOCABULARY_BIAS";
const FILE_NAME: &str = "vocabulary.txt";
const PROBE_PREFIX: &str = "x.";

fn expand_tilde(path: &str) -> PathBuf {
    if path == "~"
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home);
    }
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

/// Resolve where the personal vocabulary file lives (it need not exist).
pub fn vocabulary_path() -> PathBuf {
    if let Ok(explicit) = std::env::var(ENV_PATH) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return expand_tilde(trimmed);
        }
    }
    if let Ok(data_dir) = std::env::var(ENV_DATA_DIR) {
        let trimmed = data_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(FILE_NAME);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("Nemo")
        .join(FILE_NAME)
}

/// Per-step logit bonus (`NEMO_VOCABULARY_BIAS`); `0` switches biasing off.
pub fn resolve_weight() -> f32 {
    let Ok(raw) = std::env::var(ENV_WEIGHT) else {
        return DEFAULT_WEIGHT;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_WEIGHT;
    }
    match trimmed.parse::<f32>() {
        Ok(v) if v.is_finite() => v.clamp(0.0, MAX_WEIGHT),
        _ => DEFAULT_WEIGHT,
    }
}

/// Parse one term or phrase per line; blank lines, `#` comments, `<|` control tags,
/// duplicates, and overly long entries are ignored.
pub fn parse_entries(text: &str) -> Vec<String> {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    for line in text.lines() {
        let term: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if term.is_empty()
            || term.starts_with('#')
            || term.chars().count() > MAX_ENTRY_CHARS
            || term.contains("<|")
        {
            continue;
        }
        if seen.insert(term.clone()) {
            entries.push(term);
            if entries.len() >= MAX_ENTRIES {
                break;
            }
        }
    }
    entries
}

fn token_variants(term: &str, tokenizer: &CohereTokenizer) -> Vec<Vec<u32>> {
    let ids = tokenizer.encode(term);
    if ids.is_empty() || ids.len() > MAX_ENTRY_TOKENS {
        return Vec::new();
    }
    let mut variants = vec![ids.clone()];

    // Recover glued spelling (without leading `▁`) by encoding behind `"x."`.
    let base = tokenizer.encode(PROBE_PREFIX);
    if !base.is_empty() {
        let probed = tokenizer.encode(&format!("{PROBE_PREFIX}{term}"));
        if probed.starts_with(&base) {
            let glued = probed[base.len()..].to_vec();
            if !glued.is_empty() && glued != ids && glued.len() <= MAX_ENTRY_TOKENS {
                variants.push(glued);
            }
        }
    }
    variants
}

/// Aho-Corasick automaton over subword token IDs with a constant per-step logit bonus.
#[derive(Debug, Clone)]
pub struct VocabularyBias {
    weight: f32,
    entries: usize,
    children: Vec<HashMap<u32, usize>>,
    fail: Vec<usize>,
    /// Deduplicated sorted reward ID sets; `reward_index[state]` indexes into `reward_sets`.
    reward_sets: Vec<Vec<u32>>,
    reward_index: Vec<usize>,
}

impl VocabularyBias {
    pub fn new(sequences: &[Vec<u32>], weight: f32, entries: usize) -> Self {
        let mut children: Vec<HashMap<u32, usize>> = vec![HashMap::new()];
        for seq in sequences {
            let mut node = 0usize;
            for &tok in seq {
                if let Some(&nxt) = children[node].get(&tok) {
                    node = nxt;
                } else {
                    if children.len() >= MAX_STATES {
                        break;
                    }
                    let nxt = children.len();
                    children.push(HashMap::new());
                    children[node].insert(tok, nxt);
                    node = nxt;
                }
            }
        }

        let n_states = children.len();
        let mut fail = vec![0usize; n_states];
        let mut queue = VecDeque::new();
        let mut bfs_order = Vec::with_capacity(n_states);
        bfs_order.push(0usize);

        let mut root_children: Vec<usize> = children[0].values().copied().collect();
        root_children.sort_unstable();
        for child in root_children {
            queue.push_back(child);
        }

        while let Some(node) = queue.pop_front() {
            bfs_order.push(node);
            let mut edges: Vec<(u32, usize)> =
                children[node].iter().map(|(&t, &c)| (t, c)).collect();
            edges.sort_unstable_by_key(|&(t, _)| t);
            for (tok, child) in edges {
                let mut f = fail[node];
                while f != 0 && !children[f].contains_key(&tok) {
                    f = fail[f];
                }
                let target = children[f].get(&tok).copied().unwrap_or(0);
                fail[child] = if target == child { 0 } else { target };
                queue.push_back(child);
            }
        }

        // Precompute sorted unique reward token IDs for every state in BFS order.
        // States with no outgoing edges share their failure state's reward slice.
        let mut reward_sets: Vec<Vec<u32>> = Vec::new();
        let mut reward_index = vec![0usize; n_states];

        let mut root_rewards: Vec<u32> = children[0].keys().copied().collect();
        root_rewards.sort_unstable();
        reward_sets.push(root_rewards);
        reward_index[0] = 0;

        for &node in bfs_order.iter().skip(1) {
            let fail_idx = reward_index[fail[node]];
            if children[node].is_empty() {
                reward_index[node] = fail_idx;
            } else {
                let fail_ids = &reward_sets[fail_idx];
                let mut merged = Vec::with_capacity(fail_ids.len() + children[node].len());
                merged.extend_from_slice(fail_ids);
                merged.extend(children[node].keys().copied());
                merged.sort_unstable();
                merged.dedup();
                if merged == *fail_ids {
                    reward_index[node] = fail_idx;
                } else {
                    reward_index[node] = reward_sets.len();
                    reward_sets.push(merged);
                }
            }
        }

        Self {
            weight,
            entries,
            children,
            fail,
            reward_sets,
            reward_index,
        }
    }

    pub fn compile(entries: &[String], tokenizer: &CohereTokenizer, weight: f32) -> Option<Self> {
        let mut sequences = BTreeSet::new();
        for term in entries {
            for variant in token_variants(term, tokenizer) {
                sequences.insert(variant);
            }
        }
        if sequences.is_empty() {
            return None;
        }
        let seq_vec: Vec<Vec<u32>> = sequences.into_iter().collect();
        Some(Self::new(&seq_vec, weight, entries.len()))
    }

    #[inline]
    pub fn weight(&self) -> f32 {
        self.weight
    }

    #[inline]
    pub fn entries(&self) -> usize {
        self.entries
    }

    #[inline]
    pub fn n_states(&self) -> usize {
        self.children.len()
    }

    /// Next automaton state after emitting `tok` from `state` (longest suffix that is a term prefix).
    #[inline]
    pub fn step(&self, mut state: usize, tok: u32) -> usize {
        loop {
            if let Some(&nxt) = self.children[state].get(&tok) {
                return nxt;
            }
            if state == 0 {
                return 0;
            }
            state = self.fail[state];
        }
    }

    /// Automaton state after consuming all `tokens` starting from `state`.
    pub fn state_after(&self, tokens: &[u32], mut state: usize) -> usize {
        for &tok in tokens {
            state = self.step(state, tok);
        }
        state
    }

    /// `[s_0, ..., s_n]`: the state before predicting each position, and after the last.
    pub fn states_along(&self, tokens: &[u32], mut state: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(tokens.len() + 1);
        out.push(state);
        for &tok in tokens {
            state = self.step(state, tok);
            out.push(state);
        }
        out
    }

    /// Sorted unique token IDs that continue some listed term from `state`.
    #[inline]
    pub fn reward_ids(&self, state: usize) -> &[u32] {
        &self.reward_sets[self.reward_index[state]]
    }
}

#[derive(Clone, PartialEq)]
struct CacheKey {
    path: PathBuf,
    mtime_sec: i64,
    mtime_nsec: i64,
    size: u64,
    weight_bits: u32,
}

/// Hot-reloading vocabulary bias loader cached by `(path, mtime, size, weight)`.
#[derive(Default)]
pub struct VocabularyLoader {
    cached: Option<(CacheKey, Option<Arc<VocabularyBias>>)>,
}

impl VocabularyLoader {
    pub fn new() -> Self {
        Self { cached: None }
    }

    /// Return the active `VocabularyBias` for the environment-configured path and weight,
    /// or `None` when biasing is off (missing/empty/oversized file or `weight <= 0`).
    pub fn get(&mut self, tokenizer: &CohereTokenizer) -> Option<Arc<VocabularyBias>> {
        let path = vocabulary_path();
        let weight = resolve_weight();
        self.get_from_path(&path, weight, tokenizer)
    }

    /// Return the active `VocabularyBias` for an explicit `path` and `weight`, hot-reloading
    /// whenever the file's `(mtime, size)` or `weight` changes.
    pub fn get_from_path(
        &mut self,
        path: &Path,
        weight: f32,
        tokenizer: &CohereTokenizer,
    ) -> Option<Arc<VocabularyBias>> {
        if !weight.is_finite() || weight <= 0.0 {
            return None;
        }
        let weight = weight.min(MAX_WEIGHT);
        let meta = fs::metadata(path).ok()?;
        let size = meta.len();
        if size == 0 || size > MAX_FILE_BYTES as u64 {
            return None;
        }

        let key = CacheKey {
            path: path.to_path_buf(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            size,
            weight_bits: weight.to_bits(),
        };

        if let Some((ref prev_key, ref prev_bias)) = self.cached
            && *prev_key == key
        {
            return prev_bias.clone();
        }

        let bias = fs::read(path).ok().and_then(|bytes| {
            let truncated = &bytes[..bytes.len().min(MAX_FILE_BYTES)];
            let text = String::from_utf8_lossy(truncated);
            let entries = parse_entries(&text);
            if entries.is_empty() {
                None
            } else {
                VocabularyBias::compile(&entries, tokenizer, weight).map(Arc::new)
            }
        });

        self.cached = Some((key, bias.clone()));
        bias
    }

    pub fn clear_cache(&mut self) {
        self.cached = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> CohereTokenizer {
        CohereTokenizer::from_test_vocab(
            &[
                ("<unk>", 0),
                ("\u{2581}", 1),
                ("x", 2),
                (".", 3),
                ("F", 4),
                ("a", 5),
                ("s", 6),
                ("t", 7),
                ("K", 8),
                ("V", 9),
                ("\u{2581}x", 10),
                ("\u{2581}F", 11),
                ("as", 12),
                ("KV", 13),
                ("\u{2581}Fast", 14),
                ("Fast", 15),
            ],
            &[("\u{2581}", "x"), ("\u{2581}", "F"), ("a", "s"), ("K", "V")],
        )
    }

    #[test]
    fn parse_entries_filters_comments_blanks_dupes_and_tags() {
        let raw = "\n  # comment\n  Fast   KV \nFast KV\n<|clean|>\nNTM2\n";
        let entries = parse_entries(raw);
        assert_eq!(entries, vec!["Fast KV", "NTM2"]);

        let too_long = "a".repeat(MAX_ENTRY_CHARS + 1);
        assert!(parse_entries(&too_long).is_empty());
    }

    #[test]
    fn aho_corasick_transitions_failure_links_and_rewards() {
        // Sequences: [10, 20, 30] and [20, 40]
        let bias = VocabularyBias::new(&[vec![10, 20, 30], vec![20, 40]], 2.5, 2);
        assert_eq!(bias.weight(), 2.5);
        assert_eq!(bias.entries(), 2);
        assert_eq!(bias.reward_ids(0), &[10, 20]);

        // After [10]: can continue with 20, or start a new match at root (10, 20).
        let s1 = bias.step(0, 10);
        assert_eq!(bias.reward_ids(s1), &[10, 20]);

        // After [10, 20]: matches both [10, 20] -> 30 AND failure suffix [20] -> 40, plus root {10, 20}.
        let s2 = bias.step(s1, 20);
        assert_eq!(bias.reward_ids(s2), &[10, 20, 30, 40]);

        // Emitting 40 from s2 follows failure link [20] -> [20, 40] (leaf), whose reward is root {10, 20}.
        let s3 = bias.step(s2, 40);
        assert_eq!(bias.reward_ids(s3), &[10, 20]);

        // Unknown token resets to root.
        assert_eq!(bias.step(s2, 999), 0);

        // states_along & state_after match step-by-step.
        let along = bias.states_along(&[10, 20, 30], 0);
        assert_eq!(along.len(), 4);
        assert_eq!(along[0], 0);
        assert_eq!(along[1], s1);
        assert_eq!(along[2], s2);
        assert_eq!(along[3], bias.state_after(&[10, 20, 30], 0));
    }

    #[test]
    fn glued_variant_generated_via_probe_prefix() {
        let tok = test_tokenizer();
        // Standalone "FastKV" -> [11 ("▁F"), 12 ("as"), 7 ("t"), 13 ("KV")]
        // Probed "x.FastKV" -> [10 ("▁x"), 3 ("."), 4 ("F"), 12 ("as"), 7 ("t"), 13 ("KV")]
        // Base "x." -> [10, 3]
        // Glued variant -> [4 ("F"), 12 ("as"), 7 ("t"), 13 ("KV")]
        let variants = token_variants("FastKV", &tok);
        assert_eq!(variants.len(), 2);
        assert_eq!(variants[0], vec![11, 12, 7, 13]);
        assert_eq!(variants[1], vec![4, 12, 7, 13]);
    }

    #[test]
    fn loader_zero_cost_bypass_and_hot_reload() {
        let tok = test_tokenizer();
        let mut loader = VocabularyLoader::new();

        let tmp_dir =
            std::env::temp_dir().join(format!("nemo-metal-vocab-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp_dir);
        let vocab_file = tmp_dir.join("vocabulary.txt");
        let _ = fs::remove_file(&vocab_file);

        // Missing file -> None
        assert!(loader.get_from_path(&vocab_file, 2.5, &tok).is_none());

        // Empty file -> None
        fs::write(&vocab_file, "").unwrap();
        assert!(loader.get_from_path(&vocab_file, 2.5, &tok).is_none());

        // Weight <= 0 -> None
        fs::write(&vocab_file, "FastKV\n").unwrap();
        assert!(loader.get_from_path(&vocab_file, 0.0, &tok).is_none());
        assert!(loader.get_from_path(&vocab_file, -1.0, &tok).is_none());

        // Valid file -> compiled bias (cached on repeat call)
        let b1 = loader
            .get_from_path(&vocab_file, 2.5, &tok)
            .expect("should compile");
        assert_eq!(b1.entries(), 1);
        let b2 = loader
            .get_from_path(&vocab_file, 2.5, &tok)
            .expect("cache hit");
        assert!(Arc::ptr_eq(&b1, &b2));

        // Update file (different size) -> hot reload
        fs::write(&vocab_file, "FastKV\nKV\n").unwrap();
        let b3 = loader
            .get_from_path(&vocab_file, 2.5, &tok)
            .expect("should reload");
        assert!(!Arc::ptr_eq(&b1, &b3));
        assert_eq!(b3.entries(), 2);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
