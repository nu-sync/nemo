//! Zero-dependency Cohere Transcribe 2 tokenizer (`tokenizer.json`).
//!
//! Handles prompt construction for all 14 languages + `clean`/`verbatim` modes
//! and exact SentencePiece/BPE decoding (`Replace('▁',' ')`, `ByteFallback`,
//! `Fuse`, `Strip(' ', start=1)`).

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const DECODER_START_TOKEN_ID: u32 = 13764;
pub const EOS_TOKEN_ID: u32 = 3;

#[derive(Deserialize)]
struct RawTokenizer {
    added_tokens: Vec<AddedToken>,
    model: RawModel,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Pair(String, String),
    Line(String),
}

impl RawMerge {
    fn into_pair(self) -> Option<(String, String)> {
        match self {
            RawMerge::Pair(a, b) => Some((a, b)),
            RawMerge::Line(s) => {
                let (a, b) = s.split_once(' ')?;
                Some((a.to_owned(), b.to_owned()))
            }
        }
    }
}

#[derive(Deserialize)]
struct RawModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawMerge>,
    #[serde(default)]
    unk_token: Option<String>,
}

pub struct TokenizerEditTables {
    pub sent_end_ids: HashSet<u32>,
    pub punct_ids: HashSet<u32>,
    pub word_start_ids: HashSet<u32>,
    pub nontrivial_ids: HashSet<u32>,
    pub lower_to_cap: HashMap<u32, u32>,
    pub cap_to_lower: HashMap<u32, u32>,
}

impl TokenizerEditTables {
    fn build(piece_to_id: &HashMap<String, u32>) -> Self {
        let mut sent_end_ids = HashSet::new();
        let mut punct_ids = HashSet::new();
        let mut word_start_ids = HashSet::new();
        let mut nontrivial_ids = HashSet::new();
        let mut lower_to_cap = HashMap::new();
        let mut cap_to_lower = HashMap::new();

        for (piece, &tid) in piece_to_id {
            if (piece.starts_with("<|") && piece.ends_with("|>"))
                || (piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>'))
            {
                continue;
            }
            let clean = piece.replace('\u{2581}', "");
            let clean = clean.trim();
            if clean.is_empty() {
                continue;
            }
            if clean.chars().all(|c| !c.is_alphanumeric()) {
                punct_ids.insert(tid);
                if matches!(clean.chars().last(), Some('.' | '?' | '!')) {
                    sent_end_ids.insert(tid);
                }
                continue;
            }
            if clean.chars().count() >= 3 {
                nontrivial_ids.insert(tid);
            }
            let has_prefix = piece.starts_with('\u{2581}');
            if has_prefix {
                word_start_ids.insert(tid);
            }
            let body = if has_prefix {
                &piece['\u{2581}'.len_utf8()..]
            } else {
                piece.as_str()
            };
            if piece == "\u{2581}i" {
                if let Some(&cap_id) = piece_to_id.get("\u{2581}I") {
                    lower_to_cap.insert(tid, cap_id);
                }
            } else if let Some(first) = body.chars().next()
                && first.is_lowercase()
            {
                let mut cap = String::with_capacity(piece.len());
                if has_prefix {
                    cap.push('\u{2581}');
                }
                for uc in first.to_uppercase() {
                    cap.push(uc);
                }
                cap.push_str(&body[first.len_utf8()..]);
                if let Some(&cap_id) = piece_to_id.get(&cap)
                    && cap_id != tid
                {
                    lower_to_cap.insert(tid, cap_id);
                    cap_to_lower.insert(cap_id, tid);
                }
            }
        }
        Self {
            sent_end_ids,
            punct_ids,
            word_start_ids,
            nontrivial_ids,
            lower_to_cap,
            cap_to_lower,
        }
    }

    /// Propose a high-confidence repair suffix immediately after `next_tok_id`
    /// (matching `propose_high_confidence_suffix` in `cohere_decoder.py`).
    pub fn propose_suffix(
        &self,
        next_tok_id: u32,
        draft: &[u32],
        cursor: usize,
        allow_substitution: bool,
    ) -> Option<(Vec<u32>, usize)> {
        const MIN_REPAIR_SUFFIX: usize = 3;
        const DELETION_LOOKAHEAD: usize = 4;
        const ANCHOR_WINDOW: usize = 12;

        let n = draft.len();
        if cursor >= n {
            return None;
        }

        // Rule 1: Deletion / filler drop resync
        let max_look = if self.punct_ids.contains(&next_tok_id) {
            2
        } else {
            DELETION_LOOKAHEAD
        };
        let hi = n.min(cursor + 1 + max_look);
        for (j, &tok) in draft.iter().enumerate().take(hi).skip(cursor + 1) {
            if tok == next_tok_id {
                return if n - (j + 1) >= MIN_REPAIR_SUFFIX {
                    Some((draft[j + 1..].to_vec(), j + 1))
                } else {
                    None
                };
            }
        }

        // Rule 2: Punctuation deletion with case flip ("Hello. That" -> "Hello that")
        if self.punct_ids.contains(&draft[cursor]) && cursor + 1 < n {
            let nxt = draft[cursor + 1];
            if self.cap_to_lower.get(&nxt) == Some(&next_tok_id)
                || self.lower_to_cap.get(&nxt) == Some(&next_tok_id)
            {
                return if n - (cursor + 2) >= MIN_REPAIR_SUFFIX {
                    Some((draft[cursor + 2..].to_vec(), cursor + 2))
                } else {
                    None
                };
            }
        }

        // Rule 3: Punctuation insertion before a word ("Hello that" -> "Hello. That" / "Hello, that")
        if self.punct_ids.contains(&next_tok_id) && !self.punct_ids.contains(&draft[cursor]) {
            if n - cursor >= MIN_REPAIR_SUFFIX {
                if self.sent_end_ids.contains(&next_tok_id)
                    && let Some(&cap) = self.lower_to_cap.get(&draft[cursor])
                {
                    let mut out = Vec::with_capacity(n - cursor);
                    out.push(cap);
                    out.extend_from_slice(&draft[cursor + 1..]);
                    return Some((out, cursor));
                }
                return Some((draft[cursor..].to_vec(), cursor));
            }
            return None;
        }

        // Rule 4: Punctuation-to-punctuation substitution + optional case flip (", that" <-> ". That")
        if cursor + 1 < n
            && n - (cursor + 1) >= MIN_REPAIR_SUFFIX
            && self.punct_ids.contains(&draft[cursor])
            && self.punct_ids.contains(&next_tok_id)
        {
            let nxt = draft[cursor + 1];
            let mapped = if self.sent_end_ids.contains(&next_tok_id) {
                self.lower_to_cap.get(&nxt).copied().unwrap_or(nxt)
            } else if self.sent_end_ids.contains(&draft[cursor]) {
                self.cap_to_lower.get(&nxt).copied().unwrap_or(nxt)
            } else {
                nxt
            };
            let mut out = Vec::with_capacity(n - (cursor + 1));
            out.push(mapped);
            out.extend_from_slice(&draft[cursor + 2..]);
            return Some((out, cursor + 1));
        }

        // Rule 5: Case-only flip ("apple" <-> "Apple")
        if self.lower_to_cap.get(&draft[cursor]) == Some(&next_tok_id)
            || self.cap_to_lower.get(&draft[cursor]) == Some(&next_tok_id)
        {
            return if n - (cursor + 1) >= MIN_REPAIR_SUFFIX {
                Some((draft[cursor + 1..].to_vec(), cursor + 1))
            } else {
                None
            };
        }

        // Rule 6: 1-to-1 word substitution at clean boundary
        if allow_substitution
            && n - (cursor + 1) >= MIN_REPAIR_SUFFIX
            && !self.punct_ids.contains(&next_tok_id)
            && !self.punct_ids.contains(&draft[cursor])
        {
            let nxt = draft[cursor + 1];
            let aligned = self.word_start_ids.is_empty()
                || self.word_start_ids.contains(&nxt)
                || self.punct_ids.contains(&nxt);
            let anchor_hi = n.min(cursor + 1 + ANCHOR_WINDOW);
            if aligned && !draft[cursor + 1..anchor_hi].contains(&next_tok_id) {
                return Some((draft[cursor + 1..].to_vec(), cursor + 1));
            }
        }

        None
    }

    /// Propose a speculative suffix by anchoring `next_tok_id` (or the 2-token bigram
    /// `[prev_tok_id, next_tok_id]`) inside `draft[cursor..]`.
    ///
    /// - When `allow_at_cursor` is `false` (immediate mismatch where `next_tok_id != draft[cursor]`),
    ///   searches `draft[cursor + 1 .. min(draft.len(), cursor + 16)]`.
    /// - When `allow_at_cursor` is `true` (inside the M=1 loop after emitting divergent tokens),
    ///   searches `draft[cursor .. min(draft.len(), cursor + 20)]`, preferring a 2-token bigram
    ///   match over a single non-trivial token match.
    ///
    /// Only triggers when at least 3 draft tokens remain after the matched anchor.
    pub fn propose_anchor_suffix(
        &self,
        prev_tok_id: Option<u32>,
        next_tok_id: u32,
        draft: &[u32],
        cursor: usize,
        allow_at_cursor: bool,
    ) -> Option<(Vec<u32>, usize)> {
        const MIN_ANCHOR_SUFFIX: usize = 3;
        const MISMATCH_ANCHOR_WINDOW: usize = 16;
        const M1_ANCHOR_WINDOW: usize = 20;

        let n = draft.len();
        if cursor >= n {
            return None;
        }
        let start = if allow_at_cursor { cursor } else { cursor + 1 };
        let window = if allow_at_cursor {
            M1_ANCHOR_WINDOW
        } else {
            MISMATCH_ANCHOR_WINDOW
        };
        let hi = n.min(cursor + window);
        if start >= hi {
            return None;
        }

        // Priority 1: 2-token bigram [prev_tok, next_tok] (works even for punctuation/short words)
        if let Some(prev) = prev_tok_id {
            for anchor in start.max(1)..hi {
                if draft[anchor - 1] == prev && draft[anchor] == next_tok_id {
                    let base = anchor + 1;
                    if n - base >= MIN_ANCHOR_SUFFIX {
                        return Some((draft[base..].to_vec(), base));
                    }
                }
            }
        }

        // Priority 2: single non-trivial token match
        if self.nontrivial_ids.contains(&next_tok_id) {
            for (anchor, &tok) in draft.iter().enumerate().take(hi).skip(start) {
                if tok == next_tok_id {
                    let base = anchor + 1;
                    if n - base >= MIN_ANCHOR_SUFFIX {
                        return Some((draft[base..].to_vec(), base));
                    }
                }
            }
        }

        None
    }
}

pub struct CohereTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
    /// BPE merge table: `(left_id, right_id) -> (rank, merged_id)`.
    merges: HashMap<(u32, u32), (usize, u32)>,
    /// Byte fallback token IDs for `<0x00>`..`<0xFF>`, if present in vocab.
    byte_fallback_ids: [Option<u32>; 256],
    unk_id: Option<u32>,
    pub edit_tables: TokenizerEditTables,
}

impl CohereTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let raw_str =
            fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let raw: RawTokenizer = serde_json::from_str(&raw_str)?;

        let mut max_id = 0u32;
        for &id in raw.model.vocab.values() {
            max_id = max_id.max(id);
        }
        for tok in &raw.added_tokens {
            max_id = max_id.max(tok.id);
        }

        let mut id_to_piece = vec![String::new(); (max_id as usize) + 1];
        let mut piece_to_id =
            HashMap::with_capacity(raw.model.vocab.len() + raw.added_tokens.len());
        let mut special_ids = HashSet::new();

        for (piece, id) in raw.model.vocab {
            id_to_piece[id as usize] = piece.clone();
            piece_to_id.insert(piece, id);
        }
        for tok in raw.added_tokens {
            id_to_piece[tok.id as usize] = tok.content.clone();
            piece_to_id.insert(tok.content, tok.id);
            if tok.special {
                special_ids.insert(tok.id);
            }
        }

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, m) in raw.model.merges.into_iter().enumerate() {
            if let Some((a, b)) = m.into_pair()
                && let (Some(&a_id), Some(&b_id)) = (piece_to_id.get(&a), piece_to_id.get(&b))
            {
                let mut combined = String::with_capacity(a.len() + b.len());
                combined.push_str(&a);
                combined.push_str(&b);
                if let Some(&merged_id) = piece_to_id.get(&combined) {
                    merges.entry((a_id, b_id)).or_insert((rank, merged_id));
                }
            }
        }

        let mut byte_fallback_ids = [None; 256];
        for (b, slot) in byte_fallback_ids.iter_mut().enumerate() {
            let key = format!("<0x{b:02X}>");
            *slot = piece_to_id.get(&key).copied();
        }
        let unk_id = raw
            .model
            .unk_token
            .as_deref()
            .and_then(|u| piece_to_id.get(u).copied());

        let edit_tables = TokenizerEditTables::build(&piece_to_id);
        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
            merges,
            byte_fallback_ids,
            unk_id,
            edit_tables,
        })
    }

    /// Construct a tokenizer from in-memory vocab + merges (for unit tests).
    #[cfg(test)]
    pub(crate) fn from_test_vocab(vocab: &[(&str, u32)], merge_pairs: &[(&str, &str)]) -> Self {
        let max_id = vocab.iter().map(|&(_, id)| id).max().unwrap_or(0);
        let mut id_to_piece = vec![String::new(); (max_id as usize) + 1];
        let mut piece_to_id = HashMap::with_capacity(vocab.len());
        for &(piece, id) in vocab {
            id_to_piece[id as usize] = piece.to_owned();
            piece_to_id.insert(piece.to_owned(), id);
        }
        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, &(a, b)) in merge_pairs.iter().enumerate() {
            if let (Some(&a_id), Some(&b_id)) = (piece_to_id.get(a), piece_to_id.get(b)) {
                let combined = format!("{a}{b}");
                if let Some(&merged_id) = piece_to_id.get(&combined) {
                    merges.entry((a_id, b_id)).or_insert((rank, merged_id));
                }
            }
        }
        let mut byte_fallback_ids = [None; 256];
        for (b, slot) in byte_fallback_ids.iter_mut().enumerate() {
            let key = format!("<0x{b:02X}>");
            *slot = piece_to_id.get(&key).copied();
        }
        let unk_id = piece_to_id.get("<unk>").copied();
        let edit_tables = TokenizerEditTables::build(&piece_to_id);
        Self {
            id_to_piece,
            piece_to_id,
            special_ids: HashSet::new(),
            merges,
            byte_fallback_ids,
            unk_id,
            edit_tables,
        }
    }

    /// Encode plain text using SentencePiece BPE (`Prepend('▁')`, `Replace(' ', '▁')`,
    /// greedy rank-ordered BPE merges, and `<0xXX>` byte fallback).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        // Normalize: Prepend '▁' and replace ASCII spaces ' ' with '▁'.
        let mut normalized = String::with_capacity(text.len() + 3);
        normalized.push('\u{2581}');
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Map each character to its initial token ID (or UTF-8 byte fallback tokens).
        let mut tokens: Vec<u32> = Vec::with_capacity(normalized.len());
        let mut char_buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.piece_to_id.get(s) {
                tokens.push(id);
            } else {
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_fallback_ids[b as usize] {
                        tokens.push(bid);
                    } else if let Some(uid) = self.unk_id {
                        tokens.push(uid);
                    }
                }
            }
        }

        // Iteratively apply the highest-priority (lowest rank) BPE merge.
        while tokens.len() >= 2 {
            let mut best: Option<(usize, u32, u32, u32)> = None; // (rank, left, right, merged)
            for w in tokens.windows(2) {
                if let Some(&(rank, merged)) = self.merges.get(&(w[0], w[1]))
                    && best.is_none_or(|(best_rank, _, _, _)| rank < best_rank)
                {
                    best = Some((rank, w[0], w[1], merged));
                }
            }
            let Some((_, best_l, best_r, merged_id)) = best else {
                break;
            };

            let mut next = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == best_l && tokens[i + 1] == best_r {
                    next.push(merged_id);
                    i += 2;
                } else {
                    next.push(tokens[i]);
                    i += 1;
                }
            }
            tokens = next;
        }

        tokens
    }

    fn require_id(&self, piece: &str) -> Result<u32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .with_context(|| format!("missing special token {piece}"))
    }

    pub fn prompt_tokens(&self, language: &str, clean_mode: bool) -> Result<Vec<u32>> {
        let lang_tag = if language == "auto" {
            "unklang"
        } else {
            language
        };
        let mode_tag = if clean_mode { "clean" } else { "verbatim" };
        let tags = [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            &format!("<|{mode_tag}|>"),
            &format!("<|{lang_tag}|>"),
        ];
        let mut ids = Vec::with_capacity(6);
        ids.push(DECODER_START_TOKEN_ID);
        for t in &tags {
            match self.require_id(t) {
                Ok(id) => ids.push(id),
                Err(_) => bail!("unsupported prompt tag {t}"),
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        if token_ids.is_empty() {
            return String::new();
        }
        let mut bytes: Vec<u8> = Vec::with_capacity(token_ids.len() * 6);
        for &id in token_ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            // ByteFallback: `<0xHH>`
            if piece.len() == 6
                && piece.starts_with("<0x")
                && piece.ends_with('>')
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                bytes.push(b);
                continue;
            }
            // Replace '▁' (U+2581) with ASCII space ' '
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut tmp = [0u8; 4];
                    let s = ch.encode_utf8(&mut tmp);
                    bytes.extend_from_slice(s.as_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        let stripped = s.strip_prefix(' ').unwrap_or(&s);
        stripped.trim().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn bpe_encode_merges_and_byte_fallback() {
        let tok = CohereTokenizer::from_test_vocab(
            &[
                ("<unk>", 0),
                ("\u{2581}", 1),
                ("a", 2),
                ("b", 3),
                ("c", 4),
                ("\u{2581}a", 5),
                ("ab", 6),
                ("\u{2581}ab", 7),
                ("<0xE2>", 8),
                ("<0x80>", 9),
                ("<0x94>", 10),
            ],
            &[("\u{2581}", "a"), ("\u{2581}a", "b")],
        );

        assert_eq!(tok.encode(""), Vec::<u32>::new());
        // "abc" -> "▁abc" -> merge("▁","a") -> "▁a","b","c" -> merge("▁a","b") -> "▁ab","c"
        assert_eq!(tok.encode("abc"), vec![7, 4]);
        assert_eq!(tok.decode(&tok.encode("abc")), "abc");

        // Em-dash '—' (U+2014 -> UTF-8 E2 80 94) falls back to <0xE2><0x80><0x94>
        assert_eq!(tok.encode("\u{2014}"), vec![1, 8, 9, 10]);
        assert_eq!(tok.decode(&tok.encode("\u{2014}")), "\u{2014}");
    }

    #[test]
    fn real_tokenizer_encode_decode_roundtrip_if_present() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let model_dir = PathBuf::from(home).join(
            "Library/Application Support/Nemo/models/48365bd792a8542f8a833ee468c261106a9dc80d",
        );
        if !model_dir.join("tokenizer.json").is_file() {
            return;
        }
        let tok = CohereTokenizer::load(&model_dir).expect("load real tokenizer.json");
        for sample in [
            "FastKVCache",
            "NTM2",
            "SwiGLU",
            "mbx",
            "Hello, world!",
            "x.FastKVCache",
        ] {
            let ids = tok.encode(sample);
            assert!(!ids.is_empty(), "empty encoding for {sample}");
            assert_eq!(tok.decode(&ids), sample, "roundtrip mismatch for {sample}");
        }
    }

    /// Deterministic simulator of `engine.rs`'s speculative verify + anchor resync + M=1 loop.
    /// Returns `(emitted_tokens, verify_passes, m1_steps)` and asserts monotonic `cursor`
    /// and bounded verify passes on every step.
    fn simulate_speculative_decode(
        tables: &TokenizerEditTables,
        draft: &[u32],
        target: &[u32],
    ) -> (Vec<u32>, usize, usize) {
        const MAX_VERIFY_PASSES: usize = 6;

        let oracle_next = |pos: usize| -> u32 { target.get(pos).copied().unwrap_or(EOS_TOKEN_ID) };

        let mut tokens: Vec<u32> = Vec::new();
        let mut next_tok = oracle_next(0);
        let mut matched = 0usize;
        while matched < draft.len() && next_tok != EOS_TOKEN_ID {
            if next_tok == draft[matched] {
                tokens.push(next_tok);
                matched += 1;
                next_tok = oracle_next(tokens.len());
            } else {
                break;
            }
        }

        let mut cursor = matched;
        let mut aligned = true;
        let mut verify_passes = 0usize;
        let mut m1_steps = 0usize;
        let max_gen = target.len() + 16;

        while next_tok != EOS_TOKEN_ID && tokens.len() < max_gen {
            if verify_passes < MAX_VERIFY_PASSES && cursor < draft.len() {
                let proposal = if aligned {
                    tables
                        .propose_suffix(next_tok, draft, cursor, true)
                        .or_else(|| {
                            tables.propose_anchor_suffix(
                                tokens.last().copied(),
                                next_tok,
                                draft,
                                cursor,
                                false,
                            )
                        })
                } else {
                    tables.propose_anchor_suffix(
                        tokens.last().copied(),
                        next_tok,
                        draft,
                        cursor,
                        true,
                    )
                };

                if let Some((suffix, base_cursor)) = proposal {
                    let take = suffix.len().min(max_gen.saturating_sub(tokens.len() + 1));
                    if take > 0 {
                        let mut spec = Vec::with_capacity(1 + take);
                        spec.push(next_tok);
                        spec.extend_from_slice(&suffix[..take]);
                        verify_passes += 1;

                        // Oracle teacher-forced verify of `spec`
                        tokens.push(next_tok);
                        next_tok = oracle_next(tokens.len());
                        let mut k = 1usize;
                        while k < spec.len() && next_tok != EOS_TOKEN_ID && tokens.len() < max_gen {
                            if next_tok == spec[k] {
                                tokens.push(next_tok);
                                next_tok = oracle_next(tokens.len());
                                k += 1;
                            } else {
                                break;
                            }
                        }
                        if k > 1 {
                            let new_cursor = base_cursor + (k - 1);
                            assert!(
                                new_cursor > cursor,
                                "cursor must advance strictly on accepted suffix: {cursor} -> {new_cursor}"
                            );
                            cursor = new_cursor;
                            aligned = true;
                        } else {
                            aligned = false;
                        }
                        continue;
                    }
                }
            }

            // M=1 step
            tokens.push(next_tok);
            next_tok = oracle_next(tokens.len());
            m1_steps += 1;
            aligned = false;
        }

        assert!(verify_passes <= MAX_VERIFY_PASSES);
        (tokens, verify_passes, m1_steps)
    }

    fn build_anchor_test_tables() -> (TokenizerEditTables, HashMap<&'static str, u32>) {
        let words: &[(&str, u32)] = &[
            ("\u{2581}we", 10),
            ("\u{2581}went", 11),
            ("\u{2581}to", 12),
            ("\u{2581}the", 13),
            ("\u{2581}quick", 14),
            ("\u{2581}brown", 15),
            ("\u{2581}fox", 16),
            ("\u{2581}jumps", 17),
            ("\u{2581}over", 18),
            ("\u{2581}lazy", 19),
            ("\u{2581}dog", 20),
            ("\u{2581}today", 21),
            ("\u{2581}and", 22),
            ("\u{2581}tomorrow", 23),
            ("\u{2581}morning", 24),
            ("\u{2581}before", 25),
            ("\u{2581}lunch", 26),
            ("\u{2581}after", 27),
            ("\u{2581}work", 28),
            ("\u{2581}home", 29),
            // Substituted / inserted words
            ("\u{2581}kit", 30),
            ("ten", 31),
            ("\u{2581}fast", 32),
            ("\u{2581}silver", 33),
            ("\u{2581}wolf", 34),
            ("\u{2581}really", 35),
            ("\u{2581}honestly", 36),
            ("\u{2581}truly", 37),
            ("\u{2581}actually", 38),
            ("\u{2581}very", 39),
            ("\u{2581}small", 40),
            ("\u{2581}blue", 41),
            ("\u{2581}truck", 42),
            ("\u{2581}a", 43),
            (",", 44),
            (".", 45),
            ("\u{2581}that", 46),
            ("\u{2581}That", 47),
            ("\u{2581}never", 48),
            ("\u{2581}ever", 49),
            ("\u{2581}stop", 50),
        ];
        let mut piece_to_id = HashMap::new();
        let mut by_name = HashMap::new();
        for &(p, id) in words {
            piece_to_id.insert(p.to_owned(), id);
            by_name.insert(p, id);
        }
        (TokenizerEditTables::build(&piece_to_id), by_name)
    }

    #[test]
    fn anchor_resync_recovers_substitutions_1_2_and_3_words() {
        let (tables, w) = build_anchor_test_tables();
        let ids = |names: &[&str]| -> Vec<u32> { names.iter().map(|n| w[n]).collect() };

        let draft = ids(&[
            "\u{2581}we",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}the",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);

        // 1-word substitution (multi-token replacement: "▁fox" -> "▁kit" "ten")
        let sub1 = ids(&[
            "\u{2581}we",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}kit",
            "ten",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}the",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out1, passes1, m1_1) = simulate_speculative_decode(&tables, &draft, &sub1);
        assert_eq!(out1, sub1);
        assert!(passes1 <= 2, "expected <=2 verify passes, got {passes1}");
        assert!(m1_1 <= 1, "expected <=1 M=1 step, got {m1_1}");

        // 2-word substitution: "▁quick ▁brown" -> "▁fast ▁silver"
        let sub2 = ids(&[
            "\u{2581}we",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}fast",
            "\u{2581}silver",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}the",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out2, passes2, m1_2) = simulate_speculative_decode(&tables, &draft, &sub2);
        assert_eq!(out2, sub2);
        assert!(passes2 <= 2, "expected <=2 verify passes, got {passes2}");
        assert!(m1_2 <= 1, "expected <=1 M=1 step, got {m1_2}");

        // 3-word substitution: "▁quick ▁brown ▁fox" -> "▁small ▁blue ▁truck"
        let sub3 = ids(&[
            "\u{2581}we",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}small",
            "\u{2581}blue",
            "\u{2581}truck",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}the",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out3, passes3, m1_3) = simulate_speculative_decode(&tables, &draft, &sub3);
        assert_eq!(out3, sub3);
        assert!(passes3 <= 2, "expected <=2 verify passes, got {passes3}");
        assert!(m1_3 <= 2, "expected <=2 M=1 steps, got {m1_3}");
    }

    #[test]
    fn anchor_resync_recovers_insertions_and_deletions_1_2_and_3_words() {
        let (tables, w) = build_anchor_test_tables();
        let ids = |names: &[&str]| -> Vec<u32> { names.iter().map(|n| w[n]).collect() };

        let draft = ids(&[
            "\u{2581}we",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);

        // 1-word insertion
        let ins1 = ids(&[
            "\u{2581}we",
            "\u{2581}really",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out_i1, passes_i1, m1_i1) = simulate_speculative_decode(&tables, &draft, &ins1);
        assert_eq!(out_i1, ins1);
        assert!(passes_i1 <= 2);
        assert_eq!(m1_i1, 0, "1-word insert should resync with 0 M=1 steps");

        // 2-word insertion
        let ins2 = ids(&[
            "\u{2581}we",
            "\u{2581}really",
            "\u{2581}honestly",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out_i2, passes_i2, m1_i2) = simulate_speculative_decode(&tables, &draft, &ins2);
        assert_eq!(out_i2, ins2);
        assert!(passes_i2 <= 2);
        assert!(m1_i2 <= 1);

        // 3-word insertion
        let ins3 = ids(&[
            "\u{2581}we",
            "\u{2581}really",
            "\u{2581}honestly",
            "\u{2581}truly",
            "\u{2581}went",
            "\u{2581}to",
            "\u{2581}the",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out_i3, passes_i3, m1_i3) = simulate_speculative_decode(&tables, &draft, &ins3);
        assert_eq!(out_i3, ins3);
        assert!(passes_i3 <= 2);
        assert!(m1_i3 <= 2);

        // 6-token deletion (beyond propose_suffix's DELETION_LOOKAHEAD = 4)
        let del6 = ids(&[
            "\u{2581}we",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
            "\u{2581}today",
            "\u{2581}and",
            "\u{2581}tomorrow",
            "\u{2581}morning",
        ]);
        let (out_d6, passes_d6, m1_d6) = simulate_speculative_decode(&tables, &draft, &del6);
        assert_eq!(out_d6, del6);
        assert_eq!(passes_d6, 1, "6-token deletion should resync in 1 pass");
        assert_eq!(m1_d6, 0, "6-token deletion should need 0 M=1 steps");
    }

    #[test]
    fn anchor_resync_bigram_trivial_boundary_and_no_infinite_loop() {
        let (tables, w) = build_anchor_test_tables();
        let ids = |names: &[&str]| -> Vec<u32> { names.iter().map(|n| w[n]).collect() };

        // Trivial token "▁to" is NOT a single-token anchor, but bigram ("▁to", ",") is!
        let draft = ids(&[
            "\u{2581}we",
            "\u{2581}quick",
            "\u{2581}brown",
            "\u{2581}to",
            ",",
            "\u{2581}fox",
            "\u{2581}jumps",
            "\u{2581}over",
            "\u{2581}lazy",
            "\u{2581}dog",
        ]);
        assert_eq!(
            tables.propose_anchor_suffix(
                Some(w["\u{2581}small"]),
                w["\u{2581}to"],
                &draft,
                1,
                true
            ),
            None
        );
        let bigram = tables.propose_anchor_suffix(Some(w["\u{2581}to"]), w[","], &draft, 1, true);
        assert_eq!(bigram, Some((draft[5..].to_vec(), 5)));

        // Fewer than 3 remaining tokens after anchor must return None
        assert_eq!(
            tables.propose_anchor_suffix(None, w["\u{2581}over"], &draft, 1, true),
            None
        );

        // Adversarial repetitive / unrelated target: must terminate with exact equality
        // and never exceed MAX_VERIFY_PASSES
        let adversarial = ids(&[
            "\u{2581}fox",
            "\u{2581}never",
            "\u{2581}fox",
            "\u{2581}ever",
            "\u{2581}fox",
            "\u{2581}stop",
            "\u{2581}fox",
            "\u{2581}small",
            "\u{2581}fox",
            "\u{2581}blue",
            "\u{2581}fox",
            "\u{2581}truck",
            "\u{2581}fox",
            "\u{2581}wolf",
        ]);
        let (out_adv, passes_adv, _) = simulate_speculative_decode(&tables, &draft, &adversarial);
        assert_eq!(out_adv, adversarial);
        assert!(passes_adv <= 6);
    }
}
