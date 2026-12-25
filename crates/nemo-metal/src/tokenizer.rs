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
struct RawModel {
    vocab: HashMap<String, u32>,
}

pub struct TokenizerEditTables {
    pub sent_end_ids: HashSet<u32>,
    pub punct_ids: HashSet<u32>,
    pub word_start_ids: HashSet<u32>,
    pub lower_to_cap: HashMap<u32, u32>,
    pub cap_to_lower: HashMap<u32, u32>,
}

impl TokenizerEditTables {
    fn build(piece_to_id: &HashMap<String, u32>) -> Self {
        let mut sent_end_ids = HashSet::new();
        let mut punct_ids = HashSet::new();
        let mut word_start_ids = HashSet::new();
        let mut lower_to_cap = HashMap::new();
        let mut cap_to_lower = HashMap::new();

        for (piece, &tid) in piece_to_id {
            if piece.starts_with("<|") && piece.ends_with("|>") {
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
}

pub struct CohereTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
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

        let edit_tables = TokenizerEditTables::build(&piece_to_id);
        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
            edit_tables,
        })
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
