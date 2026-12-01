//! Final transcript decoding for the qualified Nemotron tokenizer.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

const TOKEN_COUNT: usize = 131_073;

pub(crate) struct Detokenizer {
    tokens: Box<[Box<[u8]>]>,
}

impl Detokenizer {
    pub(crate) fn open(model_dir: &Path) -> Option<Self> {
        // These are the qualified files from models/manifest.json. The model
        // config pins the final EOS rules owned by the caller.
        let tokenizer = read_pinned(
            model_dir,
            "tokenizer.json",
            17_078_144,
            "d071004cb4450d3aa31f87aab979cd09ffc99c4e709e6cf72c324346cd948d0d",
        )?;
        read_pinned(
            model_dir,
            "tokenizer_config.json",
            11_782,
            "e11d0bb1b107a182a6db567822b605db852edcb01e87368bd8e28c62c2991d15",
        )?;
        read_pinned(
            model_dir,
            "config.json",
            472_362,
            "c6509c7a68ae4bd94fca06a39216029c233f8dc43428d6228fe425cfe4926313",
        )?;

        let tokenizer: Value = serde_json::from_slice(&tokenizer).ok()?;
        if tokenizer["decoder"]["type"] != "ByteLevel" || tokenizer["model"]["type"] != "BPE" {
            return None;
        }

        let alphabet = byte_alphabet();
        let mut tokens = vec![None; TOKEN_COUNT];
        for (text, id) in tokenizer["model"]["vocab"].as_object()? {
            let slot = tokens.get_mut(usize::try_from(id.as_u64()?).ok()?)?;
            if slot.is_some() {
                return None;
            }
            *slot = Some(token_bytes(text, &alphabet));
        }
        // The backend looks in the added vocabulary before looking in the
        // BPE model and keeps both special and ordinary added tokens.
        for token in tokenizer["added_tokens"].as_array()? {
            let slot = tokens.get_mut(usize::try_from(token["id"].as_u64()?).ok()?)?;
            *slot = Some(token_bytes(token["content"].as_str()?, &alphabet));
        }
        Some(Self {
            tokens: tokens.into_iter().collect::<Option<_>>()?,
        })
    }

    /// Decode an already EOS-trimmed sequence like the pinned final helper.
    ///
    /// Unsupported token IDs decline to the caller's existing decoder.
    pub(crate) fn decode(&self, ids: &[u32]) -> Option<String> {
        let mut text = String::new();
        let mut pending = Vec::new();
        for &id in ids {
            pending.extend_from_slice(self.tokens.get(id as usize)?);
            let decoded = String::from_utf8_lossy(&pending);
            // DecodeStream only yields when the result ends in a complete
            // character other than U+FFFD. At that boundary ByteLevel has no
            // context left to retain, even if an earlier byte was malformed.
            if !decoded.ends_with('\u{fffd}') {
                text.push_str(&decoded);
                pending.clear();
            }
        }
        // The pinned helper's finalize does not emit the pending suffix.
        let trimmed = text.trim_matches(python_whitespace);
        if trimmed.len() == text.len() {
            Some(text)
        } else {
            Some(trimmed.to_owned())
        }
    }
}

fn read_pinned(model_dir: &Path, name: &str, size: usize, digest: &str) -> Option<Vec<u8>> {
    let file = File::open(model_dir.join(name)).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() != size as u64 {
        return None;
    }
    let mut bytes = Vec::with_capacity(size);
    file.take(size as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() == size && crate::digest_matches_hex(&Sha256::digest(&bytes), digest))
        .then_some(bytes)
}

type ByteAlphabet = [Option<u8>; 512];

fn byte_alphabet() -> ByteAlphabet {
    // GPT-2 ByteLevel keeps printable ranges and assigns successive symbols
    // from U+0100 to all remaining bytes, in byte order.
    let mut alphabet = [None; 512];
    let mut next_symbol = 256;
    for byte in 0..=u8::MAX {
        let symbol = match byte {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => usize::from(byte),
            _ => {
                let symbol = next_symbol;
                next_symbol += 1;
                symbol
            }
        };
        alphabet[symbol] = Some(byte);
    }
    alphabet
}

fn token_bytes(text: &str, alphabet: &ByteAlphabet) -> Box<[u8]> {
    // ByteLevel uses literal UTF-8 for the whole token when any scalar falls
    // outside its alphabet. The choice is per token, before concatenation.
    text.chars()
        .map(|character| alphabet.get(character as usize).copied().flatten())
        .collect::<Option<Vec<_>>>()
        .map_or_else(|| text.as_bytes().into(), Vec::into_boxed_slice)
}

fn python_whitespace(character: char) -> bool {
    // Python str.strip() also includes these four C0 separators.
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(tokens: &[&str]) -> Detokenizer {
        let alphabet = byte_alphabet();
        Detokenizer {
            tokens: tokens
                .iter()
                .map(|token| token_bytes(token, &alphabet))
                .collect(),
        }
    }

    #[test]
    fn keeps_special_tokens_and_literal_unicode() {
        let decoder = tokenizer(&["<unk>", "</s>", "<think>", "<|audio|>", "Ġλ"]);
        assert_eq!(
            decoder.decode(&[0, 1, 2, 3, 4]).as_deref(),
            Some("<unk></s><think><|audio|>Ġλ")
        );
        assert_eq!(decoder.decode(&[5]), None);
    }

    #[test]
    fn joins_split_utf8_and_drops_a_pending_terminal_byte() {
        let decoder = tokenizer(&["Ġ", "x", "ð", "Ł", "Ĵ", "©", "Î", "±", "â"]);
        assert_eq!(
            decoder
                .decode(&[0, 1, 0, 2, 3, 4, 5, 0, 6, 7, 8])
                .as_deref(),
            Some("x 💩 α")
        );
    }

    #[test]
    fn buffers_replacement_characters_until_more_text_arrives() {
        let decoder = tokenizer(&["A", "ÿ", "B", "ï", "¿", "½"]);
        assert_eq!(decoder.decode(&[0, 1, 1, 2, 1]).as_deref(), Some("A��B"));
        assert_eq!(decoder.decode(&[0, 3, 4, 5]).as_deref(), Some("A"));
        assert_eq!(decoder.decode(&[0, 3, 4, 5, 2]).as_deref(), Some("A�B"));
    }

    #[test]
    fn trims_python_whitespace_only_at_transcript_edges() {
        let decoder = tokenizer(&["Ĝ", "Âł", "a", "ğ", "b", "âĢĥ"]);
        assert_eq!(
            decoder.decode(&[0, 1, 2, 3, 4, 5, 3]).as_deref(),
            Some("a\u{1f}b")
        );
        assert_eq!(decoder.decode(&[0, 1, 5, 3]).as_deref(), Some(""));
        assert_eq!(decoder.decode(&[]).as_deref(), Some(""));
    }
}
