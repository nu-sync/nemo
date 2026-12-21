//! Transcript formatting helpers for Nemo.
//!
//! [`CursorContext`] is the only thing about the destination text that ever reaches
//! this module. It is derived once, off the UI thread, from the few characters next
//! to the insertion point. It records the *shape* of that text (start of sentence,
//! mid-sentence, spacing) and never the characters themselves, so it is safe to
//! hold, copy and print.

use std::borrow::Cow;

pub fn format_transcript(text: &str, remove_trailing_period: bool) -> &str {
    if remove_trailing_period {
        text.strip_suffix('.').unwrap_or(text)
    } else {
        text
    }
}

/// Content-free description of the text around the insertion point.
///
/// Never stores, logs or emits the surrounding characters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CursorContext {
    /// Nothing is known (secure field, unsupported editor, AX timeout, stale input).
    /// Formatting is identical to [`format_transcript`].
    #[default]
    Unknown,
    /// Start of a field, a new line or a new sentence. Capitalization is kept.
    StartOfFieldOrSentence {
        /// The preceding character is not whitespace, so a space must separate it.
        needs_leading_space: bool,
        /// The character after the selection is absent, whitespace or punctuation.
        has_following_space_or_punct: bool,
    },
    /// Inside a sentence. The first word is lowercased unless it must stay capitalized.
    MidSentence {
        needs_leading_space: bool,
        has_following_space_or_punct: bool,
    },
}

impl CursorContext {
    /// Classify the text before and after the insertion point, then forget it.
    ///
    /// `before` holds up to the last 32 UTF-16 units before the selection start.
    /// `at_field_start` is true when `before` reaches the start of the field.
    /// `after` holds up to two units after the selection end, or `None` when unreadable.
    pub fn from_surroundings(before: &str, at_field_start: bool, after: Option<&str>) -> Self {
        let has_following_space_or_punct = after
            .and_then(|text| text.chars().next())
            .is_none_or(|next| !next.is_alphanumeric());
        let trimmed = before.trim_end_matches(char::is_whitespace);
        let gap = &before[trimmed.len()..];
        let new_line = gap.contains(['\n', '\r', '\u{2028}', '\u{2029}']);
        let start = |needs_leading_space| Self::StartOfFieldOrSentence {
            needs_leading_space,
            has_following_space_or_punct,
        };
        if trimmed.is_empty() {
            // Only blank space before the cursor: the field start or a line start.
            return if at_field_start || new_line {
                start(false)
            } else {
                Self::Unknown
            };
        }
        if new_line {
            return start(false);
        }
        // `He said "stop."` still ends a sentence.
        let core = trimmed.trim_end_matches(['"', '\'', ')', ']', '}', '”', '’', '»']);
        if core.ends_with(['.', '!', '?']) {
            return start(gap.is_empty());
        }
        let last = trimmed.chars().next_back().unwrap_or(' ');
        Self::MidSentence {
            needs_leading_space: gap.is_empty()
                && !matches!(
                    last,
                    '(' | '['
                        | '{'
                        | '<'
                        | '"'
                        | '\''
                        | '“'
                        | '‘'
                        | '«'
                        | '/'
                        | '\\'
                        | '@'
                        | '#'
                        | '-'
                ),
            has_following_space_or_punct,
        }
    }
}

/// Format for the insertion point. `Unknown` is exactly [`format_transcript`].
pub fn format_transcript_with_context(
    text: &str,
    remove_trailing_period: bool,
    ctx: CursorContext,
) -> Cow<'_, str> {
    let base = format_transcript(text, remove_trailing_period);
    let (leading, lowercase, trailing) = match ctx {
        CursorContext::Unknown => return Cow::Borrowed(base),
        CursorContext::StartOfFieldOrSentence {
            needs_leading_space,
            has_following_space_or_punct,
        } => (needs_leading_space, false, !has_following_space_or_punct),
        CursorContext::MidSentence {
            needs_leading_space,
            has_following_space_or_punct,
        } => (needs_leading_space, true, !has_following_space_or_punct),
    };
    if base.trim().is_empty() {
        return Cow::Borrowed(base);
    }
    let leading = leading
        && !base.starts_with(char::is_whitespace)
        && !base.starts_with([',', '.', ';', ':', '!', '?', ')', ']', '}', '%']);
    let lower = lowercase && should_lowercase_first_word(base);
    let trailing = trailing && !base.ends_with(char::is_whitespace);
    if !(leading || lower || trailing) {
        return Cow::Borrowed(base);
    }
    let mut out = String::with_capacity(base.len() + 2);
    if leading {
        out.push(' ');
    }
    if lower {
        let mut chars = base.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_lowercase());
        }
        out.push_str(chars.as_str());
    } else {
        out.push_str(base);
    }
    if trailing {
        out.push(' ');
    }
    Cow::Owned(out)
}

/// Capitalized words that stay capitalized mid-sentence. "May" and "March" are
/// left out because they are as often verbs as months.
const ALWAYS_CAPITALIZED: [&str; 17] = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

fn should_lowercase_first_word(text: &str) -> bool {
    let Some(first) = text.chars().next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    let word = text.split(char::is_whitespace).next().unwrap_or_default();
    let core = word.trim_end_matches(|c: char| !c.is_alphanumeric());
    let core = core
        .strip_suffix("'s")
        .or_else(|| core.strip_suffix("’s"))
        .unwrap_or(core);
    // "I", "I'm", "I've", "I'll" and "I'd" are always capitalized.
    let contraction =
        (core.starts_with("I'") || core.starts_with("I’")) && core.chars().count() <= 4;
    if core == "I" || contraction {
        return false;
    }
    // Acronyms and identifiers such as NTM2, MLX, FastKVCache and PR.
    if core
        .chars()
        .skip(1)
        .any(|c| c.is_uppercase() || c.is_ascii_digit())
    {
        return false;
    }
    let lower = core.to_lowercase();
    !ALWAYS_CAPITALIZED.contains(&lower.as_str())
}

#[cfg(test)]
mod tests {
    use super::{CursorContext, format_transcript, format_transcript_with_context};
    use std::borrow::Cow;

    const MID: CursorContext = CursorContext::MidSentence {
        needs_leading_space: true,
        has_following_space_or_punct: true,
    };
    const MID_SPACED: CursorContext = CursorContext::MidSentence {
        needs_leading_space: false,
        has_following_space_or_punct: true,
    };
    const START: CursorContext = CursorContext::StartOfFieldOrSentence {
        needs_leading_space: false,
        has_following_space_or_punct: true,
    };

    fn mid(text: &str) -> String {
        format_transcript_with_context(text, false, MID_SPACED).into_owned()
    }

    #[test]
    fn removes_only_single_trailing_period_when_enabled() {
        for (input, expected) in [
            ("Hello world.", "Hello world"),
            ("First. Second.", "First. Second"),
            ("Version 1.2.", "Version 1.2"),
            ("Really?", "Really?"),
            ("Hello!", "Hello!"),
            ("", ""),
        ] {
            assert_eq!(format_transcript(input, true), expected);
            assert_eq!(format_transcript(input, false), input);
        }
    }

    #[test]
    fn unknown_context_is_identical_to_plain_formatting() {
        for input in [
            "Whether it works.",
            "I think so.",
            "",
            "NTM2 is fast.",
            " . ",
        ] {
            for remove in [true, false] {
                let formatted =
                    format_transcript_with_context(input, remove, CursorContext::Unknown);
                assert_eq!(formatted, format_transcript(input, remove));
                assert!(matches!(formatted, Cow::Borrowed(_)));
            }
        }
        assert_eq!(CursorContext::default(), CursorContext::Unknown);
    }

    #[test]
    fn mid_sentence_lowercases_the_first_word_and_adds_the_missing_space() {
        assert_eq!(
            format_transcript_with_context("Whether it works.", true, MID),
            " whether it works"
        );
        assert_eq!(mid("Whether it works."), "whether it works.");
        assert_eq!(mid("Whether, then"), "whether, then");
        assert_eq!(mid("A new idea"), "a new idea");
    }

    #[test]
    fn mid_sentence_keeps_i_forms_acronyms_and_identifiers() {
        for text in [
            "I think so",
            "I, for one",
            "I'm here",
            "I’ve seen it",
            "I'll go",
            "I'd say",
            "NTM2 is fast",
            "MLX runs it",
            "FastKVCache grows",
            "PR is ready",
            "OK then",
            "Thursday works",
            "September is busy",
            "42 things",
            "\"Quoted\" text",
        ] {
            assert_eq!(mid(text), text, "{text}");
        }
        // "In" and "It" are ordinary words that merely start with I.
        assert_eq!(mid("It works"), "it works");
        assert_eq!(mid("In March"), "in March");
    }

    #[test]
    fn spacing_never_doubles_and_skips_closing_punctuation() {
        assert_eq!(
            format_transcript_with_context("Then go", false, MID),
            " then go"
        );
        assert_eq!(
            format_transcript_with_context("Then go", false, MID_SPACED),
            "then go"
        );
        for text in [", then", ". Next", "; ok", ")", "% more"] {
            assert_eq!(
                format_transcript_with_context(text, false, MID),
                text,
                "{text}"
            );
        }
        let spaced = CursorContext::StartOfFieldOrSentence {
            needs_leading_space: true,
            has_following_space_or_punct: true,
        };
        assert_eq!(
            format_transcript_with_context("Next point.", true, spaced),
            " Next point"
        );
    }

    #[test]
    fn start_of_sentence_keeps_capitalization() {
        assert_eq!(
            format_transcript_with_context("Whether it works.", true, START),
            "Whether it works"
        );
    }

    #[test]
    fn a_word_that_follows_the_cursor_gets_a_trailing_space() {
        let before_word = CursorContext::MidSentence {
            needs_leading_space: true,
            has_following_space_or_punct: false,
        };
        assert_eq!(
            format_transcript_with_context("Quick check", false, before_word),
            " quick check "
        );
    }

    #[test]
    fn blank_transcripts_are_never_padded() {
        for text in ["", "   ", "."] {
            let formatted = format_transcript_with_context(text, true, MID);
            assert!(formatted.trim().is_empty());
            assert_eq!(formatted, format_transcript(text, true));
        }
    }

    #[test]
    fn classifies_sentence_boundaries_without_keeping_text() {
        let start = |needs_leading_space, has_following_space_or_punct| {
            CursorContext::StartOfFieldOrSentence {
                needs_leading_space,
                has_following_space_or_punct,
            }
        };
        let mid = |needs_leading_space, has_following_space_or_punct| CursorContext::MidSentence {
            needs_leading_space,
            has_following_space_or_punct,
        };
        for (before, field_start, after, expected) in [
            ("", true, None, start(false, true)),
            ("", false, None, CursorContext::Unknown),
            ("   ", true, None, start(false, true)),
            ("   ", false, None, CursorContext::Unknown),
            ("Done.", false, None, start(true, true)),
            ("Done. ", false, None, start(false, true)),
            ("Done!\n", false, None, start(false, true)),
            ("Why?  ", false, Some(""), start(false, true)),
            ("item one\n", false, None, start(false, true)),
            ("item one\r\n  ", false, None, start(false, true)),
            ("He said \"stop.\" ", false, None, start(false, true)),
            ("check", false, None, mid(true, true)),
            ("check ", false, None, mid(false, true)),
            ("check,", false, None, mid(true, true)),
            ("check:\t", false, None, mid(false, true)),
            ("(", false, None, mid(false, true)),
            ("call foo(", false, None, mid(false, true)),
            ("well-", false, None, mid(false, true)),
            ("check ", false, Some(" "), mid(false, true)),
            ("check ", false, Some("."), mid(false, true)),
            ("check ", false, Some("x"), mid(false, false)),
            ("check ", false, Some("é"), mid(false, false)),
            ("check ", false, Some("9"), mid(false, false)),
            ("日本語", false, None, mid(true, true)),
        ] {
            assert_eq!(
                CursorContext::from_surroundings(before, field_start, after),
                expected,
                "{before:?}"
            );
        }
    }

    #[test]
    fn context_debug_output_cannot_contain_text() {
        let ctx = CursorContext::from_surroundings("secret password", false, Some("tail"));
        let printed = format!("{ctx:?}");
        assert!(!printed.contains("secret") && !printed.contains("tail"));
    }
}
