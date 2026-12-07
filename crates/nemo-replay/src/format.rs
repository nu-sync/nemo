//! Exact transcript formatting parity with Nemo v1 (`src/output.rs`).

pub fn format_transcript(text: &str, remove_trailing_period: bool) -> &str {
    if remove_trailing_period {
        text.strip_suffix('.').unwrap_or(text)
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::format_transcript;

    #[test]
    fn matches_v1_trailing_period_rules() {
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
}
