//! Exact transcript formatting parity with Nemo v1 (`src/output.rs`) and `twin-app`.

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
}
