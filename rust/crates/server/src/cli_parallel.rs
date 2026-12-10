//! Parsing for --parallel, shared by argument validation and engine requests.
//!
//! Port of `zig/src/server/cli_parallel.zig` (15 lines).

/// `--parallel`: "auto" is up to 8 requests at once; a number caps it at
/// one to 4,096 (cli_parallel.zig:6 parallel).
pub fn parallel(text: &str) -> Option<u32> {
    let t = text.trim_matches(' ');
    if t.eq_ignore_ascii_case("auto") {
        return Some(8);
    }
    let n: i64 = t.parse().ok()?;
    Some(n.clamp(1, 4096) as u32)
}

/// `--parallel` named a number (an engine that fits fewer refuses), not
/// "auto" (it serves what fits) (cli_parallel.zig:12 parallelFixed).
pub fn parallel_fixed(text: &str) -> bool {
    !text.trim_matches(' ').eq_ignore_ascii_case("auto") && parallel(text).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "auto" is eight, a number is clamped to one to 4,096, and a non-number
    /// is none (cli_parallel.zig:6).
    #[test]
    fn the_parallel_count_parses_auto_and_clamps_a_number() {
        assert_eq!(parallel("auto"), Some(8));
        assert_eq!(parallel(" AUTO "), Some(8));
        assert_eq!(parallel("1"), Some(1));
        assert_eq!(parallel("0"), Some(1));
        assert_eq!(parallel("-5"), Some(1));
        assert_eq!(parallel("4097"), Some(4096));
        assert_eq!(parallel("x"), None);
    }

    /// A fixed count is a number that parsed, never "auto"
    /// (cli_parallel.zig:12).
    #[test]
    fn the_fixed_count_excludes_auto() {
        assert!(!parallel_fixed("auto"));
        assert!(parallel_fixed("4"));
        assert!(!parallel_fixed("x"));
    }
}
