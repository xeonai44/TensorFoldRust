//! How deep a JSON text nests, read before any parse: each level costs the
//! parser a stack entry, and the steps a frame.
//!
//! Port of `zig/src/core/tokenizer/json_depth.zig` (35 lines).

/// Past this a tokenizer.json is refused; real ones nest a handful of
/// levels, and the server's JSON stops here too.
pub const MAX_DEPTH: usize = 900;

/// Whether arrays and objects in `json` nest deeper than `limit`;
/// brackets inside strings and escapes do not count (upstream
/// json_depth.zig:8 deeperThan).
pub fn deeper_than(json: &str, limit: usize) -> bool {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    for ch in json.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '[' | '{' => {
                depth += 1;
                if depth > limit {
                    return true;
                }
            }
            ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nesting_is_counted_outside_strings_only_escaped_quotes_included() {
        // upstream json_depth.zig:25's test
        assert!(!deeper_than("[[[]]]", 3));
        assert!(deeper_than("[[[[]]]]", 3));
        assert!(!deeper_than("[\"[[[[\\\"[[[[\"]", 1));
        assert!(deeper_than("{\"a\":\"\\\\\",\"b\":[[]]}", 2));
    }
}
