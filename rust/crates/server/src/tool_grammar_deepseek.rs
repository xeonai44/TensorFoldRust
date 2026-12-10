//! Detect DSML from a rendered assistant probe call, including whitespace
//! around tag names and attributes.
//!
//! Port of `zig/src/server/tool_grammar_deepseek.zig` (42 lines).

const MARK: &str = "<｜DSML｜";
const SPACE: &str = " \t\r\n";

fn tag(text: &str, name: &str) -> bool {
    if !text.starts_with(name) {
        return false;
    }
    match text.as_bytes().get(name.len()) {
        Some(b) => *b == b'>' || SPACE.as_bytes().contains(b),
        None => false,
    }
}

/// Whether the rendered text holds a probe call of `probe` with a parameter
/// named `key` (tool_grammar_deepseek.zig:11 isStyle).
pub fn is_style(rendered: &str, probe: &str, key: &str) -> bool {
    let mut from: usize = 0;
    let mut in_calls = false;
    let mut in_probe = false;
    while let Some(at) = rendered[from..].find(MARK).map(|i| i + from) {
        let Some(end) = rendered[at + MARK.len()..]
            .find('>')
            .map(|i| i + at + MARK.len())
        else {
            return false;
        };
        from = end + 1;
        let head = rendered[at + MARK.len()..=end].trim_matches(|c| SPACE.contains(c));
        if tag(head, "calls") || tag(head, "tool_calls") || tag(head, "function_calls") {
            in_calls = true;
            in_probe = false;
        } else if in_calls && tag(head, "invoke") {
            in_probe = attribute(head, "name", probe);
        } else if in_probe && tag(head, "parameter") && attribute(head, "name", key) {
            return true;
        }
    }
    false
}

/// Whether `head` names `name` with the quoted value `value`, a space before
/// the name and optional spaces around the `=`
/// (tool_grammar_deepseek.zig:30 attribute).
fn attribute(head: &str, name: &str, value: &str) -> bool {
    let mut from: usize = 0;
    while let Some(at) = head[from..].find(name).map(|i| i + from) {
        from = at + name.len();
        if at == 0 || !SPACE.as_bytes().contains(&head.as_bytes()[at - 1]) {
            continue;
        }
        let mut rest = head[from..].trim_start_matches(|c| SPACE.contains(c));
        if !rest.starts_with('=') {
            continue;
        }
        rest = rest[1..].trim_start_matches(|c| SPACE.contains(c));
        if rest.len() < value.len() + 2
            || !rest.starts_with('"')
            || rest.as_bytes()[value.len() + 1] != b'"'
        {
            continue;
        }
        if &rest[1..value.len() + 1] == value {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probe call's parameter is found, with whitespace around names and
    /// the `=`, and a wrong probe or key is not
    /// (tool_grammar_deepseek.zig:11).
    #[test]
    fn a_probe_call_is_found_by_its_names() {
        let rendered =
            "<｜DSML｜calls><｜DSML｜invoke name=\"probe\"><｜DSML｜parameter name=\"key\">";
        assert!(is_style(rendered, "probe", "key"));
        assert!(!is_style(rendered, "other", "key"));
        assert!(!is_style(rendered, "probe", "other"));
        // whitespace around the tag names and the equals sign
        let spaced = "<｜DSML｜ calls ><｜DSML｜ invoke  name = \"probe\" ><｜DSML｜ parameter name = \"key\" >";
        assert!(is_style(spaced, "probe", "key"));
        // an attribute must be space-separated from what precedes it
        let glued =
            "<｜DSML｜calls><｜DSML｜invoke xname=\"probe\"><｜DSML｜parameter name=\"key\">";
        assert!(!is_style(glued, "probe", "key"));
        // an unterminated mark is not a style
        assert!(!is_style("<｜DSML｜calls", "probe", "key"));
    }
}
