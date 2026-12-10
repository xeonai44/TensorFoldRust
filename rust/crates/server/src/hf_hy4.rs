//! Hy4-flash's reasoning and tool-call tokens read as the GLM spellings the
//! server parses.
//!
//! Port of `zig/src/server/hf_hy4.zig:2-58` (the spelling table, its reverse
//! lookup and the decode). `active`/`mapped` wait on the tokenizer interface.

use std::borrow::Cow;

/// The Hy4-flash marker and the GLM spelling it stands for
/// (hf_hy4.zig:4).
const SPELLINGS: [(&str, &str); 10] = [
    ("<think:opensource>", "<think>"),
    ("</think:opensource>", "</think>"),
    ("<tool_calls:opensource>", ""),
    ("</tool_calls:opensource>", ""),
    ("<tool_call:opensource>", "<tool_call>"),
    ("</tool_call:opensource>", "</tool_call>"),
    ("<arg_key:opensource>", "<arg_key>"),
    ("</arg_key:opensource>", "</arg_key>"),
    ("<arg_value:opensource>", "<arg_value>"),
    ("</arg_value:opensource>", "</arg_value>"),
];

/// The Hy4-flash token a GLM marker spelling stands for, or none
/// (hf_hy4.zig:18).
pub fn spelling(piece: &str) -> Option<&'static str> {
    SPELLINGS
        .iter()
        .find(|(_, glm)| !glm.is_empty() && *glm == piece)
        .map(|(hy4, _)| *hy4)
}

/// Decoded text with each Hy4-flash marker token in its GLM spelling
/// (hf_hy4.zig:36 decode): the text itself when no marker is there.
pub fn decode(raw: &str) -> Cow<'_, str> {
    if !raw.contains(":opensource>") {
        return Cow::Borrowed(raw);
    }
    let mut out = String::new();
    let mut at = 0;
    'outer: while at < raw.len() {
        if raw.as_bytes()[at] == b'<' {
            for (hy4, glm) in SPELLINGS {
                if raw[at..].starts_with(hy4) {
                    out.push_str(glm);
                    at += hy4.len();
                    continue 'outer;
                }
            }
        }
        // step one UTF-8 character
        let ch = raw[at..].chars().next().expect("a character");
        out.push(ch);
        at += ch.len_utf8();
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: the markers decode as the GLM spellings and map back
    /// (hf_hy4.zig:49).
    #[test]
    fn the_markers_decode_as_the_glm_spellings() {
        let src = "<think:opensource>x</think:opensource><tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let text = decode(src);
        assert_eq!(
            text,
            "<think>x</think><tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"
        );
        assert_eq!(spelling("</think>"), Some("</think:opensource>"));
        assert_eq!(spelling("plain"), None);
        // nothing to decode is borrowed unchanged
        assert!(matches!(decode("plain"), Cow::Borrowed("plain")));
    }
}
