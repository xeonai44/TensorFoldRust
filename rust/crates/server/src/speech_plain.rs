//! An explicitly empty redraw list requests plain speech rather than another
//! delivery allowlist.
//!
//! Port of `zig/src/server/speech_plain.zig` (84 lines). Unchanged input is
//! returned borrowed, preserving upstream's no-allocation contract.

use crate::drama_allow;
use crate::reply_text::space_at;
use std::borrow::Cow;

const SCOPED_TAGS: [&str; 7] = [
    "whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful",
];

/// Upstream: `filter` (speech_plain.zig:8).
pub fn filter<'a>(policy: &drama_allow::Policy, input: &'a str) -> Cow<'a, str> {
    if !policy.list.is_empty() {
        return drama_allow::filter(Some(policy), input);
    }
    let bytes = input.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = direction_head(input);
    if i > 0 {
        spans.push((0, i));
    }
    let mut closes = true;
    while i < bytes.len() {
        let n = control_at(&bytes[i..], &mut closes);
        if n == 0 {
            i += 1;
            continue;
        }
        spans.push((i, i + n));
        i += n;
    }
    if spans.is_empty() {
        return Cow::Borrowed(input);
    }
    let mut out = String::new();
    let mut gap = false;
    let mut k = 0usize;
    i = 0;
    while i < bytes.len() {
        if k < spans.len() && spans[k].0 <= i {
            gap = true;
            i = spans[k].1;
            k += 1;
            continue;
        }
        let n = space_at(input, i);
        if n > 0 {
            gap = true;
            i += n;
            continue;
        }
        if gap && !out.is_empty() {
            out.push(' ');
        }
        gap = false;
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Cow::Owned(out)
}

/// Upstream: `controlAt` (speech_plain.zig:57).
fn control_at(rest: &[u8], closes: &mut bool) -> usize {
    if rest.is_empty() {
        return 0;
    }
    if rest[0] == b'[' && *closes {
        if let Some(end) = rest[1..].iter().position(|&b| b == b']') {
            return end + 2;
        }
        *closes = false;
    } else if rest[0] == b'<' {
        let start = 1 + usize::from(rest.len() > 1 && rest[1] == b'/');
        let name = &rest[start..];
        for tag in SCOPED_TAGS {
            if name.starts_with(tag.as_bytes())
                && name.len() > tag.len()
                && name[tag.len()] == b'>'
            {
                return rest.len() - name.len() + tag.len() + 1;
            }
        }
    }
    0
}

/// Upstream: `directionHead` (speech_plain.zig:70).
fn direction_head(input: &str) -> usize {
    let mut i = 0usize;
    while i < input.len() {
        let n = space_at(input, i);
        if n == 0 {
            break;
        }
        i += n;
    }
    if !input[i..].starts_with("Direction:") {
        return 0;
    }
    let Some(end_rel) = input[i..].find('\n') else {
        return 0;
    };
    let end = i + end_rel;
    if input[end + 1..].starts_with("Line:") {
        end + 1 + "Line:".len()
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `speech_plain.zig:75  test "plain redraw without controls
    /// preserves input without allocating"`.
    #[test]
    fn plain_redraw_without_controls_preserves_input_without_allocating() {
        let input = "  ordinary\ttext  ";
        let result = filter(&drama_allow::Policy::default(), input);
        assert!(matches!(result, Cow::Borrowed(_)));
        assert_eq!(result, input);
        assert_eq!(
            filter(&drama_allow::Policy::default(), "[sighs] hi"),
            "hi"
        );
    }

    /// Upstream: `speech_plain_test.zig:4  test "empty redraw list matches
    /// reference plain controls synthetic goldens"`.
    #[test]
    fn empty_redraw_list_matches_reference_plain_controls_synthetic_goldens() {
        let cases: [(&str, &str); 15] = [
            ("", ""),
            ("  ordinary\ttext  ", "  ordinary\ttext  "),
            ("[sighs] hello [unknown]", "hello"),
            ("a[[sighs]]b", "a ]b"),
            ("a[unclosed", "a[unclosed"),
            (
                "<WHISPER>text</WHISPER> [sighs]",
                "<WHISPER>text</WHISPER>",
            ),
            ("<soft>text</soft>.", "text ."),
            ("\t[sighs]a\n\n b\u{3000}c ", "a b c"),
            (
                "Direction: warm, then [slower]\nLine: [sighs] Hello <soft>there</soft>.",
                "Hello there .",
            ),
            (
                " Direction: note\nNotLine: text",
                " Direction: note\nNotLine: text",
            ),
            ("x[pause] [sighs](url) `[sad]`", "x (url) ` `"),
            ("你好[unknown]世界", "你好 世界"),
            ("end [sighs]", "end"),
            ("[sighs][laughs]", ""),
            ("[note <soft>x</soft>] tail", "tail"),
        ];
        for (input, want) in cases {
            assert_eq!(
                filter(&drama_allow::Policy::default(), input),
                want,
                "{input:?}"
            );
        }
    }

    /// Port-added: a non-empty policy delegates to the delivery allowlist.
    #[test]
    fn a_nonempty_policy_uses_the_delivery_allowlist() {
        let policy = drama_allow::parse("sighs").unwrap();
        assert_eq!(filter(&policy, "hi [sighs] [laughs] there"), "hi [sighs] there");
    }
}
