//! Where a reply's namespaced tool-call closers `</NAME:tool_call>` are, found
//! in one pass and kept by NAME.
//!
//! Port of `zig/src/server/tool_closers.zig` (40 lines).

use std::collections::HashMap;

/// A byte a namespaced opener's name may hold after its first.
pub fn name_byte(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'_' || ch >= 0x80 || ch == b'.' || ch == b'-'
}

/// One name's closers in order, and how many the searches have passed.
#[derive(Clone, Debug, Default)]
struct Seen {
    at: Vec<usize>,
    passed: usize,
}

/// The closers of one text by name, read at the first lookup.
pub struct Closers<'a> {
    text: &'a str,
    by_name: Option<HashMap<String, Seen>>,
}

impl<'a> Closers<'a> {
    pub fn new(text: &'a str) -> Closers<'a> {
        Closers {
            text,
            by_name: None,
        }
    }

    /// Every `</NAME:tool_call>` in `text`, NAME lowered (ASCII only, as the
    /// case-insensitive search compares).
    fn read(text: &str) -> HashMap<String, Seen> {
        let bytes = text.as_bytes();
        let mut by_name: HashMap<String, Seen> = HashMap::new();
        let mut pos = 0;
        while let Some(s) = text[pos..].find("</").map(|i| i + pos) {
            pos = s + 1;
            let mut j = s + 2;
            while j < bytes.len() && name_byte(bytes[j]) {
                j += 1;
            }
            let tail = &text[j..];
            let marker =
                tail.len() >= 11 && tail.as_bytes()[..11].eq_ignore_ascii_case(b":tool_call>");
            if !marker {
                continue;
            }
            by_name
                .entry(text[s + 2..j].to_ascii_lowercase())
                .or_default()
                .at
                .push(s);
        }
        by_name
    }

    /// Where `</name:tool_call>` (any case) first starts at or after `from`;
    /// `from` must not go down between calls.
    pub fn next(&mut self, name: &str, from: usize) -> Option<usize> {
        let text = self.text;
        let table = self.by_name.get_or_insert_with(|| Closers::read(text));
        let seen = table.get_mut(&name.to_ascii_lowercase())?;
        while seen.passed < seen.at.len() && seen.at[seen.passed] < from {
            seen.passed += 1;
        }
        seen.at.get(seen.passed).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closers are found by lowered name and searched forward only
    /// (tool_closers.zig:14-39).
    #[test]
    fn the_closers_are_found_by_name_and_passed_forward() {
        let text = "x</Foo:tool_call>y</bar:tool_call>z</FOO:tool_call>";
        let mut c = Closers::new(text);
        let first = c.next("foo", 0).unwrap();
        assert_eq!(first, 1);
        assert_eq!(c.next("foo", first + 1), Some(text.rfind("</FOO").unwrap()));
        // past the last, none
        assert_eq!(c.next("foo", text.len()), None);
        // another name, and an unknown one
        assert_eq!(c.next("bar", 0), Some(text.find("</bar").unwrap()));
        assert_eq!(c.next("none", 0), None);
        // a longer marker is not a closer
        let mut d = Closers::new("</foo:tool_callx>");
        assert_eq!(d.next("foo", 0), None);
        assert!(name_byte(b'.') && name_byte(b'\xc3') && !name_byte(b' '));
    }
}
