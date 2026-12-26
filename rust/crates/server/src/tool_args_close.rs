//! A tool call's arguments that max_tokens cut, closed as far as written: a
//! whole Messages reply needs an input object.
//!
//! Port of `zig/src/server/tool_args_close.zig` (112 lines, 1 test).

use serde_json::Value;

const MAX_DEPTH: usize = 64;
/// The last points a cut may close at, newest first when tried.
const KEPT: usize = 8;

/// A place the text can be closed: its length, the closers it needs, a cut
/// string to end first.
///
/// Upstream: `Point` (tool_args_close.zig:10).
#[derive(Clone)]
struct Point {
    len: usize,
    closers: [u8; MAX_DEPTH],
    n: usize,
    string: bool,
}

impl Default for Point {
    fn default() -> Point {
        Point {
            len: 0,
            closers: [0; MAX_DEPTH],
            n: 0,
            string: false,
        }
    }
}

fn mark(ring: &mut [Point; KEPT], count: &mut usize, len: usize, open: &[u8], string: bool) {
    let p = &mut ring[*count % KEPT];
    p.len = len;
    p.n = open.len();
    p.string = string;
    p.closers[..open.len()].copy_from_slice(open);
    *count += 1;
}

/// `text`, a cut JSON object, closed where it parses: in its cut string value,
/// else after its last whole member.
///
/// Upstream: `close` (tool_args_close.zig:13).
pub fn close(text: &str) -> Option<Value> {
    let bytes = text.as_bytes();
    let mut stack = [0u8; MAX_DEPTH];
    let mut keys = [false; MAX_DEPTH]; // an object's next string is a key
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    let mut key_string = false;
    let mut ring: [Point; KEPT] = std::array::from_fn(|_| Point::default());
    let mut count = 0usize;
    let start = bytes
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))?;
    if bytes[start] != b'{' {
        return None;
    }
    for (i, &ch) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escape {
                escape = false;
            } else if ch == b'\\' {
                escape = true;
                continue;
            } else if ch == b'"' {
                in_string = false;
                if !key_string {
                    mark(&mut ring, &mut count, i + 1, &stack[..depth], false);
                }
                continue;
            }
            if !key_string {
                // a cut escape or UTF-8 fails to parse
                mark(&mut ring, &mut count, i + 1, &stack[..depth], true);
            }
            continue;
        }
        match ch {
            b'{' | b'[' => {
                if depth == MAX_DEPTH {
                    return None;
                }
                stack[depth] = if ch == b'{' { b'}' } else { b']' };
                keys[depth] = ch == b'{';
                depth += 1;
                mark(&mut ring, &mut count, i + 1, &stack[..depth], false);
            }
            b'}' | b']' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                mark(&mut ring, &mut count, i + 1, &stack[..depth], false);
            }
            b'"' => {
                in_string = true;
                key_string = depth > 0 && keys[depth - 1];
                if !key_string {
                    mark(&mut ring, &mut count, i + 1, &stack[..depth], true);
                }
            }
            b':' => {
                if depth > 0 {
                    keys[depth - 1] = false;
                }
            }
            b',' if depth > 0 => {
                // a whole member or element before it
                mark(&mut ring, &mut count, i, &stack[..depth], false);
                keys[depth - 1] = stack[depth - 1] == b'}';
            }
            b',' => {}
            _ => {}
        }
    }
    let mut tried = 0usize;
    while tried < count.min(KEPT) {
        let p = &ring[(count - 1 - tried) % KEPT];
        let mut buf = String::new();
        buf.push_str(&text[..p.len.min(text.len())]);
        if p.string {
            buf.push('"');
        }
        for j in (0..p.n).rev() {
            buf.push(p.closers[j] as char);
        }
        if let Ok(v) = serde_json::from_str::<Value>(&buf) {
            if v.is_object() {
                return Some(v);
            }
        }
        tried += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_closed(want: Option<&str>, text: &str) {
        let got = close(text);
        match want {
            None => assert!(got.is_none(), "expected none for {text:?}, got {got:?}"),
            Some(w) => {
                let v = got.unwrap_or_else(|| panic!("expected closed for {text:?}"));
                assert_eq!(serde_json::to_string(&v).unwrap(), w);
            }
        }
    }

    /// Upstream: `tool_args_close.zig:88  test "cut arguments close inside the cut string value, or after the last whole member"`.
    #[test]
    fn cut_arguments_close_inside_the_cut_string_value_or_after_the_last_whole_member() {
        expect_closed(
            Some("{\"path\":\"notes.txt\",\"content\":\"The history of\"}"),
            "{\"path\": \"notes.txt\", \"content\": \"The history of",
        );
        expect_closed(
            Some("{\"path\":\"notes.txt\"}"),
            "{\"path\": \"notes.txt\", \"cont",
        );
        expect_closed(
            Some("{\"path\":\"notes.txt\"}"),
            "{\"path\": \"notes.txt\", \"content\":",
        );
        expect_closed(
            Some("{\"path\":\"notes.txt\"}"),
            "{\"path\": \"notes.txt\", \"n\": 12",
        );
        expect_closed(
            Some("{\"a\":[1,{\"b\":\"x\"}]}"),
            "{\"a\": [1, {\"b\": \"x\"}",
        );
        expect_closed(Some("{\"a\":[1,2]}"), "{\"a\": [1, 2, tr");
        expect_closed(Some("{\"s\":\"line\\n\"}"), "{\"s\": \"line\\n\\");
        expect_closed(Some("{\"s\":\"x\"}"), "{\"s\": \"x\\u00");
        expect_closed(Some("{}"), "{");
        expect_closed(None, "");
        expect_closed(None, "[1, 2");
    }
}
