//! GLM's complete-envelope scan and argument deltas; token-cut callers retain the incremental parser.
//!
//! Port of `zig/src/server/tool_glm_stream.zig` (253 lines). The Zig `anytype`
//! streamer becomes a concrete [`crate::tool_stream::Streamer`] host: the
//! production `Streamer` owns the `Glm` state and calls [`feed`]/[`cut`].

use crate::reply_text::{
    char_count, is_space_byte, partial_tag, py_lstrip, py_strip,
};
use crate::tool_json_close::Closer;
use crate::tool_stream::Streamer;
use serde_json::Value;

const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VALUE_OPEN: &str = "<arg_value>";
const VALUE_CLOSE: &str = "</arg_value>";
const CALL_CLOSE: &str = "</tool_call>";

/// What the Streamer does after the GLM state machine ran: go on, wait for text, or send the call whole.
///
/// Upstream: `Next` (tool_glm_stream.zig:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    More,
    Wait,
    Unstreamable,
    Outside,
}

/// A GLM call's place: the header's decision, or one of its key-value pairs.
///
/// Upstream: `Stage` (tool_glm_stream.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Decide,
    Keys,
    Key,
    Value,
}

/// The GLM call the Streamer is inside; every field is an index into the reply text, resumed and never rescanned.
///
/// Upstream: `Glm` (tool_glm_stream.zig:18).
#[derive(Clone, Debug)]
pub struct Glm {
    /// the payload's first byte, after ``<tool_call>``
    pub base: usize,
    /// where the header's tag scan resumes
    pub scan: usize,
    /// where the lone closers' tag counts resume
    pub counted: usize,
    /// ``<arg_key>``s before ``counted``
    pub opens: usize,
    /// ``</arg_key>``s before ``counted``
    pub closes: usize,
    pub stage: Stage,
    /// the last pair's end: a repaired key's word starts at or after it
    pub seg: usize,
    /// the key's first byte
    pub key_text: usize,
    /// where the ``</arg_key>`` search resumes
    pub key_from: usize,
    /// the value's first byte
    pub value_from: usize,
    /// no ``</arg_value>`` starts before here
    pub value_scanned: usize,
    /// the value's next byte to send
    pub value_sent: usize,
    pub closer: Closer,
}

impl Default for Glm {
    fn default() -> Self {
        Glm {
            base: 0,
            scan: 0,
            counted: 0,
            opens: 0,
            closes: 0,
            stage: Stage::Decide,
            seg: 0,
            key_text: 0,
            key_from: 0,
            value_from: 0,
            value_scanned: 0,
            value_sent: 0,
            closer: Closer::default(),
        }
    }
}

impl Glm {
    /// A GLM call opened at `base`: the fields `tool_stream.zig:209` sets.
    pub fn at(base: usize) -> Glm {
        Glm {
            base,
            scan: base,
            counted: 0,
            opens: 0,
            closes: 0,
            stage: Stage::Decide,
            seg: 0,
            key_text: 0,
            key_from: 0,
            value_from: 0,
            value_scanned: 0,
            value_sent: 0,
            closer: Closer {
                at: base,
                ..Closer::default()
            },
        }
    }
}

/// The complete envelope's end, using the final parser's closer rules and no header-length cutoff.
///
/// Upstream: `complete` (tool_glm_stream.zig:37).
pub fn complete(g: &mut Glm, text: &str) -> Option<usize> {
    let end = g.closer.next(text)?;
    Some(end + CALL_CLOSE.len())
}

/// JSON-led, Gemma and XML payloads keep their existing streaming and length-cut paths.
///
/// Upstream: `candidate` (tool_glm_stream.zig:43).
pub fn candidate(g: &Glm, text: &str) -> bool {
    let rest = py_lstrip(&text[g.base.min(text.len())..]);
    if rest.is_empty() || rest.as_bytes()[0] == b'<' {
        return false;
    }
    for lead in ["{", "[", "call:", ":"] {
        if rest.starts_with(lead) {
            return false;
        }
    }
    true
}

/// The reply's ``text`` so far: the deltas the open GLM call adds, and what the Streamer should do next.
///
/// Upstream: `feed` (tool_glm_stream.zig:52).
pub fn feed(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    loop {
        let next = match s.glm.stage {
            Stage::Decide => decide(s, text, out),
            Stage::Keys => keys(s, text, out),
            Stage::Key => key(s, text, out),
            Stage::Value => value(s, text, out),
        };
        if next != Next::More {
            return next;
        }
    }
}

/// The cut the reply's end left inside a value: the bytes held back for a closer that never came.
///
/// Upstream: `cut` (tool_glm_stream.zig:66).
pub fn cut(s: &mut Streamer, text: &str, out: &mut Vec<Value>) {
    if s.glm.stage != Stage::Value {
        return;
    }
    let tail = &text[s.glm.value_from.min(text.len())..];
    let end = text.len() - partial_tag(tail, VALUE_CLOSE);
    send_value(s, text, end, out);
    if s.typed {
        out.push(s.args(&s.buffer));
    }
    s.pos = end;
}

/// The value's bytes from ``value_sent`` to ``end``: out escaped, or into the buffer a typed value decodes.
fn send_value(s: &mut Streamer, text: &str, end: usize, out: &mut Vec<Value>) {
    if end <= s.glm.value_sent {
        return;
    }
    let piece = &text[s.glm.value_sent..end];
    if s.typed {
        s.buffer.push_str(piece);
    } else {
        out.push(s.args(&s.esc(piece)));
    }
    s.glm.value_sent = end;
}

/// The header's decision: the name before the first ``<arg_key>`` streams when it names an offered tool.
fn decide(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let mut at = s.glm.scan.max(s.glm.base);
    loop {
        let Some(i) = find_char_pos(text, at, b'<') else {
            s.glm.scan = text.len();
            if char_count(&text[s.glm.base.min(text.len())..]) > 256 {
                return Next::Unstreamable;
            }
            return Next::Wait;
        };
        let rest = &text[i..];
        if rest.starts_with(KEY_OPEN) {
            let raw = py_strip(&text[s.glm.base.min(text.len())..i]);
            if raw.is_empty()
                || raw.bytes().any(|b| matches!(b, b'<' | b'>' | b'\n' | b'\r'))
            {
                return Next::Unstreamable;
            }
            for lead in ["{", "[", "call:", ":"] {
                if raw.starts_with(lead) {
                    return Next::Unstreamable;
                }
            }
            let Some(name) = s.known.get(&raw.to_ascii_lowercase()).cloned() else {
                return Next::Unstreamable;
            };
            s.begin(&name, out);
            s.state = crate::tool_stream::State::Glm;
            s.glm.key_text = i + KEY_OPEN.len();
            s.glm.key_from = i + KEY_OPEN.len();
            s.pos = i + KEY_OPEN.len();
            s.glm.stage = Stage::Key;
            return Next::More;
        }
        if rest.starts_with(KEY_CLOSE) {
            return Next::Unstreamable;
        }
        if rest[..CALL_CLOSE.len().min(rest.len())].eq_ignore_ascii_case(CALL_CLOSE) {
            return Next::Unstreamable;
        }
        if prefix(rest, KEY_OPEN)
            || prefix(rest, KEY_CLOSE)
            || prefix_ignore_case(rest, CALL_CLOSE)
        {
            s.glm.scan = i;
            return Next::Wait;
        }
        at = i + 1;
    }
}

/// Between pairs: the next ``<arg_key>``, a lone ``</arg_key>`` repairGlmKeys reads as a key, or the envelope's end.
fn keys(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let mut at = s.pos.min(text.len());
    loop {
        let Some(i) = find_char_pos(text, at, b'<') else {
            s.pos = text.len();
            return Next::Wait;
        };
        let rest = &text[i..];
        if rest.starts_with(KEY_OPEN) {
            s.glm.key_text = i + KEY_OPEN.len();
            s.glm.key_from = i + KEY_OPEN.len();
            s.pos = i + KEY_OPEN.len();
            s.glm.stage = Stage::Key;
            return Next::More;
        }
        if rest.starts_with(KEY_CLOSE) {
            let word = if lone_key_repaired(s, text, i) {
                repair_word(s, text, i)
            } else {
                None
            };
            if let Some(w) = word {
                s.glm.key_text = w;
                s.glm.key_from = w;
                s.pos = w;
                s.glm.stage = Stage::Key;
                return Next::More;
            }
            at = i + KEY_CLOSE.len();
            continue;
        }
        if rest[..CALL_CLOSE.len().min(rest.len())].eq_ignore_ascii_case(CALL_CLOSE) {
            return end_call(s, i, out);
        }
        if prefix(rest, KEY_OPEN)
            || prefix(rest, KEY_CLOSE)
            || prefix_ignore_case(rest, CALL_CLOSE)
        {
            s.pos = i;
            return Next::Wait;
        }
        at = i + 1;
    }
}

/// Whether ``repairGlmKeys`` repairs the lone ``</arg_key>`` at ``i``: closers outnumber openers through it.
fn lone_key_repaired(s: &mut Streamer, text: &str, i: usize) -> bool {
    if s.glm.counted < s.glm.base {
        s.glm.counted = s.glm.base;
    }
    let span = &text[s.glm.counted..i];
    s.glm.opens += span.matches(KEY_OPEN).count();
    s.glm.closes += span.matches(KEY_CLOSE).count();
    s.glm.counted = i;
    s.glm.closes + 1 > s.glm.opens
}

/// The envelope's closer ends the call: its arguments' JSON closes, or is ``{}`` when it made no pair.
fn end_call(s: &mut Streamer, at: usize, out: &mut Vec<Value>) -> Next {
    let fragment = if s.args_open { "}" } else { "{}" };
    out.push(s.args(fragment));
    s.pos = at + CALL_CLOSE.len();
    s.searched = s.pos;
    s.state = crate::tool_stream::State::Outside;
    Next::Outside
}

/// Where the word repairGlmKeys puts back ahead of the lone ``</arg_key>`` at ``i`` starts, or null.
fn repair_word(s: &Streamer, text: &str, i: usize) -> Option<usize> {
    let mut e = i;
    while e > s.glm.seg && is_space_byte(text.as_bytes()[e - 1]) {
        e -= 1;
    }
    let mut w = e;
    while w > s.glm.seg && !is_space_byte(text.as_bytes()[w - 1]) {
        w -= 1;
    }
    if w < e { Some(w) } else { None }
}

/// A pair's key: its ``</arg_key>`` is the first one an ``<arg_value>`` follows, as ``glmCall`` finds it.
fn key(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let mut from = s.glm.key_from.min(text.len());
    loop {
        let Some(ke) = find_pos(text, from, KEY_CLOSE) else {
            let Some(ce) = find_ignore_case_pos(text, from, CALL_CLOSE) else {
                s.glm.key_from = from.max(text.len().saturating_sub(CALL_CLOSE.len() - 1));
                return Next::Wait;
            };
            return end_call(s, ce, out);
        };
        if let Some(ce) = find_ignore_case_pos(text, from, CALL_CLOSE) {
            if ce < ke {
                return end_call(s, ce, out);
            }
        }
        let mut j = ke + KEY_CLOSE.len();
        while j < text.len() && is_space_byte(text.as_bytes()[j]) {
            j += 1;
        }
        if j == text.len() {
            s.glm.key_from = ke;
            return Next::Wait;
        }
        if text[j..].starts_with(VALUE_OPEN) {
            let name = py_strip(&text[s.glm.key_text..ke]);
            let schema = crate::tool_params::schema_of(&s.schemas, &s.current, name);
            s.typed = crate::tool_params::schema_takes_json(&schema);
            s.value_schema = schema;
            s.buffer.clear();
            let quoted = serde_json::to_string(name).unwrap_or_default();
            let fragment = format!(
                "{}{quoted}{}",
                if s.args_open { "," } else { "{" },
                if s.typed { ":" } else { ":\"" },
            );
            out.push(s.args(&fragment));
            s.args_open = true;
            s.glm.value_from = j + VALUE_OPEN.len();
            s.glm.value_scanned = s.glm.value_from;
            s.glm.value_sent = s.glm.value_from;
            s.pos = s.glm.value_from;
            s.glm.stage = Stage::Value;
            return Next::More;
        }
        if VALUE_OPEN.starts_with(&text[j..]) {
            s.glm.key_from = ke;
            return Next::Wait;
        }
        from = ke + 1;
    }
}

/// A pair's value: a string's JSON bytes as they arrive, or the JSON of a typed value at its closer.
fn value(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let from = s
        .glm
        .value_from
        .min(text.len())
        .max(s.glm.value_scanned.saturating_sub(VALUE_CLOSE.len() - 1));
    let found = find_pos(text, from, VALUE_CLOSE);
    // a value that ran into the next pair is malformed: the whole reply keeps the envelope's text (#2801)
    if let Some(next) = find_pos(text, from, KEY_OPEN) {
        if found.is_none_or(|e| next < e) {
            return Next::Unstreamable;
        }
    }
    let tail = &text[s.glm.value_from.min(text.len())..];
    let held = partial_tag(tail, VALUE_CLOSE).max(partial_tag(tail, KEY_OPEN));
    let end = match found {
        Some(e) => e,
        None => text.len() - held,
    };
    send_value(s, text, end, out);
    let Some(found) = found else {
        s.glm.value_scanned = text.len();
        s.pos = end;
        return Next::Wait;
    };
    if s.typed {
        let v = crate::tool_params::decode(&s.buffer, &s.value_schema, false);
        let text = serde_json::to_string(&v).unwrap_or_default();
        out.push(s.args(&text));
    } else {
        out.push(s.args("\""));
    }
    s.pos = found + VALUE_CLOSE.len();
    s.glm.seg = s.pos;
    s.glm.stage = Stage::Keys;
    Next::More
}

/// ``rest`` is the start of ``tag`` but not all of it.
fn prefix(rest: &str, tag: &str) -> bool {
    rest.len() < tag.len() && tag.starts_with(rest)
}

/// ``prefix`` of a tag whose case does not matter, in any case.
fn prefix_ignore_case(rest: &str, tag: &str) -> bool {
    !rest.is_empty() && rest.len() < tag.len() && tag[..rest.len()].eq_ignore_ascii_case(rest)
}

/// The schema's JSON-taking kinds: any type other than a lone string (tool_kinds.takesJson).
#[cfg(test)]
fn schema_takes_json(schema: &Value) -> bool {
    fn non_string(kind: &Value) -> bool {
        kind.as_str().is_some_and(|s| s != "string")
    }
    match schema.get("type") {
        Some(Value::String(_)) => schema.get("type").is_some_and(non_string),
        Some(Value::Array(list)) => list.iter().any(non_string),
        _ => false,
    }
}

fn find_char_pos(text: &str, from: usize, ch: u8) -> Option<usize> {
    if from >= text.len() {
        return None;
    }
    text.as_bytes()[from..]
        .iter()
        .position(|&b| b == ch)
        .map(|at| at + from)
}

fn find_pos(text: &str, from: usize, needle: &str) -> Option<usize> {
    if from > text.len() {
        return None;
    }
    text[from..].find(needle).map(|at| at + from)
}

fn find_ignore_case_pos(text: &str, from: usize, needle: &str) -> Option<usize> {
    if from > text.len() {
        return None;
    }
    let low = text.as_bytes()[from..].to_ascii_lowercase();
    low.windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
        .map(|p| p + from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_parse::parse;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object",
                "properties": {"q": {"type": "string"}, "n": {"type": "integer"}, "tags": {"type": "array"}, "obj": {"type": "object"}}}}}),
            json!({"type": "function", "function": {"name": "write_file", "parameters": {"type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "limit": {"type": "integer"}}}}}),
        ]
    }

    fn streamed(tools: &[Value], pieces: &[&str]) -> Vec<Value> {
        let mut s = Streamer::new(tools);
        let mut out = Vec::new();
        for p in pieces {
            s.feed(p, &mut out);
        }
        if let Some(last) = pieces.last() {
            s.finish(last, &mut out);
        }
        out
    }

    fn joined(deltas: &[Value]) -> String {
        let mut out = String::new();
        for d in deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                out.push_str(one["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
        out
    }

    fn headers(deltas: &[Value]) -> usize {
        let mut n = 0;
        for d in deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                if one.get("id").is_some() {
                    n += 1;
                }
            }
        }
        n
    }

    fn whole(tools: &[Value], text: &str) -> String {
        let calls = parse(text, tools, None).calls.unwrap_or_default();
        let mut out = String::new();
        for c in calls {
            out.push_str(c["function"]["arguments"].as_str().unwrap_or(""));
        }
        out
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:96): a GLM
    /// call's two thousand byte value commits only after its envelope closes.
    /// Upstream: tool_glm_stream_test.zig:96.
    #[test]
    fn a_glm_calls_two_thousand_byte_value_commits_only_after_its_envelope_closes() {
        let tools = tools();
        let value = "x".repeat(2000);
        let text = format!(
            "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value>\
             <arg_key>content</arg_key><arg_value>{value}</arg_value></tool_call>"
        );
        let mut s = Streamer::new(&tools);
        let mut out = Vec::new();
        let mut early = 0;
        let mut at = 0;
        while at < text.len() {
            at = (at + 3).min(text.len());
            s.feed(&text[..at], &mut out);
            if at < text.len() {
                early = out.len();
            }
        }
        assert_eq!(headers(&out), 1);
        assert!(out.len() > 2);
        assert_eq!(early, 0);
        assert_eq!(whole(&tools, &text), joined(&out));
        assert!(!s.open());
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:120): a GLM
    /// call's stream survives every byte boundary. Upstream: tool_glm_stream_test.zig:120.
    #[test]
    fn a_glm_calls_stream_survives_every_byte_boundary() {
        let tools = tools();
        let texts = [
            "<tool_call>\nlookup<arg_key>q</arg_key><arg_value>h\u{e9}llo < 2 \"fast\"</arg_value><arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value><arg_key>obj</arg_key><arg_value>{\"k\": 1, \"j\": [1, 2]}</arg_value> key</arg_key><arg_value>3</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>a<arg_key>b</arg_key><arg_value>1</arg_value> w</arg_key><arg_value>2</arg_value></tool_call>",
        ];
        for text in texts {
            let expected = whole(&tools, text);
            let one = streamed(&tools, &[text]);
            for boundary in 0..=text.len() {
                if !text.is_char_boundary(boundary) {
                    continue;
                }
                let pieces = streamed(&tools, &[&text[..boundary], text]);
                assert_eq!(headers(&pieces), 1);
                assert_eq!(headers(&one), headers(&pieces));
                assert_eq!(expected, joined(&pieces), "boundary {boundary} of {text:?}");
            }
        }
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:144): GLM cases
    /// stream the arguments the whole reply parses. Upstream: tool_glm_stream_test.zig:144.
    #[test]
    fn glm_cases_stream_the_arguments_the_whole_reply_parses() {
        let tools = tools();
        let cases = [
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value><arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value><arg_key>obj</arg_key><arg_value>{\"k\": 1, \"j\": [1, 2]}</arg_value></tool_call>",
            "<tool_call>\nlookup\n<arg_key>\nq\n</arg_key>\n<arg_value>\nfast\n</arg_value>\n</tool_call>",
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value> and 1 < 2\n<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>a\"b</arg_key><arg_value>x</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>h\u{e9}llo \u{1f600}</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value> key</arg_key><arg_value>3</arg_value></tool_call>",
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value></tool_call> then some prose",
            "<tool_call>lookup<arg_key>q</arg_key></tool_call>",
            "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value><arg_key>n</arg_key></tool_call>",
        ];
        for text in cases {
            let expected = whole(&tools, text);
            let one = streamed(&tools, &[text]);
            assert_eq!(headers(&one), 1, "{text:?}");
            assert_eq!(expected, joined(&one), "{text:?}");
            let mut boundary = 0;
            while boundary <= text.len() {
                if text.is_char_boundary(boundary) {
                    let pieces = streamed(&tools, &[&text[..boundary], text]);
                    assert_eq!(expected, joined(&pieces), "boundary {boundary} of {text:?}");
                }
                boundary += 7;
            }
        }
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:177): a repeated
    /// GLM key commits the final value; XML keeps its existing pair deltas.
    /// Upstream: tool_glm_stream_test.zig:177.
    #[test]
    fn a_repeated_glm_key_commits_the_final_value_and_xml_keeps_its_pair_deltas() {
        let tools = tools();
        let cases = [
            ("<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value><arg_key>q</arg_key><arg_value>b</arg_value></tool_call>", "{\"q\":\"b\"}"),
            ("<tool_call>\n<function=lookup>\n<parameter=q>\na\n</parameter>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>", "{\"q\":\"a\",\"q\":\"b\"}"),
        ];
        for (text, want) in cases {
            let deltas = streamed(&tools, &[text]);
            assert_eq!(headers(&deltas), 1);
            assert_eq!(joined(&deltas), want);
            assert_eq!(whole(&tools, text), "{\"q\":\"b\"}");
        }
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:197): a GLM
    /// envelope the stream cannot stream sends nothing and leaves the finish
    /// its calls. Upstream: tool_glm_stream_test.zig:197.
    #[test]
    fn a_glm_envelope_the_stream_cannot_stream_sends_nothing() {
        let tools = tools();
        let cases = [
            "<tool_call>launch<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>",
            "<tool_call>lookup</tool_call>",
            "<tool_call>call:lookup{q}</tool_call>",
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>",
            "<tool_call>look<up<arg_key>q</arg_key>x<arg_value>y</arg_value></tool_call>",
        ];
        for text in cases {
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            s.feed(text, &mut out);
            assert!(!s.streamed(), "{text:?}");
            assert_eq!(out.len(), 0, "{text:?}");
        }
        assert_eq!(whole(&tools, cases[0]), "");
        assert_eq!(whole(&tools, cases[1]), "{}");
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:272): a cut GLM
    /// value replays from the stream as tool_glm_cut cuts it.
    /// Upstream: tool_glm_stream_test.zig:272.
    #[test]
    fn a_cut_glm_value_replays_from_the_stream() {
        let tools = tools();
        let cases = [
            (
                "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value><arg_key>content</arg_key><arg_value>The history of",
                "{\"path\":\"notes.txt\",\"content\":\"The history of",
            ),
            (
                "<tool_call>write_file<arg_key>limit</arg_key><arg_value>12",
                "{\"limit\":12",
            ),
        ];
        for (text, want) in cases {
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            s.finish_cut(text, &mut out);
            assert!(s.open());
            assert_eq!(joined(&out), want);
        }
    }

    /// **Port-added** (adapted from tool_glm_stream_test.zig:249): a GLM
    /// call the end token left open completes as its closing markup completes it.
    /// Upstream: tool_glm_stream_test.zig:249.
    #[test]
    fn a_glm_call_the_end_token_left_open_completes_as_its_closing_markup_completes_it() {
        let tools = tools();
        let open = "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value><arg_key>content</arg_key><arg_value>The history";
        let tail = crate::tool_parse::close_call(open, &tools);
        assert_eq!(tail, "</arg_value></tool_call>");
        let closed = format!("{open}{tail}");
        let deltas = streamed(&tools, &[open, &closed]);
        assert_eq!(headers(&deltas), 1);
        assert_eq!(
            joined(&deltas),
            "{\"path\":\"notes.txt\",\"content\":\"The history\"}"
        );
        assert_eq!(whole(&tools, &closed), joined(&deltas));
    }

    /// Port-added: `schema_takes_json` treats all but a lone string as JSON
    /// typed, matching tool_kinds.takesJson on the offered schemas.
    #[test]
    fn schema_takes_json_is_false_only_for_strings_or_unknown() {
        assert!(!schema_takes_json(&json!({"type": "string"})));
        assert!(!schema_takes_json(&json!({})));
        assert!(schema_takes_json(&json!({"type": "integer"})));
        assert!(schema_takes_json(&json!({"type": "array"})));
        assert!(schema_takes_json(&json!({"type": ["string", "integer"]})));
        assert!(!schema_takes_json(&json!({"type": ["string"]})));
    }
}
