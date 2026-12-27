//! DeepSeek-V4.1 replies: reasoning, content and DSML tool calls, whole
//! (`parse`) or streamed (`Stream`), lenient.
//!
//! Port of `zig/src/families/deepseek_v41/serve/tools.zig` (416 lines).

use std::collections::HashSet;

use serde_json::Value;

pub use crate::tool_scan::{py_strip, Match, THINK_END};
pub use crate::tool_stream::{Delta, Stream};
use crate::tool_scan::{block_tag, invoke_end, invoke_open, param_in};
pub use crate::tool_types::{closed_json, param_value, schema_types, typed_value};
use crate::tool_types::fragment;

fn as_str(b: &[u8]) -> &str {
    std::str::from_utf8(b).expect("ascii-delimited slice of a reply stays UTF-8")
}

/// One call argument: its key and typed value.
///
/// Upstream: `tools.zig:25  pub const Arg`.
#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub key: String,
    pub value: Value,
}

/// A DSML call.
///
/// Upstream: `tools.zig:27  pub const Call`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Vec<Arg>,
    pub closed: bool,
}

impl Call {
    /// The arguments as compact JSON (`{}` without any).
    ///
    /// Upstream: `tools.zig:33  Call.arguments`.
    #[must_use]
    pub fn arguments(&self) -> String {
        if self.args.is_empty() {
            return "{}".to_owned();
        }
        let mut out = String::new();
        for (i, arg) in self.args.iter().enumerate() {
            fragment(&mut out, i == 0, &arg.key, &arg.value);
        }
        out.push('}');
        out
    }
}

/// A new call's id (`call_` + 24 hex in the server); `index` counts the
/// reply's calls.
///
/// Upstream: `tools.zig:45  pub const IdSource`.
#[derive(Default)]
pub struct IdSource {
    make: Option<Box<dyn Fn(usize) -> String>>,
}

impl std::fmt::Debug for IdSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IdSource")
    }
}

impl IdSource {
    /// A source with a custom maker.
    pub fn custom(make: impl Fn(usize) -> String + 'static) -> IdSource {
        IdSource {
            make: Some(Box::new(make)),
        }
    }

    /// The id for the reply's `index`-th call.
    ///
    /// Upstream: `tools.zig:51  IdSource.counted`.
    #[must_use]
    pub fn make(&self, index: usize) -> String {
        match &self.make {
            Some(f) => f(index),
            None => format!("call_{index}"),
        }
    }
}

/// The offered tools by name: their parameter properties, for typing values
/// and matching names.
///
/// Upstream: `tools.zig:59  pub const Tools`.
#[derive(Clone, Debug)]
pub struct Tools {
    pub names: Vec<String>,
    pub props: Vec<Option<Value>>,
    /// Calls to tools not offered go out as calls; false keeps them in the
    /// content.
    pub unknown_calls: bool,
}

impl Default for Tools {
    fn default() -> Self {
        Tools {
            names: Vec::new(),
            props: Vec::new(),
            unknown_calls: true,
        }
    }
}

impl Tools {
    /// Upstream: `tools.zig:66  Tools.init`.
    #[must_use]
    pub fn init(tools: &[Value]) -> Tools {
        let mut out = Tools::default();
        for t in tools {
            let Some(obj) = t.as_object() else { continue };
            let f = match obj.get("function") {
                Some(inner) if inner.is_object() => inner,
                _ => t,
            };
            let Some(n) = f.get("name") else { continue };
            if !crate::serve_json::truthy(n) {
                continue;
            }
            let name = match n {
                Value::String(s) => s.clone(),
                Value::Number(num) if num.is_i64() || num.is_u64() => num.to_string(),
                _ => crate::serve_json::dumps(n, false, false),
            };
            let params = f.get("parameters").unwrap_or(&Value::Null);
            let properties: Option<Value> = if params.is_object() {
                params
                    .get("properties")
                    .filter(|p| crate::serve_json::truthy(p))
                    .cloned()
            } else {
                None
            };
            // later tools of the same name replace earlier ones, as a dict does
            if let Some(i) = out.names.iter().position(|seen| *seen == name) {
                out.props[i] = properties;
            } else {
                out.names.push(name);
                out.props.push(properties);
            }
        }
        out
    }

    /// Upstream: `tools.zig:93  Tools.offered`.
    #[must_use]
    pub fn offered(&self) -> bool {
        !self.names.is_empty()
    }

    /// The offered name a call means: exact, else case-insensitive, else its
    /// last `::` part.
    ///
    /// Upstream: `tools.zig:98  Tools.known`.
    #[must_use]
    pub fn known(&self, name: &str) -> Option<usize> {
        for (i, n) in self.names.iter().enumerate() {
            if n == name {
                return Some(i);
            }
        }
        let mut found: Option<usize> = None;
        for (i, n) in self.names.iter().enumerate() {
            if n.eq_ignore_ascii_case(name) {
                found = Some(i); // the last of equal lower-case names
            }
        }
        if found.is_some() {
            return found;
        }
        let tail = name.rfind("::").map_or(name, |p| &name[p + 2..]);
        for (i, n) in self.names.iter().enumerate() {
            if n.eq_ignore_ascii_case(tail) {
                found = Some(i);
            }
        }
        found
    }

    /// The name a call goes out under: the offered name it means, else its own
    /// (None for an empty one).
    ///
    /// Upstream: `tools.zig:117  Tools.resolve`.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<String> {
        if let Some(i) = self.known(name) {
            return Some(self.names[i].clone());
        }
        if self.unknown_calls && !name.is_empty() {
            Some(name.to_owned())
        } else {
            None
        }
    }

    /// Upstream: `tools.zig:123  Tools.prop`.
    #[must_use]
    pub fn prop(&self, call_name: &str, key: &str) -> Option<Value> {
        let i = self.known(call_name)?;
        let p = self.props[i].as_ref()?;
        p.as_object().and_then(|o| o.get(key)).cloned()
    }
}

/// One invoke's parameters read up to `stop`, the first of each name kept.
fn read_params(
    s: &str,
    stop: usize,
    tools: &Tools,
    call: &mut Call,
    seen: &mut HashSet<String>,
    pos: &mut usize,
) {
    while let Some(p) = param_in(s.as_bytes(), *pos, stop) {
        *pos = p.end;
        let name = as_str(p.name).to_owned();
        if seen.contains(&name) {
            continue;
        }
        seen.insert(name.clone());
        let raw = as_str(p.raw);
        let prop = tools.prop(&call.name, &name);
        let value = param_value(raw, p.string, prop.as_ref());
        call.args.push(Arg { key: name, value });
    }
}

/// The invokes of a calls block's body `s[from..to]`.
fn read_calls(
    s: &str,
    from: usize,
    to: usize,
    tools: &Tools,
    ids: &IdSource,
    first_index: usize,
    out: &mut Vec<Call>,
) {
    let mut pos = from;
    while let Some(m) = invoke_open(s.as_bytes(), pos, to) {
        let end = invoke_end(s.as_bytes(), m.m.end, to);
        let nxt = invoke_open(s.as_bytes(), m.m.end, to);
        let stop = match (end, nxt) {
            (Some(e), None) => e.start,
            (Some(e), Some(n)) => e.start.min(n.m.start),
            (None, Some(n)) => n.m.start,
            (None, None) => to,
        };
        let mut call = Call {
            id: ids.make(first_index + out.len()),
            name: as_str(m.name).to_owned(),
            args: Vec::new(),
            closed: false,
        };
        let mut seen: HashSet<String> = HashSet::new();
        let mut p = m.m.end;
        read_params(s, stop, tools, &mut call, &mut seen, &mut p);
        call.closed = end.is_some_and(|e| stop == e.start);
        let closed = call.closed;
        out.push(call);
        pos = if closed {
            end.map_or(stop, |e| e.end)
        } else {
            stop
        };
        if !closed && nxt.is_none() {
            break;
        }
    }
}

/// A finished reply's parts.
///
/// Upstream: `tools.zig:159  pub const Reply`.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<Call>,
}

/// Where reasoning ends and the rest starts.
///
/// Upstream: `tools.zig:165  const Split`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split<'a> {
    pub reasoning: &'a str,
    pub rest_at: usize,
}

/// (reasoning, where the rest starts).
///
/// Upstream: `tools.zig:167  pub fn split`.
#[must_use]
pub fn split<'a>(
    text: &'a str,
    thinking: bool,
    end: Option<usize>,
    blk: Option<Match>,
) -> Split<'a> {
    if !thinking {
        return Split {
            reasoning: "",
            rest_at: 0,
        };
    }
    if let Some(e) = end {
        if blk.is_none_or(|b| e < b.start) {
            return Split {
                reasoning: &text[..e],
                rest_at: e + THINK_END.len(),
            };
        }
    }
    if let Some(b) = blk {
        let head = &text[..b.start];
        let r = head
            .strip_suffix("\n\n")
            .unwrap_or_else(|| head.trim_end_matches('\n'));
        return Split {
            reasoning: r,
            rest_at: r.len(),
        };
    }
    Split {
        reasoning: text,
        rest_at: text.len(),
    }
}

/// A finished reply's parts (end-of-sentence tokens already removed).
///
/// Upstream: `tools.zig:182  pub fn parse`.
#[must_use]
pub fn parse(text: &str, thinking: bool, tools: &Tools, ids: &IdSource) -> Reply {
    let sp = split(
        text,
        thinking,
        text.find(THINK_END),
        block_tag(text.as_bytes(), 0, text.len(), false),
    );
    let rest = &text[sp.rest_at..];
    let blk = if tools.offered() {
        block_tag(rest.as_bytes(), 0, rest.len(), false)
    } else {
        None
    };
    let Some(b) = blk else {
        return Reply {
            reasoning: sp.reasoning.to_owned(),
            content: rest.to_owned(),
            calls: Vec::new(),
        };
    };
    let mut content = &rest[..b.start];
    if content.ends_with("\n\n") {
        content = &content[..content.len() - 2];
    }
    let close = block_tag(rest.as_bytes(), b.end, rest.len(), true);
    let mut calls: Vec<Call> = Vec::new();
    read_calls(
        rest,
        b.end,
        close.map_or(rest.len(), |c| c.start),
        tools,
        ids,
        0,
        &mut calls,
    );
    let mut usable: Vec<Call> = Vec::new();
    for mut c in calls {
        if let Some(n) = tools.resolve(&c.name) {
            c.name = n;
            usable.push(c);
        }
    }
    if usable.is_empty() {
        return Reply {
            reasoning: sp.reasoning.to_owned(),
            content: rest.to_owned(),
            calls: Vec::new(),
        };
    }
    Reply {
        reasoning: sp.reasoning.to_owned(),
        content: content.to_owned(),
        calls: usable,
    }
}

/// Why a tools reply's DSML markup gave no usable call.
///
/// Upstream: `tools.zig:211  pub const Note`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    pub at: usize,
    pub reason: String,
    pub window: String,
}

/// The note window's byte bound.
///
/// Upstream: `tools.zig:212  pub const note_window`.
pub const NOTE_WINDOW: usize = 300;
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

/// For a reply whose DSML markup `parse` turns into no usable call: the note
/// the server logs; else None.
///
/// Upstream: `tools.zig:216  pub fn note`.
#[must_use]
pub fn note(text: &str, thinking: bool, tools: &Tools) -> Option<Note> {
    let hit = text.find(DSML)?;
    let at = if hit >= 2 && &text.as_bytes()[hit - 2..hit] == b"</" {
        hit - 2
    } else if hit >= 1 && text.as_bytes()[hit - 1] == b'<' {
        hit - 1
    } else {
        hit
    };
    let reason = note_reason(text, thinking, tools)?;
    let win = window(text.as_bytes(), at, NOTE_WINDOW);
    Some(Note {
        at,
        reason,
        window: String::from_utf8(win.to_vec()).expect("window stays UTF-8"),
    })
}

fn note_reason(text: &str, thinking: bool, tools: &Tools) -> Option<String> {
    if !tools.offered() {
        return Some("the request offered no tools".to_owned());
    }
    let sp = split(
        text,
        thinking,
        text.find(THINK_END),
        block_tag(text.as_bytes(), 0, text.len(), false),
    );
    let rest = &text[sp.rest_at..];
    let Some(b) = block_tag(rest.as_bytes(), 0, rest.len(), false) else {
        if !rest.contains(DSML) {
            return Some(
                "DSML markup only inside the reasoning (no calls block after it)".to_owned(),
            );
        }
        return Some(
            "DSML tags but no calls / tool_calls / function_calls block opening tag".to_owned(),
        );
    };
    let close = block_tag(rest.as_bytes(), b.end, rest.len(), true);
    let mut calls: Vec<Call> = Vec::new();
    let scratch = IdSource::default();
    read_calls(
        rest,
        b.end,
        close.map_or(rest.len(), |c| c.start),
        tools,
        &scratch,
        0,
        &mut calls,
    );
    if calls.is_empty() {
        if invoke_open(rest.as_bytes(), b.end, rest.len()).is_none() {
            return Some("a calls block without a complete invoke header".to_owned());
        }
        return Some("an invoke that read as no call".to_owned());
    }
    for c in &calls {
        if tools.known(&c.name).is_some() {
            return None; // a usable call: parse emits it
        }
    }
    let first = calls.first().expect("non-empty");
    let shown = String::from_utf8(window(first.name.as_bytes(), 0, 64).to_vec())
        .expect("window stays UTF-8");
    let tail = if close.is_none() {
        " (calls block not closed)"
    } else {
        ""
    };
    Some(format!(
        "an invoke of a tool the request did not offer: \"{shown}\"{tail}"
    ))
}

/// At most `max` bytes of `s` around `at` (a third before it), cut so no
/// UTF-8 sequence is split.
///
/// Upstream: `tools.zig:238  pub fn window`.
#[must_use]
pub fn window(s: &[u8], at: usize, max: usize) -> &[u8] {
    let p = at.min(s.len());
    let mut lo = p.saturating_sub(max / 3);
    let mut hi = (lo + max).min(s.len());
    while lo < hi && s[lo] & 0xC0 == 0x80 {
        lo += 1; // not inside a sequence
    }
    if hi > lo {
        let mut k = hi - 1;
        while k > lo && s[k] & 0xC0 == 0x80 {
            k -= 1;
        }
        let b = s[k];
        let need: usize = match b {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => 1,
        };
        if k + need > hi {
            hi = k;
        }
    }
    &s[lo..hi]
}


/// Expands `§` to the DSML marker so fixtures read plainly in source.
#[cfg(test)]
fn expand(s: &str) -> String {
    s.replace('\u{00a7}', DSML)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_stream::{Delta, Stream};
    use serde_json::json;

    fn offered(tools_json: &str) -> Tools {
        let v: Value = serde_json::from_str(tools_json).expect("tools json");
        Tools::init(v.as_array().expect("array"))
    }

    /// Mirrors `tools.zig:244  test "a thinking reply with two calls, streamed in pieces and parsed whole, gives the same arguments"`.
    #[test]
    fn thinking_reply_two_calls_streamed_and_parsed_whole() {
        let tools = offered(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},
             {"type":"function","function":{"name":"search","parameters":{"properties":{"q":{"type":"string"},"tags":{"type":"array"}}}}}]"#,
        );
        let text = expand(concat!(
            "plan it</think>Sure.\n\n<§ calls>\n<§ invoke name=\"get_weather\">\n",
            "<§ parameter name=\"city\" string=\"true\">Paris</§ parameter>\n",
            "<§ parameter name=\"days\" string=\"true\">3</§ parameter>\n</§ invoke>\n",
            "<§ invoke name=\"Search\">\n",
            "<§ parameter name=\"tags\" string=\"false\">[\"a\", [1</§ parameter>\n",
            "</§ invoke>\n</§ calls>"
        ));
        let whole = parse(&text, true, &tools, &IdSource::default());
        assert_eq!(whole.reasoning, "plan it");
        assert_eq!(whole.content, "Sure.");
        assert_eq!(whole.calls.len(), 2);
        assert_eq!(whole.calls[0].arguments(), r#"{"city":"Paris","days":3}"#);
        assert_eq!(whole.calls[1].name, "search");
        assert_eq!(whole.calls[1].arguments(), r#"{"tags":["a",[1]]}"#);
        let mut s = Stream::new(true, tools, IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut i: usize = 0;
        while i < text.len() {
            i = text.len().min(i + 3);
            while i < text.len() && (text.as_bytes()[i] & 0xC0) == 0x80 {
                i += 1;
            }
            s.feed(&text[..i], false, &mut out);
        }
        s.finish(&text, &mut out);
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut args = [String::new(), String::new()];
        for d in &out {
            match d {
                Delta::Reasoning(r) => reasoning.push_str(r),
                Delta::Content(c) => content.push_str(c),
                Delta::Call { .. } => {}
                Delta::Arguments { index, text } => args[*index].push_str(text),
            }
        }
        assert_eq!(reasoning, "plan it");
        assert_eq!(content, "Sure.");
        assert_eq!(args[0], r#"{"city":"Paris","days":3}"#);
        assert_eq!(args[1], r#"{"tags":["a",[1]]}"#);
    }

    /// Mirrors `tools.zig:286  test "streamed keys and call names outlive the text they were read from ..."`.
    #[test]
    fn streamed_keys_and_names_outlive_text_buffers() {
        let tools = offered(
            r#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}]"#,
        );
        let text = expand(concat!(
            "ok</think><§ calls>\n<§ invoke name=\"bash\">\n",
            "<§ parameter name=\"command\" string=\"true\">grep -n 'pub fn stdout' /home/user/.local/opt/zig/lib/std/Io/File.zig | head -40</§ parameter>\n",
            "<§ parameter name=\"timeout\" string=\"false\">30</§ parameter>\n</§ invoke>\n</§ calls>"
        ));
        let mut s = Stream::new(true, tools, IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut prev: Option<Vec<u8>> = None;
        let mut i: usize = 0;
        while i < text.len() {
            i = text.len().min(i + 3);
            while i < text.len() && (text.as_bytes()[i] & 0xC0) == 0x80 {
                i += 1;
            }
            let buf = text.as_bytes()[..i].to_vec();
            if let Some(p) = prev.as_mut() {
                p.fill(0xAA);
            }
            prev = Some(buf);
            let slice = std::str::from_utf8(prev.as_deref().expect("set")).expect("valid boundary");
            // feed borrows `slice`; the Stream copies what it keeps
            s.feed(slice, false, &mut out);
        }
        let last = std::str::from_utf8(prev.as_deref().expect("set"))
            .expect("valid")
            .to_owned();
        s.finish(&last, &mut out);
        let mut args = String::new();
        let mut name = String::new();
        for d in &out {
            match d {
                Delta::Call { name: n, .. } => name = n.clone(),
                Delta::Arguments { text, .. } => args.push_str(text),
                _ => {}
            }
        }
        assert_eq!(name, "bash");
        let want = r#"{"command":"grep -n 'pub fn stdout' /home/user/.local/opt/zig/lib/std/Io/File.zig | head -40","timeout":30}"#;
        assert_eq!(args, want);
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].arguments(), want);
    }

    /// Mirrors `tools.zig:329  test "note: DSML markup that yields no call ..."`.
    #[test]
    fn note_reports_bad_markup_once_with_bounded_window() {
        let tools = offered(
            r#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]"#,
        );
        let good = expand(concat!(
            "done</think>ok\n\n<§ calls>\n<§ invoke name=\"bash\">\n",
            "<§ parameter name=\"command\" string=\"true\">ls</§ parameter>\n</§ invoke>\n</§ calls>"
        ));
        assert!(note(&good, true, &tools).is_none());
        assert!(note("done</think>All set, nothing more to run.", true, &tools).is_none());
        let unknown = expand(concat!(
            "x</think><§ calls>\n<§ invoke name=\"zsh\">\n",
            "<§ parameter name=\"command\" string=\"true\">ls</§ parameter>\n</§ invoke>\n</§ calls>"
        ));
        let n1 = note(&unknown, true, &tools).expect("note");
        assert!(n1.reason.contains("did not offer: \"zsh\""));
        assert_eq!(n1.at, 9);
        let stray = expand("<§ invoke name=\"bash\">");
        let n2 = note(&stray, false, &tools).expect("note");
        assert_eq!(
            n2.reason,
            "DSML tags but no calls / tool_calls / function_calls block opening tag"
        );
        assert_eq!(n2.at, 0);
        assert_eq!(n2.window, stray);
        let mut long = String::new();
        for _ in 0..400 {
            long.push('é');
        }
        long.push_str(&expand("</think><§ calls>\n<§ invoke name=\"ba"));
        let n3 = note(&long, true, &tools).expect("note");
        assert_eq!(n3.reason, "a calls block without a complete invoke header");
        assert!(n3.window.len() <= NOTE_WINDOW);
        assert!(std::str::from_utf8(n3.window.as_bytes()).is_ok());
        assert!(long.ends_with(&n3.window));
        let e = "aé€😀b";
        let eb = e.as_bytes();
        for at in 0..=eb.len() {
            for max in [0usize, 1, 2, 3, 4, 5, 300] {
                let w = window(eb, at, max);
                assert!(w.len() <= max);
                assert!(std::str::from_utf8(w).is_ok());
            }
        }
        assert_eq!(window(eb, 3, 300), eb);
        assert_eq!(window(eb, 0, 4), "aé".as_bytes());
        assert_eq!(window(&"ab€".as_bytes()[..4], 0, 300), b"ab");
        assert_eq!(window(b"", 0, NOTE_WINDOW), b"");
    }

    /// Mirrors `tools.zig:374  test "a call to a tool the request did not offer goes out as a call ..."`.
    #[test]
    fn unknown_call_passes_through_and_nameless_stays_text() {
        let tools = offered(
            r#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]"#,
        );
        let text = expand(concat!(
            "look</think>Here it is.\n\n<§ calls>\n<§ invoke name=\"take_screenshot\">\n",
            "<§ parameter name=\"full\" string=\"false\">true</§ parameter>\n</§ invoke>\n</§ calls>"
        ));
        let whole = parse(&text, true, &tools, &IdSource::default());
        assert_eq!(whole.content, "Here it is.");
        assert_eq!(whole.calls.len(), 1);
        assert_eq!(whole.calls[0].name, "take_screenshot");
        assert_eq!(whole.calls[0].arguments(), r#"{"full":true}"#);
        let mut s = Stream::new(true, tools.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut i: usize = 0;
        while i < text.len() {
            i = text.len().min(i + 5);
            while i < text.len() && (text.as_bytes()[i] & 0xC0) == 0x80 {
                i += 1;
            }
            s.feed(&text[..i], false, &mut out);
        }
        s.finish(&text, &mut out);
        let (mut name, mut args, mut content) = (String::new(), String::new(), String::new());
        for d in &out {
            match d {
                Delta::Call { name: n, .. } => name = n.clone(),
                Delta::Arguments { text, .. } => args.push_str(text),
                Delta::Content(c) => content.push_str(c),
                Delta::Reasoning(_) => {}
            }
        }
        assert_eq!(name, "take_screenshot");
        assert_eq!(args, r#"{"full":true}"#);
        assert_eq!(content, "Here it is.");
        let cased_text = expand("<§ calls>\n<§ invoke name=\"BASH\">\n</§ invoke>\n</§ calls>");
        let cased = parse(&cased_text, false, &tools, &IdSource::default());
        assert_eq!(cased.calls[0].name, "bash");
        let nameless = expand(
            "<§ calls>\n<§ invoke name=\"\">\n</§ invoke>\n</§ calls>",
        );
        let n = parse(&nameless, false, &tools, &IdSource::default());
        assert_eq!(n.calls.len(), 0);
        assert_eq!(n.content, nameless);
        let _ = json!(null);
    }
}
