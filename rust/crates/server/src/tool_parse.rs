//! Tool calls in a finished reply, every family's markup, as OpenAI
//! tool_calls (`tools.parse_tool_calls_from_content`).
//!
//! Port of `zig/src/server/tool_parse.zig` (501 lines): the envelope
//! finding for every family (Qwen, the custom XML tags, Gemma, DSML), the
//! payload parsing chain (JSON, Qwen's XML function block, GLM, Gemma 4,
//! DSML invokes), the bare-JSON reply body, and the streaming half beside
//! this in `deltas` (tool_streaming.zig, 46 lines).

use crate::reply_text::{is_space_byte, py_strip};
use crate::tool_params::{self, Schemas};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

use crate::pyrepr::truthy;

/// The Qwen tool call markup: the exact bytes from upstream (hex
/// 3c746f6f6c5f63616c6c3e, 11 bytes) and its closer (hex
/// 3c2f746f6f6c5f63616c6c3e, 12 bytes).
pub const OPENER: &str = "\x3c\x74\x6f\x6f\x6c\x5f\x63\x61\x6c\x6c\x3e";
pub const CLOSER: &str = "\x3c\x2f\x74\x6f\x6f\x6c\x5f\x63\x61\x6c\x6c\x3e";

/// GLM's markers (the bytes of tool_parse.zig:364-385): the name separator
/// (9), the key end (10), the value start (11) and the value end (12).
const GLM_KV: &str = "\x3c\x61\x72\x67\x5f\x6b\x65\x79\x3e";
const GLM_KE: &str = "\x3c\x2f\x61\x72\x67\x5f\x6b\x65\x79\x3e";
const GLM_VS: &str = "\x3c\x61\x72\x67\x5f\x76\x61\x6c\x75\x65\x3e";
const GLM_VE: &str = "\x3c\x2f\x61\x72\x67\x5f\x76\x61\x6c\x75\x65\x3e";

/// Upstream: `Error` (tool_parse.zig:17) - what Python raises, at the port
/// one shape: the unit. Where upstream's `error.Invalid` separates a raise
/// from a non-call (`null`), this type carries the distinction.
pub type Invalid = ();

/// One parsed call. Upstream: `Call` (tool_parse.zig:18).
#[derive(Debug)]
struct Call {
    name: String,
    arguments: Value,
}

/// (start, end, payload) of each tool-call block. Upstream: `Envelope`
/// (tool_parse.zig:19).
#[derive(Clone, Debug)]
pub(crate) struct Envelope {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) payload: String,
    pub(crate) complete: bool,
}

/// What `parse` returns: the content without the calls' markup, and the
/// OpenAI-format calls (None when the reply makes none). Upstream:
/// `Parsed` (tool_parse.zig:21).
#[derive(Clone, Debug, Default)]
pub struct Parsed {
    pub content: String,
    pub calls: Option<Vec<Value>>,
    pub rejected_envelopes: usize,
    pub kept_unoffered: usize,
    pub kept_malformed: usize,
    /// The names the model wrote for kept calls that named an unoffered
    /// tool: eight at most, 64 UTF-8 bytes each.
    pub unoffered_names: Vec<String>,
}

/// The offered tools by lowercase name: the original spelling.
/// Upstream: parse's `known` (tool_parse.zig:100).
type Known = HashMap<String, String>;

/// Upstream: `findCI` (tool_parse.zig:30) - ASCII case-insensitive.
fn find_ci(hay: &str, needle: &str, from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    let hay_lower = hay[from..].to_ascii_lowercase();
    let needle_lower = needle.to_ascii_lowercase();
    hay_lower.find(&needle_lower).map(|at| at + from)
}

/// Upstream: `find` (tool_parse.zig:35).
fn find(hay: &str, needle: &str, from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    hay[from..].find(needle).map(|at| at + from)
}

/// Python's `\w` on one byte, non-ASCII bytes counting as letters.
/// Upstream: `word` (tool_parse.zig:41).
fn word(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || ch == b'_' || ch >= 0x80
}

/// Upstream: `allSpace` (tool_parse.zig:47).
fn all_space(s: &str) -> bool {
    py_strip(s).is_empty()
}

/// (start, end, payload) of each tool-call block in order; a block inside an
/// earlier one is part of it. Upstream: `envelopes` (tool_parse.zig:52).
pub(crate) fn envelopes(text: &str) -> Vec<Envelope> {
    let mut kept: Vec<Envelope> = Vec::new();
    let mut pos: usize = 0;
    let mut code = crate::reply_code::Scanner::default();
    let mut closers = crate::tool_closers::Closers::new(text);
    let mut no_tc = false;
    let mut no_gemma = false;
    while let Some(s) = text[pos..].find('<').map(|i| i + pos) {
        if let crate::reply_code::Status::Skip(to) = code.check(text.as_bytes(), s, true) {
            pos = to;
            continue;
        }
        let env: Option<Envelope> = (|| {
            if let Some(sp) = crate::tool_dsml::opened_by(&text[s..]) {
                let e = crate::tool_dsml::block_end(
                    text,
                    crate::tool_dsml::Opener { at: s, spelling: sp },
                );
                let end = e.unwrap_or(text.len());
                return Some(Envelope {
                    start: s,
                    end,
                    payload: text[s..end].to_string(),
                    complete: e.is_some(),
                });
            }
            if !no_tc && starts_with_ignore_case(&text[s..], b"<tool_call>") {
                if let Some(e) = crate::tool_json_close::find(text, s + 11) {
                    // the closer a nearer opener claims belongs to it: this one never closed (#6031)
                    if let Some(n) = opened_before(text, s + 11, e, b"<tool_call>", true, &mut code) {
                        return Some(Envelope {
                            start: s,
                            end: n,
                            payload: String::new(),
                            complete: false,
                        });
                    }
                    return Some(Envelope {
                        start: s,
                        end: e + 12,
                        payload: py_strip(&text[s + 11..e]).to_string(),
                        complete: true,
                    });
                }
                no_tc = true;
            }
            if !no_gemma && text[s..].starts_with("<|tool_call>") {
                if let Some(e) = find(text, "<tool_call|>", s + 12) {
                    if let Some(n) =
                        opened_before(text, s + 12, e, b"<|tool_call>", false, &mut code)
                    {
                        return Some(Envelope {
                            start: s,
                            end: n,
                            payload: String::new(),
                            complete: false,
                        });
                    }
                    return Some(Envelope {
                        start: s,
                        end: e + 12,
                        payload: py_strip(&text[s + 12..e]).to_string(),
                        complete: true,
                    });
                }
                no_gemma = true;
            }
            let bytes = text.as_bytes();
            let mut j = s + 1;
            if j >= bytes.len() || !(bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                return None;
            }
            j += 1;
            while j < bytes.len() && crate::tool_closers::name_byte(bytes[j]) {
                j += 1;
            }
            if !starts_with_ignore_case(&text[j..], b":tool_call>") {
                return None;
            }
            let e = closers.next(&text[s + 1..j], j + 11)?;
            if let Some(n) = ns_opened_before(text, j + 11, e, &mut code) {
                return Some(Envelope {
                    start: s,
                    end: n,
                    payload: String::new(),
                    complete: false,
                });
            }
            Some(Envelope {
                start: s,
                end: e + j - s + 12,
                payload: py_strip(&text[j + 11..e]).to_string(),
                complete: true,
            })
        })();
        if let Some(item) = env {
            pos = item.end;
            code.jump_to(pos);
            kept.push(item);
        } else {
            pos = s + 1;
        }
    }
    kept
}

/// Whether `text` starts with the ASCII (or mixed) needle, case-insensitively,
/// on bytes (upstream `startsWithIgnoreCase`).
fn starts_with_ignore_case(text: &str, needle: &[u8]) -> bool {
    let bytes = text.as_bytes();
    needle.len() <= bytes.len() && bytes[..needle.len()].eq_ignore_ascii_case(needle)
}

/// A GLM/XML value span opening at `at`: its content's start and matching
/// close tag. Upstream: `bounds.dataSpan` (tool_parse_bounds.zig:16).
fn data_span(text: &str, at: usize) -> Option<(usize, &'static str)> {
    let tail = &text.as_bytes()[at..];
    if tail.len() >= 11 && tail[..11].eq_ignore_ascii_case(b"<arg_value>") {
        return Some((at + 11, "</arg_value>"));
    }
    if tail.len() >= 9 && tail[..9].eq_ignore_ascii_case(b"<arg_key>") {
        return Some((at + 9, "</arg_key>"));
    }
    if tail.len() >= 11 && tail[..11].eq_ignore_ascii_case(b"<parameter=") {
        let g = find(text, ">", at + 11)?;
        return Some((g + 1, "</parameter>"));
    }
    None
}

/// A same-family opener between `from` and `closer` claims that closer: the
/// earlier opener never closed (#6031). Upstream: `bounds.openedBefore`.
fn opened_before(
    text: &str,
    from: usize,
    closer: usize,
    opener: &[u8],
    ci: bool,
    code: &mut crate::reply_code::Scanner,
) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = from;
    while i < closer && matches!(bytes.get(i), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        i += 1;
    }
    let json_led = i < closer && matches!(bytes.get(i), Some(b'{' | b'['));
    let mut in_string = false;
    let mut escaped = false;
    while i < closer {
        let ch = bytes[i];
        if json_led && in_string {
            if escaped {
                escaped = false;
            } else if ch == b'\\' {
                escaped = true;
            } else if ch == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if ch != b'<' {
            if json_led && ch == b'"' {
                in_string = true;
            }
            i += 1;
            continue;
        }
        if let crate::reply_code::Status::Skip(to) = code.check(bytes, i, true) {
            i = to.max(i + 1);
            continue;
        }
        if let Some((past_open, close)) = data_span(text, i) {
            let end = find_ci(text, close, past_open)?;
            i = end + close.len();
            continue;
        }
        let tail = &bytes[i..];
        let hit = if ci {
            tail.len() >= opener.len() && tail[..opener.len()].eq_ignore_ascii_case(opener)
        } else {
            tail.starts_with(opener)
        };
        if hit {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The next `<name:tool_call>` opener before `closer`, by the same test
/// `envelopes` applies. Upstream: `bounds.nsOpenedBefore`.
fn ns_opened_before(
    text: &str,
    from: usize,
    closer: usize,
    code: &mut crate::reply_code::Scanner,
) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = from;
    while at < closer {
        let s = text[at..].find('<').map(|i| i + at)?;
        if s >= closer {
            return None;
        }
        if let crate::reply_code::Status::Skip(to) = code.check(bytes, s, true) {
            at = to;
            continue;
        }
        if let Some((past_open, close)) = data_span(text, s) {
            let end = find_ci(text, close, past_open)?;
            at = end + close.len();
            continue;
        }
        let mut j = s + 1;
        if j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
            j += 1;
            while j < bytes.len() && crate::tool_closers::name_byte(bytes[j]) {
                j += 1;
            }
            if starts_with_ignore_case(&text[j..], b":tool_call>") {
                return Some(s);
            }
        }
        at = s + 1;
    }
    None
}

/// Keeps one unoffered name as the model wrote it: once, eight names at
/// most, 64 UTF-8 bytes each. Upstream: `keepName` (tool_parse.zig:200).
fn keep_name(names: &mut Vec<String>, raw: &str) {
    let mut end = raw.len().min(64);
    let bytes = raw.as_bytes();
    while end > 0 && end < raw.len() && (bytes[end] & 0xc0) == 0x80 {
        end -= 1;
    }
    let name = &raw[..end];
    if name.is_empty() || names.len() >= 8 {
        return;
    }
    if names.iter().any(|kept| kept == name) {
        return;
    }
    names.push(name.to_string());
}

/// `parse_tool_calls_from_content`: the reply's content and its calls (None
/// when it makes none). Upstream: `parse` (tool_parse.zig:98).
pub fn parse(text: &str, tools: &[Value], max_calls: Option<usize>) -> Parsed {
    parse_mode(text, tools, max_calls, true)
}

/// The envelopes-only parse (no bare JSON call), as the cut helpers use.
/// Upstream: `parseEnvelopes` (tool_parse.zig:126), called by `tool_glm_cut.zig:21`
/// and `tool_json_cut.zig:18`.
pub(crate) fn parse_envelopes(text: &str, tools: &[Value], max_calls: Option<usize>) -> Parsed {
    parse_mode(text, tools, max_calls, false)
}

fn parse_mode(
    text: &str,
    tools: &[Value],
    max_calls: Option<usize>,
    allow_bare: bool,
) -> Parsed {
    if tools.is_empty() {
        return Parsed {
            content: text.to_string(),
            ..Parsed::default()
        };
    }
    let mut known: Known = HashMap::new();
    for tool in tools {
        let name = crate::tool_specs::tool_name(tool);
        known.insert(name.to_ascii_lowercase(), name);
    }
    if allow_bare {
        if let Some(calls) = bare_calls(text, &known, max_calls) {
            return Parsed {
                content: String::new(),
                calls: Some(calls),
                ..Parsed::default()
            };
        }
    }
    let schemas = tool_params::schemas(tools);
    let envs = envelopes(text);
    if envs.is_empty() {
        return Parsed {
            content: text.to_string(),
            ..Parsed::default()
        };
    }
    let mut calls: Vec<Value> = Vec::new();
    let mut residue = String::new();
    let mut kept_names: Vec<String> = Vec::new();
    let mut cursor: usize = 0;
    let mut rejected: usize = 0;
    let mut kept_unoffered: usize = 0;
    let mut kept_malformed: usize = 0;
    'next_envelope: for env in &envs {
        residue.push_str(&text[cursor..env.start]);
        cursor = env.end;
        if !env.complete {
            residue.push_str(&text[env.start..env.end]);
            continue;
        }
        if let Some(m) = max_calls {
            if calls.len() >= m {
                continue;
            }
        }
        let parsed: Option<Vec<Call>> = if let Some(block) =
            crate::tool_dsml::whole(&env.payload)
        {
            crate::tool_dsml::calls(block.inner, block.spelling)
                .ok()
                .map(|list| {
                    list.into_iter()
                        .map(|c| Call {
                            name: c.name,
                            arguments: c.arguments,
                        })
                        .collect()
                })
        } else {
            match parse_payload(&env.payload, Some(&schemas), max_calls.is_some()) {
                Ok(one) => one.map(|c| vec![c]),
                Err(_) => None,
            }
        };
        let reject_unoffered = parsed.as_ref().is_some_and(|list| {
            !list.is_empty()
                && list
                    .iter()
                    .any(|c| call_name(&c.name, &known).is_none())
        });
        if parsed.as_ref().is_none_or(Vec::is_empty) {
            residue.push_str(&text[env.start..env.end]);
            rejected += 1;
            kept_malformed += 1;
            continue;
        }
        if reject_unoffered {
            for c in parsed.as_ref().expect("checked") {
                if call_name(&c.name, &known).is_none() {
                    keep_name(&mut kept_names, py_strip(&c.name));
                }
            }
            residue.push_str(&text[env.start..env.end]);
            rejected += 1;
            kept_unoffered += 1;
            continue;
        }
        for c in parsed.expect("checked") {
            if let Some(m) = max_calls {
                if calls.len() >= m {
                    continue;
                }
            }
            let Some(offered) = call_name(&c.name, &known) else {
                continue;
            };
            if !tool_params::finite_decoded(&c.arguments) {
                residue.push_str(&text[env.start..env.end]);
                rejected += 1;
                kept_malformed += 1;
                continue 'next_envelope;
            }
            calls.push(openai_call(&offered, &c.arguments));
        }
    }
    residue.push_str(&text[cursor..]);
    Parsed {
        content: py_strip(&residue).to_string(),
        calls: if calls.is_empty() { None } else { Some(calls) },
        rejected_envelopes: rejected,
        kept_unoffered,
        kept_malformed,
        unoffered_names: kept_names,
    }
}

/// Where the reply's open Qwen call starts: the opener `envelopes` leaves without a closer.
///
/// Upstream: `openCall` (tool_parse.zig:228). The port scans the plain
/// `<tool_call>`/`</tool_call>` pairs (the reply_code/DSML guards are a gap).
pub(crate) fn open_call(text: &str) -> Option<usize> {
    let mut pos = 0usize;
    let mut code = crate::reply_code::Scanner::default();
    let mut dsml = crate::tool_dsml::find_open(text, 0);
    while let Some(s) = find_ci(text, OPENER, pos) {
        if dsml.is_some_and(|o| o.at < pos) {
            dsml = crate::tool_dsml::find_open(text, pos);
        }
        if let Some(outer) = dsml {
            if outer.at < s {
                if let crate::reply_code::Status::Skip(to) =
                    code.check(text.as_bytes(), outer.at, true)
                {
                    pos = to;
                    continue;
                }
                pos = crate::tool_dsml::block_end(text, outer)?;
                code.jump_to(pos);
                continue;
            }
        }
        if let crate::reply_code::Status::Skip(to) = code.check(text.as_bytes(), s, true) {
            pos = to;
            continue;
        }
        let e = crate::tool_json_close::find(text, s + 11);
        if let Some(n) = opened_before(
            text,
            s + 11,
            e.unwrap_or(text.len()),
            b"<tool_call>",
            true,
            &mut code,
        ) {
            pos = n;
            code.jump_to(pos);
            continue;
        }
        let Some(e) = e else { return Some(s) };
        pos = e + 12;
        code.jump_to(pos);
    }
    None
}

/// What closes the call `text` ends inside (the model's end token came
/// before its markup did). Upstream: `closeCall` (tool_parse.zig:154) - the
/// opener `envelopes` leaves without a closer, so the one appended pairs
/// with it; the strict reading keeps only a whole call to an offered tool.
pub fn close_call(text: &str, tools: &[Value]) -> String {
    let Some(start) = last_open(text) else {
        return String::new();
    };
    let block = &text[start + 11..];
    let tail = arguments_close(py_strip(block));
    let closed = format!("{OPENER}{block}{tail}{CLOSER}");
    if parse(&closed, tools, Some(1)).calls.is_none() {
        return String::new();
    }
    format!("{tail}{CLOSER}")
}

/// The last opener `envelopes` would leave unmatched. Upstream: the while
/// loop of `closeCall` (tool_parse.zig:157-159).
fn last_open(text: &str) -> Option<usize> {
    let mut pos = 0;
    let mut dsml = crate::tool_dsml::find_open(text, 0);
    while let Some(s) = find_ci(text, OPENER, pos) {
        if dsml.is_some_and(|o| o.at < pos) {
            dsml = crate::tool_dsml::find_open(text, pos);
        }
        if let Some(outer) = dsml {
            if outer.at < s {
                pos = crate::tool_dsml::block_end(text, outer)?;
                continue;
            }
        }
        match find_ci(text, CLOSER, s + 11) {
            Some(e) => pos = e + 12,
            None => return Some(s),
        }
    }
    None
}

/// What a call's arguments lack to close. Upstream: `argumentsClose`
/// (tool_parse.zig:169).
fn arguments_close(body: &str) -> String {
    if body.to_ascii_lowercase().starts_with("<function=") {
        return if body.to_ascii_lowercase().ends_with("</function>") {
            String::new()
        } else {
            "</function>".into()
        };
    }
    // GLM's value the end token left open closes as #285 closed it; the strict parse then decides
    if let Some(v) = body.rfind(GLM_VS) {
        let closed = body.rfind(GLM_VE);
        if closed.is_none_or(|c| c < v) {
            return GLM_VE.to_string();
        }
    }
    if body.is_empty() || (body.as_bytes()[0] != b'{' && body.as_bytes()[0] != b'[') {
        return String::new();
    }
    match tool_params::closed_json(body) {
        // The caller strips the body, so the closed form starts with it
        Some(closed) => closed.get(body.len()..).unwrap_or("").to_string(),
        None => String::new(),
    }
}

/// The offered tool's spelling, or None when the request did not declare
/// that name. Upstream: `callName` (tool_parse.zig:177).
fn call_name(name: &str, known: &Known) -> Option<String> {
    known.get(&py_strip(name).to_ascii_lowercase()).cloned()
}

/// `_openai_tool_call`: the call under `name`, arguments as compact JSON.
/// Upstream: `openaiCall` (tool_parse.zig:183) - the id from `ids.make`
/// (tool_parse.zig:188), 24 random hex digits after `call_`.
fn openai_call(name: &str, arguments: &Value) -> Value {
    json!({
        "id": crate::ids::make("call_", 24),
        "type": "function",
        "function": {
            "name": name,
            "arguments": zig_stringify(arguments, true),
        },
    })
}

/// The whole reply as bare JSON calls, or None. Upstream: `bareCalls`
/// (tool_parse.zig:194) - a fenced ```json block counts; JSON that is not a
/// call (a structured answer) is the reply's content, not calls.
fn bare_calls(text: &str, known: &Known, max_calls: Option<usize>) -> Option<Vec<Value>> {
    let stripped = strip_fence(py_strip(text));
    let first = *stripped.as_bytes().first()?;
    if first != b'[' && first != b'{' {
        return None;
    }
    let value: Value = serde_json::from_str(stripped).ok()?;
    let items: Vec<Value> = match value {
        Value::Array(list) => list,
        one => vec![one],
    };
    let mut calls: Vec<Value> = Vec::new();
    for item in items {
        if let Some(m) = max_calls {
            if calls.len() >= m {
                break;
            }
        }
        if !item.is_object() {
            return None;
        }
        // Re-parsed through its document, the way upstream round-trips the
        // item; any compact spelling reads the same
        let doc = serde_json::to_string(&item).ok()?;
        match parse_payload(&doc, None, max_calls.is_some()) {
            Err(_) => {
                // a structured answer is the reply's content
                max_calls?;
                continue;
            }
            Ok(None) => return None,
            Ok(Some(c)) => {
                // bare JSON naming a tool the request did not offer is a
                // structured answer, the reply's content
                let name = known
                    .get(&py_strip(&c.name).to_ascii_lowercase())
                    .cloned()?;
                calls.push(openai_call(&name, &c.arguments));
            }
        }
    }
    if calls.is_empty() { None } else { Some(calls) }
}

/// `_strip_json_fence`: the inside of a ```json fence, else the text.
/// Upstream: `stripFence` (tool_parse.zig:223).
fn strip_fence(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_space_byte(bytes[i]) {
        i += 1;
    }
    if !text[i..].starts_with("```") {
        return text;
    }
    i += 3;
    if text[i..].to_ascii_lowercase().starts_with("json") {
        i += 4;
    }
    let mut at = i;
    while let Some(f) = find(text, "```", at) {
        if all_space(&text[f + 3..]) {
            return py_strip(&text[i..f]);
        }
        at = f + 1;
    }
    text
}

/// `_parse_tool_call_payload`: one call from a block; None when it is not
/// one, Err where Python raises. Upstream: `payload` (tool_parse.zig:237).
fn parse_payload(
    block: &str,
    schemas: Option<&Schemas>,
    complete: bool,
) -> Result<Option<Call>, Invalid> {
    if block.starts_with("call:") || block.starts_with(':') {
        if let Some(c) = gemma_call(block)? {
            return Ok(Some(c));
        }
    }
    let decoded: Option<Value> = serde_json::from_str(block).ok();
    if let Some(v) = &decoded {
        if let Value::Array(list) = v {
            for item in list {
                let doc = serde_json::to_string(item).unwrap_or_default();
                if let Some(c) = parse_payload(&doc, None, complete)? {
                    return Ok(Some(c));
                }
            }
            return Ok(None);
        }
        if let Value::Object(obj) = v {
            let holder: &Map<String, Value> = match obj.get("function") {
                Some(Value::Object(f)) => f,
                _ => obj,
            };
            let name_keys: &[&str] = if std::ptr::eq(holder, obj) {
                &["name", "tool", "function", "call"]
            } else {
                &["name", "tool", "function"]
            };
            let name = name_keys
                .iter()
                .find_map(|k| holder.get(*k).filter(|v| truthy(v)))
                .map(|v| py_strip(&crate::tool_specs::py_str(v)).to_string())
                .unwrap_or_default();
            let mut arguments: Option<Value> = None;
            for k in ["arguments", "args", "parameters"] {
                if holder.contains_key(k) {
                    arguments = holder.get(k).cloned();
                    break;
                }
            }
            let args = arguments.unwrap_or_else(|| {
                // The loose arguments: the holder's other keys
                let mut loose = Map::new();
                for (k, v) in holder {
                    if !["name", "tool", "function", "call", "type"].contains(&k.as_str()) {
                        loose.insert(k.clone(), v.clone());
                    }
                }
                Value::Object(loose)
            });
            if name.is_empty() {
                return Err(());
            }
            let object = json_object(&args)?;
            if complete && !tool_params::finite(&object) {
                return Err(());
            }
            return Ok(Some(Call { name, arguments: object }));
        }
    }
    if let Some(c) = function_block(block, schemas, complete)? {
        return Ok(Some(c));
    }
    if decoded.is_none() {
        let lead = block.trim_start_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c']);
        let first = lead.as_bytes().first();
        if lead.is_empty() || !matches!(first, Some(b'{') | Some(b'[') | Some(b'<')) {
            return Ok(glm_call(block, schemas, complete));
        }
    }
    Ok(None)
}

/// `_tool_json_object`: arguments as an object, Err where Python raises.
/// Upstream: `jsonObject` (tool_parse.zig:287).
fn json_object(v: &Value) -> Result<Value, Invalid> {
    match v {
        Value::Object(_) => Ok(v.clone()),
        Value::Null => Ok(Value::Object(Map::new())),
        Value::String(s) => {
            let doc = py_strip(s);
            if doc.is_empty() {
                return Ok(Value::Object(Map::new()));
            }
            match serde_json::from_str::<Value>(doc) {
                Ok(Value::Object(parsed)) => Ok(Value::Object(parsed)),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

/// <function=NAME> <parameter=K>V</parameter> </function> (Qwen3-Coder's
/// XML). Upstream: `functionBlock` (tool_parse.zig:306).
fn function_block(
    block: &str,
    schemas: Option<&Schemas>,
    complete: bool,
) -> Result<Option<Call>, Invalid> {
    let bytes = block.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_space_byte(bytes[i]) {
        i += 1;
    }
    if !block[i..].to_ascii_lowercase().starts_with("<function=") {
        return Ok(None);
    }
    i += 10;
    let name_start = i;
    while i < bytes.len() && bytes[i] != b'>' && !is_space_byte(bytes[i]) {
        i += 1;
    }
    if i == name_start || i >= bytes.len() || bytes[i] != b'>' {
        return Ok(None);
    }
    let name = &block[name_start..i];
    let body_start = i + 1;
    // The last </function> with only space after it
    let mut at = body_start;
    let mut close = None;
    while let Some(f) = find_ci(block, "</function>", at) {
        at = f + 1;
        if all_space(&block[f + 11..]) {
            close = Some(f);
        }
    }
    let Some(close) = close else { return Ok(None) };
    let body = py_strip(&block[body_start..close]);
    let params = parameter_blocks(body);
    if complete && !all_space(&params.residue) {
        return Ok(None);
    }
    let mut arguments = Map::new();
    for p in &params.items {
        let key = py_strip(p.key);
        let schema = match schemas {
            Some(s) => tool_params::schema_of(s, name, key),
            None => tool_params::empty_schema(),
        };
        arguments.insert(
            key.to_string(),
            tool_params::decode(p.value, &schema, true),
        );
    }
    Ok(Some(Call {
        name: name.to_string(),
        arguments: Value::Object(arguments),
    }))
}

/// One parameter block of a function body. Upstream: `Param`
/// (tool_parse.zig:332).
struct Param<'a> {
    key: &'a str,
    value: &'a str,
}

/// The parameter blocks of a function body, and the rest. Upstream:
/// `parameterBlocks` (tool_parse.zig:336) - <parameter=K> value
/// </parameter>, any case.
struct Params<'a> {
    items: Vec<Param<'a>>,
    residue: String,
}

fn parameter_blocks(body: &str) -> Params<'_> {
    let mut items: Vec<Param> = Vec::new();
    let mut residue = String::new();
    let mut pos: usize = 0;
    let mut kept: usize = 0;
    let bytes = body.as_bytes();
    while let Some(s) = find_ci(body, "<parameter=", pos) {
        pos = s + 1;
        let mut i = s + 11;
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'>' && !is_space_byte(bytes[i]) {
            i += 1;
        }
        if i == key_start || i >= bytes.len() || bytes[i] != b'>' {
            continue;
        }
        let key = &body[key_start..i];
        i += 1;
        if i < bytes.len() && bytes[i] == b'\n' {
            i += 1;
        }
        let Some(e) = find_ci(body, "</parameter>", i) else { break };
        let mut value = &body[i..e];
        if value.ends_with('\n') {
            value = &value[..value.len() - 1];
        }
        items.push(Param { key, value });
        residue.push_str(&body[kept..s]);
        kept = e + 12;
        pos = kept;
    }
    residue.push_str(&body[kept..]);
    Params { items, residue }
}

const GLM_TAGS: [(&str, &str); 4] = [
    ("key_open", GLM_KV),
    ("key_close", GLM_KE),
    ("value_open", GLM_VS),
    ("value_close", GLM_VE),
];

/// The next GLM argument tag at or after `from`: which, and where it starts and ends.
/// Upstream: `nextGlmTag` (tool_parse.zig:465).
fn next_glm_tag(block: &str, from: usize) -> Option<(&'static str, usize, usize)> {
    if from >= block.len() {
        return None;
    }
    let bytes = block.as_bytes();
    let mut i = from + bytes[from..].iter().position(|&b| b == b'<')?;
    loop {
        for (tag, text) in GLM_TAGS {
            if block[i..].starts_with(text) {
                return Some((tag, i, i + text.len()));
            }
        }
        i = i + 1 + bytes[i + 1..].iter().position(|&b| b == b'<')?;
    }
}

/// A GLM call whose `<arg_key>` the model wrote as whitespace gets it back before the word ahead of each lone tag.
/// Upstream: `repairGlmKeys` (tool_parse.zig:473).
pub fn repair_glm_keys(block: &str) -> String {
    if block.matches(GLM_KE).count() <= block.matches(GLM_KV).count() {
        return block.to_string();
    }
    let mut out = String::new();
    let mut copied = 0usize;
    let mut prev: Option<&str> = None;
    let mut prev_end = 0usize;
    let mut pos = 0usize;
    while let Some((tag, start, end)) = next_glm_tag(block, pos) {
        if tag == "key_close" && (prev.is_none() || prev == Some("value_close")) {
            let seg = prev_end;
            let mut e = start;
            while e > seg && is_space_byte(block.as_bytes()[e - 1]) {
                e -= 1;
            }
            let mut w = e;
            while w > seg && !is_space_byte(block.as_bytes()[w - 1]) {
                w -= 1;
            }
            if w == e || (prev.is_none() && all_space(&block[seg..w])) {
                return block.to_string();
            }
            out.push_str(&block[copied..w]);
            out.push_str(GLM_KV);
            copied = w;
        }
        prev = Some(tag);
        prev_end = end;
        pos = end;
    }
    out.push_str(&block[copied..]);
    out
}

/// The first `</arg_key>` at or after `from` that an `<arg_value>` follows, and where that value starts.
/// Upstream: `valueKey` (tool_parse.zig:539).
fn value_key(rest: &str, from: usize) -> Option<[usize; 2]> {
    let mut at = from;
    while let Some(ke) = find(rest, GLM_KE, at) {
        let mut j = ke + 10;
        while j < rest.len() && is_space_byte(rest.as_bytes()[j]) {
            j += 1;
        }
        if rest[j..].starts_with(GLM_VS) {
            return Some([ke, j + 11]);
        }
        at = ke + 1;
    }
    None
}

/// GLM's NAME, then its key and value pairs - values decoded as Qwen's
/// (without Python spellings). Upstream: `glmCall` (tool_parse.zig:501); it
/// cannot raise, so the port returns the Option alone.
fn glm_call(block: &str, schemas: Option<&Schemas>, complete: bool) -> Option<Call> {
    let fixed = repair_glm_keys(block);
    let block = fixed.as_str();
    let cut = find(block, GLM_KV, 0).unwrap_or(block.len());
    let name = py_strip(&block[..cut]);
    if name.is_empty() {
        return None;
    }
    // any one-line name, spaces included: parse keeps a name the request did not declare as text
    if name.bytes().any(|ch| matches!(ch, b'<' | b'>' | b'\n' | b'\r')) {
        return None;
    }
    let rest = &block[cut..];
    let mut pairs: Vec<Param> = Vec::new();
    let mut residue = String::new();
    let mut pos = 0usize;
    let mut kept = 0usize;
    let mut key_end = value_key(rest, 9);
    let mut value_end = find(rest, GLM_VE, 0);
    while let Some(s) = find(rest, GLM_KV, pos) {
        pos = s + 1;
        if key_end.is_some_and(|k| k[0] < s + 9) {
            key_end = value_key(rest, s + 9);
        }
        let Some(k) = key_end else { continue };
        if value_end.is_some_and(|ve| ve < k[1]) {
            value_end = find(rest, GLM_VE, k[1]);
        }
        let ve = value_end?; // the value never closes: no call (#2801)
        if let Some(next) = find(rest, GLM_KV, k[1]) {
            if next < ve {
                return None; // nor for one that ran into the next pair
            }
        }
        pairs.push(Param {
            key: &rest[s + 9..k[0]],
            value: &rest[k[1]..ve],
        });
        residue.push_str(&rest[kept..s]);
        kept = ve + 12;
        pos = kept;
    }
    residue.push_str(&rest[kept..]);
    if complete && !all_space(&residue) {
        return None;
    }
    let mut arguments = Map::new();
    for p in &pairs {
        let key = py_strip(p.key);
        let schema = match schemas {
            Some(s) => tool_params::schema_of(s, name, key),
            None => tool_params::empty_schema(),
        };
        arguments.insert(key.to_string(), tool_params::decode(p.value, &schema, false));
    }
    Some(Call {
        name: name.to_string(),
        arguments: Value::Object(arguments),
    })
}

/// Gemma 4's call:NAME{key:value,...} (or bare :NAME{...}): strings between
/// the fence markers, keys bare. Upstream: `gemmaCall` (tool_parse.zig:402).
fn gemma_call(block: &str) -> Result<Option<Call>, Invalid> {
    let bytes = block.as_bytes();
    let mut i = 0;
    if block.starts_with("call:") {
        i = 4;
    }
    if i >= bytes.len() || bytes[i] != b':' {
        return Ok(None);
    }
    i += 1;
    let name_start = i;
    while i < bytes.len() && (word(bytes[i]) || bytes[i] == b'.' || bytes[i] == b'-') {
        i += 1;
    }
    if i == name_start {
        return Ok(None);
    }
    let name = &block[name_start..i];
    while i < bytes.len() && is_space_byte(bytes[i]) {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'{' {
        return Ok(None);
    }
    let mut end = block.len();
    if block.ends_with("}\n") {
        end -= 1;
    }
    if end <= i || bytes[end - 1] != b'}' {
        return Ok(None);
    }
    let inner = &block[i..end];
    let fence = "<|\"|>";
    // The strings between the fences, marked so the bare keys can be
    // quoted without touching them
    let mut strings: Vec<&str> = Vec::new();
    let mut marked = String::new();
    let mut pos: usize = 0;
    while let Some(s) = find(inner, fence, pos) {
        let Some(e) = find(inner, fence, s + 5) else { break };
        marked.push_str(&inner[pos..s]);
        marked.push_str(&format!("\x00{}\x00", strings.len()));
        strings.push(&inner[s + 5..e]);
        pos = e + 5;
    }
    marked.push_str(&inner[pos..]);
    let src = marked.as_bytes();
    // Bare keys after { or , become quoted ones
    let mut keyed = String::new();
    let mut p: usize = 0;
    let mut copied: usize = 0;
    while p < src.len() {
        if p != 0 && !matches!(src[p - 1], b'{' | b',') {
            p += 1;
            continue;
        }
        let mut j = p;
        while j < src.len() && is_space_byte(src[j]) {
            j += 1;
        }
        if j >= src.len() || !(src[j].is_ascii_alphabetic() || src[j] == b'_') {
            p += 1;
            continue;
        }
        let k_start = j;
        while j < src.len() && (word(src[j]) || src[j] == b'-') {
            j += 1;
        }
        let key = &marked[k_start..j];
        while j < src.len() && is_space_byte(src[j]) {
            j += 1;
        }
        if j >= src.len() || src[j] != b':' {
            p += 1;
            continue;
        }
        keyed.push_str(&marked[copied..p]);
        keyed.push_str(&format!("\"{key}\":"));
        copied = j + 1;
        p = j;
        p += 1;
    }
    keyed.push_str(&marked[copied..]);
    // The strings return, quoted
    let mut text = keyed;
    for (idx, value) in strings.iter().enumerate() {
        let mark = format!("\x00{idx}\x00");
        let quoted = serde_json::to_string(value).unwrap_or_default();
        text = text.replace(&mark, &quoted);
    }
    Ok(Some(Call {
        name: name.to_string(),
        arguments: json_object(&Value::String(text))?,
    }))
}

/// Zig's JSON writer (json_write.zig:15 `stringify`), which the tool
/// surfaces lean on for byte-exact arguments: the compact or wide
/// separators, floats by Python's repr with NaN and Infinity spelled as
/// JavaScript does (json_write.zig:89 `floatJson`), strings as `serde`
/// writes them - the six short escapes and \uXXXX controls, the rest raw.
pub(crate) fn zig_stringify(v: &Value, compact: bool) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true".into() } else { "false".into() },
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_nan() {
                    "NaN".into()
                } else if f.is_infinite() {
                    if f > 0.0 { "Infinity".into() } else { "-Infinity".into() }
                } else {
                    crate::pyrepr::float_repr(f)
                }
            }
        }
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(|i| zig_stringify(i, compact)).collect();
            format!("[{}]", parts.join(if compact { "," } else { ", " }))
        }
        Value::Object(o) => {
            let sep = if compact { ":" } else { ": " };
            let parts: Vec<String> = o
                .iter()
                .map(|(k, val)| {
                    format!(
                        "{}{sep}{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        zig_stringify(val, compact)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(if compact { "," } else { ", " }))
        }
    }
}

/// `stream_tool_call_deltas`: each call's opening delta, then its arguments
/// in one more. Upstream: `deltas` (tool_streaming.zig:9) - the id, type and
/// name when truthy, else their fallbacks.
pub fn deltas(calls: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        let Some(function) = call.get("function") else { continue };
        let Some(function_object) = function.as_object() else { continue };
        let id = call
            .get("id")
            .filter(|v| truthy(v))
            .map(crate::tool_specs::py_str)
            .unwrap_or_else(|| format!("call_{index}"));
        let kind = call
            .get("type")
            .filter(|v| truthy(v))
            .map(crate::tool_specs::py_str)
            .unwrap_or_else(|| "function".into());
        let name = function_object
            .get("name")
            .filter(|v| truthy(v))
            .map(crate::tool_specs::py_str)
            .unwrap_or_default();
        let head = json!({
            "index": index,
            "id": id,
            "type": kind,
            "function": {"name": name, "arguments": ""},
        });
        out.push(wrap_calls(head));
        let args = function_object
            .get("arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !args.is_empty() {
            let more = json!({
                "index": index,
                "function": {"arguments": args},
            });
            out.push(wrap_calls(more));
        }
    }
    out
}

/// `{"tool_calls": [one]}`: one streamed call delta.
/// Upstream: `wrapCalls` (tool_streaming.zig:39).
pub fn wrap_calls(one: Value) -> Value {
    json!({"tool_calls": [one]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "get_weather"}}),
            json!({"type": "function", "function": {"name": "lookup_time"}}),
        ]
    }

    #[test]
    fn parses_the_qwen_markup() {
        let text = format!(
            "The weather: {}{}{} done.",
            OPENER,
            r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#,
            CLOSER
        );
        let tools = tools();
        let parsed = parse(&text, &tools, None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert!(parsed.content.contains("The weather:"), "{}", parsed.content);
        assert!(!parsed.content.contains("get_weather"), "{}", parsed.content);
        assert!(parsed.content.ends_with("done."), "{}", parsed.content);
    }

    #[test]
    fn parses_the_gemma_markup() {
        let text = r#"<|tool_call>{"name": "lookup_time", "arguments": {"tz": "UTC"}}<tool_call|>"#;
        let tools = tools();
        let parsed = parse(text, &tools, None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "lookup_time");
        assert!(parsed.content.trim().is_empty());
    }

    #[test]
    fn parses_the_custom_xml_markup_any_case() {
        let text = "One <wx:TOOL_CALL>{\"tool\": \"get_weather\", \"args\": {\"city\": \"Rome\"}}</wx:TOOL_CALL> two";
        let parsed = parse(text, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Rome"}"#);
        assert!(parsed.content.starts_with("One"), "{}", parsed.content);
        assert!(parsed.content.ends_with("two"), "{}", parsed.content);
    }

    #[test]
    fn parses_the_qwen_xml_function_block() {
        let text = format!(
            "{OPENER}\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n{CLOSER}"
        );
        let parsed = parse(&text, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parses_glm_markup() {
        let text = format!(
            "{OPENER}get_weather{GLM_KV}city{GLM_KE}{GLM_VS}Paris{GLM_VE}{CLOSER}"
        );
        let parsed = parse(&text, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parses_gemma_call_markup() {
        let text = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>, days:3}<tool_call|>";
        let parsed = parse(text, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris","days":3}"#);
    }

    #[test]
    fn parses_dsml_invokes() {
        let invoke = "<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke>";
        let text = format!("<\u{ff5c}DSML\u{ff5c}tool_calls>{invoke}</\u{ff5c}DSML\u{ff5c}tool_calls>");
        let parsed = parse(&text, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parses_bare_json_calls_and_the_json_fence() {
        let fenced =
            "```json\n[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}]\n```";
        let parsed = parse(fenced, &tools(), None);
        let calls = parsed.calls.expect("the reply calls a tool");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert!(parsed.content.is_empty());
        // A single call object works too
        let parsed = parse(
            r#"{ "name": "get_weather", "arguments": { } }"#,
            &tools(),
            None,
        );
        assert!(parsed.calls.is_some());
        // JSON that names an unoffered tool is a structured answer: content
        let parsed = parse(r#"{ "name": "not_offered", "x": 1 }"#, &tools(), None);
        assert!(parsed.calls.is_none());
        assert!(parsed.content.contains("not_offered"));
    }

    #[test]
    fn undeclared_tools_stay_text() {
        let text = format!(
            r#"{OPENER}{{"name": "unknown_fn", "arguments": {{}}}}{CLOSER}"#
        );
        let parsed = parse(&text, &tools(), None);
        assert!(parsed.calls.is_none());
        assert!(parsed.content.contains("unknown_fn"), "{}", parsed.content);
    }

    #[test]
    fn no_tools_means_no_calls() {
        let parsed = parse("plain text", &tools(), None);
        assert!(parsed.calls.is_none());
        assert_eq!(parsed.content, "plain text");
        let empty: Vec<Value> = vec![];
        let text = format!("{OPENER}{{}}{CLOSER}");
        let parsed = parse(&text, &empty, None);
        assert!(parsed.calls.is_none());
    }

    #[test]
    fn a_one_call_reply_drops_the_second_and_the_unparsed() {
        let text = format!(
            "one {OPENER}{{\"name\": \"get_weather\", \"arguments\": {{}}}}{CLOSER} two {OPENER}{{\"name\": \"lookup_time\"}}{CLOSER}"
        );
        let parsed = parse(&text, &tools(), Some(1));
        let calls = parsed.calls.expect("one call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        // The second call drops out of the reply entirely
        assert!(
            !parsed.content.contains("lookup_time"),
            "{}",
            parsed.content
        );
        // A rejected call is retained as text and counted, unlimited or one-call
        let malformed = format!("m {OPENER}not json at all{CLOSER} e");
        let parsed = parse(&malformed, &tools(), None);
        assert!(parsed.calls.is_none());
        assert_eq!(parsed.content, malformed.trim());
        assert_eq!(parsed.kept_unoffered, 1);
        assert_eq!(parsed.rejected_envelopes, 1);
        let parsed = parse(&malformed, &tools(), Some(1));
        assert!(parsed.calls.is_none());
        assert_eq!(parsed.content, malformed.trim());
        assert_eq!(parsed.kept_unoffered, 1);
    }

    #[test]
    fn close_call_completes_the_open_block() {
        let tools = vec![json!({"type": "function", "function": {"name": "lookup"}})];
        let open = format!(
            "{OPENER}\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n<parameter=n>\n5\n</parameter>\n"
        );
        // Nothing closes a finished call
        assert_eq!(close_call(&format!("{open}{CLOSER}"), &tools), "");
        // The one the text ends inside closes: </function> then the
        // closer, no newline between (tool_parse.zig:165)
        let closing = close_call(&open, &tools);
        assert_eq!(closing, format!("</function>{CLOSER}"));
        // An unoffered function does not
        let unoffered = format!("{OPENER}\n<function=nope>\n<parameter=x>\n1\n");
        assert_eq!(close_call(&unoffered, &tools), "");
        // The JSON-envelope body closes the same way
        let json_open = format!("{OPENER}{{\"name\": \"lookup\", \"arguments\": {{\"q\": \"a\"");
        assert_eq!(close_call(&json_open, &tools), format!("}}}}{CLOSER}"));
    }

    #[test]
    fn deltas_carry_the_opening_and_the_arguments() {
        let calls = vec![json!({
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_weather", "arguments": r#"{"city": "Paris"}"#},
        })];
        let d = deltas(&calls);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(
            d[1]["tool_calls"][0]["function"]["arguments"],
            r#"{"city": "Paris"}"#
        );
        // Missing id and type fall back
        let calls = vec![json!({"function": {"name": "x", "arguments": ""}})];
        let d = deltas(&calls);
        assert_eq!(d[0]["tool_calls"][0]["id"], "call_0");
        assert_eq!(d[0]["tool_calls"][0]["type"], "function");
        // A falsy id falls back too
        let calls = vec![json!({"id": "", "type": "function", "function": {"name": "x", "arguments": "y"}})];
        let d = deltas(&calls);
        assert_eq!(d[0]["tool_calls"][0]["id"], "call_0");
    }

    #[test]
    fn the_arguments_stringify_like_zig() {
        assert_eq!(
            zig_stringify(&json!({"a": 1, "b": [true, null]}), true),
            r#"{"a":1,"b":[true,null]}"#
        );
        assert_eq!(zig_stringify(&json!({"a": 1, "b": 2}), false), r#"{"a": 1, "b": 2}"#);
        assert_eq!(zig_stringify(&json!({}), true), "{}");
        assert_eq!(zig_stringify(&json!([]), false), "[]");
        // Floats by Python's repr
        assert_eq!(zig_stringify(&json!({"k": 5.0}), true), r#"{"k":5.0}"#);
        assert_eq!(zig_stringify(&json!([1e16]), true), "[1e+16]");
        assert_eq!(zig_stringify(&json!("é\nx"), true), "\"é\\nx\"");
    }

    /// The arguments the parser gives the client for one case.
    /// Upstream: `caseArguments` (tool_parse_test.zig:86).
    fn witness_case_arguments(c: crate::tool_union_witness::Case) -> String {
        let tools = crate::tool_union_witness::tools_with(c.schema, c.defs);
        let r = parse(&crate::tool_union_witness::reply(c.value), &tools, None);
        r.calls.expect("the witness calls shell")[0]["function"]["arguments"]
            .as_str()
            .expect("arguments are text")
            .to_string()
    }

    /// Upstream: `tool_parse_test.zig:33  test "a parameter whose schema is a union comes back as the value the model wrote"`.
    #[test]
    fn a_parameter_whose_schema_is_a_union_comes_back_as_the_value_the_model_wrote() {
        for c in crate::tool_union_witness::CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:40  test "a quoted string under a union stays the text the model wrote"`.
    #[test]
    fn a_quoted_string_under_a_union_stays_the_text_the_model_wrote() {
        for c in crate::tool_union_witness::QUOTED_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:47  test "a parameter whose schema points at a definition comes back as the value the model wrote"`.
    #[test]
    fn a_parameter_whose_schema_points_at_a_definition_comes_back_as_the_value_the_model_wrote() {
        for c in crate::tool_union_witness::REF_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:54  test "a parameter whose schema combines branches comes back as the value the model wrote"`.
    #[test]
    fn a_parameter_whose_schema_combines_branches_comes_back_as_the_value_the_model_wrote() {
        for c in crate::tool_union_witness::COMBINED_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:61  test "a parameter whose schema names a number and an integer takes the integer"`.
    #[test]
    fn a_parameter_whose_schema_names_a_number_and_an_integer_takes_the_integer() {
        for c in crate::tool_union_witness::NUMBER_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:68  test "a parameter whose schema constrains the value with every keyword comes back as the value the model wrote"`.
    #[test]
    fn a_parameter_whose_schema_constrains_the_value_with_every_keyword_comes_back_as_the_value_the_model_wrote() {
        for c in crate::tool_union_witness::KEYWORD_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:75  test "a parameter whose schema points at a definition by pointer comes back as the value the model wrote"`.
    #[test]
    fn a_parameter_whose_schema_points_at_a_definition_by_pointer_comes_back_as_the_value_the_model_wrote() {
        for c in crate::tool_union_witness::POINTER_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }

    /// Upstream: `tool_parse_test.zig:82  test "a parameter whose schema names no kinds constrains nothing"`.
    #[test]
    fn a_parameter_whose_schema_names_no_kinds_constrains_nothing() {
        for c in crate::tool_union_witness::UNCONSTRAINED_CASES {
            assert_eq!(c.expected, witness_case_arguments(c));
        }
    }
}
