//! A GLM call max_tokens cut (`NAME<arg_key>K</arg_key><arg_value>V`...): its
//! arguments as an XML stream cuts them.
//!
//! Port of `zig/src/server/tool_glm_cut.zig` (86 lines). The Zig allocator
//! becomes owned `String`/`Value` buffers; the id is minted with the port's
//! `ids::make`, as upstream calls `ids.make(a, "call_", 24)`.

use crate::reply_text::{partial_tag, py_lstrip, py_strip};
use crate::tool_params;
use serde_json::{json, Value};

const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VALUE_OPEN: &str = "<arg_value>";
const VALUE_CLOSE: &str = "</arg_value>";

/// A reply max_tokens cut inside a GLM call: the whole calls before it, then
/// it, cut; None when it ends in none.
///
/// Upstream: `cutCalls` (tool_glm_cut.zig:18).
pub fn cut_calls(text: &str, tools: &[Value]) -> Option<Vec<Value>> {
    let start = crate::tool_parse::open_call(text)?;
    let cut = cut_call(&text[start + crate::tool_parse::OPENER.len()..], tools)?;
    let mut out = crate::tool_parse::parse_envelopes(&text[..start], tools, None)
        .calls
        .unwrap_or_default();
    out.push(cut);
    Some(out)
}

/// The call an open envelope's `written` payload begins, arguments as far as
/// written; None unless it names a tool.
///
/// Upstream: `cutCall` (tool_glm_cut.zig:26).
fn cut_call(written: &str, tools: &[Value]) -> Option<Value> {
    let block = crate::tool_parse::repair_glm_keys(written);
    let mut pos = block.find(KEY_OPEN)?; // the name is whole once its first key opens
    let name = offered(py_strip(&block[..pos]), tools)?;
    let schemas = tool_params::schemas(tools);
    let mut args = String::new();
    loop {
        let trimmed = py_lstrip(&block[pos..]);
        pos = block.len() - trimmed.len();
        if !block[pos..].starts_with(KEY_OPEN) {
            if cut_tag(&block[pos..], KEY_OPEN) || cut_tag(&block[pos..], "</tool_call>") {
                break;
            }
            return None; // text after an argument: not GLM's markup
        }
        let key_start = pos + KEY_OPEN.len();
        let Some(key_end_rel) = block[key_start..].find(KEY_CLOSE) else {
            break; // cut inside a key
        };
        let key_end = key_start + key_end_rel;
        let after_key = &block[key_end + KEY_CLOSE.len()..];
        let mut at = block.len() - py_lstrip(after_key).len();
        if !block[at..].starts_with(VALUE_OPEN) {
            if cut_tag(&block[at..], VALUE_OPEN) {
                break;
            }
            return None;
        }
        at += VALUE_OPEN.len();
        let key = py_strip(&block[key_start..key_end]);
        let schema = tool_params::schema_of(&schemas, name.as_str(), key);
        let typed = tool_params::schema_takes_json(&schema);
        args.push(if args.is_empty() { '{' } else { ',' });
        args.push_str(&quote(key));
        args.push(':');
        let Some(value_end_rel) = block[at..].find(VALUE_CLOSE) else {
            let cut = partial_tag(&block[at..], VALUE_CLOSE);
            let value = &block[at..block.len() - cut];
            if typed {
                args.push_str(value);
            } else {
                let quoted = quote(value);
                args.push_str(&quoted[..quoted.len() - 1]); // its closing quote never came
            }
            break;
        };
        let value_end = at + value_end_rel;
        let value = &block[at..value_end];
        let whole = tool_params::decode(value, &schema, false); // as tool_parse reads a GLM value
        if typed {
            args.push_str(&serde_json::to_string(&whole).unwrap_or_default());
        } else {
            args.push_str(&quote(value));
        }
        pos = value_end + VALUE_CLOSE.len();
    }
    let function = json!({"name": name, "arguments": args});
    Some(json!({
        "id": crate::ids::make("call_", 24),
        "type": "function",
        "function": function,
    }))
}

/// `rest` is all the reply wrote of `tag` before the cut (nothing included).
///
/// Upstream: `cutTag` (tool_glm_cut.zig:74).
fn cut_tag(rest: &str, tag: &str) -> bool {
    rest.len() < tag.len() && tag.starts_with(rest)
}

/// The offered tool's spelling of a GLM call's one-line `name`, as
/// `tool_parse.parse` matches it; None if none.
///
/// Upstream: `offered` (tool_glm_cut.zig:79).
fn offered(name: &str, tools: &[Value]) -> Option<String> {
    if name.is_empty() || name.contains(['<', '>', '\n', '\r']) {
        return None;
    }
    for tool in tools {
        let spelled = crate::tool_specs::tool_name(tool);
        if !spelled.is_empty() && spelled.eq_ignore_ascii_case(name) {
            return Some(spelled);
        }
    }
    None
}

/// A JSON string literal as upstream `json.quote` writes it (non-ASCII kept).
fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        })]
    }

    fn write_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        })]
    }

    /// Upstream: `tool_protocol_security_test.zig:230  test "length-cut legacy names match tools case-insensitively"` (the GLM half).
    #[test]
    fn length_cut_legacy_names_match_tools_case_insensitively() {
        let glm = cut_calls("<tool_call>LOOKUP\n<arg_key>q</arg_key>\n<arg_value>Par", &tools())
            .expect("a cut GLM call");
        assert_eq!(glm.len(), 1);
        assert_eq!(glm[0]["function"]["name"], "lookup");
        assert_eq!(glm[0]["function"]["arguments"], "{\"q\":\"Par");
    }

    /// Upstream: `audit_api_regressions_test.zig:37  test "API-1: tool-shaped JSON prose before a cut call is not a second call"` (the GLM half).
    #[test]
    fn tool_shaped_json_prose_before_a_cut_call_is_not_a_second_call() {
        let text = "{\"name\":\"lookup\",\"arguments\":{\"q\":\"prose\"}}\n<tool_call>lookup<arg_key>q</arg_key><arg_value>real";
        let calls = cut_calls(text, &tools()).expect("a cut call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "lookup");
        assert_eq!(calls[0]["function"]["arguments"], "{\"q\":\"real");
    }

    /// Upstream: `tool_glm_stream_test.zig:246  test "a cut GLM value replays from the stream as tool_glm_cut cuts it"` (the cut shapes).
    #[test]
    fn a_cut_glm_value_replays_from_the_stream_as_tool_glm_cut_cuts_it() {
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
            let calls = cut_calls(text, &write_tools()).expect("a cut call");
            assert_eq!(calls[0]["function"]["arguments"], want);
        }
    }

    /// Port-added: a complete value is read through the tool's schema (a
    /// typed field is decoded, a string is kept as written); a cut mid-tag
    /// keeps what came before; an unoffered name or non-GLM text yields none.
    #[test]
    fn whole_values_decode_by_schema_and_non_glm_text_yields_none() {
        let text = "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value><arg_key>limit</arg_key><arg_value>12</arg_value><arg_key>content</arg_key><arg_value>hi";
        let calls = cut_calls(text, &write_tools()).expect("a cut call");
        assert_eq!(
            calls[0]["function"]["arguments"],
            "{\"path\":\"notes.txt\",\"limit\":12,\"content\":\"hi"
        );
        assert!(cut_calls("<tool_call>nobody<arg_key>q</arg_key><arg_value>x", &tools()).is_none());
        assert!(cut_calls("<tool_call>lookup\n<arg_key>q</arg_key><arg_value>x</arg_value>trailing", &tools()).is_none());
        assert!(cut_calls("plain text", &tools()).is_none());
        // the id has the call_ shape with 24 lowercase hex digits
        let id = calls[0]["id"].as_str().unwrap();
        assert!(id.starts_with("call_") && id.len() == 29);
    }
}
