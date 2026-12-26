//! MiniMax-M3's tool calls (`]<]minimax[>[`-prefixed XML) rewritten as
//! DeepSeek-V4's DSML, which the parser reads.
//!
//! Port of `zig/src/server/tool_minimax.zig` (219 lines, 2 tests).

use crate::json_write::{dumps_with, Options};
use crate::logprob_parts::Close;
use crate::reply_text::CALLS;
use crate::tool_kinds;
use crate::tool_params;
use serde_json::{Map, Value};

/// The namespace prefix of MiniMax-M3's call markup.
///
/// Upstream: `ns` (tool_minimax.zig:10).
pub const NS: &str = "]<]minimax[>[";
/// Upstream: `open` (tool_minimax.zig:11).
pub const OPEN: &str = "]<]minimax[>[<tool_call>";
/// Upstream: `close` (tool_minimax.zig:12).
pub const CLOSE: &str = "]<]minimax[>[</tool_call>";
const DSML_OPEN: &str = CALLS[2].0;
const DSML_CLOSE: &str = CALLS[2].1;

/// `text` with each complete, well-formed MiniMax call block as a DSML block
/// typed by the tools' schemas.
///
/// Upstream: `dsml` (tool_minimax.zig:17).
pub fn dsml(text: &str, tools: &[Value]) -> String {
    if tools.is_empty() || !text.contains(OPEN) {
        return text.to_string();
    }
    let schemas = tool_params::schemas(tools);
    let mut out = String::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find(OPEN) {
        let s = pos + rel;
        let body_start = s + OPEN.len();
        let Some(close_rel) = text[body_start..].find(CLOSE) else {
            break;
        };
        let e = body_start + close_rel;
        out.push_str(&text[pos..s]);
        if let Some(b) = block(&text[body_start..e], &schemas) {
            out.push_str(&b);
        } else if let Some(n) = text[body_start..e].find(OPEN) {
            // a nearer opener owns the closer: this opener is unclosed, keep its text
            let next = body_start + n;
            out.push_str(&text[s..next]);
            pos = next;
            continue;
        } else {
            out.push_str(&text[s..e + CLOSE.len()]);
        }
        pos = e + CLOSE.len();
    }
    out.push_str(&text[pos..]);
    out
}

/// The close token's byte offset after complete MiniMax call blocks before
/// it have been rewritten.
///
/// Upstream: `closeAfterRewrite` (tool_minimax.zig:41).
pub fn close_after_rewrite(raw: &str, tools: &[Value], at: Close) -> Close {
    match at {
        Close::Token(token) if token <= raw.len() && raw[..token].contains(OPEN) => {
            Close::Token(dsml(&raw[..token], tools).len())
        }
        other => other,
    }
}

/// An element's opener: its name and the first byte of its contents.
///
/// Upstream: `Opener` (tool_minimax.zig:52).
struct Opener<'a> {
    tag: &'a str,
    content: usize,
}

/// Upstream: `opener` (tool_minimax.zig:54).
fn opener(text: &str, at: usize) -> Option<Opener<'_>> {
    if at > text.len() || !text[at..].starts_with(&format!("{NS}<")) {
        return None;
    }
    let start = at + NS.len() + 1;
    let gt = text[start..].find('>')? + start;
    let tag = &text[start..gt];
    if tag.is_empty() || tag.starts_with('/') {
        return None;
    }
    Some(Opener {
        tag,
        content: gt + 1,
    })
}

/// One parsed element: its tag, decoded value and end offset.
///
/// Upstream: `Parsed` (tool_minimax.zig:63).
struct Parsed<'a> {
    tag: &'a str,
    value: Value,
    end: usize,
}

const MAX_DEPTH: usize = 64;

/// One element and its matching closer, read without rescanning any descendant.
///
/// Upstream: `element` (tool_minimax.zig:67).
fn element<'a>(
    text: &'a str,
    at: &mut usize,
    schema: &tool_params::Schema,
    depth: usize,
) -> Option<Parsed<'a>> {
    if depth >= MAX_DEPTH {
        return None;
    }
    let opened = opener(text, *at)?;
    let current = tool_kinds::resolved(&schema.value, &schema.root)?;
    let kind = if current.is_object() {
        current.get("type")
    } else {
        None
    };
    let structured = current.is_object()
        && (current.get("properties").is_some()
            || current.get("items").is_some()
            || (kind
                .and_then(Value::as_str)
                .is_some_and(|k| k == "object" || k == "array")));
    let closer = format!("{NS}</{}>", opened.tag);
    if closer.len() > 256 {
        return None;
    }
    let mut p = opened.content;
    let lead = p + (text[p..].len() - text[p..].trim_start_matches([' ', '\t', '\r', '\n']).len());
    if !structured || !text[lead..].starts_with(&format!("{NS}<")) {
        let end = text[p..].find(&closer)? + p;
        // a literal NaN or Infinity refuses a value its schema reads only as JSON;
        // a string's text is kept as written
        if !tool_params::finite_json(&text[p..end]) && tool_params::json_only(schema) {
            return None;
        }
        let decoded = tool_params::decode(&text[p..end], schema, false);
        *at = end + closer.len();
        return Some(Parsed {
            tag: opened.tag,
            value: decoded,
            end: *at,
        });
    }
    let mut items: Vec<Value> = Vec::new();
    let mut obj = Map::new();
    let mut all_items = true;
    while p < text.len() {
        p += text[p..].len() - text[p..].trim_start_matches([' ', '\t', '\r', '\n']).len();
        if text[p..].starts_with(&closer) {
            *at = p + closer.len();
            let value = if all_items && !items.is_empty() {
                Value::Array(items)
            } else {
                Value::Object(obj)
            };
            return Some(Parsed {
                tag: opened.tag,
                value,
                end: *at,
            });
        }
        let child_open = opener(text, p)?;
        let is_item = child_open.tag == "item";
        let sub = child_schema(&current, &schema.root, child_open.tag, is_item);
        let child = element(
            text,
            &mut p,
            &tool_params::Schema {
                value: sub,
                root: schema.root.clone(),
            },
            depth + 1,
        )?;
        all_items = all_items && is_item;
        if is_item {
            items.push(child.value.clone());
        }
        obj.insert(child.tag.to_string(), child.value);
    }
    None
}

/// The schema for one nested name, resolving references and selecting a
/// supported combiner branch.
///
/// Upstream: `childSchema` (tool_minimax.zig:107).
fn child_schema(schema: &Value, root: &Value, tag: &str, is_item: bool) -> Value {
    if schema.is_object() {
        if is_item {
            if let Some(items) = schema.get("items") {
                return items.clone();
            }
        }
        if let Some(properties) = schema.get("properties") {
            if properties.is_object() {
                if let Some(child) = properties.get(tag) {
                    return child.clone();
                }
            }
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            let Some(branches) = schema.get(key) else { continue };
            let Some(branches) = branches.as_array() else {
                continue;
            };
            for branch in branches {
                let Some(current) = tool_kinds::resolved(branch, root) else {
                    continue;
                };
                if !current.is_object() {
                    continue;
                }
                if is_item && current.get("items").is_some() {
                    return child_schema(&current, root, tag, is_item);
                }
                if let Some(properties) = current.get("properties") {
                    if properties.is_object() && properties.get(tag).is_some() {
                        return child_schema(&current, root, tag, is_item);
                    }
                }
            }
        }
    }
    Value::Object(Map::new())
}

/// Text safe to interpolate in a DSML tag or attribute.
///
/// Upstream: `safeName` (tool_minimax.zig:125).
fn safe_name(text: &str) -> bool {
    !text.contains('"') && !text.contains("<\u{ff5c}DSML\u{ff5c}")
}

/// Upstream: `safeValue` (tool_minimax.zig:129).
fn safe_value(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.as_f64().is_none_or(|f| !f.is_nan()),
        Value::Array(items) => items.iter().all(safe_value),
        Value::Object(obj) => obj
            .iter()
            .all(|(key, item)| safe_name(key) && safe_value(item)),
        _ => true,
    }
}

/// One block's invokes as DSML, or None when anything in it is not a
/// well-formed invoke.
///
/// Upstream: `block` (tool_minimax.zig:144).
fn block(body: &str, schemas: &tool_params::Schemas) -> Option<String> {
    let invoke = format!("{NS}<invoke name=\"");
    let invoke_end = format!("{NS}</invoke>");
    let mut out = String::new();
    out.push_str(DSML_OPEN);
    let mut p = 0usize;
    let mut calls = 0usize;
    loop {
        let rest = body[p..].trim_start_matches([' ', '\t', '\r', '\n']);
        p = body.len() - rest.len();
        if p == body.len() {
            break;
        }
        if !rest.starts_with(&invoke) {
            return None;
        }
        let n0 = p + invoke.len();
        let q = body[n0..].find("\">")? + n0;
        let name = &body[n0..q];
        if !safe_name(name) {
            return None;
        }
        out.push_str(&format!("\n<\u{ff5c}DSML\u{ff5c}invoke name=\"{name}\">"));
        let mut k = q + 2;
        loop {
            let r = body[k..].trim_start_matches([' ', '\t', '\r', '\n']);
            k = body.len() - r.len();
            if body[k..].starts_with(&invoke_end) {
                break;
            }
            let child_open = opener(body, k)?;
            let mut cut = k;
            let schema = tool_params::schema_of(schemas, name, child_open.tag);
            let el = element(body, &mut cut, &schema, 0)?;
            if !safe_name(el.tag) || !safe_value(&el.value) {
                return None;
            }
            k = el.end;
            let spelled = dumps_with(
                &el.value,
                &Options {
                    ascii: true,
                    compact: false,
                },
            );
            out.push_str(&format!(
                "<\u{ff5c}DSML\u{ff5c}parameter name=\"{}\" string=\"false\">{spelled}</\u{ff5c}DSML\u{ff5c}parameter>",
                el.tag
            ));
        }
        out.push_str("</\u{ff5c}DSML\u{ff5c}invoke>");
        p = k + invoke_end.len();
        calls += 1;
    }
    if calls == 0 {
        return None;
    }
    out.push('\n');
    out.push_str(DSML_CLOSE);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args_of(call: &Value) -> Value {
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap()
    }

    /// Upstream: `tool_minimax.zig:183  test "tool_minimax: the template's calls as DSML, typed by the schema, nested items as arrays"`.
    #[test]
    fn the_templates_calls_as_dsml_typed_by_the_schema_nested_items_as_arrays() {
        let tools = vec![json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}}}}})];
        let text = format!(
            "Checking.{OPEN}\n{NS}<invoke name=\"get_weather\">{NS}<city>Paris{NS}</city>{NS}<days>3{NS}</days>{NS}<tags>{NS}<item>a{NS}</item>{NS}<item>b{NS}</item>{NS}</tags>{NS}</invoke>\n{CLOSE}"
        );
        let got = dsml(&text, &tools);
        let parsed = crate::tool_parse::parse(&got, &tools, None);
        assert_eq!(parsed.content, "Checking.");
        let calls = parsed.calls.expect("a call");
        let args = args_of(&calls[0]);
        assert_eq!(args.get("city").unwrap(), "Paris");
        assert_eq!(args.get("days").unwrap(), &json!(3));
        assert_eq!(args.get("tags").unwrap()[1], "b");
        // a block still being written stays as written
        let partial = format!("x{OPEN}{NS}<invoke name=\"get_weather\">");
        assert_eq!(dsml(&partial, &tools), partial);
    }

    /// Upstream: `tool_minimax.zig:204  test "tool_minimax: a nearer opener owns the closer, so a junk opener ahead of it loses nothing"`.
    #[test]
    fn a_nearer_opener_owns_the_closer_so_a_junk_opener_ahead_of_it_loses_nothing() {
        let tools = vec![json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})];
        let text = format!(
            "Go {OPEN}oops{OPEN}{NS}<invoke name=\"get_weather\">{NS}<city>Paris{NS}</city>{NS}</invoke>{CLOSE}"
        );
        let parsed = crate::tool_parse::parse(&dsml(&text, &tools), &tools, None);
        let calls = parsed.calls.expect("a call");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        // an opener inside an element's value is still the block's own text
        let held = format!(
            "{OPEN}{NS}<invoke name=\"get_weather\">{NS}<city>holds {OPEN} text{NS}</city>{NS}</invoke>{CLOSE}"
        );
        let kept = crate::tool_parse::parse(&dsml(&held, &tools), &tools, None);
        assert_eq!(kept.calls.expect("a call").len(), 1);
    }

    /// Port-added: `close_after_rewrite` moves a token offset only past a
    /// rewritten MiniMax block, and leaves other close kinds alone.
    #[test]
    fn close_after_rewrite_moves_only_a_token_past_a_rewritten_block() {
        let tools = vec![json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})];
        let block = format!(
            "{OPEN}{NS}<invoke name=\"get_weather\">{NS}<city>Paris{NS}</city>{NS}</invoke>{CLOSE}"
        );
        let raw = format!("{block}tail");
        let rewritten = dsml(&raw, &tools);
        let at = match close_after_rewrite(&raw, &tools, Close::Token(raw.len())) {
            Close::Token(n) => n,
            other => panic!("expected a token close, got {other:?}"),
        };
        assert_eq!(at, rewritten.len());
        assert_eq!(
            close_after_rewrite("plain", &tools, Close::Token(3)),
            Close::Token(3)
        );
        assert_eq!(
            close_after_rewrite("plain", &tools, Close::Spelled),
            Close::Spelled
        );
        assert_eq!(
            close_after_rewrite("plain", &tools, Close::Pending),
            Close::Pending
        );
    }
}
