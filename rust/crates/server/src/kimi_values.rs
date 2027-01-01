//! Kimi XTML's JSON literals and tool-result ordering, adapted from Moonshot AI's K3.1
//! release encoding_k3.py.
//!
//! Port of `zig/src/server/kimi_values.zig` (209 lines). The allocator and the
//! `json.parse` result wrapper are dropped: values are owned `serde_json::Value`s
//! (objects keep insertion order through the workspace `preserve_order` feature),
//! and parsing goes through the server's Python-shaped `json_parse` (the same
//! decoder `json.zig` names upstream). Errors are the upstream names in
//! [`KimiError`], shared with `kimi_prompt` and `kimi_reply`.

// Copyright (c) 2026 Moonshot AI; release license: LICENSES/Kimi-K3.1-Pro.txt.
use serde_json::{Map, Value};

use crate::json_parse;
use crate::json_write::{Options, dumps_with};

/// The shared XTML refusal names (`kimi_prompt.zig`, `kimi_values.zig`,
/// `kimi_reply.zig` error sets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KimiError {
    BadKimiMessages,
    BadKimiEffort,
    BadKimiContent,
    KimiVisionUnsupported,
    BadKimiCalls,
    MissingKimiToolName,
    BadKimiRole,
    BadKimiName,
    BadKimiArguments,
}

impl KimiError {
    /// The Zig error name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            KimiError::BadKimiMessages => "BadKimiMessages",
            KimiError::BadKimiEffort => "BadKimiEffort",
            KimiError::BadKimiContent => "BadKimiContent",
            KimiError::KimiVisionUnsupported => "KimiVisionUnsupported",
            KimiError::BadKimiCalls => "BadKimiCalls",
            KimiError::MissingKimiToolName => "MissingKimiToolName",
            KimiError::BadKimiRole => "BadKimiRole",
            KimiError::BadKimiName => "BadKimiName",
            KimiError::BadKimiArguments => "BadKimiArguments",
        }
    }
}

impl std::fmt::Display for KimiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for KimiError {}

/// `json.dumps` with upstream's options (non-ASCII kept, spaced unless compact).
pub(crate) fn stringify(v: &Value, compact: bool) -> String {
    dumps_with(
        v,
        &Options {
            ascii: false,
            compact,
        },
    )
}

/// `v.strField(key) == want` (kimi_values.zig:9).
#[must_use]
pub fn field_is(v: &Value, key: &str, want: &str) -> bool {
    crate::json::get(v, key).and_then(Value::as_str) == Some(want)
}

/// One rendered tool argument (`Argument` kimi_values.zig:14).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Argument {
    pub key: String,
    pub kind: &'static str,
    pub text: String,
}

/// Parsed arguments (`Arguments` kimi_values.zig:15): typed items, or the raw
/// non-object string.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Arguments {
    pub items: Vec<Argument>,
    pub raw: Option<String>,
}

/// Recursively sorts object keys by byte order; arrays keep their order
/// (`sorted` kimi_values.zig:18).
#[must_use]
pub fn sorted(v: &Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        Value::Object(object) => {
            let mut keys: Vec<&String> = object.keys().collect();
            keys.sort_unstable();
            let mut out = Map::new();
            for key in keys {
                out.insert(key.clone(), sorted(&object[key]));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// JSON type name of a value (`kind` kimi_values.zig:41).
#[must_use]
pub fn kind(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

/// A string's own text, else the JSON rendering (`text` kimi_values.zig:54).
#[must_use]
pub fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => stringify(other, false),
    }
}

fn space(s: &[u8], at: &mut usize) {
    while *at < s.len() && matches!(s[*at], b' ' | b'\t' | b'\r' | b'\n') {
        *at += 1;
    }
}

/// One raw JSON value's end; its original non-string bytes must survive argument
/// rendering (`valueEnd` kimi_values.zig:62).
fn value_end(s: &[u8], start: usize) -> Option<usize> {
    let mut at = start;
    let mut depth: usize = 0;
    let mut quoted = false;
    while at < s.len() {
        let c = s[at];
        if quoted {
            if c == b'\\' {
                at += 1;
                if at >= s.len() {
                    return None;
                }
            } else if c == b'"' {
                quoted = false;
                if depth == 0 {
                    return Some(at + 1);
                }
            }
            at += 1;
            continue;
        }
        match c {
            b'"' => quoted = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
                if depth == 0 {
                    return Some(at + 1);
                }
            }
            b',' | b' ' | b'\t' | b'\r' | b'\n' if depth == 0 => break,
            b',' | b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => {}
        }
        at += 1;
    }
    if quoted || depth != 0 || at == start {
        None
    } else {
        Some(at)
    }
}

/// Python's `JSONDecoder(strict=False)` permits literal control bytes in strings
/// (`decode` kimi_values.zig:90).
fn decode(s: &[u8]) -> Option<Value> {
    let mut escaped: Vec<u8> = Vec::with_capacity(s.len());
    let mut quoted = false;
    let mut slash = false;
    for &c in s {
        if quoted && !slash && c < 32 {
            let hex = b"0123456789abcdef";
            escaped.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                hex[usize::from(c >> 4)],
                hex[usize::from(c & 15)],
            ]);
        } else {
            escaped.push(c);
        }
        if c == b'"' && !slash {
            quoted = !quoted;
        }
        slash = quoted && c == b'\\' && !slash;
    }
    json_parse::parse(&escaped).ok()
}

fn object_args(s: &str) -> Option<Vec<Argument>> {
    let bytes = s.as_bytes();
    let mut at: usize = 0;
    space(bytes, &mut at);
    if at >= bytes.len() || bytes[at] != b'{' {
        return None;
    }
    at += 1;
    space(bytes, &mut at);
    let mut out: Vec<Argument> = Vec::new();
    if at < bytes.len() && bytes[at] == b'}' {
        return Some(out);
    }
    while at < bytes.len() {
        let key_end = value_end(bytes, at)?;
        let key = decode(&bytes[at..key_end])?;
        let Value::String(key) = key else {
            return None;
        };
        at = key_end;
        space(bytes, &mut at);
        if at >= bytes.len() || bytes[at] != b':' {
            return None;
        }
        at += 1;
        space(bytes, &mut at);
        let end = value_end(bytes, at)?;
        let v = decode(&bytes[at..end])?;
        out.push(Argument {
            key,
            kind: kind(&v),
            text: match &v {
                Value::String(st) => st.clone(),
                _ => s[at..end].to_string(),
            },
        });
        at = end;
        space(bytes, &mut at);
        if at < bytes.len() && bytes[at] == b'}' {
            return Some(out);
        }
        if at >= bytes.len() || bytes[at] != b',' {
            return None;
        }
        at += 1;
        space(bytes, &mut at);
    }
    None
}

/// Tool arguments: typed items for objects and JSON-object strings, raw text
/// otherwise (`arguments` kimi_values.zig:143).
pub fn arguments(v: &Value) -> Result<Arguments, KimiError> {
    match v {
        Value::Null => Ok(Arguments::default()),
        Value::String(s) => {
            if s.is_empty() {
                Ok(Arguments::default())
            } else if let Some(items) = object_args(s) {
                Ok(Arguments { items, raw: None })
            } else {
                Ok(Arguments {
                    items: Vec::new(),
                    raw: Some(s.clone()),
                })
            }
        }
        Value::Object(object) => {
            let mut items = Vec::with_capacity(object.len());
            for (key, item) in object {
                items.push(Argument {
                    key: key.clone(),
                    kind: kind(item),
                    text: text(item),
                });
            }
            Ok(Arguments { items, raw: None })
        }
        _ => Err(KimiError::BadKimiArguments),
    }
}

/// A tool result matched against a call (`Match` kimi_values.zig:169).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pub position: usize,
    pub name: Option<String>,
}

/// Finds the call whose `id` is `id` (`matched` kimi_values.zig:171).
#[must_use]
pub fn matched(calls: &[Value], id: &Value) -> Option<Match> {
    let Value::String(id) = id else {
        return None;
    };
    for (i, call) in calls.iter().enumerate() {
        let Some(key) = crate::json::get(call, "id").and_then(Value::as_str) else {
            continue;
        };
        if key != id {
            continue;
        }
        let function = crate::json::get(call, "function").unwrap_or(call);
        return Some(Match {
            position: i + 1,
            name: crate::json::get(function, "name")
                .and_then(Value::as_str)
                .map(str::to_string),
        });
    }
    None
}

fn result_id(message: &Value) -> &Value {
    crate::json::get(message, "tool_call_id")
        .or_else(|| crate::json::get(message, "id"))
        .unwrap_or(&Value::Null)
}

/// A fully matched run is ordered by call id; unmatched runs keep their original
/// order and names (`orderResults` kimi_values.zig:184).
#[must_use]
pub fn order_results(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    let mut calls: &[Value] = &[];
    let mut at: usize = 0;
    while at < messages.len() {
        let m = &messages[at];
        if field_is(m, "role", "assistant") {
            calls = crate::json::get(m, "tool_calls")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice);
        }
        if !field_is(m, "role", "tool") {
            out.push(m.clone());
            at += 1;
            continue;
        }
        let start = at;
        let mut all = true;
        while at < messages.len() && field_is(&messages[at], "role", "tool") {
            all = all && matched(calls, result_id(&messages[at])).is_some();
            at += 1;
        }
        if !all {
            out.extend_from_slice(&messages[start..at]);
            continue;
        }
        let mut run: Vec<Value> = messages[start..at].to_vec();
        for i in 1..run.len() {
            let item = run[i].clone();
            let item_position = matched(calls, result_id(&item))
                .expect("matched run")
                .position;
            let mut j = i;
            while j > 0 {
                let prev_position = matched(calls, result_id(&run[j - 1]))
                    .expect("matched run")
                    .position;
                if item_position >= prev_position {
                    break;
                }
                run[j] = run[j - 1].clone();
                j -= 1;
            }
            run[j] = item;
        }
        for item in run {
            let hit = matched(calls, result_id(&item)).expect("matched run");
            let mut resolved = item;
            if let Some(name) = hit.name {
                if let Value::Object(ref mut object) = resolved {
                    object.insert("tool".into(), Value::String(name.clone()));
                    if object.contains_key("name") {
                        object.insert("name".into(), Value::String(name));
                    }
                }
            }
            out.push(resolved);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Port-added walk (upstream kimi_values.zig has no inline test): sorted keys,
    // argument wire text and result ordering over a small object.
    #[test]
    fn values_sort_arguments_and_order_results() {
        let v = json!({"b": [{"z": 1, "a": 2}], "a": "x", "c": {"d": null}});
        assert_eq!(
            stringify(&sorted(&v), true),
            r#"{"a":"x","b":[{"a":2,"z":1}],"c":{"d":null}}"#
        );
        assert_eq!(kind(&json!(true)), "boolean");
        assert_eq!(kind(&json!(null)), "null");
        assert_eq!(kind(&json!(1.5)), "number");
        assert_eq!(kind(&json!("s")), "string");
        let args = arguments(&json!("{\"n\": 1e2, \"q\": \"<&quot;\"}")).unwrap();
        assert_eq!(
            args.items,
            vec![
                Argument {
                    key: "n".into(),
                    kind: "number",
                    text: "1e2".into(),
                },
                Argument {
                    key: "q".into(),
                    kind: "string",
                    text: "<&quot;".into(),
                },
            ]
        );
        let raw = arguments(&json!("not json")).unwrap();
        assert_eq!(raw.raw.as_deref(), Some("not json"));
        let messages = vec![
            json!({"role":"assistant","tool_calls":[
                {"id":"a","function":{"name":"first"}},
                {"id":"b","function":{"name":"second"}}
            ]}),
            json!({"role":"tool","tool_call_id":"b","content":"2"}),
            json!({"role":"tool","tool_call_id":"a","content":"1"}),
        ];
        let ordered = order_results(&messages);
        assert_eq!(ordered[1]["tool"], "first");
        assert_eq!(ordered[1]["content"], "1");
        assert_eq!(ordered[2]["tool"], "second");
        assert_eq!(ordered[2]["content"], "2");
    }
}
