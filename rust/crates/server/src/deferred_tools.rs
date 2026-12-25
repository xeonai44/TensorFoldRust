//! Deferred tools (``defer_loading``) and the ``tool_reference`` parts a tool
//! result loads them with.
//!
//! Port of `zig/src/server/deferred_tools.zig` (101 lines). The pure
//! `shown`/`resolve` surface is ported with upstream's pure resolution walk
//! mirrored; the Anthropic translation and template-native route walks
//! depend on the port's template seam and remain documented gaps.

use crate::errors::Refused;
use crate::messages::text_part;
use serde_json::{Map, Value};

/// A template that names both fields renders them itself (GLM-5.3); any other
/// gets the text form.
///
/// Upstream: `deferred_tools.zig:12  pub fn native`.
#[must_use]
pub fn native(source: &str) -> bool {
    source.contains("tool_reference") && source.contains("defer_loading")
}

/// A tool's function object: an OpenAI ``{"function": {...}}`` entry's, or a
/// bare spec.
///
/// Upstream: `deferred_tools.zig:17  fn function`.
fn function(tool: &Value) -> Option<&Map<String, Value>> {
    let o = tool.as_object()?;
    match o.get("function") {
        Some(inner) => inner.as_object(),
        None => Some(o),
    }
}

fn deferred(tool: &Value) -> bool {
    function(tool)
        .and_then(|f| f.get("defer_loading"))
        .and_then(Value::as_bool)
        == Some(true)
}

/// The tools a template that cannot read ``defer_loading`` lists: the deferred
/// ones left out, none as null.
///
/// Upstream: `deferred_tools.zig:27  pub fn shown`.
#[must_use]
pub fn shown(tools: Option<&Value>) -> Option<Value> {
    let list = tools?;
    let Some(items) = list.as_array() else {
        return Some(list.clone());
    };
    if !items.iter().any(deferred) {
        return Some(list.clone());
    }
    let kept: Vec<Value> = items
        .iter()
        .filter(|tool| !deferred(tool))
        .cloned()
        .collect();
    if kept.is_empty() {
        None
    } else {
        Some(Value::Array(kept))
    }
}

fn spec<'a>(tools: Option<&'a Value>, name: &str) -> Option<&'a Map<String, Value>> {
    let list = tools?.as_array()?;
    for tool in list {
        let Some(f) = function(tool) else {
            continue;
        };
        if f.get("name").and_then(Value::as_str) == Some(name) {
            return Some(f);
        }
    }
    None
}

/// A referenced tool as an object: its name, description and parameters as a
/// template's ``tojson`` writes them.
///
/// Upstream: `deferred_tools.zig:43  fn spelled`.
fn spelled(f: &Map<String, Value>) -> Value {
    let mut o = Map::new();
    for key in ["name", "description", "parameters"] {
        if let Some(v) = f.get(key) {
            o.insert(key.into(), v.clone());
        }
    }
    Value::Object(o)
}

fn has_reference(content: &Value) -> bool {
    content.as_array().is_some_and(|parts| {
        parts
            .iter()
            .any(|p| p.get("type").and_then(Value::as_str) == Some("tool_reference"))
    })
}

/// Every ``tool_reference`` checked against all offered tools; a template that
/// can't read one gets its spec as text.
///
/// Upstream: `deferred_tools.zig:56  pub fn resolve`.
///
/// # Errors
/// [`Refused`] when a reference names no tool or no offered tool matches it.
pub fn resolve(
    messages: &Value,
    tools: Option<&Value>,
    template_reads: bool,
) -> Result<Value, Refused> {
    let Some(list) = messages.as_array() else {
        return Ok(messages.clone());
    };
    let any_reference = list.iter().any(|m| {
        m.get("content").is_some_and(has_reference)
    });
    if !any_reference {
        return Ok(messages.clone());
    }
    let mut out = list.clone();
    for slot in &mut out {
        let Some(content) = slot.get("content") else {
            continue;
        };
        if !has_reference(content) {
            continue;
        }
        let parts_in = content.as_array().expect("has_reference checked an array");
        let mut parts: Vec<Value> = Vec::new();
        let mut texts: Vec<String> = Vec::new();
        for part in parts_in {
            if part.get("type").and_then(Value::as_str) != Some("tool_reference") {
                parts.push(part.clone());
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        texts.push(t.to_string());
                    }
                }
                continue;
            }
            let Some(name) = part.get("name").and_then(Value::as_str) else {
                return Err(Refused::request(
                    "a tool_reference part must name a tool",
                ));
            };
            if name.is_empty() {
                return Err(Refused::request(
                    "a tool_reference part must name a tool",
                ));
            }
            let Some(f) = spec(tools, name) else {
                return Err(Refused::request(format!(
                    "Tool reference '{name}' not found in available tools"
                )));
            };
            if template_reads {
                parts.push(part.clone());
                continue;
            }
            let text = serde_json::to_string(&spelled(f)).unwrap_or_default();
            parts.push(text_part(&text));
            texts.push(text);
        }
        let mut copy = slot
            .as_object()
            .cloned()
            .unwrap_or_default();
        let all_text = texts.len() == parts.len();
        let content = if !template_reads && all_text {
            Value::String(texts.join("\n"))
        } else {
            Value::Array(parts)
        };
        copy.insert("content".into(), content);
        *slot = Value::Object(copy);
    }
    Ok(Value::Array(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TOOLS: &str = r#"[{"type":"function","function":{"name":"on","description":"D","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"off","description":"E","parameters":{"type":"object"},"defer_loading":true}}]"#;

    fn parse(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    /// Upstream: `deferred_tools_test.zig:85  test "deferred tools: references resolve against every offered tool, as text where the template cannot read them"`.
    #[test]
    fn deferred_tools_references_resolve_against_every_offered_tool_as_text_where_the_template_cannot_read_them() {
        let tools = parse(TOOLS);
        let history = parse(
            r#"[{"role":"user","content":"H"},{"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"found"},{"type":"tool_reference","name":"off"}]}]"#,
        );
        let kept = resolve(&history, Some(&tools), true).unwrap();
        assert_eq!(kept, history);
        let spelled = resolve(&history, Some(&tools), false).unwrap();
        let off = parse(
            r#"{"name":"off","description":"E","parameters":{"type":"object"}}"#,
        );
        assert_eq!(
            spelled.as_array().unwrap()[1]["content"],
            Value::String(format!("found\n{}", serde_json::to_string(&off).unwrap()))
        );
        assert_eq!(spelled.as_array().unwrap()[0]["content"], "H");
        let unknown = parse(
            r#"[{"role":"tool","tool_call_id":"c1","content":[{"type":"tool_reference","name":"missing"}]}]"#,
        );
        for reads in [true, false] {
            let e = resolve(&unknown, Some(&tools), reads).unwrap_err();
            assert_eq!(e.message, "Tool reference 'missing' not found in available tools");
            assert_eq!(e.kind, crate::errors::Kind::Request);
        }
        let plain_history = parse(
            r#"[{"role":"user","content":"H"},{"role":"tool","tool_call_id":"c1","content":"done"}]"#,
        );
        assert_eq!(resolve(&plain_history, Some(&tools), false).unwrap(), plain_history);
        let listed = shown(Some(&tools)).unwrap();
        assert_eq!(listed.as_array().unwrap().len(), 1);
        assert_eq!(listed[0]["function"]["name"], "on");
        let loaded = parse(r#"[{"type":"function","function":{"name":"on","defer_loading":false}}]"#);
        assert_eq!(shown(Some(&loaded)).unwrap(), loaded);
        let rest = Value::Array(tools.as_array().unwrap()[1..].to_vec());
        assert_eq!(shown(Some(&rest)), None);
    }

    /// Upstream: `deferred_tools_test.zig:178  test "deferred tools: GLM-5.3 renders them its own way..."` (template detection half).
    #[test]
    fn deferred_tools_native_templates_name_both_fields() {
        assert!(native("tool_reference defer_loading"));
        assert!(!native("tool_reference"));
        assert!(!native("defer_loading"));
        assert!(!native(""));
    }

    /// Upstream: `deferred_tools_test.zig:39  test "deferred tools: Messages translation carries defer_loading and tool_reference..."` (the refusal naming half).
    #[test]
    fn deferred_tools_a_nameless_reference_is_refused() {
        let tools = parse(TOOLS);
        let raw = parse(
            r#"[{"role":"tool","tool_call_id":"c1","content":[{"type":"tool_reference"}]}]"#,
        );
        let e = resolve(&raw, Some(&tools), false).unwrap_err();
        assert_eq!(e.message, "a tool_reference part must name a tool");
        let empty = parse(
            r#"[{"role":"tool","tool_call_id":"c1","content":[{"type":"tool_reference","name":""}]}]"#,
        );
        let e = resolve(&empty, Some(&tools), false).unwrap_err();
        assert_eq!(e.message, "a tool_reference part must name a tool");
        let _ = json!({});
    }
}
