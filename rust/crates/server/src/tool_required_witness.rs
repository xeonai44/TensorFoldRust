//! A host fixture chooses one valid path in the emitted structural tag; it
//! does not replace xgrammar.
//!
//! Port of `zig/src/server/tool_required_witness.zig` (73 lines): the pure
//! fixture sampler (`sample`) and its text walk (`text`) are ported whole.
//! The lane-engine walk (`run`/`runTarget`/`runTargetTemp`, which drives the
//! Zig `lanes` fake backend, grammar constraint, speculation and draft
//! rollback) has no Rust lane engine and stays a documented gap.

use serde_json::{Map, Value};

/// One valid value for a schema: `const`, a fixed string/integer/boolean
/// probe, or an object of sampled properties.
///
/// Upstream: `sample` (tool_required_witness.zig:8).
fn sample(schema: &Value) -> Value {
    if let Some(v) = schema.get("const") {
        return v.clone();
    }
    let t = schema
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("object");
    match t {
        "string" => return Value::String("v,other:value {x:y}".into()),
        "integer" => return Value::from(1),
        "boolean" => return Value::Bool(true),
        _ => {}
    }
    let mut out = Map::new();
    if let Some(Value::Object(props)) = schema.get("properties") {
        for (key, val) in props {
            out.insert(key.clone(), sample(val));
        }
    }
    Value::Object(out)
}

/// The fixture text for one grammar node: a constant string, empty for
/// regex/star, the wrapped format, the first of an `or`, a `sequence`'s parts
/// in order, or the sampled JSON schema (raw parameters for `qwen_xml`,
/// compact JSON otherwise).
///
/// Upstream: `text` (tool_required_witness.zig:19).
pub fn text(node: &Value) -> String {
    let t = node
        .get("type")
        .and_then(Value::as_str)
        .expect("a grammar node has a type");
    match t {
        "const_string" => {
            return node
                .get("value")
                .and_then(Value::as_str)
                .expect("const_string has a value")
                .to_string();
        }
        "regex" | "star" => return String::new(),
        "structural_tag" => {
            return text(node.get("format").expect("structural_tag has a format"));
        }
        "or" => {
            let first = &node
                .get("elements")
                .and_then(Value::as_array)
                .expect("or has elements")[0];
            return text(first);
        }
        "sequence" => {
            let mut out = String::new();
            if let Some(parts) = node.get("elements").and_then(Value::as_array) {
                for part in parts {
                    out.push_str(&text(part));
                }
            }
            return out;
        }
        _ => {}
    }
    assert_eq!(t, "json_schema");
    let v = sample(node.get("json_schema").expect("json_schema has a schema"));
    let mut out = String::new();
    if node.get("style").and_then(Value::as_str) == Some("qwen_xml") {
        if let Value::Object(obj) = &v {
            for (key, val) in obj {
                let rendered = match val {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).unwrap_or_default(),
                };
                out.push_str(&format!("<parameter={key}>{rendered}</parameter>"));
            }
        }
    } else {
        out.push_str(&serde_json::to_string(&v).unwrap_or_default());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: `sample` honours `const` and the fixed probes, and walks
    /// object properties recursively.
    #[test]
    fn sample_takes_const_probes_and_object_properties() {
        assert_eq!(sample(&json!({"const": "fixed"})), json!("fixed"));
        assert_eq!(sample(&json!({"type": "string"})), json!("v,other:value {x:y}"));
        assert_eq!(sample(&json!({"type": "integer"})), json!(1));
        assert_eq!(sample(&json!({"type": "boolean"})), json!(true));
        assert_eq!(
            sample(&json!({
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"const": 7}}
            })),
            json!({"a": "v,other:value {x:y}", "b": 7})
        );
    }

    /// Port-added: `text` follows each node kind the fixture sampler handles
    /// and renders `json_schema` in both styles.
    #[test]
    fn text_walks_constants_sequences_ors_and_both_schema_styles() {
        assert_eq!(text(&json!({"type": "const_string", "value": "hi"})), "hi");
        assert_eq!(text(&json!({"type": "regex"})), "");
        assert_eq!(text(&json!({"type": "star"})), "");
        assert_eq!(
            text(&json!({"type": "or", "elements": [
                {"type": "const_string", "value": "first"},
                {"type": "regex"}
            ]})),
            "first"
        );
        assert_eq!(
            text(&json!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "a"},
                {"type": "const_string", "value": "b"}
            ]})),
            "ab"
        );
        assert_eq!(
            text(&json!({
                "type": "structural_tag",
                "format": {"type": "const_string", "value": "tagged"}
            })),
            "tagged"
        );
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
        });
        assert_eq!(
            text(&json!({"type": "json_schema", "style": "json", "json_schema": schema})),
            r#"{"city":"v,other:value {x:y}","days":1}"#
        );
        assert_eq!(
            text(&json!({
                "type": "json_schema",
                "style": "qwen_xml",
                "json_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                }
            })),
            "<parameter=city>v,other:value {x:y}</parameter><parameter=days>1</parameter>"
        );
    }
}
