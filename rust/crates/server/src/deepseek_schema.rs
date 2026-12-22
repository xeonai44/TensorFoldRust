//! The native DeepSeek renderer's response-format envelope, independent of
//! tokenizer loading.
//!
//! Port of `zig/src/server/deepseek_schema.zig` (25 lines).

use serde_json::{json, Value};

/// `schema_for_prompt`: what `## Response Format` shows for a
/// `response_format`, or None.
///
/// Upstream: `deepseek_schema.zig:8  pub fn schemaFor`.
#[must_use]
pub fn schema_for(rf: &Value) -> Option<Value> {
    let object = rf.as_object()?;
    let kind = object.get("type")?.as_str()?;
    if kind == "json_object" {
        return Some(json!({"type": "object"}));
    }
    if kind != "json_schema" {
        return None;
    }
    let js = object.get("json_schema")?.as_object()?;
    let schema = js.get("schema").or_else(|| js.get("json_schema"))?;
    match schema {
        Value::String(text) => serde_json::from_str(text).ok(),
        other => Some(other.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): both response-format
    /// shapes, the string schema parsed (or refused when malformed), and the
    /// non-envelope values answered null.
    #[test]
    fn the_envelope_reads_both_formats_and_refuses_the_rest() {
        assert_eq!(
            schema_for(&json!({"type": "json_object"})),
            Some(json!({"type": "object"}))
        );
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        assert_eq!(
            schema_for(&json!({"type": "json_schema", "json_schema": {"schema": schema}})),
            Some(schema.clone())
        );
        // the older nested spelling
        assert_eq!(
            schema_for(&json!({"type": "json_schema", "json_schema": {"json_schema": schema}})),
            Some(schema)
        );
        // a string schema is parsed as JSON
        assert_eq!(
            schema_for(&json!({"type": "json_schema", "json_schema": {"schema": "{\"type\": \"array\"}"}})),
            Some(json!({"type": "array"}))
        );
        assert_eq!(
            schema_for(&json!({"type": "json_schema", "json_schema": {"schema": "not json"}})),
            None
        );
        // anything that is not an envelope
        for rf in [
            json!(null),
            json!([1, 2]),
            json!({"type": 7}),
            json!({"type": "text"}),
            json!({"type": "json_schema"}),
            json!({"type": "json_schema", "json_schema": 3}),
            json!({"type": "json_schema", "json_schema": {}}),
        ] {
            assert_eq!(schema_for(&rf), None, "for {rf}");
        }
    }
}
