//! Completed LFM2 arguments checked against the schema constraints its grammar cannot express.
//!
//! Port of `zig/src/server/tool_schema.zig` (180 lines): the unsupported
//! keyword refusal, `supported`, and `valid` with required children, numeric
//! bounds, string/array/object limits and local references.

use crate::tool_kinds;
use crate::tool_params;
use serde_json::{Map, Value};

/// Keywords this small post-validator deliberately refuses instead of pretending to enforce.
const UNSUPPORTED: [&str; 19] = [
    "pattern",
    "format",
    "multipleOf",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "patternProperties",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "if",
    "then",
    "else",
    "not",
    "unevaluatedProperties",
    "unevaluatedItems",
    "prefixItems",
];

/// Keys whose value maps names (a property's, a definition's) to subschemas:
/// the names are never keywords.
const NAMED: [&str; 4] = ["properties", "$defs", "definitions", "patternProperties"];
/// Keys whose value is data, not a schema: nothing inside them is a keyword.
const DATA: [&str; 4] = ["enum", "const", "default", "examples"];

fn listed(key: &str, names: &[&str]) -> bool {
    names.contains(&key)
}

/// Whether every constraint in this schema has a post-validation
/// implementation, judged at keyword positions only.
///
/// Upstream: `supported` (tool_schema.zig:34).
pub fn supported(schema: &Value) -> bool {
    if let Some(items) = schema.as_array() {
        return items.iter().all(supported);
    }
    let Some(obj) = schema.as_object() else {
        return true;
    };
    for (key, value) in obj {
        if listed(key, &UNSUPPORTED) {
            return false;
        }
        if listed(key, &DATA) {
            continue;
        }
        if listed(key, &NAMED) {
            if let Value::Object(subobj) = value {
                if !subobj.values().all(supported) {
                    return false;
                }
            }
            continue;
        }
        if !supported(value) {
            return false;
        }
    }
    true
}

/// Whether `value` satisfies `schema`, including required children and local references.
///
/// Upstream: `valid` (tool_schema.zig:56).
pub fn valid(value: &Value, schema: &Value) -> bool {
    if !supported(schema) || !tool_params::finite_decoded(value) {
        return false;
    }
    node(value, schema, schema, 0)
}

fn node(value: &Value, schema: &Value, root: &Value, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(obj) = schema.as_object() else {
        return true;
    };
    if obj.contains_key("$ref") {
        // A `$ref` composes with the schema's own keywords; resolve it once,
        // then validate both the target and this object without the key.
        let Some(target) = tool_kinds::resolved(schema, root) else {
            return false;
        };
        if !node(value, &target, root, depth + 1) {
            return false;
        }
        let mut own: Map<String, Value> = obj.clone();
        own.remove("$ref");
        return node(value, &Value::Object(own), root, depth + 1);
    }
    if let Some(kinds) = tool_kinds::schema_kinds(schema, root) {
        let scalar_fallback = depth == 1
            && !value.is_object()
            && !value.is_array()
            && !kinds.contains(tool_kinds::Kind::Object)
            && !kinds.contains(tool_kinds::Kind::Array);
        if !scalar_fallback && !accepts(kinds, value) {
            return false;
        }
    }
    if let Some(fixed) = obj.get("const") {
        if !equal(value, fixed) {
            return false;
        }
    }
    if let Some(choices) = obj.get("enum") {
        let Some(choices) = choices.as_array() else {
            return false;
        };
        if !choices.iter().any(|choice| equal(value, choice)) {
            return false;
        }
    }
    for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
        if let Some(limit) = obj.get(key) {
            let Some(n) = number(value) else {
                return false;
            };
            let Some(bound) = number(limit) else {
                return false;
            };
            let below = key.starts_with("minimum") || key.starts_with("exclusiveMinimum");
            let exclusive = key.starts_with("exclusive");
            if below && (n < bound || (exclusive && n == bound)) {
                return false;
            }
            if !below && (n > bound || (exclusive && n == bound)) {
                return false;
            }
        }
    }
    if let Some(text) = value.as_str() {
        let len = text.chars().count();
        if let Some(limit) = obj.get("minLength") {
            if let Some(n) = integer(limit) {
                if len < n {
                    return false;
                }
            }
        }
        if let Some(limit) = obj.get("maxLength") {
            if let Some(n) = integer(limit) {
                if len > n {
                    return false;
                }
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(limit) = obj.get("minItems") {
            if let Some(n) = integer(limit) {
                if items.len() < n {
                    return false;
                }
            }
        }
        if let Some(limit) = obj.get("maxItems") {
            if let Some(n) = integer(limit) {
                if items.len() > n {
                    return false;
                }
            }
        }
        if let Some(item_schema) = obj.get("items") {
            if !items.iter().all(|item| node(item, item_schema, root, depth + 1)) {
                return false;
            }
        }
    }
    if let Some(value_obj) = value.as_object() {
        let properties = obj.get("properties");
        if let Some(limit) = obj.get("minProperties") {
            if let Some(n) = integer(limit) {
                if value_obj.len() < n {
                    return false;
                }
            }
        }
        if let Some(limit) = obj.get("maxProperties") {
            if let Some(n) = integer(limit) {
                if value_obj.len() > n {
                    return false;
                }
            }
        }
        if let Some(required) = obj.get("required") {
            let Some(required) = required.as_array() else {
                return false;
            };
            for key in required {
                let Some(key) = key.as_str() else {
                    return false;
                };
                if !value_obj.contains_key(key) {
                    return false;
                }
            }
        }
        if let Some(Value::Object(props)) = properties {
            for (key, child) in props {
                if let Some(item) = value_obj.get(key) {
                    if !node(item, child, root, depth + 1) {
                        return false;
                    }
                }
            }
        }
        if let Some(additional) = obj.get("additionalProperties") {
            for (key, item) in value_obj {
                if properties
                    .and_then(Value::as_object)
                    .is_some_and(|p| p.contains_key(key))
                {
                    continue;
                }
                match additional {
                    Value::Bool(false) => return false,
                    Value::Object(_) if !node(item, additional, root, depth + 1) => {
                        return false;
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(branches) = obj.get("anyOf") {
        let mut any = false;
        if let Some(branches) = branches.as_array() {
            for branch in branches {
                if node(value, branch, root, depth + 1) {
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
    }
    if let Some(branches) = obj.get("oneOf") {
        let Some(branches) = branches.as_array() else {
            return false;
        };
        let matches = branches
            .iter()
            .filter(|branch| node(value, branch, root, depth + 1))
            .count();
        if matches != 1 {
            return false;
        }
    }
    if let Some(branches) = obj.get("allOf") {
        let Some(branches) = branches.as_array() else {
            return false;
        };
        for branch in branches {
            if !node(value, branch, root, depth + 1) {
                return false;
            }
        }
    }
    true
}

fn accepts(kinds: tool_kinds::Kinds, value: &Value) -> bool {
    match value {
        Value::Array(_) => kinds.contains(tool_kinds::Kind::Array),
        Value::Object(_) => kinds.contains(tool_kinds::Kind::Object),
        Value::Bool(_) => kinds.contains(tool_kinds::Kind::Boolean),
        Value::String(_) => kinds.contains(tool_kinds::Kind::String),
        Value::Null => kinds.contains(tool_kinds::Kind::Null),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                kinds.contains(tool_kinds::Kind::Integer)
                    || kinds.contains(tool_kinds::Kind::Number)
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                kinds.contains(tool_kinds::Kind::Number)
                    || (kinds.contains(tool_kinds::Kind::Integer) && f.trunc() == f)
            }
        }
    }
}

fn integer(value: &Value) -> Option<usize> {
    let n = value.as_i64()?;
    if n >= 0 {
        usize::try_from(n).ok()
    } else {
        None
    }
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64().filter(|f| f.is_finite()),
        _ => None,
    }
}

fn equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => {
            if a.is_i64() || a.is_u64() {
                if b.is_i64() || b.is_u64() {
                    return a.as_i64() == b.as_i64() && a.as_u64() == b.as_u64();
                }
                return false;
            }
            let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) else {
                return false;
            };
            if !b.is_f64() {
                return false;
            }
            x == y
        }
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| equal(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|other| equal(v, other)))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: the schema checks constrain the completed arguments.
    #[test]
    fn required_types_bounds_and_refs_are_enforced() {
        let schema = json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8}
            },
            "required": ["query"],
            "additionalProperties": false
        });
        assert!(valid(&json!({"query": "x", "limit": 4}), &schema));
        assert!(!valid(&json!({"limit": 4}), &schema));
        assert!(!valid(&json!({"query": "", "limit": 4}), &schema));
        assert!(!valid(&json!({"query": "x", "limit": 9}), &schema));
        assert!(!valid(&json!({"query": "x", "other": 1}), &schema));
        // a schema keyword without an implementation refuses
        assert!(!supported(&json!({"type": "string", "pattern": "x"})));
        // local references resolve against the root
        let root = json!({
            "$defs": {"s": {"type": "string"}},
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/s"}}
        });
        assert!(valid(&json!({"a": "ok"}), &root));
        assert!(!valid(&json!({"a": 1}), &root));
    }
}
