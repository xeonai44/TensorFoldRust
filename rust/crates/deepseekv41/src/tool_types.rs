//! Tool-call parameter values typed by their JSON schema, as the Python server
//! reads them.
//!
//! Port of `zig/src/families/deepseek_v41/serve/tool_types.zig` (170 lines).

use serde_json::{Number, Value};

use crate::serve_json::{write as json_write, write_string};
use crate::tool_scan::py_strip;

/// A set of JSON type bits (upstream's packed `TypeSet`).
///
/// Upstream: `tool_types.zig:9  const TypeSet`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeSet(u8);

impl TypeSet {
    const STRING: u8 = 1 << 0;
    const INTEGER: u8 = 1 << 1;
    const NUMBER: u8 = 1 << 2;
    const BOOLEAN: u8 = 1 << 3;
    const ARRAY: u8 = 1 << 4;
    const OBJECT: u8 = 1 << 5;
    const NULL: u8 = 1 << 6;

    fn union(self, other: TypeSet) -> TypeSet {
        TypeSet(self.0 | other.0)
    }

    fn any(self) -> bool {
        self.0 != 0
    }

    fn has_string(self) -> bool {
        self.0 & Self::STRING != 0
    }
}

fn type_of_name(name: &str) -> TypeSet {
    let mut t = 0u8;
    match name {
        "string" => t |= TypeSet::STRING,
        "integer" => t |= TypeSet::INTEGER,
        "number" => t |= TypeSet::NUMBER,
        "boolean" => t |= TypeSet::BOOLEAN,
        "array" => t |= TypeSet::ARRAY,
        "object" => t |= TypeSet::OBJECT,
        "null" => t |= TypeSet::NULL,
        _ => {}
    }
    TypeSet(t)
}

fn type_of_value(v: &Value) -> TypeSet {
    match v {
        Value::Bool(_) => TypeSet(TypeSet::BOOLEAN),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                TypeSet(TypeSet::INTEGER)
            } else {
                TypeSet(TypeSet::NUMBER)
            }
        }
        Value::String(_) => TypeSet(TypeSet::STRING),
        Value::Array(_) => TypeSet(TypeSet::ARRAY),
        Value::Object(_) => TypeSet(TypeSet::OBJECT),
        Value::Null => TypeSet(TypeSet::NULL),
    }
}

/// The JSON types a parameter schema allows, or None when silent; unknown type
/// names give an empty set.
///
/// Upstream: `tool_types.zig:38  pub fn schemaTypes`.
#[must_use]
pub fn schema_types(prop: Option<&Value>) -> Option<TypeSet> {
    let p = prop?;
    let obj = p.as_object()?;
    if let Some(kind) = obj.get("type") {
        if let Some(s) = kind.as_str() {
            return Some(type_of_name(s));
        }
        if let Some(items) = kind.as_array() {
            if !items.is_empty() && items.iter().all(Value::is_string) {
                let mut t = TypeSet::default();
                for k in items {
                    t = t.union(type_of_name(k.as_str().expect("checked string")));
                }
                return Some(t);
            }
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(members) = obj.get(key) {
            if let Some(arr) = members.as_array() {
                if !arr.is_empty() {
                    let mut t = TypeSet::default();
                    for m in arr {
                        t = t.union(schema_types(Some(m))?);
                    }
                    return Some(t);
                }
            }
        }
    }
    if let Some(e) = obj.get("enum") {
        if let Some(arr) = e.as_array() {
            if !arr.is_empty() {
                let mut t = TypeSet::default();
                for v in arr {
                    t = t.union(type_of_value(v));
                }
                return Some(t);
            }
        }
    }
    if let Some(c) = obj.get("const") {
        return Some(type_of_value(c));
    }
    None
}

fn fits(v: &Value, t: TypeSet) -> bool {
    let k = type_of_value(v);
    TypeSet(k.0 & t.0).any() || (k.0 & TypeSet::INTEGER != 0 && t.0 & TypeSet::NUMBER != 0)
}

/// `text` with the arrays and objects it left open closed, or None if it does
/// not only stop short.
///
/// Upstream: `tool_types.zig:74  pub fn closedJson`.
#[must_use]
pub fn closed_json(text: &str) -> Option<String> {
    let mut closers: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for &c in text.as_bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else {
                escaped = c == b'\\';
                in_string = c != b'"';
            }
        } else if c == b'"' {
            in_string = true;
        } else if c == b'[' || c == b'{' {
            closers.push(if c == b'[' { b']' } else { b'}' });
        } else if c == b']' || c == b'}' {
            if closers.last() != Some(&c) {
                return None;
            }
            closers.pop();
        }
    }
    if closers.is_empty() || in_string {
        return None;
    }
    closers.reverse();
    let stripped = py_strip(text.as_bytes());
    let stripped = std::str::from_utf8(stripped).expect("slice of valid UTF-8");
    let mut out = String::with_capacity(stripped.len() + closers.len());
    out.push_str(stripped);
    out.push_str(std::str::from_utf8(&closers).expect("ascii"));
    Some(out)
}

fn loads(text: &str) -> Option<Value> {
    serde_json::from_str::<Value>(text).ok()
}

/// An integral float as an integer; None past i128 (kept a float).
fn integral(f: f64) -> Option<Value> {
    if f.abs() >= 1.7e38 {
        return None;
    }
    let n = f as i128;
    if let Ok(v) = i64::try_from(n) {
        Some(Value::Number(Number::from(v)))
    } else if let Ok(v) = u64::try_from(n) {
        Some(Value::Number(Number::from(v)))
    } else {
        None
    }
}

/// A value read by its parameter schema.
///
/// Upstream: `tool_types.zig:111  pub fn typedValue`.
#[must_use]
pub fn typed_value(raw: &str, prop: Option<&Value>) -> Value {
    let Some(types) = schema_types(prop) else {
        if let Some(v) = loads(raw) {
            return v;
        }
        return Value::String(raw.to_owned());
    };
    if types.has_string() {
        if types.0 & TypeSet::NULL != 0 && py_strip(raw.as_bytes()) == b"null" {
            return Value::Null;
        }
        return Value::String(raw.to_owned());
    }
    let text = std::str::from_utf8(py_strip(raw.as_bytes())).expect("slice of valid UTF-8");
    let mut candidates: Vec<Value> = Vec::new();
    if let Some(v) = loads(text) {
        candidates.push(v);
    }
    if types.0 & (TypeSet::ARRAY | TypeSet::OBJECT) != 0 {
        if let Some(fixed) = closed_json(text) {
            if let Some(v) = loads(&fixed) {
                candidates.push(v);
            }
        }
    }
    if let Some(Value::String(s)) = candidates.first() {
        let inner = s.clone();
        let trimmed = std::str::from_utf8(py_strip(inner.as_bytes())).expect("slice of valid UTF-8");
        if let Some(v) = loads(trimmed) {
            candidates.push(v);
        }
    }
    if text == "True" {
        candidates.push(Value::Bool(true));
    }
    if text == "False" {
        candidates.push(Value::Bool(false));
    }
    if text == "None" {
        candidates.push(Value::Null);
    }
    for v in candidates {
        let mut x = v;
        if let Value::Number(n) = &x {
            if n.as_f64().is_some() && !n.is_i64() && !n.is_u64() {
                if let Some(f) = n.as_f64() {
                    let needs_integral = types.0 & TypeSet::INTEGER != 0 && types.0 & TypeSet::NUMBER == 0;
                    if needs_integral && f.is_finite() && f.floor() == f {
                        if let Some(int) = integral(f) {
                            x = int;
                        }
                    }
                }
            }
        }
        if fits(&x, types) {
            return x;
        }
    }
    Value::String(raw.to_owned())
}

/// A parameter's value from its text, `string` flag and schema.
///
/// Upstream: `tool_types.zig:140  pub fn paramValue`.
#[must_use]
pub fn param_value(raw: &str, string: bool, prop: Option<&Value>) -> Value {
    let types = schema_types(prop);
    if string {
        if types.is_none() || types.is_some_and(TypeSet::has_string) {
            return Value::String(raw.to_owned());
        }
        return typed_value(raw, prop);
    }
    if let Some(v) = loads(raw) {
        return v;
    }
    let trimmed = std::str::from_utf8(py_strip(raw.as_bytes())).expect("slice of valid UTF-8");
    if let Some(fixed) = closed_json(trimmed) {
        if let Some(v) = loads(&fixed) {
            return v;
        }
    }
    if types.is_some() {
        typed_value(raw, prop)
    } else {
        Value::String(raw.to_owned())
    }
}

/// `{` (the first) or `,`, the key, `:`, the compact value.
///
/// Upstream: `tool_types.zig:154  pub fn fragment`.
pub fn fragment(out: &mut String, first: bool, key: &str, v: &Value) {
    out.push(if first { '{' } else { ',' });
    write_string(out, key, false);
    out.push(':');
    json_write(out, v, false, true);
}

/// Upstream has no walk; the port pins the schema typing and closed JSON
/// repairs in `schema_types`/`typed_value`/`param_value`.
#[cfg(test)]
mod tests {
    use super::*;

    fn prop(s: &str) -> Value {
        serde_json::from_str(s).expect("json")
    }

    #[test]
    fn schema_types_unions_and_typed_values_follow_python_casting() {
        let p = prop(r#"{"type":["integer","null"]}"#);
        assert_eq!(param_value("3", true, Some(&p)), Value::Number(3.into()));
        assert_eq!(param_value("null", true, Some(&p)), Value::Null);
        assert_eq!(param_value("4.0", false, Some(&p)), serde_json::json!(4.0));
        assert_eq!(typed_value("4.0", Some(&p)), Value::Number(4.into()));
        let arr = prop(r#"{"type":"array"}"#);
        assert_eq!(closed_json("[1, [2").as_deref(), Some("[1, [2]]"));
        assert_eq!(closed_json("[1] x"), None);
        assert_eq!(closed_json(r#"["a"#), None);
        assert_eq!(
            param_value("True", false, Some(&prop(r#"{"type":"boolean"}"#))),
            Value::Bool(true)
        );
        assert_eq!(
            param_value("[1, [2", false, Some(&arr)),
            serde_json::json!([1, [2]])
        );
        let mut out = String::new();
        fragment(&mut out, true, "city", &Value::String("Paris".to_owned()));
        fragment(&mut out, false, "days", &Value::Number(3.into()));
        assert_eq!(out, r#"{"city":"Paris","days":3"#);
    }
}
