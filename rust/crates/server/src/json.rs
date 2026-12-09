//! JSON values as Python's json module holds them: ordered objects,
//! exact ints, WTF-8 strings.
//!
//! Port of `zig/src/server/json.zig` (180 lines) over the port's
//! `serde_json::Value` (the parse and write halves are `json_parse` and
//! `json_write`): the Python-flavoured accessors the server's request
//! handling reads with.

use crate::json_write::{self, Options};
use serde_json::{Map, Value};

/// The field's value, when the value is an object (upstream json.zig:27
/// get).
pub fn get<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}

/// The field when present and not null (Python's `body.get(key) is not
/// None`) (upstream json.zig:32 field).
pub fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    get(v, key).filter(|f| !f.is_null())
}

/// Whether the object has the key at all (upstream json.zig:37 has).
pub fn has(v: &Value, key: &str) -> bool {
    v.as_object().is_some_and(|o| o.contains_key(key))
}

/// The string, else None (upstream json.zig:41 str).
pub fn str_of(v: &Value) -> Option<&str> {
    v.as_str()
}

/// The array items, else None (upstream json.zig:45 items).
pub fn items(v: &Value) -> Option<&Vec<Value>> {
    v.as_array()
}

/// Python truthiness: None, False, 0, 0.0, "", [] and {} are false
/// (upstream json.zig:50 truthy).
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A field that is a string, else None (upstream json.zig:63 strField).
pub fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    get(v, key).and_then(Value::as_str)
}

/// `value.get("type") == name` (upstream json.zig:69 typeIs).
pub fn type_is(v: &Value, name: &str) -> bool {
    str_field(v, "type") == Some(name)
}

/// Python's `v.get(k1) or v.get(k2) or ...` when one is truthy (upstream
/// json.zig:75 firstTruthy).
pub fn first_truthy<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter()
        .find_map(|k| get(v, k).filter(|f| truthy(f)))
}

/// A number as a double (True is 1, as Python compares them) (upstream
/// json.zig:81 float64).
pub fn float64(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// The int as i64 when it is an int (bools excluded) that fits (upstream
/// json.zig:91 int64).
pub fn int64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        _ => None,
    }
}

/// The field's truthiness, false when absent (upstream json.zig:97
/// truthyField).
pub fn truthy_field(v: &Value, key: &str) -> bool {
    get(v, key).is_some_and(truthy)
}

/// A new empty object (upstream json.zig:101 newObject; serde's map owns
/// itself).
pub fn new_object() -> Map<String, Value> {
    Map::new()
}

/// A string value's text, else "" (upstream json.zig:108 strOr).
pub fn str_or(v: Option<&Value>) -> &str {
    v.and_then(Value::as_str).unwrap_or("")
}

/// An integer value (upstream json.zig:113 intValue; the port's numbers are
/// serde's 64-bit ones, where Python's ints are unbounded).
pub fn int_value(n: i64) -> Value {
    Value::from(n)
}

/// A shallow copy of an object (Python's `{**d}`) (upstream json.zig:118
/// copyObject).
pub fn copy_object(o: &Map<String, Value>) -> Map<String, Value> {
    o.clone()
}

/// A deep copy (upstream json.zig:125 deepCopy; the port's Value is owned,
/// so a clone is one).
pub fn deep_copy(v: &Value) -> Value {
    v.clone()
}

/// Python's `==` on decoded JSON: 1 == 1.0, True == 1, objects ignore
/// order (upstream json.zig:145 equal).
pub fn equal(x: &Value, y: &Value) -> bool {
    if let (Some(nx), Some(ny)) = (float64(x), float64(y)) {
        return nx == ny;
    }
    match (x, y) {
        (Value::Null, Value::Null) => true,
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(i, j)| equal(i, j))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, i)| b.get(k).is_some_and(|j| equal(i, j)))
        }
        _ => false,
    }
}

/// `json.dumps(v, **options)` (upstream json.zig:164 stringify).
pub fn stringify(v: &Value, options: &Options) -> String {
    json_write::dumps_with(v, options)
}

/// A JSON string literal of `s` (`json.dumps(s)`) (upstream json.zig:171
/// quote).
pub fn quote(s: &str, options: &Options) -> String {
    json_write::dumps_with(&Value::from(s), options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_python_flavoured_accessors() {
        let body = json!({"a": 1, "b": null, "c": "x", "t": {"type": "tool"}, "list": [1, 2]});
        assert_eq!(get(&body, "a"), Some(&json!(1)));
        assert_eq!(get(&body, "b"), Some(&json!(null)));
        assert_eq!(field(&body, "b"), None); // present but null
        assert_eq!(field(&body, "c"), Some(&json!("x")));
        assert!(has(&body, "b"));
        assert!(!has(&body, "z"));
        assert_eq!(str_of(&json!("x")), Some("x"));
        assert_eq!(items(&body["list"]).map(Vec::len), Some(2));
        for (v, want) in [
            (json!(null), false),
            (json!(false), false),
            (json!(0), false),
            (json!(0.0), false),
            (json!(""), false),
            (json!([]), false),
            (json!({}), false),
            (json!(1), true),
            (json!("x"), true),
            (json!([0]), true),
            (json!({"a": null}), true),
        ] {
            assert_eq!(truthy(&v), want, "{v}");
        }
        assert_eq!(str_field(&body, "c"), Some("x"));
        assert_eq!(str_field(&body, "a"), None);
        assert!(type_is(&body["t"], "tool"));
        assert!(!type_is(&body["t"], "other"));
        let mixed = json!({"a": 0, "b": "yes", "c": ""});
        assert_eq!(first_truthy(&mixed, &["a", "b", "c"]), Some(&json!("yes")));
        assert_eq!(first_truthy(&mixed, &["c", "z"]), None);
        assert_eq!(float64(&json!(true)), Some(1.0));
        assert_eq!(float64(&json!(2)), Some(2.0));
        assert_eq!(float64(&json!("2")), None);
        assert_eq!(int64(&json!(2)), Some(2));
        assert_eq!(int64(&json!(true)), None);
        assert!(truthy_field(&mixed, "b"));
        assert!(!truthy_field(&mixed, "a"));
        assert_eq!(str_or(Some(&json!("x"))), "x");
        assert_eq!(str_or(Some(&json!(1))), "");
        assert_eq!(str_or(None), "");
        assert_eq!(int_value(-3), json!(-3));
        let o = body.as_object().unwrap();
        let copied = copy_object(o);
        assert_eq!(copied.len(), o.len());
        assert_eq!(deep_copy(&body), body);
    }

    #[test]
    fn python_equality_and_stringify() {
        assert!(equal(&json!(1), &json!(1.0)));
        assert!(equal(&json!(true), &json!(1)));
        assert!(equal(&json!({"a": 1, "b": 2}), &json!({"b": 2, "a": 1})));
        assert!(!equal(&json!(null), &json!(false)));
        assert!(!equal(&json!("1"), &json!(1)));
        assert!(!equal(&json!([1]), &json!([1, 2])));
        let o = Options::default();
        assert_eq!(stringify(&json!({"a": [1, "x"]}), &o), "{\"a\": [1, \"x\"]}");
        assert_eq!(quote("a\"b", &o), "\"a\\\"b\"");
    }
}
