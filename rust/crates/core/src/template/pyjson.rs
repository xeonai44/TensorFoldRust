//! Python's json.dumps as Hugging Face's tojson filter calls it, and request
//! JSON as template values.
//!
//! Port of `zig/src/core/template/pyjson.zig` (141 lines). serde_json's value
//! stands in for `std.json.Value`; the render arena's strings become owned
//! `Cow`s (ADR-047).

use super::unicode as uni;
use super::value::{self as v, Dict, Error, Map, Rt, Seq, Str, Value};
use serde_json::Value as Json;
use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

/// How `dumps` writes: the Python `json.dumps` switches.
///
/// Upstream: `pyjson.zig:7  pub const Options`.
#[derive(Clone, Copy, Debug)]
pub struct Options<'o> {
    pub ensure_ascii: bool,
    pub indent: Option<&'o [u8]>,
    pub item_sep: &'o [u8],
    pub key_sep: &'o [u8],
    pub sort_keys: bool,
}

impl<'o> Default for Options<'o> {
    fn default() -> Options<'o> {
        Options {
            ensure_ascii: false,
            indent: None,
            item_sep: b", ",
            key_sep: b": ",
            sort_keys: false,
        }
    }
}

/// Upstream: `pyjson.zig:17  fn writeString`.
fn write_string(out: &mut Vec<u8>, s: &[u8], ascii: bool) {
    out.push(b'"');
    let mut i = 0;
    while i < s.len() {
        let start = i;
        let cp = uni::next(s, &mut i);
        let ch = char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER);
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\u{8}' => out.extend_from_slice(b"\\b"),
            '\u{c}' => out.extend_from_slice(b"\\f"),
            _ => {
                if cp < 0x20 || (ascii && cp == 0x7F) {
                    out.extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                } else if !ascii || cp < 0x80 {
                    out.extend_from_slice(&s[start..i]);
                } else if cp < 0x10000 {
                    out.extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                } else {
                    let c = cp - 0x10000;
                    out.extend_from_slice(
                        format!(
                            "\\u{:04x}\\u{:04x}",
                            0xD800 + (c >> 10),
                            0xDC00 + (c & 0x3FF)
                        )
                        .as_bytes(),
                    );
                }
            }
        }
    }
    out.push(b'"');
}

/// Upstream: `pyjson.zig:47  fn newline`.
fn newline(out: &mut Vec<u8>, indent: Option<&[u8]>, level: usize) {
    let Some(indent) = indent else {
        return;
    };
    out.push(b'\n');
    for _ in 0..level {
        out.extend_from_slice(indent);
    }
}

/// Upstream: `pyjson.zig:59  fn write`.
fn write(
    rt: &mut Rt,
    out: &mut Vec<u8>,
    value: &Value<'_>,
    o: &Options<'_>,
    level: usize,
) -> Result<(), Error> {
    match value {
        Value::None => out.extend_from_slice(b"null"),
        Value::Boolean(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Value::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
        Value::Big(s) => out.extend_from_slice(s),
        Value::Float(f) => v::write_float(out, *f, true),
        Value::Str(s) => write_string(out, &s.s, o.ensure_ascii),
        Value::List(l) => {
            if l.seq != Seq::List && l.seq != Seq::Tuple {
                return Err(rt.fail(format!(
                    "Object of type {} is not JSON serializable",
                    v::type_name(value)
                )));
            }
            if l.count() == 0 {
                out.extend_from_slice(b"[]");
                return Ok(());
            }
            out.push(b'[');
            let items = l.values();
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(o.item_sep);
                }
                newline(out, o.indent, level + 1);
                write(rt, out, item, o, level + 1)?;
            }
            newline(out, o.indent, level);
            out.push(b']');
        }
        Value::Dict(d) => {
            if d.map.is_empty() {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            let mut entries: Vec<(&str, &Value<'_>)> =
                d.map.iter().map(|(k, val)| (k.as_str(), val)).collect();
            if o.sort_keys {
                entries.sort_by(|x, y| x.0.as_bytes().cmp(y.0.as_bytes()));
            }
            out.push(b'{');
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(o.item_sep);
                }
                newline(out, o.indent, level + 1);
                write_string(out, k.as_bytes(), o.ensure_ascii);
                out.extend_from_slice(o.key_sep);
                write(rt, out, val, o, level + 1)?;
            }
            newline(out, o.indent, level);
            out.push(b'}');
        }
        _ => {
            return Err(rt.fail(format!(
                "Object of type {} is not JSON serializable",
                v::type_name(value)
            )));
        }
    }
    Ok(())
}

/// The JSON text of a template value.
///
/// Upstream: `pyjson.zig:100  pub fn dumps`.
pub fn dumps(rt: &mut Rt, value: &Value<'_>, o: &Options<'_>) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    write(rt, &mut out, value, o, 0)?;
    Ok(out)
}

/// Deeper request JSON is refused rather than recursed into.
///
/// Upstream: `pyjson.zig:107  pub const max_depth`.
pub const MAX_DEPTH: usize = 1000;

/// Request JSON as Python's json.loads sees it; non-finite numbers become
/// Python infinities.
///
/// Upstream: `pyjson.zig:110  pub fn fromJson`.
pub fn from_json<'a>(rt: &mut Rt, j: &Json) -> Result<Value<'a>, Error> {
    from_json_derived(rt, j, true)
}

/// Upstream: `pyjson.zig:114  pub fn fromJsonDerived`.
pub fn from_json_derived<'a>(rt: &mut Rt, j: &Json, request: bool) -> Result<Value<'a>, Error> {
    convert(rt, j, 0, request)
}

/// Upstream: `pyjson.zig:118  fn convert`.
fn convert<'a>(rt: &mut Rt, j: &Json, depth: usize, request: bool) -> Result<Value<'a>, Error> {
    if depth > MAX_DEPTH {
        return Err(rt.fail(format!(
            "request JSON is nested more than {MAX_DEPTH} levels deep"
        )));
    }
    Ok(match j {
        Json::Null => Value::None,
        Json::Bool(b) => Value::Boolean(*b),
        Json::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Int(i)
            } else if let Some(u) = n.as_u64() {
                // Upstream's std.json keeps an integer past i64 as its raw
                // number string, which the template sees as a big int.
                Value::Big(u.to_string().into_bytes().into())
            } else {
                Value::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Json::String(s) => Value::Str(Str::derived(Cow::Owned(s.clone().into_bytes()), request)),
        Json::Array(arr) => {
            let mut items = Vec::with_capacity(arr.len());
            for x in arr {
                items.push(convert(rt, x, depth + 1, request)?);
            }
            rt.list(items, Seq::List)?
        }
        Json::Object(obj) => {
            let mut d: Dict<'a> = Dict {
                map: Map::new(),
                request_keys: request,
                key_provenance: HashMap::new(),
            };
            for (k, x) in obj {
                d.map.insert(k.clone(), convert(rt, x, depth + 1, request)?);
            }
            Value::Dict(Rc::new(d))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::value::{Method, Rt};

    fn text(rt: &mut Rt, value: &Value<'_>, o: &Options<'_>) -> String {
        String::from_utf8(dumps(rt, value, o).expect("a dump")).expect("UTF-8")
    }

    /// Upstream has no walk; this one pins the Python dumps shapes: separators,
    /// sorting, indentation, escaping and the refusals.
    #[test]
    fn dumps_writes_python_json() {
        let mut rt = Rt::default();
        let mut d = Dict::default();
        d.map.insert("b".into(), Value::Boolean(true));
        d.map.insert(
            "a".into(),
            rt.list(vec![Value::Int(1), Value::Int(2)], Seq::List)
                .unwrap(),
        );
        let value = Value::Dict(Rc::new(d));
        assert_eq!(
            text(&mut rt, &value, &Options::default()),
            r#"{"b": true, "a": [1, 2]}"#
        );
        let sorted = Options {
            sort_keys: true,
            ..Options::default()
        };
        assert_eq!(
            text(&mut rt, &value, &sorted),
            r#"{"a": [1, 2], "b": true}"#
        );

        let list = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::List)
            .unwrap();
        let indented = Options {
            indent: Some(b"  "),
            item_sep: b",",
            ..Options::default()
        };
        assert_eq!(text(&mut rt, &list, &indented), "[\n  1,\n  2\n]");
        assert_eq!(
            text(&mut rt, &Value::Float(1.5), &Options::default()),
            "1.5"
        );
        assert_eq!(
            text(&mut rt, &Value::Float(f64::NAN), &Options::default()),
            "NaN"
        );

        let escaped = Value::literal("h\u{e9}\"\n\u{1}\u{7f}\u{1f600}".as_bytes());
        assert_eq!(
            text(&mut rt, &escaped, &Options::default()),
            "\"h\u{e9}\\\"\\n\\u0001\u{7f}\u{1f600}\""
        );
        let ascii = Options {
            ensure_ascii: true,
            ..Options::default()
        };
        assert_eq!(
            text(&mut rt, &escaped, &ascii),
            r#""h\u00e9\"\n\u0001\u007f\ud83d\ude00""#
        );

        let range = Value::List(Rc::new(crate::template::sequence::List::range(Vec::new(), 0, 3, 1)));
        assert!(dumps(&mut rt, &range, &Options::default()).is_err());
        assert_eq!(rt.msg, "Object of type range is not JSON serializable");
        let method = Value::Method(Rc::new(Method {
            self_value: Value::None,
            name: "items".into(),
        }));
        assert!(dumps(&mut rt, &method, &Options::default()).is_err());
        assert_eq!(
            rt.msg,
            "Object of type builtin_function_or_method is not JSON serializable"
        );
    }

    /// Upstream has no walk; this one pins the request conversion: provenance
    /// on strings and dict keys, the integer forms, nesting and the depth refusal.
    #[test]
    fn request_json_becomes_values() {
        let mut rt = Rt::default();
        let j: Json = serde_json::from_str(
            r#"{"s": "hi", "i": -2, "u": 18446744073709551615, "f": 1.5, "a": [true, null]}"#,
        )
        .unwrap();
        let value = from_json(&mut rt, &j).unwrap();
        let Value::Dict(d) = &value else {
            panic!("a dict")
        };
        assert!(d.request_keys);
        assert_eq!(d.map.len(), 5);
        match &d.map["s"] {
            Value::Str(s) => assert_eq!(s.spans, [[0, 2]]),
            _ => panic!("a string"),
        }
        assert!(matches!(d.map["i"], Value::Int(-2)));
        assert!(matches!(&d.map["u"], Value::Big(b) if b.as_ref() == b"18446744073709551615"));
        assert!(matches!(d.map["f"], Value::Float(f) if f == 1.5));
        match &d.map["a"] {
            Value::List(l) => {
                assert_eq!(l.count(), 2);
                assert!(matches!(l.at(0), Value::Boolean(true)));
                assert!(matches!(l.at(1), Value::None));
            }
            _ => panic!("a list"),
        }
        let plain = from_json_derived(&mut rt, &j, false).unwrap();
        match plain {
            Value::Dict(d) => {
                assert!(!d.request_keys);
                match &d.map["s"] {
                    Value::Str(s) => assert!(s.spans.is_empty()),
                    _ => panic!("a string"),
                }
            }
            _ => panic!("a dict"),
        }

        let mut deep = Json::Null;
        for _ in 0..=MAX_DEPTH {
            deep = Json::Array(vec![deep]);
        }
        assert!(from_json(&mut rt, &deep).is_err());
        assert_eq!(
            rt.msg,
            format!("request JSON is nested more than {MAX_DEPTH} levels deep")
        );
    }
}
