//! The sandboxed environment's getattr and getitem, Python slicing,
//! iteration and `in`.
//!
//! Port of `zig/src/core/template/access.zig` (291 lines). Names the template
//! engines pass around are `&str`; value strings stay byte slices.

use super::provenance::{Buffer, Str};
use super::sequence::List;
use super::unicode as uni;
use super::value::{self as v, Error, Loop, Method, Rt, Seq, Value};
use std::borrow::Cow;
use std::rc::Rc;

/// Every public str method; any of them is a defined attribute even where
/// calling it is unsupported.
///
/// Upstream: `access.zig:10  pub const str_methods`.
pub const STR_METHODS: &[&str] = &[
    "capitalize",
    "casefold",
    "center",
    "count",
    "encode",
    "endswith",
    "expandtabs",
    "find",
    "format",
    "format_map",
    "index",
    "isalnum",
    "isalpha",
    "isascii",
    "isdecimal",
    "isdigit",
    "isidentifier",
    "islower",
    "isnumeric",
    "isprintable",
    "isspace",
    "istitle",
    "isupper",
    "join",
    "ljust",
    "lower",
    "lstrip",
    "maketrans",
    "partition",
    "removeprefix",
    "removesuffix",
    "replace",
    "rfind",
    "rindex",
    "rjust",
    "rpartition",
    "rsplit",
    "rstrip",
    "split",
    "splitlines",
    "startswith",
    "strip",
    "swapcase",
    "title",
    "translate",
    "upper",
    "zfill",
];

/// Upstream: `access.zig:11  const dict_safe`.
const DICT_SAFE: &[&str] = &["copy", "fromkeys", "get", "items", "keys", "values"];
/// Upstream: `access.zig:12  const dict_unsafe`.
const DICT_UNSAFE: &[&str] = &["clear", "pop", "popitem", "setdefault", "update"];
/// Upstream: `access.zig:13  const list_safe`.
const LIST_SAFE: &[&str] = &["copy", "count", "index"];
/// Upstream: `access.zig:14  const list_unsafe`.
const LIST_UNSAFE: &[&str] = &[
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort",
];
/// Upstream: `access.zig:15  pub const dict_methods`.
pub const DICT_METHODS: &[&str] = &[
    "copy",
    "fromkeys",
    "get",
    "items",
    "keys",
    "values",
    "clear",
    "pop",
    "popitem",
    "setdefault",
    "update",
];
/// Upstream: `access.zig:16  pub const list_methods`.
pub const LIST_METHODS: &[&str] = &[
    "copy", "count", "index", "append", "clear", "extend", "insert", "pop", "remove", "reverse",
    "sort",
];
/// Upstream: `access.zig:17  const int_methods`.
const INT_METHODS: &[&str] = &[
    "as_integer_ratio",
    "bit_count",
    "bit_length",
    "conjugate",
    "from_bytes",
    "is_integer",
    "to_bytes",
];
/// Upstream: `access.zig:18  const float_methods`.
const FLOAT_METHODS: &[&str] = &[
    "as_integer_ratio",
    "conjugate",
    "fromhex",
    "hex",
    "is_integer",
];

/// Whether `name` is in `set`.
///
/// Upstream: `access.zig:20  pub fn among`.
pub fn among(name: &str, set: &[&str]) -> bool {
    set.contains(&name)
}

/// A bound method value.
///
/// Upstream: `access.zig:25  fn method`.
fn method<'a>(self_value: Value<'a>, name: &str) -> Value<'a> {
    Value::Method(Rc::new(Method {
        self_value,
        name: name.to_string(),
    }))
}

/// Upstream: `access.zig:31  fn unsafe` (renamed: `unsafe` is a Rust keyword).
fn unsafe_attr<'a>(rt: &mut Rt, obj: &Value<'_>, name: &str) -> Result<Value<'a>, Error> {
    rt.undef(format!(
        "access to attribute '{name}' of '{}' object is unsafe.",
        v::type_name(obj)
    ))
}

/// Upstream: `access.zig:35  fn noAttr`.
fn no_attr<'a>(rt: &mut Rt, obj: &Value<'_>, name: &str) -> Result<Value<'a>, Error> {
    rt.undef(format!(
        "'{} object' has no attribute '{name}'",
        v::type_name(obj)
    ))
}

/// Python attributes as the sandbox exposes them: safe methods, then mapping
/// items, else Undefined.
///
/// Upstream: `access.zig:40  fn attribute`.
fn attribute<'a>(rt: &mut Rt, obj: &Value<'a>, name: &str) -> Result<Option<Value<'a>>, Error> {
    if name.starts_with('_') {
        return unsafe_attr(rt, obj, name).map(Some);
    }
    match obj {
        Value::Str(_) => {
            if among(name, STR_METHODS) {
                return Ok(Some(method(obj.clone(), name)));
            }
        }
        Value::Dict(_) => {
            if among(name, DICT_SAFE) {
                return Ok(Some(method(obj.clone(), name)));
            }
            if among(name, DICT_UNSAFE) {
                return unsafe_attr(rt, obj, name).map(Some);
            }
        }
        Value::List(l) => match l.seq {
            Seq::List => {
                if among(name, LIST_SAFE) {
                    return Ok(Some(method(obj.clone(), name)));
                }
                if among(name, LIST_UNSAFE) {
                    return unsafe_attr(rt, obj, name).map(Some);
                }
            }
            Seq::Tuple | Seq::Range if name == "count" || name == "index" => {
                return Ok(Some(method(obj.clone(), name)));
            }
            _ => {}
        },
        Value::Ns(n) => return Ok(n.map.borrow().get(name).cloned()),
        Value::Loop(l) => return loop_attr(rt, l, name),
        Value::Int(_) | Value::Big(_) | Value::Boolean(_) => {
            let this = match obj {
                Value::Boolean(b) => Value::Int(i64::from(*b)),
                _ => obj.clone(),
            };
            if name == "real" || name == "numerator" {
                return Ok(Some(this));
            }
            if name == "imag" {
                return Ok(Some(Value::Int(0)));
            }
            if name == "denominator" {
                return Ok(Some(Value::Int(1)));
            }
            if among(name, INT_METHODS) {
                return Ok(Some(method(obj.clone(), name)));
            }
        }
        Value::Float(_) => {
            if name == "real" {
                return Ok(Some(obj.clone()));
            }
            if name == "imag" {
                return Ok(Some(Value::Float(0.0)));
            }
            if among(name, FLOAT_METHODS) {
                return Ok(Some(method(obj.clone(), name)));
            }
        }
        _ => {}
    }
    Ok(None)
}

/// Upstream: `access.zig:75  fn loopAttr`.
fn loop_attr<'a>(rt: &mut Rt, l: &Rc<Loop<'a>>, name: &str) -> Result<Option<Value<'a>>, Error> {
    let i = l.index0.get() as i64;
    let n = l.items.len() as i64;
    Ok(match name {
        "index0" => Some(Value::Int(i)),
        "index" => Some(Value::Int(i + 1)),
        "revindex" => Some(Value::Int(n - i)),
        "revindex0" => Some(Value::Int(n - i - 1)),
        "first" => Some(Value::Boolean(i == 0)),
        "last" => Some(Value::Boolean(i == n - 1)),
        "length" => Some(Value::Int(n)),
        "depth" => Some(Value::Int(1)),
        "depth0" => Some(Value::Int(0)),
        "previtem" => Some(if i > 0 {
            l.items[l.index0.get() - 1].clone()
        } else {
            rt.undef("there is no previous item".to_string())?
        }),
        "nextitem" => Some(if i + 1 < n {
            l.items[l.index0.get() + 1].clone()
        } else {
            rt.undef("there is no next item".to_string())?
        }),
        "cycle" | "changed" => Some(method(Value::Loop(Rc::clone(l)), name)),
        _ => None,
    })
}

/// Upstream: `access.zig:94  pub fn getattr`.
pub fn getattr<'a>(rt: &mut Rt, obj: &Value<'a>, name: &str) -> Result<Value<'a>, Error> {
    if v::is_undef(obj) {
        return Err(rt.fail(v::undef_msg(obj).to_string()));
    }
    if let Some(found) = attribute(rt, obj, name)? {
        return Ok(found);
    }
    if let Value::Dict(d) = obj {
        if let Some(item) = d.map.get(name) {
            return Ok(item.clone());
        }
    }
    no_attr(rt, obj, name)
}

/// A Python index into `n` items, negative counting from the end.
///
/// Upstream: `access.zig:101  fn index`.
fn index(i: i64, n: usize) -> Option<usize> {
    let n = n as i64;
    let k = if i < 0 { i + n } else { i };
    if (0..n).contains(&k) {
        Some(k as usize)
    } else {
        None
    }
}

/// `index(i, uni.count(s))`, a non-negative index counting only the code
/// points up to it (a chat's `content.0`).
///
/// Upstream: `access.zig:107  fn strIndex`.
fn str_index(s: &[u8], i: i64) -> Option<usize> {
    if i < 0 {
        return index(i, uni::count(s));
    }
    let mut seen: usize = 0;
    for &c in s {
        if c & 0xC0 != 0x80 {
            seen += 1;
        }
        if seen as i64 > i {
            return Some(i as usize);
        }
    }
    None
}

/// Upstream: `access.zig:131  fn intKey`.
fn int_key(key: &Value<'_>) -> Option<i64> {
    match key {
        Value::Int(i) => Some(*i),
        Value::Boolean(b) => Some(i64::from(*b)),
        _ => None,
    }
}

/// environment.getitem: subscription first, then a string key falls back to
/// attributes.
///
/// Upstream: `access.zig:140  pub fn getitem`.
pub fn getitem<'a>(rt: &mut Rt, obj: &Value<'a>, key: &Value<'a>) -> Result<Value<'a>, Error> {
    if v::is_undef(obj) {
        return Err(rt.fail(v::undef_msg(obj).to_string()));
    }
    match obj {
        Value::Dict(d) => {
            if let Value::Str(k) = key {
                if let Ok(name) = std::str::from_utf8(&k.s) {
                    if let Some(item) = d.map.get(name) {
                        return Ok(item.clone());
                    }
                }
            }
        }
        Value::List(l) => {
            if matches!(l.seq, Seq::List | Seq::Tuple | Seq::Range) {
                if let Some(i) = int_key(key) {
                    if let Some(k) = index(i, l.count()) {
                        return Ok(l.at(k));
                    }
                }
            }
        }
        Value::Str(s) => {
            if let Some(i) = int_key(key) {
                if let Some(k) = str_index(&s.s, i) {
                    let at = uni::offset(&s.s, k);
                    let mut end = at;
                    let _ = uni::next(&s.s, &mut end);
                    let mut text = s.slice(at, end);
                    text.safe = false;
                    return Ok(Value::Str(text));
                }
            }
        }
        _ => {}
    }
    if let Value::Str(k) = key {
        let name = String::from_utf8_lossy(&k.s);
        if let Some(found) = attribute(rt, obj, &name)? {
            return Ok(found);
        }
        return no_attr(rt, obj, &name);
    }
    let rendered = v::repr(rt, key)?;
    rt.undef(format!(
        "'{} object' has no element {}",
        v::type_name(obj),
        String::from_utf8_lossy(&rendered)
    ))
}

/// Upstream: `access.zig:164  fn bound`.
fn bound(rt: &mut Rt, x: &Value<'_>) -> Result<Option<i64>, Error> {
    match x {
        Value::None => Ok(None),
        Value::Int(i) => Ok(Some(*i)),
        Value::Boolean(b) => Ok(Some(i64::from(*b))),
        _ => Err(rt.fail(
            "slice indices must be integers or None or have an __index__ method".to_string(),
        )),
    }
}

/// Python slice.indices: the positions a slice selects from a sequence of
/// length `n`.
///
/// Upstream: `access.zig:174  fn sliceBounds`.
fn slice_bounds(
    rt: &mut Rt,
    n: usize,
    start_: &Value<'_>,
    stop_: &Value<'_>,
    step_: &Value<'_>,
) -> Result<[i64; 3], Error> {
    let n = n as i64;
    let step = bound(rt, step_)?.unwrap_or(1);
    if step == 0 {
        return Err(rt.fail("slice step cannot be zero".to_string()));
    }
    let mut start = bound(rt, start_)?.unwrap_or(if step < 0 { n - 1 } else { 0 });
    let mut stop = bound(rt, stop_)?.unwrap_or(if step < 0 { -1 - n } else { n });
    if start < 0 {
        start += n;
        if start < 0 {
            start = if step < 0 { -1 } else { 0 };
        }
    } else if start >= n {
        start = if step < 0 { n - 1 } else { n };
    }
    if stop < 0 {
        stop += n;
        if stop < 0 {
            stop = if step < 0 { -1 } else { 0 };
        }
    } else if stop >= n {
        stop = if step < 0 { n - 1 } else { n };
    }
    Ok([start, stop, step])
}

/// The positions a slice selects, in order.
///
/// Upstream: `access.zig:191  pub fn sliceIndices`.
pub fn slice_indices(
    rt: &mut Rt,
    n: usize,
    start: &Value<'_>,
    stop: &Value<'_>,
    step: &Value<'_>,
) -> Result<Vec<usize>, Error> {
    let [start, stop, step] = slice_bounds(rt, n, start, stop, step)?;
    let mut out = Vec::new();
    let mut i = start;
    while if step > 0 { i < stop } else { i > stop } {
        out.push(i as usize);
        i += step;
    }
    Ok(out)
}

/// Python subscription with a slice.
///
/// Upstream: `access.zig:199  pub fn slice`.
pub fn slice<'a>(
    rt: &mut Rt,
    obj: &Value<'a>,
    start: &Value<'_>,
    stop: &Value<'_>,
    step: &Value<'_>,
) -> Result<Value<'a>, Error> {
    match obj {
        Value::Str(s) => {
            let parts = string_parts(s);
            let mut out = Buffer::default();
            for k in slice_indices(rt, parts.len(), start, stop, step)? {
                out.append(&parts[k]);
            }
            return Ok(Value::Str(Str {
                s: Cow::Owned(out.text),
                safe: s.safe,
                spans: out.spans,
            }));
        }
        Value::List(l) => {
            if matches!(l.seq, Seq::List | Seq::Tuple | Seq::Range) {
                let bounds = slice_bounds(rt, l.count(), start, stop, step)?;
                if bounds[2] == 1 {
                    return Ok(Value::List(List::slice(
                        l,
                        bounds[0] as usize,
                        bounds[0].max(bounds[1]) as usize,
                    )));
                }
                let items = slice_indices(rt, l.count(), start, stop, step)?
                    .into_iter()
                    .map(|k| l.at(k))
                    .collect();
                return rt.list(
                    items,
                    if l.seq == Seq::Tuple {
                        Seq::Tuple
                    } else {
                        Seq::List
                    },
                );
            }
        }
        _ => {}
    }
    Err(rt.fail(format!(
        "'{}' object is not subscriptable",
        v::type_name(obj)
    )))
}

/// The code point slices of `s`.
///
/// Upstream: `access.zig:223  pub fn codepoints`. Upstream allocates them in
/// the render arena; here they borrow `s`.
pub fn codepoints(s: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let start = i;
        let _ = uni::next(s, &mut i);
        out.push(&s[start..i]);
    }
    out
}

/// Each code point of `s` with its provenance.
///
/// Upstream: `access.zig:234  fn stringParts`. Upstream walks with a
/// `Cursor`; the port slices by offset instead, because a cursor's borrowed
/// parts cannot outlive an owned `Cow` source (ADR-047).
fn string_parts<'a>(s: &Str<'a>) -> Vec<Str<'a>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.s.len() {
        let start = i;
        let _ = uni::next(&s.s, &mut i);
        out.push(s.slice(start, i));
    }
    out
}

/// Python iter() materialized; Undefined iterates empty.
///
/// Upstream: `access.zig:243  pub fn iterate`.
pub fn iterate<'a>(rt: &mut Rt, x: &Value<'a>) -> Result<Vec<Value<'a>>, Error> {
    match x {
        Value::Missing | Value::Undef(_) => Ok(Vec::new()),
        Value::Str(s) => Ok(string_parts(s).into_iter().map(Value::Str).collect()),
        Value::List(l) => Ok(l.values().to_vec()),
        Value::Dict(d) => Ok(d.map.keys().map(|k| v::key(d, k.as_bytes())).collect()),
        Value::Iter(it) => match &it.err {
            Some(msg) => Err(rt.fail(msg.clone())),
            None => Ok(it.items.clone()),
        },
        _ => Err(rt.fail(format!("'{}' object is not iterable", v::type_name(x)))),
    }
}

/// Python `item in container`.
///
/// Upstream: `access.zig:264  pub fn contains`.
pub fn contains<'a>(rt: &mut Rt, container: &Value<'a>, item: &Value<'a>) -> Result<bool, Error> {
    match container {
        Value::Missing | Value::Undef(_) => Ok(false),
        Value::Str(s) => {
            let Value::Str(needle) = item else {
                return Err(rt.fail(format!(
                    "'in <string>' requires string as left operand, not {}",
                    v::type_name(item)
                )));
            };
            Ok(find(&s.s, &needle.s))
        }
        Value::Dict(d) => match item {
            Value::Str(k) => Ok(std::str::from_utf8(&k.s)
                .ok()
                .is_some_and(|k| d.map.contains_key(k))),
            Value::List(l) => {
                if l.seq == Seq::Tuple {
                    Ok(false)
                } else {
                    Err(rt.fail(format!("unhashable type: '{}'", v::type_name(item))))
                }
            }
            Value::Dict(_) | Value::Ns(_) => {
                Err(rt.fail(format!("unhashable type: '{}'", v::type_name(item))))
            }
            _ => Ok(false),
        },
        Value::List(_) | Value::Iter(_) => {
            Ok(iterate(rt, container)?.iter().any(|x| v::eql(x, item)))
        }
        _ => Err(rt.fail(format!(
            "argument of type '{}' is not iterable",
            v::type_name(container)
        ))),
    }
}

/// Whether `needle` occurs in `haystack` (the empty needle always does).
fn find(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty() || haystack.windows(needle.len()).any(|w| w == needle)
}

/// Python iterable unpacking into `n` targets.
///
/// Upstream: `access.zig:286  pub fn unpack`.
pub fn unpack<'a>(rt: &mut Rt, x: &Value<'a>, n: usize) -> Result<Vec<Value<'a>>, Error> {
    let items = iterate(rt, x)?;
    if items.len() < n {
        return Err(rt.fail(format!(
            "not enough values to unpack (expected {n}, got {})",
            items.len()
        )));
    }
    if items.len() > n {
        return Err(rt.fail(format!("too many values to unpack (expected {n})")));
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::value::{Dict, Map};
    use crate::test_rng::Rng;

    /// Upstream: `access.zig:117  test "string index: counting to the index
    /// equals counting every code point"`.
    #[test]
    fn string_index_counts_like_unicode() {
        let mut r = Rng::new(0x737472);
        let alphabet: [u8; 10] = [b'a', 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x80, 0xFF];
        let mut buf = [0u8; 24];
        for _ in 0..2000 {
            let len = r.less_than(buf.len() as u32) as usize;
            for c in &mut buf[..len] {
                *c = alphabet[r.less_than(alphabet.len() as u32) as usize];
            }
            let s = &buf[..len];
            let n = s.len() as i64;
            let mut i = -n - 2;
            while i <= n + 2 {
                assert_eq!(index(i, uni::count(s)), str_index(s, i), "{s:?} {i}");
                i += 1;
            }
        }
    }

    /// Upstream has no walk for attributes; this one pins the sandbox's table.
    #[test]
    fn attributes_are_sandboxed() {
        let mut rt = Rt::default();
        let text = Value::literal(b"x");
        assert!(matches!(
            getattr(&mut rt, &text, "upper").unwrap(),
            Value::Method(_)
        ));
        match getattr(&mut rt, &text, "_x").unwrap() {
            Value::Undef(u) => {
                assert_eq!(u.msg, "access to attribute '_x' of 'str' object is unsafe.")
            }
            _ => panic!("an undefined value"),
        }

        let mut d = Dict::default();
        d.map.insert("k".into(), Value::Int(7));
        let dict = Value::Dict(Rc::new(d));
        assert!(matches!(
            getattr(&mut rt, &dict, "items").unwrap(),
            Value::Method(_)
        ));
        assert!(matches!(
            getattr(&mut rt, &dict, "pop").unwrap(),
            Value::Undef(_)
        ));
        assert!(matches!(
            getattr(&mut rt, &dict, "k").unwrap(),
            Value::Int(7)
        ));
        assert!(matches!(
            getattr(&mut rt, &dict, "nope").unwrap(),
            Value::Undef(_)
        ));

        let list = rt.list(vec![Value::Int(1)], Seq::List).unwrap();
        assert!(matches!(
            getattr(&mut rt, &list, "index").unwrap(),
            Value::Method(_)
        ));
        assert!(matches!(
            getattr(&mut rt, &list, "sort").unwrap(),
            Value::Undef(_)
        ));
        let tuple = rt.list(vec![Value::Int(1)], Seq::Tuple).unwrap();
        assert!(matches!(
            getattr(&mut rt, &tuple, "count").unwrap(),
            Value::Method(_)
        ));

        let ns = Value::Ns(Rc::new(crate::template::value::Namespace {
            map: std::cell::RefCell::new(Map::from_iter([("a".to_string(), Value::Int(1))])),
            request_keys: false,
        }));
        assert!(matches!(getattr(&mut rt, &ns, "a").unwrap(), Value::Int(1)));

        let i = Value::Int(3);
        assert!(matches!(
            getattr(&mut rt, &i, "real").unwrap(),
            Value::Int(3)
        ));
        assert!(matches!(
            getattr(&mut rt, &i, "imag").unwrap(),
            Value::Int(0)
        ));
        assert!(matches!(
            getattr(&mut rt, &i, "denominator").unwrap(),
            Value::Int(1)
        ));
        let f = Value::Float(2.5);
        assert!(matches!(getattr(&mut rt, &f, "real").unwrap(), Value::Float(x) if x == 2.5));

        let loop_value = Value::Loop(Rc::new(Loop {
            items: vec![Value::Int(10), Value::Int(20)],
            index0: std::cell::Cell::new(1),
            changed: std::cell::RefCell::new(None),
        }));
        assert!(matches!(
            getattr(&mut rt, &loop_value, "index").unwrap(),
            Value::Int(2)
        ));
        assert!(matches!(
            getattr(&mut rt, &loop_value, "last").unwrap(),
            Value::Boolean(true)
        ));
        assert!(matches!(
            getattr(&mut rt, &loop_value, "previtem").unwrap(),
            Value::Int(10)
        ));
        assert!(matches!(
            getattr(&mut rt, &loop_value, "nextitem").unwrap(),
            Value::Undef(_)
        ));
        assert!(matches!(
            getattr(&mut rt, &loop_value, "cycle").unwrap(),
            Value::Method(_)
        ));
    }

    /// Upstream has no walk for subscriptions; this one pins indexing,
    /// slicing, the attribute fallback and the byte-keyed refusals.
    #[test]
    fn subscriptions_and_slices() {
        let mut rt = Rt::default();
        let mut d = Dict::default();
        d.map.insert("a".into(), Value::Int(1));
        let dict = Value::Dict(Rc::new(d));
        assert!(matches!(
            getitem(&mut rt, &dict, &Value::literal(b"a")).unwrap(),
            Value::Int(1)
        ));
        assert!(getitem(&mut rt, &dict, &Value::literal(b"items")).is_ok());
        match getitem(&mut rt, &dict, &Value::literal(b"z")).unwrap() {
            Value::Undef(u) => assert_eq!(u.msg, "'dict object' has no attribute 'z'"),
            _ => panic!("an undefined value"),
        }

        let list = rt
            .list(vec![Value::Int(1), Value::Int(2), Value::Int(3)], Seq::List)
            .unwrap();
        assert!(matches!(
            getitem(&mut rt, &list, &Value::Int(-1)).unwrap(),
            Value::Int(3)
        ));
        let none = Value::None;
        let three = Value::Int(3);
        let first = slice(&mut rt, &list, &Value::Int(1), &none, &none).unwrap();
        match first {
            Value::List(l) => {
                assert_eq!(l.count(), 2);
                assert!(matches!(l.at(0), Value::Int(2)));
            }
            _ => panic!("a list"),
        }
        let stepped = slice(&mut rt, &list, &none, &none, &Value::Int(-1)).unwrap();
        match stepped {
            Value::List(l) => {
                assert_eq!(l.count(), 3);
                assert!(matches!(l.at(0), Value::Int(3)));
            }
            _ => panic!("a list"),
        }
        assert_eq!(
            slice_indices(&mut rt, 5, &Value::Int(0), &three, &Value::Int(2)).unwrap(),
            [0, 2]
        );
        assert!(slice(&mut rt, &list, &none, &none, &Value::Int(0)).is_err());
        assert_eq!(rt.msg, "slice step cannot be zero");
        assert!(slice(&mut rt, &Value::Int(1), &none, &none, &none).is_err());

        let text = Value::Str(Str::request("héllo".as_bytes()));
        match getitem(&mut rt, &text, &Value::Int(1)).unwrap() {
            Value::Str(s) => {
                assert_eq!(s.s.as_ref(), "é".as_bytes());
                assert_eq!(s.spans, [[0, 2]]);
            }
            _ => panic!("a string"),
        }
        match slice(&mut rt, &text, &none, &Value::Int(2), &none).unwrap() {
            Value::Str(s) => assert_eq!(s.s.as_ref(), "hé".as_bytes()),
            _ => panic!("a string"),
        }
        match getitem(&mut rt, &list, &Value::Dict(Rc::new(Dict::default()))).unwrap() {
            Value::Undef(u) => {
                assert!(
                    u.msg.starts_with("'list object' has no element"),
                    "{}",
                    u.msg
                )
            }
            _ => panic!("an undefined value"),
        }
    }

    /// Upstream has no walk for iteration; this one pins the materialized
    /// forms, the provenance of dict keys and the `in` rules.
    #[test]
    fn iteration_and_membership() {
        let mut rt = Rt::default();
        let text = Value::Str(Str::request("hé".as_bytes()));
        let parts = iterate(&mut rt, &text).unwrap();
        assert_eq!(parts.len(), 2);
        assert!(matches!(&parts[0], Value::Str(s) if s.s.as_ref() == "h".as_bytes()));
        assert!(matches!(&parts[1], Value::Str(s) if s.s.as_ref() == "é".as_bytes()));

        let mut d = Dict::default();
        d.map.insert("k".into(), Value::Int(1));
        d.request_keys = true;
        let dict = Value::Dict(Rc::new(d));
        let keys = iterate(&mut rt, &dict).unwrap();
        assert_eq!(keys.len(), 1);
        assert!(matches!(&keys[0], Value::Str(s) if s.spans == [[0, 1]]));

        assert!(iterate(&mut rt, &Value::Missing).unwrap().is_empty());
        let err_iter = Value::Iter(Rc::new(crate::template::value::Iter {
            items: vec![],
            err: Some("boom".into()),
        }));
        assert!(iterate(&mut rt, &err_iter).is_err());
        assert_eq!(rt.msg, "boom");

        assert!(contains(&mut rt, &text, &Value::literal("é".as_bytes())).unwrap());
        assert!(!contains(&mut rt, &text, &Value::literal(b"z")).unwrap());
        let list = rt
            .list(vec![Value::Int(1), Value::Int(2)], Seq::List)
            .unwrap();
        assert!(contains(&mut rt, &list, &Value::Int(2)).unwrap());
        assert!(contains(&mut rt, &dict, &Value::literal(b"k")).unwrap());
        let tuple = rt.list(vec![], Seq::Tuple).unwrap();
        assert!(!contains(&mut rt, &dict, &tuple).unwrap());
        let pair = rt.list(vec![Value::Int(1)], Seq::List).unwrap();
        assert!(contains(&mut rt, &dict, &pair).is_err());
        assert_eq!(rt.msg, "unhashable type: 'list'");
        assert!(contains(&mut rt, &Value::Int(1), &Value::Int(1)).is_err());

        let items = unpack(&mut rt, &list, 2).unwrap();
        assert_eq!(items.len(), 2);
        assert!(unpack(&mut rt, &list, 3).is_err());
        assert_eq!(rt.msg, "not enough values to unpack (expected 3, got 2)");
        assert!(unpack(&mut rt, &list, 1).is_err());
        assert_eq!(rt.msg, "too many values to unpack (expected 1)");
    }

    /// The public method tables are their safe/unsafe halves in order.
    #[test]
    fn method_tables_concatenate() {
        let dict: Vec<&str> = DICT_SAFE.iter().chain(DICT_UNSAFE).copied().collect();
        assert_eq!(dict, DICT_METHODS);
        let list: Vec<&str> = LIST_SAFE.iter().chain(LIST_UNSAFE).copied().collect();
        assert_eq!(list, LIST_METHODS);
    }
}
