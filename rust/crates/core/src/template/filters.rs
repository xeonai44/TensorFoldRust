//! Jinja2's filters and tests that chat templates use, with Hugging Face's
//! `tojson`.
//!
//! Port of `zig/src/core/template/filters.zig` (438 lines).

use super::access;
use super::ast::CmpOp;
use super::eval::{self, Ctx};
use super::methods::{self, Kw};
use super::provenance::{Buffer, Str};
use super::pyjson;
use super::unicode as uni;
use super::value::{self as v, Error, Method, Rt, Seq, Value};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::rc::Rc;

/// The filters this engine implements.
///
/// Upstream: `filters.zig:15  pub const implemented`.
pub const IMPLEMENTED: &[&str] = &[
    "default",
    "d",
    "length",
    "count",
    "string",
    "trim",
    "upper",
    "lower",
    "capitalize",
    "safe",
    "tojson",
    "fromjson",
    "items",
    "dictsort",
    "join",
    "list",
    "map",
    "first",
    "last",
    "unique",
    "reverse",
    "sort",
    "select",
    "reject",
    "selectattr",
    "rejectattr",
    "indent",
    "replace",
    "escape",
    "e",
    "float",
];

/// The filter names Jinja2 knows, for the `filter` test.
///
/// Upstream: `filters.zig:16  const jinja_filters`.
const JINJA_FILTERS: &[&str] = &[
    "abs",
    "attr",
    "batch",
    "capitalize",
    "center",
    "count",
    "d",
    "default",
    "dictsort",
    "e",
    "escape",
    "filesizeformat",
    "first",
    "float",
    "forceescape",
    "format",
    "groupby",
    "indent",
    "int",
    "items",
    "join",
    "last",
    "length",
    "list",
    "lower",
    "map",
    "max",
    "min",
    "pprint",
    "random",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "round",
    "safe",
    "select",
    "selectattr",
    "slice",
    "sort",
    "string",
    "striptags",
    "sum",
    "title",
    "tojson",
    "trim",
    "truncate",
    "unique",
    "upper",
    "urlencode",
    "urlize",
    "wordcount",
    "wordwrap",
    "xmlattr",
];

/// The test names this engine implements.
///
/// Upstream: `filters.zig:17  pub const tests`.
pub const TESTS: &[&str] = &[
    "odd",
    "even",
    "divisibleby",
    "defined",
    "undefined",
    "filter",
    "test",
    "none",
    "boolean",
    "false",
    "true",
    "integer",
    "float",
    "string",
    "mapping",
    "number",
    "sequence",
    "iterable",
    "callable",
    "sameas",
    "escaped",
    "in",
    "==",
    "eq",
    "equalto",
    "!=",
    "ne",
    ">",
    "gt",
    "greaterthan",
    ">=",
    "ge",
    "<",
    "lt",
    "lessthan",
    "<=",
    "le",
];

/// The test names Jinja2 knows, for the `test` test.
///
/// Upstream: `filters.zig:18  const jinja_tests`.
const JINJA_TESTS: &[&str] = &[
    "odd",
    "even",
    "divisibleby",
    "defined",
    "undefined",
    "filter",
    "test",
    "none",
    "boolean",
    "false",
    "true",
    "integer",
    "float",
    "string",
    "mapping",
    "number",
    "sequence",
    "iterable",
    "callable",
    "sameas",
    "escaped",
    "in",
    "==",
    "eq",
    "equalto",
    "!=",
    "ne",
    ">",
    "gt",
    "greaterthan",
    ">=",
    "ge",
    "<",
    "lt",
    "lessthan",
    "<=",
    "le",
    "lower",
    "upper",
];

/// Python's soft_str: strings (Markup included) pass through, anything else
/// becomes its str().
///
/// Upstream: `filters.zig:21  fn softStr`.
fn soft_str<'a>(c: &mut Ctx<'_, 'a>, x: &Value<'a>) -> Result<Str<'a>, Error> {
    v::as_str(&mut c.rt, x)
}

/// Upstream: `filters.zig:25  fn ignoreCase`.
fn ignore_case<'a>(x: &Value<'a>) -> Value<'a> {
    match x {
        Value::Str(s) => methods::lower_str(s),
        _ => x.clone(),
    }
}

/// make_attrgetter: dotted paths through environment.getitem, digit parts as
/// integers.
///
/// Upstream: `filters.zig:30  fn attrPath`.
fn attr_path<'a>(
    c: &mut Ctx<'_, 'a>,
    item: &Value<'a>,
    attr: &Value<'a>,
    default: Option<&Value<'a>>,
) -> Result<Value<'a>, Error> {
    let mut x = item.clone();
    match attr {
        Value::Str(a) => {
            let s: &[u8] = &a.s;
            let mut from = 0;
            for i in 0..=s.len() {
                if i != s.len() && s[i] != b'.' {
                    continue;
                }
                let p = &s[from..i];
                let all_digits = !p.is_empty() && p.iter().all(|ch| ch.is_ascii_digit());
                let key = if all_digits {
                    match std::str::from_utf8(p)
                        .expect("digits are UTF-8")
                        .parse::<i64>()
                    {
                        Ok(n) => Value::Int(n),
                        Err(_) => return Err(c.rt.fail("index too large".to_string())),
                    }
                } else {
                    Value::Str(a.slice(from, i))
                };
                x = access::getitem(&mut c.rt, &x, &key)?;
                if let Some(d) = default {
                    if v::is_undef(&x) {
                        x = d.clone();
                    }
                }
                from = i + 1;
            }
        }
        Value::None => {}
        _ => {
            x = access::getitem(&mut c.rt, &x, attr)?;
            if let Some(d) = default {
                if v::is_undef(&x) {
                    x = d.clone();
                }
            }
        }
    }
    Ok(x)
}

/// A generator's items computed now; an error is kept until the result is
/// iterated, as Python would raise it.
///
/// Upstream: `filters.zig:53  fn lazy`.
fn lazy<'a>(rt: &mut Rt, items: Vec<Value<'a>>, _err: Error) -> Value<'a> {
    rt.iter(items, Some(rt.msg.clone()))
}

/// The index sort over computed keys, recording the first comparison failure.
struct Sorter<'s, 'c, 'a> {
    c: &'s mut Ctx<'c, 'a>,
    keys: &'s [Value<'a>],
    desc: bool,
    failed: bool,
}

impl Sorter<'_, '_, '_> {
    /// Upstream: `filters.zig:64  fn less`.
    fn less(&mut self, x: usize, y: usize) -> bool {
        let (a, b) = if self.desc {
            (&self.keys[y], &self.keys[x])
        } else {
            (&self.keys[x], &self.keys[y])
        };
        match v::order(&mut self.c.rt, "<", a, b) {
            Ok(order) => order == Some(Ordering::Less),
            Err(_) => {
                self.failed = true;
                false
            }
        }
    }
}

/// `items` ordered by `keys` (descending when asked).
///
/// Upstream: `filters.zig:75  fn sorted`.
fn sorted<'a>(
    c: &mut Ctx<'_, 'a>,
    items: &[Value<'a>],
    keys: &[Value<'a>],
    desc: bool,
) -> Result<Vec<Value<'a>>, Error> {
    let mut idx: Vec<usize> = (0..items.len()).collect();
    let mut sorter = Sorter {
        c,
        keys,
        desc,
        failed: false,
    };
    idx.sort_by(|&x, &y| {
        if sorter.failed {
            return Ordering::Equal;
        }
        if sorter.less(x, y) {
            Ordering::Less
        } else if sorter.less(y, x) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    if sorter.failed {
        return Err(Error::TemplateError);
    }
    Ok(idx.into_iter().map(|i| items[i].clone()).collect())
}

/// Upstream: `filters.zig:86  fn selectOrReject`.
fn select_or_reject<'a>(
    c: &mut Ctx<'_, 'a>,
    value: &Value<'a>,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
    attr: bool,
    keep: bool,
) -> Result<Value<'a>, Error> {
    if !v::truthy(value) {
        return Ok(c.rt.iter(Vec::new(), None));
    }
    if attr && pos.is_empty() {
        return Err(c
            .rt
            .fail("Missing parameter for attribute name".to_string()));
    }
    let off = usize::from(attr);
    let mut out = Vec::new();
    let items = access::iterate(&mut c.rt, value)?;
    for item in items {
        let x = match if attr {
            attr_path(c, &item, &pos[0], None)
        } else {
            Ok(item.clone())
        } {
            Ok(x) => x,
            Err(_) => return Ok(lazy(&mut c.rt, out, Error::TemplateError)),
        };
        let hit = if pos.len() > off {
            match &pos[off] {
                Value::Str(name) => {
                    let name = String::from_utf8_lossy(&name.s);
                    test_value(c, &name, x.clone(), &pos[off + 1..], kw)
                }
                _ => Err(c.rt.fail("test name must be a string".to_string())),
            }
        } else {
            Ok(v::truthy(&x))
        };
        let hit = match hit {
            Ok(hit) => hit,
            Err(_) => return Ok(lazy(&mut c.rt, out, Error::TemplateError)),
        };
        if hit == keep {
            out.push(item);
        }
    }
    Ok(c.rt.iter(out, None))
}

/// Python's `str.splitlines` boundaries as byte ranges.
///
/// Upstream: `filters.zig:103  fn splitlines`.
fn splitlines(s: &[u8]) -> Vec<(usize, usize)> {
    let mut lines = Vec::new();
    let mut i = 0;
    let mut start = 0;
    while i < s.len() {
        let at = i;
        let cp = uni::next(s, &mut i);
        match cp {
            0x0A | 0x0B | 0x0C | 0x1C | 0x1D | 0x1E | 0x85 | 0x2028 | 0x2029 => {}
            0x0D => {
                if i < s.len() && s[i] == b'\n' {
                    i += 1;
                }
            }
            _ => continue,
        }
        lines.push((start, at));
        start = i;
    }
    if start < s.len() {
        lines.push((start, s.len()));
    }
    lines
}

/// Python's `' ' * n` for an int or bool `n`: empty when negative.
///
/// Upstream: `filters.zig:125  fn spaces`.
fn spaces(n: &Value<'_>) -> Vec<u8> {
    let count = match n {
        Value::Int(i) => *i,
        Value::Boolean(b) => i64::from(*b),
        _ => 0,
    };
    vec![b' '; count.max(0) as usize]
}

/// Upstream: `filters.zig:131  fn indent`.
fn indent<'a>(
    c: &mut Ctx<'_, 'a>,
    s: &Str<'a>,
    width: &Value<'a>,
    first: bool,
    blank: bool,
) -> Result<Value<'a>, Error> {
    let pad: Str<'a> = match width {
        Value::Str(w) => w.clone(),
        Value::Int(_) | Value::Boolean(_) => Str {
            s: Cow::Owned(spaces(width)),
            safe: false,
            spans: Vec::new(),
        },
        _ => return Err(c.rt.fail("indent width must be an int or str".to_string())),
    };
    let mut joined = s.s.to_vec();
    joined.push(b'\n');
    let lines = splitlines(&joined);
    let mut out = Buffer::default();
    if first {
        out.append(&pad);
    }
    let mut previous = 0;
    for (i, &(start, end)) in lines.iter().enumerate() {
        let line_len = end - start;
        if i > 0 {
            let separator = s.slice(previous.min(s.s.len()), start.min(s.s.len()));
            let newline = Str::derived(Cow::Borrowed(&b"\n"[..]), !separator.spans.is_empty());
            out.append(&newline);
        }
        if i > 0 && (blank || line_len > 0) {
            out.append(&pad);
        }
        out.append(&s.slice(start, start + line_len));
        previous = start + line_len;
    }
    Ok(Value::Str(Str {
        s: Cow::Owned(out.text),
        safe: s.safe,
        spans: out.spans,
    }))
}

/// Python's float() over text: underscores only between digits.
fn python_float(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let before = i > 0 && bytes[i - 1].is_ascii_digit();
            let after = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if !before || !after {
                return None;
            }
        }
    }
    let cleaned: String = text.chars().filter(|&c| c != '_').collect();
    cleaned.parse().ok()
}

/// float(value) for numbers, booleans and ASCII numeric text, as Python reads
/// them; None when it raises.
///
/// Upstream: `filters.zig:161  fn toFloat`.
fn to_float<'a>(x: &Value<'_>) -> Option<Value<'a>> {
    match x {
        Value::Int(i) => Some(Value::Float(*i as f64)),
        Value::Float(f) => Some(Value::Float(*f)),
        Value::Boolean(b) => Some(Value::Float(if *b { 1.0 } else { 0.0 })),
        Value::Str(s) => {
            let text = std::str::from_utf8(&s.s).ok()?;
            let text = text
                .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n' | '\u{b}' | '\u{c}'));
            if text.is_empty() || text.bytes().any(|b| matches!(b, b'x' | b'X' | b'p' | b'P')) {
                return None;
            }
            python_float(text).map(Value::Float)
        }
        _ => None,
    }
}

/// Applies a filter by name.
///
/// Upstream: `filters.zig:175  pub fn filter`.
pub fn filter<'a>(
    c: &mut Ctx<'_, 'a>,
    name: &str,
    value: Value<'a>,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if name == "default" || name == "d" {
        let [default_value, boolean] = methods::bind(
            &mut c.rt,
            "default",
            ["default_value", "boolean"],
            0,
            pos,
            kw,
        )?;
        let boolean = boolean.as_ref().is_some_and(|x| v::truthy(x));
        return if v::is_undef(&value) || (boolean && !v::truthy(&value)) {
            Ok(default_value.unwrap_or_else(|| Value::literal(b"")))
        } else {
            Ok(value)
        };
    }
    if name == "length" || name == "count" {
        let _ = methods::bind(&mut c.rt, "length", [], 0, pos, kw)?;
        return match v::len(&value) {
            Some(n) => Ok(Value::Int(n as i64)),
            None => Err(c.rt.fail(format!(
                "object of type '{}' has no len()",
                v::type_name(&value)
            ))),
        };
    }
    if name == "string" {
        return Ok(Value::Str(soft_str(c, &value)?));
    }
    if name == "float" {
        let [default] = methods::bind(&mut c.rt, "float", ["default"], 0, pos, kw)?;
        if v::is_undef(&value) {
            return Err(c.rt.fail(v::undef_msg(&value).to_string()));
        }
        return Ok(to_float(&value).or(default).unwrap_or(Value::Float(0.0)));
    }
    if name == "trim" {
        let [chars] = methods::bind(&mut c.rt, "trim", ["chars"], 0, pos, kw)?;
        let text = soft_str(c, &value)?;
        return methods::strip(&mut c.rt, &text, chars.as_ref());
    }
    if name == "upper" {
        let text = soft_str(c, &value)?;
        return Ok(methods::upper_str(&text));
    }
    if name == "lower" {
        let text = soft_str(c, &value)?;
        return Ok(methods::lower_str(&text));
    }
    if name == "capitalize" {
        let text = soft_str(c, &value)?;
        return Ok(methods::capitalize_str(&text));
    }
    if name == "safe" {
        let mut text = soft_str(c, &value)?;
        text.safe = true;
        return Ok(Value::Str(text));
    }
    if name == "escape" || name == "e" {
        return c.escape(&value);
    }
    if name == "tojson" {
        let [ensure_ascii, indent_arg, separators, sort_keys] = methods::bind(
            &mut c.rt,
            "tojson",
            ["ensure_ascii", "indent", "separators", "sort_keys"],
            0,
            pos,
            kw,
        )?;
        let mut o = pyjson::Options {
            ensure_ascii: ensure_ascii.as_ref().is_some_and(|x| v::truthy(x)),
            sort_keys: sort_keys.as_ref().is_some_and(|x| v::truthy(x)),
            ..pyjson::Options::default()
        };
        let indent_pad;
        if let Some(ind) = &indent_arg {
            match ind {
                Value::None => {}
                Value::Str(s) => o.indent = Some(&s.s),
                Value::Int(_) | Value::Boolean(_) => {
                    indent_pad = spaces(ind);
                    o.indent = Some(&indent_pad);
                }
                _ => {
                    return Err(c.rt.fail(format!(
                        "can't multiply sequence by non-int of type '{}'",
                        v::type_name(ind)
                    )));
                }
            }
        }
        if o.indent.is_some() {
            o.item_sep = b",";
        }
        let pair = match &separators {
            Some(sep) if !matches!(sep, Value::None) => Some(access::unpack(&mut c.rt, sep, 2)?),
            _ => None,
        };
        if let Some(pair) = &pair {
            let (Value::Str(a), Value::Str(b)) = (&pair[0], &pair[1]) else {
                return Err(c.rt.fail("separators must be strings".to_string()));
            };
            o.item_sep = &a.s;
            o.key_sep = &b.s;
        }
        let mut request = v::has_request(&value);
        for x in [&ensure_ascii, &indent_arg, &separators, &sort_keys]
            .into_iter()
            .flatten()
        {
            request = request || v::has_request(x);
        }
        let text = pyjson::dumps(&mut c.rt, &value, &o)?;
        return Ok(Value::Str(v::Str::derived(Cow::Owned(text), request)));
    }
    if name == "fromjson" {
        // vLLM's and SGLang's json.loads, which Step-5's template uses on
        // string arguments.
        let _ = methods::bind(&mut c.rt, "fromjson", [], 0, pos, kw)?;
        let text = soft_str(c, &value)?;
        let parsed: serde_json::Value = match serde_json::from_slice(&text.s) {
            Ok(parsed) => parsed,
            Err(_) => {
                return Err(c.rt.fail(format!(
                    "fromjson: not JSON: {}",
                    String::from_utf8_lossy(&text.s)
                )));
            }
        };
        return pyjson::from_json_derived(&mut c.rt, &parsed, !text.spans.is_empty());
    }
    if name == "items" {
        if v::is_undef(&value) {
            return Ok(c.rt.iter(Vec::new(), None));
        }
        let Value::Dict(d) = &value else {
            return Ok(c.rt.iter(
                Vec::new(),
                Some("Can only get item pairs from a mapping.".to_string()),
            ));
        };
        let mut items = Vec::with_capacity(d.map.len());
        for (k, x) in &d.map {
            items.push(c.rt.tuple2(v::key(d, k.as_bytes()), x.clone())?);
        }
        return Ok(c.rt.iter(items, None));
    }
    if name == "dictsort" {
        let [case_sensitive, by_arg, reverse] = methods::bind(
            &mut c.rt,
            "dictsort",
            ["case_sensitive", "by", "reverse"],
            0,
            pos,
            kw,
        )?;
        let Value::Dict(d) = &value else {
            return if v::is_undef(&value) {
                Err(c.rt.fail(v::undef_msg(&value).to_string()))
            } else {
                Err(c.rt.fail(format!(
                    "'{}' object has no attribute 'items'",
                    v::type_name(&value)
                )))
            };
        };
        let by: usize = match &by_arg {
            Some(x) => match x {
                Value::Str(s) if s.s.as_ref() == b"value" => 1,
                Value::Str(s) if s.s.as_ref() == b"key" => 0,
                _ => {
                    return Err(c
                        .rt
                        .fail("You can only sort by either \"key\" or \"value\"".to_string()));
                }
            },
            None => 0,
        };
        let mut items = Vec::with_capacity(d.map.len());
        let mut keys = Vec::with_capacity(d.map.len());
        for (k, x) in &d.map {
            items.push(c.rt.tuple2(v::key(d, k.as_bytes()), x.clone())?);
            let raw = if by == 0 {
                v::key(d, k.as_bytes())
            } else {
                x.clone()
            };
            keys.push(if case_sensitive.as_ref().is_some_and(|v| v::truthy(v)) {
                raw
            } else {
                ignore_case(&raw)
            });
        }
        let ordered = sorted(
            c,
            &items,
            &keys,
            reverse.as_ref().is_some_and(|v| v::truthy(v)),
        )?;
        return c.rt.list(ordered, Seq::List);
    }
    if name == "join" {
        let [sep_arg, attribute] =
            methods::bind(&mut c.rt, "join", ["d", "attribute"], 0, pos, kw)?;
        let sep: Str<'a> = match &sep_arg {
            Some(d) => v::as_str(&mut c.rt, d)?,
            None => Str::default(),
        };
        let mut out = Buffer::default();
        for (i, item) in access::iterate(&mut c.rt, &value)?.into_iter().enumerate() {
            if i > 0 {
                out.append(&sep);
            }
            let x = match &attribute {
                Some(at) => attr_path(c, &item, at, None)?,
                None => item,
            };
            let text = v::as_str(&mut c.rt, &x)?;
            out.append(&text);
        }
        return Ok(Value::Str(Str {
            s: Cow::Owned(out.text),
            safe: false,
            spans: out.spans,
        }));
    }
    if name == "list" {
        let items = access::iterate(&mut c.rt, &value)?;
        return c.rt.list(items, Seq::List);
    }
    if name == "map" {
        if !v::truthy(&value) {
            return Ok(c.rt.iter(Vec::new(), None));
        }
        let mut attribute: Option<Value<'a>> = None;
        let mut default: Option<Value<'a>> = None;
        if pos.is_empty() {
            for k in kw {
                if k.name == "attribute" {
                    attribute = Some(k.value.clone());
                } else if k.name == "default" {
                    default = Some(k.value.clone());
                } else {
                    return Err(c
                        .rt
                        .fail(format!("Unexpected keyword argument '{}'", k.name)));
                }
            }
        }
        if attribute.is_none() && pos.is_empty() {
            return Err(c.rt.fail("map requires a filter argument".to_string()));
        }
        if attribute.is_none() && !matches!(pos[0], Value::Str(_)) {
            return Err(c.rt.fail("filter name must be a string".to_string()));
        }
        let mut out = Vec::new();
        for item in access::iterate(&mut c.rt, &value)? {
            let x = match if let Some(at) = &attribute {
                attr_path(c, &item, at, default.as_ref())
            } else {
                let Value::Str(s) = &pos[0] else {
                    unreachable!("checked above")
                };
                let filter_name = String::from_utf8_lossy(&s.s).into_owned();
                call_filter(c, &filter_name, item.clone(), &pos[1..], kw)
            } {
                Ok(x) => x,
                Err(_) => return Ok(lazy(&mut c.rt, out, Error::TemplateError)),
            };
            out.push(x);
        }
        return Ok(c.rt.iter(out, None));
    }
    if name == "first" || name == "last" {
        let _ = methods::bind(&mut c.rt, "first", [], 0, pos, kw)?;
        if name.starts_with('l') && matches!(value, Value::Iter(_)) {
            return Err(c
                .rt
                .fail("'generator' object is not reversible".to_string()));
        }
        let items = access::iterate(&mut c.rt, &value)?;
        if items.is_empty() {
            return c.rt.undef(format!("No {name} item, sequence was empty."));
        }
        return Ok(if name.starts_with('f') {
            items[0].clone()
        } else {
            items[items.len() - 1].clone()
        });
    }
    if name == "unique" {
        let [case_sensitive, attribute] = methods::bind(
            &mut c.rt,
            "unique",
            ["case_sensitive", "attribute"],
            0,
            pos,
            kw,
        )?;
        let mut out = Vec::new();
        let mut seen: Vec<Value<'a>> = Vec::new();
        for item in access::iterate(&mut c.rt, &value)? {
            let key = match &attribute {
                Some(at) => attr_path(c, &item, at, None),
                None => Ok(item.clone()),
            };
            let key = match key {
                Ok(key) => key,
                Err(_) => return Ok(lazy(&mut c.rt, out, Error::TemplateError)),
            };
            let key = if case_sensitive.as_ref().is_some_and(|v| v::truthy(v)) {
                key
            } else {
                ignore_case(&key)
            };
            if matches!(&key, Value::List(l) if l.seq != Seq::Tuple)
                || matches!(&key, Value::Dict(_) | Value::Ns(_))
            {
                c.rt.msg = format!("unhashable type: '{}'", v::type_name(&key));
                return Ok(lazy(&mut c.rt, out, Error::TemplateError));
            }
            if seen.iter().any(|s| v::eql(s, &key)) {
                continue;
            }
            seen.push(key);
            out.push(item);
        }
        return Ok(c.rt.iter(out, None));
    }
    if name == "reverse" {
        if matches!(value, Value::Str(_)) {
            return access::slice(
                &mut c.rt,
                &value,
                &Value::None,
                &Value::None,
                &Value::Int(-1),
            );
        }
        let items = match access::iterate(&mut c.rt, &value) {
            Ok(items) => items,
            Err(_) => return Err(c.rt.fail("argument must be iterable".to_string())),
        };
        let mut out = items;
        out.reverse();
        return if matches!(value, Value::Iter(_)) {
            c.rt.list(out, Seq::List)
        } else {
            Ok(c.rt.iter(out, None))
        };
    }
    if name == "sort" {
        let [reverse, case_sensitive, attribute] = methods::bind(
            &mut c.rt,
            "sort",
            ["reverse", "case_sensitive", "attribute"],
            0,
            pos,
            kw,
        )?;
        let items = access::iterate(&mut c.rt, &value)?;
        let mut keys = Vec::with_capacity(items.len());
        for item in &items {
            let mut parts = Vec::new();
            let attrs: Vec<Value<'a>> = match &attribute {
                Some(Value::Str(at)) => {
                    let text: &[u8] = &at.s;
                    let mut out = Vec::new();
                    let mut from = 0;
                    for i in 0..=text.len() {
                        if i == text.len() || text[i] == b',' {
                            out.push(Value::Str(at.slice(from, i)));
                            from = i + 1;
                        }
                    }
                    out
                }
                Some(at) if !matches!(at, Value::None) => vec![at.clone()],
                _ => vec![Value::None],
            };
            for at in &attrs {
                let mut x = attr_path(c, item, at, None)?;
                if !case_sensitive.as_ref().is_some_and(|v| v::truthy(v)) {
                    x = ignore_case(&x);
                }
                parts.push(x);
            }
            keys.push(c.rt.list(parts, Seq::List)?);
        }
        let ordered = sorted(
            c,
            &items,
            &keys,
            reverse.as_ref().is_some_and(|v| v::truthy(v)),
        )?;
        return c.rt.list(ordered, Seq::List);
    }
    if name == "select" {
        return select_or_reject(c, &value, pos, kw, false, true);
    }
    if name == "reject" {
        return select_or_reject(c, &value, pos, kw, false, false);
    }
    if name == "selectattr" {
        return select_or_reject(c, &value, pos, kw, true, true);
    }
    if name == "rejectattr" {
        return select_or_reject(c, &value, pos, kw, true, false);
    }
    if name == "indent" {
        let [width, first, blank] =
            methods::bind(&mut c.rt, "indent", ["width", "first", "blank"], 0, pos, kw)?;
        let Value::Str(s) = &value else {
            return Err(c.rt.fail(format!(
                "unsupported operand type(s) for +=: '{}' and 'str'",
                v::type_name(&value)
            )));
        };
        let s = s.clone();
        let width = width.unwrap_or(Value::Int(4));
        return indent(
            c,
            &s,
            &width,
            first.as_ref().is_some_and(|x| v::truthy(x)),
            blank.as_ref().is_some_and(|x| v::truthy(x)),
        );
    }
    if name == "replace" {
        let [old, new, count] =
            methods::bind(&mut c.rt, "replace", ["old", "new", "count"], 2, pos, kw)?;
        let count: Vec<Value<'a>> = match count {
            Some(Value::None) | None => Vec::new(),
            Some(n) => vec![n],
        };
        let receiver = v::as_str(&mut c.rt, &value)?;
        let m = Method {
            self_value: Value::Str(receiver),
            name: "replace".to_string(),
        };
        let old = v::as_str(&mut c.rt, old.as_ref().expect("the required old"))?;
        let new = v::as_str(&mut c.rt, new.as_ref().expect("the required new"))?;
        let mut arguments = vec![Value::Str(old), Value::Str(new)];
        arguments.extend(count);
        return methods::call_method(&mut c.rt, &m, &arguments, &[]);
    }
    Err(c.rt.fail(format!("filter '{name}' is not supported")))
}

/// A filter call from another filter (`map`), which must name an implemented one.
///
/// Upstream: `filters.zig:361  fn callFilter`.
fn call_filter<'a>(
    c: &mut Ctx<'_, 'a>,
    name: &str,
    value: Value<'a>,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if !access::among(name, IMPLEMENTED) {
        return Err(c.rt.fail(format!("No filter named '{name}'.")));
    }
    filter(c, name, value, pos, kw)
}

/// Python's `x % n` truth for odd/even, `n` always 2 here.
///
/// Upstream: `filters.zig:366  fn modulo`.
fn modulo(c: &mut Ctx<'_, '_>, x: &Value<'_>, n: i64) -> Result<bool, Error> {
    if let Value::Float(f) = x {
        return Ok(f.rem_euclid(n as f64) == if n == 2 { 1.0 } else { 0.0 });
    }
    let i = match x {
        Value::Int(i) => *i,
        Value::Boolean(b) => i64::from(*b),
        Value::Missing | Value::Undef(_) => {
            return Err(c.rt.fail(v::undef_msg(x).to_string()));
        }
        _ => {
            return Err(c.rt.fail(format!(
                "unsupported operand type(s) for %: '{}' and 'int'",
                v::type_name(x)
            )));
        }
    };
    Ok(i.rem_euclid(n) == if n == 2 { 1 } else { 0 })
}

/// One argument for the binary tests.
///
/// Upstream: `filters.zig:380  fn arg`.
fn one_arg<'a>(
    rt: &mut Rt,
    name: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if pos.len() + kw.len() != 1 || !kw.is_empty() {
        return Err(rt.fail(format!("{name}() takes exactly one argument")));
    }
    Ok(pos[0].clone())
}

/// Applies a test by name.
///
/// Upstream: `filters.zig:377  pub fn testValue`.
pub fn test_value<'a>(
    c: &mut Ctx<'_, 'a>,
    name: &str,
    value: Value<'a>,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<bool, Error> {
    const COMPARISONS: &[&str] = &[
        "==",
        "eq",
        "equalto",
        "!=",
        "ne",
        ">",
        "gt",
        "greaterthan",
        ">=",
        "ge",
        "<",
        "lt",
        "lessthan",
        "<=",
        "le",
    ];
    let takes_arg =
        access::among(name, &["divisibleby", "sameas", "in"]) || access::among(name, COMPARISONS);
    if !takes_arg && pos.len() + kw.len() > 0 {
        return Err(c.rt.fail(format!("test '{name}' takes no arguments")));
    }
    if name == "defined" {
        return Ok(!v::is_undef(&value));
    }
    if name == "undefined" {
        return Ok(v::is_undef(&value));
    }
    if name == "none" {
        return Ok(matches!(value, Value::None));
    }
    if name == "boolean" {
        return Ok(matches!(value, Value::Boolean(_)));
    }
    if name == "false" {
        return Ok(matches!(value, Value::Boolean(false)));
    }
    if name == "true" {
        return Ok(matches!(value, Value::Boolean(true)));
    }
    if name == "integer" {
        return Ok(matches!(value, Value::Int(_) | Value::Big(_)));
    }
    if name == "float" {
        return Ok(matches!(value, Value::Float(_)));
    }
    if name == "number" {
        return Ok(matches!(
            value,
            Value::Int(_) | Value::Big(_) | Value::Float(_) | Value::Boolean(_)
        ));
    }
    if name == "string" {
        return Ok(matches!(value, Value::Str(_)));
    }
    if name == "mapping" {
        return Ok(matches!(value, Value::Dict(_)));
    }
    if name == "escaped" {
        return Ok(matches!(&value, Value::Str(s) if s.safe));
    }
    if name == "sequence" {
        return Ok(match &value {
            Value::Missing | Value::Undef(_) | Value::Str(_) | Value::Dict(_) => true,
            Value::List(l) => matches!(l.seq, Seq::List | Seq::Tuple | Seq::Range),
            _ => false,
        });
    }
    if name == "iterable" {
        return Ok(matches!(
            value,
            Value::Missing
                | Value::Undef(_)
                | Value::Str(_)
                | Value::List(_)
                | Value::Dict(_)
                | Value::Iter(_)
                | Value::Loop(_)
        ));
    }
    if name == "callable" {
        return Ok(matches!(
            value,
            Value::Missing
                | Value::Undef(_)
                | Value::Macro(_)
                | Value::Method(_)
                | Value::Func(_)
                | Value::Loop(_)
        ));
    }
    if name == "odd" {
        return modulo(c, &value, 2);
    }
    if name == "even" {
        let odd = modulo(c, &value, 2)?;
        return Ok(!odd && !matches!(&value, Value::Float(f) if f.rem_euclid(2.0) != 0.0));
    }
    if name == "filter" {
        return Ok(
            matches!(&value, Value::Str(s) if access::among(std::str::from_utf8(&s.s).unwrap_or(""), JINJA_FILTERS)),
        );
    }
    if name == "test" {
        return Ok(
            matches!(&value, Value::Str(s) if access::among(std::str::from_utf8(&s.s).unwrap_or(""), JINJA_TESTS)),
        );
    }
    let other = one_arg(&mut c.rt, name, pos, kw)?;
    if name == "divisibleby" {
        let n = match &other {
            Value::Int(i) => *i,
            Value::Boolean(b) => i64::from(*b),
            _ => return Err(c.rt.fail("divisibleby needs an integer".to_string())),
        };
        if n == 0 {
            return Err(c.rt.fail("integer division or modulo by zero".to_string()));
        }
        return match &value {
            Value::Float(f) => Ok(f % n as f64 == 0.0),
            Value::Int(i) => Ok(i % n == 0),
            Value::Boolean(b) => Ok(i64::from(*b) % n == 0),
            _ => Err(c.rt.fail("unsupported operand type(s) for %".to_string())),
        };
    }
    if name == "sameas" {
        return match (&value, &other) {
            (Value::None, Value::None) => Ok(true),
            (Value::Boolean(a), Value::Boolean(b)) => Ok(a == b),
            (Value::List(a), Value::List(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Dict(a), Value::Dict(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Ns(a), Value::Ns(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Macro(a), Value::Macro(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Loop(a), Value::Loop(b)) => Ok(Rc::ptr_eq(a, b)),
            _ => Err(c.rt.fail(format!(
                "sameas on {} values is not supported",
                v::type_name(&value)
            ))),
        };
    }
    if name == "in" {
        return access::contains(&mut c.rt, &other, &value);
    }
    let op = match name {
        "==" | "eq" | "equalto" => CmpOp::Eq,
        "!=" | "ne" => CmpOp::Ne,
        ">" | "gt" | "greaterthan" => CmpOp::Gt,
        ">=" | "ge" => CmpOp::Gteq,
        "<" | "lt" | "lessthan" => CmpOp::Lt,
        "<=" | "le" => CmpOp::Lteq,
        _ => return Err(c.rt.fail(format!("No test named '{name}'."))),
    };
    eval::compare(c, op, &value, &other)
}
