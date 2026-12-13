//! Python methods templates call on strings, dicts and lists, the loop
//! helpers, and the template globals.
//!
//! Port of `zig/src/core/template/methods.zig` (495 lines). Zig's comptime
//! name lists become const-generic arrays; arena-cursor parts become
//! offset slices (ADR-047); the C time calls are `libc` on Unix.

use super::access;
use super::provenance::{Buffer, Span, Str};
use super::sequence::List;
use super::str_format;
use super::unicode as uni;
use super::value::{self as v, Dict, Error, Func, Loop, Map, Method, Namespace, Rt, Seq, Value};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// A keyword argument: its name, value and the name's request spans.
///
/// Upstream: `methods.zig:12  pub const Kw`.
#[derive(Clone, Debug)]
pub struct Kw<'a> {
    pub name: String,
    pub value: Value<'a>,
    pub name_spans: Vec<Span>,
}

/// Binds Python parameters by position then keyword; the first `min` are
/// required.
///
/// Upstream: `methods.zig:15  pub fn bind` (the comptime name list is the
/// const-generic `N`).
pub fn bind<'a, const N: usize>(
    rt: &mut Rt,
    fname: &str,
    names: [&str; N],
    min: usize,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<[Option<Value<'a>>; N], Error> {
    let mut out: [Option<Value<'a>>; N] = std::array::from_fn(|_| None);
    if pos.len() > N {
        return Err(rt.fail(format!(
            "{fname}() takes at most {N} arguments ({} given)",
            pos.len()
        )));
    }
    if N == 0 {
        if !kw.is_empty() {
            return Err(rt.fail(format!("{fname}() takes no keyword arguments")));
        }
        return Ok(out);
    }
    for (i, p) in pos.iter().enumerate() {
        out[i] = Some(p.clone());
    }
    for k in kw {
        let Some(i) = names.iter().position(|n| *n == k.name.as_str()) else {
            return Err(rt.fail(format!(
                "{fname}() got an unexpected keyword argument '{}'",
                k.name
            )));
        };
        if out[i].is_some() {
            return Err(rt.fail(format!(
                "{fname}() got multiple values for argument '{}'",
                k.name
            )));
        }
        out[i] = Some(k.value.clone());
    }
    for (o, n) in out[..min].iter().zip(&names[..min]) {
        if o.is_none() {
            return Err(rt.fail(format!("{fname}() missing required argument '{n}'")));
        }
    }
    Ok(out)
}

/// A value or None.
///
/// Upstream: `methods.zig:34  fn noneOr`.
fn none_or<'a>(x: Option<Value<'a>>) -> Value<'a> {
    x.unwrap_or(Value::None)
}

/// A str argument, or the refusal naming what it should be.
///
/// Upstream: `methods.zig:38  fn str`.
fn str_arg<'v, 'a>(rt: &mut Rt, x: &'v Value<'a>, what: &str) -> Result<&'v Str<'a>, Error> {
    match x {
        Value::Str(s) => Ok(s),
        _ => Err(rt.fail(format!("{what} must be str, not {}", v::type_name(x)))),
    }
}

/// An int-like argument (bool counts).
///
/// Upstream: `methods.zig:43  fn int`.
fn int(rt: &mut Rt, x: &Value<'_>) -> Result<i64, Error> {
    match x {
        Value::Int(i) => Ok(*i),
        Value::Boolean(b) => Ok(i64::from(*b)),
        _ => Err(rt.fail(format!(
            "'{}' object cannot be interpreted as an integer",
            v::type_name(x)
        ))),
    }
}

/// CPython's ADJUST_INDICES: a [start, end) code point window, possibly empty
/// or inverted.
///
/// Upstream: `methods.zig:52  fn window`.
fn window(
    rt: &mut Rt,
    s: &[u8],
    start_: Option<&Value<'_>>,
    end_: Option<&Value<'_>>,
) -> Result<[i64; 2], Error> {
    let n = uni::count(s) as i64;
    let mut start: i64 = match start_ {
        Some(Value::None) | None => 0,
        Some(x) => int(rt, x)?,
    };
    let mut end: i64 = match end_ {
        Some(Value::None) | None => n,
        Some(x) => int(rt, x)?,
    };
    if end > n {
        end = n;
    } else if end < 0 {
        end += n;
        if end < 0 {
            end = 0;
        }
    }
    if start < 0 {
        start += n;
        if start < 0 {
            start = 0;
        }
    }
    Ok([start, end])
}

/// The window's bytes when it holds at least `need` code points.
///
/// Upstream: `methods.zig:68  fn hay`.
fn hay(s: &[u8], w: [i64; 2], need: usize) -> Option<(&[u8], usize)> {
    if w[1] - w[0] < need as i64 {
        return None;
    }
    let from = uni::offset(s, w[0] as usize);
    Some((&s[from..uni::offset(s, w[1] as usize)], from))
}

/// The position after the whitespace code point at `i`, else None.
///
/// Upstream: `methods.zig:74  fn isWs`.
fn is_ws(s: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    if uni::is_space(uni::next(s, &mut j)) {
        Some(j)
    } else {
        None
    }
}

/// The [start, end) window left after stripping `chars` (whitespace when
/// absent) from the sides.
///
/// Upstream: `methods.zig:79  fn stripChars`.
fn strip_chars(
    rt: &mut Rt,
    s: &[u8],
    chars: Option<&Value<'_>>,
    left: bool,
    right: bool,
) -> Result<(usize, usize), Error> {
    let set: Option<&[u8]> = match chars {
        Some(Value::None) | None => None,
        Some(c) => Some(&str_arg(rt, c, "strip arg")?.s),
    };
    fn hit(text: &[u8], i: usize, cs: Option<&[u8]>) -> Option<usize> {
        let mut j = i;
        let cp = uni::next(text, &mut j);
        if let Some(chars) = cs {
            let mut k = 0;
            while k < chars.len() {
                if uni::next(chars, &mut k) == cp {
                    return Some(j);
                }
            }
            return None;
        }
        if uni::is_space(cp) { Some(j) } else { None }
    }
    let mut start = 0;
    let mut end = s.len();
    if left {
        while start < end {
            match hit(s, start, set) {
                Some(n) => start = n,
                None => break,
            }
        }
    }
    if right {
        while end > start {
            let mut b = end - 1;
            while b > start && s[b] & 0xC0 == 0x80 {
                b -= 1;
            }
            if hit(s, b, set).is_none() {
                break;
            }
            end = b;
        }
    }
    Ok((start, end))
}

/// A list value over `source`'s parts.
///
/// Upstream: `methods.zig:107  fn listOf`.
fn list_of<'a>(
    rt: &mut Rt,
    source: &Str<'a>,
    parts: &[(usize, usize)],
) -> Result<Value<'a>, Error> {
    let items = parts
        .iter()
        .map(|&(start, end)| Value::Str(source.slice(start, end)))
        .collect();
    rt.list(items, Seq::List)
}

/// The first occurrence of `needle` in `haystack`.
fn index_of(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// The last occurrence of `needle` in `haystack`.
fn last_index_of(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(haystack.len());
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// Non-overlapping occurrences, as Python's str.count.
fn count_occurrences(haystack: &[u8], needle: &[u8]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        if &haystack[i..i + needle.len()] == needle {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

/// Upstream: `methods.zig:114  fn split`.
fn split<'a>(
    rt: &mut Rt,
    source: &Str<'a>,
    sep_: Option<&Value<'_>>,
    max_: Option<&Value<'_>>,
    from_right: bool,
) -> Result<Value<'a>, Error> {
    let s: &[u8] = &source.s;
    let sep: Option<&[u8]> = match sep_ {
        Some(Value::None) | None => None,
        Some(x) => Some(&str_arg(rt, x, "separator")?.s),
    };
    let mut max: i64 = match max_ {
        Some(m) => int(rt, m)?,
        None => -1,
    };
    if max < 0 {
        max = i64::MAX;
    }
    let mut parts: Vec<(usize, usize)> = Vec::new();
    if let Some(d) = sep {
        if d.is_empty() {
            return Err(rt.fail("empty separator".to_string()));
        }
        if !from_right {
            let mut rest = 0usize;
            while max > 0 {
                let Some(at) = index_of(&s[rest..], d) else {
                    break;
                };
                parts.push((rest, rest + at));
                rest += at + d.len();
                max -= 1;
            }
            parts.push((rest, s.len()));
        } else {
            let mut rest = s.len();
            while max > 0 {
                let Some(at) = last_index_of(&s[..rest], d) else {
                    break;
                };
                parts.push((at + d.len(), rest));
                rest = at;
                max -= 1;
            }
            parts.push((0, rest));
            parts.reverse();
        }
        return list_of(rt, source, &parts);
    }
    if !from_right {
        let mut i = 0usize;
        while max > 0 {
            while i < s.len() {
                match is_ws(s, i) {
                    Some(n) => i = n,
                    None => break,
                }
            }
            if i == s.len() {
                break;
            }
            let j = i;
            while i < s.len() && is_ws(s, i).is_none() {
                let _ = uni::next(s, &mut i);
            }
            parts.push((j, i));
            max -= 1;
        }
        if i < s.len() {
            while i < s.len() {
                match is_ws(s, i) {
                    Some(n) => i = n,
                    None => break,
                }
            }
            if i < s.len() {
                parts.push((i, s.len()));
            }
        }
    } else {
        let cps = access::codepoints(s);
        let mut i = cps.len();
        while max > 0 {
            while i > 0 && is_ws(cps[i - 1], 0).is_some() {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            let j = i;
            while i > 0 && is_ws(cps[i - 1], 0).is_none() {
                i -= 1;
            }
            parts.push((uni::offset(s, i), uni::offset(s, j)));
            max -= 1;
        }
        if i > 0 {
            while i > 0 && is_ws(cps[i - 1], 0).is_some() {
                i -= 1;
            }
            if i > 0 {
                parts.push((0, uni::offset(s, i)));
            }
        }
        parts.reverse();
    }
    list_of(rt, source, &parts)
}

/// Upstream: `methods.zig:179  fn replace`.
fn replace<'a>(
    rt: &mut Rt,
    source: &Str<'a>,
    old: &[u8],
    replacement: &Str<'a>,
    count_: Option<&Value<'_>>,
) -> Result<Str<'a>, Error> {
    let mut count: i64 = match count_ {
        Some(c) => int(rt, c)?,
        None => -1,
    };
    if count < 0 {
        count = i64::MAX;
    }
    let s: &[u8] = &source.s;
    let mut out = Buffer::default();
    if old.is_empty() {
        let mut i = 0;
        loop {
            if count > 0 {
                out.append(replacement);
                count -= 1;
            }
            if i >= s.len() {
                break;
            }
            let start = i;
            let _ = uni::next(s, &mut i);
            out.append(&source.slice(start, i));
            if count == 0 {
                out.append(&source.slice(i, s.len()));
                break;
            }
        }
    } else {
        let mut at: usize = 0;
        while count > 0 {
            let Some(hit) = index_of(&s[at..], old) else {
                break;
            };
            let hit = at + hit;
            out.append(&source.slice(at, hit));
            out.append(replacement);
            at = hit + old.len();
            count -= 1;
        }
        out.append(&source.slice(at, s.len()));
    }
    Ok(Str {
        s: Cow::Owned(out.text),
        safe: false,
        spans: out.spans,
    })
}

/// Upstream: `methods.zig:214  fn find`.
fn find(
    rt: &mut Rt,
    s: &[u8],
    sub: &[u8],
    start: Option<&Value<'_>>,
    end: Option<&Value<'_>>,
    last: bool,
) -> Result<i64, Error> {
    let Some((h, from)) = hay(s, window(rt, s, start, end)?, uni::count(sub)) else {
        return Ok(-1);
    };
    let at = if last {
        last_index_of(h, sub)
    } else {
        index_of(h, sub)
    };
    let Some(at) = at else {
        return Ok(-1);
    };
    Ok(uni::count(&s[..from + at]) as i64)
}

/// Upstream: `methods.zig:220  fn affix`.
fn affix(
    rt: &mut Rt,
    s: &[u8],
    arg: &Value<'_>,
    start: Option<&Value<'_>>,
    end: Option<&Value<'_>>,
    suffix: bool,
) -> Result<bool, Error> {
    let w = window(rt, s, start, end)?;
    let opts: Vec<Value<'_>> = match arg {
        Value::List(l) if l.seq == Seq::Tuple => l.values().to_vec(),
        _ => vec![arg.clone()],
    };
    for o in &opts {
        let p = str_arg(
            rt,
            o,
            if suffix {
                "endswith arg"
            } else {
                "startswith arg"
            },
        )?;
        let Some((h, _)) = hay(s, w, uni::count(&p.s)) else {
            continue;
        };
        if if suffix {
            h.ends_with(&p.s)
        } else {
            h.starts_with(&p.s)
        } {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Upstream: `methods.zig:231  fn caseMap`.
fn case_map<'a>(s: &Str<'a>, up: bool) -> Value<'a> {
    let out = if up {
        uni::upper(&s.s)
    } else {
        uni::lower(&s.s)
    };
    let mut text = Str::derived(Cow::Owned(out), !s.spans.is_empty());
    text.safe = s.safe;
    Value::Str(text)
}

/// Upstream: `methods.zig:238  pub fn lowerStr`.
pub fn lower_str<'a>(s: &Str<'a>) -> Value<'a> {
    case_map(s, false)
}

/// Upstream: `methods.zig:242  pub fn upperStr`.
pub fn upper_str<'a>(s: &Str<'a>) -> Value<'a> {
    case_map(s, true)
}

/// Upstream: `methods.zig:246  pub fn capitalizeStr`.
pub fn capitalize_str<'a>(s: &Str<'a>) -> Value<'a> {
    let mut text = Str::derived(Cow::Owned(uni::capitalize(&s.s)), !s.spans.is_empty());
    text.safe = s.safe;
    Value::Str(text)
}

/// Upstream: `methods.zig:252  pub fn strip`.
pub fn strip<'a>(rt: &mut Rt, s: &Str<'a>, chars: Option<&Value<'_>>) -> Result<Value<'a>, Error> {
    let (start, end) = strip_chars(rt, &s.s, chars, true, true)?;
    Ok(Value::Str(s.slice(start, end)))
}

/// Upstream: `methods.zig:256  fn strMethod`.
fn str_method<'a>(
    rt: &mut Rt,
    s: Str<'a>,
    name: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if s.safe && !matches!(name, "startswith" | "endswith" | "find" | "rfind" | "count") {
        return Err(rt.fail(format!("Markup.{name}() is not supported")));
    }
    let t: &[u8] = &s.s;
    if name == "startswith" || name == "endswith" {
        let [prefix, start, end] = bind(rt, "startswith", ["prefix", "start", "end"], 1, pos, kw)?;
        let prefix = prefix.expect("the required prefix");
        return Ok(Value::Boolean(affix(
            rt,
            t,
            &prefix,
            start.as_ref(),
            end.as_ref(),
            name == "endswith",
        )?));
    }
    if name == "split" || name == "rsplit" {
        let [sep, max] = bind(rt, "split", ["sep", "maxsplit"], 0, pos, kw)?;
        return split(rt, &s, sep.as_ref(), max.as_ref(), name.starts_with('r'));
    }
    if name == "strip" || name == "lstrip" || name == "rstrip" {
        let [chars] = bind(rt, "strip", ["chars"], 0, pos, kw)?;
        let (start, end) = strip_chars(
            rt,
            t,
            chars.as_ref(),
            !name.starts_with('r'),
            !name.starts_with('l'),
        )?;
        return Ok(Value::Str(s.slice(start, end)));
    }
    if name == "replace" {
        let [old, new, count] = bind(rt, "replace", ["old", "new", "count"], 2, pos, kw)?;
        let old = old.expect("the required old");
        let old = str_arg(rt, &old, "replace arg")?;
        let new = new.expect("the required new");
        let replacement = str_arg(rt, &new, "replace arg")?;
        let text = replace(rt, &s, &old.s, replacement, count.as_ref())?;
        return Ok(Value::Str(text));
    }
    if name == "find" || name == "rfind" || name == "index" || name == "rindex" {
        let [sub, start, end] = bind(rt, "find", ["sub", "start", "end"], 1, pos, kw)?;
        let sub = sub.expect("the required sub");
        let sub = str_arg(rt, &sub, "find arg")?;
        let at = find(
            rt,
            t,
            &sub.s,
            start.as_ref(),
            end.as_ref(),
            name.starts_with('r'),
        )?;
        let bytes = name.as_bytes();
        if at < 0 && (bytes[0] == b'i' || bytes[1] == b'i') {
            return Err(rt.fail("substring not found".to_string()));
        }
        return Ok(Value::Int(at));
    }
    if name == "count" {
        let [sub, start, end] = bind(rt, "count", ["sub", "start", "end"], 1, pos, kw)?;
        let sub = sub.expect("the required sub");
        let sub = str_arg(rt, &sub, "count arg")?;
        let Some((h, _)) = hay(
            t,
            window(rt, t, start.as_ref(), end.as_ref())?,
            uni::count(&sub.s),
        ) else {
            return Ok(Value::Int(0));
        };
        let n = if sub.s.is_empty() {
            uni::count(h) + 1
        } else {
            count_occurrences(h, &sub.s)
        };
        return Ok(Value::Int(n as i64));
    }
    if name == "lower" || name == "upper" {
        let _ = bind(rt, "lower", [], 0, pos, kw)?;
        return Ok(case_map(&s, name == "upper"));
    }
    if name == "capitalize" {
        let _ = bind(rt, "capitalize", [], 0, pos, kw)?;
        return Ok(capitalize_str(&s));
    }
    if name == "removeprefix" || name == "removesuffix" {
        let [affix] = bind(rt, "removeprefix", ["affix"], 1, pos, kw)?;
        let x = affix.expect("the required affix");
        let x = str_arg(rt, &x, "removeprefix arg")?;
        if name.as_bytes()[6] == b'p' {
            let n = if t.starts_with(&x.s) { x.s.len() } else { 0 };
            return Ok(Value::Str(s.slice(n, t.len())));
        }
        let n = if !x.s.is_empty() && t.ends_with(&x.s) {
            t.len() - x.s.len()
        } else {
            t.len()
        };
        return Ok(Value::Str(s.slice(0, n)));
    }
    if name == "join" {
        let [iterable] = bind(rt, "join", ["iterable"], 1, pos, kw)?;
        let iterable = iterable.expect("the required iterable");
        let mut out = Buffer::default();
        for (i, item) in access::iterate(rt, &iterable)?.iter().enumerate() {
            let Value::Str(item) = item else {
                return Err(rt.fail(format!(
                    "sequence item {i}: expected str instance, {} found",
                    v::type_name(item)
                )));
            };
            if i > 0 {
                out.append(&s);
            }
            out.append(item);
        }
        return Ok(Value::Str(Str {
            s: Cow::Owned(out.text),
            safe: false,
            spans: out.spans,
        }));
    }
    if name == "format" {
        return str_format::format(rt, s, pos, kw.len());
    }
    Err(rt.fail(format!("str.{name}() is not supported")))
}

/// Upstream: `methods.zig:318  fn dictMethod`.
fn dict_method<'a>(
    rt: &mut Rt,
    d: &Rc<Dict<'a>>,
    self_value: &Value<'a>,
    name: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if name == "get" {
        let [key, default] = bind(rt, "get", ["key", "default"], 1, pos, kw)?;
        let key = key.expect("the required key");
        return match &key {
            Value::Str(k) => Ok(std::str::from_utf8(&k.s)
                .ok()
                .and_then(|name| d.map.get(name))
                .cloned()
                .unwrap_or_else(|| none_or(default))),
            Value::List(_) | Value::Dict(_) | Value::Ns(_) => {
                Err(rt.fail(format!("unhashable type: '{}'", v::type_name(&key))))
            }
            _ => Ok(none_or(default)),
        };
    }
    let _ = bind(rt, "items", [], 0, pos, kw)?;
    if name == "items" {
        let mut items = Vec::with_capacity(d.map.len());
        for (k, x) in &d.map {
            items.push(rt.tuple2(v::key(d, k.as_bytes()), x.clone())?);
        }
        return rt.list(items, Seq::Items);
    }
    if name == "keys" {
        let keys = access::iterate(rt, self_value)?;
        return rt.list(keys, Seq::Keys);
    }
    if name == "values" {
        return rt.list(d.map.values().cloned().collect(), Seq::Values);
    }
    if name == "copy" {
        return Ok(self_value.clone());
    }
    Err(rt.fail(format!("dict.{name}() is not supported")))
}

/// Upstream: `methods.zig:340  fn seqMethod`.
fn seq_method<'a>(
    rt: &mut Rt,
    l: &Rc<List<'a>>,
    self_value: &Value<'a>,
    name: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if name == "count" {
        let [value] = bind(rt, "count", ["value"], 1, pos, kw)?;
        let value = value.expect("the required value");
        let n = l.values().iter().filter(|x| v::eql(x, &value)).count();
        return Ok(Value::Int(n as i64));
    }
    if name == "index" {
        let [value] = bind(rt, "index", ["value"], 1, pos, kw)?;
        let value = value.expect("the required value");
        for (i, x) in l.values().iter().enumerate() {
            if v::eql(x, &value) {
                return Ok(Value::Int(i as i64));
            }
        }
        let rendered = v::repr(rt, &value)?;
        return Err(rt.fail(format!(
            "{} is not in list",
            String::from_utf8_lossy(&rendered)
        )));
    }
    let _ = bind(rt, "copy", [], 0, pos, kw)?;
    Ok(self_value.clone())
}

/// Upstream: `methods.zig:356  fn loopMethod`.
fn loop_method<'a>(
    rt: &mut Rt,
    l: &Rc<Loop<'a>>,
    name: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    if !kw.is_empty() {
        return Err(rt.fail(format!("loop.{name}() takes no keyword arguments")));
    }
    if name == "cycle" {
        if pos.is_empty() {
            return Err(rt.fail("no items for cycling given".to_string()));
        }
        return Ok(pos[l.index0.get() % pos.len()].clone());
    }
    let now = pos.to_vec();
    if let Some(prev) = l.changed.borrow().as_ref() {
        if prev.len() == now.len() && prev.iter().zip(&now).all(|(p, q)| v::eql(p, q)) {
            return Ok(Value::Boolean(false));
        }
    }
    *l.changed.borrow_mut() = Some(now);
    Ok(Value::Boolean(true))
}

/// Upstream: `methods.zig:370  pub fn callMethod`.
pub fn call_method<'a>(
    rt: &mut Rt,
    m: &Method<'a>,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    match &m.self_value {
        Value::Str(s) => str_method(rt, s.clone(), &m.name, pos, kw),
        Value::Dict(d) => dict_method(rt, d, &m.self_value, &m.name, pos, kw),
        Value::List(l) => seq_method(rt, l, &m.self_value, &m.name, pos, kw),
        Value::Loop(l) => loop_method(rt, l, &m.name, pos, kw),
        other => Err(rt.fail(format!(
            "{}.{}() is not supported",
            v::type_name(other),
            m.name
        ))),
    }
}

/// dict(*args, **kwargs) as namespace() and dict() build them.
///
/// Upstream: `methods.zig:381  fn mapping`.
fn mapping<'a>(
    rt: &mut Rt,
    fname: &str,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Dict<'a>, Error> {
    let mut result: Dict<'a> = Dict {
        map: Map::new(),
        request_keys: false,
        key_provenance: HashMap::new(),
    };
    if pos.len() > 1 {
        return Err(rt.fail(format!(
            "{fname} expected at most 1 argument, got {}",
            pos.len()
        )));
    }
    if let Some(first) = pos.first() {
        match first {
            Value::Dict(d) => {
                for (name, value) in &d.map {
                    let k = match v::key(d, name.as_bytes()) {
                        Value::Str(s) => s,
                        _ => unreachable!("key always returns a string"),
                    };
                    result.map.insert(name.clone(), value.clone());
                    if !k.spans.is_empty() {
                        result.key_provenance.insert(name.clone().into_bytes(), k);
                    }
                }
            }
            _ => {
                for pair in access::iterate(rt, first)? {
                    let kv = access::unpack(rt, &pair, 2)?;
                    let Value::Str(k) = &kv[0] else {
                        return Err(rt.fail("only string keys are supported".to_string()));
                    };
                    let name = String::from_utf8(k.s.to_vec())
                        .map_err(|_| rt.fail("only UTF-8 keys are supported".to_string()))?;
                    result.map.insert(name.clone(), kv[1].clone());
                    if !k.spans.is_empty() {
                        result.key_provenance.insert(name.into_bytes(), k.clone());
                    } else {
                        result.key_provenance.remove(name.as_bytes());
                    }
                }
            }
        }
    }
    for k in kw {
        result.map.insert(k.name.clone(), k.value.clone());
        if !k.name_spans.is_empty() {
            result.key_provenance.insert(
                k.name.clone().into_bytes(),
                Str {
                    s: Cow::Owned(k.name.clone().into_bytes()),
                    safe: false,
                    spans: k.name_spans.clone(),
                },
            );
        } else {
            result.key_provenance.remove(k.name.as_bytes());
        }
    }
    Ok(result)
}

/// Upstream: `methods.zig:407  fn range`.
fn range<'a>(rt: &mut Rt, pos: &[Value<'a>], kw: &[Kw<'a>]) -> Result<Value<'a>, Error> {
    if !kw.is_empty() {
        return Err(rt.fail("range() takes no keyword arguments".to_string()));
    }
    if pos.is_empty() || pos.len() > 3 {
        return Err(rt.fail(format!(
            "range expected 1 to 3 arguments, got {}",
            pos.len()
        )));
    }
    let mut r = [0i64, 0, 1];
    if pos.len() == 1 {
        r[1] = int(rt, &pos[0])?;
    } else {
        for (i, p) in pos.iter().enumerate() {
            r[i] = int(rt, p)?;
        }
    }
    if r[2] == 0 {
        return Err(rt.fail("range() arg 3 must not be zero".to_string()));
    }
    let span = if r[2] > 0 { r[1] - r[0] } else { r[0] - r[1] };
    let step = if r[2] > 0 { r[2] } else { -r[2] };
    let n = if span <= 0 { 0 } else { (span - 1) / step + 1 };
    if n > 100000 {
        return Err(rt.fail(
            "Range too big. The sandbox blocks ranges larger than MAX_RANGE (100000).".to_string(),
        ));
    }
    let items = (0..n).map(|i| Value::Int(r[0] + i * r[2])).collect();
    Ok(Value::List(Rc::new(List::range(items, r[0], r[1], r[2]))))
}

/// Upstream: `methods.zig:426  pub fn callFunc`.
pub fn call_func<'a>(
    rt: &mut Rt,
    f: Func,
    pos: &[Value<'a>],
    kw: &[Kw<'a>],
) -> Result<Value<'a>, Error> {
    match f {
        Func::Range => range(rt, pos, kw),
        Func::Namespace => {
            let fields = mapping(rt, "Namespace", pos, kw)?;
            let request_keys = !fields.key_provenance.is_empty();
            Ok(Value::Ns(Rc::new(Namespace {
                map: RefCell::new(fields.map),
                request_keys,
            })))
        }
        Func::Dict => Ok(Value::Dict(Rc::new(mapping(rt, "dict", pos, kw)?))),
        Func::RaiseException => {
            let [message] = bind(rt, "raise_exception", ["message"], 1, pos, kw)?;
            let message = message.expect("the required message");
            let text = v::to_str(rt, &message)?;
            rt.msg = String::from_utf8_lossy(&text).into_owned();
            rt.raised = true;
            Err(Error::TemplateError)
        }
        Func::StrftimeNow => {
            let [format] = bind(rt, "strftime_now", ["format"], 1, pos, kw)?;
            let format = format.expect("the required format");
            let text = str_arg(rt, &format, "format")?;
            let rendered = strftime_now(rt, &text.s)?;
            Ok(Value::Str(Str::derived(
                Cow::Owned(rendered),
                v::has_request(&format),
            )))
        }
        Func::Cycler => Err(rt.fail("cycler() is not supported".to_string())),
        Func::Joiner => Err(rt.fail("joiner() is not supported".to_string())),
        Func::Lipsum => Err(rt.fail("lipsum() is not supported".to_string())),
    }
}

/// datetime.now().strftime(): %f is Python's own (naive time), %z and %Z are
/// dropped, the rest is the C library's.
///
/// Upstream: `methods.zig:467  fn strftimeNow`.
#[cfg(unix)]
fn strftime_now(rt: &mut Rt, fmt: &[u8]) -> Result<Vec<u8>, Error> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| rt.fail("the clock is before the epoch".to_string()))?;
    let secs = now.as_secs() as libc::time_t;
    let usec = now.subsec_micros();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `secs` is a valid time_t and `tm` is writable storage.
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return Err(rt.fail("localtime failed".to_string()));
    }
    let mut pre = Vec::new();
    let mut i = 0;
    while i < fmt.len() {
        if fmt[i] != b'%' || i + 1 >= fmt.len() {
            pre.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        match fmt[i] {
            b'f' => pre.extend_from_slice(format!("{usec:06}").as_bytes()),
            b'z' | b'Z' => {}
            c => {
                pre.push(b'%');
                pre.push(c);
            }
        }
        i += 1;
    }
    pre.push(0);
    let mut size: usize = 256;
    while size <= 1 << 20 {
        let mut buf = vec![0u8; size];
        // SAFETY: `pre` is NUL-terminated, `buf` holds `size` writable bytes
        // and `tm` was filled by localtime_r.
        let n = unsafe { libc::strftime(buf.as_mut_ptr().cast(), size, pre.as_ptr().cast(), &tm) };
        if n > 0 || pre.len() == 1 {
            buf.truncate(n);
            return Ok(buf);
        }
        size *= 2;
    }
    Ok(Vec::new())
}

/// Upstream: `methods.zig:467  fn strftimeNow` (the port has libc on Unix only).
#[cfg(not(unix))]
fn strftime_now(rt: &mut Rt, _fmt: &[u8]) -> Result<Vec<u8>, Error> {
    Err(rt.fail("strftime_now needs libc".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn method_call<'a>(
        rt: &mut Rt,
        receiver: Value<'a>,
        name: &str,
        pos: &[Value<'a>],
    ) -> Result<Value<'a>, Error> {
        call_method(
            rt,
            &Method {
                self_value: receiver,
                name: name.to_string(),
            },
            pos,
            &[],
        )
    }

    fn text(value: Value<'_>) -> String {
        match value {
            Value::Str(s) => String::from_utf8(s.s.into_owned()).expect("UTF-8"),
            other => panic!("a string, got {}", v::type_name(&other)),
        }
    }

    fn items(value: Value<'_>) -> Vec<String> {
        match value {
            Value::List(l) => l.values().iter().map(|x| text(x.clone())).collect(),
            other => panic!("a list, got {}", v::type_name(&other)),
        }
    }

    /// Upstream's feature probes cover these through the whole template
    /// engine; this walk pins the methods themselves.
    #[test]
    fn string_methods_match_python() {
        let mut rt = Rt::default();
        let s = || Value::literal(b"  x y  ");
        assert_eq!(
            text(method_call(&mut rt, s(), "strip", &[]).unwrap()),
            "x y"
        );
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"xxhixx"),
                    "strip",
                    &[Value::literal(b"x")]
                )
                .unwrap()
            ),
            "hi"
        );
        assert_eq!(
            items(
                method_call(
                    &mut rt,
                    Value::literal(b"a,b,,c"),
                    "split",
                    &[Value::literal(b",")]
                )
                .unwrap()
            ),
            ["a", "b", "", "c"]
        );
        assert_eq!(
            items(method_call(&mut rt, Value::literal(b" a  b "), "split", &[]).unwrap()),
            ["a", "b"]
        );
        assert_eq!(
            items(
                method_call(
                    &mut rt,
                    Value::literal(b"a b c"),
                    "split",
                    &[Value::None, Value::Int(1)]
                )
                .unwrap()
            ),
            ["a", "b c"]
        );
        assert_eq!(
            items(
                method_call(
                    &mut rt,
                    Value::literal(b"a b c"),
                    "rsplit",
                    &[Value::literal(b" "), Value::Int(1)]
                )
                .unwrap()
            ),
            ["a b", "c"]
        );
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"aaa"),
                    "replace",
                    &[Value::literal(b"a"), Value::literal(b"b"), Value::Int(2)]
                )
                .unwrap()
            ),
            "bba"
        );
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"abc"),
                    "replace",
                    &[Value::literal(b""), Value::literal(b"-")]
                )
                .unwrap()
            ),
            "-a-b-c-"
        );
        assert!(matches!(
            method_call(
                &mut rt,
                Value::literal(b"hello"),
                "find",
                &[Value::literal(b"l")]
            )
            .unwrap(),
            Value::Int(2)
        ));
        assert!(matches!(
            method_call(
                &mut rt,
                Value::literal(b"hello"),
                "rfind",
                &[Value::literal(b"l")]
            )
            .unwrap(),
            Value::Int(3)
        ));
        assert!(
            method_call(
                &mut rt,
                Value::literal(b"hello"),
                "index",
                &[Value::literal(b"z")]
            )
            .is_err()
        );
        assert_eq!(rt.msg, "substring not found");
        assert!(matches!(
            method_call(
                &mut rt,
                Value::literal(b"hello"),
                "startswith",
                &[Value::List(Rc::new(List::new(
                    vec![Value::literal(b"x"), Value::literal(b"he")],
                    Seq::Tuple,
                )))]
            )
            .unwrap(),
            Value::Boolean(true)
        ));
        assert!(matches!(
            method_call(
                &mut rt,
                Value::literal(b"hello"),
                "endswith",
                &[Value::literal(b"lo"), Value::Int(0), Value::Int(5)]
            )
            .unwrap(),
            Value::Boolean(true)
        ));
        assert!(matches!(
            method_call(
                &mut rt,
                Value::literal(b"a-b"),
                "count",
                &[Value::literal(b"-")]
            )
            .unwrap(),
            Value::Int(1)
        ));
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"x"),
                    "join",
                    &[Value::List(Rc::new(List::new(
                        vec![Value::literal(b"a"), Value::literal(b"b")],
                        Seq::List,
                    )))]
                )
                .unwrap()
            ),
            "axb"
        );
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"pre_x"),
                    "removeprefix",
                    &[Value::literal(b"pre_")]
                )
                .unwrap()
            ),
            "x"
        );
        assert_eq!(
            text(method_call(&mut rt, Value::literal("ÆØÅ".as_bytes()), "lower", &[]).unwrap()),
            "æøå"
        );
        assert_eq!(
            text(method_call(&mut rt, Value::literal(b"abc"), "upper", &[]).unwrap()),
            "ABC"
        );
        assert_eq!(
            text(method_call(&mut rt, Value::literal(b"abc"), "capitalize", &[]).unwrap()),
            "Abc"
        );
        assert_eq!(
            text(
                method_call(
                    &mut rt,
                    Value::literal(b"<a{}b>"),
                    "format",
                    &[Value::literal(b"X")]
                )
                .unwrap()
            ),
            "<aXb>"
        );
    }

    /// Upstream's probes exercise dict/list/loop methods and the globals;
    /// this walk pins them directly.
    #[test]
    fn container_methods_and_globals() {
        let mut rt = Rt::default();
        let mut d = Dict::default();
        d.map.insert("a".into(), Value::Int(1));
        let dict = Value::Dict(Rc::new(d));
        assert!(matches!(
            method_call(&mut rt, dict.clone(), "get", &[Value::literal(b"a")]).unwrap(),
            Value::Int(1)
        ));
        assert!(matches!(
            method_call(
                &mut rt,
                dict.clone(),
                "get",
                &[Value::literal(b"z"), Value::Int(9)]
            )
            .unwrap(),
            Value::Int(9)
        ));
        assert!(matches!(
            method_call(&mut rt, dict.clone(), "get", &[Value::None]).unwrap(),
            Value::None
        ));
        match method_call(&mut rt, dict.clone(), "items", &[]).unwrap() {
            Value::List(l) => {
                assert_eq!(l.seq, Seq::Items);
                assert_eq!(l.count(), 1);
            }
            _ => panic!("a list"),
        }
        match method_call(&mut rt, dict.clone(), "keys", &[]).unwrap() {
            Value::List(l) => assert_eq!(l.seq, Seq::Keys),
            _ => panic!("a list"),
        }
        match method_call(&mut rt, dict.clone(), "values", &[]).unwrap() {
            Value::List(l) => assert_eq!(l.seq, Seq::Values),
            _ => panic!("a list"),
        }
        assert!(matches!(
            method_call(&mut rt, dict, "copy", &[]).unwrap(),
            Value::Dict(_)
        ));

        let list = rt
            .list(vec![Value::Int(1), Value::Int(2), Value::Int(1)], Seq::List)
            .unwrap();
        assert!(matches!(
            method_call(&mut rt, list.clone(), "count", &[Value::Int(1)]).unwrap(),
            Value::Int(2)
        ));
        assert!(matches!(
            method_call(&mut rt, list.clone(), "index", &[Value::Int(2)]).unwrap(),
            Value::Int(1)
        ));
        assert!(matches!(
            method_call(&mut rt, list, "copy", &[]).unwrap(),
            Value::List(_)
        ));

        let loop_value = Rc::new(Loop {
            items: vec![Value::Int(1), Value::Int(2)],
            index0: std::cell::Cell::new(1),
            changed: RefCell::new(None),
        });
        let self_value = Value::Loop(loop_value.clone());
        assert!(matches!(
            method_call(
                &mut rt,
                self_value.clone(),
                "cycle",
                &[Value::literal(b"a"), Value::literal(b"b")]
            )
            .unwrap(),
            Value::Str(_)
        ));
        let changed = |rt: &mut Rt, x: i64| {
            method_call(rt, self_value.clone(), "changed", &[Value::Int(x)]).unwrap()
        };
        assert!(matches!(changed(&mut rt, 1), Value::Boolean(true)));
        assert!(matches!(changed(&mut rt, 1), Value::Boolean(false)));
        assert!(matches!(changed(&mut rt, 2), Value::Boolean(true)));

        let range = call_func(
            &mut rt,
            Func::Range,
            &[Value::Int(1), Value::Int(10), Value::Int(3)],
            &[],
        )
        .unwrap();
        match range {
            Value::List(l) => {
                assert_eq!(l.seq, Seq::Range);
                assert_eq!(l.range, [1, 10, 3]);
                assert_eq!(l.count(), 3);
                assert!(matches!(l.at(1), Value::Int(4)));
            }
            _ => panic!("a list"),
        }
        assert!(
            call_func(
                &mut rt,
                Func::Range,
                &[Value::Int(0), Value::Int(1), Value::Int(0)],
                &[]
            )
            .is_err()
        );
        assert_eq!(rt.msg, "range() arg 3 must not be zero");
        assert!(
            call_func(
                &mut rt,
                Func::Range,
                &[Value::Int(0), Value::Int(1_000_000)],
                &[]
            )
            .is_err()
        );

        match call_func(
            &mut rt,
            Func::Namespace,
            &[],
            &[Kw {
                name: "a".into(),
                value: Value::Int(1),
                name_spans: vec![],
            }],
        )
        .unwrap()
        {
            Value::Ns(n) => assert_eq!(n.map.borrow().len(), 1),
            _ => panic!("a namespace"),
        }
        match call_func(
            &mut rt,
            Func::Dict,
            &[],
            &[Kw {
                name: "a".into(),
                value: Value::Int(1),
                name_spans: vec![],
            }],
        )
        .unwrap()
        {
            Value::Dict(d) => assert!(matches!(d.map["a"], Value::Int(1))),
            _ => panic!("a dict"),
        }
        assert!(
            call_func(
                &mut rt,
                Func::RaiseException,
                &[Value::literal(b"custom")],
                &[]
            )
            .is_err()
        );
        assert!(rt.raised);
        assert_eq!(rt.msg, "custom");
        assert!(call_func(&mut rt, Func::Cycler, &[], &[]).is_err());

        assert!(bind(&mut rt, "f", ["a"], 1, &[], &[]).is_err());
        assert_eq!(rt.msg, "f() missing required argument 'a'");
        assert!(bind(&mut rt, "f", ["a"], 1, &[Value::Int(1), Value::Int(2)], &[]).is_err());
        assert_eq!(rt.msg, "f() takes at most 1 arguments (2 given)");
        assert!(
            bind(
                &mut rt,
                "f",
                ["a"],
                0,
                &[],
                &[Kw {
                    name: "b".into(),
                    value: Value::Int(1),
                    name_spans: vec![]
                }]
            )
            .is_err()
        );
        assert_eq!(rt.msg, "f() got an unexpected keyword argument 'b'");
        assert!(
            bind(
                &mut rt,
                "f",
                ["a"],
                0,
                &[Value::Int(1)],
                &[Kw {
                    name: "a".into(),
                    value: Value::Int(2),
                    name_spans: vec![]
                }]
            )
            .is_err()
        );
        assert_eq!(rt.msg, "f() got multiple values for argument 'a'");
    }

    /// The C time path is the one piece that needs the platform; %f is the
    /// port's own field.
    #[cfg(unix)]
    #[test]
    fn strftime_now_renders_microseconds() {
        let mut rt = Rt::default();
        let out = strftime_now(&mut rt, b"%f").unwrap();
        assert_eq!(out.len(), 6);
        assert!(out.iter().all(u8::is_ascii_digit));
        assert!(strftime_now(&mut rt, b"%z%Z").unwrap().is_empty());
    }
}
